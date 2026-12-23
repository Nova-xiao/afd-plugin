# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Untimed checks of the two DBO stages and their fused expert outputs."""

from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as functional
from roles import RANK, ROOT, RUN, save
from vllm.v1.worker.ubatching import dbo_current_ubatch_id
from vllm_ascend.third_party import flashmla

from afd_plugin.model_executor.models.npu.deepseek_v41.flash_weights import (
    LAYERS,
    SHARED,
    TOP_K,
    ExpertCheckpoint,
)


def scales(sf):
    return torch.exp2(sf.float().reshape(sf.shape[0], -1) - 127).repeat_interleave(
        32, dim=-1
    )


def linear(x, w, s, shared):
    if shared:
        dense = w.view(torch.float8_e4m3fn).float()
    else:
        codes = torch.stack((w & 15, w >> 4), dim=-1).reshape(w.shape[0], -1)
        table = torch.tensor(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ]
        )
        dense = table[codes.long()]
    return functional.linear(x, dense * scales(s))


def expert(checkpoint, layer, idx, x):
    w1, w2, s1, s2 = checkpoint.matrices(layer, idx)
    gate, up = linear(x, w1, s1, idx == SHARED).chunk(2, -1)
    activated = functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
    # Independent FP32 intermediate (device requantizes to MXFP8).
    return linear(activated, w2, s2, idx == SHARED)


class FusionAudit:
    def __init__(self):
        self.samples = {}

    def gate(self, module, x, ids, weights):
        layer = module.layer_idx
        stage = dbo_current_ubatch_id()
        key = (layer, stage)
        if layer in (0, 20, 39) and key not in self.samples:
            # Retain the original stage-0 first row. The last row in stage 1
            # produces the second request's sampled token.
            sample = slice(0, 1) if stage == 0 else slice(-1, None)
            self.samples[key] = dict(
                x=x[sample].clone(),
                gate=module.gate,
                ids=ids[sample].clone(),
                scores=weights[sample].clone(),
                sample=sample,
                factor=module.factor,
            )

    def observe(self, layer, stage, inputs, output):
        # Restrict negative slices to live rows before the next slot reuse.
        row = self.samples.get((layer, stage))
        if row is not None and "out" not in row:
            sample = row["sample"]
            row.update(
                out=output[sample].clone(),
                stage=stage,
                code=inputs.x[: len(output)][sample].view(torch.uint8).clone(),
                sf=inputs.x_sf[: len(output)][sample].view(torch.uint8).clone(),
            )

    def verify(self, connector):
        if set(self.samples) != {(i, s) for i in (0, 20, 39) for s in (0, 1)}:
            raise RuntimeError("Missing selected-layer accuracy samples")
        report = {}
        with ExpertCheckpoint(ROOT) as ck:
            for (layer, stage), row in sorted(self.samples.items()):
                x, ids, weights = row["x"], row["ids"], row["scores"]
                # Same F bank and snapshot format, zero only the routed contribution.
                shared = (
                    connector.exchange(layer, x, ids, torch.zeros_like(weights))
                    .cpu()
                    .float()
                )
                observed = row["out"].cpu().float()
                ids = ids.cpu().long()
                weights = weights.cpu().float()
                scores = functional.softplus(
                    functional.linear(
                        x.cpu().float(), row["gate"].weight.detach().cpu().float()
                    )
                ).sqrt()
                ranking = scores + row["gate"].e_score_correction_bias.detach().cpu()
                rank_error = (
                    (
                        ranking.gather(1, ids).sort(descending=True).values
                        - ranking.topk(TOP_K).values
                    )
                    .abs()
                    .max()
                )
                selected = scores.gather(1, ids)
                weight_error = (
                    (selected / selected.sum() * row["factor"] - weights).abs().max()
                )
                quant = row["code"].cpu().view(torch.float8_e4m3fn).float() * scales(
                    row["sf"].cpu()
                )
                routed = sum(
                    expert(ck, layer, i, quant) * w
                    for i, w in zip(ids[0].tolist(), weights[0], strict=True)
                )
                reference = expert(ck, layer, SHARED, quant)
                comparisons = {
                    "shared": (shared, reference),
                    "routed": (observed - shared, routed),
                    "combined": (observed, routed + reference),
                    "snapshot": (quant, x.cpu().float()),
                }
                result = dict(
                    stage=row["stage"],
                    ids=ids.tolist(),
                    rank_error=rank_error.item(),
                    weight_error=weight_error.item(),
                )
                ok = (
                    rank_error < 1e-3
                    and weight_error < 1e-3
                    and ids.unique().numel() == TOP_K
                )
                for key, (actual, expected) in comparisons.items():
                    rel = (
                        (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                    ).item()
                    cosine = functional.cosine_similarity(actual, expected).item()
                    result[key] = dict(relative_l2=rel, cosine=cosine)
                    ok = ok and rel < 0.15 and cosine > 0.99
                report[f"L{layer}_S{stage}"] = result
                save(RUN / f"fusion{RANK}.json", report)
                if not ok:
                    raise RuntimeError(f"First failed sampled layer {layer} {result}")
        return report


class TwinAudit:
    """Compare sampled rows of identical requests without a per-layer sync."""

    def __init__(self):
        self.rows = ({}, {})
        self.current = [None, None]

    def capture(self, layer, stage, name, value):
        # Keep only two rows. Copies must precede reuse of FlashMLA scratch.
        self.rows[stage][layer, name] = torch.cat((value[:1], value[-1:]))

    def enter_attention(self, layer, module, inputs):
        stage = dbo_current_ubatch_id()
        self.current[stage] = layer
        self.capture(layer, stage, "attn_in", inputs[1])

    def exit_attention(self, layer, module, inputs, output):
        self.capture(layer, dbo_current_ubatch_id(), "attn_out", output)

    def exit_norm(self, module, inputs, output):
        self.capture(LAYERS - 1, dbo_current_ubatch_id(), "final_norm", output)

    def gate(self, module, x, ids, weights):
        self.capture(module.layer_idx, dbo_current_ubatch_id(), "gate_in", x)

    def observe(self, layer, stage, inputs, output):
        self.capture(layer, stage, "recv", output)

    def generate(self, runner, llm, prompts, sp):
        original = flashmla.prefill

        def prefill(*args, **kwargs):
            stage = dbo_current_ubatch_id()
            layer = self.current[stage]
            for name in ("q", "kv", "indices", "token_positions"):
                self.capture(layer, stage, name, kwargs[name])
            return original(*args, **kwargs)

        with ExitStack() as stack:
            backbone = runner.model.language_model.model
            stack.callback(backbone.norm.register_forward_hook(self.exit_norm).remove)
            for i, layer in enumerate(backbone.layers):
                attn = layer.self_attn
                stack.callback(
                    attn.register_forward_pre_hook(
                        partial(self.enter_attention, i)
                    ).remove
                )
                stack.callback(
                    attn.register_forward_hook(partial(self.exit_attention, i)).remove
                )
            stack.enter_context(patch.object(flashmla, "prefill", prefill))
            stack.enter_context(patch.object(runner.connector, "audit", self))
            return llm.generate(prompts, sp, use_tqdm=False)

    def compare(self):
        first, second = self.rows
        names = (
            "attn_in",
            "token_positions",
            "q",
            "kv",
            "indices",
            "attn_out",
            "gate_in",
            "recv",
        )
        keys = [(i, name) for i in range(LAYERS) for name in names]
        keys.append((LAYERS - 1, "final_norm"))
        if set(first) != set(keys) or set(second) != set(keys):
            raise RuntimeError(f"Incomplete twin samples: {len(first)}, {len(second)}")
        # Transfer only after both stages have returned. Keep activations local.
        report = {}
        for key in keys:
            a, b = (rows[key].cpu().float().reshape(2, -1) for rows in self.rows)
            if torch.equal(a, b):
                continue
            layer, name = key
            report[f"L{layer}_{name}"] = dict(
                different=(a != b).sum(1).tolist(),
                rel_l2=((a - b).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).tolist(),
            )
        save(RUN / f"twin{RANK}.json", report)
        return twin_summary(report)


def twin_summary(report):
    """Separate minor rounding and TopK ordering from large activation changes."""
    first_large = next(
        (
            name
            for name, sample in report.items()
            if not name.endswith("_indices") and max(sample["rel_l2"]) > 0.1
        ),
        None,
    )
    return dict(
        first=next(iter(report), None),
        large=first_large,
        final=report.get(f"L{LAYERS - 1}_final_norm"),
    )
