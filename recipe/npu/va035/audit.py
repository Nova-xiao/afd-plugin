# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Untimed independent reference from checkpoint bytes for selected real rows."""

import torch
import torch.nn.functional as functional
from roles import RANK, ROOT, RUN, save

from afd_plugin.model_executor.models.npu.deepseek_v41.flash_weights import (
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
        if layer in (0, 20, 39) and layer not in self.samples:
            self.samples[layer] = dict(
                x=x[:1].clone(),
                gate=module.gate,
                ids=ids[:1].clone(),
                scores=weights[:1].clone(),
                factor=module.factor,
            )

    def observe(self, layer, stage, ticket, output):
        if layer in self.samples and "out" not in self.samples[layer]:
            self.samples[layer].update(
                out=output[:1].clone(),
                stage=stage,
                code=ticket.snapshot_data[:1].clone(),
                sf=ticket.snapshot_scales[:1].clone(),
            )

    def verify(self, connector):
        if set(self.samples) != {0, 20, 39}:
            raise RuntimeError("Missing selected-layer accuracy samples")
        report = {}
        with ExpertCheckpoint(ROOT) as ck:
            for layer, row in sorted(self.samples.items()):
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
                report[layer] = result
                save(RUN / f"fusion{RANK}.json", report)
                if not ok:
                    raise RuntimeError(f"First failed sampled layer {layer} {result}")
        return report
