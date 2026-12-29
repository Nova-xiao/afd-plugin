# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Standalone routed FFN worker and one-layer 4A4F communication check."""

import json
import os
import threading
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from afd_plugin.config import VA035_CONNECTOR, AFDConfig
from afd_plugin.connectors.factory import AFDConnectorFactory
from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
from afd_plugin.model_executor.models.npu.deepseek_v41.flash_weights import (
    EXPERTS,
    HIDDEN,
    LAYERS,
    TOP_K,
    ExpertCheckpoint,
)
from afd_plugin.v1.worker.npu.flash_metrics import (
    A_RANKS,
    GIB,
    FlashWorkload,
    check_dg_receipts,
    unpack_dg_claims,
)
from csrc.npu.deep_gemm.ffn_profile import read_device_records
from csrc.npu.deep_gemm.port_flits import PortAudit

RUN = Path(os.environ["AFD_RUN"])
ROOT = Path(os.environ["MODEL_PATH"])
RANK = int(os.environ["RANK"])


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False))
    temp.replace(path)


def memory(kv=0, cold=0):
    free, total = torch.npu.mem_get_info()
    reserved = torch.npu.memory_reserved()
    peak = torch.npu.max_memory_reserved()
    external = max(total - free - reserved, 0)
    return dict(
        total=total,
        free=free,
        reserved=reserved,
        peak_reserved=peak,
        torch_peak=torch.npu.max_memory_allocated(),
        external=external,
        physical_kv=kv,
        cold_peak=cold,
        resident_peak=peak + external,
        limit=int(total * 0.92),
    )


def standalone(
    role, smoke, workload: FlashWorkload, abort: threading.Event, *, full=False
):
    if torch.npu.device_count() != A_RANKS:
        raise RuntimeError("Expected a four-NPU role mask")
    torch.npu.set_device(RANK)
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    cfg = json.loads((ROOT / "config.json").read_text())
    text = SimpleNamespace(**cfg.get("text_config", cfg))
    attention = role == "A"
    afd = AFDConfig(
        role="attention" if attention else "ffn",
        connector=VA035_CONNECTOR,
        async_dp=True,
        compute_gate_on_attention=True,
        num_attention_ranks=A_RANKS,
        num_ffn_ranks=A_RANKS,
        port=int(os.environ["AFD_UNION_PORT"]),
        connector_extra_config={"attn_ranks_per_dp": 1},
    )
    # F owns no scheduler, KV cache or model runner. Supply only the topology
    # consumed by the union connector. Smoke uses the same window geometry.
    parallel = SimpleNamespace(
        data_parallel_size=A_RANKS,
        data_parallel_rank=RANK,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_dbo=attention,
        use_ubatching=attention,
        num_ubatches=2 if attention else 1,
        dbo_prefill_token_threshold=8,
        dbo_decode_token_threshold=2,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(hf_text_config=text),
        additional_config={"afd": asdict(afd)},
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=workload.mbt, max_num_seqs=workload.slots
        ),
    )
    connector = AFDConnectorFactory.create_connector(RANK, RANK, config, afd)
    connector.abort = abort
    connector.use_router_config = False
    layers = 1 if smoke else LAYERS
    with ExpertCheckpoint(ROOT) as checkpoint:
        if attention:
            connector.weights[0] = checkpoint.shared(0)
        else:
            for layer in range(layers):
                connector.weights[layer] = checkpoint.routed(layer, RANK, A_RANKS)
                if layer % 5 == 0:
                    print("F_LOAD", RANK, layer, flush=True)
            torch.npu.synchronize()
            torch.npu.empty_cache()
    connector.init_afd_connector()
    if attention:
        result = smoke_exchange(connector)
        connector.close()
    else:
        limit = connector.merge_limit
        audit = None
        if os.getenv("AFD_DG_PORT_CHECK") == "1":
            audit = PortAudit(
                RUN,
                "serve",
                A_RANKS + RANK,
                RANK,
                connector.dispatch_mesh_aivs,
                "serve",
                connector.dispatch_transport,
                connector.combine_transport,
                dispatch_p1=connector.dispatch_p1_aivs,
                combine_mesh=connector.combine_mesh_aivs,
                combine_p1=connector.combine_p1_aivs,
            )
            audit.start()
        connector.serve(verify_idle=smoke or full)
        if audit:
            torch.npu.synchronize()
            audit.finish()
        claims = torch.stack(connector.receipts).cpu().long().tolist()
        receipts, sizes = unpack_dg_claims(claims, limit)
        if smoke or full:
            ready = 2 * A_RANKS
            groups = [min(limit, ready - i) for i in range(0, ready, limit)]
            expected = groups + [1] * ready
            prefix = sizes[: len(expected)] if full else sizes
            if prefix != expected:
                raise RuntimeError(f"Unexpected smoke merge sizes {prefix}")
        routes = check_dg_receipts(receipts, layers, connector.capacity)
        idle = sum(row[0] == 0 and row[1] == -1 for row in receipts)
        if connector.ffn_profiles:
            # Keep launch order through idle/close returns, then strip those
            # records exactly as unpack_dg_claims does for claim_sizes.
            if len(connector.ffn_profiles) != len(claims):
                raise RuntimeError("FFN profile count mismatch")
            active = []
            # Bound temporary NPU space even at the largest merge limit.
            batch = 256
            for start in range(0, len(claims), batch):
                end = start + batch
                packed = torch.stack(connector.ffn_profiles[start:end])
                rows = read_device_records(packed, claims[start:end])
                for i, row in enumerate(rows, start):
                    if row[0] != i + 1:
                        raise RuntimeError("FFN profile serial mismatch")
                    if claims[i][0][0]:
                        active.append(row)
                del packed
            if len(active) != len(sizes):
                raise RuntimeError("FFN profile count mismatch")
            (RUN / f"pipeline-F{RANK}.json").write_text(
                json.dumps(active, separators=(",", ":"))
            )
        snapshot = memory()
        if snapshot["free"] < int(os.environ["AFD_MARGIN_GIB"]) * GIB:
            raise RuntimeError(f"Insufficient F headroom {snapshot}")
        result = dict(
            rank=RANK,
            submissions=len(routes),
            claim_sizes=sizes,
            merge_limit=limit,
            source_order=connector.source_order,
            dispatch_rows_per_step=connector.dispatch_rows_per_step,
            combine_rows_per_step=connector.combine_rows_per_step,
            combine_inflight_groups=connector.combine_inflight_groups,
            dispatch_mesh_aivs=connector.dispatch_mesh_aivs,
            combine_p1_aivs=connector.combine_p1_aivs,
            dispatch_p1_aivs=connector.dispatch_p1_aivs,
            combine_mesh_aivs=connector.combine_mesh_aivs,
            dispatch_dedup=connector.dispatch_dedup,
            send_bucket=connector.send_bucket,
            early_reduce=connector.early_reduce,
            combine_compress=connector.combine_compress,
            dispatch_transport=connector.dispatch_transport,
            combine_transport=connector.combine_transport,
            idle_polls=idle,
            close_polls=len(receipts) - idle - len(routes),
            memory=snapshot,
            per_task=routes,
            receipts=receipts,
        )
    save(RUN / f"{role}{RANK}.json", result)
    dist.destroy_process_group()


def smoke_exchange(connector):
    """Check both layer-zero slots before the first model forward."""
    connector.store.wait([f"serving/{i}" for i in range(A_RANKS)])
    torch.manual_seed(20261219 + RANK)
    x = torch.randn(128, HIDDEN, device="npu", dtype=torch.bfloat16)
    ids = (
        torch.arange(len(x) * TOP_K, device="npu", dtype=torch.int32).reshape(
            len(x), TOP_K
        )
        % EXPERTS
    )
    scores = torch.full_like(ids, 0.25, dtype=torch.float32)
    # Exercise both outstanding slots without a vLLM engine. Reverse the
    # receive order so a shared window or a swapped ticket fails smoke.
    for stage, data in enumerate((x, -x)):
        connector.send_attn_output(
            data,
            AFDTransferContext(AFDTransferMetadata(0, stage, [len(x)])),
            topk_ids=ids,
            topk_weights=scores,
        )
    torch.npu.synchronize()
    connector.store.set(f"smoke_ready/{RANK}", "1")
    other = connector.recv_ffn_output(ubatch_idx=1)
    second = connector.recv_ffn_output(ubatch_idx=0)
    # Compare the forced full-width claims to isolated single-ticket
    # executions on the same weights. Keep barriers out of real forwards.
    torch.npu.synchronize()
    connector.store.set(f"smoke_received/{RANK}", "1")
    connector.store.wait([f"smoke_received/{i}" for i in range(A_RANKS)])
    if RANK:
        connector.store.wait([f"smoke_reference/{RANK - 1}"])
    first = connector.exchange(0, x, ids, scores)
    reference = connector.exchange(0, -x, ids, scores)
    torch.npu.synchronize()
    connector.store.set(f"smoke_reference/{RANK}", "1")
    if (
        not torch.isfinite(first).all()
        or not first.abs().max()
        or not torch.equal(first, second)
        or not torch.equal(other, reference)
        or torch.equal(first, other)
    ):
        raise RuntimeError("Repeated 128-row exchange failed")
    # Do not let a dummy forward enter the reference-only claims.
    connector.store.wait([f"smoke_reference/{i}" for i in range(A_RANKS)])
    return dict(
        rank=RANK,
        repeat=True,
        shape=list(first.shape),
        sent=connector.dispatched,
        received=connector.combined,
    )
