"""EP8 MegaMoE parity and kernel-only timing on deterministic synthetic data."""

import argparse
import hashlib
import importlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist

WORLD, EXPERTS, SHARED, TOPK = 8, 416, 1, 6
HIDDEN, INTERMEDIATE, CAPACITY = 5120, 2304, 4096
ROWS = (CAPACITY, 128)
BACKENDS = ("image", "fresh", "afd")
CLAMP = 7.0


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


def digest(tensors: tuple[torch.Tensor, ...]) -> str:
    value = hashlib.sha256()
    for t in tensors:
        value.update(t.contiguous().view(torch.uint8).cpu().numpy())
    return value.hexdigest()


def make_pair(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Same packed formats as DeepGEMM-Ascend tests/test_mega_moe.py.
    torch.npu.manual_seed(seed)
    if len(shape) == 3:
        data = torch.randint(
            -128, 128, (*shape[:-1], shape[-1] // 2), dtype=torch.int8, device="npu"
        )
    else:
        data = (torch.randn(shape, dtype=torch.bfloat16, device="npu") * 32).to(
            torch.float8_e4m3fn
        )
    scales = torch.randint(
        123, 131, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="npu"
    )
    return data, scales.view(torch.int16)


def make_weights(dg: ModuleType, rank: int) -> tuple:
    local = EXPERTS // WORLD
    routed = dg.transform_weights_for_mega_moe(
        make_pair((local, 2 * INTERMEDIATE, HIDDEN), 20000 + rank),
        make_pair((local, HIDDEN, INTERMEDIATE), 21000 + rank),
    )
    shared = dg.transform_weights_for_mega_moe(
        make_pair((2 * INTERMEDIATE, HIDDEN), 24000),
        make_pair((HIDDEN, INTERMEDIATE), 25000),
    )
    return (*routed, *shared)


def inputs(buf: Any, rank: int, rows: int) -> tuple[str, torch.Tensor]:
    # Cycle over one fixed permutation, balanced across the entire EP group.
    route = torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(23000))
    ids = route[torch.arange(WORLD * rows * TOPK) % EXPERTS].view(WORLD, rows, TOPK)
    expected = torch.bincount(ids.flatten(), minlength=EXPERTS).view(WORLD, -1)[rank]
    scores = torch.randn(
        rows, TOPK, generator=torch.Generator().manual_seed(24000 + rank)
    )
    x, sf = make_pair((rows, HIDDEN), 22000 + rank)
    tensors = (
        buf.x[:rows],
        buf.x_sf[:rows],
        buf.topk_idx[:rows],
        buf.topk_weights[:rows],
    )
    for dst, src in zip(tensors, (x, sf, ids[rank], scores.softmax(-1)), strict=True):
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
    return digest(tensors), expected


def measure(
    args: argparse.Namespace,
    rank: int,
    dg: ModuleType,
    buf: Any,
    weights: tuple,
    rows: int,
) -> dict:
    inputs_sha, expected = inputs(buf, rank, rows)
    y = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, device="npu")
    counts = torch.zeros(EXPERTS // WORLD, dtype=torch.int32, device="npu")

    def invoke(stats: torch.Tensor | None = None) -> None:
        dg.fp8_fp4_mega_moe(
            y,
            weights[0],
            weights[1],
            buf,
            shared_l1_weights=weights[2],
            shared_l2_weights=weights[3],
            activation_clamp=CLAMP,
            cumulative_local_expert_recv_stats=stats,
        )

    dist.barrier()
    invoke(counts)
    actual = y.cpu()
    check(
        torch.equal(counts.cpu().long(), expected),
        f"rank {rank} incorrect receive counts",
    )
    check(
        bool(torch.isfinite(actual).all() and actual.any()),
        f"rank {rank} invalid values",
    )
    ref_path = args.tmp / f"{rank}-{rows}.pt"
    if args.backend == "image":
        torch.save(actual, ref_path)
    ref = torch.load(ref_path, map_location="cpu", weights_only=True)
    delta = actual.float() - ref.float()
    diff = int((actual.view(torch.int16) != ref.view(torch.int16)).sum())
    result = {
        "input_sha256": inputs_sha,
        "routes": int(expected.sum()),
        "different": diff,
        "max_abs": float(delta.abs().max()),
        "rel_l2": float(delta.norm() / ref.float().norm()),
    }
    events = [torch.npu.Event(enable_timing=True) for _ in range(args.steps + 1)]
    for _ in range(args.warmup):
        invoke()
    torch.npu.synchronize()
    dist.barrier()
    events[0].record()
    for event in events[1:]:
        invoke()
        event.record()
    torch.npu.synchronize()
    result["ms"] = [
        a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)
    ]
    check(
        all(math.isfinite(x) and x > 0 for x in result["ms"]),
        "Invalid NPU event timing",
    )
    check(
        torch.equal(y.cpu().view(torch.int16), actual.view(torch.int16)),
        "Non-repeatable output",
    )
    return result


def worker(args: argparse.Namespace) -> None:
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"]) == WORLD and int(os.environ["RANK"]) == rank,
        "Need one EP8 host",
    )
    torch.npu.set_device(rank)
    local = args.backend == "afd"
    dg = importlib.import_module("afd_deep_gemm" if local else "deep_gemm")
    extension = Path(dg._C.__file__).resolve()
    check(
        extension.is_relative_to(Path(__file__).resolve().parent) == local,
        str(extension),
    )
    check(
        ("deep_gemm._C" if local else "afd_deep_gemm._C") not in sys.modules,
        "Mixed module imports",
    )
    dist.init_process_group("hccl", device_id=torch.device("npu", rank))
    try:
        group = dist.group.WORLD
        dist.all_reduce(torch.ones(1, device="npu"))
        torch.npu.synchronize()
        buf = dg.SymmBuffer(
            group,
            EXPERTS,
            CAPACITY,
            TOPK,
            HIDDEN,
            INTERMEDIATE,
            num_shared_experts=SHARED,
        )
        weights = make_weights(dg, rank)
        report = {
            "rank": rank,
            "version": dg.__version__,
            "extension": str(extension),
            "weights_sha256": digest(tuple(t for pair in weights for t in pair)),
            "bytes": buf.num_bytes,
            "cases": {},
        }
        for rows in ROWS:
            report["cases"][str(rows)] = measure(args, rank, dg, buf, weights, rows)
            if rank == 0:
                print("MEASURED", args.backend, rows, flush=True)
        (args.run / f"{args.backend}-{rank}.json").write_text(json.dumps(report))
        dist.barrier()
        torch.npu.synchronize()
        buf.destroy()
    finally:
        dist.destroy_process_group()


def summary(args: argparse.Namespace) -> None:
    reports = {
        name: [
            json.loads((args.run / f"{name}-{i}.json").read_text())
            for i in range(WORLD)
        ]
        for name in BACKENDS
    }
    result = {"warmup": args.warmup, "steps": args.steps, "kernels": {}, "cases": {}}
    passed = True
    for name, ranks in reports.items():
        entries = list((args.run / name / "cache").glob("mega_moe.*"))
        check(len(entries) == 1, f"{name} expected one specialization, got {entries}")
        entry = entries[0]
        meta = json.loads((entry / "meta.json").read_text())
        for i, report in enumerate(ranks):
            check(report["rank"] == i, "Rank mismatch")
            for key in ("bytes", "weights_sha256"):
                check(
                    report[key] == reports["image"][i][key],
                    f"{name} {i} mismatch {key}",
                )
            check(
                report["extension"] == ranks[0]["extension"], "Inconsistent extension"
            )
        kernel = {
            "version": ranks[0]["version"],
            "extension": ranks[0]["extension"],
            "key": entry.name,
            "sha256": hashlib.sha256((entry / "kernel.o").read_bytes()).hexdigest(),
            "source": (entry / "kernel.asc").read_text(),
            "flags": meta["compiler_options"],
        }
        result["kernels"][name] = kernel
        for key in ("source", "flags"):
            check(
                kernel[key] == result["kernels"]["image"][key],
                f"JIT mismatch {name} {key}",
            )
        print("KERNEL", name, kernel["key"], kernel["sha256"][:16], kernel["extension"])
    for rows in ROWS:
        key = str(rows)
        by_backend = result["cases"][key] = {}
        for name in BACKENDS:
            case = [r["cases"][key] for r in reports[name]]
            for i, c in enumerate(case):
                check(
                    c["input_sha256"]
                    == reports["image"][i]["cases"][key]["input_sha256"],
                    "Input mismatch",
                )
                check(len(c["ms"]) == args.steps, "Missing samples")
            check(
                sum(c["routes"] for c in case) == WORLD * TOPK * rows, "Missing routes"
            )
            times = [max(t) for t in zip(*(c["ms"] for c in case), strict=True)]
            mismatches = sum(c["different"] for c in case)
            passed &= mismatches == 0
            mean = statistics.mean(times)
            metrics = {
                "different": mismatches,
                "max_abs": max(c["max_abs"] for c in case),
                "rel_l2_max": max(c["rel_l2"] for c in case),
                "mean_ms": mean,
                "p50_ms": statistics.median(times),
                "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
                "tokens_s": rows * WORLD * 1000 / mean,
            }
            by_backend[name] = metrics
            metrics["mean_vs_image_pct"] = (
                mean / by_backend["image"]["mean_ms"] - 1
            ) * 100
            print("EP8", rows, name, json.dumps(metrics))
    result["bitwise_match"] = passed
    (args.run / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    check(passed, "BF16 output differs from image, inspect summary.json")
    print("PASS EP8 packed inputs, expert counts and output bits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=(*BACKENDS, "summary"))
    parser.add_argument("run", type=Path)
    parser.add_argument("tmp", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    options = parser.parse_args()
    check(
        options.steps > 0 and options.warmup > 0, "Expected positive steps and warmup"
    )
    if options.backend == "summary":
        summary(options)
    else:
        worker(options)
