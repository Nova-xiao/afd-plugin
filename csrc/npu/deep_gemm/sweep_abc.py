"""Measure three synchronous DG reductions on the same buffers in a rotating order."""

import argparse
import hashlib
import importlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from build_abc import VARIANTS
from compare import check
from compare_equal import DP, EXPERTS, HIDDEN, INTERMEDIATE, SLOTS, TOPK, fill, sync
from measure_ready import event
from sweep_bs import CAP, TICKS, ImageSweep, repeats, snapshot


def select(dg, v):
    dg._C._abc(VARIANTS.index(v))


def verify_cache(root, dg, world):
    manifest = json.loads((root / "abc.json").read_text())
    stamps = {}
    for v in VARIANTS:
        select(dg, v)
        entry = dg.precompile(
            world, EXPERTS, CAP, TOPK, HIDDEN, INTERMEDIATE, 1, arch=3510
        )
        obj = entry / "kernel.o"
        expect = manifest[f"{world}{v}"]
        check(
            entry.name == expect["kernel"]
            and hashlib.sha256(obj.read_bytes()).hexdigest() == expect["sha256"],
            "JIT mismatch",
        )
        stamps[entry.name] = obj.stat().st_mtime_ns
    check(len(stamps) == 3, "duplicate kernel")
    return stamps


def equal(a, b):
    check(torch.equal(a.view(torch.int16), b.view(torch.int16)), "BF16 output mismatch")


class ABCSweep(ImageSweep):
    def __init__(self, dg, image, rank, world):
        # Only use the image library for the same device delay as the last sweep.
        bench = SimpleNamespace(
            _C=image._C,
            SymmBuffer=dg.SymmBuffer,
            transform_weights_for_mega_moe=dg.transform_weights_for_mega_moe,
            fp8_fp4_mega_moe=dg.fp8_fp4_mega_moe,
        )
        super().__init__(bench, rank, world)
        self.library = dg

    def prepare(self, n):
        self.y = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device="npu")
        views = tuple(
            x[:n]
            for x in (
                self.buf.x,
                self.buf.x_sf,
                self.buf.topk_idx,
                self.buf.topk_weights,
            )
        )
        inputs = {}
        outputs = {}
        slots = [1, 0] if self.world == DP else [self.rank // DP]
        counters = {v: {} for v in VARIANTS}
        for i in slots:
            inputs[i] = fill(views, self.rank % DP, n, i)
            for v in VARIANTS:
                select(self.library, v)
                stats = torch.zeros(
                    EXPERTS // self.world, device="npu", dtype=torch.int32
                )
                self.y.fill_(float("nan"))
                sync()
                self.issue(stats)
                counters[v][i] = stats.cpu().tolist()
                check(
                    all(c == n * self.world * TOPK // EXPERTS for c in counters[v][i]),
                    "expert counts",
                )
                if v == "A":
                    ref = self.y.clone()
                    outputs[i] = snapshot(ref)
                else:
                    equal(self.y, ref)
        return ref, dict(inputs=inputs, outputs=outputs, counters=counters, rounds=[])

    def measure(self, args, n, variant, round_id, ref):
        select(self.library, variant)
        count = repeats(args, n)
        marks = [event() for _ in range(SLOTS * count + 1)]
        for mark in marks:
            mark.record()
        sync()
        for _ in range(args.warmup * SLOTS):
            self.issue()
        sync()
        marks[0].record()
        for mark in marks[1:]:
            self.issue()
            mark.record()
        marks[-1].synchronize()
        control = [
            m.elapsed_time(k) for m, k in zip(marks[:-1], marks[1:], strict=True)
        ]
        equal(self.y, ref)
        tests = [self.pair(TICKS[(p + round_id) % 2]) for p in range(count)]
        equal(self.y, ref)
        return dict(control=control, pairs=tests)

    def shape(self, args, n):
        ref, data = self.prepare(n)
        for r in range(args.rounds):
            order = VARIANTS if (r // len(VARIANTS)) % 2 == 0 else VARIANTS[::-1]
            shift = r % len(VARIANTS)
            order = order[shift:] + order[:shift]
            data["rounds"].append({v: self.measure(args, n, v, r, ref) for v in order})
        return data


def run(args):
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    check(world in (4, 8) and rank == int(os.environ["RANK"]), "local EP4 or EP8")
    torch.npu.set_device(rank)
    sys.path.insert(0, str(args.root))
    dg = importlib.import_module("afd_deep_gemm")
    image = importlib.import_module("deep_gemm")
    ext = Path(dg._C.__file__).resolve()
    check(ext.parent == args.root / "afd_deep_gemm", "wrong build")
    stamps = verify_cache(args.root, dg, world)
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=240)
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        sync()
        bench = ABCSweep(dg, image, rank, world)
        report = dict(
            world=world,
            rank=rank,
            weights=bench.weights,
            extension=str(ext),
            jit=stamps,
            series={},
        )
        for n in args.rows:
            if rank == 0:
                print("BEGIN", world, n, flush=True)
            report["series"][n] = bench.shape(args, n)
            path = args.run / f"ep{world}-{rank}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, separators=(",", ":")))
            tmp.replace(path)
            sync()
            if rank == 0:
                print("VERIFIED", world, n, flush=True)
        bench.buf.destroy()
        check(stamps == verify_cache(args.root, dg, world), "JIT changed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[128 << i for i in range(10)]
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    check(
        args.rounds >= 3
        and args.rounds % 3 == 0
        and args.warmup > 0
        and args.pairs >= 8
        and args.pairs % 4 == 0,
        "unbalanced sweep",
    )
    check(all(128 <= n <= CAP and n & (n - 1) == 0 for n in args.rows), "shape")
    run(args)
