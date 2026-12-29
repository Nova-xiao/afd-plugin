"""Single-launch 128..65536 rows per source. Record per-rank device times."""

import argparse
import importlib
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import ipc_trace
import torch
import torch.distributed as dist
from compare import check, digest
from compare_equal import (
    CLAMP,
    DP,
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    LOCAL,
    SLOTS,
    TOPK,
    fill,
    fingerprint,
    packed,
    sync,
)
from measure_ready import HostFence, Ready, event
from port_flits import PortAudit

CAP = 65536
SAMPLE_ROWS = 512
TICKS = (2_000_000, 6_000_000)


def snapshot(y):
    # Retain every channel, stratified across the full batch, including the final row.
    n = y.shape[0]
    if n > SAMPLE_ROWS:
        a = y[:: n // SAMPLE_ROWS].contiguous().cpu()
        a[-1].copy_(y[-1].cpu())
    else:
        a = y.cpu()
    check(bool(torch.isfinite(a).all() and a.any()), "nonfinite or empty")
    return digest((a,))


def routed_half(routed, half):
    start = half * (LOCAL // 2)
    return tuple(tuple(t.narrow(0, start, LOCAL // 2) for t in pair) for pair in routed)


def repeats(args, rows):
    # Interleave both delays in each round. Larger shapes require less repetition.
    return args.pairs if rows <= 16384 else max(4, args.pairs // 2)


class SplitSweep(Ready):
    """For each A publication, time all the F claims, including every logical DP."""

    def __init__(self, dg, rank, cp):
        self.cp = cp
        self.groups = DP // cp
        self.rank = rank
        mesh = os.getenv("AFD_DG_DISPATCH_MESH_AIVS", "auto")
        with ipc_trace.window(
            paired=mesh != "auto",
            mesh_aivs=mesh,
            combine=os.getenv("AFD_DG_COMBINE_TRANSPORT", "mte"),
            cp=cp,
        ):
            buf = dg.AsyncMegaBuffer(
                dist.group.WORLD, attn_ranks_per_dp=cp, clamp=CLAMP
            )
        check(dg._C._async_dims[3] == CAP, "wrong test capacity")
        w = packed(dg, rank % DP, rank < DP)
        self.weights = fingerprint(w)
        buf.bind_weights([w])
        super().__init__(SimpleNamespace(buf=buf, dg=dg, attn=rank < DP), HostFence())
        self.claims = torch.empty(
            (SLOTS, self.groups, 5), device="npu", dtype=torch.int32
        )

    def issue(self, stage, index, diagnostic=False):
        if stage != "ffn":
            return super().issue(stage, index, diagnostic)
        for j in range(self.groups):
            self.post(self.claims[index, j] if diagnostic else None)

    def validate_group(self):
        if self.a:
            return [snapshot(y) for y in self.outputs]
        actual = sorted(self.claims.view(-1, 5).cpu().tolist())
        expected = sorted(
            [
                self.gens[i],
                d * SLOTS + i,
                0,
                self.cp * self.rows,
                self.rows * TOPK // self.groups,
            ]
            for d in range(self.groups)
            for i in range(SLOTS)
        )
        check(actual == expected, f"claim mismatch {actual} {expected}")
        return actual

    def compressed_rows(self, slots):
        # Read back the last validation pass only, outside all timed pairs.
        if self.rows < self.case.dg._C._async_combine_compress_min_tokens:
            return 0
        packed = 0
        for slot in range(slots):
            flags = self.ep.combine_flags(slot, self.rows).cpu()
            check(bool(((flags == 0) | (flags == 1)).all()), "invalid Combine flags")
            packed += int((flags == 0).sum())
        return packed

    def check_concurrent_recv(self):
        """Reverse both inputs so stale rows cannot match the preceding generation."""
        if self.a:
            expected = digest(tuple(reversed(self.outputs)))
            for slot, y in enumerate(self.outputs):
                views = tuple(x[: self.rows] for x in self.ep.inputs(slot))
                fill(views, self.rank, self.rows, SLOTS - 1 - slot)
                y.fill_(float("nan"))
        sync()
        self.advance(SLOTS)
        for stage in ("send", "recv") if self.a else ("ffn",):
            for slot in range(SLOTS):
                self.issue(stage, slot, True)
        sync()
        if self.a:
            check(digest(tuple(self.outputs)) == expected, "concurrent Recv mismatch")
        else:
            self.validate_group()

    def run_shape(self, args, n):
        self.rows = n
        self.outputs = []
        inputs = []
        if self.a:
            for slot in range(SLOTS):
                views = tuple(x[:n] for x in self.ep.inputs(slot))
                inputs.append(fill(views, self.rank, n, slot))
                self.outputs.append(
                    torch.full(
                        (n, HIDDEN), float("nan"), dtype=torch.bfloat16, device="npu"
                    )
                )
        # Include diagnostics and warmup in the same specialization. Read back
        # once per shape after the last validation, retaining timed pairs only.
        per_pair = SLOTS * self.groups
        warm = (1 + args.warmup) * per_pair
        timed = args.rounds * repeats(args, n) * per_pair
        compress = getattr(self.case.buf, "combine_compress", False)
        concurrent = getattr(self.case.buf, "early_reduce", False) or compress
        self.reserve_pipeline(warm + timed + per_pair * (2 if concurrent else 1))
        sync()
        self.staged(SLOTS, TICKS[0], True)
        initial = self.validate_group()
        sync()
        for _ in range(args.warmup):
            self.staged(SLOTS, TICKS[0])
        rounds = []
        for r in range(args.rounds):
            series = []
            for p in range(repeats(args, n)):
                ticks = TICKS[(p + r) % 2]
                series.append(dict(ticks=ticks, **self.staged(SLOTS, ticks)))
            rounds.append(series)
        if self.a:
            for y in self.outputs:
                y.fill_(float("nan"))
        sync()
        self.staged(SLOTS, TICKS[1], True)
        final = self.validate_group()
        if self.a:
            check(initial == final, "outputs changed")
        result = dict(inputs=inputs, initial=initial, final=final, rounds=rounds)
        if compress and self.a:
            result["packed_rows"] = self.compressed_rows(SLOTS)
            result["full_outputs"] = [digest((y,)) for y in self.outputs]
        if concurrent:
            self.check_concurrent_recv()
            result["concurrent_recv_checked"] = True
        if self.pipeline is not None:
            result["ffn_pipeline"] = self.read_pipeline()[warm : warm + timed]
        return result


class FanoutSweep(SplitSweep):
    """Publish A0 once, then let all four owners consume it in disjoint waves."""

    def one(self, width, index):
        self.advance(1)
        if self.rank == 0:
            self.issue("send", 0)
            torch.npu.synchronize()
        self.host.wait()
        # Every F still runs once. Rotate partners across all three pairings.
        order = [0, 1 + index % 3, 1 + (index + 1) % 3, 1 + (index + 2) % 3]
        wave = -1 if self.a else order.index(self.rank - DP) // width
        sample = dict(active_f=width, wave=wave, generation=self.gens[0])
        for group in range(DP // width):
            if group == wave:
                before = time.monotonic_ns()
                self.start.record()
                self.sleep(TICKS[index % 2])
                self.marks[0].record()
                self.post(self.receipts[0])
                self.marks[1].record()
                submitted = time.monotonic_ns()
                self.marks[1].synchronize()
                done = time.monotonic_ns()
                sample.update(
                    before=before,
                    submitted=submitted,
                    done=done,
                    sleep_ms=self.start.elapsed_time(self.marks[0]),
                    ms=self.marks[0].elapsed_time(self.marks[1]),
                )
            self.host.wait()
        if self.rank == 0:
            self.issue("recv", 0)
            torch.npu.synchronize()
        if not self.a:
            sample["receipt"] = self.receipts[0].cpu().tolist()
            expected = [self.gens[0], 0, 0, self.rows, self.rows * TOPK // DP]
            check(sample["receipt"] == expected, f"wrong A0 claim: {sample}")
        self.host.wait()
        return sample

    def run_shape(self, args, n):
        self.rows = n
        result = {}
        if self.rank == 0:
            views = tuple(t[:n] for t in self.ep.inputs(0))
            result["input"] = fill(views, 0, n, 0)
            if self.case.buf.dispatch_dedup and self.case.buf.ffn_profile == 2:
                # Derive the reference from the actual A0 input outside timing.
                ids = views[2].cpu().view(n, TOPK)
                result["expected_dedup"] = []
                for owner in range(DP):
                    hits = ((ids >= 0) & (ids // LOCAL == owner)).sum(dim=1)
                    result["expected_dedup"].append(
                        dict(
                            cached_tokens=int((hits > 1).sum()),
                            saved_reads=int((hits - 1).clamp_min(0).sum()),
                        )
                    )
            self.outputs = [
                torch.empty((n, HIDDEN), device="npu", dtype=torch.bfloat16)
            ]
        widths = args.active_f
        self.reserve_pipeline(len(widths) * (args.warmup + args.rounds * args.pairs))
        sync()
        for i in range(args.warmup):
            for width in widths:
                self.one(width, i)
        if self.rank == 0:
            result["reference"] = digest(tuple(self.outputs))
            snapshot(self.outputs[0])
        samples = []
        for i in range(args.rounds * args.pairs):
            # Interleave widths to limit clock and temperature drift.
            start = i % len(widths)
            for width in widths[start:] + widths[:start]:
                if self.rank == 0 and i == args.rounds * args.pairs - 1:
                    self.outputs[0].fill_(float("nan"))
                sample = self.one(width, i)
                sample["round"] = i // args.pairs
                samples.append(sample)
                if self.rank == 0 and i == args.rounds * args.pairs - 1:
                    check(
                        digest(tuple(self.outputs)) == result["reference"],
                        "A0 output changed",
                    )
        if self.pipeline is not None:
            records = self.read_pipeline()[args.warmup * len(widths) :]
            for sample, record in zip(samples, records, strict=True):
                sample["profile"] = record
        if self.rank == 0 and getattr(self.case.buf, "combine_compress", False):
            result["packed_rows"] = self.compressed_rows(1)
        result["samples"] = samples
        return result


class ImageSweep:
    def __init__(self, dg, rank, world):
        self.dg = dg
        self.rank = rank
        self.world = world
        self.buf = dg.SymmBuffer(
            dist.group.WORLD,
            EXPERTS,
            CAP,
            TOPK,
            HIDDEN,
            INTERMEDIATE,
            num_shared_experts=1,
        )
        self.shared = packed(dg, rank % DP, True)
        owner = rank * DP // world
        self.w = packed(dg, owner, False)
        halves = [fingerprint(routed_half(self.w, h)) for h in (0, 1)]
        if world != DP:
            self.w = routed_half(self.w, rank % 2)
        self.weights = dict(
            shared=fingerprint(self.shared), routed=fingerprint(self.w), halves=halves
        )
        self.sleep = dg._C.npu_sleep
        self.sleep(0)
        self.marks = [event() for _ in range(SLOTS + 2)]
        for m in self.marks:
            m.record()
        sync()

    def issue(self, stats=None):
        self.dg.fp8_fp4_mega_moe(
            self.y,
            *self.w,
            self.buf,
            shared_l1_weights=self.shared[0],
            shared_l2_weights=self.shared[1],
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=CLAMP,
        )

    def pair(self, ticks):
        # Sync all native ranks before the delay. Keep internal waits inside the kernel.
        sync()
        before = time.monotonic_ns()
        self.marks[0].record()
        self.sleep(ticks)
        self.marks[1].record()
        for i in range(SLOTS):
            self.issue()
            self.marks[i + 2].record()
        submitted = time.monotonic_ns()
        self.marks[-1].synchronize()
        return dict(
            ticks=ticks,
            native=dict(
                before=before,
                submitted=submitted,
                done=time.monotonic_ns(),
                sleep_ms=self.marks[0].elapsed_time(self.marks[1]),
                ms=[
                    self.marks[i + 1].elapsed_time(self.marks[i + 2])
                    for i in range(SLOTS)
                ],
            ),
        )

    def run_shape(self, args, n):
        inputs = {}
        outputs = {}
        full_outputs = {}
        counters = {}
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
        slots = [1, 0] if self.world == DP else [self.rank // DP]
        for i in slots:
            inputs[i] = fill(views, self.rank % DP, n, i)
            stats = torch.zeros(EXPERTS // self.world, device="npu", dtype=torch.int32)
            self.y.fill_(float("nan"))
            sync()
            self.issue(stats)
            outputs[i] = snapshot(self.y)
            if self.world == DP and os.environ.get("AFD_DG_COMBINE_COMPRESS") == "1":
                full_outputs[i] = digest((self.y,))
            counters[i] = stats.cpu().tolist()
            check(
                all(c == n * self.world * TOPK // EXPERTS for c in counters[i]),
                "wrong native routes",
            )
        sync()
        for _ in range(args.warmup * SLOTS):
            self.issue()
        rounds = []
        control = []
        for r in range(args.rounds):
            count = repeats(args, n)
            marks = [event() for _ in range(SLOTS * count + 1)]
            for m in marks:
                m.record()
            sync()
            marks[0].record()
            for m in marks[1:]:
                self.issue()
                m.record()
            marks[-1].synchronize()
            control.append(
                [m.elapsed_time(k) for m, k in zip(marks[:-1], marks[1:], strict=True)]
            )
            rounds.append([self.pair(TICKS[(p + r) % 2]) for p in range(count)])
        check(snapshot(self.y) == outputs[slots[-1]], "native changed")
        return dict(
            inputs=inputs,
            outputs=outputs,
            full_outputs=full_outputs,
            counters=counters,
            rounds=rounds,
            control=control,
        )


def run(args):
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    nproc = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(rank)
    native = args.mode.startswith("ep")
    wanted = int(args.mode[2:]) if native else 2 * DP
    check(nproc == wanted, "rank count")
    # Keep EP4 on the image as an independent bitwise reference.
    urma = (
        args.mode == "ep8" and os.environ.get("NATIVE_DG_COMBINE_TRANSPORT") == "urma"
    )
    if not native or urma:
        sys.path.insert(0, str(args.build))
    dg = importlib.import_module("deep_gemm" if native else "afd_deep_gemm")
    ext = Path(dg._C.__file__).resolve()
    if urma:
        bundled = importlib.import_module("afd_deep_gemm")
        from afd_deep_gemm.mega.native_urma import UrmaSymmBuffer

        ext = Path(bundled._C.__file__).resolve()
        dg = SimpleNamespace(
            _C=dg._C,  # Use the same device sleep as image EP8.
            SymmBuffer=UrmaSymmBuffer,
            transform_weights_for_mega_moe=dg.transform_weights_for_mega_moe,
            fp8_fp4_mega_moe=bundled.fp8_fp4_mega_moe,
        )
    if not native or urma:
        check(ext.parent == args.build / "afd_deep_gemm", "wrong extension")
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=240)
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        sync()
        if native:
            bench = ImageSweep(dg, rank, nproc)
        elif args.mode == "fanout":
            bench = FanoutSweep(dg, rank, 1)
        else:
            bench = SplitSweep(dg, rank, int(args.mode[2:]))
        send_bucket = not native and getattr(bench.case.buf, "send_bucket", False)
        early_reduce = not native and getattr(bench.case.buf, "early_reduce", False)
        combine_compress = not native and getattr(
            bench.case.buf, "combine_compress", False
        )
        report = dict(
            mode=args.mode,
            ffn_profile=not native and bench.case.buf.ffn_profile,
            source_order="native" if native else bench.case.buf.source_order,
            dispatch_rows_per_step=None
            if native
            else bench.case.buf.dispatch_rows_per_step,
            combine_rows_per_step=None
            if native
            else bench.case.buf.combine_rows_per_step,
            combine_inflight_groups=None
            if native
            else bench.case.buf.combine_inflight_groups,
            dispatch_mesh_aivs=None if native else bench.case.buf.dispatch_mesh_aivs,
            combine_p1_aivs=0 if native else bench.case.buf.combine_p1_aivs,
            dispatch_p1_aivs=0 if native else bench.case.buf.dispatch_p1_aivs,
            combine_mesh_aivs=0 if native else bench.case.buf.combine_mesh_aivs,
            dispatch_dedup=False if native else bench.case.buf.dispatch_dedup,
            send_bucket=send_bucket,
            early_reduce=early_reduce,
            combine_compress=combine_compress,
            send_bucket_min_tokens=dg._C._async_send_bucket_min_tokens
            if send_bucket
            else None,
            dispatch_transport="mte" if native else bench.case.buf.dispatch_transport,
            combine_transport=("urma" if urma else "mte")
            if native
            else bench.case.buf.combine_transport,
            rank=rank,
            extension=str(ext),
            weights=bench.weights,
            series={},
        )
        for n in args.rows:
            if rank == 0:
                print("BEGIN", args.mode, n, flush=True)
            audit = None
            if not native and os.getenv("AFD_DG_PORT_CHECK") == "1":
                sync()
                if rank >= DP:
                    audit = PortAudit(
                        args.run,
                        f"{args.mode}-{n}",
                        rank,
                        rank,
                        report["dispatch_mesh_aivs"],
                        "shape",
                        report["dispatch_transport"],
                        report["combine_transport"],
                        dispatch_p1=report["dispatch_p1_aivs"],
                        combine_mesh=report["combine_mesh_aivs"],
                        combine_p1=report["combine_p1_aivs"],
                    )
                    audit.start()
                sync()
            data = bench.run_shape(args, n)
            if audit:
                torch.npu.synchronize()
                audit.finish()
            if urma:
                check(bench.buf.handle.urma_launches > 0, "Missing EP8 URMA launches")
            report["series"][n] = data
            path = args.run / f"{args.mode}-{rank}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, separators=(",", ":")))
            tmp.replace(path)
            sync()
            if rank == 0:
                print("MEASURED", args.mode, n, flush=True)
        if native:
            bench.buf.destroy()
        else:
            bench.case.buf.finish()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("ep4", "ep8", "cp1", "cp2", "cp4", "fanout"))
    parser.add_argument("run", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--active-f", nargs="+", type=int, choices=(1, 2, 4))
    opts = parser.parse_args()
    if opts.rows is None:
        opts.rows = [16384] if opts.mode == "fanout" else [128 << i for i in range(10)]
    if opts.mode == "fanout":
        opts.active_f = opts.active_f or [1, 2, 4]
        check(len(set(opts.active_f)) == len(opts.active_f), "duplicate F count")
    elif opts.active_f:
        parser.error("--active-f requires BS_MODES=fanout")
    check(
        opts.rounds >= 3
        and opts.pairs >= 4
        and opts.pairs % 4 == 0
        and opts.warmup >= 1,
        "measurement counts",
    )
    check(
        all(
            0 < n <= CAP and n % 64 == 0 and (n <= SAMPLE_ROWS or n % SAMPLE_ROWS == 0)
            for n in opts.rows
        ),
        "shape",
    )
    run(opts)
