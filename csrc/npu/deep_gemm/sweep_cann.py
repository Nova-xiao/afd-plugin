"""One batch in flight on both backends, identical input codes after CANN Send."""

import argparse
import importlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from compare import check, digest, make_pair
from compare_equal import (
    CLAMP,
    DP,
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    LOCAL,
    TOPK,
    fill,
    fingerprint,
)
from measure_ready import HostFence, Ready
from sweep_bs import CAP, TICKS

WORLD = DP * 2
NAMES = ("cann", "dg")
SAMPLE = 512


def make_banks(dg, rank):
    from afd_plugin.model_executor.models.npu.deepseek_v41.flash_weights import (
        _pack_fp4,
    )

    shared = rank < DP
    leading = () if shared else (LOCAL,)
    seed = 24000 if shared else 20000 + rank - DP
    raw = [
        make_pair((*leading, 2 * INTERMEDIATE, HIDDEN), seed),
        make_pair((*leading, HIDDEN, INTERMEDIATE), seed + 1000),
    ]
    bank = ([], [], [], [])
    for i, (w, sf) in enumerate(raw):
        scale = sf.view(torch.uint8)
        scale.sub_(11 if shared else 8)
        scale = scale.reshape(*sf.shape, 2)
        bank[i].append(w if shared else _pack_fp4(w.view(torch.uint8)))
        bank[2 + i].append(scale.view(torch.float8_e8m0fnu) if shared else scale)
    transformed = dg.transform_weights_for_mega_moe(*raw)
    return bank, transformed


def dequantize(views):
    # Reconstitute the earlier random MXFP8 input in BF16 for the CANN ABI.
    x, sf = views[:2]
    parts = []
    for code, s in zip(x.split(4096), sf.split(4096), strict=True):
        factor = torch.exp2(s.view(torch.uint8).cpu().float() - 127)
        values = code.cpu().float().view(-1, HIDDEN // 32, 32) * factor.unsqueeze(2)
        parts.append(values.view(-1, HIDDEN).bfloat16())
    return torch.cat(parts).to(x.device)


def sample_output(y):
    n = y.shape[0]
    if n <= SAMPLE:
        sample = y.cpu()
    else:
        # Across the whole batch, avoid aliasing the 64-row routing period.
        ids = (
            torch.linspace(0, n - 1, SAMPLE, dtype=torch.float64)
            .round()
            .long()
            .to(y.device)
        )
        sample = y.index_select(0, ids).cpu()
    check(bool(torch.isfinite(sample).all() and sample.any()), "empty/nonfinite output")
    return sample


def compare(y, ref):
    a = y.flatten().double()
    b = ref.flatten().double()
    return dict(
        rel_l2=((a - b).norm() / b.norm()).item(),
        cos=(a @ b / (a.norm() * b.norm())).item(),
        max_abs=(a - b).abs().max().item(),
        rows=len(y),
    )


class Single(Ready):
    def __init__(self, dg, ops, group, rank, cp, store):
        self.rank = rank
        self.cp = cp
        self.groups = DP // cp
        self.ops = ops
        self.members = list(range(rank // cp * cp, rank // cp * cp + cp))
        self.seq = 0
        self.cann = ops.create_mega_split_buffer(
            group,
            DP,
            DP,
            EXPERTS,
            CAP,
            HIDDEN,
            INTERMEDIATE,
            TOPK,
            attn_ranks_per_dp=cp,
            shared_experts=1,
            activation_parameters=(CLAMP, 1.702, 1.0),
            combine_quant_mode=0,
            prefetch=False,
            startup_store=store,
        )
        self.bank, w = make_banks(dg, rank)
        self.weights = fingerprint(w)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        buf = dg.AsyncMegaBuffer(dist.group.WORLD, attn_ranks_per_dp=cp, clamp=CLAMP)
        check(dg._C._async_dims[3] == CAP, "wrong DG capacity")
        buf.bind_weights([w])
        super().__init__(SimpleNamespace(buf=buf, dg=dg, attn=rank < DP), HostFence())
        self.claims = torch.empty((self.groups, 5), device="npu", dtype=torch.int32)
        self.counts = []
        self.ticket = None
        self.cann_output = None

    def advance(self, width):
        check(width == 1, "only a single slot")
        if self.backend == "dg":
            super().advance(width)
        else:
            self.seq = self.ops.split_sequence(self.seq + 1)

    def issue(self, stage, index, diagnostic=False):
        if self.backend == "dg":
            if stage != "ffn":
                return super().issue(stage, index, diagnostic)
            for j in range(self.groups):
                self.serial += 1
                self.ep.ffn(self.serial, self.claims[j] if diagnostic else None)
        elif stage == "send":
            check(self.ticket is None, "outstanding batch")
            self.ticket = self.ops.atten_send(
                self.x,
                self.ids,
                self.prob,
                self.cann,
                self.members,
                self.seq,
                layer_index=0,
            )
        elif stage == "ffn":
            for _ in range(self.groups):
                self.counts.append(self.ops.mega_ffn(*self.bank, self.cann))
        else:
            self.cann_output = self.ops.atten_recv(self.ticket, self.cann, *self.bank)
            self.snapshot = (self.ticket.snapshot_data, self.ticket.snapshot_scales)
            self.ticket = None

    def sync_host(self):
        torch.npu.synchronize()
        self.host.wait()

    def checked(self, name):
        self.backend = name
        self.staged(1, TICKS[1], True)
        if self.a:
            return sample_output(
                self.cann_output if name == "cann" else self.outputs[0]
            )
        if name == "dg":
            actual = sorted(self.claims.cpu().tolist())
            wanted = sorted(
                [
                    self.gens[0],
                    2 * d,
                    0,
                    self.cp * self.rows,
                    self.rows * TOPK // self.groups,
                ]
                for d in range(self.groups)
            )
            check(actual == wanted, f"bad DG receipts {actual}")
            return actual
        return []

    def run_shape(self, args, n):
        self.rows = n
        self.counts = []
        result = {}
        if self.a:
            views = tuple(x[:n] for x in self.ep.inputs(0))
            result["source"] = fill(views, self.rank, n, 0)
            self.x = dequantize(views)
            self.ids = views[2].int().contiguous()
            self.prob = views[3].clone()
            self.outputs = [
                torch.empty((n, HIDDEN), device="npu", dtype=torch.bfloat16)
            ]
        self.sync_host()
        c = self.checked("cann")
        if self.a:
            # No requantization on the DG path. Transfer the exact bytes outside timing.
            for dst, src in zip(views[:2], self.snapshot, strict=True):
                target = dst.view(torch.uint8)
                check(src.shape == target.shape, "snapshot format")
                target.copy_(src)
            result["snapshot"] = digest(views)
        self.sync_host()
        d = self.checked("dg")
        if self.a:
            result["parity"] = compare(c, d)
        else:
            result["receipts"] = d
        self.sync_host()
        count = args.steps if n <= 16384 else args.steps // 2
        rounds = []
        for r in range(args.rounds):
            record = {}
            for name in NAMES if r % 2 == 0 else reversed(NAMES):
                self.backend = name
                for _ in range(args.warmup):
                    self.staged(1, TICKS[0])
                samples = []
                for j in range(count):
                    ticks = TICKS[(j + r) % 2]
                    samples.append(dict(ticks=ticks, **self.staged(1, ticks)))
                record[name] = samples
            rounds.append(record)
        result["rounds"] = rounds
        c2 = self.checked("cann")
        d2 = self.checked("dg")
        if self.a:
            result["parity_final"] = compare(c2, d2)
            result["repeat_cann"] = compare(c2, c)
            result["repeat_dg"] = compare(d2, d)
            check(
                all(
                    torch.equal(x.view(torch.uint8), s)
                    for x, s in zip(views[:2], self.snapshot, strict=True)
                ),
                "snapshot changed",
            )
        else:
            counts = torch.stack(self.counts).cpu()
            per_expert = n * TOPK // (LOCAL * self.groups)
            check(
                tuple(counts.shape)
                == ((2 + args.rounds * (args.warmup + count)) * self.groups, LOCAL),
                "missing F calls",
            )
            check(
                bool((counts == per_expert).all()),
                f"bad routes {counts.min()}..{counts.max()} vs {per_expert}",
            )
            result["counts"] = [len(counts), per_expert, counts.long().sum().item()]
            result["final_receipts"] = d2
        self.sync_host()
        return result


def run(args):
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    root = Path(os.environ["BS_BUILD"]).resolve()
    sys.path.insert(0, str(root))
    dg = importlib.import_module("afd_deep_gemm")
    ops = importlib.import_module("afd_plugin.connectors.npu.async_mega.mega_runtime")
    ext = Path(dg._C.__file__).resolve()
    plugin = Path(ops.__file__).resolve()
    check(ext.parent == root / "afd_deep_gemm", "wrong DG build")
    check(
        plugin.is_relative_to(Path(os.environ["CANN_AFD_ROOT"]).resolve()),
        "wrong CANN plugin",
    )
    timeout = timedelta(seconds=240)
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timeout
    )
    check(
        dist.get_world_size() == WORLD and dist.get_rank() == rank,
        "local 4A4F required",
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        torch.npu.synchronize()
        group = dist.new_group(list(range(WORLD)), backend="hccl", timeout=timeout)
        store = dist.PrefixStore(
            "cann-ready", dist.distributed_c10d._get_default_store()
        )
        bench = Single(dg, ops, group, rank, args.cp, store)
        report = dict(
            rank=rank,
            cp=args.cp,
            source_order=bench.case.buf.source_order,
            dispatch_rows_per_step=bench.case.buf.dispatch_rows_per_step,
            combine_rows_per_step=bench.case.buf.combine_rows_per_step,
            combine_inflight_groups=bench.case.buf.combine_inflight_groups,
            dispatch_mesh_aivs=bench.case.buf.dispatch_mesh_aivs,
            combine_p1_aivs=bench.case.buf.combine_p1_aivs,
            dispatch_p1_aivs=bench.case.buf.dispatch_p1_aivs,
            combine_mesh_aivs=bench.case.buf.combine_mesh_aivs,
            dispatch_dedup=bench.case.buf.dispatch_dedup,
            send_bucket=getattr(bench.case.buf, "send_bucket", False),
            early_reduce=getattr(bench.case.buf, "early_reduce", False),
            combine_compress=getattr(bench.case.buf, "combine_compress", False),
            dispatch_transport=bench.case.buf.dispatch_transport,
            combine_transport=bench.case.buf.combine_transport,
            weights=bench.weights,
            extension=str(ext),
            plugin=str(plugin),
            warmup=args.warmup,
            series={},
        )
        for n in args.rows:
            if rank == 0:
                print("BEGIN", args.cp, n, flush=True)
            data = bench.run_shape(args, n)
            report["series"][n] = data
            path = args.run / f"cp{args.cp}-{rank}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, separators=(",", ":")))
            tmp.replace(path)
            bench.sync_host()
            if rank == 0:
                print("VERIFIED", args.cp, n, data["parity"], flush=True)
        bench.case.buf.finish()
        bench.sync_host()
        bench.cann.destroy()
        dist.destroy_process_group(group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cp", type=int, choices=(1, 2, 4))
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[128 << i for i in range(10)]
    )
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=6)
    args = parser.parse_args()
    check(
        args.rounds >= 3
        and args.steps >= 8
        and args.steps % 4 == 0
        and args.warmup >= 1,
        "timing sizes",
    )
    check(all(128 <= n <= CAP and n & (n - 1) == 0 for n in args.rows), "invalid size")
    run(args)
