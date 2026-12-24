# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Device-independent acceptance checks for Flash offline execution."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import median

GIB = 1 << 30
PROMPT = 4096
# Flash 1017 C1 needs 2048 candidate blocks of 8 tokens even for 4K prompts.
MAX_MODEL_LEN = 16384
A_RANKS = 4
DG_MERGE_CAPACITY = 2 * A_RANKS
TOTAL_CARDS = 8
MIN_STEPS = 100
REPLAY_WINDOW = 128
CUT = 20
LAYERS = 40
TOP_K = 6
ASYNC_DEPTH = 2


@dataclass(frozen=True)
class FlashWorkload:
    """One common allocation and fixed, independently scheduled DP loads."""

    mbt: int
    lengths: tuple[int, ...]
    batches: tuple[int, ...]

    @property
    def slots(self) -> int:
        return ASYNC_DEPTH * max(self.batches)

    @classmethod
    def parse(cls, env: Mapping[str, str], *, native: bool) -> FlashWorkload:
        width = TOTAL_CARDS if native else A_RANKS
        key = "NATIVE_MBT" if native else "AFD_MBT"
        mbt = int(env.get(key, str(PROMPT * (TOTAL_CARDS // width))))

        def vector(name: str, default: int) -> tuple[int, ...]:
            raw = env.get(name, "")
            if not raw:
                return (default,) * width
            try:
                values = tuple(int(x) for x in raw.split(","))
            except ValueError as exc:
                raise ValueError(
                    f"{name} expects {width} comma-separated integers"
                ) from exc
            if len(values) != width or min(values) <= 0:
                raise ValueError(f"{name} expects {width} positive integers")
            return values

        lengths = vector("DP_INPUT_LENS", int(env.get("INPUT_LEN", str(PROMPT))))
        # Half a 128-row block still covers a full forced routing cycle
        # (64 rows x top-6 = 384 experts), including odd batch splits.
        if any(
            n < REPLAY_WINDOW or n % REPLAY_WINDOW or n >= MAX_MODEL_LEN
            for n in lengths
        ):
            raise ValueError(
                f"INPUT_LEN and DP_INPUT_LENS must be positive multiples "
                f"of {REPLAY_WINDOW} below {MAX_MODEL_LEN}"
            )
        if mbt < max(lengths):
            raise ValueError(f"{key} must fit the longest prompt")
        # Shorter ranks must not silently fill their budget with more requests.
        batches = vector("DP_BATCH_SIZES", mbt // max(lengths))
        for rank, (n, batch) in enumerate(zip(lengths, batches, strict=True)):
            if n * batch > mbt:
                raise ValueError(
                    f"DP {rank} needs {n * batch} tokens, exceeding {key}={mbt}"
                )
        if ASYNC_DEPTH * max(batches) > mbt:
            raise ValueError(f"{key} cannot accommodate the request slots")
        return cls(mbt, lengths, batches)


def check_flashmla_workspace(indices, kv, stage: int) -> None:
    """Check the actual dense views passed to FlashMLA without reading NPU data."""
    if (
        not indices.is_contiguous()
        or not kv.is_contiguous()
        or indices.device != kv.device
    ):
        raise RuntimeError(f"Unexpected FlashMLA workspace layout at stage {stage}")
    i, k = indices.data_ptr(), kv.data_ptr()
    overlap = min(i + indices.nbytes, k + kv.nbytes) - max(i, k)
    if overlap > 0:
        raise RuntimeError(
            f"FlashMLA stage {stage} indices and KV overlap by {overlap} bytes "
            f"(indices={tuple(indices.shape)}, kv={tuple(kv.shape)})"
        )


def physical_budget(samples, initial, margin):
    """Exclude resident KV once. Never subtract KV from a pre-KV peak."""
    if len(samples) != A_RANKS or margin <= 0 or initial <= 0:
        raise ValueError("Incomplete A memory calibration")
    caps = []
    for row in samples:
        kv = row["physical_kv"]
        if not 0 < kv <= row["resident_peak"] <= row["total"]:
            raise ValueError(f"Invalid physical memory sample {row}")
        non_kv = max(row["cold_peak"], row["resident_peak"] - kv)
        caps.append(row["limit"] - margin - non_kv)
    budget = min(caps)
    if budget < initial:
        raise RuntimeError(f"No verified KV margin, caps={caps}")
    return budget


def verify_stages(trace, lengths, *, parent_lengths):
    """Compare actual A->F launches to intersections in parent coordinates."""
    if not lengths or sorted(parent_lengths) != sorted(lengths):
        raise RuntimeError(
            f"DBO parent lengths {parent_lengths} differ from requests {lengths}"
        )
    total = sum(parent_lengths)
    split = total // 2
    rows = [split, total - split]
    tails = []
    for lo, hi in ((0, split), (split, total)):
        end = 0
        kept = 0
        for length in parent_lengths:
            end += length
            kept += max(0, min(end, hi) - max(lo, end - min(REPLAY_WINDOW, length)))
        tails.append(kept)
    for stage in (0, 1):
        expected = [
            (layer, rows[stage] if layer < CUT else tails[stage])
            for layer in range(LAYERS)
            if layer < CUT or tails[stage]
        ]
        actual = [(layer, n) for layer, s, n in trace if s == stage]
        if expected != actual:
            raise RuntimeError(
                f"DBO stage {stage} parent={parent_lengths}, tails={tails}, "
                f"expected {expected}, got {actual}"
            )
    if len(trace) != sum(LAYERS if t else CUT for t in tails):
        raise RuntimeError("Unknown stage or duplicate task")
    return dict(
        lengths=lengths,
        parent_lengths=parent_lengths,
        rows=rows,
        tails=tails,
        tickets=len(trace),
    )


def throughput(reports, width):
    """Use a common clock on one host. Only count completed requests."""
    if len(reports) != width or {r["rank"] for r in reports} != set(range(width)):
        raise ValueError("Incomplete or duplicate DP reports")
    blocks = [row["steady"] for row in reports]
    lo = max(b["completed_ns"][0] for b in blocks)
    hi = min(b["completed_ns"][-1] for b in blocks)
    if hi <= lo:
        raise ValueError("DP measurement windows do not overlap")
    counts = [sum(lo < t <= hi for t in b["completed_ns"]) for b in blocks]
    lengths = [b["input_len"] for b in blocks]
    for b, count, length in zip(blocks, counts, lengths, strict=True):
        per_step = b["batch_size"]
        batches = [f["tokens"] for f in b["calls"] if f["tokens"]]
        if (
            not batches
            or any(n != length * per_step for n in batches)
            or sum(batches) != len(b["completed_ns"]) * length
        ):
            raise RuntimeError("Missing requests or underfilled steady batches")
        if count < MIN_STEPS * per_step:
            raise RuntimeError(f"Insufficient overlap {counts}, increase AFD_STEPS")
    wall = (max(b["end_ns"] for b in blocks) - min(b["start_ns"] for b in blocks)) / 1e9
    tokens = [n * length for n, length in zip(counts, lengths, strict=True)]
    total = sum(len(b["completed_ns"]) * b["input_len"] for b in blocks)
    tps = sum(tokens) * 1e9 / (hi - lo)
    return dict(
        common_ns=[lo, hi],
        completed=counts,
        completed_tokens=sum(tokens),
        dp_completed_tokens=tokens,
        input_tps=tps,
        per_card=tps / TOTAL_CARDS,
        including_drain_tps=total / wall,
        tails_ms=[(b["end_ns"] - b["completed_ns"][-1]) / 1e6 for b in blocks],
        dp_latency=[latencies(b["calls"]) for b in blocks],
    )


def layer_intervals(forward_ms, marks, children):
    """Partition one parent forward on the common compute stream, in ms."""
    front, cut, replay, finish = (
        marks.get(i, []) for i in (0, CUT - 1, CUT, LAYERS - 1)
    )
    if not (
        len(front) == len(cut) == children
        and 0 < len(replay) == len(finish) <= children
        and all(rows > 0 for _, rows in front + replay)
    ):
        raise ValueError("Missing layer timing boundaries")
    start, end = min(t for t, _ in front), max(t for t, _ in finish)
    left, right = max(t for t, _ in cut), min(t for t, _ in replay)
    if not 0 <= start <= min(left, right) <= max(left, right) <= end <= forward_ms:
        raise ValueError("Inconsistent layer timing order")
    return dict(
        layers_0_19=min(left, right) - start,
        layers_20_39=end - max(left, right),
        mixed=max(0, left - right),
        transition=max(0, right - left),
        outside=start + (forward_ms - end),
        front_rows=sum(n for _, n in front),
        replay_rows=sum(n for _, n in replay),
        replay_children=len(replay),
    )


def layer_timing_stats(reports):
    """Pool real rank-forwards, keeping per-rank distributions separately."""

    def summarize(calls):
        total = sum(c["ms"] for c in calls)
        if total <= 0 or any("layers" not in c for c in calls):
            raise ValueError("Incomplete layer samples")
        rows = [c["layers"] for c in calls]
        result = dict(
            samples=len(rows),
            mean_forward_ms=total / len(rows),
            mean_front_rows=sum(r["front_rows"] for r in rows) / len(rows),
            mean_replay_rows=sum(r["replay_rows"] for r in rows) / len(rows),
            replay_children=dict(Counter(r["replay_children"] for r in rows)),
        )
        for name in ("layers_0_19", "layers_20_39", "mixed", "transition", "outside"):
            values = sorted(r[name] for r in rows)
            result[name] = dict(
                mean_ms=sum(values) / len(values),
                p50_ms=median(values),
                p95_ms=values[math.ceil(len(values) * 0.95) - 1],
                share_pct=100 * sum(values) / total,
            )
        return result

    ranks = {
        str(r["rank"]): [c for c in r["steady"]["calls"] if c["tokens"]]
        for r in reports
    }
    return dict(
        pooled=summarize([c for calls in ranks.values() for c in calls]),
        by_rank={rank: summarize(calls) for rank, calls in ranks.items()},
    )


def latencies(calls):
    def stats(values):
        if not values:
            return None
        return {
            "p50": median(values),
            "p95": sorted(values)[math.ceil(len(values) * 0.95) - 1],
        }

    real = [row for row in calls if row["tokens"]]
    return dict(
        forward_ms=stats([r["ms"] for r in real]),
        gap_call_ms=stats([r["gap"] for r in calls if r["gap"] is not None]),
        gap_real_ms=stats([r["real_gap"] for r in real if r["real_gap"] is not None]),
        forwards=len(real),
        dummy=len(calls) - len(real),
    )


def check_forced_load(reports, workers, phase):
    """The synchronized block boundary gives every F the same task interval.

    Individual DP arrival order may differ. Round-robin balances each full
    prefill microbatch and its 128-row suffix separately.
    """
    if len(workers) != A_RANKS or len(reports) != A_RANKS:
        raise ValueError("Incomplete 4A4F load reports")
    start = sum(r[phase]["first_task"] for r in reports)
    stop = sum(r[phase]["end_task"] for r in reports)
    expected: Counter[int] = Counter()
    for report in reports:
        block = report[phase]
        calls = sum(bool(c["tokens"]) for c in block["calls"])
        # The first checked prefill uses the same uniform-length requests on
        # this DP. An empty replay stage yields without launching an FFN task.
        layout = report["stages"][0]
        for key, layers in (("rows", CUT), ("tails", LAYERS - CUT)):
            for rows in layout[key]:
                if rows:
                    expected[rows * TOP_K // A_RANKS] += calls * layers
    if not expected or stop - start != sum(expected.values()):
        raise RuntimeError(f"Unexpected ticket count {stop - start} in {phase}")
    actual = []
    for ffn in workers:
        counts = ffn["per_task"][start:stop]
        if Counter(counts) != expected:
            raise RuntimeError(f"Invalid {phase} expert loads at F{ffn['rank']}")
        actual.append(sum(counts))
    return actual


def unpack_dg_claims(claims, limit):
    """Preserve device order and strip only unused member records."""
    if not 1 <= limit <= DG_MERGE_CAPACITY:
        raise ValueError("Invalid DG merge limit")
    receipts, sizes = [], []
    for claim in claims:
        if len(claim) != DG_MERGE_CAPACITY or any(len(row) != 5 for row in claim):
            raise RuntimeError("Invalid DG claim shape")
        if claim[0][0] == 0:
            if any(any(row) for row in claim[1:]):
                raise RuntimeError("DG idle/close mixed with work")
            receipts.append(claim[0])
            continue
        lanes: set[int] = set()
        for idx, row in enumerate(claim):
            generation, lane, layer, _, _ = row
            if generation == 0:
                if any(row):
                    raise RuntimeError("Invalid DG claim padding")
                continue
            if idx >= limit:
                raise RuntimeError("DG claim exceeds runtime merge limit")
            if idx != len(lanes) or lane in lanes or layer != claim[0][2]:
                raise RuntimeError("DG claim has a gap, duplicate lane or mixed layers")
            lanes.add(lane)
            receipts.append(row)
        sizes.append(len(lanes))
    return receipts, sizes


def dg_merge_stats(worker, start=0, stop=None):
    """Aggregate one F's claims in a synchronized interval of original tickets."""
    tickets = [r for r in worker["receipts"] if r[0]]
    if stop is None:
        stop = len(tickets)
    if not 0 <= start <= stop <= len(tickets):
        raise RuntimeError("DG phase outside the ticket range")
    groups: dict[str, Counter[str | int]] = {
        "layers_0_19": Counter(),
        "layers_20_39": Counter(),
    }
    offset = 0
    for size in worker["claim_sizes"]:
        end = offset + size
        if offset < start < end or offset < stop < end:
            raise RuntimeError("DG claim straddles a synchronized phase boundary")
        if start <= offset < stop:
            batch = tickets[offset:end]
            stats = groups["layers_0_19" if batch[0][2] < CUT else "layers_20_39"]
            dps = {r[1] // 2 for r in batch}
            stats[size] += 1
            stats["cross_dp"] += int(len(dps) > 1)
            stats["same_dp_both_slots"] += int(len(dps) < size)
            stats["tickets"] += size
            stats["claims"] += 1
        offset = end
    if offset != len(tickets):
        raise RuntimeError("DG claim sizes disagree with receipts")
    return {
        name: dict(
            claims=s["claims"],
            tickets=s["tickets"],
            mean_width=s["tickets"] / s["claims"] if s["claims"] else None,
            by_width={str(i): s[i] for i in range(1, worker["merge_limit"] + 1)},
            cross_dp=s["cross_dp"],
            same_dp_both_slots=s["same_dp_both_slots"],
        )
        for name, s in groups.items()
    }


def check_dg_receipts(receipts, layers, capacity):
    """Keep FFN launch order for phase accounting, validate each queue separately."""
    last = [0] * (A_RANKS * 2)
    counts = []
    closed = False
    for generation, lane, layer, rows, routes in receipts:
        generation &= 0xFFFFFFFF
        if generation == 0:
            # VA035 idle returns use lane -1. A closed endpoint returns
            # the current queue cursor and cannot accept further work.
            if (
                layer
                or rows
                or routes
                or not -1 <= lane < len(last)
                or (closed and lane == -1)
            ):
                raise RuntimeError("Invalid DeepGEMM idle or close receipt")
            closed = lane >= 0
            continue
        if closed:
            raise RuntimeError("DeepGEMM work after close")
        if not (
            0 <= lane < len(last)
            and generation == last[lane] + 1
            and 0 <= layer < layers
            and 0 < rows <= capacity
            and 0 <= routes <= rows * TOP_K
        ):
            raise RuntimeError(
                f"Bad DeepGEMM receipt {generation, lane, layer, rows, routes}"
            )
        last[lane] = generation
        counts.append(routes)
    return counts


def check_dg_drain(reports, workers):
    """All F ranks must have processed the same tickets, in any order."""
    if len(workers) != A_RANKS or len(reports) != A_RANKS:
        raise RuntimeError("Incomplete DeepGEMM 4A4F reports")
    sent = sum(r["sent"] for r in reports)
    if not sent or any(r["sent"] != r["received"] for r in reports):
        raise RuntimeError("Unpaired DeepGEMM sends")
    expected = None
    totals: Counter[tuple[int, ...]] = Counter()
    for worker in workers:
        tasks = {tuple(row[:4]): row[4] for row in worker["receipts"] if row[0]}
        if len(tasks) != sent or worker["submissions"] != sent:
            raise RuntimeError("DeepGEMM task count mismatch")
        if expected is not None and tasks.keys() != expected:
            raise RuntimeError("FFN ranks processed different DeepGEMM tickets")
        expected = tasks.keys()
        totals.update(tasks)
    sources = Counter(lane // 2 for _, lane, _, _ in totals)
    if any(sources[i] != report["sent"] for i, report in enumerate(reports)):
        raise RuntimeError("DeepGEMM source rank mismatch")
    if any(routes != key[3] * TOP_K for key, routes in totals.items()):
        raise RuntimeError("Missing or duplicate DeepGEMM routes")
