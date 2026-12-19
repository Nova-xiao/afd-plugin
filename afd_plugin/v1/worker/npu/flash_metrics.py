# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Device-independent acceptance checks for Flash offline execution."""

from __future__ import annotations

import math
from statistics import median

GIB = 1 << 30
PROMPT = 4096
# Flash 1017 C1 needs 2048 candidate blocks of 8 tokens even for 4K prompts.
MAX_MODEL_LEN = 16384
A_RANKS = 4
TOTAL_CARDS = 8
MIN_STEPS = 100
REPLAY_WINDOW = 128
CUT = 20
LAYERS = 40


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
    per_step = TOTAL_CARDS // width
    for b, count in zip(blocks, counts, strict=True):
        batches = [f["tokens"] for f in b["calls"] if f["tokens"]]
        if (
            not batches
            or any(n != PROMPT * per_step for n in batches)
            or sum(batches) != len(b["completed_ns"]) * PROMPT
        ):
            raise RuntimeError("Missing requests or underfilled steady batches")
        if count < MIN_STEPS * per_step:
            raise RuntimeError(f"Insufficient overlap {counts}, increase AFD_STEPS")
    wall = (max(b["end_ns"] for b in blocks) - min(b["start_ns"] for b in blocks)) / 1e9
    tps = sum(counts) * PROMPT * 1e9 / (hi - lo)
    return dict(
        common_ns=[lo, hi],
        completed=counts,
        completed_tokens=sum(counts) * PROMPT,
        input_tps=tps,
        per_card=tps / TOTAL_CARDS,
        including_drain_tps=sum(len(b["completed_ns"]) for b in blocks) * PROMPT / wall,
        tails_ms=[(b["end_ns"] - b["completed_ns"][-1]) / 1e6 for b in blocks],
        dp_latency=[latencies(b["calls"]) for b in blocks],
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
    calls = sum(sum(bool(c["tokens"]) for c in r[phase]["calls"]) for r in reports)
    if calls == 0 or stop - start != calls * LAYERS * 2:
        raise RuntimeError(f"Unexpected ticket count {stop - start} in {phase}")
    actual = []
    for ffn in workers:
        counts = ffn["per_task"][start:stop]
        # 4096*6/4 and 128*6/4. Task order differs between FFN peers.
        if (
            len(counts) != stop - start
            or counts.count(6144) != calls * CUT * 2
            or counts.count(192) != calls * (LAYERS - CUT) * 2
        ):
            raise RuntimeError(f"Invalid {phase} expert loads at F{ffn['rank']}")
        actual.append(sum(counts))
    return actual
