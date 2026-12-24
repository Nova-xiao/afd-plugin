# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Real rows, physical memory and common-clock accounting in the A5 recipe."""

import pytest

from afd_plugin.v1.worker.npu.flash_metrics import (
    FlashWorkload,
    check_dg_drain,
    check_dg_receipts,
    check_flashmla_workspace,
    check_forced_load,
    dg_merge_stats,
    layer_intervals,
    layer_timing_stats,
    physical_budget,
    throughput,
    unpack_dg_claims,
    verify_stages,
)


def test_flashmla_workspace_allows_adjacent_views_but_rejects_overlapping_kv():
    torch = pytest.importorskip("torch")
    storage = torch.empty(32, dtype=torch.uint8)
    indices = storage[:20].view(torch.int32)
    check_flashmla_workspace(indices, storage[20:].view(torch.bfloat16), stage=0)
    with pytest.raises(RuntimeError, match="stage 1 .*overlap by 12 bytes"):
        check_flashmla_workspace(indices, storage[8:20].view(torch.bfloat16), stage=1)


def test_kv_budget_separates_pre_kv_peak_from_resident_storage():
    samples = [
        dict(total=96, limit=88, physical_kv=10, cold_peak=cold, resident_peak=resident)
        for cold, resident in ((40, 50), (41, 54), (46, 53), (36, 51))
    ]
    assert physical_budget(samples, initial=10, margin=4) == 38
    with pytest.raises(RuntimeError, match="margin"):
        physical_budget(samples, initial=39, margin=4)


@pytest.mark.parametrize(
    "sizes,parent,front,tails",
    [
        ([4096], [4096], 2048, [0, 128]),
        ([4096, 4096], [4096, 4096], 4096, [128, 128]),
        ([4096, 3072], [4096, 3072], 3584, [0, 256]),
        ([4096, 3072], [3072, 4096], 3584, [128, 128]),
        ([3072, 4096], [3072, 4096], 3584, [128, 128]),
    ],
)
def test_parent_suffix_is_intersected_with_stage_boundaries(
    sizes, parent, front, tails
):
    trace = [
        (layer, stage, front if layer < 20 else tail)
        for layer in range(40)
        for stage, tail in enumerate(tails)
        if layer < 20 or tail
    ]
    result = verify_stages(trace, sizes, parent_lengths=parent)
    assert result["tails"] == tails
    assert result["parent_lengths"] == parent
    if parent != sizes:
        with pytest.raises(RuntimeError, match="DBO stage"):
            verify_stages(trace, sizes, parent_lengths=sizes)
        with pytest.raises(RuntimeError, match="DBO parent lengths"):
            verify_stages(trace, sizes, parent_lengths=[3584, 3584])
    with pytest.raises(RuntimeError, match="DBO stage"):
        verify_stages(trace + [(39, 0, 128)], sizes, parent_lengths=parent)


def test_ffn_accounting_excludes_prior_calls_and_drain():
    block = dict(first_task=1, end_task=81, calls=[dict(tokens=8192)])
    layout = dict(rows=[4096, 4096], tails=[128, 128])
    reports = [dict(probe=block, stages=[layout]) for _ in range(4)]
    workers = [
        dict(rank=i, per_task=[0] * 4 + [6144, 192] * 160 + [6]) for i in range(4)
    ]
    assert check_forced_load(reports, workers, "probe") == [1013760] * 4
    workers[1] = dict(rank=1, per_task=[0] * 325)
    with pytest.raises(RuntimeError, match="F1"):
        check_forced_load(reports, workers, "probe")


def test_steady_uses_overlap_and_completed_inputs_only():
    reports = []
    for rank in range(4):
        completions = [i * 10 + rank for i in range(102) for _ in range(2)]
        calls = [dict(tokens=8192, ms=2, gap=None, real_gap=None)] * 102
        calls.append(dict(tokens=0, ms=3, gap=1, real_gap=None))
        reports.append(
            dict(
                rank=rank,
                steady=dict(
                    input_len=4096,
                    batch_size=2,
                    start_ns=0,
                    end_ns=1020,
                    completed_ns=completions,
                    calls=calls,
                ),
            )
        )
    result = throughput(reports, 4)
    assert result["common_ns"] == [3, 1010]
    assert result["completed"] == [202, 200, 200, 200]
    assert result["per_card"] == pytest.approx(802 * 4096 * 1e9 / 1007 / 8)
    assert result["dp_latency"][0]["dummy"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        throughput(reports[:3], 4)


@pytest.mark.parametrize(
    "native,mbt,width,batch", [(False, 8192, 4, 2), (True, 4096, 8, 1)]
)
def test_default_load_keeps_original_prompt_and_slot_counts(native, mbt, width, batch):
    plan = FlashWorkload.parse({}, native=native)
    assert plan.mbt == mbt
    assert plan.lengths == (4096,) * width
    assert plan.batches == (batch,) * width
    assert plan.slots == 2 * batch


def test_short_ranks_keep_the_same_request_count_when_mbt_grows():
    plan = FlashWorkload.parse(
        {"AFD_MBT": "32768", "DP_INPUT_LENS": "4096,4096,2048,1024"}, native=False
    )
    assert plan.batches == (8, 8, 8, 8)
    assert plan.slots == 16
    assert plan.lengths == (4096, 4096, 2048, 1024)


@pytest.mark.parametrize(
    "env,reason",
    [
        ({"DP_INPUT_LENS": "4096,1024"}, "DP_INPUT_LENS"),
        ({"DP_BATCH_SIZES": "1,2,0,2"}, "DP_BATCH_SIZES"),
        ({"DP_BATCH_SIZES": "1,3,1,1"}, "DP 1"),
        ({"INPUT_LEN": "4095"}, "INPUT_LEN"),
        ({"AFD_MBT": "1024"}, "AFD_MBT"),
    ],
)
def test_invalid_load_rejected_before_launch(env, reason):
    with pytest.raises(ValueError, match=reason):
        FlashWorkload.parse(env, native=False)


def test_different_lengths_and_batches_weight_completed_tokens_per_rank():
    plan = FlashWorkload.parse(
        {"DP_INPUT_LENS": "4096,2048,1024,512", "DP_BATCH_SIZES": "1,2,3,4"},
        native=False,
    )
    reports = []
    for rank, (length, batch) in enumerate(
        zip(plan.lengths, plan.batches, strict=True)
    ):
        calls = [dict(tokens=length * batch, ms=1, gap=None, real_gap=None)] * 101
        block = dict(
            input_len=length,
            batch_size=batch,
            start_ns=0,
            end_ns=102,
            completed_ns=[i for i in range(101) for _ in range(batch)],
            calls=calls,
        )
        reports.append(dict(rank=rank, steady=block))
    result = throughput(reports, 4)
    assert result["dp_completed_tokens"] == [409600, 409600, 307200, 204800]
    assert result["input_tps"] == pytest.approx(13312 * 1e9)
    assert result["including_drain_tps"] == pytest.approx(13312 * 101 * 1e9 / 102)


def test_forced_routes_handle_empty_tail_and_mixed_stage_sizes():
    reports = []
    for rows, tails, stop in ((2048, [0, 128], 60), (1024, [128, 128], 80)):
        layout = dict(rows=[rows, rows], tails=tails)
        block = dict(first_task=0, end_task=stop, calls=[dict(tokens=2 * rows)])
        reports.extend([dict(stages=[layout], probe=block)] * 2)
    counts = [3072] * 80 + [1536] * 80 + [192] * 120
    workers = [dict(rank=i, per_task=counts[::-1]) for i in range(4)]
    assert check_forced_load(reports, workers, "probe") == [sum(counts)] * 4
    workers[2] = dict(rank=2, per_task=[191, 193, *counts[::-1][2:]])
    with pytest.raises(RuntimeError, match="F2"):
        check_forced_load(reports, workers, "probe")


def test_dg_completion_matches_both_slots_across_different_claim_orders():
    # Independent generations per DP slot. Generation zero is a spare post.
    a = [{"sent": 2, "received": 2}, {"sent": 1, "received": 1}]
    a.extend([{"sent": 0, "received": 0}] * 2)
    records = [[1, 0, 0, 2, 3], [1, 1, 0, 4, 6], [1, 2, 1, 8, 12]]
    spare = [0, 3, 0, 0, 0]
    f = []
    streams = []
    for i in range(4):
        ordered = (records if i % 2 else records[::-1]) + [spare]
        ordered.insert(1, [0, -1, 0, 0, 0])
        counts = check_dg_receipts(ordered, 2, 8)
        assert counts == ([3, 6, 12] if i % 2 else [12, 6, 3])
        streams.append(ordered)
        f.append({"submissions": len(counts), "receipts": ordered})
    check_dg_drain(a, f)
    streams[0][0] = [1, 2, 1, 8, 11]
    with pytest.raises(RuntimeError, match="routes"):
        check_dg_drain(a, f)
    streams[0][0] = [1, 4, 1, 8, 12]
    with pytest.raises(RuntimeError, match="different"):
        check_dg_drain(a, f)


@pytest.mark.parametrize("next_generation", [1, 3])
def test_dg_rejects_replayed_or_skipped_generation_per_slot(next_generation):
    with pytest.raises(RuntimeError, match="receipt"):
        check_dg_receipts([[1, 1, 0, 4, 6], [next_generation, 1, 1, 4, 6]], 2, 4)


def test_dg_idle_preserves_generation_and_zero_route_claims():
    idle = [0, -1, 0, 0, 0]
    close = [0, 1, 0, 0, 0]
    records = [idle, [1, 0, 0, 2, 0], idle, idle, [2, 0, 1, 3, 4], close, close]
    assert check_dg_receipts(records, 2, 4) == [0, 4]


@pytest.mark.parametrize("tail", [[0, -1, 0, 0, 0], [1, 0, 0, 1, 0]])
def test_dg_close_is_terminal(tail):
    with pytest.raises(RuntimeError, match="close"):
        check_dg_receipts([[0, 1, 0, 0, 0], tail], 2, 4)


@pytest.mark.parametrize("idle", [[0, -2, 0, 0, 0], [0, -1, 0, 1, 0], [0, -1, 0, 0, 1]])
def test_dg_rejects_invalid_idle_receipt(idle):
    with pytest.raises(RuntimeError, match="idle"):
        check_dg_receipts([idle], 2, 4)


def test_dg_same_layer_claims_keep_per_lane_generation_and_phase_accounting():
    pad = [0] * 5
    idle = [0, -1, 0, 0, 0]
    warmup = [1, 1, 7, 4, 2]
    full = [[1, 0, 8, 2, 3], [2, 1, 8, 4, 0], [1, 7, 8, 8, 12]]
    tail = [2, 7, 25, 1, 1]
    claims = [
        [warmup] + [pad] * 7,
        [idle] + [pad] * 7,
        full + [pad] * 5,
        [tail] + [pad] * 7,
        [pad] * 8,
    ]
    receipts, sizes = unpack_dg_claims(claims, 4)
    assert sizes == [1, 3, 1]
    assert check_dg_receipts(receipts, 40, 8) == [2, 3, 0, 12, 1]
    worker = dict(receipts=receipts, claim_sizes=sizes, merge_limit=4)
    metrics = dg_merge_stats(worker, 1, 5)
    assert metrics["layers_0_19"] == dict(
        claims=1,
        tickets=3,
        mean_width=3,
        by_width={"1": 0, "2": 0, "3": 1, "4": 0},
        cross_dp=1,
        same_dp_both_slots=1,
    )
    assert metrics["layers_20_39"]["mean_width"] == 1
    with pytest.raises(RuntimeError, match="straddles"):
        dg_merge_stats(worker, 2, 5)


@pytest.mark.parametrize(
    "second",
    [[1, 1, 4, 4, 2], [2, 0, 3, 4, 2], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0]],
)
def test_dg_rejects_mixed_layers_duplicate_slots_or_invalid_padding(second):
    with pytest.raises(RuntimeError, match="claim"):
        unpack_dg_claims(
            [[[1, 0, 3, 4, 2], second, [1, 2, 3, 4, 2]] + [[0] * 5] * 5], 4
        )


@pytest.mark.parametrize("limit", range(1, 9))
def test_dg_runtime_limit_uses_fixed_width_receipts(limit):
    tickets = [[1, lane, 3, 4, 2] for lane in range(8)]
    groups = [tickets[i : i + limit] for i in range(0, 8, limit)]
    claims = [group + [[0] * 5] * (8 - len(group)) for group in groups]
    assert unpack_dg_claims(claims, limit) == (tickets, list(map(len, groups)))
    if limit < 8:
        with pytest.raises(RuntimeError, match="exceeds runtime merge limit"):
            unpack_dg_claims([tickets], limit)
    with pytest.raises(RuntimeError, match="claim shape"):
        unpack_dg_claims([tickets[:-1]], limit)


@pytest.mark.parametrize("limit", [0, 9])
def test_dg_rejects_out_of_range_merge_limit(limit):
    with pytest.raises(ValueError, match="merge limit"):
        unpack_dg_claims([], limit)


def test_layer_timing_excludes_overlap_transition_and_skipped_replay_child():
    mixed = layer_intervals(
        16,
        {
            0: [(1, 4096), (3, 4096)],
            19: [(8, 0), (11, 0)],
            20: [(9, 128), (12, 128)],
            39: [(13, 0), (15, 0)],
        },
        2,
    )
    assert mixed == dict(
        layers_0_19=8,
        layers_20_39=4,
        mixed=2,
        transition=0,
        outside=2,
        front_rows=8192,
        replay_rows=256,
        replay_children=2,
    )
    single = layer_intervals(
        12,
        {
            0: [(0, 2048), (1, 2048)],
            19: [(4, 0), (5, 0)],
            20: [(7, 128)],
            39: [(11, 0)],
        },
        2,
    )
    assert single["replay_children"] == 1 and single["replay_rows"] == 128
    assert single["transition"] == 2 and single["mixed"] == 0
    ranks = [
        dict(
            rank=0,
            steady=dict(
                calls=[dict(tokens=8192, ms=16, layers=mixed), dict(tokens=0, ms=180)]
            ),
        ),
        dict(rank=1, steady=dict(calls=[dict(tokens=4096, ms=12, layers=single)])),
    ]
    stats = layer_timing_stats(ranks)
    assert stats["by_rank"]["0"]["samples"] == 1
    pooled = stats["pooled"]
    assert pooled["samples"] == 2 and pooled["mean_replay_rows"] == 192
    assert pooled["layers_0_19"] == dict(
        mean_ms=6.5, p50_ms=6.5, p95_ms=8, share_pct=100 * 13 / 28
    )
    assert sum(
        v["share_pct"]
        for v in pooled.values()
        if isinstance(v, dict) and "share_pct" in v
    ) == pytest.approx(100)


def test_native_layer_timing_and_invalid_boundaries():
    marks = {0: [(1, 4096)], 19: [(5, 0)], 20: [(6, 128)], 39: [(9, 0)]}
    result = layer_intervals(10, marks, 1)
    assert result["layers_0_19"] == 4 and result["layers_20_39"] == 3
    assert result["outside"] == 2 and result["transition"] == 1
    with pytest.raises(ValueError, match="boundaries"):
        layer_intervals(10, marks, 2)
    with pytest.raises(ValueError, match="order"):
        layer_intervals(8, marks, 1)
    with pytest.raises(ValueError, match="Incomplete"):
        layer_timing_stats([dict(rank=0, steady=dict(calls=[dict(tokens=1, ms=4)]))])
