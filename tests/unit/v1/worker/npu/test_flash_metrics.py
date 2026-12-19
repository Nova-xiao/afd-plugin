# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Real rows, physical memory and common-clock accounting in the A5 recipe."""

import pytest

from afd_plugin.v1.worker.npu.flash_metrics import (
    check_flashmla_workspace,
    check_forced_load,
    physical_budget,
    throughput,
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
    reports = [dict(probe=block) for _ in range(4)]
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
                    start_ns=0, end_ns=1020, completed_ns=completions, calls=calls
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
