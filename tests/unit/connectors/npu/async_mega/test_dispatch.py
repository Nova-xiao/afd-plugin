# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Async Mega dispatch payload building contracts."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.connectors.npu.async_mega import dispatch  # noqa: E402


@pytest.mark.parametrize(
    "sp,tp_size,rank,expected_slice,padded",
    [
        (False, 2, 1, slice(3, 6), 6),
        (False, 1, 0, slice(0, 5), 5),
        (True, 2, 1, slice(0, 5), 5),
    ],
)
def test_layout_shards_only_replicated_tokens(
    sp, tp_size, rank, expected_slice, padded
):
    layout = dispatch.mega_dispatch_layout(
        5, use_sequence_parallel=sp, tp_rank=rank, tp_size=tp_size
    )
    assert layout.padded_tokens == padded
    assert layout.local_token_slice == expected_slice
    assert layout.requires_tp_all_gather == (not sp and tp_size > 1)


@pytest.mark.parametrize("inputs_are_local", [False, True])
@pytest.mark.parametrize("tokens,start", [(5, 3), (1, 1)])
def test_plain_tp_masks_only_padding_routes(inputs_are_local, tokens, start):
    # TP rank 1 holds either two real rows and one pad, or just the pad.
    layout = dispatch.plain_tp_layout(parent_tokens=tokens, tp_rank=1, tp_size=2)
    hidden = torch.arange(tokens * 2, dtype=torch.float32).reshape(tokens, 2)
    weights = torch.ones_like(hidden)
    ids = torch.tensor([[0, 1]] * tokens, dtype=torch.int32)

    rows = slice(start, None) if inputs_are_local else slice(None)
    payload = dispatch.build_mega_dispatch_payload(
        hidden[rows],
        weights[rows],
        ids[rows],
        layout,
        inputs_are_local=inputs_are_local,
    )

    torch.testing.assert_close(payload.topk_ids[:-1], ids[start:])
    assert payload.topk_ids[-1].tolist() == [-1, -1]
    torch.testing.assert_close(payload.hidden_states[:-1], hidden[start:])
    torch.testing.assert_close(payload.topk_weights[:-1], weights[start:])
    assert payload.hidden_states[-1].count_nonzero() == 0
    assert payload.topk_weights[-1].count_nonzero() == 0


def test_plain_payload_sequence_parallel_passes_through():
    hidden = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    weights = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    ids = torch.ones((3, 2), dtype=torch.int32)

    layout = dispatch.mega_dispatch_layout(
        3,
        use_sequence_parallel=True,
        tp_rank=0,
        tp_size=1,
    )
    payload = dispatch.build_mega_dispatch_payload(hidden, weights, ids, layout)

    assert payload.layout.padded_tokens == 3
    assert payload.topk_ids is ids
