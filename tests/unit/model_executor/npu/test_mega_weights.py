# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host checks for the projection and scale axes passed to Async Mega."""

import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.connectors.npu.async_mega import mega_weights  # noqa: E402
from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (  # noqa: E402
    extract_mega_shared_weights,
)


@pytest.fixture
def packing(monkeypatch):
    # Expose precisely what reaches the native transform before NZ tiling.
    monkeypatch.setitem(
        sys.modules,
        "afd_plugin.connectors.npu.async_mega.ops",
        SimpleNamespace(
            transform_weights_for_mega_moe=lambda first, second: (first, second)
        ),
    )


def test_routed_preserves_both_nibbles_and_each_scale_byte(packing, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_format_cast=lambda weight, fmt: weight),
    )
    shapes = [(2, 128, 64), (2, 128, 32)]
    w1, w2 = [torch.randint(0, 256, s, dtype=torch.uint8) for s in shapes]
    s1 = torch.randint(0, 240, (2, 128, 2, 2), dtype=torch.uint8)
    s2 = torch.randint(0, 240, (2, 128, 1, 2), dtype=torch.uint8)
    weights = mega_weights.convert_expert_weights(
        w1, w2, s1, s2, hidden=128, intermediate=64
    )
    for (weight, scale), w, sf in zip(weights, (w1, w2), (s1, s2), strict=True):
        assert weight.dtype == torch.int8 and scale.dtype == torch.int16
        assert torch.equal(weight.view(torch.uint8), w)
        assert torch.equal(scale.view(torch.uint8).reshape_as(sf), sf)


def test_shared_load_restores_output_major_axes_and_reuses_storage(packing):
    def projection(n, k):
        return SimpleNamespace(
            weight=torch.randn(n, k).to(torch.float8_e4m3fn).T,
            weight_scale=torch.randint(
                0, 240, (n, k // 64, 2), dtype=torch.uint8
            ).transpose(0, 1),
        )

    shared = SimpleNamespace(
        gate_up_proj=projection(128, 128), down_proj=projection(128, 64)
    )
    layer = SimpleNamespace(layer_idx=42, mlp=SimpleNamespace(shared_experts=shared))
    expected = shared.down_proj.weight.T.view(torch.uint8).clone()
    first, second = extract_mega_shared_weights([layer], hidden=128, intermediate=64)[
        42
    ]
    assert first[1].shape == (128, 2)
    assert second[1].shape == (128, 1)
    assert torch.equal(second[0].view(torch.uint8), expected)
    assert shared.down_proj.weight.data_ptr() == second[0].data_ptr()
    assert shared.gate_up_proj.weight_scale.data_ptr() == first[1].data_ptr()


def test_tp_rebuilds_gate_then_up_and_concatenates_down_columns(packing, monkeypatch):
    group = SimpleNamespace(
        world_size=2, all_gather=lambda t, dim: torch.cat([t, t + 1], dim=dim)
    )
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", SimpleNamespace(get_tp_group=lambda: group)
    )
    gate_up = torch.cat([torch.full((64, 128), i, dtype=torch.uint8) for i in (10, 20)])
    down = torch.zeros(128, 64, dtype=torch.uint8)
    first, second = mega_weights.convert_shared_weights(
        gate_up.view(torch.float8_e4m3fn),
        down.view(torch.float8_e4m3fn),
        gate_up[:, :4].reshape(128, 2, 2),
        down[:, :2].reshape(128, 1, 2),
        hidden=128,
        intermediate=128,
    )
    for tensor in first:
        assert tensor.view(torch.uint8)[::64, 0].tolist() == [10, 11, 20, 21]
    for tensor in second:
        assert tensor.view(torch.uint8)[
            0, :: tensor.view(torch.uint8).shape[1] // 2
        ].tolist() == [0, 1]
