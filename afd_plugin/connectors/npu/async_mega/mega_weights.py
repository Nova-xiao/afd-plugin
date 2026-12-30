# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Convert post-load Ascend expert projections to the bundled Mega layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .mega_layers import LayerWeights

ACL_FORMAT_ND = 2


def _packed_weight(weight: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Undo Ascend's NZ cast in output-major order, preserving both FP4 nibbles."""
    import torch_npu

    if weight.dtype != torch.uint8 or tuple(weight.shape) != shape:
        raise ValueError(
            f"Expected packed FP4 weight {shape}, got {weight.dtype} {weight.shape}"
        )
    return (
        torch_npu.npu_format_cast(weight, ACL_FORMAT_ND).contiguous().view(torch.int8)
    )


def _paired_scales(scale: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    # Ascend has already expanded block scales and paired adjacent K32 groups.
    if scale.dtype != torch.uint8 or tuple(scale.shape) != (*shape, 2):
        raise ValueError(f"Expected E8M0 scales with shape {(*shape, 2)}")
    return scale.contiguous().view(torch.int16).squeeze(-1)


def convert_expert_weights(
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    scale1: torch.Tensor,
    scale2: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
) -> LayerWeights:
    """Pack routed FP4 weights. Only the operator applies the FP4 scale bias."""
    from .ops import transform_weights_for_mega_moe

    local = weight1.shape[0]
    return transform_weights_for_mega_moe(
        (
            _packed_weight(weight1, (local, 2 * intermediate, hidden // 2)),
            _paired_scales(scale1, (local, 2 * intermediate, hidden // 64)),
        ),
        (
            _packed_weight(weight2, (local, hidden, intermediate // 2)),
            _paired_scales(scale2, (local, hidden, intermediate // 64)),
        ),
    )


def _gather_shared(tensor: torch.Tensor, *, gate_up: bool) -> torch.Tensor:
    """Assemble TP shards once at load time. Keep each gate before its up half."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    if not gate_up:
        return group.all_gather(tensor.contiguous(), dim=1)
    # Rank order is [gate0, up0, gate1, up1, ...].
    gathered = group.all_gather(tensor.contiguous(), dim=0)
    return (
        gathered.reshape(group.world_size, 2, -1, *tensor.shape[1:])
        .transpose(0, 1)
        .reshape_as(gathered)
    )


def convert_shared_weights(
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    scale1: torch.Tensor,
    scale2: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
) -> LayerWeights:
    """Give each Attention rank the complete FP8 expert for its local rows."""
    from .ops import transform_weights_for_mega_moe

    if weight1.dtype != torch.float8_e4m3fn or weight2.dtype != weight1.dtype:
        raise ValueError("Mega requires MXFP8 shared expert weights")
    if weight1.shape[0] != 2 * intermediate:
        weight1 = _gather_shared(weight1.view(torch.uint8), gate_up=True).view(
            weight1.dtype
        )
        scale1 = _gather_shared(scale1, gate_up=True)
        weight2 = _gather_shared(weight2.view(torch.uint8), gate_up=False).view(
            weight2.dtype
        )
        scale2 = _gather_shared(scale2, gate_up=False)
    if weight1.shape != (2 * intermediate, hidden) or weight2.shape != (
        hidden,
        intermediate,
    ):
        raise ValueError("Unexpected Mega shared expert dimensions")
    return transform_weights_for_mega_moe(
        (
            weight1.contiguous(),
            _paired_scales(scale1, (2 * intermediate, hidden // 64)),
        ),
        (weight2.contiguous(), _paired_scales(scale2, (hidden, intermediate // 64))),
    )


def pack_layer_weights(weights: Mapping[int, LayerWeights]) -> list[LayerWeights]:
    """Bind one pair of projections per layer in ticket order."""
    if not weights or min(weights) < 0:
        raise ValueError("Mega requires nonempty, nonnegative layer IDs")
    ordered = [weights[layer] for layer in sorted(weights)]
    if any(
        len(layer) != 2 or any(len(pair) != 2 for pair in layer) for layer in ordered
    ):
        raise ValueError("Mega requires two (weight, scale) pairs per layer")
    return ordered
