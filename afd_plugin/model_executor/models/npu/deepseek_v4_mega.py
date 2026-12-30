# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek V4 and V4.1 Flash admission and expert weights for Mega."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from afd_plugin.connectors.npu.async_mega.mega_layers import MegaModelSpec
from afd_plugin.connectors.npu.async_mega.mega_weights import (
    convert_expert_weights,
    convert_shared_weights,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from afd_plugin.connectors.npu.async_mega.mega_layers import LayerWeights
    from afd_plugin.model_executor.models.npu.deepseek_v4 import (
        AFDDeepseekV4DecoderLayer,
    )
    from afd_plugin.model_executor.models.npu.deepseek_v41 import (
        AFDDeepseekV41DecoderLayer,
    )

FLASH_GEOMETRY = (4096, 2048, 256, 6)
FLASH_GEOMETRIES = {"deepseek_v4": FLASH_GEOMETRY, "deepseek_v41": (5120, 2304, 384, 6)}


def get_mega_model_spec(config: VllmConfig) -> MegaModelSpec:
    # Extend model admission here when another adapter is validated. Connector
    # and FFN execution consume the same explicit dimensions/weights contract.
    if config.model_config.hf_config.model_type in FLASH_GEOMETRIES:
        return flash_mega_model_spec(config)
    raise ValueError(
        "Mega supports the DeepSeek-V4-Flash and DeepSeek-V4.1-Flash model adapters"
    )


def flash_mega_model_spec(config: VllmConfig) -> MegaModelSpec:
    """Keep the accepted checkpoint family in the model adapter."""
    hf = config.model_config.hf_config
    geometry = (
        hf.hidden_size,
        hf.moe_intermediate_size,
        hf.n_routed_experts,
        hf.num_experts_per_tok,
    )
    if (
        geometry != FLASH_GEOMETRIES.get(hf.model_type)
        or hf.expert_dtype != "fp4"
        or hf.n_shared_experts != 1
    ):
        raise ValueError(
            "Mega requires native FP4 DeepSeek-V4-Flash or DeepSeek-V4.1-Flash "
            "with one shared expert"
        )
    # Ascend promotes these native backends to fused MC2 even when the
    # original additional_config leaves it disabled. Their packed weights
    # cannot be converted to the split FFN layout.
    if config.additional_config.get("enable_fused_mc2", 0) or (
        config.kernel_config.moe_backend
        in ("deep_gemm_mega_moe", "deep_gemm_mega_moe_opt")
    ):
        raise ValueError(
            "Mega split requires enable_fused_mc2=0 and a non-DeepGEMM MegaMoE "
            "backend for packed layer weights"
        )
    return MegaModelSpec(*geometry, clamp=hf.swiglu_limit)


def extract_mega_expert_weights(
    layers: Iterable[AFDDeepseekV4DecoderLayer | AFDDeepseekV41DecoderLayer],
    rank: int,
    hidden: int,
    intermediate: int,
) -> dict[int, LayerWeights]:
    """Extract native parameter views, convert storage, and release the old copy."""
    from vllm_ascend.quantization.quant_type import QuantType

    result: dict[int, LayerWeights] = {}
    for layer in layers:
        if layer.layer_idx in result:
            raise ValueError("Mega requires unique model layer IDs")
        moe = layer.mlp
        experts = moe.experts
        owner = experts.routed_experts
        if (
            experts.quant_type != QuantType.W4A8MXFP
            or owner.moe_config.moe_parallel_config.enable_eplb
        ):
            raise ValueError("Mega routed experts require static W4A8 MXFP weights")
        local = moe.n_local_physical_experts
        if moe.ep_rank != rank or moe.physical_expert_start != rank * local:
            raise ValueError("FFN EP rank must own contiguous experts")
        # Native post-load weights/scales use transposed views. Present the
        # backend's output-major contract, independently of native attribute names.
        weights = convert_expert_weights(
            owner.w13_weight.detach().transpose(1, 2),
            owner.w2_weight.detach().transpose(1, 2),
            owner.w13_weight_scale.detach().view(torch.uint8).transpose(1, 2),
            owner.w2_weight_scale.detach().view(torch.uint8).transpose(1, 2),
            hidden=hidden,
            intermediate=intermediate,
        )
        owner.w13_weight.data, owner.w13_weight_scale.data = weights[0]
        owner.w2_weight.data, owner.w2_weight_scale.data = weights[1]
        result[layer.layer_idx] = weights
    return result


def extract_mega_shared_weights(
    layers: Iterable[AFDDeepseekV4DecoderLayer | AFDDeepseekV41DecoderLayer],
    hidden: int,
    intermediate: int,
) -> dict[int, LayerWeights]:
    """Replace native shared projections after loading, before the first Recv."""
    result: dict[int, LayerWeights] = {}
    for layer in layers:
        if layer.layer_idx in result:
            raise ValueError("Mega requires unique model layer IDs")
        shared = layer.mlp.shared_experts
        if shared is None:
            raise ValueError("Mega Attention requires a shared expert on every layer")
        first, second = shared.gate_up_proj, shared.down_proj
        weights = convert_shared_weights(
            first.weight.detach().transpose(0, 1),
            second.weight.detach().transpose(0, 1),
            first.weight_scale.detach().view(torch.uint8).transpose(0, 1),
            second.weight_scale.detach().view(torch.uint8).transpose(0, 1),
            hidden=hidden,
            intermediate=intermediate,
        )
        first.weight.data, first.weight_scale.data = weights[0]
        second.weight.data, second.weight_scale.data = weights[1]
        result[layer.layer_idx] = weights
    return result
