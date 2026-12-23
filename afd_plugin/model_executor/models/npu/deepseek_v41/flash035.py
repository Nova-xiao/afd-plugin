# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""VA 9191355f text backbone with an Attention-side async MoE boundary."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import deep_gemm
import torch
from torch import nn
from vllm_ascend.models.deepseek_v41 import model as native

from afd_plugin.compat.npu.runtime_config import v41_single_batch_config

from .flash_weights import EXPERT_KEY, EXPERTS, HIDDEN, LAYERS, REPLAY_START, TOP_K
from .state import AFDDeepseekV41ModelState

if TYPE_CHECKING:
    from afd_plugin.connectors.npu.async_mega.dsv41 import DSV41AsyncMegaAFDConnector


class FlashRemoteMoE(nn.Module):
    """Gate stays BF16. The connector fills the selected MXFP8 slot."""

    tp_size = 1
    connector: DSV41AsyncMegaAFDConnector

    def __init__(self, config, parallel_config, quant_config, prefix, is_draft_layer):
        super().__init__()
        self.layer_idx = int(prefix.split(".")[-2])
        if (
            is_draft_layer
            or config.n_shared_experts != 1
            or config.scoring_func != "sqrtsoftplus"
            or not config.norm_topk_prob
            or self.layer_idx < config.num_hash_layers
            or parallel_config.use_sequence_parallel_moe
        ):
            raise ValueError("Only the Flash 1017 text MegaGate route is supported")
        # The worker verifies the Flash 1017 replay boundary at layer 20.
        # A skipped replay tail never enters its first MoE and reserves no work.
        self.segment_calls = {0: REPLAY_START, REPLAY_START: LAYERS - REPLAY_START}.get(
            self.layer_idx, 0
        )
        self.factor = float(config.routed_scaling_factor)
        self.gate = nn.Linear(HIDDEN, EXPERTS, bias=False, dtype=torch.bfloat16)
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(EXPERTS, dtype=torch.float32), requires_grad=False
        )
        self.gate.bias_vl = (
            nn.Parameter(torch.empty(EXPERTS, dtype=torch.float32), requires_grad=False)
            if getattr(config, "vision_n_layers", 0) > 0
            else None
        )
        # The native eager constructor inspects this before creating layer norms.
        self.experts = SimpleNamespace(moe_config=config)

    def forward_after_mega_mhc(self, *args, input_ids, image_token_mask):
        residual, x, post, comb, pre = native.mega_mhc(*args)
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("Expected contiguous BF16 from FFN mHC")
        bias_vl = self.gate.bias_vl
        if bias_vl is not None and image_token_mask is None:
            raise RuntimeError("Missing V4.1 routing mask")
        ids, weights = deep_gemm.bf16_mega_gate(
            x,
            self.gate.weight,
            TOP_K,
            False,
            0,
            self.factor,
            0,
            bias=self.gate.e_score_correction_bias,
            image_bias=bias_vl,
            image_token_mask=image_token_mask if bias_vl is not None else None,
        )
        if self.connector.audit is not None:
            self.connector.audit.gate(self, x, ids, weights)
        output = self.connector.exchange(
            self.layer_idx, x, ids, weights, budget=self.segment_calls
        )
        return residual, output, post, comb, pre

    def forward(self, *args, **kwargs):
        raise RuntimeError("Native VA bypassed BF16 mega_mhc -> MegaGate")


class FlashBackbone(native.DeepseekV41Model):
    def __init__(self, *, vllm_config, prefix=""):
        # VA has no MoE construction hook. Keep all native attention, Engram,
        # replay writers and rotation setup. Only the per-stage replay builder
        # sees a non-DBO config. The runner always retains the parent config.
        original = native.DeepseekV41MoE
        native.DeepseekV41MoE = FlashRemoteMoE
        try:
            super().__init__(
                vllm_config=v41_single_batch_config(vllm_config), prefix=prefix
            )
        finally:
            native.DeepseekV41MoE = original

    @property
    def shared_attention_state(self):
        # Native forward resets mutable plans and epochs at entry and exit.
        # Each thread must reset the same state its attention kernels use.
        if native.is_forward_context_available():
            return native.get_forward_context().additional_kwargs.get(
                "afd_flash_state", self._flash_state
            )
        return self._flash_state

    @shared_attention_state.setter
    def shared_attention_state(self, value):
        self._flash_state = value

    def _init_routing_input_ids_cache(self, vllm_config):
        # The native all-gather router is absent on A.
        return


class FlashLanguageModel(native.AscendDeepseekV41LLMForCausalLM):
    model_cls = FlashBackbone

    def get_model_state_cls(self):
        return AFDDeepseekV41ModelState

    def is_unused_checkpoint_weight(self, name):
        return EXPERT_KEY.search(
            name
        ) is not None or super().is_unused_checkpoint_weight(name)

    def load_weights(self, weights):
        # F owns routed tensors. A loads shared FP8 independently in Recv layout.
        return super().load_weights(
            (k, v) for k, v in weights if not EXPERT_KEY.search(k)
        )
