# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""VA035 in-process A worker. F uses the same transport without an LLM engine."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import torch
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.ubatching import dbo_current_ubatch_id
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM
from vllm_ascend.worker.v2.attn_utils import initialize_kernel_block_table_buffers
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.worker import NPUWorker, initialize_static_kernel_runtime

from afd_plugin.compat.patches.npu.mrv2_ubatching import (
    use_async_cam_dbo_dispatch,
    use_npu_ubatch_factory,
)
from afd_plugin.config import VA035_CONNECTOR, AFDConfig
from afd_plugin.connectors.factory import AFDConnectorFactory
from afd_plugin.connectors.npu.async_mega.dsv41 import DSV41AsyncMegaAFDConnector
from afd_plugin.model_executor.models.npu.deepseek_v41.flash035 import (
    FlashLanguageModel,
    FlashRemoteMoE,
)
from afd_plugin.model_executor.models.npu.deepseek_v41.flash_weights import (
    LAYERS,
    ExpertCheckpoint,
)
from afd_plugin.model_executor.models.npu.deepseek_v41.ubatch import (
    DeepseekV41UBatchRunner,
)


def reserve_flashmla_workspaces(attn, num_ubatches: int) -> None:
    """Reserve scratch indices and retained KV together in each DBO slot."""
    if num_ubatches != 2 or dbo_current_ubatch_id() != 0:
        raise RuntimeError("Expected VA035 two-stage DBO setup outside a microbatch")
    workspace = attn.flashmla_prefill_workspace
    workspace.reserve(attn.head_dim)

    # The native metadata-free profile only visits slot 0. Compressed
    # attention later requests the head and tail separately, so growing
    # slot 1 on demand can place retained KV inside the live index buffer.
    # Enter the actual slot before reserving, then leave no steady-state hook.
    def reserve_second(module, _args):
        if dbo_current_ubatch_id() == 1:
            workspace.reserve(module.head_dim)
            handle.remove()

    handle = attn.register_forward_pre_hook(reserve_second)


class FlashAttentionWorker(NPUWorker):
    def _init_workspace_and_model_runner(self) -> None:
        # 9191355f fixes the native workspace count to one. Enable DBO at
        # this boundary after native platform checks, before MRV2 construction.
        config = self.vllm_config
        p = config.parallel_config
        if os.environ.get("AFD_VA035_OFFLINE") != "1" or (
            p.data_parallel_size,
            p.tensor_parallel_size,
            p.pipeline_parallel_size,
            p.prefill_context_parallel_size,
            p.decode_context_parallel_size,
        ) != (4, 1, 1, 1, 1):
            raise ValueError("Use the offline 4A4F Flash recipe")
        if (
            not config.model_config.enforce_eager
            or p.enable_eplb
            or p.eplb_config.num_redundant_experts
            or config.speculative_config
            or p.use_sequence_parallel_moe
            or not config.cache_config.swa_bounded_replay
            or not config.engram_config
            or not config.engram_config.dp_shared_memory
            or not config.engram_config.cpu_offload
            or config.cache_config.enable_prefix_caching
            or config.model_config.skip_tokenizer_init
            or not p.enable_expert_parallel
            or p.expert_placement_strategy != "linear"
        ):
            raise ValueError(
                "Require static experts, eager, bounded replay and shared Host UVA"
            )
        p.enable_dbo = True
        p.dbo_prefill_token_threshold = 8
        p.dbo_decode_token_threshold = 2
        afd = AFDConfig(
            connector=VA035_CONNECTOR,
            async_dp=True,
            compute_gate_on_attention=True,
            num_attention_ranks=4,
            num_ffn_ranks=4,
            port=int(os.environ["AFD_UNION_PORT"]),
            connector_extra_config={"attn_ranks_per_dp": 1},
        )
        config.additional_config["afd"] = asdict(afd)
        init_workspace_manager(self.device, p.num_ubatches)
        self.model_runner = FlashRunner(config, self.device)
        compilation = get_ascend_config().ascend_compilation_config
        if compilation.enable_static_kernel and not compilation.enable_npugraph_ex:
            initialize_static_kernel_runtime(config, capture=True)
            self._static_kernel_runtime_initialized = True


class FlashRunner(NPUModelRunner):
    # Only the AFD lane coordinates MoE. Native execution dispatch operates
    # locally. The true DP rank remains intact in config and process groups.
    @property
    def dp_size(self):
        return 1

    @property
    def dp_rank(self):
        return 0

    def load_model(self, load_dummy_weights=False, *args, **kwargs):
        if (
            load_dummy_weights
            or self.vllm_config.load_config.load_format != "safetensors"
        ):
            raise ValueError("Expected real safetensors")
        # Keep native vision-free wrapper, weight loader and Engram lifecycle.
        cls = AscendDeepseekV41ForCausalLM
        original = cls.language_model_cls
        cls.language_model_cls = FlashLanguageModel
        try:
            super().load_model(False, *args, **kwargs)
        finally:
            cls.language_model_cls = original
        language = self.model.language_model
        model = language.model
        if (
            not isinstance(language, FlashLanguageModel)
            or not language.use_flashmla
            or not model.has_engram
            or not model.engram_dp_shared_memory
            or model.decoder_replay_layers is None
            or model.decoder_replay_start != 20
            or model.decoder_replay_layers.write_batch_kv is None
            or len(model.layers) != LAYERS
        ):
            raise RuntimeError("FlashMLA, Engram or bounded replay contract missing")
        reserve_flashmla_workspaces(
            model.layers[0].self_attn, self.parallel_config.num_ubatches
        )
        for layer_id in model.local_engram_layer_ids:
            table = model.layers[layer_id].engram.embed_tokens
            if table.dp_size != 1 or table._codes_uva is None:
                raise RuntimeError(
                    f"Engram layer {layer_id} does not use local Host UVA"
                )
        rank = int(os.environ["RANK"])
        conn = AFDConnectorFactory.create_connector(
            rank, self.device.index, self.vllm_config
        )
        if not isinstance(conn, DSV41AsyncMegaAFDConnector) or conn.role_rank != rank:
            raise RuntimeError("Invalid Attention role rank or connector")
        self.connector = conn
        with ExpertCheckpoint(Path(self.model_config.model)) as checkpoint:
            for idx, layer in enumerate(model.layers):
                if not layer.use_deepgemm_mega_mhc or not isinstance(
                    layer.mlp, FlashRemoteMoE
                ):
                    raise RuntimeError(f"Layer {idx} has no async BF16 mHC path")
                layer.mlp.connector = conn
                conn.shared[idx] = checkpoint.shared(idx)
        conn.start()
        conn.store.wait([f"serving/{i}" for i in range(conn.ffn_size)])
        print(
            "AFD_A_MODEL_OK",
            rank,
            "layers",
            LAYERS,
            "Engram",
            model.local_engram_layer_ids,
            flush=True,
        )

    def _dummy_run(self, num_tokens, *args, is_profile=False, **kwargs):
        if is_profile:
            assert self.connector.lane is not None
            num_tokens = min(num_tokens, self.connector.lane.buffer.layout.capacity)
        return super()._dummy_run(num_tokens, *args, is_profile=is_profile, **kwargs)

    def initialize_kv_cache(self, kv_cache_config, kv_cache_allocation_context=None):
        torch.npu.synchronize()
        free, total = torch.npu.mem_get_info()
        self.cold_peak = (
            total - free - torch.npu.memory_reserved() + torch.npu.max_memory_reserved()
        )
        torch.npu.reset_peak_memory_stats()
        with use_npu_ubatch_factory(self):
            super().initialize_kv_cache(kv_cache_config, kv_cache_allocation_context)
        if not isinstance(self.ubatch_runner, DeepseekV41UBatchRunner):
            raise RuntimeError("DBO runner was not installed")
        initialize_kernel_block_table_buffers(
            (
                group
                for stage in self.ubatch_runner.stage_attn_groups
                for groups in stage
                for group in groups
            ),
            self.max_num_reqs + 1,
            [t.gpu.shape[1] for t in self.block_tables.block_tables],
        )
        # Multiple layer views can reference the same physical KV allocation.
        self.physical_kv_bytes = sum(
            {
                t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                for t in self.kv_caches
            }.values()
        )
        if self.physical_kv_bytes <= 0:
            raise RuntimeError("Could not identify resident KV storage")

    def execute_model(self, *args, **kwargs):
        # ForwardContext otherwise attempts a DP count collective even on
        # replay. This local A model has no local routed experts.
        p = self.parallel_config
        original = p.is_moe_model
        p.is_moe_model = False
        try:
            with skip_dp_coordination(), use_async_cam_dbo_dispatch():
                return super().execute_model(*args, **kwargs)
        finally:
            p.is_moe_model = original
