# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""VA035 Flash 1017 transport with one DeepGEMM endpoint per rank."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_yield

from afd_plugin.config import VA035_CONNECTOR
from afd_plugin.connectors.base import AFDConnectorBase
from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
from afd_plugin.distributed.afd_process_group import (
    DefaultProcessGroupSwitcher,
    init_afd_process_group,
)

from .connector import (
    FFN_QUEUE_POLL_SECONDS,
    FFN_SUBMISSION_DEPTH,
    STARTUP_TIMEOUT,
    MegaExtraInfo,
)
from .mega_startup import agree_layer_selection, wait_for_mega_peers

if TYPE_CHECKING:
    from afd_deep_gemm.mega.async_mega import AsyncMegaBuffer, Layer, Ticket
    from torch_npu.npu import Event


class DSV41AsyncMegaAFDConnector(AFDConnectorBase):
    """Each DBO stage owns one slot. Each F services both slots on one stream."""

    use_router_config = True

    @classmethod
    def parse_extra_config(cls, raw) -> MegaExtraInfo:
        if raw and (
            set(raw) != {"attn_ranks_per_dp"}
            or type(raw["attn_ranks_per_dp"]) is not int
            or raw["attn_ranks_per_dp"] != 1
        ):
            raise ValueError("VA035 Flash requires attn_ranks_per_dp=1")
        return MegaExtraInfo(1)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.afd_config
        self.attn_size, self.ffn_size = cfg.num_attention_ranks, cfg.num_ffn_ranks
        self.attention = cfg.is_attention_server
        self.world_rank = (
            self.role_rank if self.attention else self.attn_size + self.role_rank
        )
        p = self.vllm_config.parallel_config
        model = self.vllm_config.model_config.hf_text_config
        if (
            cfg.connector != VA035_CONNECTOR
            or (
                self.attn_size,
                self.ffn_size,
                p.data_parallel_size,
                p.tensor_parallel_size,
                p.prefill_context_parallel_size,
            )
            != (4, 4, 4, 1, 1)
            or (self.attention and (not p.enable_dbo or p.num_ubatches != 2))
        ):
            raise ValueError("Use VA035 4A4F DP4 TP1 CP1 with Attention DBO2")
        if (
            model.hidden_size,
            model.moe_intermediate_size,
            model.n_routed_experts,
            model.num_experts_per_tok,
            model.n_shared_experts,
        ) != (5120, 2304, 384, 6, 1):
            raise ValueError("Expected Flash 1017 mixed expert geometry")
        self.clamp = float(model.swiglu_limit)
        self.mbt = self.vllm_config.scheduler_config.max_num_batched_tokens
        self.capacity = (self.mbt + 1) // 2
        self.buffer: AsyncMegaBuffer | None = None
        self.weights: dict[int, Layer] = {}
        self.pending: list[Ticket | None] = [None, None]
        self.force_eplb_ids: torch.Tensor | None = None
        self.abort = threading.Event()
        self.dispatched = self.combined = 0
        self.trace: list[tuple[int, int, int]] | None = None
        self.audit = None
        self.receipts: list[torch.Tensor] = []
        self.ffn_profiles: list[torch.Tensor] = []

    @property
    def is_initialized(self) -> bool:
        return self.buffer is not None

    def init_afd_connector(self) -> None:
        if self.is_initialized:
            return
        import afd_deep_gemm as dg
        from afd_deep_gemm.mega import async_mega as spec

        self.ops = dg
        self.merge_capacity = dg._C._async_merge_capacity
        self.merge_limit = int(os.environ.get("AFD_DG_MERGE_LIMIT", "4"))
        max_mbt = dg._C._async_max_mbt
        if not 1 <= self.mbt <= max_mbt <= 2 * spec.CAPACITY:
            raise ValueError(f"Invalid MBT {self.mbt} for DG build maximum {max_mbt}")
        if (
            self.merge_capacity != spec.ATTENTION * spec.SLOTS
            or not 1 <= self.merge_limit <= self.merge_capacity
        ):
            raise ValueError(
                f"Invalid DG limit {self.merge_limit}, capacity {self.merge_capacity}"
            )

        def startup(store):
            self.store = store
            self.layer_slots = agree_layer_selection(
                store,
                self.attn_size,
                self.ffn_size,
                self.world_rank,
                list(self.weights),
                timeout=STARTUP_TIMEOUT,
                preparation_error=None
                if self.weights
                else ValueError("Missing expert weights"),
            )
            store.set_timeout(STARTUP_TIMEOUT)
            # The FFN workspace also determines where each sender writes its
            # inbox. Check every endpoint before exposing any peer address.
            layout = (
                f"{spec.CAPACITY}/{self.merge_capacity}/{spec.NBYTES}/"
                f"{max_mbt}/{self.mbt}/{self.merge_limit}"
            ).encode()
            store.set(f"dg_layout/{self.world_rank}", layout)
            for rank in range(self.attn_size + self.ffn_size):
                if store.get(f"dg_layout/{rank}") != layout:
                    raise ValueError(f"DG workspace mismatch at rank {rank}")
            if set(self.weights) != self.layer_slots.keys():
                raise ValueError("Shared and routed layers disagree")

        group = init_afd_process_group(
            backend="hccl",
            init_method=f"tcp://{self.afd_config.host}:{self.afd_config.port}",
            world_size=self.attn_size + self.ffn_size,
            rank=self.world_rank,
            group_name="afd_mega",
            timeout=STARTUP_TIMEOUT,
            store_callback=startup,
        )
        try:
            with DefaultProcessGroupSwitcher(dist.group.WORLD, group):
                self.buffer = dg.AsyncMegaBuffer(
                    group, attn_ranks_per_dp=1, clamp=self.clamp, union_store=self.store
                )
                self.source_order = self.buffer.source_order
                self.dispatch_rows_per_step = self.buffer.dispatch_rows_per_step
                self.combine_rows_per_step = self.buffer.combine_rows_per_step
                self.combine_inflight_groups = self.buffer.combine_inflight_groups
                self.dispatch_mesh_aivs = self.buffer.dispatch_mesh_aivs
                self.combine_p1_aivs = self.buffer.combine_p1_aivs
                self.dispatch_p1_aivs = self.buffer.dispatch_p1_aivs
                self.combine_mesh_aivs = self.buffer.combine_mesh_aivs
                self.dispatch_dedup = self.buffer.dispatch_dedup
                self.send_bucket = self.buffer.send_bucket
                self.early_reduce = self.buffer.early_reduce
                self.combine_compress = self.buffer.combine_compress
                self.dispatch_transport = self.buffer.dispatch_transport
                self.combine_transport = self.buffer.combine_transport
                if not self.attention:
                    self.buffer.endpoint.set_merge_limit(self.merge_limit)
                self.buffer.bind_weights([self.weights[i] for i in self.layer_slots])
            self.weights.clear()
            if self.attention and self.use_router_config:
                self._prepare_router()
            if not self.attention:
                self.stream = torch.npu.Stream()
                self.stream.wait_stream(torch.npu.current_stream())
            wait_for_mega_peers(self.store, "bound", self.world_rank, group.size())
        except Exception as exc:
            self.buffer = None
            try:
                dist.destroy_process_group(group)
            except Exception as cleanup_error:
                exc.add_note(f"DG group cleanup failed: {cleanup_error}")
            raise
        print(
            "AFD_READY",
            self.world_rank,
            "DG capacity",
            self.capacity,
            "layers",
            len(self.layer_slots),
            flush=True,
        )

    def _prepare_router(self) -> None:
        from vllm_ascend.ascend_config import get_ascend_config

        if get_ascend_config().enable_force_eplb:
            from vllm_ascend.ops.fused_moe.force_eplb import _build_round_robin_topk

            model = self.vllm_config.model_config.hf_text_config
            top_k, experts = model.num_experts_per_tok, model.n_routed_experts
            self.force_eplb_ids = _build_round_robin_topk(
                num_tokens=self.capacity + (experts + top_k - 1) // top_k,
                top_k=top_k,
                num_logical_experts=experts,
                ep_size=self.ffn_size,
                ep_rank=0,
                dtype=torch.int64,
                device=torch.device("npu", torch.npu.current_device()),
            ).flatten()

    def send_attn_output(
        self, hidden_states: torch.Tensor, context: AFDTransferContext, **kwargs
    ) -> None:
        import torch_npu

        self._check_abort()
        stage, layer = context.metadata.stage_idx, context.metadata.layer_idx
        rows = hidden_states.shape[0]
        if self.buffer is None or not 0 < rows <= self.capacity or stage not in (0, 1):
            raise RuntimeError(
                f"Invalid DG rows {rows} at layer {layer}, stage {stage}"
            )
        if self.pending[stage] is not None:
            raise RuntimeError("Unconsumed DeepGEMM ticket")
        layer_slot = self.layer_slots[layer]
        ids = kwargs["topk_ids"]
        if self.force_eplb_ids is not None:
            experts = self.vllm_config.model_config.hf_text_config.n_routed_experts
            start = (ids.numel() + 1) * self.role_rank % experts
            ids = self.force_eplb_ids.narrow(0, start, ids.numel()).view_as(ids)
        inputs = self.buffer.acquire(stage, rows)
        quant, scale = torch_npu.npu_dynamic_mx_quant(
            hidden_states.contiguous(), dst_type=torch.float8_e4m3fn
        )
        inputs.x.view(torch.uint8).copy_(quant.view(torch.uint8))
        inputs.x_sf.copy_(scale.contiguous().view(torch.int16).reshape_as(inputs.x_sf))
        inputs.topk_idx.copy_(ids)
        inputs.topk_weights.copy_(kwargs["topk_weights"])
        self.pending[stage] = self.ops.async_attn_send(self.buffer, stage, layer_slot)
        self.dispatched += 1
        if self.trace is not None:
            self.trace.append((layer, stage, rows))

    def recv_ffn_output(
        self, ref_tensor: torch.Tensor | None = None, ubatch_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        self._check_abort()
        if self.buffer is None or ubatch_idx not in (0, 1):
            raise RuntimeError("Invalid DeepGEMM receive")
        ticket = self.pending[ubatch_idx]
        if ticket is None:
            raise RuntimeError("Missing matching DeepGEMM ticket")
        output = self.ops.async_attn_recv(self.buffer, ticket)
        if self.audit is not None:
            inputs = self.buffer.slots[ubatch_idx].inputs
            self.audit.observe(ticket.layer, ubatch_idx, inputs, output)
        self.pending[ubatch_idx] = None
        self.combined += 1
        return output

    def exchange(
        self,
        layer: int,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        stage = dbo_current_ubatch_id()
        context = AFDTransferContext(AFDTransferMetadata(layer, stage, [x.shape[0]]))
        self.send_attn_output(x, context, topk_ids=ids, topk_weights=weights)
        dbo_yield()
        return self.recv_ffn_output(ubatch_idx=stage)

    def _check_abort(self) -> None:
        if self.abort.is_set():
            raise RuntimeError("VA035 worker group aborted; skip collective drain")

    def serve(self, *, verify_idle: bool = False) -> None:
        """Prepost on one stream. Only the device chooses a ready DP and slot."""
        from afd_deep_gemm.mega.async_mega import RECEIPT_WORDS

        buffer = self.buffer
        assert buffer is not None

        profile_words = buffer.profile_words if buffer.ffn_profile else 0

        def post_ffn() -> None:
            receipt = torch.empty(
                (self.merge_capacity, RECEIPT_WORDS), dtype=torch.int32, device="npu"
            )
            profile = None
            if buffer.ffn_profile:
                profile = torch.empty(profile_words, dtype=torch.int64, device="npu")
                self.ffn_profiles.append(profile)
            self.ops.async_mega_ffn(buffer, receipt, profile=profile)
            self.receipts.append(receipt)

        done = [f"done/{i}" for i in range(self.attn_size)]
        if verify_idle:
            # Smoke senders wait for every F to advertise readiness. This
            # guarantees a real idle return even with a cold kernel cache.
            self._check_abort()
            with torch.npu.stream(self.stream):
                post_ffn()
                if self.receipts[-1][0].cpu().tolist() != [0, -1, 0, 0, 0]:
                    raise RuntimeError("Expected idle FFN receipt before smoke")
        self.store.set(f"serving/{self.role_rank}", "1")
        if verify_idle:
            # In smoke only, guarantee both slots on every A are ready for
            # the first claim. Production never waits for extra sources.
            self.store.wait([f"smoke_ready/{i}" for i in range(self.attn_size)])
        pending: deque[Event] = deque()
        # One host wait per run, independent of the number of layers or
        # active DBO slots. Keep TCPStore reads off the submission thread.
        drained = threading.Event()
        failures: list[Exception] = []

        def await_drain() -> None:
            try:
                self.store.wait(done, STARTUP_TIMEOUT)
            except Exception as error:
                failures.append(error)
            finally:
                drained.set()

        waiter = threading.Thread(target=await_drain, name="dg-drain", daemon=True)
        waiter.start()
        with torch.npu.stream(self.stream):
            while not drained.is_set():
                self._check_abort()
                if len(pending) == FFN_SUBMISSION_DEPTH and not pending[0].query():
                    time.sleep(FFN_QUEUE_POLL_SECONDS)
                    continue
                post_ffn()
                event = (
                    pending.popleft()
                    if len(pending) == FFN_SUBMISSION_DEPTH
                    else torch.npu.Event()
                )
                event.record(self.stream)
                pending.append(event)
        waiter.join()
        if failures:
            raise RuntimeError("Failed waiting for Attention drain") from failures[0]
        self.close()

    def recv_attn_output(self, *args, **kwargs):
        raise RuntimeError("DeepGEMM receives inside async_mega_ffn")

    def send_ffn_output(self, *args, **kwargs):
        raise RuntimeError("DeepGEMM sends inside async_mega_ffn")

    def close(self) -> None:
        if self.buffer is None:
            return
        self._check_abort()
        if self.attention:
            if self.dispatched != self.combined or any(self.pending):
                raise RuntimeError("Unconsumed DG tickets before drain")
            torch.npu.synchronize()
            self._check_abort()
            self.store.set(f"done/{self.role_rank}", str(self.dispatched))
        self._check_abort()
        group = self.buffer.group
        with DefaultProcessGroupSwitcher(dist.group.WORLD, group):
            self.buffer.finish()
        self.buffer = None
        wait_for_mega_peers(self.store, "drain", self.world_rank, group.size())
        dist.destroy_process_group(group)
