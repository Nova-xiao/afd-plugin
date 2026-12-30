# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A5 eager Mega communication and fused expert backend."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from afd_plugin.connectors.base import AFDConnectorBase, ConnectorExtraInfo
from afd_plugin.validation import is_v41_mega_attention

from .mega_layers import MegaAttentionModel
from .mega_startup import agree_layer_selection
from .mega_weights import pack_layer_weights

if TYPE_CHECKING:
    from torch_npu.npu import Event, Stream
    from vllm.config import VllmConfig

    from afd_plugin.config import AFDConfig
    from afd_plugin.connectors import AFDA2FTransferPayload
    from afd_plugin.connectors.metadata import AFDTransferContext

    from .mega_layers import LayerWeights, MegaModelSpec
    from .ops import AsyncMegaBuffer, Ticket

STARTUP_TIMEOUT = timedelta(minutes=30)
POLL_SECONDS = 0.001
FFN_SUBMISSION_DEPTH = 8
FFN_QUEUE_POLL_SECONDS = 0.0001
# A submitted operator may still wait for work on device. Shutdown must
# give up with an explicit error instead of destroying a live ubatch window.
CLOSE_LOCK_TIMEOUT_SECONDS = 5.0
CLOSE_DEVICE_TIMEOUT_SECONDS = 5.0
CLOSE_PEER_TIMEOUT_SECONDS = 5.0
# Allow Attention to finish asynchronous decode and native worker cleanup while
# the FFN loop can still answer requests. This precedes the local close budgets.
ATTENTION_DRAIN_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class MegaExtraInfo(ConnectorExtraInfo):
    attn_ranks_per_dp: int | None = None

    def to_mapping(self) -> dict[str, int]:
        if self.attn_ranks_per_dp is None:
            return {}
        return {"attn_ranks_per_dp": self.attn_ranks_per_dp}


@dataclass
class MegaLane:
    """The single fused-FFN lane shared by every ubatch."""

    group: dist.ProcessGroup
    buffer: AsyncMegaBuffer
    stream: Stream | None = None
    completions: deque[Event] = field(default_factory=deque)
    drain_failed: bool = False


def validate_mega_config(
    config: VllmConfig, afd: AFDConfig, model: MegaModelSpec
) -> None:
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if (
        get_ascend_device_type() != AscendDeviceType.A5
        or config.model_config.dtype != torch.bfloat16
    ):
        raise ValueError("Mega requires A5 with BF16 input")
    attn, ffn = afd.num_attention_ranks, afd.num_ffn_ranks
    if (attn, ffn) not in ((2, 2), (4, 4)) or model.num_experts % ffn:
        raise ValueError("Async Mega requires 2A2F or 4A4F with evenly sharded experts")
    p = config.parallel_config
    if (
        p.data_parallel_size * p.tensor_parallel_size * p.prefill_context_parallel_size
        != (attn if afd.role == "attention" else ffn)
        or (
            p.pipeline_parallel_size,
            p.decode_context_parallel_size,
        )
        != (1, 1)
        or (
            p.prefill_context_parallel_size != 1
            and not is_v41_mega_attention(config, afd)
        )
        or (
            afd.role == "ffn"
            and (
                p.tensor_parallel_size != 1
                or not p.enable_expert_parallel
                or p.use_sequence_parallel_moe
            )
        )
        or p.expert_placement_strategy != "linear"
        or p.enable_eplb
        or p.enable_elastic_ep
        or p.eplb_config.num_redundant_experts
        or (
            afd.role == "attention"
            and config.scheduler_config.max_num_batched_tokens % p.tensor_parallel_size
        )
    ):
        raise ValueError(
            "Mega requires role DP * TP * PCP equal to its rank count, PP/DCP=1, "
            "TP-aligned Attention token capacity and static FFN EP2 or EP4 "
            "with TP1 and no SP"
        )
    if (p.enable_dbo or p.use_ubatching) and (
        afd.role != "attention" or p.num_ubatches != 2
    ):
        raise ValueError(
            "Mega DBO requires two Attention ubatches and an unbatched FFN"
        )
    if (
        not config.model_config.enforce_eager
        or config.speculative_config is not None
        or not afd.compute_gate_on_attention
        or not afd.async_dp
    ):
        raise ValueError(
            "Mega requires eager ModelRunnerV2, async DP, Attention routing"
        )


class CAMAsyncMegaAFDConnector(AFDConnectorBase):
    extra_info: MegaExtraInfo

    @classmethod
    def parse_extra_config(cls, raw: Mapping[str, Any] | None) -> MegaExtraInfo:
        # Match the base interface: values are unvalidated here and may have
        # any type. Validate them before constructing the typed MegaExtraInfo.
        raw = raw or {}
        if set(raw) - {"attn_ranks_per_dp"}:
            raise ValueError("Unknown Mega connector_extra_config field")
        width = raw.get("attn_ranks_per_dp")
        if "attn_ranks_per_dp" in raw and (type(width) is not int or width < 1):
            raise ValueError("attn_ranks_per_dp must be a positive integer")
        return MegaExtraInfo(width)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        role_rank: int,
    ) -> None:
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
            get_mega_model_spec,
        )

        self.model_spec = get_mega_model_spec(vllm_config)
        self.attn_size = afd_config.num_attention_ranks
        self.ffn_size = afd_config.num_ffn_ranks
        self.world_rank = (
            role_rank if afd_config.role == "attention" else self.attn_size + role_rank
        )
        self.lane: MegaLane | None = None
        # A slot belongs to its ubatch until the matching Recv consumes its ticket.
        self.num_ubatches = 1
        self.ubatch_tickets: list[Ticket | None] = []
        self.layer_ids: list[int] = []
        self.layered_weights: list[LayerWeights] | None = None
        self.layer_slots: dict[int, int] = {}
        # The FFN loop and shutdown run on different threads. A step must finish
        # before close destroys the windows it submits into, and no step may
        # submit once close started.
        self._step_lock = threading.Lock()
        self._closed = False
        self._shutdown_store: dist.Store | None = None

    @property
    def is_initialized(self) -> bool:
        return self.lane is not None

    def prepare_layers(self, weights: Mapping[int, LayerWeights]) -> None:
        """Accept model-extracted, Mega-formatted tensors indexed by layer ID."""
        self.layered_weights = pack_layer_weights(weights)
        self.layer_ids = sorted(weights)

    def init_from_attention_model(self, model: torch.nn.Module) -> None:
        """Collect the shared expert bank before joining the A/F rendezvous."""
        if self.is_initialized:
            return
        error = None
        try:
            if not isinstance(model, MegaAttentionModel):
                raise TypeError(
                    "Mega Attention model must provide get_mega_shared_weights"
                )
            self.prepare_layers(model.get_mega_shared_weights())
        except Exception as exc:
            # FFN peers must also see a failed conversion before window creation.
            error = exc
        self.init_afd_connector(preparation_error=error)

    def init_afd_connector(self, *, preparation_error: Exception | None = None) -> None:
        if self.is_initialized:
            return
        self._closed = False
        from afd_plugin.distributed.afd_process_group import (
            DefaultProcessGroupSwitcher,
            init_afd_process_group,
        )

        from . import ops
        from .ops.mega.async_mega import CAPACITY

        self.ops = ops
        model = self.model_spec
        topology = (self.attn_size, self.ffn_size)
        shape = ops.MegaShape(
            model.hidden_size, model.intermediate_size, model.num_experts, model.top_k
        )
        attention = self.afd_config.role == "attention"
        parallel = self.vllm_config.parallel_config

        def initialize_startup(store: dist.Store) -> None:
            store.set_timeout(STARTUP_TIMEOUT)
            width = (
                parallel.tensor_parallel_size * parallel.prefill_context_parallel_size
                if attention
                else 0
            )
            dbo = attention and (parallel.enable_dbo or parallel.use_ubatching)
            store.set(
                f"tp/{self.world_rank}",
                f"{width} {self.extra_info.attn_ranks_per_dp or 0} {int(dbo)}",
            )
            widths = [
                tuple(map(int, store.get(f"tp/{i}").split()))
                for i in range(self.attn_size + self.ffn_size)
            ]
            self.attn_ranks_per_dp = widths[0][0]
            if (
                self.attn_ranks_per_dp not in (1, 2, 4)
                or self.attn_size % self.attn_ranks_per_dp
                or any(
                    (actual, enabled) != (self.attn_ranks_per_dp, widths[0][2])
                    for actual, _, enabled in widths[: self.attn_size]
                )
                or any(
                    declared not in (0, self.attn_ranks_per_dp)
                    for _, declared, _ in widths
                )
            ):
                raise ValueError("Inconsistent Attention TP * PCP or ubatching")
            self.num_ubatches = 1 + widths[0][2]
            # Profile and decode may use one slot even when DBO is configured.
            # Report local build or preparation errors before HCCL registration.
            error = preparation_error
            if error is None:
                try:
                    if (
                        attention
                        and self.vllm_config.scheduler_config.max_num_batched_tokens
                        > CAPACITY * parallel.tensor_parallel_size
                    ):
                        raise ValueError(
                            f"Mega slot holds {CAPACITY} local rows. "
                            "Increase AFD_MAX_MBT or lower max_num_batched_tokens"
                        )
                    ops.precompile_async(
                        arch=3510,
                        shape=shape,
                        topology=topology,
                        attn_ranks_per_dp=self.attn_ranks_per_dp,
                    )
                except Exception as exc:
                    error = exc
            self.layer_slots = agree_layer_selection(
                store,
                self.attn_size,
                self.ffn_size,
                self.world_rank,
                self.layer_ids,
                timeout=STARTUP_TIMEOUT,
                preparation_error=error,
            )
            store.set_timeout(STARTUP_TIMEOUT)
            stores.append(store)

        stores: list[dist.Store] = []
        group = init_afd_process_group(
            backend="hccl",
            init_method=f"tcp://{self.afd_config.host}:{self.afd_config.port}",
            world_size=self.attn_size + self.ffn_size,
            rank=self.world_rank,
            group_name="afd_mega",
            timeout=STARTUP_TIMEOUT,
            store_callback=initialize_startup,
        )
        try:
            store = stores[0]
            self._shutdown_store = dist.PrefixStore("shutdown", store)
            with DefaultProcessGroupSwitcher(dist.group.WORLD, group):
                buffer = ops.AsyncMegaBuffer(
                    group,
                    shape=shape,
                    topology=topology,
                    attn_ranks_per_dp=self.attn_ranks_per_dp,
                    clamp=model.clamp,
                    union_store=store,
                )
                assert self.layered_weights is not None
                buffer.bind_weights(self.layered_weights)
            lane = MegaLane(group, buffer)
            self.ubatch_tickets = [None] * self.num_ubatches
            if not attention:
                lane.stream = torch.npu.Stream()
                lane.stream.wait_stream(torch.npu.current_stream())
            self.lane = lane
        except Exception:
            dist.destroy_process_group(group)
            raise

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: torch.Tensor,
    ) -> None:
        stage = context.metadata.stage_idx
        if not 0 <= stage < self.num_ubatches:
            raise RuntimeError("Unexpected Mega Attention ubatch")
        lane = self.lane
        assert lane is not None
        if self.ubatch_tickets[stage] is not None:
            raise RuntimeError("Mega eager supports one outstanding ticket per ubatch")
        layer = self.layer_slots[context.metadata.layer_idx]
        rows = hidden_states.shape[0]
        inputs = lane.buffer.acquire(stage, rows)
        if rows:
            import torch_npu

            quant, scale = torch_npu.npu_dynamic_mx_quant(
                hidden_states.contiguous(), dst_type=torch.float8_e4m3fn
            )
            inputs.x.view(torch.uint8).copy_(quant.view(torch.uint8))
            inputs.x_sf.copy_(
                scale.contiguous().view(torch.int16).reshape_as(inputs.x_sf)
            )
            inputs.topk_idx.copy_(kwargs["topk_ids"])
            inputs.topk_weights.copy_(kwargs["topk_weights"])
        # Empty shards still participate in the logical DP's layer and generation.
        self.ubatch_tickets[stage] = self.ops.async_attn_send(lane.buffer, stage, layer)

    def recv_ffn_output(
        self, ref_tensor: torch.Tensor | None = None, ubatch_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        if not 0 <= ubatch_idx < self.num_ubatches:
            raise RuntimeError("Unexpected Mega Attention ubatch")
        ticket = self.ubatch_tickets[ubatch_idx]
        if ticket is None:
            raise RuntimeError("Mega combine requires the matching ubatch ticket")
        assert self.lane is not None
        output = self.ops.async_attn_recv(self.lane.buffer, ticket)
        self.ubatch_tickets[ubatch_idx] = None
        return output

    def execute_next_experts(self) -> None:
        with self._step_lock:
            if self._closed:
                return
            lane = self.lane
            assert lane is not None
            # In stream order, the oldest event frees the next submission slot.
            full = len(lane.completions) == FFN_SUBMISSION_DEPTH
            if not full or lane.completions[0].query():
                assert lane.stream is not None
                with torch.npu.stream(lane.stream):
                    self.ops.async_mega_ffn(lane.buffer)
                    completion = (
                        lane.completions.popleft() if full else torch.npu.Event()
                    )
                    completion.record(lane.stream)
                    lane.completions.append(completion)
                return
        time.sleep(FFN_QUEUE_POLL_SECONDS)

    def recv_attn_output(
        self, ubatch_idx: int = 0, **kwargs: Any
    ) -> AFDA2FTransferPayload:
        raise RuntimeError(
            "Mega FFN runs recv, compute and send in execute_next_experts"
        )

    def send_ffn_output(
        self, ffn_output: torch.Tensor, context: AFDTransferContext, **kwargs: Any
    ) -> None:
        raise RuntimeError("Mega FFN sends results inside fused_moe")

    def stop_after_attention(self) -> None:
        """Keep serving until no Attention rank can publish more work."""
        lane = self.lane
        assert lane is not None
        # EngineCore and the worker can both request shutdown. A failed wait
        # must not restart its budget or let a late peer release the window.
        if lane.drain_failed:
            raise RuntimeError("Mega Attention did not drain; retain resources")
        store = self._shutdown_store
        if store is None:
            raise RuntimeError("Mega shutdown store is unavailable; retain resources")
        try:
            store.wait(
                [f"drained/{rank}" for rank in range(self.attn_size)],
                timedelta(seconds=ATTENTION_DRAIN_TIMEOUT_SECONDS),
            )
        except (RuntimeError, TimeoutError, OSError) as exc:
            lane.drain_failed = True
            raise RuntimeError(
                "Mega Attention did not drain; retain resources"
            ) from exc

    def close(self) -> None:
        # Wait for an in-flight step and block later ones: this connector is
        # closed by the worker while the FFN loop may still be submitting.
        if not self._step_lock.acquire(timeout=CLOSE_LOCK_TIMEOUT_SECONDS):
            raise RuntimeError(
                "Mega FFN step did not return; retain resources until it exits"
            )
        try:
            self._closed = True
            if self.lane is not None:
                if any(ticket is not None for ticket in self.ubatch_tickets) or any(
                    slot.rows is not None for slot in self.lane.buffer.slots
                ):
                    raise RuntimeError("Mega receive is pending; retain resources")
                self._wait_device_idle()
                self._finish_window(self.lane.buffer)
                dist.destroy_process_group(self.lane.group)
                self.lane = None
            self.layer_ids.clear()
            self.layered_weights = None
            self.layer_slots.clear()
        finally:
            self._step_lock.release()

    def _finish_window(self, buffer: AsyncMegaBuffer) -> None:
        """Let A close device queues before F waits for its final pending claims."""
        store = self._shutdown_store
        if store is None:
            raise RuntimeError("Mega shutdown store is unavailable; retain resources")
        timeout = CLOSE_PEER_TIMEOUT_SECONDS
        try:
            if self.world_rank < self.attn_size:
                # FFN can stop posting only after every slot's Recv has completed.
                store.set_timeout(timedelta(seconds=CLOSE_PEER_TIMEOUT_SECONDS))
                store.set(f"drained/{self.world_rank}", "1")
                timeout += (
                    ATTENTION_DRAIN_TIMEOUT_SECONDS
                    + CLOSE_LOCK_TIMEOUT_SECONDS
                    + CLOSE_DEVICE_TIMEOUT_SECONDS
                )
            assert buffer.union_store is not None
            buffer.union_store.set_timeout(timedelta(seconds=timeout))
            buffer.finish()
        except (RuntimeError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                "Mega peers did not confirm shutdown; retain resources"
            ) from exc

    def _wait_device_idle(self) -> None:
        """Wait for submitted work with a deadline; keep the windows on timeout."""
        assert self.lane is not None
        # Recv consumes its Python ticket as soon as it queues work. DBO slots
        # can complete on different streams from the one running close().
        pending = [
            slot.last for slot in self.lane.buffer.slots if slot.last is not None
        ]
        if self.lane.stream is not None:
            # A marker at the tail covers every submitted FFN call.
            pending.append(self.lane.stream.record_event())
        current = torch.npu.Event()
        current.record()
        pending.append(current)
        deadline = time.monotonic() + CLOSE_DEVICE_TIMEOUT_SECONDS
        while not all(event.query() for event in pending):
            if time.monotonic() >= deadline:
                raise RuntimeError("Mega device work did not stop; retain resources")
            time.sleep(POLL_SECONDS)
