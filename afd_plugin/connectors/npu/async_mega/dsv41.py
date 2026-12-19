# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Single-window A5 transport for offline Flash, including bounded shutdown."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_yield

from afd_plugin.config import VA035_CONNECTOR
from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata

from .connector import FFN_SUBMISSION_DEPTH, STARTUP_TIMEOUT, CAMAsyncMegaAFDConnector
from .mega_layers import MegaModelSpec
from .mega_startup import wait_for_mega_peers

if TYPE_CHECKING:
    from .mega_layers import LayerWeights
    from .mega_runtime import DispatchTicket, SplitBuffer


class DSV41AsyncMegaAFDConnector(CAMAsyncMegaAFDConnector):
    """Every Send reserves a snapshot. Recv uses the corresponding layer and stage."""

    shared_experts = 1
    use_store_barriers = True

    @staticmethod
    def model_spec_for(config) -> MegaModelSpec:
        model = config.model_config.hf_text_config
        geometry = (
            model.hidden_size,
            model.moe_intermediate_size,
            model.n_routed_experts,
            model.num_experts_per_tok,
        )
        if geometry != (5120, 2304, 384, 6) or model.n_shared_experts != 1:
            raise ValueError("Expected Flash 1017 mixed expert geometry")
        return MegaModelSpec(
            *geometry, activation_parameters=(float(model.swiglu_limit), 1.702, 1.0)
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.afd_config.connector != VA035_CONNECTOR:
            raise ValueError("Wrong connector for VA035")
        self.shared: dict[int, LayerWeights] = {}
        self.pending_layers = [-1, -1]
        self.dispatched = self.combined = 0
        self.trace: list[tuple[int, int, int]] | None = None
        self.audit = None
        self.counts: list[torch.Tensor] = []

    @property
    def submissions(self):
        return len(self.counts)

    def post(self):
        counts = self.execute_next_experts()
        if counts is not None:
            self.counts.append(counts)

    def start(self) -> None:
        self.init_afd_connector()
        if self.lane is None or self.lane.buffer.shared_experts != 1:
            raise RuntimeError("Missing shared expert snapshot")
        if self.afd_config.is_attention_server and (
            self.num_ubatches != 2 or set(self.layer_slots) != self.shared.keys()
        ):
            raise RuntimeError("A/F layers or DBO stages disagree")
        assert self._shutdown_store is not None
        self.store = self._shutdown_store
        self.store.set_timeout(STARTUP_TIMEOUT)
        print(
            "AFD_READY",
            self.world_rank,
            "capacity",
            self.lane.buffer.layout.capacity,
            "layers",
            len(self.layer_slots),
            "shared",
            self.shared_experts,
            flush=True,
        )

    def exchange(
        self, layer: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        stage = dbo_current_ubatch_id()
        rows = x.shape[0]
        if self.lane is None or not 0 < rows <= self.lane.buffer.layout.capacity:
            raise RuntimeError(
                f"Invalid AFD rows {rows} at layer {layer}, stage {stage}"
            )
        if self.pending_layers[stage] != -1:
            raise RuntimeError("Attempt to overwrite an outstanding shared snapshot")
        self.pending_layers[stage] = layer
        context = AFDTransferContext(AFDTransferMetadata(layer, stage, [rows]))
        self.send_attn_output(x, context, topk_ids=ids, topk_weights=weights)
        self.dispatched += 1
        if self.trace is not None:
            self.trace.append((layer, stage, rows))
        # One handoff per layer, including the empty-tail counterpart. The peer
        # issues our Recv on the same compute stream before its next Send.
        dbo_yield()
        output = self.recv_ffn_output(ubatch_idx=stage)
        self.ubatch_outputs[stage] = None
        return output

    def combine(
        self, ticket: DispatchTicket, buffer: SplitBuffer, stage: int
    ) -> torch.Tensor:
        layer = self.pending_layers[stage]
        if (
            layer < 0
            or not ticket.snapshot_data.numel()
            or not ticket.snapshot_scales.numel()
        ):
            raise RuntimeError("Missing Send snapshot or layer owner")
        parts = self.shared[layer]
        output = self.ops.atten_recv(ticket, buffer, *parts)
        self.combined += 1
        self.pending_layers[stage] = -1
        if self.audit is not None:
            self.audit.observe(layer, stage, ticket, output)
        return output

    def serve(self) -> None:
        """Keep F posted until every A stream has consumed its final result."""
        done = [f"done/{i}" for i in range(self.attn_size)]
        self.store.set(f"serving/{self.role_rank}", "1")
        deadline = time.monotonic() + STARTUP_TIMEOUT.total_seconds()
        while not self.store.check(done):
            if time.monotonic() > deadline:
                raise TimeoutError("A did not finish within the service deadline")
            for _ in range(FFN_SUBMISSION_DEPTH):
                self.post()
        self.store.set(f"posted/{self.role_rank}", str(self.submissions))
        target = self.drain_target()
        while self.submissions < target:
            self.post()
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out posting remaining F drain tasks")
        self.finish()

    def drain_target(self) -> int:
        return max(int(self.store.get(f"posted/{i}")) for i in range(self.ffn_size))

    def drain(self) -> None:
        # SplitClaimNextDp polls indefinitely. Account for *successful launches*
        # instead of assuming every F has exactly eight outstanding kernels.
        torch.npu.synchronize()
        if self.dispatched != self.combined or any(self.ubatch_tickets):
            raise RuntimeError("Unconsumed AFD tickets before drain")
        self.store.set(f"done/{self.role_rank}", str(self.dispatched))
        total = sum(int(self.store.get(f"done/{i}")) for i in range(self.attn_size))
        posts = self.drain_target()
        extra = posts - total
        if not 0 <= extra <= FFN_SUBMISSION_DEPTH:
            raise RuntimeError(
                f"AFD dispatch count {total} inconsistent with {posts} F launches"
            )
        if self.role_rank == 0 and extra:
            assert self.lane is not None
            device = self.lane.buffer.context.device
            x = torch.zeros(
                (1, self.model_spec.hidden_size), device=device, dtype=torch.bfloat16
            )
            ids = torch.arange(self.model_spec.top_k, device=device, dtype=torch.int32)[
                None, :
            ]
            weights = torch.zeros_like(ids, dtype=torch.float32)
            for _ in range(extra):
                self.exchange(0, x, ids, weights)
        self.finish()

    def finish(self) -> None:
        assert self.lane is not None
        torch.npu.synchronize()
        wait_for_mega_peers(
            self.store, "drain", self.world_rank, self.attn_size + self.ffn_size
        )
        self.close()
