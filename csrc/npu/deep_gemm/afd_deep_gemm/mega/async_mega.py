"""Single-node 4A4F UBMEM endpoint and two independent DBO slot lifetimes."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist

from .. import _C

(
    ATTENTION,
    OWNERS,
    SLOTS,
    CAPACITY,
    LAYERS,
    HIDDEN,
    TOPK,
    LOCAL,
    NBYTES,
    RECEIPT_WORDS,
) = _C._async_dims
MAX_GENERATION = (1 << 32) - 1
DEFAULT_CLAMP = 10.0
SOURCE_ORDERS = ("contiguous", "interleaved")
DISPATCH_TRANSPORTS = COMBINE_TRANSPORTS = ("mte", "urma")
Pair = tuple[torch.Tensor, torch.Tensor]
Layer = tuple[Pair, Pair]


def profile_level(*, collective: bool = False) -> int:
    value = os.environ.get("AFD_DG_FFN_PROFILE", "0")
    if value in ("0", "1", "2"):
        return int(value)
    if collective:
        return -1  # Encoded as zero for the joint configuration check.
    raise ValueError("AFD_DG_FFN_PROFILE must be 0, 1 or 2")


def profile_enabled() -> bool:
    return profile_level() != 0


def comm_rows_per_step(
    dispatch: int | None = None,
    combine: int | None = None,
    *,
    collective: bool = False,
) -> tuple[int, int]:
    """Encode invalid settings as zero until every rank has joined the check."""

    def read(name: str, override: int | None) -> int:
        if override is None:
            raw = os.environ.get(name, "2")
            if len(raw) == 1 and "1" <= raw <= "8":
                return int(raw)
        elif type(override) is int and 1 <= override <= 8:
            return override
        if collective:
            return 0
        raise ValueError(f"{name} must be an integer in 1..8")

    return (
        read("AFD_DG_DISPATCH_ROWS_PER_STEP", dispatch),
        read("AFD_DG_COMBINE_ROWS_PER_STEP", combine),
    )


def selected_combine_groups(
    transport: str, override: int | None = None, *, collective: bool = False
) -> int:
    """Defer invalid per-rank settings to the joint check during startup."""
    if override is None:
        raw = os.environ.get("AFD_DG_COMBINE_INFLIGHT_GROUPS", "1")
        override = int(raw) if raw in ("1", "2", "3") else 0
    if type(override) is int and 1 <= override <= (3 if transport == "urma" else 1):
        return override
    if collective:
        return 0
    raise ValueError(
        "AFD_DG_COMBINE_INFLIGHT_GROUPS must be 1 for MTE or 1..3 for URMA"
    )


def selected_dedup(
    override: bool | None = None, *, collective: bool = False
) -> bool | None:
    if override is None:
        raw = os.environ.get("AFD_DG_DISPATCH_DEDUP", "0")
        if raw in ("0", "1"):
            return raw == "1"
    elif isinstance(override, bool):
        return override
    if collective:
        return None
    raise ValueError("AFD_DG_DISPATCH_DEDUP must be 0 or 1")


def selected_dispatch(override: str | None) -> str:
    if override is not None:
        return override
    return os.environ.get("AFD_DG_DISPATCH_TRANSPORT", "mte")


def selected_transport(override: str | None) -> str:
    if override is not None:
        return override
    return os.environ.get("AFD_DG_COMBINE_TRANSPORT", "mte")


class Inputs(NamedTuple):
    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor


@dataclass(frozen=True)
class Ticket:
    source: int
    slot: int
    generation: int
    layer: int
    rows: int

    @property
    def tag(self) -> int:
        return _C._async_ticket(self.generation, self.layer, self.rows)


@dataclass
class Slot:
    inputs: Inputs
    generation: int = 0
    rows: int | None = None
    pending: Ticket | None = None
    last: torch.npu.Event | None = None
    producer: int | None = None


class AsyncMegaBuffer:
    """Construct collectively, bind packed weights once and drain together.

    Ranks 0..3 serve attention. Ranks 4..7 own consecutive groups of 96 experts.
    A slot has a single host producer. FFN submissions use one stream per F.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        attn_ranks_per_dp: int = 1,
        clamp: float = DEFAULT_CLAMP,
        union_store: dist.Store | None = None,
        source_order: str | None = None,
        dispatch_transport: str | None = None,
        dispatch_dedup: bool | None = None,
        combine_transport: str | None = None,
        dispatch_rows_per_step: int | None = None,
        combine_rows_per_step: int | None = None,
        combine_inflight_groups: int | None = None,
    ):
        if group.size() != ATTENTION + OWNERS or not 0 <= group.rank() < group.size():
            raise ValueError("Expected an ordered A0..3,F0..3 HCCL group")
        self.group = group
        self.rank = group.rank()
        self.device = torch.npu.current_device()
        # Agree before registering memory, including on invalid settings. No
        # host collective or environment lookup in Send, FFN or Recv.
        width = attn_ranks_per_dp
        if source_order is None:
            source_order = os.environ.get("AFD_DG_SOURCE_ORDER", "contiguous")
        dispatch = selected_dispatch(dispatch_transport)
        dedup = selected_dedup(dispatch_dedup, collective=True)
        transport = selected_transport(combine_transport)
        self.ffn_profile = profile_level(collective=True)
        self.dispatch_rows_per_step, self.combine_rows_per_step = comm_rows_per_step(
            dispatch_rows_per_step, combine_rows_per_step, collective=True
        )
        self.combine_inflight_groups = selected_combine_groups(
            transport, combine_inflight_groups, collective=True
        )
        config = [
            1 + self.ffn_profile,
            0 if dedup is None else 1 + int(dedup),
            width if type(width) is int and width in (1, 2, 4) else 0,
            SOURCE_ORDERS.index(source_order) + 1
            if source_order in SOURCE_ORDERS
            else 0,
            DISPATCH_TRANSPORTS.index(dispatch) + 1
            if dispatch in DISPATCH_TRANSPORTS
            else 0,
            COMBINE_TRANSPORTS.index(transport) + 1
            if transport in COMBINE_TRANSPORTS
            else 0,
            self.dispatch_rows_per_step,
            self.combine_rows_per_step,
            self.combine_inflight_groups,
        ]
        self.union_store = union_store
        backend = group._get_backend(torch.device("npu"))
        if union_store is None:
            local = torch.tensor(config, dtype=torch.int32, device="npu")
            configs = torch.empty(
                group.size() * len(config), dtype=torch.int32, device="npu"
            )
            dist.all_gather_into_tensor(configs, local, group=group)
            agreed = configs.view(group.size(), -1).cpu().tolist()
            name = backend.get_hccl_comm_name(self.rank)
        else:
            # The VA035 workers have separate four-rank default groups. Use
            # their common TCPStore to bootstrap the eight AIV peer mappings
            # without issuing an AICPU collective on the union communicator.
            union_store.set(f"config/{self.rank}", bytes(config))
            agreed = [list(union_store.get(f"config/{i}")) for i in range(group.size())]
            name = backend.get_hccl_comm_name(self.rank, init_comm=True)
            self._barrier("comm")
        if dedup is None or 0 in config or any(item != config for item in agreed):
            raise ValueError(
                "Ranks must agree on AFD_DG_FFN_PROFILE (0/1/2), "
                "AFD_DG_DISPATCH_DEDUP (0/1), attn_ranks_per_dp (1/2/4), "
                f"AFD_DG_SOURCE_ORDER {SOURCE_ORDERS}, "
                f"AFD_DG_DISPATCH_TRANSPORT {DISPATCH_TRANSPORTS}, "
                f"AFD_DG_COMBINE_TRANSPORT {COMBINE_TRANSPORTS}, "
                "AFD_DG_DISPATCH_ROWS_PER_STEP and AFD_DG_COMBINE_ROWS_PER_STEP "
                "(integers in 1..8), AFD_DG_COMBINE_INFLIGHT_GROUPS "
                f"(1 for MTE or 1..3 for URMA), got {config}: {agreed}"
            )
        self.source_order = source_order
        self.dispatch_transport = dispatch
        self.dispatch_dedup = dedup
        self.combine_transport = transport
        self.attn_ranks_per_dp = width
        self.dp_size = ATTENTION // width
        self.dp_id = self.rank // width if self.rank < ATTENTION else None
        self.cp_rank = self.rank % width if self.rank < ATTENTION else None
        self.endpoint = _C._AsyncEndpoint(self.rank, name, clamp, width)
        self.endpoint.set_dispatch_dedup(dedup)
        self.endpoint.set_comm_rows(
            self.dispatch_rows_per_step, self.combine_rows_per_step
        )
        self.endpoint.set_combine_inflight_groups(self.combine_inflight_groups)
        self.endpoint.interleaved = source_order == "interleaved"
        if dispatch == "urma" or transport == "urma":
            self.endpoint.init_urma(
                self._exchange_ports, dispatch == "urma", transport == "urma"
            )
        self.slots = (
            [Slot(Inputs(*self.endpoint.inputs(i))) for i in range(SLOTS)]
            if self.rank < ATTENTION
            else []
        )
        self.layers = 0
        self.serial = 0
        self.consumer: int | None = None
        self.closed = False
        torch.npu.synchronize()
        self._barrier("registered")

    def _exchange_ports(self, port: int) -> list[int]:
        # VA035 has two default process groups, so the port exchange must
        # use the same eight-rank Store as the peer mapping handshake.
        size = self.group.size()
        if self.union_store is not None:
            self.union_store.set(f"dg/urma/{self.rank}", str(port))
            return [int(self.union_store.get(f"dg/urma/{i}")) for i in range(size)]
        local = torch.tensor([port], dtype=torch.int32, device="npu")
        ports = torch.empty(size, dtype=torch.int32, device="npu")
        dist.all_gather_into_tensor(ports, local, group=self.group)
        return ports.cpu().tolist()

    def _barrier(self, phase: str) -> None:
        if self.union_store is None:
            dist.barrier(group=self.group)
            return
        keys = [f"dg/{phase}/{i}" for i in range(self.group.size())]
        self.union_store.set(keys[self.rank], "1")
        self.union_store.wait(keys)

    def dp_members(self, dp: int) -> tuple[int, ...]:
        """Physical A ranks for an FFN logical queue's DP."""
        if not 0 <= dp < self.dp_size:
            raise ValueError("Invalid attention DP")
        start = dp * self.attn_ranks_per_dp
        return tuple(range(start, start + self.attn_ranks_per_dp))

    def bind_weights(self, layers: Sequence[Layer]) -> None:
        """Supply DG-transformed L1/L2 pairs, shared on A and routed on F."""
        if self.closed or self.layers or not 1 <= len(layers) <= LAYERS:
            raise ValueError("Bind once with one to forty ordered layers")
        self.endpoint.bind(list(layers))
        torch.npu.synchronize()
        self.layers = len(layers)

    @property
    def profile_words(self) -> int:
        """Size after set_merge_limit, including worst-case expert skew."""
        if self.ffn_profile == 2:
            return self.endpoint.detail_profile_words()
        return _C._async_profile_words

    def check_active(self) -> None:
        if self.closed or not self.layers or self.device != torch.npu.current_device():
            raise RuntimeError("Closed, unbound or incorrect current NPU")
        if _C.get_dry_run():
            raise RuntimeError("Use precompile_async for compile-only operation")

    def attention_slot(self, index: int) -> Slot:
        self.check_active()
        if not 0 <= index < len(self.slots):
            raise ValueError("Expected attention rank and slot 0 or 1")
        return self.slots[index]

    def acquire(self, slot: int, rows: int) -> Inputs:
        """Return a writable FP8 snapshot. Fill and publish on the current stream."""
        state = self.attention_slot(slot)
        if not 0 <= rows <= CAPACITY:
            raise ValueError("Expected a CP shard within the registered row capacity")
        if state.rows is not None or state.generation >= MAX_GENERATION:
            raise RuntimeError("Slot busy or generation exhausted")
        stream = torch.npu.current_stream()
        if state.last is not None:
            stream.wait_event(state.last)
        state.rows = rows
        state.producer = stream.npu_stream
        return Inputs(*(tensor[:rows] for tensor in state.inputs))

    def finish(self) -> None:
        """A signals close only after its last Recv. F finishes already posted work."""
        self.check_active()
        if any(s.rows is not None for s in self.slots):
            raise RuntimeError("Drain all outstanding tickets before shutdown")
        if self.rank < ATTENTION:
            stream = torch.npu.current_stream()
            for s in self.slots:
                if s.last is not None:
                    stream.wait_event(s.last)
            self.endpoint.send(0, 0)
        torch.npu.synchronize()
        self._barrier("finished")
        self.closed = True
