# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Async Mega connector step/close contracts on the host."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.config import parse_afd_config  # noqa: E402
from afd_plugin.connectors.npu import async_mega  # noqa: E402
from afd_plugin.connectors.npu.async_mega import (  # noqa: E402
    connector as connector_module,
)
from tests.unit.fakes.vllm_config import npu_vllm_config  # noqa: E402


def _host_connector():
    # The Worker may close the connector while its FFN loop is still running;
    # build the connector without process groups or device buffers.
    connector = object.__new__(connector_module.CAMAsyncMegaAFDConnector)
    connector.lane = connector_module.MegaLane(
        group=object(), buffer=SimpleNamespace(slots=[])
    )
    connector.ubatch_tickets = []
    connector.layer_ids = [0]
    connector.layer_slots = {0: 0}
    connector.layered_weights = (object(),)
    connector._step_lock = threading.Lock()
    connector._closed = False
    connector.world_rank = 0
    connector.attn_size, connector.ffn_size = 1, 0
    connector._shutdown_store = torch.distributed.HashStore()
    connector.lane.buffer.union_store = connector._shutdown_store
    connector.lane.stream = SimpleNamespace(record_event=_CompletedEvent)
    return connector


class _CompletedEvent:
    def record(self, *_args, **_kwargs):
        pass

    def query(self):
        return True


@pytest.fixture
def host_close(monkeypatch):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(stream=lambda _: nullcontext(), Event=_CompletedEvent),
        raising=False,
    )
    monkeypatch.setattr(
        connector_module.dist, "destroy_process_group", lambda *args, **kwargs: None
    )


@pytest.mark.parametrize("ready", [False, True])
def test_mega_stop_requires_every_attention_rank_to_drain(monkeypatch, ready):
    connector = _host_connector()
    connector.world_rank = connector.attn_size = 2
    connector.ffn_size = 1
    store = connector._shutdown_store
    monkeypatch.setattr(connector_module, "ATTENTION_DRAIN_TIMEOUT_SECONDS", 0.01)
    store.set("drained/0", "1")
    if ready:
        store.set("drained/1", "1")
        connector.stop_after_attention()
        assert not connector.lane.drain_failed
    else:
        with pytest.raises(RuntimeError, match="Attention did not drain"):
            connector.stop_after_attention()
        # A late peer cannot reopen the failed drain on a duplicate stop RPC.
        store.set("drained/1", "1")
        with pytest.raises(RuntimeError, match="Attention did not drain"):
            connector.stop_after_attention()
        assert connector.lane.drain_failed


def test_pending_receive_prevents_publication_of_drain(host_close):
    connector = _host_connector()
    connector.ubatch_tickets = [None, object()]
    store = connector._shutdown_store

    with pytest.raises(RuntimeError, match="receive is pending"):
        connector.close()

    assert not store.check(["drained/0"])
    assert connector.is_initialized


@pytest.mark.parametrize("pending_slot", [0, 1])
def test_close_keeps_ffn_serving_until_both_recvs_complete(
    host_close, monkeypatch, pending_slot
):
    connector = _host_connector()
    connector.ubatch_tickets = [None, None]
    store = connector._shutdown_store
    buffer = connector.lane.buffer
    buffer.slots = [
        SimpleNamespace(rows=None, last=_CompletedEvent()) for _ in range(2)
    ]
    buffer.slots[pending_slot].last = SimpleNamespace(query=lambda: False)
    buffer.finish = lambda: pytest.fail("cannot close an active slot")
    monkeypatch.setattr(connector_module, "CLOSE_DEVICE_TIMEOUT_SECONDS", 0)

    with pytest.raises(RuntimeError, match="device work did not stop"):
        connector.close()

    assert not store.check(["drained/0"])
    assert connector.is_initialized


def test_close_rejects_acquired_slot_without_a_send_ticket(host_close):
    connector = _host_connector()
    connector.lane.buffer.slots = [SimpleNamespace(rows=0, last=None)]
    with pytest.raises(RuntimeError, match="receive is pending"):
        connector.close()
    assert not connector._shutdown_store.check(["drained/0"])


def test_close_publishes_drain_with_unused_dbo_slot(host_close):
    connector = _host_connector()
    buffer = connector.lane.buffer
    buffer.slots = [
        SimpleNamespace(rows=None, last=_CompletedEvent()),
        SimpleNamespace(rows=None, last=None),
    ]
    store = connector._shutdown_store
    buffer.finish = lambda: None
    connector.close()
    assert store.check(["drained/0"])
    assert not connector.is_initialized


def test_no_step_submits_after_close(host_close):
    connector = _host_connector()
    connector.lane.buffer.finish = lambda: None
    submitted = []
    connector.ops = SimpleNamespace(async_mega_ffn=lambda *args: submitted.append("op"))

    connector.execute_next_experts()
    connector.close()
    connector.execute_next_experts()

    assert submitted == ["op"]


def test_close_waits_for_the_in_flight_step(host_close):
    connector = _host_connector()
    op_started = threading.Event()
    op_release = threading.Event()
    events = []
    connector.lane.buffer.finish = lambda: events.append("destroy")

    def mega_ffn(*_args):
        op_started.set()
        assert op_release.wait(5)
        events.append("op")

    connector.ops = SimpleNamespace(async_mega_ffn=mega_ffn)
    step = threading.Thread(target=connector.execute_next_experts)
    step.start()
    assert op_started.wait(5)

    closer = threading.Thread(target=connector.close)
    closer.start()
    op_release.set()
    step.join(5)
    closer.join(5)

    # The window may only be destroyed after the operator using it returned.
    assert not step.is_alive()
    assert not closer.is_alive()
    assert events == ["op", "destroy"]


def test_close_reports_a_step_that_does_not_return(host_close, monkeypatch):
    connector = _host_connector()
    monkeypatch.setattr(connector_module, "CLOSE_LOCK_TIMEOUT_SECONDS", 0.05)
    step_started = threading.Event()
    step_release = threading.Event()
    destroyed = []
    connector.lane.buffer.finish = lambda: destroyed.append("destroy")

    def mega_ffn(*_args):
        step_started.set()
        assert step_release.wait(5)

    connector.ops = SimpleNamespace(async_mega_ffn=mega_ffn)
    step = threading.Thread(target=connector.execute_next_experts)
    step.start()
    assert step_started.wait(5)

    with pytest.raises(RuntimeError, match="retain resources"):
        connector.close()

    step_release.set()
    step.join(5)
    assert destroyed == []
    assert connector.is_initialized


def test_close_reports_device_work_that_never_completes(host_close, monkeypatch):
    connector = _host_connector()
    monkeypatch.setattr(connector_module, "CLOSE_DEVICE_TIMEOUT_SECONDS", 0.05)
    destroyed = []
    connector.lane.buffer.finish = lambda: destroyed.append("destroy")

    class _PendingEvent:
        def query(self):
            return False

    connector.lane.stream = SimpleNamespace(record_event=_PendingEvent)

    with pytest.raises(RuntimeError, match="retain resources"):
        connector.close()

    assert destroyed == []
    assert connector.is_initialized


@pytest.fixture
def attention_slots(monkeypatch):
    connector = _host_connector()
    slots = {}
    events = []

    def acquire(stage, rows):
        slots[stage] = SimpleNamespace(
            x=torch.empty(rows, 64, dtype=torch.float8_e4m3fn),
            x_sf=torch.empty(rows, 1, dtype=torch.int16),
            topk_idx=torch.empty(rows, 6, dtype=torch.int64),
            topk_weights=torch.empty(rows, 6, dtype=torch.float32),
        )
        return slots[stage]

    def quantize(states, *, dst_type):
        return states.to(dst_type), torch.tensor([[[1, 2]]], dtype=torch.uint8)

    def send(buffer, stage, layer):
        assert layer == 0
        events.append(("send", stage))
        return stage

    def recv(buffer, ticket):
        events.append(("recv", ticket))
        return slots[ticket].x.float()

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_mx_quant=quantize)
    )
    connector.lane.buffer.acquire = acquire
    connector.ops = SimpleNamespace(async_attn_send=send, async_attn_recv=recv)
    return connector, slots, events


@pytest.mark.parametrize("stages", [(0,), (0, 1)])
def test_mega_send_fills_each_slot_before_receiving(attention_slots, stages):
    connector, slots, events = attention_slots
    connector.num_ubatches = len(stages)
    connector.ubatch_tickets = [None] * len(stages)
    for i in stages:
        ctx = SimpleNamespace(metadata=SimpleNamespace(stage_idx=i, layer_idx=0))
        ids = torch.arange(6, dtype=torch.int32).reshape(1, 6) + i
        weights = torch.ones(1, 6) * (i + 1)
        connector.send_attn_output(
            torch.full((1, 64), float(i)), ctx, topk_ids=ids, topk_weights=weights
        )
        assert slots[i].x_sf.view(torch.uint8).tolist() == [[1, 2]]
        assert torch.equal(slots[i].topk_idx, ids.long())
        assert torch.equal(slots[i].topk_weights, weights)
    assert events == [("send", i) for i in stages]
    for i in reversed(stages):
        assert torch.all(connector.recv_ffn_output(ubatch_idx=i) == i)
    with pytest.raises(RuntimeError, match="matching ubatch ticket"):
        connector.recv_ffn_output(ubatch_idx=0)


def test_factory_accepts_standard_mega_constructor_replacement(monkeypatch):
    from afd_plugin.config import AFDConfig
    from afd_plugin.connectors.base import AFDConnectorBase
    from afd_plugin.connectors.factory import AFDConnectorFactory
    from tests.unit.fakes.vllm_config import camp2p_config as vllm_config

    class Replacement(connector_module.CAMAsyncMegaAFDConnector):
        # Use the common five-argument constructor without Mega-only kwargs.
        __init__ = AFDConnectorBase.__init__

    class Factory(AFDConnectorFactory):
        _registry = {}

    monkeypatch.setattr(connector_module, "Replacement", Replacement, raising=False)
    Factory.register_connector(
        "CAMAsyncMegaAFDConnector", connector_module.__name__, "Replacement"
    )
    config = AFDConfig(
        connector="CAMAsyncMegaAFDConnector",
        role="attention",
        num_attention_ranks=1,
        num_ffn_ranks=1,
        async_dp=True,
        compute_gate_on_attention=True,
    )
    instance = Factory.create_connector(0, 0, vllm_config(), config)
    assert isinstance(instance, Replacement)
    assert instance.role_rank == 0


@pytest.fixture
def startup_world(monkeypatch):
    """Connect host ranks through the real startup agreement."""
    store = torch.distributed.HashStore()

    def init_group(*, store_callback, rank, **kwargs):
        store_callback(store)
        return rank

    monkeypatch.setitem(
        sys.modules,
        "afd_plugin.distributed.afd_process_group",
        SimpleNamespace(
            init_afd_process_group=init_group,
            DefaultProcessGroupSwitcher=lambda *args: nullcontext(),
        ),
    )
    monkeypatch.setattr(connector_module, "STARTUP_TIMEOUT", timedelta(seconds=5))
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Stream=lambda: SimpleNamespace(wait_stream=lambda _: None),
            current_stream=lambda: None,
        ),
        raising=False,
    )

    def start(connectors, attention_model, weights):
        def initialize(connector):
            if connector.afd_config.role == "attention":
                connector.init_from_attention_model(attention_model)
            else:
                connector.prepare_layers(weights)
                connector.init_afd_connector()

        with ThreadPoolExecutor(max_workers=len(connectors)) as pool:
            futures = [pool.submit(initialize, c) for c in connectors]
            return [future.exception(timeout=10) for future in futures]

    return start


@pytest.fixture
def bound_layers(monkeypatch):
    """Capture the layer table each rank actually exports to the operator."""
    compiled = threading.local()
    banks = {}

    def compile_kernel(*, arch, shape, topology, attn_ranks_per_dp):
        compiled.kernel = (arch, shape, topology, attn_ranks_per_dp)

    class Buffer:
        def __init__(
            self, group, *, shape, topology, attn_ranks_per_dp, clamp, union_store
        ):
            if compiled.kernel != (3510, shape, topology, attn_ranks_per_dp):
                raise RuntimeError("No compatible kernel")
            self.rank = group
            self.geometry = (shape, topology, attn_ranks_per_dp, clamp)

        def bind_weights(self, layers):
            banks[self.rank] = (*self.geometry, [layer[0][0] for layer in layers])

    ops = SimpleNamespace(
        MegaShape=lambda *dims: dims,
        precompile_async=compile_kernel,
        AsyncMegaBuffer=Buffer,
    )
    monkeypatch.setattr(async_mega, "ops", ops, raising=False)
    monkeypatch.setitem(
        sys.modules,
        f"{async_mega.__name__}.ops.mega.async_mega",
        SimpleNamespace(CAPACITY=16384),
    )
    return banks


def _flash_world(model_type, shape, ranks=4):
    hidden, intermediate, experts, top_k = shape
    connectors = []
    for rank in range(2 * ranks):
        role = "attention" if rank < ranks else "ffn"
        config = npu_vllm_config(
            role=role,
            connector="CAMAsyncMegaAFDConnector",
            num_attention_ranks=ranks,
            num_ffn_ranks=ranks,
            async_dp=True,
            compute_gate_on_attention=True,
            enable_dbo=rank < ranks,
            num_ubatches=2 if rank < ranks else 1,
        )
        config.model_config.hf_config = SimpleNamespace(
            model_type=model_type,
            hidden_size=hidden,
            moe_intermediate_size=intermediate,
            n_routed_experts=experts,
            num_experts_per_tok=top_k,
            n_shared_experts=1,
            expert_dtype="fp4",
            swiglu_limit=9.0,
        )
        config.kernel_config = SimpleNamespace(moe_backend="auto")
        afd = parse_afd_config(config, validate=False)
        connectors.append(
            connector_module.CAMAsyncMegaAFDConnector(
                rank, rank, config, afd, rank % ranks
            )
        )
    return connectors


@pytest.mark.parametrize(
    "model_type,shape,count",
    [
        ("deepseek_v4", (4096, 2048, 256, 6), 43),
        ("deepseek_v41", (5120, 2304, 384, 6), 40),
    ],
)
@pytest.mark.parametrize("ranks", [2, 4])
def test_startup_binds_each_roles_experts_in_model_order(
    startup_world, bound_layers, model_type, shape, count, ranks
):
    connectors = _flash_world(model_type, shape, ranks)
    shared = {i: ((f"shared-{i}", i), (i, i)) for i in reversed(range(count))}
    routed = {i: ((f"routed-{i}", i), (i, i)) for i in reversed(range(count))}
    model = SimpleNamespace(get_mega_shared_weights=lambda: shared)

    assert startup_world(connectors, model, routed) == [None] * (2 * ranks)
    assert all(c.is_initialized for c in connectors)
    for rank in range(2 * ranks):
        bank = "shared" if rank < ranks else "routed"
        assert bound_layers[rank] == (
            shape,
            (ranks, ranks),
            1,
            9.0,
            [f"{bank}-{i}" for i in range(count)],
        )


@pytest.mark.parametrize("missing_hook", [False, True])
def test_shared_weight_failure_reaches_all_ranks_before_binding(
    startup_world, bound_layers, missing_hook
):
    def fail():
        raise ValueError("invalid shared weight scale")

    connectors = _flash_world("deepseek_v4", (4096, 2048, 256, 6))
    model = (
        SimpleNamespace()
        if missing_hook
        else SimpleNamespace(get_mega_shared_weights=fail)
    )
    errors = startup_world(connectors, model, {0: ((0, 0), (0, 0))})
    reason = (
        "must provide get_mega_shared_weights"
        if missing_hook
        else "invalid shared weight scale"
    )
    for error in errors:
        assert isinstance(error, RuntimeError)
        assert "rank 0:" in str(error) and reason in str(error)
    assert not bound_layers
