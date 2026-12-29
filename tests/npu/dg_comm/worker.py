# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Eight local torchrun workers. Only the selected F ranks issue data transfers."""

from __future__ import annotations

import csv
import ctypes as ct
import importlib
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from csrc.npu.deep_gemm import ipc_trace
from csrc.npu.deep_gemm.port_flits import PortAudit
from tests.npu.dg_comm import paths

TOKENS, TOPK, EXPERTS = 16384, 6, 384
BLOCK, LOCAL = 256, 96
ROWS = BLOCK * LOCAL
RING = ROWS // 2
DATA, SF, BF16 = 5120, 160, 10240
WORLD = 8


def routes() -> torch.Tensor:
    # Same balanced expert permutation as compare_equal.fill(A0, slot=0).
    # Stable token order within each expert avoids atomic-order noise.
    ids = torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(35000))
    positions = ids.argsort()[:, None] + EXPERTS * torch.arange(BLOCK)
    return positions.reshape(4, ROWS)


def destinations(route: torch.Tensor) -> torch.Tensor:
    return route % TOPK * TOKENS + route // TOPK


def pattern(rank: int, width: int) -> torch.Tensor:
    return torch.randint(
        -128,
        128,
        (RING if rank else TOKENS, width),
        dtype=torch.int8,
        generator=torch.Generator().manual_seed(100 * width + rank),
    )


def addresses(
    offsets: dict[str, int], route: torch.Tensor, dispatch: bool, local: int, a0: int
) -> torch.Tensor:
    ring = torch.arange(ROWS) % RING
    token = route // TOPK
    fields: tuple[torch.Tensor, ...]
    if dispatch:
        fields = (
            local + offsets["input"] + ring * DATA,
            a0 + offsets["x"] + token * DATA,
            local + offsets["scale"] + ring * SF,
            a0 + offsets["sf"] + token * SF,
        )
    else:
        fields = (
            local + offsets["output"] + ring * BF16,
            a0 + offsets["y"] + destinations(route) * BF16,
        )
    return torch.stack(fields, dim=1)


class CCU:
    def __init__(self, library: Path, rank: int, buf: torch.Tensor, layer: int):
        lib = self.lib = ct.CDLL(str(library))
        self.handle = ct.c_void_p()
        remote = ct.c_uint64()
        lib.DgCommOpen.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_char_p,
            ct.c_uint,
            ct.c_void_p,
            ct.c_uint64,
            ct.c_uint64,
            ct.POINTER(ct.c_uint64),
            ct.c_uint,
        ]
        lib.DgCommIssue.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_uint64,
            ct.c_uint32,
            ct.c_uint32,
        ]
        lib.DgCommClose.argtypes = [ct.c_void_p]
        lib.DgCommClose.restype = None
        backend = dist.group.WORLD._get_backend(torch.device("npu"))
        name = backend.get_hccl_comm_name(rank)
        rc = lib.DgCommOpen(
            ct.byref(self.handle),
            name.encode(),
            rank,
            torch.npu.current_stream().npu_stream,
            buf.data_ptr(),
            buf.numel(),
            ct.byref(remote),
            layer,
        )
        if rc or not self.handle or not remote.value:
            raise RuntimeError(f"CCU registration failed on rank {rank}, rc={rc}")
        self.a0 = remote.value

    def issue(self, dispatch: bool, table: int, rows: int, repeats: int) -> None:
        rc = self.lib.DgCommIssue(self.handle, dispatch, table, rows, repeats)
        if rc:
            raise RuntimeError(f"CCU submission failed, rc={rc}")

    def close(self) -> None:
        self.lib.DgCommClose(self.handle)


class Workspace:
    def __init__(self, rank: int, buf: torch.Tensor, offsets: dict[str, int]):
        self.rank = rank
        self.buf = buf
        self.offsets = offsets
        self.routes = routes()
        if rank == 0:
            self.put("x", pattern(0, DATA))
            self.put("sf", pattern(0, SF))
        if rank >= 4:
            route = self.routes[rank - 4]
            ends = torch.zeros((LOCAL, offsets["stride"]), dtype=torch.int32)
            ends[:, 0] = BLOCK
            self.put("ends", ends)
            self.put("metadata", destinations(route).int())
            self.put("output", pattern(rank, BF16))
            # Only the live prefix of each fixed-stride expert list is consumed.
            records = torch.zeros((LOCAL, TOKENS * TOPK), dtype=torch.int64)
            records[:, :BLOCK] = route.view(LOCAL, BLOCK) | (0x3F800000 << 32)
            self.put("inbox", records)
            self.blocks(LOCAL)

    def view(self, key: str, count: int) -> torch.Tensor:
        return self.buf.narrow(0, self.offsets[key], count)

    def put(self, key: str, src: torch.Tensor) -> None:
        data = src.contiguous().view(torch.int8).flatten()
        self.view(key, data.numel()).copy_(data)

    def blocks(self, count: int) -> None:
        self.put("blocks", torch.tensor([count], dtype=torch.int32))

    def clear(self, dispatch: bool, peers: list[int]) -> None:
        if dispatch and self.rank in peers:
            self.view("input", RING * DATA).zero_()
            self.view("scale", RING * SF).zero_()
        if not dispatch and self.rank == 0:
            self.view("y", TOKENS * TOPK * BF16).zero_()

    def check(self, dispatch: bool, peers: list[int], first: bool = False) -> None:
        if dispatch and self.rank in peers:
            start = 0 if first else RING
            tokens = self.routes[self.rank - 4, start : start + RING] // TOPK
            for key, width in (("input", DATA), ("scale", SF)):
                expected = pattern(0, width).index_select(0, tokens)
                if not torch.equal(
                    self.view(key, RING * width).cpu(), expected.flatten()
                ):
                    raise ValueError(
                        f"Dispatch mismatch F{self.rank} {key} start={start}"
                    )
        if not dispatch and self.rank == 0:
            actual = self.view("y", TOKENS * TOPK * BF16).cpu().view(-1, BF16)
            for rank in range(4, WORLD):
                target = destinations(self.routes[rank - 4]).view(2, RING)
                expected = pattern(rank, BF16)
                if rank not in peers:
                    expected.zero_()
                for half in target:
                    if not torch.equal(actual.index_select(0, half), expected):
                        raise ValueError(
                            f"Combine mismatch at A0 for F{rank}, active={peers}"
                        )


def run(build: Path, folder: Path, rank: int) -> None:
    spec = json.loads((folder / "meta.json").read_text())
    mode = spec["mode"]
    dg = importlib.import_module("afd_deep_gemm")
    if Path(dg._C.__file__).resolve().parent != build / "afd_deep_gemm":
        raise RuntimeError("Wrong DG extension")
    store = dist.PrefixStore("dg-comm", dist.distributed_c10d._get_default_store())
    matched = "path" in spec
    if matched:
        backend = dist.group.WORLD._get_backend(torch.device("npu"))
        group = backend.get_hccl_comm_name(rank)
        layer = 0 if spec["path"] == "mesh" else 1
        links = paths.select_links(
            spec, rank, dg._C._comm_candidates(group, rank, layer)
        )
        store.set(f"links/{rank}", json.dumps(links))
        all_links = [
            row for i in range(WORLD) for row in json.loads(store.get(f"links/{i}"))
        ]
        paths.check_pairs(all_links)
        if not rank:
            with (folder / "routes.csv").open("w", newline="") as out:
                route_writer = csv.DictWriter(out, fieldnames=list(all_links[0]))
                route_writer.writeheader()
                route_writer.writerows(all_links)
        orders = [0] * WORLD
        for link in links:
            orders[link["peer"]] = link["order"]
        # Each torchrun worker creates exactly one IPC mapping. Set the
        # policy before AsyncMegaBuffer registers or maps any peer memory.
        os.environ.pop("DG_TEST_IPC_MODE", None)
        if mode == "MTE":
            os.environ["DG_TEST_IPC_MODE"] = str(spec["ipc_mode"])
            os.environ["DG_TEST_IPC_LAYER"] = str(layer)
            for peer, order in enumerate(orders):
                os.environ[f"DG_TEST_IPC_ORDER_{peer}"] = str(order)
    hybrid = mode == "HYBRID"
    os.environ.pop("AFD_DG_DISPATCH_MESH_AIVS", None)
    os.environ.pop("AFD_DG_COMBINE_P1_AIVS", None)
    os.environ.pop("AFD_DG_DISPATCH_P1_AIVS", None)
    os.environ.pop("AFD_DG_COMBINE_MESH_AIVS", None)
    mesh_setup = None
    p1_setup = 0
    if hybrid:
        os.environ["AFD_DG_ROOTINFO"] = spec["rootinfo"]
        # Register the union of routes in the sweep once. Each timed kernel
        # then selects the requested number of readers/writers per link.
        splits = {c["mesh_aivs"] for c in spec["cases"]} - {None}
        p1_setup = max(c["combine_p1_aivs"] or 0 for c in spec["cases"])
        # A paired lease always exposes both aliases, even at 0 or 32.
        mesh_setup = max(
            splits, default=0 if spec["dispatch_transport"] == "urma" else None
        )
    with ipc_trace.window(
        paired=spec.get("paired_mte", False),
        path=spec.get("path"),
        mode=spec.get("ipc_mode"),
        mesh_aivs=mesh_setup,
        combine=spec.get("combine_transport", "mte"),
    ):
        owner = dg.AsyncMegaBuffer(
            dist.group.WORLD,
            dispatch_transport=spec["dispatch_transport"] if hybrid else "mte",
            dispatch_mesh_aivs=mesh_setup,
            combine_p1_aivs=p1_setup,
            dispatch_p1_aivs=max(c.get("dispatch_p1_aivs", 0) for c in spec["cases"]),
            combine_mesh_aivs=max(c.get("combine_mesh_aivs", 0) for c in spec["cases"]),
            dispatch_dedup=False,
            early_reduce=False,
            combine_compress=False,
            combine_transport=spec["combine_transport"]
            if hybrid
            else ("urma" if mode == "URMA" and not matched else "mte"),
            source_order="contiguous",
            dispatch_rows_per_step=2,
            combine_rows_per_step=2,
            combine_inflight_groups=1,
        )
    buf = dg._C._comm_buffer(owner.endpoint)
    space = Workspace(rank, buf, dg._C._comm_offsets())
    torch.npu.synchronize()
    ccu = (
        CCU(build / "ccu.so", rank, buf, spec["ccu_layer_index"])
        if mode == "CCU_ROWS"
        else None
    )
    events = []

    def fence(key: str) -> None:
        if store.add(key, 1) == WORLD:
            store.set(key + "/done", "1")
        else:
            store.wait([key + "/done"], timedelta(seconds=300))

    banks = []
    if matched and mode == "URMA":
        active = sorted({r for case in spec["cases"] for r in case["peers"]})
        for f in active if layer == 0 else [0]:
            members = (0, f) if layer == 0 else tuple(range(WORLD))
            if rank not in members:
                continue

            def exchange_path(
                port: int, key: int = f, ranks: tuple = members
            ) -> list[int]:
                store.set(f"ctp/{key}/{rank}", str(port))
                return [int(store.get(f"ctp/{key}/{i}")) for i in ranks]

            banks.append(
                dg._C._comm_path_channels(
                    owner.endpoint, group, layer, f, orders, exchange_path
                )
            )
        fence("path-ready")

    kernels = {}
    if not ccu and rank >= 4:
        for case in spec["cases"]:
            direction = case["direction"]
            if rank in case["peers"] and direction not in kernels:
                kernels[direction] = dg._C._comm_prepare(
                    owner.endpoint, direction, hybrid
                )

    def issue(
        direction: str, split: tuple[int, int, int, int], repeats: int, rows: int = ROWS
    ) -> None:
        if ccu:
            ccu.issue(direction == "dispatch", space.offsets["table"], rows, repeats)
        else:
            kernels[direction](repeats, *split)

    for index, case in enumerate(spec["cases"]):
        peers = case["peers"]
        direction = case["direction"]
        mesh = case.get("mesh_aivs") or 0
        p1 = case.get("combine_p1_aivs") or 0
        read_p1 = case.get("dispatch_p1_aivs", 0)
        write_mesh = case.get("combine_mesh_aivs", 0)
        split = mesh, p1, read_p1, write_mesh
        dispatch = direction != "combine"
        combine = direction != "dispatch"
        transfers = (True, False) if direction == "duplex" else (dispatch,)
        if case["size"] != ROWS * ((DATA + SF) * dispatch + BF16 * combine):
            raise ValueError("Invalid DG payload")
        if ccu and rank in peers:
            space.put(
                "table",
                addresses(
                    space.offsets,
                    space.routes[rank - 4],
                    dispatch,
                    buf.data_ptr(),
                    ccu.a0,
                ),
            )

        # Validate the first ring before the full run overwrites it. This also
        # warms the JIT on each participating rank outside the timed windows.
        for read in transfers:
            space.clear(read, peers)
        torch.npu.synchronize()
        fence(f"{index}/init")
        if rank in peers:
            if dispatch:
                space.blocks(LOCAL // 2)
                torch.npu.synchronize()
                issue(direction, split, 1, RING)
                torch.npu.synchronize()
                space.check(True, peers, first=True)
                space.blocks(LOCAL)
                torch.npu.synchronize()
            issue(direction, split, spec["warmup"])
            torch.npu.synchronize()
        fence(f"{index}/warm")
        for read in transfers:
            space.check(read, peers)
        fence(f"{index}/checked")
        audit = None
        if spec.get("check_ports") and rank in peers:
            audit = PortAudit(
                folder,
                f"case-{index}",
                rank,
                rank,
                case["mesh_aivs"],
                direction,
                spec["dispatch_transport"],
                spec["combine_transport"],
                dispatch_p1=read_p1,
                combine_mesh=write_mesh,
                combine_p1=p1,
            )
            audit.start()
        for step in range(1, spec["rounds"] + 1):
            for read in transfers:
                space.clear(read, peers)
            torch.npu.synchronize()
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            fence(f"{index}/{step}/ready")
            if rank in peers:
                start_us = time.time_ns() // 1000
                begin.record()
                issue(direction, split, spec["repeats"][index])
                end.record()
                end.synchronize()
                end_us = time.time_ns() // 1000
                events.append(
                    (index, step, rank, start_us, end_us, begin.elapsed_time(end))
                )
            fence(f"{index}/{step}/done")
            for read in transfers:
                space.check(read, peers)
            fence(f"{index}/{step}/verified")
        if audit:
            audit.finish()
        if spec.get("check_ports"):
            fence(f"{index}/audited")
        if not rank:
            print(
                f"PASS {direction} peers={peers} mesh_aivs={case.get('mesh_aivs')} "
                f"dispatch_p1_aivs={read_p1} combine_mesh_aivs={write_mesh} "
                f"combine_p1_aivs={p1} bytes/F={case['size']}",
                flush=True,
            )

    store.set(f"events/{rank}", json.dumps(events))
    if not rank:
        with (folder / "events.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("case", "round", "rank", "start_us", "end_us", "ms"))
            for peer in range(4, WORLD):
                writer.writerows(json.loads(store.get(f"events/{peer}")))
    fence("close")
    # Drop any matched-path queues before releasing the shared window.
    kernels.clear()
    banks.clear()
    if ccu:
        ccu.close()


if __name__ == "__main__":
    build, folder = map(Path, sys.argv[1:])
    sys.path.insert(0, str(build))
    importlib.import_module("afd_deep_gemm")
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=300)
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        torch.npu.synchronize()
        # Bind the CCU thread and timing events to the same explicit stream.
        with torch.npu.stream(torch.npu.Stream()):
            run(build, folder, rank)
    finally:
        dist.destroy_process_group()
