# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One local torchrun worker per device for mega_comm_topology."""

from __future__ import annotations

import ctypes as ct
import importlib
import json
import os
import re
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from tests.npu.dg_comm.worker import CCU, WORLD
from tests.npu.mega_comm_topology import eid_label


def physical_id(device: int) -> int | None:
    acl = ct.CDLL("libascendcl.so")
    for name in ("aclrtGetPhyDevIdByUserDevId", "aclrtGetPhyDevIdByLogicDevId"):
        fn = getattr(acl, name, None)
        if fn is not None:
            fn.argtypes = [ct.c_int32, ct.POINTER(ct.c_int32)]
            physical = ct.c_int32()
            if fn(device, ct.byref(physical)) == 0:
                return physical.value
    return None


def ccu_routes(build: Path, rank: int, layer_index: int) -> list[dict]:
    buf = torch.zeros(2 << 20, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    ccu = CCU(build / "ccu.so", rank, buf, layer_index)
    try:
        route = ccu.lib.DgCommRoute
        route.argtypes = [
            ct.c_void_p,
            ct.c_uint,
            ct.POINTER(ct.c_uint),
            ct.POINTER(ct.c_uint),
            ct.POINTER(ct.c_ubyte),
            ct.POINTER(ct.c_ubyte),
        ]
        routes = []
        for x in range(4, WORLD):
            layer, order = ct.c_uint(), ct.c_uint()
            src, dst = (ct.c_ubyte * 16)(), (ct.c_ubyte * 16)()
            rc = route(ccu.handle, x, ct.byref(layer), ct.byref(order), src, dst)
            routes.append(
                dict(
                    peer=rank ^ x,
                    index=layer_index,
                    layer=layer.value,
                    order=order.value,
                    rc=rc,
                    src=bytes(src).hex() if rc == 0 else "",
                    dst=bytes(dst).hex() if rc == 0 else "",
                )
            )
        dist.barrier()
        return routes
    finally:
        ccu.close()


def write(path: Path, data: dict) -> None:
    # Keep even intermediate rank dumps free of raw EIDs.
    safe = dict(data)
    for field in ("links", "endpoints", "urma", "mte", "ccu"):
        if field in data:
            safe[field] = [
                {
                    k: eid_label(v) if k in ("src", "dst", "eid") else v
                    for k, v in row.items()
                }
                for row in data[field]
            ]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(safe, indent=2))
    tmp.replace(path)


def main(build: Path, mode: str, value: int) -> None:
    rank = int(os.environ["LOCAL_RANK"])
    path = build.parent / f"{mode}-{rank}.json"
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=300)
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        torch.npu.synchronize()
        device = torch.npu.current_device()
        data = dict(
            rank=rank,
            device=device,
            physical=physical_id(device),
            model=torch.npu.get_device_name(device),
            torch=torch.__version__,
            torch_npu=torch_npu.__version__,
        )
        if mode == "ccu":
            with torch.npu.stream(torch.npu.Stream()):
                data["ccu"] = ccu_routes(build, rank, value)
        else:
            sys.path.insert(0, str(build))
            lib = importlib.import_module("afd_deep_gemm._C")
            if (
                not lib.__file__
                or Path(lib.__file__).resolve().parent != build / "afd_deep_gemm"
            ):
                raise RuntimeError("DG probe imported from an unexpected build")
            backend = dist.group.WORLD._get_backend(torch.device("npu"))
            name = backend.get_hccl_comm_name(rank)
            data.update(lib.graph(name, rank, device))
            # Decode all CommTopo values against the headers of this CANN build.
            home = Path(os.environ["ASCEND_HOME_PATH"])
            header = home / "include/hccl/hccl_rank_graph.h"
            names = {}
            if header.is_file():
                for topo_name, enum_text in re.findall(
                    r"^\s*COMM_TOPO_(\w+)\s*=\s*(-?\d+)",
                    header.read_text(errors="replace"),
                    re.MULTILINE,
                ):
                    names[int(enum_text)] = topo_name
            for layer in data["layers"]:
                code = layer["type"]
                layer["topology"] = (
                    names.get(code, str(code)) if layer["rc"] == 0 else "unknown"
                )
            write(path, data)
            store = dist.PrefixStore(
                "dg-topology", dist.distributed_c10d._get_default_store()
            )

            def exchange(port: int) -> list[int]:
                data["listen_port"] = port
                store.set(str(rank), str(port))
                return [int(store.get(str(i))) for i in range(WORLD)]

            data.update(lib.bind_dg(name, rank, value, exchange, dist.barrier))
        write(path, data)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
