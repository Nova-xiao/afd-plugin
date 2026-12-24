# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Synchronous EP baseline with URMA writes to remote Combine rows."""

import torch
import torch.distributed as dist

from .inference import SymmBuffer


class UrmaSymmBuffer(SymmBuffer):
    def __init__(self, group, *args, base=None, **kwargs):
        if base is not None and not isinstance(base, UrmaSymmBuffer):
            raise ValueError("Cannot share an MTE allocation with Native URMA")
        super().__init__(group, *args, base=base, **kwargs)
        if base is None:
            self.handle.init_urma(self._exchange_ports)
            torch.npu.synchronize()
            dist.barrier(group=group)

    def _exchange_ports(self, port: int) -> list[int]:
        local = torch.tensor([port], dtype=torch.int32, device="npu")
        ports = torch.empty(self.group.size(), dtype=torch.int32, device="npu")
        dist.all_gather_into_tensor(ports, local, group=self.group)
        return ports.cpu().tolist()
