# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Flash 1017 expert tensors. Read only the current owner's safetensors ranges."""

from __future__ import annotations

import json
import re
import struct
from contextlib import ExitStack
from io import BufferedReader
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from afd_deep_gemm.mega.async_mega import Layer

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K, LAYERS = 5120, 2304, 384, 6, 40
REPLAY_START = 20
MX_BLOCK = 32
SHARED = -1
EXPERT_KEY = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.(experts\.\d+|shared_experts(?:\.0)?)\."
    r"(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|scale|weight_scale_inv|weight_scale)$"
)


class ExpertCheckpoint(ExitStack):
    def __init__(self, root: Path):
        super().__init__()
        self.root = root.resolve()
        self.files: dict[str, tuple[BufferedReader, dict[str, Any], int, int]] = {}
        self.keys: dict[tuple[int, int, str, str], tuple[str, str]] = {}
        index = json.loads((root / "model.safetensors.index.json").read_text())
        for name, file in index["weight_map"].items():
            found = EXPERT_KEY.search(name)
            if not found:
                continue
            layer, owner, proj, field = found.groups()
            expert = (
                int(owner.split(".")[1]) if owner.startswith("experts.") else SHARED
            )
            proj = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}.get(
                proj, proj
            )
            key = (int(layer), expert, proj, "weight" if field == "weight" else "scale")
            if key in self.keys:
                raise ValueError(f"Duplicate expert parameter {key}")
            self.keys[key] = (file, name)

    def read(self, layer: int, expert: int, proj: str, field: str):
        file, name = self.keys[layer, expert, proj, field]
        if file not in self.files:
            path = (self.root / file).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError(f"Shard outside checkpoint {file}")
            stream = self.enter_context(path.open("rb"))
            (length,) = struct.unpack("<Q", stream.read(8))
            if length > path.stat().st_size - 8:
                raise ValueError(f"Bad shard header {file}")
            self.files[file] = (
                stream,
                json.loads(stream.read(length)),
                8 + length,
                path.stat().st_size,
            )
        stream, header, base, size = self.files[file]
        spec = header[name]
        begin, end = spec["data_offsets"]
        if not 0 <= begin < end <= size - base:
            raise ValueError(f"Bad offsets {name}")
        data = bytearray(end - begin)
        stream.seek(base + begin)
        if stream.readinto(data) != len(data):
            raise OSError(f"Short read {name}")
        return torch.frombuffer(data, dtype=torch.uint8).reshape(spec["shape"]), spec[
            "dtype"
        ]

    def matrices(self, layer: int, expert: int):
        shared = expert == SHARED

        def projection(proj):
            n, k = (HIDDEN, INTERMEDIATE) if proj == "w2" else (INTERMEDIATE, HIDDEN)
            weight, kind = self.read(layer, expert, proj, "weight")
            scale, sf = self.read(layer, expert, proj, "scale")
            if (kind, sf) != (("F8_E4M3" if shared else "I8"), "F8_E8M0"):
                raise ValueError(
                    f"Unexpected Flash quantization {kind}/{sf} at {layer}/{expert}"
                )
            if weight.shape != (n, k if shared else k // 2) or scale.shape != (
                n // MX_BLOCK if shared else n,
                k // MX_BLOCK,
            ):
                raise ValueError(f"Bad expert axes {weight.shape}/{scale.shape}")
            if shared:
                scale = scale.repeat_interleave(MX_BLOCK, dim=0)
            return weight, scale.reshape(n, k // 64, 2)

        gate, gs = projection("w1")
        up, us = projection("w3")
        down, ds = projection("w2")
        return torch.cat((gate, up)), down, torch.cat((gs, us)), ds

    def shared(self, layer: int) -> Layer:
        return _transform(self.matrices(layer, SHARED), shared=True)

    def routed(self, layer: int, rank: int, width: int) -> Layer:
        local = EXPERTS // width
        if not 0 <= rank < width or local * width != EXPERTS:
            raise ValueError("Invalid static expert partition")
        owner = range(rank * local, (rank + 1) * local)
        columns = zip(*(self.matrices(layer, i) for i in owner), strict=True)
        return _transform(tuple(torch.stack(c) for c in columns), shared=False)


def _transform(matrices, *, shared: bool) -> Layer:
    """Keep both FP4 nibbles and pair adjacent E8M0 bytes before DG tiling."""
    from afd_deep_gemm import transform_weights_for_mega_moe

    first, second, s1, s2 = matrices
    dtype = torch.float8_e4m3fn if shared else torch.int8

    def pair(w, sf):
        return w.to("npu").view(dtype), sf.to("npu").view(torch.int16).squeeze(-1)

    return transform_weights_for_mega_moe(pair(first, s1), pair(second, s2))
