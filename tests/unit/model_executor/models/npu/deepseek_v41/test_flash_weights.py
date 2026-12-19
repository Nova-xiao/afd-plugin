# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Check the checkpoint wire format independently of Ascend layout conversion."""

import json
import struct

import pytest

pytest.importorskip("torch")
from afd_plugin.model_executor.models.npu.deepseek_v41 import (  # noqa: E402
    flash_weights,
)


@pytest.mark.parametrize(
    "expert,owner,kind,columns,sf_rows",
    [
        (96, "experts.96", "I8", 32, 64),
        (-1, "shared_experts", "F8_E4M3", 64, 2),
    ],
)
def test_checkpoint_joins_gate_before_up_and_keeps_fp4_nibbles(
    tmp_path, monkeypatch, expert, owner, kind, columns, sf_rows
):
    # A two-block fixture exposes swapped halves and incorrect block expansion.
    monkeypatch.setattr(flash_weights, "HIDDEN", 64)
    monkeypatch.setattr(flash_weights, "INTERMEDIATE", 64)
    header = {}
    data = bytearray()
    for projection, byte in (("w1", 0x12), ("w2", 0x34), ("w3", 0x56)):
        for field, dtype, shape in (
            ("weight", kind, [64, columns]),
            ("scale", "F8_E8M0", [sf_rows, 2]),
        ):
            key = f"layers.23.ffn.{owner}.{projection}.{field}"
            begin = len(data)
            data.extend(bytes([byte]) * shape[0] * shape[1])
            header[key] = dict(
                dtype=dtype, shape=shape, data_offsets=[begin, len(data)]
            )
    raw = json.dumps(header).encode()
    (tmp_path / "w").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(header, "w")})
    )
    with flash_weights.ExpertCheckpoint(tmp_path) as ck:
        first, second, s1, s2 = ck.matrices(23, expert)
    assert first.shape == (128, columns)
    assert s1.shape == (128, 1, 2)
    assert (first[:64] == 0x12).all() and (first[64:] == 0x56).all()
    assert (s1[:64] == 0x12).all() and (s1[64:] == 0x56).all()
    assert (second == 0x34).all() and (s2 == 0x34).all()
