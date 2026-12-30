# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A5-only bit-exact check of the real FP4 descriptor and physical storage."""

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")


def test_native_fp4_weight_round_trip_on_a5():
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    from afd_plugin.connectors.npu.async_mega.mega_weights import (
        _packed_weight,
    )

    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("requires Ascend950")
    shape = (2, 128, 192)
    original = torch.randint(0, 256, shape, dtype=torch.uint8, device="npu")
    fp4 = torch_npu.float4_e2m1fn_x2
    native = torch_npu.npu_format_cast(
        original,
        29,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=fp4,
    )
    parameter = torch.nn.Parameter(native.transpose(1, 2), requires_grad=False)
    packed = _packed_weight(parameter.detach().transpose(1, 2), shape)
    assert packed.dtype == torch.int8 and packed.is_contiguous()
    assert torch.equal(packed.view(torch.uint8).cpu(), original.cpu())
