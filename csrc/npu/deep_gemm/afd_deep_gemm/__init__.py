"""DeepGEMM-Ascend's synchronous MegaMoE under an independent module name."""

from pathlib import Path

import torch  # noqa: F401
import torch_npu  # noqa: F401

from . import _C
from ._C import (
    get_dry_run,
    get_jit,
    get_npu_arch,
    get_num_sms,
    set_dry_run,
    set_npu_arch,
    set_num_sms,
)
from .mega import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe

__version__ = "0.1.6+afd.fd5d22d"
_ROOT = str(Path(__file__).resolve().parent)
_C.init(__version__, _ROOT)
__all__ = [
    "SymmBuffer",
    "fp8_fp4_mega_moe",
    "transform_weights_for_mega_moe",
    "get_dry_run",
    "get_jit",
    "get_npu_arch",
    "get_num_sms",
    "set_dry_run",
    "set_npu_arch",
    "set_num_sms",
    "precompile",
]


def precompile(
    ranks: int,
    experts: int,
    capacity: int,
    topk: int,
    hidden: int,
    intermediate: int,
    shared: int,
    *,
    arch: int,
    low_latency: bool | None = None,
    fp32: bool = False,
    fused_rms: bool = False,
) -> Path:
    """Compile the same specialization used at launch without loading it on a device."""
    return Path(
        _C._precompile(
            __version__,
            _ROOT,
            arch,
            ranks,
            experts,
            capacity,
            topk,
            hidden,
            intermediate,
            shared,
            low_latency,
            fp32,
            fused_rms,
        )
    )
