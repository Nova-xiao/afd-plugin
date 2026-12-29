"""DeepGEMM-Ascend's MegaMoE under an independent module name."""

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
from .mega.async_attn_recv import async_attn_recv
from .mega.async_attn_send import async_attn_send
from .mega.async_mega import (
    COMBINE_TRANSPORTS,
    DISPATCH_TRANSPORTS,
    AsyncMegaBuffer,
    Ticket,
    aiv_routes,
    comm_rows_per_step,
    profile_enabled,
    profile_level,
    selected_combine_compress,
    selected_combine_groups,
    selected_dedup,
    selected_dispatch,
    selected_early_reduce,
    selected_send_bucket,
    selected_transport,
)
from .mega.async_mega_ffn import async_mega_ffn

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
    "precompile_async",
    "profile_enabled",
    "profile_level",
    "AsyncMegaBuffer",
    "Ticket",
    "async_attn_send",
    "async_mega_ffn",
    "async_attn_recv",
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
    urma: bool = False,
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
            urma,
        )
    )


def precompile_async(
    *,
    arch: int,
    attn_ranks_per_dp: int = 1,
    dispatch_transport: str | None = None,
    dispatch_dedup: bool | None = None,
    send_bucket: bool | None = None,
    early_reduce: bool | None = None,
    combine_compress: bool | None = None,
    combine_transport: str | None = None,
    dispatch_rows_per_step: int | None = None,
    combine_rows_per_step: int | None = None,
    combine_inflight_groups: int | None = None,
    dispatch_mesh_aivs: int | None = None,
    combine_p1_aivs: int | None = None,
    dispatch_p1_aivs: int | None = None,
    combine_mesh_aivs: int | None = None,
) -> dict[str, Path]:
    """Build the 4A4F kernels without creating a process group or loading an ELF."""
    rows = comm_rows_per_step(dispatch_rows_per_step, combine_rows_per_step)
    dispatch = selected_dispatch(dispatch_transport)
    if dispatch not in DISPATCH_TRANSPORTS:
        raise ValueError(
            f"AFD_DG_DISPATCH_TRANSPORT must be one of {DISPATCH_TRANSPORTS}"
        )
    transport = selected_transport(combine_transport)
    if transport not in COMBINE_TRANSPORTS:
        raise ValueError(
            f"AFD_DG_COMBINE_TRANSPORT must be one of {COMBINE_TRANSPORTS}"
        )
    routes = aiv_routes(
        dispatch,
        transport,
        dispatch_mesh_aivs,
        combine_p1_aivs,
        dispatch_p1_aivs,
        combine_mesh_aivs,
    )
    return {
        name: Path(entry)
        for name, entry in _C._precompile_async(
            __version__,
            _ROOT,
            arch,
            attn_ranks_per_dp,
            routes.dispatch == "urma",
            transport == "urma",
            profile_level(),
            *rows,
            selected_combine_groups(transport, combine_inflight_groups),
            selected_dedup(dispatch_dedup),
            routes.dispatch == "urma" and bool(routes.mesh),
            selected_send_bucket(send_bucket),
            bool(routes.combine_mesh),
            selected_early_reduce(early_reduce),
            selected_combine_compress(combine_compress),
        ).items()
    }
