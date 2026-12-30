# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Model dimensions and layer-weight contracts for device-selected Mega."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .ops.mega.async_mega import Layer

    LayerWeights = Layer


@runtime_checkable
class MegaAttentionModel(Protocol):
    def get_mega_shared_weights(self) -> dict[int, LayerWeights]: ...


@dataclass(frozen=True)
class MegaModelSpec:
    """Model-independent dimensions and activation parameters for Mega kernels."""

    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    clamp: float
