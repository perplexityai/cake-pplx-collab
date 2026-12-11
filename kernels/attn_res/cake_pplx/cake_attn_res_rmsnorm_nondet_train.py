"""
Copyright (c) 2026, NVIDIA CORPORATION.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Cake non-deterministic fused attention-residual (AttnRes) + trailing H=7168 RMSNorm
training kernels (SM100 / SM103 / SM107).

Computes ``h = AttnRes(values, w, eps)`` in FP32 registers and immediately
applies ``RMSNorm(h, norm_w, norm_eps)`` inside the same CTA without writing
intermediate ``h`` to HBM (unless ``res_out`` is provided).  The backward takes
``dy`` directly and computes ``dv_0 .. dv_{n-1}`` (overwrite BF16 or in-place
``accumulate_dv=True`` into uniform BF16 or FP32 buffers), FP32 ``dw`` and FP32
``dnorm_w`` in a single HBM pass.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Optional, Union

import torch

from ._cake_pplx_api_attn_res import cake_api

if TYPE_CHECKING:
    from ._backends.cake_attn_res_rmsnorm_nondet_train import (
        CakeAttnResRmsnormNondetFunction,
    )

__all__ = [
    "ARCHES",
    "HIDDEN",
    "MAX_VALUES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "CakeAttnResRmsnormNondetFunction",
    "cake_attn_res_rmsnorm_nondet",
    "cake_attn_res_rmsnorm_nondet_train_backward",
    "cake_attn_res_rmsnorm_nondet_train_forward",
    "cake_attn_res_rmsnorm_nondet_train_retained_bytes",
    "cake_attn_res_rmsnorm_nondet_train_workspace_bytes",
    "is_cake_attn_res_rmsnorm_nondet_train_supported",
]

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
SUPPORTED_COMPUTE_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
HIDDEN = 7168
MAX_VALUES = 9
_BACKEND_OBJECTS = frozenset({"CakeAttnResRmsnormNondetFunction"})


@functools.cache
def _pkg() -> ModuleType:
    from ._backends import cake_attn_res_rmsnorm_nondet_train  # noqa: PLC0415

    return cake_attn_res_rmsnorm_nondet_train


def __getattr__(name: str) -> Any:
    if name in _BACKEND_OBJECTS:
        value = getattr(_pkg(), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _BACKEND_OBJECTS)


@cake_api
def cake_attn_res_rmsnorm_nondet(
    values: Sequence[torch.Tensor],
    w: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    eps: float = 1e-5,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    return _pkg().cake_attn_res_rmsnorm_nondet(
        values, w, norm_w, eps=eps, norm_eps=norm_eps
    )


@cake_api
def cake_attn_res_rmsnorm_nondet_train_forward(
    values: Sequence[torch.Tensor],
    w: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    eps: float = 1e-5,
    norm_eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
    res_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pkg().cake_attn_res_rmsnorm_nondet_train_forward(
        values, w, norm_w, eps=eps, norm_eps=norm_eps, out=out, res_out=res_out
    )


@cake_api
def cake_attn_res_rmsnorm_nondet_train_backward(
    dy: torch.Tensor,
    values: Sequence[torch.Tensor],
    w: torch.Tensor,
    norm_w: torch.Tensor,
    p: torch.Tensor,
    r: torch.Tensor,
    d: torch.Tensor,
    r_norm: torch.Tensor,
    *,
    dv: Optional[Sequence[torch.Tensor]] = None,
    accumulate_dv: bool = False,
    dw: Optional[torch.Tensor] = None,
    dnorm_w: Optional[torch.Tensor] = None,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    return _pkg().cake_attn_res_rmsnorm_nondet_train_backward(
        dy,
        values,
        w,
        norm_w,
        p,
        r,
        d,
        r_norm,
        dv=dv,
        accumulate_dv=accumulate_dv,
        dw=dw,
        dnorm_w=dnorm_w,
    )


@cake_api
def cake_attn_res_rmsnorm_nondet_train_workspace_bytes(
    T: int,
    n: int,
    device: Optional[Union[torch.device, str, int]] = None,
) -> int:
    return _pkg().cake_attn_res_rmsnorm_nondet_train_workspace_bytes(
        T, n, device=device
    )


@cake_api
def cake_attn_res_rmsnorm_nondet_train_retained_bytes(T: int, n: int) -> int:
    return _pkg().cake_attn_res_rmsnorm_nondet_train_retained_bytes(T, n)


@cake_api
def is_cake_attn_res_rmsnorm_nondet_train_supported(
    device: Optional[Union[torch.device, str, int]] = None,
) -> bool:
    return _pkg().is_cake_attn_res_rmsnorm_nondet_train_supported(device=device)
