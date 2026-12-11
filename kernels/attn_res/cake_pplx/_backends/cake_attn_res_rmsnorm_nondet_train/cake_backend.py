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

Loader, validation, launch dispatch and autograd of Cake fused AttnRes + H=7168
RMSNorm training kernels (SM100 / SM103 / SM107), non-deterministic package.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any, Optional, Union

import torch

from . import cake_build, cake_jit

__all__ = [
    "ARCHES",
    "ARCH_BY_CAPABILITY",
    "HIDDEN",
    "MAX_VALUES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "CakeAttnResRmsnormNondetFunction",
    "arch_for_capability",
    "cake_attn_res_rmsnorm_nondet",
    "cake_attn_res_rmsnorm_nondet_train_backward",
    "cake_attn_res_rmsnorm_nondet_train_forward",
    "cake_attn_res_rmsnorm_nondet_train_retained_bytes",
    "cake_attn_res_rmsnorm_nondet_train_workspace_bytes",
    "device_arch",
    "is_cake_attn_res_rmsnorm_nondet_train_supported",
    "is_prebuilt",
    "library_name",
    "load",
    "sm_count",
    "stage_record",
]

ARCHES: tuple[str, ...] = tuple(cake_jit.ARCHES)
ARCH_BY_CAPABILITY: dict[tuple[int, int], str] = dict(cake_jit.ARCH_BY_CAPABILITY)
SUPPORTED_COMPUTE_CAPABILITIES: tuple[tuple[int, int], ...] = tuple(
    sorted(ARCH_BY_CAPABILITY)
)
HIDDEN: int = cake_jit.HIDDEN
MAX_VALUES: int = cake_jit.MAX_VALUES

_ALIGNMENT = 16
_MAX_TOKENS = 2**31 - 1
_BF16 = torch.bfloat16
_FP32 = torch.float32
_ROW_BYTES = HIDDEN * 4
_EPS_MIN = 2.0**-84


def arch_for_capability(capability: tuple[int, int]) -> Optional[str]:
    values = tuple(int(value) for value in capability)
    if len(values) != 2:
        return None
    return ARCH_BY_CAPABILITY.get((values[0], values[1]))


@functools.cache
def device_arch(device_index: int) -> str:
    capability = tuple(torch.cuda.get_device_capability(device_index))
    arch = arch_for_capability(capability)
    if arch is None:
        supported = ", ".join(
            f"sm_{major}{minor}a" for major, minor in SUPPORTED_COMPUTE_CAPABILITIES
        )
        raise RuntimeError(
            f"device cuda:{device_index} has compute capability {capability[0]}.{capability[1]}; "
            f"cake_attn_res_rmsnorm_nondet_train supports {supported}"
        )
    return arch


@functools.cache
def sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _resolve_device_index(
    device: Optional[Union[torch.device, str, int]],
) -> Optional[int]:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return int(torch.cuda.current_device())
    resolved = torch.device(device) if not isinstance(device, torch.device) else device
    if resolved.type != "cuda":
        return None
    return int(
        torch.cuda.current_device() if resolved.index is None else resolved.index
    )


def is_cake_attn_res_rmsnorm_nondet_train_supported(
    device: Optional[Union[torch.device, str, int]] = None,
) -> bool:
    index = _resolve_device_index(device)
    if index is None:
        return False
    return (
        arch_for_capability(tuple(torch.cuda.get_device_capability(index))) is not None
    )


def stage_record(
    stage: str,
    n: int,
    device_index: int,
    *,
    nw_bf16: bool = False,
    acc_dv: int = 0,
) -> str:
    return cake_jit.record(
        stage,
        n,
        nw_bf16=nw_bf16,
        acc_dv=acc_dv,
        arch=device_arch(device_index),
        sm_count=sm_count(device_index),
    )


def library_name(record_name: str, arch: str) -> str:
    return f"{cake_jit.MODULES[record_name]['library']}_{arch}"


def is_prebuilt(record_name: str, arch: str) -> bool:
    return cake_build.prebuilt_path(library_name(record_name, arch)) is not None


@functools.cache
def _load_library(record_name: str, arch: str) -> Any:
    return cake_build.load_library(library_name(record_name, arch))


def load(record_name: str, device_index: int) -> Any:
    return _load_library(record_name, device_arch(device_index))


def _run(record_name: str, device_index: int, args: tuple[Any, ...]) -> None:
    mod = load(record_name, device_index)
    getattr(mod, cake_jit.MODULES[record_name]["ffi_entry"])(*args)


def _groups(record_name: str, tokens: int, device_index: int) -> int:
    return cake_jit.groups(
        record_name, tokens, device_arch(device_index), sm_count(device_index)
    )


def cake_attn_res_rmsnorm_nondet_train_retained_bytes(T: int, n: int) -> int:
    if type(T) is not int or T < 0 or T > _MAX_TOKENS:
        raise ValueError(f"T must be an int in [0, {_MAX_TOKENS}], got {T!r}")
    if type(n) is not int or not 1 <= n <= MAX_VALUES:
        raise ValueError(f"n must be an int in [1, {MAX_VALUES}], got {n!r}")
    return 12 * T * n + 4 * T


def cake_attn_res_rmsnorm_nondet_train_workspace_bytes(
    T: int,
    n: int,
    device: Optional[Union[torch.device, str, int]] = None,
) -> int:
    if type(T) is not int or T < 0 or T > _MAX_TOKENS:
        raise ValueError(f"T must be an int in [0, {_MAX_TOKENS}], got {T!r}")
    if type(n) is not int or not 1 <= n <= MAX_VALUES:
        raise ValueError(f"n must be an int in [1, {MAX_VALUES}], got {n!r}")
    if T == 0:
        return 0
    index = _resolve_device_index(device)
    if index is None:
        raise RuntimeError("a CUDA device is required to query workspace size")
    rec = stage_record("bwd", n, index, nw_bf16=True, acc_dv=0)
    return 2 * _groups(rec, T, index) * _ROW_BYTES


def _tensor(name: str, value: Any) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _on_device(name: str, t: torch.Tensor, device: torch.device) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor, got {t.device}")
    if t.device != device:
        raise ValueError(f"{name} is on {t.device}, expected {device}")


def _row_layout(name: str, t: torch.Tensor, T: int, dtype: torch.dtype = _BF16) -> None:
    if t.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {t.dtype}")
    if t.ndim != 2 or int(t.shape[0]) != T or int(t.shape[1]) != HIDDEN:
        raise ValueError(
            f"{name} must have shape [{T}, {HIDDEN}], got {tuple(t.shape)}"
        )
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if T > 0 and t.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")


def _vec_layout(
    name: str, t: torch.Tensor, dtypes: tuple[torch.dtype, ...], device: torch.device
) -> None:
    _on_device(name, t, device)
    if t.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if t.ndim != 1 or int(t.shape[0]) != HIDDEN:
        raise ValueError(f"{name} must have shape [{HIDDEN}], got {tuple(t.shape)}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")


def _check_eps(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a float or int, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out) or out < _EPS_MIN:
        raise ValueError(f"{name} must be finite and at least {_EPS_MIN}, got {val!r}")
    return out


def _span(t: torch.Tensor) -> tuple[int, int]:
    nbytes = t.numel() * t.element_size()
    if nbytes == 0:
        return (0, 0)
    lo = int(t.data_ptr())
    return (lo, lo + nbytes)


def _no_overlap(
    name: str, t: torch.Tensor, others: Sequence[tuple[str, torch.Tensor]]
) -> None:
    lo, hi = _span(t)
    if lo == hi:
        return
    for other_name, other in others:
        olo, ohi = _span(other)
        if olo != ohi and lo < ohi and olo < hi:
            raise ValueError(f"{name} must not overlap {other_name}")


def _slots(xs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    pad = xs[0]
    return tuple(xs[j] if j < len(xs) else pad for j in range(MAX_VALUES))


def _check_operands(
    values: Any,
    w: Any,
    norm_w: Any,
    eps: Any,
    norm_eps: Any,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, int, float, float]:
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_VALUES:
        raise ValueError(f"values must be a list or tuple of 1 to {MAX_VALUES} tensors")
    vals = [_tensor(f"values[{j}]", v) for j, v in enumerate(values)]
    device = vals[0].device
    if not vals[0].is_cuda:
        raise ValueError(f"values[0] must be a CUDA tensor, got {device}")
    if vals[0].ndim != 2 or int(vals[0].shape[1]) != HIDDEN:
        raise ValueError(
            f"values[0] must have shape [T, {HIDDEN}], got {tuple(vals[0].shape)}"
        )
    T = int(vals[0].shape[0])
    if T > _MAX_TOKENS:
        raise ValueError(f"T={T} exceeds {_MAX_TOKENS}")
    for j, v in enumerate(vals):
        _on_device(f"values[{j}]", v, device)
        _row_layout(f"values[{j}]", v, T, _BF16)
    wt = _tensor("w", w)
    _vec_layout("w", wt, (_FP32,), device)
    nwt = _tensor("norm_w", norm_w)
    _vec_layout("norm_w", nwt, (_BF16, _FP32), device)
    eps_f = _check_eps("eps", eps)
    norm_eps_f = _check_eps("norm_eps", norm_eps)
    return vals, wt, nwt, T, eps_f, norm_eps_f


def _forward(
    values: Sequence[torch.Tensor],
    w: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    norm_eps: float,
    out: Optional[torch.Tensor],
    res_out: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    vals, wt, nwt, T, eps_f, norm_eps_f = _check_operands(
        values, w, norm_w, eps, norm_eps
    )
    n = len(vals)
    device = vals[0].device
    inputs: list[tuple[str, torch.Tensor]] = [
        *((f"values[{j}]", v) for j, v in enumerate(vals)),
        ("w", wt),
        ("norm_w", nwt),
    ]
    if out is None:
        y = torch.empty(T, HIDDEN, dtype=_BF16, device=device)
    else:
        y = _tensor("out", out)
        _on_device("out", y, device)
        _row_layout("out", y, T, _BF16)
        _no_overlap("out", y, inputs)
    if res_out is not None:
        ro = _tensor("res_out", res_out)
        _on_device("res_out", ro, device)
        _row_layout("res_out", ro, T, _BF16)
        _no_overlap("res_out", ro, [*inputs, ("out", y)])
    else:
        ro = None

    p = torch.empty(T, n, dtype=_FP32, device=device)
    r = torch.empty(T, n, dtype=_FP32, device=device)
    d = torch.empty(T, n, dtype=_FP32, device=device)
    r_norm = torch.empty(T, dtype=_FP32, device=device)
    if T == 0:
        return y, p, r, d, r_norm

    index = device.index
    nw_bf16 = nwt.dtype == _BF16
    rec = stage_record("fwd", n, index, nw_bf16=nw_bf16)
    g = _groups(rec, T, index)
    store_res = 1 if ro is not None else 0
    res_arg = ro if ro is not None else y
    args = (
        *_slots(vals),
        wt,
        nwt,
        y,
        res_arg,
        p,
        r,
        d,
        r_norm,
        T,
        n,
        eps_f,
        norm_eps_f,
        store_res,
    )
    _run(rec, index, (*args, cake_jit.cluster_ctas(rec) * g, 1, 1))
    return y, p, r, d, r_norm


def _launch_backward(
    dy: torch.Tensor,
    vals: list[torch.Tensor],
    wt: torch.Tensor,
    nwt: torch.Tensor,
    p: torch.Tensor,
    r: torch.Tensor,
    d: torch.Tensor,
    r_norm: torch.Tensor,
    T: int,
    dv_list: Optional[list[torch.Tensor]],
    acc_dv: int,
    dw_out: Optional[torch.Tensor],
    dnorm_w_out: Optional[torch.Tensor],
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    device = dy.device
    n = len(vals)
    if T == 0:
        if dv_list is None:
            dv_list = [
                torch.empty(0, HIDDEN, dtype=_BF16, device=device) for _ in range(n)
            ]
        dw_res = (
            torch.zeros(HIDDEN, dtype=_FP32, device=device)
            if dw_out is None
            else dw_out.zero_()
        )
        dnw_res = (
            torch.zeros(HIDDEN, dtype=_FP32, device=device)
            if dnorm_w_out is None
            else dnorm_w_out.zero_()
        )
        return dv_list, dw_res, dnw_res

    index = device.index
    nw_bf16 = nwt.dtype == _BF16
    if dv_list is None:
        dv_list = [torch.empty(T, HIDDEN, dtype=_BF16, device=device) for _ in range(n)]
    rec = stage_record("bwd", n, index, nw_bf16=nw_bf16, acc_dv=acc_dv)
    dwr = stage_record("dw_reduce", n, index)
    g = _groups(rec, T, index)
    # Allocate all workspace and outputs before issuing the PDL-chained backward + reduce pair.
    dw_rows = torch.empty(g, HIDDEN, dtype=_FP32, device=device)
    dnw_rows = torch.empty(g, HIDDEN, dtype=_FP32, device=device)
    dw_res = (
        torch.empty(HIDDEN, dtype=_FP32, device=device) if dw_out is None else dw_out
    )
    dnw_res = (
        torch.empty(HIDDEN, dtype=_FP32, device=device)
        if dnorm_w_out is None
        else dnorm_w_out
    )

    bwd_args = (
        dy,
        *_slots(vals),
        wt,
        nwt,
        p,
        r,
        d,
        r_norm,
        *_slots(dv_list),
        dw_rows,
        dnw_rows,
        T,
        n,
    )
    _run(rec, index, (*bwd_args, cake_jit.cluster_ctas(rec) * g, 1, 1))
    _run(
        dwr,
        index,
        (dw_rows, dnw_rows, dw_res, dnw_res, g, *cake_jit.dw_reduce_grid(dwr)),
    )
    return dv_list, dw_res, dnw_res


def _state_2d(name: str, t: Any, T: int, n: int, device: torch.device) -> torch.Tensor:
    tt = _tensor(name, t)
    _on_device(name, tt, device)
    if (
        tt.dtype != _FP32
        or tt.ndim != 2
        or tuple(tt.shape) != (T, n)
        or not tt.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous FP32 [{T}, {n}], got {tt.dtype} {tuple(tt.shape)}"
        )
    return tt


def _state_1d(name: str, t: Any, T: int, device: torch.device) -> torch.Tensor:
    tt = _tensor(name, t)
    _on_device(name, tt, device)
    if (
        tt.dtype != _FP32
        or tt.ndim != 1
        or int(tt.shape[0]) != T
        or not tt.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous FP32 [{T}], got {tt.dtype} {tuple(tt.shape)}"
        )
    return tt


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
    return _forward(values, w, norm_w, eps, norm_eps, out, res_out)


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
    vals, wt, nwt, T, _, _ = _check_operands(values, w, norm_w, 1.0, 1.0)
    n = len(vals)
    device = vals[0].device
    dy_t = _tensor("dy", dy)
    _on_device("dy", dy_t, device)
    _row_layout("dy", dy_t, T, _BF16)
    p_t = _state_2d("p", p, T, n, device)
    r_t = _state_2d("r", r, T, n, device)
    d_t = _state_2d("d", d, T, n, device)
    rn_t = _state_1d("r_norm", r_norm, T, device)

    if not isinstance(accumulate_dv, bool):
        raise TypeError(
            f"accumulate_dv must be a bool, got {type(accumulate_dv).__name__}"
        )
    inputs: list[tuple[str, torch.Tensor]] = [
        ("dy", dy_t),
        *((f"values[{j}]", v) for j, v in enumerate(vals)),
        ("w", wt),
        ("norm_w", nwt),
        ("p", p_t),
        ("r", r_t),
        ("d", d_t),
        ("r_norm", rn_t),
    ]
    dv_list: Optional[list[torch.Tensor]] = None
    acc_dv = 0
    if accumulate_dv:
        if dv is None:
            raise ValueError("dv must be provided when accumulate_dv=True")
        if not isinstance(dv, (list, tuple)) or len(dv) != n:
            raise ValueError(f"dv must be a list or tuple of {n} tensors")
        dv_list = [_tensor(f"dv[{j}]", g) for j, g in enumerate(dv)]
        dv_dtype = dv_list[0].dtype
        if dv_dtype not in (_BF16, _FP32):
            raise ValueError(
                f"accumulate_dv=True requires uniform BF16 or FP32 dv tensors, got {dv_dtype}"
            )
        acc_dv = 1 if dv_dtype == _BF16 else 2
        for j, g in enumerate(dv_list):
            _on_device(f"dv[{j}]", g, device)
            _row_layout(f"dv[{j}]", g, T, dv_dtype)
            _no_overlap(
                f"dv[{j}]", g, [*inputs, *((f"dv[{i}]", dv_list[i]) for i in range(j))]
            )
    elif dv is not None:
        if not isinstance(dv, (list, tuple)) or len(dv) != n:
            raise ValueError(f"dv must be a list or tuple of {n} tensors")
        dv_list = [_tensor(f"dv[{j}]", g) for j, g in enumerate(dv)]
        for j, g in enumerate(dv_list):
            _on_device(f"dv[{j}]", g, device)
            _row_layout(f"dv[{j}]", g, T, _BF16)
            _no_overlap(
                f"dv[{j}]", g, [*inputs, *((f"dv[{i}]", dv_list[i]) for i in range(j))]
            )

    dw_t: Optional[torch.Tensor] = None
    dnw_t: Optional[torch.Tensor] = None
    outs_so_far: list[tuple[str, torch.Tensor]] = [*inputs]
    if dv_list is not None:
        outs_so_far += [(f"dv[{j}]", g) for j, g in enumerate(dv_list)]
    if dw is not None:
        dw_t = _tensor("dw", dw)
        _vec_layout("dw", dw_t, (_FP32,), device)
        _no_overlap("dw", dw_t, outs_so_far)
        outs_so_far.append(("dw", dw_t))
    if dnorm_w is not None:
        dnw_t = _tensor("dnorm_w", dnorm_w)
        _vec_layout("dnorm_w", dnw_t, (_FP32,), device)
        _no_overlap("dnorm_w", dnw_t, outs_so_far)

    return _launch_backward(
        dy_t, vals, wt, nwt, p_t, r_t, d_t, rn_t, T, dv_list, acc_dv, dw_t, dnw_t
    )


def _grad_out(dy: Optional[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    if dy is None:
        return torch.zeros_like(like)
    if (
        dy.dtype == _BF16
        and dy.is_cuda
        and dy.get_device() == like.get_device()
        and dy.shape == like.shape
        and dy.is_contiguous()
        and not dy.data_ptr() % _ALIGNMENT
    ):
        return dy
    if dy.dtype != _BF16:
        dy = dy.to(_BF16)
    if not dy.is_contiguous():
        dy = dy.contiguous()
    elif dy.data_ptr() % _ALIGNMENT:
        dy = dy.clone()
    _on_device("dy", dy, like.device)
    _row_layout("dy", dy, int(like.shape[0]), _BF16)
    return dy


class CakeAttnResRmsnormNondetFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        w: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        norm_eps: float,
        *values: torch.Tensor,
    ) -> torch.Tensor:
        y, p, r, d, r_norm = _forward(values, w, norm_w, eps, norm_eps, None, None)
        ctx.save_for_backward(w, norm_w, p, r, d, r_norm, *values)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: Any, dy: Optional[torch.Tensor]
    ) -> tuple[Optional[torch.Tensor], ...]:
        w, norm_w, p, r, d, r_norm, *values = ctx.saved_tensors
        T = int(values[0].shape[0])
        dv, dw, dnorm_w = _launch_backward(
            _grad_out(dy, values[0]),
            list(values),
            w,
            norm_w,
            p,
            r,
            d,
            r_norm,
            T,
            None,
            0,
            None,
            None,
        )
        need = ctx.needs_input_grad
        dnw_grad = dnorm_w.to(norm_w.dtype) if need[1] else None
        return (
            dw if need[0] else None,
            dnw_grad,
            None,
            None,
            *(g if need[4 + j] else None for j, g in enumerate(dv)),
        )


def cake_attn_res_rmsnorm_nondet(
    values: Sequence[torch.Tensor],
    w: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    eps: float = 1e-5,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_VALUES:
        raise ValueError(f"values must be a list or tuple of 1 to {MAX_VALUES} tensors")
    return CakeAttnResRmsnormNondetFunction.apply(w, norm_w, eps, norm_eps, *values)
