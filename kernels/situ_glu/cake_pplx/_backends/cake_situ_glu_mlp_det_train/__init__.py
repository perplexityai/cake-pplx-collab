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

Backend of :mod:`cake_pplx.cake_situ_glu_mlp_det_train`: fused dense GEMM +
SiTU-GLU training steps (SM100 / SM103 / SM107), deterministic.

Ships :func:`cake_situ_glu_mlp_det_train_gate_up_forward` and
:func:`cake_situ_glu_mlp_det_train_down_dgrad`. Every output tile accumulates
its full K range in ascending K order inside one FP32 accumulator with no
split-K, no stream-K, no atomics and no workspace.
"""

from __future__ import annotations

import functools
import math
import numbers
import operator
import struct
from typing import Any, Callable, Optional

import torch

from . import cake_jit
from .cake_jit import (
    ALIGNMENT_BYTES,
    ARCH_BY_CAPABILITY,
    ARCHES,
    GROUP_M,
    MAX_H,
    MAX_ROWS,
    MAX_WIDTH,
    VECTOR_ELEMENTS,
    WIDTH_MULTIPLE,
)

SUPPORTED_COMPUTE_CAPABILITIES: tuple[tuple[int, int], ...] = tuple(sorted(ARCH_BY_CAPABILITY))

_WHAT = "Cake SiTU-GLU MLP training"
TWO_LOG2E_F32 = 2.885390043258667
_I32_MAX = 2**31 - 1

__all__ = [
    "ARCHES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "WIDTH_MULTIPLE",
    "cake_situ_glu_mlp_det_train_down_dgrad",
    "cake_situ_glu_mlp_det_train_gate_up_forward",
    "is_cake_situ_glu_mlp_det_train_supported",
]


# ----------------------------------------------------------------------------------------------------------------
# Devices and libraries


def arch_for_capability(capability: tuple[int, int]) -> Optional[str]:
    values = tuple(int(value) for value in capability)
    if len(values) != 2:
        return None
    return ARCH_BY_CAPABILITY.get((values[0], values[1]))


@functools.cache
def _arch_of_index(device_index: int) -> Optional[str]:
    return arch_for_capability(tuple(torch.cuda.get_device_capability(device_index)))


def device_arch(device_index: int) -> str:
    arch = _arch_of_index(int(device_index))
    if arch is None:
        capability = tuple(torch.cuda.get_device_capability(device_index))
        raise RuntimeError(
            f"device {device_index} (capability {capability}) is not an exported {_WHAT} target; the exported "
            f"architectures are {ARCHES} (capabilities {list(SUPPORTED_COMPUTE_CAPABILITIES)})"
        )
    return arch


def is_cake_situ_glu_mlp_det_train_supported(device: torch.device) -> bool:
    """Whether ``device`` is a CUDA device of an exported architecture."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _arch_of_index(int(index)) is not None


def library_name(name: str, arch: str) -> str:
    record = cake_jit.MODULES[name]
    if arch not in record["arches"]:
        raise RuntimeError(f"{_WHAT} record {name} is not delivered for {arch}; its architectures: {record['arches']}")
    return f"{record['library']}_{arch}"


@functools.cache
def load(name: str, arch: str) -> Any:
    from . import cake_build  # noqa: PLC0415

    return cake_build.load_library(library_name(name, arch))


def specs_for_arch(arch: str) -> list[Any]:
    """JIT specifications of every ``arch`` library of ``build.json`` without a prebuilt file."""
    from . import cake_build  # noqa: PLC0415

    return cake_build.jit_specs(arch)


@functools.cache
def parameters(name: str) -> tuple[str, ...]:
    names: list[str] = []
    axes: list[str] = []
    for kind, key in cake_jit.MODULES[name]["arg_plan"]:
        if kind == "grid":
            axes.append(key)
        elif axes:
            raise ValueError(f"record {name}: parameter {key!r} follows grid arguments")
        else:
            names.append(key)
    if axes != ["grid_x", "grid_y", "grid_z"]:
        raise ValueError(f"record {name}: arg_plan must end with grid_x, grid_y, grid_z; got {axes}")
    return tuple(names)


@functools.cache
def _entry(name: str, arch: str) -> Any:
    return getattr(load(name, arch), cake_jit.MODULES[name]["ffi_entry"])


@functools.cache
def _dispatch(stage: str, device_index: int) -> tuple[Any, bool]:
    """Cached ``(ffi_entry, stage_gu)`` for ``(stage, device_index)``, verifying positional arg order once."""
    arch = device_arch(device_index)
    name = cake_jit.select(stage, arch)
    rec = cake_jit.MODULES[name]
    stage_gu = bool(rec["stage_gu"])
    want_h = bool(rec["store_h"])
    expected = (
        ("A", "B", "GATE", "UP") if stage_gu else ("A", "B", "gate", "up")
    ) + (
        ("d_gate", "d_up", "h", "dh_out") if want_h else ("d_gate", "d_up", "dh_out")
    ) + (
        "rows",
        "width",
        "m_tiles",
        "n_tiles",
        "group_m",
        "promo_code",
        "k_iters",
        "num_cluster_tiles",
        "store_dh",
    ) + (
        () if stage_gu else ("gate_stride", "up_stride")
    ) + (
        ("d_gate_stride", "d_up_stride", "h_stride", "dh_stride") if want_h else ("d_gate_stride", "d_up_stride", "dh_stride")
    ) + ("beta", "lb", "k1", "k2", "enable_pdl")
    got = parameters(name)
    if got != expected:
        raise RuntimeError(f"record {name}: unexpected arg_plan parameter order {got!r} != {expected!r}")
    return _entry(name, arch), stage_gu


@functools.cache
def _dispatch_gate_up_fwd(device_index: int) -> Any:
    """Cached FFI entry for ``gate_up_fwd``, verifying positional arg order once."""
    arch = device_arch(device_index)
    name = cake_jit.select("gate_up_fwd", arch)
    expected = (
        "A",
        "W_GATE",
        "W_UP",
        "h_out",
        "gate_out",
        "up_out",
        "rows",
        "width",
        "m_tiles",
        "n_tiles",
        "group_m",
        "promo_code",
        "k_iters",
        "num_cluster_tiles",
        "store_gu",
        "h_stride",
        "gate_stride",
        "up_stride",
        "beta",
        "lb",
        "k1",
        "k2",
        "enable_pdl",
    )
    got = parameters(name)
    if got != expected:
        raise RuntimeError(f"record {name}: unexpected arg_plan parameter order {got!r} != {expected!r}")
    return _entry(name, arch)


# ----------------------------------------------------------------------------------------------------------------
# Validation (all checks run before any copy, allocation or launch)


@functools.lru_cache(maxsize=64)
def _scalars_cached(beta: float, lb: float) -> tuple[float, float, float, float]:
    def _one(number: float, name: str) -> float:
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {number!r}")
        try:
            rounded = struct.unpack("<f", struct.pack("<f", number))[0]
        except OverflowError:
            raise ValueError(f"{name} {number!r} is past the FP32 range") from None
        if rounded <= 0.0:
            raise ValueError(f"{name} {number!r} rounds to 0 in FP32")
        return rounded

    beta32, lb32 = _one(beta, "beta"), _one(lb, "lb")
    k1, k2 = _fp32(-TWO_LOG2E_F32 / beta32), _fp32(-TWO_LOG2E_F32 / lb32)
    constants = (
        ("k1 = -2 log2(e) / beta", k1),
        ("k2 = -2 log2(e) / lb", k2),
        ("beta lb", _fp32(beta32 * lb32)),
        ("beta (1 + 2^-21)", _fp32(beta32 * (1.0 + 2.0**-21))),
        ("lb (1 + 2^-21)", _fp32(lb32 * (1.0 + 2.0**-21))),
    )
    for name, value in constants:
        if value is None:
            raise ValueError(f"{name} is past the FP32 range (beta {beta32!r}, lb {lb32!r})")
    return beta32, lb32, k1, k2


def _fp32(value: float) -> Optional[float]:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return None


def _scalars(beta: Any, lb: Any) -> tuple[float, float, float, float]:
    if type(beta) is float and type(lb) is float:
        return _scalars_cached(beta, lb)
    for val, name in ((beta, "beta"), (lb, "lb")):
        if isinstance(val, (bool, torch.Tensor)) or not isinstance(val, numbers.Real):
            raise TypeError(
                f"{name} must be a Python float (a run-time FP32 scalar of the launch), got {type(val).__name__}"
            )
    return _scalars_cached(float(beta), float(lb))


def _check_tensor(tensor: Any, name: str, device: Optional[torch.device]) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device.type != "cuda":
        raise RuntimeError(f"{_WHAT} requires CUDA tensors; {name} is on {tensor.device}")
    if device is not None and tensor.device != device:
        raise RuntimeError(f"{name} must live on {device}, got {tensor.device}")
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be torch.bfloat16, got {tensor.dtype}")
    if tensor.dim() != 2:
        raise ValueError(f"{name} must be 2-D, got shape {tuple(tensor.shape)}")
    return tensor


def _conforming(tensor: torch.Tensor, *, require_non_overlapping_rows: bool = False) -> bool:
    rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
    if rows == 0:
        return True
    if tensor.stride(1) != 1 or tensor.data_ptr() % ALIGNMENT_BYTES != 0:
        return False
    if rows == 1:
        return True
    s0 = int(tensor.stride(0))
    if s0 % VECTOR_ELEMENTS != 0:
        return False
    if require_non_overlapping_rows and s0 < cols:
        return False
    return True


def _row_stride(tensor: torch.Tensor) -> int:
    return int(tensor.stride(0)) if tensor.shape[0] > 1 else int(tensor.shape[1])


def _as_3d_tma(tensor: torch.Tensor) -> torch.Tensor:
    """View a conforming 2-D ``[R, C]`` tensor as ``[1, R, C]`` with a TMA-valid row stride (even at ``R == 1``)."""
    rows = tensor.shape[0]
    if rows > 1:
        return tensor.unsqueeze(0)
    cols = tensor.shape[1]
    return tensor.as_strided((1, rows, cols), (cols, cols, 1))


def _prepare_activation(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.shape[0] == 0 or _conforming(tensor):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


_ViewInfo = tuple[int, int, int, int, int, int]


def _view_info(t: torch.Tensor) -> _ViewInfo:
    return (
        int(t.untyped_storage().data_ptr()),
        int(t.data_ptr()),
        int(t.shape[0]),
        int(t.shape[1]),
        int(t.stride(0)),
        int(t.stride(1)),
    )


def _byte_bounds(t: torch.Tensor) -> tuple[int, int]:
    """Conservative virtual-address byte span ``[lo, hi)`` of a 2-D BF16 tensor (no ``untyped_storage()`` call)."""
    rows, cols = t.shape[0], t.shape[1]
    base = t.data_ptr()
    if rows == 0 or cols == 0:
        return base, base
    s0, s1 = t.stride(0) * 2, t.stride(1) * 2
    lo = base
    hi = base + 2
    if rows > 1:
        d0 = (rows - 1) * s0
        if d0 >= 0:
            hi += d0
        else:
            lo += d0
    if cols > 1:
        d1 = (cols - 1) * s1
        if d1 >= 0:
            hi += d1
        else:
            lo += d1
    return lo, hi


def _check_overlaps(outputs: list[tuple[str, torch.Tensor]], inputs: list[tuple[str, torch.Tensor]]) -> None:
    """Refuse any output overlapping any input or other output; fast-paths disjoint virtual-address spans."""
    out_bounds = [(name, t, *_byte_bounds(t)) for name, t in outputs]
    in_bounds = [(name, t, *_byte_bounds(t)) for name, t in inputs]
    info_cache: dict[int, _ViewInfo] = {}

    def info(t: torch.Tensor) -> _ViewInfo:
        key = id(t)
        got = info_cache.get(key)
        if got is None:
            got = _view_info(t)
            info_cache[key] = got
        return got

    for i, (oname, ot, olo, ohi) in enumerate(out_bounds):
        for iname, it, ilo, ihi in in_bounds:
            if olo < ihi and ilo < ohi and _infos_overlap(info(ot), info(it)):
                raise ValueError(f"output {oname} overlaps input {iname}")
        for oname2, ot2, olo2, ohi2 in out_bounds[i + 1 :]:
            if olo < ohi2 and olo2 < ohi and _infos_overlap(info(ot), info(ot2)):
                raise ValueError(f"output {oname} overlaps output {oname2}")


def _infos_overlap(a: _ViewInfo, b: _ViewInfo) -> bool:
    stor_a, base_a, rows_a, cols_a, st0_a, st1_a = a
    stor_b, base_b, rows_b, cols_b, st0_b, st1_b = b
    if rows_a == 0 or rows_b == 0 or cols_a == 0 or cols_b == 0 or stor_a != stor_b:
        return False
    w_a, w_b = cols_a * 2, cols_b * 2
    if st1_a == 1 and st1_b == 1:
        if rows_a == 1 and rows_b == 1:
            return base_a < base_b + w_b and base_b < base_a + w_a
        s_a = st0_a * 2 if rows_a > 1 else (st0_b * 2 if rows_b > 1 else max(w_a, w_b))
        s_b = st0_b * 2 if rows_b > 1 else s_a
        if s_a == s_b and s_a > 0 and s_a >= max(w_a, w_b):
            r0_a, c0_a = divmod(base_a - stor_a, s_a)
            r0_b, c0_b = divmod(base_b - stor_b, s_b)
            if c0_a + w_a <= s_a and c0_b + w_b <= s_b:
                return r0_a < r0_b + rows_b and r0_b < r0_a + rows_a and c0_a < c0_b + w_b and c0_b < c0_a + w_a
    s_a_b = st0_a * 2 if rows_a > 1 else w_a
    lo_a, hi_a = (base_a, base_a + (rows_a - 1) * s_a_b + w_a) if s_a_b >= 0 else (base_a + (rows_a - 1) * s_a_b, base_a + w_a)
    s_b_b = st0_b * 2 if rows_b > 1 else w_b
    lo_b, hi_b = (base_b, base_b + (rows_b - 1) * s_b_b + w_b) if s_b_b >= 0 else (base_b + (rows_b - 1) * s_b_b, base_b + w_b)
    return lo_a < hi_b and lo_b < hi_a


def _views_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Exact overlap test for 2-D row-strided BF16 views sharing a storage."""
    if a.shape[0] == 0 or b.shape[0] == 0 or a.shape[1] == 0 or b.shape[1] == 0:
        return False
    return _infos_overlap(_view_info(a), _view_info(b))


def _check_output(tensor: Any, name: str, *, rows: int, cols: int, device: torch.device) -> torch.Tensor:
    tensor = _check_tensor(tensor, name, device)
    if (int(tensor.shape[0]), int(tensor.shape[1])) != (rows, cols):
        raise ValueError(f"{name} must have shape [{rows}, {cols}], got {tuple(tensor.shape)}")
    if rows > 0 and not _conforming(tensor, require_non_overlapping_rows=True):
        raise ValueError(
            f"{name} must have unit last stride, row stride a multiple of {VECTOR_ELEMENTS} elements and >= {cols}, "
            f"and {ALIGNMENT_BYTES}-byte aligned base; got strides {tuple(tensor.stride())} at {tensor.data_ptr():#x}"
        )
    return tensor


# ----------------------------------------------------------------------------------------------------------------
# Public entry point bodies


def cake_situ_glu_mlp_det_train_gate_up_forward(
    x: torch.Tensor,
    w_gate_up_or_gate: torch.Tensor,
    w_up: Optional[torch.Tensor] = None,
    *,
    beta: float = 4.0,
    lb: float = 25.0,
    out: Optional[torch.Tensor] = None,
    store_gate_up: bool = False,
    gate_up_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused gate/up projection forward + SiTU-GLU forward in one deterministic launch."""
    if not isinstance(store_gate_up, bool):
        raise TypeError(f"store_gate_up must be a bool, got {type(store_gate_up).__name__}")
    if enable_pdl is not None and not isinstance(enable_pdl, bool):
        raise TypeError(f"enable_pdl must be a bool or None, got {type(enable_pdl).__name__}")

    # 1. Check operands, device, architecture, shapes and scalars BEFORE any copy, allocation or launch.
    x = _check_tensor(x, "x", None)
    device = x.device
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    w_gate_up_or_gate = _check_tensor(w_gate_up_or_gate, "w_gate_up_or_gate", device)
    merged_w = w_up is None
    if not merged_w:
        w_up = _check_tensor(w_up, "w_up", device)

    # Architecture check runs even when T == 0.
    device_arch(device_index)

    rows, k_dim = int(x.shape[0]), int(x.shape[1])
    if k_dim <= 0 or k_dim % VECTOR_ELEMENTS != 0 or k_dim > MAX_H:
        raise ValueError(f"K (x.shape[1]) must be a positive multiple of {VECTOR_ELEMENTS} up to {MAX_H}, got {k_dim}")
    if rows > MAX_ROWS or rows > 2147483392:
        raise ValueError(f"T (x.shape[0]) must be at most {min(MAX_ROWS, 2147483392)}, got {rows}")

    if merged_w:
        w_rows, w_k = int(w_gate_up_or_gate.shape[0]), int(w_gate_up_or_gate.shape[1])
        if w_k != k_dim:
            raise ValueError(
                f"merged w_gate_up must have {k_dim} columns matching x.shape[1], got {tuple(w_gate_up_or_gate.shape)}"
            )
        if w_rows % 2 != 0:
            raise ValueError(
                f"merged w_gate_up must have an even row count 2*I, got {tuple(w_gate_up_or_gate.shape)}"
            )
        width = w_rows // 2
        if width < WIDTH_MULTIPLE or width % WIDTH_MULTIPLE != 0 or width > MAX_WIDTH:
            raise ValueError(
                f"I (w_gate_up.shape[0] // 2) must be a positive multiple of {WIDTH_MULTIPLE} up to {MAX_WIDTH}, got {width}"
            )
        if not _conforming(w_gate_up_or_gate, require_non_overlapping_rows=False):
            raise ValueError(
                f"w_gate_up_or_gate must have unit last stride, row stride a multiple of {VECTOR_ELEMENTS} elements, "
                f"and {ALIGNMENT_BYTES}-byte aligned base; got strides {tuple(w_gate_up_or_gate.stride())} at "
                f"{w_gate_up_or_gate.data_ptr():#x}"
            )
        w_gate = w_gate_up_or_gate.narrow(0, 0, width)
        w_up_t = w_gate_up_or_gate.narrow(0, width, width)
    else:
        assert w_up is not None
        width, w_k = int(w_gate_up_or_gate.shape[0]), int(w_gate_up_or_gate.shape[1])
        if w_k != k_dim:
            raise ValueError(
                f"w_gate must have {k_dim} columns matching x.shape[1], got {tuple(w_gate_up_or_gate.shape)}"
            )
        if width < WIDTH_MULTIPLE or width % WIDTH_MULTIPLE != 0 or width > MAX_WIDTH:
            raise ValueError(
                f"I (w_gate.shape[0]) must be a positive multiple of {WIDTH_MULTIPLE} up to {MAX_WIDTH}, got {width}"
            )
        if (int(w_up.shape[0]), int(w_up.shape[1])) != (width, k_dim):
            raise ValueError(f"w_up must have shape [{width}, {k_dim}], got {tuple(w_up.shape)}")
        for wname, wt in (("w_gate", w_gate_up_or_gate), ("w_up", w_up)):
            if not _conforming(wt, require_non_overlapping_rows=False):
                raise ValueError(
                    f"{wname} must have unit last stride, row stride a multiple of {VECTOR_ELEMENTS} elements, and "
                    f"{ALIGNMENT_BYTES}-byte aligned base; got strides {tuple(wt.stride())} at {wt.data_ptr():#x}"
                )
        w_gate = w_gate_up_or_gate
        w_up_t = w_up

    if rows > 0:
        m_tiles, n_tiles, k_iters, tiles = cake_jit.plan_gate_up_fwd(rows, k_dim, width)
        if (
            2 * tiles > _I32_MAX
            or m_tiles * n_tiles > _I32_MAX
            or GROUP_M * n_tiles > _I32_MAX
            or GROUP_M * m_tiles > _I32_MAX
        ):
            raise ValueError(f"grid size for T={rows}, I={width} exceeds 32-bit kernel bounds")

    beta32, lb32, k1, k2 = _scalars(beta, lb)

    want_gu = store_gate_up or (gate_up_out is not None)
    checked_outputs: list[tuple[str, torch.Tensor]] = []
    if out is not None:
        out = _check_output(out, "out", rows=rows, cols=width, device=device)
        checked_outputs.append(("out", out))
    if gate_up_out is not None:
        gate_up_out = _check_output(gate_up_out, "gate_up_out", rows=rows, cols=2 * width, device=device)
        checked_outputs.append(("gate_up_out", gate_up_out))

    if checked_outputs and rows > 0:
        inputs: list[tuple[str, torch.Tensor]] = [("x", x), ("w_gate_up_or_gate", w_gate_up_or_gate)]
        if not merged_w:
            assert w_up is not None
            inputs.append(("w_up", w_up))
        _check_overlaps(checked_outputs, inputs)

    # 2. Allocate missing outputs (after all checks pass).
    h_ret = out if out is not None else torch.empty((rows, width), device=device, dtype=torch.bfloat16)
    gu_ret: Optional[torch.Tensor] = None
    if want_gu:
        gu_ret = (
            gate_up_out
            if gate_up_out is not None
            else torch.empty((rows, 2 * width), device=device, dtype=torch.bfloat16)
        )

    # 3. T == 0: launch nothing and load no library.
    if rows == 0:
        return h_ret, gu_ret

    # 4. Prepare activations (copy once only if nonconforming) and launch directly with positional args.
    x_r = _prepare_activation(x)
    entry = _dispatch_gate_up_fwd(device_index)
    use_pdl = True if enable_pdl is None else enable_pdl
    h_stride = _row_stride(h_ret)
    if want_gu:
        assert gu_ret is not None
        g_view = gu_ret.narrow(1, 0, width)
        u_view = gu_ret.narrow(1, width, width)
        g_stride = _row_stride(g_view)
        u_stride = g_stride
    else:
        g_view = h_ret
        u_view = h_ret
        g_stride = h_stride
        u_stride = h_stride

    entry(
        _as_3d_tma(x_r),
        _as_3d_tma(w_gate),
        _as_3d_tma(w_up_t),
        h_ret,
        g_view,
        u_view,
        rows,
        width,
        m_tiles,
        n_tiles,
        GROUP_M,
        0,
        k_iters,
        tiles,
        1 if want_gu else 0,
        h_stride,
        g_stride,
        u_stride,
        beta32,
        lb32,
        k1,
        k2,
        use_pdl,
        2 * tiles,
        1,
        1,
    )
    return h_ret, gu_ret


def cake_situ_glu_mlp_det_train_down_dgrad(
    grad_y: torch.Tensor,
    w_down: torch.Tensor,
    gate_up_or_gate: torch.Tensor,
    up: Optional[torch.Tensor] = None,
    *,
    beta: float = 4.0,
    lb: float = 25.0,
    store_h: bool = False,
    out: Optional[torch.Tensor] = None,
    grad_gate_up_or_gate: Optional[torch.Tensor] = None,
    grad_up: Optional[torch.Tensor] = None,
    dh_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """Fused down-projection input gradient + SiTU-GLU backward in one deterministic launch."""
    if not isinstance(store_h, bool):
        raise TypeError(f"store_h must be a bool, got {type(store_h).__name__}")
    if enable_pdl is not None and not isinstance(enable_pdl, bool):
        raise TypeError(f"enable_pdl must be a bool or None, got {type(enable_pdl).__name__}")

    # 1. Check operands, device, architecture, shapes and scalars BEFORE any copy, allocation or launch.
    grad_y = _check_tensor(grad_y, "grad_y", None)
    device = grad_y.device
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    w_down = _check_tensor(w_down, "w_down", device)
    gate_up_or_gate = _check_tensor(gate_up_or_gate, "gate_up_or_gate", device)
    merged = up is None
    if not merged:
        up = _check_tensor(up, "up", device)

    # Architecture check runs even when T == 0.
    arch = device_arch(device_index)

    rows, h_dim = int(grad_y.shape[0]), int(grad_y.shape[1])
    w_h, width = int(w_down.shape[0]), int(w_down.shape[1])
    if w_h != h_dim:
        raise ValueError(f"w_down must have {h_dim} rows matching grad_y.shape[1], got {tuple(w_down.shape)}")
    if h_dim <= 0 or h_dim % VECTOR_ELEMENTS != 0 or h_dim > MAX_H:
        raise ValueError(f"H (grad_y.shape[1]) must be a positive multiple of {VECTOR_ELEMENTS} up to {MAX_H}, got {h_dim}")
    if width < WIDTH_MULTIPLE or width % WIDTH_MULTIPLE != 0 or width > MAX_WIDTH:
        raise ValueError(
            f"I (w_down.shape[1]) must be a positive multiple of {WIDTH_MULTIPLE} up to {MAX_WIDTH}, got {width}"
        )
    if rows > MAX_ROWS or rows > 2147483392:
        raise ValueError(f"T (grad_y.shape[0]) must be at most {min(MAX_ROWS, 2147483392)}, got {rows}")
    if rows > 0:
        m_tiles, n_tiles, k_iters, tiles = cake_jit.plan(rows, h_dim, width)
        if 2 * tiles > _I32_MAX or m_tiles * n_tiles > _I32_MAX or GROUP_M * n_tiles > _I32_MAX:
            raise ValueError(f"grid size for T={rows}, I={width} exceeds 32-bit kernel bounds")

    if merged:
        if (int(gate_up_or_gate.shape[0]), int(gate_up_or_gate.shape[1])) != (rows, 2 * width):
            raise ValueError(
                f"merged gate_up must have shape [{rows}, {2 * width}], got {tuple(gate_up_or_gate.shape)}"
            )
        if grad_up is not None:
            raise ValueError("grad_up must be None when gate_up is merged (up is None)")
    else:
        assert up is not None
        if (int(gate_up_or_gate.shape[0]), int(gate_up_or_gate.shape[1])) != (rows, width):
            raise ValueError(f"gate must have shape [{rows}, {width}], got {tuple(gate_up_or_gate.shape)}")
        if (int(up.shape[0]), int(up.shape[1])) != (rows, width):
            raise ValueError(f"up must have shape [{rows}, {width}], got {tuple(up.shape)}")

    # Weights are never copied: nonconforming w_down is refused.
    if not _conforming(w_down, require_non_overlapping_rows=False):
        raise ValueError(
            f"w_down must have unit last stride, row stride a multiple of {VECTOR_ELEMENTS} elements, and "
            f"{ALIGNMENT_BYTES}-byte aligned base; got strides {tuple(w_down.stride())} at {w_down.data_ptr():#x}"
        )

    beta32, lb32, k1, k2 = _scalars(beta, lb)

    # A caller-provided ``out`` turns ``store_h`` on.
    want_h = store_h or (out is not None)
    checked_outputs: list[tuple[str, torch.Tensor]] = []
    if out is not None:
        out = _check_output(out, "out", rows=rows, cols=width, device=device)
        checked_outputs.append(("out", out))
    if merged:
        if grad_gate_up_or_gate is not None:
            grad_gate_up_or_gate = _check_output(
                grad_gate_up_or_gate, "grad_gate_up_or_gate", rows=rows, cols=2 * width, device=device
            )
            checked_outputs.append(("grad_gate_up_or_gate", grad_gate_up_or_gate))
    else:
        if (grad_gate_up_or_gate is None) != (grad_up is None):
            raise ValueError("for separate gate/up inputs, pass both grad_gate_up_or_gate and grad_up, or neither")
        if grad_gate_up_or_gate is not None:
            grad_gate_up_or_gate = _check_output(
                grad_gate_up_or_gate, "grad_gate_up_or_gate", rows=rows, cols=width, device=device
            )
            grad_up = _check_output(grad_up, "grad_up", rows=rows, cols=width, device=device)
            checked_outputs.append(("grad_gate_up_or_gate", grad_gate_up_or_gate))
            checked_outputs.append(("grad_up", grad_up))
    if dh_out is not None:
        dh_out = _check_output(dh_out, "dh_out", rows=rows, cols=width, device=device)
        checked_outputs.append(("dh_out", dh_out))

    # Exact overlap refusal (only when caller provided at least one output buffer; fast-paths disjoint byte spans).
    if checked_outputs and rows > 0:
        inputs_d: list[tuple[str, torch.Tensor]] = [
            ("grad_y", grad_y),
            ("w_down", w_down),
            ("gate_up_or_gate", gate_up_or_gate),
        ]
        if not merged:
            assert up is not None
            inputs_d.append(("up", up))
        _check_overlaps(checked_outputs, inputs_d)

    # 2. Allocate missing outputs (after all checks pass).
    h_ret: Optional[torch.Tensor] = None
    if want_h:
        h_ret = out if out is not None else torch.empty((rows, width), device=device, dtype=torch.bfloat16)

    if merged:
        d_gate_up = (
            grad_gate_up_or_gate
            if grad_gate_up_or_gate is not None
            else torch.empty((rows, 2 * width), device=device, dtype=torch.bfloat16)
        )
        d_gate_view = d_gate_up[:, :width]
        d_up_view = d_gate_up[:, width:]
        d_ret_0: torch.Tensor = d_gate_up
        d_ret_1: Optional[torch.Tensor] = None
    else:
        if grad_gate_up_or_gate is not None:
            assert grad_up is not None
            d_gate_view = grad_gate_up_or_gate
            d_up_view = grad_up
        else:
            d_gate_view = torch.empty((rows, width), device=device, dtype=torch.bfloat16)
            d_up_view = torch.empty((rows, width), device=device, dtype=torch.bfloat16)
        d_ret_0 = d_gate_view
        d_ret_1 = d_up_view

    # 3. T == 0: launch nothing and load no library.
    if rows == 0:
        return h_ret, d_ret_0, d_ret_1

    # 4. Prepare activations (copy once only if nonconforming) and launch directly with positional args.
    grad_y_r = _prepare_activation(grad_y)
    if merged:
        gu_r = _prepare_activation(gate_up_or_gate)
        gate_r = gu_r[:, :width]
        up_r = gu_r[:, width:]
    else:
        assert up is not None
        gate_r = _prepare_activation(gate_up_or_gate)
        up_r = _prepare_activation(up)

    entry, stage_gu = _dispatch("down_dgrad_h" if want_h else "down_dgrad", device_index)
    store_dh_flag = 1 if dh_out is not None else 0
    dh_buf = dh_out if dh_out is not None else d_gate_view
    pdl_flag = 1 if (enable_pdl is None or enable_pdl) else 0
    a_tma = _as_3d_tma(grad_y_r)
    b_tma = _as_3d_tma(w_down)
    dg_s = _row_stride(d_gate_view)
    du_s = _row_stride(d_up_view)
    dh_s = _row_stride(dh_buf)
    gx = 2 * tiles

    if stage_gu:
        g_tma, u_tma = _as_3d_tma(gate_r), _as_3d_tma(up_r)
        if want_h:
            assert h_ret is not None
            entry(
                a_tma, b_tma, g_tma, u_tma, d_gate_view, d_up_view, h_ret, dh_buf,
                rows, width, m_tiles, n_tiles, GROUP_M, 0, k_iters, tiles, store_dh_flag,
                dg_s, du_s, _row_stride(h_ret), dh_s, beta32, lb32, k1, k2, pdl_flag, gx, 1, 1,
            )
        else:
            entry(
                a_tma, b_tma, g_tma, u_tma, d_gate_view, d_up_view, dh_buf,
                rows, width, m_tiles, n_tiles, GROUP_M, 0, k_iters, tiles, store_dh_flag,
                dg_s, du_s, dh_s, beta32, lb32, k1, k2, pdl_flag, gx, 1, 1,
            )
    elif want_h:
        assert h_ret is not None
        entry(
            a_tma, b_tma, gate_r, up_r, d_gate_view, d_up_view, h_ret, dh_buf,
            rows, width, m_tiles, n_tiles, GROUP_M, 0, k_iters, tiles, store_dh_flag,
            _row_stride(gate_r), _row_stride(up_r), dg_s, du_s, _row_stride(h_ret), dh_s,
            beta32, lb32, k1, k2, pdl_flag, gx, 1, 1,
        )
    else:
        entry(
            a_tma, b_tma, gate_r, up_r, d_gate_view, d_up_view, dh_buf,
            rows, width, m_tiles, n_tiles, GROUP_M, 0, k_iters, tiles, store_dh_flag,
            _row_stride(gate_r), _row_stride(up_r), dg_s, du_s, dh_s,
            beta32, lb32, k1, k2, pdl_flag, gx, 1, 1,
        )
    return h_ret, d_ret_0, d_ret_1
