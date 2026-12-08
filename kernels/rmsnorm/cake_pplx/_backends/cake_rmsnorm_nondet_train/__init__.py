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

Backend of :mod:`cake_pplx.cake_rmsnorm_nondet_train`: Cake fused BF16 RMSNorm training
forward / backward (SM100 / SM103 / SM107) with the non-deterministic weight
gradient, as one self-contained package (host API bodies, the ``cake_jit``
loader and the generated CUDA sources under ``csrc/``).

This package runs its own kernels only: the forward programs of the
deterministic package (rendered here; the forward has no cross-row reduction)
and, per token-count window, the backward form the registry lists for it.
Two forms sum ``dw`` in an order that depends on scheduling, so their ``dw`` is
not guaranteed bitwise reproducible: the single kernel, whose CTAs add their
``dw`` sums into replicated FP32 column sums in the workspace in the order
they finish, and the part-row single kernel, whose CTAs write their ``dw`` sums as
one FP32 row each into workspace scratch that its helper CTAs fold.  Every
other window runs a fixed-order form, whose ``dw`` is bitwise reproducible for
a given token count on devices with the same SM count: the one-cluster kernel
of small token counts, a column-task program (its CTAs sum whole columns of
``dw`` over every row) or the deterministic package's backward pair (main
kernel and fixed-order ``dw`` reduce), rendered here.  Inside CUDA graph
capture, a backward call given no workspace (and no ``g_residual``) runs, in
the graph windows of its route (``cake_jit.GRAPH_ROUTES``), this package's
copy of the fixed-order program the deterministic package runs there, except
in the upper sm_103a H = 1280 graph windows, which run a single kernel with four
replicas of the FP32 ``dw`` sums; eager calls and calls given a workspace run
the forms above.  The mode is part of the
name only: every public name carries ``nondet`` (the constants excepted) and no
entry point takes a ``deterministic`` keyword (passing one raises Python's
``TypeError`` for an unexpected keyword argument); the deterministic package is
:mod:`cake_pplx.cake_rmsnorm_det_train`.  Under
``torch.use_deterministic_algorithms(True)`` the backward raises
``RuntimeError`` naming the deterministic package's backward (the autograd
function's backward, when it runs, names ``cake_rmsnorm_det``), or, with
``warn_only=True``, warns once and runs this package's backward; the forward,
the workspace helpers, the route helper and the support query never alert.
Where a call allocates an output or a host copy, it reads the setting (and,
while it is on, ``torch.utils.deterministic.fill_uninitialized_memory``) for
one purpose: to skip PyTorch's NaN fill of that new memory while it asks for
one.  The kernels write every element, so no launch and no bit changes.  The
stable, ``@cake_api``-decorated entry points and the
full user-facing documentation live in
:mod:`cake_pplx.cake_rmsnorm_nondet_train`; import that module.

Vendoring: this package imports and runs on its own; it never imports the
deterministic package.
"""

from __future__ import annotations

import functools
import itertools
import math
import textwrap
import threading
import warnings
from typing import Any, Optional

import torch

from . import cake_jit as _loader
from . import cake_windows as _windows
from .cake_jit import (
    ARCH_BY_CAPABILITY,
    ARCHES,
    BACKWARD_ALIGNMENT_BYTES,
    FORWARD_ALIGNMENT_BYTES,
    FP32_WEIGHT_ALIGNMENT_BYTES,
    arch_for_capability,
    route_applies,
    route_key as cake_rmsnorm_nondet_train_route_key,
    selected_modules,
    supported_hidden_sizes,
)

SUPPORTED_COMPUTE_CAPABILITIES: tuple[tuple[int, int], ...] = tuple(
    sorted(ARCH_BY_CAPABILITY)
)


def _check_deterministic_algorithms(api: str, det_api: str) -> None:
    """``torch.use_deterministic_algorithms(True)`` before the backward of ``api``
    (PyTorch's rule: an alert before work whose result can vary from run to run;
    this package does not guarantee a bitwise-reproducible weight gradient, as
    some token-count windows sum it in a scheduling-dependent order, so every
    backward call alerts, whatever window form it runs):
    ``RuntimeError`` naming ``det_api``, the deterministic package's entry point
    of the same role, or, with ``warn_only=True``, one ``UserWarning`` naming
    it, after which this package's backward runs (never the deterministic
    package's).  The forward (no cross-row reduction), the workspace helpers,
    the route helper and the support query never call it."""

    if not torch.are_deterministic_algorithms_enabled():
        return
    message = (
        f"cake_pplx.cake_rmsnorm_nondet_train.{api} does not guarantee a "
        "bitwise-reproducible weight gradient (some token-count windows sum it "
        "in a scheduling-dependent order), but "
        "torch.use_deterministic_algorithms(True) is in effect; call "
        f"cake_pplx.cake_rmsnorm_det_train.{det_api}"
    )
    if not torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError(message)
    warnings.warn(
        f"{message}; running this package's kernels", UserWarning, stacklevel=3
    )


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.cache
def _capability(device_index: int) -> tuple[int, int]:
    """The compute capability of a CUDA device (fixed for the process)."""

    major, minor = torch.cuda.get_device_capability(device_index)
    return int(major), int(minor)


def _device_capability(device: torch.device) -> tuple[int, int]:
    return _capability(_device_index(device))


def _device_arch(device: torch.device) -> str:
    if device.type != "cuda":
        raise ValueError(f"Cake RMSNorm training requires CUDA tensors, got {device}")
    capability = _device_capability(device)
    arch = arch_for_capability(capability)
    if arch is None:
        raise ValueError(
            "Cake RMSNorm training supports compute capability "
            f"{sorted(ARCH_BY_CAPABILITY)} only, got {capability}"
        )
    return arch


def is_cake_rmsnorm_nondet_train_supported(
    device: torch.device, hidden: Optional[int] = None
) -> bool:
    """Whether ``device`` (and optionally ``hidden``) has an exported route of
    this package.

    The answer is for this package's non-deterministic routes only (the
    deterministic package's query is
    :func:`cake_pplx.cake_rmsnorm_det_train.is_cake_rmsnorm_det_train_supported`).
    The answer does not depend on ``torch.use_deterministic_algorithms``.
    """

    device = torch.device(device)
    if device.type != "cuda":
        return False
    arch = arch_for_capability(_device_capability(device))
    if arch is None:
        return False
    if hidden is None:
        return bool(supported_hidden_sizes(arch))
    return int(hidden) in supported_hidden_sizes(arch)


def _validate_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device:
        raise ValueError(f"{name} must live on {device}, got {tensor.device}")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}, got {tensor.dtype}")
    if tensor.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")


# PyTorch's deterministic-mode query, bound once at import: the binding
# ``torch.are_deterministic_algorithms_enabled`` returns (that function where
# PyTorch has no such binding).  Where a call allocates an output or a host
# copy, it calls this first, then, only while the mode is on,
# :func:`_fills_new_memory`.
_deterministic_mode = getattr(
    torch._C,
    "_get_deterministic_algorithms",
    torch.are_deterministic_algorithms_enabled,
)

# The same binding under its own name: the public backward's alert (one
# check per call, before :func:`_check_deterministic_algorithms`).  Only the
# calls that allocate an output or a host copy read the setting through
# ``_deterministic_mode`` (once per call).
_ALERT_MODE = _deterministic_mode


def _fills_new_memory() -> bool:
    """While deterministic mode is on (:data:`_deterministic_mode`), whether
    ``torch.empty`` fills the memory of a new tensor:
    ``torch.utils.deterministic.fill_uninitialized_memory`` (on by default;
    PyTorch then writes NaN into every new tensor before returning it).  Where
    a call allocates an output or a host copy, it asks
    ``_deterministic_mode() and _fills_new_memory()``, only to choose how:
    when true, the tensor is an :func:`_unfilled` tensor; otherwise the
    allocation is the one of 0.3.19.  A zeroed buffer is always 0.3.19's
    ``torch.zeros``.  The launches, the bits and the messages of a call do not
    depend on it.
    The backward's alert (:data:`_ALERT_MODE` in the public backward, then
    :func:`_check_deterministic_algorithms`) and the buffer of a backward
    given no workspace (:func:`_uninitialized`) read the deterministic
    setting on their own, as in 0.3.19."""

    return bool(torch.utils.deterministic.fill_uninitialized_memory)


# ``torch._C._dynamo.guards._empty_strided_cuda(size, stride, dtype)``: the
# binding PyTorch's compiled code allocates its CUDA buffers with.  Its tensor
# comes from ATen's ``at::detail::empty_strided_cuda`` on the current device:
# the caching allocator's memory on the current stream (inside a CUDA Graph
# capture from the graph's pool), as ``torch.empty`` takes it, without the
# dispatcher and without the fill.  None where PyTorch has no such binding.
_EMPTY_STRIDED_CUDA = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None),
    "_empty_strided_cuda",
    None,
)
# The index of the current CUDA device (the binding ``torch.cuda.current_device``
# returns, or that function where PyTorch has no such binding).
_CURRENT_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)


def _unfilled(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """A new contiguous ``shape`` tensor whose memory no kernel fills.
    On the current CUDA device it is a tensor of :data:`_EMPTY_STRIDED_CUDA`
    with contiguous strides: the memory ``torch.empty`` takes (the caching
    allocator's, on the current stream; inside a CUDA Graph capture from the
    graph's pool) without the fill.  On another device, or where PyTorch has
    no such binding, it is an empty tensor set (``Tensor.set_``) to itself
    with ``shape``, which grows its own 0-byte storage to exactly its bytes
    from the same allocator.  Neither path fills memory, whatever the
    deterministic settings; the empty tensor's fill has no element to write.
    Every tensor made here is written in full before it is read: an output by
    the launch (the kernels store every element), a copy by the copy that
    makes it."""

    if device.type == "cuda" and _EMPTY_STRIDED_CUDA is not None:
        index = device.index
        if index is None or index == _CURRENT_DEVICE():
            if len(shape) == 2:
                strides = (max(shape[1], 1), 1)
            else:
                strides, step = [], 1
                for size in reversed(shape):
                    strides.append(step)
                    step *= max(size, 1)
                strides = tuple(reversed(strides))
            return _EMPTY_STRIDED_CUDA(tuple(shape), strides, dtype)
    tensor = torch.empty(0, dtype=dtype, device=device)
    return tensor.set_(tensor, 0, shape)


def _unfilled_copy(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A contiguous copy of ``tensor`` as ``dtype`` in an :func:`_unfilled`
    tensor: the copy kernel of ``Tensor.contiguous`` / ``Tensor.clone`` /
    ``Tensor.to`` without the fill before it."""

    return _unfilled(tuple(tensor.shape), dtype, tensor.device).copy_(tensor)


def _row_view(
    tensor: torch.Tensor, name: str, *, copy: bool = False
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``(the [rows, H] view of an input, its leading shape)``.

    A ``[T, H]`` tensor is its own view.  A tensor of more dimensions,
    ``[..., H]``, collapses its leading dimensions into rows when its feature
    dimension is contiguous (``stride(-1) == 1``) and the leading dimensions
    are contiguous with one another in row-major order --
    ``stride(i) == stride(i + 1) * size(i + 1)`` for every pair of leading
    dimensions of size other than one -- so that consecutive rows sit one
    stride apart (a ``[T, heads, H]`` slice of a wider ``[T, heads, W]``
    buffer, strides ``(heads * W, W, 1)``, qualifies).  The view keeps that
    row stride, so the alignment rules of the kernel inputs apply to it
    unchanged.  Any other layout raises ``ValueError`` naming the rule (the
    kernels index rows by one stride and write contiguous outputs), or, with
    ``copy`` (the backward's gradients, which autograd hands over in whatever
    layout the consumer produced), is copied once into a contiguous tensor.
    """

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim < 2:
        raise ValueError(
            f"{name} must be a [T, H] tensor (or [..., H] with more leading "
            f"dimensions), got shape {tuple(tensor.shape)}"
        )
    if tensor.ndim == 2:
        return tensor, (int(tensor.shape[0]),)
    lead = tuple(int(size) for size in tensor.shape[:-1])
    hidden = int(tensor.shape[-1])
    rows = math.prod(lead)
    if rows == 0 or hidden == 0:
        return tensor.reshape(rows, hidden), lead
    dims = [i for i in range(tensor.ndim - 1) if tensor.shape[i] != 1]
    collapsible = (tensor.stride(-1) == 1 or hidden == 1) and all(
        tensor.stride(outer) == tensor.stride(inner) * tensor.shape[inner]
        for outer, inner in zip(dims, dims[1:], strict=False)
    )
    if not collapsible and copy:
        if _deterministic_mode() and _fills_new_memory():
            return _unfilled_copy(tensor, tensor.dtype).view(rows, hidden), lead
        return tensor.contiguous().view(rows, hidden), lead
    if not collapsible:
        raise ValueError(
            f"{name} of shape {tuple(tensor.shape)} with strides "
            f"{tuple(tensor.stride())} cannot be viewed as [{rows}, {hidden}] "
            "rows: the feature dimension must be contiguous (stride(-1) == 1) "
            "and the leading dimensions contiguous with one another in "
            "row-major order (stride(i) == stride(i + 1) * size(i + 1)); "
            "reshape or copy the tensor into such a layout"
        )
    pitch = tensor.stride(dims[-1]) if dims else hidden
    view = tensor.as_strided((rows, hidden), (pitch, 1), tensor.storage_offset())
    return view, lead


def _companion_view(
    tensor: torch.Tensor,
    name: str,
    *,
    lead: tuple[int, ...],
    hidden: int,
    copy: bool = False,
) -> torch.Tensor:
    """The ``[rows, H]`` view of an input that takes the first input's shape
    (``residual``; the backward's ``g``, ``x`` companions and ``g_residual``)."""

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    expected = (*lead, hidden)
    if tensor.shape != expected:
        raise ValueError(
            f"{name} must have shape {expected}, got {tuple(tensor.shape)}"
        )
    if tensor.ndim == 2:
        return tensor  # a [T, H] tensor is its own row view
    return _row_view(tensor, name, copy=copy)[0]


def _rows_view(
    tensor: torch.Tensor, *, lead: tuple[int, ...], rows: int
) -> torch.Tensor:
    """``rstd`` as ``[rows]``: the leading shape of an N-D call reshaped, anything else as is."""

    if (
        isinstance(tensor, torch.Tensor)
        and len(lead) > 1
        and tuple(tensor.shape) == tuple(lead)
    ):
        return tensor.reshape(rows)
    return tensor


def _materialize(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    """A contiguous copy whose storage satisfies ``alignment`` (fresh allocations are 256-byte aligned)."""

    if _deterministic_mode() and _fills_new_memory():
        out = tensor if tensor.is_contiguous() else _unfilled_copy(tensor, tensor.dtype)
        if out.data_ptr() % alignment:
            out = _unfilled_copy(out, out.dtype)
        return out
    out = tensor.contiguous()
    if out.data_ptr() % alignment:
        out = out.clone(memory_format=torch.contiguous_format)
    return out


def _kernel_input(
    tensor: torch.Tensor,
    name: str,
    *,
    rows: int,
    hidden: int,
    device: torch.device,
    dtype: torch.dtype,
    alignment: int,
) -> torch.Tensor:
    """Validate a ``[rows, hidden]`` input of any layout and return what the kernel can read.

    The kernels read a row-strided tensor in place when the feature dimension is
    contiguous, the storage base is ``alignment``-byte aligned and the row stride
    in bytes is a multiple of ``alignment`` (``stride(0) == 0`` of an expanded
    gradient included).  Any other layout -- odd column offset, odd row stride,
    transposed storage -- is materialized once as a contiguous copy.  A single row
    never dereferences its row stride and is re-viewed with the canonical stride.
    """

    _validate_tensor(tensor, name, shape=(rows, hidden), device=device, dtype=dtype)
    return _readable(tensor, rows, hidden, alignment)


def _own_rows(
    tensor: torch.Tensor,
    name: str,
    *,
    rows: int,
    hidden: int,
    dtype: torch.dtype,
    alignment: int,
) -> torch.Tensor:
    """:func:`_kernel_input` of the call's own ``[rows, hidden]`` row view of
    ``x``, whose type, device and shape are the call's by construction (the
    call takes ``rows``, ``hidden`` and the device from it): only its dtype is
    checked, with the same error."""

    if tensor.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}, got {tensor.dtype}")
    return _readable(tensor, rows, hidden, alignment)


def _readable(
    tensor: torch.Tensor, rows: int, hidden: int, alignment: int
) -> torch.Tensor:
    """A checked ``[rows, hidden]`` input as the kernel can read it (the rules
    of :func:`_kernel_input`)."""

    if rows == 0 or hidden == 0:
        return tensor
    feature_contiguous = tensor.stride(1) == 1 or hidden == 1
    if feature_contiguous and tensor.data_ptr() % alignment == 0:
        if rows == 1:
            return (
                tensor
                if tensor.stride(0) == hidden
                else tensor.as_strided((1, hidden), (hidden, 1))
            )
        row_stride = tensor.stride(0)
        if (row_stride * tensor.element_size()) % alignment == 0 and (
            row_stride >= hidden or row_stride == 0
        ):
            return tensor
    return _materialize(tensor, alignment)


def _contiguous_input(
    tensor: torch.Tensor,
    name: str,
    *,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    alignment: int,
) -> torch.Tensor:
    """Validate a small input (``w``, ``rstd``); contiguous and aligned in place, else a copy."""

    _validate_tensor(tensor, name, shape=shape, device=device, dtype=dtype)
    if tensor.numel() == 0 or (
        tensor.is_contiguous() and tensor.data_ptr() % alignment == 0
    ):
        return tensor
    return _materialize(tensor, alignment)


# The weight dtypes the host accepts and their route tokens (``cake_jit.WEIGHT_DTYPES``).
_WEIGHT_DTYPES = {torch.bfloat16: "bf16", torch.float32: "f32"}


def _weight(
    w: torch.Tensor, *, hidden: int, device: torch.device, alignment: int
) -> tuple[torch.Tensor, str]:
    """``(the weight the kernel reads, its route token)``: a BF16 weight in place
    when contiguous and ``alignment``-byte aligned, an FP32 weight in place when
    contiguous and ``FP32_WEIGHT_ALIGNMENT_BYTES`` aligned (the FP32-weight
    programs load it with 32-byte vectors), else a copy; another dtype is refused."""

    if not isinstance(w, torch.Tensor):
        raise TypeError("w must be a torch.Tensor")
    token = _WEIGHT_DTYPES.get(w.dtype)
    if token is None:
        raise ValueError(f"w must be one of {tuple(_WEIGHT_DTYPES)}, got {w.dtype}")
    if token == "f32":
        alignment = FP32_WEIGHT_ALIGNMENT_BYTES
    kernel_w = _contiguous_input(
        w, "w", shape=(hidden,), device=device, dtype=w.dtype, alignment=alignment
    )
    return kernel_w, token


def _route_error(
    kind: str, hidden: int, residual: bool, w: torch.Tensor, arch: str
) -> ValueError:
    """The error of a call no exported route serves: the hidden sizes with routes
    on ``arch`` and the weight dtypes this route ships for."""

    word = "forward" if kind == "fwd" else "backward"
    shipped = _loader.weight_dtypes(arch, hidden, kind, residual)
    dtypes = tuple(dtype for dtype, token in _WEIGHT_DTYPES.items() if token in shipped)
    return ValueError(
        f"no exported non-deterministic Cake RMSNorm training {word} for "
        f"hidden={hidden} (residual={residual}, w={w.dtype}) on {arch}; supported "
        f"hidden sizes: {supported_hidden_sizes(arch)}; weight dtypes exported for "
        f"this route: {dtypes if dtypes else 'none'}"
    )


def _read_ranges(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    w: torch.Tensor,
    *,
    rows: int,
    hidden: int,
) -> tuple[tuple[int, int], ...]:
    """The byte ranges ``(first, end)`` a forward launch reads, ``end`` one past
    the last byte: ``x`` and ``residual`` as :func:`_kernel_input` returns them
    (``[rows, hidden]``, feature dimension contiguous, rows one ``stride(0)``
    apart) and the contiguous ``w``.  Plain integer arithmetic on the pointers
    and strides, so the check adds little host time to a call."""

    if not hidden:
        return ()
    w_first = w.data_ptr()
    ranges = [(w_first, w_first + hidden * w.element_size())]
    if rows:
        for tensor in (x, residual):
            if tensor is not None:
                first = tensor.data_ptr()
                span = (rows - 1) * tensor.stride(0) + hidden
                ranges.append((first, first + span * tensor.element_size()))
    return tuple(ranges)


def _meets(first: int, end: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    """Whether the bytes ``[first, end)`` meet one of ``ranges``."""

    for other_first, other_end in ranges:
        if first < other_end and other_first < end:
            return True
    return False


def _output_buffer(
    tensor: Optional[torch.Tensor],
    name: str,
    *,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    alignment: int,
    lead: Optional[tuple[int, ...]] = None,
    reads: tuple[tuple[int, int], ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``(kernel buffer, the tensor returned to the caller, user buffer to copy back into or None)``.

    A caller-provided output of any layout is honoured: the kernel writes a
    contiguous aligned buffer directly when the caller's tensor is one and its
    bytes meet none of ``reads`` (:func:`_read_ranges` of the inputs the launch
    reads), otherwise into a temporary that is copied back into the caller's
    view after the launch.  ``lead`` (an N-D call) is the leading shape the
    caller's buffer and the returned tensor have in place of the ``shape[0]``
    rows of the kernel buffer.  A buffer the call makes is an :func:`_unfilled`
    tensor while deterministic mode fills new memory, else ``torch.empty``.
    """

    user_shape = shape if lead is None else (*lead, *shape[1:])
    if tensor is None:
        if _deterministic_mode() and _fills_new_memory():
            kernel = _unfilled(shape, dtype, device)
        else:
            kernel = torch.empty(shape, dtype=dtype, device=device)
        return kernel, (kernel if lead is None else kernel.view(user_shape)), None
    _validate_tensor(tensor, name, shape=user_shape, device=device, dtype=dtype)
    numel = tensor.numel()
    if numel == 0:
        return (tensor if lead is None else tensor.reshape(shape)), tensor, None
    if tensor.is_contiguous():
        first = tensor.data_ptr()
        if first % alignment == 0 and not _meets(
            first, first + numel * tensor.element_size(), reads
        ):
            return (tensor if lead is None else tensor.reshape(shape)), tensor, None
    if _deterministic_mode() and _fills_new_memory():
        return _unfilled(shape, dtype, device), tensor, tensor
    return torch.empty(shape, dtype=dtype, device=device), tensor, tensor


def _copy_back(pairs: list[tuple[torch.Tensor, Optional[torch.Tensor]]]) -> None:
    for kernel_buffer, user_buffer in pairs:
        if user_buffer is not None:
            user_buffer.copy_(kernel_buffer.reshape(user_buffer.shape))


# Entries of each host-path memo (``_backward_plan``, ``_workspace_bytes_of``,
# ``_launch_plan``, ``_route_ok``, ``_forward_names``): one per (device, width,
# residual flag, weight dtype, token count) a process calls with, and one more
# backward plan for a call captured in a graph window; a training run repeats
# a handful.
_PLAN_CACHE_SIZE = 256


def _registry_objects() -> tuple:
    """The registry objects a memoised host plan reads: the module, route,
    graph-route and capability tables, the SM-count function and the workspace
    offsets that follow the module table."""

    return (
        _loader.MODULES,
        _loader.ROUTES,
        _loader.GRAPH_ROUTES,
        _loader.ARCH_BY_CAPABILITY,
        _loader.sm_count,
        _loader.SUMS_BYTES,
        _loader.PAIR_ROWS_OFFSET,
    )


# ``(the registry objects, their token)`` of the last token issued; tokens come
# from one counter, under one lock.
_REGISTRY_TOKENS = itertools.count()
_REGISTRY_LOCK = threading.Lock()
_REGISTRY: tuple[tuple, int] = (_registry_objects(), next(_REGISTRY_TOKENS))


def _registry_token() -> int:
    """The token of the registry objects in place, part of every memoised host
    plan's key: the same number while each object is the one it was issued
    for, a number never issued before once one is replaced.  A plan computed
    against a replaced table or SM-count function is therefore never served
    for another, also not for a table that takes the ``id`` of a replaced one
    after it is freed (the token holds no ``id``).  The check below compares
    each object of :func:`_registry_objects`, in its order."""

    objects, token = _REGISTRY
    if (
        objects[0] is _loader.MODULES
        and objects[1] is _loader.ROUTES
        and objects[2] is _loader.GRAPH_ROUTES
        and objects[3] is _loader.ARCH_BY_CAPABILITY
        and objects[4] is _loader.sm_count
        and objects[5] is _loader.SUMS_BYTES
        and objects[6] is _loader.PAIR_ROWS_OFFSET
    ):
        return token
    return _next_registry_token()


def _next_registry_token() -> int:
    """Issue the token of the registry objects in place (one per change)."""

    global _REGISTRY
    with _REGISTRY_LOCK:
        objects = _registry_objects()
        held, token = _REGISTRY
        if any(mine is not its for mine, its in zip(held, objects, strict=True)):
            token = next(_REGISTRY_TOKENS)
            _REGISTRY = (objects, token)
        return token


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _route_ok(
    capability: tuple[int, int],
    hidden: int,
    kind: str,
    residual: bool,
    w_dtype: str,
    registry: int,
    applies: Any,
) -> bool:
    """``applies`` (the package's ``route_applies``) of one call shape,
    memoised per compute capability, width, kind, residual flag, weight dtype,
    registry token (the route and capability tables it reads) and the function
    itself; an error is raised again on every call."""

    return applies(
        device_capability=capability,
        hidden=hidden,
        kind=kind,
        residual=residual,
        w_dtype=w_dtype,
    )


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _forward_names(
    arch: str,
    hidden: int,
    residual: bool,
    w_dtype: str,
    rows: int,
    registry: int,
    select: Any,
) -> tuple[str, ...]:
    """The forward modules ``select`` (the package's ``selected_modules``)
    names for one call shape, memoised per architecture, width, residual flag,
    weight dtype, token count, registry token (the module and route tables it
    reads) and the function itself; an error is raised again on every call."""

    return tuple(select(arch, hidden, "fwd", residual, rows=rows, w_dtype=w_dtype))


def _backward_owners(
    arch: str, hidden: int, residual: bool, rows: int, captured: bool = False
) -> list[dict]:
    """The workspace-owning backward records (single kernels and pair main
    kernels) of the width's backward routes on ``arch`` -- both weight dtypes --
    whose window admits a token count of at most ``rows``; with ``captured``
    (a call inside CUDA graph capture given no workspace) also those of the
    routes' graph windows (``cake_jit.GRAPH_ROUTES``)."""

    owners = []
    for w_dtype in _loader.weight_dtypes(arch, hidden, "bwd", residual):
        names = _loader.route_modules(arch, hidden, "bwd", residual, w_dtype)
        if captured:
            names += _loader.graph_route_modules(arch, hidden, "bwd", residual, w_dtype)
        for name in names:
            record = _loader.MODULES[name]
            rule = record["select_rule"]
            if record["workspace_rule"] is None:
                continue
            if rule is None or int(rule["above"]) < rows:
                owners.append(record)
    return owners


def _capacity_record(
    owners: list[dict], rows: int, device_index: int
) -> Optional[dict]:
    """The pair main record of ``owners`` with the largest partial capacity for
    ``rows`` tokens (its capacity sizes the partial rows of every pair record of
    the routes), or ``None`` when no window runs a deterministic pair."""

    pairs = [
        record
        for record in owners
        if record["workspace_rule"]["kind"] == "chunk_partials"
    ]
    if not pairs:
        return None
    return max(
        pairs,
        key=lambda record: (
            _loader.partial_capacity(record, rows, device_index=device_index),
            int(record["grid_rule"]["ctas_per_sm"]),
        ),
    )


def _workspace_bytes(
    rows: int, hidden: int, device: torch.device, residual: bool
) -> int:
    """Bytes of this package's backward workspace of width ``hidden`` for up to
    ``rows`` tokens on ``device``: the largest layout of the records the
    family's backward routes (``hidden``, ``residual``, both weight dtypes) run
    for those token counts."""

    arch = _device_arch(device)
    hidden, rows = int(hidden), max(int(rows), 1)
    if hidden <= 0:
        raise ValueError("hidden must be positive")
    return _workspace_bytes_of(
        _device_index(device), arch, hidden, bool(residual), rows, _registry_token()
    )


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _workspace_bytes_of(
    device_index: int,
    arch: str,
    hidden: int,
    residual: bool,
    rows: int,
    registry: int,
) -> int:
    """:func:`_workspace_bytes` for one device, memoised (registry constants and
    the device's SM count only; an error is raised again on every call)."""

    if not route_applies(
        device_capability=_capability(device_index),
        hidden=hidden,
        kind="bwd",
        residual=residual,
    ):
        raise ValueError(
            "no exported non-deterministic Cake RMSNorm training backward for "
            f"hidden={hidden} (residual={residual}) on {arch}; supported hidden "
            f"sizes: {supported_hidden_sizes(arch)}"
        )
    owners = _backward_owners(arch, hidden, residual, rows)
    capacity = _capacity_record(owners, rows, device_index)
    return max(
        int(
            _loader.workspace_layout(
                record,
                rows,
                device_index=device_index,
                capacity_record=capacity,
            )["total_bytes"]
        )
        for record in owners
    )


def cake_rmsnorm_nondet_train_backward_workspace_bytes(
    rows: int,
    hidden: int,
    device: torch.device,
    *,
    residual: bool = False,
) -> int:
    """Bytes of the caller-owned backward workspace of width ``hidden`` on ``device`` for up to ``rows`` tokens.

    The workspace has one layout for every call
    (``cake_jit.workspace_layout``, offsets fixed by the package): the
    deterministic pairs' ``uint32`` counters (``cake_jit.COUNTERS_BYTES``), the
    single kernel's counters (``cake_jit.SINGLE_COUNTERS_BYTES`` at
    ``cake_jit.SINGLE_COUNTERS_OFFSET``), its FP32 column sums
    (``cake_jit.SUMS_BYTES`` at ``cake_jit.SUMS_OFFSET``, the largest
    ``workspace_bytes`` of the package's single kernels) and, when a window up
    to ``rows`` of the width runs the deterministic pair, that pair's FP32
    partial rows at ``cake_jit.PAIR_ROWS_OFFSET``, which grow with ``rows`` (a
    part-row single kernel's FP32 scratch, one FP32 row per CTA, takes
    the same place).
    The size returned is the largest layout of the records the width's
    backward routes (``hidden``, ``residual``, both weight dtypes) run for up
    to ``rows`` tokens.  The buffer must be zero on first use (allocate with
    ``torch.zeros`` or use :func:`cake_rmsnorm_nondet_train_backward_workspace`,
    which for H = 128 also places it at an address where the backward runs
    faster; a zeroed buffer of this size that the caller allocates keeps
    working);
    after every launch the kernels leave the counters at rest and the sums at
    zero, so with no host write one buffer serves any sequence of this
    package's backward calls -- hidden sizes, residual flags, weight dtypes,
    token counts, windows and CUDA Graph replays -- whose sizes it covers.
    Zeroing it again between calls is harmless.  Backward calls that may run
    at the same time (on different streams) need one buffer each.

    The deterministic package's workspace has another layout (size it with
    :func:`cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det_train_backward_workspace_bytes`).
    The size does not depend on ``torch.use_deterministic_algorithms``.
    """

    device = torch.device(device)
    if int(rows) < 0:
        raise ValueError("rows must be non-negative")
    return _workspace_bytes(rows, hidden, device, residual)


# The package's own workspaces of the widths listed here (the allocator's, and
# the backward's when it is given none) start at the listed residue modulo 1024,
# a view into an allocation 768 bytes larger (CUDA allocations are 256-byte
# aligned): the single kernel's counter and FP32-sum rows, which every CTA of
# its launch updates, then sit where that backward measured fastest.  H 128:
# 256, measured on B200, GB200 and GB300.  Other widths measured slower at 256
# or are unmeasured, so their workspaces keep the allocator's address.
_WORKSPACE_MODULUS = 1024
_WORKSPACE_RESIDUES = {128: 256}
_WORKSPACE_SLACK = 768


def _package_workspace(nbytes: int, device: torch.device, hidden: int) -> torch.Tensor:
    """A zeroed ``uint8`` workspace of ``nbytes`` bytes on ``device``: for a width
    of ``_WORKSPACE_RESIDUES``, the view that starts at the first address of its
    residue modulo ``_WORKSPACE_MODULUS`` in an allocation ``_WORKSPACE_SLACK``
    bytes larger; for any other width, the allocation itself."""

    residue = _WORKSPACE_RESIDUES.get(int(hidden))
    if residue is None:
        return torch.zeros(nbytes, dtype=torch.uint8, device=device)
    buffer = torch.zeros(nbytes + _WORKSPACE_SLACK, dtype=torch.uint8, device=device)
    start = (residue - buffer.data_ptr()) % _WORKSPACE_MODULUS
    return buffer[start : start + nbytes]


def cake_rmsnorm_nondet_train_backward_workspace(
    rows: int,
    hidden: int,
    device: torch.device,
    *,
    residual: bool = False,
) -> torch.Tensor:
    """Allocate a zero-initialized backward workspace (see
    :func:`cake_rmsnorm_nondet_train_backward_workspace_bytes`; the deterministic
    package's is
    :func:`cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det_train_backward_workspace`).

    The tensor holds exactly the bytes that function returns.  For H = 128 the
    package places it for speed: it starts at an address of 256 modulo 1024 (a
    view into an allocation 768 bytes larger), where the single kernel's
    counters and FP32 column sums make that backward fastest.  A zeroed buffer
    of the same size that the caller allocates keeps working, without this
    placement."""

    nbytes = cake_rmsnorm_nondet_train_backward_workspace_bytes(
        rows, hidden, device, residual=residual
    )
    return _package_workspace(nbytes, torch.device(device), hidden)


def _workspace_views(
    workspace: torch.Tensor,
    record: dict,
    *,
    layout: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(the region bound to ``partial``, the counters, the layout)`` of the
    launched workspace owner ``record``: the FP32 column sums of a single
    kernel (``[replicas, hidden]``, one word per column; its workspace rule's
    ``sum_bytes``, the kernel's ``workspace_bytes``), the FP32 scratch of a
    part-row single kernel (its workspace rule's ``part_row_bytes``, one FP32
    row, per CTA of the
    launch grid; the kernel's ``workspace_bytes`` is 0), the FP32
    ``[n_chunks, hidden]`` partial rows of a pair
    main kernel (``capacity``: the routes' pair record of the largest
    capacity; ``layout``: its ``cake_jit.workspace_layout``).  The region is
    checked against the kernel's requirement before the launch."""

    if not isinstance(workspace, torch.Tensor):
        raise TypeError("workspace must be a torch.Tensor")
    if (
        workspace.device != device
        or workspace.dtype != torch.uint8
        or workspace.ndim != 1
    ):
        raise ValueError(
            f"workspace must be a 1-D uint8 CUDA tensor on {device}, got "
            f"{workspace.dtype} {tuple(workspace.shape)} on {workspace.device}"
        )
    if not workspace.is_contiguous() or workspace.data_ptr() % 256 != 0:
        raise ValueError("workspace must be contiguous and 256-byte aligned")
    if workspace.numel() < layout["total_bytes"]:
        raise ValueError(
            f"workspace holds {workspace.numel()} bytes; this call needs "
            f"{layout['total_bytes']} "
            "(cake_rmsnorm_nondet_train_backward_workspace_bytes(...))"
        )
    return _region_views(workspace, 0, record, layout)


def _region_views(
    buffer: torch.Tensor, start: int, record: dict, layout: dict[str, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(partial, counters)`` of :func:`_workspace_views` for a workspace that
    begins ``start`` bytes into ``buffer`` (the region checked against the
    kernel's requirement)."""

    partial = _partial_view(buffer, start, record, layout)
    begin = start + layout["counters_offset"]
    counters = buffer[begin : begin + 4 * max(layout["counters"], 1)].view(torch.uint32)
    return partial, counters


def _partial_view(
    buffer: torch.Tensor, start: int, record: dict, layout: dict[str, int]
) -> torch.Tensor:
    """The ``partial`` of :func:`_region_views` alone (a call that binds its
    counters elsewhere makes no view of the buffer's)."""

    begin = start + layout["partial_offset"]
    hidden = int(record["hidden"])
    kind = record["workspace_rule"]["kind"]
    if kind == "claim_sum_f32":
        partial = buffer[begin : begin + layout["partial_bytes"]].view(torch.float32)
        required = int(record["workspace_rule"]["sum_bytes"]) // 4
    elif kind == "claim_part_f32":
        # one FP32 row per CTA of the launch grid (the layout's
        # ``grid``; the chunk table's ``slots`` may differ from it)
        partial = buffer[begin : begin + layout["partial_bytes"]].view(torch.float32)
        required = (
            int(record["workspace_rule"]["part_row_bytes"]) * int(layout["grid"]) // 4
        )
    else:
        partial = buffer[begin : begin + 4 * layout["n_chunks"] * hidden].view(
            torch.float32
        )
        partial = partial.view(layout["n_chunks"], hidden)
        required = int(layout["n_chunks"]) * hidden
    if partial.numel() < required:
        raise RuntimeError(
            f"module kernel_{record['kernel']} needs {required} elements of "
            f"{partial.dtype} partials; the workspace region holds {partial.numel()}"
        )
    return partial


# A backward given no workspace (W1).  A workspace holds two kinds of bytes.
# Its quiescent bytes -- the pairs' counters, the single kernel's counters and
# FP32 sums, all below ``cake_jit.PAIR_ROWS_OFFSET`` -- must be zero when a
# launch starts, and every launch leaves them so (their rest state).  The bytes
# from ``PAIR_ROWS_OFFSET`` on are per call: a pair main kernel writes each
# partial row its dw reduce reads before that reduce starts, and a part-row
# single kernel's CTAs write their scratch rows.  So a call given no workspace
# binds its quiescent bytes to an area kept per (device, stream, placement),
# zero-filled once when made and kept for the process: the calls of one stream
# run in order and leave it at rest, so they share it, with no fill per call.
# Only a pair or a part-row call allocates per call: a buffer of its own
# layout's ``total_bytes``, not filled, its rows at their usual offset and (for
# a width of ``_WORKSPACE_RESIDUES``) placement, so they keep the address a
# package workspace gives them.  A part-row call zero-fills its scratch rows:
# its helper CTAs also read, and discard, the rows of CTAs that took no chunk.
# A pair call at the default placement (a ``(det pair)`` window) binds with the
# deterministic package's host steps for that call (``_pair_views``): its rows
# one tensor set over a new storage of those bytes, its counter view kept.
# The areas of one placement are ``_quiescent_bytes`` long: the whole quiescent
# region (132352 bytes) at the default placement (0 modulo 1024), and the
# largest quiescent bytes of the widths placed at a residue of
# ``_WORKSPACE_RESIDUES`` at that residue (34048 bytes for H 128).  A call
# during CUDA Graph capture takes its area from a reserve instead
# (``_capture_area``), so a graph never shares one with eager calls or other
# graphs.  A layout whose quiescent bytes do not fit the area (a replaced
# registry) gets a zero-filled workspace of its own, as before.
_AREA_MODULUS = 1024

# The areas of captured calls.  A replay must find its area at rest when its
# first kernel starts and no other launch may use it, yet a fill inside the graph
# adds a kernel to every replay.  So eager calls given no workspace keep a reserve
# of zero-filled areas per device and placement, filled outside any capture:
# ``_RESERVE_SIZE`` at a time from one allocation, each ready once a later eager
# call has seen its fill complete (``Event.query``).  The first such call of a
# capture on a capture stream takes a ready one for good and adds no node to the
# graph: the first replay finds it at rest, every launch leaves it so, launches
# of one graph never overlap and no other launch gets it.  Later calls of the
# same capture on the same capture stream run after it in the graph and reuse it
# (capture ids from cuda-python; without it, each captured call takes its own).
# No graph can tell this package when it is destroyed, so the reserve's memory
# is kept for the process: at most ``_RESERVE_LIMITS`` areas per device and
# placement (1024 x 132352 bytes at the default placement, 1024 x 34048 at H 128's:
# the deterministic package's count, so a process may capture as many graphs as
# with it before a replay pays a fill).
# With none ready (the reserve still filling or used up), a captured call
# zero-fills an area from the graph's pool inside the graph: one fill kernel of
# its quiescent bytes per replay, never of its rows.  ``_AREA_LOCK`` serializes
# the areas' bookkeeping between threads.
_RESERVE_SIZE = 64
_RESERVE_LIMITS = {0: 1024}
_RESERVE_LIMIT_PLACED = 1024
# (device index, raw stream, placement, bytes) -> the stream's area
_STREAM_AREAS: dict[tuple[int, int, int, int], torch.Tensor] = {}
# ids of the stream areas made (kept for the process), and the views calls bind
# in them: (area id, record id, the layout's offsets) -> (area, record, sums,
# counters).  Two views cost a call more host time than the fill a call without
# a workspace used to launch, so a stream's calls reuse them; an entry holds its
# area and record, so the ids of its key name no other object while it lives.
# Only stream areas get entries (an area taken during capture may come from
# the graph's pool, which an entry would keep).
_STREAM_AREA_IDS: set[int] = set()
_AREA_VIEWS: dict[tuple, tuple] = {}
_AREA_VIEWS_LIMIT = 1024
# (device index, placement, bytes) -> {"ready": [area, ...], "pending": [(event
# recorded after the fill, [area, ...]), ...], "blocks": [allocation, ...],
# "carved": int}
_RESERVES: dict[tuple[int, int, int], dict[str, Any]] = {}
# (device index, capture stream, placement, bytes) -> (capture id, its area)
_CAPTURE_AREAS: dict[tuple[int, int, int, int], tuple[int, torch.Tensor]] = {}
_AREA_LOCK = threading.Lock()


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _quiescent_bytes(residue: int, registry: int) -> int:
    """Bytes of the areas of placement ``residue`` (see the notes above), for
    the registry of token ``registry``."""

    if residue == 0:
        return int(_loader.PAIR_ROWS_OFFSET)
    widths = {width for width, its in _WORKSPACE_RESIDUES.items() if its == residue}
    need = 0
    for record in _loader.MODULES.values():
        rule = record.get("workspace_rule")
        if rule is None or int(record["hidden"]) not in widths:
            continue
        if rule["kind"] == "claim_sum_f32":
            sums = -(-int(rule["sum_bytes"]) // 256) * 256
            need = max(need, int(_loader.SUMS_OFFSET) + sums)
        elif rule["kind"] == "claim_part_f32":
            need = max(need, int(_loader.SUMS_OFFSET))
        else:
            need = max(need, int(_loader.COUNTERS_BYTES))
    return need


def _zeroed_areas(
    count: int, nbytes: int, residue: int, device: torch.device
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """``(allocation, areas)``: ``count`` zero-filled areas of ``nbytes`` bytes,
    each starting at ``residue`` modulo ``_AREA_MODULUS``, carved from one
    ``torch.zeros`` allocation on the current stream of ``device``."""

    stride = -(-nbytes // _AREA_MODULUS) * _AREA_MODULUS
    block = torch.zeros(
        count * stride + _AREA_MODULUS, dtype=torch.uint8, device=device
    )
    start = (residue - block.data_ptr()) % _AREA_MODULUS
    return block, [
        block[start + i * stride : start + i * stride + nbytes] for i in range(count)
    ]


def _refill_reserve(
    index: int, device: torch.device, residue: int, nbytes: int
) -> None:
    """Eager calls: move filled reserve areas to ready and, below half the
    reserve and under the limit, zero-fill ``_RESERVE_SIZE`` more on the current
    stream (no host synchronization)."""

    key = (index, residue, nbytes)
    reserve = _RESERVES.get(key)
    limit = _RESERVE_LIMITS.get(residue, _RESERVE_LIMIT_PLACED)
    if (
        reserve is not None
        and not reserve["pending"]
        and (2 * len(reserve["ready"]) >= _RESERVE_SIZE or reserve["carved"] >= limit)
    ):
        # The common case, read without the lock: no fill pending and at least
        # half the reserve ready (or none left to carve), where the locked path
        # returns as well.
        return
    with _AREA_LOCK:
        reserve = _RESERVES.get(key)
        if reserve is None:
            reserve = _RESERVES[key] = {
                "ready": [],
                "pending": [],
                "blocks": [],
                "carved": 0,
            }
        pending = reserve["pending"]
        while pending and pending[0][0].query():
            reserve["ready"].extend(pending.pop(0)[1])
        waiting = sum(len(areas) for _, areas in pending)
        count = min(_RESERVE_SIZE, limit - reserve["carved"])
        if 2 * (len(reserve["ready"]) + waiting) >= _RESERVE_SIZE or count <= 0:
            return
        block, areas = _zeroed_areas(count, nbytes, residue, device)
        filled = torch.cuda.Event()
        filled.record(torch.cuda.current_stream(device))
        reserve["blocks"].append(block)
        reserve["carved"] += count
        pending.append((filled, areas))


@functools.cache
def _cudart() -> Any:
    """cuda-python's runtime module, or None when it is not installed."""

    try:
        from cuda.bindings import runtime
    except ImportError:
        return None
    return runtime


def _capture_id(cudart: Any, stream: Any) -> int | None:
    """The id of the capture in progress on ``stream``, or None."""

    result = cudart.cudaStreamGetCaptureInfo(cudart.cudaStream_t(stream.cuda_stream))
    if (
        result[0] != cudart.cudaError_t.cudaSuccess
        or result[1] != cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
    ):
        return None
    return int(result[2])


def _capture_area(
    index: int, device: torch.device, residue: int, nbytes: int
) -> torch.Tensor:
    """The area of a call given no workspace during CUDA Graph capture on the
    current stream of ``device``."""

    stream = torch.cuda.current_stream(device)
    cudart = _cudart()
    capture = None if cudart is None else _capture_id(cudart, stream)
    key = (index, stream.cuda_stream, residue, nbytes)
    if capture is not None:
        held = _CAPTURE_AREAS.get(key)
        if held is not None and held[0] == capture:
            return held[1]
    with _AREA_LOCK:
        reserve = _RESERVES.get((index, residue, nbytes))
        area = reserve["ready"].pop() if reserve and reserve["ready"] else None
    if area is None:
        # inside the graph, from its pool: zero-filled at every replay
        area = _zeroed_areas(1, nbytes, residue, device)[1][0]
    if capture is not None:
        _CAPTURE_AREAS[key] = (capture, area)
    return area


def _quiescent_area(
    device: torch.device,
    residue: int,
    nbytes: int,
    capturing: bool | None = None,
) -> torch.Tensor:
    """The area at rest that a call given no workspace binds its quiescent
    bytes to: the current stream's (eager), or the capture's.  ``capturing``:
    whether the current stream is capturing, when the call has already asked
    (queried here when None), so that a call asks once."""

    index = _device_index(device)
    if capturing is None:
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        return _capture_area(index, device, residue, nbytes)
    _refill_reserve(index, device, residue, nbytes)
    if _RAW_STREAM is not None:
        stream = _RAW_STREAM(index)
    else:
        stream = torch.cuda.current_stream(device).cuda_stream
    key = (index, stream, residue, nbytes)
    area = _STREAM_AREAS.get(key)
    if area is None:
        with _AREA_LOCK:
            area = _STREAM_AREAS.get(key)
            if area is None:
                area = _zeroed_areas(1, nbytes, residue, device)[1][0]
                _STREAM_AREAS[key] = area
                _STREAM_AREA_IDS.add(id(area))
    return area


def _area_views(
    area: torch.Tensor, record: dict, layout: dict[str, int]
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """``(sums, counters)`` a call binds in ``area``: its counter words and,
    for a single kernel that keeps FP32 sums there (``claim_sum_f32``), its
    sums (else None); kept per stream area (``_AREA_VIEWS``)."""

    sums_kind = record["workspace_rule"]["kind"] == "claim_sum_f32"
    stream_area = id(area) in _STREAM_AREA_IDS
    if stream_area:
        key = (
            id(area),
            id(record),
            layout["counters_offset"],
            layout["counters"],
            (layout["partial_offset"], layout["partial_bytes"]) if sums_kind else None,
        )
        held = _AREA_VIEWS.get(key)
        if held is not None and held[0] is area and held[1] is record:
            return held[2], held[3]
    begin = int(layout["counters_offset"])
    counters = area[begin : begin + 4 * max(int(layout["counters"]), 1)].view(
        torch.uint32
    )
    sums = _partial_view(area, 0, record, layout) if sums_kind else None
    if stream_area:
        if len(_AREA_VIEWS) >= _AREA_VIEWS_LIMIT:
            _AREA_VIEWS.clear()
        _AREA_VIEWS[key] = (area, record, sums, counters)
    return sums, counters


def _uninitialized(nbytes: int, device: torch.device) -> torch.Tensor:
    """``nbytes`` bytes on ``device`` that no kernel fills: ``torch.empty``,
    or, while ``torch.use_deterministic_algorithms(True)`` is in effect (where
    ``torch.empty`` may fill its memory), a tensor over a new
    ``UntypedStorage``, which is never filled."""

    if not torch.are_deterministic_algorithms_enabled():
        return torch.empty(nbytes, dtype=torch.uint8, device=device)
    storage = torch.UntypedStorage(nbytes, device=device)
    return torch.empty(0, dtype=torch.uint8, device=device).set_(
        storage, 0, (nbytes,), (1,)
    )


def _call_buffer(
    nbytes: int, device: torch.device, residue: int
) -> tuple[torch.Tensor, int]:
    """``(buffer, start)``: ``nbytes`` bytes, not filled, from ``start`` on in
    ``buffer``; at ``residue`` modulo ``_WORKSPACE_MODULUS`` for a placed width
    (``residue`` other than 0, an allocation ``_WORKSPACE_SLACK`` bytes
    larger), else the allocation itself."""

    if residue == 0:
        return _uninitialized(nbytes, device), 0
    buffer = _uninitialized(nbytes + _WORKSPACE_SLACK, device)
    return buffer, (residue - buffer.data_ptr()) % _WORKSPACE_MODULUS


def _pair_rows(
    buffer: torch.Tensor, start: int, record: dict, layout: dict[str, int]
) -> torch.Tensor:
    """The ``[n_chunks, hidden]`` FP32 partial rows of a pair call in
    ``buffer`` from ``start`` on (:func:`_call_buffer`): the rows
    :func:`_partial_view` binds there, made with one dtype view and one strided
    view.  A buffer whose bytes do not fall on FP32 words, or that is too short
    for the rows, takes :func:`_partial_view` (and its check)."""

    hidden = int(record["hidden"])
    chunks = int(layout["n_chunks"])
    begin = start + int(layout["partial_offset"])
    if (
        begin % 4
        or buffer.numel() % 4
        or buffer.storage_offset() % 4
        or begin + 4 * chunks * hidden > buffer.numel()
    ):
        return _partial_view(buffer, start, record, layout)
    words = buffer.view(torch.float32)
    return words.as_strided(
        (chunks, hidden), (hidden, 1), words.storage_offset() + begin // 4
    )


def _pair_storage(nbytes: int, device: torch.device) -> torch.UntypedStorage:
    """``nbytes`` bytes on ``device`` that no kernel fills, for the partial rows
    of a pair call given no workspace at the default placement
    (:func:`_pair_views`): a new ``UntypedStorage`` (the deterministic
    package's buffer of such a call), never filled whatever
    ``torch.use_deterministic_algorithms`` asks."""

    return torch.UntypedStorage(nbytes, device=device)


# The counter views of the pair calls of :func:`_pair_views`, per (stream area
# id, counters offset, word count): made once and kept, as the deterministic
# package keeps its own.  Only stream areas get entries (an area taken during
# capture may come from the graph's pool, which an entry would keep); an entry
# holds its area, so the id of its key names no other object while it lives.
_PAIR_COUNTERS: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _pair_views(
    record: dict,
    *,
    layout: dict[str, int],
    device: torch.device,
    registry: int,
    capturing: bool | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(partial, counters)`` of a pair call -- a ``(det pair)`` window: the
    deterministic package's main kernel and fixed-order dw reduce, workspace
    rule ``chunk_partials`` -- given no workspace at the default placement,
    bound with the deterministic package's host steps for such a call: the
    counter words in the area at rest of the call's stream or capture
    (:func:`_quiescent_area`), their view kept per stream area; the partial
    rows one ``[n_chunks, hidden]`` FP32 tensor set over a new storage of the
    layout's ``total_bytes`` (:func:`_pair_storage`, not filled) at the
    layout's ``partial_offset`` -- the rows :func:`_partial_view` binds in a
    buffer of those bytes.  None for a layout whose counters do not fit the
    area, or whose rows do not fall on FP32 words or do not fit its bytes (a
    replaced registry): the caller binds those through
    :func:`_bound_workspace`."""

    nbytes = _quiescent_bytes(0, registry)
    begin = int(layout["counters_offset"])
    words = max(int(layout["counters"]), 1)
    total = int(layout["total_bytes"])
    offset = int(layout["partial_offset"])
    chunks = int(layout["n_chunks"])
    hidden = int(record["hidden"])
    if (
        begin + 4 * words > nbytes
        or offset % 4
        or total % 4
        or offset + 4 * chunks * hidden > total
    ):
        return None
    area = _quiescent_area(device, 0, nbytes, capturing=capturing)
    if id(area) in _STREAM_AREA_IDS:
        key = (id(area), begin, words)
        held = _PAIR_COUNTERS.get(key)
        if held is not None and held[0] is area:
            counters = held[1]
        else:
            counters = area[begin : begin + 4 * words].view(torch.uint32)
            if len(_PAIR_COUNTERS) >= _AREA_VIEWS_LIMIT:
                _PAIR_COUNTERS.clear()
            _PAIR_COUNTERS[key] = (area, counters)
    else:
        counters = area[begin : begin + 4 * words].view(torch.uint32)
    partial = torch.empty(0, dtype=torch.float32, device=device).set_(
        _pair_storage(total, device), offset // 4, (chunks, hidden), (hidden, 1)
    )
    return partial, counters


def _bound_workspace(
    workspace: torch.Tensor | None,
    *,
    record: dict,
    layout: dict[str, int],
    rows: int,
    hidden: int,
    residual: bool,
    device: torch.device,
    registry: int | None = None,
    capturing: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(partial, counters)`` a backward call binds: of the caller's
    ``workspace``; else the counters (and a single kernel's sums) in the area
    at rest of the call's stream and placement (:func:`_quiescent_area`), and a
    pair's or part-row kernel's rows in a buffer of the call's own layout bytes
    (not filled; a part-row kernel's scratch rows zero-filled).  ``registry``:
    the caller's registry token (:func:`_registry_token` when omitted);
    ``capturing``: the capture state the caller has already asked for, handed
    to the area (None: the area asks)."""

    if workspace is not None:
        return _workspace_views(workspace, record, layout=layout, device=device)
    residue = _WORKSPACE_RESIDUES.get(hidden, 0)
    if registry is None:
        registry = _registry_token()
    nbytes = _quiescent_bytes(residue, registry)
    kind = record["workspace_rule"]["kind"]
    begin = int(layout["counters_offset"])
    quiet = begin + 4 * max(int(layout["counters"]), 1)
    if kind == "claim_sum_f32":
        quiet = max(quiet, int(layout["partial_offset"]) + int(layout["partial_bytes"]))
    if quiet > nbytes:
        # a layout past the area (a replaced registry): a zeroed workspace of its own
        workspace = _package_workspace(int(layout["total_bytes"]), device, hidden)
        return _workspace_views(workspace, record, layout=layout, device=device)
    area = _quiescent_area(device, residue, nbytes, capturing=capturing)
    sums, counters = _area_views(area, record, layout)
    if sums is not None:
        return sums, counters
    buffer, start = _call_buffer(int(layout["total_bytes"]), device, residue)
    if kind == "chunk_partials":
        return _pair_rows(buffer, start, record, layout), counters
    partial = _partial_view(buffer, start, record, layout)
    if kind == "claim_part_f32":
        partial.zero_()
    return partial, counters


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _backward_plan(
    device_index: int,
    arch: str,
    hidden: int,
    residual: bool,
    w_dtype: str,
    rows: int,
    registry: int,
    captured: bool = False,
) -> tuple[tuple[str, ...], dict, dict[str, int], bool]:
    """``(module names, workspace owner record, its workspace layout, graph)``
    of the backward call of ``rows`` tokens: the window of ``rows`` runs one
    workspace owner, a single kernel or the main kernel of a deterministic pair
    followed by its dw reduce record.  With ``captured`` (a call inside CUDA
    graph capture given no workspace) the window is the route's graph window
    of ``rows`` (``cake_jit.GRAPH_ROUTES``) when one admits it.  ``graph``:
    whether such a captured call selects other modules than this plan's (only
    without ``captured``), so that only a call in a graph window queries the
    capture state to choose its modules; it hands the answer to its area at
    rest (:func:`_quiescent_area`, which asks itself for any other call given
    no workspace), so a call given no workspace queries it once and a call
    given a workspace never.  Memoised per device, width, residual flag,
    weight dtype and token count (and the capture flag, which only a captured
    call in a graph window passes): it reads only registry constants and the
    device's SM count (no tensor, pointer or stream); an error is raised again
    on every call.  The layout is shared: callers read it only."""

    names = tuple(
        selected_modules(
            arch, hidden, "bwd", residual, rows=rows, w_dtype=w_dtype, captured=captured
        )
    )
    owners = [
        _loader.MODULES[name]
        for name in names
        if _loader.MODULES[name]["workspace_rule"] is not None
    ]
    if len(owners) != 1:
        raise RuntimeError(
            f"the exported backward route for hidden={hidden} launches {len(owners)} "
            f"workspace-owning modules for {rows} rows; expected one"
        )
    record = owners[0]
    capacity = _capacity_record(
        _backward_owners(arch, hidden, residual, rows, captured), rows, device_index
    )
    layout = _loader.workspace_layout(
        record, rows, device_index=device_index, capacity_record=capacity
    )
    graph = not captured and names != tuple(
        selected_modules(
            arch, hidden, "bwd", residual, rows=rows, w_dtype=w_dtype, captured=True
        )
    )
    return names, record, layout, graph


# The loader functions a launch reads, as this module imported them.  A launch
# plan (:func:`_launch_plan`) holds what ``_loader.run_module`` computes with
# them, so a call uses one only while all five are in place; while one is
# replaced (a test's recording ``run_module`` or emulated SM count, for
# example) every launch goes through ``_loader.run_module``.
_RUN_MODULE = _loader.run_module
_LAUNCH_GRID = _loader.launch_grid
_SM_COUNT = _loader.sm_count
_LOAD = _loader.load
_DEVICE_ARCH = _loader.device_arch


def _loader_in_place() -> bool:
    """Whether the loader functions a launch plan replays are the imported ones."""

    return (
        _loader.run_module is _RUN_MODULE
        and _loader.launch_grid is _LAUNCH_GRID
        and _loader.sm_count is _SM_COUNT
        and _loader.load is _LOAD
        and _loader.device_arch is _DEVICE_ARCH
    )


class _LoadFailure(Exception):
    """``load`` raised ``error`` for the module at ``index`` of a launch plan;
    ``keys`` are the logical argument names of that module, which
    ``_loader.run_module`` checks before it loads the module."""

    def __init__(self, index: int, keys: tuple[str, ...], error: Exception) -> None:
        super().__init__(index, keys, error)
        self.index, self.keys, self.error = index, keys, error


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _launch_plan(
    names: tuple[str, ...],
    arch: str,
    rows: int,
    device_index: int,
    registry: int,
    launch_grid: Any,
    load: Any,
) -> tuple[tuple[str, Any, tuple[str, ...], tuple[int, ...]], ...] | None:
    """``(name, run function, argument names, grid)`` of each module of
    ``names``, in order, for a call of ``rows`` tokens on device
    ``device_index`` (architecture ``arch``): what ``_loader.run_module``
    computes for the launch -- the ``run`` function of the module ``load``
    returns for ``arch``, the logical names of the record's kernel arguments
    in its ``arg_plan`` order and the ``launch_grid`` values that end it.
    Memoised per call shape and per ``launch_grid`` and ``load`` function: it
    reads only registry constants, the device's SM count and the loaded
    modules (no tensor, pointer or stream); ``None`` when an ``arg_plan`` has
    a kernel argument after a grid value; an error is raised again on every
    call, a failing ``load`` as :class:`_LoadFailure`."""

    plan = []
    for name in names:
        record = _loader.MODULES[name]
        logical = record["logical"]
        grid = launch_grid(record, rows, device_index=device_index)
        grid_values = {"grid_x": grid[0], "grid_y": grid[1], "grid_z": grid[2]}
        keys: list[str] = []
        tail: list[int] = []
        for kind, key in record["arg_plan"]:
            if kind == "grid":
                tail.append(grid_values[key])
            elif tail:
                return None
            else:
                keys.append(logical[key])
        try:
            module = load(name, arch)
        except Exception as error:  # _run raises it in run_module's place
            raise _LoadFailure(len(plan), tuple(keys), error) from error
        plan.append((name, module.run, tuple(keys), tuple(tail)))
    return tuple(plan)


# The tvm_ffi module and its ``use_torch_stream`` as this module imported them.
# ``use_torch_stream()`` sets the FFI stream of the current CUDA device to that
# device's current torch stream with one ``core._env_set_current_stream`` call
# and restores the previous stream on exit.  While both are in place and both
# functions below exist, a launch makes those two calls itself, with the
# device of ``torch.cuda.current_device()`` and its stream from
# ``torch._C._cuda_getCurrentRawStream`` (the ``cuda_stream`` of
# ``torch.cuda.current_stream()``), read on every call; it skips the torch
# stream object and the tvm_ffi device the context builds for them.  Otherwise
# (a test's replaced tvm_ffi, or either function missing) the launches run
# inside ``use_torch_stream()``.
_TVM_FFI = _loader.tvm_ffi
_USE_TORCH_STREAM = _TVM_FFI.use_torch_stream
_SET_STREAM = getattr(getattr(_TVM_FFI, "core", None), "_env_set_current_stream", None)
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
# The DLPack device type of ``tvm_ffi.device("cuda:N")`` (kDLCUDA), whose
# stream ``use_torch_stream()`` sets.
_CUDA_DEVICE_TYPE = 2


def _stream_in_place() -> bool:
    """Whether the launches set the FFI stream themselves (see ``_SET_STREAM``)."""

    return (
        _SET_STREAM is not None
        and _RAW_STREAM is not None
        and _loader.tvm_ffi is _TVM_FFI
        and _TVM_FFI.use_torch_stream is _USE_TORCH_STREAM
    )


def _run(
    names: tuple[str, ...],
    values: dict[str, object],
    *,
    arch: str,
    rows: int,
    device_index: int,
    registry: int | None = None,
) -> None:
    """Launch the modules ``names`` in order with the logical arguments
    ``values`` on the current torch stream: per module the kernel, arguments,
    grid and launch attributes of ``_loader.run_module``, from the call
    shape's :func:`_launch_plan` (``registry``: the call's registry token, by
    default the one in place), with the FFI stream set once for all of them
    (``run_module`` enters one ``tvm_ffi.use_torch_stream()`` per module).
    While a loader function the plan replays is replaced, or when no plan can
    be made, each module is launched through ``_loader.run_module`` as
    before, which raises any error of the plan after the launches that come
    before it; a module that failed to load is not loaded again: its
    ``run_module`` error is raised in its place."""

    plan = failure = None
    if _loader_in_place():
        try:
            plan = _launch_plan(
                names,
                arch,
                rows,
                device_index,
                _registry_token() if registry is None else registry,
                _loader.launch_grid,
                _loader.load,
            )
        except _LoadFailure as error:
            failure = error
        except Exception:  # noqa: BLE001 - run_module raises it again below, in order
            plan = None
    if plan is None:
        for index, name in enumerate(names):
            if (
                failure is not None
                and index == failure.index
                and all(key in values for key in failure.keys)
            ):
                # what ``run_module`` raises here: its arguments are present,
                # so it would load the module, and loading raised this
                raise failure.error
            _loader.run_module(name, values, rows=rows, device_index=device_index)
        return
    if not _stream_in_place():
        with _loader.tvm_ffi.use_torch_stream():
            _launch(plan, values, rows, device_index)
        return
    index = torch.cuda.current_device()
    previous = _SET_STREAM(_CUDA_DEVICE_TYPE, index, _RAW_STREAM(index))
    try:
        _launch(plan, values, rows, device_index)
    finally:
        _SET_STREAM(_CUDA_DEVICE_TYPE, index, previous)


def _launch(
    plan: tuple, values: dict[str, object], rows: int, device_index: int
) -> None:
    """Launch each module of ``plan`` with its arguments from ``values``."""

    for name, run, keys, grid in plan:
        try:
            args = [values[key] for key in keys]
        except KeyError:
            # ``run_module`` raises the error that names the missing argument
            _loader.run_module(name, values, rows=rows, device_index=device_index)
            continue
        run(*args, *grid)


def _forward(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    *,
    residual: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    rstd: Optional[torch.Tensor],
    residual_out: Optional[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """The forward of this package's programs (no determinism check): the
    autograd forward's; :func:`cake_rmsnorm_nondet_train_forward` holds a copy
    of this body (kept equal)."""

    x, lead = _row_view(x, "x")
    nd = lead if len(lead) > 1 else None
    device = x.device
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    arch = _device_arch(device)
    has_residual = residual is not None
    align = FORWARD_ALIGNMENT_BYTES
    x = _own_rows(
        x, "x", rows=rows, hidden=hidden, dtype=torch.bfloat16, alignment=align
    )
    w, w_dtype = _weight(w, hidden=hidden, device=device, alignment=align)
    if has_residual:
        residual = _kernel_input(
            _companion_view(residual, "residual", lead=lead, hidden=hidden),
            "residual",
            rows=rows,
            hidden=hidden,
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
        )
    registry = _registry_token()
    if not _route_ok(
        _device_capability(device),
        hidden,
        "fwd",
        has_residual,
        w_dtype,
        registry,
        route_applies,
    ):
        raise _route_error("fwd", hidden, has_residual, w, arch)
    # A caller's output that shares memory with an input is written through a
    # temporary: a forward program may read an input again after it stores an
    # output, and every kernel takes its pointers as not aliased.
    caller_buffers = out is not None or rstd is not None or residual_out is not None
    reads = (
        _read_ranges(x, residual, w, rows=rows, hidden=hidden) if caller_buffers else ()
    )
    # An output the caller does not give, of a [T, H] call, is the
    # ``torch.empty`` ``_output_buffer`` makes for it (an :func:`_unfilled`
    # tensor while ``torch.empty`` would fill it).  The settings are read
    # only when the call makes such an output.
    unfilled = (
        nd is None
        and (out is None or rstd is None or (has_residual and residual_out is None))
        and _deterministic_mode()
        and _fills_new_memory()
    )
    if out is None and nd is None:
        if unfilled:
            out = y_result = _unfilled((rows, hidden), torch.bfloat16, device)
        else:
            out = y_result = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=device
            )
        out_user = None
    else:
        out, y_result, out_user = _output_buffer(
            out,
            "out",
            shape=(rows, hidden),
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
            lead=nd,
            reads=reads,
        )
    if rstd is None and nd is None:
        if unfilled:
            rstd = rstd_result = _unfilled((rows,), torch.float32, device)
        else:
            rstd = rstd_result = torch.empty(
                (rows,), dtype=torch.float32, device=device
            )
        rstd_user = None
    else:
        rstd, rstd_result, rstd_user = _output_buffer(
            rstd,
            "rstd",
            shape=(rows,),
            device=device,
            dtype=torch.float32,
            alignment=BACKWARD_ALIGNMENT_BYTES,
            lead=nd,
            reads=reads,
        )
    residual_out_user = None
    results: tuple[torch.Tensor, ...] = (y_result, rstd_result)
    if has_residual:
        if residual_out is None and nd is None:
            if unfilled:
                residual_out = h_new_result = _unfilled(
                    (rows, hidden), torch.bfloat16, device
                )
            else:
                residual_out = h_new_result = torch.empty(
                    (rows, hidden), dtype=torch.bfloat16, device=device
                )
        else:
            residual_out, h_new_result, residual_out_user = _output_buffer(
                residual_out,
                "residual_out",
                shape=(rows, hidden),
                device=device,
                dtype=torch.bfloat16,
                alignment=align,
                lead=nd,
                reads=reads,
            )
        results = (y_result, rstd_result, h_new_result)
    if rows == 0:
        return results
    # The plain kernel keeps the residual parameters in its signature and never
    # reads them: bind them to ``x`` / ``y`` / 0 exactly like the source launcher.
    values: dict[str, object] = {
        "x": x,
        "w": w,
        "y": out,
        "r": rstd,
        "rows": rows,
        "eps": float(eps),
        "x_stride": int(x.stride(0)),
        "u": residual if has_residual else x,
        "h_new": residual_out if has_residual else out,
        "u_stride": int(residual.stride(0)) if has_residual else 0,
    }
    device_index = _device_index(device)
    _run(
        _forward_names(
            arch, hidden, has_residual, w_dtype, rows, registry, selected_modules
        ),
        values,
        arch=arch,
        rows=rows,
        device_index=device_index,
        registry=registry,
    )
    if out_user is not None or rstd_user is not None or residual_out_user is not None:
        _copy_back(
            [(out, out_user), (rstd, rstd_user), (residual_out, residual_out_user)]
        )
    return results


def cake_rmsnorm_nondet_train_forward(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    *,
    residual: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    rstd: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    r"""Fused BF16 RMSNorm forward with FP32 statistics.

    This package's forward programs: the deterministic package's programs
    rendered here (the forward has no cross-row reduction, so its outputs are
    bitwise reproducible).  ``torch.use_deterministic_algorithms`` changes
    neither its launches nor its outputs: with it on (and
    ``torch.utils.deterministic.fill_uninitialized_memory``, its default) the
    outputs skip PyTorch's NaN fill of new memory, as the kernels write every
    element.

    Parameters
    ----------
    x : torch.Tensor
        BF16 ``[T, H]`` input of any layout.  Row-strided views with a contiguous
        feature dimension, 32-byte aligned storage and a row stride that is a
        multiple of 32 bytes are read in place; other layouts (odd column offset,
        odd row stride, transposed storage) are materialized once.  A tensor of
        more dimensions, ``[..., H]``, is normalized row by row when its feature
        dimension is contiguous and its leading dimensions are contiguous with
        one another in row-major order (``stride(i) == stride(i + 1) * size(i +
        1)``; a ``[T, heads, H]`` slice of a wider ``[T, heads, W]`` buffer
        qualifies): the leading dimensions collapse into ``prod(...)`` rows, the
        outputs take the input's leading shape (``rstd`` is ``[...]``), ``w`` is
        shared by every row and the backward's ``dw`` sums them all; any other
        N-D layout raises ``ValueError`` naming the rule.  With ``residual`` this
        is the residual stream ``h`` and the normalized value is
        ``h_new = BF16(h + residual)``.
    w : torch.Tensor
        BF16 ``[H]`` weight, read in place when contiguous and 32-byte aligned,
        else copied once.  An FP32 ``[H]`` weight -- the effective weight
        ``1 + w`` a zero-centred model computes in FP32 -- is accepted on the
        routes that ship the FP32-weight programs (``cake_jit.weight_dtypes``),
        else ``ValueError``.
    eps : float
        Variance epsilon (FP32 inside the kernel).
    residual : torch.Tensor, optional
        BF16 update of ``x``'s shape added to ``x`` before normalization (same
        layout rules as ``x``).  Enables the fused residual-add route.
    out, rstd, residual_out : torch.Tensor, optional
        Preallocated outputs: BF16 ``y`` of ``x``'s shape, FP32 reciprocal RMS of
        its leading shape (``[T]``) and (residual only) BF16 ``h_new`` of ``x``'s
        shape.  Contiguous aligned buffers are written directly; any other layout
        receives a copy after the launch.  A buffer that shares memory with ``x``,
        ``residual`` or ``w`` (``out=x``, for example) also receives a copy: the
        kernels write a temporary, which is copied into it after the launch.
        The outputs must not share memory with one another; the call does not
        check this.

    Returns
    -------
    ``(y, rstd)`` or ``(y, rstd, h_new)`` when ``residual`` is given.
    ``rstd`` is the FP32 per-row ``1 / sqrt(mean(h_new^2) + eps)`` the backward
    needs.  No other ``[T, H]`` temporary is produced unless a preallocated
    output takes the copy described above.
    """

    x, lead = _row_view(x, "x")
    nd = lead if len(lead) > 1 else None
    device = x.device
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    arch = _device_arch(device)
    has_residual = residual is not None
    align = FORWARD_ALIGNMENT_BYTES
    x = _own_rows(
        x, "x", rows=rows, hidden=hidden, dtype=torch.bfloat16, alignment=align
    )
    w, w_dtype = _weight(w, hidden=hidden, device=device, alignment=align)
    if has_residual:
        residual = _kernel_input(
            _companion_view(residual, "residual", lead=lead, hidden=hidden),
            "residual",
            rows=rows,
            hidden=hidden,
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
        )
    registry = _registry_token()
    if not _route_ok(
        _device_capability(device),
        hidden,
        "fwd",
        has_residual,
        w_dtype,
        registry,
        route_applies,
    ):
        raise _route_error("fwd", hidden, has_residual, w, arch)
    # A caller's output that shares memory with an input is written through a
    # temporary: a forward program may read an input again after it stores an
    # output, and every kernel takes its pointers as not aliased.
    caller_buffers = out is not None or rstd is not None or residual_out is not None
    reads = (
        _read_ranges(x, residual, w, rows=rows, hidden=hidden) if caller_buffers else ()
    )
    # An output the caller does not give, of a [T, H] call, is the
    # ``torch.empty`` ``_output_buffer`` makes for it (an :func:`_unfilled`
    # tensor while ``torch.empty`` would fill it).  The settings are read
    # only when the call makes such an output.
    unfilled = (
        nd is None
        and (out is None or rstd is None or (has_residual and residual_out is None))
        and _deterministic_mode()
        and _fills_new_memory()
    )
    if out is None and nd is None:
        if unfilled:
            out = y_result = _unfilled((rows, hidden), torch.bfloat16, device)
        else:
            out = y_result = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=device
            )
        out_user = None
    else:
        out, y_result, out_user = _output_buffer(
            out,
            "out",
            shape=(rows, hidden),
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
            lead=nd,
            reads=reads,
        )
    if rstd is None and nd is None:
        if unfilled:
            rstd = rstd_result = _unfilled((rows,), torch.float32, device)
        else:
            rstd = rstd_result = torch.empty(
                (rows,), dtype=torch.float32, device=device
            )
        rstd_user = None
    else:
        rstd, rstd_result, rstd_user = _output_buffer(
            rstd,
            "rstd",
            shape=(rows,),
            device=device,
            dtype=torch.float32,
            alignment=BACKWARD_ALIGNMENT_BYTES,
            lead=nd,
            reads=reads,
        )
    residual_out_user = None
    results: tuple[torch.Tensor, ...] = (y_result, rstd_result)
    if has_residual:
        if residual_out is None and nd is None:
            if unfilled:
                residual_out = h_new_result = _unfilled(
                    (rows, hidden), torch.bfloat16, device
                )
            else:
                residual_out = h_new_result = torch.empty(
                    (rows, hidden), dtype=torch.bfloat16, device=device
                )
        else:
            residual_out, h_new_result, residual_out_user = _output_buffer(
                residual_out,
                "residual_out",
                shape=(rows, hidden),
                device=device,
                dtype=torch.bfloat16,
                alignment=align,
                lead=nd,
                reads=reads,
            )
        results = (y_result, rstd_result, h_new_result)
    if rows == 0:
        return results
    # The plain kernel keeps the residual parameters in its signature and never
    # reads them: bind them to ``x`` / ``y`` / 0 exactly like the source launcher.
    values: dict[str, object] = {
        "x": x,
        "w": w,
        "y": out,
        "r": rstd,
        "rows": rows,
        "eps": float(eps),
        "x_stride": int(x.stride(0)),
        "u": residual if has_residual else x,
        "h_new": residual_out if has_residual else out,
        "u_stride": int(residual.stride(0)) if has_residual else 0,
    }
    device_index = _device_index(device)
    _run(
        _forward_names(
            arch, hidden, has_residual, w_dtype, rows, registry, selected_modules
        ),
        values,
        arch=arch,
        rows=rows,
        device_index=device_index,
        registry=registry,
    )
    if out_user is not None or rstd_user is not None or residual_out_user is not None:
        _copy_back(
            [(out, out_user), (rstd, rstd_user), (residual_out, residual_out_user)]
        )
    return results


def _backward(
    g: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    rstd: torch.Tensor,
    *,
    g_residual: Optional[torch.Tensor],
    workspace: Optional[torch.Tensor],
    dx: Optional[torch.Tensor],
    dw: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The backward of this package's kernels (no determinism check): the
    autograd backward's; :func:`cake_rmsnorm_nondet_train_backward` holds a
    copy of this body (kept equal)."""

    x, lead = _row_view(x, "x")
    nd = lead if len(lead) > 1 else None
    device = x.device
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    arch = _device_arch(device)
    has_residual = g_residual is not None
    align = BACKWARD_ALIGNMENT_BYTES
    x = _own_rows(
        x, "x", rows=rows, hidden=hidden, dtype=torch.bfloat16, alignment=align
    )
    w, w_dtype = _weight(w, hidden=hidden, device=device, alignment=align)
    rstd = _contiguous_input(
        _rows_view(rstd, lead=lead, rows=rows),
        "rstd",
        shape=(rows,),
        device=device,
        dtype=torch.float32,
        alignment=4,
    )
    g = _kernel_input(
        _companion_view(g, "g", lead=lead, hidden=hidden, copy=True),
        "g",
        rows=rows,
        hidden=hidden,
        device=device,
        dtype=torch.bfloat16,
        alignment=align,
    )
    if has_residual:
        g_residual = _kernel_input(
            _companion_view(
                g_residual, "g_residual", lead=lead, hidden=hidden, copy=True
            ),
            "g_residual",
            rows=rows,
            hidden=hidden,
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
        )
    registry = _registry_token()
    if not _route_ok(
        _device_capability(device),
        hidden,
        "bwd",
        has_residual,
        w_dtype,
        registry,
        route_applies,
    ):
        raise _route_error("bwd", hidden, has_residual, w, arch)
    # An output the caller does not give (``dx`` of a [T, H] call) is the
    # ``torch.empty`` ``_output_buffer`` makes for it (an :func:`_unfilled`
    # tensor while ``torch.empty`` would fill it).  The settings are read
    # only when the call makes such an output.
    unfilled = (
        ((dx is None and nd is None) or dw is None)
        and _deterministic_mode()
        and _fills_new_memory()
    )
    if dx is None and nd is None:
        if unfilled:
            dx = dx_result = _unfilled((rows, hidden), torch.bfloat16, device)
        else:
            dx = dx_result = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=device
            )
        dx_user = None
    else:
        dx, dx_result, dx_user = _output_buffer(
            dx,
            "dx",
            shape=(rows, hidden),
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
            lead=nd,
        )
    if dw is None:
        if unfilled:
            dw = dw_result = _unfilled((hidden,), torch.float32, device)
        else:
            dw = dw_result = torch.empty((hidden,), dtype=torch.float32, device=device)
        dw_user = None
    else:
        dw, dw_result, dw_user = _output_buffer(
            dw,
            "dw",
            shape=(hidden,),
            device=device,
            dtype=torch.float32,
            alignment=align,
        )
    if rows == 0:
        dw_result.zero_()
        return dx_result, dw_result
    device_index = _device_index(device)
    names, record, layout, graph = _backward_plan(
        device_index, arch, hidden, has_residual, w_dtype, rows, registry
    )
    # The capture state, asked once per call: here for a call given no
    # workspace in a graph window, and handed to the area at rest (which asks
    # itself when given None).
    capturing = None
    if graph and workspace is None:
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # Inside CUDA graph capture a call given no workspace runs the graph
            # window of its token count (``cake_jit.GRAPH_ROUTES``): this
            # package's copy of the program the deterministic package runs there
            # (upper sm_103a H = 1280 windows: a single kernel with four replicas of the dw sums).
            names, record, layout, _graph = _backward_plan(
                device_index, arch, hidden, has_residual, w_dtype, rows, registry, True
            )
    # A (det pair) window given no workspace at the default placement binds
    # as the deterministic package binds the same call (:func:`_pair_views`);
    # every other call, and a layout that does not fit there, through
    # :func:`_bound_workspace`.
    views = None
    if (
        workspace is None
        and record["workspace_rule"]["kind"] == "chunk_partials"
        and hidden not in _WORKSPACE_RESIDUES
    ):
        views = _pair_views(
            record,
            layout=layout,
            device=device,
            registry=registry,
            capturing=capturing,
        )
    if views is not None:
        partial, counters = views
    else:
        partial, counters = _bound_workspace(
            workspace,
            record=record,
            layout=layout,
            rows=rows,
            hidden=hidden,
            residual=has_residual,
            device=device,
            registry=registry,
            capturing=capturing,
        )
    # The plain kernels keep the residual-gradient parameters in their signature
    # and never read them: bind them to ``g`` exactly like the source launcher.
    # The single kernel's last CTA (a part-row single kernel's helper CTAs), or
    # the pair's dw reduce, stores all of ``dw``, so a caller's ``dw`` buffer may
    # hold anything.
    g_h = g_residual if has_residual else g
    values: dict[str, object] = {
        "g": g,
        "x": x,
        "w": w,
        "r": rstd,
        "dx": dx,
        "dw": dw,
        "partial": partial,
        "counters": counters,
        "g_h": g_h,
        "rows": rows,
        "g_stride": int(g.stride(0)),
        "x_stride": int(x.stride(0)),
        "g_h_stride": int(g_h.stride(0)),
        "n_chunks": int(layout["n_chunks"]),
        "slots": int(layout["slots"]),
    }
    _run(
        names,
        values,
        arch=arch,
        rows=rows,
        device_index=device_index,
        registry=registry,
    )
    if dx_user is not None or dw_user is not None:
        _copy_back([(dx, dx_user), (dw, dw_user)])
    return dx_result, dw_result


def cake_rmsnorm_nondet_train_backward(
    g: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    rstd: torch.Tensor,
    *,
    g_residual: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    dx: Optional[torch.Tensor] = None,
    dw: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Fused BF16 RMSNorm backward: ``dx`` and the FP32 weight gradient ``dw``.

    The call runs, per window of ``T``, the form the "Program selection by
    token count" notes list for that window; ``dx`` is bitwise reproducible
    in every form.  Two forms add the ``dw`` sums of their CTAs in an order
    that depends on scheduling, so their ``dw`` is not guaranteed bitwise
    reproducible: the single kernel adds them into replicated FP32 column
    sums in the workspace, and the CTA that finishes last stores ``dw``, the
    FP32 sum of the replicas; the part-row single kernel writes them as one
    FP32 row per CTA into scratch in the workspace, which its helper CTAs
    add in FP32 and store as ``dw`` once every row is in (no column sums and
    no atomic add of a sum).  Every other window runs a fixed-order form:
    the one-cluster kernel (one launch that reads no workspace and uses no
    atomic) up to a top of T 2 to 16 (64 rows on the H = 256 routes), a
    column-task program (its CTAs sum whole columns of ``dw`` over every
    row, each in a fixed order) or the deterministic package's backward pair
    (main kernel and fixed-order ``dw`` reduce) rendered into this package.
    Their ``dw`` is bitwise reproducible for a given token count on devices
    with the same SM count.  The notes' table marks only the ``(one
    cluster)`` and ``(det pair)`` windows, and its legend says that the
    other windows run the single kernel and that ``dw`` is not bitwise
    reproducible.  Both statements hold only for the windows whose registry
    record (``cake_jit.MODULES``) has the ``workspace_rule``
    ``claim_sum_f32`` with a nonzero ``sum_bytes`` (the single kernel) or
    ``claim_part_f32`` (the part-row single kernel); the other unmarked
    windows run a column-task program.  The notes' prose has the same gap:
    where it says that the lowest window of 9 backward routes (T 1 up to a
    token count from 1 to 31) or of sm_103a ``bwd_h4096`` and
    ``bwd_w32_h4096`` runs a single kernel, the registry runs the
    one-cluster kernel there and, in every other window that starts below T
    31, a column-task program.

    Inside CUDA graph capture, a call given no workspace (and no
    ``g_residual``) runs, in the graph windows the notes list
    (``GRAPH_WINDOWS``), this package's copy of the fixed-order program the
    deterministic package runs there (a column-task program or its pair), so
    its ``dw`` is bitwise reproducible for a given token count on devices
    with the same SM count; in the upper sm_103a H = 1280 graph windows it runs a
    single kernel with four replicas of the FP32 ``dw`` sums instead, whose
    ``dw`` is not bitwise reproducible.  Eager calls and calls given a
    workspace run the windows above.

    While ``torch.use_deterministic_algorithms(True)`` is in effect every call
    raises ``RuntimeError`` naming
    :func:`cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det_train_backward`,
    the deterministic package's backward (``dw`` through a fixed row-chunk
    partition and a fixed-order reduction, bitwise reproducible for a given
    token count on devices with the same SM count), whatever window form it
    would run; with ``warn_only=True`` it warns once and runs this package's
    backward (never the deterministic package's).

    Parameters
    ----------
    g : torch.Tensor
        BF16 ``[T, H]`` gradient of ``y`` of any layout.  Views with a contiguous
        feature dimension, 16-byte aligned storage and a row stride that is a
        multiple of 16 bytes (expanded or sliced autograd gradients included) are
        read in place; other layouts are materialized once.  An N-D gradient,
        ``[..., H]``, takes ``x``'s shape; its leading dimensions collapse into
        rows under the forward's rule, and a layout that rule rejects (the
        gradient of a transposed consumer of ``y``, for example) is copied once
        into a contiguous ``[rows, H]`` tensor instead of raising ``ValueError``.
    x : torch.Tensor
        The BF16 tensor that was normalized (``x`` of the plain forward,
        ``h_new`` of the residual forward); same layout rules as ``g``, except
        that an N-D ``x`` whose layout the forward's rule rejects raises
        ``ValueError`` (it is not copied).
    w : torch.Tensor
        The forward's weight: BF16 ``[H]`` (read in place when contiguous and
        16-byte aligned), or, on the FP32-weight routes, FP32 ``[H]`` (in place
        when contiguous and 32-byte aligned); any other layout is copied once.
    rstd : torch.Tensor
        FP32 ``[T]`` reciprocal RMS returned by the forward (of the leading
        shape ``[...]`` for an N-D call, or flat ``[prod(...)]``).
    g_residual : torch.Tensor, optional
        BF16 gradient of ``g``'s shape flowing directly through ``h_new``
        (residual forward), any layout.  It is added once so that the returned
        ``dx`` is the gradient of both residual-add inputs.
    workspace : torch.Tensor, optional
        Caller-owned ``uint8`` buffer from
        :func:`cake_rmsnorm_nondet_train_backward_workspace`, at least as large as that
        helper returns for this call (one buffer serves calls of any hidden
        size, residual flag and weight dtype it is large enough for; see
        :func:`cake_rmsnorm_nondet_train_backward_workspace_bytes`).  The call issues
        no memset, copy or synchronization on it.  One buffer per backward
        that may run concurrently (on another stream).  When omitted, the
        call fills no workspace: it keeps the counters and FP32 sums in an
        area of the current stream (zero-filled once when the stream's first
        such backward runs; every launch leaves it at rest), and a
        deterministic-pair window allocates its partial rows for the call
        through the caching allocator, not filled (a part-row single-kernel
        window zero-fills its scratch rows).  The process keeps, per device,
        the area of every stream that ran such a backward (132352 bytes, and
        34048 bytes more for H 128) and a reserve of zero-filled areas for
        calls during CUDA Graph capture, filled by eager calls (at most 1024 of
        132352 bytes and 1024 of 34048 bytes); a call captured while the
        reserve has none ready zero-fills its area inside the graph.
        ``workspace`` must not share memory with ``g``, ``x``, ``w``, ``rstd``
        or ``g_residual``; the call does not check this.
    dx, dw : torch.Tensor, optional
        Preallocated outputs: BF16 ``dx`` of ``x``'s shape and FP32 ``[H]``.
        Contiguous aligned buffers are written directly; any other layout
        receives a copy after the launch.  Their previous contents are ignored.
        ``dx`` and ``dw`` must not share memory with ``g``, ``x``, ``w``,
        ``rstd``, ``g_residual`` or ``workspace``, or with each other; the call
        does not check this.

    Returns
    -------
    ``(dx, dw)`` with ``dw`` in FP32; the caller decides whether to cast it.
    ``T == 0`` launches nothing and returns an empty ``dx`` and a zero ``dw``.
    """

    if _ALERT_MODE():
        _check_deterministic_algorithms(
            "cake_rmsnorm_nondet_train_backward", "cake_rmsnorm_det_train_backward"
        )
    x, lead = _row_view(x, "x")
    nd = lead if len(lead) > 1 else None
    device = x.device
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    arch = _device_arch(device)
    has_residual = g_residual is not None
    align = BACKWARD_ALIGNMENT_BYTES
    x = _own_rows(
        x, "x", rows=rows, hidden=hidden, dtype=torch.bfloat16, alignment=align
    )
    w, w_dtype = _weight(w, hidden=hidden, device=device, alignment=align)
    rstd = _contiguous_input(
        _rows_view(rstd, lead=lead, rows=rows),
        "rstd",
        shape=(rows,),
        device=device,
        dtype=torch.float32,
        alignment=4,
    )
    g = _kernel_input(
        _companion_view(g, "g", lead=lead, hidden=hidden, copy=True),
        "g",
        rows=rows,
        hidden=hidden,
        device=device,
        dtype=torch.bfloat16,
        alignment=align,
    )
    if has_residual:
        g_residual = _kernel_input(
            _companion_view(
                g_residual, "g_residual", lead=lead, hidden=hidden, copy=True
            ),
            "g_residual",
            rows=rows,
            hidden=hidden,
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
        )
    registry = _registry_token()
    if not _route_ok(
        _device_capability(device),
        hidden,
        "bwd",
        has_residual,
        w_dtype,
        registry,
        route_applies,
    ):
        raise _route_error("bwd", hidden, has_residual, w, arch)
    # An output the caller does not give (``dx`` of a [T, H] call) is the
    # ``torch.empty`` ``_output_buffer`` makes for it (an :func:`_unfilled`
    # tensor while ``torch.empty`` would fill it).  The settings are read
    # only when the call makes such an output.
    unfilled = (
        ((dx is None and nd is None) or dw is None)
        and _deterministic_mode()
        and _fills_new_memory()
    )
    if dx is None and nd is None:
        if unfilled:
            dx = dx_result = _unfilled((rows, hidden), torch.bfloat16, device)
        else:
            dx = dx_result = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=device
            )
        dx_user = None
    else:
        dx, dx_result, dx_user = _output_buffer(
            dx,
            "dx",
            shape=(rows, hidden),
            device=device,
            dtype=torch.bfloat16,
            alignment=align,
            lead=nd,
        )
    if dw is None:
        if unfilled:
            dw = dw_result = _unfilled((hidden,), torch.float32, device)
        else:
            dw = dw_result = torch.empty((hidden,), dtype=torch.float32, device=device)
        dw_user = None
    else:
        dw, dw_result, dw_user = _output_buffer(
            dw,
            "dw",
            shape=(hidden,),
            device=device,
            dtype=torch.float32,
            alignment=align,
        )
    if rows == 0:
        dw_result.zero_()
        return dx_result, dw_result
    device_index = _device_index(device)
    names, record, layout, graph = _backward_plan(
        device_index, arch, hidden, has_residual, w_dtype, rows, registry
    )
    # The capture state, asked once per call: here for a call given no
    # workspace in a graph window, and handed to the area at rest (which asks
    # itself when given None).
    capturing = None
    if graph and workspace is None:
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # Inside CUDA graph capture a call given no workspace runs the graph
            # window of its token count (``cake_jit.GRAPH_ROUTES``): this
            # package's copy of the program the deterministic package runs there.
            names, record, layout, _graph = _backward_plan(
                device_index, arch, hidden, has_residual, w_dtype, rows, registry, True
            )
    # A (det pair) window given no workspace at the default placement binds
    # as the deterministic package binds the same call (:func:`_pair_views`);
    # every other call, and a layout that does not fit there, through
    # :func:`_bound_workspace`.
    views = None
    if (
        workspace is None
        and record["workspace_rule"]["kind"] == "chunk_partials"
        and hidden not in _WORKSPACE_RESIDUES
    ):
        views = _pair_views(
            record,
            layout=layout,
            device=device,
            registry=registry,
            capturing=capturing,
        )
    if views is not None:
        partial, counters = views
    else:
        partial, counters = _bound_workspace(
            workspace,
            record=record,
            layout=layout,
            rows=rows,
            hidden=hidden,
            residual=has_residual,
            device=device,
            registry=registry,
            capturing=capturing,
        )
    # The plain kernels keep the residual-gradient parameters in their signature
    # and never read them: bind them to ``g`` exactly like the source launcher.
    # The single kernel's last CTA (a part-row single kernel's helper CTAs), or
    # the pair's dw reduce, stores all of ``dw``, so a caller's ``dw`` buffer may
    # hold anything.
    g_h = g_residual if has_residual else g
    values: dict[str, object] = {
        "g": g,
        "x": x,
        "w": w,
        "r": rstd,
        "dx": dx,
        "dw": dw,
        "partial": partial,
        "counters": counters,
        "g_h": g_h,
        "rows": rows,
        "g_stride": int(g.stride(0)),
        "x_stride": int(x.stride(0)),
        "g_h_stride": int(g_h.stride(0)),
        "n_chunks": int(layout["n_chunks"]),
        "slots": int(layout["slots"]),
    }
    _run(
        names,
        values,
        arch=arch,
        rows=rows,
        device_index=device_index,
        registry=registry,
    )
    if dx_user is not None or dw_user is not None:
        _copy_back([(dx, dx_user), (dw, dw_user)])
    return dx_result, dw_result


class CakeRMSNormNondetFunction(torch.autograd.Function):
    """Autograd wrapper saving only ``(x_or_h_new, w, rstd)`` for the backward.

    ``forward(x, w, eps, residual=None)`` returns ``y`` or ``(y, h_new)`` and
    runs this package's kernels in both directions (the deterministic
    package's is
    :class:`cake_pplx.cake_rmsnorm_det_train.CakeRMSNormDetFunction`).  The
    forward never alerts under ``torch.use_deterministic_algorithms``; the
    backward does when it runs, as :func:`cake_rmsnorm_nondet_train_backward`
    does (``RuntimeError`` naming
    :func:`cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det`; with
    ``warn_only=True`` one warning, then this package's backward).  In residual
    mode the gradient of ``x`` and of ``residual`` is the same tensor
    (``dx + g_h_new``).  The weight gradient is accumulated in FP32 by the
    kernel and returned in ``w.dtype``.
    """

    @staticmethod
    def forward(ctx, x, w, eps, residual=None):
        outputs = _forward(
            x, w, eps, residual=residual, out=None, rstd=None, residual_out=None
        )
        y, rstd = outputs[0], outputs[1]
        normalized = outputs[2] if residual is not None else x
        ctx.save_for_backward(normalized, w, rstd)
        ctx.has_residual = residual is not None
        if residual is not None:
            return y, outputs[2]
        return y

    @staticmethod
    def backward(ctx, grad_y, *grad_rest):
        # both autograd entry points (``cake_rmsnorm_nondet`` applies this Function)
        _check_deterministic_algorithms("cake_rmsnorm_nondet", "cake_rmsnorm_det")
        normalized, w, rstd = ctx.saved_tensors
        grad_h = None
        if ctx.has_residual and grad_rest and grad_rest[0] is not None:
            if (
                grad_rest[0].dtype != torch.bfloat16
                and _deterministic_mode()
                and _fills_new_memory()
            ):
                grad_h = _unfilled_copy(grad_rest[0], torch.bfloat16)
            else:
                grad_h = grad_rest[0].to(torch.bfloat16)
        if grad_y is None:
            grad_y = torch.zeros_like(normalized)
        if (
            grad_y.dtype != torch.bfloat16
            and _deterministic_mode()
            and _fills_new_memory()
        ):
            grad_y = _unfilled_copy(grad_y, torch.bfloat16)
        dx, dw = _backward(
            grad_y.to(torch.bfloat16),
            normalized,
            w,
            rstd,
            g_residual=grad_h,
            workspace=None,
            dx=None,
            dw=None,
        )
        if w.dtype != torch.float32 and _deterministic_mode() and _fills_new_memory():
            dw = _unfilled_copy(dw, w.dtype)
        dw = dw if w.dtype == torch.float32 else dw.to(w.dtype)
        return dx, dw, None, (dx if ctx.has_residual else None)


def cake_rmsnorm_nondet(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
    residual: Optional[torch.Tensor] = None,
):
    """Autograd-enabled fused BF16 RMSNorm (optionally with a fused residual add).

    Parameters
    ----------
    x : torch.Tensor
        BF16 ``[T, H]`` input on a supported CUDA device, or ``[..., H]`` under
        the layout rule of :func:`cake_rmsnorm_nondet_train_forward`.
    w : torch.Tensor
        BF16 ``[H]`` RMSNorm weight (FP32 on the routes that ship the
        FP32-weight programs); the weight gradient is returned in ``w.dtype``.
    eps : float
        Variance epsilon evaluated in FP32 by the kernel.
    residual : torch.Tensor, optional
        BF16 update of ``x``'s shape added to ``x`` before normalization.  When
        provided, the normalized input ``h_new`` is returned with the output.

    Returns
    -------
    torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        BF16 ``y`` of ``x``'s shape, or ``(y, h_new)`` when ``residual`` is
        given.  Backward launches the kernels of
        :func:`cake_rmsnorm_nondet_train_backward`.

    Notes
    -----
    This package's kernels, whose weight gradient is not guaranteed bitwise
    reproducible (some token-count windows sum it over the CTAs in a
    scheduling-dependent order); the deterministic package's autograd entry
    point is :func:`cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det`.  The
    forward never alerts under ``torch.use_deterministic_algorithms``; while it
    is ``True`` the backward raises ``RuntimeError`` naming that entry point
    when it runs, or, with ``warn_only=True``, warns once and runs this
    package's backward.
    """

    return CakeRMSNormNondetFunction.apply(x, w, eps, residual)


def _with_program_selection(doc: Optional[str], kind: str) -> str:
    """``doc`` with the "Program selection by token count" notes of this package's routes of ``kind`` appended.

    The notes are the exporter's rendering of the registry (``cake_windows``):
    the row-count windows of every route of this package's programs, so the
    documented thresholds are the registry's.
    ``cake_jit.program_windows`` returns the windows.
    """

    section = textwrap.indent(_windows.SECTIONS[kind].strip("\n"), "    ")
    return f"{(doc or '').rstrip()}\n\n    Notes\n    -----\n{section}\n    "


cake_rmsnorm_nondet_train_forward.__doc__ = _with_program_selection(
    cake_rmsnorm_nondet_train_forward.__doc__, "fwd"
)
cake_rmsnorm_nondet_train_backward.__doc__ = _with_program_selection(
    cake_rmsnorm_nondet_train_backward.__doc__, "bwd"
)


__all__ = [
    "ARCHES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "CakeRMSNormNondetFunction",
    "cake_rmsnorm_nondet",
    "cake_rmsnorm_nondet_train_backward",
    "cake_rmsnorm_nondet_train_backward_workspace",
    "cake_rmsnorm_nondet_train_backward_workspace_bytes",
    "cake_rmsnorm_nondet_train_forward",
    "cake_rmsnorm_nondet_train_route_key",
    "is_cake_rmsnorm_nondet_train_supported",
]
