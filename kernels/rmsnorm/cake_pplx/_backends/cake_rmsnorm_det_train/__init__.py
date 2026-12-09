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

Backend of :mod:`cake_pplx.cake_rmsnorm_det_train`: Cake fused BF16 RMSNorm training
forward / backward (SM100 / SM103 / SM107) as one self-contained package (host
API bodies, the ``cake_jit`` loader and the generated CUDA sources under ``csrc/``).
The stable, ``@cake_api``-decorated entry points and the full user-facing
documentation live in :mod:`cake_pplx.cake_rmsnorm_det_train`; import that module.

This is the deterministic package: every public name carries ``det`` (the
constants excepted) and the weight gradient is always the fixed-order
reduction.  No entry point takes a ``deterministic`` keyword (passing one
raises Python's ``TypeError`` for an unexpected keyword argument); the
non-deterministic weight gradient is
:mod:`cake_pplx.cake_rmsnorm_nondet_train`.
"""

from __future__ import annotations

import functools
import itertools
import math
import textwrap
import threading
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
    program_windows as cake_rmsnorm_det_train_program_windows,
    route_applies,
    route_key as cake_rmsnorm_det_train_route_key,
    route_modules,
    selected_modules,
    supported_hidden_sizes,
    weight_dtypes as cake_rmsnorm_det_train_weight_dtypes,
)

SUPPORTED_COMPUTE_CAPABILITIES: tuple[tuple[int, int], ...] = tuple(
    sorted(ARCH_BY_CAPABILITY)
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


def is_cake_rmsnorm_det_train_supported(
    device: torch.device, hidden: Optional[int] = None
) -> bool:
    """Whether ``device`` (and optionally ``hidden``) has an exported route."""

    device = torch.device(device)
    if device.type != "cuda":
        return False
    arch = arch_for_capability(tuple(torch.cuda.get_device_capability(device)))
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
    Outside these two, the package reads neither setting."""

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
    shipped = cake_rmsnorm_det_train_weight_dtypes(arch, hidden, kind, residual)
    dtypes = tuple(dtype for dtype, token in _WEIGHT_DTYPES.items() if token in shipped)
    return ValueError(
        f"no exported Cake RMSNorm training {word} for hidden={hidden} "
        f"(residual={residual}, w={w.dtype}) on {arch}; supported hidden sizes: "
        f"{supported_hidden_sizes(arch)}; weight dtypes exported for this route: "
        f"{dtypes if dtypes else 'none'}"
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


def _backward_module_records(
    arch: str, hidden: int, residual: bool, w_dtype: str = "bf16"
) -> list[dict]:
    return [
        _loader.MODULES[name]
        for name in route_modules(arch, hidden, "bwd", residual, w_dtype)
    ]


def _workspace_record(
    arch: str, hidden: int, residual: bool, rows: int, w_dtype: str = "bf16"
) -> dict | None:
    """The backward module that sizes the partial / counter workspace for ``rows`` tokens.

    Every main backward module of a pair (the record owning a
    ``chunk_partials`` workspace rule; the dw reduce records own none) claims
    its chunks on ``slots = ctas_per_sm x SMs`` persistent CTAs; a route that
    switches modules on the row count is sized by the module with the largest
    partial capacity, whose layout every pair module of the route shares.  A
    column-task module (``claim_sum_f32``) binds no partial rows and does not
    size them: a route of column-task modules alone has no owner
    (``None``), and its workspace holds the counters alone.
    """

    records = _backward_module_records(arch, hidden, residual, w_dtype)
    owners = [
        record
        for record in records
        if (record.get("workspace_rule") or {}).get("kind") == "chunk_partials"
    ]
    if not owners:
        if all(
            (record.get("workspace_rule") or {}).get("kind") == "claim_sum_f32"
            for record in records
        ):
            return None
        raise RuntimeError(
            f"the exported backward route for hidden={hidden} declares "
            "no workspace owner beside modules that are not column tasks; "
            "expected at least one"
        )
    return max(
        owners,
        key=lambda record: (
            _loader.partial_capacity(record, rows, device_index=0),
            int(record["grid_rule"]["ctas_per_sm"]),
        ),
    )


def _backward_selection_rows(
    arch: str,
    hidden: int,
    residual: bool,
    rows: int,
    w_dtype: str,
    device_index: int,
) -> int:
    """The row count a backward call of ``rows`` tokens selects its programs by.

    The routes of ``cake_windows.ACCURACY_EDGES`` switch to other ``dw``
    programs at an accuracy edge measured on devices with at least
    ``cake_windows.ACCURACY_MIN_SMS[arch]`` SMs.  A device with fewer SMs gives
    each CTA more rows to sum at the same token count, so there such a route
    selects its programs as if the call had the edge plus one rows: its
    programs above the edge run at every token count.  This version lists no
    route there, so every call selects its programs by ``rows``.  The launch
    keeps ``rows``.
    """

    edge = _windows.ACCURACY_EDGES.get(arch, {}).get(
        cake_rmsnorm_det_train_route_key(hidden, "bwd", residual, w_dtype)
    )
    if (
        edge is None
        or _loader.sm_count(device_index) >= _windows.ACCURACY_MIN_SMS[arch]
    ):
        return rows
    return max(rows, int(edge) + 1)


def cake_rmsnorm_det_train_backward_workspace_bytes(
    rows: int, hidden: int, device: torch.device, *, residual: bool = False
) -> int:
    """Bytes of the caller-owned backward workspace of width ``hidden`` on ``device`` for up to ``rows`` tokens.

    The workspace holds the ``uint32`` chunk-claim and completion counters in
    its first ``cake_jit.COUNTERS_BYTES`` bytes, then the FP32 per-chunk ``dw``
    partial rows: one row per chunk of the backward chunk table, whose count
    is bounded by ``min(rows, MAX_ROUNDS x slots)`` of the route's largest
    persistent grid (``cake_jit.chunk_capacity``), and two rows per chunk
    (the partial's high and low part) for a module whose workspace rule
    spells ``partial_rows`` 2, among the modules a call of at most ``rows``
    tokens can launch.  A column-task module (the small token counts of a
    route, workspace rule ``claim_sum_f32``) uses the counters alone, and so
    does every call of a route of column-task modules alone.  The size never
    decreases as ``rows`` grows and a buffer sized for ``rows`` serves every
    call with at most that many tokens.  The counters must be zero on first
    use (allocate with ``torch.zeros`` or use
    :func:`cake_rmsnorm_det_train_backward_workspace`); the
    kernels leave them zero, so the same buffer is reusable across calls and
    CUDA Graph replays without host writes.  The buffer serves the BF16-weight
    and the FP32-weight route of the width alike.
    """

    device = torch.device(device)
    rows = int(rows)
    hidden = int(hidden)
    if rows < 0:
        raise ValueError("rows must be non-negative")
    arch = _device_arch(device)
    device_index = _device_index(device)
    # Every module of a route shares its owner's partial capacity; the buffer
    # also holds the widest counter table any module of the routes declares.
    total = 0
    dtypes = cake_rmsnorm_det_train_weight_dtypes(arch, hidden, "bwd", residual)
    for w_dtype in dtypes or ("bf16",):
        owner = _workspace_record(arch, hidden, residual, max(rows, 1), w_dtype)
        selection = _backward_selection_rows(
            arch, hidden, residual, max(rows, 1), w_dtype, device_index
        )
        for record in _backward_module_records(arch, hidden, residual, w_dtype):
            if record.get("workspace_rule") is None:
                continue
            # A module selected only above ``rows`` tokens (the accuracy guard's
            # selection rows on a device below its SM count) never runs on this
            # buffer.
            select = record.get("select_rule") or {}
            if select.get("kind") == "rows_between" and selection <= int(
                select["above"]
            ):
                continue
            layout = _loader.workspace_layout(
                record, max(rows, 1), device_index=device_index, capacity_record=owner
            )
            total = max(total, int(layout["total_bytes"]))
    return total


def cake_rmsnorm_det_train_backward_workspace(
    rows: int, hidden: int, device: torch.device, *, residual: bool = False
) -> torch.Tensor:
    """Allocate a zero-initialized backward workspace (see ``..._workspace_bytes``)."""

    nbytes = cake_rmsnorm_det_train_backward_workspace_bytes(
        rows, hidden, device, residual=residual
    )
    return torch.zeros(nbytes, dtype=torch.uint8, device=torch.device(device))


def _workspace_views(
    workspace: torch.Tensor,
    record: dict,
    *,
    rows: int,
    device: torch.device,
    owner: Optional[dict] = None,
    layout: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    # ``layout``: the ``cake_jit.workspace_layout`` of ``record`` with the
    # capacity of ``owner`` (the backward's plan holds it), else computed here
    if layout is None:
        layout = _loader.workspace_layout(
            record,
            rows,
            device_index=_device_index(device),
            capacity_record=record if owner is None else owner,
        )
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
            f"{layout['total_bytes']} (cake_rmsnorm_det_train_backward_workspace_bytes)"
        )
    hidden = int(record["hidden"])
    begin = layout["partial_offset"]
    if record["workspace_rule"]["kind"] == "claim_sum_f32":
        # A column-task kernel keeps no sums: ``partial`` binds an empty region.
        partial = workspace[begin:begin].view(torch.float32)
    else:
        n_rows = layout["n_chunks"] * layout["partial_rows"]
        partial = workspace[begin : begin + 4 * n_rows * hidden].view(torch.float32)
        partial = partial.view(n_rows, hidden)
    begin = layout["counters_offset"]
    counters = workspace[begin : begin + 4 * max(layout["counters"], 1)].view(
        torch.uint32
    )
    return partial, counters, layout


# A backward given no workspace (W1).  The workspace's counters (its first
# ``cake_jit.COUNTERS_BYTES`` bytes) must be zero when a launch starts, and every
# launch leaves them so; a pair main kernel writes each partial row its dw reduce
# reads before that reduce starts, and a column-task kernel binds no rows.  So a
# call given no workspace binds its counters to an area of ``COUNTERS_BYTES``
# bytes kept per (device, stream), zero-filled once when made and kept for the
# process: the calls of one stream run in order and leave it at rest, so they
# share it, with no fill per call.  Only a pair call allocates per call: a buffer
# of its own layout's ``total_bytes``, not filled, its rows at their usual offset
# (``COUNTERS_BYTES``), so they keep the address a package workspace gives them.
# A call during CUDA Graph capture takes its area from a reserve instead
# (``_capture_area``), so a graph never shares one with eager calls or other
# graphs.
_AREA_MODULUS = 1024

# The areas of captured calls.  A replay must find its counters at rest when its
# first kernel starts and no other launch may use them, yet a fill inside the
# graph adds a kernel to every replay.  So eager calls given no workspace keep a
# reserve of zero-filled areas per device, filled outside any capture:
# ``_RESERVE_SIZE`` at a time from one allocation, each ready once a later eager
# call has seen its fill complete (``Event.query``).  The first such call of a
# capture on a capture stream takes a ready one for good and adds no node to the
# graph: the first replay finds it at rest, every launch leaves it so, launches
# of one graph never overlap and no other launch gets it.  Later calls of the
# same capture on the same capture stream run after it in the graph and reuse it
# (capture ids from cuda-python; without it, each captured call takes its own).
# No graph can tell this package when it is destroyed, so the reserve's memory
# is kept for the process: at most ``_RESERVE_LIMIT`` areas per device (1 MiB).
# With none ready (the reserve still filling or used up), a captured call
# zero-fills an area from the graph's pool inside the graph: one fill kernel of
# ``COUNTERS_BYTES`` bytes per replay, never of the rows.  ``_AREA_LOCK``
# serializes the areas' bookkeeping between threads.
_RESERVE_SIZE = 64
_RESERVE_LIMIT = 1024
# (device index, raw stream) -> the stream's area
_STREAM_AREAS: dict[tuple[int, int], torch.Tensor] = {}
# ids of the stream areas made (kept for the process), and the counter views
# calls bind in them: (area id, counters offset, word count) -> (area,
# counters).  A view costs a call more host time than a lookup, so a stream's
# calls reuse it; an entry holds its area, so the id of its key names no other
# object while it lives.  Only stream areas get entries (an area taken during
# capture may come from the graph's pool, which an entry would keep).
_STREAM_AREA_IDS: set[int] = set()
_AREA_VIEWS: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_AREA_VIEWS_LIMIT = 1024
# device index -> {"ready": [area, ...], "pending": [(event recorded after the
# fill, [area, ...]), ...], "blocks": [allocation, ...], "carved": int}
_RESERVES: dict[int, dict[str, Any]] = {}
# (device index, capture stream) -> (capture id, its area)
_CAPTURE_AREAS: dict[tuple[int, int], tuple[int, torch.Tensor]] = {}
_AREA_LOCK = threading.Lock()


def _zeroed_areas(
    count: int, device: torch.device
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """``(allocation, areas)``: ``count`` zero-filled areas of
    ``COUNTERS_BYTES`` bytes, each starting at a multiple of ``_AREA_MODULUS``,
    carved from one ``torch.zeros`` allocation on the current stream of
    ``device``."""

    nbytes = int(_loader.COUNTERS_BYTES)
    stride = -(-nbytes // _AREA_MODULUS) * _AREA_MODULUS
    block = torch.zeros(
        count * stride + _AREA_MODULUS, dtype=torch.uint8, device=device
    )
    start = (-block.data_ptr()) % _AREA_MODULUS
    return block, [
        block[start + i * stride : start + i * stride + nbytes] for i in range(count)
    ]


def _refill_reserve(index: int, device: torch.device) -> None:
    """Eager calls: move filled reserve areas to ready and, below half the
    reserve and under the limit, zero-fill ``_RESERVE_SIZE`` more on the current
    stream (no host synchronization)."""

    reserve = _RESERVES.get(index)
    if (
        reserve is not None
        and not reserve["pending"]
        and (
            2 * len(reserve["ready"]) >= _RESERVE_SIZE
            or reserve["carved"] >= _RESERVE_LIMIT
        )
    ):
        # The common case, read without the lock: no fill pending and at least
        # half the reserve ready (or none left to carve), where the locked path
        # returns as well.
        return
    with _AREA_LOCK:
        reserve = _RESERVES.get(index)
        if reserve is None:
            reserve = _RESERVES[index] = {
                "ready": [],
                "pending": [],
                "blocks": [],
                "carved": 0,
            }
        pending = reserve["pending"]
        while pending and pending[0][0].query():
            reserve["ready"].extend(pending.pop(0)[1])
        waiting = sum(len(areas) for _, areas in pending)
        count = min(_RESERVE_SIZE, _RESERVE_LIMIT - reserve["carved"])
        if 2 * (len(reserve["ready"]) + waiting) >= _RESERVE_SIZE or count <= 0:
            return
        block, areas = _zeroed_areas(count, device)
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


def _capture_area(index: int, device: torch.device) -> torch.Tensor:
    """The area of a call given no workspace during CUDA Graph capture on the
    current stream of ``device``."""

    stream = torch.cuda.current_stream(device)
    cudart = _cudart()
    capture = None if cudart is None else _capture_id(cudart, stream)
    key = (index, stream.cuda_stream)
    if capture is not None:
        held = _CAPTURE_AREAS.get(key)
        if held is not None and held[0] == capture:
            return held[1]
    with _AREA_LOCK:
        reserve = _RESERVES.get(index)
        area = reserve["ready"].pop() if reserve and reserve["ready"] else None
    if area is None:
        # inside the graph, from its pool: zero-filled at every replay
        area = _zeroed_areas(1, device)[1][0]
    if capture is not None:
        _CAPTURE_AREAS[key] = (capture, area)
    return area


def _quiescent_area(device: torch.device) -> torch.Tensor:
    """The area at rest that a call given no workspace binds its counters to:
    the current stream's (eager), or the capture's."""

    index = _device_index(device)
    if torch.cuda.is_current_stream_capturing():
        return _capture_area(index, device)
    _refill_reserve(index, device)
    if _RAW_STREAM is not None:
        stream = _RAW_STREAM(index)
    else:
        stream = torch.cuda.current_stream(device).cuda_stream
    key = (index, stream)
    area = _STREAM_AREAS.get(key)
    if area is None:
        with _AREA_LOCK:
            area = _STREAM_AREAS.get(key)
            if area is None:
                area = _STREAM_AREAS[key] = _zeroed_areas(1, device)[1][0]
                _STREAM_AREA_IDS.add(id(area))
    return area


def _uninitialized(nbytes: int, device: torch.device) -> torch.UntypedStorage:
    """``nbytes`` bytes on ``device`` that no kernel fills: a new
    ``UntypedStorage``.  ``torch.empty`` fills its memory while
    ``torch.use_deterministic_algorithms(True)`` asks for it; a storage made on
    its own is never filled, whatever that setting."""

    return torch.UntypedStorage(nbytes, device=device)


def _package_views(
    record: dict, *, layout: dict[str, int], rows: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(partial, counters)`` of a backward call given no workspace: the
    counters in the area at rest of the call's stream (:func:`_quiescent_area`,
    :func:`_area_counters`); a pair's partial rows in a buffer of the call's
    own layout bytes, not filled (:func:`_pair_rows`); a column-task kernel's
    empty ``partial`` at the end of the area."""

    area = _quiescent_area(device)
    counters = _area_counters(area, layout)
    if record["workspace_rule"]["kind"] == "claim_sum_f32":
        end = area.numel()
        return area[end:end].view(torch.float32), counters
    buffer = _uninitialized(int(layout["total_bytes"]), device)
    return _pair_rows(buffer, record, layout, rows=rows, device=device), counters


def _area_counters(area: torch.Tensor, layout: dict[str, int]) -> torch.Tensor:
    """The ``uint32`` counter words of ``layout`` in ``area``: made once per
    (stream area, offset, word count) and kept (``_AREA_VIEWS``); made per
    call in any other area."""

    begin = int(layout["counters_offset"])
    words = max(int(layout["counters"]), 1)
    if id(area) not in _STREAM_AREA_IDS:
        return area[begin : begin + 4 * words].view(torch.uint32)
    key = (id(area), begin, words)
    held = _AREA_VIEWS.get(key)
    if held is not None and held[0] is area:
        return held[1]
    counters = area[begin : begin + 4 * words].view(torch.uint32)
    if len(_AREA_VIEWS) >= _AREA_VIEWS_LIMIT:
        _AREA_VIEWS.clear()
    _AREA_VIEWS[key] = (area, counters)
    return counters


def _pair_rows(
    buffer: torch.UntypedStorage | torch.Tensor,
    record: dict,
    layout: dict[str, int],
    *,
    rows: int,
    device: torch.device,
) -> torch.Tensor:
    """The ``[n_chunks * partial_rows, hidden]`` FP32 partial rows of a pair
    call in ``buffer`` (:func:`_uninitialized`: a storage; or a ``uint8``
    tensor, its bytes from its storage offset), ``partial_offset`` bytes in:
    one tensor set over the buffer's storage with the dtype, shape, strides
    and offset of the rows :func:`_workspace_views` binds there (not a view of
    the buffer), without its checks of a caller's workspace (the buffer is
    this call's own).  A buffer whose bytes do not fall on FP32 words, or that
    is too short for the rows, takes :func:`_workspace_views` (and its
    checks)."""

    hidden = int(record["hidden"])
    n_rows = int(layout["n_chunks"]) * int(layout["partial_rows"])
    begin = int(layout["partial_offset"])
    if isinstance(buffer, torch.UntypedStorage):
        storage, start, nbytes = buffer, 0, buffer.nbytes()
    else:
        storage, start, nbytes = (
            buffer.untyped_storage(),
            buffer.storage_offset(),
            buffer.numel(),
        )
    if begin % 4 or nbytes % 4 or start % 4 or begin + 4 * n_rows * hidden > nbytes:
        if storage is buffer:
            buffer = torch.empty(0, dtype=torch.uint8, device=device).set_(
                storage, 0, (nbytes,), (1,)
            )
        partial, _counters, _layout = _workspace_views(
            buffer, record, rows=rows, device=device, layout=layout
        )
        return partial
    return torch.empty(0, dtype=torch.float32, device=device).set_(
        storage, (start + begin) // 4, (n_rows, hidden), (hidden, 1)
    )


# Entries of each host-path memo (``_backward_plan``, ``_launch_plan``,
# ``_route_ok``, ``_forward_names``): one per (device, width, residual flag,
# weight dtype, token count) a process calls with; a training run repeats a
# handful.
_PLAN_CACHE_SIZE = 256


def _registry_objects() -> tuple:
    """The registry objects a memoised host plan reads: the module, route and
    capability tables, the SM-count function and the accuracy-guard tables."""

    return (
        _loader.MODULES,
        _loader.ROUTES,
        _loader.ARCH_BY_CAPABILITY,
        _loader.sm_count,
        _windows.ACCURACY_EDGES,
        _windows.ACCURACY_MIN_SMS,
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
    against a replaced table, SM-count function or accuracy-guard table is
    therefore never served for another, also not for a table that takes the
    ``id`` of a replaced one after it is freed (the token holds no ``id``)."""

    objects, token = _REGISTRY
    if (
        objects[0] is _loader.MODULES
        and objects[1] is _loader.ROUTES
        and objects[2] is _loader.ARCH_BY_CAPABILITY
        and objects[3] is _loader.sm_count
        and objects[4] is _windows.ACCURACY_EDGES
        and objects[5] is _windows.ACCURACY_MIN_SMS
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


@functools.lru_cache(maxsize=_PLAN_CACHE_SIZE)
def _backward_plan(
    device_index: int,
    arch: str,
    hidden: int,
    residual: bool,
    w_dtype: str,
    rows: int,
    select: Any,
    registry: int,
) -> tuple[tuple[str, ...], dict, dict | None, dict[str, int]]:
    """``(module names, the launched workspace-owning record, the route's
    partial-capacity owner or None, the launched record's workspace layout)``
    of the backward call of ``rows`` tokens, ``select`` the
    ``selected_modules`` in place.  Memoised per device, width, residual flag,
    weight dtype and token count: it reads only registry constants, the
    accuracy-guard tables and the SM counts (no tensor, pointer or stream); an
    error is raised again on every call.  The layout is shared: callers read
    it only."""

    owner = _workspace_record(arch, hidden, residual, rows, w_dtype)
    selection = _backward_selection_rows(
        arch, hidden, residual, rows, w_dtype, device_index
    )
    names = tuple(
        select(arch, hidden, "bwd", residual, rows=selection, w_dtype=w_dtype)
    )
    launched = [
        _loader.MODULES[name]
        for name in names
        if _loader.MODULES[name].get("workspace_rule") is not None
    ]
    if len(launched) != 1:
        raise RuntimeError(
            f"the exported backward route for hidden={hidden} launches "
            f"{len(launched)} workspace-owning modules for {rows} rows; expected one"
        )
    layout = _loader.workspace_layout(
        launched[0],
        rows,
        device_index=device_index,
        capacity_record=launched[0] if owner is None else owner,
    )
    return names, launched[0], owner, layout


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


def cake_rmsnorm_det_train_forward(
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
        BF16 or FP32 ``[H]`` weight.  BF16 is read in place when contiguous and
        32-byte aligned (the forward kernels load it with 32-byte vectors), FP32
        -- the effective weight ``1 + w`` a zero-centred model computes in FP32
        -- when contiguous and 32-byte aligned; any other layout is copied once.
        An FP32 weight needs the FP32-weight route of the width on the device
        (:func:`cake_rmsnorm_det_train_weight_dtypes`), else ``ValueError``.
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


def cake_rmsnorm_det_train_backward(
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
        The BF16 ``[T, H]`` (or ``[..., H]``) tensor that was normalized (``x`` of
        the plain forward, ``h_new`` of the residual forward); same layout rules
        as ``g``, except that an N-D ``x`` whose layout the forward's rule
        rejects raises ``ValueError`` (it is not copied).
    w : torch.Tensor
        BF16 or FP32 ``[H]`` weight (the forward's).  BF16 is read in place when
        contiguous and 16-byte aligned, FP32 when contiguous and 32-byte aligned;
        any other layout is copied once.  An FP32 weight needs the FP32-weight
        route of the width (:func:`cake_rmsnorm_det_train_weight_dtypes`), else
        ``ValueError``.
    rstd : torch.Tensor
        FP32 ``[T]`` reciprocal RMS returned by the forward (of the leading
        shape ``[...]`` for an N-D call, or flat ``[prod(...)]``).
    g_residual : torch.Tensor, optional
        BF16 gradient of ``g``'s shape flowing directly through ``h_new``
        (residual forward), any layout.  It is added once so that the returned
        ``dx`` is the gradient of both residual-add inputs.
    workspace : torch.Tensor, optional
        Caller-owned ``uint8`` buffer from
        :func:`cake_rmsnorm_det_train_backward_workspace` sized for at least this
        many rows.  When omitted, the call fills no workspace: it keeps the
        counters in an area of the current stream (1 KiB, zero-filled once
        when the stream's first such backward runs; every launch leaves it at
        rest), and a pair window allocates its partial rows for the call
        through the caching allocator, not filled.  The process keeps, per
        device, the area of every stream that ran such a backward and a
        reserve of zero-filled areas for calls during CUDA Graph capture,
        filled by eager calls (at most 1024 areas, 1 MiB); a call captured
        while the reserve has none ready zero-fills its 1 KiB area inside the
        graph.  ``workspace`` must not share memory with ``g``, ``x``, ``w``,
        ``rstd`` or ``g_residual``; the call does not check this.
    dx, dw : torch.Tensor, optional
        Preallocated outputs: BF16 ``dx`` of ``x``'s shape and FP32 ``[H]``.
        Contiguous aligned buffers are written directly; any other layout
        receives a copy after the launch.
        ``dx`` and ``dw`` must not share memory with ``g``, ``x``, ``w``,
        ``rstd``, ``g_residual`` or ``workspace``, or with each other; the call
        does not check this.

    Returns
    -------
    ``(dx, dw)`` with ``dw`` in FP32; the caller decides whether to cast it.
    For a fixed token count ``dw`` is bitwise reproducible on devices with the
    same SM count: the rows are split over ``ctas_per_sm`` x SM count CTAs, so
    devices of one architecture with different SM counts can give different
    ``dw`` bits.
    """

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
    names, record, owner, layout = _backward_plan(
        device_index,
        arch,
        hidden,
        has_residual,
        w_dtype,
        rows,
        selected_modules,
        registry,
    )
    # The chunk table is the launched main module's (its slot count and rows
    # per pipeline step); the partial capacity is the route's.  The main kernel
    # claims the chunks from the counters and writes one partial row per chunk;
    # the dw reduce record launched after it folds the ``n_chunks`` rows.  A
    # column-task module (the small token counts of a route, every token count
    # of a route of column tasks alone) runs alone: its CTAs claim the column
    # tasks and the chunks, store ``dx`` by row and ``dw`` by column, each
    # column summed in a fixed order.
    if workspace is None:
        partial, counters = _package_views(
            record, layout=layout, rows=rows, device=device
        )
    else:
        partial, counters, layout = _workspace_views(
            workspace, record, rows=rows, device=device, owner=owner, layout=layout
        )
    # The plain kernel keeps the residual-gradient parameters in its signature
    # and never reads them: bind them to ``g`` exactly like the source launcher.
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


class CakeRMSNormDetFunction(torch.autograd.Function):
    """Autograd wrapper saving only ``(x_or_h_new, w, rstd)`` for the backward.

    ``forward(x, w, eps, residual=None)`` returns ``y`` or ``(y, h_new)``.  In
    residual mode the gradient of ``x`` and of ``residual`` is the same tensor
    (``dx + g_h_new``).  The weight gradient is accumulated in FP32 by the
    kernel and returned in ``w.dtype``.
    """

    @staticmethod
    def forward(ctx, x, w, eps, residual=None):
        outputs = cake_rmsnorm_det_train_forward(x, w, eps, residual=residual)
        y, rstd = outputs[0], outputs[1]
        normalized = outputs[2] if residual is not None else x
        ctx.save_for_backward(normalized, w, rstd)
        ctx.has_residual = residual is not None
        if residual is not None:
            return y, outputs[2]
        return y

    @staticmethod
    def backward(ctx, grad_y, *grad_rest):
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
        dx, dw = cake_rmsnorm_det_train_backward(
            grad_y.to(torch.bfloat16), normalized, w, rstd, g_residual=grad_h
        )
        if w.dtype != torch.float32 and _deterministic_mode() and _fills_new_memory():
            dw = _unfilled_copy(dw, w.dtype)
        dw = dw if w.dtype == torch.float32 else dw.to(w.dtype)
        return dx, dw, None, (dx if ctx.has_residual else None)


def cake_rmsnorm_det(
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
        the layout rule of :func:`cake_rmsnorm_det_train_forward` (its leading
        dimensions collapse into rows).
    w : torch.Tensor
        BF16 or FP32 ``[H]`` RMSNorm weight (FP32 on the routes that ship the
        FP32-weight programs, see :func:`cake_rmsnorm_det_train_weight_dtypes`);
        the weight gradient is returned in ``w.dtype``.
    eps : float
        Variance epsilon evaluated in FP32 by the kernel.
    residual : torch.Tensor, optional
        BF16 update of ``x``'s shape added to ``x`` before normalization.  When
        provided, the normalized input ``h_new`` is returned with the output.

    Returns
    -------
    torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        BF16 ``y`` of ``x``'s shape, or ``(y, h_new)`` when ``residual``
        is given.  Backward launches the fused ``dx`` and deterministic ``dw``
        kernels of :func:`cake_rmsnorm_det_train_backward`.
    """

    return CakeRMSNormDetFunction.apply(x, w, eps, residual)


def _with_program_selection(doc: Optional[str], kind: str) -> str:
    """``doc`` with the "Program selection by token count" notes of the routes of ``kind`` appended.

    The notes are the exporter's rendering of the registry (``cake_windows``):
    the row-count windows of every route, the measured outcome at every window
    edge and the contract of the outputs across the windows, so the documented
    thresholds are the registry's.  ``cake_rmsnorm_det_train_program_windows``
    returns the windows.
    """

    section = textwrap.indent(_windows.SECTIONS[kind].strip("\n"), "    ")
    return f"{(doc or '').rstrip()}\n\n    Notes\n    -----\n{section}\n    "


cake_rmsnorm_det_train_forward.__doc__ = _with_program_selection(
    cake_rmsnorm_det_train_forward.__doc__, "fwd"
)
cake_rmsnorm_det_train_backward.__doc__ = _with_program_selection(
    cake_rmsnorm_det_train_backward.__doc__, "bwd"
)


__all__ = [
    "ARCHES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "CakeRMSNormDetFunction",
    "cake_rmsnorm_det",
    "cake_rmsnorm_det_train_backward",
    "cake_rmsnorm_det_train_backward_workspace",
    "cake_rmsnorm_det_train_backward_workspace_bytes",
    "cake_rmsnorm_det_train_forward",
    "cake_rmsnorm_det_train_program_windows",
    "cake_rmsnorm_det_train_route_key",
    "cake_rmsnorm_det_train_weight_dtypes",
    "is_cake_rmsnorm_det_train_supported",
]
