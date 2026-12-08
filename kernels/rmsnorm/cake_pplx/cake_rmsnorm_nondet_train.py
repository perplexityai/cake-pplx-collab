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

Cake fused BF16 RMSNorm training forward / backward (SM100 / SM103 / SM107)
with the non-deterministic weight gradient.

Mode and dispatch rules:

* The mode is part of the name, and only of the name.  This is the
  non-deterministic package: every public name carries ``nondet`` (the
  constants ``ARCHES`` and ``SUPPORTED_COMPUTE_CAPABILITIES`` excepted).  It
  runs its own kernels only and never the deterministic package
  :mod:`cake_pplx.cake_rmsnorm_det_train`, whose weight gradient ``dw`` is
  bitwise reproducible and whose names carry ``det``.  No entry point of
  either package takes a ``deterministic`` keyword: passing one raises
  Python's ``TypeError`` for an unexpected keyword argument.
* ``torch.use_deterministic_algorithms(True)`` alerts only before work whose
  result can vary from run to run (PyTorch's rule).
  :func:`cake_rmsnorm_nondet_train_backward` always alerts (whatever window
  form the call runs): ``RuntimeError`` naming
  ``cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det_train_backward``; with
  ``warn_only=True`` one ``UserWarning`` naming it, then this package's
  backward runs (no fallback to the deterministic package).
  :func:`cake_rmsnorm_nondet_train_forward` never alerts (no cross-row
  reduction; its results are bitwise reproducible).  The autograd
  :func:`cake_rmsnorm_nondet` / :class:`CakeRMSNormNondetFunction`: the
  forward never alerts; the backward alerts when it runs, by the same rule,
  naming ``cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det``.  The
  workspace helpers, :func:`cake_rmsnorm_nondet_train_route_key` and
  :func:`is_cake_rmsnorm_nondet_train_supported` never alert.
* Apart from that alert, where a call allocates an output or a host copy,
  it reads ``torch.use_deterministic_algorithms`` (and, while it is on,
  ``torch.utils.deterministic.fill_uninitialized_memory``) only to choose how
  it allocates: with both on (PyTorch then fills new memory with NaN) its
  outputs and host copies are allocated without that fill (the kernels write
  every output element); zeroed buffers stay ``torch.zeros``.  The setting
  adds no kernel to a call and changes no output bit.
* The ``cake_pplx`` namespace binds none of this package's names; reach it
  as the module ``cake_pplx.cake_rmsnorm_nondet_train``.
* There are no aliases: no name here resolves to an object of the
  deterministic package, and the names of the former ``cake_rmsnorm_train``
  module do not exist.
* A backward does not check which package produced its inputs: both packages
  run the same forward programs and save the same ``rstd``, and a workspace is
  an untagged raw buffer (size it with the helper of the package that uses it).

Forward: ``r_t = (mean_j x_tj^2 + eps)^(-1/2)`` in FP32, ``y = BF16((x * r) * w)``.
The only tensor saved for the backward besides the inputs is the FP32 per-row
reciprocal RMS ``rstd`` (``[T]``).  Backward: one fused pass produces
``dx = BF16(r * g * w - x * r^3 * mean(g * w * x))`` and the FP32 weight
gradient ``dw = sum_t g * x * r``.  The optional residual-add fusion computes
``h_new = BF16(h + u)`` first, normalizes ``h_new``, and in the backward adds
the gradient flowing directly through ``h_new`` so that one ``dx`` tensor is
the gradient of both ``h`` and ``u``.

The forward runs the deterministic package's forward programs, rendered into
this package (the forward has no cross-row reduction).  The backward runs,
per token-count window, the form this build's registry lists for the window
(``cake_jit.program_windows``; the backend's backward notes are generated
from it).  ``dx`` is bitwise reproducible in every form.  Two forms sum
``dw`` in an order that depends on scheduling, so their ``dw`` is not
guaranteed bitwise reproducible.  In the single kernel, persistent CTAs
claim row chunks, write ``dx`` and add their per-column ``dw`` sums into
replicated FP32 column sums in the workspace in the order they finish; the
CTA that finishes last stores ``dw``, the FP32 sum of the replicas.  In the
part-row single kernel, each CTA writes its FP32 ``dw`` sums as one FP32 row
into scratch in the workspace, and helper CTAs fold the rows once every row
is in, with no column sums and no atomic add of a sum (the order of the rows
depends on scheduling).  Every other window runs a fixed-order form, whose
``dw`` is bitwise reproducible for a given token count on devices with the
same SM count: the one-cluster kernel (one launch of 1 to 8 CTAs in one
thread-block cluster that reads no workspace and uses no atomic) up to a top
of T 2 to 16 (64 rows on the H = 256 routes), a column-task program (its
CTAs sum whole columns of ``dw`` over every row, each in a fixed order) or
the deterministic package's backward pair (main kernel and fixed-order
reduce), rendered into this package.  In ``cake_jit.MODULES`` the single
kernel's ``workspace_rule`` is ``claim_sum_f32`` with a nonzero
``sum_bytes`` and the part-row single kernel's is ``claim_part_f32``.  The
backward notes' table marks only the one-cluster and det pair windows; its
legend's remarks that the other windows run the single kernel and that
``dw`` is not bitwise reproducible hold only for the single and part-row
single kernels, and the other unmarked windows run a column-task program.
The notes' prose has the same gap: where it says that the lowest window of 9
backward routes (T 1 up to a token count from 1 to 31) or of sm_103a
``bwd_h4096`` and ``bwd_w32_h4096`` runs a single kernel, the registry runs
the one-cluster kernel there and, in every other window that starts below T
31, a column-task program.  The package also accepts ``[..., H]`` inputs
whose leading dimensions collapse into rows (for example a ``[T, heads,
256]`` per-head view sharing one ``w[256]``) and an FP32 weight on the
routes that ship the FP32-weight programs.

All kernels use FP32 statistics and accumulation, one FP32 word per sum and
no FP64, except the FP32-pair det pairs the backward notes name, which add
each block of rows into an FP32 pair (a sum and its compensation word); all
kernels use IEEE division and square root (no
fast-math).  Inputs and outputs are BF16; ``rstd`` and ``dw``
are FP32.  Row-strided inputs (``x``, ``residual``, ``g``, ``g_residual``)
are accepted when ``stride(1) == 1``, ``stride(0)`` is a multiple of eight
elements and the storage is aligned (32 bytes for the forward inputs, 16 for
the backward); outputs are contiguous.  The token count ``T`` is a runtime
scalar: it may change between calls, ``T == 1`` is supported and ``T == 0``
returns empty outputs (a zero ``dw``) without launching.

The backward's workspace (``cake_rmsnorm_nondet_train_backward_workspace_bytes(T,
H, device)`` bytes) has one layout, with offsets fixed by the
package, for every call: the deterministic pair's counters, the single kernel's
counters and FP32 column sums (``cake_jit.SUMS_BYTES``, the largest of the
package's single kernels) and, when a window up to ``T`` runs the deterministic
pair or a part-row single kernel, its FP32 partial rows or the part-row
scratch (one region after the sums; it needs no rest state).  Zero the buffer
once: after every launch the
kernels leave the counters at rest and the sums at zero, so with no host write
one buffer serves any sequence of backward calls it is large enough for --
hidden sizes, residual flags, weight dtypes, token counts, windows and CUDA
Graph replays.
The deterministic package's workspace has another layout; do not pass this
buffer to it.  Zeroing it again is harmless.  Give each stream that may run a
backward at the same time its own buffer.  A call with a workspace issues no
memset, copy or synchronization.  A call without one fills no workspace
either: it keeps the counters and sums in an area of its CUDA stream,
zero-filled once when the stream's first such backward runs and left at rest
by every launch, and a deterministic-pair window allocates its partial rows
for the call, not filled (a part-row single-kernel window zero-fills its
scratch rows).  The backward writes all of ``dw``.

Beside kernels resident on other streams: the backward
kernel needs part of its SM's shared memory, registers for its CTA and one CTA
slot, and an SM serves it only once it can switch to that shared-memory
carveout.  A kernel on another stream whose CTAs hold every SM with a small
carveout therefore delays the backward's start until that kernel exits; kernels
that hold only some SMs cost it no more than the SMs they hold.  Setting
``cudaFuncAttributePreferredSharedMemoryCarveout`` to
``cudaSharedmemCarveoutMaxShared`` on such a resident kernel lets the backward
start beside it.  The windows that run the deterministic pair start and wait
exactly as the deterministic backward does, including its whole-SM programs
(see :mod:`cake_pplx.cake_rmsnorm_det_train`).  A resident kernel that holds a
large dynamic shared-memory allocation on every SM delays the windows whose
programs need more shared memory than it leaves, deterministic-pair windows
included: ``cake_windows.SMEM_WAITS`` and the backend's backward notes list, per
architecture, route and window, the measured allocation from which the window
waits (``cake_windows.SMEM_SIDE_KB``: the sizes measured).  Programs that need a
whole SM wait beside any kernel resident on every SM, whatever its carveout: the
deterministic package's whole-SM programs where this package runs them -- the
residual-fused hidden 6144 backward in its deterministic-pair windows, and on
R200 (``sm_107a``) the backward of hidden 1536 above 12288 tokens, of hidden
4096 above 1024 tokens and of hidden 2048 above 256 up to 1024 tokens and above
98305 tokens in deterministic-pair windows (FP32-weight twins included) and the
forward of hidden 6144 above 4096 tokens.
``cake_windows.WHOLE_SM`` and the backend's forward and backward notes list them
per architecture, route and token range; no single-kernel window of this
package needs a whole SM at the token counts measured (256 to 16384).  Beside
those, leave some SMs free of the resident kernel.  The forward programs are
the deterministic package's; see :mod:`cake_pplx.cake_rmsnorm_det_train`.

Memory beside work on other streams: a call allocates, through PyTorch's
caching allocator, each output it is not given (``y``, ``rstd`` and ``h_new``;
``dx`` and ``dw``), when ``workspace`` is omitted a deterministic-pair
window's partial rows and, once per stream, the stream's area (and the
graph-capture reserve's areas, 64 at a time), and a copy of each input it
cannot read in place.  When no cached block fits, the
allocator calls ``cudaMalloc``, which holds the calling thread, and so the
launch of the call's kernels, until the driver returns (from under 2 ms to 65
ms for a few hundred MB on the GB200, GB300 and R200 systems measured).  When
the allocation would exceed the device memory or the process's limit, the
allocator first releases its cached blocks with ``cudaFree``, which waits for
all work on the device, a collective resident on another stream included: the
call then starts only after that work ends (measured on GB200, GB300 and R200
beside all-gathers of 37 to 47 ms).  A call given contiguous aligned ``out``,
``rstd`` and ``residual_out`` that share no memory with its inputs (forward) or
``dx``, ``dw`` and ``workspace`` (backward), with inputs it reads in place,
allocates nothing and does not wait this way.  :func:`cake_rmsnorm_nondet` allocates its
outputs on every call and the partial rows of its backward in a
deterministic-pair window.

Usage::

    from cake_pplx.cake_rmsnorm_nondet_train import (
        cake_rmsnorm_nondet,
        cake_rmsnorm_nondet_train_backward,
        cake_rmsnorm_nondet_train_backward_workspace,
        cake_rmsnorm_nondet_train_forward,
    )

    y, rstd = cake_rmsnorm_nondet_train_forward(x, w, eps)
    dx, dw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd)  # dw is FP32 [H]

    # autograd (dw is returned in w.dtype; the kernels accumulate in FP32)
    y = cake_rmsnorm_nondet(x, w, eps)
    y, h_new = cake_rmsnorm_nondet(h, w, eps, residual=u)  # fused add

    # caller-owned workspace (counters, FP32 column sums, partial rows)
    ws = cake_rmsnorm_nondet_train_backward_workspace(T, H, x.device)
    dx, dw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd, workspace=ws)

    # the bitwise-reproducible weight gradient: the deterministic package
    from cake_pplx.cake_rmsnorm_det_train import cake_rmsnorm_det
    y = cake_rmsnorm_det(x, w, eps)
"""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch

from ._cake_pplx_api_rmsnorm import cake_api


# The backend package is imported on first use and cached: importing this module does not
# import the backend package, and a call does not repeat the import.
@functools.cache
def _backend():
    from ._backends import cake_rmsnorm_nondet_train as backend  # noqa: PLC0415 - the backend package, imported on first use

    return backend


# The three stable entry points are real ``def``s here (public-API tooling reads the
# decorated signatures of this module); their bodies live in the self-contained
# backend package next to the generated CUDA sources.


@cake_api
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

    Notes
    -----
    The program windows of every architecture and route, and the program
    each window runs, are listed in the docstring of
    :func:`cake_pplx._backends.cake_rmsnorm_nondet_train.cake_rmsnorm_nondet_train_forward`.
    """

    return _backend().cake_rmsnorm_nondet_train_forward(
        x,
        w,
        eps,
        residual=residual,
        out=out,
        rstd=rstd,
        residual_out=residual_out,
    )


@cake_api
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

    Notes
    -----
    The program windows of every architecture and route, and the program
    each window runs, are listed in the docstring of
    :func:`cake_pplx._backends.cake_rmsnorm_nondet_train.cake_rmsnorm_nondet_train_backward`.
    """

    return _backend().cake_rmsnorm_nondet_train_backward(
        g,
        x,
        w,
        rstd,
        g_residual=g_residual,
        workspace=workspace,
        dx=dx,
        dw=dw,
    )


@cake_api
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

    return _backend().cake_rmsnorm_nondet(x, w, eps, residual=residual)


# The backend's own objects this module exports (the autograd class, the constants and
# the helpers) resolve on first access and are cached in this module; each is the
# backend's object itself.
_BACKEND_NAMES = (
    "ARCHES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "CakeRMSNormNondetFunction",
    "cake_rmsnorm_nondet_train_backward_workspace",
    "cake_rmsnorm_nondet_train_backward_workspace_bytes",
    "cake_rmsnorm_nondet_train_route_key",
    "is_cake_rmsnorm_nondet_train_supported",
)


def __getattr__(name: str) -> Any:
    if name not in _BACKEND_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_backend(), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_BACKEND_NAMES))


__all__ = [
    "ARCHES",  # noqa: F822 - resolved by __getattr__
    "SUPPORTED_COMPUTE_CAPABILITIES",  # noqa: F822
    "CakeRMSNormNondetFunction",  # noqa: F822
    "cake_rmsnorm_nondet",
    "cake_rmsnorm_nondet_train_backward",
    "cake_rmsnorm_nondet_train_backward_workspace",  # noqa: F822
    "cake_rmsnorm_nondet_train_backward_workspace_bytes",  # noqa: F822
    "cake_rmsnorm_nondet_train_forward",
    "cake_rmsnorm_nondet_train_route_key",  # noqa: F822
    "is_cake_rmsnorm_nondet_train_supported",  # noqa: F822
]
