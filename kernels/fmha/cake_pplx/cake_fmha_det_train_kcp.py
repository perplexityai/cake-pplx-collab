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

Deterministic context-parallel (KCP) dense multi-head attention for training, head dimension 64 or 128,
causal or not (SM100 / SM103 / SM107).

The sequence is split over the ``W`` ranks of a ``torch.distributed`` process group, ``T`` tokens per rank.  With
``split="keys"`` (the default) each rank all-gathers the keys and values of every rank in ``P`` pieces, runs its
queries against them, and sends each rank's share of the key / value gradients back.  The collectives overlap the
caller's own work: the all-gathers run under the query path of the layer, piece ``p``'s attention runs while pieces
``p + 1 ..`` arrive, and piece ``p``'s gradient reduction runs under the later pieces' backward and the query path's
backward.  With ``split="heads"`` (the head split) all-to-alls give each rank ``H / W`` heads of the whole sequence
instead; see "Head split".

The forward is not a Cake kernel.  The family has no forward kernel: the caller passes ``attn_forward``, a callable
``(q, k, v, *, causal, softmax_scale) -> (out, lse)`` (``out`` BF16 ``[1, Sq, H, D]``, ``lse`` FP32
``[1, H, Sq]``, natural log; ``H`` is the call's head count: ``H``, or ``H / W`` with ``split="heads"``).  The route
makes ``causal=True`` calls only on squares (``Sq == Skv``), so a top-left causal mask suffices.
:func:`cake_fmha_det_train_kcp_torch_cudnn_forward` is one such callable (PyTorch's private cuDNN attention op);
it is a convenience, not a default.  Cake provides the backward (the calls of ``cake_pplx.cake_fmha_det_train``),
the merge of the forward's partial results and the communication schedule.

Usage (one layer; the creation order sets the overlap, see "Ordering")::

    from cake_pplx.cake_fmha_det_train_kcp import (
        cake_fmha_det_train_kcp_build_context, cake_fmha_det_train_kcp_local_positions,
        cake_fmha_det_train_kcp_start, cake_fmha_det_kcp, cake_fmha_det_train_kcp_torch_cudnn_forward)

    ctx = cake_fmha_det_train_kcp_build_context(cp_group, cp_rank, device, tokens_per_rank=16384, heads=32,
                                                   head_dim=128, layout="zigzag")
    pos = cake_fmha_det_train_kcp_local_positions(ctx)       # int64 [T]: RoPE positions of the local tokens
    k, v = kv_path(x, pos)                                      # 1. keys and values first: [1, T, H, D]
    kv = cake_fmha_det_train_kcp_start(k, v, ctx)            # 2. the all-gathers are issued
    q = q_path(x, pos)                                          # 3. the query path runs under them
    out = cake_fmha_det_kcp(q, kv, attn_forward=cake_fmha_det_train_kcp_torch_cudnn_forward)   # 4.
    y = tail(out)                                               # 5.

The head split takes the same code with ``split="heads"`` in the context (``heads`` divisible by the group size).

Layouts (``layout`` is required): ``"contiguous"``: rank ``r`` holds the positions ``[r T, (r + 1) T)``;
``"zigzag"``: the sequence is cut into ``2 W`` chunks of ``T / 2`` and rank ``r`` holds chunk ``r`` then chunk
``2 W - 1 - r`` (the same causal work on every rank).  With ``causal=True`` each local query sees the keys at
positions up to its own; with ``causal=False`` every key of the sequence.

Exact key split (``split="keys"``).  Each local query's keys are cut into disjoint sets (per piece, the rows of a
range of source ranks; and the local causal square(s)).  The forward merges the sets' partial results in a fixed
order: an FP32 ``logaddexp`` chain of the ``lse`` and the FP32 sum of ``exp(lse_x - lse) * out_x``, rounded once to
BF16.  Every backward call gets the merged ``out`` and ``lse``, so each key set's ``dk`` / ``dv`` are its exact
share, and ``dq`` is the FP32 sum of the calls' BF16 ``dq`` in a fixed order, rounded once (``kv_backward="keep"``:
the merge order; ``"regather"``: the diagonals first, which run under the first re-gathers).

Head split (``split="heads"``).  Rank ``j`` holds the heads ``[j H / W, (j + 1) H / W)`` of the whole sequence
``S = W T`` (each all-to-all sends every rank its heads of the local rows, one copy per tensor).  The start
exchanges ``k`` and ``v`` (the FP32 -> BF16 cast fused into the copy); the exchanges run under the query path.  The
attention exchanges ``q``, runs one ``attn_forward`` per batch element on ``[1, S, H / W, D]`` (with ``causal=True``
the rows are in position order: a square with the top-left mask) and exchanges ``out`` and ``lse`` back.  Its
backward exchanges ``dout``, runs one single-rank backward per batch element on the same calls, exchanges ``dq``
back (waited) and issues the ``dk`` / ``dv`` exchanges, which run under the query path's backward; the start node
waits them.  The ``q``, ``out`` / ``lse``, ``dout`` and ``dq`` exchanges are not overlapped.  No partial result is
merged and no gradient is summed across ranks: each head's results are those of one plain call over the whole
sequence.  The exchanged keys and values are kept for the backward (``kv_backward="keep"``), and the call outputs
``out`` / ``lse`` are kept beside the returned ones (``cake_fmha_det_train_kcp_workspace_bytes``).  The forward
issues collectives after its calls, so a rank whose call fails (an out-of-memory error, for example) leaves the other
ranks waiting in the output exchange until the group's timeout.

Numerical mode.  The mode is part of the name; no entry takes a ``deterministic`` keyword.  The backward calls are
those of the deterministic single-rank module (bitwise run to run), the collectives move data only, and every sum
has one fixed order: the forward merge, the FP32 ``dq`` sum, the ``dK`` / ``dV`` all-to-all (the only reduction:
the receiver sums the BF16 blocks in FP32, one ``torch.sum`` per run of sources with the same block layout, in
PyTorch's reduction order for that shape; the runs in source-rank order) and the diagonal add.  So ``out``,
``lse``, ``dq``, ``dk`` and ``dv`` are bitwise identical run to run for the same inputs, context options, ``W``,
GPU architecture, package version and PyTorch build, provided ``attn_forward`` itself repeats bit for bit (the
merge and every backward call read its ``out`` and ``lse``; the PyTorch cuDNN helper's repeatability is the
installed cuDNN's).  The bits do not depend on ``overlap``, ``rs_inflight``, ``regather_depth``, the form
(autograd or explicit) or a checkpoint recompute; ``kv_backward`` sets the order of the ``dq`` sum, so its two
values can differ in the last bits of ``dq``.  The bits may change between package versions and are not promised
equal to the single-rank module's, across ``W``, layouts or piece counts.  Each rank's partial ``dk`` / ``dv``
carries one BF16 rounding for a call over gathered keys (the single-rank backward returns BF16); the diagonals'
``dk`` / ``dv`` stay FP32 (``dkv_fp32=True``) until the sum.  ``split="heads"`` has no reduction and no sum: each
output element is one call's (one ``attn_forward`` call, or one single-rank backward call on ``[1, S, H / W, D]``),
moved by exact copies and all-to-alls only, so its bits repeat under the same conditions and do not depend on
``overlap``, the form or a checkpoint recompute (they are not promised equal to ``split="keys"``'s); its ``dk`` /
``dv`` are the single-rank backward's BF16 outputs (FP32 ``k`` / ``v`` get them widened exactly; ``dkv_fp32`` is
not used).  Under ``torch.use_deterministic_algorithms(True)`` no entry raises or warns.  On CUDA the route's
buffers (the gathered pieces, the all-to-all buffers, the reduced rows and the outputs) are uninitialized memory that
the route writes in full before it reads it, not ``torch.empty`` results, so that mode does not fill them.

Ordering.  The start creates the autograd node that waits the reduction (its backward; ``split="heads"``: the
``dk`` / ``dv`` exchanges); the attention node issues the reduction in its backward.  Autograd runs the ready node
created last first, so the query path's backward (created after the start) runs between the reduction's issue and its
wait.  Create the key / value path and the start before the query path; the attention entry warns once when ``q`` (or
an ``overlap_with`` tensor) was created before the start.  This is PyTorch engine behavior; the explicit entries
(``..._gather_start``, ``..._forward``, ``..._backward_start``, ``..._backward_finish``) let a framework place its
own work instead.  They run the same calls and collectives.

Collectives.  Every rank of the group must make the same calls with the same context options: the all-gathers
(``2 * halves * B * P`` per start, ``halves`` 2 for zigzag), the re-gathers of ``kv_backward="regather"`` and one
reduction per piece and batch element.  ``split="heads"``: all-to-alls of equal blocks, ``k`` and ``v`` per start,
``q`` then ``lse`` and ``out`` per attention forward, ``dout`` then ``dq`` then ``dk`` and ``dv`` per attention
backward (``cake_fmha_det_train_kcp_comm_bytes`` counts them).  ``requires_grad`` of ``k`` / ``v`` must agree on
every rank (the reductions, or the ``dk`` / ``dv`` exchanges, run only when the keys or values need a gradient and the
backward runs the start node: a backward that skips it, such as ``torch.autograd.grad(out, q)``, issues none).
``debug_sequence=True`` compares a signature across the ranks (one host sync per start and backward).  A dedicated
group for the context-parallel ranks is recommended: the collectives of one group run in issue order on its one NCCL
stream.  ``TORCH_NCCL_BLOCKING_WAIT=1`` turns every wait into a host wait.

Checkpointing.  One ``torch.utils.checkpoint`` region (non-reentrant or reentrant) over both the start and the
attention call is supported: the recompute gathers (``split="heads"``: exchanges) again on every rank in the same
order.  Use ``kv_backward="keep"`` there (``"regather"`` gathers twice and warns once; ``split="heads"`` always
keeps).  A region that holds the attention call but not the start raises a ``RuntimeError`` naming the supported
forms.  A region that holds the start but not the attention call (for example the key / value path and the start)
is not refused, but its recompute issues the start's ``2 * halves * B * P`` all-gathers (``split="heads"``: its
all-to-alls) again and nothing reads them: the collectives stay matched across the ranks, the traffic and the
buffers are wasted.  Keep the start out of such a region.  CUDA-graph capture raises ``NotImplementedError``.  The
entries are excluded from ``torch.compile`` (``torch.compiler.disable``).

Limits: ``k``, ``v``, ``q`` ``[B, T, H, D]`` with the same ``H`` (no grouped heads), ``D`` 64 or 128, ``T`` a
multiple of 128 (256 for zigzag), every call within the single-rank package's ``H * max(Sq, Skv) * D < 2^31``
(each call is one batch element; the piece count keeps the calls inside it).  ``split="heads"`` needs ``H``
divisible by ``W``; each call is ``[1, W T, H / W, D]``, inside the bound by ``T * H * D < 2^31``.  ``q`` and
``dout`` are BF16; ``k`` and ``v`` are BF16 or FP32 (sent as BF16; the gradients come back in their dtype).

A thin wrapper: the plan lives in ``cake_pplx._backends.cake_fmha_det_train_kcp.cake_kcp_plan`` and the engine
in ``.cake_kcp``, imported on first use; this module forwards every argument.  No environment variable is read.
"""

from __future__ import annotations

import functools
from types import ModuleType
from typing import Any, Callable, Optional

import torch

from ._cake_pplx_api_fmha import cake_api


@functools.cache
def _plan() -> ModuleType:
    # The host plan, imported on first use.
    from ._backends.cake_fmha_det_train_kcp import cake_kcp_plan  # noqa: PLC0415

    return cake_kcp_plan


@functools.cache
def _engine() -> ModuleType:
    # The engine (torch.distributed, the single-rank package), imported on first use.
    from ._backends.cake_fmha_det_train_kcp import cake_kcp  # noqa: PLC0415

    return cake_kcp


@cake_api
def cake_fmha_det_train_kcp_build_context(
    group: Any,
    rank: int,
    device: Any,
    *,
    tokens_per_rank: int,
    heads: int,
    head_dim: int,
    layout: str,
    batch: int = 1,
    causal: bool = True,
    split: str = "keys",
    pieces: Optional[int] = None,
    kv_backward: Optional[str] = None,
    dkv_reduce: str = "all_to_all",
    rs_inflight: Optional[int] = 1,
    regather_depth: int = 2,
    overlap: bool = True,
    debug_sequence: bool = False,
    debug_order: bool = False,
    _kcp_test_knobs: Optional[dict[str, Any]] = None,
) -> Any:
    r"""This rank's KCP context: the group, the geometry, the options and the plan of its calls (``split="keys"``)
    or its head split (``split="heads"``).  Host work only (it reads the group's size and rank); every check runs
    here, before any collective.

    Parameters
    ----------
    group
        The ``torch.distributed`` process group of the context-parallel ranks (NCCL for CUDA operands).
    rank : int
        This process's rank in ``group``; must equal ``dist.get_rank(group)``.
    device
        The CUDA device of this rank's operands.
    tokens_per_rank : int
        ``T``, the same on every rank: a multiple of 128 (``"contiguous"``) or 256 (``"zigzag"``), with
        ``T * heads * head_dim < 2^31``.
    heads, head_dim : int
        ``H`` (at most 65535) and ``D`` (64 or 128) of ``q``, ``k`` and ``v``.
    layout : str
        ``"contiguous"`` or ``"zigzag"`` (no default).
    batch : int
        ``B``, the sequences per call (each split over the ranks alike); every per-sequence buffer is contiguous.
    causal : bool
        ``True`` (default): each query sees the keys at positions up to its own; ``False``: every key.
    split : str
        ``"keys"`` (default): the key split, every rank all-gathers the keys and values in pieces and attends its own
        queries.  ``"heads"``: the head split, all-to-alls give every rank ``H / W`` heads of the whole sequence and
        one call per batch element runs on them (see "Head split").  ``"heads"`` needs ``heads`` divisible by the
        group size (``ValueError`` naming ``split='keys'`` otherwise) and leaves ``pieces``, ``dkv_reduce``,
        ``rs_inflight`` and ``regather_depth`` at their defaults (another value raises ``ValueError``).
    pieces : int, optional
        ``split="keys"`` only.  ``P``, the pieces of each half's rows (``T``, or ``T / 2`` for zigzag).  Valid ``P``
        divide those rows into pieces of a multiple of 128 rows and keep every call of every rank within
        ``H * max(Sq, Skv) * D < 2^31``.  Default: the smallest valid ``P`` that is at least 4, else the largest valid
        ``P``.  An invalid ``P`` or a geometry without one raises ``ValueError`` naming the least ``P`` the ``2^31``
        rule needs.
    kv_backward : str, optional
        ``None`` (default): ``"regather"`` for ``split="keys"``, ``"keep"`` for ``split="heads"``.  ``"regather"``
        (``split="keys"`` only; ``split="heads"`` raises ``ValueError``): the gathered pieces are freed after the
        forward and gathered again in the backward, ``regather_depth`` pieces ahead (each freed after its calls).
        ``"keep"``: the gathered pieces (``split="heads"``: the exchanged keys and values) are kept from the forward
        to the backward (``save_for_backward``); use it inside checkpointed regions.  The context holds the resolved
        value.
    dkv_reduce : str
        ``split="keys"`` only.  ``"all_to_all"`` (default and the only value): the written BF16 blocks only, summed by
        the receiver in FP32 in a fixed order, piece by piece (on a side stream with ``overlap=True`` on CUDA, else on
        the current stream at the wait).  ``"reduce_scatter"`` (an NCCL sum, whose order NCCL does not fix) and every
        other value raise ``ValueError``; ``cake_pplx.cake_fmha_nondet_train_kcp`` has the reduce-scatter.
    rs_inflight : int or None
        ``split="keys"`` only.  The pieces whose reductions may still run while a piece's backward runs: at the start
        of piece ``p`` the reductions of the pieces before ``p - rs_inflight`` are waited and their buffers freed.
        ``None``: no bound.
    regather_depth : int
        ``split="keys"`` only.  With ``"regather"``: the re-gathers in flight (the first ``regather_depth`` pieces
        are issued at the backward's start, then one more at the start of each later piece).
    overlap : bool
        ``True`` (default): the schedule above.  ``False``: the same calls and collectives, each wait right after
        its issue (no overlap; a per-shape fallback and a timing reference).
    debug_sequence : bool
        Compare the collective-sequence signature across the ranks at every start and backward (one host sync).
    debug_order : bool
        Register node pre-hooks that record the query-path nodes (``q``'s and ``overlap_with``'s ancestors that are
        not ancestors of the start) that run after the start node in the backward; the names are appended to
        ``ctx.order_reports`` (one list per attention call; it grows with every call: clear it as needed) and the
        first one is warned.  The hooks of a call are removed when the backward call that ran its start node ends.
    _kcp_test_knobs : dict, optional
        Private test hooks (``"attn_backward"``, ``"allow_cpu"``, ``"marks"``, ``"head_groups"``); not part of the
        API.

    Returns
    -------
    ``CakeFMHADetKcpContext``: the argument of every KCP entry point; reusable for every call of this geometry.
    """
    return _plan().cake_fmha_det_train_kcp_build_context(
        group,
        rank,
        device,
        tokens_per_rank=tokens_per_rank,
        heads=heads,
        head_dim=head_dim,
        layout=layout,
        batch=batch,
        causal=causal,
        split=split,
        pieces=pieces,
        kv_backward=kv_backward,
        dkv_reduce=dkv_reduce,
        rs_inflight=rs_inflight,
        regather_depth=regather_depth,
        overlap=overlap,
        debug_sequence=debug_sequence,
        debug_order=debug_order,
        _kcp_test_knobs=_kcp_test_knobs,
    )


@cake_api
def cake_fmha_det_train_kcp_local_positions(ctx: Any) -> torch.Tensor:
    """int64 ``[T]`` global positions of this rank's tokens in their local order (for RoPE), on the context's
    device: ``[r T, (r + 1) T)`` for ``"contiguous"``; chunk ``r`` then chunk ``2 W - 1 - r`` for ``"zigzag"``."""
    return _plan().cake_fmha_det_train_kcp_local_positions(ctx)


@cake_api
def cake_fmha_det_train_kcp_pieces(ctx: Any) -> int:
    """The context's piece count ``P`` (1 for ``split="heads"``)."""
    return _plan().cake_fmha_det_train_kcp_pieces(ctx)


@cake_api
def cake_fmha_det_train_kcp_start(k: torch.Tensor, v: torch.Tensor, ctx: Any) -> Any:
    r"""The autograd start: issue the all-gathers (``split="heads"``: the all-to-alls) of this rank's keys and
    values and return the handle that one :func:`cake_fmha_det_kcp` call consumes.

    Parameters
    ----------
    k, v : torch.Tensor
        ``[B, T, H, D]`` BF16 or FP32 (post-RoPE keys), this rank's tokens in the layout's local order, on the
        context's device, any strides.  FP32 is sent as BF16; the gradients come back in each input's dtype (FP32:
        the reduced FP32 rows unrounded; ``split="heads"``: the single-rank BF16 gradients widened exactly).  Do not
        modify them before the backward has finished.
    ctx : CakeFMHADetKcpContext
        From :func:`cake_fmha_det_train_kcp_build_context`.

    Returns
    -------
    ``CakeFMHADetKcpHandle``: its 0-element ``token`` is the start node's only output.  The node's backward
    waits the attention backward's reductions (``split="heads"``: the ``dk`` / ``dv`` exchanges) and returns ``dk``,
    ``dv``.  Raises ``ValueError`` for a malformed operand, ``NotImplementedError`` inside a CUDA-graph capture and
    the single-rank backward's ``RuntimeError`` on a device it has no build for, all before any collective.
    """
    return _engine().cake_fmha_det_train_kcp_start(k, v, ctx)


@cake_api
def cake_fmha_det_kcp(
    q: torch.Tensor,
    kv: Any,
    *,
    attn_forward: Callable[..., Any],
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    overlap_with: tuple[torch.Tensor, ...] = (),
) -> Any:
    r"""Autograd context-parallel attention of this rank's queries over the gathered keys and values.

    Forward: the local diagonal call(s) first, then per piece: wait its gathers (a stream wait right before the
    piece's calls), run its calls; then the fixed-order FP32 merge.  Backward: per piece the single-rank backward
    calls and the piece's ``dK`` / ``dV`` reduction, and the diagonal(s) (``kv_backward="regather"``: first, under
    the first re-gathers; ``"keep"``: last, under the last reductions); the start node waits the reductions.

    ``split="heads"``: forward: exchange ``q``, wait the start's exchanges, one call per batch element over the whole
    sequence for this rank's heads, exchange ``out`` and ``lse`` back.  Backward: exchange ``dout``, one single-rank
    backward per batch element, exchange ``dq`` back, issue the ``dk`` / ``dv`` exchanges; the start node waits them.

    Parameters
    ----------
    q : torch.Tensor
        BF16 ``[B, T, H, D]`` (post-RoPE), this rank's tokens in the layout's local order.
    kv : CakeFMHADetKcpHandle
        From :func:`cake_fmha_det_train_kcp_start` on the same stream, not consumed yet.
    attn_forward : callable
        ``(q, k, v, *, causal, softmax_scale) -> (out, lse)`` on ``[1, S, H, D]`` operands (``H`` the call's head
        count: ``H``, or ``H / W`` with ``split="heads"``): ``out`` BF16 ``[1, Sq, H, D]`` (any strides), ``lse``
        FP32 ``[1, H, Sq]`` (natural log).  ``causal=True`` calls are squares.  Required; not a Cake kernel (for
        example :func:`cake_fmha_det_train_kcp_torch_cudnn_forward`).
    softmax_scale : float, optional
        Default ``D ** -0.5``; must be finite.
    return_lse : bool
        Also return the merged FP32 ``lse`` ``[B, H, T]`` (no gradient flows through it).
    overlap_with : tuple of torch.Tensor
        Further tensors whose backward should run under the reduction (a gate projection, for example): the
        creation-order warning and ``debug_order`` check them too.

    Returns
    -------
    BF16 ``out`` ``[B, T, H, D]`` (contiguous), or ``(out, lse)``.  A consumed handle raises ``RuntimeError``; a
    handle of another stream or a malformed ``q`` raises ``ValueError``; a malformed ``attn_forward`` result
    raises ``ValueError`` (after the gathers, or the start's and ``q``'s exchanges, were issued: the same on every
    rank for the same callable).
    """
    return _engine().cake_fmha_det_kcp(
        q,
        kv,
        attn_forward=attn_forward,
        softmax_scale=softmax_scale,
        return_lse=return_lse,
        overlap_with=overlap_with,
    )


@cake_api
def cake_fmha_det_train_kcp_gather_start(k: torch.Tensor, v: torch.Tensor, ctx: Any) -> Any:
    """Explicit (non-autograd) start: as :func:`cake_fmha_det_train_kcp_start` without the autograd node.  The
    handle is consumed by :func:`cake_fmha_det_train_kcp_forward` only."""
    return _engine().cake_fmha_det_train_kcp_gather_start(k, v, ctx)


@cake_api
def cake_fmha_det_train_kcp_forward(
    q: torch.Tensor,
    kv: Any,
    *,
    attn_forward: Callable[..., Any],
    softmax_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Explicit forward: the calls and the merge (``split="heads"``: the exchanges and the calls) of
    :func:`cake_fmha_det_kcp` on a handle of :func:`cake_fmha_det_train_kcp_gather_start`.  Returns
    ``(out, lse, saved)``: BF16 ``out [B, T, H, D]``, FP32 ``lse [B, H, T]`` and the ``CakeFMHADetKcpSaved`` that
    one :func:`cake_fmha_det_train_kcp_backward_start` consumes."""
    return _engine().cake_fmha_det_train_kcp_forward(q, kv, attn_forward=attn_forward, softmax_scale=softmax_scale)


@cake_api
def cake_fmha_det_train_kcp_backward_start(dout: torch.Tensor, saved: Any) -> tuple[torch.Tensor, Any]:
    """Explicit backward up to the reductions: the backward calls, the per-piece ``dK`` / ``dV`` reductions
    (issued, not waited) and the diagonals (``split="heads"``: the ``dout`` and ``dq`` exchanges, the calls and the
    ``dk`` / ``dv`` exchanges, issued, not waited).  ``dout`` is BF16 ``[B, T, H, D]``.  Returns ``(dq, pending)``:
    BF16 ``dq`` and the ``CakeFMHADetKcpPending`` that :func:`cake_fmha_det_train_kcp_backward_finish` waits.  Run it
    on the stream of the forward (another stream raises ``ValueError``, before any collective)."""
    return _engine().cake_fmha_det_train_kcp_backward_start(dout, saved)


@cake_api
def cake_fmha_det_train_kcp_backward_finish(
    pending: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit finish: wait the reductions of ``pending`` (stream waits) and return this rank's FP32 ``(dk, dv)``
    ``[B, T, H, D]``: the reduced rows plus the local diagonal's gradients (``split="heads"``: the exchanged
    single-rank gradients, widened exactly).  A pending is finished once, on the stream of the backward start
    (another stream raises ``ValueError``)."""
    return _engine().cake_fmha_det_train_kcp_backward_finish(pending)


@cake_api
def cake_fmha_det_train_kcp_workspace_bytes(ctx: Any) -> dict[str, int]:
    """Device bytes of the route's own buffers on this rank for one call, by item (gathered pieces in the forward
    and the backward, forward partials, the merge's FP32 block accumulator, saved set, the BF16 copies of FP32
    ``k`` / ``v``, reduction buffers per piece and in flight, reduced rows, FP32 ``dq`` sum, diagonal gradients) with
    ``forward_peak`` and ``backward_peak`` (``bf16_kv_copies`` is not in the peaks: add it for FP32 ``k`` / ``v``).
    ``split="heads"`` has its own items: ``exchanged`` (one exchanged tensor), ``start``, ``saved``,
    ``bf16_kv_copies`` (0), ``forward_peak`` and ``backward_peak`` (an estimate).  The caller's tensors, the
    ``attn_forward`` transients and the single-rank backward's per-call workspace are not counted."""
    return _plan().cake_fmha_det_train_kcp_workspace_bytes(ctx)


@cake_api
def cake_fmha_det_train_kcp_comm_bytes(ctx: Any) -> dict[str, dict[str, Any]]:
    """Payload bytes this rank sends and receives in one training step, per collective kind (``"all_gather"``,
    ``"regather"``, ``"reduction"``; ``split="heads"``: ``"kv"``, ``"query"``, ``"output"``, ``"grad_out"``,
    ``"dq"``, ``"dkv"``, each an ``"all_to_all"``), with the number of calls; payload, not the wire bytes of NCCL's
    algorithm."""
    return _plan().cake_fmha_det_train_kcp_comm_bytes(ctx)


@cake_api
def cake_fmha_det_train_kcp_torch_cudnn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    softmax_scale: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""An ``attn_forward`` that is not a Cake kernel: PyTorch's private op
    ``torch.ops.aten._scaled_dot_product_cudnn_attention`` (cuDNN SDPA, ``compute_log_sumexp=True``, no dropout).

    ``q`` ``[B, Sq, H, D]``, ``k`` / ``v`` ``[B, Skv, H, D]`` BF16 go in as ``[B, H, S, D]`` views.  Returns
    ``(out, lse)``: ``out`` ``[B, Sq, H, D]`` in the layout cuDNN writes (the route makes the merged ``out``
    contiguous itself), ``lse`` FP32 ``[B, H, Sq]`` (natural log).  The op's causal mask is top-left, so
    ``causal=True`` needs ``Sq == Skv`` (``ValueError`` otherwise); the route makes only such causal calls.  Private
    PyTorch API: its arguments, layouts and architecture support follow the installed PyTorch and cuDNN, with no
    compatibility promise.
    """
    return _engine().cake_fmha_det_train_kcp_torch_cudnn_forward(q, k, v, causal=causal, softmax_scale=softmax_scale)


# The types of the route, resolved on first access so that importing this module imports neither the engine
# (torch.distributed, the single-rank package) nor the plan: public name -> the submodule that defines it.
_LAZY_TYPES = {
    "CakeFMHADetKcpContext": "cake_kcp_plan",
    "CakeFMHADetKcpHandle": "cake_kcp",
    "CakeFMHADetKcpPending": "cake_kcp",
    "CakeFMHADetKcpSaved": "cake_kcp",
}


def __getattr__(name: str) -> Any:
    submodule = _LAZY_TYPES.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module  # noqa: PLC0415

    return getattr(
        import_module(f"._backends.cake_fmha_det_train_kcp.{submodule}", __package__),
        name,
    )


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_TYPES))


__all__ = [
    "CakeFMHADetKcpContext",  # noqa: F822 - resolved by __getattr__
    "CakeFMHADetKcpHandle",  # noqa: F822
    "CakeFMHADetKcpPending",  # noqa: F822
    "CakeFMHADetKcpSaved",  # noqa: F822
    "cake_fmha_det_kcp",
    "cake_fmha_det_train_kcp_backward_finish",
    "cake_fmha_det_train_kcp_backward_start",
    "cake_fmha_det_train_kcp_build_context",
    "cake_fmha_det_train_kcp_comm_bytes",
    "cake_fmha_det_train_kcp_forward",
    "cake_fmha_det_train_kcp_gather_start",
    "cake_fmha_det_train_kcp_local_positions",
    "cake_fmha_det_train_kcp_pieces",
    "cake_fmha_det_train_kcp_start",
    "cake_fmha_det_train_kcp_torch_cudnn_forward",
    "cake_fmha_det_train_kcp_workspace_bytes",
]
