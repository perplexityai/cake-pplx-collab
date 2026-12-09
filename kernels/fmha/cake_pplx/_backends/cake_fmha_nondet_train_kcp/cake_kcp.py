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

The engine of the non-deterministic dense multi-head attention KCP route: the all-gathers of the key / value
pieces, the forward calls and their merge, the backward calls of the single-rank package, the ``dK`` / ``dV``
reductions, and the two autograd Functions over them.

Schedule (one rank, ``P`` pieces; every collective is ``async_op=True`` on the context's group, every wait is a
stream wait on the current stream, the host never blocks on a NCCL group):

* start: per piece ``p``, per batch element, per half: the all-gathers of ``K`` and ``V`` (piece order).
* attention forward: the diagonals first (local keys, no wait); then per piece: wait the half a call needs right
  before the call, run the piece's calls, wait every gather of the piece; then (``"regather"``: with the gathered
  pieces freed) the fixed-order FP32 merge (``logaddexp`` chain, then ``sum exp(lse_x - lse) * out_x``) and one
  BF16 rounding.
* attention backward: ``kv_backward="regather"`` issues the re-gathers of the first ``regather_depth`` pieces,
  runs the diagonals (local keys) under them, then issues one more re-gather at the start of each later piece (each
  re-gathered piece is freed after its calls).  Per piece: wait the reductions older than ``rs_inflight`` pieces,
  run the piece's backward calls with the global ``out`` / ``lse`` (an exact key split), place their BF16 ``dk`` /
  ``dv`` in the send buffer and issue the piece's reduction (per batch element right after its calls).
  ``kv_backward="keep"`` runs the diagonals after the pieces (under the last reductions).  ``dq`` is the FP32 sum of
  the calls' BF16 ``dq`` in call order (``"keep"``: pieces, then diagonals, the merge order; ``"regather"``: the
  diagonals, then the pieces), rounded once.
* start backward: wait every reduction, then add the diagonals' FP32 ``dk`` / ``dv`` (the single-rank backward's
  ``dkv_fp32=True`` calls) to the reduced FP32 rows (one rounding to the gradient dtype).

``dkv_reduce="reduce_scatter"`` widens the partials into an FP32 send buffer ``[W, kinds, b, H * D]`` (destination
major, the kinds interleaved per destination: ``[dK_A | dV_A | dK_B | dV_B]``), with the rows no call wrote zeroed,
and NCCL sums it.  ``"all_to_all"`` sends only the written BF16 blocks (variable splits) and sums the received
blocks per kind in FP32 in a fixed order: one ``torch.sum`` over each run of sources with the same block layout
(PyTorch's reduction order inside it), the runs added in source-rank order.  With ``overlap=True`` on CUDA the sums
run on a side stream and the pending object holds every buffer until the current stream has waited it; otherwise
they run on the current stream at the wait.

Head split (``split="heads"``: ``Hl = H / W`` heads per rank in ``G`` groups of ``Hg``; no pieces, no merge, no
reduction; every collective is an ``all_to_all_single`` of equal blocks, one per tensor and head group):

* start: pack ``K`` and ``V`` (one copy each into ``[G, W, halves, B, n, Hg, D]``, the FP32 -> BF16 cast fused) and
  issue the all-to-alls (``K_0 V_0 K_1 V_1 ...``); this rank then holds its heads over the whole sequence
  ``S = W T``.  When call order needs a copy (a batch above 1, or position order for zigzag and causal), the copy
  runs on the side stream with ``overlap=True`` on CUDA (under the caller's query path; one event per group),
  otherwise at the wait.
* attention forward: pack ``q`` and issue its all-to-alls; per group wait ``K`` / ``V`` and ``q``, run one
  ``attn_forward`` per batch element on ``[1, S, Hg, D]`` (a square, ``causal=ctx.causal``), pack ``lse`` and
  ``out`` and issue their all-to-alls back; then wait them and unpack into ``out [B, T, H, D]`` and
  ``lse [B, H, T]``.  The ``q`` and the output exchanges are exposed.
* attention backward: pack ``dout`` and issue its all-to-alls (exposed); per group wait it, run one single-rank
  backward per batch element (BF16 ``dk`` / ``dv``; no ``dkv_fp32``), pack ``dq`` and issue its all-to-all; after
  the last group issue every ``dK`` / ``dV`` all-to-all (no ``dq`` exchange waits behind them on the group's
  stream), unpack them on the side stream into ``dk`` / ``dv`` in the gradient dtypes (``overlap=True`` on CUDA;
  one event), then wait the ``dq`` exchanges and unpack ``dq``.
* start backward: wait the ``dK`` / ``dV`` exchanges (the event, or the Works and the unpack).

Every copy is a ``copy_`` over views (no arithmetic); with a batch of 1 in the order of arrival the receive buffers
are used in place and the saved ``out`` and the calls' ``dq``, ``dk`` and ``dv`` are sent in place.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from . import _single_rank
from .cake_kcp_plan import CakeFMHANondetKcpContext, runs

_BF16 = torch.bfloat16
_FP32 = torch.float32
# warnings issued once per process, by key
_WARNED: set[str] = set()
# one side stream per device for the all-to-all sums and the head split's reorders and unpacks
_SIDE_STREAMS: dict[torch.device, Any] = {}
# the most autograd nodes the debug_order walk visits per side
_ORDER_WALK_LIMIT = 100_000
# the deterministic module the alert names
_DET_MODULE = "cake_pplx.cake_fmha_det_train_kcp"

__all__ = [
    "CakeFMHANondetKcpAttentionFunction",
    "CakeFMHANondetKcpHandle",
    "CakeFMHANondetKcpPending",
    "CakeFMHANondetKcpSaved",
    "CakeFMHANondetKcpStartFunction",
    "cake_fmha_nondet_kcp",
    "cake_fmha_nondet_train_kcp_backward_finish",
    "cake_fmha_nondet_train_kcp_backward_start",
    "cake_fmha_nondet_train_kcp_forward",
    "cake_fmha_nondet_train_kcp_gather_start",
    "cake_fmha_nondet_train_kcp_start",
    "cake_fmha_nondet_train_kcp_torch_cudnn_forward",
]


# ----------------------------------------------------------------------------------------------------------------
# Objects


class _GatherState:
    """What a start leaves for the attention entry: the local BF16 ``K`` / ``V``, the gathered pieces
    (``gathered[p][e][half] = (K, V)``, each ``[W * b, H, D]``), their Works (``works[p][e][half]``, a tuple of
    Works, empty once waited), the stream of the start, the pending object and the gradient dtypes."""

    __slots__ = ("k", "v", "gathered", "works", "stream", "pending", "kv_dtypes")

    def __init__(self, k, v, gathered, works, stream, pending, kv_dtypes) -> None:
        self.k, self.v, self.gathered, self.works = k, v, gathered, works
        self.stream, self.pending, self.kv_dtypes = stream, pending, kv_dtypes


class _HeadsState:
    """What a head-split start leaves for the attention entry: ``K`` / ``V`` in call order (``kv_full``, each
    ``[G, B, S, Hg, D]``), per group what the forward waits before its calls (``ready[g]``: a tuple of Works, the
    side stream's event after the reorder, or ``()``), the receive buffers whose reorder the forward runs after the
    Works (``recv``; a host group with a reorder, else ``None``), the stream of the start, the pending object and the
    gradient dtypes."""

    __slots__ = ("kv_full", "recv", "ready", "stream", "pending", "kv_dtypes")

    def __init__(self, kv_full, recv, ready, stream, pending, kv_dtypes) -> None:
        self.kv_full, self.recv, self.ready = kv_full, recv, ready
        self.stream, self.pending, self.kv_dtypes = stream, pending, kv_dtypes


class CakeFMHANondetKcpHandle:
    """The result of a start: the context, the 0-element ``token`` (the autograd edge of
    :func:`cake_fmha_nondet_train_kcp_start`; ``None`` for :func:`cake_fmha_nondet_train_kcp_gather_start`) and the
    gathers (``split="heads"``: the all-to-alls) in flight.  Exactly one attention call consumes it; it then holds no
    buffer.  A second use raises."""

    __slots__ = ("context", "token", "autograd", "_state")

    def __init__(
        self,
        context: CakeFMHANondetKcpContext,
        token: Optional[torch.Tensor],
        state,
        autograd: bool,
    ):
        self.context = context
        self.token = token
        self.autograd = autograd
        self._state = state

    @property
    def consumed(self) -> bool:
        return self._state is None

    @property
    def stream(self) -> Any:
        return None if self._state is None else self._state.stream

    def _take(self) -> _GatherState | _HeadsState:
        state, self._state = self._state, None
        return state

    def __repr__(self) -> str:
        return f"CakeFMHANondetKcpHandle(autograd={self.autograd}, consumed={self.consumed}, rank={self.context.rank})"


class CakeFMHANondetKcpPending:
    """The reduction state of one attention call between its backward and the start's backward (the mailbox): the
    reduction Works, the send / receive buffers, the FP32 reduced rows of this rank and the diagonals' ``dk`` /
    ``dv`` (``split="heads"``: one entry with the ``dK`` / ``dV`` exchanges and ``dkv``, the ``dk`` / ``dv`` they
    are unpacked into).  The autograd form keeps it on the two nodes' contexts; the explicit form returns it from
    :func:`cake_fmha_nondet_train_kcp_backward_start`.  Cleared by the finish."""

    def __init__(
        self,
        context: CakeFMHANondetKcpContext,
        kv_dtypes: tuple[torch.dtype, torch.dtype],
    ) -> None:
        self.context = context
        self.kv_dtypes = kv_dtypes
        self.own: Optional[list[torch.Tensor]] = None  # per batch element: FP32 [P, kinds, b, H * D]
        self.entries: dict[int, list[dict[str, Any]]] = {}  # piece -> one entry per batch element
        self.diagonal: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}  # (element, half) -> dk, dv
        self.dkv: Optional[tuple[torch.Tensor, torch.Tensor]] = None  # split="heads": dk, dv [B, T, H, D]
        self.stream: Any = None  # the current stream of the attention backward (CUDA)
        self.issued = False
        self.finished = False

    def __repr__(self) -> str:
        return f"CakeFMHANondetKcpPending(issued={self.issued}, finished={self.finished}, rank={self.context.rank})"


class CakeFMHANondetKcpSaved:
    """What the backward reads: the contiguous BF16 ``q``, the merged ``out`` (BF16) and ``lse`` (FP32), the local
    BF16 ``K`` / ``V``, the gathered pieces (``kv_backward="keep"``; ``None`` for ``"regather"``), the softmax scale
    and the pending object (``split="heads"``: the exchanged ``q``, ``K``, ``V`` and the call outputs ``out``,
    ``[G, B, S, Hg, D]``, and ``lse``, ``[G, B, Hg, S]``, in call order; no gathered pieces).  The explicit form
    returns it from :func:`cake_fmha_nondet_train_kcp_forward`; one :func:`cake_fmha_nondet_train_kcp_backward_start`
    consumes it."""

    def __init__(self, context, q, out, lse, k, v, gathered, scale, pending, kv_dtypes) -> None:
        self.context = context
        self.q, self.out, self.lse, self.k, self.v = q, out, lse, k, v
        self.gathered = gathered
        self.scale = scale
        self.pending = pending
        self.kv_dtypes = kv_dtypes
        self.stream: Any = None  # the current stream of the forward (CUDA; set by the forward)
        self.consumed = False

    def tensors(self) -> list[torch.Tensor]:
        flat = [self.q, self.out, self.lse, self.k, self.v]
        if self.gathered is not None:
            for piece in self.gathered:
                for element in piece:
                    for kbuf, vbuf in element:
                        flat += [kbuf, vbuf]
        return flat

    @classmethod
    def from_tensors(cls, context, tensors, scale, pending, kv_dtypes) -> "CakeFMHANondetKcpSaved":
        q, out, lse, k, v, *rest = tensors
        gathered = None
        if rest:
            it = iter(rest)
            gathered = [
                [[(next(it), next(it)) for _ in range(context.halves)] for _ in range(context.batch)]
                for _ in range(context.pieces)
            ]
        return cls(context, q, out, lse, k, v, gathered, scale, pending, kv_dtypes)

    def _release(self) -> None:
        self.q = self.out = self.lse = self.k = self.v = None
        self.gathered = None
        self.pending = None
        self.consumed = True

    def __repr__(self) -> str:
        return f"CakeFMHANondetKcpSaved(consumed={self.consumed}, rank={self.context.rank})"


# ----------------------------------------------------------------------------------------------------------------
# Helpers


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, UserWarning, stacklevel=3)


def _cuda(ctx: CakeFMHANondetKcpContext) -> bool:
    return ctx.device.type == "cuda"


def _current_stream(ctx: CakeFMHANondetKcpContext) -> Any:
    return torch.cuda.current_stream(ctx.device) if _cuda(ctx) else None


def _side_stream(device: torch.device) -> Any:
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _SIDE_STREAMS[device] = stream
    return stream


def _mark(ctx: CakeFMHANondetKcpContext, name: str) -> None:
    if ctx.marks is not None:
        ctx.marks(name)


def _check_context(ctx: Any) -> CakeFMHANondetKcpContext:
    if not isinstance(ctx, CakeFMHANondetKcpContext):
        raise ValueError(
            f"ctx must be a CakeFMHANondetKcpContext from cake_fmha_nondet_train_kcp_build_context, got {type(ctx)}"
        )
    return ctx


def _refuse_capture(ctx: CakeFMHANondetKcpContext, entry: str) -> None:
    if _cuda(ctx) and torch.cuda.is_current_stream_capturing():
        raise NotImplementedError(
            f"{entry}: CUDA-graph capture is not supported (the KCP collectives and their waits are not captured)"
        )


def _same_stream(ctx: CakeFMHANondetKcpContext, stream: Any, entry: str, origin: str) -> None:
    """``ValueError`` when the current stream is not ``stream``, the stream of ``origin`` (CUDA only): its buffers were
    made and are freed on that stream, so another stream would read them unordered."""
    if _cuda(ctx) and stream is not None and torch.cuda.current_stream(ctx.device) != stream:
        raise ValueError(f"{entry}: the current stream differs from the stream of {origin}")


def _recomputing() -> bool:
    """True inside a backward graph task: the forward is a checkpoint recompute."""
    current = getattr(torch._C, "_current_graph_task_id", None)
    return current is not None and current() != -1


def _will_run(node: Any) -> bool:
    """Whether the running backward will execute autograd node ``node`` (True when PyTorch cannot tell)."""
    will = getattr(torch._C, "_will_engine_execute_node", None)
    if node is None or will is None:
        return node is not None
    try:
        return bool(will(node))
    except RuntimeError:
        return True


def _alert_nondeterministic(entry: str) -> None:
    """PyTorch's alert for an operation without a deterministic implementation, raised before any collective of
    the backward: a ``RuntimeError``, or one ``UserWarning`` under ``warn_only=True``; nothing otherwise.  The
    message names the deterministic module, :data:`_DET_MODULE`."""
    if not torch.are_deterministic_algorithms_enabled():
        return
    if torch.is_deterministic_algorithms_warn_only_enabled():
        warnings.warn(
            f"{entry} does not have a deterministic implementation, but you set "
            f"'torch.use_deterministic_algorithms(True, warn_only=True)'; {_DET_MODULE} is the deterministic module",
            UserWarning,
            stacklevel=3,
        )
        return
    raise RuntimeError(
        f"{entry} does not have a deterministic implementation, but you set "
        f"'torch.use_deterministic_algorithms(True)'; {_DET_MODULE} is the deterministic module, or use the "
        "'warn_only=True' option if that is acceptable for your application"
    )


def _check_sequence(ctx: CakeFMHANondetKcpContext, tag: str, extra: tuple[Any, ...]) -> None:
    """``debug_sequence``: every rank's collective-sequence signature, compared on every rank (one host sync)."""
    mine = (tag, ctx.signature(), extra)
    seen: list[Any] = [None] * ctx.world
    dist.all_gather_object(seen, mine, group=ctx.group)
    if any(s != seen[0] for s in seen):
        raise RuntimeError(f"{tag}: the ranks of the group disagree on the KCP collective sequence: {seen}")


def _shape(ctx: CakeFMHANondetKcpContext) -> tuple[int, int, int, int]:
    return (ctx.batch, ctx.tokens_per_rank, ctx.heads, ctx.head_dim)


def _check_tensor(name: str, t: Any, ctx: CakeFMHANondetKcpContext, dtypes: tuple[torch.dtype, ...]) -> None:
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != ctx.device:
        raise ValueError(f"{name} must be on the context's device {ctx.device}, got {t.device}")
    if t.dtype not in dtypes:
        raise ValueError(f"{name} must be one of {list(dtypes)}, got {t.dtype}")
    if tuple(t.shape) != _shape(ctx):
        raise ValueError(f"{name} must be [B, T, H, D] = {_shape(ctx)}, got {tuple(t.shape)}")


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous with a 16-byte-aligned base (a copy only when needed)."""
    t = t.contiguous()
    return t.clone() if t.data_ptr() % 16 else t


def _scale(softmax_scale: Optional[float], head_dim: int) -> float:
    scale = head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError(f"softmax_scale must be finite, got {softmax_scale}")
    return scale


def _wait(works: tuple[Any, ...]) -> None:
    for work in works:
        work.wait()


# ----------------------------------------------------------------------------------------------------------------
# Gathers


def _issue_gather(ctx: CakeFMHANondetKcpContext, k: torch.Tensor, v: torch.Tensor, p: int):
    """Issue piece ``p``'s all-gathers (per batch element, per half: ``K`` then ``V``) into new rank-major
    ``[W * b, H, D]`` buffers.  Returns ``(bufs[e][half] = (K, V), works[e][half] = (work_k, work_v))``; with
    ``overlap=False`` the Works are waited at once (``works`` then holds empty tuples)."""
    b, w = ctx.piece_rows, ctx.world
    shape = (w * b, ctx.heads, ctx.head_dim)
    bufs, works = [], []
    for e in range(ctx.batch):
        element_bufs, element_works = [], []
        for h in range(ctx.halves):
            r0 = h * ctx.chunk + p * b
            pair, pair_works = [], []
            for src in (k, v):
                buf = torch.empty(shape, dtype=_BF16, device=ctx.device)
                pair_works.append(dist.all_gather_into_tensor(buf, src[e, r0 : r0 + b], group=ctx.group, async_op=True))
                pair.append(buf)
            if not ctx.overlap:
                _wait(tuple(pair_works))
                pair_works = []
            element_bufs.append(tuple(pair))
            element_works.append(tuple(pair_works))
        bufs.append(element_bufs)
        works.append(element_works)
    return bufs, works


def _gather_start(k: torch.Tensor, v: torch.Tensor, ctx: CakeFMHANondetKcpContext) -> _GatherState | _HeadsState:
    if ctx.split == "heads":
        return _heads_start(k, v, ctx)
    kv_dtypes = (k.dtype, v.dtype)
    k_bf = _aligned(k.detach().to(_BF16))
    v_bf = _aligned(v.detach().to(_BF16))
    stream = _current_stream(ctx)
    gathered, works = [], []
    for p in range(ctx.pieces):
        bufs, piece_works = _issue_gather(ctx, k_bf, v_bf, p)
        gathered.append(bufs)
        works.append(piece_works)
    _mark(ctx, "ag_issue")
    pending = CakeFMHANondetKcpPending(ctx, kv_dtypes)
    return _GatherState(k_bf, v_bf, gathered, works, stream, pending, kv_dtypes)


def _start_checks(k: Any, v: Any, ctx: Any, entry: str) -> CakeFMHANondetKcpContext:
    ctx = _check_context(ctx)
    _refuse_capture(ctx, entry)
    _check_tensor("k", k, ctx, (_BF16, _FP32))
    _check_tensor("v", v, ctx, (_BF16, _FP32))
    if _cuda(ctx) and ctx.attn_backward is None:
        # the single-rank backward's device check (RuntimeError on a device it has no build for), here before the
        # first gather instead of in the backward after the gathers and re-gathers
        _single_rank.module("cake_backend").device_arch(ctx.device.index)
        if ctx.diagonals:
            # the diagonals' FP32 dk / dv: a single-rank package without the dkv_fp32 keyword raises here too
            _single_rank.check_dkv_fp32()
    return ctx


# ----------------------------------------------------------------------------------------------------------------
# Forward


def _call_forward(
    attn_forward: Callable[..., Any],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    scale: float,
    ctx: CakeFMHANondetKcpContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    result = attn_forward(q, k, v, causal=causal, softmax_scale=scale)
    try:
        out, lse = result
    except (TypeError, ValueError) as error:
        raise ValueError(f"attn_forward must return (out, lse), got {type(result).__name__}") from error
    sq, h, d = q.shape[1], q.shape[2], ctx.head_dim  # the call's own head count (split="heads": Hg)
    if not isinstance(out, torch.Tensor) or out.dtype != _BF16 or tuple(out.shape) != (1, sq, h, d):
        raise ValueError(
            f"attn_forward's out must be a BF16 [1, Sq, H, D] = {(1, sq, h, d)} tensor, got "
            f"{getattr(out, 'dtype', type(out).__name__)} {tuple(getattr(out, 'shape', ()))}"
        )
    if not isinstance(lse, torch.Tensor) or lse.dtype != _FP32 or tuple(lse.shape) != (1, h, sq):
        raise ValueError(
            f"attn_forward's lse must be an FP32 [1, H, Sq] = {(1, h, sq)} tensor (natural log), got "
            f"{getattr(lse, 'dtype', type(lse).__name__)} {tuple(getattr(lse, 'shape', ()))}"
        )
    if out.device != ctx.device or lse.device != ctx.device:
        raise ValueError(f"attn_forward's out and lse must be on {ctx.device}, got {out.device}, {lse.device}")
    return out, lse


def _merge(
    parts: list[Any],
    out_e: torch.Tensor,
    lse_e: torch.Tensor,
    ctx: CakeFMHANondetKcpContext,
) -> None:
    """Merge the partials of one batch element in the fixed order (per block: each piece's covering calls in
    order, then the covering diagonals): an FP32 ``logaddexp`` chain, then ``sum exp(lse_x - lse) * out_x`` in
    FP32, one BF16 rounding into ``out_e`` ``[1, T, H, D]``; the FP32 ``lse`` into ``lse_e`` ``[1, H, T]``."""
    pieces, nc = ctx.pieces, len(ctx.calls)
    for r0, r1, call_members, diagonal_members in ctx.blocks:
        n = r1 - r0
        members = [(p * nc + i, off) for p in range(pieces) for i, off in call_members]
        members += [(pieces * nc + i, off) for i, off in diagonal_members]
        outs = [parts[i][0][:, off : off + n] for i, off in members]
        lses = [parts[i][1][:, :, off : off + n] for i, off in members]
        lse = lses[0]
        for part in lses[1:]:
            lse = torch.logaddexp(lse, part)
        acc = None
        for o, part in zip(outs, lses):
            weight = torch.exp(part - lse).transpose(1, 2).unsqueeze(-1)
            if acc is None:
                acc = o * weight  # BF16 * FP32: computed and stored in FP32
            else:
                acc.addcmul_(o, weight)  # one FP32 pass, no product buffer
        out_e[:, r0:r1].copy_(acc)
        lse_e[:, :, r0:r1].copy_(lse)


def _forward(
    q: torch.Tensor,
    state: _GatherState,
    ctx: CakeFMHANondetKcpContext,
    attn_forward: Callable[..., Any],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, CakeFMHANondetKcpSaved]:
    if ctx.split == "heads":
        return _heads_forward(q, state, ctx, attn_forward, scale)
    q = _aligned(q.detach())
    k, v = state.k, state.v
    b, pieces, calls, diagonals = ctx.piece_rows, ctx.pieces, ctx.calls, ctx.diagonals
    nc = len(calls)
    out = torch.empty(_shape(ctx), dtype=_BF16, device=ctx.device)
    lse = torch.empty((ctx.batch, ctx.heads, ctx.tokens_per_rank), dtype=_FP32, device=ctx.device)
    parts: list[list[Any]] = [[None] * (pieces * nc + len(diagonals)) for _ in range(ctx.batch)]
    for e in range(ctx.batch):  # the diagonals: local keys, no wait
        for i, d in enumerate(diagonals):
            rows = slice(d.q0, d.q1)
            parts[e][pieces * nc + i] = _call_forward(
                attn_forward,
                q[e : e + 1, rows],
                k[e : e + 1, rows],
                v[e : e + 1, rows],
                True,
                scale,
                ctx,
            )
    if diagonals:
        _mark(ctx, "attn_diag")
    for p in range(pieces):
        for e in range(ctx.batch):
            waits = list(state.works[p][e])
            for i, call in enumerate(calls):
                _wait(waits[call.half])
                waits[call.half] = ()
                kbuf, vbuf = state.gathered[p][e][call.half]
                keys = slice(call.j0 * b, call.j1 * b)
                parts[e][p * nc + i] = _call_forward(
                    attn_forward,
                    q[e : e + 1, call.q0 : call.q1],
                    kbuf[keys].unsqueeze(0),
                    vbuf[keys].unsqueeze(0),
                    False,
                    scale,
                    ctx,
                )
            # a half without calls (a zero-length call) is still waited
            for half_works in waits:
                _wait(half_works)
        state.works[p] = None
        _mark(ctx, f"attn_piece{p}")
    # no reference to a gathered buffer or its Works outlives the calls: "regather" frees them before the merge
    kbuf = vbuf = waits = half_works = None
    gathered = state.gathered if ctx.kv_backward == "keep" else None
    state.gathered = state.works = None
    for e in range(ctx.batch):
        _merge(parts[e], out[e : e + 1], lse[e : e + 1], ctx)
    _mark(ctx, "merge")
    saved = CakeFMHANondetKcpSaved(ctx, q, out, lse, k, v, gathered, scale, state.pending, state.kv_dtypes)
    saved.stream = state.stream
    return out, lse, saved


# ----------------------------------------------------------------------------------------------------------------
# Backward and reductions


def _new_send(ctx: CakeFMHANondetKcpContext) -> torch.Tensor:
    blk = ctx.piece_rows * ctx.heads * ctx.head_dim
    if ctx.dkv_reduce == "reduce_scatter":
        return torch.empty(
            (ctx.world, ctx.kinds, ctx.piece_rows, ctx.heads * ctx.head_dim),
            dtype=_FP32,
            device=ctx.device,
        )
    return torch.empty((ctx.send_blocks * blk,), dtype=_BF16, device=ctx.device)


def _place(
    ctx: CakeFMHANondetKcpContext,
    send: torch.Tensor,
    call,
    dk: torch.Tensor,
    dv: torch.Tensor,
) -> None:
    """Copy a call's BF16 ``dk`` / ``dv`` (``[1, n * b, H, D]``, rows of the source ranks ``[j0, j1)``) into the
    destination blocks of the send buffer (widened to FP32 for ``reduce_scatter``)."""
    n, b, hd = call.j1 - call.j0, ctx.piece_rows, ctx.heads * ctx.head_dim
    blk = b * hd
    for kind, grad in ((2 * call.half, dk), (2 * call.half + 1, dv)):
        if ctx.dkv_reduce == "reduce_scatter":
            send[call.j0 : call.j1, kind].copy_(grad.reshape(n, b, hd))
            continue
        rows = grad.reshape(n, blk)
        for first, count, kinds in runs(ctx.send_kinds[call.j0 : call.j1], call.j0):
            at = (ctx.send_base[first] + kinds.index(kind)) * blk
            dst = send.as_strided((count, blk), (len(kinds) * blk, 1), at)
            dst.copy_(rows[first - call.j0 : first - call.j0 + count])


def _a2a_sum(ctx: CakeFMHANondetKcpContext, recv: torch.Tensor, own: torch.Tensor) -> None:
    """Per kind: the FP32 sum of the received BF16 blocks into ``own`` ``[kinds, b, H * D]`` (zero when no rank sent
    the kind), in a fixed order: one ``torch.sum`` per run of sources with the same block layout (PyTorch's reduction
    order inside the run), the runs added in source-rank order."""
    blk = ctx.piece_rows * ctx.heads * ctx.head_dim
    for kind in range(ctx.kinds):
        dst = own[kind].view(-1)
        first_run = True
        for first, count, kinds in ctx.recv_runs:
            if kind not in kinds:
                continue
            at = (ctx.recv_base[first] + kinds.index(kind)) * blk
            src = recv.as_strided((count, blk), (len(kinds) * blk, 1), at)
            if first_run:
                torch.sum(src, 0, dtype=_FP32, out=dst)
                first_run = False
            else:
                dst.add_(src.sum(0, dtype=_FP32))
        if first_run:
            dst.zero_()


def _issue_reduction(
    ctx: CakeFMHANondetKcpContext,
    pending: CakeFMHANondetKcpPending,
    p: int,
    e: int,
    send,
) -> None:
    own = pending.own[e][p]  # FP32 [kinds, b, H * D], contiguous
    entry: dict[str, Any] = {
        "own": own,
        "send": send,
        "recv": None,
        "work": None,
        "event": None,
        "done": False,
    }
    if ctx.dkv_reduce == "reduce_scatter":
        for kind, zero_runs in enumerate(ctx.zero_runs):
            for first, count in zero_runs:
                send[first : first + count, kind].zero_()
        # flat views: NCCL only needs numel(send) == W * numel(own), gloo also checks the leading dimensions
        entry["work"] = dist.reduce_scatter_tensor(
            own.view(-1), send.view(-1), op=dist.ReduceOp.SUM, group=ctx.group, async_op=True
        )
    else:
        blk = ctx.piece_rows * ctx.heads * ctx.head_dim
        recv = torch.empty((ctx.recv_blocks * blk,), dtype=_BF16, device=ctx.device)
        work = dist.all_to_all_single(
            recv,
            send,
            [len(k) * blk for k in ctx.recv_kinds],
            [len(k) * blk for k in ctx.send_kinds],
            group=ctx.group,
            async_op=True,
        )
        entry["recv"] = recv
        if ctx.overlap and _cuda(ctx):
            side = _side_stream(ctx.device)
            side.wait_stream(torch.cuda.current_stream(ctx.device))
            # the side stream reads send (through the group's stream) and recv and writes own, all allocated on the
            # current stream: if the finish never waits this reduction (a backward that skips the start node), the
            # allocator must still not hand their blocks out before the side stream is done
            for buf in (send, recv, own):
                buf.record_stream(side)
            with torch.cuda.stream(side):
                work.wait()
                _a2a_sum(ctx, recv, own)
                event = torch.cuda.Event()
                event.record(side)
            entry["event"] = event
        else:
            entry["work"] = work
    pending.entries.setdefault(p, []).append(entry)
    if not ctx.overlap:
        _complete(ctx, entry)


def _complete(ctx: CakeFMHANondetKcpContext, entry: dict[str, Any]) -> None:
    """Make the current stream wait one reduction (and run the all-to-all sum here when no side stream ran it),
    then drop its send / receive buffers."""
    if entry["done"]:
        return
    if entry["work"] is not None:
        entry["work"].wait()
        if ctx.dkv_reduce == "all_to_all":
            _a2a_sum(ctx, entry["recv"], entry["own"])
    if entry["event"] is not None:
        torch.cuda.current_stream(ctx.device).wait_event(entry["event"])
    entry.update(send=None, recv=None, work=None, event=None, done=True)


def _lse_rows(lse: torch.Tensor, e: int, q0: int, q1: int, cache: dict[Any, torch.Tensor]) -> torch.Tensor:
    if (q0, q1) == (0, lse.shape[2]):
        return lse[e : e + 1]
    key = (e, q0, q1)
    if key not in cache:
        cache[key] = lse[e : e + 1, :, q0:q1].contiguous()
    return cache[key]


def _backward_start(
    dout: Any,
    saved: CakeFMHANondetKcpSaved,
    need_kv: bool,
    entry: str,
    dkv_dtypes: Optional[tuple[torch.dtype, torch.dtype]] = None,
) -> tuple[torch.Tensor, CakeFMHANondetKcpPending]:
    # dkv_dtypes: the dtypes split="heads" unpacks dk / dv into (None: the start's k / v dtypes); split="keys" makes
    # them at the finish
    ctx = saved.context
    _refuse_capture(ctx, entry)
    _check_tensor("dout", dout, ctx, (_BF16,))
    _alert_nondeterministic(entry)
    if ctx.debug_sequence:
        _check_sequence(ctx, "backward", (need_kv,))
    if ctx.split == "heads":
        return _heads_backward_start(dout, saved, need_kv, dkv_dtypes)
    backward = ctx.attn_backward if ctx.attn_backward is not None else _single_rank.backward()
    dout = _aligned(dout.detach())
    q, out, lse, k, v, scale = (
        saved.q,
        saved.out,
        saved.lse,
        saved.k,
        saved.v,
        saved.scale,
    )
    b, pieces, calls, diagonals = ctx.piece_rows, ctx.pieces, ctx.calls, ctx.diagonals
    pending = saved.pending
    lse_cache: dict[Any, torch.Tensor] = {}
    dq_acc = torch.zeros(_shape(ctx), dtype=_FP32, device=ctx.device)
    if need_kv:
        pending.own = [
            torch.empty(
                (pieces, ctx.kinds, b, ctx.heads * ctx.head_dim),
                dtype=_FP32,
                device=ctx.device,
            )
            for _ in range(ctx.batch)
        ]
        pending.issued = True
    pending.stream = _current_stream(ctx)

    def diagonal_calls() -> None:
        for e in range(ctx.batch):
            for d in diagonals:
                rows = slice(d.q0, d.q1)
                dq_c, dk_c, dv_c = backward(
                    q[e : e + 1, rows],
                    k[e : e + 1, rows],
                    v[e : e + 1, rows],
                    out[e : e + 1, rows],
                    _lse_rows(lse, e, d.q0, d.q1, lse_cache),
                    dout[e : e + 1, rows],
                    softmax_scale=scale,
                    causal=True,
                    dkv_fp32=need_kv,
                )
                dq_acc[e : e + 1, rows].add_(dq_c)
                if need_kv:
                    pending.diagonal[(e, d.half)] = (dk_c, dv_c)
        if diagonals:
            _mark(ctx, "bwd_diag")

    regather = ctx.kv_backward == "regather"
    depth = ctx.regather_depth
    regathers: dict[int, Any] = {}
    if regather:
        for p in range(min(pieces, depth)):
            regathers[p] = _issue_gather(ctx, k, v, p)
        _mark(ctx, "regather_issue")
        # the diagonals read only local keys: they run under the first re-gathers
        diagonal_calls()
    for p in range(pieces):
        if need_kv and ctx.rs_inflight is not None:
            for old in range(p - ctx.rs_inflight):
                for done in pending.entries.get(old, ()):
                    _complete(ctx, done)
        if regather:
            ahead = p + depth - 1
            if p > 0 and ahead < pieces:
                regathers[ahead] = _issue_gather(ctx, k, v, ahead)
            bufs, works = regathers.pop(p)
        else:
            bufs, works = saved.gathered[p], None
        for e in range(ctx.batch):
            waits = list(works[e]) if works is not None else [()] * ctx.halves
            send = _new_send(ctx) if need_kv else None
            for call in calls:
                _wait(waits[call.half])
                waits[call.half] = ()
                kbuf, vbuf = bufs[e][call.half]
                keys = slice(call.j0 * b, call.j1 * b)
                rows = slice(call.q0, call.q1)
                dq_c, dk_c, dv_c = backward(
                    q[e : e + 1, rows],
                    kbuf[keys].unsqueeze(0),
                    vbuf[keys].unsqueeze(0),
                    out[e : e + 1, rows],
                    _lse_rows(lse, e, call.q0, call.q1, lse_cache),
                    dout[e : e + 1, rows],
                    softmax_scale=scale,
                    causal=False,
                )
                dq_acc[e : e + 1, rows].add_(dq_c)
                if need_kv:
                    _place(ctx, send, call, dk_c, dv_c)
                del dq_c, dk_c, dv_c
            for half_works in waits:
                _wait(half_works)
            if need_kv:
                _issue_reduction(ctx, pending, p, e, send)
            send = None
        # a re-gathered piece is freed here: drop every reference to its buffers and to its Works (a Work of a half
        # without calls holds its buffer) before the next re-gather is issued
        bufs = works = waits = half_works = kbuf = vbuf = None
        _mark(ctx, f"bwd_piece{p}")
    if not regather:  # "keep": the diagonals run under the last pieces' reductions
        diagonal_calls()
    dq = dq_acc.to(_BF16)
    saved._release()
    return dq, pending


def _finish(
    pending: CakeFMHANondetKcpPending,
    dtypes: tuple[torch.dtype, torch.dtype],
    entry: str,
    check_stream: bool = False,
):
    """Wait every reduction of ``pending`` and return this rank's ``(dk, dv)`` ``[B, T, H, D]`` in ``dtypes``:
    the reduced FP32 rows plus the diagonals' FP32 ``dk`` / ``dv``, one rounding to the dtype (``split="heads"``:
    the exchanged single-rank ``dk`` / ``dv``).  ``check_stream`` (the explicit form): refuse a current stream other
    than the backward start's."""
    if not isinstance(pending, CakeFMHANondetKcpPending):
        raise ValueError(f"pending must be a CakeFMHANondetKcpPending, got {type(pending).__name__}")
    if pending.finished:
        raise RuntimeError(f"{entry}: this pending reduction was already finished (a pending is used once)")
    if not pending.issued:
        raise RuntimeError(f"{entry}: the attention backward of this call has not issued its reductions")
    ctx = pending.context
    _refuse_capture(ctx, entry)
    if check_stream:
        _same_stream(ctx, pending.stream, entry, "the backward start")
    if ctx.split == "heads":
        return _heads_finish(pending, dtypes)
    for p in sorted(pending.entries):
        for done in pending.entries[p]:
            _complete(ctx, done)
    _mark(ctx, "reduce_wait")
    b, pieces, hd = ctx.piece_rows, ctx.pieces, ctx.heads * ctx.head_dim
    dk = torch.empty(_shape(ctx), dtype=dtypes[0], device=ctx.device)
    dv = torch.empty(_shape(ctx), dtype=dtypes[1], device=ctx.device)
    for e in range(ctx.batch):
        own = pending.own[e]
        for h in range(ctx.halves):
            r0 = h * ctx.chunk
            diagonal = pending.diagonal.get((e, h))
            for which, grad in enumerate((dk, dv)):
                dst = grad[e, r0 : r0 + pieces * b].view(pieces, b, hd)
                src = own[:, 2 * h + which]
                if diagonal is None:
                    dst.copy_(src)
                else:
                    torch.add(src, diagonal[which].reshape(pieces, b, hd), out=dst)
    pending.own = None
    pending.entries = {}
    pending.diagonal = {}
    pending.finished = True
    _mark(ctx, "finish")
    return dk, dv


# ----------------------------------------------------------------------------------------------------------------
# Head split (split="heads")


def _heads_copied(ctx: CakeFMHANondetKcpContext) -> bool:
    """Whether the head-split tensors need a reorder copy between an exchange buffer and call order: a batch above 1
    (the exchange buffers hold the elements inside each rank's block) or position order (zigzag, causal).  Otherwise
    call order is the order of arrival and an exchange buffer is used in place."""
    return ctx.batch > 1 or not ctx.arrival_order


def _heads_full(ctx: CakeFMHANondetKcpContext) -> tuple[int, int, int, int, int]:
    """A head-split tensor in call order: ``[G, B, S, Hg, D]`` (``S = W T``)."""
    return (ctx.head_groups, ctx.batch, ctx.world * ctx.tokens_per_rank, ctx.group_heads, ctx.head_dim)


def _heads_shape(ctx: CakeFMHANondetKcpContext) -> tuple[int, int, int, int, int, int, int]:
    """An exchange buffer of every group: ``[G, W, halves, B, n, Hg, D]`` (``n = T / halves``), rank-major per group
    (``buf[g, j]`` the block of rank ``j``)."""
    halves = ctx.halves
    return (
        ctx.head_groups,
        ctx.world,
        halves,
        ctx.batch,
        ctx.tokens_per_rank // halves,
        ctx.group_heads,
        ctx.head_dim,
    )


def _heads_send(ctx: CakeFMHANondetKcpContext, x: torch.Tensor) -> torch.Tensor:
    """The seq -> head send buffer of ``x`` ``[B, T, H, D]`` (BF16 or FP32, any strides): BF16
    ``[G, W, halves, B, n, Hg, D]``, ``send[g, j]`` the heads ``j Hl + g Hg + i`` of every local row, for rank ``j``.
    One copy, the cast to BF16 fused."""
    shape = _heads_shape(ctx)
    groups, w, halves, _, n, hg, _ = shape
    send = torch.empty(shape, dtype=_BF16, device=ctx.device)
    send.copy_(x.detach().unflatten(1, (halves, n)).unflatten(3, (w, groups, hg)).permute(4, 3, 1, 0, 2, 5, 6))
    return send


def _heads_exchange(ctx: CakeFMHANondetKcpContext, send: torch.Tensor, recv: torch.Tensor) -> tuple[Any, ...]:
    """Issue the all-to-all of the contiguous ``send`` into ``recv`` (``W`` equal rank-major blocks; flat views with
    explicit element splits).  Returns ``(work,)``, or ``()`` once waited (``overlap=False``)."""
    block = send.numel() // ctx.world
    work = dist.all_to_all_single(
        recv.view(-1), send.view(-1), [block] * ctx.world, [block] * ctx.world, group=ctx.group, async_op=True
    )
    if not ctx.overlap:
        work.wait()
        return ()
    return (work,)


def _heads_call_order(ctx: CakeFMHANondetKcpContext, recv: torch.Tensor, full: torch.Tensor) -> None:
    """One group's seq -> head receive buffer ``[W, halves, B, n, Hg, D]`` (source-rank major, each source's rows in
    its local order) into call order ``full`` ``[B, S, Hg, D]``: the order of arrival, or position order for zigzag
    and causal (chunk ``s`` is source ``s``'s half ``A``, chunk ``2 W - 1 - s`` its half ``B``)."""
    w, halves = ctx.world, ctx.halves
    dst = full.unflatten(1, (w * halves, ctx.tokens_per_rank // halves))  # [B, chunks, n, Hg, D]
    if ctx.arrival_order:
        dst.unflatten(1, (w, halves)).copy_(recv.permute(2, 0, 1, 3, 4, 5))
        return
    dst[:, :w].copy_(recv[:, 0].transpose(0, 1))
    for s in range(w):
        dst[:, 2 * w - 1 - s].copy_(recv[s, 1])


def _heads_seq_send(ctx: CakeFMHANondetKcpContext, full: torch.Tensor, send: torch.Tensor) -> None:
    """The inverse of :func:`_heads_call_order`: call order ``full`` ``[b, S, Hg, D]`` into a head -> seq send buffer
    ``[W, halves, b, n, Hg, D]`` (destination-rank major, each destination's rows in its local order)."""
    w, halves = ctx.world, ctx.halves
    src = full.unflatten(1, (w * halves, ctx.tokens_per_rank // halves))  # [b, chunks, n, Hg, D]
    if ctx.arrival_order:
        send.permute(2, 0, 1, 3, 4, 5).copy_(src.unflatten(1, (w, halves)))
        return
    send[:, 0].transpose(0, 1).copy_(src[:, :w])
    for j in range(w):
        send[j, 1].copy_(src[:, 2 * w - 1 - j])


def _heads_seq_recv(ctx: CakeFMHANondetKcpContext, recv: torch.Tensor, y: torch.Tensor, g: int) -> None:
    """One group's head -> seq receive buffer ``[W, halves, B, n, Hg, D]`` (source-rank major) into the heads
    ``j Hl + g Hg + i`` of ``y`` ``[B, T, H, D]`` (the cast to ``y``'s dtype fused)."""
    halves = ctx.halves
    dst = y.unflatten(1, (halves, ctx.tokens_per_rank // halves)).unflatten(
        3, (ctx.world, ctx.head_groups, ctx.group_heads)
    )[:, :, :, :, g]  # [B, halves, n, W, Hg, D]
    dst.copy_(recv.permute(2, 1, 3, 0, 4, 5))


def _heads_lse_send(ctx: CakeFMHANondetKcpContext, lse: torch.Tensor, send: torch.Tensor) -> None:
    """One group's call-order FP32 ``lse`` ``[B, Hg, S]`` into its head -> seq send buffer ``[W, halves, B, Hg, n]``."""
    w, halves = ctx.world, ctx.halves
    src = lse.unflatten(2, (w * halves, ctx.tokens_per_rank // halves))  # [B, Hg, chunks, n]
    if ctx.arrival_order:
        send.permute(2, 3, 0, 1, 4).copy_(src.unflatten(2, (w, halves)))
        return
    send[:, 0].permute(1, 2, 0, 3).copy_(src[:, :, :w])
    for j in range(w):
        send[j, 1].copy_(src[:, :, 2 * w - 1 - j])


def _heads_lse_recv(ctx: CakeFMHANondetKcpContext, recv: torch.Tensor, lse: torch.Tensor, g: int) -> None:
    """One group's ``lse`` receive buffer ``[W, halves, B, Hg, n]`` into the heads of group ``g`` of ``lse``
    ``[B, H, T]``."""
    halves = ctx.halves
    dst = lse.unflatten(1, (ctx.world, ctx.head_groups, ctx.group_heads)).unflatten(
        4, (halves, ctx.tokens_per_rank // halves)
    )[:, :, g]  # [B, W, Hg, halves, n]
    dst.copy_(recv.permute(2, 0, 3, 1, 4))


def _heads_start(k: torch.Tensor, v: torch.Tensor, ctx: CakeFMHANondetKcpContext) -> _HeadsState:
    kv_dtypes = (k.dtype, v.dtype)
    stream = _current_stream(ctx)
    groups, full_shape = ctx.head_groups, _heads_full(ctx)
    sends = (_heads_send(ctx, k), _heads_send(ctx, v))
    recvs = tuple(torch.empty_like(send) for send in sends)
    ready: list[Any] = [
        _heads_exchange(ctx, sends[0][g], recvs[0][g]) + _heads_exchange(ctx, sends[1][g], recvs[1][g])
        for g in range(groups)
    ]
    deferred = None
    if not _heads_copied(ctx):  # call order is the order of arrival: the receive buffers are used in place
        kv_full = tuple(recv.view(full_shape) for recv in recvs)
    else:
        kv_full = tuple(torch.empty(full_shape, dtype=_BF16, device=ctx.device) for _ in recvs)
        if not ctx.overlap:  # waited at the issue: reorder here, on the current stream
            for g in range(groups):
                for recv, full in zip(recvs, kv_full):
                    _heads_call_order(ctx, recv[g], full[g])
        elif _cuda(ctx):
            side = _side_stream(ctx.device)
            side.wait_stream(torch.cuda.current_stream(ctx.device))
            # the side stream waits the all-to-alls (which read the send buffers) and copies the receive buffers into
            # the call-order buffers, all allocated on the current stream: if the forward never waits these events
            # (a handle that is never consumed), the allocator must still not hand their blocks out before the side
            # stream is done
            for buf in (*sends, *recvs, *kv_full):
                buf.record_stream(side)
            with torch.cuda.stream(side):
                for g in range(groups):
                    _wait(ready[g])
                    for recv, full in zip(recvs, kv_full):
                        _heads_call_order(ctx, recv[g], full[g])
                    event = torch.cuda.Event()
                    event.record(side)
                    ready[g] = event
        else:  # a host group: the forward waits each group's Works, then reorders it
            deferred = recvs
    _mark(ctx, "kv_issue")
    pending = CakeFMHANondetKcpPending(ctx, kv_dtypes)
    return _HeadsState(kv_full, deferred, ready, stream, pending, kv_dtypes)


def _heads_kv_ready(ctx: CakeFMHANondetKcpContext, state: _HeadsState, g: int) -> None:
    """Make the current stream (the host, for a host group) wait group ``g``'s ``K`` / ``V``: the side stream's event
    after their reorder, or their Works (then the reorder here when the start left it to the forward)."""
    ready, state.ready[g] = state.ready[g], ()
    if not isinstance(ready, tuple):
        torch.cuda.current_stream(ctx.device).wait_event(ready)
        return
    _wait(ready)
    if state.recv is not None:
        for recv, full in zip(state.recv, state.kv_full):
            _heads_call_order(ctx, recv[g], full[g])


def _heads_forward(
    q: torch.Tensor,
    state: _HeadsState,
    ctx: CakeFMHANondetKcpContext,
    attn_forward: Callable[..., Any],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, CakeFMHANondetKcpSaved]:
    groups, batch, hg = ctx.head_groups, ctx.batch, ctx.group_heads
    full_shape, seq_shape = _heads_full(ctx), _heads_shape(ctx)
    copied = _heads_copied(ctx)
    send = _heads_send(ctx, q)
    recv = torch.empty_like(send)
    waits = [_heads_exchange(ctx, send[g], recv[g]) for g in range(groups)]
    send = None
    q_full = torch.empty(full_shape, dtype=_BF16, device=ctx.device) if copied else recv.view(full_shape)
    k_full, v_full = state.kv_full
    # one group and one batch element: the saved out is the call's out, made contiguous (no copy when it is)
    alias = batch == 1 and groups == 1
    out_full = None if alias else torch.empty(full_shape, dtype=_BF16, device=ctx.device)
    lse_full = torch.empty((groups, batch, hg, full_shape[2]), dtype=_FP32, device=ctx.device)
    # the lse exchange buffers: [G, W, halves, B, Hg, n]
    send_lse = torch.empty(seq_shape[:4] + (hg, seq_shape[4]), dtype=_FP32, device=ctx.device)
    recv_lse = torch.empty_like(send_lse)
    send_out = torch.empty(seq_shape, dtype=_BF16, device=ctx.device) if copied else None
    recv_out = torch.empty(seq_shape, dtype=_BF16, device=ctx.device)
    exchanges: list[tuple[Any, ...]] = []
    for g in range(groups):
        _heads_kv_ready(ctx, state, g)
        _wait(waits[g])
        waits[g] = ()
        if copied:
            _heads_call_order(ctx, recv[g], q_full[g])
            if g == groups - 1:
                recv = None  # the last reorder of q: its receive buffer is freed before the outputs come back
        if g == 0:
            _mark(ctx, "q_exchange")
        for e in range(batch):
            out_c, lse_c = _call_forward(
                attn_forward,
                q_full[g, e : e + 1],
                k_full[g, e : e + 1],
                v_full[g, e : e + 1],
                ctx.causal,
                scale,
                ctx,
            )
            if alias:
                out_full = _aligned(out_c).view(full_shape)
            else:
                out_full[g, e].copy_(out_c[0])
            lse_full[g, e].copy_(lse_c[0])
            out_c = lse_c = None
        _mark(ctx, f"attn_group{g}")
        _heads_lse_send(ctx, lse_full[g], send_lse[g])
        lse_work = _heads_exchange(ctx, send_lse[g], recv_lse[g])
        if copied:
            _heads_seq_send(ctx, out_full[g], send_out[g])
        exchanges.append(lse_work + _heads_exchange(ctx, send_out[g] if copied else out_full[g], recv_out[g]))
        lse_work = ()
    state.kv_full = state.recv = state.ready = None
    out = torch.empty(_shape(ctx), dtype=_BF16, device=ctx.device)
    lse = torch.empty((batch, ctx.heads, ctx.tokens_per_rank), dtype=_FP32, device=ctx.device)
    for g in range(groups):
        _wait(exchanges[g])
        exchanges[g] = ()
        _heads_lse_recv(ctx, recv_lse[g], lse, g)
        _heads_seq_recv(ctx, recv_out[g], out, g)
    _mark(ctx, "out_exchange")
    saved = CakeFMHANondetKcpSaved(
        ctx, q_full, out_full, lse_full, k_full, v_full, None, scale, state.pending, state.kv_dtypes
    )
    saved.stream = state.stream
    return out, lse, saved


def _heads_unpack(ctx: CakeFMHANondetKcpContext, entry: dict[str, Any], dkv: tuple[torch.Tensor, ...]) -> None:
    """Wait each group's ``dK`` / ``dV`` exchanges of ``entry`` on the current stream and unpack them into ``dkv``."""
    for g, works in enumerate(entry["works"]):
        _wait(works)
        for recv, grad in zip(entry["recv"], dkv):
            _heads_seq_recv(ctx, recv[g], grad, g)


def _heads_complete(ctx: CakeFMHANondetKcpContext, pending: CakeFMHANondetKcpPending, entry: dict[str, Any]) -> None:
    """Make the current stream wait the ``dK`` / ``dV`` exchanges of ``entry`` (the side stream's event after the
    unpack, or the Works and then the unpack here), then drop its buffers."""
    if entry["done"]:
        return
    if entry["event"] is not None:
        torch.cuda.current_stream(ctx.device).wait_event(entry["event"])
    else:
        _heads_unpack(ctx, entry, pending.dkv)
    entry.update(send=None, recv=None, works=None, event=None, done=True)


def _heads_backward_start(
    dout: torch.Tensor,
    saved: CakeFMHANondetKcpSaved,
    need_kv: bool,
    dkv_dtypes: Optional[tuple[torch.dtype, torch.dtype]],
) -> tuple[torch.Tensor, CakeFMHANondetKcpPending]:
    ctx = saved.context
    backward = ctx.attn_backward if ctx.attn_backward is not None else _single_rank.backward()
    groups, batch = ctx.head_groups, ctx.batch
    full_shape, seq_shape = _heads_full(ctx), _heads_shape(ctx)
    copied = _heads_copied(ctx)
    q, out, lse, k, v, scale = (
        saved.q,
        saved.out,
        saved.lse,
        saved.k,
        saved.v,
        saved.scale,
    )
    pending = saved.pending
    send = _heads_send(ctx, dout)
    recv = torch.empty_like(send)
    waits = [_heads_exchange(ctx, send[g], recv[g]) for g in range(groups)]
    send = None
    dout_full = torch.empty(full_shape, dtype=_BF16, device=ctx.device) if copied else recv.view(full_shape)
    pending.stream = _current_stream(ctx)
    # the send buffers per group of dq, then dk and dv: the calls' outputs themselves when no reorder is needed (one
    # batch element in the order of arrival), else one buffer per gradient filled element by element
    grads_sent = 3 if need_kv else 1
    sends: list[list[torch.Tensor]] = [[] for _ in range(grads_sent)]
    packed = [torch.empty(seq_shape, dtype=_BF16, device=ctx.device) for _ in range(grads_sent)] if copied else []
    recv_dq = torch.empty(seq_shape, dtype=_BF16, device=ctx.device)
    dq_waits: list[tuple[Any, ...]] = []
    for g in range(groups):
        _wait(waits[g])
        waits[g] = ()
        if copied:
            _heads_call_order(ctx, recv[g], dout_full[g])
            if g == groups - 1:
                recv = None
        if g == 0:
            _mark(ctx, "bwd_dout_exchange")
        kept = []  # the group's dk, dv per batch element: copied under its dq exchange
        for e in range(batch):
            dq_c, dk_c, dv_c = backward(
                q[g, e : e + 1],
                k[g, e : e + 1],
                v[g, e : e + 1],
                out[g, e : e + 1],
                lse[g, e : e + 1],
                dout_full[g, e : e + 1],
                softmax_scale=scale,
                causal=ctx.causal,
            )
            if copied:
                _heads_seq_send(ctx, dq_c, packed[0][g][:, :, e : e + 1])
            else:
                sends[0].append(dq_c.contiguous())
            if need_kv:
                kept.append((dk_c, dv_c))
            del dq_c, dk_c, dv_c
        if copied:
            sends[0].append(packed[0][g])
        _mark(ctx, f"bwd_group{g}")
        dq_waits.append(_heads_exchange(ctx, sends[0][g], recv_dq[g]))
        for e, pair in enumerate(kept):
            for i, grad in enumerate(pair, 1):
                if copied:
                    _heads_seq_send(ctx, grad, packed[i][g][:, :, e : e + 1])
                else:
                    sends[i].append(grad.contiguous())
        if copied and need_kv:
            sends[1].append(packed[1][g])
            sends[2].append(packed[2][g])
        # no reference to a copied call output outlives its copy
        kept = pair = grad = None
    if need_kv:
        dtypes = saved.kv_dtypes if dkv_dtypes is None else dkv_dtypes
        dkv = tuple(torch.empty(_shape(ctx), dtype=dtype, device=ctx.device) for dtype in dtypes)
        recvs = tuple(torch.empty(seq_shape, dtype=_BF16, device=ctx.device) for _ in range(2))
        # every dK / dV exchange after the last dq one: no dq exchange waits behind them on the group's stream
        works = [
            _heads_exchange(ctx, sends[1][g], recvs[0][g]) + _heads_exchange(ctx, sends[2][g], recvs[1][g])
            for g in range(groups)
        ]
        entry: dict[str, Any] = {"send": sends[1:], "recv": recvs, "works": works, "event": None, "done": False}
        pending.dkv = dkv
        pending.entries[0] = [entry]
        pending.issued = True
        if ctx.overlap and _cuda(ctx):
            side = _side_stream(ctx.device)
            side.wait_stream(torch.cuda.current_stream(ctx.device))
            # the side stream waits the all-to-alls (which read the send buffers, the calls' dk / dv when sent in
            # place) and copies the receive buffers into dk / dv, all allocated on the current stream: if the finish
            # never waits this event (a backward that skips the start node), the allocator must still not hand their
            # blocks out before the side stream is done
            for buf in (*sends[1], *sends[2], *recvs, *dkv):
                buf.record_stream(side)
            with torch.cuda.stream(side):
                _heads_unpack(ctx, entry, dkv)
                event = torch.cuda.Event()
                event.record(side)
            entry.update(send=None, recv=None, works=None, event=event)
        elif not ctx.overlap:
            _heads_complete(ctx, pending, entry)
        _mark(ctx, "bwd_dkv_issue")
    dq = torch.empty(_shape(ctx), dtype=_BF16, device=ctx.device)
    for g in range(groups):
        _wait(dq_waits[g])
        dq_waits[g] = ()
        _heads_seq_recv(ctx, recv_dq[g], dq, g)
    _mark(ctx, "bwd_dq_exchange")
    saved._release()
    return dq, pending


def _heads_finish(
    pending: CakeFMHANondetKcpPending, dtypes: tuple[torch.dtype, torch.dtype]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wait the ``dK`` / ``dV`` exchanges of a head-split ``pending`` and return ``(dk, dv)`` in ``dtypes`` (made in
    the backward start's dtypes: a cast only where the two differ)."""
    ctx = pending.context
    for done in pending.entries.get(0, ()):
        _heads_complete(ctx, pending, done)
    _mark(ctx, "reduce_wait")
    dk, dv = (grad if grad.dtype == dtype else grad.to(dtype) for grad, dtype in zip(pending.dkv, dtypes))
    pending.dkv = None
    pending.entries = {}
    pending.finished = True
    _mark(ctx, "finish")
    return dk, dv


# ----------------------------------------------------------------------------------------------------------------
# Autograd


class CakeFMHANondetKcpStartFunction(torch.autograd.Function):
    """The start node: its forward issues the gathers (``split="heads"``: the all-to-alls); its backward waits the
    reductions (the ``dk`` / ``dv`` exchanges) and returns ``dk``, ``dv``.  Its only output is the 0-element token,
    the edge to the attention node."""

    @staticmethod
    def forward(ctx, k, v, context, holder):
        ctx.set_materialize_grads(False)
        state = _gather_start(k, v, context)
        holder["state"] = state
        ctx.pending = state.pending
        ctx.kv_dtypes = state.kv_dtypes
        return torch.empty(0, dtype=_FP32, device=context.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, dtoken):
        pending, ctx.pending = ctx.pending, None
        if pending is None:
            raise RuntimeError("cake_fmha_nondet_train_kcp_start: the backward of this start ran already")
        dk, dv = _finish(pending, ctx.kv_dtypes, "cake_fmha_nondet_train_kcp_start")
        return (
            dk if ctx.needs_input_grad[0] else None,
            dv if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


class CakeFMHANondetKcpAttentionFunction(torch.autograd.Function):
    """The attention node: its forward waits the gathers and runs the calls and the merge; its backward runs the
    backward calls and issues the reductions (waited by the start node's backward).  ``split="heads"``: the
    exchanges and the calls of the head split, the ``dk`` / ``dv`` exchanges in place of the reductions."""

    @staticmethod
    def forward(ctx, q, token, state, context, attn_forward, softmax_scale):
        ctx.set_materialize_grads(False)
        out, lse, saved = _forward(q, state, context, attn_forward, softmax_scale)
        ctx.save_for_backward(*saved.tensors())
        ctx.context = context
        ctx.scale = softmax_scale
        ctx.pending = saved.pending
        ctx.kv_dtypes = saved.kv_dtypes
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dlse):
        context = ctx.context
        if ctx.pending is None:  # before any collective, on every rank alike
            raise RuntimeError(
                "cake_fmha_nondet_kcp: the backward of this attention call ran already (one backward per forward; "
                "retain_graph=True with a second backward is not supported)"
            )
        saved = CakeFMHANondetKcpSaved.from_tensors(context, ctx.saved_tensors, ctx.scale, ctx.pending, ctx.kv_dtypes)
        # an unused output: zeros keep the collectives of every rank matched (of out's shape: under split="heads"
        # the saved out is the call outputs')
        if dout is None:
            dout = torch.zeros(_shape(context), dtype=_BF16, device=context.device)
        # needs_input_grad is fixed at forward time: a backward that does not run the start node (for example
        # torch.autograd.grad(out, q)) would issue reductions that nothing waits.  Every rank makes the same call.
        need_kv = bool(ctx.needs_input_grad[1]) and _will_run(ctx.next_functions[1][0])
        dq, _ = _backward_start(dout, saved, need_kv, "cake_fmha_nondet_kcp")
        ctx.pending = None
        dtoken = torch.empty(0, dtype=_FP32, device=context.device) if need_kv else None
        return (dq if ctx.needs_input_grad[0] else None, dtoken, None, None, None, None)


def _ancestors(roots: list[Any], stop: set[int]) -> list[Any]:
    seen: set[int] = set()
    found: list[Any] = []
    stack = [n for n in roots if n is not None]
    while stack and len(found) < _ORDER_WALK_LIMIT:
        node = stack.pop()
        if id(node) in seen or id(node) in stop:
            continue
        seen.add(id(node))
        found.append(node)
        stack.extend(nxt for nxt, _ in node.next_functions if nxt is not None)
    return found


def _order_checks(ctx: CakeFMHANondetKcpContext, token: torch.Tensor, tensors: list[Any]) -> None:
    """The creation-order warning (always) and the ``debug_order`` hooks."""
    start = token.grad_fn
    if start is None:
        return
    nodes = [t.grad_fn for t in tensors if isinstance(t, torch.Tensor) and t.grad_fn is not None]
    try:
        start_nr = start._sequence_nr()
        early = [n.name() for n in nodes if n._sequence_nr() < start_nr]
    except AttributeError:  # private API absent: no warning
        early = []
    if early:
        _warn_once(
            "order",
            "cake_fmha_nondet_kcp: the last op of q (or of an overlap_with tensor) was created before "
            f"cake_fmha_nondet_train_kcp_start ({', '.join(early)}); its backward then runs after the dK / dV "
            "reduction wait and does not overlap it.  Create the key / value path and the start first, then the "
            "query path.",
        )
    if not ctx.debug_order:
        return
    kv_side = _ancestors([start], set())
    q_side = _ancestors(nodes, {id(n) for n in kv_side})
    # the graph task (backward call) the start node ran in: a long-lived node of the query side (a weight's
    # AccumulateGrad shared with a later micro-batch) also runs in later backward calls, which are not this call's
    state: dict[str, Any] = {"task": None}
    late: list[str] = []
    ctx.order_reports.append(late)
    task_id = getattr(torch._C, "_current_graph_task_id", lambda: -1)
    handles: list[Any] = []

    def remove_hooks() -> None:
        for handle in handles:
            handle.remove()
        handles.clear()

    def on_start(grad_outputs):
        state["task"] = task_id()
        # the hooks of this call are removed when its backward call ends (long-lived nodes, such as a weight's
        # AccumulateGrad, would otherwise collect one hook per step)
        torch.autograd.Variable._execution_engine.queue_callback(remove_hooks)

    handles.append(start.register_prehook(on_start))
    for node in q_side:
        name = node.name()

        def on_node(grad_outputs, name=name):
            if state["task"] is not None and task_id() == state["task"]:
                late.append(name)
                if len(late) == 1:
                    warnings.warn(
                        f"cake_fmha_nondet_kcp debug_order: {name} ran after the start node (the reduction wait)",
                        UserWarning,
                        stacklevel=2,
                    )

        handles.append(node.register_prehook(on_node))


# ----------------------------------------------------------------------------------------------------------------
# Entry points


@torch.compiler.disable
def cake_fmha_nondet_train_kcp_start(k: torch.Tensor, v: torch.Tensor, ctx: Any) -> CakeFMHANondetKcpHandle:
    """The autograd start: validate, then issue the all-gathers (see the facade)."""
    ctx = _start_checks(k, v, ctx, "cake_fmha_nondet_train_kcp_start")
    if ctx.debug_sequence:
        grad = torch.is_grad_enabled() and (k.requires_grad or v.requires_grad)
        _check_sequence(ctx, "start", (grad, str(k.dtype), str(v.dtype)))
    holder: dict[str, Any] = {}
    token = CakeFMHANondetKcpStartFunction.apply(k, v, ctx, holder)
    return CakeFMHANondetKcpHandle(ctx, token, holder["state"], autograd=True)


def _attention_checks(q: Any, handle: Any, attn_forward: Any, entry: str, autograd: bool):
    if not isinstance(handle, CakeFMHANondetKcpHandle):
        raise ValueError(f"{entry}: kv must be a CakeFMHANondetKcpHandle, got {type(handle).__name__}")
    ctx = handle.context
    if handle.autograd is not autograd:
        other = "cake_fmha_nondet_train_kcp_start" if autograd else "cake_fmha_nondet_train_kcp_gather_start"
        raise ValueError(f"{entry} takes a handle of {other}")
    if handle.consumed:
        if _recomputing():
            raise RuntimeError(
                f"{entry}: the handle was consumed by the original forward, so this checkpoint recompute cannot "
                "gather again.  Supported forms: no checkpoint, or one non-reentrant (or reentrant) checkpoint region "
                "that contains both cake_fmha_nondet_train_kcp_start and the attention call."
            )
        raise RuntimeError(f"{entry}: this handle was already consumed (one attention call per start)")
    _refuse_capture(ctx, entry)
    if _cuda(ctx) and torch.cuda.current_stream(ctx.device) != handle.stream:
        raise ValueError(f"{entry}: the current stream differs from the stream of the start")
    _check_tensor("q", q, ctx, (_BF16,))
    if not callable(attn_forward):
        raise ValueError(
            f"{entry}: attn_forward must be a callable (q, k, v, *, causal, softmax_scale) -> (out, lse), got "
            f"{type(attn_forward).__name__}"
        )
    return ctx


@torch.compiler.disable
def cake_fmha_nondet_kcp(
    q: torch.Tensor,
    kv: CakeFMHANondetKcpHandle,
    *,
    attn_forward: Callable[..., Any],
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    overlap_with: tuple[torch.Tensor, ...] = (),
):
    """The autograd attention entry (see the facade)."""
    entry = "cake_fmha_nondet_kcp"
    ctx = _attention_checks(q, kv, attn_forward, entry, autograd=True)
    scale = _scale(softmax_scale, ctx.head_dim)
    if not isinstance(overlap_with, (tuple, list)):
        raise ValueError(f"{entry}: overlap_with must be a tuple of tensors, got {type(overlap_with).__name__}")
    if _recomputing() and ctx.kv_backward == "regather":
        _warn_once(
            "regather_recompute",
            f"{entry}: kv_backward='regather' under a checkpoint recompute gathers the keys and values twice "
            "(once in the recompute, once in the backward); use kv_backward='keep' inside checkpointed regions.",
        )
    state = kv._take()
    out, lse = CakeFMHANondetKcpAttentionFunction.apply(q, kv.token, state, ctx, attn_forward, scale)
    if torch.is_grad_enabled() and not _recomputing():
        _order_checks(ctx, kv.token, [q, *overlap_with])
    return (out, lse) if return_lse else out


@torch.compiler.disable
def cake_fmha_nondet_train_kcp_gather_start(k: torch.Tensor, v: torch.Tensor, ctx: Any) -> CakeFMHANondetKcpHandle:
    """The explicit start: validate, then issue the all-gathers (see the facade)."""
    ctx = _start_checks(k, v, ctx, "cake_fmha_nondet_train_kcp_gather_start")
    if ctx.debug_sequence:
        _check_sequence(ctx, "start", (True, str(k.dtype), str(v.dtype)))
    with torch.no_grad():
        state = _gather_start(k, v, ctx)
    return CakeFMHANondetKcpHandle(ctx, None, state, autograd=False)


@torch.compiler.disable
def cake_fmha_nondet_train_kcp_forward(
    q: torch.Tensor,
    kv: CakeFMHANondetKcpHandle,
    *,
    attn_forward: Callable[..., Any],
    softmax_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, CakeFMHANondetKcpSaved]:
    """The explicit forward (see the facade)."""
    entry = "cake_fmha_nondet_train_kcp_forward"
    ctx = _attention_checks(q, kv, attn_forward, entry, autograd=False)
    scale = _scale(softmax_scale, ctx.head_dim)
    state = kv._take()
    with torch.no_grad():
        return _forward(q, state, ctx, attn_forward, scale)


@torch.compiler.disable
def cake_fmha_nondet_train_kcp_backward_start(
    dout: torch.Tensor, saved: CakeFMHANondetKcpSaved
) -> tuple[torch.Tensor, CakeFMHANondetKcpPending]:
    """The explicit backward, up to the reductions' issue (see the facade)."""
    entry = "cake_fmha_nondet_train_kcp_backward_start"
    if not isinstance(saved, CakeFMHANondetKcpSaved):
        raise ValueError(f"{entry}: saved must be a CakeFMHANondetKcpSaved, got {type(saved).__name__}")
    if saved.consumed:
        raise RuntimeError(f"{entry}: this saved set was already consumed (one backward per forward)")
    _refuse_capture(saved.context, entry)
    _same_stream(saved.context, saved.stream, entry, "the forward")
    with torch.no_grad():
        return _backward_start(dout, saved, True, entry, (_FP32, _FP32))


@torch.compiler.disable
def cake_fmha_nondet_train_kcp_backward_finish(
    pending: CakeFMHANondetKcpPending,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The explicit finish: wait the reductions, return the FP32 ``(dk, dv)`` (see the facade)."""
    with torch.no_grad():
        return _finish(pending, (_FP32, _FP32), "cake_fmha_nondet_train_kcp_backward_finish", check_stream=True)


def cake_fmha_nondet_train_kcp_torch_cudnn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    softmax_scale: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """A non-Cake ``attn_forward``: PyTorch's private cuDNN attention op (see the facade)."""
    if causal and q.shape[1] != k.shape[1]:
        raise ValueError(
            f"the cuDNN op's causal mask is top-left: it needs Sq == Skv, got Sq = {q.shape[1]}, Skv = {k.shape[1]}"
        )
    batch, sq, heads = q.shape[0], q.shape[1], q.shape[2]
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    result = torch.ops.aten._scaled_dot_product_cudnn_attention.default(
        qh, kh, vh, None, True, 0.0, causal, False, scale=softmax_scale
    )
    return result[0].transpose(1, 2), result[1].reshape(batch, heads, sq)
