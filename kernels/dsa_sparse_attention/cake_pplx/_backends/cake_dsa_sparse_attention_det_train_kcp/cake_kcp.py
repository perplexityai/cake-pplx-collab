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

The context-parallel (KCP) engine of the deterministic DSA sparse-attention training package: the rope form
(``q_latent`` / ``q_rope`` against packed ``[S, 576]`` key rows) over a ``torch.distributed`` group of ``W`` ranks,
each rank holding ``T`` tokens of one sequence of ``S = W * T`` tokens.

One call per (layer, micro-batch) has two halves:

* the start (:func:`cake_dsa_sparse_attention_det_train_kcp_start`, or the explicit
  :func:`cake_dsa_sparse_attention_det_train_kcp_gather_start`) issues an asynchronous all-gather of the rank's
  BF16 key rows (and, first, of its optional indexer keys) into a per-call rank-major buffer ``[S, 576]`` and
  returns a handle;
* the attention (:func:`cake_dsa_sparse_attention_det_kcp`, or the explicit
  :func:`cake_dsa_sparse_attention_det_train_kcp_forward`) waits the gathers on the current stream and runs the
  single-rank forward over the gathered rows; its backward runs the single-rank backward into a per-call zeroed FP32
  accumulator and issues the dK / dV reduction at once (an all-to-all of the FP32 partial blocks); the start's
  backward (or :func:`cake_dsa_sparse_attention_det_train_kcp_backward_finish`) waits it and sums the received
  blocks in one fixed-order FP32 reduction into this rank's FP32 rows.

The autograd form is two ``torch.autograd.Function`` nodes joined by a 0-element token: the start node is created
before the caller's query path, so the engine runs the query path's backward (and every other node created after
the start) between the reduction issue and the wait.  The autograd Functions call the same internal halves as the
explicit entries, so both forms run the same kernels and collectives.

All compute runs on the caller's current stream; the collectives are ``async_op=True`` works on the group's stream,
and every wait is a stream wait (no host synchronization).  The single-rank kernels are those of the sibling package
``cake_dsa_sparse_attention_det_train`` (``_single_rank``), whose outputs repeat bit for bit.  The collectives move
data only (no NCCL sum) and the cross-rank sum has one fixed order, so every output repeats bit for bit for the same
inputs, ``W``, layout, architecture, package version and PyTorch build, whatever the schedule (autograd or explicit,
``overlap``, ``kv_backward``) or an activation-checkpoint recompute.  Nothing raises or warns under
``torch.use_deterministic_algorithms(True)``.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Optional, Sequence

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from . import _single_rank

D_LATENT = 512
D_ROPE = 64
KV_COLS = D_LATENT + D_ROPE
LAYOUTS = ("contiguous", "zigzag")
KV_BACKWARD_MODES = ("keep", "regather")
# an NCCL sum (reduce-scatter) has no fixed order: the deterministic package reduces with an all-to-all only
DKV_REDUCE_MODES = ("all_to_all",)
# the single-rank det backward's integer accumulator indexes S_dst * 576 elements in int32
MAX_ROWS = (2**31 - 1) // KV_COLS

_BF16 = torch.bfloat16
_FP32 = torch.float32

# the notices this process has issued once (``regather`` under a recompute)
_WARNED: set[str] = set()


def _ops(ctx: "CakeDSASparseAttentionDetKcpContext") -> Any:
    """The single-rank forward / backward the engine runs: the sibling backend's ``cake_backend`` module, or the
    context's test operations."""
    if ctx._ops is not None:
        return ctx._ops
    return _single_rank.module("cake_backend")


def _shown(value: Any) -> str:
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    return f"a {type(value).__name__}"


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a Python bool, got {_shown(value)}")
    return value


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"{name} must be a Python int >= {minimum}, got {_shown(value)}"
        )
    return int(value)


def _check_choice(name: str, value: Any, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got {_shown(value)}")
    return value


def _in_backward() -> bool:
    """Whether the call runs inside a backward pass (a checkpoint recompute)."""
    task = getattr(torch._C, "_current_graph_task_id", None)
    return task is not None and task() != -1


def _current_stream(device: torch.device) -> Optional[torch.cuda.Stream]:
    return torch.cuda.current_stream(device) if device.type == "cuda" else None


def _refuse_capture(device: torch.device, entry: str) -> None:
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise NotImplementedError(
            f"{entry}: CUDA-graph capture is not supported (every collective of a call would have to be issued and "
            "waited inside one capture); run the KCP entries eagerly"
        )


# This package's module prefix (the vendored name of a vendored copy).
_PACKAGE = __name__.rpartition(".")[0]


def _caller_stacklevel() -> int:
    """The ``stacklevel`` of the nearest frame outside this package, ``cake_pplx`` and ``torch``, for a warning
    issued by the function that calls this one (the caller of the entry point, also through the facade, the
    ``torch.compiler.disable`` wrapper and an autograd backward)."""
    frame = inspect.currentframe()
    level = 0
    while frame is not None:
        parent = frame.f_back
        level += 1
        if parent is not None:
            name = str(parent.f_globals.get("__name__", ""))
            if not any(
                name == prefix or name.startswith(prefix + ".")
                for prefix in (_PACKAGE, "cake_pplx", "torch")
            ):
                return level
        frame = parent
    return 2


def _warn(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=_caller_stacklevel())


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    _warn(message)


# ---------------------------------------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------------------------------------


class CakeDSASparseAttentionDetKcpContext:
    """One rank's KCP context: the group, the geometry and the collective sequence of every call built on it.

    Attributes: ``group``, ``rank``, ``world_size`` (``W``), ``device``, ``tokens_per_rank`` (``T``), ``layout``,
    ``index_key_dim``, ``kv_backward``, ``dkv_reduce``, ``overlap``, ``debug_sequence``, ``debug_order``;
    ``num_rows`` (``S = W * T``, the gathered rows) and ``visible_rows`` (the rows the single-rank kernels get:
    ``(rank + 1) * T`` with ``"contiguous"``, ``S`` with ``"zigzag"``).  Reusable by every layer and micro-batch of the
    same geometry; it holds no per-call buffer.
    """

    def __init__(
        self,
        *,
        group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
        tokens_per_rank: int,
        layout: str,
        index_key_dim: int,
        kv_backward: str,
        dkv_reduce: str,
        overlap: bool,
        debug_sequence: bool,
        debug_order: bool,
        ops: Any = None,
    ) -> None:
        self.group = group
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.tokens_per_rank = tokens_per_rank
        self.layout = layout
        self.index_key_dim = index_key_dim
        self.kv_backward = kv_backward
        self.dkv_reduce = dkv_reduce
        self.overlap = overlap
        self.debug_sequence = debug_sequence
        self.debug_order = debug_order
        self.num_rows = world_size * tokens_per_rank
        self.visible_rows = (
            (rank + 1) * tokens_per_rank if layout == "contiguous" else self.num_rows
        )
        self._ops = ops
        self._sequence = 0
        self._order_records: list[list[str]] = []
        # zigzag: int32 [S + 2], entry 1 + p = the gathered row of position p, entries 0 and S + 1 = -1 (a position
        # below 0 or at or past S is an empty slot)
        self._row_of_position: Optional[torch.Tensor] = None
        if layout == "zigzag":
            self._row_of_position = _zigzag_row_table(
                world_size, tokens_per_rank, device
            )

    def order_records(self) -> list[list[str]]:
        """With ``debug_order=True``: one list per autograd attention call on this context, in call order, of the
        names of the query-path backward nodes that ran after that call's start node (the reduction wait).  An empty
        list means every one of them ran under the reduction.  The query path is every node reachable from
        ``q_latent``, ``q_rope`` and ``overlap_with`` that is not also reachable from the start node (a fused
        projection that feeds both the key rows and the queries counts as the key path).  Records fill during the
        backward; without ``debug_order`` the list stays empty."""
        return [list(record) for record in self._order_records]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(rank={self.rank}, world_size={self.world_size}, device={self.device}, "
            f"tokens_per_rank={self.tokens_per_rank}, layout={self.layout!r}, index_key_dim={self.index_key_dim}, "
            f"kv_backward={self.kv_backward!r}, dkv_reduce={self.dkv_reduce!r}, overlap={self.overlap})"
        )


def _zigzag_row_table(W: int, T: int, device: torch.device) -> torch.Tensor:
    """int32 ``[S + 2]``: entry ``1 + p`` is the rank-major gathered row of global position ``p`` under the zigzag
    layout (``2 W`` chunks of ``c = T / 2`` positions; rank ``r`` holds chunk ``r`` then chunk ``2 W - 1 - r``);
    entries ``0`` and ``S + 1`` are ``-1``.  Position ``p`` in chunk ``k = p // c`` lands on row ``p + c * k`` for
    ``k < W`` and on row ``p + c * (4 W - 1 - 3 k)`` otherwise."""
    S, c = W * T, T // 2
    position = torch.arange(S, dtype=torch.int64, device=device)
    chunk = torch.div(position, c, rounding_mode="floor")
    row = position + c * torch.where(chunk < W, chunk, 4 * W - 1 - 3 * chunk)
    table = torch.full((S + 2,), -1, dtype=torch.int32, device=device)
    table[1 : S + 1] = row.to(torch.int32)
    return table


def cake_dsa_sparse_attention_det_train_kcp_build_context(
    group: Any,
    rank: int,
    device: Any,
    *,
    tokens_per_rank: int,
    layout: str,
    index_key_dim: int = 0,
    kv_backward: str = "keep",
    dkv_reduce: str = "all_to_all",
    overlap: bool = True,
    debug_sequence: bool = False,
    debug_order: bool = False,
    _kcp_test_ops: Any = None,
) -> CakeDSASparseAttentionDetKcpContext:
    """This rank's KCP context (see :class:`CakeDSASparseAttentionDetKcpContext`).

    Every argument is validated here, before any collective; no default depends on the rank.  ``group`` is an
    initialized ``torch.distributed`` process group (``None``: the default group) of ``W`` ranks and ``rank`` this
    process's rank in it (checked against ``dist.get_rank(group)``).  ``layout`` (required): ``"contiguous"`` (rank
    ``r`` holds positions ``[r T, (r + 1) T)``) or ``"zigzag"`` (``2 W`` chunks of ``T / 2`` positions; rank ``r``
    holds chunk ``r`` then chunk ``2 W - 1 - r``; ``T`` even).  ``index_key_dim``: 0, or the width of the BF16
    indexer keys every call gathers first.  ``kv_backward``: ``"keep"`` (the gathered rows are saved for the
    backward) or ``"regather"`` (the backward gathers them again).  ``dkv_reduce``: ``"all_to_all"`` only (FP32
    partials and one fixed-order sum on the receiver; an NCCL reduce-scatter has no fixed summation order and
    raises ``ValueError``).  ``W * T`` is at most :data:`MAX_ROWS` (3,728,270 rows: the single-rank backward's
    integer accumulator).  ``overlap=False`` keeps the kernels and collectives and waits each collective right after
    its issue.  ``debug_sequence=True`` (tests only) compares a signature of every collective across the ranks before
    issuing it (one host synchronization each).  ``debug_order=True`` records the backward node order
    (:meth:`~CakeDSASparseAttentionDetKcpContext.order_records`).  ``_kcp_test_ops`` (tests only): an object with
    the single-rank backend's ``forward`` / ``backward`` (including ``out`` / ``lse`` / ``o_lo`` and
    ``o_lo_scratch``) that the engine runs instead (device-free engine tests)."""
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError(
            "cake_dsa_sparse_attention_det_train_kcp_build_context needs an initialized torch.distributed "
            "process group"
        )
    rank = _check_int("rank", rank, 0)
    tokens_per_rank = _check_int("tokens_per_rank", tokens_per_rank, 1)
    layout = _check_choice("layout", layout, LAYOUTS)
    index_key_dim = _check_int("index_key_dim", index_key_dim, 0)
    kv_backward = _check_choice("kv_backward", kv_backward, KV_BACKWARD_MODES)
    if dkv_reduce == "reduce_scatter":
        raise ValueError(
            "dkv_reduce='reduce_scatter' is not deterministic (an NCCL sum has no fixed order); the deterministic "
            "package reduces with dkv_reduce='all_to_all' (the non-deterministic package "
            "cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp takes 'reduce_scatter')"
        )
    dkv_reduce = _check_choice("dkv_reduce", dkv_reduce, DKV_REDUCE_MODES)
    overlap = _check_bool("overlap", overlap)
    debug_sequence = _check_bool("debug_sequence", debug_sequence)
    debug_order = _check_bool("debug_order", debug_order)
    world_size = int(dist.get_world_size(group))
    group_rank = int(dist.get_rank(group))
    if group_rank != rank:
        raise ValueError(
            f"rank {rank} does not match this process's rank {group_rank} in the group (-1: not a member)"
        )
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if _kcp_test_ops is None and device.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {device}")
    if layout == "zigzag" and tokens_per_rank % 2:
        raise ValueError(
            f"layout='zigzag' cuts every rank's tokens into two chunks: tokens_per_rank must be even, got "
            f"{tokens_per_rank}"
        )
    if world_size * tokens_per_rank > MAX_ROWS:
        raise ValueError(
            f"world_size * tokens_per_rank = {world_size * tokens_per_rank} rows exceed {MAX_ROWS}: the single-rank "
            f"deterministic backward indexes rows * {KV_COLS} accumulator elements in int32"
        )
    return CakeDSASparseAttentionDetKcpContext(
        group=group,
        rank=rank,
        world_size=world_size,
        device=device,
        tokens_per_rank=tokens_per_rank,
        layout=layout,
        index_key_dim=index_key_dim,
        kv_backward=kv_backward,
        dkv_reduce=dkv_reduce,
        overlap=overlap,
        debug_sequence=debug_sequence,
        debug_order=debug_order,
        ops=_kcp_test_ops,
    )


def _check_context(ctx: Any) -> CakeDSASparseAttentionDetKcpContext:
    if not isinstance(ctx, CakeDSASparseAttentionDetKcpContext):
        raise TypeError(
            "ctx must come from cake_dsa_sparse_attention_det_train_kcp_build_context, got "
            f"{type(ctx).__name__}"
        )
    return ctx


def cake_dsa_sparse_attention_det_train_kcp_local_positions(
    ctx: CakeDSASparseAttentionDetKcpContext,
) -> torch.Tensor:
    """int64 ``[T]`` on ``ctx.device``: the global positions of this rank's tokens in their local order (for RoPE and
    the indexer's offsets).  Contiguous: ``[r T, (r + 1) T)``; zigzag: chunk ``r`` then chunk ``2 W - 1 - r``."""
    ctx = _check_context(ctx)
    T, r, W = ctx.tokens_per_rank, ctx.rank, ctx.world_size
    if ctx.layout == "contiguous":
        return torch.arange(r * T, (r + 1) * T, dtype=torch.int64, device=ctx.device)
    c = T // 2
    first = torch.arange(r * c, (r + 1) * c, dtype=torch.int64, device=ctx.device)
    second = torch.arange(
        (2 * W - 1 - r) * c, (2 * W - r) * c, dtype=torch.int64, device=ctx.device
    )
    return torch.cat((first, second))


def _check_sequence(ctx: CakeDSASparseAttentionDetKcpContext, kind: str) -> None:
    """``debug_sequence``: before a collective, all ranks compare its sequence number and kind (one host sync)."""
    if not ctx.debug_sequence:
        return
    ctx._sequence += 1
    mine = (ctx._sequence, kind)
    every: list[Any] = [None] * ctx.world_size
    dist.all_gather_object(every, mine, group=ctx.group)
    if any(tuple(item) != mine for item in every):
        raise RuntimeError(
            f"KCP collective sequence differs across the ranks of the group: {every}"
        )


def _all_gather(
    ctx: CakeDSASparseAttentionDetKcpContext,
    out: torch.Tensor,
    inp: torch.Tensor,
    kind: str,
) -> Any:
    _check_sequence(ctx, kind)
    return dist.all_gather_into_tensor(out, inp, group=ctx.group, async_op=True)


# ---------------------------------------------------------------------------------------------------------------------
# Handle (user-facing) and reduction mailbox (internal)
# ---------------------------------------------------------------------------------------------------------------------


class CakeDSASparseAttentionDetKcpPending:
    """The dK / dV reduction mailbox of one call: the reduction work, its receive buffer and a reference to the FP32
    accumulator it reads, held until the wait.  The autograd form shares it between the start node and the attention
    node (it is the only object either node keeps besides its saved tensors); the explicit form returns it from
    :func:`cake_dsa_sparse_attention_det_train_kcp_backward_start` as ``pending``.  Its buffers are released by
    :func:`cake_dsa_sparse_attention_det_train_kcp_backward_finish` (or the start node's backward)."""

    def __init__(self, ctx: CakeDSASparseAttentionDetKcpContext) -> None:
        self.ctx = ctx
        self._works: list[Any] = []
        self._recv: Optional[torch.Tensor] = None
        self._send: Optional[torch.Tensor] = None
        self._sources = 0
        self._stream: Optional[torch.cuda.Stream] = None
        self._issued = False

    @property
    def issued(self) -> bool:
        """Whether a reduction is in flight (issued and not yet finished)."""
        return self._issued

    def _wait(self) -> None:
        for work in self._works:
            work.wait()
        self._works = []

    def _finish(self) -> torch.Tensor:
        if not self._issued:
            raise RuntimeError(
                "no dK / dV reduction is pending: it was finished already or never issued"
            )
        if _current_stream(self.ctx.device) != self._stream:
            raise ValueError(
                "finish the dK / dV reduction on the stream that issued it (the attention backward's stream)"
            )
        self._wait()
        recv = self._recv
        if self._sources <= 1:
            rows = recv
        else:
            # one fused reduction over the stacked source blocks (source-rank order in memory); PyTorch's reduction
            # kernel adds no value with an atomic and combines its partials in an order fixed by its launch
            # configuration, so the sum repeats bit for bit for the same shapes, device and PyTorch build
            rows = torch.sum(
                recv.view(self._sources, self.ctx.tokens_per_rank, KV_COLS), dim=0
            )
        self._recv = None
        self._send = None
        self._sources = 0
        self._stream = None
        self._issued = False
        return rows


class CakeDSASparseAttentionDetKcpHandle:
    """The gathers of one (layer, micro-batch) call, from :func:`cake_dsa_sparse_attention_det_train_kcp_start`
    (autograd) or :func:`cake_dsa_sparse_attention_det_train_kcp_gather_start` (explicit).  Pass it as ``kv`` to
    the attention entry of the same form; that call waits the gathers and takes the gathered rows out of the handle
    (consumed once: a second attention call with it raises).  ``index_keys()`` gives the gathered indexer keys before
    the attention call.  Attributes: ``ctx``, ``autograd``, ``token`` (the autograd form's 0-element edge, ``None``
    once consumed or in the explicit form), ``consumed``."""

    def __init__(
        self, ctx: CakeDSASparseAttentionDetKcpContext, *, autograd: bool
    ) -> None:
        self.ctx = ctx
        self.autograd = autograd
        self.token: Optional[torch.Tensor] = None
        self._gathered: Optional[torch.Tensor] = None
        self._gathered_index: Optional[torch.Tensor] = None
        self._index_keys: Optional[torch.Tensor] = None
        self._send: Optional[torch.Tensor] = None
        self._index_work: Any = None
        self._kv_work: Any = None
        self._stream: Optional[torch.cuda.Stream] = None
        self._mailbox = CakeDSASparseAttentionDetKcpPending(ctx)
        self._consumed = False

    @property
    def consumed(self) -> bool:
        return self._consumed

    def _check_stream(self) -> None:
        if _current_stream(self.ctx.device) != self._stream:
            raise ValueError(
                "the KCP handle was started on another stream: call the attention (and index_keys) on the stream "
                "that was current at the start"
            )

    def _wait_gathers(self) -> None:
        if self._index_work is not None:
            self._index_work.wait()
            self._index_work = None
        if self._kv_work is not None:
            self._kv_work.wait()
            self._kv_work = None

    def index_keys(self, *, wait_all: bool = True) -> torch.Tensor:
        """The gathered indexer keys: BF16 ``[S, index_key_dim]`` in position order (row ``p`` = global position
        ``p``; contiguous: the gathered buffer itself, zigzag: one reordering copy).  Call it before the attention
        call, on the start's stream.  ``wait_all=True`` (default) waits every gather of the handle first, so no
        gather runs under the caller's indexer; ``False`` waits the indexer-key gather only (the key-row gather may
        still run).  Later calls before the attention call return the same tensor; once the attention call has
        consumed the handle, ``index_keys()`` raises ``RuntimeError`` (keep the returned tensor instead)."""
        if self._consumed:
            raise RuntimeError(
                "index_keys(): the attention call has consumed this handle"
            )
        _check_bool("wait_all", wait_all)
        self._check_stream()
        if self._index_keys is None and self._gathered_index is None:
            raise ValueError(
                "index_keys(): this handle gathered no indexer keys (the context has index_key_dim=0)"
            )
        if wait_all:
            self._wait_gathers()
        elif self._index_work is not None:
            self._index_work.wait()
            self._index_work = None
        if self._index_keys is not None:
            return self._index_keys
        keys = self._gathered_index
        table = self.ctx._row_of_position
        if table is not None:
            keys = keys.index_select(0, table[1 : self.ctx.num_rows + 1])
        self._index_keys = keys
        self._gathered_index = None
        return keys


def _check_kv_rows(ctx: CakeDSASparseAttentionDetKcpContext, kv_rows: Any) -> None:
    if not isinstance(kv_rows, torch.Tensor):
        raise TypeError(f"kv_rows must be a tensor, got {type(kv_rows).__name__}")
    if kv_rows.dtype not in (_BF16, _FP32):
        raise ValueError(f"kv_rows must be BF16 or FP32, got {kv_rows.dtype}")
    shape = (ctx.tokens_per_rank, KV_COLS)
    if tuple(kv_rows.shape) != shape:
        raise ValueError(
            f"kv_rows must be [tokens_per_rank, {KV_COLS}] = {list(shape)} (latent 0:{D_LATENT}, rope "
            f"{D_LATENT}:{KV_COLS}), got {list(kv_rows.shape)}"
        )
    if kv_rows.device != ctx.device:
        raise ValueError(f"kv_rows is on {kv_rows.device}, the context on {ctx.device}")


def _check_index_k(ctx: CakeDSASparseAttentionDetKcpContext, index_k: Any) -> None:
    D = ctx.index_key_dim
    if D == 0:
        if index_k is not None:
            raise ValueError(
                "the context has index_key_dim=0: pass no index_k (the context fixes the collective sequence)"
            )
        return
    if not isinstance(index_k, torch.Tensor):
        raise ValueError(
            f"the context has index_key_dim={D}: every call passes index_k, BF16 [tokens_per_rank, {D}]"
        )
    if index_k.dtype != _BF16 or tuple(index_k.shape) != (ctx.tokens_per_rank, D):
        raise ValueError(
            f"index_k must be BF16 [{ctx.tokens_per_rank}, {D}], got {index_k.dtype} {list(index_k.shape)}"
        )
    if index_k.device != ctx.device:
        raise ValueError(f"index_k is on {index_k.device}, the context on {ctx.device}")


def _issue_gathers(
    handle: CakeDSASparseAttentionDetKcpHandle,
    kv_rows: torch.Tensor,
    index_k: Optional[torch.Tensor],
    entry: str,
) -> None:
    """Validate, then issue the indexer-key gather (if any) and the key-row gather into per-call buffers."""
    ctx = handle.ctx
    _check_kv_rows(ctx, kv_rows)
    _check_index_k(ctx, index_k)
    _refuse_capture(ctx.device, entry)
    send = kv_rows.detach()
    if send.dtype != _BF16 or not send.is_contiguous():
        send = send.to(_BF16).contiguous()
    gathered = torch.empty((ctx.num_rows, KV_COLS), dtype=_BF16, device=ctx.device)
    handle._stream = _current_stream(ctx.device)
    if index_k is not None:
        gathered_index = torch.empty(
            (ctx.num_rows, ctx.index_key_dim), dtype=_BF16, device=ctx.device
        )
        handle._index_work = _all_gather(
            ctx, gathered_index, index_k.detach().contiguous(), "all_gather_index_keys"
        )
        handle._gathered_index = gathered_index
    handle._kv_work = _all_gather(ctx, gathered, send, "all_gather_kv")
    handle._gathered = gathered
    handle._send = send
    if not ctx.overlap:
        handle._wait_gathers()


# ---------------------------------------------------------------------------------------------------------------------
# Forward and backward halves (shared by the autograd Functions and the explicit entries)
# ---------------------------------------------------------------------------------------------------------------------


class CakeDSASparseAttentionDetKcpSaved:
    """What the explicit forward keeps for its backward: the queries, the mapped key rows of ``indices``, the row
    lengths (the caller's ``topk_length``, or the ones the forward derived), ``out``, ``lse``, ``o_lo`` and the
    gathered rows (``kv_backward="keep"``) or this rank's BF16 rows (``"regather"``).
    Consumed once by :func:`cake_dsa_sparse_attention_det_train_kcp_backward_start`, which releases it (the backward
    uses the storage of ``o_lo`` for its integer accumulator)."""

    __slots__ = (
        "ctx",
        "q_latent",
        "q_rope",
        "rows",
        "topk_length",
        "out",
        "lse",
        "o_lo",
        "kv",
        "softmax_scale",
        "mailbox",
        "spent",
    )

    def __init__(
        self,
        *,
        ctx: CakeDSASparseAttentionDetKcpContext,
        q_latent: Optional[torch.Tensor],
        q_rope: Optional[torch.Tensor],
        rows: Optional[torch.Tensor],
        topk_length: Optional[torch.Tensor],
        out: Optional[torch.Tensor],
        lse: Optional[torch.Tensor],
        o_lo: Optional[torch.Tensor],
        kv: Optional[torch.Tensor],
        softmax_scale: Optional[float],
        mailbox: "CakeDSASparseAttentionDetKcpPending",
        spent: bool = False,
    ) -> None:
        self.ctx = ctx
        self.q_latent = q_latent
        self.q_rope = q_rope
        self.rows = rows
        self.topk_length = topk_length
        self.out = out
        self.lse = lse
        self.o_lo = o_lo
        self.kv = kv
        self.softmax_scale = softmax_scale
        self.mailbox = mailbox
        self.spent = bool(spent)


def _check_queries(
    ctx: CakeDSASparseAttentionDetKcpContext,
    q_latent: Any,
    q_rope: Any,
    indices: Any,
    topk_length: Any,
) -> None:
    T = ctx.tokens_per_rank
    for name, t in (("q_latent", q_latent), ("q_rope", q_rope), ("indices", indices)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(t).__name__}")
        if t.device != ctx.device:
            raise ValueError(f"{name} is on {t.device}, the context on {ctx.device}")
    if q_latent.dim() != 3 or int(q_latent.shape[0]) != T:
        raise ValueError(
            f"q_latent must be [tokens_per_rank={T}, H, {D_LATENT}], got {list(q_latent.shape)}"
        )
    if q_rope.dim() != 3 or int(q_rope.shape[0]) != T:
        raise ValueError(
            f"q_rope must be [tokens_per_rank={T}, H, {D_ROPE}], got {list(q_rope.shape)}"
        )
    if indices.dtype != torch.int32 or indices.dim() != 2 or int(indices.shape[0]) != T:
        raise ValueError(
            f"indices must be int32 [tokens_per_rank={T}, topk] global positions, got {indices.dtype} "
            f"{list(indices.shape)}"
        )
    if topk_length is not None and (
        not isinstance(topk_length, torch.Tensor)
        or topk_length.dtype != torch.int32
        or tuple(topk_length.shape) != (T,)
    ):
        raise ValueError(f"topk_length must be None or int32 [{T}]")


def _check_attention_options(key_passes: Any, dkv_direct: Any) -> None:
    if key_passes is not None:
        _check_int("key_passes", key_passes, 1)
    if dkv_direct is not None:
        _check_bool("dkv_direct", dkv_direct)


def _check_dout(
    saved: "CakeDSASparseAttentionDetKcpSaved", dout: Any, entry: str
) -> None:
    """``dout`` of the explicit backward: BF16 with the shape of ``out`` on the context's device, checked before the
    backward's first collective (the re-gather)."""
    out = saved.out
    if not isinstance(dout, torch.Tensor):
        raise TypeError(f"{entry}: dout must be a tensor, got {type(dout).__name__}")
    if dout.dtype != _BF16 or tuple(dout.shape) != tuple(out.shape):
        raise ValueError(
            f"{entry}: dout must be BF16 {list(out.shape)} (the shape of out), got {dout.dtype} {list(dout.shape)}"
        )
    if dout.device != saved.ctx.device:
        raise ValueError(
            f"{entry}: dout is on {dout.device}, the context on {saved.ctx.device}"
        )


def _rows_of(
    ctx: CakeDSASparseAttentionDetKcpContext, indices: torch.Tensor
) -> torch.Tensor:
    """The gathered key rows of global ``indices``: the positions themselves (contiguous), or one int32 gather over
    the context's row table (zigzag; a position below 0 or at or past ``S`` becomes ``-1``)."""
    table = ctx._row_of_position
    if table is None:
        return indices
    slot = indices.clamp(-1, ctx.num_rows).add_(1)
    return table.index_select(0, slot.reshape(-1)).view(indices.shape)


def _consume(
    handle: CakeDSASparseAttentionDetKcpHandle,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wait every gather of the handle on the current stream and take its buffers: ``(gathered, send)``."""
    handle._consumed = True
    handle._wait_gathers()
    gathered, send = handle._gathered, handle._send
    handle._gathered = None
    handle._send = None
    handle._gathered_index = None
    handle._index_keys = None
    handle.token = None
    return gathered, send


def _forward_impl(
    handle: CakeDSASparseAttentionDetKcpHandle,
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    softmax_scale: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor, CakeDSASparseAttentionDetKcpSaved]:
    ctx = handle.ctx
    if ctx.kv_backward == "regather" and _in_backward():
        _warn_once(
            "regather_recompute",
            "cake_dsa_sparse_attention_det_kcp: kv_backward='regather' inside an activation-checkpoint "
            "recompute gathers the key rows twice per backward; use kv_backward='keep' in checkpointed regions",
        )
    # the index map and the row-length vector do not read the gathered rows: they run before the wait, under the
    # gather
    rows = _rows_of(ctx, indices)
    derive = topk_length is None
    if derive:
        # as the single-rank autograd entry: the forward derives the row lengths into this vector, and the backward
        # reads them, so both skip the trailing empty key blocks of short rows
        topk_length = torch.empty(
            (ctx.tokens_per_rank,), dtype=torch.int32, device=ctx.device
        )
    gathered, send = _consume(handle)
    kv = gathered[: ctx.visible_rows]
    out, lse, o_lo = _ops(ctx).forward(
        q_latent,
        q_rope,
        kv[:, :D_LATENT],
        kv[:, D_LATENT:],
        rows,
        topk_length=topk_length,
        softmax_scale=softmax_scale,
        derive_topk_length=derive,
    )
    saved = CakeDSASparseAttentionDetKcpSaved(
        ctx=ctx,
        q_latent=q_latent,
        q_rope=q_rope,
        rows=rows,
        topk_length=topk_length,
        out=out,
        lse=lse,
        o_lo=o_lo,
        kv=gathered if ctx.kv_backward == "keep" else send,
        softmax_scale=softmax_scale,
        mailbox=handle._mailbox,
    )
    return out, lse, saved


def _dkv_accumulator(ctx: CakeDSASparseAttentionDetKcpContext) -> torch.Tensor:
    """The per-call zeroed FP32 accumulator the all-to-all reads: ``visible_rows`` rows (rank ``r`` sends only the
    blocks of ranks ``<= r`` under the contiguous layout)."""
    return torch.zeros((ctx.visible_rows, KV_COLS), dtype=_FP32, device=ctx.device)


def _issue_reduction(
    mailbox: CakeDSASparseAttentionDetKcpPending, acc: torch.Tensor
) -> None:
    ctx = mailbox.ctx
    if mailbox._issued:
        raise RuntimeError(
            "the dK / dV reduction of this call is already pending: finish it before the next backward"
        )
    T, W, r = ctx.tokens_per_rank, ctx.world_size, ctx.rank
    if ctx.layout == "contiguous":
        send_splits = [T] * (r + 1) + [0] * (W - r - 1)
        recv_splits = [0] * r + [T] * (W - r)
    else:
        send_splits = recv_splits = [T] * W
    sources = sum(1 for n in recv_splits if n)
    recv = torch.empty((sources * T, KV_COLS), dtype=_FP32, device=ctx.device)
    _check_sequence(ctx, "all_to_all_dkv")
    work = dist.all_to_all_single(
        recv,
        acc,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=ctx.group,
        async_op=True,
    )
    mailbox._works = [work]
    mailbox._recv = recv
    mailbox._send = acc
    mailbox._sources = sources
    mailbox._stream = _current_stream(ctx.device)
    mailbox._issued = True
    if not ctx.overlap:
        mailbox._wait()


def _backward_impl(
    saved: CakeDSASparseAttentionDetKcpSaved,
    dout: torch.Tensor,
    key_passes: Optional[int],
    dkv_direct: Optional[bool],
    *,
    reduce: bool,
    entry: str,
    replay: bool = False,
    derived_lengths: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The attention backward: (re-gather), the single-rank backward into a zeroed FP32 accumulator, then (``reduce``)
    the reduction issue into the call's mailbox.  The backward uses the storage of ``saved.o_lo`` for its integer
    accumulator (``o_lo_scratch``); ``replay`` (a second backward of an autograd node, ``retain_graph=True``) first
    runs the identical forward into the saved ``out`` / ``lse`` / ``o_lo`` (the same bits; ``derived_lengths``: the
    forward derived ``saved.topk_length``, and the replay derives them again into a fresh vector, as the original
    forward did).  Returns ``(dq_latent, dq_rope)``."""
    ctx = saved.ctx
    _refuse_capture(ctx.device, entry)
    ops = _ops(ctx)
    kv = saved.kv
    acc: Optional[torch.Tensor] = None
    if ctx.kv_backward == "regather":
        gathered = torch.empty((ctx.num_rows, KV_COLS), dtype=_BF16, device=ctx.device)
        work = _all_gather(ctx, gathered, kv, "all_gather_kv_backward")
        if ctx.overlap:
            # the accumulator's zero fill runs under the re-gather
            acc = _dkv_accumulator(ctx)
        work.wait()
        kv = gathered
        del gathered, work
    kv = kv[: ctx.visible_rows]
    if replay:
        lengths = saved.topk_length
        if derived_lengths:
            lengths = torch.empty_like(lengths)
        ops.forward(
            saved.q_latent,
            saved.q_rope,
            kv[:, :D_LATENT],
            kv[:, D_LATENT:],
            saved.rows,
            topk_length=lengths,
            softmax_scale=saved.softmax_scale,
            derive_topk_length=derived_lengths,
            out=saved.out,
            lse=saved.lse,
            o_lo=saved.o_lo,
        )
    if acc is None:
        acc = _dkv_accumulator(ctx)
    dq_latent, dq_rope, _, _ = ops.backward(
        saved.q_latent,
        saved.q_rope,
        kv[:, :D_LATENT],
        kv[:, D_LATENT:],
        saved.rows,
        saved.out,
        saved.o_lo,
        saved.lse,
        dout,
        topk_length=saved.topk_length,
        softmax_scale=saved.softmax_scale,
        key_passes=key_passes,
        dkv_acc=acc,
        dkv_direct=dkv_direct,
        o_lo_scratch=True,
    )
    del kv
    if reduce:
        _issue_reduction(saved.mailbox, acc)
    return dq_latent, dq_rope


# ---------------------------------------------------------------------------------------------------------------------
# Explicit (non-autograd) entries
# ---------------------------------------------------------------------------------------------------------------------


@torch.compiler.disable
def cake_dsa_sparse_attention_det_train_kcp_gather_start(
    kv_rows: torch.Tensor,
    ctx: CakeDSASparseAttentionDetKcpContext,
    *,
    index_k: Optional[torch.Tensor] = None,
) -> CakeDSASparseAttentionDetKcpHandle:
    """Explicit start: issue the gathers of one call (indexer keys first, then the key rows) and return the handle
    for :func:`cake_dsa_sparse_attention_det_train_kcp_forward`.  ``kv_rows``: ``[T, 576]`` BF16 or FP32 (cast
    to a BF16 send buffer), this rank's tokens in local order.  ``index_k``: BF16 ``[T, index_key_dim]`` exactly
    when the context has ``index_key_dim > 0``.  No autograd."""
    ctx = _check_context(ctx)
    handle = CakeDSASparseAttentionDetKcpHandle(ctx, autograd=False)
    with torch.no_grad():
        _issue_gathers(
            handle,
            kv_rows,
            index_k,
            "cake_dsa_sparse_attention_det_train_kcp_gather_start",
        )
    return handle


def _check_handle(
    handle: Any, *, autograd: bool, entry: str
) -> CakeDSASparseAttentionDetKcpHandle:
    if not isinstance(handle, CakeDSASparseAttentionDetKcpHandle):
        raise TypeError(
            f"{entry}: kv must be a handle of cake_dsa_sparse_attention_det_train_kcp_"
            f"{'start' if autograd else 'gather_start'}, got {type(handle).__name__}"
        )
    if handle.autograd != autograd:
        raise ValueError(
            f"{entry}: the handle comes from cake_dsa_sparse_attention_det_train_kcp_"
            f"{'start' if handle.autograd else 'gather_start'}; pair "
            "cake_dsa_sparse_attention_det_train_kcp_start with cake_dsa_sparse_attention_det_kcp and "
            "cake_dsa_sparse_attention_det_train_kcp_gather_start with cake_dsa_sparse_attention_det_train_kcp_forward"
        )
    if handle.consumed:
        if _in_backward():
            raise RuntimeError(
                f"{entry}: an activation-checkpoint recompute re-ran the attention with a handle the original "
                "forward consumed (a checkpointed region that holds the attention but not its start).  Supported: "
                "a non-reentrant torch.utils.checkpoint region that holds both "
                "cake_dsa_sparse_attention_det_train_kcp_start and cake_dsa_sparse_attention_det_kcp (the "
                "recompute gathers again), or no checkpoint around the attention"
            )
        raise RuntimeError(
            f"{entry}: this handle was consumed by an earlier attention call; start one handle per call"
        )
    # a capture on another stream than the start's is refused as a capture, not as a stream mismatch
    _refuse_capture(handle.ctx.device, entry)
    handle._check_stream()
    return handle


@torch.compiler.disable
def cake_dsa_sparse_attention_det_train_kcp_forward(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    handle: CakeDSASparseAttentionDetKcpHandle,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, CakeDSASparseAttentionDetKcpSaved]:
    """Explicit attention forward: wait the handle's gathers on the current stream, run the single-rank forward over
    the gathered rows and return ``(out, lse, saved)``.  ``indices``: int32 ``[T, topk]`` global positions (``-1``:
    empty slot).  No autograd."""
    entry = "cake_dsa_sparse_attention_det_train_kcp_forward"
    handle = _check_handle(handle, autograd=False, entry=entry)
    ctx = handle.ctx
    _check_queries(ctx, q_latent, q_rope, indices, topk_length)
    with torch.no_grad():
        return _forward_impl(
            handle, q_latent, q_rope, indices, topk_length, softmax_scale
        )


@torch.compiler.disable
def cake_dsa_sparse_attention_det_train_kcp_backward_start(
    dout: torch.Tensor,
    saved: CakeDSASparseAttentionDetKcpSaved,
    *,
    key_passes: Optional[int] = None,
    dkv_direct: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor, CakeDSASparseAttentionDetKcpPending]:
    """Explicit attention backward: (re-gather), the single-rank backward into a zeroed FP32 accumulator, then the
    reduction issue.  Returns ``(dq_latent, dq_rope, pending)``; ``saved`` is released (the backward used its
    ``o_lo`` storage as scratch).  Place independent work between this call and
    :func:`cake_dsa_sparse_attention_det_train_kcp_backward_finish`."""
    entry = "cake_dsa_sparse_attention_det_train_kcp_backward_start"
    if not isinstance(saved, CakeDSASparseAttentionDetKcpSaved):
        raise TypeError(
            f"{entry}: saved must come from cake_dsa_sparse_attention_det_train_kcp_forward, got "
            f"{type(saved).__name__}"
        )
    if saved.spent:
        raise RuntimeError(
            f"{entry}: this saved set was consumed by an earlier backward"
        )
    _check_attention_options(key_passes, dkv_direct)
    _check_dout(saved, dout, entry)
    with torch.no_grad():
        dq_latent, dq_rope = _backward_impl(
            saved, dout, key_passes, dkv_direct, reduce=True, entry=entry
        )
    mailbox = saved.mailbox
    for name in saved.__slots__:
        if name not in ("ctx", "mailbox", "spent"):
            setattr(saved, name, None)
    saved.spent = True
    return dq_latent, dq_rope, mailbox


@torch.compiler.disable
def cake_dsa_sparse_attention_det_train_kcp_backward_finish(
    pending: CakeDSASparseAttentionDetKcpPending,
) -> torch.Tensor:
    """Wait the call's dK / dV reduction on the current stream and return this rank's FP32 ``[T, 576]`` rows
    (latent ``0:512``, rope ``512:576``), in local token order."""
    if not isinstance(pending, CakeDSASparseAttentionDetKcpPending):
        raise TypeError(
            "pending must come from cake_dsa_sparse_attention_det_train_kcp_backward_start, got "
            f"{type(pending).__name__}"
        )
    return pending._finish()


# ---------------------------------------------------------------------------------------------------------------------
# Autograd form
# ---------------------------------------------------------------------------------------------------------------------


class CakeDSASparseAttentionDetKcpStartFunction(torch.autograd.Function):
    """Start node: its forward issues the gathers and returns only a 0-element FP32 token (the edge to the attention
    node); its backward waits the call's dK / dV reduction and returns this rank's FP32 rows as the gradient of
    ``kv_rows`` (autograd casts them to the dtype of ``kv_rows``).  It keeps only the call's mailbox."""

    @staticmethod
    def forward(fctx, kv_rows, index_k, handle):
        fctx.set_materialize_grads(False)
        _issue_gathers(
            handle, kv_rows, index_k, "cake_dsa_sparse_attention_det_train_kcp_start"
        )
        fctx.mailbox = handle._mailbox
        return torch.empty(0, dtype=_FP32, device=kv_rows.device)

    @staticmethod
    @once_differentiable
    def backward(fctx, dtoken):
        mailbox = fctx.mailbox
        if dtoken is None or not mailbox.issued:
            return None, None, None
        return mailbox._finish(), None, None


def _start_will_run(fctx: Any) -> bool:
    """Whether the current backward will run this call's start node (input 2 of the attention node): a partial
    backward (``torch.autograd.grad`` with ``inputs`` that skip the key path) issues no reduction that nothing would
    wait.  Every rank must run the same backward."""
    node = fctx.next_functions[2][0]
    if node is None:
        return False
    will_run = getattr(torch._C, "_will_engine_execute_node", None)
    return True if will_run is None else bool(will_run(node))


class CakeDSASparseAttentionDetKcpFunction(torch.autograd.Function):
    """Attention node: its forward waits the gathers and runs the single-rank forward; its backward runs the
    single-rank backward and issues the dK / dV reduction (when the token needs a gradient), returning a 0-element
    token gradient.  Every tensor its backward reads goes through ``save_for_backward``; it keeps only the call's
    mailbox besides them.  The backward uses the storage of the saved ``o_lo`` for its integer accumulator; a second
    backward through the same graph (``retain_graph=True``) first runs the identical forward into the saved ``out``
    / ``lse`` / ``o_lo`` (the same bits)."""

    @staticmethod
    def forward(fctx, q_latent, q_rope, token, indices, topk_length, handle, options):
        fctx.set_materialize_grads(False)
        softmax_scale, key_passes, dkv_direct = options
        out, lse, saved = _forward_impl(
            handle, q_latent, q_rope, indices, topk_length, softmax_scale
        )
        fctx.save_for_backward(
            q_latent,
            q_rope,
            saved.rows,
            saved.topk_length,
            out,
            lse,
            saved.o_lo,
            saved.kv,
        )
        fctx.mailbox = saved.mailbox
        fctx.options = options
        fctx.o_lo_spent = False
        fctx.derived_lengths = topk_length is None
        fctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(fctx, dout, dlse):
        if dlse is not None:
            raise NotImplementedError(
                "gradients through lse are not supported; only out is differentiable"
            )
        if dout is None:
            return (None,) * 7
        q_latent, q_rope, rows, topk_length, out, lse, o_lo, kv = fctx.saved_tensors
        softmax_scale, key_passes, dkv_direct = fctx.options
        mailbox = fctx.mailbox
        saved = CakeDSASparseAttentionDetKcpSaved(
            ctx=mailbox.ctx,
            q_latent=q_latent,
            q_rope=q_rope,
            rows=rows,
            topk_length=topk_length,
            out=out,
            lse=lse,
            o_lo=o_lo,
            kv=kv,
            softmax_scale=softmax_scale,
            mailbox=mailbox,
        )
        reduce = bool(fctx.needs_input_grad[2]) and _start_will_run(fctx)
        replay = fctx.o_lo_spent
        fctx.o_lo_spent = True
        dq_latent, dq_rope = _backward_impl(
            saved,
            dout,
            key_passes,
            dkv_direct,
            reduce=reduce,
            entry="cake_dsa_sparse_attention_det_kcp backward",
            replay=replay,
            derived_lengths=fctx.derived_lengths,
        )
        dtoken = (
            torch.empty(0, dtype=_FP32, device=dq_latent.device) if reduce else None
        )
        return (
            dq_latent if fctx.needs_input_grad[0] else None,
            dq_rope if fctx.needs_input_grad[1] else None,
            dtoken,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def cake_dsa_sparse_attention_det_train_kcp_start(
    kv_rows: torch.Tensor,
    ctx: CakeDSASparseAttentionDetKcpContext,
    *,
    index_k: Optional[torch.Tensor] = None,
) -> CakeDSASparseAttentionDetKcpHandle:
    """Autograd start (first half of the two-part autograd entry): issue the gathers and return the handle for
    :func:`cake_dsa_sparse_attention_det_kcp`.  Call it after the key path and before the query path; the gradient
    of ``kv_rows`` (this rank's reduced FP32 rows, in the dtype of ``kv_rows``) arrives through it.  ``index_k``
    receives no gradient."""
    ctx = _check_context(ctx)
    handle = CakeDSASparseAttentionDetKcpHandle(ctx, autograd=True)
    if isinstance(index_k, torch.Tensor):
        index_k = index_k.detach()
    handle.token = CakeDSASparseAttentionDetKcpStartFunction.apply(
        kv_rows, index_k, handle
    )
    return handle


def _order_warning(token: torch.Tensor, tensors: Sequence[tuple[str, Any]]) -> None:
    start = token.grad_fn
    if start is None:
        return
    first = start._sequence_nr()
    late = [
        name
        for name, t in tensors
        if isinstance(t, torch.Tensor)
        and t.grad_fn is not None
        and t.grad_fn._sequence_nr() < first
    ]
    if late:
        _warn(
            f"cake_dsa_sparse_attention_det_kcp: {', '.join(late)} were created before "
            "cake_dsa_sparse_attention_det_train_kcp_start, so their backward runs after the dK / dV reduction "
            "wait (no overlap).  Create the key path, call the start, then build the query path and the other "
            "independent projections"
        )


def _ancestors(node: Any) -> set:
    seen: set = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n is None or n in seen:
            continue
        seen.add(n)
        stack.extend(nxt for nxt, _ in n.next_functions)
    return seen


def _install_order_probe(
    ctx: CakeDSASparseAttentionDetKcpContext,
    token: torch.Tensor,
    roots: Sequence[Any],
) -> None:
    """``debug_order``: a node prehook on the start node and on every query-path node (reachable from ``roots``,
    not from the start node) records the query-path nodes that run after the start node."""
    start = token.grad_fn
    if start is None:
        return
    trunk = _ancestors(start)
    state = {"start_ran": False}
    late: list[str] = []

    def on_start(grad_outputs):
        state["start_ran"] = True

    def probe(name):
        def hook(grad_outputs):
            if state["start_ran"]:
                late.append(name)

        return hook

    start.register_prehook(on_start)
    walked: set = set()
    stack = [t.grad_fn for t in roots if isinstance(t, torch.Tensor)]
    while stack:
        node = stack.pop()
        if node is None or node in walked or node in trunk:
            continue
        walked.add(node)
        node.register_prehook(probe(node.name()))
        stack.extend(nxt for nxt, _ in node.next_functions)
    ctx._order_records.append(late)


@torch.compiler.disable
def cake_dsa_sparse_attention_det_kcp(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv: CakeDSASparseAttentionDetKcpHandle,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    key_passes: Optional[int] = None,
    dkv_direct: Optional[bool] = None,
    overlap_with: Sequence[torch.Tensor] = (),
):
    """Autograd attention (second half): wait the gathers of ``kv`` (a handle of
    :func:`cake_dsa_sparse_attention_det_train_kcp_start`), attend, and return ``out`` (``(out, lse)`` with
    ``return_lse``).  Its backward issues the dK / dV reduction; the start node waits it.  Warns once per call site
    when ``q_latent``, ``q_rope`` or an ``overlap_with`` tensor was created before the start.  ``dkv_direct`` is
    accepted and validated, without effect."""
    entry = "cake_dsa_sparse_attention_det_kcp"
    handle = _check_handle(kv, autograd=True, entry=entry)
    ctx = handle.ctx
    _check_queries(ctx, q_latent, q_rope, indices, topk_length)
    _check_attention_options(key_passes, dkv_direct)
    _check_bool("return_lse", return_lse)
    overlap_with = tuple(overlap_with)
    token = handle.token
    recompute = _in_backward()
    if not recompute:
        _order_warning(
            token,
            [("q_latent", q_latent), ("q_rope", q_rope)]
            + [(f"overlap_with[{i}]", t) for i, t in enumerate(overlap_with)],
        )
    out, lse = CakeDSASparseAttentionDetKcpFunction.apply(
        q_latent,
        q_rope,
        token,
        indices,
        topk_length,
        handle,
        (softmax_scale, key_passes, dkv_direct),
    )
    if ctx.debug_order and not recompute:
        _install_order_probe(ctx, token, (q_latent, q_rope) + overlap_with)
    return (out, lse) if return_lse else out


# ---------------------------------------------------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------------------------------------------------


def _reduction_sources(ctx: CakeDSASparseAttentionDetKcpContext) -> int:
    if ctx.layout == "contiguous":
        return ctx.world_size - ctx.rank
    return ctx.world_size


def cake_dsa_sparse_attention_det_train_kcp_workspace_bytes(
    ctx: CakeDSASparseAttentionDetKcpContext,
    *,
    topk: int = 0,
    kv_dtype: Optional[torch.dtype] = None,
) -> dict[str, int]:
    """Bytes of the per-call buffers the engine allocates on this rank (not the single-rank kernels' own workspace,
    integer accumulator and saved outputs, which the single-rank package documents):

    * ``send_rows``: the BF16 copy of ``kv_rows`` (``kv_dtype`` FP32; 0 for BF16, the default), start -> end of the
      forward (with ``"regather"``: -> end of the attention backward, the re-gather's input);
    * ``gathered_kv``: ``S * 1152`` (start -> end of the attention backward with ``"keep"``, -> end of the forward
      with ``"regather"``); ``gathered_index_keys``: ``S * 2 * index_key_dim``; ``index_keys_position_order``: the
      zigzag reordering copy of ``index_keys()``; ``mapped_indices``: the zigzag key rows, ``4 * T * topk``;
    * ``regathered_kv``: ``S * 1152`` during the attention backward with ``"regather"``;
    * ``dkv_accumulator``: FP32 ``visible_rows * 2304``, attention backward -> reduction wait;
      ``reduction_receive``: one ``T * 2304`` block per source rank (contiguous: ``W - rank`` sources, zigzag:
      ``W``); ``reduced_rows``: the fixed-order sum, ``T * 2304`` (returned as the gradient);
    * ``forward_peak`` / ``backward_peak``: the engine buffers live at once at the attention forward and at the
      reduction issue.

    A call without ``topk_length`` also holds the int32 ``[T]`` row lengths its forward derives (``4 * T``, start
    of the attention forward -> end of its backward), not listed."""
    ctx = _check_context(ctx)
    topk = _check_int("topk", topk, 0)
    S, T, D = ctx.num_rows, ctx.tokens_per_rank, ctx.index_key_dim
    row_bf16, row_fp32 = KV_COLS * 2, KV_COLS * 4
    zigzag = ctx.layout == "zigzag"
    sources = _reduction_sources(ctx)
    sizes = {
        "send_rows": 0 if kv_dtype in (None, _BF16) else T * row_bf16,
        "gathered_kv": S * row_bf16,
        "gathered_index_keys": S * D * 2,
        "index_keys_position_order": S * D * 2 if zigzag else 0,
        "mapped_indices": 4 * T * topk if zigzag else 0,
        "regathered_kv": S * row_bf16 if ctx.kv_backward == "regather" else 0,
        "dkv_accumulator": ctx.visible_rows * row_fp32,
        "reduction_receive": sources * T * row_fp32,
        "reduced_rows": T * row_fp32 if sources > 1 else 0,
    }
    sizes["forward_peak"] = (
        sizes["send_rows"]
        + sizes["gathered_kv"]
        + sizes["gathered_index_keys"]
        + sizes["index_keys_position_order"]
        + sizes["mapped_indices"]
    )
    sizes["backward_peak"] = (
        (sizes["regathered_kv"] or sizes["gathered_kv"])
        + sizes["dkv_accumulator"]
        + sizes["reduction_receive"]
        + sizes["mapped_indices"]
        # with "regather" the saved send copy is the gather's input and lives through the backward
        + (sizes["send_rows"] if ctx.kv_backward == "regather" else 0)
    )
    return sizes


def cake_dsa_sparse_attention_det_train_kcp_comm_bytes(
    ctx: CakeDSASparseAttentionDetKcpContext,
) -> dict[str, dict[str, int]]:
    """Bytes this rank sends to and receives from the other ranks in one training step, per collective (``send``:
    the blocks this rank contributes to other ranks; ``receive``: the blocks it gets from them) and in ``total``:
    ``all_gather_index_keys`` (with ``index_key_dim > 0``), ``all_gather_kv``, ``all_gather_kv_backward``
    (``"regather"``) and ``all_to_all_dkv``."""
    ctx = _check_context(ctx)
    W, T, r, D = ctx.world_size, ctx.tokens_per_rank, ctx.rank, ctx.index_key_dim
    row_bf16, row_fp32 = KV_COLS * 2, KV_COLS * 4
    table: dict[str, dict[str, int]] = {}
    if D:
        table["all_gather_index_keys"] = {
            "send": T * D * 2,
            "receive": (W - 1) * T * D * 2,
        }
    gather = {"send": T * row_bf16, "receive": (W - 1) * T * row_bf16}
    table["all_gather_kv"] = dict(gather)
    if ctx.kv_backward == "regather":
        table["all_gather_kv_backward"] = dict(gather)
    if ctx.layout == "contiguous":
        table["all_to_all_dkv"] = {
            "send": r * T * row_fp32,
            "receive": (W - 1 - r) * T * row_fp32,
        }
    else:
        n = (W - 1) * T * row_fp32
        table["all_to_all_dkv"] = {"send": n, "receive": n}
    table["total"] = {
        key: sum(entry[key] for entry in table.values()) for key in ("send", "receive")
    }
    return table


__all__ = [
    "D_LATENT",
    "D_ROPE",
    "DKV_REDUCE_MODES",
    "KV_BACKWARD_MODES",
    "KV_COLS",
    "LAYOUTS",
    "MAX_ROWS",
    "CakeDSASparseAttentionDetKcpContext",
    "CakeDSASparseAttentionDetKcpFunction",
    "CakeDSASparseAttentionDetKcpHandle",
    "CakeDSASparseAttentionDetKcpPending",
    "CakeDSASparseAttentionDetKcpSaved",
    "CakeDSASparseAttentionDetKcpStartFunction",
    "cake_dsa_sparse_attention_det_kcp",
    "cake_dsa_sparse_attention_det_train_kcp_backward_finish",
    "cake_dsa_sparse_attention_det_train_kcp_backward_start",
    "cake_dsa_sparse_attention_det_train_kcp_build_context",
    "cake_dsa_sparse_attention_det_train_kcp_comm_bytes",
    "cake_dsa_sparse_attention_det_train_kcp_forward",
    "cake_dsa_sparse_attention_det_train_kcp_gather_start",
    "cake_dsa_sparse_attention_det_train_kcp_local_positions",
    "cake_dsa_sparse_attention_det_train_kcp_start",
    "cake_dsa_sparse_attention_det_train_kcp_workspace_bytes",
]
