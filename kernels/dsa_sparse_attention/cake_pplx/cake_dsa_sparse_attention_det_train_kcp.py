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

Deterministic context-parallel (KCP) DeepSeek Sparse Attention training (rope form; SM100 / SM103 / SM107), the Cake
backend.

One sequence of ``S = W * T`` tokens is split over the ``W`` ranks of a ``torch.distributed`` process group, ``T``
tokens per rank.  Each call gathers every rank's packed key rows (``[T, 576]``: latent ``0:512``, rope ``512:576``)
asynchronously, runs the single-rank kernels of ``cake_pplx.cake_dsa_sparse_attention_det_train`` over the
gathered rows, and sends the FP32 dK / dV partials back to the ranks that own the rows.  The schedule overlaps the
gather with the caller's query path in the forward and the reduction with the query path's backward::

    from cake_pplx.cake_dsa_sparse_attention_det_train_kcp import (
        cake_dsa_sparse_attention_det_kcp,
        cake_dsa_sparse_attention_det_train_kcp_build_context,
        cake_dsa_sparse_attention_det_train_kcp_local_positions,
        cake_dsa_sparse_attention_det_train_kcp_start,
    )

    ctx = cake_dsa_sparse_attention_det_train_kcp_build_context(
        cp_group, rank, device, tokens_per_rank=T, layout="contiguous")
    pos = cake_dsa_sparse_attention_det_train_kcp_local_positions(ctx)    # int64 [T], for RoPE
    kv_rows = kv_path(x, pos)                                                # 1. key path first: [T, 576]
    kv = cake_dsa_sparse_attention_det_train_kcp_start(kv_rows, ctx)     # 2. asynchronous all-gather
    q_latent, q_rope = q_path(x, pos)                                        # 3. query path under the gather
    out = cake_dsa_sparse_attention_det_kcp(q_latent, q_rope, kv, positions)  # 4. waits, attends
    # backward: the attention node issues the dK / dV reduction, the query path's backward runs under it, and the
    # start node waits it before the key path's backward

``positions`` (int32 ``[T, topk]``) are global positions ``0 .. S - 1`` in both layouts (``-1``: an empty slot).
The explicit halves (no autograd) are ``..._train_kcp_gather_start`` -> ``..._train_kcp_forward`` ->
``..._train_kcp_backward_start`` -> ``..._train_kcp_backward_finish``; the autograd entries call the same halves.

Ordering: the start must be created after the key path and before the query path (and every other projection whose
backward should run under the reduction).  The engine then runs those nodes between the reduction issue and the
wait, because among ready nodes it runs the most recently created one first; the attention entry warns when
``q_latent``, ``q_rope`` or an ``overlap_with`` tensor was created before the start, and ``debug_order=True`` records
the observed order.  The explicit halves give the order by construction.

Numerical mode: each rank's partial is the deterministic single-rank backward's (its FP32 rows repeat bit for bit),
the collectives move data only (an all-to-all of the FP32 partial blocks; no NCCL sum), and each rank adds the
blocks it receives in one fixed-order FP32 reduction.  Promised: every output (``out``, ``lse``, ``dq_latent``,
``dq_rope``, the ``kv_rows`` gradient) repeats bit for bit for the same inputs, ``W``, layout, device architecture,
package version and PyTorch build, and does not depend on the schedule (the autograd or the explicit form,
``overlap``, ``kv_backward``), on ``dkv_direct`` or on an activation-checkpoint recompute.  Not promised: bits equal
to the single-rank entry on the whole sequence, or across ``W`` or layouts (each rank rounds its FP32 partial
before the cross-rank sum).  Nothing raises or warns under ``torch.use_deterministic_algorithms(True)``.  The
non-deterministic package ``cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp`` has the same entry points
(``nondet`` in place of ``det``) plus ``with_o_lo`` and the reduce-scatter.

Every entry forwards to ``cake_pplx._backends.cake_dsa_sparse_attention_det_train_kcp`` (imported on first use:
importing this module imports neither ``torch.distributed`` nor a backend); the types resolve on first access.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch

from ._cake_pplx_api_dsa_sparse_attention import cake_api

# The KCP entry points forward every argument to ``cake_pplx._backends.cake_dsa_sparse_attention_det_train_kcp
# .cake_kcp``, which validates them; the backend runs the kernels of the single-rank backend package
# ``cake_dsa_sparse_attention_det_train`` and reads no environment variable.


def _kcp():
    from ._backends.cake_dsa_sparse_attention_det_train_kcp import cake_kcp

    return cake_kcp


@cake_api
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
) -> Any:
    r"""This rank's KCP context: the group, the geometry and the collective sequence of every call built on it.

    Every argument is validated here, before any collective; no default depends on the rank.

    Parameters
    ----------
    group
        An initialized ``torch.distributed`` process group of the ``W`` context-parallel ranks (``None``: the
        default group).  A group of its own is recommended: one group runs its asynchronous collectives on one
        stream in issue order.  Every rank must make the same calls in the same order.
    rank : int
        This process's rank in ``group`` (checked).
    device
        The CUDA device of this rank's tensors.
    tokens_per_rank : int
        ``T``, the same on every rank.
    layout : str
        ``"contiguous"``: rank ``r`` holds positions ``[r T, (r + 1) T)`` and its kernels see the prefix of
        ``(r + 1) T`` gathered rows (a position at or past the rank's last token is an empty slot).  ``"zigzag"``
        (``T`` even): the sequence is cut into ``2 W`` chunks of ``T / 2`` positions and rank ``r`` holds chunk
        ``r`` then chunk ``2 W - 1 - r``; its kernels see all ``S`` rows (the indices alone define the key set).
    index_key_dim : int
        0, or the width of the BF16 indexer keys that every call gathers before the key rows
        (:meth:`CakeDSASparseAttentionDetKcpHandle.index_keys`).
    kv_backward : str
        ``"keep"`` (default): the attention saves the gathered rows (``S * 1152`` bytes per call) for its backward.
        ``"regather"``: it saves this rank's BF16 rows and gathers again at the start of its backward (one more
        all-gather, waited at once).  Use ``"keep"`` inside activation-checkpointed regions.
    dkv_reduce : str
        ``"all_to_all"`` (default and only value): an all-to-all of the FP32 partial blocks (contiguous: rank ``r``
        sends only blocks ``0 .. r``) and one fixed-order FP32 sum on the receiver.  ``"reduce_scatter"`` (an NCCL
        sum, no fixed order) raises ``ValueError``.  ``W * T`` is at most 3,728,270 rows (the single-rank
        backward's integer accumulator indexes ``rows * 576`` elements in int32).
    overlap : bool
        ``True`` (default).  ``False`` keeps the kernels and collectives and waits each collective right after
        its issue (the non-overlapped schedule of the same work).
    debug_sequence : bool
        Tests only: before each collective the ranks compare its sequence number and kind (one host
        synchronization each) and raise ``RuntimeError`` on a mismatch.
    debug_order : bool
        Record, per autograd call, the query-path backward nodes that ran after the reduction wait
        (``ctx.order_records()``).
    _kcp_test_ops
        Tests only: an object with the single-rank backend's ``forward`` (also into given ``out`` / ``lse`` /
        ``o_lo``) and ``backward`` (with ``o_lo_scratch``) run in place of the kernels (device-free engine tests).

    Returns
    -------
    ``CakeDSASparseAttentionDetKcpContext``, reusable by every layer and micro-batch of the same geometry.
    """
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_build_context(
        group,
        rank,
        device,
        tokens_per_rank=tokens_per_rank,
        layout=layout,
        index_key_dim=index_key_dim,
        kv_backward=kv_backward,
        dkv_reduce=dkv_reduce,
        overlap=overlap,
        debug_sequence=debug_sequence,
        debug_order=debug_order,
        _kcp_test_ops=_kcp_test_ops,
    )


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_local_positions(
    ctx: Any,
) -> torch.Tensor:
    """int64 ``[T]`` on ``ctx.device``: the global positions of this rank's tokens in their local order (for RoPE
    and the indexer's offsets).  Contiguous: ``[r T, (r + 1) T)``; zigzag: chunk ``r`` then chunk
    ``2 W - 1 - r``."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_local_positions(ctx)


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_start(
    kv_rows: torch.Tensor, ctx: Any, *, index_k: Optional[torch.Tensor] = None
) -> Any:
    """First half of the two-part autograd entry: issue the asynchronous all-gather of this rank's key rows (after
    the indexer keys, if any) and return the handle that :func:`cake_dsa_sparse_attention_det_kcp` takes as
    ``kv``.

    ``kv_rows``: ``[T, 576]`` BF16 or FP32 (latent ``0:512``, rope ``512:576``), this rank's tokens in local order;
    FP32 rows are cast to a BF16 send buffer.  Its gradient (this rank's reduced FP32 rows, cast by autograd to the
    dtype of ``kv_rows``: FP32 rows keep FP32) arrives through the start node, after the reduction wait.  Call it
    after the key path and before the query path.  ``index_k``: BF16 ``[T, index_key_dim]`` exactly when the context
    has ``index_key_dim > 0``; it receives no gradient.  ``requires_grad`` of ``kv_rows`` must agree on all ranks.
    Raises ``NotImplementedError`` during CUDA-graph capture."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_start(
        kv_rows, ctx, index_k=index_k
    )


@cake_api
def cake_dsa_sparse_attention_det_kcp(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv: Any,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    key_passes: Optional[int] = None,
    dkv_direct: Optional[bool] = None,
    overlap_with: Sequence[torch.Tensor] = (),
):
    r"""Second half of the two-part autograd entry: wait the gathers of ``kv`` on the current stream and run
    :func:`~cake_pplx.cake_dsa_sparse_attention_det_train.cake_dsa_sparse_attention_det`'s kernels over the
    gathered rows.  Returns BF16 ``out`` ``[T, H, 512]`` (``(out, lse)`` with ``return_lse``; ``lse`` is not
    differentiable).

    Parameters
    ----------
    q_latent, q_rope
        BF16 ``[T, H, 512]`` / ``[T, H, 64]``, ``H`` in 64, 96 and 128, in any layout the single-rank entry takes.
    kv
        The handle of :func:`cake_dsa_sparse_attention_det_train_kcp_start` (consumed: one attention call per
        handle).  Call on the stream that was current at the start.
    indices
        int32 ``[T, topk]`` global positions ``0 .. S - 1`` (``-1``: an empty slot).  Contiguous: a position at or
        past ``(rank + 1) T`` is an empty slot; zigzag: the positions are mapped to gathered rows by one gather over
        the context's int32 table.
    topk_length, softmax_scale, key_passes, dkv_direct
        As in the single-rank entry (``softmax_scale`` defaults to ``576 ** -0.5``; ``dkv_direct`` is accepted and
        validated, without effect).
    overlap_with
        Further tensors whose backward should run under the reduction (a gate projection, say): the entry warns
        when one was created before the start.

    The backward runs the single-rank backward into a per-call zeroed FP32 accumulator (using the storage of the
    saved ``o_lo`` for its integer accumulator) and issues the reduction; the start node waits it.  A second
    backward through the same graph (``retain_graph=True``) first runs the identical forward again (the same
    bits).  Not supported: CUDA-graph capture (``NotImplementedError``), an activation-checkpoint region that holds
    the attention but not its start (``RuntimeError`` at the recompute), double backward.
    """
    return _kcp().cake_dsa_sparse_attention_det_kcp(
        q_latent,
        q_rope,
        kv,
        indices,
        topk_length=topk_length,
        softmax_scale=softmax_scale,
        return_lse=return_lse,
        key_passes=key_passes,
        dkv_direct=dkv_direct,
        overlap_with=overlap_with,
    )


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_gather_start(
    kv_rows: torch.Tensor, ctx: Any, *, index_k: Optional[torch.Tensor] = None
) -> Any:
    """Explicit start (no autograd): issue the gathers of one call as
    :func:`cake_dsa_sparse_attention_det_train_kcp_start` does and return the handle for
    :func:`cake_dsa_sparse_attention_det_train_kcp_forward`."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_gather_start(
        kv_rows, ctx, index_k=index_k
    )


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_forward(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    handle: Any,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Explicit attention forward (no autograd): wait the handle's gathers on the current stream, run the single-rank
    forward over the gathered rows and return ``(out, lse, saved)``.  The arguments are those of
    :func:`cake_dsa_sparse_attention_det_kcp`; ``saved`` (a ``CakeDSASparseAttentionDetKcpSaved``) is read once
    by :func:`cake_dsa_sparse_attention_det_train_kcp_backward_start`."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_forward(
        q_latent,
        q_rope,
        handle,
        indices,
        topk_length=topk_length,
        softmax_scale=softmax_scale,
    )


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_backward_start(
    dout: torch.Tensor,
    saved: Any,
    *,
    key_passes: Optional[int] = None,
    dkv_direct: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Explicit attention backward (no autograd): (re-gather,) the single-rank backward into a per-call zeroed FP32
    accumulator, then the issue of the dK / dV reduction.  ``dout``: BF16 ``[T, H, 512]``.  Returns ``(dq_latent,
    dq_rope, pending)``; ``saved`` is released (the backward uses its ``o_lo`` storage as scratch).  ``dkv_direct``
    is accepted and validated, without effect.  Run independent work (the query path's backward) before
    :func:`cake_dsa_sparse_attention_det_train_kcp_backward_finish`."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_backward_start(
        dout, saved, key_passes=key_passes, dkv_direct=dkv_direct
    )


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_backward_finish(
    pending: Any,
) -> torch.Tensor:
    """Wait the dK / dV reduction of ``pending`` on the current stream (the stream of the backward start) and return
    this rank's FP32 ``[T, 576]`` rows (latent ``0:512``, rope ``512:576``) in local token order."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_backward_finish(pending)


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_workspace_bytes(
    ctx: Any, *, topk: int = 0, kv_dtype: Optional[torch.dtype] = None
) -> dict[str, int]:
    """Bytes of the per-call buffers the KCP engine allocates on this rank, per buffer and as ``forward_peak`` /
    ``backward_peak`` (the gathered rows, the indexer keys, the zigzag key rows of ``topk`` slots, the BF16 copy of
    FP32 ``kv_rows`` with ``kv_dtype=torch.float32``, the re-gathered rows, the FP32 accumulator, the reduction's
    receive buffer and sum).  The single-rank kernels' own workspace and saved outputs are not included."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_workspace_bytes(
        ctx, topk=topk, kv_dtype=kv_dtype
    )


@cake_api
def cake_dsa_sparse_attention_det_train_kcp_comm_bytes(
    ctx: Any,
) -> dict[str, dict[str, int]]:
    """Bytes this rank sends to and receives from the other ranks in one training step, per collective and in
    ``total`` (``{"send": ..., "receive": ...}`` each)."""
    return _kcp().cake_dsa_sparse_attention_det_train_kcp_comm_bytes(ctx)


# The types of the route, resolved on first access so that importing this module imports neither
# ``torch.distributed`` nor the backend: public name -> the backend submodule that defines it.
_LAZY_TYPES = {
    "CakeDSASparseAttentionDetKcpContext": "cake_kcp",
    "CakeDSASparseAttentionDetKcpFunction": "cake_kcp",
    "CakeDSASparseAttentionDetKcpHandle": "cake_kcp",
    "CakeDSASparseAttentionDetKcpPending": "cake_kcp",
    "CakeDSASparseAttentionDetKcpSaved": "cake_kcp",
    "CakeDSASparseAttentionDetKcpStartFunction": "cake_kcp",
}


def __getattr__(name: str) -> Any:
    submodule = _LAZY_TYPES.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module  # noqa: PLC0415

    return getattr(
        import_module(
            f"cake_pplx._backends.cake_dsa_sparse_attention_det_train_kcp.{submodule}"
        ),
        name,
    )


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_TYPES))


__all__ = [
    "CakeDSASparseAttentionDetKcpContext",  # noqa: F822 - resolved by __getattr__
    "CakeDSASparseAttentionDetKcpFunction",  # noqa: F822
    "CakeDSASparseAttentionDetKcpHandle",  # noqa: F822
    "CakeDSASparseAttentionDetKcpPending",  # noqa: F822
    "CakeDSASparseAttentionDetKcpSaved",  # noqa: F822
    "CakeDSASparseAttentionDetKcpStartFunction",  # noqa: F822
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
