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

The host plan of the non-deterministic dense multi-head attention KCP route: the context of one rank, the piece
rule, the per-rank call decomposition (exact key split), the head split, the token positions and the byte queries.
Host work only: nothing here launches a kernel or a collective (``build_context`` reads the group's size and rank).

Terms (``W`` ranks, ``T`` tokens per rank, ``P`` pieces, ``HD = H * D``):

* ``layout="contiguous"``: rank ``r`` holds the global positions ``[r T, (r + 1) T)``; one half (``A``) of
  ``n = T`` rows, pieces of ``b = T / P`` rows.
* ``layout="zigzag"``: the sequence is cut into ``2 W`` chunks of ``c = T / 2``; rank ``r`` holds chunk ``r``
  (half ``A``, local rows ``[0, c)``) and chunk ``2 W - 1 - r`` (half ``B``, local rows ``[c, T)``); pieces of
  ``b = c / P`` rows of each half.
* Piece ``p`` of half ``h`` is the ``b`` local rows starting at ``h * c + p * b``.  Its all-gather writes a
  rank-major buffer ``[W * b, H, D]`` (``[rank 0 rows | rank 1 rows | ...]``) for ``K`` and one for ``V``.
* A call reads the key rows of the source ranks ``[j0, j1)`` of one half's piece buffer (rows ``[j0 b, j1 b)``,
  contiguous) for the local query rows ``[q0, q1)``; a diagonal reads the local rows ``[q0, q1)`` themselves with the
  causal mask (a square: ``Sq == Skv``).
* Gradient kinds: ``2 h`` is ``dK`` and ``2 h + 1`` is ``dV`` of half ``h``.

``split="heads"`` (the head split) has no pieces and no call plan: rank ``j`` holds the ``Hl = H / W`` heads
``[j Hl, (j + 1) Hl)`` of the whole sequence ``S = W T`` after one all-to-all per tensor and head group (``G``
groups of ``Hg = Hl / G`` heads; group ``g`` is the heads ``j Hl + g Hg + i``).  Its calls see the sequence in
position order (``arrival_order=False``: zigzag and causal) or in the order of arrival (rank-major, each rank's
halves in local order: contiguous, or ``causal=False``).
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Optional

import torch

LAYOUTS = ("contiguous", "zigzag")
SPLITS = ("keys", "heads")
KV_BACKWARD_MODES = ("regather", "keep")
DKV_REDUCE_MODES = ("reduce_scatter", "all_to_all")
HEAD_DIMS = (64, 128)
# fmha: Sq and Skv are positive multiples of 128; B, H <= 65535; B * H * max(Sq, Skv) * D < 2^31.
BLOCK = 128
MAX_HEADS = 65535
MAX_ELEMENTS = 2**31
# The default piece count: the smallest valid P that is at least this, else the largest valid P.
DEFAULT_MIN_PIECES = 4
# The private test hooks ``_kcp_test_knobs`` accepts: a replacement of the single-rank backward (same signature),
# CPU operands with a gloo group, a ``marks(name)`` callback at the schedule's points, and the head groups ``G`` of
# ``split="heads"`` (default 1).
TEST_KNOBS = ("attn_backward", "allow_cpu", "marks", "head_groups")


class KcpCall(NamedTuple):
    """One attention call of a piece: the local query rows ``[q0, q1)`` and the key rows of the source ranks
    ``[j0, j1)`` of half ``half``'s gathered piece buffer, without the mask."""

    half: int
    q0: int
    q1: int
    j0: int
    j1: int


class KcpDiagonal(NamedTuple):
    """The causal square of the local rows ``[q0, q1)`` (half ``half``) over themselves."""

    half: int
    q0: int
    q1: int


def rank_calls(
    rank: int, world: int, layout: str, causal: bool, tokens: int
) -> tuple[tuple[KcpCall, ...], tuple[KcpDiagonal, ...]]:
    """The calls every piece of rank ``rank`` runs (the same for each piece; calls without keys are left out) and
    its diagonals.  Together they cover each local query's keys exactly once (the exact key split):

    * contiguous, causal: the prefix ``q x K[0 : r]`` per piece, then the diagonal ``[0, T)``;
    * zigzag, causal: ``J = q x A[0 : r]``, ``B1 = q_B x A[r : W]``, ``B2 = q_B x B[r + 1 : W]`` per piece, then the
      diagonals of the local ``A`` and ``B`` chunks (``q_B`` sees chunks ``0 .. 2 W - 2 - r`` before its own);
    * ``causal=False``: every local query over all ``W`` ranks of each half per piece, no diagonal.
    """
    r, w = rank, world
    if layout == "contiguous":
        if causal:
            calls = (KcpCall(0, 0, tokens, 0, r),)
            diagonals = (KcpDiagonal(0, 0, tokens),)
        else:
            calls = (KcpCall(0, 0, tokens, 0, w),)
            diagonals = ()
    else:
        c = tokens // 2
        if causal:
            calls = (
                KcpCall(0, 0, tokens, 0, r),  # J: A chunks of the ranks before r
                KcpCall(0, c, tokens, r, w),  # B1: the other A chunks, r's own included
                KcpCall(1, c, tokens, r + 1, w),  # B2: B chunks 2W-2-r .. W
            )
            diagonals = (KcpDiagonal(0, 0, c), KcpDiagonal(1, c, tokens))
        else:
            calls = (KcpCall(0, 0, tokens, 0, w), KcpCall(1, 0, tokens, 0, w))
            diagonals = ()
    return tuple(call for call in calls if call.j1 > call.j0), diagonals


def call_kinds(calls: tuple[KcpCall, ...], world: int) -> tuple[tuple[int, ...], ...]:
    """Per destination rank ``j``: the sorted gradient kinds that ``calls`` write for rows of ``j``."""
    kinds: list[set[int]] = [set() for _ in range(world)]
    for call in calls:
        for j in range(call.j0, call.j1):
            kinds[j].update((2 * call.half, 2 * call.half + 1))
    return tuple(tuple(sorted(k)) for k in kinds)


def merge_blocks(
    calls: tuple[KcpCall, ...], diagonals: tuple[KcpDiagonal, ...]
) -> tuple[tuple[int, int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]], ...]:
    """The local query rows cut where a call's rows start or end: per block ``(r0, r1, calls, diagonals)``, each
    member an ``(index, row offset inside that call's output)`` pair of the calls and diagonals that cover the
    block.  The merge of a block takes, for each piece in order, its covering calls in order, then the covering
    diagonals."""
    edges = sorted({x for c in calls for x in (c.q0, c.q1)} | {x for d in diagonals for x in (d.q0, d.q1)})
    blocks = []
    for r0, r1 in zip(edges, edges[1:]):
        members = tuple((i, r0 - c.q0) for i, c in enumerate(calls) if c.q0 <= r0 and r1 <= c.q1)
        diagonal = tuple((i, r0 - d.q0) for i, d in enumerate(diagonals) if d.q0 <= r0 and r1 <= d.q1)
        if not members and not diagonal:
            raise AssertionError(f"local rows [{r0}, {r1}) have no keys")  # the split is exact: never reached
        blocks.append((r0, r1, members, diagonal))
    return tuple(blocks)


def runs(values: list[Any] | tuple[Any, ...], start: int = 0) -> list[tuple[int, int, Any]]:
    """``(first index, length, value)`` of each run of equal consecutive values (indices offset by ``start``)."""
    out: list[tuple[int, int, Any]] = []
    for i, value in enumerate(values):
        if out and out[-1][2] == value and out[-1][0] + out[-1][1] == start + i:
            first, n, _ = out[-1]
            out[-1] = (first, n + 1, value)
        else:
            out.append((start + i, 1, value))
    return out


def _chunk(layout: str, tokens: int) -> int:
    return tokens // 2 if layout == "zigzag" else 0


def _half_rows(layout: str, tokens: int) -> int:
    return tokens // 2 if layout == "zigzag" else tokens


def _call_extents(world: int, tokens: int, layout: str, causal: bool, b: int) -> list[tuple[int, int]]:
    """``(Sq, Skv)`` of the largest calls over every rank (the rule is the same on every rank)."""
    extents: list[tuple[int, int]] = []
    for r in range(world):
        calls, diagonals = rank_calls(r, world, layout, causal, tokens)
        extents += [(call.q1 - call.q0, (call.j1 - call.j0) * b) for call in calls]
        extents += [(d.q1 - d.q0, d.q1 - d.q0) for d in diagonals]
    return extents


def _fits(extents: list[tuple[int, int]], hd: int) -> bool:
    return all(hd * max(sq, skv) < MAX_ELEMENTS for sq, skv in extents)


def valid_pieces(world: int, tokens: int, heads: int, head_dim: int, layout: str, causal: bool) -> list[int]:
    """Every piece count ``P`` of the geometry: ``P`` divides the half (``T``, or ``T / 2`` for zigzag), the piece
    ``b`` is a multiple of 128 rows, and every call of every rank keeps ``H * max(Sq, Skv) * D < 2^31`` (each call
    is one batch element: ``B = 1``)."""
    n = _half_rows(layout, tokens)
    hd = heads * head_dim
    out = []
    for p in range(1, n // BLOCK + 1):
        if n % p or (n // p) % BLOCK:
            continue
        if _fits(_call_extents(world, tokens, layout, causal, n // p), hd):
            out.append(p)
    return out


def default_pieces(valid: list[int]) -> int:
    """The smallest valid piece count that is at least :data:`DEFAULT_MIN_PIECES`, else the largest valid one."""
    at_least = [p for p in valid if p >= DEFAULT_MIN_PIECES]
    return at_least[0] if at_least else valid[-1]


def _least_pieces(world: int, tokens: int, heads: int, head_dim: int, layout: str, causal: bool) -> int:
    """The least ``P`` the ``2^31`` rule alone needs (divisibility ignored), for the error message."""
    n = _half_rows(layout, tokens)
    hd = heads * head_dim
    widest = world if (layout == "zigzag" or not causal) else max(world - 1, 1)
    # rows of the widest call: widest * n / P; need hd * widest * n / P < 2^31
    return max(1, math.floor(hd * widest * n / (MAX_ELEMENTS - 1)) + 1)


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return int(value)


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _heads_options(
    world: int,
    heads: int,
    pieces: Optional[int],
    kv_backward: Optional[str],
    dkv_reduce: str,
    rs_inflight: Optional[int],
    regather_depth: int,
    groups: Any,
) -> tuple[int, int]:
    """The checks of ``split="heads"`` (after every check the two splits share): ``heads`` divisible by ``world``,
    the options of ``split="keys"`` left at their defaults, ``kv_backward`` not ``"regather"`` and the head groups
    dividing ``heads / world``.  Returns ``(Hl, G)``."""
    if heads % world:
        raise ValueError(
            f"split='heads' needs heads divisible by the group size: heads={heads}, world={world}; use split='keys'"
        )
    if pieces is not None:
        raise ValueError(f"pieces applies to split='keys' only, got pieces={pieces!r}")
    if dkv_reduce != "reduce_scatter":
        raise ValueError(f"dkv_reduce applies to split='keys' only (default 'reduce_scatter'), got {dkv_reduce!r}")
    if rs_inflight != 1:
        raise ValueError(f"rs_inflight applies to split='keys' only (default 1), got {rs_inflight!r}")
    if regather_depth != 2:
        raise ValueError(f"regather_depth applies to split='keys' only (default 2), got {regather_depth!r}")
    if kv_backward == "regather":
        raise ValueError(
            "split='heads' keeps the exchanged keys and values: kv_backward='regather' applies to split='keys' only "
            "(use None or 'keep')"
        )
    local = heads // world
    groups = 1 if groups is None else groups
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1 or local % groups:
        raise ValueError(
            f"_kcp_test_knobs['head_groups']: head_groups must be a positive int dividing heads / world = {local}, "
            f"got {groups!r}"
        )
    return local, groups


class CakeFMHANondetKcpContext:
    """This rank's KCP context: the group, the geometry, the options and the per-rank call plan (``split="keys"``)
    or the head split (``split="heads"``: ``heads_local``, ``head_groups``, ``group_heads``, ``arrival_order``; no
    calls).  Built by :func:`cake_fmha_nondet_train_kcp_build_context`; every KCP entry point takes it.  Reusable for
    every call of the same geometry; holds no device memory."""

    def __init__(self, fields: dict[str, Any]) -> None:
        self.__dict__.update(fields)

    def signature(self) -> tuple[Any, ...]:
        """The rank-independent settings that fix the sequence of collectives (``debug_sequence`` compares it)."""
        return (
            self.world,
            self.tokens_per_rank,
            self.heads,
            self.head_dim,
            self.batch,
            self.layout,
            self.causal,
            self.pieces,
            self.kv_backward,
            self.dkv_reduce,
            self.rs_inflight,
            self.regather_depth,
            self.overlap,
            self.split,
            self.head_groups,
        )

    def __repr__(self) -> str:
        return (
            f"CakeFMHANondetKcpContext(rank={self.rank}, world={self.world}, tokens_per_rank={self.tokens_per_rank}, "
            f"heads={self.heads}, head_dim={self.head_dim}, batch={self.batch}, layout={self.layout!r}, "
            f"causal={self.causal}, split={self.split!r}, pieces={self.pieces}, kv_backward={self.kv_backward!r}, "
            f"dkv_reduce={self.dkv_reduce!r}, rs_inflight={self.rs_inflight}, "
            f"regather_depth={self.regather_depth}, overlap={self.overlap}, device={self.device})"
        )


def cake_fmha_nondet_train_kcp_build_context(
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
    dkv_reduce: str = "reduce_scatter",
    rs_inflight: Optional[int] = 1,
    regather_depth: int = 2,
    overlap: bool = True,
    debug_sequence: bool = False,
    debug_order: bool = False,
    _kcp_test_knobs: Optional[dict[str, Any]] = None,
) -> CakeFMHANondetKcpContext:
    """Validate every argument (before any collective) and plan this rank's calls (``split="keys"``) or its head
    split (``split="heads"``).  See the facade for the contract; every failure is a ``ValueError`` (a group of another
    size or rank: ``ValueError`` too)."""
    import torch.distributed as dist  # noqa: PLC0415

    knobs = dict(_kcp_test_knobs or {})
    unknown = sorted(set(knobs) - set(TEST_KNOBS))
    if unknown:
        raise ValueError(f"_kcp_test_knobs takes {list(TEST_KNOBS)}, got {unknown}")
    if not (dist.is_available() and dist.is_initialized()):
        raise ValueError("the KCP route needs an initialized torch.distributed process group")
    if group is None:
        raise ValueError("group must be the torch.distributed process group of the context-parallel ranks, got None")
    world = int(dist.get_world_size(group))
    own = int(dist.get_rank(group))
    if isinstance(rank, bool) or not isinstance(rank, int) or rank != own:
        raise ValueError(f"rank {rank!r} is not this process's rank {own} in the group (size {world})")
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"device must name a torch device, got {device!r}") from error
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    elif not (device.type == "cpu" and knobs.get("allow_cpu")):
        raise ValueError(f"device must be a CUDA device, got {device}")
    tokens = _positive_int("tokens_per_rank", tokens_per_rank)
    heads = _positive_int("heads", heads)
    head_dim = _positive_int("head_dim", head_dim)
    batch = _positive_int("batch", batch)
    if head_dim not in HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {HEAD_DIMS}, got {head_dim}")
    if heads > MAX_HEADS or batch > MAX_HEADS:
        raise ValueError(f"heads and batch must each be at most {MAX_HEADS}, got heads={heads}, batch={batch}")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    causal = _flag("causal", causal)
    overlap = _flag("overlap", overlap)
    debug_sequence = _flag("debug_sequence", debug_sequence)
    debug_order = _flag("debug_order", debug_order)
    if kv_backward is not None and kv_backward not in KV_BACKWARD_MODES:
        raise ValueError(f"kv_backward must be one of {KV_BACKWARD_MODES} or None, got {kv_backward!r}")
    if dkv_reduce not in DKV_REDUCE_MODES:
        raise ValueError(f"dkv_reduce must be one of {DKV_REDUCE_MODES}, got {dkv_reduce!r}")
    if rs_inflight is not None and (
        isinstance(rs_inflight, bool) or not isinstance(rs_inflight, int) or rs_inflight < 0
    ):
        raise ValueError(f"rs_inflight must be None or an int >= 0, got {rs_inflight!r}")
    regather_depth = _positive_int("regather_depth", regather_depth)
    unit = 2 * BLOCK if layout == "zigzag" else BLOCK
    if tokens % unit:
        raise ValueError(f"tokens_per_rank must be a multiple of {unit} for layout={layout!r}, got {tokens}")
    hd = heads * head_dim
    if hd * tokens >= MAX_ELEMENTS:
        raise ValueError(
            f"tokens_per_rank * heads * head_dim must be below 2^31 (fmha 32-bit offsets), got {tokens} * {hd}"
        )
    if split not in SPLITS:
        raise ValueError(f"split must be 'keys' or 'heads', got {split!r}")
    groups = knobs.get("head_groups")
    halves = 2 if layout == "zigzag" else 1
    nk = 2 * halves
    if split == "heads":
        # no pieces and no call plan: every call is the whole sequence of one head group of one batch element
        local, groups = _heads_options(
            world, heads, pieces, kv_backward, dkv_reduce, rs_inflight, regather_depth, groups
        )
        kv_backward = "keep"
        dkv_reduce = rs_inflight = regather_depth = None
        pieces, valid, piece_rows = 1, [], 0
        calls, diagonals = (), ()
        send, recv, send_base, recv_base, zero_runs = (), (), [], [], ()
    else:
        if groups is not None:
            raise ValueError(
                f"_kcp_test_knobs['head_groups']: head_groups applies to split='heads' only, got {groups!r}"
            )
        local, groups = heads, 1
        if kv_backward is None:
            kv_backward = "regather"
        valid = valid_pieces(world, tokens, heads, head_dim, layout, causal)
        n = _half_rows(layout, tokens)
        if pieces is None:
            if not valid:
                least = _least_pieces(world, tokens, heads, head_dim, layout, causal)
                raise ValueError(
                    f"no piece count splits the {n} rows of a half into pieces of a multiple of {BLOCK} rows with "
                    f"every call's H * max(Sq, Skv) * D below 2^31 (world {world}, H * D {hd}); the 2^31 rule needs "
                    f"pieces >= {least}"
                )
            pieces = default_pieces(valid)
        else:
            pieces = _positive_int("pieces", pieces)
            if pieces not in valid:
                least = _least_pieces(world, tokens, heads, head_dim, layout, causal)
                raise ValueError(
                    f"pieces={pieces} is not valid: it must divide the {n} rows of a half into pieces of a multiple "
                    f"of {BLOCK} rows, and the 2^31 rule needs pieces >= {least} (world {world}, H * D {hd}); "
                    f"valid: {valid}"
                )
        piece_rows = n // pieces
        calls, diagonals = rank_calls(own, world, layout, causal, tokens)
        send = call_kinds(calls, world)
        recv = tuple(call_kinds(rank_calls(i, world, layout, causal, tokens)[0], world)[own] for i in range(world))
        send_base = [0]
        for kinds in send[:-1]:
            send_base.append(send_base[-1] + len(kinds))
        recv_base = [0]
        for kinds in recv[:-1]:
            recv_base.append(recv_base[-1] + len(kinds))
        zero_runs = tuple(
            tuple((first, length) for first, length, missing in runs([k not in kinds for kinds in send]) if missing)
            for k in range(nk)
        )
    marks = knobs.get("marks")
    backward = knobs.get("attn_backward")
    if marks is not None and not callable(marks):
        raise ValueError("_kcp_test_knobs['marks'] must be callable")
    if backward is not None and not callable(backward):
        raise ValueError("_kcp_test_knobs['attn_backward'] must be callable")
    return CakeFMHANondetKcpContext(
        dict(
            group=group,
            rank=own,
            world=world,
            device=device,
            tokens_per_rank=tokens,
            heads=heads,
            head_dim=head_dim,
            batch=batch,
            layout=layout,
            causal=causal,
            split=split,
            heads_local=local,
            head_groups=groups,
            group_heads=local // groups,
            arrival_order=layout == "contiguous" or not causal,
            pieces=pieces,
            valid_pieces=tuple(valid),
            piece_rows=piece_rows,
            chunk=_chunk(layout, tokens),
            halves=halves,
            kinds=nk,
            kv_backward=kv_backward,
            dkv_reduce=dkv_reduce,
            rs_inflight=rs_inflight,
            regather_depth=regather_depth,
            overlap=overlap,
            debug_sequence=debug_sequence,
            debug_order=debug_order,
            calls=calls,
            diagonals=diagonals,
            blocks=merge_blocks(calls, diagonals),
            send_kinds=send,
            recv_kinds=recv,
            recv_runs=tuple(runs(recv)),
            send_base=tuple(send_base),
            recv_base=tuple(recv_base),
            send_blocks=sum(len(k) for k in send),
            recv_blocks=sum(len(k) for k in recv),
            zero_runs=zero_runs,
            marks=marks,
            attn_backward=backward,
            order_reports=[],
        )
    )


def cake_fmha_nondet_train_kcp_local_positions(
    ctx: CakeFMHANondetKcpContext,
) -> torch.Tensor:
    """int64 ``[T]`` global positions of this rank's tokens in their local order, on the context's device."""
    t, r, w = ctx.tokens_per_rank, ctx.rank, ctx.world
    if ctx.layout == "contiguous":
        return torch.arange(r * t, (r + 1) * t, dtype=torch.int64, device=ctx.device)
    c = ctx.chunk
    return torch.cat(
        (
            torch.arange(r * c, (r + 1) * c, dtype=torch.int64, device=ctx.device),
            torch.arange(
                (2 * w - 1 - r) * c,
                (2 * w - r) * c,
                dtype=torch.int64,
                device=ctx.device,
            ),
        )
    )


def cake_fmha_nondet_train_kcp_pieces(ctx: CakeFMHANondetKcpContext) -> int:
    """The context's piece count ``P`` (1 for ``split="heads"``)."""
    return int(ctx.pieces)


def _sizes(ctx: CakeFMHANondetKcpContext) -> dict[str, int]:
    hd = ctx.heads * ctx.head_dim
    return {
        "B": ctx.batch,
        "T": ctx.tokens_per_rank,
        "H": ctx.heads,
        "W": ctx.world,
        "P": ctx.pieces,
        "b": ctx.piece_rows,
        "HD": hd,
        "halves": ctx.halves,
        "kinds": ctx.kinds,
    }


def _heads_sizes(ctx: CakeFMHANondetKcpContext) -> tuple[int, int, int]:
    """``E`` (one BF16 ``[B, T, H, D]``), ``L`` (one FP32 ``[B, H, T]``) and ``c`` (1 when the exchanged tensors
    need a reorder copy into call order) of a ``split="heads"`` context."""
    e = ctx.batch * ctx.tokens_per_rank * ctx.heads * ctx.head_dim * 2
    lse = ctx.batch * ctx.heads * ctx.tokens_per_rank * 4
    return e, lse, int(ctx.batch > 1 or not ctx.arrival_order)


def _heads_workspace_bytes(ctx: CakeFMHANondetKcpContext) -> dict[str, int]:
    e, lse, c = _heads_sizes(ctx)
    return {
        "exchanged": e,
        "start": (4 + 2 * c) * e,
        "saved": 4 * e + lse,
        "bf16_kv_copies": 0,
        "forward_peak": (6 + c) * e + 4 * lse,
        "backward_peak": 14 * e + lse,
    }


def _heads_comm_bytes(ctx: CakeFMHANondetKcpContext) -> dict[str, dict[str, Any]]:
    w, groups = ctx.world, ctx.head_groups
    # the off-rank part of one exchanged tensor ((W - 1) / W of it): X for BF16 [B, T, H, D], Lambda for the lse
    x = (w - 1) * ctx.batch * ctx.tokens_per_rank * ctx.heads_local * ctx.head_dim * 2
    lam = (w - 1) * ctx.batch * ctx.heads_local * ctx.tokens_per_rank * 4

    def exchange(count: int, nbytes: int) -> dict[str, Any]:
        return {"kind": "all_to_all", "count": count, "send": nbytes, "recv": nbytes}

    return {
        "kv": exchange(2 * groups, 2 * x),
        "query": exchange(groups, x),
        "output": exchange(2 * groups, x + lam),
        "grad_out": exchange(groups, x),
        "dq": exchange(groups, x),
        "dkv": exchange(2 * groups, 2 * x),
    }


def cake_fmha_nondet_train_kcp_workspace_bytes(
    ctx: CakeFMHANondetKcpContext,
) -> dict[str, int]:
    """Device bytes of the engine's own buffers on this rank for one call (the caller's tensors, the forward
    callable's transients and the single-rank backward's per-call workspace are not counted).  Keys:

    * ``gathered_piece``: one piece's gathered ``K`` and ``V`` (every half and batch element), BF16.
    * ``gathered_forward``: all ``P`` pieces, alive from the start to the end of the attention forward.
    * ``gathered_backward``: ``keep``: all pieces, kept until the attention backward ends; ``regather``:
      ``min(P, regather_depth)`` pieces, the re-gathers in flight.
    * ``forward_partials``: the BF16 outputs and FP32 ``lse`` of every forward call, alive until the merge.
    * ``merge_block``: the merge's FP32 accumulator of its largest row block (one batch element at a time; the
      merge's ``[H, rows]`` FP32 temporaries are not counted).  ``"regather"`` frees the gathered pieces before the
      merge, ``"keep"`` keeps them.
    * ``saved``: the merged ``out`` (BF16) and ``lse`` (FP32) the backward reads.
    * ``bf16_kv_copies``: the BF16 copies of FP32 ``k`` and ``v``, alive from the start to the end of the attention
      backward; BF16 inputs are used in place.  The context does not know the dtype: add it to both peaks for FP32
      ``k`` / ``v``.
    * ``reduction_piece``: one piece's reduction buffers (``reduce_scatter``: the FP32 send buffer;
      ``all_to_all``: the BF16 send and receive buffers).
    * ``reduction_in_flight``: ``reduction_piece`` times the pieces whose buffers can be alive at once
      (``rs_inflight + 1``, at most ``P``; all ``P`` with ``rs_inflight=None``).
    * ``own_rows``: the FP32 reduced rows of this rank's ``K`` and ``V`` (alive until the start backward).
    * ``dq_accumulator``: the FP32 ``dq`` sum.
    * ``diagonal_grads``: the FP32 diagonal ``dk`` / ``dv`` kept until the start backward (causal only).
    * ``forward_peak`` = ``forward_partials + saved + max(gathered_forward, merge_block)`` (``"regather"``) or
      ``forward_partials + saved + gathered_forward + merge_block`` (``"keep"``); ``backward_peak`` = ``saved +
      gathered_backward + reduction_in_flight + own_rows + dq_accumulator + diagonal_grads``.

    ``split="heads"`` has its own keys (``E = B T H D * 2``, one BF16 tensor of this rank's shape; ``L = B H T * 4``,
    one FP32 ``lse``; ``c = 1`` when the exchanged tensors need a reorder copy, a batch above 1 or zigzag with
    ``causal=True``, else 0):

    * ``exchanged``: ``E``, one exchanged tensor (every head group).
    * ``start``: ``(4 + 2 c) E``, the start's ``K`` / ``V`` send and receive buffers and (``c = 1``) their copies in
      call order; the send buffers are alive until the all-to-alls complete.
    * ``saved``: ``4 E + L``, what the backward reads: the exchanged ``q``, ``k``, ``v`` and the call outputs
      ``out`` (BF16) and ``lse`` (FP32), in call order.
    * ``bf16_kv_copies``: 0 (the cast of FP32 ``k`` / ``v`` is fused into the send copy).
    * ``forward_peak``: ``(6 + c) E + 4 L``, at the output exchange: ``q``, ``k``, ``v``, the call outputs, the
      ``out`` send (``c = 1``) and receive buffers and the returned ``out``; the ``lse`` call outputs, send and
      receive buffers and the returned ``lse``.
    * ``backward_peak``: ``14 E + L``, an estimate at the ``dq`` exchange: ``saved``, the exchanged ``dout``, the
      ``dq`` and ``dK`` / ``dV`` send and receive buffers, the BF16 ``dk`` / ``dv`` and ``dq``; add ``2 E`` for FP32
      ``dk`` / ``dv`` (FP32 ``k`` / ``v``, or the explicit backward).
    """
    if ctx.split == "heads":
        return _heads_workspace_bytes(ctx)
    s = _sizes(ctx)
    B, T, H, W, P, b, hd = s["B"], s["T"], s["H"], s["W"], s["P"], s["b"], s["HD"]
    piece = B * s["halves"] * 2 * W * b * hd * 2
    gathered_forward = P * piece
    gathered_backward = gathered_forward if ctx.kv_backward == "keep" else min(P, ctx.regather_depth) * piece
    partial_rows = sum(call.q1 - call.q0 for call in ctx.calls) * P + sum(d.q1 - d.q0 for d in ctx.diagonals)
    forward_partials = B * partial_rows * (hd * 2 + H * 4)
    merge_block = max(r1 - r0 for r0, r1, _, _ in ctx.blocks) * hd * 4
    saved = B * T * hd * 2 + B * H * T * 4
    blk = b * hd
    if ctx.dkv_reduce == "reduce_scatter":
        reduction_piece = B * W * s["kinds"] * blk * 4
    else:
        reduction_piece = B * (ctx.send_blocks + ctx.recv_blocks) * blk * 2
    live = P if ctx.rs_inflight is None else min(P, ctx.rs_inflight + 1)
    own_rows = B * T * 2 * hd * 4
    dq_acc = B * T * hd * 4
    diagonal = B * T * 2 * hd * 4 if ctx.causal else 0
    out = {
        "gathered_piece": piece,
        "gathered_forward": gathered_forward,
        "gathered_backward": gathered_backward,
        "forward_partials": forward_partials,
        "merge_block": merge_block,
        "saved": saved,
        "bf16_kv_copies": B * T * 2 * hd * 2,
        "reduction_piece": reduction_piece,
        "reduction_in_flight": live * reduction_piece,
        "own_rows": own_rows,
        "dq_accumulator": dq_acc,
        "diagonal_grads": diagonal,
    }
    if ctx.kv_backward == "keep":
        gathered_at_merge = gathered_forward + merge_block
    else:
        gathered_at_merge = max(gathered_forward, merge_block)
    out["forward_peak"] = forward_partials + saved + gathered_at_merge
    out["backward_peak"] = saved + gathered_backward + live * reduction_piece + own_rows + dq_acc + diagonal
    return out


def cake_fmha_nondet_train_kcp_comm_bytes(
    ctx: CakeFMHANondetKcpContext,
) -> dict[str, dict[str, Any]]:
    """Payload bytes of this rank's collectives in one training step: per collective kind its ``count`` (calls on
    the group), ``send`` (bytes of this rank's data that other ranks need) and ``recv`` (bytes of other ranks' data
    this rank needs).  Payload, not wire bytes: NCCL's algorithm decides the traffic on the links.

    * ``all_gather``: the forward's gathers (``2 * halves * B * P`` calls).
    * ``regather``: the backward's re-gathers (the same with ``kv_backward="regather"``, zero with ``"keep"``).
    * ``reduction``: the ``dK`` / ``dV`` reduction (``B * P`` calls; ``kind`` is ``ctx.dkv_reduce``): FP32 blocks of
      every other rank for ``reduce_scatter``; BF16 blocks of the ranks that hold or need written rows for
      ``all_to_all``.

    ``split="heads"``: one ``all_to_all`` per tensor and head group (``kind`` ``"all_to_all"``, equal blocks per
    rank; ``send == recv``), the off-rank part only: ``X = (W - 1) / W * E`` per BF16 tensor (``E = B T H D * 2``)
    and ``Lambda = (W - 1) / W * L`` for the FP32 ``lse`` (``L = B H T * 4``):

    * ``kv``: the start's ``K`` and ``V`` (``2 G`` calls, ``2 X``).
    * ``query``: ``q`` (``G`` calls, ``X``).
    * ``output``: ``lse`` and ``out`` back (``2 G`` calls, ``X + Lambda``).
    * ``grad_out``: ``dout`` (``G`` calls, ``X``).
    * ``dq``: ``dq`` back (``G`` calls, ``X``).
    * ``dkv``: ``dk`` and ``dv`` back (``2 G`` calls, ``2 X``).
    """
    if ctx.split == "heads":
        return _heads_comm_bytes(ctx)
    s = _sizes(ctx)
    B, W, P, b, hd = s["B"], s["W"], s["P"], s["b"], s["HD"]
    gathers = 2 * s["halves"] * B * P
    gather_send = gathers * b * hd * 2 if W > 1 else 0
    gather = {"count": gathers, "send": gather_send, "recv": (W - 1) * gather_send}
    regather = dict(gather) if ctx.kv_backward == "regather" else {"count": 0, "send": 0, "recv": 0}
    blk = b * hd
    if ctx.dkv_reduce == "reduce_scatter":
        send = recv = B * P * (W - 1) * s["kinds"] * blk * 4
    else:
        r = ctx.rank
        send = B * P * sum(len(k) for j, k in enumerate(ctx.send_kinds) if j != r) * blk * 2
        recv = B * P * sum(len(k) for i, k in enumerate(ctx.recv_kinds) if i != r) * blk * 2
    reduction = {"kind": ctx.dkv_reduce, "count": B * P, "send": send, "recv": recv}
    return {"all_gather": gather, "regather": regather, "reduction": reduction}
