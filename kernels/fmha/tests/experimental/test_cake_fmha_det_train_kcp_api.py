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

Public-API suite of the deterministic context-parallel (KCP) dense multi-head attention module
``cake_pplx.cake_fmha_det_train_kcp`` and its package ``cake_pplx._backends.cake_fmha_det_train_kcp``, on the
host.

Without a process group of several ranks: the plan is built for every rank of a world by reading the group's size
and rank through ``torch.distributed`` patched for the call (no collective runs).  Checked exactly:

* the signatures of the entries (names, kinds, defaults), the same on the facade and on the package, and every call
  forwarded to the package with the caller's arguments;
* every documented ``build_context`` error, before any collective (no initialized group, a rank that is not the
  process's, the geometry, the options, the private knobs, no valid piece count with the least the ``2^31`` rule
  needs), and a rank that is not the process's on a real one-rank gloo group; ``dkv_reduce="reduce_scatter"`` (an
  NCCL sum has no fixed order) is refused, naming the non-deterministic module that has it;
* the token positions of both layouts on every rank (a permutation of the sequence);
* the call split of every rank, piece count, layout and mask: each local query sees exactly its causal prefix (every
  key, without the mask) once, each gathered key row is read by at most one call (the sources each half's calls read
  are the documented ones), every call is a positive multiple of 128 rows on both sides and only squares are causal,
  and zigzag gives every rank the same attention work;
* the merge blocks (the local rows cut where a call starts or ends, each block's covering calls and diagonals with
  their row offsets);
* the piece rule against an independent statement of it (divisibility, 128-row pieces, ``H * max(Sq, Skv) * D <
  2^31`` over every call of every rank) and the default (the smallest valid count of at least 4, else the largest);
* the byte queries against the documented formulas, derived from an independent statement of the calls, and at the
  design's production shape (64 ranks, 16384 tokens per rank, 32 heads of 128: 17.2 GB gathered, 6.4 GB of BF16
  all-to-all buffers per reduction piece);
* the merge of the forward's partial results in FP64 (the engine's merge on FP64 partials of an exact attention)
  against one FP64 attention over each query's whole key set, to a few units in the last place (critic N10): the
  fake steps of the engine tests keep the merge exact, so this is where its arithmetic is checked.

On a one-rank gloo group with the exact fake steps (``tests/cake/test_helpers/cake_fmha_kcp_fake.py``): both
layouts' outputs equal one unpartitioned fake call bit for bit; a backward that skips the start node
(``torch.autograd.grad(out, q)``) issues no reduction; with ``kv_backward="regather"`` the forward frees the gathered
pieces before the merge and the backward holds at most ``regather_depth`` gathered pieces (weak references to the
buffers, the collectives replaced by copies that keep no reference); a handle, a saved set and a pending object are
used once (a second use raises); a handle of one form is refused by the other form's entry; malformed operands,
contexts, ``attn_forward`` callables and results, a non-finite scale and a malformed ``overlap_with`` raise
``ValueError``.  Under ``torch.use_deterministic_algorithms(True)`` the autograd and explicit steps of both layouts
run, raise nothing, warn nothing that names the route or the deterministic mode, and still equal the unpartitioned
fake call bit for bit (every uninitialized buffer the mode fills with NaN is overwritten).  The
PyTorch cuDNN helper refuses a causal call that is not a square before it launches.  The package reads no environment
variable, and reaches the single-rank backward through its sibling package by name, not through a facade.

The head split (``split="heads"``): its refusals, each after the checks the two splits share (a head count the rank
count does not divide, at 3, 4, 8 and 64 ranks, naming the key split; the key split's ``pieces``, ``rs_inflight`` and
``regather_depth``, ``dkv_reduce="reduce_scatter"`` refused as not deterministic first; ``kv_backward="regather"``;
the private ``head_groups`` knob with the key split or not dividing ``H / W``); its plan (``H / W`` heads per rank,
one piece, no calls and no reduction plan, the options that do not apply stored as None, the calls in position order
with the mask and in the order of arrival without it); the heads of every rank and head group cover each head once;
a geometry without a valid piece count builds; the byte queries against their formulas and at 8 ranks of the
production shape.  On the one-rank group the equality, deterministic-algorithms, single-use, skipped-start and
malformed-argument checks run for both splits, and no buffer of the head split's all-to-alls outlives its pass.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import math
import warnings
import weakref
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.distributed as dist

import cake_pplx.cake_fmha_det_train_kcp as api
from tests.cake.test_helpers import cake_fmha_kcp_fake as fake

pytestmark = pytest.mark.cpu_only

PACKAGE = "cake_pplx._backends.cake_fmha_det_train_kcp"
SINGLE_RANK = "cake_pplx._backends.cake_fmha_det_train"
REQUIRED = inspect.Parameter.empty
P, K = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
# entry -> (package module, [(parameter, kind, default)])
SIGNATURES = {
    "cake_fmha_det_train_kcp_build_context": (
        "cake_kcp_plan",
        [
            ("group", P, REQUIRED),
            ("rank", P, REQUIRED),
            ("device", P, REQUIRED),
            ("tokens_per_rank", K, REQUIRED),
            ("heads", K, REQUIRED),
            ("head_dim", K, REQUIRED),
            ("layout", K, REQUIRED),
            ("batch", K, 1),
            ("causal", K, True),
            ("split", K, "keys"),
            ("pieces", K, None),
            ("kv_backward", K, None),
            ("dkv_reduce", K, "all_to_all"),
            ("rs_inflight", K, 1),
            ("regather_depth", K, 2),
            ("overlap", K, True),
            ("debug_sequence", K, False),
            ("debug_order", K, False),
            ("_kcp_test_knobs", K, None),
        ],
    ),
    "cake_fmha_det_train_kcp_local_positions": ("cake_kcp_plan", [("ctx", P, REQUIRED)]),
    "cake_fmha_det_train_kcp_pieces": ("cake_kcp_plan", [("ctx", P, REQUIRED)]),
    "cake_fmha_det_train_kcp_workspace_bytes": ("cake_kcp_plan", [("ctx", P, REQUIRED)]),
    "cake_fmha_det_train_kcp_comm_bytes": ("cake_kcp_plan", [("ctx", P, REQUIRED)]),
    "cake_fmha_det_train_kcp_start": ("cake_kcp", [("k", P, REQUIRED), ("v", P, REQUIRED), ("ctx", P, REQUIRED)]),
    "cake_fmha_det_kcp": (
        "cake_kcp",
        [
            ("q", P, REQUIRED),
            ("kv", P, REQUIRED),
            ("attn_forward", K, REQUIRED),
            ("softmax_scale", K, None),
            ("return_lse", K, False),
            ("overlap_with", K, ()),
        ],
    ),
    "cake_fmha_det_train_kcp_gather_start": (
        "cake_kcp",
        [("k", P, REQUIRED), ("v", P, REQUIRED), ("ctx", P, REQUIRED)],
    ),
    "cake_fmha_det_train_kcp_forward": (
        "cake_kcp",
        [("q", P, REQUIRED), ("kv", P, REQUIRED), ("attn_forward", K, REQUIRED), ("softmax_scale", K, None)],
    ),
    "cake_fmha_det_train_kcp_backward_start": ("cake_kcp", [("dout", P, REQUIRED), ("saved", P, REQUIRED)]),
    "cake_fmha_det_train_kcp_backward_finish": ("cake_kcp", [("pending", P, REQUIRED)]),
    "cake_fmha_det_train_kcp_torch_cudnn_forward": (
        "cake_kcp",
        [
            ("q", P, REQUIRED),
            ("k", P, REQUIRED),
            ("v", P, REQUIRED),
            ("causal", K, REQUIRED),
            ("softmax_scale", K, REQUIRED),
        ],
    ),
}
WORLDS = (1, 2, 3, 4, 8)
LAYOUTS = ("contiguous", "zigzag")
SPLITS = ("keys", "heads")
TWO31 = 2**31
# the head-groups refusal of the private knob
DIVIDING = "head_groups must be a positive int dividing heads / world"


def _mod(sub: str):
    return importlib.import_module(f"{PACKAGE}.{sub}")


def _knobs(**knobs: Any) -> dict[str, Any]:
    """The host knob and ``knobs``: the private ``_kcp_test_knobs`` of :func:`plan`."""
    return {"allow_cpu": True, **knobs}


@contextlib.contextmanager
def _group(world: int, rank: int):
    """``torch.distributed`` reporting an initialized group of ``world`` ranks in which this process is ``rank``."""
    with (
        mock.patch.object(dist, "is_available", lambda: True),
        mock.patch.object(dist, "is_initialized", lambda: True),
        mock.patch.object(dist, "get_world_size", lambda group=None: world),
        mock.patch.object(dist, "get_rank", lambda group=None: rank),
    ):
        yield


def plan(world: int, rank: int, **kwargs: Any):
    """The host context of ``rank`` in a group of ``world`` (no collective; the host knob)."""
    options = dict(tokens_per_rank=256, heads=2, head_dim=64, layout="contiguous")
    options.update(kwargs)
    knobs = options.pop("_kcp_test_knobs", {"allow_cpu": True})
    with _group(world, rank):
        return api.cake_fmha_det_train_kcp_build_context(
            object(), rank, options.pop("device", "cpu"), _kcp_test_knobs=knobs, **options
        )


def plans(world: int, **kwargs: Any) -> list:
    return [plan(world, r, **kwargs) for r in range(world)]


# ----------------------------------------------------------------------------------------------------------------
# Signatures and forwarding


@pytest.mark.parametrize("name", sorted(SIGNATURES))
def test_entry_signatures(name: str) -> None:
    """The facade entry and the package function it calls have the documented parameters (names, kinds, defaults)."""
    module, expected = SIGNATURES[name]
    for fn in (getattr(api, name), getattr(_mod(module), name)):
        found = [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]
        assert found == expected, (fn.__module__, name)


@pytest.mark.parametrize("name", sorted(SIGNATURES))
def test_facade_forwards_every_call(name: str, monkeypatch) -> None:
    """Each facade entry calls the package function of the same name once, with the caller's arguments."""
    module, expected = SIGNATURES[name]
    backend = getattr(_mod(module), name)
    seen = []
    monkeypatch.setattr(_mod(module), name, lambda *a, **k: seen.append((a, k)) or "result")
    values = {pname: object() for pname, _, _ in expected}
    args = [values[p] for p, kind, _ in expected if kind is P]
    kwargs = {p: values[p] for p, kind, _ in expected if kind is K}
    assert getattr(api, name)(*args, **kwargs) == "result"
    assert len(seen) == 1
    bound = inspect.signature(backend).bind(*seen[0][0], **seen[0][1])
    assert {p: id(v) for p, v in bound.arguments.items()} == {p: id(v) for p, v in values.items()}


# ----------------------------------------------------------------------------------------------------------------
# build_context errors


ERRORS = [
    (dict(tokens_per_rank=100), "multiple of 128"),
    (dict(tokens_per_rank=128, layout="zigzag"), "multiple of 256"),
    (dict(tokens_per_rank=0), "tokens_per_rank must be a positive int"),
    (dict(tokens_per_rank=True), "tokens_per_rank must be a positive int"),
    (dict(tokens_per_rank=256.0), "tokens_per_rank must be a positive int"),
    (dict(heads=0), "heads must be a positive int"),
    (dict(heads=65536), "at most 65535"),
    (dict(batch=65536), "at most 65535"),
    (dict(batch=0), "batch must be a positive int"),
    (dict(head_dim=96), "head_dim must be one of"),
    (dict(head_dim=256), "head_dim must be one of"),
    (dict(layout="ring"), "layout must be one of"),
    (dict(causal=1), "causal must be a bool"),
    (dict(overlap="yes"), "overlap must be a bool"),
    (dict(debug_sequence=None), "debug_sequence must be a bool"),
    (dict(debug_order=0), "debug_order must be a bool"),
    (dict(kv_backward="drop"), "kv_backward must be one of"),
    (dict(dkv_reduce="all_reduce"), "dkv_reduce must be one of"),
    (dict(dkv_reduce="reduce_scatter"), "is not deterministic"),
    (dict(rs_inflight=-1), "rs_inflight must be None or an int"),
    (dict(rs_inflight=True), "rs_inflight must be None or an int"),
    (dict(rs_inflight=1.5), "rs_inflight must be None or an int"),
    (dict(regather_depth=0), "regather_depth must be a positive int"),
    (dict(pieces=0), "pieces must be a positive int"),
    (dict(tokens_per_rank=512, pieces=3), r"pieces=3 is not valid.*valid: \[1, 2, 4\]"),
    (dict(tokens_per_rank=512, pieces=8), r"pieces=8 is not valid"),
    (dict(tokens_per_rank=512, layout="zigzag", pieces=4), r"pieces=4 is not valid.*valid: \[1, 2\]"),
    (dict(tokens_per_rank=131072, heads=128, head_dim=128), "below 2\\^31"),
    (dict(device="cuda:x"), "device must name a torch device"),
    (dict(_kcp_test_knobs={"allow_cpu": True, "colour": 1}), "_kcp_test_knobs takes"),
    (dict(_kcp_test_knobs={"allow_cpu": True, "marks": 3}), "marks'\\] must be callable"),
    (dict(_kcp_test_knobs={"allow_cpu": True, "attn_backward": 3}), "attn_backward'\\] must be callable"),
    (dict(_kcp_test_knobs={}), "must be a CUDA device"),
]
# split="heads" on 4 ranks: each refusal of the head split, and checks the two splits share that run before it (the
# reduce-scatter is refused as not deterministic before the head split's own checks)
HEADS_ERRORS = [
    (dict(split="rows"), "split must be 'keys' or 'heads'"),
    (dict(split=None), "split must be 'keys' or 'heads'"),
    (dict(split="heads", heads=6), "split='heads' needs heads divisible by the group size"),
    (dict(split="heads"), "split='heads' needs heads divisible by the group size"),
    (dict(split="heads", heads=4, pieces=2), "pieces applies to split='keys' only"),
    (dict(split="heads", heads=4, pieces=1), "pieces applies to split='keys' only"),
    (dict(split="heads", heads=4, dkv_reduce="reduce_scatter"), "is not deterministic"),
    (dict(split="heads", heads=4, rs_inflight=None), "rs_inflight applies to split='keys' only"),
    (dict(split="heads", heads=4, rs_inflight=0), "rs_inflight applies to split='keys' only"),
    (dict(split="heads", heads=4, regather_depth=1), "regather_depth applies to split='keys' only"),
    (dict(split="heads", heads=4, kv_backward="regather"), "split='heads' keeps the exchanged keys and values"),
    (dict(split="heads", heads=8, _kcp_test_knobs=_knobs(head_groups=3)), DIVIDING),
    (dict(split="heads", heads=8, _kcp_test_knobs=_knobs(head_groups=4)), DIVIDING),
    (dict(split="heads", heads=8, _kcp_test_knobs=_knobs(head_groups=0)), DIVIDING),
    (dict(split="heads", heads=8, _kcp_test_knobs=_knobs(head_groups=True)), DIVIDING),
    (dict(split="heads", heads=8, _kcp_test_knobs=_knobs(head_groups=2.0)), DIVIDING),
    (dict(_kcp_test_knobs=_knobs(head_groups=2)), "head_groups applies to split='heads' only"),
    (dict(split="heads", heads=6, kv_backward="drop"), "kv_backward must be one of"),
    (dict(split="heads", heads=6, tokens_per_rank=128, layout="zigzag"), "multiple of 256"),
    (dict(split="heads", heads=6, head_dim=96), "head_dim must be one of"),
]


@pytest.mark.parametrize(("edit", "match"), ERRORS, ids=[f"error{i}" for i in range(len(ERRORS))])
def test_build_context_errors(edit: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        plan(4, 1, **edit)


@pytest.mark.parametrize(("edit", "match"), HEADS_ERRORS, ids=[f"heads_error{i}" for i in range(len(HEADS_ERRORS))])
def test_build_context_errors_of_the_head_split(edit: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        plan(4, 1, **edit)


@pytest.mark.parametrize(("world", "heads"), [(3, 4), (3, 8), (4, 6), (4, 2), (8, 4), (64, 32)])
def test_the_head_split_needs_heads_divisible_by_the_group_size(world: int, heads: int) -> None:
    """Each rank holds ``H / W`` whole heads: a head count the rank count does not divide is refused on every rank,
    naming both counts and the key split (there is no hybrid split)."""
    for rank in (0, world - 1):
        with pytest.raises(ValueError) as refused:
            plan(world, rank, heads=heads, split="heads")
        message = str(refused.value)
        assert "split='heads' needs heads divisible by the group size" in message, message
        assert f"heads={heads}" in message and f"world={world}" in message, message
        assert "use split='keys'" in message, message


def test_build_context_refuses_the_reduce_scatter_naming_the_nondet_module() -> None:
    """The reduce-scatter (an NCCL sum, no fixed order) is the non-deterministic module's: the refusal names that
    module and the all-to-all; the only reduction of the plan is the all-to-all."""
    plan_module = _mod("cake_kcp_plan")
    assert tuple(plan_module.DKV_REDUCE_MODES) == ("all_to_all",)
    with pytest.raises(ValueError) as refused:
        plan(4, 1, dkv_reduce="reduce_scatter")
    message = str(refused.value)
    assert "dkv_reduce='all_to_all'" in message and "cake_pplx.cake_fmha_nondet_train_kcp" in message, message
    assert plan(4, 1).dkv_reduce == "all_to_all"


def test_build_context_refuses_a_geometry_without_a_valid_piece_count() -> None:
    """64 ranks of 128 tokens, 4096 heads of 128: the widest contiguous call (63 rows of 128 keys) breaks ``2^31`` at
    every piece count; the message names the least count the rule needs (2)."""
    with pytest.raises(ValueError, match=r"no piece count.*pieces >= 2"):
        plan(64, 63, tokens_per_rank=128, heads=4096, head_dim=128)


def test_the_head_split_builds_where_the_key_split_has_no_piece_count() -> None:
    """The piece rule is the key split's only: the geometry above builds with ``split="heads"`` (64 heads per rank,
    one call per head group over the 8192 tokens, ``64 * 8192 * 128 < 2^31``)."""
    ctx = plan(64, 63, tokens_per_rank=128, heads=4096, head_dim=128, split="heads")
    assert (api.cake_fmha_det_train_kcp_pieces(ctx), ctx.heads_local, ctx.group_heads) == (1, 64, 64)


def test_build_context_refuses_a_missing_group_and_a_foreign_rank() -> None:
    with _group(4, 1):
        build = api.cake_fmha_det_train_kcp_build_context
        options = dict(tokens_per_rank=256, heads=2, head_dim=64, layout="contiguous")
        knobs = {"allow_cpu": True}
        with pytest.raises(ValueError, match="got None"):
            build(None, 1, "cpu", _kcp_test_knobs=knobs, **options)
        for rank in (2, True, 1.0):
            with pytest.raises(ValueError, match="is not this process's rank 1"):
                build(object(), rank, "cpu", _kcp_test_knobs=knobs, **options)
    with mock.patch.object(dist, "is_initialized", lambda: False):
        with pytest.raises(ValueError, match="initialized torch.distributed process group"):
            api.cake_fmha_det_train_kcp_build_context(object(), 0, "cpu", _kcp_test_knobs=knobs, **options)


@pytest.fixture
def world_one(tmp_path):
    """A real one-rank gloo group (``file://`` store in ``tmp_path``)."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("torch.distributed with gloo is not available")
    if dist.is_initialized():
        pytest.skip("a default process group is already initialized in this process")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def test_build_context_reads_the_real_group(world_one) -> None:
    ctx = api.cake_fmha_det_train_kcp_build_context(
        world_one,
        0,
        "cpu",
        tokens_per_rank=256,
        heads=2,
        head_dim=64,
        layout="zigzag",
        _kcp_test_knobs={"allow_cpu": True},
    )
    assert (ctx.rank, ctx.world, api.cake_fmha_det_train_kcp_pieces(ctx)) == (0, 1, 1)
    with pytest.raises(ValueError, match="is not this process's rank 0 in the group \\(size 1\\)"):
        api.cake_fmha_det_train_kcp_build_context(
            world_one,
            1,
            "cpu",
            tokens_per_rank=256,
            heads=2,
            head_dim=64,
            layout="zigzag",
            _kcp_test_knobs={"allow_cpu": True},
        )


# ----------------------------------------------------------------------------------------------------------------
# Positions, calls, merge blocks


def expected_positions(world: int, rank: int, tokens: int, layout: str) -> torch.Tensor:
    if layout == "contiguous":
        return torch.arange(rank * tokens, (rank + 1) * tokens)
    c = tokens // 2
    return torch.cat(
        (torch.arange(rank * c, (rank + 1) * c), torch.arange((2 * world - 1 - rank) * c, (2 * world - rank) * c))
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("world", WORLDS)
def test_local_positions(world: int, layout: str) -> None:
    """``[r T, (r + 1) T)`` for contiguous; chunk ``r`` then chunk ``2 W - 1 - r`` of ``T / 2`` for zigzag; together a
    permutation of the sequence; int64 on the context's device."""
    seen = []
    for ctx in plans(world, tokens_per_rank=512, layout=layout):
        found = api.cake_fmha_det_train_kcp_local_positions(ctx)
        assert found.dtype == torch.int64 and found.device == torch.device("cpu")
        assert torch.equal(found, expected_positions(world, ctx.rank, 512, layout)), ctx.rank
        seen.append(found)
    assert torch.equal(torch.sort(torch.cat(seen)).values, torch.arange(world * 512))


def used_sources(world: int, rank: int, layout: str, causal: bool) -> list[set[int]]:
    """Per half, the source ranks whose gathered rows this rank's calls read (the design's split)."""
    every = set(range(world))
    if not causal:
        return [every] if layout == "contiguous" else [every, every]
    if layout == "contiguous":
        return [set(range(rank))]
    return [every, set(range(rank + 1, world))]


def _call_keys(pos_of: list[torch.Tensor], ctx, call, p: int) -> torch.Tensor:
    """The global positions of the keys a call reads in piece ``p``: rows ``[j0 b, j1 b)`` of the rank-major buffer
    of half ``call.half``, the ``b`` local rows ``half * c + p * b ..`` of each source rank."""
    b, r0 = ctx.piece_rows, call.half * ctx.chunk + p * ctx.piece_rows
    return torch.cat([pos_of[j][r0 : r0 + b] for j in range(call.j0, call.j1)])


GEOMETRIES = [
    (world, tokens, layout, causal)
    for world in WORLDS
    for tokens in (256, 512)
    for layout in LAYOUTS
    for causal in (True, False)
]


@pytest.mark.parametrize(("world", "tokens", "layout", "causal"), GEOMETRIES)
def test_the_calls_cover_each_causal_prefix_exactly_once(world: int, tokens: int, layout: str, causal: bool) -> None:
    """Per rank and valid piece count: every (local query, key) pair of the mask is covered by exactly one call or
    diagonal and no other pair is; each gathered row is read by at most one call, from the documented sources of
    each half; calls are positive multiples of 128 rows, diagonals are causal squares of local rows in position
    order; with the zigzag mask every rank has the same attention work."""
    total = world * tokens
    valid = plan(world, 0, tokens_per_rank=tokens, layout=layout, causal=causal).valid_pieces
    assert valid
    for pieces in valid:
        ctxs = plans(world, tokens_per_rank=tokens, layout=layout, causal=causal, pieces=pieces)
        pos_of = [api.cake_fmha_det_train_kcp_local_positions(ctx) for ctx in ctxs]
        work = []
        for ctx in ctxs:
            pos = pos_of[ctx.rank]
            pairs = torch.zeros(tokens, total, dtype=torch.int32)
            reads = torch.zeros(ctx.halves, world, dtype=torch.int32)
            for call in ctx.calls:
                assert call.q1 > call.q0 and call.j1 > call.j0
                assert (call.q1 - call.q0) % 128 == 0 and ((call.j1 - call.j0) * ctx.piece_rows) % 128 == 0
                reads[call.half, call.j0 : call.j1] += 1
                for p in range(pieces):
                    keys = _call_keys(pos_of, ctx, call, p)
                    pairs[call.q0 : call.q1, keys] += 1
            for d in ctx.diagonals:
                n = d.q1 - d.q0
                assert n % 128 == 0 and torch.equal(pos[d.q0 : d.q1], torch.arange(int(pos[d.q0]), int(pos[d.q0]) + n))
                pairs[d.q0 : d.q1, pos[d.q0 : d.q1]] += torch.tril(torch.ones(n, n, dtype=torch.int32))
            want = (
                (torch.arange(total)[None, :] <= pos[:, None])
                if causal
                else torch.ones(tokens, total, dtype=torch.bool)
            )
            assert torch.equal(pairs, want.to(torch.int32)), (pieces, ctx.rank)
            assert int(reads.max()) <= 1, (pieces, ctx.rank)
            used = [set(torch.nonzero(reads[h]).flatten().tolist()) for h in range(ctx.halves)]
            assert used == used_sources(world, ctx.rank, layout, causal), (pieces, ctx.rank)
            assert (len(ctx.diagonals) > 0) == causal
            work.append(int(pairs.sum()))
        if layout == "zigzag" or not causal:
            assert len(set(work)) == 1, work


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("world", (1, 2, 4))
def test_merge_blocks(world: int, layout: str) -> None:
    """The blocks tile the local rows in order; each block lists, in order, exactly the calls and diagonals that
    cover it, each with the block's row offset inside it."""
    for ctx in plans(world, tokens_per_rank=512, layout=layout, pieces=2):
        edge = 0
        for r0, r1, calls, diagonals in ctx.blocks:
            assert r0 == edge and r1 > r0
            edge = r1
            covering = [i for i, c in enumerate(ctx.calls) if c.q0 <= r0 < c.q1]
            assert [i for i, _ in calls] == covering
            assert [i for i, _ in diagonals] == [i for i, d in enumerate(ctx.diagonals) if d.q0 <= r0 < d.q1]
            for i, off in calls:
                assert ctx.calls[i].q0 + off == r0 and r1 <= ctx.calls[i].q1
            for i, off in diagonals:
                assert ctx.diagonals[i].q0 + off == r0 and r1 <= ctx.diagonals[i].q1
        assert edge == 512


@pytest.mark.parametrize("causal", (True, False), ids=("causal", "full"))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("world", WORLDS)
def test_the_head_split_plan(world: int, layout: str, causal: bool) -> None:
    """``split="heads"``: ``H / W`` heads per rank in one head group, one piece, no calls, diagonals, merge blocks or
    reduction plan, the key split's ``chunk`` / ``halves`` / ``kinds`` and token positions; ``kv_backward`` resolved
    to ``"keep"``, the options that do not apply stored as None.  The calls take the whole sequence in position order
    with the mask (``arrival_order`` False for zigzag; contiguous arrival is position order) and in the order of
    arrival without it (source rank major, each rank's local rows in order): every local row of every rank lands on
    exactly one call row, and with the mask that row is its position."""
    tokens, heads = 512, 24
    seen = torch.zeros(world * tokens, dtype=torch.int32)
    for ctx in plans(world, tokens_per_rank=tokens, heads=heads, layout=layout, causal=causal, split="heads"):
        keys = plan(world, ctx.rank, tokens_per_rank=tokens, heads=heads, layout=layout, causal=causal)
        assert (ctx.split, keys.split, keys.head_groups) == ("heads", "keys", 1)
        assert (ctx.heads_local, ctx.head_groups, ctx.group_heads) == (heads // world, 1, heads // world)
        assert api.cake_fmha_det_train_kcp_pieces(ctx) == ctx.pieces == 1
        assert (ctx.valid_pieces, ctx.piece_rows) == ((), 0)
        assert ctx.calls == ctx.diagonals == ctx.blocks == ()
        assert ctx.send_kinds == ctx.recv_kinds == ctx.recv_runs == ctx.send_base == ctx.recv_base == ()
        assert (ctx.send_blocks, ctx.recv_blocks) == (0, 0)
        assert (ctx.kv_backward, ctx.dkv_reduce, ctx.rs_inflight, ctx.regather_depth) == ("keep", None, None, None)
        assert (ctx.chunk, ctx.halves, ctx.kinds) == (keys.chunk, keys.halves, keys.kinds)
        assert ctx.arrival_order == (layout == "contiguous" or not causal)
        pos = api.cake_fmha_det_train_kcp_local_positions(ctx)
        assert torch.equal(pos, expected_positions(world, ctx.rank, tokens, layout)), ctx.rank
        row = ctx.rank * tokens + torch.arange(tokens) if ctx.arrival_order else pos
        if causal:  # the top-left mask of the square call needs position order
            assert torch.equal(row, pos), ctx.rank
        seen.index_add_(0, row, torch.ones(tokens, dtype=torch.int32))
    assert torch.equal(seen, torch.ones(world * tokens, dtype=torch.int32))


@pytest.mark.parametrize(("world", "groups"), [(1, 1), (1, 3), (2, 2), (3, 4), (4, 2), (8, 3)])
def test_the_head_split_partitions_the_heads_once(world: int, groups: int) -> None:
    """Rank ``j``'s head group ``g`` holds the heads ``j Hl + g Hg + i`` (``Hl = H / W``, ``Hg = Hl / G``, ``G`` the
    private ``head_groups`` knob): over every rank and group, each head once.  ``signature()`` ends with the split
    and the group count (the det bits depend on ``G``), and the context's repr names the split; a key-split context
    has one group."""
    heads = 24
    seen = torch.zeros(heads, dtype=torch.int32)
    for ctx in plans(world, heads=heads, split="heads", _kcp_test_knobs=_knobs(head_groups=groups)):
        assert (ctx.heads_local, ctx.head_groups, ctx.group_heads) == (heads // world, groups, heads // world // groups)
        for g in range(ctx.head_groups):
            for i in range(ctx.group_heads):
                seen[ctx.rank * ctx.heads_local + g * ctx.group_heads + i] += 1
        assert ctx.signature()[-2:] == ("heads", groups), ctx.signature()
        assert "split='heads'" in repr(ctx), repr(ctx)
    assert torch.equal(seen, torch.ones(heads, dtype=torch.int32))
    keys = plan(world, 0, heads=heads)
    assert keys.signature()[-2:] == ("keys", 1) and "split='keys'" in repr(keys), (keys.signature(), repr(keys))


# ----------------------------------------------------------------------------------------------------------------
# Piece rule and byte queries


def expected_valid(world: int, tokens: int, heads: int, head_dim: int, layout: str, causal: bool) -> list[int]:
    """The piece rule stated on its own: ``P`` divides the half's rows into 128-row multiples, and the widest call of
    any rank (a diagonal or query block of ``T`` rows; ``(W - 1) b`` keys for the causal contiguous prefix, ``W b``
    otherwise) keeps ``H * max(Sq, Skv) * D < 2^31``."""
    n = tokens // 2 if layout == "zigzag" else tokens
    found = []
    for p in range(1, n + 1):
        if n % p or (n // p) % 128:
            continue
        b = n // p
        keys = (world - 1) * b if (layout == "contiguous" and causal) else world * b
        if heads * head_dim * max(tokens, keys) < TWO31:
            found.append(p)
    return found


PIECE_GEOMETRIES = [
    (2, 512, 4, 128, "contiguous", True, [1, 2, 4], 4),
    (2, 512, 4, 128, "zigzag", True, [1, 2], 2),
    (4, 1024, 4, 64, "zigzag", True, [1, 2, 4], 4),
    (64, 16384, 32, 128, "zigzag", True, [2, 4, 8, 16, 32, 64], 4),
    (64, 16384, 32, 128, "contiguous", True, [2, 4, 8, 16, 32, 64, 128], 4),
    (64, 16384, 32, 128, "contiguous", False, [4, 8, 16, 32, 64, 128], 4),
    (64, 1024, 1024, 128, "zigzag", False, [4], 4),
    (64, 1024, 1024, 128, "zigzag", True, [4], 4),
]


@pytest.mark.parametrize(
    ("world", "tokens", "heads", "head_dim", "layout", "causal", "valid", "default"), PIECE_GEOMETRIES
)
def test_piece_rule_and_default(world, tokens, heads, head_dim, layout, causal, valid, default) -> None:
    ctx = plan(world, world - 1, tokens_per_rank=tokens, heads=heads, head_dim=head_dim, layout=layout, causal=causal)
    assert list(ctx.valid_pieces) == valid == expected_valid(world, tokens, heads, head_dim, layout, causal)
    assert api.cake_fmha_det_train_kcp_pieces(ctx) == default
    for rank in (0, world // 2, world - 1):
        assert (
            plan(
                world, rank, tokens_per_rank=tokens, heads=heads, head_dim=head_dim, layout=layout, causal=causal
            ).valid_pieces
            == ctx.valid_pieces
        )


def expected_rows(world: int, rank: int, tokens: int, layout: str, causal: bool) -> tuple[int, int]:
    """(query rows of the calls of one piece, rows of the diagonals) of ``rank``, stated on its own."""
    c = tokens // 2
    if not causal:
        return (tokens if layout == "contiguous" else 2 * tokens), 0
    if layout == "contiguous":
        return (tokens if rank > 0 else 0), tokens
    return (tokens if rank > 0 else 0) + c + (c if rank < world - 1 else 0), tokens


def kinds_to(world: int, rank: int, dest: int, layout: str, causal: bool) -> int:
    """The gradient blocks (``dK`` and ``dV`` per half) ``rank``'s calls write for the rows of ``dest``."""
    return 2 * sum(dest in used for used in used_sources(world, rank, layout, causal))


BYTE_CASES = [
    dict(world=4, tokens=512, layout="zigzag", pieces=2, kv_backward="keep"),
    dict(world=4, tokens=512, layout="contiguous", pieces=4, regather_depth=3),
    dict(world=4, tokens=512, layout="contiguous", pieces=4, rs_inflight=None, batch=2),
    dict(world=3, tokens=512, layout="zigzag", pieces=2, causal=False, rs_inflight=0),
    dict(world=2, tokens=256, layout="contiguous", pieces=1, causal=False),
    dict(world=8, tokens=512, layout="zigzag", pieces=1, batch=3, dkv_reduce="all_to_all"),
    dict(world=1, tokens=256, layout="zigzag", pieces=1),
]


@pytest.mark.parametrize("case", BYTE_CASES, ids=[f"bytes{i}" for i in range(len(BYTE_CASES))])
def test_byte_queries_follow_their_formulas(case: dict) -> None:
    case = dict(case)
    world, tokens = case.pop("world"), case.pop("tokens")
    heads, head_dim = 3, 64
    hd = heads * head_dim
    layout, causal = case["layout"], case.get("causal", True)
    batch = case.get("batch", 1)
    for ctx in plans(world, tokens_per_rank=tokens, heads=heads, head_dim=head_dim, **case):
        r, pieces, b = ctx.rank, ctx.pieces, ctx.piece_rows
        halves = 2 if layout == "zigzag" else 1
        assert b == (tokens // halves) // pieces
        piece = batch * halves * 2 * world * b * hd * 2
        depth = case.get("regather_depth", 2)
        kept = case.get("kv_backward", "regather") == "keep"
        rows, diagonal_rows = expected_rows(world, r, tokens, layout, causal)
        send_blocks = sum(kinds_to(world, r, j, layout, causal) for j in range(world))
        recv_blocks = sum(kinds_to(world, i, r, layout, causal) for i in range(world))
        # the all-to-all's BF16 send and receive buffers (the blocks this rank writes, and the blocks written for it)
        reduction = batch * (send_blocks + recv_blocks) * b * hd * 2
        inflight = case.get("rs_inflight", 1)
        live = pieces if inflight is None else min(pieces, inflight + 1)
        # the largest merge block: causal zigzag cuts the local rows at T / 2 (the diagonals), every other split not
        merge_rows = tokens // 2 if (layout == "zigzag" and causal) else tokens
        want = {
            "gathered_piece": piece,
            "gathered_forward": pieces * piece,
            "gathered_backward": pieces * piece if kept else min(pieces, depth) * piece,
            "forward_partials": batch * (pieces * rows + diagonal_rows) * (hd * 2 + heads * 4),
            "merge_block": merge_rows * hd * 4,
            "saved": batch * tokens * hd * 2 + batch * heads * tokens * 4,
            "bf16_kv_copies": batch * tokens * 2 * hd * 2,
            "reduction_piece": reduction,
            "reduction_in_flight": live * reduction,
            "own_rows": batch * tokens * 2 * hd * 4,
            "dq_accumulator": batch * tokens * hd * 4,
            "diagonal_grads": batch * tokens * 2 * hd * 4 if causal else 0,
        }
        # "regather" frees the gathered pieces before the merge; "keep" holds them through it
        at_merge = (
            want["gathered_forward"] + want["merge_block"]
            if kept
            else max(want["gathered_forward"], want["merge_block"])
        )
        want["forward_peak"] = at_merge + want["forward_partials"] + want["saved"]
        want["backward_peak"] = (
            want["saved"]
            + want["gathered_backward"]
            + want["reduction_in_flight"]
            + want["own_rows"]
            + want["dq_accumulator"]
            + want["diagonal_grads"]
        )
        assert api.cake_fmha_det_train_kcp_workspace_bytes(ctx) == want, r
        gathers = 2 * halves * batch * pieces
        gather = {"count": gathers, "send": gathers * b * hd * 2 if world > 1 else 0}
        gather["recv"] = (world - 1) * gather["send"]
        send = batch * pieces * sum(kinds_to(world, r, j, layout, causal) for j in range(world) if j != r) * b * hd * 2
        recv = batch * pieces * sum(kinds_to(world, i, r, layout, causal) for i in range(world) if i != r) * b * hd * 2
        assert api.cake_fmha_det_train_kcp_comm_bytes(ctx) == {
            "all_gather": gather,
            "regather": {"count": 0, "send": 0, "recv": 0} if kept else dict(gather),
            "reduction": {"kind": "all_to_all", "count": batch * pieces, "send": send, "recv": recv},
        }, r


def test_byte_queries_at_the_production_shape() -> None:
    """64 ranks of 16384 tokens, 32 heads of 128, zigzag, default 4 pieces of 2048 rows: 17.2 GB of gathered keys and
    values, 8.6 GB in flight with ``regather_depth=2``; per piece the all-to-all's BF16 buffers hold 382 blocks of
    2048 x 4096 (every rank: 128 + 2 (63 - r) sent, 128 + 2 r received), 6.4 GB, two live with ``rs_inflight=1``."""
    for rank in (0, 31, 63):
        ctx = plan(64, rank, tokens_per_rank=16384, heads=32, head_dim=128, layout="zigzag")
        assert (ctx.pieces, ctx.piece_rows) == (4, 2048)
        assert (ctx.send_blocks, ctx.recv_blocks) == (128 + 2 * (63 - rank), 128 + 2 * rank)
        sizes = api.cake_fmha_det_train_kcp_workspace_bytes(ctx)
        assert sizes["gathered_forward"] == 2 * 64 * 16384 * 4096 * 2 == 17_179_869_184
        assert sizes["gathered_backward"] == 8_589_934_592
        assert sizes["reduction_piece"] == 382 * 2048 * 4096 * 2 == 6_408_896_512
        assert sizes["reduction_in_flight"] == 12_817_793_024


HEADS_BYTE_CASES = [
    dict(world=4, tokens=512, layout="zigzag"),
    dict(world=4, tokens=256, layout="contiguous"),
    dict(world=2, tokens=512, layout="zigzag", causal=False),
    dict(world=4, tokens=256, layout="contiguous", batch=2),
    dict(world=8, tokens=512, layout="zigzag", batch=3, groups=3),
    dict(world=3, tokens=256, layout="contiguous", causal=False, groups=2),
    dict(world=1, tokens=256, layout="zigzag", groups=4),
]


@pytest.mark.parametrize("case", HEADS_BYTE_CASES, ids=[f"heads_bytes{i}" for i in range(len(HEADS_BYTE_CASES))])
def test_the_head_split_byte_queries_follow_their_formulas(case: dict) -> None:
    """``split="heads"``, with ``E = B T H D * 2`` (one BF16 tensor of the rank's shape), ``L = B H T * 4`` (one FP32
    ``lse``), their off-rank parts ``X = (W - 1) / W * E`` and ``Lambda = (W - 1) / W * L``, ``G`` head groups and
    ``c = 1`` when the exchanged tensors need a reorder copy (zigzag with the mask, or a batch above 1): every
    exchange is an all-to-all, ``kv`` ``2 G`` calls of ``2 X``, ``query`` ``G`` of ``X``, ``output`` ``2 G`` of
    ``X + Lambda``, ``grad_out`` and ``dq`` ``G`` of ``X``, ``dkv`` ``2 G`` of ``2 X`` (``8 X + Lambda`` a step);
    the workspace ``exchanged`` ``E``, ``start`` ``(4 + 2 c) E``, ``saved`` ``4 E + L``, no BF16 copies,
    ``forward_peak`` ``(6 + c) E + 4 L``, and ``backward_peak`` (an estimate) at least ``saved`` and the exchanged
    ``dout``."""
    case = dict(case)
    world, tokens, groups = case.pop("world"), case.pop("tokens"), case.pop("groups", None)
    knobs = _knobs() if groups is None else _knobs(head_groups=groups)
    groups = groups or 1
    heads, head_dim = 24, 64
    batch, causal = case.get("batch", 1), case.get("causal", True)
    e = batch * tokens * heads * head_dim * 2
    lse = batch * heads * tokens * 4
    x, lam = (world - 1) * e // world, (world - 1) * lse // world
    c = int((case["layout"] == "zigzag" and causal) or batch > 1)

    def exchange(count: int, nbytes: int) -> dict:
        return {"kind": "all_to_all", "count": count, "send": nbytes, "recv": nbytes}

    ctxs = plans(
        world, tokens_per_rank=tokens, heads=heads, head_dim=head_dim, split="heads", _kcp_test_knobs=knobs, **case
    )
    for ctx in ctxs:
        assert api.cake_fmha_det_train_kcp_comm_bytes(ctx) == {
            "kv": exchange(2 * groups, 2 * x),
            "query": exchange(groups, x),
            "output": exchange(2 * groups, x + lam),
            "grad_out": exchange(groups, x),
            "dq": exchange(groups, x),
            "dkv": exchange(2 * groups, 2 * x),
        }, ctx.rank
        sizes = api.cake_fmha_det_train_kcp_workspace_bytes(ctx)
        assert set(sizes) == {"exchanged", "start", "saved", "bf16_kv_copies", "forward_peak", "backward_peak"}
        exact = {name: sizes[name] for name in ("exchanged", "start", "saved", "bf16_kv_copies", "forward_peak")}
        assert exact == {
            "exchanged": e,
            "start": (4 + 2 * c) * e,
            "saved": 4 * e + lse,
            "bf16_kv_copies": 0,
            "forward_peak": (6 + c) * e + 4 * lse,
        }, ctx.rank
        assert isinstance(sizes["backward_peak"], int) and sizes["backward_peak"] >= sizes["saved"] + e, ctx.rank


def test_the_head_split_byte_queries_at_a_production_shape() -> None:
    """The production shape (64 ranks, 32 heads of 128) is refused by the head split; at 8 ranks of 16384 tokens,
    zigzag: one exchanged tensor is 128 MiB (112 MiB of it off-rank), a step moves ``8 X + Lambda`` = 0.94 GB of
    all-to-all payload per rank, the forward saves 0.54 GB and peaks at 0.95 GB."""
    with pytest.raises(ValueError, match="split='heads' needs heads divisible by the group size"):
        plan(64, 63, tokens_per_rank=16384, heads=32, head_dim=128, layout="zigzag", split="heads")
    for rank in (0, 7):
        ctx = plan(8, rank, tokens_per_rank=16384, heads=32, head_dim=128, layout="zigzag", split="heads")
        assert (ctx.heads_local, ctx.group_heads) == (4, 4)
        comm = api.cake_fmha_det_train_kcp_comm_bytes(ctx)
        assert comm["kv"] == {"kind": "all_to_all", "count": 2, "send": 234_881_024, "recv": 234_881_024}
        assert comm["output"]["send"] == 117_440_512 + 1_835_008
        assert sum(entry["send"] for entry in comm.values()) == 8 * 117_440_512 + 1_835_008 == 941_359_104
        sizes = api.cake_fmha_det_train_kcp_workspace_bytes(ctx)
        assert sizes["exchanged"] == 16384 * 32 * 128 * 2 == 134_217_728
        assert sizes["start"] == 6 * 134_217_728 == 805_306_368
        assert sizes["saved"] == 4 * 134_217_728 + 32 * 16384 * 4 == 538_968_064
        assert sizes["forward_peak"] == 7 * 134_217_728 + 4 * 2_097_152 == 947_912_704


# ----------------------------------------------------------------------------------------------------------------
# The merge in FP64 (critic N10)


def _attention64(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, causal: bool):
    """FP64 attention of ``q [1, Sq, H, D]`` over ``k``, ``v`` ``[1, Skv, H, D]``: ``(out [1, Sq, H, D],
    lse [1, H, Sq])``; ``causal``: top-left on a square."""
    s = torch.einsum("bihd,bjhd->bhij", q, k) * scale
    if causal:
        n = q.shape[1]
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), -math.inf)
    lse = torch.logsumexp(s, -1)
    out = torch.einsum("bhij,bjhd->bihd", torch.exp(s - lse[..., None]), v)
    return out, lse


@pytest.mark.parametrize("causal", (True, False), ids=("causal", "full"))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("world", (1, 2, 3, 4))
def test_the_merge_of_partials_is_exact_in_fp64(world: int, layout: str, causal: bool) -> None:
    """The engine's merge (``cake_kcp._merge``, the forward's fixed-order ``logaddexp`` chain and ``sum exp(lse_x -
    lse) out_x``) of FP64 partials, one per call of every piece and per diagonal, equals one FP64 attention of each
    local query over its whole key set, on every rank and valid piece count: the differences stay within 256 units in
    the last place of FP64 of the exponent arguments (``max |lse|``), times ``max |v|`` for ``out``."""
    merge = _mod("cake_kcp")._merge
    tokens, heads, head_dim = 256, 2, 64
    scale = head_dim**-0.5
    generator = torch.Generator().manual_seed(1000 + world)
    total = world * tokens
    q, k, v = (torch.randn(1, total, heads, head_dim, generator=generator, dtype=torch.float64) for _ in range(3))
    for pieces in plan(world, 0, tokens_per_rank=tokens, layout=layout, causal=causal).valid_pieces:
        ctxs = plans(
            world, tokens_per_rank=tokens, heads=heads, head_dim=head_dim, layout=layout, causal=causal, pieces=pieces
        )
        pos_of = [api.cake_fmha_det_train_kcp_local_positions(ctx) for ctx in ctxs]
        for ctx in ctxs:
            pos = pos_of[ctx.rank]
            parts: list[Any] = [None] * (pieces * len(ctx.calls) + len(ctx.diagonals))
            for p in range(pieces):
                for i, call in enumerate(ctx.calls):
                    keys = _call_keys(pos_of, ctx, call, p)
                    rows = pos[call.q0 : call.q1]
                    parts[p * len(ctx.calls) + i] = _attention64(q[:, rows], k[:, keys], v[:, keys], scale, False)
            for i, d in enumerate(ctx.diagonals):
                rows = pos[d.q0 : d.q1]
                parts[pieces * len(ctx.calls) + i] = _attention64(q[:, rows], k[:, rows], v[:, rows], scale, True)
            out = torch.full((1, tokens, heads, head_dim), math.nan, dtype=torch.float64)
            lse = torch.full((1, heads, tokens), math.nan, dtype=torch.float64)
            merge(parts, out, lse, ctx)
            full = torch.ones(tokens, total, dtype=torch.bool)
            if causal:
                full = torch.arange(total)[None, :] <= pos[:, None]
            s = torch.einsum("bihd,bjhd->bhij", q[:, pos], k) * scale
            s = s.masked_fill(~full[None, None], -math.inf)
            want_lse = torch.logsumexp(s, -1)
            want = torch.einsum("bhij,bjhd->bihd", torch.exp(s - want_lse[..., None]), v)
            ulp = 256 * torch.finfo(torch.float64).eps * max(1.0, float(want_lse.abs().max()))
            assert float((lse - want_lse).abs().max()) <= ulp, (pieces, ctx.rank)
            assert float((out - want).abs().max()) <= ulp * max(1.0, float(v.abs().max())), (pieces, ctx.rank)


# ----------------------------------------------------------------------------------------------------------------
# One-rank gloo group with the exact fake steps


def _one_rank(group, layout: str, **kwargs: Any):
    knobs = {"allow_cpu": True, "attn_backward": fake.fake_attn_backward}
    return api.cake_fmha_det_train_kcp_build_context(
        group, 0, "cpu", tokens_per_rank=256, heads=2, head_dim=64, layout=layout, _kcp_test_knobs=knobs, **kwargs
    )


# (split, kv_backward) of the one-rank cases: the head split's default resolves to "keep"
ONE_RANK_OPTIONS = [("keys", "regather"), ("keys", "keep"), ("heads", None)]


@pytest.mark.parametrize(("split", "kv_backward"), ONE_RANK_OPTIONS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_one_rank_equals_the_unpartitioned_fake_call(world_one, layout: str, split: str, kv_backward) -> None:
    ctx = _one_rank(world_one, layout, split=split, kv_backward=kv_backward)
    assert ctx.kv_backward == (kv_backward or "keep")
    inputs = fake.draw_inputs(1, 256, 2, 64, seed=3)
    pos = api.cake_fmha_det_train_kcp_local_positions(ctx)
    loc = {n: x[:, pos].contiguous() for n, x in inputs.items()}
    q, k, v = (loc[n].clone().requires_grad_(True) for n in "qkv")
    handle = api.cake_fmha_det_train_kcp_start(k, v, ctx)
    out, lse = api.cake_fmha_det_kcp(q, handle, attn_forward=fake.fake_attn_forward, return_lse=True)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), loc["dout"])
    ref = fake.reference(inputs, causal=True, softmax_scale=64**-0.5)
    for name, value in (("out", out), ("dq", dq), ("dk", dk), ("dv", dv)):
        assert fake.same_bits(value.detach(), ref[name][:, pos].to(value.dtype)), name
    assert fake.same_bits(lse, ref["lse"][:, :, pos])


@contextlib.contextmanager
def _deterministic_algorithms():
    prior = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


def _route_warnings(caught: list) -> list[str]:
    """The recorded warnings that come from the route (its facade or package) or name the deterministic mode."""
    root = Path(importlib.import_module(PACKAGE).__file__).resolve().parent
    found = []
    for w in caught:
        path = Path(w.filename).resolve()
        if path == Path(api.__file__).resolve() or root in path.parents or "deterministic" in str(w.message):
            found.append(f"{w.category.__name__}: {w.message} ({path.name}:{w.lineno})")
    return found


@pytest.mark.parametrize(("split", "kv_backward"), ONE_RANK_OPTIONS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_deterministic_algorithms_mode_raises_and_warns_nothing(
    world_one, layout: str, split: str, kv_backward
) -> None:
    """``torch.use_deterministic_algorithms(True)`` (no ``warn_only``): the autograd step and the explicit step run
    without an error and without a warning from the route or about the mode, and both still equal the unpartitioned
    fake call bit for bit (the explicit ``dk`` / ``dv`` in FP32), so every buffer the mode fills with NaN
    is overwritten before it is read."""
    ctx = _one_rank(world_one, layout, split=split, kv_backward=kv_backward)
    inputs = fake.draw_inputs(1, 256, 2, 64, seed=6)
    pos = api.cake_fmha_det_train_kcp_local_positions(ctx)
    loc = {n: x[:, pos].contiguous() for n, x in inputs.items()}
    ref = fake.reference(inputs, causal=True, softmax_scale=64**-0.5)
    with warnings.catch_warnings(record=True) as caught, _deterministic_algorithms():
        warnings.simplefilter("always")
        q, k, v = (loc[n].clone().requires_grad_(True) for n in "qkv")
        handle = api.cake_fmha_det_train_kcp_start(k, v, ctx)
        out, lse = api.cake_fmha_det_kcp(q, handle, attn_forward=fake.fake_attn_forward, return_lse=True)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), loc["dout"])
        explicit = api.cake_fmha_det_train_kcp_gather_start(loc["k"], loc["v"], ctx)
        e_out, e_lse, saved = api.cake_fmha_det_train_kcp_forward(
            loc["q"], explicit, attn_forward=fake.fake_attn_forward
        )
        e_dq, pending = api.cake_fmha_det_train_kcp_backward_start(loc["dout"], saved)
        e_dk, e_dv = api.cake_fmha_det_train_kcp_backward_finish(pending)
    assert _route_warnings(caught) == []
    found = {"out": out.detach(), "dq": dq, "dk": dk, "dv": dv, "lse": lse}
    found.update(explicit_out=e_out, explicit_dq=e_dq, explicit_lse=e_lse, explicit_dk=e_dk, explicit_dv=e_dv)
    for name, value in found.items():
        want = ref[name.removeprefix("explicit_")]
        want = want[:, :, pos] if name.endswith("lse") else want[:, pos]
        assert fake.same_bits(value, want.to(value.dtype)), name


@pytest.mark.parametrize("split", SPLITS)
def test_each_handle_saved_set_and_pending_is_used_once(world_one, split: str) -> None:
    ctx = _one_rank(world_one, "contiguous", split=split, kv_backward="keep")
    inputs = fake.draw_inputs(1, 256, 2, 64, seed=4)
    q, k, v, dout = (inputs[n] for n in ("q", "k", "v", "dout"))
    attend = api.cake_fmha_det_kcp
    handle = api.cake_fmha_det_train_kcp_start(k, v, ctx)
    assert not handle.consumed and handle.token.numel() == 0
    attend(q, handle, attn_forward=fake.fake_attn_forward)
    assert handle.consumed
    with pytest.raises(RuntimeError, match="already consumed"):
        attend(q, handle, attn_forward=fake.fake_attn_forward)
    explicit = api.cake_fmha_det_train_kcp_gather_start(k, v, ctx)
    assert explicit.token is None
    with pytest.raises(ValueError, match="takes a handle of cake_fmha_det_train_kcp_start"):
        attend(q, explicit, attn_forward=fake.fake_attn_forward)
    autograd = api.cake_fmha_det_train_kcp_start(k, v, ctx)
    with pytest.raises(ValueError, match="takes a handle of cake_fmha_det_train_kcp_gather_start"):
        api.cake_fmha_det_train_kcp_forward(q, autograd, attn_forward=fake.fake_attn_forward)
    attend(q, autograd, attn_forward=fake.fake_attn_forward)
    _, _, saved = api.cake_fmha_det_train_kcp_forward(q, explicit, attn_forward=fake.fake_attn_forward)
    with pytest.raises(RuntimeError, match="already consumed"):
        api.cake_fmha_det_train_kcp_forward(q, explicit, attn_forward=fake.fake_attn_forward)
    _, pending = api.cake_fmha_det_train_kcp_backward_start(dout, saved)
    with pytest.raises(RuntimeError, match="already consumed"):
        api.cake_fmha_det_train_kcp_backward_start(dout, saved)
    dk, dv = api.cake_fmha_det_train_kcp_backward_finish(pending)
    assert dk.dtype == dv.dtype == torch.float32
    with pytest.raises(RuntimeError, match="already finished"):
        api.cake_fmha_det_train_kcp_backward_finish(pending)


@pytest.mark.parametrize("split", SPLITS)
def test_a_backward_that_skips_the_start_node_issues_no_reduction(world_one, split: str) -> None:
    """``torch.autograd.grad(out, q)`` with ``k`` / ``v`` requiring gradients: the start node does not run, so the
    attention backward issues no ``dK`` / ``dV`` reduction or all-to-all (none would be waited); ``dq`` is still
    exact."""
    ctx = _one_rank(world_one, "zigzag", split=split)
    inputs = fake.draw_inputs(1, 256, 2, 64, seed=7)
    pos = api.cake_fmha_det_train_kcp_local_positions(ctx)
    loc = {n: x[:, pos].contiguous() for n, x in inputs.items()}
    q, k, v = (loc[n].clone().requires_grad_(True) for n in "qkv")
    handle = api.cake_fmha_det_train_kcp_start(k, v, ctx)
    out = api.cake_fmha_det_kcp(q, handle, attn_forward=fake.fake_attn_forward)
    pending = handle.token.grad_fn.pending
    (dq,) = torch.autograd.grad(out, (q,), loc["dout"])
    assert not pending.issued and pending.own is None and not pending.entries
    ref = fake.reference(inputs, causal=True, softmax_scale=64**-0.5)
    assert fake.same_bits(dq, ref["dq"][:, pos].to(dq.dtype))


class _LocalWork:
    def wait(self, timeout: Any = None) -> bool:
        return True


class _OneRankDist:
    """``torch.distributed`` for the engine on one rank: each collective copies its input into its output and returns
    a completed Work that holds no tensor, so only the engine's own references keep a buffer alive."""

    def __init__(self, real: Any) -> None:
        self._real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def all_gather_into_tensor(self, out: torch.Tensor, src: torch.Tensor, **kwargs: Any) -> _LocalWork:
        out.copy_(src)
        return _LocalWork()

    def all_to_all_single(self, out: torch.Tensor, src: torch.Tensor, *args: Any, **kwargs: Any) -> _LocalWork:
        out.copy_(src)  # one rank: the only split is its own
        return _LocalWork()


class _RecordingDist(_OneRankDist):
    """:class:`_OneRankDist` that keeps a weak reference to both buffers of every all-to-all, under the phase the
    test sets: the tensor that owns the memory (``_base`` of a view; the engine passes flat views of its buffers, which
    die when the call returns)."""

    def __init__(self, real: Any) -> None:
        super().__init__(real)
        self.phase = "start"
        self.buffers: dict[str, list[weakref.ref]] = {}

    def all_to_all_single(self, out: torch.Tensor, src: torch.Tensor, *args: Any, **kwargs: Any) -> _LocalWork:
        owners = (t if t._base is None else t._base for t in (out, src))
        self.buffers.setdefault(self.phase, []).extend(weakref.ref(t) for t in owners)
        return super().all_to_all_single(out, src, *args, **kwargs)

    def calls(self, phase: str) -> int:
        return len(self.buffers.get(phase, ())) // 2

    def alive(self, phase: str) -> int:
        return sum(ref() is not None for ref in self.buffers.get(phase, ()))


def test_regather_frees_each_gathered_piece_after_its_calls(world_one, monkeypatch) -> None:
    """``kv_backward="regather"``, ``regather_depth=2``, 4 pieces: the forward's gathered pieces are freed before the
    merge, and when the backward issues a re-gather it holds at most ``regather_depth - 1`` earlier re-gathered pieces
    (the byte query's ``gathered_backward``: ``regather_depth`` pieces with the new one).  Every buffer is freed after
    the backward."""
    kcp = _mod("cake_kcp")
    pieces, depth = 4, 2
    knobs = {"allow_cpu": True, "attn_backward": fake.fake_attn_backward}
    ctx = api.cake_fmha_det_train_kcp_build_context(
        world_one,
        0,
        "cpu",
        tokens_per_rank=512,
        heads=2,
        head_dim=64,
        layout="contiguous",
        causal=False,  # one rank: a causal context has no call that reads the gathered keys
        pieces=pieces,
        regather_depth=depth,
        _kcp_test_knobs=knobs,
    )
    issued: list[list[weakref.ref]] = []

    def alive() -> int:
        return sum(any(ref() is not None for ref in refs) for refs in issued)

    alive_at_issue: list[int] = []
    alive_at_merge: list[int] = []
    issue, merge = kcp._issue_gather, kcp._merge

    def tracked_issue(*args: Any) -> Any:
        alive_at_issue.append(alive())
        bufs, works = issue(*args)
        issued.append([weakref.ref(t) for element in bufs for pair in element for t in pair])
        return bufs, works

    def tracked_merge(*args: Any) -> Any:
        alive_at_merge.append(alive())
        return merge(*args)

    monkeypatch.setattr(kcp, "_issue_gather", tracked_issue)
    monkeypatch.setattr(kcp, "_merge", tracked_merge)
    monkeypatch.setattr(kcp, "dist", _OneRankDist(kcp.dist))
    inputs = fake.draw_inputs(1, 512, 2, 64, seed=8)
    q, k, v = (inputs[n].clone().requires_grad_(True) for n in "qkv")
    handle = api.cake_fmha_det_train_kcp_start(k, v, ctx)
    out = api.cake_fmha_det_kcp(q, handle, attn_forward=fake.fake_attn_forward)
    assert alive_at_merge == [0]
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), inputs["dout"])
    assert alive_at_issue == [0, 1, 2, 3] + [0, 1] + [depth - 1] * (pieces - depth)
    del handle, out
    assert alive() == 0
    ref = fake.reference(inputs, causal=False, softmax_scale=64**-0.5)
    for name, value in (("dq", dq), ("dk", dk), ("dv", dv)):
        assert fake.same_bits(value, ref[name].to(value.dtype)), name


def test_the_head_split_frees_every_exchange_buffer(world_one, monkeypatch) -> None:
    """``split="heads"``, zigzag with the mask (every exchanged tensor is copied into call order or back, so no
    all-to-all buffer is a saved or returned tensor): the start issues the ``K`` / ``V`` all-to-alls, the forward the
    ``q`` and the ``lse`` / ``out`` ones, the backward the ``dout``, ``dq`` and ``dK`` / ``dV`` ones (the byte
    query's counts); the start's buffers are alive until the forward (a host group waits at the consumer), no buffer
    of the start's or the forward's all-to-alls is alive after the forward, none of the backward's after the
    backward, and none once the handle and ``out`` are dropped (weak references to the buffers, the collectives
    replaced by copies that keep no reference).  The gradients equal the fake call."""
    kcp = _mod("cake_kcp")
    recording = _RecordingDist(kcp.dist)
    monkeypatch.setattr(kcp, "dist", recording)
    ctx = _one_rank(world_one, "zigzag", split="heads")
    comm = api.cake_fmha_det_train_kcp_comm_bytes(ctx)
    inputs = fake.draw_inputs(1, 256, 2, 64, seed=9)
    pos = api.cake_fmha_det_train_kcp_local_positions(ctx)
    loc = {n: x[:, pos].contiguous() for n, x in inputs.items()}
    q, k, v = (loc[n].clone().requires_grad_(True) for n in "qkv")
    handle = api.cake_fmha_det_train_kcp_start(k, v, ctx)
    assert recording.alive("start") > 0  # a host group waits the K / V all-to-alls at the forward
    recording.phase = "forward"
    out = api.cake_fmha_det_kcp(q, handle, attn_forward=fake.fake_attn_forward)
    recording.phase = "backward"
    assert recording.calls("start") == comm["kv"]["count"] > 0
    assert recording.calls("forward") == comm["query"]["count"] + comm["output"]["count"]
    assert (recording.alive("start"), recording.alive("forward")) == (0, 0)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), loc["dout"])
    assert recording.calls("backward") == sum(comm[n]["count"] for n in ("grad_out", "dq", "dkv"))
    assert recording.alive("backward") == 0
    del handle, out
    assert sum(recording.alive(phase) for phase in recording.buffers) == 0
    ref = fake.reference(inputs, causal=True, softmax_scale=64**-0.5)
    for name, value in (("dq", dq), ("dk", dk), ("dv", dv)):
        assert fake.same_bits(value, ref[name][:, pos].to(value.dtype)), name


def _bad_forward_results() -> list:
    def returns(value):
        return lambda q, k, v, *, causal, softmax_scale: value

    def shaped(edit):
        def forward(q, k, v, *, causal, softmax_scale):
            out, lse = fake.fake_attn_forward(q, k, v, causal=causal, softmax_scale=softmax_scale)
            return edit(out, lse)

        return forward

    return [
        returns(None),
        returns((1, 2, 3)),
        shaped(lambda out, lse: (out.float(), lse)),
        shaped(lambda out, lse: (out, lse.double())),
        shaped(lambda out, lse: (out[:, :, :1], lse)),
        shaped(lambda out, lse: (out, lse.transpose(1, 2))),
    ]


@pytest.mark.parametrize("split", SPLITS)
def test_malformed_arguments_raise_value_error(world_one, split: str) -> None:
    ctx = _one_rank(world_one, "zigzag", split=split)
    inputs = fake.draw_inputs(1, 256, 2, 64, seed=5)
    q, k, v, dout = (inputs[n] for n in ("q", "k", "v", "dout"))
    start, attend, forward = (
        api.cake_fmha_det_train_kcp_start,
        api.cake_fmha_det_kcp,
        fake.fake_attn_forward,
    )
    for bad_k, match in (
        (k.int(), "k must be one of"),
        (k[:, :128], r"k must be \[B, T, H, D\]"),
        (k.half(), "k must be one of"),
        ("k", "k must be a torch.Tensor"),
    ):
        with pytest.raises(ValueError, match=match):
            start(bad_k, v, ctx)
    with pytest.raises(ValueError, match="ctx must be a CakeFMHADetKcpContext"):
        start(k, v, object())
    with pytest.raises(ValueError, match="kv must be a CakeFMHADetKcpHandle"):
        attend(q, object(), attn_forward=forward)
    handle = start(k, v, ctx)
    for kwargs, match in (
        (dict(attn_forward=3), "attn_forward must be a callable"),
        (dict(attn_forward=forward, softmax_scale=math.nan), "softmax_scale must be finite"),
        (dict(attn_forward=forward, overlap_with=q), "overlap_with must be a tuple"),
    ):
        with pytest.raises(ValueError, match=match):
            attend(q, handle, **kwargs)
    for bad_q, match in ((q.float(), "q must be one of"), (q[:, :, :1], r"q must be \[B, T, H, D\]")):
        with pytest.raises(ValueError, match=match):
            attend(bad_q, handle, attn_forward=forward)
    assert not handle.consumed  # every refusal above came before the handle was taken
    attend(q, handle, attn_forward=forward)
    for bad in _bad_forward_results():
        with pytest.raises(ValueError, match="attn_forward"):
            attend(q, start(k, v, ctx), attn_forward=bad)
    with pytest.raises(ValueError, match="saved must be a CakeFMHADetKcpSaved"):
        api.cake_fmha_det_train_kcp_backward_start(dout, object())
    with pytest.raises(ValueError, match="pending must be a CakeFMHADetKcpPending"):
        api.cake_fmha_det_train_kcp_backward_finish(object())
    _, _, saved = api.cake_fmha_det_train_kcp_forward(
        q, api.cake_fmha_det_train_kcp_gather_start(k, v, ctx), attn_forward=forward
    )
    with pytest.raises(ValueError, match="dout must be one of"):
        api.cake_fmha_det_train_kcp_backward_start(dout.float(), saved)
    assert not saved.consumed
    _, pending = api.cake_fmha_det_train_kcp_backward_start(dout, saved)
    api.cake_fmha_det_train_kcp_backward_finish(pending)


def test_the_cudnn_helper_refuses_a_causal_call_that_is_not_a_square() -> None:
    q = torch.zeros(1, 256, 2, 64, dtype=torch.bfloat16)
    k = torch.zeros(1, 128, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="top-left: it needs Sq == Skv"):
        api.cake_fmha_det_train_kcp_torch_cudnn_forward(q, k, k, causal=True, softmax_scale=None)


# ----------------------------------------------------------------------------------------------------------------
# Package hygiene


def _package_sources() -> list[Path]:
    root = Path(importlib.import_module(PACKAGE).__file__).resolve().parent
    return [Path(api.__file__).resolve(), *sorted(root.glob("*.py"))]


def test_the_route_reads_no_environment_variable() -> None:
    for path in _package_sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("environ", "getenv", "environb"), f"{path.name}:{node.lineno}"
            if isinstance(node, ast.Name):
                assert node.id not in ("environ", "getenv"), f"{path.name}:{node.lineno}"


def test_the_package_reaches_the_single_rank_backward_by_name() -> None:
    """``_single_rank`` names the sibling package of the same parent; its backward is that package's entry; no module
    of the route imports a facade (``cake_pplx.cake_fmha_*``)."""
    single = _mod("_single_rank")
    assert single.NAME == SINGLE_RANK
    sibling = importlib.import_module(f"{SINGLE_RANK}.cake_backend")
    assert single.backward() is sibling.cake_fmha_det_train_backward
    root = Path(importlib.import_module(PACKAGE).__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                assert not name.startswith("cake_pplx.cake_fmha"), f"{path.name}:{node.lineno} imports {name}"


def test_a_single_rank_backward_without_dkv_fp32_is_refused() -> None:
    """``check_dkv_fp32`` (the start of a causal context on CUDA) passes for the sibling's backward, whose
    ``dkv_fp32`` keyword gives the diagonals' FP32 ``dk`` / ``dv``, and raises ``RuntimeError`` naming the sibling for
    a backward without the keyword (fmha before 0.2.3)."""
    single = _mod("_single_rank")
    assert "dkv_fp32" in inspect.signature(single.backward()).parameters
    single.check_dkv_fp32()

    def old_backward(q, k, v, out, lse, dout, *, softmax_scale, causal):
        raise AssertionError("the check never calls the backward")

    with mock.patch.object(single, "backward", lambda: old_backward):
        with pytest.raises(RuntimeError, match=rf"^{SINGLE_RANK}: its backward has no dkv_fp32 keyword"):
            single.check_dkv_fp32()
