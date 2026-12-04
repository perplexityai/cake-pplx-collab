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

The public surface of the non-deterministic context-parallel (KCP) DSA sparse-attention training package
(``cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp``), CPU only.  The tests that call the engine share one
``gloo`` process group of one rank in this process (the module fixture ``group``) and run the exact stand-ins of
``test_helpers/cake_dsa_sparse_attention_kcp_fake.py`` in place of the kernels (``_kcp_test_ops``).

* Every facade entry has its documented signature (names, kinds, defaults), the backend function of the same name
  has the same one, and the facade forwards every argument to it unchanged.  The entries that issue or wait
  collectives are wrapped by ``torch.compiler.disable``.  The engine reads no environment variable and runs only its
  own mode's single-rank package.
* ``build_context``: its defaults and attributes, and every validation error (an uninitialized group, a rank that is
  not the process's rank, the integer, choice and flag arguments, a CPU device without test operations, an odd
  ``tokens_per_rank`` with ``"zigzag"``, more than ``MAX_ROWS`` rows).
* The local positions and the zigzag row table, exact integers, for ``W`` from 1 to 8 (contexts built directly with
  the context type, one per rank), and the mapping of global positions (valid, ``-1``, negative, ``>= S``) to
  gathered rows.
* ``..._workspace_bytes`` and ``..._comm_bytes`` against their formulas over every layout, rank and option.
* Errors before any collective: a handle is consumed once (autograd and explicit), the forms do not mix, a saved set
  and a pending reduction are used once, the key-row / indexer-key / query / option checks, the explicit
  backward's ``dout`` (before the re-gather); an activation-checkpoint region that holds the attention but not
  its start raises at the recompute.
* One rank, both layouts, both forms: every output bitwise the unpartitioned stand-ins.
"""

from __future__ import annotations

import ast
import inspect
import itertools

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_engine_cases import (
    HEADS,
    LAYOUTS,
    TOPK,
    Collectives,
    attention_step,
    compare,
    expected_step,
)
from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_fake import (
    BF16,
    FP32,
    FakeOps,
    draw_attention_problem,
    reference_indices,
    reference_step,
)
from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import kcp_api

pytestmark = pytest.mark.cpu_only

MODE = "nondet"
OTHER = "det" if MODE == "nondet" else "nondet"
a = kcp_api(MODE)
T = 8
INDEX_DIM = 8
SEED = 20261206
ROW_BF16, ROW_FP32 = 576 * 2, 576 * 4
P = inspect.Parameter
POS, KW, EMPTY = P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY, P.empty
NONDET = MODE == "nondet"
#: The documented signatures: (name, kind, default) per parameter.
SIGNATURES = {
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_build_context": [
        ("group", POS, EMPTY),
        ("rank", POS, EMPTY),
        ("device", POS, EMPTY),
        ("tokens_per_rank", KW, EMPTY),
        ("layout", KW, EMPTY),
        ("index_key_dim", KW, 0),
        ("kv_backward", KW, "keep"),
        ("dkv_reduce", KW, "reduce_scatter" if NONDET else "all_to_all"),
        ("overlap", KW, True),
        ("debug_sequence", KW, False),
        ("debug_order", KW, False),
        ("_kcp_test_ops", KW, None),
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_local_positions": [
        ("ctx", POS, EMPTY)
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_start": [
        ("kv_rows", POS, EMPTY),
        ("ctx", POS, EMPTY),
        ("index_k", KW, None),
    ],
    f"cake_dsa_sparse_attention_{MODE}_kcp": [
        ("q_latent", POS, EMPTY),
        ("q_rope", POS, EMPTY),
        ("kv", POS, EMPTY),
        ("indices", POS, EMPTY),
        ("topk_length", KW, None),
        ("softmax_scale", KW, None),
        ("return_lse", KW, False),
        *([("with_o_lo", KW, True)] if NONDET else []),
        ("key_passes", KW, None),
        ("dkv_direct", KW, None),
        ("overlap_with", KW, ()),
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_gather_start": [
        ("kv_rows", POS, EMPTY),
        ("ctx", POS, EMPTY),
        ("index_k", KW, None),
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_forward": [
        ("q_latent", POS, EMPTY),
        ("q_rope", POS, EMPTY),
        ("handle", POS, EMPTY),
        ("indices", POS, EMPTY),
        ("topk_length", KW, None),
        ("softmax_scale", KW, None),
        *([("with_o_lo", KW, True)] if NONDET else []),
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_backward_start": [
        ("dout", POS, EMPTY),
        ("saved", POS, EMPTY),
        ("key_passes", KW, None),
        ("dkv_direct", KW, None),
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_backward_finish": [
        ("pending", POS, EMPTY)
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_workspace_bytes": [
        ("ctx", POS, EMPTY),
        ("topk", KW, 0),
        ("kv_dtype", KW, None),
    ],
    f"cake_dsa_sparse_attention_{MODE}_train_kcp_comm_bytes": [("ctx", POS, EMPTY)],
}
#: The entries that issue or wait collectives (wrapped by ``torch.compiler.disable`` in the backend).
COLLECTIVE_ENTRIES = tuple(
    name
    for name in SIGNATURES
    if not name.endswith(("build_context", "local_positions", "_bytes"))
)


@pytest.fixture(scope="module")
def group():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo not available")
    if dist.is_initialized():
        pytest.skip("a default process group is already initialized")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


@pytest.fixture
def ops() -> FakeOps:
    return FakeOps(MODE, a.single_rank)


def _ctx(ops: FakeOps, **options):
    options.setdefault("tokens_per_rank", T)
    options.setdefault("layout", "contiguous")
    return a.build_context(None, 0, "cpu", _kcp_test_ops=ops, **options)


def _context(W: int, rank: int, layout: str, **options):
    """A context of rank ``rank`` of ``W`` built directly with the context type (no process group)."""
    fields = dict(
        group=None,
        rank=rank,
        world_size=W,
        device=torch.device("cpu"),
        tokens_per_rank=options.pop("tokens_per_rank", T),
        layout=layout,
        index_key_dim=options.pop("index_key_dim", 0),
        kv_backward=options.pop("kv_backward", "keep"),
        dkv_reduce=options.pop("dkv_reduce", a.reduces[0]),
        overlap=True,
        debug_sequence=False,
        debug_order=False,
    )
    assert not options, options
    return a.type("Context")(**fields)


def _problem(seed: int = SEED):
    return draw_attention_problem(T, HEADS, TOPK, seed, INDEX_DIM)


# ---------------------------------------------------------------------------------------------------------------------
# Signatures and forwarding
# ---------------------------------------------------------------------------------------------------------------------


def _parameters(fn) -> list[tuple]:
    return [
        (p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()
    ]


@pytest.mark.parametrize("name", list(SIGNATURES))
def test_facade_and_backend_signatures(name: str) -> None:
    assert _parameters(getattr(a.facade, name)) == SIGNATURES[name]
    assert _parameters(getattr(a.backend, name)) == SIGNATURES[name]


def test_facade_forwards_every_argument(monkeypatch) -> None:
    seen: list[tuple] = []

    def recorder(name):
        def fn(*args, **kwargs):
            seen.append((name, args, kwargs))
            return f"backend:{name}"

        return fn

    originals = {name: getattr(a.backend, name) for name in SIGNATURES}
    for name in SIGNATURES:
        monkeypatch.setattr(a.backend, name, recorder(name))
    for name, params in SIGNATURES.items():
        sentinels = {param: object() for param, _, _ in params}
        args = [sentinels[p] for p, kind, _ in params if kind is POS]
        kwargs = {p: sentinels[p] for p, kind, _ in params if kind is KW}
        assert getattr(a.facade, name)(*args, **kwargs) == f"backend:{name}"
        called, got_args, got_kwargs = seen[-1]
        assert called == name
        bound = inspect.signature(originals[name]).bind(*got_args, **got_kwargs)
        for param in sentinels:
            assert bound.arguments[param] is sentinels[param], (name, param)


@pytest.mark.parametrize("name", COLLECTIVE_ENTRIES)
def test_collective_entries_are_compiler_disabled(name: str) -> None:
    assert inspect.unwrap(getattr(a.backend, name)) is not getattr(a.backend, name), (
        name
    )


def test_engine_reads_no_environment_and_runs_its_own_mode() -> None:
    source = inspect.getsource(a.backend)
    assert "environ" not in source and "getenv" not in source
    assert a.backend._single_rank.NAME.endswith(
        f".cake_dsa_sparse_attention_{MODE}_train"
    )
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] + [
                getattr(node, "module", None) or ""
            ]
            assert not any(f"_{OTHER}_train" in n for n in names), ast.dump(node)


def test_type_names_and_constants() -> None:
    assert a.backend.MAX_ROWS == (2**31 - 2 if NONDET else (2**31 - 1) // 576)
    assert a.backend.DKV_REDUCE_MODES == (
        ("reduce_scatter", "all_to_all") if NONDET else ("all_to_all",)
    )
    assert a.backend.LAYOUTS == ("contiguous", "zigzag")
    assert a.backend.KV_BACKWARD_MODES == ("keep", "regather")
    assert (a.backend.D_LATENT, a.backend.D_ROPE, a.backend.KV_COLS) == (512, 64, 576)


# ---------------------------------------------------------------------------------------------------------------------
# build_context
# ---------------------------------------------------------------------------------------------------------------------


def test_build_context_defaults(group, ops) -> None:
    ctx = a.build_context(
        None, 0, "cpu", tokens_per_rank=T, layout="zigzag", _kcp_test_ops=ops
    )
    assert isinstance(ctx, a.type("Context"))
    assert (ctx.rank, ctx.world_size, ctx.device, ctx.tokens_per_rank, ctx.layout) == (
        0,
        1,
        torch.device("cpu"),
        T,
        "zigzag",
    )
    assert (ctx.index_key_dim, ctx.kv_backward, ctx.dkv_reduce, ctx.overlap) == (
        0,
        "keep",
        a.reduces[0],
        True,
    )
    assert (ctx.debug_sequence, ctx.debug_order, ctx.num_rows, ctx.visible_rows) == (
        False,
        False,
        T,
        T,
    )
    assert ctx.order_records() == []
    assert "tokens_per_rank=8" in repr(ctx) and "layout='zigzag'" in repr(ctx)
    with pytest.raises(TypeError):
        a.build_context(None, 0, "cpu", tokens_per_rank=T, _kcp_test_ops=ops)


BAD_OPTIONS = [
    ("rank", dict(rank=1), "does not match"),
    ("rank", dict(rank=-1), "rank"),
    ("rank", dict(rank=True), "rank"),
    ("tokens_per_rank", dict(tokens_per_rank=0), "tokens_per_rank"),
    ("tokens_per_rank", dict(tokens_per_rank=2.0), "tokens_per_rank"),
    ("tokens_per_rank", dict(tokens_per_rank=True), "tokens_per_rank"),
    ("layout", dict(layout="ring"), "layout"),
    ("layout", dict(layout=None), "layout"),
    ("zigzag", dict(layout="zigzag", tokens_per_rank=7), "even"),
    ("index_key_dim", dict(index_key_dim=-1), "index_key_dim"),
    ("kv_backward", dict(kv_backward="drop"), "kv_backward"),
    ("dkv_reduce", dict(dkv_reduce="sum"), "dkv_reduce"),
    ("overlap", dict(overlap=1), "overlap"),
    ("debug_sequence", dict(debug_sequence="yes"), "debug_sequence"),
    ("debug_order", dict(debug_order=None), "debug_order"),
    (
        "rows",
        dict(tokens_per_rank=(2**31 - 2 if NONDET else (2**31 - 1) // 576) + 1),
        "exceed",
    ),
]
if not NONDET:
    BAD_OPTIONS.append(
        ("reduce_scatter", dict(dkv_reduce="reduce_scatter"), "not deterministic")
    )


@pytest.mark.parametrize(
    "what, options, match",
    BAD_OPTIONS,
    ids=[f"{w}-{i}" for i, (w, _, _) in enumerate(BAD_OPTIONS)],
)
def test_build_context_validates(group, ops, what, options, match) -> None:
    options = dict(options)
    rank = options.pop("rank", 0)
    options.setdefault("tokens_per_rank", T)
    options.setdefault("layout", "contiguous")
    with pytest.raises(ValueError, match=match):
        a.build_context(None, rank, "cpu", _kcp_test_ops=ops, **options)


def test_build_context_takes_the_largest_row_count(group, ops) -> None:
    ctx = _ctx(ops, tokens_per_rank=a.backend.MAX_ROWS)
    assert ctx.num_rows == a.backend.MAX_ROWS


def test_build_context_takes_both_reductions_of_the_mode(group, ops) -> None:
    for reduce in a.reduces:
        assert _ctx(ops, dkv_reduce=reduce).dkv_reduce == reduce


def test_build_context_needs_a_cuda_device_without_test_operations(group) -> None:
    with pytest.raises(ValueError, match="CUDA"):
        a.build_context(None, 0, "cpu", tokens_per_rank=T, layout="contiguous")


def test_build_context_needs_an_initialized_group(monkeypatch, ops) -> None:
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="initialized"):
        a.build_context(
            None, 0, "cpu", tokens_per_rank=T, layout="contiguous", _kcp_test_ops=ops
        )


# ---------------------------------------------------------------------------------------------------------------------
# Positions and rows (exact integers)
# ---------------------------------------------------------------------------------------------------------------------


def _positions(W: int, rank: int, T: int, layout: str) -> list[int]:
    if layout == "contiguous":
        return list(range(rank * T, (rank + 1) * T))
    c = T // 2
    return list(range(rank * c, (rank + 1) * c)) + list(
        range((2 * W - 1 - rank) * c, (2 * W - rank) * c)
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("W", (1, 2, 3, 4, 8))
@pytest.mark.parametrize("tokens", (2, 6, 8))
def test_local_positions_and_row_table(layout: str, W: int, tokens: int) -> None:
    S = W * tokens
    gathered: list[int] = []
    for rank in range(W):
        ctx = _context(W, rank, layout, tokens_per_rank=tokens)
        pos = a.local_positions(ctx)
        assert pos.dtype == torch.int64 and pos.device == torch.device("cpu")
        assert pos.tolist() == _positions(W, rank, tokens, layout)
        assert ctx.num_rows == S
        assert ctx.visible_rows == (
            (rank + 1) * tokens if layout == "contiguous" else S
        )
        gathered += pos.tolist()
    assert sorted(gathered) == list(range(S))
    table = ctx._row_of_position
    if layout == "contiguous":
        assert table is None
        return
    assert table.dtype == torch.int32 and table.shape == (S + 2,)
    assert table[0].item() == -1 and table[S + 1].item() == -1
    assert table[1 : S + 1].tolist() == [gathered.index(p) for p in range(S)]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_positions_map_to_gathered_rows(layout: str) -> None:
    W = 4
    S = W * T
    ctx = _context(W, 2, layout)
    gathered = [p for rank in range(W) for p in _positions(W, rank, T, layout)]
    values = [-7, -1, 0, 1, T - 1, T, S - 1, S, S + 3, 2**31 - 1] + list(range(S))
    indices = torch.tensor(values, dtype=torch.int32).view(-1, 2)
    rows = a.backend._rows_of(ctx, indices)
    if layout == "contiguous":
        assert rows is indices
        return
    assert rows.dtype == torch.int32 and rows.shape == indices.shape
    want = [gathered.index(v) if 0 <= v < S else -1 for v in values]
    assert rows.view(-1).tolist() == want


# ---------------------------------------------------------------------------------------------------------------------
# Byte queries
# ---------------------------------------------------------------------------------------------------------------------


def _workspace(
    W, rank, layout, D, kv_backward, reduce, topk, kv_dtype
) -> dict[str, int]:
    S, zigzag = W * T, layout == "zigzag"
    visible = S if zigzag else (rank + 1) * T
    sources = 0 if reduce == "reduce_scatter" else (W if zigzag else W - rank)
    sizes = {
        "send_rows": T * ROW_BF16 if kv_dtype == FP32 else 0,
        "gathered_kv": S * ROW_BF16,
        "gathered_index_keys": S * D * 2,
        "index_keys_position_order": S * D * 2 if zigzag else 0,
        "mapped_indices": 4 * T * topk if zigzag else 0,
        "regathered_kv": S * ROW_BF16 if kv_backward == "regather" else 0,
        "dkv_accumulator": (S if reduce == "reduce_scatter" else visible) * ROW_FP32,
        "reduction_receive": max(sources, 1) * T * ROW_FP32,
        "reduced_rows": T * ROW_FP32 if sources > 1 else 0,
    }
    sizes["forward_peak"] = sum(
        sizes[k]
        for k in (
            "send_rows",
            "gathered_kv",
            "gathered_index_keys",
            "index_keys_position_order",
            "mapped_indices",
        )
    )
    sizes["backward_peak"] = (
        (sizes["regathered_kv"] or sizes["gathered_kv"])
        + sizes["dkv_accumulator"]
        + sizes["reduction_receive"]
        + sizes["mapped_indices"]
        # "regather": the saved BF16 send copy of FP32 rows is the re-gather input, alive through the backward
        + (sizes["send_rows"] if kv_backward == "regather" else 0)
    )
    return sizes


def _comm(W, rank, layout, D, kv_backward, reduce) -> dict[str, dict[str, int]]:
    table = {}
    if D:
        table["all_gather_index_keys"] = {
            "send": T * D * 2,
            "receive": (W - 1) * T * D * 2,
        }
    table["all_gather_kv"] = {"send": T * ROW_BF16, "receive": (W - 1) * T * ROW_BF16}
    if kv_backward == "regather":
        table["all_gather_kv_backward"] = dict(table["all_gather_kv"])
    if reduce == "reduce_scatter":
        n = (W - 1) * T * ROW_FP32
        table["reduce_scatter_dkv"] = {"send": n, "receive": n}
    elif layout == "contiguous":
        table["all_to_all_dkv"] = {
            "send": rank * T * ROW_FP32,
            "receive": (W - 1 - rank) * T * ROW_FP32,
        }
    else:
        n = (W - 1) * T * ROW_FP32
        table["all_to_all_dkv"] = {"send": n, "receive": n}
    table["total"] = {
        key: sum(entry[key] for entry in table.values()) for key in ("send", "receive")
    }
    return table


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("W", (1, 2, 4))
def test_byte_queries(layout: str, W: int) -> None:
    for rank, D, kv_backward, reduce in itertools.product(
        range(W), (0, INDEX_DIM), ("keep", "regather"), a.reduces
    ):
        ctx = _context(
            W, rank, layout, index_key_dim=D, kv_backward=kv_backward, dkv_reduce=reduce
        )
        for topk, kv_dtype in itertools.product((0, TOPK, 2048), (None, BF16, FP32)):
            got = a.workspace_bytes(ctx, topk=topk, kv_dtype=kv_dtype)
            assert got == _workspace(
                W, rank, layout, D, kv_backward, reduce, topk, kv_dtype
            ), (
                rank,
                D,
                kv_backward,
                reduce,
                topk,
                kv_dtype,
            )
        assert a.comm_bytes(ctx) == _comm(W, rank, layout, D, kv_backward, reduce), (
            rank,
            D,
            kv_backward,
            reduce,
        )
    with pytest.raises(ValueError, match="topk"):
        a.workspace_bytes(_context(W, 0, layout), topk=-1)
    with pytest.raises(TypeError, match="ctx"):
        a.comm_bytes(object())


# ---------------------------------------------------------------------------------------------------------------------
# One-use objects and argument checks (all before any collective)
# ---------------------------------------------------------------------------------------------------------------------


def _leaves(problem, grad: bool = True):
    return (
        problem.q_latent.clone().requires_grad_(grad),
        problem.q_rope.clone().requires_grad_(grad),
        problem.kv_rows.clone().requires_grad_(grad),
    )


def test_autograd_handle_is_consumed_once(group, ops) -> None:
    problem = _problem()
    ctx = _ctx(ops)
    ql, qr, kv = _leaves(problem)
    handle = a.start(kv, ctx)
    assert (
        isinstance(handle, a.type("Handle")) and handle.autograd and not handle.consumed
    )
    token = handle.token
    assert token.numel() == 0 and token.requires_grad
    a.attention(ql, qr, handle, problem.indices)
    assert handle.consumed and handle.token is None
    with Collectives() as recorded, pytest.raises(RuntimeError, match="consumed"):
        a.attention(ql, qr, handle, problem.indices)
    assert recorded.calls == []


def test_explicit_objects_are_used_once(group, ops) -> None:
    problem = _problem()
    ctx = _ctx(ops)
    handle = a.gather_start(problem.kv_rows, ctx)
    assert not handle.autograd and handle.token is None
    out, lse, saved = a.forward(
        problem.q_latent, problem.q_rope, handle, problem.indices
    )
    assert isinstance(saved, a.type("Saved"))
    with pytest.raises(RuntimeError, match="consumed"):
        a.forward(problem.q_latent, problem.q_rope, handle, problem.indices)
    dq_latent, dq_rope, pending = a.backward_start(problem.dout, saved)
    assert isinstance(pending, a.type("Pending")) and pending.issued
    with pytest.raises(RuntimeError, match="consumed"):
        a.backward_start(problem.dout, saved)
    rows = a.backward_finish(pending)
    assert rows.dtype == FP32 and rows.shape == (T, 576) and not pending.issued
    with pytest.raises(RuntimeError, match="pending"):
        a.backward_finish(pending)
    with pytest.raises(TypeError, match="saved"):
        a.backward_start(problem.dout, object())
    with pytest.raises(TypeError, match="pending"):
        a.backward_finish(object())


def test_forms_do_not_mix(group, ops) -> None:
    problem = _problem()
    ctx = _ctx(ops)
    ql, qr, kv = _leaves(problem)
    explicit = a.gather_start(problem.kv_rows, ctx)
    with pytest.raises(ValueError, match="pair"):
        a.attention(ql, qr, explicit, problem.indices)
    autograd = a.start(kv, ctx)
    with pytest.raises(ValueError, match="pair"):
        a.forward(problem.q_latent, problem.q_rope, autograd, problem.indices)
    with pytest.raises(TypeError, match="handle"):
        a.attention(ql, qr, problem.kv_rows, problem.indices)
    # both handles are still usable with their own form
    a.attention(ql, qr, autograd, problem.indices)
    a.forward(problem.q_latent, problem.q_rope, explicit, problem.indices)


def _bad_starts(problem):
    kv = problem.kv_rows
    yield "dtype", kv.to(torch.float16), None, ValueError
    yield "shape", kv[:, :512], None, ValueError
    yield "rows", kv[: T - 1], None, ValueError
    yield "type", kv.tolist(), None, TypeError
    yield "index_k without index_key_dim", kv, problem.index_k, ValueError


@pytest.mark.parametrize("form", ("start", "gather_start"))
def test_start_validates_before_any_collective(group, ops, form) -> None:
    problem = _problem()
    start = getattr(a, form)
    for what, kv, index_k, error in _bad_starts(problem):
        with Collectives() as recorded, pytest.raises(error):
            start(kv, _ctx(ops), index_k=index_k)
        assert recorded.calls == [], what
    ctx = _ctx(ops, index_key_dim=INDEX_DIM)
    for what, index_k in (
        ("missing", None),
        ("dtype", problem.index_k.float()),
        ("width", problem.index_k[:, :4]),
    ):
        with Collectives() as recorded, pytest.raises(ValueError, match="index_k"):
            start(problem.kv_rows, ctx, index_k=index_k)
        assert recorded.calls == [], what
    with pytest.raises(TypeError, match="ctx"):
        start(problem.kv_rows, object())


def test_explicit_backward_validates_dout_before_any_collective(group, ops) -> None:
    problem = _problem()
    handle = a.gather_start(problem.kv_rows, _ctx(ops, kv_backward="regather"))
    out, lse, saved = a.forward(
        problem.q_latent, problem.q_rope, handle, problem.indices
    )
    for what, dout, error in (
        ("type", problem.dout.tolist(), TypeError),
        ("dtype", problem.dout.float(), ValueError),
        ("shape", problem.dout[:, :, :256], ValueError),
    ):
        # the re-gather is the backward's first collective: a bad dout raises before it
        with Collectives() as recorded, pytest.raises(error, match="dout"):
            a.backward_start(dout, saved)
        assert recorded.calls == [], what
    a.backward_finish(a.backward_start(problem.dout, saved)[2])


def test_index_keys_needs_index_key_dim(group, ops) -> None:
    problem = _problem()
    handle = a.gather_start(problem.kv_rows, _ctx(ops))
    with pytest.raises(ValueError, match="index_key_dim"):
        handle.index_keys()
    handle = a.gather_start(
        problem.kv_rows, _ctx(ops, index_key_dim=INDEX_DIM), index_k=problem.index_k
    )
    with pytest.raises(ValueError, match="wait_all"):
        handle.index_keys(wait_all=1)
    keys = handle.index_keys()
    assert keys.dtype == BF16 and keys.shape == (T, INDEX_DIM)


def _bad_attention_calls(problem):
    i32 = torch.int32
    yield "indices dtype", dict(indices=problem.indices.long()), ValueError
    yield "indices rows", dict(indices=problem.indices[: T - 1]), ValueError
    yield "q_latent rows", dict(q_latent=problem.q_latent[: T - 1]), ValueError
    yield "q_rope rank", dict(q_rope=problem.q_rope[:, 0]), ValueError
    yield "topk_length dtype", dict(topk_length=problem.topk_length.long()), ValueError
    yield (
        "topk_length rows",
        dict(topk_length=torch.zeros(T - 1, dtype=i32)),
        ValueError,
    )
    yield "key_passes", dict(key_passes=0), ValueError
    yield "dkv_direct", dict(dkv_direct=1), ValueError
    yield "return_lse", dict(return_lse="yes"), ValueError
    if NONDET:
        yield "with_o_lo", dict(with_o_lo=1), ValueError
    else:
        yield "with_o_lo", dict(with_o_lo=True), TypeError


def test_attention_validates_before_consuming(group, ops) -> None:
    problem = _problem()
    ctx = _ctx(ops)
    ql, qr, kv = _leaves(problem)
    handle = a.start(kv, ctx)
    for what, change, error in _bad_attention_calls(problem):
        call = dict(q_latent=ql, q_rope=qr, indices=problem.indices)
        call.update(change)
        args = [call.pop(name) for name in ("q_latent", "q_rope")]
        with pytest.raises(error):
            a.attention(*args, handle, call.pop("indices"), **call)
        assert not handle.consumed, what
    out, lse = a.attention(ql, qr, handle, problem.indices, return_lse=True)
    assert not lse.requires_grad and out.requires_grad


def test_attention_only_checkpoint_raises_at_the_recompute(group, ops) -> None:
    problem = _problem()
    ctx = _ctx(ops)
    ql, qr, kv = _leaves(problem)
    handle = a.start(kv, ctx)

    def region(q_latent, q_rope):
        return a.attention(q_latent, q_rope, handle, problem.indices)

    out = checkpoint(region, ql, qr, use_reentrant=False)
    with pytest.raises(RuntimeError, match="activation-checkpoint recompute"):
        out.backward(problem.dout)


def test_debug_order_records_nothing_when_off(group, ops) -> None:
    problem = _problem()
    ctx = _ctx(ops)
    ql, qr, kv = _leaves(problem)
    a.attention(ql, qr, a.start(kv, ctx), problem.indices).backward(problem.dout)
    assert ctx.order_records() == []


# ---------------------------------------------------------------------------------------------------------------------
# One rank against the unpartitioned stand-ins
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", ("autograd", "explicit"))
@pytest.mark.parametrize("kv_dtype", (BF16, FP32), ids=("bf16", "fp32"))
def test_one_rank_matches_the_stand_ins(group, ops, layout, form, kv_dtype) -> None:
    problem = _problem(SEED + 1)
    ref = reference_step(
        FakeOps(MODE, a.single_rank),
        problem.q_latent,
        problem.q_rope,
        problem.kv_rows,
        reference_indices(problem.indices, layout, T),
        problem.dout,
    )
    ctx = _ctx(ops, layout=layout)
    pos = a.local_positions(ctx)
    found = attention_step(a, ctx, problem, pos, form=form, kv_dtype=kv_dtype)
    assert not compare(
        found, expected_step(ref, pos, form, kv_dtype), f"{layout}/{form}"
    )
