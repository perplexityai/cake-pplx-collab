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

The deterministic package's RoPE form at 96 and 128 query heads (and its 64-head plans).

On sm_100a / sm_103a / sm_107a a call over ``H`` = 96 or 128 heads runs the head-count builds of the record
(``cake_jit.HEAD_COUNT_STAGES``): the single-pass forward ``fwd_h128``, the delta stage's heads build
``bwd_delta_heads`` (``delta [T, H]``) and the main kernel's head-window builds ``bwd_main_hw`` / ``bwd_redo_hw`` /
``bwd_main_pass_hw`` (both 64-head windows of every token in one launch: ``2 T`` work items, window selector -1), and
while ``T * topk < 2 ** 26`` the shared-grid row bound and grid ``bwd_bound_shared`` / ``bwd_grid_shared``
(``cake_jit.SHARED_STAGES``: one bound and one grid exponent for the latent and rope parts) in place of ``bwd_bound`` /
``bwd_grid``.  The key norms, the row bound and its grid, the redo preparation, the fold and the compaction run over
the ``T`` tokens.  On sm_100a / sm_103a a one-pass backward without a destination-row map at a top-k that is a
multiple of 64 runs the backward pair ``bwd_pair_main`` / ``bwd_pair_dq`` (``cake_jit.PAIR_STAGES``: dS into the
workspace's ``ds [Tc, H, topk]``, then dQ from it, per token chunk of ``Tc`` tokens whose dS fits
``cake_backend.PAIR_DS_CAP_BYTES``) in place of ``bwd_main_hw``.  The NoPE program serves 64 heads.

Host tests (CPU, no device; the planners see the architecture and SM count a test stands in, and every launch goes
through its generated launcher into a recorder): the records of the five builds; 64-head plans and launches equal with
and without the builds registered; above 64 heads the stage order, the grids (``fwd_h128``'s persistent grid, one CTA
per item for the main and pass builds, the redo's persistent grid over ``2 T`` items) and the launch values (head count,
window selector, item order, ``[T, H]`` operands) on every architecture; the pack / pack27 / shared choice from ``T *
topk``; the shared builds' records; the key-pass rule above 64 heads (one pass unless ``key_passes`` selects more); the
workspace (``2 T`` dQ partial blocks of 36,864 FP32, ``delta [T, H]``); validation; the architecture rule, the refusals
without the builds (also a registry without the sm_107a builds) and calls without query rows; the backward pair's
records, its plan (order, grids, values, the ``ds`` region), its token chunks and their launches (per chunk: order,
grids, the chunk's rows of every per-token operand) and the calls that keep the head-window main build.
Device tests (sm_100a / sm_103a / sm_107a; the one-pass backwards at top-k 256 to 2048 run the pair on sm_100a /
sm_103a): every floating output against the FP64 oracle at the naive BF16 tier (``tests/cake_naive.py``), and
bit-for-bit repeats -- eager, autograd, the prepared runner and its CUDA-graph replay, dK / dV over 2 and 3 key passes
(and 1 where one pass runs the head-window build), the forward over other grids, and a forced redo of most rows over
its persistent and a per-item grid, and the pair over several token chunks against one chunk (sm_100a / sm_103a);
rope- and latent-heavy inputs at the naive tier (one part's bound far above the other's: the shared grid's worst
case); on sm_107a the plan on the device's SM count.
"Bitwise" is bit-pattern equality (integer views).
"""

import contextlib
import functools
from types import SimpleNamespace

import pytest
import torch

from tests.cake.test_helpers.cake_package import cake_package
from tests.experimental.test_helpers import cake_dsa_sparse_attention_naive as nv
from tests.experimental.test_helpers.cake_dsa_sparse_attention_nondet_train_reference import (
    make_inputs,
)

cake_backend = cake_package("cake.cake_dsa_sparse_attention_det_train", "cake_backend")
cake_jit = cake_package("cake.cake_dsa_sparse_attention_det_train", "cake_jit")
cake_launch = cake_package("cake.cake_dsa_sparse_attention_det_train", "cake_launch")
nondet_jit = cake_package("cake.cake_dsa_sparse_attention_nondet_train", "cake_jit")
nondet_launch = cake_package(
    "cake.cake_dsa_sparse_attention_nondet_train", "cake_launch"
)

NUM_HEADS = cake_backend.NUM_HEADS
D_LATENT = cake_backend.D_LATENT
D_ROPE = cake_backend.D_ROPE
D_QK = cake_backend.D_QK
SUPPORTED_COMPUTE_CAPABILITIES = cake_backend.SUPPORTED_COMPUTE_CAPABILITIES
HEAD_COUNT_STAGES = cake_jit.HEAD_COUNT_STAGES
SHARED_STAGES = cake_jit.SHARED_STAGES
HEAD_COUNT_ARCHES = ("sm_100a", "sm_103a", "sm_107a")
PAIR_STAGES = cake_jit.PAIR_STAGES
#: The architectures the backward pair ships for.
PAIR_ARCHES = ("sm_100a", "sm_103a")
#: The architectures whose main launches walk the items down with one key pass (``DESCENDING_TOKEN_PLANS``).
DESCENDING_ARCHES = ("sm_103a", "sm_107a")
#: FP32 elements of one dQ partial block (one 64-head work item: 64 x 576).
DQ_BLOCK = NUM_HEADS * D_QK
SEED = 20261126
REPEATS = 5
#: The softmax scale of the issue's model (192-wide query-key head dimension).
SCALE = 192**-0.5
TOPK = 2048
#: The SM count the host tests stand in.
SMS = 148
GRID_ARGS = ("grid_x", "grid_y", "grid_z")


def _bits(t: torch.Tensor) -> torch.Tensor:
    view = {2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.detach().contiguous().view(view)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


# ---------------------------------------------------------------------------
# Host layer (CPU)
# ---------------------------------------------------------------------------


class _Host:
    """The stand-ins of one host test.  The planners see ``arch`` and :data:`SMS` SMs; a stage's module is a recorder
    (``cake_jit.library_name`` still checks that the stage ships for the architecture), so every launch runs its
    generated launcher and lands in ``launches`` as ``(stage, {argument: value})``; allocations land on the CPU.
    ``strip`` removes record entries (the head-count builds) as if the registry did not carry them."""

    def __init__(self, monkeypatch, arch: str, *, strip: tuple[str, ...] = ()):
        self.launches: list[tuple[str, dict]] = []
        if strip:
            real_record = cake_jit.record

            def record(program=cake_jit.PROGRAM):
                rec = real_record(program)
                if program != cake_jit.PROGRAM:
                    return rec
                rec = {k: v for k, v in rec.items() if k not in strip}
                rec["stages"] = [s for s in rec["stages"] if s not in strip]
                return rec

            monkeypatch.setattr(cake_jit, "record", record)
        real_alloc = cake_backend._alloc

        def alloc(shape, dtype, device, *, zero: bool = False):
            return real_alloc(shape, dtype, torch.device("cpu"), zero=zero)

        def load(stage, arch_, program=cake_jit.PROGRAM):
            cake_jit.library_name(stage, arch_, program)
            return SimpleNamespace(run=functools.partial(self._record, stage))

        monkeypatch.setattr(cake_backend, "arch_for", lambda device=None: arch)
        monkeypatch.setattr(cake_backend, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(cake_backend, "_sm_count", lambda index: SMS)
        monkeypatch.setattr(cake_backend, "_alloc", alloc)
        monkeypatch.setattr(cake_jit, "load_cake_dsa_train_module", load)
        monkeypatch.setattr(
            cake_backend, "_ffi_stream_context", lambda index: contextlib.nullcontext()
        )
        monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def _record(self, stage: str, *args) -> None:
        names = cake_launch.STAGE_ARGS[stage]
        assert len(args) == len(names), (stage, len(args), len(names))
        self.launches.append((stage, dict(zip(names, args, strict=True))))

    def stages(self) -> list[str]:
        return [stage for stage, _ in self.launches]

    def values(self, stage: str) -> list[dict]:
        return [v for s, v in self.launches if s == stage]


def _host_inputs(T: int, S: int, topk: int, heads: int, *, seed: int = 0):
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    return SimpleNamespace(
        q_latent=randn(T, heads, D_LATENT),
        q_rope=randn(T, heads, D_ROPE),
        kv_latent=randn(S, D_LATENT),
        k_rope=randn(S, D_ROPE),
        indices=torch.randint(0, S, (T, topk), generator=g, dtype=torch.int32),
        topk_length=torch.full((T,), topk, dtype=torch.int32),
        dout=randn(T, heads, D_LATENT),
        T=T,
        S=S,
        topk=topk,
        heads=heads,
    )


def _args(inp):
    return (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.indices)


def _describe(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), tuple(value.stride()), str(value.dtype))
    return value


def _described(launches) -> list:
    return [
        (stage, {name: _describe(v) for name, v in values.items()})
        for stage, values in launches
    ]


def _runner_case(inp, *, key_passes=None, accumulate=False, **kw):
    acc = torch.zeros(inp.S, D_QK) if accumulate else None
    return cake_backend.prepare_dsa_train(
        *_args(inp),
        topk_length=inp.topk_length,
        dout=inp.dout,
        key_passes=key_passes,
        dkv_acc=acc,
        **kw,
    )


def test_head_count_records_are_the_builds_the_backend_launches():
    """The record registers the five head-count builds after its other stages (before the sm_107a fused S / dP
    head-window main build, ``cake_jit.FUSED_SDP_STAGES``), for sm_100a, sm_103a and sm_107a, each
    with a generated launcher and grid.  ``fwd_h128`` is the non-deterministic package's single-pass forward (the
    same kernel identity, launch shape and arguments); the head-window builds take the arguments of their 64-head
    stage plus ``num_heads`` and ``wsel``, the heads delta those of the 64-head delta plus ``num_heads``."""
    record = cake_jit.record()
    stages = cake_jit.registered_stages()
    assert HEAD_COUNT_STAGES == {
        "fwd": "fwd_h128",
        "bwd_delta": "bwd_delta_heads",
        "bwd_main": "bwd_main_hw",
        "bwd_redo": "bwd_redo_hw",
        "bwd_main_pass": "bwd_main_pass_hw",
    }
    builds = tuple(HEAD_COUNT_STAGES.values())
    fused = tuple(cake_jit.FUSED_SDP_STAGES.values())
    assert (
        stages[-len(builds) - len(fused) - len(PAIR_STAGES) : -len(PAIR_STAGES)]
        == builds + fused
    )
    for build in builds:
        assert cake_jit.stage_arches(build) == HEAD_COUNT_ARCHES, build
        assert build in cake_launch.LAUNCH and build in cake_launch.GRID, build
        assert record[build]["launch"]["use_pdl"] == (build == "fwd_h128"), build
    nondet = nondet_jit.record()["fwd_h128"]
    assert record["fwd_h128"]["launch"] == nondet["launch"]
    assert (
        record["fwd_h128"]["library"].rsplit("_", 1)[1]
        == nondet["library"].rsplit("_", 1)[1]
    )
    assert cake_launch.STAGE_ARGS["fwd_h128"] == nondet_launch.STAGE_ARGS["fwd_h128"]

    def body(stage):
        return [a for a in cake_launch.STAGE_ARGS[stage] if a not in GRID_ARGS]

    for base in ("bwd_main", "bwd_redo", "bwd_main_pass"):
        assert body(HEAD_COUNT_STAGES[base]) == body(base) + ["num_heads", "wsel"]
    assert body("bwd_delta_heads") == body("bwd_delta") + ["num_heads"]


def test_shared_records_take_the_pack_stages_arguments():
    """The record registers the shared-grid row bound and grid after its other alternate builds (before the scanner
    and head-count builds) on every architecture of the record, each with the launcher arguments, grid rule and
    launch record of the pack stage it replaces."""
    record = cake_jit.record()
    stages = cake_jit.registered_stages()
    assert SHARED_STAGES == {
        "bwd_bound": "bwd_bound_shared",
        "bwd_grid": "bwd_grid_shared",
    }
    assert (
        stages.index("bwd_grid_shared")
        == stages.index("bwd_bound_shared") + 1
        < stages.index("fwd_scan")
    )
    for base, shared in SHARED_STAGES.items():
        assert cake_jit.stage_arches(shared) == tuple(record["arches"]), shared
        assert cake_launch.STAGE_ARGS[shared] == cake_launch.STAGE_ARGS[base], shared
        assert record[shared]["launch"] == record[base]["launch"], shared
        assert record[shared]["library"] != record[base]["library"], shared
        for q in (1, 40, 16380):
            assert cake_launch.GRID[shared](q, 96, 2048, 96) == cake_launch.GRID[base](
                q, 96, 2048, 96
            )


#: The sm_107a head-window main build with S and dP fused (``cake_jit.FUSED_SDP_STAGES``).
FUSED = "bwd_main_hw_fused_sdp"


def test_fused_sdp_record_takes_the_head_window_main_arguments():
    """The record registers the fused S / dP head-window main build right after the head-count builds (before
    ``PAIR_STAGES``), for sm_107a only, with the launcher arguments, grid rule, block and cluster of ``bwd_main_hw``
    (its own library); the rule runs it in place of ``bwd_main_hw`` on sm_107a from ``FUSED_SDP_MIN_QUERIES`` query
    tokens up and nowhere else."""
    record = cake_jit.record()
    assert cake_jit.FUSED_SDP_STAGES == {"bwd_main_hw": FUSED}
    assert cake_jit.registered_stages()[-len(PAIR_STAGES) - 1] == FUSED
    assert cake_jit.stage_arches(FUSED) == ("sm_107a",) == cake_backend.FUSED_SDP_ARCHES
    assert cake_launch.STAGE_ARGS[FUSED] == cake_launch.STAGE_ARGS["bwd_main_hw"]
    assert record[FUSED]["library"] != record["bwd_main_hw"]["library"]
    for leaf in ("block", "cluster", "cooperative", "use_pdl"):
        assert record[FUSED]["launch"][leaf] == record["bwd_main_hw"]["launch"][leaf]
    hw_grid, fused_grid = cake_launch.GRID["bwd_main_hw"], cake_launch.GRID[FUSED]
    for q in (1, 40, 16380):
        assert fused_grid(q, 96, 2048, 96) == hw_grid(q, 96, 2048, 96)
    assert FUSED in cake_backend.ITEM_GRID_STAGES
    t0 = cake_backend.FUSED_SDP_MIN_QUERIES
    assert cake_backend.fused_sdp_stage("bwd_main_hw", "sm_107a", t0) == FUSED
    assert cake_backend.fused_sdp_stage("bwd_main_hw", "sm_107a", 16380) == FUSED
    assert cake_backend.fused_sdp_stage("bwd_main_hw", "sm_107a", t0 - 1) is None
    for arch in ("sm_100a", "sm_103a", None):
        assert cake_backend.fused_sdp_stage("bwd_main_hw", arch, 16380) is None, arch
    for main in ("bwd_main", "bwd_main_pass_hw", None):
        assert cake_backend.fused_sdp_stage(main, "sm_107a", 16380) is None, main


@pytest.mark.parametrize("passes", (1, 2))
@pytest.mark.parametrize("heads", (96, 128))
@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_fused_sdp_plan_reads_the_token_count(monkeypatch, arch, heads, passes):
    """With the threshold at the call's ``T`` a one-pass backward over more than 64 heads on sm_107a launches the
    fused S / dP build in place of ``bwd_main_hw`` with the same grid and every launch value equal (tensors by shape,
    strides and dtype); one token more and it launches ``bwd_main_hw``.  sm_100a / sm_103a and a key-range-pass
    backward never launch it."""
    T, S, topk = 40, 96, 16
    inp = _host_inputs(T, S, topk, heads)

    def launches(min_queries):
        with monkeypatch.context() as mp:
            host = _Host(mp, arch)
            mp.setattr(cake_backend, "FUSED_SDP_MIN_QUERIES", min_queries)
            runner = _runner_case(inp, key_passes=passes)
            runner.step()
            grids = {k: tuple(v.grid) for k, v in runner.launches.items()}
            return runner.backward_order, grids, _described(host.launches)

    order_on, grids_on, on = launches(T)
    order_off, grids_off, off = launches(T + 1)
    fused = passes == 1 and arch == "sm_107a"
    assert order_off == _expected_order(passes, False)
    assert order_on == tuple(
        FUSED if fused and key == "bwd_main_hw" else key for key in order_off
    )
    assert (FUSED in grids_on) is fused
    if fused:
        assert grids_on[FUSED] == grids_off["bwd_main_hw"] == (2 * T, 1, 1)
    assert [("bwd_main_hw" if s == FUSED else s, v) for s, v in on] == off


H64_CASES = {
    "one_pass": dict(),
    "two_passes": dict(key_passes=2),
    "accumulate": dict(accumulate=True),
    "accumulate_three_passes": dict(accumulate=True, key_passes=3),
    "dkv_fp32": dict(dkv_fp32=True),
    "o_lo_scratch": dict(o_lo_scratch=True),
}


@pytest.mark.parametrize("arch", ("sm_100a", "sm_103a", "sm_107a"))
@pytest.mark.parametrize("name", list(H64_CASES))
def test_h64_plans_ignore_the_head_count_builds(monkeypatch, name, arch):
    """A 64-head binding plans and launches the same with the head-count and shared-grid builds registered and without
    them: the stage order, every grid, every launch value (tensors by shape, strides and dtype) and the workspace
    layout -- prepared runner and eager entries."""
    inp = _host_inputs(8, 64, 16, NUM_HEADS)
    kw = H64_CASES[name]
    found = []
    for strip in (
        (),
        tuple(HEAD_COUNT_STAGES.values()) + tuple(SHARED_STAGES.values()) + PAIR_STAGES,
    ):
        with monkeypatch.context() as mp:
            host = _Host(mp, arch, strip=strip)
            runner = _runner_case(inp, **kw)
            runner.step()
            grids = {k: tuple(v.grid) for k, v in runner.launches.items()}
            out, lse, o_lo = cake_backend.forward(
                *_args(inp), topk_length=inp.topk_length
            )
            eager_kw = {k: v for k, v in kw.items() if k != "accumulate"}
            if kw.get("accumulate"):
                eager_kw["dkv_acc"] = torch.zeros(inp.S, D_QK)
            cake_backend.backward(
                *_args(inp),
                out,
                o_lo,
                lse,
                inp.dout,
                topk_length=inp.topk_length,
                **eager_kw,
            )
            found.append(
                (
                    runner.forward_stages,
                    runner.backward_order,
                    grids,
                    runner.layout,
                    runner.storage,
                    _described(host.launches),
                )
            )
    assert found[0] == found[1]
    assert found[0][0] == ("fwd",)


def _expected_order(passes: int, accumulate: bool, shared: bool = True) -> tuple:
    """The head-count backward order of a host case (``T * topk < 2 ** 26``: the shared-grid builds unless
    ``shared`` is False)."""
    order = list(cake_jit.BACKWARD_STAGES)
    if accumulate:
        order = [cake_jit.ACCUMULATE_STAGES.get(s, s) for s in order]
    if passes > 1:
        main = order.index("bwd_main")
        order[main : main + 1] = [
            (stage, i) for i in range(passes) for stage in cake_jit.KEY_PASS_STAGES
        ]
    swap = {k: v for k, v in HEAD_COUNT_STAGES.items() if k != "fwd"}
    if shared:
        swap.update(SHARED_STAGES)
    return tuple(
        (swap.get(k[0], k[0]), k[1]) if isinstance(k, tuple) else swap.get(k, k)
        for k in order
    )


@pytest.mark.parametrize("accumulate", (False, True), ids=("fresh", "dkv_acc"))
@pytest.mark.parametrize("passes", (1, 2))
@pytest.mark.parametrize("heads", (96, 128))
@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_head_count_plan_launches(monkeypatch, arch, heads, passes, accumulate):
    """Above 64 heads a prepared step launches ``fwd_h128`` and the 64-head backward order with the head-count builds in
    place of the delta, main, redo and pass stages and the shared-grid row bound and grid in place of the pack
    stages.  Grids: ``fwd_h128`` the persistent single-pass grid ``2 * min(T, SMs // 2)``; the heads delta one CTA per
    token; the main and pass builds one CTA per work item (``2 T``); the redo ``redo_launch_grid(2 T, SMs)``; every
    other stage (a shared build: that of the pack stage it replaces) the grid of a 64-head plan of the same
    ``T``.  Values: ``num_heads = H`` and ``wsel = -1`` where the build takes them; ``num_queries`` / ``num_tokens`` =
    ``T``; the main and redo items descending from ``2 T - 1`` on sm_103a and sm_107a with one pass, else ascending from
    0 (the compaction from token 0); ``lse`` / ``delta`` ``[T, H]``; dQ ``[T, H, *]``; the pass dQ partial ``2 T``
    blocks of 36,864 FP32."""
    T, S, topk = 40, 96, 16
    host = _Host(monkeypatch, arch)
    inp = _host_inputs(T, S, topk, heads)
    runner = _runner_case(inp, key_passes=passes, accumulate=accumulate)
    assert runner.num_heads == heads
    assert runner.forward_stages == ("fwd_h128",)
    assert runner.backward_order == _expected_order(passes, accumulate)
    runner.step()
    assert host.stages() == [
        k[0] if isinstance(k, tuple) else k
        for k in runner.forward_stages + runner.backward_order
    ]
    grids = {k: tuple(v.grid) for k, v in runner.launches.items()}
    assert grids["fwd_h128"] == (2 * min(T, SMS // 2), 1, 1)
    assert grids["bwd_delta_heads"] == (T, 1, 1)
    assert grids["bwd_redo_hw"] == (min(2 * T, SMS), 1, 1)
    if passes == 1:
        assert grids["bwd_main_hw"] == (2 * T, 1, 1)
    else:
        for p in range(passes):
            assert grids[("bwd_main_pass_hw", p)] == (2 * T, 1, 1)
    with monkeypatch.context() as mp:
        _Host(mp, arch)
        small = _runner_case(
            _host_inputs(T, S, topk, NUM_HEADS),
            key_passes=passes,
            accumulate=accumulate,
        )
        base = {k: tuple(v.grid) for k, v in small.launches.items()}
    replaced = {shared: base_stage for base_stage, shared in SHARED_STAGES.items()}
    for key, grid in grids.items():
        stage = key[0] if isinstance(key, tuple) else key
        if stage not in cake_jit.HEAD_COUNT_STAGES.values():
            assert grid == base[replaced.get(key, key)], key
    descending = passes == 1 and arch in DESCENDING_ARCHES
    order = (2 * T - 1, -1) if descending else (0, 1)
    for stage, values in host.launches:
        if "num_heads" in cake_launch.STAGE_ARGS[stage]:
            assert values["num_heads"] == heads, stage
        if "wsel" in cake_launch.STAGE_ARGS[stage]:
            assert values["wsel"] == -1, stage
        if stage in ("bwd_main_hw", "bwd_redo_hw"):
            assert (values["token_base"], values["token_step"]) == order, stage
        if stage == "bwd_main_pass_hw":
            assert (values["token_base"], values["token_step"]) == (0, 1)
            assert values["dq_partial"].numel() == 2 * T * DQ_BLOCK
        if stage == "bwd_compact":
            assert (values["token_base"], values["token_step"]) == (0, 1)
            assert values["num_tokens"] == T
        if stage in ("fwd_h128", "bwd_main_hw", "bwd_redo_hw", "bwd_main_pass_hw"):
            assert values["num_queries"] == T, stage
            assert tuple(values["lse"].shape) == (T, heads), stage
        if stage.startswith("bwd_main") or stage == "bwd_redo_hw":
            assert tuple(values["delta"].shape) == (T, heads), stage
            assert tuple(values["dq_latent"].shape) == (T, heads, D_LATENT), stage
            assert tuple(values["dq_rope"].shape) == (T, heads, D_ROPE), stage
        if stage == "bwd_delta_heads":
            assert values["num_tokens"] == T
            assert tuple(values["delta"].shape) == (T, heads)
            assert tuple(values["out"].shape) == (T, heads, D_LATENT)
            assert tuple(values["qstat"].shape)[0] == T


@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_head_count_eager_and_autograd_entries_launch_the_builds(monkeypatch, arch):
    """The eager forward / backward and the autograd entry above 64 heads launch the same stages as a prepared step,
    with ``[T, H]`` outputs; a negative softmax scale reaches the heads delta as its magnitude (its bound terms) and
    the main build signed."""
    T, S, topk, heads = 24, 80, 16, 96
    host = _Host(monkeypatch, arch)
    inp = _host_inputs(T, S, topk, heads)
    out, lse, o_lo = cake_backend.forward(
        *_args(inp), topk_length=inp.topk_length, softmax_scale=-0.25
    )
    assert tuple(out.shape) == (T, heads, D_LATENT)
    assert tuple(lse.shape) == (T, heads)
    assert tuple(o_lo.shape) == (T, heads, D_LATENT)
    grads = cake_backend.backward(
        *_args(inp),
        out,
        o_lo,
        lse,
        inp.dout,
        topk_length=inp.topk_length,
        softmax_scale=-0.25,
    )
    assert tuple(grads[0].shape) == (T, heads, D_LATENT)
    assert tuple(grads[1].shape) == (T, heads, D_ROPE)
    assert host.stages() == ["fwd_h128"] + list(_expected_order(1, False))
    assert host.values("bwd_delta_heads")[0]["sm_scale"] == 0.25
    assert host.values("bwd_main_hw")[0]["sm_scale"] == -0.25
    mark = len(host.launches)
    leaves = [t.clone().requires_grad_() for t in _args(inp)[:4]]
    got = cake_backend.cake_dsa_sparse_attention_det(*leaves, inp.indices)
    assert tuple(got.shape) == (T, heads, D_LATENT)
    got.backward(inp.dout)
    assert [s for s, _ in host.launches[mark:]] == ["fwd_h128"] + list(
        _expected_order(1, False)
    )


@pytest.mark.parametrize("heads", (96, 128))
def test_pack_choice_reads_the_token_count(monkeypatch, heads):
    """The row bound and its grid run over the ``T`` tokens above 64 heads too: the pack27 choice reads
    ``T * topk`` (not the ``2 T`` work items), and swaps the pack27 builds into a head-count order exactly where it
    swaps them into a 64-head one (``2 ** 26 <= T * topk < 2 ** 27``)."""
    seen = []
    real = cake_backend._pack27_order

    def spy(order, program, num_queries, topk):
        seen.append((int(num_queries), int(topk)))
        return real(order, program, num_queries, topk)

    host = _Host(monkeypatch, "sm_100a")
    monkeypatch.setattr(cake_backend, "_pack27_order", spy)
    inp = _host_inputs(40, 96, 16, heads)
    runner = _runner_case(inp)
    assert seen == [(40, 16)]
    runner.step()
    assert [v["num_queries"] for v in host.values("bwd_bound_shared")] == [40]
    assert [v["num_tokens"] for v in host.values("bwd_norm")] == [40]
    assert runner.backward_order == _expected_order(1, False)
    order = _expected_order(1, False, shared=False)
    for T, topk, swapped in (
        ((1 << 26) // 2048 - 1, 2048, False),
        ((1 << 26) // 2048, 2048, True),
        ((1 << 27) // 2048 - 1, 2048, True),
        ((1 << 27) // 2048, 2048, False),
        ((1 << 25) // 2048, 2048, False),
    ):
        got = real(order, cake_jit.PROGRAM, T, topk)
        want = tuple(
            cake_jit.PACK27_STAGES.get(k, k) if swapped and isinstance(k, str) else k
            for k in order
        )
        assert got == want, (T, topk)


@pytest.mark.parametrize("heads", (96, 128))
@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_shared_choice_reads_the_token_count(monkeypatch, arch, heads):
    """Above 64 heads the shared-grid row bound and grid run in place of ``bwd_bound`` / ``bwd_grid`` exactly where the
    pack builds pack the count (``T * topk < 2 ** 26`` over the ``T`` tokens, not the ``2 T`` items), with the pack
    stages' launch values; the pack27 range keeps the pack27 builds and a 64-head plan never asks."""
    seen = []
    real = cake_backend._shared_order

    def spy(order, program, num_queries, topk, arch_):
        seen.append((int(num_queries), int(topk), arch_))
        return real(order, program, num_queries, topk, arch_)

    host = _Host(monkeypatch, arch)
    monkeypatch.setattr(cake_backend, "_shared_order", spy)
    runner = _runner_case(_host_inputs(40, 96, 16, heads))
    assert seen == [(40, 16, arch)]
    assert runner.backward_order == _expected_order(1, False)
    runner.step()
    assert [v["num_queries"] for v in host.values("bwd_bound_shared")] == [40]
    assert len(host.values("bwd_grid_shared")) == 1
    assert not host.values("bwd_bound") and not host.values("bwd_grid")
    small = _runner_case(_host_inputs(40, 96, 16, NUM_HEADS))
    assert seen == [(40, 16, arch)]
    assert not set(small.backward_order) & set(SHARED_STAGES.values())
    order = _expected_order(1, False, shared=False)
    for T, topk, swapped in (
        ((1 << 25) // 2048, 2048, True),
        ((1 << 26) // 2048 - 1, 2048, True),
        ((1 << 26) // 2048, 2048, False),
        ((1 << 27) // 2048 - 1, 2048, False),
        ((1 << 27) // 2048, 2048, False),
    ):
        got = real(order, cake_jit.PROGRAM, T, topk, arch)
        want = tuple(
            SHARED_STAGES.get(k, k) if swapped and isinstance(k, str) else k
            for k in order
        )
        assert got == want, (T, topk)
    pack27 = cake_backend._pack27_order(order, cake_jit.PROGRAM, 1 << 15, 2048)
    assert "bwd_bound_pack27" in pack27
    assert real(pack27, cake_jit.PROGRAM, 1 << 15, 2048, arch) == pack27


def test_redo_grid_walks_the_items():
    """The head-window redo's persistent grid covers the ``2 T`` work items: one CTA per SM, at most one per item,
    at least one."""
    rule = cake_backend.PERSISTENT_GRIDS["bwd_redo_hw"]
    for T, sms, want in (
        (1, 148, 2),
        (40, 148, 80),
        (74, 148, 148),
        (75, 148, 148),
        (5000, 160, 160),
    ):
        assert rule(T, 7, sms) == want, (T, sms)
        assert rule(T, 7, sms) == cake_backend.redo_launch_grid(2 * T, sms)
    assert cake_backend.single_pass_grid(1, 148) == (2, 1, 1)
    assert cake_backend.single_pass_grid(74, 148) == (148, 1, 1)
    assert cake_backend.single_pass_grid(5000, 160) == (160, 1, 1)


#: One-segment rows (top-k 2048) where the record's rule plans more than one key pass at 64 heads: ``(T, S)`` -> the
#: passes per architecture (every row within the 64-head token chunk of 4,224 tokens; the formula ``ceil(S * 2304 /
#: 100 MiB)`` up to four passes on sm_100a / sm_103a, two fixed passes from 131,072 keys on sm_107a).  Above 64 heads
#: each plans one pass.
KEY_PASS_ROWS = {
    (2048, 65536): {"sm_100a": 2, "sm_103a": 2, "sm_107a": 1},
    (2048, 131072): {"sm_100a": 3, "sm_103a": 3, "sm_107a": 2},
    (1024, 163840): {"sm_100a": 4, "sm_103a": 4, "sm_107a": 2},
    (2176, 1048320): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    (4096, 131072): {"sm_100a": 3, "sm_103a": 3, "sm_107a": 2},
}


@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_key_pass_rule_above_64_heads(monkeypatch, arch):
    """Above 64 heads (two dQ partial blocks per token, ``items_per_token = HEAD_WINDOW_ITEMS``) the policy plans one
    key pass on every row -- the rows of :data:`KEY_PASS_ROWS` included, where the record's rule plans two to four
    passes at 64 heads --, ``key_passes`` 1, 2 or 3 plans that many passes, and a multi-segment row one pass.  At 64
    heads the record's rule plans the passes of :data:`KEY_PASS_ROWS` (a row of 4,225 tokens, longer than the token
    chunk, one pass).  ``dsa_train_workspace_size`` sizes those plans: above 64 heads the size of ``key_passes=1``
    (below the size of two forced passes), at 64 heads the size of the record's passes."""
    _Host(monkeypatch, arch)
    record = cake_jit.record()
    stages = cake_jit.registered_stages()
    items = cake_backend.HEAD_WINDOW_ITEMS
    assert cake_backend.KeyPassPolicy.from_record(record).token_chunk(TOPK) == 4224

    def passes(T, S, n, forced=None, segments=1):
        return cake_backend.plan_key_passes(
            record,
            stages,
            T,
            S,
            TOPK,
            forced,
            num_segments=segments,
            arch=arch,
            items_per_token=n,
        )

    for (T, S), want in KEY_PASS_ROWS.items():
        assert passes(T, S, 1) == want[arch], (T, S)
        assert passes(T, S, 1, segments=2) == 1
    assert passes(4225, 131072, 1) == 1
    for T, S in tuple(KEY_PASS_ROWS) + ((2177, 131072), (16380, 1048320)):
        for segments in (1, 2):
            assert passes(T, S, items, segments=segments) == 1, (T, S, segments)
            for forced in (1, 2, 3):
                assert passes(T, S, items, forced, segments) == forced
    for (T, S), want in KEY_PASS_ROWS.items():
        for heads in (64, 96, 128):
            size = cake_backend.dsa_train_workspace_size(T, S, TOPK, num_heads=heads)
            planned = want[arch] if heads == 64 else 1
            assert size == cake_backend.dsa_train_workspace_size(
                T, S, TOPK, num_heads=heads, key_passes=planned
            ), (T, S, heads)
            if heads != 64:
                # one pass on the pair's architectures also holds the pair's dS (``2 H topk`` B per token of its
                # largest token chunk)
                Tc = cake_backend.pair_ds_tokens(T, heads, TOPK)
                ds = Tc * heads * TOPK * 2 if arch in PAIR_ARCHES else 0
                assert size - ds < cake_backend.dsa_train_workspace_size(
                    T, S, TOPK, num_heads=heads, key_passes=2
                ), (T, S, heads)


@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_prepared_plan_takes_one_pass_above_64_heads(monkeypatch, arch):
    """A prepared runner plans its key passes as :func:`test_key_pass_rule_above_64_heads` states, through the
    planner a call uses: with the record's policy cut to an L2 budget of 32 key rows and the R1 rule (three passes for
    96 keys) and the short-row rule set off, a 40-token runner over 96 keys takes three passes at 64 heads
    (``bwd_compact`` and ``bwd_main_pass`` per pass, the dQ partial) and one pass at 96 and 128 heads (``bwd_main_hw``,
    no dQ partial); ``key_passes`` 2 / 3 above 64 heads runs that many passes of ``bwd_main_pass_hw``."""
    real_record = cake_jit.record

    def record(program=cake_jit.PROGRAM):
        rec = real_record(program)
        if program != cake_jit.PROGRAM:
            return rec
        policy = {k: v for k, v in rec["key_pass_policy"].items() if k != "rules"}
        policy["l2_budget_bytes"] = 32 * int(policy["key_bytes"])
        return dict(rec, key_pass_policy=policy)

    monkeypatch.setattr(cake_jit, "record", record)
    # the policy's passes on this short row: the short-row rule off
    monkeypatch.setattr(cake_backend, "ONE_PASS_ARCHES", ())
    _Host(monkeypatch, arch)
    unswap = {v: k for k, v in HEAD_COUNT_STAGES.items() if k != "fwd"}
    for heads, forced, want in (
        (64, None, 3),
        (96, None, 1),
        (128, None, 1),
        (96, 2, 2),
        (128, 3, 3),
    ):
        runner = _runner_case(_host_inputs(40, 96, 16, heads), key_passes=forced)
        assert runner.key_passes == want, (heads, forced, runner.key_passes)
        order = _expected_order(want, False, shared=heads != NUM_HEADS)
        if heads == NUM_HEADS:
            order = tuple(
                (unswap.get(k[0], k[0]), k[1])
                if isinstance(k, tuple)
                else unswap.get(k, k)
                for k in order
            )
        assert runner.backward_order == order, (heads, forced)
        assert ("dq_partial" in runner.layout) == (want > 1), (heads, forced)


@pytest.mark.parametrize("passes", (1, 2))
@pytest.mark.parametrize("heads", (96, 128))
@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_head_count_workspace(monkeypatch, arch, heads, passes):
    """The workspace above 64 heads: ``delta [T, H]`` FP32 (where it does not fit the fresh dK/dV output), and with
    key passes ``2 T`` dQ partial blocks of 36,864 FP32 (147,456 B per work item, not ``H * 2304`` B per token).
    ``dsa_train_workspace_size(num_heads=H)`` is the prepared runner's layout."""
    T, S, topk = 40, 96, 16
    _Host(monkeypatch, arch)
    inp = _host_inputs(T, S, topk, heads)
    for accumulate in (False, True):
        runner = _runner_case(inp, key_passes=passes, accumulate=accumulate)
        layout = runner.layout
        size = cake_backend.dsa_train_workspace_size(
            T, S, topk, num_heads=heads, key_passes=passes, dkv_acc=accumulate
        )
        assert size == layout["total"], (accumulate, size, layout)
        if "delta" in layout:
            assert layout["delta"][1] == T * heads * 4
        else:
            assert tuple(runner.tensors["delta"].shape) == (T, heads)
        if passes > 1:
            assert layout["dq_partial"][1] == 2 * T * DQ_BLOCK * 4
            assert tuple(runner.tensors["dq_partial"].shape) == (2 * T, DQ_BLOCK)
            assert layout["key_scratch"][1] == T * topk * 4
            assert layout["pass_counts"][1] == T * 4
        else:
            assert "dq_partial" not in layout
    assert (
        cake_backend.workspace_layout(T, S, topk, key_passes=2, num_heads=heads)[
            "dq_partial"
        ][1]
        == 2 * cake_backend.workspace_layout(T, S, topk, key_passes=2)["dq_partial"][1]
    )


def test_head_count_storage_scales_with_the_heads():
    """The dead-storage rules read the call's head count: ``o_lo`` and dQ hold ``H`` KiB per token, ``delta`` takes
    ``4 H`` B per token; at 64 heads every rule is the 64-head one."""
    T, S = 16, 1000
    for heads in (64, 96, 128):
        cap = T * heads * D_LATENT * 2
        lay = cake_backend.dq_scratch_layout(T, S, heads)
        assert lay is not None and lay["total"] <= cap
        assert (
            cake_backend.output_scratch_layout(T, S, num_heads=heads)["delta"][1]
            == T * heads * 4
        )
    R = 450
    assert not cake_backend.carve_fits(T, R, R)
    assert cake_backend.carve_fits(T, R, R, num_heads=128)
    assert cake_backend.dq_scratch_layout(T, 300000) is None
    assert cake_backend.dq_scratch_layout(T, 300000, 128) is not None
    assert cake_backend.dq_scratch_layout(T, S) == cake_backend.dq_scratch_layout(
        T, S, 64
    )
    assert cake_backend.carve_fits(T, 400, 400) == cake_backend.carve_fits(
        T, 400, 400, num_heads=64
    )


def test_pair_records_follow_the_head_count_builds():
    """The record registers the backward pair after the head-count builds, for sm_100a and sm_103a only, each with a
    generated launcher and grid: the main kernel in ``(2, 1, 1)`` clusters (its grid counts clusters: ``2 T`` CTAs),
    the dQ kernel one CTA per item of the ``2 T`` it is given; no PDL.  The main kernel takes ``q_latent`` and
    ``dout`` through two tensor maps each and stores ``ds_out``; the dQ kernel reads ``ds_in``."""
    record = cake_jit.record()
    stages = cake_jit.registered_stages()
    assert PAIR_STAGES == ("bwd_pair_main", "bwd_pair_dq")
    assert cake_jit.PAIR_ARCHES == PAIR_ARCHES
    assert stages[-len(PAIR_STAGES) :] == PAIR_STAGES
    for stage in PAIR_STAGES:
        assert cake_jit.stage_arches(stage) == PAIR_ARCHES, stage
        assert stage in cake_launch.LAUNCH and stage in cake_launch.GRID, stage
        assert record[stage]["launch"]["use_pdl"] is False, stage
    assert record["bwd_pair_main"]["launch"]["cluster"] == [2, 1, 1]
    assert record["bwd_pair_dq"]["launch"]["cluster"] == [1, 1, 1]
    assert "bwd_pair_dq" in cake_backend.ITEM_GRID_STAGES
    assert "bwd_pair_main" not in cake_backend.ITEM_GRID_STAGES
    for q in (1, 40, 16380):
        assert cake_launch.GRID["bwd_pair_main"](q, 96, 2048, 96) == (2 * q, 1, 1)
        assert cake_launch.GRID["bwd_pair_dq"](2 * q, 96, 2048, 96) == (2 * q, 1, 1)
    main = cake_launch.STAGE_ARGS["bwd_pair_main"]
    dq = cake_launch.STAGE_ARGS["bwd_pair_dq"]
    for name in ("q_k", "q_mn", "do_k", "do_mn", "ds_out", "dkv_acc", "e_lat", "cnt64"):
        assert name in main, name
    for name in (
        "ds_in",
        "dq_latent",
        "dq_rope",
        "dkr_acc",
        "e_rope",
        "e_lat",
        "cnt64",
    ):
        assert name in dq, name
    assert "num_heads" in main and "num_heads" in dq


def _pair_order(accumulate: bool) -> tuple:
    """The one-pass head-count backward order with the backward pair in place of ``bwd_main_hw``."""
    order = list(_expected_order(1, accumulate))
    main = order.index("bwd_main_hw")
    order[main : main + 1] = list(PAIR_STAGES)
    return tuple(order)


@pytest.mark.parametrize("accumulate", (False, True), ids=("fresh", "dkv_acc"))
@pytest.mark.parametrize("heads", (96, 128))
@pytest.mark.parametrize("arch", PAIR_ARCHES)
def test_pair_plan_launches(monkeypatch, arch, heads, accumulate):
    """A one-pass backward over 96 / 128 heads at top-k 64 on sm_100a / sm_103a launches the pair in place of
    ``bwd_main_hw``: ``bwd_pair_main`` on ``2 T`` CTAs (``T`` clusters) with ``num_queries = T``, then ``bwd_pair_dq``
    on ``2 T`` CTAs; ``q_k`` / ``q_mn`` are ``q_latent``, ``do_k`` / ``do_mn`` are ``dout``, ``ds_out`` and ``ds_in``
    one BF16 ``[T, H, topk]`` tensor, the workspace's ``ds`` region (``2 H topk`` B per token), which
    ``dsa_train_workspace_size`` counts; ``num_heads = H``; the accumulator, grids and counters are those the
    head-window redo and the fold read; the eager backward launches the same order."""
    T, S, topk = 40, 96, 64
    host = _Host(monkeypatch, arch)
    inp = _host_inputs(T, S, topk, heads)
    runner = _runner_case(inp, accumulate=accumulate)
    assert runner.key_passes == 1
    assert runner.backward_order == _pair_order(accumulate)
    assert runner.layout["ds"][1] == T * heads * topk * 2
    assert runner.layout["total"] == cake_backend.dsa_train_workspace_size(
        T, S, topk, num_heads=heads, dkv_acc=accumulate
    )
    runner.step()
    assert host.stages() == ["fwd_h128"] + list(_pair_order(accumulate))
    grids = {k: tuple(v.grid) for k, v in runner.launches.items()}
    assert grids["bwd_pair_main"] == (2 * T, 1, 1)
    assert grids["bwd_pair_dq"] == (2 * T, 1, 1)
    assert grids["bwd_redo_hw"] == (min(2 * T, SMS), 1, 1)
    (main,) = host.values("bwd_pair_main")
    (dq,) = host.values("bwd_pair_dq")
    (redo,) = host.values("bwd_redo_hw")
    assert main["q_k"] is main["q_mn"] and main["q_k"] is inp.q_latent
    assert main["do_k"] is main["do_mn"] and main["do_k"] is inp.dout
    assert main["ds_out"] is dq["ds_in"]
    ds = main["ds_out"]
    assert (tuple(ds.shape), ds.dtype) == ((T, heads, topk), torch.bfloat16)
    assert ds.is_contiguous()
    for values in (main, dq):
        assert values["num_heads"] == heads and values["num_queries"] == T
        assert values["topk"] == topk and values["num_kv"] == S
        assert values["e_lat"] is redo["e_lat"] and values["cnt64"] is redo["cnt64"]
    assert main["dkv_acc"] is redo["dkv_acc"] and dq["dkr_acc"] is redo["dkr_acc"]
    assert dq["e_rope"] is redo["e_rope"]
    assert (main["dkv_stride"], dq["dkr_stride"], dq["dkr_col0"]) == (
        redo["dkv_stride"],
        redo["dkr_stride"],
        redo["dkr_col0"],
    )
    assert tuple(main["lse"].shape) == (T, heads) and main["delta"] is redo["delta"]
    assert tuple(dq["dq_latent"].shape) == (T, heads, D_LATENT)
    assert tuple(dq["dq_rope"].shape) == (T, heads, D_ROPE)
    mark = len(host.launches)
    out, lse, o_lo = cake_backend.forward(*_args(inp), topk_length=inp.topk_length)
    eager_kw = {"dkv_acc": torch.zeros(S, D_QK)} if accumulate else {}
    cake_backend.backward(
        *_args(inp), out, o_lo, lse, inp.dout, topk_length=inp.topk_length, **eager_kw
    )
    assert host.stages()[mark:] == ["fwd_h128"] + list(_pair_order(accumulate))
    (eager,) = host.values("bwd_pair_main")[1:]
    assert tuple(eager["ds_out"].shape) == (T, heads, topk)


@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_pair_keeps_the_head_window_main_build_elsewhere(monkeypatch, arch):
    """The head-window main build stays where the pair does not apply: on sm_107a, with ``key_passes`` 2 (the pass
    build), with a destination-row map, at a top-k that is not a multiple of 64, at 64 heads (the 64-head main
    stage), and with a registry without the pair; none of those plans has a ``ds`` region.  On sm_100a / sm_103a
    the same binding at top-k 64 runs the pair."""
    T, S = 40, 96
    pair_arch = arch in PAIR_ARCHES
    _Host(monkeypatch, arch)

    def order(heads=96, topk=64, **kw):
        runner = _runner_case(_host_inputs(T, S, topk, heads), **kw)
        assert ("ds" in runner.layout) == ("bwd_pair_main" in runner.backward_order)
        return runner.backward_order

    assert ("bwd_pair_main" in order()) == pair_arch
    assert ("bwd_main_hw" in order()) != pair_arch
    passes = order(key_passes=2)
    assert ("bwd_main_pass_hw", 0) in passes and "bwd_pair_main" not in passes
    mapped = order(accumulate=True, dkv_dst_map=torch.arange(S, dtype=torch.int32))
    assert "bwd_main_hw" in mapped and "bwd_pair_main" not in mapped
    for topk in (16, 96):
        assert "bwd_main_hw" in order(topk=topk), topk
    assert "bwd_pair_main" not in order(heads=NUM_HEADS)
    with monkeypatch.context() as mp:
        _Host(mp, arch, strip=PAIR_STAGES)
        assert not cake_backend.pair_stages(arch)
        assert "bwd_main_hw" in order()
    assert cake_backend.pair_stages(arch) == pair_arch


#: The backward pair's token chunk sizes at top-k 2048 under the 1 GiB dS cap: ``(T, H) -> sizes``.
PAIR_CHUNK_ROWS = {
    (16380, 96): (2730,) * 6,
    (16380, 128): (2048,) * 7 + (2044,),
    (2176, 96): (2176,),
    (2176, 128): (1088, 1088),
    (256, 128): (256,),
    (2730, 96): (2730,),
    (2731, 96): (1366, 1365),
    (1, 128): (1,),
}


def test_pair_token_chunks_fit_the_cap():
    """``pair_token_chunks`` cuts the pair's ``T`` tokens into the fewest chunks whose dS (``2 H topk`` B per token)
    fits ``PAIR_DS_CAP_BYTES`` (1 GiB), each ``ceil(T / chunks)`` tokens but the last, in token order, covering
    ``[0, T)``; ``pair_ds_tokens`` is the largest chunk's tokens."""
    cap = cake_backend.PAIR_DS_CAP_BYTES
    assert cap == 1 << 30
    for (T, H), sizes in PAIR_CHUNK_ROWS.items():
        chunks = cake_backend.pair_token_chunks(T, H, TOPK)
        assert tuple(hi - lo for lo, hi in chunks) == sizes, (T, H)
        assert chunks[0][0] == 0 and chunks[-1][1] == T
        assert all(chunks[i][1] == chunks[i + 1][0] for i in range(len(chunks) - 1)), (
            T,
            H,
        )
        Tc = cake_backend.pair_ds_tokens(T, H, TOPK)
        assert Tc == max(sizes) and Tc * 2 * H * TOPK <= cap, (T, H)
        if len(chunks) > 1:
            # one chunk fewer would not fit
            assert -(-T // (len(chunks) - 1)) * 2 * H * TOPK > cap, (T, H)


def _same_rows(view: torch.Tensor, whole: torch.Tensor, lo: int, n: int) -> bool:
    """``view`` is the rows ``[lo, lo + n)`` of ``whole`` (a view: same start, shape and strides)."""
    return (
        view.data_ptr() == whole[lo].data_ptr()
        and tuple(view.shape) == (n, *whole.shape[1:])
        and view.stride() == whole.stride()
    )


@pytest.mark.parametrize("accumulate", (False, True), ids=("fresh", "dkv_acc"))
@pytest.mark.parametrize("heads", (96, 128))
@pytest.mark.parametrize("arch", PAIR_ARCHES)
def test_pair_launches_per_token_chunk(monkeypatch, arch, heads, accumulate):
    """Over more than one token chunk (a dS cap of 7 tokens here: 40 tokens in chunks of 7, the last 5) the pair's
    main and dQ kernels launch per chunk in token order, keyed ``(stage, chunk)``, in place of ``bwd_main_hw``: each
    launch's ``num_queries`` and grid (``2 Tc`` CTAs) are the chunk's; its per-token operands are the chunk's rows of
    ``q_latent`` / ``dout`` (both tensor maps), ``q_rope``, ``lse``, ``delta``, the lengths, dQ and the indices (here
    in a buffer of row stride ``topk + 3`` starting 5 elements in: the vector-aligned view and its element offset);
    its dS the first rows of one ``ds [7, H, topk]`` region, which the workspace size counts; the keys, the
    accumulator, its grids and counters are those the head-window redo reads.  The eager backward launches the same
    chunks."""
    T, S, topk = 40, 96, 64
    host = _Host(monkeypatch, arch)
    monkeypatch.setattr(cake_backend, "PAIR_DS_CAP_BYTES", 7 * 2 * heads * topk)
    chunks = cake_backend.pair_token_chunks(T, heads, topk)
    assert [hi - lo for lo, hi in chunks] == [7] * 5 + [5]
    inp = _host_inputs(T, S, topk, heads)
    buf = torch.full((T * (topk + 3) + 5,), -1, dtype=torch.int32)
    inp.indices = buf[5:].as_strided((T, topk), (topk + 3, 1)).copy_(inp.indices)
    order = list(_pair_order(accumulate))
    main = order.index("bwd_pair_main")
    order[main : main + len(PAIR_STAGES)] = [
        (stage, c) for c in range(len(chunks)) for stage in PAIR_STAGES
    ]
    stages = ["fwd_h128"] + [k[0] if isinstance(k, tuple) else k for k in order]
    runner = _runner_case(inp, accumulate=accumulate)
    assert runner.key_passes == 1 and runner.backward_order == tuple(order)
    assert runner.layout["ds"][1] == 7 * heads * topk * 2
    assert runner.layout["total"] == cake_backend.dsa_train_workspace_size(
        T, S, topk, num_heads=heads, dkv_acc=accumulate
    )
    runner.step()
    assert host.stages() == stages
    t = runner.tensors
    ds = t["ds"]
    assert (tuple(ds.shape), ds.dtype) == ((7, heads, topk), torch.bfloat16)
    grids = {k: tuple(v.grid) for k, v in runner.launches.items()}
    mains, dqs = host.values("bwd_pair_main"), host.values("bwd_pair_dq")
    (redo,) = host.values("bwd_redo_hw")
    assert len(mains) == len(dqs) == len(chunks)
    for c, ((lo, hi), m, d) in enumerate(zip(chunks, mains, dqs, strict=True)):
        n = hi - lo
        assert grids[("bwd_pair_main", c)] == grids[("bwd_pair_dq", c)] == (2 * n, 1, 1)
        for values in (m, d):
            assert values["num_queries"] == n and values["num_heads"] == heads
            assert values["topk"] == topk and values["num_kv"] == S
            assert values["e_lat"] is redo["e_lat"] and values["cnt64"] is redo["cnt64"]
            assert _same_rows(values["q_rope"], inp.q_rope, lo, n)
            assert _same_rows(values["topk_length"], inp.topk_length, lo, n)
            idx = values["indices"]
            assert idx.storage_offset() % cake_backend.POINTER_GRANULE == 0
            assert idx.storage_offset() + values["indices_offset"] == 5 + lo * (
                topk + 3
            )
            assert tuple(idx.shape) == (n, topk) and tuple(idx.stride()) == (
                topk + 3,
                1,
            )
            assert values["idx_stride"] == topk + 3
        assert m["q_k"] is m["q_mn"] and _same_rows(m["q_k"], inp.q_latent, lo, n)
        assert m["do_k"] is m["do_mn"] and _same_rows(m["do_k"], inp.dout, lo, n)
        assert _same_rows(m["lse"], t["lse"], lo, n)
        assert _same_rows(m["delta"], t["delta"], lo, n)
        assert _same_rows(d["dq_latent"], t["dq_latent"], lo, n)
        assert _same_rows(d["dq_rope"], t["dq_rope"], lo, n)
        for v in (m["ds_out"], d["ds_in"]):
            assert v.data_ptr() == ds.data_ptr() and tuple(v.shape) == (n, heads, topk)
        assert m["dkv_acc"] is redo["dkv_acc"] and d["dkr_acc"] is redo["dkr_acc"]
        assert d["e_rope"] is redo["e_rope"]
    mark = len(host.launches)
    out, lse, o_lo = cake_backend.forward(*_args(inp), topk_length=inp.topk_length)
    eager_kw = {"dkv_acc": torch.zeros(S, D_QK)} if accumulate else {}
    cake_backend.backward(
        *_args(inp), out, o_lo, lse, inp.dout, topk_length=inp.topk_length, **eager_kw
    )
    assert host.stages()[mark:] == stages
    eager = host.values("bwd_pair_main")[len(chunks) :]
    assert [v["num_queries"] for v in eager] == [hi - lo for lo, hi in chunks]
    for v, (lo, hi) in zip(eager, chunks, strict=True):
        assert tuple(v["ds_out"].shape) == (hi - lo, heads, topk)


@pytest.mark.parametrize("heads", (96, 128))
def test_sm107a_serves_more_than_64_heads(monkeypatch, heads):
    """On sm_107a 96 and 128 heads run the head-count builds, as on sm_100a / sm_103a: the eager forward and
    backward, the autograd entries (flat and packed) and ``prepare_dsa_train`` plan them, the workspace size takes
    them, and a CUDA call without query rows returns its empty outputs without launching; 64 heads plan as before."""
    host = _Host(monkeypatch, "sm_107a")
    inp = _host_inputs(8, 64, 16, heads)
    backward = list(_expected_order(1, False))
    out, lse, o_lo = cake_backend.forward(*_args(inp))
    assert host.stages() == ["fwd_h128"]
    assert tuple(out.shape) == (8, heads, D_LATENT) and tuple(lse.shape) == (8, heads)
    cake_backend.backward(*_args(inp), out, o_lo, lse, inp.dout)
    assert host.stages() == ["fwd_h128"] + backward
    mark = len(host.launches)
    leaves = [t.clone().requires_grad_() for t in _args(inp)[:4]]
    got = cake_backend.cake_dsa_sparse_attention_det(*leaves, inp.indices)
    got.backward(inp.dout)
    assert host.stages()[mark:] == ["fwd_h128"] + backward
    cu_q = torch.tensor([0, 3, 8], dtype=torch.int32)
    cu_k = torch.tensor([0, 24, 64], dtype=torch.int32)
    monkeypatch.setattr(
        cake_backend, "nope_index_prep_available", lambda device=None: False
    )
    mark = len(host.launches)
    leaves = [t.clone().requires_grad_() for t in _args(inp)[:4]]
    got = cake_backend.cake_dsa_sparse_attention_det_varlen(
        *leaves, inp.indices % 24, cu_q, cu_k, causal=True
    )
    assert tuple(got.shape) == (8, heads, D_LATENT)
    assert host.stages()[mark:] == ["fwd_h128"]
    runner = cake_backend.prepare_dsa_train(*_args(inp), dout=inp.dout)
    assert runner.num_heads == heads and runner.forward_stages == ("fwd_h128",)
    assert runner.backward_order == _expected_order(1, False)
    assert cake_backend.dsa_train_workspace_size(8, 64, 16, num_heads=heads) > 0
    mark = len(host.launches)
    empty = _host_inputs(0, 64, 16, heads)
    out, lse, o_lo = cake_backend.forward(*_args(empty))
    assert tuple(out.shape) == (0, heads, D_LATENT) and tuple(lse.shape) == (0, heads)
    assert len(host.launches) == mark
    small = _host_inputs(8, 64, 16, NUM_HEADS)
    cake_backend.forward(*_args(small))
    assert host.stages()[mark:] == ["fwd"]


def _without_sm107a_builds(monkeypatch):
    """The registry as it was before the sm_107a head-count builds: each of the five builds declared for sm_100a and
    sm_103a only."""
    real_record = cake_jit.record

    def record(program=cake_jit.PROGRAM):
        rec = real_record(program)
        if program != cake_jit.PROGRAM:
            return rec
        rec = dict(rec)
        for build in HEAD_COUNT_STAGES.values():
            rec[build] = dict(rec[build], arches=["sm_100a", "sm_103a"])
        return rec

    monkeypatch.setattr(cake_jit, "record", record)


@pytest.mark.parametrize("heads", (96, 128))
def test_sm107a_refuses_more_heads_when_the_registry_lacks_its_builds(
    monkeypatch, heads
):
    """A registry that declares the head-count builds for sm_100a and sm_103a only refuses 96 and 128 heads on
    sm_107a before any launch -- eager forward and backward, the autograd entry, ``prepare_dsa_train`` and the
    workspace size -- with ``NotImplementedError`` naming the missing build; sm_100a still runs them, and 64 heads
    plan as before on sm_107a."""
    _without_sm107a_builds(monkeypatch)
    host = _Host(monkeypatch, "sm_107a")
    assert "sm_107a" not in cake_jit.stage_arches("fwd_h128")
    inp = _host_inputs(8, 64, 16, heads)
    missing = r"need the build 'fwd_h128' .* for sm_107a"
    zeros = torch.zeros(8, heads, D_LATENT, dtype=torch.bfloat16)
    lse = torch.zeros(8, heads)
    with pytest.raises(NotImplementedError, match=missing):
        cake_backend.forward(*_args(inp))
    with pytest.raises(NotImplementedError, match=missing):
        cake_backend.backward(*_args(inp), zeros, zeros, lse, inp.dout)
    leaves = [t.clone().requires_grad_() for t in _args(inp)[:4]]
    with pytest.raises(NotImplementedError, match=missing):
        cake_backend.cake_dsa_sparse_attention_det(*leaves, inp.indices)
    with pytest.raises(NotImplementedError, match=missing):
        cake_backend.prepare_dsa_train(*_args(inp), dout=inp.dout)
    with pytest.raises(NotImplementedError, match=missing):
        cake_backend.dsa_train_workspace_size(8, 64, 16, num_heads=heads)
    assert not host.launches
    cake_backend.forward(*_args(_host_inputs(8, 64, 16, NUM_HEADS)))
    assert host.stages() == ["fwd"]
    with monkeypatch.context() as mp:
        served = _Host(mp, "sm_100a")
        cake_backend.forward(*_args(inp))
        assert served.stages() == ["fwd_h128"]


def test_more_heads_need_a_head_count_arch():
    """``HEAD_COUNT_ARCHES`` (sm_100a, sm_103a, sm_107a: every supported architecture) serve 96 and 128 heads;
    another architecture, or no supported device (``None``), is refused with ``NotImplementedError`` naming them, and
    64 heads are never refused by this rule."""
    assert cake_backend.HEAD_COUNT_ARCHES == HEAD_COUNT_ARCHES
    assert set(HEAD_COUNT_ARCHES) == set(SUPPORTED_COMPUTE_CAPABILITIES.values())
    for heads in (64, 96, 128):
        for arch in HEAD_COUNT_ARCHES:
            cake_backend._check_head_arch(heads, arch)
        for arch in ("sm_90a", "sm_120a", None):
            if heads == NUM_HEADS:
                cake_backend._check_head_arch(heads, arch)
                continue
            with pytest.raises(
                NotImplementedError, match="serves 64 query heads only"
            ) as err:
                cake_backend._check_head_arch(heads, arch)
            assert "'sm_107a'" in str(err.value), str(err.value)


@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_missing_head_count_builds(monkeypatch, arch):
    """Without the head-count builds in the registry a 96-head call is refused with an error naming the missing
    build; without only the pass build the backward plans one pass and refuses ``key_passes > 1``."""
    with monkeypatch.context() as mp:
        _Host(mp, arch, strip=tuple(HEAD_COUNT_STAGES.values()))
        inp = _host_inputs(8, 64, 16, 96)
        with pytest.raises(NotImplementedError, match="fwd_h128"):
            cake_backend.forward(*_args(inp))
        with pytest.raises(NotImplementedError, match="fwd_h128"):
            cake_backend.dsa_train_workspace_size(8, 64, 16, num_heads=96)
    with monkeypatch.context() as mp:
        _Host(mp, arch, strip=("bwd_redo_hw",))
        inp = _host_inputs(8, 64, 16, 96)
        cake_backend.forward(*_args(inp))
        with pytest.raises(NotImplementedError, match="bwd_redo_hw"):
            cake_backend.prepare_dsa_train(*_args(inp), dout=inp.dout)
    with monkeypatch.context() as mp:
        _Host(mp, arch, strip=("bwd_main_pass_hw",))
        inp = _host_inputs(8, 64, 16, 96)
        runner = cake_backend.prepare_dsa_train(*_args(inp), dout=inp.dout)
        assert runner.key_passes == 1
        with pytest.raises(NotImplementedError, match="key_passes > 1"):
            cake_backend.prepare_dsa_train(*_args(inp), dout=inp.dout, key_passes=2)


def _validate(q_heads, *, rope_heads=None, dout_heads=None):
    inp = _host_inputs(8, 16, 5, q_heads)
    q_rope = (
        inp.q_rope
        if rope_heads is None
        else torch.zeros(8, rope_heads, D_ROPE, dtype=torch.bfloat16)
    )
    dout = (
        None
        if dout_heads is None
        else torch.zeros(8, dout_heads, D_LATENT, dtype=torch.bfloat16)
    )
    return cake_backend.validate_dsa_train_inputs(
        inp.q_latent, q_rope, inp.kv_latent, inp.k_rope, inp.indices, dout=dout
    )


@pytest.mark.parametrize("heads", (64, 96, 128))
def test_validate_accepts_the_supported_head_counts(heads):
    """The RoPE form validates 64, 96 and 128 heads on the host (the architecture rule needs the device), and
    ``num_query_heads`` reads ``H``; the NoPE form keeps 64 heads and names the RoPE form for 96 and 128."""
    assert tuple(_validate(heads, dout_heads=heads)) == (8, 16, 5)
    assert cake_backend.num_query_heads(torch.zeros(8, heads, D_LATENT)) == heads
    q = torch.zeros(8, heads, D_LATENT, dtype=torch.bfloat16)
    kv = torch.zeros(16, D_LATENT, dtype=torch.bfloat16)
    idx = torch.zeros(8, 5, dtype=torch.int32)
    if heads == NUM_HEADS:
        assert tuple(cake_backend.validate_dsa_nope_inputs(q, kv, idx)) == (8, 16, 5)
    else:
        with pytest.raises(ValueError, match="NoPE program serves 64 query heads only"):
            cake_backend.validate_dsa_nope_inputs(q, kv, idx)


@pytest.mark.parametrize("heads", (1, 32, 63, 65, 80, 160, 192))
def test_validate_rejects_other_head_counts(heads):
    with pytest.raises(ValueError, match=r"H in \(64, 96, 128\)"):
        _validate(heads)


@pytest.mark.parametrize(
    "q_heads, rope_heads, dout_heads",
    [(96, 64, None), (64, 96, None), (96, 128, None), (96, 96, 64), (128, 128, 96)],
)
def test_validate_rejects_mismatched_head_counts(q_heads, rope_heads, dout_heads):
    with pytest.raises(ValueError):
        _validate(q_heads, rope_heads=rope_heads, dout_heads=dout_heads)


@pytest.mark.parametrize("heads", (96, 128))
@pytest.mark.parametrize("arch", HEAD_COUNT_ARCHES)
def test_zero_query_rows_return_empty_outputs_without_launching(
    monkeypatch, arch, heads
):
    """A call without query rows returns ``[0, H, *]`` outputs and zero key gradients without planning or
    launching."""
    host = _Host(monkeypatch, arch)
    inp = _host_inputs(0, 64, 16, heads)
    out, lse, o_lo = cake_backend.forward(*_args(inp))
    assert tuple(out.shape) == (0, heads, D_LATENT)
    assert tuple(lse.shape) == (0, heads)
    assert tuple(o_lo.shape) == (0, heads, D_LATENT)
    grads = cake_backend.backward(*_args(inp), out, o_lo, lse, inp.dout)
    assert tuple(grads[0].shape) == (0, heads, D_LATENT)
    assert tuple(grads[1].shape) == (0, heads, D_ROPE)
    assert not bool(grads[2].any()) and not bool(grads[3].any())
    assert not host.launches


# ---------------------------------------------------------------------------
# Device tests (96 and 128 heads on sm_100a / sm_103a / sm_107a)
# ---------------------------------------------------------------------------


def _device_supported() -> bool:
    return torch.cuda.is_available() and (
        torch.cuda.get_device_capability(0) in SUPPORTED_COMPUTE_CAPABILITIES
    )


def _require_heads(heads: int, *, backward: bool = True) -> None:
    """A device whose architecture serves ``heads`` query heads (skip otherwise); on ``HEAD_COUNT_ARCHES`` the
    registry must carry the head-count builds (a missing build fails the test instead of skipping it)."""
    if not _device_supported():
        pytest.skip("requires a compute capability 10.0 / 10.3 / 10.7 device")
    device = torch.device("cuda")
    if not cake_backend.generated_program_available(device, backward=backward):
        pytest.skip("generated DSA training program not registered for this device")
    arch = cake_backend.arch_for(device)
    if heads != NUM_HEADS and arch not in HEAD_COUNT_ARCHES:
        pytest.skip("96 and 128 query heads ship on sm_100a / sm_103a / sm_107a")
    cake_backend.head_count_stages(heads, arch, backward=backward)


def _globals(runner) -> list[int]:
    return [int(x) for x in runner.tensors["det_globals"].view(torch.int32).tolist()]


def _rope_outputs(forward=None, grads=None, **more) -> dict:
    found = {}
    if forward is not None:
        found.update(zip(("out", "lse", "o_lo"), forward, strict=True))
    if grads is not None:
        names = ("dq_latent", "dq_rope", "dkv_latent", "dk_rope")
        found.update((n, g) for n, g in zip(names, grads, strict=True) if g is not None)
    found.update(more)
    return found


def _some_invalid(inp) -> torch.Tensor:
    """The draw's global rows with ``-1`` and ``>= S`` slots anywhere, a run of ``-1`` and rows without a valid slot."""
    S = inp.total_k
    idx = inp.idx_global.clone()
    idx[::4, ::5] = -1
    idx[1::4, 3::7] = S + 5
    idx[2::4, 64:192] = -1
    idx[3::16] = -1
    return idx


@pytest.mark.parametrize("validity", ("all", "some"))
@pytest.mark.parametrize("heads", (96, 128))
def test_naive_tier_heads(heads, validity, record_property):
    """``out``, ``lse``, ``o_lo``, ``dq`` and the key gradients at ``heads`` query heads, scale ``192**-0.5``, top-k
    2048, judged against the FP64 oracle at the naive BF16 tier on every draw: the forward, and the backward with
    fresh BF16 key gradients and with the caller's ``dkv_acc``, each over 1 and 2 forced key passes."""
    _require_heads(heads)

    def case(s, j):
        inp = make_inputs([256], [4096], seed=s, topk=TOPK, heads=heads)
        idx = inp.idx_global if validity == "all" else _some_invalid(inp)
        args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, idx)
        fwd = cake_backend.forward(*args, softmax_scale=SCALE)
        out, lse, o_lo = fwd
        bwd = args + (out, o_lo, lse, inp.dout)
        runs = {"forward": _rope_outputs(fwd)}
        for p in (1, 2):
            grads = cake_backend.backward(*bwd, softmax_scale=SCALE, key_passes=p)
            runs[f"{p} pass"] = _rope_outputs(grads=grads)
            acc = torch.zeros(inp.total_k, D_QK, device="cuda")
            grads = cake_backend.backward(
                *bwd, softmax_scale=SCALE, key_passes=p, dkv_acc=acc
            )
            assert grads[2] is None and grads[3] is None
            runs[f"{p} pass dkv_acc"] = _rope_outputs(
                grads=grads, dkv_acc=nv.Acc(before=torch.zeros_like(acc), after=acc)
            )
        torch.cuda.synchronize()
        return nv.judged(nv.rope_problem(inp, indices=idx, scale=SCALE), runs)

    nv.judge_draws(
        record_property, case, seed=SEED + heads + (7 if validity == "some" else 0)
    )


@pytest.mark.parametrize(
    "rope_scale", (64.0, 1 / 64), ids=("rope_heavy", "latent_heavy")
)
@pytest.mark.parametrize("heads", (96, 128))
def test_naive_tier_heads_one_part_heavy(heads, rope_scale, record_property):
    """The shared-grid row bound and grid give both parts the grid of the larger bound: ``q_rope`` scaled by
    ``rope_scale`` and ``k_rope`` by its inverse (the logits unchanged, the rope gradients and bound terms 64x up or
    down), so the rope part's bound sits far above or below the latent part's.  The forward, the backward with fresh
    BF16 key gradients and with the caller's ``dkv_acc`` meet the naive BF16 tier against the FP64 oracle on every
    draw."""
    _require_heads(heads)

    def case(s, j):
        inp = make_inputs([256], [4096], seed=s, topk=TOPK, heads=heads)
        q_rope = (inp.q_rope.float() * rope_scale).bfloat16()
        k_rope = (inp.k_rope.float() / rope_scale).bfloat16()
        idx = inp.idx_global
        args = (inp.q_latent, q_rope, inp.kv_latent, k_rope, idx)
        fwd = cake_backend.forward(*args, softmax_scale=SCALE)
        out, lse, o_lo = fwd
        bwd = args + (out, o_lo, lse, inp.dout)
        runs = {"forward": _rope_outputs(fwd)}
        grads = cake_backend.backward(*bwd, softmax_scale=SCALE)
        runs["fresh"] = _rope_outputs(grads=grads)
        acc = torch.zeros(inp.total_k, D_QK, device="cuda")
        grads = cake_backend.backward(*bwd, softmax_scale=SCALE, dkv_acc=acc)
        runs["dkv_acc"] = _rope_outputs(
            grads=grads, dkv_acc=nv.Acc(before=torch.zeros_like(acc), after=acc)
        )
        torch.cuda.synchronize()
        problem = nv.Problem(
            q_latent=inp.q_latent, q_rope=q_rope, kv_latent=inp.kv_latent, k_rope=k_rope,
            indices=idx, dout=inp.dout, scale=SCALE,
        )  # fmt: skip
        return nv.judged(problem, runs)

    nv.judge_draws(
        record_property, case, seed=SEED + heads + (11 if rope_scale > 1 else 13)
    )


@pytest.mark.parametrize("heads", (96, 128))
def test_heads_repeat_bit_for_bit(heads):
    """Above 64 heads every output repeats bit for bit: five autograd steps (fresh leaves), five eager backwards
    over a fresh forward (``o_lo_scratch`` alternating), and the dK / dV of 2 and 3 key passes (one integer sum;
    dQ is summed through the FP32 partial between passes and follows the pass count) -- and of 1 pass where it runs
    the head-window main build (sm_107a); on sm_100a / sm_103a one pass runs the backward pair, whose dK / dV
    integers are its own (one contribution over all heads per pair), and repeats against itself."""
    _require_heads(heads)
    pair = cake_backend.pair_stages(cake_backend.arch_for(torch.device("cuda")))
    inp = make_inputs([300, 212], [1500, 700], seed=SEED + 1, topk=256, heads=heads)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
    seen = None
    for _ in range(REPEATS):
        leaves = [t.detach().clone().requires_grad_(True) for t in args[:4]]
        out = cake_backend.cake_dsa_sparse_attention_det(
            *leaves, inp.idx_global, topk_length=inp.topk_length, softmax_scale=SCALE
        )
        out.backward(inp.dout)
        got = [out.detach()] + [leaf.grad for leaf in leaves]
        if seen is None:
            seen = got
            assert float(got[3].float().abs().sum()) > 0
        else:
            for a, b in zip(got, seen, strict=True):
                assert _same_bits(a, b)
    first = None
    for i in range(REPEATS):
        out, lse, o_lo = cake_backend.forward(
            *args, topk_length=inp.topk_length, softmax_scale=SCALE
        )
        assert _same_bits(out, seen[0])
        grads = cake_backend.backward(
            *args, out, o_lo, lse, inp.dout, topk_length=inp.topk_length,
            softmax_scale=SCALE, o_lo_scratch=bool(i % 2),
        )  # fmt: skip
        if first is None:
            first = grads
            for a, b in zip(grads, seen[1:], strict=True):
                assert _same_bits(a, b)
        for a, b in zip(grads, first, strict=True):
            assert _same_bits(a, b)
    out, lse, o_lo = cake_backend.forward(
        *args, topk_length=inp.topk_length, softmax_scale=SCALE
    )
    # dK / dV of the pass builds: those of one pass unless one pass runs the pair, else those of two passes
    want = None if pair else first
    for p in (2, 3):
        grads = cake_backend.backward(
            *args, out, o_lo, lse, inp.dout, topk_length=inp.topk_length,
            softmax_scale=SCALE, key_passes=p,
        )  # fmt: skip
        if want is None:
            want = grads
        assert _same_bits(grads[2], want[2]) and _same_bits(grads[3], want[3]), p


@pytest.mark.parametrize("heads", (96, 128))
def test_heads_runner_repeats_and_graph_replays_bit_for_bit(heads):
    """A prepared runner above 64 heads (``fwd_h128`` and the head-count backward) gives the same bits on every
    step, eagerly and replayed from a CUDA graph that captures forward and backward together; the step's bits are
    those of the eager entries."""
    _require_heads(heads)
    inp = make_inputs([256], [2048], seed=SEED + 2, topk=512, heads=heads)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
    runner = cake_backend.prepare_dsa_train(
        *args,
        topk_length=inp.topk_length,
        dout=inp.dout,
        o_lo_scratch=True,
        softmax_scale=SCALE,
    )
    assert runner.forward_stages == ("fwd_h128",) and runner.num_heads == heads
    first = [t.clone() for t in runner.step()]
    out, lse, o_lo = cake_backend.forward(
        *args, topk_length=inp.topk_length, softmax_scale=SCALE
    )
    eager = cake_backend.backward(
        *args,
        out,
        o_lo,
        lse,
        inp.dout,
        topk_length=inp.topk_length,
        softmax_scale=SCALE,
    )
    for a, b in zip(eager, first, strict=True):
        assert _same_bits(a, b)
    for _ in range(REPEATS - 1):
        for a, b in zip(runner.step(), first, strict=True):
            assert _same_bits(a, b)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        runner.step()
        with torch.cuda.graph(graph, stream=stream):
            runner.step()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(REPEATS):
        graph.replay()
        torch.cuda.synchronize()
        grads = tuple(
            runner.tensors[n] for n in ("dq_latent", "dq_rope", "dkv_latent", "dk_rope")
        )
        for a, b in zip(grads, first, strict=True):
            assert _same_bits(a, b)


@pytest.mark.parametrize("heads", (96, 128))
def test_heads_forward_bits_do_not_depend_on_its_grid(monkeypatch, heads):
    """``fwd_h128`` runs the tokens of a persistent grid in a fixed per-token order: one cluster per token and a
    single cluster give the bits of the shipped grid (``2 * min(T, SMs // 2)`` CTAs)."""
    _require_heads(heads, backward=False)
    inp = make_inputs([300], [2048], seed=SEED + 3, topk=512, heads=heads)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
    T = inp.total_q

    def run():
        monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
        return cake_backend.forward(
            *args, topk_length=inp.topk_length, softmax_scale=SCALE
        )

    want = run()
    for grid in ((2 * T, 1, 1), (2, 1, 1)):
        monkeypatch.setattr(
            cake_backend, "single_pass_grid", lambda t, sms, grid=grid: grid
        )
        for a, b in zip(run(), want, strict=True):
            assert _same_bits(a, b), grid


@pytest.mark.parametrize("heads", (96, 128))
def test_heads_forced_redo_repeats_over_both_redo_grids(monkeypatch, heads):
    """With the grid 24 bits finer than the bound needs (``GRID_SHIFT = 24``, ``MIN_BUMP = 25``, not a shipped
    configuration: its accuracy is not judged) most rows overflow and the head-window redo recomputes them over both
    windows: no row is left flagged or non-finite, five steps give the same bits, and the redo's persistent grid
    gives the bits of a redo with a CTA per work item.  On sm_100a / sm_103a the main stage is the backward pair
    (top-k 256, one pass), so its rows are flagged by the pair's counters and redone by the head-window redo."""
    _require_heads(heads)
    pair = cake_backend.pair_stages(cake_backend.arch_for(torch.device("cuda")))
    inp = make_inputs([256], [1024], seed=SEED + 4, topk=256, heads=heads)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
    T = inp.total_q
    monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
    monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)

    def run():
        runner = cake_backend.prepare_dsa_train(
            *args,
            topk_length=inp.topk_length,
            dout=inp.dout,
            dkv_fp32=True,
            softmax_scale=SCALE,
        )
        runner.forward()
        return runner, [t.clone() for t in runner.backward()]

    runner, first = run()
    assert ("bwd_pair_main" in runner.launches) == pair
    assert ("bwd_main_hw" in runner.launches) != pair
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert tuple(runner.launches["bwd_redo_hw"].grid) == (min(2 * T, sms), 1, 1)
    words = _globals(runner)
    print("FORCED_REDO heads", heads, "flagged", words[cake_backend.REDO_WORD])
    assert words[cake_backend.REDO_WORD] > inp.total_k // 4
    assert words[cake_backend.NONFINITE_WORD] == 0
    assert all(torch.isfinite(t.float()).all() for t in first)
    for _ in range(REPEATS - 1):
        runner.forward()
        for a, b in zip(runner.backward(), first, strict=True):
            assert _same_bits(a, b)
    grids = dict(cake_backend.PERSISTENT_GRIDS)
    grids["bwd_redo_hw"] = lambda num_queries, num_kv, sm_count: 2 * num_queries
    monkeypatch.setattr(cake_backend, "PERSISTENT_GRIDS", grids)
    per_item, got = run()
    assert tuple(per_item.launches["bwd_redo_hw"].grid) == (2 * T, 1, 1)
    for a, b in zip(got, first, strict=True):
        assert _same_bits(a, b)
    if pair:
        # the pair over three token chunks (a dS cap of 100 tokens: 86, 86, 84) flags the same rows and gives the
        # same bits
        monkeypatch.setattr(cake_backend, "PAIR_DS_CAP_BYTES", 100 * 2 * heads * 256)
        chunked, got = run()
        assert ("bwd_pair_main", 2) in chunked.launches
        assert ("bwd_pair_main", 3) not in chunked.launches
        assert (
            _globals(chunked)[cake_backend.REDO_WORD] == words[cake_backend.REDO_WORD]
        )
        for a, b in zip(got, first, strict=True):
            assert _same_bits(a, b)


@pytest.mark.parametrize("heads", (96, 128))
def test_heads_pair_chunks_give_the_bits_of_one_chunk(monkeypatch, heads):
    """On sm_100a / sm_103a the backward pair over several token chunks (a dS cap of 100 tokens: 512 tokens in chunks
    of 86, the last 82, from index rows of row stride ``topk + 3`` starting 5 elements into their buffer) gives the
    bits of one chunk: dQ and dK / dV of the eager backward, and dQ and the ``dkv_acc`` accumulation of a prepared
    runner."""
    _require_heads(heads)
    if not cake_backend.pair_stages(cake_backend.arch_for(torch.device("cuda"))):
        pytest.skip("the backward pair ships on sm_100a / sm_103a")
    topk = 256
    inp = make_inputs([300, 212], [1500, 700], seed=SEED + 5, topk=topk, heads=heads)
    T, S = inp.total_q, inp.total_k
    buf = torch.full((T * (topk + 3) + 5,), -1, dtype=torch.int32, device="cuda")
    idx = buf[5:].as_strided((T, topk), (topk + 3, 1)).copy_(inp.idx_global)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, idx)
    out, lse, o_lo = cake_backend.forward(
        *args, topk_length=inp.topk_length, softmax_scale=SCALE
    )

    def run():
        monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
        grads = cake_backend.backward(
            *args, out, o_lo, lse, inp.dout, topk_length=inp.topk_length,
            softmax_scale=SCALE,
        )  # fmt: skip
        acc = torch.zeros(S, D_QK, device="cuda")
        runner = cake_backend.prepare_dsa_train(
            *args,
            topk_length=inp.topk_length,
            dout=inp.dout,
            dkv_acc=acc,
            softmax_scale=SCALE,
        )
        runner.step()
        torch.cuda.synchronize()
        t = runner.tensors
        return runner, [*grads, acc, t["dq_latent"].clone(), t["dq_rope"].clone()]

    one, want = run()
    assert "bwd_pair_main" in one.launches
    assert float(want[3].float().abs().sum()) > 0
    monkeypatch.setattr(cake_backend, "PAIR_DS_CAP_BYTES", 100 * 2 * heads * topk)
    chunks = cake_backend.pair_token_chunks(T, heads, topk)
    assert [hi - lo for lo, hi in chunks] == [86] * 5 + [82]
    many, got = run()
    assert ("bwd_pair_dq", len(chunks) - 1) in many.launches
    assert "bwd_pair_main" not in many.launches
    assert tuple(many.tensors["ds"].shape) == (86, heads, topk)
    for a, b in zip(got, want, strict=True):
        assert _same_bits(a, b)


@pytest.mark.parametrize("heads", (96, 128))
def test_sm107a_device_plans_the_head_count_builds(heads):
    """On an sm_107a device a call over 96 or 128 heads binds the head-count builds on the device's SM count: the
    single-pass forward on ``2 * min(T, SMs // 2)`` CTAs, the heads delta one CTA per token, the head-window main one
    CTA per item (``2 T``) and the redo ``min(2 T, SMs)`` CTAs, both walking the items down from ``2 T - 1`` (one key
    pass), ``num_heads = H`` and ``wsel = -1``; its steps repeat bit for bit."""
    if (
        not _device_supported()
        or cake_backend.arch_for(torch.device("cuda")) != "sm_107a"
    ):
        pytest.skip("requires an sm_107a device")
    _require_heads(heads)
    inp = make_inputs([300], [2048], seed=SEED + 5, topk=512, heads=heads)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
    T = inp.total_q
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    runner = cake_backend.prepare_dsa_train(
        *args, topk_length=inp.topk_length, dout=inp.dout, softmax_scale=SCALE
    )
    assert runner.forward_stages == ("fwd_h128",) and runner.key_passes == 1
    grids = {k: tuple(v.grid) for k, v in runner.launches.items()}
    assert grids["fwd_h128"] == (2 * min(T, sms // 2), 1, 1)
    assert grids["bwd_delta_heads"] == (T, 1, 1)
    assert grids["bwd_main_hw"] == (2 * T, 1, 1)
    assert grids["bwd_redo_hw"] == (min(2 * T, sms), 1, 1)
    for stage in ("bwd_main_hw", "bwd_redo_hw"):
        values = runner.launches[stage].values
        assert (values["token_base"], values["token_step"]) == (2 * T - 1, -1), stage
        assert values["num_heads"] == heads and values["wsel"] == -1, stage
    first = [t.clone() for t in runner.step()]
    for _ in range(REPEATS - 1):
        for a, b in zip(runner.step(), first, strict=True):
            assert _same_bits(a, b)


@pytest.mark.parametrize("heads", (96, 128))
def test_sm107a_fused_sdp_gives_the_bits_of_the_head_window_main(monkeypatch, heads):
    """On an sm_107a device the fused S / dP head-window main build (the threshold lowered to the call's ``T``) gives
    the bits of ``bwd_main_hw`` (the threshold one token above): dQ and the fresh BF16 key gradients, the FP32 key
    gradients and the caller's ``dkv_acc``, over index rows with invalid slots; its outputs repeat bit for bit.  The
    prepared runner binds it in place of ``bwd_main_hw``: one CTA per item (``2 T``), the items walked down from
    ``2 T - 1``, ``num_heads = H`` and ``wsel = -1``."""
    if (
        not _device_supported()
        or cake_backend.arch_for(torch.device("cuda")) != "sm_107a"
    ):
        pytest.skip("requires an sm_107a device")
    _require_heads(heads)
    inp = make_inputs([256], [4096], seed=SEED + 6, topk=TOPK, heads=heads)
    idx = _some_invalid(inp)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, idx)
    T = inp.total_q
    out, lse, o_lo = cake_backend.forward(*args, softmax_scale=SCALE)
    bwd = args + (out, o_lo, lse, inp.dout)

    def run(min_queries):
        monkeypatch.setattr(cake_backend, "FUSED_SDP_MIN_QUERIES", min_queries)
        monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
        got = list(cake_backend.backward(*bwd, softmax_scale=SCALE))
        got += cake_backend.backward(*bwd, softmax_scale=SCALE, dkv_fp32=True)
        acc = torch.zeros(inp.total_k, D_QK, device="cuda")
        grads = cake_backend.backward(*bwd, softmax_scale=SCALE, dkv_acc=acc)
        got += [g for g in grads if g is not None] + [acc]
        runner = cake_backend.prepare_dsa_train(
            *args, dout=inp.dout, softmax_scale=SCALE
        )
        torch.cuda.synchronize()
        return got, runner

    fused, runner = run(T)
    assert FUSED in runner.backward_order and "bwd_main_hw" not in runner.backward_order
    launch = runner.launches[FUSED]
    assert tuple(launch.grid) == (2 * T, 1, 1)
    assert (launch.values["token_base"], launch.values["token_step"]) == (2 * T - 1, -1)
    assert launch.values["num_heads"] == heads and launch.values["wsel"] == -1
    assert float(fused[3].float().abs().sum()) > 0
    plain, runner = run(T + 1)
    assert "bwd_main_hw" in runner.backward_order and FUSED not in runner.backward_order
    for i, (a, b) in enumerate(zip(fused, plain, strict=True)):
        assert _same_bits(a, b), i
    for _ in range(2):
        again, _ = run(T)
        for i, (a, b) in enumerate(zip(again, fused, strict=True)):
            assert _same_bits(a, b), i


def test_sm107a_device_plans_the_fused_sdp_build_from_the_threshold():
    """On an sm_107a device a 128-head call of ``FUSED_SDP_MIN_QUERIES`` query tokens (one document of at least 4,096
    keys) binds the fused S / dP build in place of ``bwd_main_hw`` on its ``2 T`` CTAs, and its steps repeat bit for
    bit; one token fewer binds ``bwd_main_hw``."""
    if (
        not _device_supported()
        or cake_backend.arch_for(torch.device("cuda")) != "sm_107a"
    ):
        pytest.skip("requires an sm_107a device")
    _require_heads(128)
    t0 = cake_backend.FUSED_SDP_MIN_QUERIES
    S = max(4096, t0)  # one document: a query row needs at least as many keys
    for T, main in ((t0, FUSED), (t0 - 1, "bwd_main_hw")):
        inp = make_inputs([T], [S], seed=SEED + 7, topk=512, heads=128)
        args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
        runner = cake_backend.prepare_dsa_train(
            *args, topk_length=inp.topk_length, dout=inp.dout, softmax_scale=SCALE
        )
        assert runner.key_passes == 1 and main in runner.backward_order, T
        assert tuple(runner.launches[main].grid) == (2 * T, 1, 1)
        first = [t.clone() for t in runner.step()]
        for _ in range(REPEATS - 1):
            for a, b in zip(runner.step(), first, strict=True):
                assert _same_bits(a, b)
