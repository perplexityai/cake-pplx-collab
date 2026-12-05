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

Backend suite of the non-deterministic ragged BF16 MoE grouped GEMM package
(``cake_pplx._backends.cake_moe_grouped_gemm_nondet_train``).

The forward pass, the data gradient and the 256-wide k tile's weight gradient
run copies of the deterministic package's programs; the 512-wide k tile's weight
gradient finishes its split tail in the same launch, summing the units' fp32 slots
in slot order.
Every output a GPU test checks is judged over ``cake_naive.DRAWS`` independent
inputs against the naive BF16 tier (``tests/cake/test_helpers/cake_moe_judge.py``):
its error against the per-group float64 product, in the L2 and the max norm,
median and largest over the draws, at most ``NEAR_TIE`` times torch's BF16
matmul's, with no tolerance.  Every repeated launch on the same inputs (the
output refilled, the split-tail slots poisoned with garbage bytes) must give the
first launch's bits; the split tail's tickets are checked at rest (zero) after
the launches.
Only this package is imported (through ``cake_package``), so the suite also runs
against a vendored copy of it.

``cake_moe_grouped_gemm_nondet`` launches the forward after autograd saved its inputs, so the
early stop of a non-reentrant checkpoint skips the recomputed GEMM when nothing
after it saves a tensor.  The autograd tests count the forward launches (a
pass-through on ``cake_autograd._fwd_op``) and, where the torch profiler records
kernels, the CUDA kernels of checkpointed steps; the control arm is a direct
``CakeMoEGroupedGemmNondetFunction.apply``, which launches inside ``forward``.
"""

import collections
import contextlib
import functools
import math

import pytest
import torch
import torch.utils.checkpoint

from tests.cake.test_helpers.cake_moe_judge import judge_draws, raise_misses
from tests.cake.test_helpers.cake_naive import DRAWS, draw_seed
from tests.cake.test_helpers.cake_package import cake_package

# Backend suite: the package is named through ``cake_package`` only; nothing
# else of ``cake_pplx`` is imported here.  The facade and the numerical-mode
# checks live in ``test_cake_moe_grouped_gemm_nondet_train_api.py``, the comparisons with
# the deterministic package (its routes and bits) in
# ``test_cake_moe_grouped_gemm_nondet_train_reproducibility.py``.
PACKAGE = "cake_moe_grouped_gemm_nondet_train"
pkg = cake_package(PACKAGE)
cb = cake_package(PACKAGE, "cake_backend")
cake_jit = cake_package(PACKAGE, "cake_jit")
cake_autograd = cake_package(PACKAGE, "cake_autograd")
SUPPORTED_COMPUTE_CAPABILITIES = cb.SUPPORTED_COMPUTE_CAPABILITIES
HOST_PLAN_CONSTANTS = cake_jit.HOST_PLAN_CONSTANTS


def _unposted(stages):
    """``stages`` (a launch's) with each posted wide twin (``wide_posted_stages``) named by the
    stage it is the twin of: the stage the selection rules pick, in whose place the host binds
    the twin for a long reduction (the twin gives its bits; ``cake_backend.wide_posted_stage``)."""
    of = {
        twin: stage
        for table in HOST_PLAN_CONSTANTS["wide_posted_stages"].values()
        for stage, twin in table.items()
    }
    return tuple(of.get(stage, stage) for stage in stages)


PROGRAMS = cake_jit.PROGRAMS
ROUTES = cake_jit.ROUTES

# Short names of the package's entry points.
prepare_fwd = cb.cake_moe_grouped_gemm_nondet_train_prepare_forward
prepare_dgrad = cb.cake_moe_grouped_gemm_nondet_train_prepare_dgrad
prepare_wgrad = cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad

# Launches per draw of an accuracy case of the weight gradient: the first is judged
# against the naive tier, and every later one must give its bits.
REPEATS = 4
GARBAGE_BYTE = 0x5A
SENTINEL_WORD = 0x5A5A5A5A  # int32 fill of kept workspaces a launch must not touch
DTYPE_NAMES = {torch.bfloat16: "bfloat16", torch.float32: "float32"}
# The SM counts of the parts of each architecture (B200 / B300: 148, GB300: 160,
# R200: 212 / 216); the CPU plan checks run at each.
SM_COUNTS = {"sm_100a": (148, 160), "sm_103a": (148, 160), "sm_107a": (212, 216)}
ARCH_SM_COUNTS = [(arch, sms) for arch, counts in SM_COUNTS.items() for sms in counts]
# ~1 s at 2 GHz: a kernel resident on another stream for the whole of the
# concurrent-stream test.
RESIDENT_SLEEP_CYCLES = 2_000_000_000

# Group size lists: an empty group, a one-row group, sizes that are not tile
# multiples, and a long-reduction case that can select the 512 k tile.
RAGGED_E4 = [300, 0, 1, 700]
RAGGED_E6 = [1, 257, 511, 4099, 0, 33]
TINY_E5 = [1, 2, 3, 0, 4]
LONG_E3 = [6145, 0, 12289]
# Groups shorter than one 64-row k-step (the race repro shape).
SMALL_E512 = [32] * 512
SMALL_GROUP_LAUNCHES = 200
# Short groups beside long ones: with the 512-wide k tile forced, the split tail
# mixes the tiles of one-k-step groups and of long groups.
MIXED_E128 = [32] * 120 + [40000] * 8
# More than every architecture's k512_min_rows_per_group (and k256_tail_min_rows)
# rows per group on average, with an empty group: the 512-wide k tile.
K512_E3 = [16400, 0, 16666]
# The group counts every op is checked at (#5678: E in {1, 4, 8, 16, 32}), ragged
# with an empty and a one-row group from E = 4, averaging k512_min_rows_per_group.
# At (N, K) = GROUP_SHAPE the weight gradient of at least one group count splits
# its ordered one-launch tail at every SM count of SM_COUNTS
# (test_group_count_sweep_splits_the_tail_at_every_sm_count).
GROUP_COUNTS = (1, 4, 8, 16, 32)
GROUP_ROWS = 4096
GROUP_SHAPE = (1024, 1024)
# Two weight-gradient shapes (N, K) over K512_E3 whose ordered one-launch tails split,
# the second needing strictly more tail slots and tickets than the first at every SM
# count of SM_COUNTS (test_changed_shapes_grow_the_tail_at_every_sm_count).
CHANGED_SHAPES = ((7168, 1024), (4864, 1536))
# The 256-wide k tile's wave-synchronised weight gradient (``main_wave`` where
# ``wave_sync_archs[256]`` lists the architecture, sm_100a / sm_103a; ``main``
# elsewhere): average rows below k512_min_rows_per_group, K >= wave_sync_min_k.
K256_WAVE_SIZES = [2048, 2048] + [
    512
] * 6  # 896 rows per group: below the small-M class (wgrad_small_m)
K256_WAVE_SHAPE = (4096, 4096)  # (N, K)
ROW_PAD = 256  # extra columns of the wider tensors row-padded operands are cut from
# extra columns of a row pitch no build takes: (cols + 4) BF16 elements, not a multiple of 16
# bytes for the multiples of 64 columns the weight gradient takes
PITCH_OFF_16 = 4
# Two ragged groups of at least every architecture's ``dgrad_evict_first_min_rows``
# rows on average: with ``K >= dgrad_evict_first_min_k`` (and ``N`` over
# ``dgrad_evict_first_skip_max_n``) the data gradient takes the
# evict-first twin of its wide tile on the architectures of ``dgrad_evict_first_archs``
# (sm_100a: the domain-scheduled twin; sm_107a: the A-collector twin).
EVICT_FIRST_E2 = [16390, 16500]
# The MoE expert rows of the deterministic package's measured thresholds.
EXPERT_ROWS = 131072
EXPERT_GROUPS = (4, 8, 16, 32)
# The #5678 weight-gradient rows (the benchmark rows of the 512-wide k tile's routes):
# (label, sizes, (N, K)).
BENCH_PROJ = {"gate_up": (4096, 6144), "down": (6144, 2048)}
BENCH_WGRAD_ROWS = (
    ("e4_m112576_balanced", [28128, 28128, 28128, 28192]),
    ("e4_m112576_skewed", [45024, 33760, 22528, 11264]),
    ("e4_m112576_one_empty", [56288, 33760, 22528, 0]),
    ("e4_m136064_balanced", [34016] * 4),
    ("e4_m136064_skewed", [54432, 40832, 27200, 13600]),
    ("e4_m136064_one_empty", [68032, 40832, 27200, 0]),
    ("e8_m131072_balanced", [16384] * 8),
    ("e16_m131072_balanced", [8192] * 16),
    ("e32_m131072_balanced", [4096] * 32),
)


def _aligned_balanced(sum_m, e):
    """The #5678 harness's balanced split of ``sum_m`` rows over ``e`` groups: ``e - 1``
    groups of ``(sum_m // e) // 32 * 32`` rows and the remainder in the last."""
    each = (sum_m // e) // 32 * 32
    return [each] * (e - 1) + [sum_m - each * (e - 1)]


# The #5678 customer rows the benchmark rows above do not cover: E1, and E8 / E16 / E32
# balanced, at both row sums of the E4 rows.
CUSTOMER_ROWS = tuple(
    (f"e{e}_m{sum_m}_balanced", _aligned_balanced(sum_m, e))
    for sum_m in (112576, 136064)
    for e in (1, 8, 16, 32)
)
# Every #5678 row the accuracy tests check: the benchmark rows and the customer rows.
ACCURACY_ROWS = BENCH_WGRAD_ROWS + CUSTOMER_ROWS
K512_FORMS = (
    "main",
    "main_wave",
    "main_halves",
    "main_wave_halves",
    "main_halves_k256t",
    cb.QUEUE_STAGE,
)


def _require_program(op, out_dtype=None):
    if not torch.cuda.is_available():
        pytest.skip("the ragged grouped GEMM programs require an SM100/SM103/SM107 GPU")
    device = torch.device("cuda", 0)
    arch = SUPPORTED_COMPUTE_CAPABILITIES.get(torch.cuda.get_device_capability(device))
    if arch is None:
        pytest.skip("the ragged grouped GEMM programs require an SM100/SM103/SM107 GPU")
    if not cb.generated_program_available(device, op, out_dtype):
        pytest.skip(
            f"no generated ragged grouped GEMM program for {op} registered for {arch}"
        )
    return device


def _arch(device):
    return SUPPORTED_COMPUTE_CAPABILITIES[torch.cuda.get_device_capability(device)]


def _evict_first(op, k, arch, sum_m, groups, c, n=None):
    """The evict-first rule of ``op``: ``dgrad_evict_first`` (with the dgrad reduction
    ``n``); ``fwd_lwh_ef`` or ``fwd_evict_first``."""
    if op == "dgrad":
        return cb.dgrad_evict_first(k, arch, sum_m, groups, c, n=n)
    return cb.fwd_lwh_ef(k, arch, c) or cb.fwd_evict_first(k, arch, c)


def _offs(sizes, device):
    return torch.tensor(sizes, dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )


def _inputs(sizes, n, k, device, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)
    sum_m = sum(sizes)
    x = torch.randn(sum_m, k, generator=gen, device=device, dtype=torch.float32)
    w = torch.randn(len(sizes), n, k, generator=gen, device=device, dtype=torch.float32)
    g = torch.randn(sum_m, n, generator=gen, device=device, dtype=torch.float32)
    x = (x / math.sqrt(k)).to(torch.bfloat16)
    w = (w / math.sqrt(k)).to(torch.bfloat16)
    g = g.to(torch.bfloat16)
    return x, w, g, _offs(sizes, device)


def _bounds(sizes):
    ends = [sum(sizes[: i + 1]) for i in range(len(sizes))]
    return list(zip([0] + ends[:-1], ends, strict=True))


# The output each op's launch writes, as the TIER lines name it.
OUT_NAMES = {"fwd": "Y", "dgrad": "dX", "wgrad": "dW"}


def _tile_k(name):
    """The k tile of weight-gradient route ``name``, a public route or its lead twin."""
    base = name.removesuffix(cake_jit.LEAD_SUFFIX)
    return 512 if base.endswith("_k512") else 256


def _det_copy(stage):
    """Whether ``stage`` (a stage name) is a deterministic copy (``cake_backend`` module
    docstring, accumulate mode and overwrite copies): a main stage's or the 512-wide tail
    reduce's (``DET_COPY_SUFFIX``) or the tail reduce's accumulate build
    (``TAIL_REDUCE_ACC``), which take the two-launch tail's ``partials``."""
    return stage.endswith(cb.DET_COPY_SUFFIX) or stage == cb.TAIL_REDUCE_ACC


def _overwrite_copy(stage):
    """Whether ``stage`` is a deterministic copy of an overwrite build (``cake_backend``
    module docstring, overwrite copies): a main stage's or the tail reduce's at the
    512-wide k tile (``TAIL_REDUCE_ST``), not an accumulate build's copy."""
    copy = cb.ACC_SUFFIX + cb.DET_COPY_SUFFIX
    return stage.endswith(cb.DET_COPY_SUFFIX) and not stage.endswith(copy)


# The deterministic copies of the overwrite builds this release ships (``cake_backend``
# module docstring, overwrite copies), route -> architecture -> stages: on the fp32
# 512-wide k tile route the copies of the deterministic package's queue walk on sm_100a
# and sm_103a and of its ``main_halves`` (the planned walk's) and ``main_wave_halves``
# on sm_100a; on the bf16 one the copy of the queue walk on sm_100a and sm_103a; on
# both, the tail reduce at the 512-wide k tile (``TAIL_REDUCE_ST``) where the copies it
# sums run, on sm_100a and sm_103a (that build is a program of its own on the
# architectures of its copies; a stage builds its program on every architecture of its
# route the program serves).  No overwrite copy ships on sm_107a.  The registry serves
# exactly these (``test_overwrite_copies_are_the_shipped_set``).
F32_K512_ROUTE = cake_jit.record_name("wgrad", out_dtype="float32", tile_k=512)
BF16_K512_ROUTE = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=512)
OVERWRITE_COPY_FORMS = ("main_halves", "main_wave_halves", cb.QUEUE_STAGE)
SHIPPED_OVERWRITE_COPIES = {
    F32_K512_ROUTE: {
        "sm_100a": (
            *(form + cb.DET_COPY_SUFFIX for form in OVERWRITE_COPY_FORMS),
            cb.TAIL_REDUCE_ST,
        ),
        "sm_103a": (cb.QUEUE_STAGE + cb.DET_COPY_SUFFIX, cb.TAIL_REDUCE_ST),
    },
    BF16_K512_ROUTE: {
        arch: (cb.QUEUE_STAGE + cb.DET_COPY_SUFFIX, cb.TAIL_REDUCE_ST)
        for arch in ("sm_100a", "sm_103a")
    },
}


def _overwrite_copy_bindings():
    """``(route, stage, arch)`` of every deterministic copy of an overwrite build the
    registry's public routes serve (``_overwrite_copy``)."""
    found = []
    for name, route in ROUTES.items():
        if cake_jit.is_lead_route(name):
            continue
        for item in route["stages"]:
            if not _overwrite_copy(item["name"]):
                continue
            for arch in route["arches"]:
                if arch in PROGRAMS[item["program"]]["arches"]:
                    found.append((name, item["name"], arch))
    return found


def _operands(op, x, w, g):
    """The operands of ``op``: fwd (x, w), dgrad (g, w), wgrad (g, x)."""
    return {"fwd": (x, w), "dgrad": (g, w), "wgrad": (g, x)}[op]


class _Case:
    """The inputs of a prepared launch, ``_inputs(sizes, n, k, device, seed)``; a draw writes
    its own inputs into the same tensors (:meth:`refill`), which the launch reads at every
    launch."""

    def __init__(self, sizes, n, k, device, seed=0):
        self.sizes, self.n, self.k, self.device, self.seed = sizes, n, k, device, seed
        self.x, self.w, self.g, self.offs = _inputs(sizes, n, k, device, seed=seed)

    def refill(self, seed):
        x, w, g, _ = _inputs(self.sizes, self.n, self.k, self.device, seed=seed)
        self.x.copy_(x)
        self.w.copy_(w)
        self.g.copy_(g)

    def operands(self, op):
        return _operands(op, self.x, self.w, self.g)


def _empty_groups_zero(d, out, sizes):
    """Report each empty group's weight gradient as an exact output of zeros."""
    for e, (s, t) in enumerate(_bounds(sizes)):
        if t == s:
            d.exact(f"dW[{e}] (empty group)", out[e], torch.zeros_like(out[e]))


def _assert_empty_groups_zero(out, sizes):
    for e, (s, t) in enumerate(_bounds(sizes)):
        if t == s:
            assert torch.equal(out[e], torch.zeros_like(out[e])), (
                f"empty group {e} must be exact zeros"
            )


def _judge_launch(
    record_property, op, launch, case, *, launches=1, name=None, then=None
):
    """Judge the prepared ``launch`` of ``op`` on ``case`` over the draws of ``case.seed``:
    each draw refills the inputs, then ``launches`` launches into an output refilled with
    NaN each judge it and give the bits of the draw's first launch (run to run).
    ``then``: the test's later checks (``judge_draws``)."""

    def draw(d):
        case.refill(d.seed)
        first = None
        for call in range(launches):
            launch.out.fill_(float("nan"))
            out = launch.launch()
            d.op(name or OUT_NAMES[op], out, op, *case.operands(op), case.sizes)
            if first is None:
                first = out.clone()
            else:
                assert torch.equal(out, first), f"draw {d.index} launch {call}"

    judge_draws(record_property, draw, seed=case.seed, then=then)


def _judge_repeats(
    record_property,
    op,
    launch,
    case,
    repeats,
    *,
    fills=(None,),
    name=None,
    check=None,
    then=None,
    misses=None,
):
    """:func:`_repeat_bits` on every draw of ``case`` (its inputs refilled): the draw's
    first launch is judged (and ``check(d, out)`` run on it), every later launch of the
    draw gives its bits.  Draw 0, the case's own inputs, is the last.  ``then``: the
    test's later checks; ``misses``: collect the naive-tier misses (``judge_draws``)."""
    device = launch.out.device

    def draw(d):
        case.refill(d.seed)

        def first(out):
            d.op(name or OUT_NAMES[op], out, op, *case.operands(op), case.sizes)
            if check is not None:
                check(d, out)

        _repeat_bits(launch, device, repeats, fills, check=first)

    judge_draws(record_property, draw, seed=case.seed, then=then, misses=misses)


_BIT_VIEWS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _assert_same_bits(got, want, what=""):
    """``got`` holds exactly the bits of ``want`` (raw words, so NaN payloads and signed
    zeros count)."""
    assert got.dtype == want.dtype and got.shape == want.shape, (what, got.shape)
    words = _BIT_VIEWS[got.dtype]
    differ = got.view(words) != want.view(words)
    assert not bool(differ.any()), f"{what}: {int(differ.sum())} elements differ"


def _repeat_bits(launch, device, repeats, fills=(None,), check=None):
    """Launch the prepared ``launch`` ``repeats`` times per output fill (``None``: NaN,
    else every byte ``fill``) with the stream's split-tail slots poisoned before every
    launch; ``check(out)`` (if given) judges the first output, and every later one must
    give its bits.  Returns that first output."""
    first = None
    for fill in fills:
        for call in range(repeats):
            _poison_tail_sums(device)
            if fill is None:
                launch.out.fill_(float("nan"))
            else:
                launch.out.view(torch.uint8).fill_(fill)
            out = launch.launch()
            if first is None:
                if check is not None:
                    check(out)
                first = out.clone()
            else:
                _assert_same_bits(out, first, f"fill {fill} launch {call}")
    return first


def _fresh_stream_workspaces(monkeypatch):
    """Start the test with no kept stream workspace and no queue probe (both restored
    after it): torch reuses its pooled stream handles, so a new ``torch.cuda.Stream``
    could otherwise find the workspace an earlier test kept for the same handle."""
    monkeypatch.setattr(cb, "_stream_workspaces", {})
    monkeypatch.setattr(cb, "_queue_splits", {})


def _u32_words(tensor):
    """The words of a u32 workspace as Python ints."""
    return [v & 0xFFFFFFFF for v in tensor.view(torch.int32).tolist()]


def _workspace_kinds(launch):
    return {kind for item in launch.launches for _, kind, _size in item.workspace_slots}


def _assert_tail_at_rest(device, stream=None):
    """The kept split-tail workspaces of ``stream`` that have a rest state are at it: the
    tickets are all zero.  The slots (``tail_sums``, ``cb.UNRESTED_STREAM_WORKSPACES``) have
    none; they must be kept, but their values are not checked.  The queue walk's counters
    (``cb.QUEUE_SCHED``), where a queue launch kept them, are zero too."""
    assert cb.UNRESTED_STREAM_WORKSPACES == ("tail_sums",)
    for kind in ("tail_sums", "tail_tickets"):
        buffer = cb.stream_workspace(kind, device, stream)
        assert buffer is not None, kind
        if kind in cb.UNRESTED_STREAM_WORKSPACES:
            continue
        assert int(buffer.view(torch.int32).count_nonzero()) == 0, (
            f"{kind} is not at rest: {int(buffer.view(torch.int32).count_nonzero())} nonzero words"
        )
    _assert_queue_at_rest(device, stream)


def _assert_queue_at_rest(device, stream=None):
    """The queue walk's counters kept for ``stream`` (if a queue launch kept them) are
    ``queue_sched_words`` zero words."""
    words = cb.stream_workspace(cb.QUEUE_SCHED, device, stream)
    if words is None:
        return
    assert words.numel() == int(HOST_PLAN_CONSTANTS["queue_sched_words"])
    assert _u32_words(words) == [0] * words.numel(), _u32_words(words)


def _poison_tail_sums(device, stream=None):
    """Fill the kept split-tail slots of ``stream`` (the current stream by default) with
    ``GARBAGE_BYTE`` bytes, on that stream: the ordered builds overwrite every slot they
    read, so a launch after this gives the bits of a launch on fresh slots.  Returns
    whether a kept slot buffer existed."""
    buffer = cb.stream_workspace("tail_sums", device, stream)
    if buffer is None:
        return False
    with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
        buffer.view(torch.uint8).fill_(GARBAGE_BYTE)
    return True


def _force_form(monkeypatch, form, arch):
    """Constants under which a weight gradient on ``arch`` takes the 512-wide k tile (at
    any rows per group) in stage ``form`` (given a ``K`` of ``_form_ks(form)``); False
    where the arch has no such form.  The queue walk (``cb.QUEUE_STAGE``) is forced as
    the stand-in of ``main_halves`` for every output, SM count and group count; every
    other form is forced with no ``queue_walk`` rule."""
    c = HOST_PLAN_CONSTANTS
    queue = form == cb.QUEUE_STAGE
    if queue:
        served = any(
            cake_jit.stage_served(
                cake_jit.record_name("wgrad", out_dtype=name, tile_k=512),
                cb.QUEUE_STAGE,
                arch,
            )
            for name in DTYPE_NAMES.values()
        )
        if not served:
            return False
        form = "main_halves"
    rules = []
    if queue:
        rules = [
            dict(
                arch=arch,
                sm_counts=list(range(1, 1025)),
                stage="main_halves",
                outputs=["bfloat16", "float32", "accumulate"],
                groups=[1, 1 << 30],
            )
        ]
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "queue_walk", rules)
    halves = form in ("main_halves", "main_wave_halves", "main_halves_k256t")
    wave = form in ("main_wave", "main_wave_halves")
    if halves and arch not in c["k512_release_archs"]:
        return False
    if wave and arch not in c["wave_sync_archs"][512]:
        return False
    if form == "main_halves_k256t" and arch not in c["k256_tail_archs"]:
        return False
    monkeypatch.setitem(c["k512_min_rows_per_group"], arch, 1)
    if form == "main_halves_k256t":
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "k256_tail_min_rows", 1)
    if not halves:
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "k512_release_archs", [])
    if not wave:
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "wave_sync_min_k", 1 << 30)
    if form != "main_halves_k256t":
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "k256_tail_archs", [])
    return True


def _form_ks(form):
    """Reductions ``K`` a 512-wide k tile shape of ``form`` may take."""
    c = HOST_PLAN_CONSTANTS
    if form == cb.QUEUE_STAGE:
        form = "main_halves"
    if form in ("main_wave", "main_wave_halves"):
        return [int(c["wave_sync_min_k"]) + 512 * i for i in range(4)]
    if form == "main_halves_k256t":
        return [k for k in (2048, 1536, 1024) if k <= int(c["k256_tail_max_k"])]
    return [1024, 1536, 2048, 3072]


def _wgrad_plan(sizes, n, k, arch, sm_count, out_dtype=torch.bfloat16):
    """``(main stage, plan)`` that ``prepare_wgrad`` takes for group sizes ``sizes`` and
    ``(N, K)`` on ``arch`` with ``sm_count`` SMs, under the constants as the test set them."""
    c = HOST_PLAN_CONSTANTS
    sum_m, e = sum(sizes), len(sizes)
    tile_k = cb.select_wgrad_tile(
        k, arch, sum_m, e, c, n=n, out_dtype=DTYPE_NAMES[out_dtype]
    )
    name = cake_jit.record_name(
        "wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=tile_k
    )
    stage, _wave = cb.select_wgrad_stage(
        name, k, tile_k, arch, c, sum_m=sum_m, num_groups=e, n=n
    )
    split_all = cb.wgrad_split_all(
        name, n, k, tile_k, stage, arch, sm_count, c, sum_m=sum_m, num_groups=e
    )
    if split_all:
        stage = cb.LINEF_STAGE
    plan = cb.plan_wgrad(
        sum_m=sum_m,
        num_groups=e,
        n=n,
        k=k,
        tile_k=tile_k,
        sm_count=sm_count,
        reduce_threads=256,
        k256_tail=stage == "main_halves_k256t",
        split_all=split_all,
        split_tail=cb.split_all_tail(arch, c) if split_all else None,
        unordered_tail=cb.wgrad_unordered_tail(tile_k, arch, c),
        ordered_tail=cb.wgrad_ordered_tail(tile_k, arch, c),
        constants=c,
    )
    return stage, plan


def _split_tail_shape(device, sizes, ks):
    """``(N, K)`` over ``ks`` (and ``N`` up to 48 column blocks) whose weight-gradient plan
    on ``device`` takes the 512-wide k tile and splits its ordered one-launch tail
    (``tail_splits > 1``), with the ``[E, N, K]`` output within the kernel's 32-bit
    element addressing (``int32_elems``: which candidates split depends on the SM count);
    None when no candidate does."""
    arch, sms = _arch(device), cb.sm_count(device)
    span = int(HOST_PLAN_CONSTANTS["int32_elems"])
    for k in ks:
        for blocks in range(1, 49):
            n = 256 * blocks
            if len(sizes) * n * k > span:
                break
            _stage, plan = _wgrad_plan(sizes, n, k, arch, sms)
            if plan["ordered_tail"] and plan["tail_splits"] > 1:
                assert not plan["unordered_tail"], plan
                return n, k
    return None


def _row_padded(t):
    """``t`` as the leading columns of a wider tensor whose other columns hold NaN: the
    same values, row stride ``t.size(-1) + ROW_PAD``."""
    cols = t.size(-1)
    wide = torch.full(
        (*t.shape[:-1], cols + ROW_PAD), float("nan"), dtype=t.dtype, device=t.device
    )
    wide[..., :cols] = t
    return wide[..., :cols]


def _k256_wave_stage(device, out_dtype=torch.bfloat16):
    """The main stage of the ``K256_WAVE_*`` weight gradient on ``device``, checked
    against the host plan constants: the 256-wide k tile, ``main_wave`` where the
    architecture is in ``wave_sync_archs[256]``, else ``main``."""
    arch = _arch(device)
    stage, plan = _wgrad_plan(
        K256_WAVE_SIZES, *K256_WAVE_SHAPE, arch, cb.sm_count(device), out_dtype
    )
    wave = arch in HOST_PLAN_CONSTANTS["wave_sync_archs"][256]
    assert plan["tile_k"] == 256, plan
    assert stage == ("main_wave" if wave else "main"), (arch, stage)
    return stage


def _ragged(e, rows, seed):
    """``e`` ragged group sizes averaging ``rows`` (sum ``e * rows``), with an empty and a
    one-row group from ``e = 4``."""
    if e == 1:
        return [rows]
    gen = torch.Generator().manual_seed(seed)
    weights = torch.rand(e, generator=gen) + 0.25
    if e >= 4:
        weights[1] = 0.0
        weights[2] = 0.0
    total = e * rows - (1 if e >= 4 else 0)
    sizes = [int(v) for v in (weights / weights.sum() * total).floor()]
    sizes[0] += total - sum(sizes)
    if e >= 4:
        sizes[2] = 1
    return sizes


# ---------------------------------------------------------------------------
# Registry and host plan (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sm_count", [148, 160, 212])
@pytest.mark.parametrize(
    "sizes", [RAGGED_E4, RAGGED_E6, LONG_E3, K512_E3, [131072] * 1, [4096] * 32]
)
def test_plan_invariants(sm_count, sizes):
    c = HOST_PLAN_CONSTANTS
    sum_m, e = sum(sizes), len(sizes)
    cta_group = int(c["cta_group"])
    for op, n, k in (("fwd", 4096, 6144), ("dgrad", 4096, 6144)):
        plan = cb.plan_fwd_dgrad(
            op, sum_m=sum_m, num_groups=e, n=n, k=k, sm_count=sm_count, constants=c
        )
        grid_x = plan["grid"][0]
        assert (
            grid_x % cta_group == 0
            and cta_group <= grid_x <= (sm_count // cta_group) * cta_group
        )
        assert plan["launches"] == 1 and plan["tile_k"] is None
        assert plan["clusters"] == grid_x // cta_group
        assert plan["c0"] == plan["clusters"] // 2
        assert plan["c0"] + plan["c1"] == plan["clusters"] and plan["c1"] >= 1
    atomic = c["atomic_tail_plan"]
    for arch in ("sm_100a", "sm_103a", "sm_107a"):
        for n, k in ((4096, 6144), (6144, 2048), (256, 256), (1536, 3072)):
            tile_k = cb.select_wgrad_tile(
                k, arch, sum_m, e, c, n=n, out_dtype="bfloat16"
            )
            assert tile_k in (256, 512) and k % tile_k == 0
            for k256_tail in (False, True) if tile_k == 512 else (False,):
                unordered = cb.wgrad_unordered_tail(tile_k, arch, c)
                ordered = cb.wgrad_ordered_tail(tile_k, arch, c)
                # The 512-wide k tile takes the ordered one-launch tail everywhere.
                assert not unordered and ordered == (tile_k == 512), (arch, tile_k)
                plan = cb.plan_wgrad(
                    sum_m=sum_m,
                    num_groups=e,
                    n=n,
                    k=k,
                    tile_k=tile_k,
                    sm_count=sm_count,
                    reduce_threads=256,
                    k256_tail=k256_tail,
                    unordered_tail=unordered,
                    ordered_tail=ordered,
                    constants=c,
                )
                tail_tile_k = cb.K256_TAIL_TILE_K if k256_tail else tile_k
                clusters = plan["clusters"]
                assert plan["grid"][0] == clusters * cta_group
                assert plan["tail_tile_k"] == tail_tile_k
                assert plan["unordered_tail"] is unordered
                assert plan["ordered_tail"] is ordered
                assert plan["num_tail"] == (
                    (e * (n // int(c["block_n"])) * (k // tail_tile_k)) % clusters
                    if int(c["wgrad_tail_split"])
                    else 0
                )
                assert 0 <= plan["num_tail"] < clusters
                splits = plan["tail_splits"]
                if plan["num_tail"] == 0:
                    assert splits == 1
                if not ordered:
                    # The 256-wide k tile: the deterministic package's plan.
                    assert 1 <= splits <= int(c["tail_plan"]["max_splits"])
                    assert plan["launches"] == 1 + int(splits > 1)
                    assert (plan["tail_reduce_grid"] is None) == (splits == 1)
                    assert plan["tail_sum_elems"] == plan["tail_ticket_words"] == 0
                    continue
                # The ordered one-launch tail: atomic_tail_plan, one launch, no reduce grid,
                # one slot per (tail tile, split).
                assert 1 <= splits <= int(atomic["max_splits"])
                if plan["num_tail"]:
                    assert splits == cb.wgrad_atomic_tail_plan(
                        plan["num_tail"],
                        clusters,
                        sum_m,
                        e,
                        tail_tile_k,
                        block_k=int(c["block_k"]),
                        cluster_m=int(c["cluster_m"]),
                        max_splits=int(atomic["max_splits"]),
                        sm_clock_ghz=float(atomic["sm_clock_ghz"]),
                        dram_tbps=float(atomic["dram_tbps"]),
                        launch_us=float(atomic["launch_us"]),
                        cycles_per_step=atomic["cycles_per_step"],
                    )
                assert plan["launches"] == 1 and plan["tail_reduce_grid"] is None
                split = splits > 1
                assert plan["tail_sum_elems"] == (
                    plan["num_tail"] * splits * int(c["cluster_m"]) * tail_tile_k
                    if split
                    else 0
                )
                assert plan["tail_ticket_words"] == (
                    plan["num_tail"] * cta_group * cb.TAIL_TICKETS_PER_CTA
                    if split
                    else 0
                )
                assert plan["raster_rows"] in (0, 1)
                if k256_tail:
                    assert plan["raster_rows"] == 0


def test_atomic_tail_plan_constants():
    """``atomic_tail_plan`` (the cost model of the one-launch split tail) carries the keys
    of the two-launch ``tail_plan`` (the parent cost model), with a cycles-per-step entry
    for both k tiles."""
    c = HOST_PLAN_CONSTANTS
    atomic, two_launch = c["atomic_tail_plan"], c["tail_plan"]
    assert set(atomic) == set(two_launch)
    assert int(atomic["max_splits"]) >= 1
    assert float(atomic["sm_clock_ghz"]) > 0 and float(atomic["dram_tbps"]) > 0
    assert float(atomic["launch_us"]) >= 0
    assert {256, 512} <= set(atomic["cycles_per_step"])
    assert cb.TAIL_TICKETS_PER_CTA >= 8  # the half-release builds' epilogue warps


def test_stage_bindings_are_unique_per_architecture():
    """A route may spell two stages of one name; they serve disjoint architectures,
    and ``stage_binding`` returns the one built for the asked architecture."""
    for name, route in ROUTES.items():
        for arch in route["arches"]:
            served = {}
            for stage in route["stages"]:
                if arch in PROGRAMS[stage["program"]]["arches"]:
                    assert stage["name"] not in served, (name, arch, stage["name"])
                    served[stage["name"]] = stage
            assert "main" in served or "main_wave" in served, (name, arch)
            for stage_name, stage in served.items():
                assert cake_jit.stage_binding(name, stage_name, arch) is stage
                assert cake_jit.stage_served(name, stage_name, arch)
            assert not cake_jit.stage_served(name, "no_such_stage", arch)
            with pytest.raises(KeyError):
                cake_jit.stage_binding(name, "no_such_stage", arch)


def test_ordered_tail_archs_bind_the_ordered_k512_builds():
    """``ordered_tail_archs`` names the architectures whose 512-wide k tile routes bind
    the ordered one-launch tail builds (``tail_sums`` slots and ``tail_tickets``, no
    ``tail_reduce`` stage): every architecture of the k512 routes.
    ``unordered_tail_archs`` is empty (the registry holds no unordered build), and no
    architecture is in both lists.  ``wgrad_ordered_tail`` and ``wgrad_unordered_tail``
    follow the lists, and the 256-wide k tile always binds the deterministic programs.
    The deterministic copies (``_det_copy``) take the two-launch tail's ``partials``
    and no slots or tickets on every route."""
    c = HOST_PLAN_CONSTANTS
    supported = set(SUPPORTED_COMPUTE_CAPABILITIES.values())
    assert c["unordered_tail_archs"] == []
    assert set(c["ordered_tail_archs"]) <= supported
    assert not set(c["ordered_tail_archs"]) & set(c["unordered_tail_archs"])
    k512_arches = set()
    for name, route in ROUTES.items():
        if route["op"] != "wgrad":
            continue
        if _tile_k(name) == 512:
            k512_arches |= set(route["arches"])
            assert set(route["arches"]) <= set(c["ordered_tail_archs"]), name
        tile_k = _tile_k(name)
        for arch in route["arches"]:
            ordered = cb.wgrad_ordered_tail(tile_k, arch, c)
            assert ordered == (tile_k == 512 and arch in c["ordered_tail_archs"])
            assert not cb.wgrad_unordered_tail(tile_k, arch, c), (name, arch)
            assert cake_jit.stage_served(name, "tail_reduce", arch) == (not ordered)
            for stage in route["stages"]:
                program = PROGRAMS[stage["program"]]
                if arch not in program["arches"] or stage["name"] == "tail_reduce":
                    continue
                plan = [tuple(item) for item in program["arg_plan"]]
                if _det_copy(stage["name"]):
                    assert ("buffer", "partials") in plan, (name, arch, stage["name"])
                    assert ("buffer", "tail_sums") not in plan, (name, arch)
                    assert ("buffer", "tail_tickets") not in plan, (name, arch)
                    continue
                assert (("buffer", "tail_sums") in plan) == ordered, (name, arch)
                assert (("buffer", "tail_tickets") in plan) == ordered, (name, arch)
                assert (("buffer", "partials") in plan) == (not ordered), (name, arch)
    assert k512_arches == set(c["ordered_tail_archs"])


def test_program_choice_follows_the_host_plan_constants():
    """The deterministic package's rules select the stages: the 512-column tile of
    ``fwd`` / ``dgrad``, its evict-first and 3 / 3 head / tail twins, the wave builds,
    the half-release builds and the k256-tail twin; each listed architecture's routes
    serve the stage the constant selects (the 512-wide k tile's as ordered one-launch
    tail builds, without a tail reduce).  ``dgrad_evict_first_archs`` selects the
    evict-first twin of the ``dgrad`` wide tile where ``dgrad_evict_first`` holds, and
    ``fwd_lwh_ef_archs`` / ``fwd_evict_first_archs`` that of the ``fwd`` wide tile
    where ``fwd_lwh_ef`` / ``fwd_evict_first`` holds."""
    # The short-reduction bands (``wide_main_bands``) and the boxes of
    # ``main_wide_ts22`` (``wide_ts22_boxes``) are left out: ``cake_moe_row_rules``
    # checks them.
    c = dict(HOST_PLAN_CONSTANTS, wide_main_bands={}, wide_ts22_boxes={})
    block_n, wide_n = int(c["block_n"]), int(c["wide_block_n"])
    assert set(c["dgrad_evict_first_archs"]) <= set(c["wide_dgrad_archs"])
    assert set(c["dgrad_evict_first_archs"]) <= set(c["dgrad_evict_first_min_rows"])
    assert all(int(v) > 0 for v in c["dgrad_evict_first_min_rows"].values())
    assert set(c["fwd_lwh_ef_archs"]) <= set(c["wide_fwd_archs"])
    assert set(c["fwd_evict_first_archs"]) <= set(c["wide_fwd_archs"])
    assert int(c["fwd_evict_first_min_k"]) > 0
    for op in ("fwd", "dgrad"):
        name = cake_jit.record_name(op)
        wide_archs = c[f"wide_{op}_archs"]
        for arch in ROUTES[name]["arches"]:
            if arch in wide_archs:
                assert cake_jit.stage_served(name, "main_wide", arch), (name, arch)
            served_ef = cake_jit.stage_served(name, "main_wide_ef", arch)
            ef_keys = (
                ("dgrad_evict_first_archs",)
                if op == "dgrad"
                else ("fwd_lwh_ef_archs", "fwd_evict_first_archs")
            )
            if any(arch in c[key] for key in ef_keys):
                assert served_ef, (name, arch)
            if arch in c[f"{op}_wide_ts33_archs"]:
                assert cake_jit.stage_served(name, "main_wide_ts33", arch)
            for cols, red in (
                (4096, 512),
                (4096 - block_n, 512),
                (block_n, 512),
                (4096, 2048),
                (4096, 6144),
            ):
                n, k = (cols, red) if op == "fwd" else (red, cols)
                stage, tile_n = cb.select_row_stage(
                    name, op, n, k, arch, c, sum_m=4096, num_groups=4
                )
                wide = cols % wide_n == 0 and arch in wide_archs
                assert tile_n == (wide_n if wide else block_n)
                assert stage.startswith("main_wide") == wide
                ef = wide and served_ef and _evict_first(op, k, arch, 4096, 4, c, n=n)
                assert (stage == "main_wide_ef") == ef, (name, arch, n, k, stage)
    min_k = int(c["wave_sync_min_k"])
    for out_dtype in ("bfloat16", "float32"):
        for tile_k in (256, 512):
            name = cake_jit.record_name("wgrad", out_dtype=out_dtype, tile_k=tile_k)
            assert name in ROUTES, name
            for arch in ROUTES[name]["arches"]:
                one_launch = cb.wgrad_ordered_tail(
                    tile_k, arch, c
                ) or cb.wgrad_unordered_tail(tile_k, arch, c)
                assert one_launch == (tile_k == 512), (name, arch)
                assert cake_jit.stage_served(name, "tail_reduce", arch) == (
                    not one_launch
                ), (name, arch)
                if arch in c["wave_sync_archs"][tile_k]:
                    assert cake_jit.stage_served(name, "main_wave", arch), (name, arch)
                if tile_k == 512 and arch in c["k256_tail_archs"]:
                    assert cake_jit.stage_served(name, "main_halves_k256t", arch)
                for k, sum_m in ((min_k, 4096), (min_k // 2, EXPERT_ROWS)):
                    stage, wave = cb.select_wgrad_stage(
                        name, k, tile_k, arch, c, sum_m=sum_m, num_groups=4, n=4096
                    )
                    expect_wave = (
                        k >= min_k
                        and arch in c["wave_sync_archs"][tile_k]
                        and not cb.wgrad_small_m_wave_free(
                            4096, k, tile_k, arch, sum_m, 4, c
                        )
                    )
                    assert wave == expect_wave, (name, arch, k)
                    if tile_k == 512 and arch in c["k512_release_archs"]:
                        assert "halves" in stage, (name, arch, stage)


@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_expert_rows_take_the_measured_wgrad_stage(arch, out_dtype):
    """Over ``EXPERT_ROWS`` routed rows the weight gradient takes the 512-wide k tile
    released in halves (the deterministic package's measured stages); on sm_107a the
    down projection takes its k256-tail twin at 4, 8 and 16 groups."""
    c = HOST_PLAN_CONSTANTS
    name = cake_jit.record_name("wgrad", out_dtype=out_dtype, tile_k=512)
    for groups in EXPERT_GROUPS:
        for k in (2048, 6144):
            assert (
                cb.select_wgrad_tile(
                    k,
                    arch,
                    EXPERT_ROWS,
                    groups,
                    c,
                    n=7168 - k // 2,
                    out_dtype=out_dtype,
                )
                == 512
            )
            k256t = arch == "sm_107a" and k == 2048 and groups in (4, 8, 16)
            stage, wave = cb.select_wgrad_stage(
                name,
                k,
                512,
                arch,
                c,
                sum_m=EXPERT_ROWS,
                num_groups=groups,
                n=7168 - k // 2,
            )
            base = "main_wave" if wave else "main"
            assert stage == ("main_halves_k256t" if k256t else f"{base}_halves"), (
                arch,
                groups,
                k,
            )


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_bench_and_expert_rows_take_the_measured_dgrad_stage(arch):
    """The data gradient over the MoE benchmark rows (``BENCH_WGRAD_ROWS``) and over
    ``EXPERT_ROWS`` routed rows split into each of ``EXPERT_GROUPS``, for both
    projections of ``BENCH_PROJ``: the gate/up projection (``K`` 6144) takes the
    evict-first wide tile on sm_100a at every group count (at least 4096 rows per
    group) and on sm_107a at 4, 8 and 16 groups (16 by the band of
    ``dgrad_evict_first_band``), the 3 / 3 head / tail wide tile at 4, 8 and 16 groups
    on sm_103a, else the plain wide tile; the down projection (``K`` 2048) takes the
    plain wide tile."""
    c = HOST_PLAN_CONSTANTS
    name = cake_jit.record_name("dgrad")
    rows = [(label, sum(sizes), len(sizes)) for label, sizes in BENCH_WGRAD_ROWS]
    rows += [(f"expert_e{groups}", EXPERT_ROWS, groups) for groups in EXPERT_GROUPS]
    taken = collections.Counter()
    for proj, (n, k) in BENCH_PROJ.items():
        for label, sum_m, groups in rows:
            gate_up = proj == "gate_up"
            ef = gate_up and (
                arch == "sm_100a" or (arch == "sm_107a" and groups in (4, 8, 16))
            )
            ts33 = arch == "sm_103a" and gate_up and groups in (4, 8, 16)
            rule = cb.dgrad_evict_first(k, arch, sum_m, groups, c, n=n)
            assert rule == ef, (proj, label)
            stage, tile_n = cb.select_row_stage(
                name, "dgrad", n, k, arch, c, sum_m=sum_m, num_groups=groups
            )
            assert tile_n == int(c["wide_block_n"]), (proj, label)
            expected = (
                "main_wide_ef" if ef else "main_wide_ts33" if ts33 else "main_wide"
            )
            assert stage == expected, (proj, label, stage)
            taken[stage] += 1
    # sm_100a: every gate/up row; sm_107a: the six E4 rows, E8 and E16 of the benchmark,
    # and E4, E8 and E16 of the expert rows.
    assert taken["main_wide_ef"] == {"sm_100a": 13, "sm_103a": 0, "sm_107a": 11}[arch]
    assert taken["main_wide_ts33"] == {"sm_100a": 0, "sm_103a": 11, "sm_107a": 0}[arch]


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_bench_and_expert_rows_take_the_measured_fwd_stage(arch):
    """The forward pass over the rows of the data-gradient test above: the gate/up
    projection (``K`` 6144) takes the wide tile's X / Y evict-first twin on sm_100a and
    sm_103a at every group count (``fwd_evict_first``); the down projection (``K``
    2048) takes the last-wave-halves evict-first twin on sm_107a (``fwd_lwh_ef``) and
    the 3 / 3 head / tail wide tile on sm_103a at 4096 rows per group (32 groups); every
    other row the plain wide tile.  The sm_100a boxes of the 2 / 2 twin
    (``wide_ts22_boxes``) are left out (``cake_moe_row_rules`` checks them)."""
    c = dict(HOST_PLAN_CONSTANTS, wide_ts22_boxes={})
    name = cake_jit.record_name("fwd")
    rows = [(label, sum(sizes), len(sizes)) for label, sizes in BENCH_WGRAD_ROWS]
    rows += [(f"expert_e{groups}", EXPERT_ROWS, groups) for groups in EXPERT_GROUPS]
    taken = collections.Counter()
    for proj, (n, k) in BENCH_PROJ.items():
        for label, sum_m, groups in rows:
            gate_up = proj == "gate_up"
            ef = arch in (("sm_100a", "sm_103a") if gate_up else ("sm_107a",))
            ts33 = arch == "sm_103a" and not gate_up and sum_m // groups <= 4096
            assert _evict_first("fwd", k, arch, sum_m, groups, c) == ef, (proj, label)
            stage, tile_n = cb.select_row_stage(
                name, "fwd", n, k, arch, c, sum_m=sum_m, num_groups=groups
            )
            assert tile_n == int(c["wide_block_n"]), (proj, label)
            expected = (
                "main_wide_ef" if ef else "main_wide_ts33" if ts33 else "main_wide"
            )
            assert stage == expected, (proj, label, stage)
            taken[stage] += 1
    # E32 of the benchmark and of the expert rows take the 3 / 3 twin on sm_103a.
    assert taken["main_wide_ef"] == 13
    assert taken["main_wide_ts33"] == {"sm_100a": 0, "sm_103a": 2, "sm_107a": 0}[arch]


# The short-reduction rules (``dgrad_evict_first_skip_max_n``,
# ``dgrad_wide_ts33_short_n_min`` to ``dgrad_wide_ts33_short_n``,
# ``fwd_wide_ts33_short_k_min`` to ``fwd_wide_ts33_short_k``) at their edges (448 /
# 512, 1024 / 1025) over 64 groups and 4096 output columns: (op, reduction, rows per
# group) -> the stage on sm_100a, sm_103a and sm_107a; a pair is (the stage without
# the three rules, the stage with them).
_W, _E, _T = "main_wide", "main_wide_ef", "main_wide_ts33"
SHORT_REDUCTION_EDGES = {
    ("dgrad", 1024, 5120): ((_E, _W), (_W, _T), _W),
    ("dgrad", 1025, 5120): (_E, _W, _W),
    ("dgrad", 512, 5120): ((_E, _W), (_W, _T), _W),
    ("dgrad", 448, 5120): ((_E, _W), _W, _W),
    ("dgrad", 1024, 4095): (_W, (_W, _T), _W),
    ("dgrad", 1024, 1024): (_W, (_W, _T), _W),
    ("dgrad", 1024, 1023): (_W, _W, _W),
    ("dgrad", 1025, 1024): (_W, _W, _W),
    ("dgrad", 512, 1024): (_W, (_W, _T), _W),
    ("dgrad", 448, 1024): (_W, _W, _W),
    ("dgrad", 1024, 8192): ((_E, _W), _T, _W),
    ("dgrad", 1025, 8192): (_E, _T, _W),
    ("dgrad", 448, 8192): ((_E, _W), _T, _W),
    ("dgrad", 1024, 16384): ((_E, _W), _T, _E),
    ("fwd", 1024, 4096): (_W, _T, _E),
    ("fwd", 1024, 4097): (_W, (_W, _T), _E),
    ("fwd", 1024, 65536): (_W, (_W, _T), _E),
    ("fwd", 1025, 4096): (_W, _T, _E),
    ("fwd", 1025, 4097): (_W, _W, _E),
    ("fwd", 512, 5120): (_W, (_W, _T), _E),
    ("fwd", 512, 65536): (_W, (_W, _T), _E),
    ("fwd", 448, 5120): (_W, _W, _E),
    ("fwd", 448, 4096): (_W, _T, _E),
}
SHORT_REDUCTION_KEYS = (
    "dgrad_evict_first_skip_max_n",
    "dgrad_wide_ts33_short_n",
    "fwd_wide_ts33_short_k",
)


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_short_reductions_take_the_measured_wide_twins(arch):
    """A data gradient whose reduction ``N`` is at most the architecture's
    ``dgrad_evict_first_skip_max_n`` (sm_100a: 1024) keeps the plain wide tile where its
    evict-first twin served it; one from ``dgrad_wide_ts33_short_n_min`` to
    ``dgrad_wide_ts33_short_n`` (sm_103a: 512 to 1024) takes ``main_wide_ts33`` from
    ``dgrad_wide_ts33_short_n_min_rows`` (1024) rows per group; a forward pass whose
    reduction ``K`` is from ``fwd_wide_ts33_short_k_min`` to ``fwd_wide_ts33_short_k``
    (sm_103a: 512 to 1024) takes ``main_wide_ts33`` at any rows per group.  The edges
    (``SHORT_REDUCTION_EDGES``: 448 / 512 and 1024 / 1025, 1023 / 1024 rows per group)
    take the listed stages, sm_107a has none of the rules, and over a grid of shapes
    every stage the rules change is one of those three swaps, at a reduction of at
    most 1024 (sm_100a) or of 512 to 1024 (sm_103a).  The 2 / 2 head / tail rule, the
    sm_107a evict-first band, the reduction floors, the short-reduction bands, the
    sm_100a boxes of the 2 / 2 twin and the swapped-tail bands are left out
    (``cake_moe_row_rules`` checks them)."""
    c = dict(
        HOST_PLAN_CONSTANTS,
        wide_ts22_regions={},
        dgrad_evict_first_band={},
        wide_min_reduction={},
        wide_main_bands={},
        wide_ts22_boxes={},
        swap_tail_bands={},
    )
    assert set(c["dgrad_evict_first_skip_max_n"]) <= set(c["dgrad_evict_first_archs"])
    assert set(c["dgrad_wide_ts33_short_n"]) <= set(c["dgrad_wide_ts33_archs"])
    assert set(c["dgrad_wide_ts33_short_n_min_rows"]) == set(
        c["dgrad_wide_ts33_short_n"]
    )
    assert set(c["dgrad_wide_ts33_short_n_min"]) == set(c["dgrad_wide_ts33_short_n"])
    assert set(c["fwd_wide_ts33_short_k"]) <= set(c["fwd_wide_ts33_archs"])
    assert set(c["fwd_wide_ts33_short_k_min"]) == set(c["fwd_wide_ts33_short_k"])
    plain = dict(c, **{key: {} for key in SHORT_REDUCTION_KEYS})
    wide_n = int(c["wide_block_n"])

    def stage(op, cols, red, rows, groups, constants):
        n, k = (cols, red) if op == "fwd" else (red, cols)
        got, tile_n = cb.select_row_stage(
            cake_jit.record_name(op),
            op,
            n,
            k,
            arch,
            constants,
            sum_m=rows * groups,
            num_groups=groups,
        )
        assert tile_n == (wide_n if cols % wide_n == 0 else int(c["block_n"]))
        return got

    column = ("sm_100a", "sm_103a", "sm_107a").index(arch)
    for (op, red, rows), stages in SHORT_REDUCTION_EDGES.items():
        want = stages[column]
        before, after = want if isinstance(want, tuple) else (want, want)
        assert stage(op, 4096, red, rows, 64, plain) == before, (op, red, rows)
        assert stage(op, 4096, red, rows, 64, c) == after, (op, red, rows)
    # Each swap and the reductions it may change.
    swaps = {
        "sm_100a": {("dgrad", _E, _W): (1, 1024)},
        "sm_103a": {("dgrad", _W, _T): (512, 1024), ("fwd", _W, _T): (512, 1024)},
        "sm_107a": {},
    }[arch]
    changed = 0
    for op in ("fwd", "dgrad"):
        for cols in (1024, 4096, 7168, 8192):
            for red in (256, 448, 512, 1024, 1025, 2048, 4096):
                for rows in (256, 1023, 1024, 4096, 4097, 8192, 65536):
                    for groups in (4, 64):
                        before = stage(op, cols, red, rows, groups, plain)
                        after = stage(op, cols, red, rows, groups, c)
                        if before != after:
                            assert (op, before, after) in swaps, (op, cols, red, rows)
                            low, high = swaps[(op, before, after)]
                            assert low <= red <= high, (op, cols, red, rows)
                            changed += 1
    assert (changed > 0) == bool(swaps), (arch, changed)


# Shapes of the queue walk's rule checks (``wgrad_queue_walk``'s keywords): none given (every
# optional bound fails), and weight gradients on both sides of the bounds of this package's
# rules: 65536, 196608 and 327680 rows; 4096, 8192 and 40960 rows per group (at the group
# counts of ``QUEUE_WALK_GROUPS``); N of 2048 / 2049, 4095 / 4096 / 4097 and 6144 / 7168 and
# one past them; K of 1023 / 1024 / 1025, 2048, 4096 / 4097, 5631 / 5632, 6144 / 6145 and
# 7168 / 7169.
QUEUE_WALK_SHAPES = (
    {},
    {"total_rows": 16384, "n": 4096, "k": 6144},
    {"total_rows": 16385, "n": 4096, "k": 6144},
    {"total_rows": 65536, "n": 4096, "k": 6144},
    {"total_rows": 65537, "n": 4096, "k": 6144},
    {"total_rows": 131072, "n": 4096, "k": 6144},
    {"total_rows": 131073, "n": 4096, "k": 6144},
    {"total_rows": 131072, "n": 4095, "k": 6144},
    {"total_rows": 131072, "n": 4097, "k": 6144},
    {"total_rows": 655360, "n": 2048, "k": 6144},
    {"total_rows": 655360, "n": 2048, "k": 6143},
    {"total_rows": 655360, "n": 2047, "k": 7168},
    {"total_rows": 655360, "n": 2049, "k": 7168},
    {"total_rows": 655360, "n": 6144, "k": 2048},
    {"total_rows": 655360, "n": 6143, "k": 2048},
    {"total_rows": 655360, "n": 2048, "k": 4096},
    {"total_rows": 655360, "n": 2048, "k": 4097},
    {"total_rows": 196608, "n": 2049, "k": 4096},
    {"total_rows": 196609, "n": 2049, "k": 4096},
    {"total_rows": 196608, "n": 2048, "k": 4096},
    {"total_rows": 327680, "n": 4096, "k": 4096},
    {"total_rows": 327681, "n": 4096, "k": 4096},
    {"total_rows": 327680, "n": 4096, "k": 4095},
    {"total_rows": 327680, "n": 4096, "k": 6145},
    {"total_rows": 327680, "n": 4096, "k": 7168},
    {"total_rows": 327680, "n": 4096, "k": 7169},
    {"total_rows": 327680, "n": 2048, "k": 4096},
    {"total_rows": 327681, "n": 2048, "k": 4096},
    {"total_rows": 131072, "n": 4096, "k": 1023},
    {"total_rows": 131072, "n": 4096, "k": 1024},
    {"total_rows": 131072, "n": 4096, "k": 1025},
    {"total_rows": 131072, "n": 4095, "k": 1024},
    {"total_rows": 131072, "n": 4097, "k": 1024},
    {"total_rows": 65535, "n": 2048, "k": 5632},
    {"total_rows": 65536, "n": 2047, "k": 5632},
    {"total_rows": 65536, "n": 2048, "k": 5631},
    {"total_rows": 65536, "n": 4096, "k": 5632},
    {"total_rows": 196608, "n": 4097, "k": 7168},
    {"total_rows": 196609, "n": 4096, "k": 7168},
    {"total_rows": 131072, "n": 4096, "k": 7168},
    {"total_rows": 131071, "n": 4096, "k": 7168},
    {"total_rows": 65536, "n": 6144, "k": 2048},
    {"total_rows": 65535, "n": 6144, "k": 2048},
    {"total_rows": 327680, "n": 7168, "k": 2048},
    {"total_rows": 327681, "n": 7168, "k": 2048},
    {"total_rows": 327680, "n": 7169, "k": 2048},
    {"total_rows": 327680, "n": 6144, "k": 2047},
    {"total_rows": 327680, "n": 6144, "k": 2049},
    # the exact shapes of the tile-order rules (QUEUE_RULE_RASTER) and one past their bounds
    {"total_rows": 655360, "n": 6144, "k": 1024},
    {"total_rows": 655361, "n": 6144, "k": 1024},
    {"total_rows": 655359, "n": 6144, "k": 1024},
    {"total_rows": 655360, "n": 6144, "k": 1025},
    {"total_rows": 655360, "n": 6145, "k": 1024},
    {"total_rows": 327680, "n": 6144, "k": 2048},
    {"total_rows": 327679, "n": 6144, "k": 2048},
    {"total_rows": 131072, "n": 6144, "k": 2048},
    {"total_rows": 131073, "n": 6144, "k": 2048},
    {"total_rows": 131073, "n": 7168, "k": 2048},
    {"total_rows": 131072, "n": 7168, "k": 2048},
    {"total_rows": 131071, "n": 7168, "k": 2048},
    {"total_rows": 131074, "n": 7168, "k": 2048},
    {"total_rows": 131073, "n": 7167, "k": 2048},
    {"total_rows": 131073, "n": 7169, "k": 2048},
    {"total_rows": 131073, "n": 7168, "k": 2047},
    {"total_rows": 131073, "n": 7168, "k": 2049},
    # the exact shape of the 4-group float32 rule (N 2048, K 7168, 16384 rows) and one
    # past its bounds
    {"total_rows": 16384, "n": 2048, "k": 7168},
    {"total_rows": 16383, "n": 2048, "k": 7168},
    {"total_rows": 16385, "n": 2048, "k": 7168},
    {"total_rows": 16384, "n": 2047, "k": 7168},
    {"total_rows": 16384, "n": 2049, "k": 7168},
    {"total_rows": 16384, "n": 2048, "k": 7167},
    {"total_rows": 16384, "n": 2048, "k": 7169},
    # the exact shapes of the two small-M rules and one past their bounds
    {"total_rows": 65536, "n": 4096, "k": 7168},
    {"total_rows": 65535, "n": 4096, "k": 7168},
    {"total_rows": 65537, "n": 4096, "k": 7168},
    {"total_rows": 65536, "n": 4095, "k": 7168},
    {"total_rows": 65536, "n": 4097, "k": 7168},
    {"total_rows": 65536, "n": 4096, "k": 7167},
    {"total_rows": 65536, "n": 4096, "k": 7169},
    {"total_rows": 65537, "n": 7168, "k": 7168},
    {"total_rows": 65538, "n": 7168, "k": 7168},
    {"total_rows": 65537, "n": 7167, "k": 7168},
    {"total_rows": 65537, "n": 7169, "k": 7168},
    {"total_rows": 65537, "n": 7168, "k": 7167},
    {"total_rows": 65537, "n": 7168, "k": 7169},
)
# The group counts of the rule checks: each end of the shipped group ranges and one past it.
QUEUE_WALK_GROUPS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 31, 32, 33, 64)


def _queue_bounds_hold(rule, groups, shape):
    """Whether ``shape`` (keywords of ``QUEUE_WALK_SHAPES``) meets every optional bound of
    ``rule`` over ``groups`` groups, by the rule's definition: ``rows`` holds ``total_rows``,
    ``rows_per_group`` holds ``total_rows / groups`` (exact in integers), ``n`` and ``k``
    hold ``n`` and ``k``, a None end leaving its side open; a bound whose value is not given
    fails."""
    values = {
        "rows": (shape.get("total_rows"), 1),
        "rows_per_group": (shape.get("total_rows"), groups),
        "n": (shape.get("n"), 1),
        "k": (shape.get("k"), 1),
    }
    for key, (value, scale) in values.items():
        if key not in rule:
            continue
        low, high = rule[key]
        if value is None:
            return False
        if low is not None and value < low * scale:
            return False
        if high is not None and value > high * scale:
            return False
    return True


def test_wgrad_queue_walk_follows_its_rules():
    """``wgrad_queue_walk`` holds exactly where one rule of ``queue_walk`` names the
    architecture, the SM count, the selected stage (one of ``QUEUE_SELECTED_STAGES``),
    the output and a group range holding the group count, and the call's shape meets
    every optional bound of that rule.  (A CPU check.)"""
    c = HOST_PLAN_CONSTANTS
    stages = ("main", "main_wave", "main_halves_k256t", *cb.QUEUE_SELECTED_STAGES)
    outputs = ("bfloat16", "float32", "accumulate")
    for arch in cake_jit.ARCHES:
        for sms in (148, 152, 160, 212):
            for stage in stages:
                for output in outputs:
                    for groups in QUEUE_WALK_GROUPS:
                        for shape in QUEUE_WALK_SHAPES:
                            want = any(
                                rule["arch"] == arch
                                and sms in rule["sm_counts"]
                                and rule["stage"] == stage
                                and output in rule["outputs"]
                                and rule["groups"][0] <= groups <= rule["groups"][1]
                                and _queue_bounds_hold(rule, groups, shape)
                                for rule in c["queue_walk"]
                            )
                            got = cb.wgrad_queue_walk(
                                stage, output, arch, sms, groups, c, **shape
                            )
                            assert got == want, (
                                arch,
                                sms,
                                stage,
                                output,
                                groups,
                                shape,
                            )
    assert not cb.wgrad_queue_walk(
        "main_halves", "bfloat16", "sm_100a", 148, 8, {"queue_walk": []}
    )


# The rule of the optional bounds' unit checks: the bf16 overwrite of the 148-SM sm_100a
# ``main_halves`` stage at 1 to 64 groups, before any bound.
QUEUE_BOUND_RULE = {
    "arch": "sm_100a",
    "sm_counts": [148],
    "stage": "main_halves",
    "outputs": ["bfloat16"],
    "groups": [1, 64],
}
# A call inside every bound of the unit checks: 32 groups of 6144 rows, a 2048 x 4096 dW[e].
QUEUE_BOUND_SHAPE = {"total_rows": 196608, "n": 2048, "k": 4096}


def _bound_walk(bounds, groups=32, **shape):
    """``wgrad_queue_walk`` of a bf16 overwrite of ``groups`` groups on the 148-SM sm_100a
    ``main_halves`` stage under the one rule ``QUEUE_BOUND_RULE`` with ``bounds`` added, for
    ``QUEUE_BOUND_SHAPE`` with ``shape`` replacing its keywords."""
    rule = dict(QUEUE_BOUND_RULE, **bounds)
    return cb.wgrad_queue_walk(
        "main_halves",
        "bfloat16",
        "sm_100a",
        148,
        groups,
        {"queue_walk": [rule]},
        **{**QUEUE_BOUND_SHAPE, **shape},
    )


def _bound_edges(low, high):
    """``(value, inside)`` at both ends of ``[low, high]`` and one past each."""
    return [
        (low - 1, False),
        (low, True),
        (low + 1, True),
        (high - 1, True),
        (high, True),
        (high + 1, False),
    ]


# The unit cases of the optional bounds: (bound key, [min, max], groups, shape keywords, binds).
# Each bound at both ends and one past them; ``rows_per_group`` in rows at 32 groups and at 3
# (whose mean rows per group are not whole) and in groups at 196608 rows; each key with one
# end open (None), which holds every value on that side.
QUEUE_BOUND_CASES = [
    *(
        ("rows", [131072, 196608], 32, {"total_rows": v}, ok)
        for v, ok in _bound_edges(131072, 196608)
    ),
    *(
        ("rows_per_group", [4096, 6144], 32, {"total_rows": v}, ok)
        for v, ok in _bound_edges(4096 * 32, 6144 * 32)
    ),
    *(
        ("rows_per_group", [4096, 6144], 3, {"total_rows": v}, ok)
        for v, ok in _bound_edges(4096 * 3, 6144 * 3)
    ),
    *(
        ("rows_per_group", [4096, 6144], e, {"total_rows": 196608}, ok)
        for e, ok in (
            (31, False),
            (32, True),
            (33, True),
            (47, True),
            (48, True),
            (49, False),
        )
    ),
    *(("n", [2048, 4096], 32, {"n": v}, ok) for v, ok in _bound_edges(2048, 4096)),
    *(("k", [4096, 6144], 32, {"k": v}, ok) for v, ok in _bound_edges(4096, 6144)),
    *(
        ("rows", bound, 32, {"total_rows": v}, ok)
        for bound, v, ok in (
            ([None, 131072], 0, True),
            ([None, 131072], 131072, True),
            ([None, 131072], 131073, False),
            ([131072, None], 131071, False),
            ([131072, None], 131072, True),
            ([131072, None], 1 << 40, True),
        )
    ),
    *(
        ("rows_per_group", bound, 32, {"total_rows": v}, ok)
        for bound, v, ok in (
            ([None, 4096], 4096 * 32, True),
            ([None, 4096], 4096 * 32 + 1, False),
            ([4096, None], 4096 * 32 - 1, False),
            ([4096, None], 4096 * 32, True),
        )
    ),
    *(
        (key, bound, 32, {key: v}, ok)
        for key in ("n", "k")
        for bound, v, ok in (
            ([None, 4096], 4096, True),
            ([None, 4096], 4097, False),
            ([4096, None], 4095, False),
            ([4096, None], 1 << 20, True),
            ([None, None], 1, True),
        )
    ),
]


# The tile-order rules of this package's ``queue_walk`` (``QUEUE_RULE_RASTER``): (arch, SM count,
# output, groups, rows, N, K), each the one call it was timed at, bound with k blocks fastest.
# The 64-group rules (the calls of ``k512_tile_rules``) also bind the balanced row count below
# their timed call (``QUEUE_RASTER_LOW_ROWS``).
QUEUE_RASTER_CALLS = (
    ("sm_103a", 152, "float32", 16, 655360, 6144, 1024),
    ("sm_100a", 148, "float32", 16, 655360, 6144, 1024),
    ("sm_103a", 152, "bfloat16", 16, 327680, 6144, 2048),
    ("sm_103a", 152, "float32", 6, 131072, 6144, 2048),
    ("sm_100a", 148, "bfloat16", 64, 131073, 7168, 2048),
    ("sm_103a", 152, "bfloat16", 64, 131073, 7168, 2048),
)
# The lowest rows a rule of ``QUEUE_RASTER_CALLS`` binds where it is below the timed call:
# (arch, output, groups) -> rows.
QUEUE_RASTER_LOW_ROWS = {
    ("sm_100a", "bfloat16", 64): 131072,
    ("sm_103a", "bfloat16", 64): 131072,
}


def test_wgrad_queue_rule_is_the_first_rule_naming_the_call():
    """``wgrad_queue_rule`` returns the first rule of ``queue_walk`` that names the call (the
    test of ``wgrad_queue_walk``), or None, and ``wgrad_queue_walk`` holds exactly where it is
    not None.  Of two rules naming a call the first gives its tile order.  The rules with a
    tile order (``QUEUE_RULE_RASTER``) are exactly the timed calls of
    ``QUEUE_RASTER_CALLS`` (from ``QUEUE_RASTER_LOW_ROWS`` rows where given), each bound
    with k blocks fastest (0).  (A CPU check.)"""
    c = HOST_PLAN_CONSTANTS
    stages = ("main", *cb.QUEUE_SELECTED_STAGES)
    for arch in cake_jit.ARCHES:
        for sms in (148, 152, 160, 212):
            for stage in stages:
                for output in ("bfloat16", "float32", "accumulate"):
                    for groups in QUEUE_WALK_GROUPS:
                        for shape in QUEUE_WALK_SHAPES:
                            want = None
                            if stage in cb.QUEUE_SELECTED_STAGES:
                                want = next(
                                    (
                                        rule
                                        for rule in c["queue_walk"]
                                        if rule["arch"] == arch
                                        and sms in rule["sm_counts"]
                                        and rule["stage"] == stage
                                        and output in rule["outputs"]
                                        and rule["groups"][0] <= groups
                                        and groups <= rule["groups"][1]
                                        and _queue_bounds_hold(rule, groups, shape)
                                    ),
                                    None,
                                )
                            got = cb.wgrad_queue_rule(
                                stage, output, arch, sms, groups, c, **shape
                            )
                            call = (arch, sms, stage, output, groups, shape)
                            assert got is want, call
                            assert cb.wgrad_queue_walk(
                                stage, output, arch, sms, groups, c, **shape
                            ) == (got is not None)
    two = {
        "queue_walk": [
            dict(QUEUE_BOUND_RULE, **{cb.QUEUE_RULE_RASTER: 1}),
            dict(QUEUE_BOUND_RULE, **{cb.QUEUE_RULE_RASTER: 0}),
        ]
    }
    first = cb.wgrad_queue_rule(
        "main_halves", "bfloat16", "sm_100a", 148, 32, two, **QUEUE_BOUND_SHAPE
    )
    assert first[cb.QUEUE_RULE_RASTER] == 1
    assert cb.wgrad_queue_rule("main", "bfloat16", "sm_100a", 148, 32, two) is None
    pinned = [rule for rule in c["queue_walk"] if cb.QUEUE_RULE_RASTER in rule]
    assert len(pinned) == len(QUEUE_RASTER_CALLS)
    for arch, sms, output, groups, rows, n, k in QUEUE_RASTER_CALLS:
        rule = cb.wgrad_queue_rule(
            "main_halves", output, arch, sms, groups, c, total_rows=rows, n=n, k=k
        )
        assert rule is not None, (arch, output, rows)
        assert rule[cb.QUEUE_RULE_RASTER] == 0, (arch, output, rows)
        low = QUEUE_RASTER_LOW_ROWS.get((arch, output, groups), rows)
        assert rule["groups"] == [groups, groups] and rule["rows"] == [low, rows]
        assert rule["n"] == [n, n] and rule["k"] == [k, k]
        shape = {"total_rows": low, "n": n, "k": k}
        got = cb.wgrad_queue_rule("main_halves", output, arch, sms, groups, c, **shape)
        assert got is rule, (arch, output, low)


# The full scans that the indexed rule lookups replaced (``cb._rule_bucket``),
# test for test: each returns the first rule of its list that names the call,
# reading every rule.  # O14A(hcidx)
def _scan(rules, test):
    return next((rule for rule in rules if test(rule)), None)


def _scan_queue(c, arch, sms, stage, output, groups, rows, n, k, **_):
    if stage not in cb.QUEUE_SELECTED_STAGES:
        return None

    def test(rule):
        low, high = (int(v) for v in rule["groups"])
        return (
            rule["arch"] == arch
            and int(sms) in {int(v) for v in rule["sm_counts"]}
            and rule["stage"] == stage
            and output in rule["outputs"]
            and low <= int(groups) <= high
            and cb._queue_bounds_hold(rule, int(groups), rows, n, k)
        )

    return _scan(c.get("queue_walk", ()), test)


def _scan_k512(c, arch, sms, output, groups, rows, n, k, align=None, **_):
    def test(rule):
        low, high = (int(v) for v in rule["groups"])
        return (
            rule["arch"] == arch
            and int(sms) in {int(v) for v in rule["sm_counts"]}
            and output in rule["outputs"]
            and low <= int(groups) <= high
            and cb._queue_bounds_hold(rule, int(groups), rows, n, k)
            and cb._storage_class_holds(rule, align)  # O13D(t40)
        )

    return _scan(c.get("k512_tile_rules", ()), test)


def _open_groups(rule, groups):
    low, high = rule["groups"]
    return int(low) <= int(groups) and (high is None or int(groups) <= int(high))


def _scan_composed(c, arch, sms, stage, output, groups, rows, n, k, **_):
    def test(rule):
        return (
            rule["arch"] == arch
            and int(sms) in {int(v) for v in rule["sm_counts"]}
            and rule.get("stage", stage) == stage
            and output in rule["outputs"]
            and _open_groups(rule, groups)
            and cb._queue_bounds_hold(rule, int(groups), rows, n, k)
        )

    return _scan(c.get("composed_accumulate_rules", ()), test)


def _scan_det_copy(c, arch, sms, stage, output, groups, rows, n, k, **_):
    def test(rule):
        return (
            rule["arch"] == arch
            and int(sms) in {int(v) for v in rule["sm_counts"]}
            and rule["stage"] == stage
            and output in rule["outputs"]
            and _open_groups(rule, groups)
            and cb._queue_bounds_hold(rule, int(groups), rows, n, k)
        )

    return _scan(c.get("det_copy_accumulate_rules", ()), test)


def _scan_det_copy_overwrite(
    c, arch, sms, stage, output, groups, rows, n, k, align, composed, **_
):
    rules = c.get("det_copy_overwrite_rules", ())
    if composed:
        rules = [rule for rule in rules if rule.get(cb.OVERWRITE_RULE_COMPOSED)]

    def test(rule):
        return (
            rule["arch"] == arch
            and int(sms) in {int(v) for v in rule["sm_counts"]}
            and rule["stage"] == stage
            and output in rule["outputs"]
            and int(rule["align"]) == int(align)
            and _open_groups(rule, groups)
            and cb._queue_bounds_hold(rule, int(groups), rows, n, k)
        )

    return _scan(rules, test)


def _indexed(key, c, call):
    """The package's lookup of the rule list ``key`` for ``call``."""
    shape = {"total_rows": call["rows"], "n": call["n"], "k": call["k"]}
    a, s, st, o, g = (call[x] for x in ("arch", "sms", "stage", "output", "groups"))
    if key == "queue_walk":
        return cb.wgrad_queue_rule(st, o, a, s, g, c, **shape)
    if key == "k512_tile_rules":
        # O13D(t40)
        return cb.wgrad_k512_rule(a, s, g, o, c, align=call["align"], **shape)
    if key == "composed_accumulate_rules":
        return cb.wgrad_composed_rule(st, o, a, s, g, c, **shape)
    if key == "det_copy_accumulate_rules":
        return cb.wgrad_det_copy_rule(st, o, a, s, g, c, **shape)
    return cb.wgrad_det_copy_overwrite_rule(
        st, o, a, s, g, call["align"], c, composed=call["composed"], **shape
    )


RULE_SCANS = {
    "queue_walk": _scan_queue,
    "k512_tile_rules": _scan_k512,
    "composed_accumulate_rules": _scan_composed,
    "det_copy_accumulate_rules": _scan_det_copy,
    "det_copy_overwrite_rules": _scan_det_copy_overwrite,
}


def _ends(pair, scale=1):
    """Each end of a ``[min, max]`` pair (scaled), and one past it on either side."""
    found = set()
    for end in pair:
        if end is not None:
            found |= {int(end) * scale + d for d in (-1, 0, 1)}
    return found


def _inside(pair, default):
    """The low end of a ``[min, max]`` pair, else its high end, else ``default``."""
    return next((int(end) for end in pair if end is not None), default)


def _rule_calls(rules, overwrite):
    """Calls that probe ``rules``: per rule, a call at the low end of its group range
    and of each bound it has, and that call with one value changed at a time (every
    architecture, SM count, stage and output a rule of the list names, and the shipped
    ones; each end of the group range and of each bound, and one past it; no bound
    value), and for an overwrite rule both storage classes and both composed forms; for
    another list with a rule that has an ``"align"`` key, each storage class of ``out``
    and none."""
    archs = {r["arch"] for r in rules} | {"sm_100a", "sm_103a", "sm_107a"}
    smss = {int(v) for r in rules for v in r["sm_counts"]} | {148, 152, 212}
    stages = {r["stage"] for r in rules if "stage" in r}
    stages |= {"main", "main_wave", "main_halves", "main_wave_halves"}
    outputs = {o for r in rules for o in r["outputs"]}
    outputs |= {"bfloat16", "float32", "accumulate"}
    classed = any("align" in r for r in rules)  # O13D(t40)
    calls = []
    for rule in rules:
        groups = int(rule["groups"][0])
        rpg = rule.get("rows_per_group", (None, None))
        rows = _inside(rule.get("rows", (None, None)), None)
        if rows is None:
            rows = _inside(rpg, None)
            rows = 131072 if rows is None else int(rows) * groups
        base = {
            "arch": rule["arch"],
            "sms": int(rule["sm_counts"][0]),
            "stage": rule.get("stage", "main_halves"),
            "output": rule["outputs"][0],
            "groups": groups,
            "rows": rows,
            "n": _inside(rule.get("n", (None, None)), 4096),
            "k": _inside(rule.get("k", (None, None)), 2048),
            "align": int(rule.get("align", 32)),
            "composed": bool(rule.get(cb.OVERWRITE_RULE_COMPOSED)),
        }
        varied = {
            "arch": archs,
            "sms": smss,
            "stage": stages,
            "output": outputs,
            "groups": _ends(rule["groups"]) | {groups + 8},
            "rows": _ends(rule.get("rows", (None, None))) | _ends(rpg, groups),
            "n": _ends(rule.get("n", (None, None))) | {base["n"]},
            "k": _ends(rule.get("k", (None, None))) | {base["k"]},
        }
        for name in ("rows", "n", "k"):
            varied[name] = varied[name] | {None}
        if overwrite:
            varied.update(align={16, 32}, composed={False, True})
        elif classed:  # O13D(t40)
            varied["align"] = {*STORAGE_CLASSES, None}  # O13D(t40)
        calls.append(base)
        for name, values in varied.items():
            for value in sorted(values, key=repr):
                calls.append(dict(base, **{name: value}))
    return calls


@pytest.mark.parametrize("key", list(RULE_SCANS))
def test_rule_lookups_read_their_bucket(key, monkeypatch):
    """Each indexed rule lookup (``cb._rule_bucket``) returns the same rule, by
    identity, as a full scan of the whole list with the lookup's own tests, on calls
    that probe every shipped rule of the list (``_rule_calls``); a list replaced
    through ``monkeypatch.setitem`` is indexed again (a rule of the new list binds, and
    no call binds it after the shipped list is restored)."""
    c = HOST_PLAN_CONSTANTS
    rules = c.get(key, ())
    assert rules, f"no {key} rule"
    scan = RULE_SCANS[key]
    calls = _rule_calls(rules, key == "det_copy_overwrite_rules")
    bound = 0
    for call in calls:
        want = scan(c, **call)
        got = _indexed(key, c, call)
        assert got is want, (key, call)
        bound += want is not None
    assert bound > 0 and len(calls) > len(rules), (key, bound, len(calls))
    probe = {
        "arch": "sm_test",
        "sm_counts": [7],
        "stage": "main_halves",
        "outputs": ["bfloat16"],
        "groups": [1, 64],
        "align": 32,
        "copy": "main_halves_queue",
        cb.OVERWRITE_RULE_COMPOSED: True,
    }
    call = dict(_rule_calls([probe], key == "det_copy_overwrite_rules")[0])
    with monkeypatch.context() as mp:
        mp.setitem(c, key, [probe])
        assert _indexed(key, c, call) is scan(c, **call)
        assert scan(c, **call) is probe, (key, call)
    assert _indexed(key, c, call) is None
    first = _rule_calls(rules[:1], key == "det_copy_overwrite_rules")[0]
    assert _indexed(key, c, first) is scan(c, **first)


# The calls of ``k512_tile_rules`` (``wgrad_k512_rule``): (arch, SM count, groups, rows,
# N, K), the bfloat16 overwrite each rule was timed at (131073 rows; 65536 and 65537 rows at
# K 7168) and, for the 64-group rules, the balanced count below it.
K512_TILE_CALLS = (
    ("sm_100a", 148, 64, 131072, 7168, 2048),
    ("sm_100a", 148, 64, 131073, 7168, 2048),
    ("sm_103a", 152, 64, 131072, 7168, 2048),
    ("sm_103a", 152, 64, 131073, 7168, 2048),
    ("sm_103a", 152, 32, 65536, 4096, 7168),
    ("sm_103a", 152, 33, 65537, 7168, 7168),
)
# The calls of ``K512_TILE_CALLS`` whose ``queue_walk`` rule has no tile-order key (the
# plan's own order): (arch, groups, N, K).  The others bind with k blocks fastest.
K512_TILE_PLAN_ORDER = {("sm_103a", 32, 4096, 7168), ("sm_103a", 33, 7168, 7168)}
# One step off each bound of a ``K512_TILE_CALLS`` call: (rows, groups, N, K) deltas.
K512_TILE_STEPS = (
    (-2, 0, 0, 0),
    (2, 0, 0, 0),
    (0, -1, 0, 0),
    (0, 1, 0, 0),
    (0, 0, -256, 0),
    (0, 0, 256, 0),
    (0, 0, 0, -512),
    (0, 0, 0, 512),
)


def test_k512_tile_rules_bind_exactly_their_calls():
    """Each rule of ``k512_tile_rules`` names an architecture of ``k512_archs``, its SM
    counts, outputs among ``"bfloat16"`` / ``"float32"`` / ``"accumulate"``, a group
    range and only bounds of ``QUEUE_RULE_BOUNDS``.  ``select_wgrad_tile`` gives the
    512-wide k tile at each call of ``K512_TILE_CALLS`` (below
    ``k512_min_rows_per_group``) for the bfloat16 overwrite when the preparation's
    ``output`` and ``sm_count`` are passed, and the 256-wide tile without them,
    for the accumulate output, for the float32 output (except where the small-M class,
    ``wgrad_small_m``, gives it the 512-wide tile), on another SM count or architecture,
    and one step off any bound (``K512_TILE_STEPS``).  The selected stage there is
    ``main_halves``, which a ``queue_walk`` rule replaces with the queue walk (a stage the
    route serves) with k blocks fastest, or in the plan's own order at the calls of
    ``K512_TILE_PLAN_ORDER``, and a call at the row threshold keeps the 512-wide tile.
    (A CPU check.)"""
    c = HOST_PLAN_CONSTANTS
    rules = c["k512_tile_rules"]
    assert rules, "no k512_tile_rules rule"
    for rule in rules:
        assert rule["arch"] in c["k512_archs"], rule
        assert set(rule["outputs"]) <= {"bfloat16", "float32", "accumulate"}, rule
        low, high = rule["groups"]
        assert 1 <= low <= high, rule
        assert rule["sm_counts"] and all(int(v) > 0 for v in rule["sm_counts"]), rule
        keys = {"arch", "sm_counts", "outputs", "groups", "align"}  # O13W40
        bounds = set(rule) - keys
        assert bounds <= set(cb.QUEUE_RULE_BOUNDS), rule
        assert rule.get("align", cb.ACC_ALIGN) in STORAGE_CLASSES, rule  # O13W40
    name = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=512)
    for arch, sms, groups, rows, n, k in K512_TILE_CALLS:
        assert rows / groups < int(c["k512_min_rows_per_group"][arch])
        call = {"n": n, "out_dtype": "bfloat16", "output": "bfloat16", "sm_count": sms}
        assert cb.select_wgrad_tile(k, arch, rows, groups, c, **call) == 512
        rule = cb.wgrad_k512_rule(
            arch, sms, groups, "bfloat16", c, total_rows=rows, n=n, k=k
        )
        assert rule is not None, (arch, rows)
        plain = {"n": n, "out_dtype": "bfloat16"}
        assert cb.select_wgrad_tile(k, arch, rows, groups, c, **plain) == 256
        for output in ("float32", "accumulate"):
            dtype = "float32" if output == "float32" else "bfloat16"
            other = dict(call, output=output, out_dtype=dtype)
            small = dtype == "float32" and cb.wgrad_small_m(n, k, arch, rows, groups, c)
            want = 512 if small else 256
            assert cb.select_wgrad_tile(k, arch, rows, groups, c, **other) == want
        for count in (132, 144, 148, 152, 160, 212):
            if count != sms:
                other = dict(call, sm_count=count)
                assert cb.select_wgrad_tile(k, arch, rows, groups, c, **other) == 256
        assert cb.select_wgrad_tile(k, "sm_107a", rows, groups, c, **call) == 256
        for d_rows, d_groups, d_n, d_k in K512_TILE_STEPS:
            r, e, kk = rows + d_rows, groups + d_groups, k + d_k
            if r in (131072, 131073) and (e, d_n, kk) == (groups, 0, k):
                continue
            other = dict(call, n=n + d_n)
            got = cb.select_wgrad_tile(kk, arch, r, e, c, **other)
            assert got == 256, (arch, r, e, n + d_n, kk)
        stage, wave = cb.select_wgrad_stage(
            name, k, 512, arch, c, sum_m=rows, num_groups=groups, n=n
        )
        assert (stage, wave) == ("main_halves", False), (arch, stage, wave)
        assert cake_jit.stage_served(name, stage, arch)
        queue = cb.wgrad_queue_rule(
            stage, "bfloat16", arch, sms, groups, c, total_rows=rows, n=n, k=k
        )
        assert queue is not None, arch
        if (arch, groups, n, k) in K512_TILE_PLAN_ORDER:
            assert cb.QUEUE_RULE_RASTER not in queue, (arch, queue)
        else:
            assert queue[cb.QUEUE_RULE_RASTER] == 0, (arch, queue)
        assert cake_jit.stage_served(name, cb.QUEUE_STAGE, arch)
        at = int(c["k512_min_rows_per_group"][arch]) * groups
        assert cb.select_wgrad_tile(k, arch, at, groups, c, **call) == 512
    call = {"total_rows": 131073, "n": 7168, "k": 2048}
    assert cb.wgrad_k512_rule("sm_103a", None, 64, "bfloat16", c, **call) is None
    assert cb.wgrad_k512_rule("sm_103a", 152, 64, None, c, **call) is None
    none = {**c, "k512_tile_rules": []}
    call = {"n": 7168, "out_dtype": "bfloat16", "output": "bfloat16", "sm_count": 152}
    assert cb.select_wgrad_tile(2048, "sm_103a", 131073, 64, none, **call) == 256


# The storage classes a ``k512_tile_rules`` rule's ``"align"`` key may name
# (``cb._storage_class``).  # O13W40
STORAGE_CLASSES = (cb.ACC_ALIGN, cb.F32_OUT_ALIGN)  # O13W40
# The accumulate calls of the ``k512_tile_rules`` rules with an ``"align"`` key: (arch,
# SM count, groups, rows, N, K, storage class).  # O13W40
K512_CLASS_CALLS = (("sm_103a", 152, 33, 65537, 7168, 7168, cb.ACC_ALIGN),)  # O13W40


def test_k512_tile_rules_name_the_storage_class():  # O13W40
    """The ``k512_tile_rules`` rules with an ``"align"`` key are exactly the accumulate calls
    of ``K512_CLASS_CALLS``: ``select_wgrad_tile`` gives the bf16 accumulate of each call the
    512-wide k tile where ``out`` has the rule's storage class, and the 256-wide tile with the
    other class, with none (``align`` None), on another SM count or architecture and one step
    off any bound (``K512_TILE_STEPS``).  The rule changes no other output of the call: the
    bfloat16 overwrite keeps the 512-wide tile its own rule gives (any storage class) and the
    float32 accumulate the one of the small-M class.  The selected stage is ``main_halves``,
    whose ``queue_walk`` rule (the bfloat16 overwrite's, which the fused bf16 accumulate
    reads) binds the queue walk in the plan's own order.  A rule names only its own class.
    (A CPU check.)"""  # O13W40
    c = HOST_PLAN_CONSTANTS
    classed = [rule for rule in c["k512_tile_rules"] if "align" in rule]
    named = []
    for rule in classed:
        assert rule["outputs"] == ["accumulate"] and len(rule["sm_counts"]) == 1, rule
        bounds = [rule[key] for key in ("groups", "rows", "n", "k")]
        assert all(low == high for low, high in bounds), rule
        named.append(
            (rule["arch"], rule["sm_counts"][0], *(low for low, _high in bounds))
            + (rule["align"],)
        )
    assert named == list(K512_CLASS_CALLS), named
    name = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=512)

    def tile(k, arch, rows, groups, constants=c, **call):
        return cb.select_wgrad_tile(k, arch, rows, groups, constants, **call)

    for arch, sms, groups, rows, n, k, align in K512_CLASS_CALLS:
        acc = {"n": n, "out_dtype": "bfloat16", "output": "accumulate", "sm_count": sms}
        assert tile(k, arch, rows, groups, **acc, align=align) == 512
        shape = {"total_rows": rows, "n": n, "k": k, "align": align}
        rule = cb.wgrad_k512_rule(arch, sms, groups, "accumulate", c, **shape)
        assert rule is not None and rule["align"] == align, rule
        for value in (*(a for a in STORAGE_CLASSES if a != align), None):
            assert tile(k, arch, rows, groups, **acc, align=value) == 256, value
        for count in (132, 144, 148, 160, 212):
            if count != sms:
                moved = dict(acc, sm_count=count, align=align)
                assert tile(k, arch, rows, groups, **moved) == 256, count
        for part in ("sm_100a", "sm_107a"):
            assert tile(k, part, rows, groups, **acc, align=align) == 256, part
        for d_rows, d_groups, d_n, d_k in K512_TILE_STEPS:
            r, e, kk = rows + d_rows, groups + d_groups, k + d_k
            moved = dict(acc, n=n + d_n, align=align)
            assert tile(kk, arch, r, e, **moved) == 256, (arch, r, e, n + d_n, kk)
        assert cb.wgrad_small_m(n, k, arch, rows, groups, c)
        for value in (*STORAGE_CLASSES, None):
            ovw = dict(acc, output="bfloat16", align=value)
            f32 = dict(acc, out_dtype="float32", align=value)
            assert tile(k, arch, rows, groups, **ovw) == 512, value
            assert tile(k, arch, rows, groups, **f32) == 512, value
        stage, wave = cb.select_wgrad_stage(
            name, k, 512, arch, c, sum_m=rows, num_groups=groups, n=n
        )
        assert (stage, wave) == ("main_halves", False), (arch, stage, wave)
        queue = cb.wgrad_queue_rule(
            stage, "bfloat16", arch, sms, groups, c, total_rows=rows, n=n, k=k
        )
        assert queue is not None and cb.QUEUE_RULE_RASTER not in queue, (arch, queue)
        assert cake_jit.stage_served(name, cb.QUEUE_STAGE + cb.ACC_SUFFIX, arch)
    arch, sms, groups, rows, n, k, _align = K512_CLASS_CALLS[0]
    acc = {"n": n, "out_dtype": "bfloat16", "output": "accumulate", "sm_count": sms}
    for value in STORAGE_CLASSES:
        bare = {**c, "k512_tile_rules": [dict(classed[0], align=value)]}
        for got in (*STORAGE_CLASSES, None):
            want = 512 if got == value else 256
            assert tile(k, arch, rows, groups, bare, **acc, align=got) == want, got


def test_storage_class_reads_the_base_and_the_pitches():  # O13W40
    """``_storage_class`` gives ``ACC_ALIGN`` for an ``out`` whose base, row pitch and expert pitch
    the accumulate builds can add into (dense, or a view 32 bytes in), ``F32_OUT_ALIGN`` for one
    aligned to 16 bytes only (a view 16 bytes in, a row pitch 16 bytes over ``K``) and None below
    (a view 8 bytes in), for a bf16 and an fp32 ``out``; the expert pitch of a single expert is not
    read.  (A CPU check.)"""  # O13W40
    e, n, k = 3, 4, 64
    for dtype in (torch.bfloat16, torch.float32):
        size = torch.empty((), dtype=dtype).element_size()

        def at(off, shape, strides, dtype=dtype, size=size):
            buf = torch.empty(4096 // size, dtype=dtype)
            lead = (-buf.data_ptr() % 512) // size
            return buf.as_strided(shape, strides, lead + off // size)

        dense = (n * k, k, 1)
        assert cb._storage_class(at(0, (e, n, k), dense)) == cb.ACC_ALIGN, dtype
        assert cb._storage_class(at(32, (e, n, k), dense)) == cb.ACC_ALIGN, dtype
        assert cb._storage_class(at(16, (e, n, k), dense)) == cb.F32_OUT_ALIGN, dtype
        assert cb._storage_class(at(8, (e, n, k), dense)) is None, dtype
        row = k + 16 // size
        pitch = at(0, (e, n, k), (n * row, row, 1))
        assert cb._storage_class(pitch) == cb.F32_OUT_ALIGN, dtype
        odd = (n * k + 8 // size, k, 1)
        assert cb._storage_class(at(0, (e, n, k), odd)) is None, dtype
        assert cb._storage_class(at(0, (1, n, k), odd)) == cb.ACC_ALIGN, dtype


@pytest.mark.parametrize("key,bound,groups,shape,want", QUEUE_BOUND_CASES)
def test_wgrad_queue_walk_bound_edges(key, bound, groups, shape, want):
    """An optional bound of a ``queue_walk`` rule holds its value with both ends included
    and a None end open: ``"rows"`` ``total_rows``, ``"rows_per_group"``
    ``total_rows / num_groups`` compared exactly (``min * E <= total_rows <= max * E``),
    ``"n"`` ``n``, ``"k"`` ``k``.  (A CPU check.)"""
    assert _bound_walk({key: bound}, groups, **shape) == want


# The arguments each optional bound reads.
QUEUE_BOUND_ARGUMENTS = {
    "rows": ("total_rows",),
    "rows_per_group": ("total_rows",),
    "n": ("n",),
    "k": ("k",),
}


@pytest.mark.parametrize("key", cb.QUEUE_RULE_BOUNDS)
def test_wgrad_queue_walk_bound_needs_its_arguments(key):
    """A rule with an optional bound never matches a call that leaves the argument the bound
    reads as None (the default), even where the bound holds any value; the arguments it does
    not read may be None.  (A CPU check.)"""
    assert tuple(QUEUE_BOUND_ARGUMENTS) == cb.QUEUE_RULE_BOUNDS
    every = {key: [None, None]}
    assert _bound_walk(every)
    for name in QUEUE_BOUND_ARGUMENTS[key]:
        assert not _bound_walk(every, **{name: None}), name
    others = {
        name: None
        for name in QUEUE_BOUND_SHAPE
        if name not in QUEUE_BOUND_ARGUMENTS[key]
    }
    assert _bound_walk(every, **others), others


def test_wgrad_queue_walk_bounds_combine():
    """A rule binds only where every bound it has holds and its other fields name the call;
    one matching rule of several binds; a rule with no bound matches a call that gives no
    shape (the keywords' defaults).  (A CPU check.)"""
    every = {
        "rows": [131072, 196608],
        "rows_per_group": [4096, 6144],
        "n": [2048, 2048],
        "k": [4096, None],
    }
    assert _bound_walk(every)
    assert not _bound_walk(every, total_rows=196609)
    assert not _bound_walk(every, groups=31)
    assert not _bound_walk(every, n=2304)
    assert not _bound_walk(every, k=3584)
    rule = dict(QUEUE_BOUND_RULE, rows=[0, None])
    for stage, output, arch, sms, groups in (
        ("main_wave_halves", "bfloat16", "sm_100a", 148, 32),
        ("main_halves", "float32", "sm_100a", 148, 32),
        ("main_halves", "bfloat16", "sm_103a", 148, 32),
        ("main_halves", "bfloat16", "sm_100a", 152, 32),
        ("main_halves", "bfloat16", "sm_100a", 148, 65),
    ):
        assert not cb.wgrad_queue_walk(
            stage,
            output,
            arch,
            sms,
            groups,
            {"queue_walk": [rule]},
            **QUEUE_BOUND_SHAPE,
        ), (stage, output, arch, sms, groups)
    two = {"queue_walk": [dict(QUEUE_BOUND_RULE, rows=[0, 1]), dict(QUEUE_BOUND_RULE)]}
    assert cb.wgrad_queue_walk(
        "main_halves", "bfloat16", "sm_100a", 148, 32, two, **QUEUE_BOUND_SHAPE
    )
    assert cb.wgrad_queue_walk(
        "main_halves",
        "bfloat16",
        "sm_100a",
        148,
        32,
        {"queue_walk": [QUEUE_BOUND_RULE]},
    )


def test_workspace_arguments_of_the_argument_plans():
    """``sched`` is followed by ``c0``, ``c1`` (a queue-walk program's ``sched``, its tile
    counters, is its last argument before the grid, as is the deterministic copy's of
    the queue walk); ``wave_sync`` by ``wave_mode``; ``tail_sums`` by
    ``tail_tickets``.  The 512-wide k tile's stages take the split tail's slots and
    tickets and no partials, but for the deterministic copies (``_det_copy``), which take
    the partials; every other program takes no tail slots."""
    # The queue walk's stage, its accumulate stage, that stage's unaligned-C build and its
    # deterministic copy, and the copy of the overwrite queue walk.
    queue_acc = cb.QUEUE_STAGE + cb.ACC_SUFFIX
    queue_stages = {
        cb.QUEUE_STAGE,
        queue_acc,
        queue_acc + cb.ACC_C4_SUFFIX,
        queue_acc + cb.DET_COPY_SUFFIX,
        cb.QUEUE_STAGE + cb.DET_COPY_SUFFIX,  # O13D
    }
    queue_programs = {
        stage["program"]
        for route in ROUTES.values()
        for stage in route["stages"]
        if stage["name"] in queue_stages
    }
    for program_name, program in PROGRAMS.items():
        plan = [tuple(item) for item in program["arg_plan"]]
        if program_name in queue_programs:
            at = plan.index(("buffer", "sched"))
            assert all(kind == "grid" for kind, _ in plan[at + 1 :]), program_name
            assert ("parameter", "c0") not in plan, program_name
            plan = plan[:at] + plan[at + 1 :]
        for buffer, following in (
            ("sched", [("parameter", "c0"), ("parameter", "c1")]),
            ("wave_sync", [("parameter", "wave_mode")]),
            ("tail_sums", [("buffer", "tail_tickets")]),
        ):
            if ("buffer", buffer) in plan:
                at = plan.index(("buffer", buffer))
                assert plan[at + 1 : at + 1 + len(following)] == following
    for name, route in ROUTES.items():
        for stage in route["stages"]:
            program = PROGRAMS[stage["program"]]
            plan = [tuple(item) for item in program["arg_plan"]]
            tile_k = _tile_k(name)
            one_launch = (
                route["op"] == "wgrad"
                and not _det_copy(stage["name"])
                and any(
                    cb.wgrad_ordered_tail(tile_k, arch)
                    or cb.wgrad_unordered_tail(tile_k, arch)
                    for arch in program["arches"]
                )
            )
            assert (("buffer", "tail_sums") in plan) == one_launch, (name, stage)
            if one_launch:
                assert ("buffer", "partials") not in plan
            if stage["name"] in ("main_wave", "main_wave_halves"):
                assert ("buffer", "wave_sync") in plan
    assert set(cb.SIZED_STREAM_WORKSPACES) <= set(cb.STREAM_WORKSPACES)


def test_overwrite_copies_are_the_shipped_set():
    """The registry serves exactly the deterministic copies of the overwrite builds of
    ``SHIPPED_OVERWRITE_COPIES`` (``cake_backend`` module docstring, overwrite copies; the
    lead twin routes mirror them).  A main stage's copy (``<stage>`` + ``DET_COPY_SUFFIX``)
    is served where its stage is (same route and architecture), with the tail reduce at
    the 512-wide k tile (``TAIL_REDUCE_ST``); each copy takes the two-launch tail's
    ``partials`` and no slots or tickets, and no new name contains ``det`` (the
    reproducibility suite checks each copy against the deterministic package's build it
    copies and the launches it plans).  Every ``det_copy_overwrite_rules`` rule names an
    architecture, its SM counts, one output, a selected stage of
    ``QUEUE_SELECTED_STAGES``, a storage class of ``OVERWRITE_CLASSES``, a group range, a
    copy of ``OVERWRITE_COPY_FORMS`` whose route serves it and ``TAIL_REDUCE_ST`` on the
    rule's architecture, and only the bounds of ``QUEUE_RULE_BOUNDS`` and the tile order
    ``QUEUE_RULE_RASTER`` (0 or 1) besides, and the optional ``OVERWRITE_RULE_COMPOSED`` key
    (a bool, true only on a rule of the ``ACC_ALIGN`` class).  (A CPU check of the
    registry.)"""
    found = _overwrite_copy_bindings()
    shipped = [
        (name, stage, arch)
        for name, arches in SHIPPED_OVERWRITE_COPIES.items()
        for arch, stages in arches.items()
        for stage in stages
    ]
    assert sorted(found) == sorted(shipped)
    for name, stage, arch in found:
        binding = cake_jit.stage_binding(name, stage, arch)
        program = PROGRAMS[binding["program"]]
        plan = [tuple(item) for item in program["arg_plan"]]
        assert ("buffer", "partials") in plan, (name, stage, arch)
        assert ("buffer", "tail_sums") not in plan, (name, stage, arch)
        assert ("buffer", "tail_tickets") not in plan, (name, stage, arch)
        for label in (name, stage, binding["program"], program["library"]):
            assert "det" not in label.lower(), label
        if stage != cb.TAIL_REDUCE_ST:
            form = stage.removesuffix(cb.DET_COPY_SUFFIX)
            assert form in OVERWRITE_COPY_FORMS, (name, stage)
            assert cake_jit.stage_served(name, form, arch), (name, stage, arch)
            assert cake_jit.stage_served(name, cb.TAIL_REDUCE_ST, arch), (name, arch)
    rules = HOST_PLAN_CONSTANTS["det_copy_overwrite_rules"]
    assert rules, "no det_copy_overwrite_rules rule"
    keys = {"arch", "sm_counts", "stage", "outputs", "align", "groups", "copy"}
    optional = set(cb.QUEUE_RULE_BOUNDS) | {cb.QUEUE_RULE_RASTER}
    optional.add(cb.OVERWRITE_RULE_COMPOSED)  # O14A(k0bc)
    for rule in rules:
        assert keys <= set(rule) and set(rule) - keys <= optional, rule
        assert rule["stage"] in cb.QUEUE_SELECTED_STAGES, rule
        assert rule["copy"] in OVERWRITE_COPY_FORMS, rule
        assert int(rule["align"]) in cb.OVERWRITE_CLASSES, rule
        assert rule.get(cb.QUEUE_RULE_RASTER, 0) in (0, 1), rule
        # O14A(k0bc)
        assert rule.get(cb.OVERWRITE_RULE_COMPOSED, False) in (False, True), rule
        if rule.get(cb.OVERWRITE_RULE_COMPOSED):  # O14A(k0bc)
            assert int(rule["align"]) == cb.ACC_ALIGN, rule  # O14A(k0bc)
        low, high = rule["groups"]
        assert 1 <= low and (high is None or low <= high), rule
        assert rule["sm_counts"] and all(int(v) > 0 for v in rule["sm_counts"]), rule
        assert len(rule["outputs"]) == 1, rule
        name = cake_jit.record_name("wgrad", out_dtype=rule["outputs"][0], tile_k=512)
        copy = cb.wgrad_det_copy_overwrite_stage(rule)
        assert cake_jit.stage_served(name, copy, rule["arch"]), rule
        assert cake_jit.stage_served(name, cb.TAIL_REDUCE_ST, rule["arch"]), rule


def test_every_program_argument_is_bound_by_the_host():
    """Every name in the argument plan of every program a route binds is one the host
    binding of that stage gives (``bindable_arguments``: the binding's arguments, the
    stream workspaces, the row bases of its operands and the grid), with the kind the
    binding passes; so a rendered program that takes a new argument fails here, on the
    CPU, instead of at its first launch."""
    for name, route in ROUTES.items():
        for stage in route["stages"]:
            program = PROGRAMS[stage["program"]]
            allowed = cb.bindable_arguments(route["op"], stage["name"])
            for kind, arg in program["arg_plan"]:
                where = (name, stage["name"], stage["program"], kind, arg)
                assert arg in allowed, where
                if kind == "grid" or arg in cb.GRID_ARGUMENTS:
                    assert kind == "grid" and arg in cb.GRID_ARGUMENTS, where
                if arg in cb.ROW_BASES or arg in cb.STREAM_WORKSPACES:
                    assert kind == "buffer", where
                if arg in ("A", "B"):
                    assert kind == "tma_buffer", where


def test_row_base_arguments():
    """Where the build never reads a row base (not ``ROW_BASE_READ_ARCHS``) the row base of
    an operand is a one-element view at its first element, whatever its row stride (no
    copy); where the build reads it, the operand itself when its rows are dense (a single
    row may have any stride), else the flat span of its rows from its first element to
    its last (no copy; the build reads it at the row pitch the binding passes, ``lda`` /
    ``ldb``)."""
    padded = torch.zeros(5, 136, dtype=torch.bfloat16)[1:, 8:72]
    for arch in ("sm_100a", "sm_103a", "sm_107a"):
        if arch in cb.ROW_BASE_READ_ARCHS:
            continue
        view = cb._row_base(padded, arch)
        assert view.shape == (1,) and view.is_contiguous(), arch
        assert view.data_ptr() == padded.data_ptr(), arch
    for arch in cb.ROW_BASE_READ_ARCHS:
        dense = torch.zeros(4, 64, dtype=torch.bfloat16)
        assert cb._row_base(dense, arch) is dense
        single = torch.zeros(1, 128, dtype=torch.bfloat16)[:, :64]
        assert cb._row_base(single, arch) is single
        span = cb._row_base(padded, arch)
        assert span.shape == (3 * 136 + 64,) and span.stride() == (1,), arch
        assert span.is_contiguous() and span.data_ptr() == padded.data_ptr(), arch
        assert span[-1].data_ptr() == padded[-1, -1].data_ptr(), arch


class _NoModule:
    """A stand-in for a loaded program module: every entry is a no-op."""

    def __getattr__(self, name):
        return lambda *args: None


def test_bind_accepts_row_strided_operands_of_the_row_base_programs(monkeypatch):
    """``_bind`` binds every program of the registry that takes row bases for row-strided
    operands (the leading columns of wider tensors): on an architecture whose build never
    reads them the row base is a one-element view at the operand's first element; on one
    whose build reads them (``ROW_BASE_READ_ARCHS``) a row-strided operand is bound as the
    flat span of its rows and a dense one as is.  Static: the rendered tables, no program
    is loaded."""
    monkeypatch.setattr(cb, "load_module", lambda *args, **kwargs: _NoModule())
    bound = 0
    for name, route in ROUTES.items():
        for stage in route["stages"]:
            program = PROGRAMS[stage["program"]]
            plan_args = [arg for _kind, arg in program["arg_plan"]]
            rows = [arg for arg in plan_args if arg in cb.ROW_BASES]
            if not rows:
                continue
            host = cb.HOST_ARGUMENTS[cb.host_binding(route["op"], stage["name"])]
            # ``m_begin`` goes to a lead twin only (``_bind`` refuses it elsewhere).
            if cb.M_BEGIN not in plan_args:
                host = host - {cb.M_BEGIN}
            for arch in program["arches"]:
                if arch not in route["arches"]:
                    continue
                kwargs = dict.fromkeys(host, 0)
                kwargs["A"] = torch.zeros(16, 80, dtype=torch.bfloat16)[:, :64]
                kwargs["B"] = torch.zeros(16, 144, dtype=torch.bfloat16)[:, :128]
                kwargs["grid"] = [1, 1, 1]
                launch = cb._bind(name, stage["name"], kwargs, arch)
                for arg in rows:
                    value = launch.arguments[plan_args.index(arg)]
                    operand = kwargs[cb.ROW_BASES[arg]]
                    assert value.data_ptr() == operand.data_ptr(), (name, arch, arg)
                    if arch in cb.ROW_BASE_READ_ARCHS:
                        span = (operand.size(0) - 1) * operand.stride(0) + operand.size(
                            1
                        )
                        assert value.shape == (span,) and value.is_contiguous()
                    else:
                        assert value.shape == (1,) and value.is_contiguous()
                if arch in cb.ROW_BASE_READ_ARCHS:
                    dense = dict(
                        kwargs, A=kwargs["A"].contiguous(), B=kwargs["B"].contiguous()
                    )
                    launch = cb._bind(name, stage["name"], dense, arch)
                    for arg in rows:
                        value = launch.arguments[plan_args.index(arg)]
                        assert value is dense[cb.ROW_BASES[arg]], (name, arch, arg)
                bound += 1
    if not bound:
        pytest.skip("no program of the registry takes row bases")


@pytest.mark.parametrize("arch,sm_count", ARCH_SM_COUNTS)
def test_changed_shapes_grow_the_tail_at_every_sm_count(arch, sm_count):
    """Both ``CHANGED_SHAPES`` split their ordered one-launch tail over ``K512_E3``,
    and the second needs strictly more tail slots and tickets than the first, so the
    changed-shapes test replaces the kept buffers at every SM count."""
    small, large = (
        _wgrad_plan(K512_E3, n, k, arch, sm_count)[1] for n, k in CHANGED_SHAPES
    )
    for plan in (small, large):
        assert plan["ordered_tail"] and plan["tail_splits"] > 1, plan
        assert not plan["unordered_tail"], plan
    assert large["tail_sum_elems"] > small["tail_sum_elems"]
    assert large["tail_ticket_words"] > small["tail_ticket_words"]


@pytest.mark.parametrize("arch,sm_count", ARCH_SM_COUNTS)
def test_group_count_sweep_splits_the_tail_at_every_sm_count(arch, sm_count):
    """At ``GROUP_SHAPE`` every group count of the sweep takes the 512-wide k tile with
    the ordered one-launch tail, and at least one splits it."""
    splits = {}
    for groups in GROUP_COUNTS:
        sizes = _ragged(groups, GROUP_ROWS, seed=groups)
        _stage, plan = _wgrad_plan(sizes, *GROUP_SHAPE, arch, sm_count)
        assert plan["tile_k"] == 512 and plan["ordered_tail"], (groups, plan)
        splits[groups] = plan["tail_splits"]
    assert max(splits.values()) > 1, splits


# ---------------------------------------------------------------------------
# GPU correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sizes,n,k", [(RAGGED_E4, 512, 256), (RAGGED_E6, 1024, 512), (TINY_E5, 256, 64)]
)
def test_fwd_matches_reference(sizes, n, k, record_property):
    device = _require_program("fwd")

    def draw(d):
        x, w, _g, offs = _inputs(sizes, n, k, device, seed=d.seed)
        out = pkg.cake_moe_grouped_gemm_nondet_train_forward(x, w, offs)
        assert out.shape == (sum(sizes), n)
        d.op("Y", out, "fwd", x, w, sizes)

    judge_draws(record_property, draw, seed=0)


@pytest.mark.parametrize(
    "sizes,n,k", [(RAGGED_E4, 256, 512), (RAGGED_E6, 1024, 512), (TINY_E5, 64, 256)]
)
def test_dgrad_matches_reference(sizes, n, k, record_property):
    device = _require_program("dgrad")

    def draw(d):
        _x, w, g, offs = _inputs(sizes, n, k, device, seed=d.seed)
        out = pkg.cake_moe_grouped_gemm_nondet_train_dgrad(g, w, offs)
        assert out.shape == (sum(sizes), k)
        d.op("dX", out, "dgrad", g, w, sizes)

    judge_draws(record_property, draw, seed=0)


# Eight ragged groups (one empty, one of one row) averaging 1614 rows, below every
# architecture's ``k512_min_rows_per_group``, with K a multiple of 512.
K512_RULE_SIZES = [2000, 0, 2100, 1, 2600, 3001, 513, 2700]


@pytest.mark.parametrize("queue", [False, True], ids=["stage", "queue"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_wgrad_k512_tile_rule_gives_the_512_wide_tile(
    out_dtype, queue, monkeypatch, record_property
):
    """A ``k512_tile_rules`` rule (forced here for the device's architecture, its SM
    count and the output, at any group count) gives a call below
    ``k512_min_rows_per_group`` the 512-wide k tile; without it, or with a rule for the
    other output, the call keeps the 256-wide tile.  The bound launch has the stages and
    the plan of the same call with the threshold lowered to its rows; judged against the
    naive BF16 tier and run to run, it gives that launch's bits.  With ``queue`` a
    ``queue_walk`` rule with k blocks fastest (forced for the selected ``main_halves``
    stage, as the shipped rules of the ``k512_tile_rules`` calls) binds the queue walk
    on both launches."""
    device = _require_program("wgrad", out_dtype)
    _fresh_stream_workspaces(monkeypatch)
    arch = SUPPORTED_COMPUTE_CAPABILITIES[torch.cuda.get_device_capability(device)]
    if arch not in HOST_PLAN_CONSTANTS["k512_archs"]:
        pytest.skip(f"no 512-wide k tile on {arch}")
    case = _Case(K512_RULE_SIZES, 1024, 2048, device, seed=23)
    if queue:
        name = cake_jit.record_name(
            "wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512
        )
        if not cake_jit.stage_served(name, cb.QUEUE_STAGE, arch):
            pytest.skip(f"no queue walk on {arch}")
        walk = {
            "arch": arch,
            "sm_counts": [cb.sm_count(device)],
            "stage": "main_halves",
            "outputs": [DTYPE_NAMES[out_dtype]],
            "groups": [1, 1 << 30],
            cb.QUEUE_RULE_RASTER: 0,
        }
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "queue_walk", [walk])
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "k512_tile_rules", [])
    plain = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    assert plain.plan["tile_k"] == 256, plain.plan
    rule = {
        "arch": arch,
        "sm_counts": [cb.sm_count(device)],
        "outputs": [DTYPE_NAMES[out_dtype]],
        "groups": [1, 1 << 30],
    }
    flip = "float32" if out_dtype == torch.bfloat16 else "bfloat16"
    other = dict(rule, outputs=[flip])
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "k512_tile_rules", [other])
    kept = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    assert kept.plan["tile_k"] == 256, kept.plan
    # A new dict, not an in-place change: the route memo keys on the identity of every
    # value of the constants, and this test has prepared the call before.
    min_rows = {**HOST_PLAN_CONSTANTS["k512_min_rows_per_group"], arch: 1}
    with monkeypatch.context() as low:
        low.setitem(HOST_PLAN_CONSTANTS, "k512_min_rows_per_group", min_rows)
        lowered = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    assert lowered.plan["tile_k"] == 512, lowered.plan
    if queue:
        assert lowered.stages[0] == cb.QUEUE_STAGE, lowered.stages
        assert lowered.plan["raster_rows"] == 0, lowered.plan
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "k512_tile_rules", [rule])
    launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    assert launch.stages == lowered.stages, (launch.stages, lowered.stages)
    assert launch.plan == lowered.plan, (launch.plan, lowered.plan)

    def after():
        out = launch.out.clone()
        torch.cuda.synchronize()
        bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[out.dtype]
        assert torch.equal(lowered.launch().view(bits), out.view(bits))

    _judge_launch(record_property, "wgrad", launch, case, launches=2, then=after)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "sizes,n,k",
    [
        (RAGGED_E4, 512, 256),
        (RAGGED_E6, 512, 256),
        (TINY_E5, 256, 512),
        (LONG_E3, 512, 1024),
    ],
)
def test_wgrad_matches_reference(sizes, n, k, out_dtype, record_property):
    """On every draw the first launch is judged against the naive tier; every repeat
    (the output refilled with NaN, the split-tail slots poisoned) gives its bits."""
    device = _require_program("wgrad", out_dtype)
    case = _Case(sizes, n, k, device)
    launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)

    def check(d, out):
        assert out.shape == (len(sizes), n, k) and out.dtype == out_dtype
        _empty_groups_zero(d, out, sizes)

    _judge_repeats(record_property, "wgrad", launch, case, REPEATS, check=check)


@pytest.mark.parametrize("op", ["fwd", "dgrad"])
@pytest.mark.parametrize("groups", GROUP_COUNTS)
def test_group_counts_match_reference(groups, op, record_property):
    """``fwd`` and ``dgrad`` at E in {1, 4, 8, 16, 32} over ragged groups (an empty and a
    one-row group from E = 4) averaging ``GROUP_ROWS`` rows."""
    device = _require_program(op)
    sizes = _ragged(groups, GROUP_ROWS, seed=groups)
    n, k = GROUP_SHAPE

    def draw(d):
        x, w, g, offs = _inputs(sizes, n, k, device, seed=d.seed)
        if op == "fwd":
            out = pkg.cake_moe_grouped_gemm_nondet_train_forward(x, w, offs)
        else:
            out = pkg.cake_moe_grouped_gemm_nondet_train_dgrad(g, w, offs)
        d.op(OUT_NAMES[op], out, op, *_operands(op, x, w, g), sizes)

    judge_draws(record_property, draw, seed=groups)


def test_dgrad_evict_first_gives_the_wide_tile_bits(monkeypatch, record_property):
    """Where ``dgrad_evict_first`` holds, the data gradient launches the evict-first
    twin of its wide tile (``main_wide_ef``: on sm_100a the domain-scheduled twin, on
    sm_107a the A-collector twin).  The cache policy changes no arithmetic: the
    output meets the naive tier, and its bits are those of the wide tile and of the
    256-column tile."""
    device = _require_program("dgrad")
    c = HOST_PLAN_CONSTANTS
    # The call (N 1088, K 4096) lies in the sm_100a boxes of wide_ts22_boxes: clear
    # them, so the call takes the stage this test checks.
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "wide_ts22_boxes", {})
    arch = _arch(device)
    # A reduction over every architecture's ``dgrad_evict_first_skip_max_n``.
    n, k = 1088, int(c["dgrad_evict_first_min_k"])
    sizes = EVICT_FIRST_E2
    assert sum(sizes) // len(sizes) >= max(
        int(v) for v in c["dgrad_evict_first_min_rows"].values()
    )
    assert n > max(c["dgrad_evict_first_skip_max_n"].values(), default=0)
    case = _Case(sizes, n, k, device)
    w, g, offs = case.w, case.g, case.offs
    launch = prepare_dgrad(g, w, offs)
    name = launch.record_name
    ef = arch in c["dgrad_evict_first_archs"] and cake_jit.stage_served(
        name, "main_wide_ef", arch
    )
    wide = arch in c["wide_dgrad_archs"] and cake_jit.stage_served(
        name, "main_wide", arch
    )
    ts33 = (
        wide
        and not ef
        and cb.dgrad_wide_ts33(k, arch, sum(sizes), len(sizes), c, n=n)
        and cake_jit.stage_served(name, "main_wide_ts33", arch)
    )
    assert ef == (arch in c["dgrad_evict_first_archs"]), arch
    assert _unposted(launch.stages)[0] == (
        "main_wide_ef"
        if ef
        else "main_wide_ts33"
        if ts33
        else "main_wide"
        if wide
        else "main"
    )

    def after():
        torch.cuda.synchronize()
        if not ef:
            pytest.skip(f"no evict-first data-gradient tile on {arch}")
        monkeypatch.setitem(
            HOST_PLAN_CONSTANTS,
            "dgrad_evict_first_min_rows",
            dict.fromkeys(c["dgrad_evict_first_min_rows"], 1 << 30),
        )
        plain = prepare_dgrad(g, w, offs)
        assert _unposted(plain.stages)[0] == "main_wide"
        assert plain.plan["tile_n"] == launch.plan["tile_n"]
        torch.cuda.synchronize()
        assert torch.equal(plain.launch(), launch.out)
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "wide_dgrad_archs", [])
        narrow = prepare_dgrad(g, w, offs)
        assert _unposted(narrow.stages)[0] == "main"
        torch.cuda.synchronize()
        assert torch.equal(narrow.launch(), launch.out)

    _judge_launch(record_property, "dgrad", launch, case, launches=2, then=after)


@pytest.mark.parametrize("sizes", [RAGGED_E6, EVICT_FIRST_E2], ids=["ragged", "long"])
def test_fwd_evict_first_gives_the_wide_tile_bits(sizes, monkeypatch, record_property):
    """Where ``fwd_evict_first`` holds (a long reduction, the gate/up projection), the
    forward pass launches the twin of its wide tile that loads X and stores Y with the
    L2 evict-first policy (``main_wide_ef``), whatever the group sizes (an empty group
    and a one-row group among them).  The cache policy changes no arithmetic: five
    launches and a CUDA-graph replay give one set of output bits, those of the wide
    tile and of the 256-column tile."""
    device = _require_program("fwd")
    c = HOST_PLAN_CONSTANTS
    arch = _arch(device)
    n, k = 2 * int(c["wide_block_n"]), int(c["fwd_evict_first_min_k"])
    case = _Case(sizes, n, k, device)
    x, w, offs = case.x, case.w, case.offs
    launch = prepare_fwd(x, w, offs)
    name = launch.record_name
    wide = arch in c["wide_fwd_archs"] and cake_jit.stage_served(
        name, "main_wide", arch
    )
    ef = (
        wide
        and _evict_first("fwd", k, arch, sum(sizes), len(sizes), c)
        and cake_jit.stage_served(name, "main_wide_ef", arch)
    )
    if arch in c["fwd_evict_first_archs"]:
        assert ef, (name, arch)
    ts33 = (
        wide
        and not ef
        and cb.fwd_wide_ts33(k, arch, sum(sizes), len(sizes), c)
        and cake_jit.stage_served(name, "main_wide_ts33", arch)
    )
    assert _unposted(launch.stages)[0] == (
        "main_wide_ef"
        if ef
        else "main_wide_ts33"
        if ts33
        else "main_wide"
        if wide
        else "main"
    )

    def after():
        first = launch.out.view(torch.int16).clone()
        torch.cuda.synchronize()
        if not ef:
            pytest.skip(f"no X / Y evict-first forward tile on {arch}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch.launch()
        launch.out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(launch.out.view(torch.int16), first)
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "fwd_evict_first_archs", [])
        plain = prepare_fwd(x, w, offs)
        assert _unposted(plain.stages)[0] == "main_wide"
        assert plain.plan["tile_n"] == launch.plan["tile_n"]
        torch.cuda.synchronize()
        assert torch.equal(plain.launch().view(torch.int16), first)
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "wide_fwd_archs", [])
        narrow = prepare_fwd(x, w, offs)
        assert _unposted(narrow.stages)[0] == "main"
        torch.cuda.synchronize()
        assert torch.equal(narrow.launch().view(torch.int16), first)

    _judge_launch(record_property, "fwd", launch, case, launches=5, then=after)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_wgrad_group_counts_match_reference(out_dtype, monkeypatch, record_property):
    """The weight gradient at E in {1, 4, 8, 16, 32} over the groups of
    ``test_group_counts_match_reference``: every group count takes the 512-wide k tile
    with the ordered one-launch tail, at least one splits it on this device, the first
    launch of every draw is judged, every repeat (output refilled, slots poisoned) gives
    its bits, and a split tail's tickets rest at zero."""
    device = _require_program("wgrad", out_dtype)
    _fresh_stream_workspaces(monkeypatch)
    n, k = GROUP_SHAPE
    splits = {}
    missed = []  # the naive-tier misses of every group count, raised last
    for groups in GROUP_COUNTS:
        sizes = _ragged(groups, GROUP_ROWS, seed=groups)
        case = _Case(sizes, n, k, device, seed=groups)
        launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
        plan = launch.plan
        assert plan["tile_k"] == 512 and plan["ordered_tail"], (groups, plan)
        assert not launch.order_varying, plan

        def check(d, out, sizes=sizes):
            _empty_groups_zero(d, out, sizes)

        _judge_repeats(
            record_property,
            "wgrad",
            launch,
            case,
            REPEATS,
            name=f"dW(E{groups})",
            check=check,
            misses=missed,
        )
        splits[groups] = plan["tail_splits"]
        if plan["tail_splits"] > 1:
            torch.cuda.synchronize()
            _assert_tail_at_rest(device)
    assert max(splits.values()) > 1, (
        f"no group count splits the ordered tail on this device: {splits}"
    )
    raise_misses(missed)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("form", K512_FORMS)
def test_ordered_tail_forms_match_reference(
    form, out_dtype, monkeypatch, record_property
):
    """Every 512-wide k tile form the device's architecture serves, on a shape whose plan
    splits its tail: the launch is one kernel with the ordered one-launch tail, the first
    launch of every draw meets the naive tier with the empty group exact zeros, every
    repeat (the output refilled with NaN, then with garbage bytes; the stream's tail
    slots poisoned before every launch) gives its bits, and the stream's tail tickets
    rest at zero after the launches."""
    device = _require_program("wgrad", out_dtype)
    _fresh_stream_workspaces(monkeypatch)
    arch = _arch(device)
    if not _force_form(monkeypatch, form, arch):
        pytest.skip(f"no {form} weight-gradient build on {arch}")
    sizes = K512_E3
    shape = _split_tail_shape(device, sizes, _form_ks(form))
    assert shape is not None, f"no candidate shape splits the {form} tail"
    n, k = shape
    case = _Case(sizes, n, k, device, seed=21)
    launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    plan = launch.plan
    assert plan["tile_k"] == 512 and launch.stages == (form,), (launch.stages, plan)
    assert plan["ordered_tail"] and not plan["unordered_tail"], plan
    assert plan["tail_splits"] > 1 and plan["launches"] == 1, plan
    assert not launch.order_varying
    assert {"tail_sums", "tail_tickets"} <= _workspace_kinds(launch)

    def check(d, out):
        _empty_groups_zero(d, out, sizes)

    def after():
        torch.cuda.synchronize()
        _assert_tail_at_rest(device)
        sums = cb.stream_workspace("tail_sums", device)
        tickets = cb.stream_workspace("tail_tickets", device)
        assert sums.dtype == torch.float32 and sums.numel() >= plan["tail_sum_elems"]
        assert plan["tail_sum_elems"] == (
            plan["num_tail"]
            * plan["tail_splits"]
            * int(HOST_PLAN_CONSTANTS["cluster_m"])
            * plan["tail_tile_k"]
        )
        assert tickets.dtype == torch.uint32
        assert tickets.numel() >= plan["tail_ticket_words"]
        print(
            f"ORDERED form={form} arch={arch} n={n} k={k} splits={plan['tail_splits']} "
            f"num_tail={plan['num_tail']}"
        )

    _judge_repeats(
        record_property,
        "wgrad",
        launch,
        case,
        REPEATS,
        fills=(None, GARBAGE_BYTE),
        check=check,
        then=after,
    )


# Group sizes the overwrite-copy cases search for a shape (``_overwrite_copy_case``).
OVERWRITE_COPY_SIZES = (K512_E3, RAGGED_E4) + tuple(
    [300 * m, 0, 1, 700 * m] for m in (4, 8, 16)
)
# The overwrite-copy GPU cases: (selected stage, copy, storage class, output).  The copy
# of ``main_wave_halves`` bound at ``main_halves`` into a 16-byte class ``out`` is the
# deterministic package's off-32 stage.
OVERWRITE_COPY_GPU_CASES = (
    ("main_halves", "main_halves", 32, torch.float32),
    ("main_halves", "main_halves", 16, torch.float32),
    ("main_halves", cb.QUEUE_STAGE, 32, torch.float32),
    ("main_halves", cb.QUEUE_STAGE, 32, torch.bfloat16),
    ("main_halves", cb.QUEUE_STAGE, 16, torch.bfloat16),  # O14A(k0b)
    ("main_wave_halves", "main_wave_halves", 32, torch.float32),
    ("main_wave_halves", cb.QUEUE_STAGE, 32, torch.float32),
    ("main_halves", "main_wave_halves", 16, torch.float32),
)


def _class_out(e, n, k, dtype, device, align, fill_bits):
    """An ``[e, n, k]`` view of a larger buffer whose every element holds ``fill_bits``:
    its base ``align`` bytes past a 512-byte aligned base (32: ``ACC_ALIGN``-byte aligned,
    16: ``F32_OUT_ALIGN``-byte aligned only).  Returns ``(out, buffer)``."""
    size = torch.empty((), dtype=dtype).element_size()
    pad = 64 // size
    buffer = torch.empty(e * n * k + 2 * pad, dtype=dtype, device=device)
    assert buffer.data_ptr() % 512 == 0, buffer.data_ptr()
    buffer.view(_BIT_VIEWS[dtype]).fill_(fill_bits)
    start = align // size
    out = buffer[start : start + e * n * k].view(e, n, k)
    assert cb._out_class(out) == align, (align, out.data_ptr() % 512)
    return out, buffer


def _overwrite_copy_case(device, form, copy, split, out_dtype):
    """``(sizes, n, k)``: group sizes of ``OVERWRITE_COPY_SIZES`` and a shape on which
    ``device`` selects ``form`` on the 512-wide k tile (the constants as the test set
    them) and the deterministic package's two-launch plan splits the tail (``split``) or
    does not, within the 32-bit element addressing; None when no candidate does."""
    arch, sms = _arch(device), cb.sm_count(device)
    name = cake_jit.record_name("wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512)
    reduce = cake_jit.stage_binding(name, cb.TAIL_REDUCE_ST, arch)["program"]
    threads = int(PROGRAMS[reduce]["launch"]["block"][0])
    span = int(HOST_PLAN_CONSTANTS["int32_elems"])
    for sizes in OVERWRITE_COPY_SIZES:
        for k in _form_ks(form):
            for blocks in range(1, 65):
                n = 256 * blocks
                if len(sizes) * (n + 2) * (k + 32) > span:
                    break
                stage, plan = _wgrad_plan(sizes, n, k, arch, sms, out_dtype)
                if stage != form or plan["tile_k"] != 512:
                    continue
                det = cb.plan_wgrad(
                    sum_m=sum(sizes),
                    num_groups=len(sizes),
                    n=n,
                    k=k,
                    tile_k=512,
                    sm_count=sms,
                    reduce_threads=threads,
                )
                if (det["tail_splits"] > 1) == split:
                    return list(sizes), n, k
    return None


@pytest.mark.parametrize("split", [False, True], ids=["unsplit", "split"])
@pytest.mark.parametrize(
    "form,copy,align,out_dtype",
    OVERWRITE_COPY_GPU_CASES,
    ids=[
        f"{form}-{copy}-{align}-{DTYPE_NAMES[dtype]}"
        for form, copy, align, dtype in OVERWRITE_COPY_GPU_CASES
    ],
)
def test_overwrite_copies_match_reference(
    form, copy, align, out_dtype, split, monkeypatch, record_property
):
    """The deterministic copy ``copy`` of an overwrite build (``SHIPPED_OVERWRITE_COPIES``;
    skips on an architecture or output without it), bound by a
    ``det_copy_overwrite_rules`` rule forced for the device's SM count, the output, the
    forced stage ``form`` and the storage class ``align`` of ``out`` (``_class_out``), with
    a split tail and without (``_overwrite_copy_case``): the launch binds the copy and,
    with a split tail, the tail reduce at the 512-wide k tile (``TAIL_REDUCE_ST``) with the
    two-launch plan, never ``order_varying``; the first launch of every draw meets the
    naive tier with the empty group exact zeros, every repeat (the output refilled with
    NaN, then with garbage bytes) gives its bits, a CUDA graph replay gives the bits of
    the eager launch, and the rest of the buffer is untouched."""
    device = _require_program("wgrad", out_dtype)
    _fresh_stream_workspaces(monkeypatch)
    arch = _arch(device)
    name = cake_jit.record_name("wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512)
    stage = copy + cb.DET_COPY_SUFFIX
    if not cake_jit.stage_served(name, stage, arch):
        pytest.skip(f"no copy {stage} on {arch} for {out_dtype}")
    if not _force_form(monkeypatch, form, arch):
        pytest.skip(f"no {form} build on {arch}")
    for build in (stage, cb.TAIL_REDUCE_ST):
        if not cb.acc_library_loadable(name, build, arch):
            pytest.skip(f"the {build} library cannot load here")
    rule = {
        "arch": arch,
        "sm_counts": [cb.sm_count(device)],
        "stage": form,
        "outputs": [DTYPE_NAMES[out_dtype]],
        "align": align,
        "groups": [1, None],
        "copy": copy,
    }
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "det_copy_overwrite_rules", [rule])
    found = _overwrite_copy_case(device, form, copy, split, out_dtype)
    assert found is not None, f"no candidate shape {'splits' if split else 'leaves'}"
    sizes, n, k = found
    case = _Case(sizes, n, k, device, seed=81)
    fill = 0x7FA5A5A5 if out_dtype == torch.float32 else 0x7FA5
    out, buffer = _class_out(len(sizes), n, k, out_dtype, device, align, fill)
    rest = buffer.view(_BIT_VIEWS[out_dtype]).clone()
    launch = prepare_wgrad(case.g, case.x, case.offs, out=out)
    plan = launch.plan
    assert plan["tile_k"] == 512 and (plan["tail_splits"] > 1) == split, plan
    assert launch.stages == (stage,) + ((cb.TAIL_REDUCE_ST,) if split else ())
    assert not plan["ordered_tail"] and not plan["unordered_tail"], plan
    assert plan["launches"] == len(launch.stages) and not launch.order_varying, plan

    def check(d, got):
        _empty_groups_zero(d, got, sizes)

    def after():
        out.fill_(float("nan"))
        launch.launch()
        torch.cuda.synchronize()
        first = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch.launch()
        for replay in range(2):
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            _assert_same_bits(out, first, f"{launch.stages} graph replay {replay}")
        words = buffer.view(_BIT_VIEWS[out_dtype]).clone()
        start = out.storage_offset()
        words[start : start + out.numel()] = rest[start : start + out.numel()]
        assert torch.equal(words, rest), "the buffer outside out was written"
        print(
            f"OVWCOPY form={form} copy={copy} align={align} {out_dtype} split={split} "
            f"{arch} sizes={sizes} n={n} k={k} splits={plan['tail_splits']} "
            f"stages={launch.stages}"
        )

    _judge_repeats(
        record_property,
        "wgrad",
        launch,
        case,
        REPEATS,
        fills=(None, GARBAGE_BYTE),
        check=check,
        then=after,
    )


@pytest.mark.parametrize("label,sizes", ACCURACY_ROWS)
@pytest.mark.parametrize("proj", list(BENCH_PROJ))
@pytest.mark.parametrize("op", ["fwd", "dgrad"])
def test_bench_row_ops_match_reference(op, proj, label, sizes, record_property):
    """``fwd`` and ``dgrad`` over the #5678 MoE projection rows (gate/up K 6144, down
    K 2048; the benchmark rows and the E1 / E8-32 customer rows) judged against the
    naive tier (on sampled rows: ``cake_moe_judge.FULL_ORACLE_MACS``); a repeat into a
    NaN-refilled output gives the same bits."""
    device = _require_program(op)
    n, k = BENCH_PROJ[proj]
    case = _Case(sizes, n, k, device, seed=len(label))
    if op == "fwd":
        launch = prepare_fwd(case.x, case.w, case.offs)
    else:
        launch = prepare_dgrad(case.g, case.w, case.offs)
    _judge_repeats(record_property, op, launch, case, 2)
    print(f"BENCHROW {op} {proj}_{label} stages={launch.stages}")


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("label,sizes", ACCURACY_ROWS)
@pytest.mark.parametrize("proj", list(BENCH_PROJ))
def test_bench_wgrad_rows_match_reference(
    proj, label, sizes, out_dtype, record_property
):
    """The #5678 MoE projection rows (gate/up K 6144, down K 2048; the benchmark rows
    and the E1 / E8-32 customer rows) of the weight gradient: the first launch of every
    draw judged against the naive tier (on sampled rows:
    ``cake_moe_judge.FULL_ORACLE_MACS``) with empty groups exact zeros, and a repeat
    (output refilled, split-tail slots poisoned) with the same bits.  A row that binds
    the deterministic copies of the overwrite builds (``_overwrite_copy``) plans the
    deterministic package's two-launch tail: not ordered, the copy of the tail reduce at
    the 512-wide k tile (``TAIL_REDUCE_ST``) exactly when the tail is split."""
    device = _require_program("wgrad", out_dtype)
    n, k = BENCH_PROJ[proj]
    case = _Case(sizes, n, k, device, seed=len(label))
    launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    plan = launch.plan
    if _overwrite_copy(launch.stages[0]):
        split = plan["tail_splits"] > 1
        assert not plan["ordered_tail"], plan
        assert launch.stages[1:] == ((cb.TAIL_REDUCE_ST,) if split else ()), (
            launch.stages
        )
    else:
        assert plan["ordered_tail"] == (plan["tile_k"] == 512), plan
    assert not plan["unordered_tail"] and not launch.order_varying, plan

    def check(d, out):
        _empty_groups_zero(d, out, sizes)

    _judge_repeats(record_property, "wgrad", launch, case, 2, check=check)
    print(
        f"BENCHROW wgrad {proj}_{label} {out_dtype} stages={launch.stages} "
        f"tile_k={plan['tile_k']} ordered={plan['ordered_tail']} "
        f"splits={plan['tail_splits']} num_tail={plan['num_tail']}"
    )


# (groups, form): SMALL_E512 as planned (the 256-wide k tile), then SMALL_E512 and
# MIXED_E128 with the 512-wide k tile forced into each of its forms.
SHORT_GROUP_CASES = [("short", None)] + [
    (groups, form) for groups in ("short", "mixed") for form in K512_FORMS
]


def _short_group_launch(device, groups, form, out_dtype, monkeypatch, seed):
    """A prepared weight gradient of short groups (``SMALL_E512``) or of short groups beside
    long ones (``MIXED_E128``): with ``form`` None as planned (the 256-wide k tile), else
    with the 512-wide k tile forced into ``form``; a mixed launch on a shape whose plan
    splits the ordered one-launch tail.  Returns ``(launch, sizes, case)``."""
    arch = _arch(device)
    sizes, n, k = SMALL_E512, 512, 3072
    if form is not None:
        if not _force_form(monkeypatch, form, arch):
            pytest.skip(f"no {form} weight-gradient build on {arch}")
        if groups == "short":
            k = _form_ks(form)[0]
        else:
            sizes = MIXED_E128
            shape = _split_tail_shape(device, sizes, _form_ks(form))
            assert shape is not None, f"no candidate shape splits the {form} tail"
            n, k = shape
    case = _Case(sizes, n, k, device, seed=seed)
    launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    plan = launch.plan
    if form is None:
        assert plan["tile_k"] == 256, plan
    else:
        assert plan["tile_k"] == 512 and plan["ordered_tail"], plan
        assert not plan["unordered_tail"], plan
        assert launch.stages == (form,), (launch.stages, plan)
        if groups == "mixed":
            assert plan["tail_splits"] > 1, plan
        else:
            # One k-step per group: a unit is a whole tile, the plan never splits.
            assert plan["tail_splits"] == 1, plan
    return launch, sizes, case


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "groups,form", SHORT_GROUP_CASES, ids=[f"{g}-{f}" for g, f in SHORT_GROUP_CASES]
)
def test_wgrad_short_groups_never_include_the_next_group(
    groups, form, out_dtype, monkeypatch, record_property
):
    """A tile of a group shorter than one k-step must not add the rows of the group the
    same CTA reduces next (#6570): the shape as planned (the 256-wide k tile), then every
    512-wide k tile form this architecture serves (``launch.stages == (form,)``) over
    groups of one k-step, and over short groups beside long ones with a split ordered
    tail.  At least SMALL_GROUP_LAUNCHES launches of one prepared call, spread over the
    draws: each draw's first launch is judged against the naive tier, and every later
    one (the split-tail slots poisoned before it) gives the first's bits."""
    device = _require_program("wgrad", out_dtype)
    _fresh_stream_workspaces(monkeypatch)
    launch, sizes, case = _short_group_launch(
        device, groups, form, out_dtype, monkeypatch, seed=6
    )
    per_draw = -(-SMALL_GROUP_LAUNCHES // DRAWS)

    def after():
        if launch.plan["tail_splits"] > 1:
            assert launch.plan["ordered_tail"], launch.plan
            torch.cuda.synchronize()
            _assert_tail_at_rest(device)

    _judge_repeats(record_property, "wgrad", launch, case, per_draw, then=after)


# The race repro shape: 256 groups of 32 rows at (N, K).
RACE6570_SIZES = [32] * 256
RACE6570_SHAPE = (1024, 6144)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("form", (*K512_FORMS, "race6570"))
def test_short_groups_on_two_concurrent_streams(
    form, out_dtype, monkeypatch, record_property
):
    """Two prepared weight gradients launched interleaved on two streams in flight
    together while a long-running kernel stays resident on a third stream and copies and
    GEMMs run on a fourth (correctness must not depend on other streams being idle): the mixed short / long groups with the 512-wide
    k tile forced into ``form`` and a split ordered tail, or (``"race6570"``) the #6570
    repro shape as planned.  Every result has the bits of an isolated launch on a quiet
    stream (judged against the naive tier over the draws), with each stream's
    split-tail slots poisoned before each of its launches; each stream keeps its own
    tail slots and tickets, and both streams' tickets rest at zero."""
    device = _require_program("wgrad", out_dtype)
    _fresh_stream_workspaces(monkeypatch)
    if form == "race6570":
        sizes, (n, k) = RACE6570_SIZES, RACE6570_SHAPE
        case = _Case(sizes, n, k, device, seed=12)
        launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    else:
        launch, sizes, case = _short_group_launch(
            device, "mixed", form, out_dtype, monkeypatch, seed=12
        )
    g, x, offs = case.g, case.x, case.offs
    split = launch.plan["tail_splits"] > 1 and launch.plan["ordered_tail"]
    launches = [launch, prepare_wgrad(g, x, offs, out_dtype=out_dtype)]
    assert launches[1].stages == launch.stages and launches[1].plan == launch.plan
    assert not launch.order_varying
    # The isolated launch: alone on the (quiet) current stream, judged over the draws;
    # the case's own inputs (draw 0) are the last.
    torch.cuda.synchronize()

    def draw(d):
        case.refill(d.seed)
        launch.out.fill_(float("nan"))
        out = launch.launch()
        torch.cuda.synchronize()
        d.op("dW", out, "wgrad", g, x, sizes)
        _empty_groups_zero(d, out, sizes)

    def after():
        want = launch.out.clone()
        torch.cuda.synchronize()
        streams = [torch.cuda.Stream(device) for _ in range(4)]
        main = torch.cuda.current_stream(device)
        for stream in streams:
            stream.wait_stream(main)
        src = torch.randn(1 << 24, device=device)
        dst = torch.empty_like(src)
        a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
        c = torch.empty_like(a)
        with torch.cuda.stream(streams[2]):
            torch.cuda._sleep(RESIDENT_SLEEP_CYCLES)
        # Each launch's output words are compared with the isolated launch's on the launch's
        # own stream, before its next launch writes the output again.  A copy per launch would
        # keep 32 copies of the output: 206 GB for the #6570 fp32 output, more than a B200 has.
        words = _BIT_VIEWS[want.dtype]
        want_words = want.view(words)
        differ = [[], []]
        for _ in range(16):
            for index in range(2):
                with torch.cuda.stream(streams[index]):
                    _poison_tail_sums(device, streams[index])
                    launches[index].out.fill_(float("nan"))
                    got = launches[index].launch().view(words)
                    differ[index].append(torch.ne(got, want_words).sum())
            with torch.cuda.stream(streams[3]):
                dst.copy_(src)
                torch.mm(a, a, out=c)
        for stream in streams[:2]:
            stream.synchronize()
        # Whether the weight gradients finished while the resident kernel still ran (a
        # timing fact, reported only: correctness is what the test asserts).
        overlap = not streams[2].query()
        for stream in streams:
            main.wait_stream(stream)
        torch.cuda.synchronize()
        print(
            f"RESIDENT form={form} dtype={out_dtype} stages={launch.stages} "
            f"splits={launch.plan['tail_splits']} overlap={overlap}"
        )
        for index in range(2):
            for call, count in enumerate(differ[index]):
                assert int(count) == 0, (
                    f"stream {index} launch {call}: {int(count)} elements differ"
                )
        if form != "race6570":
            assert split, launch.plan
        if not split:
            return
        for kind in cb.SIZED_STREAM_WORKSPACES:
            buffers = [cb.stream_workspace(kind, device, s) for s in streams]
            assert buffers[0] is not None and buffers[1] is not None, kind
            assert buffers[0].data_ptr() != buffers[1].data_ptr(), kind
            assert buffers[2] is None and buffers[3] is None, kind
        for stream in streams[:2]:
            _assert_tail_at_rest(device, stream)

    judge_draws(record_property, draw, seed=case.seed, then=after)


@pytest.mark.parametrize("op", ["fwd", "dgrad", "wgrad"])
def test_cuda_graph_replay_with_changed_offsets(op, monkeypatch, record_property):
    """A captured launch takes workspaces of its own (those with a rest state set in the
    graph, the split-tail slots allocated without a fill) and never the buffers kept for
    a stream: the kept buffers (the split tail's filled with a sentinel) keep their bytes
    through the capture and every replay.  Every replay gives the bits of an eager launch
    on the same group boundaries, also after new group boundaries (same ``sum_m``) are
    written into ``offs`` between replays (first, second, first again).  The weight
    gradient is a 512-wide k tile shape whose plan splits its ordered one-launch tail."""
    _fresh_stream_workspaces(monkeypatch)
    first = list(K512_E3)
    second = [first[0] // 2, first[2], first[0] - first[0] // 2]
    if op in ("fwd", "dgrad"):
        device = _require_program(op)
        n, k = 1024, 512
    else:
        device = _require_program("wgrad", torch.bfloat16)
        shape = _split_tail_shape(device, first, _form_ks("main_halves"))
        assert shape is not None, "no candidate shape splits the tail"
        n, k = shape
    case = _Case(first, n, k, device, seed=8)
    x, w, g, offs = case.x, case.w, case.g, case.offs
    if op == "fwd":
        launch = prepare_fwd(x, w, offs)
    elif op == "dgrad":
        launch = prepare_dgrad(g, w, offs)
    else:
        launch = prepare_wgrad(g, x, offs)
        assert launch.plan["ordered_tail"] and launch.plan["tail_splits"] > 1
    side = torch.cuda.Stream(device)
    # The eager bits of each layout (on the side stream, whose kept buffers the capture
    # must not touch), judged over the draws; ``offs`` ends at the first layout, which
    # the capture records, and the inputs at the case's own (draw 0, the last).
    eager = {}

    def draw(d):
        case.refill(d.seed)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for sizes in (second, first):
                offs.copy_(_offs(sizes, device))
                _poison_tail_sums(device, side)
                launch.out.fill_(float("nan"))
                eager[tuple(sizes)] = launch.launch().clone()
        torch.cuda.current_stream(device).wait_stream(side)
        torch.cuda.synchronize()
        for label, sizes in (("first", first), ("second", second)):
            out = eager[tuple(sizes)]
            d.op(f"{OUT_NAMES[op]}({label})", out, op, *case.operands(op), sizes)
            if op == "wgrad":
                _empty_groups_zero(d, out, sizes)

    def after():
        kept = dict(cb._stream_workspaces)
        if op == "wgrad":
            assert set(cb.SIZED_STREAM_WORKSPACES) <= {key[0] for key in kept}
        for key, buffer in kept.items():
            if key[0] in cb.SIZED_STREAM_WORKSPACES:
                # A graph that used them would read the sentinel into its sums.
                buffer.view(torch.int32).fill_(SENTINEL_WORD)
        snapshot = {
            key: buffer.view(torch.int32).clone() for key, buffer in kept.items()
        }
        captured = []
        launch_workspace = cb._launch_workspace

        def recording(kind, device_, device_index, keep, size=0):
            buffer = launch_workspace(kind, device_, device_index, keep, size)
            captured.append((kind, keep, buffer.data_ptr()))
            return buffer

        monkeypatch.setattr(cb, "_launch_workspace", recording)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch.launch()
        monkeypatch.setattr(cb, "_launch_workspace", launch_workspace)
        assert captured and not any(keep for _kind, keep, _ptr in captured), captured
        if op == "wgrad":
            assert set(cb.SIZED_STREAM_WORKSPACES) <= {kind for kind, _, _ in captured}
        kept_ptrs = {buffer.data_ptr() for buffer in kept.values()}
        assert not kept_ptrs & {ptr for _kind, _keep, ptr in captured}
        # The capture kept no buffer of its own and replaced none.
        assert cb._stream_workspaces.keys() == kept.keys()
        assert all(cb._stream_workspaces[key] is buffer for key, buffer in kept.items())
        for sizes in (first, second, first):
            offs.copy_(_offs(sizes, device))
            for replay in range(2):
                launch.out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                _assert_same_bits(
                    launch.out, eager[tuple(sizes)], f"replay {replay} of {sizes}"
                )
        for key, buffer in kept.items():
            assert torch.equal(buffer.view(torch.int32), snapshot[key]), key

    judge_draws(record_property, draw, seed=case.seed, then=after)


def test_gradient_accumulation(monkeypatch, record_property):
    """Two backward passes accumulate into ``.grad`` on a shape whose weight gradient
    splits its ordered one-launch tail: ``x.grad`` is the bf16 sum of the two data
    gradients (bitwise); each backward's weight gradient (captured by a hook before the
    accumulation) has the bits of the direct weight-gradient call and meets the naive
    tier over the draws, ``w.grad`` is the bf16 sum of the two (bitwise), and an empty
    group's weight gradient stays exact zeros."""
    device = _require_program("wgrad", torch.bfloat16)
    _require_program("fwd")
    _require_program("dgrad")
    _fresh_stream_workspaces(monkeypatch)
    sizes = K512_E3
    shape = _split_tail_shape(device, sizes, _form_ks("main_halves"))
    assert shape is not None, "no candidate shape splits the tail"
    n, k = shape
    plan = None

    def draw(d):
        nonlocal plan
        x0, w0, g1, offs = _inputs(sizes, n, k, device, seed=d.seed)
        g2 = _inputs(sizes, n, k, device, seed=d.seed + 1)[2]
        plan = prepare_wgrad(g1, x0, offs).plan
        assert plan["ordered_tail"] and plan["tail_splits"] > 1, plan
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        dws = []
        w.register_hook(lambda grad: dws.append(grad.detach().clone()))
        for g in (g1, g2):
            pkg.cake_moe_grouped_gemm_nondet(x, w, offs).backward(g)
        torch.cuda.synchronize()
        dx1 = pkg.cake_moe_grouped_gemm_nondet_train_dgrad(g1, w0, offs)
        dx2 = pkg.cake_moe_grouped_gemm_nondet_train_dgrad(g2, w0, offs)
        assert torch.equal(x.grad, dx1 + dx2)
        assert len(dws) == 2
        for index, (dw, g) in enumerate(zip(dws, (g1, g2), strict=True)):
            assert dw.dtype == torch.bfloat16
            _poison_tail_sums(device)
            direct = pkg.cake_moe_grouped_gemm_nondet_train_wgrad(g, x0, offs)
            _assert_same_bits(dw, direct, "backward dW vs the direct weight gradient")
            d.op(f"dW(bwd{index + 1})", dw, "wgrad", g, x0, sizes)
        assert torch.equal(w.grad, dws[0] + dws[1])
        _empty_groups_zero(d, w.grad, sizes)

    judge_draws(record_property, draw, seed=14)


def test_changed_shapes_reuse_and_garbage_filled_scratch(monkeypatch, record_property):
    """Prepared launches of changing shapes on one stream (``CHANGED_SHAPES``: small,
    large, small), each with its per-CTA descriptor slots and its output filled with
    garbage bytes before the launch: the results meet the naive tier over the draws; the large
    launch needs strictly more tail slots and tickets and replaces both kept buffers
    with larger ones (the tickets zeroed), the later small launch reuses them (their
    slots still holding the large launch's partials) and gives the bits of the first
    small launch, and the kept tickets rest at zero after every launch."""
    device = _require_program("wgrad", torch.bfloat16)
    _fresh_stream_workspaces(monkeypatch)
    sizes = K512_E3
    cases = []
    for index, (n, k) in enumerate(CHANGED_SHAPES):
        case = _Case(sizes, n, k, device, seed=16 + index)
        launch = prepare_wgrad(case.g, case.x, case.offs)
        assert launch.plan["ordered_tail"] and launch.plan["tail_splits"] > 1
        cases.append((launch, case))
    small, large = cases
    need = {
        kind: (small[0].plan[field], large[0].plan[field])
        for kind, field in (
            ("tail_sums", "tail_sum_elems"),
            ("tail_tickets", "tail_ticket_words"),
        )
    }
    for kind, (small_size, large_size) in need.items():
        assert 0 < small_size < large_size, (kind, small_size, large_size)
    kept, outs = [], []

    def draw(d):
        # each draw from fresh stream workspaces, so the large launch replaces them again
        cb._stream_workspaces.clear()
        kept.clear()
        outs.clear()
        for index, (_launch, case) in enumerate(cases):
            case.refill(draw_seed(16 + index, d.index))
        for launch, case in (small, large, small):
            launch.workspaces[0].fill_(0xFF)  # the per-CTA descriptor slots
            launch.out.view(torch.uint8).fill_(GARBAGE_BYTE)
            outs.append(launch.launch().clone())
            d.op(f"dW({case.n}x{case.k})", outs[-1], "wgrad", case.g, case.x, sizes)
            _empty_groups_zero(d, outs[-1], sizes)
            torch.cuda.synchronize()
            _assert_tail_at_rest(device)
            kept.append(
                {
                    kind: (buffer.numel(), buffer.data_ptr())
                    for kind in need
                    for buffer in [cb.stream_workspace(kind, device)]
                }
            )

    def after():
        for kind, (small_size, large_size) in need.items():
            assert kept[0][kind][0] == small_size, kind
            # The large launch replaced the kept buffer with a larger one ...
            assert kept[1][kind][0] == large_size, kind
            assert kept[1][kind][1] != kept[0][kind][1], kind
            # ... and the small launch after it reuses that buffer.
            assert kept[2][kind] == kept[1][kind], kind
        _assert_same_bits(outs[2], outs[0], "small launch after the large one")

    judge_draws(record_property, draw, seed=16, then=after)


@pytest.mark.parametrize("op", ["dgrad", "wgrad"])
def test_prepared_launches_allocate_nothing_after_the_first(
    op, monkeypatch, record_property
):
    """After the first launch on a stream (which creates its stream workspaces), a
    prepared launch allocates no device memory: dgrad, and the weight gradient with a
    split ordered one-launch tail."""
    _fresh_stream_workspaces(monkeypatch)
    if op == "dgrad":
        device = _require_program("dgrad")
        case = _Case(RAGGED_E6, 1024, 512, device)
        launch = prepare_dgrad(case.g, case.w, case.offs)
    else:
        device = _require_program("wgrad", torch.bfloat16)
        shape = _split_tail_shape(device, K512_E3, _form_ks("main_halves"))
        assert shape is not None, "no candidate shape splits the tail"
        case = _Case(K512_E3, *shape, device, seed=9)
        launch = prepare_wgrad(case.g, case.x, case.offs)
        assert launch.plan["ordered_tail"] and launch.plan["tail_splits"] > 1
    launch.launch()
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats(device)
    for _ in range(3):
        launch.launch()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats(device)
    assert after["allocation.all.allocated"] == before["allocation.all.allocated"]
    _judge_launch(record_property, op, launch, case)


def test_prepared_launch_follows_new_offsets(record_property):
    """The same prepared launch serves new group boundaries written into offs."""
    device = _require_program("dgrad")
    first, second = [300, 0, 1, 700], [1, 500, 250, 250]
    case = _Case(first, 256, 512, device)
    launch = prepare_dgrad(case.g, case.w, case.offs)

    def draw(d):
        case.refill(d.seed)
        for label, sizes in (("first", first), ("second", second)):
            case.offs.copy_(_offs(sizes, device))
            d.op(f"dX({label})", launch.launch(), "dgrad", case.g, case.w, sizes)

    judge_draws(record_property, draw, seed=case.seed)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_prepared_wgrad_follows_new_offsets(out_dtype, monkeypatch, record_property):
    """An eager prepared weight gradient of a 512-wide k tile shape whose plan splits its
    ordered one-launch tail serves new group boundaries written into ``offs`` (same
    ``sum_m``): each layout's launch meets the naive tier over the draws with exact-zero
    empty groups and has the bits of a fresh preparation over that layout, and the first
    layout again gives its first bits (the slots poisoned before every launch)."""
    device = _require_program("wgrad", out_dtype)
    _fresh_stream_workspaces(monkeypatch)
    first = list(K512_E3)
    second = [first[0] // 2, first[2], first[0] - first[0] // 2]
    shape = _split_tail_shape(device, first, _form_ks("main_halves"))
    assert shape is not None, "no candidate shape splits the tail"
    n, k = shape
    case = _Case(first, n, k, device, seed=23)
    g, x, offs = case.g, case.x, case.offs
    launch = prepare_wgrad(g, x, offs, out_dtype=out_dtype)
    assert launch.plan["ordered_tail"] and launch.plan["tail_splits"] > 1

    def draw(d):
        case.refill(d.seed)
        bits = {}
        for label, sizes in (("first", first), ("second", second), ("first", first)):
            offs.copy_(_offs(sizes, device))
            _poison_tail_sums(device)
            launch.out.fill_(float("nan"))
            out = launch.launch().clone()
            d.op(f"dW({label})", out, "wgrad", g, x, sizes)
            _empty_groups_zero(d, out, sizes)
            fresh_offs = _offs(sizes, device)
            fresh = prepare_wgrad(g, x, fresh_offs, out_dtype=out_dtype)
            assert fresh.plan == launch.plan
            _poison_tail_sums(device)
            _assert_same_bits(
                out, fresh.launch(), f"layout {sizes} vs a fresh preparation"
            )
            if tuple(sizes) in bits:
                _assert_same_bits(out, bits[tuple(sizes)], f"layout {sizes} again")
            bits[tuple(sizes)] = out

    judge_draws(record_property, draw, seed=case.seed)


def test_padded_outputs_leave_the_padding_untouched(record_property):
    _require_program("fwd")
    device = _require_program("wgrad", torch.bfloat16)
    sum_m, n, k = sum(K512_E3), 512, 1024

    def draw(d):
        x, w, g, offs = _inputs(K512_E3, n, k, device, seed=d.seed)
        padded = torch.full(
            (sum_m, n + 64), float("nan"), dtype=torch.bfloat16, device=device
        )
        out = pkg.cake_moe_grouped_gemm_nondet_train_forward(
            x, w, offs, out=padded[:, :n]
        )
        d.op("Y", out, "fwd", x, w, K512_E3)
        assert torch.isnan(padded[:, n:]).all()
        padded = torch.full(
            (len(K512_E3), n, k + 32), float("nan"), dtype=torch.bfloat16, device=device
        )
        out = pkg.cake_moe_grouped_gemm_nondet_train_wgrad(
            g, x, offs, out=padded[:, :, :k]
        )
        d.op("dW", out, "wgrad", g, x, K512_E3)
        assert torch.isnan(padded[:, :, k:]).all()

    judge_draws(record_property, draw, seed=0)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_wgrad_accepts_row_padded_operands(out_dtype, record_property):
    """The weight gradient of row-padded ``g`` and ``x`` (the leading columns of wider
    tensors whose other columns hold NaN) on the shape of the 256-wide k tile's
    ``main_wave`` program (sm_100a / sm_103a, whose row-base arguments take any row
    stride; ``main`` on sm_107a): the result is bitwise the result of the same call on
    dense copies and meets the naive tier over the draws (each draw written into the
    padded operands)."""
    device = _require_program("wgrad", out_dtype)
    stage = _k256_wave_stage(device, out_dtype)
    sizes = K256_WAVE_SIZES
    n, k = K256_WAVE_SHAPE
    x, _w, g, offs = _inputs(sizes, n, k, device, seed=31)
    g_pad, x_pad = _row_padded(g), _row_padded(x)
    assert g_pad.stride(0) == n + ROW_PAD and x_pad.stride(0) == k + ROW_PAD
    launch = prepare_wgrad(g_pad, x_pad, offs, out_dtype=out_dtype)
    assert _unposted(launch.stages)[0] == stage, launch.stages

    def draw(d):
        x1, _w1, g1, _ = _inputs(sizes, n, k, device, seed=d.seed)
        g_pad.copy_(g1)
        x_pad.copy_(x1)
        out = launch.launch().clone()
        dense = pkg.cake_moe_grouped_gemm_nondet_train_wgrad(
            g1, x1, offs, out_dtype=out_dtype
        )
        assert torch.equal(out, dense)
        d.op("dW", out, "wgrad", g1, x1, sizes)

    judge_draws(record_property, draw, seed=31)


@pytest.mark.parametrize("operand", ["g", "x"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_wgrad_refuses_row_pitches_off_16_bytes(operand, out_dtype):
    """The weight gradient of a ``g`` or an ``x`` whose row stride is not a multiple of
    16 bytes (the leading columns of a tensor ``PITCH_OFF_16`` columns wider), on the
    shape of ``test_wgrad_accepts_row_padded_operands``: its launch raises
    ``ValueError`` before any kernel runs (the binding's TMA descriptor of the operand
    refuses the pitch; on sm_107a the ``main`` build also reads the rows at that pitch,
    ``lda`` / ``ldb``), and ``out``, NaN-filled, keeps its bytes."""
    device = _require_program("wgrad", out_dtype)
    stage = _k256_wave_stage(device, out_dtype)
    sizes = K256_WAVE_SIZES
    n, k = K256_WAVE_SHAPE
    x, _w, g, offs = _inputs(sizes, n, k, device, seed=31)
    operands = {"g": g, "x": x}
    dense = operands[operand]
    cols = dense.size(1)
    wide = torch.zeros(
        dense.size(0), cols + PITCH_OFF_16, dtype=dense.dtype, device=device
    )
    wide[:, :cols] = dense
    operands[operand] = wide[:, :cols]
    pitch = operands[operand].stride(0) * operands[operand].element_size()
    assert pitch % 16, pitch
    out = torch.full((len(sizes), n, k), float("nan"), dtype=out_dtype, device=device)
    launch = prepare_wgrad(operands["g"], operands["x"], offs, out=out)
    assert _unposted(launch.stages)[0] == stage, launch.stages
    torch.cuda.synchronize()
    before = out.clone()
    with pytest.raises(ValueError, match="multiples of 16 bytes"):
        launch.launch()
    torch.cuda.synchronize()
    _assert_same_bits(out, before, f"out after the refused {operand} pitch {pitch}")


def test_autograd_backward_takes_row_strided_operands(record_property):
    """``cake_moe_grouped_gemm_nondet`` on a row-strided leaf ``x`` whose output is
    concatenated with another tensor, so that the backward receives a row-strided
    ``grad_y`` (a narrow of the concatenation's gradient); on the shape of the 256-wide k
    tile's ``main_wave`` weight gradient, ``Y``, ``dX`` and ``dW`` meet the naive tier
    over the draws."""
    device = _require_program("wgrad", torch.bfloat16)
    _require_program("fwd")
    _require_program("dgrad")
    _k256_wave_stage(device)
    sizes = K256_WAVE_SIZES
    n, k = K256_WAVE_SHAPE

    def draw(d):
        x0, w0, g, offs = _inputs(sizes, n, k, device, seed=d.seed)
        x = _row_padded(x0).detach().requires_grad_(True)
        assert x.is_leaf and x.stride(0) == k + ROW_PAD
        w = w0.clone().requires_grad_(True)
        y = pkg.cake_moe_grouped_gemm_nondet(x, w, offs)
        other = torch.zeros(y.shape[0], ROW_PAD, dtype=y.dtype, device=device)
        z = torch.cat([y, other], dim=1)
        grad_strides = []
        y.register_hook(lambda grad: grad_strides.append(grad.stride()))
        z.backward(torch.cat([g, torch.ones_like(other)], dim=1))
        torch.cuda.synchronize()
        # The backward received the row-strided narrow of the concatenation's gradient.
        assert grad_strides == [(n + ROW_PAD, 1)], grad_strides
        d.op("Y", y.detach(), "fwd", x0, w0, sizes)
        d.op("dX", x.grad, "dgrad", g, w0, sizes)
        assert w.grad.dtype == torch.bfloat16
        d.op("dW", w.grad, "wgrad", g, x0, sizes)

    judge_draws(record_property, draw, seed=32)


def test_empty_batch():
    _require_program("fwd")
    device = _require_program("wgrad", torch.float32)
    x, w, g, offs = _inputs([0, 0], 256, 512, device)
    y = torch.full((0, 256), 0.0, dtype=torch.bfloat16, device=device)
    assert pkg.cake_moe_grouped_gemm_nondet_train_forward(x, w, offs, out=y).shape == (
        0,
        256,
    )
    dw = torch.full((2, 256, 512), float("nan"), dtype=torch.float32, device=device)
    assert torch.equal(
        pkg.cake_moe_grouped_gemm_nondet_train_wgrad(g, x, offs, out=dw),
        torch.zeros_like(dw),
    )


def test_rejects_misaligned_shapes():
    device = _require_program("fwd")
    x, w, _g, offs = _inputs(RAGGED_E4, 384, 256, device)  # N % 256 != 0
    with pytest.raises(ValueError):
        prepare_fwd(x, w, offs)
    with pytest.raises(ValueError):
        prepare_fwd(x, w, offs.to(torch.int64))


def _m_indptr(sizes, device):
    ends = [sum(sizes[: i + 1]) for i in range(len(sizes))]
    return torch.tensor([0] + ends, dtype=torch.int32, device=device)


def _bits(t):
    """The integer view of ``t``'s elements (a bitwise comparison: ``-0.0`` differs from
    ``+0.0``, and a NaN equals only its own payload)."""
    return t.view(_BIT_VIEWS[t.dtype])


def _assert_lead_binding(lead, base):
    """``lead`` (an ``m_indptr`` call) binds the lead twins of what ``base`` (the ``[E]``
    call over the same shapes) binds: the same plan and stages, every launch on the lead
    twin of its route, every program the twin of the base program."""
    assert lead.record_name == base.record_name
    assert lead.plan == base.plan and lead.stages == base.stages
    assert base.bound_routes and not any(
        cake_jit.is_lead_route(r) for r in base.bound_routes
    )
    assert lead.bound_routes == tuple(cake_jit.lead_route(r) for r in base.bound_routes)
    assert lead.bound_programs == tuple(
        cake_jit.lead_twin(p) for p in base.bound_programs
    )


def test_m_indptr_form_matches_offs_form(record_property):
    """An ``m_indptr`` from 0 binds the lead twins (``_assert_lead_binding``) and gives the
    bits of the ``[E]`` form, which binds the programs themselves; its weight gradient is
    judged over the draws; a table of neither ``E`` nor ``E + 1`` entries is refused."""
    _require_program("fwd")
    _require_program("dgrad")
    device = _require_program("wgrad", torch.bfloat16)
    x, w, g, offs = _inputs(RAGGED_E6, 512, 256, device)
    m_indptr = _m_indptr(RAGGED_E6, device)
    for prepare, a, b, kwargs in (
        (cb.cake_moe_grouped_gemm_nondet_train_prepare_forward, x, w, {}),
        (cb.cake_moe_grouped_gemm_nondet_train_prepare_dgrad, g, w, {}),
        (
            cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad,
            g,
            x,
            {"num_groups": len(RAGGED_E6)},
        ),
    ):
        lead = prepare(a, b, m_indptr, **kwargs)
        base = prepare(a, b, offs)
        _assert_lead_binding(lead, base)
        lead.out.fill_(float("nan"))
        base.out.fill_(float("nan"))
        assert torch.equal(_bits(lead.launch()), _bits(base.launch())), prepare.__name__

    def draw(d):
        x1, _w1, g1, _ = _inputs(RAGGED_E6, 512, 256, device, seed=d.seed)
        out = pkg.cake_moe_grouped_gemm_nondet_train_wgrad(
            g1, x1, m_indptr, num_groups=len(RAGGED_E6)
        )
        d.op("dW", out, "wgrad", g1, x1, RAGGED_E6)

    def after():
        with pytest.raises(ValueError):  # neither E nor E + 1 entries
            pkg.cake_moe_grouped_gemm_nondet_train_wgrad(
                g, x, m_indptr[:-2], num_groups=len(RAGGED_E6)
            )

    judge_draws(record_property, draw, seed=0, then=after)


def test_autograd_wrapper_matches_reference(record_property):
    _require_program("fwd")
    _require_program("dgrad")
    device = _require_program("wgrad", torch.bfloat16)
    kept = {}

    def draw(d):
        x, w, g, offs = _inputs(K512_E3, 512, 1024, device, seed=d.seed)
        x = x.clone().requires_grad_(True)
        w = w.clone().requires_grad_(True)
        y = pkg.cake_moe_grouped_gemm_nondet(x, w, offs)
        assert y.shape == (sum(K512_E3), 512) and y.dtype == torch.bfloat16
        d.op("Y", y.detach(), "fwd", x.detach(), w.detach(), K512_E3)
        y.backward(g)
        assert x.grad.dtype == torch.bfloat16 and w.grad.dtype == torch.bfloat16
        d.op("dX", x.grad, "dgrad", g, w.detach(), K512_E3)
        d.op("dW", w.grad, "wgrad", g, x.detach(), K512_E3)
        _empty_groups_zero(d, w.grad, K512_E3)
        kept.update(x=x, w=w, offs=offs)

    def after():
        x, w, offs = kept["x"], kept["w"], kept["offs"]
        with pytest.raises(ValueError):
            pkg.cake_moe_grouped_gemm_nondet(x.float(), w, offs)
        with pytest.raises(TypeError, match="takes no fourth argument"):
            cake_autograd.CakeMoEGroupedGemmNondetFunction.apply(x, w, offs, True)

    judge_draws(record_property, draw, seed=0, then=after)


# ---------------------------------------------------------------------------
# Autograd wrapper: the forward launch after the saves (checkpoint early stop)
# ---------------------------------------------------------------------------

# The small shape of the autograd tests: ragged groups with an empty and a one-row
# group, whose weight gradient takes the 256-wide k tile (ordered: the same bits at
# every launch, so these tests compare dW bitwise).
SMALL_SIZES = RAGGED_E4
SMALL_SHAPE = (512, 256)  # (N, K)
# Forward launches of a checkpointed step of each ``_region`` (early stop on): the
# recomputation stops after the GEMM's saves unless a later op saves a tensor.
REGION_FORWARDS = {"silu": 2, "scale": 1, "pair": 2}
# The MoE expert block of ``_moe_block`` and the (gate_up, down) forward launches of
# its checkpointed step: only the down projection's recomputation is skipped, and not
# when the routing multiply after it saves tensors.
MOE_HIDDEN, MOE_INTER = 256, 256
MOE_BLOCK_FORWARDS = {"block": (2, 1), "routed": (2, 2), "selective": (2, 1)}
# Forward launches of a checkpointed step: reentrant (always recomputes); nested
# non-reentrant (the outer stop fires at the inner checkpoint's input saves, the inner
# one before the GEMM); nested with an outer op that saves the inner output.
NESTED_FORWARDS = {"reentrant": 2, "nested": 1, "nested_then_save": 2}


def _require_autograd_programs():
    """The device, when the forward, data-gradient and bf16 weight-gradient programs are
    all registered for it."""
    _require_program("fwd")
    _require_program("dgrad")
    return _require_program("wgrad", torch.bfloat16)


def _ordered_inputs(device, n, k, seed, sizes=SMALL_SIZES):
    """``_inputs`` of a shape whose weight gradient takes the 256-wide k tile with its
    two-launch tail reduce (checked on the host plan)."""
    _stage, plan = _wgrad_plan(sizes, n, k, _arch(device), cb.sm_count(device))
    assert plan["tile_k"] == 256 and not plan["unordered_tail"], plan
    return _inputs(sizes, n, k, device, seed=seed)


def _tile_case(device, tile):
    """``(sizes, (N, K))``: for ``"k512"`` a 512-wide k tile shape whose weight gradient
    splits its ordered one-launch tail, for ``"k256"`` the ``K256_WAVE_*`` shape of the
    256-wide k tile (two-launch tail reduce)."""
    if tile == "k256":
        _k256_wave_stage(device)
        return K256_WAVE_SIZES, K256_WAVE_SHAPE
    shape = _split_tail_shape(device, K512_E3, _form_ks("main_halves"))
    assert shape is not None, "no candidate shape splits the tail"
    return K512_E3, shape


def _wrapper(offs):
    """``gemm(a, b)`` through ``cake_moe_grouped_gemm_nondet``: the forward launch after ``apply``."""
    return lambda a, b: pkg.cake_moe_grouped_gemm_nondet(a, b, offs)


def _in_forward(offs):
    """The control arm: ``gemm(a, b)`` through a direct ``CakeMoEGroupedGemmNondetFunction.apply``, which
    launches inside ``forward``, before autograd saves the inputs."""
    return lambda a, b: cake_autograd.CakeMoEGroupedGemmNondetFunction.apply(a, b, offs)


def _leaves(*tensors):
    """Fresh leaves requiring grad, cloned from ``tensors``."""
    return [t.clone().requires_grad_(True) for t in tensors]


def _count_launches(monkeypatch):
    """Replace ``_fwd_op``, ``_dgrad_op`` and ``_wgrad_op`` of ``cake_autograd`` by
    pass-throughs that record the projection ``(N, K)`` of every call (of ``w``, or of the
    ``[E, N, K]`` weight gradient); returns ``{"fwd": [...], "dgrad": [...], "wgrad": [...]}``."""
    calls = {"fwd": [], "dgrad": [], "wgrad": []}

    def counting(op, launch):
        def call(*args):
            shape = args[3].shape if op == "wgrad" else args[1].shape
            calls[op].append((int(shape[1]), int(shape[2])))
            launch(*args)

        return call

    for op in calls:
        name = f"_{op}_op"
        monkeypatch.setattr(
            cake_autograd, name, counting(op, getattr(cake_autograd, name))
        )
    return calls


def _step(fn, leaves, grads, ckpt=None, early_stop=True, context_fn=None):
    """One training step: ``fn(*leaves)`` plain (``ckpt`` None) or under
    ``torch.utils.checkpoint`` (``"non_reentrant"`` / ``"reentrant"``; ``context_fn`` for
    a selective checkpoint), the early stop on (torch's default) or off around the forward
    and the backward, then the backward of the output(s) with ``grads``.  Returns
    ``(outputs, leaf gradients)``, both tuples, the outputs detached."""
    kwargs = {} if context_fn is None else {"context_fn": context_fn}
    stop = torch.utils.checkpoint.set_checkpoint_early_stop(bool(early_stop))
    with stop:
        if ckpt is None:
            out = fn(*leaves)
        else:
            out = torch.utils.checkpoint.checkpoint(
                fn, *leaves, use_reentrant=ckpt == "reentrant", **kwargs
            )
        outs = out if isinstance(out, tuple) else (out,)
        torch.autograd.backward(outs, grads)
    torch.cuda.synchronize()
    return tuple(o.detach() for o in outs), tuple(t.grad for t in leaves)


def _assert_same_step(got, want):
    """The outputs and gradients of two ``_step`` results are bitwise equal (None where
    None)."""
    pairs = zip((*got[0], *got[1]), (*want[0], *want[1]), strict=True)
    for index, (a, b) in enumerate(pairs):
        assert (a is None) == (b is None), index
        assert a is None or torch.equal(a, b), index


def _region(gemm, region):
    """``fn(x, w)`` of a checkpointed region around ``gemm(x, w)``: ``"silu"`` (saves the
    GEMM's output), ``"scale"`` (``* 2.0``, saves nothing) or ``"pair"`` (also returns
    ``x.sin()``, which saves ``x`` after the GEMM)."""
    if region == "silu":
        return lambda a, b: torch.nn.functional.silu(gemm(a, b))
    if region == "scale":
        return lambda a, b: gemm(a, b) * 2.0
    return lambda a, b: (gemm(a, b), a.sin())


def _region_grads(region, g, x):
    """The output gradients of a ``_region``: ``g``, and for ``"pair"`` one for ``x.sin()``."""
    if region != "pair":
        return (g,)
    gen = torch.Generator(device=x.device).manual_seed(7)
    return (g, torch.randn(x.shape, generator=gen, device=x.device).to(x.dtype))


def _moe_block(gemm, routed):
    """``fn(x, w1, w2[, probs])``: the MoE expert block ``down(silu(gate) * up)`` with
    ``gate, up = gate_up(x).chunk(2)``, both projections ``gemm``; with ``routed`` its
    output is weighted by routing probabilities."""

    def block(x, w1, w2, *probs):
        gate, up = gemm(x, w1).chunk(2, dim=-1)
        out = gemm(torch.nn.functional.silu(gate) * up, w2)
        return out * probs[0] if routed else out

    return block


def _cuda_kernel_names(fn):
    """The multiset of the names of the CUDA kernels one call of ``fn`` launches, the
    backward's (launched from the autograd thread) included (torch profiler; memcpy /
    memset activities excluded)."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return collections.Counter(
        e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
        and not e.name.startswith(("Memcpy", "Memset"))
    )


def _require_profiled_kernels(device):
    if not _cuda_kernel_names(lambda: torch.ones(8, device=device).add_(1)):
        pytest.skip("the torch profiler records no CUDA kernels in this environment")


@contextlib.contextmanager
def _torch_deterministic():
    """``torch.use_deterministic_algorithms(True)`` inside the block, the previous setting
    restored after it."""
    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])


@pytest.mark.parametrize("sizes", [RAGGED_E4, [0, 0]], ids=["ragged", "empty"])
def test_wrapper_saves_inputs_before_the_forward_launch(sizes, monkeypatch):
    """Through ``cake_moe_grouped_gemm_nondet`` autograd saves ``x``, ``w`` and ``offs`` (the inputs
    themselves, in this order) and then the forward launches into ``Y``, saving nothing;
    a direct ``CakeMoEGroupedGemmNondetFunction.apply`` launches first and saves after.  The node is
    ``CakeMoEGroupedGemmNondetFunctionBackward`` and ``Y`` has the forward's bits either way, also with no
    rows (``sum_m == 0``)."""
    device = _require_program("fwd")
    x0, w0, _g, offs = _inputs(sizes, *SMALL_SHAPE, device, seed=40)
    want = pkg.cake_moe_grouped_gemm_nondet_train_forward(x0, w0, offs)
    events = []
    launch = cake_autograd._fwd_op

    def spy(x, w, offs_, out):
        events.append(("fwd", out.data_ptr()))
        launch(x, w, offs_, out)

    def pack(t):
        events.append(("pack", t))
        return t

    monkeypatch.setattr(cake_autograd, "_fwd_op", spy)
    for gemm, order in (
        (_wrapper(offs), ["pack", "pack", "pack", "fwd"]),
        (_in_forward(offs), ["fwd", "pack", "pack", "pack"]),
    ):
        x, w = _leaves(x0, w0)
        events.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = gemm(x, w)
        torch.cuda.synchronize()
        assert [kind for kind, _ in events] == order
        packed = [t for kind, t in events if kind == "pack"]
        for t, src in zip(packed, (x, w, offs), strict=True):
            assert t.data_ptr() == src.data_ptr(), (t.shape, src.shape)
            assert t.shape == src.shape and t.dtype == src.dtype
        assert [p for kind, p in events if kind == "fwd"] == [y.data_ptr()]
        assert type(y.grad_fn).__name__ == "CakeMoEGroupedGemmNondetFunctionBackward"
        assert torch.equal(y.detach(), want)


@pytest.mark.parametrize("tile", ["k512", "k256"])
@pytest.mark.parametrize(
    "early_stop", [True, False], ids=["early_stop", "no_early_stop"]
)
def test_checkpoint_early_stop_skips_the_forward_launch(
    early_stop, tile, monkeypatch, record_property
):
    """Under ``torch.utils.checkpoint`` (non-reentrant) the wrapper launches the forward
    once with the early stop on (torch's default: the recomputation stops at the third
    saved input, before the launch) and twice with it off; the control arm (direct
    ``apply``) twice either way.  ``Y``, ``dX`` and ``dW`` are bitwise the plain step's in
    both arms, on the 256-wide k tile and on the 512-wide one (split ordered one-launch
    tail); the 512-wide one's plain ``dW`` also meets the naive tier over the draws with
    exact-zero empty groups."""
    device = _require_autograd_programs()
    sizes, (n, k) = _tile_case(device, tile)
    x0, w0, g, offs = _inputs(sizes, n, k, device, seed=13)
    calls = _count_launches(monkeypatch)
    plain = _step(_wrapper(offs), _leaves(x0, w0), (g,))
    assert calls["fwd"] == [(n, k)]
    runs = {}
    for arm, gemm, forwards in (
        ("wrapper", _wrapper(offs), 1 if early_stop else 2),
        ("control", _in_forward(offs), 2),
    ):
        calls["fwd"].clear()
        runs[arm] = _step(
            gemm, _leaves(x0, w0), (g,), ckpt="non_reentrant", early_stop=early_stop
        )
        assert calls["fwd"] == [(n, k)] * forwards, arm
    for arm, ((y,), (dx, dw)) in runs.items():
        assert torch.equal(y, plain[0][0]), arm
        assert torch.equal(dx, plain[1][0]), arm
        _assert_same_bits(dw, plain[1][1], arm)
    if tile == "k512":

        def draw(d):
            x1, w1, g1, _ = _inputs(sizes, n, k, device, seed=d.seed)
            ((_y,), (_dx, dw)) = _step(_wrapper(offs), _leaves(x1, w1), (g1,))
            assert dw.dtype == torch.bfloat16
            d.op("dW", dw, "wgrad", g1, x1, sizes)
            _empty_groups_zero(d, dw, sizes)

        judge_draws(record_property, draw, seed=13)


@pytest.mark.parametrize("tile", ["k512", "k256"])
@pytest.mark.parametrize(
    "early_stop", [True, False], ids=["early_stop", "no_early_stop"]
)
def test_checkpoint_early_stop_skips_the_forward_kernels(early_stop, tile):
    """The device side of ``test_checkpoint_early_stop_skips_the_forward_launch``: after a
    warm-up (programs loaded, stream workspaces and queue probe done) the CUDA kernels of
    a checkpointed step through the wrapper are those of the plain step with the early
    stop on, and those plus the kernels of one bare forward launch with it off."""
    device = _require_autograd_programs()
    _require_profiled_kernels(device)
    sizes, (n, k) = _tile_case(device, tile)
    x0, w0, g, offs = _inputs(sizes, n, k, device, seed=13)
    wrapper = _wrapper(offs)
    out = torch.empty(x0.shape[0], n, dtype=torch.bfloat16, device=device)
    bare = lambda: cake_autograd._fwd_op(x0, w0, offs, out)
    plain = lambda: _step(wrapper, _leaves(x0, w0), (g,))
    checkpointed = lambda: _step(
        wrapper, _leaves(x0, w0), (g,), ckpt="non_reentrant", early_stop=early_stop
    )
    for warm in (bare, plain, checkpointed):
        warm()
    fwd = _cuda_kernel_names(bare)
    assert fwd, "the forward launch records no kernel"
    want = _cuda_kernel_names(plain)
    if not early_stop:
        want += fwd
    assert _cuda_kernel_names(checkpointed) == want


@pytest.mark.parametrize("region", list(REGION_FORWARDS))
def test_checkpoint_recomputes_the_forward_when_a_later_op_saves(region, monkeypatch):
    """The early stop skips the recomputed GEMM only when no op after it in the region
    saves a tensor, as for a built-in op: ``silu`` of its output saves that output (2
    forward launches), ``* 2.0`` saves nothing (1), ``x.sin()`` after it saves ``x`` (2).
    The outputs and gradients are bitwise the plain step's."""
    device = _require_autograd_programs()
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=42)
    grads = _region_grads(region, g, x0)
    fn = _region(_wrapper(offs), region)
    calls = _count_launches(monkeypatch)
    plain = _step(fn, _leaves(x0, w0), grads)
    assert calls["fwd"] == [SMALL_SHAPE]
    calls["fwd"].clear()
    checkpointed = _step(fn, _leaves(x0, w0), grads, ckpt="non_reentrant")
    assert calls["fwd"] == [SMALL_SHAPE] * REGION_FORWARDS[region]
    _assert_same_step(checkpointed, plain)


@pytest.mark.parametrize("region", list(REGION_FORWARDS))
@pytest.mark.parametrize("impl", ["cake", "torch_grouped_mm"])
def test_checkpoint_recompute_kernels_match_torch_grouped_mm(impl, region):
    """The regions of ``test_checkpoint_recomputes_the_forward_when_a_later_op_saves``
    through this package and through ``torch._grouped_mm`` (whose autograd saves its
    inputs before its kernel): after a warm-up the CUDA kernels of a checkpointed step are
    those of the plain step plus ``REGION_FORWARDS[region] - 1`` times those of one bare
    forward GEMM, the same pattern for both."""
    device = _require_autograd_programs()
    _require_profiled_kernels(device)
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=43)
    grads = _region_grads(region, g, x0)
    if impl == "cake":
        gemm = _wrapper(offs)
        out = torch.empty(
            x0.shape[0], SMALL_SHAPE[0], dtype=torch.bfloat16, device=device
        )
        bare = lambda: cake_autograd._fwd_op(x0, w0, offs, out)
    else:
        if not hasattr(torch, "_grouped_mm"):
            pytest.skip("this torch has no torch._grouped_mm")
        gemm = lambda a, b: torch._grouped_mm(a, b.transpose(1, 2), offs=offs)
        bare = lambda: gemm(x0, w0)
    fn = _region(gemm, region)
    plain = lambda: _step(fn, _leaves(x0, w0), grads)
    checkpointed = lambda: _step(fn, _leaves(x0, w0), grads, ckpt="non_reentrant")
    try:
        for warm in (bare, plain, checkpointed):
            warm()
    except RuntimeError as exc:
        if impl == "cake":
            raise
        pytest.skip(
            f"torch._grouped_mm does not run this step on {_arch(device)}: {exc}"
        )
    fwd = _cuda_kernel_names(bare)
    assert fwd, f"a bare {impl} forward records no kernel"
    want = _cuda_kernel_names(plain)
    for _ in range(REGION_FORWARDS[region] - 1):
        want += fwd
    assert _cuda_kernel_names(checkpointed) == want


@pytest.mark.parametrize("variant", list(MOE_BLOCK_FORWARDS))
def test_checkpoint_moe_block_skips_only_the_last_gemm(variant, monkeypatch):
    """A checkpointed MoE expert block (``_moe_block``, both projections through the
    wrapper): with the early stop on the gate / up projection is recomputed (SiLU saves
    its output) and the down projection is not; a routing multiply whose probabilities
    require grad saves the down projection's output, which is then recomputed too (the
    scope of the skip, as for built-in ops); a selective checkpoint that saves the
    ``aten.mul.Tensor`` outputs launches as the plain one.  The output and the gradients
    of ``x``, ``w1``, ``w2`` (and of the probabilities) are bitwise the plain step's."""
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        create_selective_checkpoint_contexts,
    )

    device = _require_autograd_programs()
    gate_up, down = (2 * MOE_INTER, MOE_HIDDEN), (MOE_HIDDEN, MOE_INTER)
    x0, w1, _g, offs = _ordered_inputs(device, *gate_up, seed=44)
    _x, w2, g, _offs = _ordered_inputs(device, *down, seed=45)
    inputs = [x0, w1, w2]
    if variant == "routed":
        gen = torch.Generator(device=device).manual_seed(46)
        probs = torch.rand(x0.shape[0], 1, generator=gen, device=device)
        inputs.append(probs.to(torch.bfloat16))

    def policy(ctx, op, *args, **kwargs):
        if op == torch.ops.aten.mul.Tensor:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    context_fn = None
    if variant == "selective":
        context_fn = functools.partial(create_selective_checkpoint_contexts, policy)
    block = _moe_block(_wrapper(offs), variant == "routed")
    calls = _count_launches(monkeypatch)
    plain = _step(block, _leaves(*inputs), (g,))
    assert collections.Counter(calls["fwd"]) == {gate_up: 1, down: 1}
    calls["fwd"].clear()
    checkpointed = _step(
        block, _leaves(*inputs), (g,), ckpt="non_reentrant", context_fn=context_fn
    )
    want = dict(zip((gate_up, down), MOE_BLOCK_FORWARDS[variant], strict=True))
    assert collections.Counter(calls["fwd"]) == want
    _assert_same_step(checkpointed, plain)


@pytest.mark.parametrize("structure", list(NESTED_FORWARDS))
def test_reentrant_and_nested_checkpoints(structure, monkeypatch):
    """A reentrant checkpoint recomputes the forward (2 launches); a non-reentrant one
    nested in another launches it once (the outer recomputation stops at the inner
    checkpoint's input saves, the inner one before the launch), twice when an outer op
    saves the inner output (``.sin()``).  The outputs and gradients are bitwise the plain
    step's."""
    device = _require_autograd_programs()
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=46)
    wrapper = _wrapper(offs)

    def inner(a, b):
        return torch.utils.checkpoint.checkpoint(wrapper, a, b, use_reentrant=False)

    plain_fn, fn, ckpt = wrapper, inner, "non_reentrant"
    if structure == "reentrant":
        fn, ckpt = wrapper, "reentrant"
    elif structure == "nested_then_save":
        plain_fn = lambda a, b: wrapper(a, b).sin()
        fn = lambda a, b: inner(a, b).sin()
    calls = _count_launches(monkeypatch)
    plain = _step(plain_fn, _leaves(x0, w0), (g,))
    calls["fwd"].clear()
    checkpointed = _step(fn, _leaves(x0, w0), (g,), ckpt=ckpt)
    assert calls["fwd"] == [SMALL_SHAPE] * NESTED_FORWARDS[structure]
    _assert_same_step(checkpointed, plain)


def test_checkpointed_gradient_accumulation_and_retain_graph(
    monkeypatch, record_property
):
    """``test_gradient_accumulation`` with each step under a non-reentrant checkpoint: one
    forward launch per step, ``x.grad`` the bf16 sum of the two data gradients and
    ``w.grad`` that of the two weight gradients (bitwise), each weight gradient with the
    bits of the direct weight-gradient call and meeting the naive tier over the draws,
    and the empty group exact zeros.  One checkpointed graph backpropagated twice
    (``retain_graph=True`` first): one forward launch in all through the wrapper (both
    recomputations stop before it), three through the control arm, and ``x.grad`` twice
    the data gradient (bitwise); a third backward raises."""
    device = _require_autograd_programs()
    _fresh_stream_workspaces(monkeypatch)
    sizes, (n, k) = _tile_case(device, "k512")
    calls = _count_launches(monkeypatch)
    kept = {}

    def draw(d):
        x0, w0, g1, offs = _inputs(sizes, n, k, device, seed=d.seed)
        g2 = _inputs(sizes, n, k, device, seed=d.seed + 1)[2]
        calls["fwd"].clear()
        wrapper = _wrapper(offs)
        x, w = _leaves(x0, w0)
        dws = []
        w.register_hook(lambda grad: dws.append(grad.detach().clone()))
        for g in (g1, g2):
            y = torch.utils.checkpoint.checkpoint(wrapper, x, w, use_reentrant=False)
            y.backward(g)
        torch.cuda.synchronize()
        assert calls["fwd"] == [(n, k)] * 2
        dx1 = pkg.cake_moe_grouped_gemm_nondet_train_dgrad(g1, w0, offs)
        dx2 = pkg.cake_moe_grouped_gemm_nondet_train_dgrad(g2, w0, offs)
        assert torch.equal(x.grad, dx1 + dx2)
        assert len(dws) == 2
        for index, (dw, g) in enumerate(zip(dws, (g1, g2), strict=True)):
            assert dw.dtype == torch.bfloat16
            _poison_tail_sums(device)
            direct = pkg.cake_moe_grouped_gemm_nondet_train_wgrad(g, x0, offs)
            _assert_same_bits(dw, direct, "backward dW vs the direct weight gradient")
            d.op(f"dW(bwd{index + 1})", dw, "wgrad", g, x0, sizes)
        assert torch.equal(w.grad, dws[0] + dws[1])
        _empty_groups_zero(d, w.grad, sizes)
        kept.update(x0=x0, w0=w0, g1=g1, offs=offs, wrapper=wrapper, dx1=dx1)

    def after():
        x0, w0, g1, offs, wrapper, dx1 = (
            kept[key] for key in ("x0", "w0", "g1", "offs", "wrapper", "dx1")
        )
        for gemm, forwards in ((wrapper, 1), (_in_forward(offs), 3)):
            calls["fwd"].clear()
            x, w = _leaves(x0, w0)
            y = torch.utils.checkpoint.checkpoint(gemm, x, w, use_reentrant=False)
            y.backward(g1, retain_graph=True)
            y.backward(g1)
            torch.cuda.synchronize()
            assert calls["fwd"] == [(n, k)] * forwards
            assert torch.equal(x.grad, dx1 + dx1)
            with pytest.raises(RuntimeError, match="a second time"):
                y.backward(g1)

    judge_draws(record_property, draw, seed=14, then=after)


@pytest.mark.parametrize("frozen", ["w", "x"])
def test_checkpoint_with_a_frozen_operand(frozen, monkeypatch):
    """A checkpointed step with a frozen operand launches the forward once and only the
    gradient it needs: a frozen ``w`` the data gradient alone, also under torch's
    deterministic mode (no alert, which a weight gradient would raise); a frozen ``x`` the
    weight gradient alone.  The gradient has the bits of the package function."""
    device = _require_autograd_programs()
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=47)
    x = x0.clone().requires_grad_(frozen != "x")
    w = w0.clone().requires_grad_(frozen != "w")
    calls = _count_launches(monkeypatch)
    mode = _torch_deterministic() if frozen == "w" else contextlib.nullcontext()
    with mode:
        _step(_wrapper(offs), [x, w], (g,), ckpt="non_reentrant")
    assert calls["fwd"] == [SMALL_SHAPE]
    if frozen == "w":
        assert calls["dgrad"] == [SMALL_SHAPE] and calls["wgrad"] == []
        assert w.grad is None
        assert torch.equal(
            x.grad, pkg.cake_moe_grouped_gemm_nondet_train_dgrad(g, w0, offs)
        )
    else:
        assert calls["wgrad"] == [SMALL_SHAPE] and calls["dgrad"] == []
        assert x.grad is None
        assert torch.equal(
            w.grad, pkg.cake_moe_grouped_gemm_nondet_train_wgrad(g, x0, offs)
        )


@pytest.mark.parametrize("grad", [True, False], ids=["grad", "no_grad"])
def test_wrapper_forward_cuda_graph_replay(grad, record_property):
    """A CUDA graph captured around ``cake_moe_grouped_gemm_nondet`` (with leaves that require grad and
    grad mode on, or under ``no_grad``) replays the forward launch the wrapper makes after
    ``apply``: after new group boundaries (same ``sum_m``) are written into ``offs``,
    every replay gives the bits of the eager wrapper on those boundaries."""
    device = _require_program("fwd")
    first, second = list(SMALL_SIZES), [1, 500, 250, 250]
    x0, w0, _g, offs = _inputs(first, *SMALL_SHAPE, device, seed=48)
    x = x0.clone().requires_grad_(grad)
    w = w0.clone().requires_grad_(grad)
    wrapper = _wrapper(offs)
    grad_mode = contextlib.nullcontext if grad else torch.no_grad
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with grad_mode(), torch.cuda.stream(side):
        wrapper(x, w)  # program load before the capture
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with grad_mode(), torch.cuda.graph(graph):
        y = wrapper(x, w)
    assert (y.grad_fn is not None) == grad

    def draw(d):
        # the draw's inputs, written into the captured leaves (and their sources)
        x1, w1, _g1, _ = _inputs(first, *SMALL_SHAPE, device, seed=d.seed)
        with torch.no_grad():
            for dst, src in ((x0, x1), (w0, w1), (x, x1), (w, w1)):
                dst.copy_(src)
        for label, sizes in (("first", first), ("second", second), ("first", first)):
            offs.copy_(_offs(sizes, device))
            y.detach().fill_(float("nan"))
            graph.replay()
            eager = pkg.cake_moe_grouped_gemm_nondet(x0, w0, offs)
            torch.cuda.synchronize()
            assert torch.equal(y.detach(), eager), sizes
            d.op(f"Y({label})", y.detach(), "fwd", x0, w0, sizes)

    judge_draws(record_property, draw, seed=48)


@pytest.mark.parametrize("checkpointed", [False, True], ids=["plain", "checkpoint"])
def test_wrapper_retains_the_memory_of_the_in_forward_path(checkpointed):
    """Against the control arm (direct ``apply``), plain and under a non-reentrant
    checkpoint, after a warm-up: the same allocated memory after the forward, a backward
    peak no higher, and after the backward and ``del y`` the two gradients alone (dropping
    them returns to the memory before the forward)."""
    device = _require_autograd_programs()
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=49)
    ckpt = "non_reentrant" if checkpointed else None

    def measure(gemm):
        x, w = _leaves(x0, w0)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated(device)
        if checkpointed:
            y = torch.utils.checkpoint.checkpoint(gemm, x, w, use_reentrant=False)
        else:
            y = gemm(x, w)
        torch.cuda.synchronize()
        forward = torch.cuda.memory_allocated(device) - base
        torch.cuda.reset_peak_memory_stats(device)
        y.backward(g)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(device) - base
        del y
        kept = torch.cuda.memory_allocated(device) - base
        grads = x.grad.untyped_storage().nbytes() + w.grad.untyped_storage().nbytes()
        x.grad = w.grad = None
        assert torch.cuda.memory_allocated(device) == base
        return forward, peak, kept, grads

    arms = (_wrapper(offs), _in_forward(offs))
    for gemm in arms:  # stream workspaces and the queue probe
        _step(gemm, _leaves(x0, w0), (g,), ckpt=ckpt)
    new, old = (measure(gemm) for gemm in arms)
    assert new[0] == old[0], (new, old)
    assert new[1] <= old[1], (new, old)
    assert new[2] == new[3] and old[2] == old[3], (new, old)


def test_wrapper_does_not_synchronize():
    """After a warm-up, a forward and a checkpointed step (the forward, then the backward
    with its recomputation) through the wrapper and through the control arm run under
    ``torch.cuda.set_sync_debug_mode("error")``, so without a host synchronisation, and
    give the same gradients (``dW`` of the 256-wide k tile)."""
    device = _require_autograd_programs()
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=50)
    arms = (_wrapper(offs), _in_forward(offs))
    for gemm in arms:
        _step(gemm, _leaves(x0, w0), (g,), ckpt="non_reentrant")
    leaves = [_leaves(x0, w0) for _ in arms]
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for gemm, (x, w) in zip(arms, leaves, strict=True):
            gemm(x, w)
            y = torch.utils.checkpoint.checkpoint(gemm, x, w, use_reentrant=False)
            y.backward(g)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    (x_new, w_new), (x_old, w_old) = leaves
    assert torch.equal(x_new.grad, x_old.grad)
    assert torch.equal(w_new.grad, w_old.grad)


def test_wrapper_under_jit_trace(monkeypatch):
    """Under ``torch.jit.trace`` the wrapper keeps the launch inside ``forward`` (a trace
    records ``apply`` only): the traced function replayed on a new ``x`` launches the
    forward once and gives the eager wrapper's bits."""
    device = _require_program("fwd")
    x0, w0, _g, offs = _inputs(SMALL_SIZES, *SMALL_SHAPE, device, seed=51)
    x1 = _inputs(SMALL_SIZES, *SMALL_SHAPE, device, seed=52)[0]
    traced = torch.jit.trace(
        lambda a, b, o: pkg.cake_moe_grouped_gemm_nondet(a, b, o),
        (x0, w0, offs),
        check_trace=False,
    )
    calls = _count_launches(monkeypatch)
    out = traced(x1, w0, offs)
    torch.cuda.synchronize()
    assert calls["fwd"] == [SMALL_SHAPE]
    eager = pkg.cake_moe_grouped_gemm_nondet(x1, w0, offs)
    assert torch.equal(out, eager)
    assert not torch.equal(
        eager, pkg.cake_moe_grouped_gemm_nondet_train_forward(x0, w0, offs)
    )


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_wrapper_under_torch_compile(backend):
    """``torch.compile`` (``backend``) of a non-reentrant checkpointed region through the
    wrapper gives the bits of the eager checkpointed step (``Y``, ``dX``, ``dW`` of the
    256-wide k tile); under Dynamo the wrapper keeps the launch inside ``forward``
    (Dynamo cannot lift the deferred launch out of the checkpointed region).  Where the
    compiled step raises, the control arm (direct ``apply``)
    must raise the same exception type, and the case is skipped with that failure as the
    reason (a limit the wrapper did not introduce); a failure of the wrapper alone fails."""
    import torch._dynamo

    device = _require_autograd_programs()
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=53)
    eager = _step(_wrapper(offs), _leaves(x0, w0), (g,), ckpt="non_reentrant")

    def compiled_step(gemm):
        def region(a, b):
            return torch.utils.checkpoint.checkpoint(gemm, a, b, use_reentrant=False)

        torch._dynamo.reset()
        try:
            step = torch.compile(region, backend=backend)
            return _step(step, _leaves(x0, w0), (g,)), None
        except Exception as exc:  # noqa: BLE001 - compared with the control arm
            return None, exc
        finally:
            torch._dynamo.reset()

    got, failure = compiled_step(_wrapper(offs))
    if failure is None:
        _assert_same_step(got, eager)
        return
    _, control_failure = compiled_step(_in_forward(offs))
    assert type(control_failure) is type(failure), (
        f"torch.compile ({backend}) fails through the wrapper only: {failure!r}; "
        f"control arm: {control_failure!r}"
    )
    pytest.skip(
        f"torch.compile ({backend}) fails the same way through CakeMoEGroupedGemmNondetFunction.apply: "
        f"{type(failure).__name__}: {str(failure)[:400]}"
    )


def test_direct_apply_keeps_the_in_forward_launch(monkeypatch):
    """A direct ``CakeMoEGroupedGemmNondetFunction.apply(x, w, offs)`` launches the forward inside
    ``forward`` and gives the wrapper's bits (``Y``, ``dX``, ``dW`` of the 256-wide k
    tile); a stale fourth argument (``apply(..., True)``) raises ``TypeError``; shape and
    offset errors, which the wrapper now raises after autograd saved the inputs, are
    still ``ValueError``."""
    device = _require_autograd_programs()
    x0, w0, g, offs = _ordered_inputs(device, *SMALL_SHAPE, seed=54)
    calls = _count_launches(monkeypatch)
    wrapped = _step(_wrapper(offs), _leaves(x0, w0), (g,))
    direct = _step(_in_forward(offs), _leaves(x0, w0), (g,))
    assert calls["fwd"] == [SMALL_SHAPE] * 2
    _assert_same_step(direct, wrapped)
    x, w = _leaves(x0, w0)
    with pytest.raises(TypeError, match="takes no fourth argument"):
        cake_autograd.CakeMoEGroupedGemmNondetFunction.apply(x, w, offs, True)
    n, k = SMALL_SHAPE
    for bad_w, bad_offs in (
        (w0[:, : n - 128], offs),  # N % 256 != 0
        (w0[:, :, : k // 2], offs),  # K of w differs from x's
        (w0, offs.to(torch.int64)),
    ):
        with pytest.raises(ValueError):
            pkg.cake_moe_grouped_gemm_nondet(
                x, bad_w.clone().requires_grad_(True), bad_offs
            )


@pytest.mark.parametrize(
    ("pitch", "elems"),
    [
        ("base address", 1),
        ("base address", 4),
        ("row stride", 1),
        ("row stride", 4),
        ("expert stride", 1),
        ("expert stride", 4),
    ],
)
def test_wgrad_fp32_misaligned_out_goes_through_a_scratch(monkeypatch, pitch, elems):
    """An fp32 ``out`` written without ``accumulate`` whose base address, row stride or
    expert stride is ``elems`` elements (4 or 16 bytes) off a multiple of 32 bytes, with
    an empty group on the 512-wide k tile: off 16 bytes, or off 32 bytes where a bound
    build stores C in 32-byte vectors on the plan (``stage_store_bytes``), the preparation
    binds a contiguous scratch (``copy_from``) that the launch copies into ``out``,
    or, off 32 bytes only on ``main_halves`` with tail splits, the architecture's
    ``F32_OFF32_STAGES`` stage (at most ``F32_OFF32_MAX_GROUPS`` groups), else the queue
    walk where the route serves it (through the scratch where that stage's build
    stores 32-byte vectors); else it binds ``out``.  The plan is the contiguous ``out``'s (the stage's own for that
    stage), the prepared launch and the one-shot entry give its bits, and the
    NaN-filled bytes around the view keep theirs.  (Bound directly, such an
    ``out`` could fault the launch on the device: a misaligned vector store.)"""
    device = _require_program("wgrad", torch.float32)
    sizes, n, k = [8192, 0, 8192, 8192], 256, 1024
    x, _w, g, offs = _inputs(sizes, n, k, device, seed=41)
    e = len(sizes)
    ref = torch.empty(e, n, k, dtype=torch.float32, device=device)
    direct = prepare_wgrad(g, x, offs, out=ref)
    assert direct.plan["tile_k"] == 512 and direct.copy_from is None, direct.plan
    direct.launch()
    span = e * (n + elems) * (k + elems) + 8
    flat = torch.full((span,), float("nan"), dtype=torch.float32, device=device)
    out = {
        "base address": flat[elems : elems + e * n * k].view(e, n, k),
        "row stride": flat[: e * n * (k + elems)].view(e, n, k + elems)[:, :, :k],
        "expert stride": flat.as_strided((e, n, k), (n * k + elems, k, 1)),
    }[pitch]
    inside = torch.zeros(span, dtype=torch.bool, device=device)
    index = torch.arange(span, device=device)
    inside[index.as_strided(out.shape, out.stride(), out.storage_offset())] = True
    arch = cb.SUPPORTED_COMPUTE_CAPABILITIES[torch.cuda.get_device_capability(device)]
    need = max(
        cb.stage_store_bytes(
            route, stage, arch, tail_splits=direct.plan["tail_splits"] > 1
        )
        for route, stage in zip(direct.bound_routes, direct.stages, strict=True)
    )
    tail = direct.stages[0] == cb.F32_OFF32_FROM and direct.plan["tail_splits"] > 1
    route, alt = direct.bound_routes[0], cb.F32_OFF32_STAGES.get(arch)
    off32 = elems % 4 == 0 and tail and need > cb.F32_OUT_ALIGN
    twin = off32 and alt is not None
    twin = twin and e <= cb.F32_OFF32_MAX_GROUPS.get(arch, e)
    twin = twin and cb._off32_fits(route, direct.stages[0], alt, arch)
    queue = off32 and not twin and cb.stage_served(route, cb.QUEUE_STAGE, arch)
    launch = prepare_wgrad(g, x, offs, out=out)
    # Copied where the bound builds' widest store does not fit out (any stage, the alternative's too).
    bound = max(
        cb.stage_store_bytes(
            route, stage, arch, tail_splits=launch.plan["tail_splits"] > 1
        )
        for route, stage in zip(launch.bound_routes, launch.stages, strict=True)
    )
    scratch = elems * 4 % bound != 0
    assert (launch.copy_from is not None) == scratch, launch.stages
    if twin:
        # The stage's own plan and bits: those of a contiguous out bound to it.
        stage = (alt, alt.startswith("main_wave"))
        monkeypatch.setattr(cb, "select_wgrad_stage", lambda *a, **kw: stage)
        direct = prepare_wgrad(g, x, offs, out=ref)
        direct.launch()
    stages = [cb.QUEUE_STAGE] + direct.stages[1:] if queue else direct.stages
    assert launch.plan == direct.plan and launch.stages == stages, launch.plan
    launch.launch()
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), "bits differ"
    out.fill_(float("nan"))
    pkg.cake_moe_grouped_gemm_nondet_train_wgrad(g, x, offs, out=out)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), "one-shot bits"
    assert bool(flat[~inside].isnan().all()), "a launch wrote outside the view"


# The off-32 calls of 152-SM sm_103a (GB300): N 6144, K 2048 and 131072 rows, whose plan
# takes ``main_halves`` with tail splits; four groups (at most ``F32_OFF32_MAX_GROUPS``)
# and six.
OFF32_PART = ("sm_103a", 152)
OFF32_CALLS = ((4, 131072, 6144, 2048), (6, 131072, 6144, 2048))


def _offset_aligned(out, align):
    """``cb._out_aligned`` of a meta tensor, read from its storage offset (no address)."""
    size = out.element_size()
    if int(out.storage_offset()) * size % align or int(out.stride(1)) * size % align:
        return False
    return out.shape[0] <= 1 or int(out.stride(0)) * size % align == 0


def test_wgrad_fp32_off32_stage_by_group_count(monkeypatch):
    """On 152-SM sm_103a an fp32 ``out`` written without ``accumulate`` that is 16 but not
    32 bytes aligned (a base 16 bytes off, or a row pitch of ``K + 4``) on a plan whose
    ``main_halves`` has tail splits binds, into ``out`` (no scratch), the part's
    ``F32_OFF32_STAGES`` stage (``main_wave_halves``) for a call of at most
    ``F32_OFF32_MAX_GROUPS`` groups, and the queue walk with the plan of ``main_halves``
    for a call with more; both row tables alike.  A contiguous ``out`` binds
    ``main_halves``.  The calls prepare with no ``queue_walk`` rule (one binds the
    queue walk for the six-group call into any ``out``) and no ``det_copy_overwrite_rules``
    rule (the overwrite copies of a storage class have their own tests).  (A CPU check:
    meta tensors, the alignment read from the storage offset.)"""
    from tests.cake.test_helpers import cake_moe_device_slice as ds

    arch, sms = OFF32_PART
    alt = cb.F32_OFF32_STAGES[arch]
    limit = cb.F32_OFF32_MAX_GROUPS[arch]
    assert alt == "main_wave_halves" and limit == 4, (alt, limit)
    prepare = cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad
    meta = torch.device("meta")
    seen = set()
    with monkeypatch.context() as mp:
        package = ds.Package("cake_moe_grouped_gemm_nondet_train")
        ds.fake_device(mp, package, arch, sms)
        mp.setattr(cb, "_out_aligned", _offset_aligned)
        mp.setitem(package.constants, "queue_walk", [])
        mp.setitem(package.constants, "det_copy_overwrite_rules", [])
        for e, rows, n, k in OFF32_CALLS:
            g = torch.empty(rows, n, dtype=torch.bfloat16, device=meta)
            x = torch.empty(rows, k, dtype=torch.bfloat16, device=meta)
            flat = torch.empty(e * n * k + 4, dtype=torch.float32, device=meta)
            pitched = torch.empty(e, n, k + 4, dtype=torch.float32, device=meta)
            outs = {"base": flat[4:].view(e, n, k), "row pitch": pitched[:, :, :k]}
            contiguous = torch.empty(e, n, k, dtype=torch.float32, device=meta)
            want = alt if e <= limit else cb.QUEUE_STAGE
            for form in ("E", "L"):
                extra = {} if form == "E" else {"num_groups": e}
                offs = torch.empty(e + (form == "L"), dtype=torch.int32, device=meta)
                plain = prepare(g, x, offs, out=contiguous, **extra)
                what = (e, form, plain.stages)
                assert plain.stages[0] == "main_halves", what
                assert plain.plan["tail_splits"] > 1 and plain.copy_from is None, what
                for label, out in outs.items():
                    launch = prepare(g, x, offs, out=out, **extra)
                    got = (launch.stages[0], launch.copy_from is None)
                    assert got == (want, True), (what, label, launch.stages)
                    assert launch.stages[1:] == plain.stages[1:], (what, label)
                    if e > limit:
                        assert launch.plan == plain.plan, (what, label)
                    seen.add(e <= limit)
    assert seen == {True, False}, seen


# The calls of the weight-gradient route memo tests (``cake_backend`` module
# docstring, the route memo): on 152-SM sm_103a, 148-SM sm_100a and 212-SM sm_107a,
# overwrites and accumulates that bind the deterministic copies, the queue walk and
# the selected stages: (arch, SMs, groups, rows, N, K, out dtype, accumulate).
# O14A(memo)
MEMO_CALLS = (
    ("sm_103a", 152, 8, 131072, 6144, 2048, torch.bfloat16, False),
    ("sm_103a", 152, 8, 131072, 6144, 2048, torch.bfloat16, True),
    ("sm_103a", 152, 8, 131072, 4096, 1024, torch.bfloat16, True),
    ("sm_103a", 152, 8, 131072, 4096, 1024, torch.bfloat16, False),
    ("sm_103a", 152, 8, 8192, 256, 4096, torch.float32, False),
    ("sm_103a", 152, 6, 16384, 1024, 4096, torch.float32, True),
    ("sm_100a", 148, 8, 131072, 6144, 2048, torch.bfloat16, False),
    ("sm_100a", 148, 8, 131072, 4096, 1024, torch.bfloat16, True),
    ("sm_107a", 212, 8, 131072, 4096, 1024, torch.bfloat16, True),
    ("sm_107a", 212, 8, 131072, 4096, 1024, torch.bfloat16, False),
)


def _memo_structure(launch):  # O14A(memo)
    """What a weight-gradient preparation binds: its stages, plan, launches (route,
    program, argument count, workspace and split slots) and flags."""
    launches = [
        (
            item.route,
            item.program,
            len(item.arguments),
            [list(slot) for slot in item.workspace_slots],
            list(item.split_slots),
        )
        for item in launch.launches
    ]
    flags = (
        launch.add_from is None,
        launch.copy_from is None,
        bool(launch.zero_fill),
        bool(launch.bump_version),
        bool(launch.order_varying),
    )
    return tuple(launch.stages), dict(launch.plan), launches, flags


@pytest.mark.parametrize("loadable", [True, False])
def test_wgrad_route_memo_binds_what_it_read(monkeypatch, loadable):  # O14A(memo)
    """A repeated weight-gradient preparation reads its route from the memo
    (``cake_backend`` module docstring, the route memo) and binds what the first
    preparation bound: the same stages, plan, launches and flags, for both row
    tables, an aligned and an unaligned ``out``, and accumulate builds that load or
    not, on calls that bind the deterministic copies, the composed route, the queue
    walk and the selected stages.  A repeat adds no memo entry, and each launch gets
    its own plan.  (A CPU check: meta tensors on a fake device.)"""
    from tests.cake.test_helpers import cake_moe_device_slice as ds

    prepare = cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad
    meta = torch.device("meta")
    checked = 0
    for arch, sms, e, rows, n, k, dtype, acc in MEMO_CALLS:
        with monkeypatch.context() as mp:
            package = ds.Package("cake_moe_grouped_gemm_nondet_train")
            ds.fake_device(mp, package, arch, sms, loadable=loadable)
            g = torch.empty(rows, n, dtype=torch.bfloat16, device=meta)
            x = torch.empty(rows, k, dtype=torch.bfloat16, device=meta)
            for aligned in (True, False):
                flat = torch.empty(e * n * k + 4, dtype=dtype, device=meta)
                out = (flat[: e * n * k] if aligned else flat[4:]).view(e, n, k)
                if acc:
                    mp.setattr(cb, "_accumulate_aligned", lambda out, a=aligned: a)
                for form in ("E", "L"):
                    extra = {} if form == "E" else {"num_groups": e}
                    if acc:
                        extra["accumulate"] = True
                    offs = torch.empty(
                        e + (form == "L"), dtype=torch.int32, device=meta
                    )
                    what = (arch, e, rows, n, k, dtype, acc, aligned, form, loadable)
                    cb.clear_prepare_memo()
                    first = prepare(g, x, offs, out=out, **extra)
                    kept = len(cb._wgrad_route_memo_entries)
                    again = prepare(g, x, offs, out=out, **extra)
                    assert kept >= 1, what
                    assert len(cb._wgrad_route_memo_entries) == kept, what
                    assert _memo_structure(again) == _memo_structure(first), what
                    assert again.plan is not first.plan, what
                    assert again.plan["grid"] is not first.plan["grid"], what
                    checked += 1
    assert checked == len(MEMO_CALLS) * 4, checked


def test_wgrad_route_memo_signature(monkeypatch):  # O14A(memo)
    """The route memo reads the route again (``cb._wgrad_route``) where the call's
    signature differs: another shape, a replaced value of the host plan constants, a
    replaced module function the route reads; and after ``clear_prepare_memo``.
    A replaced ``det_copy_overwrite_rules`` list binds at the next call (the overwrite
    copy of the 8-group bf16 overwrite at N 6144, K 2048 and 131072 rows on 152-SM
    sm_103a binds only while the list names it), and the list put back is the kept
    signature again.  The warnings of a call are issued from the memo too.  A call
    that raises keeps nothing, and the memo keeps at most ``_WGRAD_ROUTE_MEMO_MAX``
    signatures, the oldest dropped first.  (A CPU check: meta tensors on a fake
    device.)"""
    from tests.cake.test_helpers import cake_moe_device_slice as ds

    prepare = cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad
    meta = torch.device("meta")
    route = cb._wgrad_route
    reads = []

    def counted(*args):
        reads.append(args[3])
        return route(*args)

    def broken(*args):
        reads.append("raise")
        raise ValueError("forced route failure")

    e, rows, n, k = 8, 131072, 6144, 2048
    with monkeypatch.context() as mp:
        package = ds.Package("cake_moe_grouped_gemm_nondet_train")
        ds.fake_device(mp, package, "sm_103a", 152)
        mp.setattr(cb, "_wgrad_route", counted)
        g = torch.empty(rows, n, dtype=torch.bfloat16, device=meta)
        x = torch.empty(rows, k, dtype=torch.bfloat16, device=meta)
        offs = torch.empty(e, dtype=torch.int32, device=meta)
        out = torch.empty(e, n, k, dtype=torch.bfloat16, device=meta)
        cb.clear_prepare_memo()
        copy = prepare(g, x, offs, out=out)
        assert copy.stages[0].endswith(cb.DET_COPY_SUFFIX), copy.stages
        assert _memo_structure(prepare(g, x, offs, out=out)) == _memo_structure(copy)
        assert reads == [rows], reads
        cb.clear_prepare_memo()
        prepare(g, x, offs, out=out)
        assert reads == [rows, rows], reads
        rules = package.constants["det_copy_overwrite_rules"]
        mp.setitem(package.constants, "det_copy_overwrite_rules", [])
        plain = prepare(g, x, offs, out=out)
        assert not plain.stages[0].endswith(cb.DET_COPY_SUFFIX), plain.stages
        assert len(reads) == 3, reads
        mp.setitem(package.constants, "det_copy_overwrite_rules", rules)
        assert prepare(g, x, offs, out=out).stages == copy.stages
        assert len(reads) == 3, reads
        served = cb.stage_served
        mp.setattr(cb, "stage_served", lambda *args: served(*args))
        assert prepare(g, x, offs, out=out).stages == copy.stages
        assert len(reads) == 4, reads
        prepare(g[:-256], x[:-256], offs, out=out)
        assert reads[-1] == rows - 256 and len(reads) == 5, reads
        # A composed accumulate (the "alignment" reason, 8 groups, N 4096, K 1024) warns
        # from the memo too: the warnings are issued at every call.
        ge = torch.empty(rows, 4096, dtype=torch.bfloat16, device=meta)
        xe = torch.empty(rows, 1024, dtype=torch.bfloat16, device=meta)
        acc = torch.empty(e, 4096, 1024, dtype=torch.bfloat16, device=meta)
        mp.setattr(cb, "_accumulate_aligned", lambda out: False)
        for _ in range(2):
            mp.setattr(cb, "_WARNED", set())
            with pytest.warns(UserWarning, match="32-byte aligned"):
                composed = prepare(ge, xe, offs, out=acc, accumulate=True)
            assert composed.plan["accumulate_reason"] == "alignment", composed.plan
        assert len(reads) == 6, reads
        mp.setattr(cb, "_wgrad_route", broken)
        cb.clear_prepare_memo()
        for _ in range(2):
            with pytest.raises(ValueError, match="forced route failure"):
                prepare(g, x, offs, out=out)
        assert reads[-2:] == ["raise", "raise"], reads
        assert not cb._wgrad_route_memo_entries
        mp.setattr(cb, "_wgrad_route", counted)
        limit = cb._WGRAD_ROUTE_MEMO_MAX
        for i in range(limit + 8):
            m = 256 * (i + 1)
            prepare(g[:m], x[:m], offs, out=out)
            assert len(cb._wgrad_route_memo_entries) <= limit, i
        assert len(cb._wgrad_route_memo_entries) == limit
        before = len(reads)
        prepare(g[: 256 * (limit + 8)], x[: 256 * (limit + 8)], offs, out=out)
        assert len(reads) == before, "the newest signature was dropped"
        prepare(g[:256], x[:256], offs, out=out)
        assert len(reads) == before + 1, "the oldest signature was kept"


@pytest.mark.parametrize("pitch_off", [1, 2])
def test_wgrad_fp32_one_expert_takes_any_expert_stride(pitch_off):
    """A one-expert fp32 ``out`` whose expert stride (``N * K + pitch_off`` elements)
    is not a multiple of 16 bytes: no launch reads the stride of a single expert, so
    the weight gradient on the 512-wide k tile is written into ``out`` in place (no
    scratch) as into a contiguous ``out``, bit for bit (the host gives the programs an
    expert stride of 0 there, which the TMA descriptor of C accepts), and nothing past
    the view changes."""
    device = _require_program("wgrad", torch.float32)
    sizes, n, k = [8192], 512, 1024
    x, _w, g, offs = _inputs(sizes, n, k, device, seed=43)
    ref = torch.full((1, n, k), float("nan"), dtype=torch.float32, device=device)
    launch = prepare_wgrad(g, x, offs, out=ref)
    assert launch.plan["tile_k"] == 512, launch.plan
    launch.launch()
    flat = torch.full(
        (n * k + pitch_off + 4,), float("nan"), dtype=torch.float32, device=device
    )
    out = flat.as_strided((1, n, k), (n * k + pitch_off, k, 1))
    assert out.stride(0) * out.element_size() % 16, out.stride()
    strided = prepare_wgrad(g, x, offs, out=out)
    assert strided.copy_from is None, strided.plan
    strided.launch()
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), (
        "bits differ from the contiguous out"
    )
    assert bool(flat[n * k :].isnan().all()), "the launch wrote past the view"
