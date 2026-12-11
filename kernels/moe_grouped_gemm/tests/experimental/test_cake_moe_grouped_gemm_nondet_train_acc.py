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

Weight-gradient accumulation of the non-deterministic ragged BF16 MoE grouped GEMM
package: ``cake_moe_grouped_gemm_nondet_train_prepare_wgrad`` / ``cake_moe_grouped_gemm_nondet_train_wgrad`` with
``accumulate=True`` (``out[e] += G[e].T @ X[e]``) and ``cake_moe_grouped_gemm_nondet`` with
``fuse_wgrad_accumulation=True`` (``w.main_grad += dW`` in the backward).

On the CPU (no program is loaded): the registry's accumulate stages (``<stage>_acc``)
against the exact set this release ships (``SHIPPED_ACC_STAGES``, which the README and
rst feature matrices state too) and against the stages they are builds of (their twins),
the ``build.json`` entries, the accumulate plans against the overwrite plans over the
owner rows at every SM count, the fused / composed route choice (the 256-wide k tile, a
two-launch tail-reduce tail, a stage without an accumulate build, a build that cannot
load by the loader's static rule, the alignment; the ordered and the unordered
one-launch tail both fuse), the refusal of an architecture listed in both tail lists or
in neither where no ``tail_reduce`` stage serves it, the deterministic copies (the
shipped set, their rules, the calls that bind them with the two-launch plan and those
that do not), the checks of ``out``, the dormant
alert (only before an order-varying launch, whatever the route: a split tail planned
under ``unordered_tail_archs``, which the shipped constants leave empty, so no shipped
plan varies), the signatures, the facade's handoff (no deterministic route) and the
autograd flag's refusals.  On a GPU: the fused route against its bitwise oracles
(``out0.add_(dW)`` with the overwrite in ``out``'s dtype on the groups with rows, split
ordered tails included; fp32 and bf16) and judged
against the naive BF16 tier over ``cake_naive.DRAWS`` inputs
(``tests/cake/test_helpers/cake_moe_judge.py``), on forced forms and on the benchmark
rows as planned, bitwise run to run with the stream's tail slots garbage-filled before
every launch, the composed route
against ``out.add_``, empty groups, padding, ``sum_m == 0``, short groups, concurrent
streams and graph replay (bitwise an isolated eager launch), the deterministic copies
(run to run and graph replay bitwise, an unsplit tail bitwise ``out0.add_(dW)``, the
naive tier, the benchmark rows they bind), allocations, the version counter, the
autograd flag, and a fused split-tail backward under torch's deterministic
mode (no alert, the bits of the mode-off run).  A fused case the shipped set promises
fails unless the call is fused; it skips (``"cannot load"`` in the reason) only where the
build's library cannot load in this environment (neither prebuilt nor a JIT toolkit at
its ``min_cuda``), where the call composes instead.

``python -m tests.experimental.test_cake_moe_grouped_gemm_nondet_train_acc sanitize`` (from the
repository root) runs one small launch of every accumulate build the device serves, with
an unsplit and a split tail, for ``compute-sanitizer --tool memcheck | racecheck |
synccheck``.
"""

import contextlib
import importlib
import importlib.util
import inspect
import os
import shutil
import sys
import types
import warnings

import pytest
import torch
import torch.utils.checkpoint

from tests.cake.test_helpers.cake_moe_judge import (
    judge_draws,
    naive_sum,
    oracle_sum,
    product,
    raise_misses,
)
from tests.cake.test_helpers.cake_naive import DRAWS, draw_seed
from tests.experimental import test_cake_moe_grouped_gemm_nondet_train as base

pkg = base.pkg
cb = base.cb
cake_jit = base.cake_jit
cake_autograd = base.cake_autograd
ROUTES = base.ROUTES
PROGRAMS = base.PROGRAMS
HOST_PLAN_CONSTANTS = base.HOST_PLAN_CONSTANTS
DTYPE_NAMES = base.DTYPE_NAMES
ACC = cb.ACC_SUFFIX
# The stages with an accumulate build: the planner-reachable 512-wide k tile forms and
# the queue walk (``cake_backend.wgrad_queue_walk``).
TWIN_FORMS = ("main_halves", "main_wave_halves", "main_halves_k256t", cb.QUEUE_STAGE)
F32_K512 = cake_jit.record_name("wgrad", out_dtype="float32", tile_k=512)
BF16_K512 = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=512)
# The accumulate builds this release ships, route -> architecture -> stages, the same for
# an fp32 and a bf16 ``out`` (the 512-wide k tile route of each dtype).  The registry
# serves exactly these (``test_acc_bindings_are_the_shipped_set``), and the README feature
# matrix states the same (``test_docs_list_the_shipped_acc_builds``).
K512_ACC_STAGES = {
    "sm_100a": ("main_halves_acc", "main_wave_halves_acc", "main_halves_queue_acc"),
    "sm_103a": ("main_halves_acc", "main_wave_halves_acc", "main_halves_queue_acc"),
    "sm_107a": ("main_halves_acc", "main_halves_k256t_acc"),
}
SHIPPED_ACC_STAGES = {F32_K512: K512_ACC_STAGES, BF16_K512: K512_ACC_STAGES}
# The unaligned-C builds (the accumulate stage's name with ``C4``): the fp32 route serves
# one beside each of its accumulate builds, for an fp32 ``out`` the accumulate builds
# cannot take (``cb.ACC_C4_ALIGN``); the bf16 route serves none
# (``test_c4_bindings_are_the_shipped_set``).
C4 = cb.ACC_C4_SUFFIX
# The architectures with unaligned-C builds; sm_107a ships none, so such an ``out``
# composes there (``"alignment"``).
C4_ARCHS = ("sm_100a", "sm_103a")
K512_C4_STAGES = {
    arch: tuple(stage + C4 for stage in stages)
    for arch, stages in K512_ACC_STAGES.items()
    if arch in C4_ARCHS
}
SHIPPED_C4_STAGES = {F32_K512: K512_C4_STAGES}
# The deterministic copies (``cake_backend`` module docstring, accumulate mode) this release
# ships, route -> architecture -> stages: on the bf16 512-wide k tile route the copies of
# the deterministic package's accumulate builds of ``COPY_FORMS`` (``<form>`` + ``COPY``),
# those of ``DET_COPY_FORMS`` on sm_107a and of ``main_halves``, ``main_wave_halves`` and
# the queue walk on sm_100a and sm_103a; on the fp32 512-wide k tile route those of
# ``main_halves`` on all three and of the queue walk on sm_100a and sm_103a; and the copy
# of its tail reduce's (``TAIL_REDUCE_ACC``) where the copies it sums run: on all three
# on each route; the bf16 program also on the bf16 256-wide k tile route (the split tail of
# ``main_halves_k256t``, on all three: one program builds both tiles).  The registry
# serves exactly these
# (``test_det_copies_are_the_shipped_set``); the copies of the overwrite builds are the
# non-deterministic suite's (``base.SHIPPED_OVERWRITE_COPIES``).
BF16_K256 = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=256)
COPY = ACC + cb.DET_COPY_SUFFIX
DET_COPY_FORMS = ("main_halves", "main_halves_k256t")
# The stages the shipped stage rules of ``det_copy_accumulate_rules`` name on ``DET_COPY_PART``
# (the copies of the other forms ship too; single-shape rules of ``DET_COPY_SHAPES`` bind
# the copy of ``main_halves_k256t`` there).
DET_COPY_RULE_FORMS = ("main_halves",)
COPY_FORMS = DET_COPY_FORMS + ("main_wave_halves", cb.QUEUE_STAGE)
SHIPPED_DET_COPIES = {
    BF16_K512: {
        **{
            arch: tuple(
                form + COPY
                for form in ("main_halves", "main_wave_halves", cb.QUEUE_STAGE)
            )
            + (cb.TAIL_REDUCE_ACC,)
            for arch in ("sm_100a", "sm_103a")
        },
        "sm_107a": tuple(form + COPY for form in DET_COPY_FORMS)
        + (cb.TAIL_REDUCE_ACC,),
    },
    F32_K512: {
        **{
            arch: tuple(form + COPY for form in ("main_halves", cb.QUEUE_STAGE))
            + (cb.TAIL_REDUCE_ACC,)
            for arch in ("sm_100a", "sm_103a")
        },
        "sm_107a": ("main_halves" + COPY, cb.TAIL_REDUCE_ACC),
    },
    BF16_K256: {
        arch: (cb.TAIL_REDUCE_ACC,) for arch in ("sm_100a", "sm_103a", "sm_107a")
    },
}
# The part the shipped stage rules of ``det_copy_accumulate_rules`` name
# (``cb.wgrad_det_copy_rule``: any group count and shape of a stage of ``DET_COPY_RULE_FORMS``;
# a stage rule has no shape bound).
DET_COPY_PART = ("sm_107a", 212)
# The single shapes the other shipped rules name for a bf16 ``out``, each with the stage
# the call selects and whether its copy is the queue walk's: (arch, SM count, groups, rows,
# N, K, stage, queue).
DET_COPY_SHAPES = (
    ("sm_100a", 148, 33, 135168, 4096, 2048, "main_halves", False),
    ("sm_100a", 148, 16, 131073, 4096, 4096, "main_wave_halves", True),
    ("sm_100a", 148, 16, 327680, 6144, 2048, "main_halves", True),
    ("sm_100a", 148, 32, 131072, 4096, 6144, "main_wave_halves", False),
    ("sm_100a", 148, 4, 112576, 6144, 2048, "main_halves", False),
    ("sm_103a", 152, 32, 131072, 4096, 2048, "main_halves", False),
    ("sm_103a", 152, 16, 327680, 6144, 2048, "main_halves", True),
    ("sm_103a", 152, 32, 131072, 4096, 6144, "main_wave_halves", True),
    ("sm_103a", 152, 4, 112576, 6144, 2048, "main_halves", False),
    ("sm_103a", 152, 33, 65537, 7168, 7168, "main_halves", True),
    ("sm_103a", 152, 32, 655360, 4096, 4096, "main_wave_halves", False),
    ("sm_103a", 152, 8, 131072, 6144, 2048, "main_halves", True),
    ("sm_103a", 152, 8, 131072, 7168, 2048, "main_halves", True),
    ("sm_103a", 152, 8, 131072, 4096, 1024, "main_halves", False),
    ("sm_100a", 148, 32, 131072, 4096, 2048, "main_halves", False),
    ("sm_100a", 148, 16, 131072, 4096, 4096, "main_wave_halves", True),
    ("sm_103a", 152, 32, 655360, 3840, 7168, "main_wave_halves", True),
    ("sm_107a", 212, 16, 327680, 6144, 2048, "main_halves_k256t", False),
    ("sm_107a", 212, 8, 131072, 6144, 2048, "main_halves_k256t", False),
    ("sm_107a", 212, 32, 327680, 4096, 1024, "main_halves_k256t", False),
)
# The shapes of ``DET_COPY_SHAPES`` whose 512-wide k tile a ``k512_tile_rules`` rule gives
# only to an ``out`` of the 32-byte storage class (its ``"align"`` key): a misaligned
# ``out`` keeps the 256-wide k tile there (``"tile_k"``).
DET_COPY_CLASS_SHAPES = (("sm_103a", 152, 33, 65537, 7168, 7168, "main_halves", True),)
# The same for an fp32 ``out`` (the same tuples).
DET_COPY_F32_SHAPES = (
    ("sm_100a", 148, 6, 16384, 1024, 4096, "main_halves", False),
    ("sm_100a", 148, 8, 8192, 256, 4096, "main_halves", True),
    ("sm_100a", 148, 33, 65537, 7168, 7168, "main_halves", False),
    ("sm_103a", 152, 6, 16384, 1024, 4096, "main_halves", False),
    ("sm_103a", 152, 8, 16384, 2048, 4096, "main_halves", True),
    ("sm_107a", 212, 32, 131072, 4096, 4096, "main_halves", False),
)
# The shapes of each output dtype.
DET_COPY_OUTPUT_SHAPES = {
    torch.bfloat16: DET_COPY_SHAPES,
    torch.float32: DET_COPY_F32_SHAPES,
}


def _kept_route(arch, sms, out_dtype):
    """The route an accumulate at a shape of ``DET_COPY_OUTPUT_SHAPES`` keeps where the
    copies cannot bind: a bf16 ``out`` on the part the first ``composed_accumulate_rules``
    rule names (``COMPOSED_RULE_PART``) composes by that rule, any other its fused
    one-launch build."""
    if out_dtype == torch.bfloat16 and (arch, sms) == COMPOSED_RULE_PART:
        return ("composed", "rule")
    return ("fused", None)


# The output dtypes with accumulate builds (the fused cases run these).
FUSED_DTYPES = tuple(
    dtype
    for dtype, name in DTYPE_NAMES.items()
    if cake_jit.record_name("wgrad", out_dtype=name, tile_k=512) in SHIPPED_ACC_STAGES
)
# The SM counts the CPU plan sweep runs at (every architecture at every count).
SWEEP_SM_COUNTS = (148, 152, 160, 208, 212, 216)
# The owner rows of the sweep: the #5678 benchmark rows plus one group of all rows.
OWNER_ROWS = base.BENCH_WGRAD_ROWS + (("e1_m131072", [131072]),)
# Forced 512-wide k tile shapes of the GPU cases: an empty and a one-row group.
ACC_SIZES = [4100, 0, 4170, 1]
# Empty groups placed where the order puts them in the tail (planned walk engaged, split
# tail): the kernel tests' lists.
EMPTY_TAIL_SIZES = (
    [640, 384, 768, 448, 512, 576, 0, 0],
    [4099] * 4 + [0, 0] + [130] * 2,
)
INT_VIEW = {torch.float32: torch.int32, torch.bfloat16: torch.int16}
prepare_wgrad = base.prepare_wgrad


def _plan_without(plan, *keys):
    return {key: value for key, value in plan.items() if key not in keys}


def _acc_bindings():
    """``(route, stage, arch)`` of every accumulate stage the registry's public routes serve
    (the lead twin routes mirror them: ``test_lead_routes_mirror_their_routes``), the
    deterministic copy of the tail reduce aside (``_det_copy_bindings``)."""
    found = []
    for name, route in ROUTES.items():
        if cake_jit.is_lead_route(name):
            continue
        for item in route["stages"]:
            if not item["name"].endswith(ACC) or base._det_copy(item["name"]):
                continue
            for arch in route["arches"]:
                if arch in PROGRAMS[item["program"]]["arches"]:
                    found.append((name, item["name"], arch))
    return found


def _shipped_bindings(shipped=None):
    """``(route, stage, arch)`` of every accumulate build of ``SHIPPED_ACC_STAGES`` (or of
    ``shipped``)."""
    return [
        (name, stage, arch)
        for name, arches in (SHIPPED_ACC_STAGES if shipped is None else shipped).items()
        for arch, stages in arches.items()
        for stage in stages
    ]


def _acc_copy(stage):
    """Whether ``stage`` is a deterministic copy of an accumulate build: a main stage's
    (``COPY``) or the tail reduce's (``TAIL_REDUCE_ACC``); the copies of the overwrite
    builds (``base._overwrite_copy``) are not."""
    return stage.endswith(COPY) or stage == cb.TAIL_REDUCE_ACC


def _det_copy_bindings():
    """``(route, stage, arch)`` of every deterministic copy of an accumulate build the
    registry's public routes serve (``_acc_copy``)."""
    found = []
    for name, route in ROUTES.items():
        if cake_jit.is_lead_route(name):
            continue
        for item in route["stages"]:
            if not _acc_copy(item["name"]):
                continue
            for arch in route["arches"]:
                if arch in PROGRAMS[item["program"]]["arches"]:
                    found.append((name, item["name"], arch))
    return found


def _tail_route(name, stage, out_dtype):
    """The route whose tail reduce sums the two-launch split tail of ``stage`` on the route
    ``name`` (a public route or its lead twin) into ``out_dtype``: the 256-wide k tile's
    for ``main_halves_k256t``, else ``name``."""
    if stage != "main_halves_k256t":
        return name
    route = cake_jit.record_name("wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=256)
    return cake_jit.lead_route(route) if cake_jit.is_lead_route(name) else route


def _no_copies(mp):
    """No ``det_copy_accumulate_rules`` rule in ``HOST_PLAN_CONSTANTS``: every call
    binds the builds of this package and plans its tail by the tail lists."""
    mp.setitem(HOST_PLAN_CONSTANTS, "det_copy_accumulate_rules", [])


def _no_rules(mp, *, copies=True):
    """No ``composed_accumulate_rules`` rule in ``HOST_PLAN_CONSTANTS`` and, with
    ``copies``, no ``det_copy_accumulate_rules`` rule either: a call whose stage has an
    accumulate build is fused with the one-launch tail on every part."""
    mp.setitem(HOST_PLAN_CONSTANTS, "composed_accumulate_rules", [])
    if copies:
        _no_copies(mp)


def _promised(arch, form, out_dtype):
    """Whether this release ships the accumulate build of ``form`` for ``out_dtype`` on ``arch``."""
    name = cake_jit.record_name("wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512)
    return form.removesuffix("_gaddr") + ACC in SHIPPED_ACC_STAGES.get(name, {}).get(arch, ())


def _fake_device(monkeypatch, arch, sms, *, checks=True, loadable=True):
    """Run the host of ``_prepare_wgrad`` without a GPU: the operands' device stands for an
    ``arch`` device with ``sms`` SMs, programs load as no-op modules, the descriptor slots
    are plain bytes and every accumulate build's library counts as loadable (``loadable``;
    the loader's rule has its own tests).  ``checks=False`` also skips the accumulate checks
    of ``out`` (for meta tensors, which have no addresses; the checks have their own tests)."""
    monkeypatch.setattr(
        cb, "_check_device", lambda tensors: next(iter(tensors.values())).device
    )
    monkeypatch.setattr(cb, "arch_for", lambda device: arch)
    monkeypatch.setattr(cb, "sm_count", lambda device: sms)
    monkeypatch.setattr(cb, "load_module", lambda *args, **kwargs: base._NoModule())
    monkeypatch.setattr(
        cb,
        "_aligned_bytes",
        lambda n, device, what: torch.empty(n, dtype=torch.uint8, device=device),
    )
    monkeypatch.setattr(cb, "_device_index", lambda device: 0)
    monkeypatch.setattr(cb, "_WARNED", set())
    monkeypatch.setattr(cb, "acc_library_loadable", lambda *args: loadable)
    if not checks:
        monkeypatch.setattr(cb, "_check_accumulate_out", lambda *args: None)
        monkeypatch.setattr(cb, "_accumulate_aligned", lambda out: True)


def _meta_operands(sizes, n, k, out_dtype):
    sum_m, e = sum(sizes), len(sizes)
    meta = torch.device("meta")
    g = torch.empty(sum_m, n, dtype=torch.bfloat16, device=meta)
    x = torch.empty(sum_m, k, dtype=torch.bfloat16, device=meta)
    offs = torch.empty(e, dtype=torch.int32, device=meta)
    out = torch.empty(e, n, k, dtype=out_dtype, device=meta)
    return g, x, offs, out


def _cpu_operands(sizes, n, k, out_dtype):
    sum_m, e = sum(sizes), len(sizes)
    g = torch.zeros(sum_m, n, dtype=torch.bfloat16)
    x = torch.zeros(sum_m, k, dtype=torch.bfloat16)
    offs = torch.tensor(sizes, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    out = torch.zeros(e, n, k, dtype=out_dtype)
    return g, x, offs, out


def _force_k512(monkeypatch, arch):
    """The 512-wide k tile at any rows per group on ``arch``, with the planner's stage rules."""
    monkeypatch.setitem(HOST_PLAN_CONSTANTS["k512_min_rows_per_group"], arch, 1)


def _tail_lists(arch, *, ordered, unordered):
    """``ordered_tail_archs`` and ``unordered_tail_archs`` of ``HOST_PLAN_CONSTANTS``
    with ``arch`` listed in the first exactly when ``ordered`` and in the second exactly
    when ``unordered`` (the other architectures keep their entries)."""
    lists = {}
    for key, listed in (
        ("ordered_tail_archs", ordered),
        ("unordered_tail_archs", unordered),
    ):
        others = [a for a in HOST_PLAN_CONSTANTS[key] if a != arch]
        lists[key] = others + [arch] if listed else others
    return lists


def _set_tail_lists(monkeypatch, arch, *, ordered, unordered):
    """Put ``_tail_lists`` into ``HOST_PLAN_CONSTANTS`` (the preparation's constants)."""
    for key, value in _tail_lists(arch, ordered=ordered, unordered=unordered).items():
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, key, value)


def _queue_output(out_dtype, fused):
    """The ``output`` a weight gradient into ``out_dtype`` names to ``cb.wgrad_queue_walk``:
    ``"accumulate"`` for a fused fp32 accumulate, else the dtype's name (a fused bf16
    accumulate is the bf16 overwrite's walk with an epilogue that adds)."""
    if fused and out_dtype == torch.float32:
        return "accumulate"
    return DTYPE_NAMES[out_dtype]


def _prepare_pair(g, x, offs, out, num_groups=None):
    """The overwrite and the accumulate preparation of the same call (no launch).  The
    overwrite is prepared with no ``det_copy_overwrite_rules`` rule: an accumulate binds
    the builds of the stage the host selects for the call whatever its overwrite binds
    (the copies of the overwrite builds are the non-deterministic suite's checks)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(HOST_PLAN_CONSTANTS, "det_copy_overwrite_rules", [])
        ovw = cb._prepare_wgrad(g, x, offs, out, None, num_groups)
    acc = cb._prepare_wgrad(g, x, offs, out, None, num_groups, accumulate=True)
    return ovw, acc


def _queue_shape(out, rows):
    """The shape keywords of ``cb.wgrad_queue_walk`` the host passes for a weight gradient of
    ``rows`` rows (``g.shape[0]``) into ``out`` ``[E, N, K]``."""
    return {"total_rows": int(rows), "n": int(out.shape[1]), "k": int(out.shape[2])}


def _selected_stage(ovw, arch, rows):
    """The main stage the host selected for ``ovw``'s call before the queue walk: ``ovw``'s
    first stage, or where the overwrite walks the queue the stage ``select_wgrad_stage``
    gives the call.  ``rows`` is the rows of the call's ``g``."""
    stage = ovw.stages[0].removesuffix("_gaddr")
    if stage != cb.QUEUE_STAGE:
        return stage
    e, n, k = (int(v) for v in ovw.out.shape)
    selected, _wave = cb.select_wgrad_stage(
        ovw.record_name,
        k,
        ovw.plan["tile_k"],
        arch,
        HOST_PLAN_CONSTANTS,
        sum_m=int(rows),
        num_groups=e,
        n=n,
    )
    assert selected in cb.QUEUE_SELECTED_STAGES, (selected, arch)
    return selected


def _assert_det_copy_launch(ovw, acc, arch, rows):
    """``acc`` binds the deterministic copies of ``ovw``'s call (``cake_backend`` module
    docstring, accumulate mode): the overwrite's route, k tile and selected stage, the
    fused route (``out`` written in place) with the deterministic package's two-launch
    plan of the same call (``plan_wgrad`` with neither one-launch tail and the tail
    reduce copy's thread count; the tile order of that plan, no ``queue_walk`` rule's),
    the copy the call's ``det_copy_accumulate_rules`` rule names (the selected stage's or
    the queue walk's accumulate build: ``wgrad_det_copy_stage``) and, when the tail is
    split, the copy of the tail reduce's on the route of that tail."""
    stage = _selected_stage(ovw, arch, rows)
    plan = acc.plan
    e, n, k = (int(v) for v in acc.out.shape)
    rule = cb.wgrad_det_copy_rule(
        stage,
        DTYPE_NAMES[acc.out.dtype],
        arch,
        cb.sm_count(acc.out.device),
        e,
        HOST_PLAN_CONSTANTS,
        total_rows=int(rows),
        n=n,
        k=k,
    )
    assert rule is not None, (stage, arch)
    copy = cb.wgrad_det_copy_stage(stage, rule)
    assert copy.removesuffix(COPY) in COPY_FORMS, (copy, arch)
    assert plan["accumulate"] == "fused" and "accumulate_reason" not in plan, plan
    assert not plan["ordered_tail"] and not plan["unordered_tail"], plan
    split = plan["tail_splits"] > 1
    want_copy = (
        copy.removesuffix(cb.DET_COPY_SUFFIX) + "_gaddr" + cb.DET_COPY_SUFFIX
        if arch == "sm_107a"
        and cake_jit.stage_served(
            ovw.record_name,
            copy.removesuffix(cb.DET_COPY_SUFFIX) + "_gaddr" + cb.DET_COPY_SUFFIX,
            arch,
        )
        else copy
    )
    assert acc.stages == (want_copy,) + ((cb.TAIL_REDUCE_ACC,) if split else ())
    assert len(acc.launches) == plan["launches"] == len(acc.stages), plan
    tail = _tail_route(ovw.record_name, stage, acc.out.dtype)
    reduce = cake_jit.stage_binding(tail, cb.TAIL_REDUCE_ACC, arch)["program"]
    want = cb.plan_wgrad(
        sum_m=int(rows),
        num_groups=e,
        n=n,
        k=k,
        tile_k=ovw.plan["tile_k"],
        sm_count=cb.sm_count(acc.out.device),
        reduce_threads=int(PROGRAMS[reduce]["launch"]["block"][0]),
        k256_tail=stage == "main_halves_k256t",
    )
    assert _plan_without(plan, "accumulate", "wave_mode") == want, (plan, want)
    wave = int(HOST_PLAN_CONSTANTS["wave_sync_mode"][arch]) if "wave" in stage else 0
    assert plan["wave_mode"] == ovw.plan["wave_mode"] == wave, plan
    assert acc.add_from is None and acc.copy_from is None and acc.bump_version
    partials = [w for w in acc.workspaces if w.dtype == torch.float32]
    assert len(partials) == 1, [(w.dtype, tuple(w.shape)) for w in acc.workspaces]


def _assert_twin_launch(ovw, acc, arch, rows):
    """``acc`` is ``ovw`` in accumulate mode: the same route and plan apart from the
    accumulate keys, and the binding of its route; a fused launch is one launch with no
    tail-reduce stage, planned with the ordered one-launch tail (shipped constants), but
    for the deterministic copies (``_assert_det_copy_launch``).  ``rows`` is the rows of
    the call's ``g`` (the queue walk's ``total_rows``)."""
    assert ovw.plan["accumulate"] == "off" and "accumulate_reason" not in ovw.plan
    assert acc.record_name == ovw.record_name
    copy = bool(acc.stages) and acc.stages[0].endswith(cb.DET_COPY_SUFFIX)
    if not copy:
        assert _plan_without(
            acc.plan, "accumulate", "accumulate_reason"
        ) == _plan_without(ovw.plan, "accumulate")
    tile_k = ovw.plan["tile_k"]
    stage = ovw.stages[0].removesuffix("_gaddr") if ovw.stages else None
    mode = acc.plan["accumulate"]
    assert mode in cb.ACCUMULATE_MODES and mode != "off"
    aligned = cb._accumulate_aligned(acc.out)
    # An fp32 ``out`` the accumulate builds cannot take binds the unaligned-C build.
    suffix = ACC if aligned else ACC + C4
    if stage is not None:
        selected = _selected_stage(ovw, arch, rows)
        call = {
            "aligned": aligned,
            "output": DTYPE_NAMES[acc.out.dtype],
            "sm_count": cb.sm_count(acc.out.device),
            "num_groups": int(acc.out.shape[0]),
            **_queue_shape(acc.out, rows),
        }
        tail = _tail_route(ovw.record_name, selected, acc.out.dtype)
        want = cb.wgrad_accumulate_mode(
            ovw.record_name,
            selected,
            tile_k,
            arch,
            reduce_name=tail,
            c4=not aligned and cb._accumulate_c4(acc.out),
            **call,
        )
        assert (mode, acc.plan.get("accumulate_reason")) == want, (stage, arch)
        copies = cb.wgrad_det_copy(
            ovw.record_name, tail, selected, tile_k, arch, **call
        )
        assert copy == copies, (stage, arch, acc.stages)
    if not ovw.stages:  # no row: nothing launches either way
        assert acc.stages == () and acc.add_from is None and not acc.zero_fill
        return
    if copy:
        _assert_det_copy_launch(ovw, acc, arch, rows)
    elif mode == "fused":
        # The fused accumulate binds the twin's accumulate stage, or the queue walk's where a
        # ``queue_walk`` rule names the fused accumulate (``wgrad_queue_walk``).
        queue_acc = cb.QUEUE_STAGE + suffix
        shape = _queue_shape(acc.out, rows)
        output = _queue_output(acc.out.dtype, True)
        if acc.stages == (queue_acc,) and stage != cb.QUEUE_STAGE:
            e = acc.out.shape[0]
            assert stage in cb.QUEUE_SELECTED_STAGES, (stage, arch)
            assert cb.wgrad_queue_walk(
                stage, output, arch, cb.sm_count(acc.out.device), e, **shape
            ), (stage, arch, e, shape)
            stage = cb.QUEUE_STAGE
        elif stage in cb.QUEUE_SELECTED_STAGES:
            assert not (
                cb.wgrad_queue_walk(
                    stage,
                    output,
                    arch,
                    cb.sm_count(acc.out.device),
                    acc.out.shape[0],
                    **shape,
                )
                and cake_jit.stage_served(acc.record_name, queue_acc, arch)
            ), (stage, arch, acc.stages)
        want_st = (
            stage + suffix + "_gaddr"
            if ovw.stages[0].endswith("_gaddr")
            else stage + suffix
        )
        assert acc.stages == (want_st,) and len(acc.launches) == 1
        assert acc.plan["tail_reduce_grid"] is None and acc.plan["launches"] == 1
        assert acc.plan["ordered_tail"] and not acc.plan["unordered_tail"], acc.plan
        assert acc.add_from is None and acc.bump_version
    else:
        assert acc.stages == ovw.stages
        assert acc.add_from is not None and not acc.bump_version
        assert (
            acc.add_from.shape == acc.out.shape and acc.add_from.dtype == acc.out.dtype
        )
        assert acc.add_from.is_contiguous()
    assert not acc.zero_fill


# ---------------------------------------------------------------------------
# B. The registry and the host (CPU)
# ---------------------------------------------------------------------------


def test_acc_bindings_are_the_shipped_set():
    """The registry serves exactly the accumulate builds of ``SHIPPED_ACC_STAGES``: the
    512-wide k tile route of each output dtype (fp32 and bf16) serves ``main_halves_acc``
    on sm_100a / sm_103a / sm_107a, ``main_wave_halves_acc`` and ``main_halves_queue_acc``
    on sm_100a / sm_103a and ``main_halves_k256t_acc`` on sm_107a.  A render that lost or
    added an accumulate stage fails here."""
    assert sorted(_acc_bindings()) == sorted(_shipped_bindings())
    for arch in cake_jit.ARCHES:
        for name in DTYPE_NAMES.values():
            route = cake_jit.record_name("wgrad", out_dtype=name, tile_k=512)
            want = bool(SHIPPED_ACC_STAGES.get(route, {}).get(arch))
            assert cb.acc_stage_served(name, arch) == want, (arch, name)
    assert list(FUSED_DTYPES) == [torch.bfloat16, torch.float32]


_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _doc_matrix_row(path, label):
    """The first line of ``path`` whose table row starts with ``label``."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.lstrip("| ").startswith(label):
                return line.rstrip("\n")
    raise AssertionError(f"{path} has no row {label!r}")


def test_docs_list_the_shipped_acc_builds():
    """The README feature-matrix row ``wgrad accumulate, fused`` names, per architecture,
    the twin forms of ``SHIPPED_ACC_STAGES``, the same for an fp32 and a bf16 ``out``."""
    # the package's own README (installed with it as package data)
    readme = os.path.join(os.path.dirname(os.path.abspath(cb.__file__)), "README.md")
    row = _doc_matrix_row(readme, "`wgrad` accumulate, fused")
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    label, per_arch = cells[0], cells[1:]
    assert "fp32" in label and "bf16" in label, label
    assert len(per_arch) == len(cake_jit.ARCHES), row
    for arch, cell in zip(cake_jit.ARCHES, per_arch, strict=True):
        forms = {
            name + ACC for name in cell.replace("`", "").replace(" ", "").split(",")
        }
        for route in (F32_K512, BF16_K512):
            assert forms == set(SHIPPED_ACC_STAGES[route][arch]), (arch, cell, route)


def test_acc_stages_are_builds_of_their_twins():
    """Every accumulate stage the registry serves is ``<twin>_acc`` on a 512-wide k tile
    weight-gradient route, for a twin among the planner-reachable halves forms that the
    route serves on the same architecture; its program is another build with the twin
    program's argument plan, launch shape and FFI entry, under the twin's
    specializations; ``main_halves_k256t_acc`` is served only where ``main_halves_acc``
    is; no new name contains ``det``."""
    bindings = _acc_bindings()
    assert bindings, "the registry serves no accumulate build"
    for name, stage, arch in bindings:
        route = ROUTES[name]
        assert route["op"] == "wgrad" and name.endswith("_k512"), name
        twin = stage[: -len(ACC)]
        assert twin in TWIN_FORMS, (name, stage)
        assert cake_jit.stage_served(name, twin, arch), (name, stage, arch)
        acc_binding = cake_jit.stage_binding(name, stage, arch)
        twin_binding = cake_jit.stage_binding(name, twin, arch)
        assert acc_binding["specializations"] == twin_binding["specializations"]
        acc_program = PROGRAMS[acc_binding["program"]]
        twin_program = PROGRAMS[twin_binding["program"]]
        assert acc_binding["program"] != twin_binding["program"], (name, stage)
        assert acc_program["library"] != twin_program["library"]
        assert acc_program["arg_plan"] == twin_program["arg_plan"], (name, stage)
        assert acc_program["launch"] == twin_program["launch"], (name, stage)
        assert acc_program["ffi_entry"] == twin_program["ffi_entry"]
        for label in (name, stage, acc_binding["program"], acc_program["library"]):
            assert "det" not in label.lower(), label
        if twin == "main_halves_k256t":
            assert cake_jit.stage_served(name, "main_halves" + ACC, arch), (name, arch)
        dtype = (
            "float32"
            if name.startswith("cake_moe_grouped_gemm_wgrad_f32")
            else "bfloat16"
        )
        assert cb.acc_stage_served(dtype, arch)


def test_det_copies_are_the_shipped_set():
    """The registry serves exactly the deterministic copies of ``SHIPPED_DET_COPIES`` (the
    lead twin routes mirror them: ``test_lead_routes_mirror_their_routes``).  A main
    stage's copy (``<form>`` + ``COPY``) is served where its form is (same route and
    architecture) and the copy of the tail reduce's accumulate build on the route of the
    form's split tail; each copy takes the two-launch tail's ``partials`` and no slots or
    tickets; no new name contains ``det`` (the reproducibility suite checks each copy
    against the deterministic package's build it copies).  Every
    ``det_copy_accumulate_rules`` rule names a selected stage (a form of
    ``DET_COPY_FORMS`` or a stage the queue walk replaces) on an architecture and output
    whose routes serve both of the copies it binds (``wgrad_det_copy_stage``), and only
    the keys of a ``queue_walk`` rule and ``"queue"``."""
    assert sorted(_det_copy_bindings()) == sorted(_shipped_bindings(SHIPPED_DET_COPIES))
    for name, stage, arch in _det_copy_bindings():
        binding = cake_jit.stage_binding(name, stage, arch)
        program = PROGRAMS[binding["program"]]
        plan = [tuple(item) for item in program["arg_plan"]]
        assert ("buffer", "partials") in plan, (name, stage, arch)
        assert ("buffer", "tail_sums") not in plan, (name, stage, arch)
        assert ("buffer", "tail_tickets") not in plan, (name, stage, arch)
        for label in (name, stage, binding["program"], program["library"]):
            assert "det" not in label.lower(), label
        if stage != cb.TAIL_REDUCE_ACC:
            form = stage.removesuffix(COPY)
            assert form in COPY_FORMS, (name, stage)
            assert cake_jit.stage_served(name, form, arch), (name, stage, arch)
            tail = _tail_route(name, form, torch.bfloat16)
            assert cake_jit.stage_served(tail, cb.TAIL_REDUCE_ACC, arch), (tail, arch)
    rules = HOST_PLAN_CONSTANTS["det_copy_accumulate_rules"]
    assert rules, "no det_copy_accumulate_rules rule"
    keys = {"arch", "sm_counts", "stage", "outputs", "groups"}
    optional = set(cb.QUEUE_RULE_BOUNDS) | {"queue"}
    for rule in rules:
        assert keys <= set(rule) and set(rule) - keys <= optional, rule
        assert rule["stage"] in DET_COPY_FORMS + cb.QUEUE_SELECTED_STAGES, rule
        assert rule.get("queue", False) in (True, False), rule
        low, high = rule["groups"]
        assert 1 <= low and (high is None or low <= high), rule
        assert rule["sm_counts"] and all(int(v) > 0 for v in rule["sm_counts"]), rule
        for output in rule["outputs"]:
            name = cake_jit.record_name("wgrad", out_dtype=output, tile_k=512)
            tail = _tail_route(name, rule["stage"], getattr(torch, output))
            copy = cb.wgrad_det_copy_stage(rule["stage"], rule)
            assert cake_jit.stage_served(name, copy, rule["arch"]), rule
            assert cake_jit.stage_served(tail, cb.TAIL_REDUCE_ACC, rule["arch"]), rule


def test_det_copy_rules_name_exactly_their_calls():
    """The shipped ``det_copy_accumulate_rules`` rules name the bf16 accumulate on the
    212-SM sm_107a part (``DET_COPY_PART``) whose selected stage is a form of
    ``DET_COPY_RULE_FORMS``, at any group count and shape, and the single shapes of
    ``DET_COPY_OUTPUT_SHAPES`` with their output and stage: ``wgrad_det_copy_rule`` names
    such a call and no call of another stage, output, SM count, architecture, group
    count, rows, N or K, nor one that leaves the output, the SM count, the group count or
    a bounded shape value as None; a shape rule binds the queue walk's copy exactly where
    ``DET_COPY_OUTPUT_SHAPES`` says.  A rule's optional bound reads the shape as a
    ``queue_walk`` rule does (a bound whose value is None fails).  (A CPU check.)"""
    c = HOST_PLAN_CONSTANTS
    arch, sms = DET_COPY_PART
    rules = c["det_copy_accumulate_rules"]
    stage_rules = [
        r
        for r in rules
        if (r["arch"], r["sm_counts"]) == (arch, [sms]) and "rows" not in r
    ]
    shape_rules = [r for r in rules if r not in stage_rules]
    assert sorted(rule["stage"] for rule in stage_rules) == sorted(DET_COPY_RULE_FORMS)
    for rule in stage_rules:
        what = (rule["arch"], rule["sm_counts"], rule["outputs"], rule["groups"])
        assert what == (arch, [sms], ["bfloat16"], [1, None]), rule
        assert set(rule) == {"arch", "sm_counts", "stage", "outputs", "groups"}, rule
    named = {dtype: [] for dtype in DET_COPY_OUTPUT_SHAPES}
    for rule in shape_rules:
        bounds = [rule[key] for key in ("groups", "rows", "n", "k")]
        assert all(low == high for low, high in bounds), rule
        assert len(rule["outputs"]) == 1 and len(rule["sm_counts"]) == 1, rule
        named[getattr(torch, rule["outputs"][0])].append(
            (rule["arch"], rule["sm_counts"][0], *(low for low, _high in bounds))
            + (rule["stage"], rule.get("queue", False))
        )
    for dtype, shapes in DET_COPY_OUTPUT_SHAPES.items():
        assert named[dtype] == list(shapes), (dtype, named[dtype])
    rule = cb.wgrad_det_copy_rule
    for dtype, shapes in DET_COPY_OUTPUT_SHAPES.items():
        output = DTYPE_NAMES[dtype]
        for part, count, groups, rows, n, k, stage, queue in shapes:
            shape = {"total_rows": rows, "n": n, "k": k}
            got = rule(stage, output, part, count, groups, c, **shape)
            assert got is not None, (output, part, groups, rows, n, k)
            copy = cb.wgrad_det_copy_stage(stage, got)
            assert copy == (cb.QUEUE_STAGE if queue else stage) + COPY, (part, got)
            other = "main_halves" if stage == "main_wave_halves" else "main_wave_halves"
            other_output = next(name for name in DTYPE_NAMES.values() if name != output)
            other_arch = "sm_100a" if part == "sm_107a" else "sm_107a"
            for args in (
                (other, output, part, count, groups),
                (stage, other_output, part, count, groups),
                (stage, output, part, count - 4, groups),
                (stage, output, part, count + 4, groups),
                (stage, output, other_arch, count, groups),
                (stage, output, part, count, groups - 1),
                (stage, output, part, count, groups + 1),
            ):
                # On ``DET_COPY_PART`` a stage rule names every bf16 call of its stage.
                by_stage = (
                    args[1] == "bfloat16"
                    and (args[2], args[3]) == DET_COPY_PART
                    and args[0] in DET_COPY_RULE_FORMS
                )
                got = rule(*args, c, **shape)
                assert (got is not None) == by_stage, (part, args)
            # A shape one step away may itself be a named shape of the same call.
            named_here = {
                (r, nn, kk)
                for p, cn, g, r, nn, kk, st, _q in shapes
                if (p, cn, g, st) == (part, count, groups, stage)
            }
            for key, values in (
                ("total_rows", (rows - 1, rows + 1, None)),
                ("n", (n - 256, n + 256, None)),
                ("k", (k - 512, k + 512, None)),
            ):
                for value in values:
                    moved = {**shape, key: value}
                    if (moved["total_rows"], moved["n"], moved["k"]) in named_here:
                        continue  # another named shape (its own rule)
                    got = rule(stage, output, part, count, groups, c, **moved)
                    assert got is None, (part, groups, moved)
    shape = {"total_rows": 131072, "n": 4096, "k": 4096}
    for stage in DET_COPY_RULE_FORMS:
        for groups in (1, 4, 32, 1 << 20):
            got = rule(stage, "bfloat16", arch, sms, groups, c, **shape)
            assert got is not None and got["stage"] == stage, (stage, groups)
        assert rule(stage, "bfloat16", arch, sms, 4, c) is not None, stage
        for args in (
            ("float32", arch, sms),
            ("bfloat16", arch, 208),
            ("bfloat16", arch, 216),
            ("bfloat16", "sm_100a", sms),
            ("bfloat16", "sm_103a", 152),
        ):
            assert rule(stage, *args, 4, c, **shape) is None, (stage, args)
        for args in ((None, sms, 4), ("bfloat16", None, 4), ("bfloat16", sms, None)):
            output, count, groups = args
            assert rule(stage, output, arch, count, groups, c, **shape) is None, args
    for stage in ("main", "main_wave", "main_wave_halves", cb.QUEUE_STAGE):
        assert rule(stage, "bfloat16", arch, sms, 4, c, **shape) is None, stage
    bounded = {
        **c,
        "det_copy_accumulate_rules": [
            dict(stage_rules[0], k=[4096, 4096], groups=[2, 8])
        ],
    }
    stage = stage_rules[0]["stage"]
    assert rule(stage, "bfloat16", arch, sms, 4, bounded, **shape) is not None
    for groups, k in ((1, 4096), (9, 4096), (4, 4608), (4, None)):
        got = rule(stage, "bfloat16", arch, sms, groups, bounded, **{**shape, "k": k})
        assert got is None, (groups, k)


def _det_copy_calls():
    """Weight gradients on ``DET_COPY_PART`` whose bf16 accumulate binds the deterministic
    copies with the shipped rules: (groups, rows, N, K, skewed rows); the rows of
    ``OWNER_ROWS`` are prepared as well."""
    return tuple(call[:5] for call in COMPOSED_RULE_STAGE_CALLS) + (
        (8, 131072, 4096, 2048, True),
        (16, 65536, 7168, 2048, False),
        (1, 131072, 4096, 6144, False),
    )


def test_det_copies_bind_where_they_can(monkeypatch):
    """On ``DET_COPY_PART``, a bf16 accumulate whose overwrite selects a form of
    ``DET_COPY_RULE_FORMS``, or whose call is a shape of ``DET_COPY_SHAPES`` on that part,
    binds the deterministic copies with the two-launch plan of the call
    (``_assert_twin_launch``), for ``[E]`` end offsets (the routes' programs) and an
    ``m_indptr`` row table (their lead twins), with a split tail (the tail reduce's copy
    on the route of the split tail) and without; the calls of ``_det_copy_calls`` and the
    rows of ``OWNER_ROWS`` reach every form and both.  Where the copies cannot bind the call keeps the
    route it has without them: libraries that cannot load (``main_halves``: composed by
    the second ``composed_accumulate_rules`` rule; ``main_halves_k256t``: its fused
    one-launch build), no ``det_copy_accumulate_rules`` rule (the same) and a misaligned
    ``out`` (composed, ``"alignment"``).  An fp32 ``out`` binds a copy only at a shape of
    ``DET_COPY_F32_SHAPES``; an overwrite and the 208- and 216-SM parts never bind a copy.  ``wgrad_accumulate_mode`` gives ``("fused", None)``
    for such a call only with ``reduce_name``.  (A CPU check.)"""
    c = HOST_PLAN_CONSTANTS
    arch, sms = DET_COPY_PART
    _fake_device(monkeypatch, arch, sms, checks=False)
    calls = [
        (_rule_sizes(rows, groups, skewed), n, k)
        for groups, rows, n, k, skewed in _det_copy_calls()
    ] + [
        (sizes, *base.BENCH_PROJ[proj])
        for _label, sizes in OWNER_ROWS
        for proj in base.BENCH_PROJ
    ]

    def prepare(sizes, n, k, out_dtype, *, indptr=False, part=DET_COPY_PART, **patch):
        g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
        num_groups = None
        if indptr:
            offs = torch.empty(len(sizes) + 1, dtype=torch.int32, device=offs.device)
            num_groups = len(sizes)
        with monkeypatch.context() as mp:
            _fake_device(mp, *part, checks=False)
            for key, value in patch.items():
                if key == "loadable":
                    mp.setattr(cb, "acc_library_loadable", value)
                elif key == "aligned":
                    mp.setattr(
                        cb, "_accumulate_aligned", lambda out, value=value: value
                    )
                else:
                    mp.setitem(c, key, value)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return _prepare_pair(g, x, offs, out, num_groups), int(g.shape[0])

    def route(launch):
        return launch.plan["accumulate"], launch.plan.get("accumulate_reason")

    def copy_unloadable(name, stage, arch):
        return not base._det_copy(stage)

    shape_keys = {shape[:7] for shape in DET_COPY_SHAPES}
    f32_shape_keys = {shape[:7] for shape in DET_COPY_F32_SHAPES}
    seen = set()
    for sizes, n, k in calls:
        for indptr in (False, True):
            (ovw, acc), rows = prepare(sizes, n, k, torch.bfloat16, indptr=indptr)
            what = (len(sizes), rows, n, k, indptr, ovw.stages, acc.stages)
            _assert_twin_launch(ovw, acc, arch, rows)
            form = ovw.stages[0].removesuffix("_gaddr")
            key = (arch, sms, len(sizes), rows, n, k, form)
            copied = form in DET_COPY_RULE_FORMS or key in shape_keys
            assert acc.stages[0].endswith(cb.DET_COPY_SUFFIX) == copied, what
            if not copied:
                continue
            seen.add((form, acc.plan["tail_splits"] > 1))
            lead = [cake_jit.is_lead_route(r) for r in acc.bound_routes]
            assert lead == [indptr] * len(acc.launches), (what, acc.bound_routes)
            for program in acc.bound_programs:
                assert ("twin_of" in PROGRAMS[program]) == indptr, (what, program)
            assert not ovw.stages[0].endswith(cb.DET_COPY_SUFFIX), what
            for patch in (
                {"loadable": copy_unloadable},
                {"det_copy_accumulate_rules": []},
            ):
                (_ovw, kept), _rows = prepare(
                    sizes, n, k, torch.bfloat16, indptr=indptr, **patch
                )
                if form == COMPOSED_RULE_STAGE:
                    assert route(kept) == ("composed", "rule"), (what, patch)
                    assert kept.stages == ovw.stages, (what, patch)
                else:
                    assert route(kept) == ("fused", None), (what, patch)
                    assert kept.stages[0].removesuffix("_gaddr") == form + ACC, (what, patch, kept.stages)
                    assert kept.plan["ordered_tail"], (what, patch)
            (_ovw, misaligned), _rows = prepare(
                sizes, n, k, torch.bfloat16, indptr=indptr, aligned=False
            )
            assert route(misaligned) == ("composed", "alignment"), what
            (f32_ovw, f32), _rows = prepare(sizes, n, k, torch.float32, indptr=indptr)
            f32_key = (arch, sms, len(sizes), rows, n, k, f32_ovw.stages[0].removesuffix("_gaddr"))
            f32_copied = f32_key in f32_shape_keys
            assert f32.stages[0].endswith(cb.DET_COPY_SUFFIX) == f32_copied, (
                what,
                f32.stages,
            )
            for other in ((arch, 208), (arch, 216)):
                (_ovw, plain), _rows = prepare(
                    sizes, n, k, torch.bfloat16, indptr=indptr, part=other
                )
                assert not plain.stages[0].endswith(cb.DET_COPY_SUFFIX), (what, other)
            name = acc.record_name
            tail = _tail_route(name, form, torch.bfloat16)
            call = {"output": "bfloat16", "sm_count": sms, "num_groups": len(sizes)}
            shape = {"total_rows": rows, "n": n, "k": k}
            with monkeypatch.context() as mp:
                _fake_device(mp, arch, sms, checks=False)
                mode = cb.wgrad_accumulate_mode
                assert mode(
                    name, form, 512, arch, reduce_name=tail, **call, **shape
                ) == (
                    "fused",
                    None,
                ), what
                assert mode(name, form, 512, arch, **call, **shape) == (
                    ("composed", "rule")
                    if form == COMPOSED_RULE_STAGE
                    else ("fused", None)
                ), what
                assert mode(
                    name, form, 512, arch, reduce_name=tail, aligned=False, **call
                ) == ("composed", "alignment"), what
    for form in DET_COPY_RULE_FORMS:
        assert any((form, split) in seen for split in (False, True)), (form, seen)
    assert {split for _form, split in seen} == {False, True}, seen


def test_det_copy_shapes_bind_their_copies(monkeypatch):
    """On the part of each shape of ``DET_COPY_OUTPUT_SHAPES``, the accumulate of the shape
    into an ``out`` of its dtype binds the copy its rule names with the deterministic
    package's two-launch plan of the call (``_assert_twin_launch``), for balanced and
    skewed rows, ``[E]`` end offsets (the routes' programs) and an ``m_indptr`` row table
    (their lead twins).  Where the copies cannot bind (libraries that cannot load, no
    ``det_copy_accumulate_rules`` rule) the call keeps the route it has without them
    (``_kept_route``: its fused one-launch build, or for a bf16 ``out`` on sm_103a the
    composed route of the first ``composed_accumulate_rules`` rule).  A misaligned ``out``
    composes (``"alignment"``; ``"tile_k"`` at a shape of ``DET_COPY_CLASS_SHAPES``, which
    keeps the 256-wide k tile there), but an fp32 one of ``cb.ACC_C4_ALIGN`` on sm_100a and
    sm_103a binds the unaligned-C build fused (``C4``), as every fp32 accumulate there; an
    ``out`` of the other dtype, an overwrite, another SM count and a shape one step off in
    groups, rows, N or K bind no copy (but on ``DET_COPY_PART`` a bf16 call whose stage
    is a form of ``DET_COPY_RULE_FORMS``, bound by the stage rule).  (A CPU check.)"""
    c = HOST_PLAN_CONSTANTS

    def prepare(sizes, n, k, out_dtype, part, *, indptr=False, **patch):
        g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
        num_groups = None
        if indptr:
            offs = torch.empty(len(sizes) + 1, dtype=torch.int32, device=offs.device)
            num_groups = len(sizes)
        with monkeypatch.context() as mp:
            _fake_device(mp, *part, checks=False)
            for key, value in patch.items():
                if key == "loadable":
                    mp.setattr(cb, "acc_library_loadable", value)
                elif key == "aligned":
                    mp.setattr(
                        cb, "_accumulate_aligned", lambda out, value=value: value
                    )
                elif key == "c4":
                    mp.setattr(cb, "_accumulate_c4", lambda out, value=value: value)
                else:
                    mp.setitem(c, key, value)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ovw, acc = _prepare_pair(g, x, offs, out, num_groups)
            rows = int(g.shape[0])
            if not patch:
                if ovw.plan["tile_k"] == acc.plan["tile_k"]:
                    _assert_twin_launch(ovw, acc, part[0], rows)
                else:
                    assert ovw.plan["tile_k"] == 256 and acc.plan["tile_k"] == 512
                    assert acc.plan["accumulate"] == "fused"
            return ovw, acc

    def route(launch):
        return launch.plan["accumulate"], launch.plan.get("accumulate_reason")

    def copied(launch):
        return bool(launch.stages) and launch.stages[0].endswith(cb.DET_COPY_SUFFIX)

    def copy_unloadable(name, stage, arch):
        return not base._det_copy(stage)

    shapes = [
        (dtype, *shape)
        for dtype, dtype_shapes in DET_COPY_OUTPUT_SHAPES.items()
        for shape in dtype_shapes
    ]
    for dtype, arch, sms, groups, rows, n, k, stage, queue in shapes:
        part = (arch, sms)
        copy = (cb.QUEUE_STAGE if queue else stage) + COPY
        other_dtype = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
        for skewed in (False, True):
            sizes = _rule_sizes(rows, groups, skewed)
            for indptr in (False, True):
                what = (dtype, arch, groups, rows, n, k, skewed, indptr)
                ovw, acc = prepare(sizes, n, k, dtype, part, indptr=indptr)
                assert acc.stages[0].replace("_gaddr", "") == copy and not copied(ovw), (what, acc.stages)
                lead = [cake_jit.is_lead_route(r) for r in acc.bound_routes]
                assert lead == [indptr] * len(acc.launches), (what, acc.bound_routes)
                kept = [
                    prepare(sizes, n, k, dtype, part, indptr=indptr, **patch)[1]
                    for patch in (
                        {"loadable": copy_unloadable},
                        {"det_copy_accumulate_rules": []},
                    )
                ]
                for other in kept:
                    assert not copied(other), (what, other.stages)
                    assert other.stages == kept[0].stages, (what, other.stages)
                    want = _kept_route(arch, sms, dtype)
                    assert route(other) == want, (what, other.plan)
                misaligned = prepare(
                    sizes, n, k, dtype, part, indptr=indptr, aligned=False
                )[1]
                if dtype == torch.float32 and arch in C4_ARCHS:
                    # The unaligned-C build takes this fp32 out fused; one that is not
                    # cb.ACC_C4_ALIGN either composes ("alignment", below).
                    assert route(misaligned) == ("fused", None), what
                    assert any(s.endswith(ACC + C4) for s in misaligned.stages), what
                    assert not copied(misaligned), (what, misaligned.stages)
                    misaligned = prepare(
                        sizes, n, k, dtype, part, indptr=indptr, aligned=False, c4=False
                    )[1]
                classed = (arch, sms, groups, rows, n, k, stage, queue) in (
                    DET_COPY_CLASS_SHAPES
                )
                want = ("composed", "tile_k" if classed else "alignment")
                assert route(misaligned) == want, what
                assert misaligned.plan["tile_k"] == (256 if classed else 512), what
                other_ovw, other = prepare(
                    sizes, n, k, other_dtype, part, indptr=indptr
                )
                # On ``DET_COPY_PART`` a bf16 call whose stage is a form of
                # ``DET_COPY_RULE_FORMS`` binds by the stage rule.
                by_stage = (
                    other_dtype == torch.bfloat16
                    and part == DET_COPY_PART
                    and other_ovw.stages[0].removesuffix("_gaddr") in DET_COPY_RULE_FORMS
                ) or (
                    other_dtype == torch.bfloat16
                    and bool(other.stages)
                    and cb._bf16_det_copy_rule(
                        other.stages[0].removesuffix(COPY),
                        "bfloat16",
                        part[0],
                        part[1],
                        len(sizes),
                        c,
                        total_rows=sum(sizes),
                    )
                    is not None
                    and other.plan["tile_k"] == 512
                )
                assert copied(other) == by_stage, (what, other.stages)
        sizes = _rule_sizes(rows, groups, False)
        for moved in (
            (sizes, n, k, (arch, sms + 4)),
            (sizes, n, k, (arch, sms - 4)),
            (_rule_sizes(rows, groups + 1, False), n, k, part),
            (_rule_sizes(rows, groups - 1, False), n, k, part),
            (_rule_sizes(rows + 32, groups, False), n, k, part),
            (_rule_sizes(rows - 32, groups, False), n, k, part),
            (sizes, n + 256, k, part),
            (sizes, max(n - 256, 512), k, part),  # N 256 steps up to 512
            (sizes, n, k + 512, part),
        ):
            moved_ovw, other = prepare(*moved[:3], dtype, moved[3])
            # On ``DET_COPY_PART`` a bf16 call whose stage is a form of
            # ``DET_COPY_RULE_FORMS`` binds by the stage rule.
            by_stage = (
                dtype == torch.bfloat16
                and moved[3] == DET_COPY_PART
                and moved_ovw.stages[0].removesuffix("_gaddr") in DET_COPY_RULE_FORMS
            ) or (
                dtype == torch.bfloat16
                and cb._bf16_det_copy_rule(
                    other.stages[0].removesuffix(COPY),
                    "bfloat16",
                    moved[3][0],
                    moved[3][1],
                    len(moved[0]),
                    c,
                    total_rows=sum(moved[0]),
                )
                is not None
                and other.plan["tile_k"] == 512
            )
            assert copied(other) == by_stage, (
                dtype,
                arch,
                groups,
                rows,
                n,
                k,
                moved[1:],
                other.stages,
            )


def test_overwrite_routes_never_bind_an_acc_stage():
    """With ``accumulate=False`` the stage rules never select an accumulate stage (on the
    public routes, where the host selects; a lead twin binds the stage selected there)."""
    c = HOST_PLAN_CONSTANTS
    for name, route in ROUTES.items():
        if route["op"] != "wgrad" or cake_jit.is_lead_route(name):
            continue
        tile_k = 512 if name.endswith("_k512") else 256
        for arch in route["arches"]:
            for k in (1024, 2048, 6144):
                for sum_m, groups in ((131072, 4), (131072, 32), (4096, 4)):
                    stage, _wave = cb.select_wgrad_stage(
                        name, k, tile_k, arch, c, sum_m=sum_m, num_groups=groups, n=4096
                    )
                    assert not stage.endswith(ACC), (name, arch, k, stage)


# The bounds of the 152-SM sm_103a ``queue_walk`` rules at their edges: (label, output, groups,
# sum_m, N, K, binds).  ``output``: ``"bf16"`` / ``"f32"`` an overwrite, ``"acc"`` the fused
# fp32 accumulate, ``"bf16a"`` the fused bf16 accumulate (the bf16 rules), ``"bf16c"`` /
# ``"f32c"`` a composed accumulate (the overwrite's programs).
# Each bound just inside and one step past it: rows by one, N by one 256-column block, K by one
# 512-wide k tile, groups by one; an open end well past the bound.  A step past one rule's
# bound binds where another rule names the call (labels ending in ``_other``), else the call
# keeps its stage.  K of at least ``wave_sync_min_k`` selects ``main_wave_halves``, a smaller K
# ``main_halves``; every call averages at least the ``k512_min_rows_per_group`` rows of the
# 512-wide k tile.
SM103_QUEUE_EDGES = (
    # main_wave_halves, bfloat16 and the fused accumulate: N <= 2048 and K > 4096, any rows.
    ("bf16_n2048_in", "bf16", 8, 655360, 2048, 4608, True),
    ("bf16_n2048_k_past", "bf16", 8, 655360, 2048, 4096, False),
    ("bf16_n2048_k_open", "bf16", 8, 655360, 2048, 8192, True),
    ("bf16_n2048_n_edge", "bf16", 8, 655360, 1792, 7168, True),
    ("bf16_n2048_n_past", "bf16", 8, 655360, 2304, 7168, False),
    ("bf16_n2048_e3", "bf16", 3, 655360, 2048, 7168, False),
    ("bf16_n2048_e4", "bf16", 4, 655360, 2048, 7168, True),
    ("bf16_n2048_e32", "bf16", 32, 655360, 2048, 7168, True),
    ("bf16_n2048_e33", "bf16", 33, 655360, 2048, 7168, False),
    ("bf16c_n2048_in", "bf16c", 8, 655360, 2048, 7168, True),
    ("acc_n2048_in", "acc", 8, 655360, 2048, 7168, True),
    ("acc_n2048_k_past", "acc", 8, 655360, 2048, 4096, False),
    ("f32_at_n2048_bounds", "f32", 8, 655360, 2048, 7168, False),
    # ... N > 2048 up to 196608 rows.
    ("bf16_n2304_in", "bf16", 8, 196608, 4096, 7168, True),
    ("bf16_n2304_rows_past", "bf16", 8, 196609, 4096, 7168, False),
    ("bf16_n2304_n_edge", "bf16", 8, 196608, 2304, 4096, True),
    ("bf16_n2304_n_past", "bf16", 8, 196608, 2048, 4096, False),
    ("bf16_n2304_n_open", "bf16", 8, 196608, 8192, 4096, True),
    ("bf16_n2304_k4096", "bf16", 8, 196608, 3840, 4096, True),
    ("bf16_n2304_e3", "bf16", 3, 98304, 4096, 7168, False),
    ("bf16_n2304_e4", "bf16", 4, 196608, 4096, 7168, True),
    ("bf16_n2304_e32", "bf16", 32, 196608, 4096, 7168, True),
    ("bf16_n2304_e33", "bf16", 33, 196608, 4096, 7168, False),
    ("bf16c_n2304_in", "bf16c", 8, 196608, 4096, 7168, True),
    ("acc_n2304_in", "acc", 16, 196608, 4096, 4096, True),
    ("acc_n2304_rows_past", "acc", 16, 196609, 4096, 4096, False),
    ("f32_at_n2304_bounds", "f32", 8, 196608, 4096, 4096, False),
    # ... at 32 groups, bfloat16 and the fused accumulate at N of 4096 and K of 4096 to 7168 up
    # to 327680 rows ...
    ("bf16_e32_n4096_in", "bf16", 32, 327680, 4096, 4096, True),
    ("bf16_e32_n4096_rows_past", "bf16", 32, 327681, 4096, 4096, False),
    ("bf16_e32_n4096_k_edge", "bf16", 32, 327680, 4096, 7168, True),
    ("bf16_e32_n4096_k_past", "bf16", 32, 327680, 4096, 7680, False),
    ("bf16_e32_n4096_n_above", "bf16", 32, 327680, 4352, 4096, False),
    ("bf16_e32_n4096_n_below", "bf16", 32, 327680, 3840, 4096, False),
    ("bf16_e32_n4096_e31", "bf16", 31, 327680, 4096, 4096, False),
    ("bf16_e32_n4096_e33", "bf16", 33, 327680, 4096, 4096, False),
    ("bf16c_e32_n4096_in", "bf16c", 32, 327680, 4096, 4096, True),
    ("acc_e32_n4096_in", "acc", 32, 327680, 4096, 6144, True),
    ("acc_e32_n4096_k_low", "acc", 32, 327680, 4096, 4096, True),
    ("acc_e32_n4096_k_edge", "acc", 32, 327680, 4096, 7168, True),
    ("acc_e32_n4096_k_past", "acc", 32, 327680, 4096, 7680, False),
    ("acc_e32_n4096_rows_past", "acc", 32, 327681, 4096, 7168, False),
    ("acc_e32_n4096_e31", "acc", 31, 327680, 4096, 6144, False),
    # ... and bfloat16 at N of 2048 and K of 4096 up to 327680 rows.
    ("bf16_e32_n2048_in", "bf16", 32, 327680, 2048, 4096, True),
    ("bf16_e32_n2048_rows_past", "bf16", 32, 327681, 2048, 4096, False),
    ("bf16_e32_n2048_k_past_other", "bf16", 32, 327680, 2048, 4608, True),
    ("bf16_e32_n2048_n_below", "bf16", 32, 327680, 1792, 4096, False),
    ("bf16_e32_n2048_e31", "bf16", 31, 327680, 2048, 4096, False),
    ("bf16_e32_n2048_e16", "bf16", 16, 327680, 2048, 4096, False),
    ("acc_e32_n2048", "acc", 32, 327680, 2048, 4096, False),
    # ... at 8 groups, the fused accumulate at N of 3072 to 4096 and K of 6144 to 7168 up to
    # 327680 rows ...
    ("acc_e8_n4096_in", "acc", 8, 327680, 4096, 7168, True),
    ("acc_e8_n4096_rows_past", "acc", 8, 327681, 4096, 7168, False),
    ("acc_e8_n4096_rows_mid", "acc", 8, 262144, 4096, 6144, True),
    ("acc_e8_n4096_n_low", "acc", 8, 327680, 3072, 6144, True),
    ("acc_e8_n4096_n_below", "acc", 8, 327680, 2816, 6144, False),
    ("acc_e8_n4096_n_above", "acc", 8, 327680, 4352, 7168, False),
    ("acc_e8_n4096_k_below", "acc", 8, 327680, 4096, 5632, False),
    ("acc_e8_n4096_k_above", "acc", 8, 327680, 4096, 7680, False),
    ("acc_e8_n4096_e7", "acc", 7, 327680, 4096, 7168, False),
    ("acc_e8_n4096_e9", "acc", 9, 327680, 4096, 7168, False),
    ("bf16_at_acc_e8_n4096", "bf16", 8, 327680, 4096, 7168, False),
    # ... and bfloat16 at N of 4096 and K of 5120 to 6144 up to 262144 rows.
    ("bf16_e8_n4096_in", "bf16", 8, 262144, 4096, 6144, True),
    ("bf16_e8_n4096_rows_past", "bf16", 8, 262145, 4096, 6144, False),
    ("bf16_e8_n4096_k_low", "bf16", 8, 262144, 4096, 5120, True),
    ("bf16_e8_n4096_k_below", "bf16", 8, 262144, 4096, 4608, False),
    ("bf16_e8_n4096_k_above", "bf16", 8, 262144, 4096, 6656, False),
    ("bf16_e8_n4096_n_below", "bf16", 8, 262144, 3840, 6144, False),
    ("bf16_e8_n4096_n_above", "bf16", 8, 262144, 4352, 6144, False),
    ("bf16_e8_n4096_e7", "bf16", 7, 262144, 4096, 6144, False),
    ("bf16_e8_n4096_e9", "bf16", 9, 262144, 4096, 6144, False),
    ("bf16c_e8_n4096_in", "bf16c", 8, 262144, 4096, 6144, True),
    ("acc_at_bf16_e8_n4096", "acc", 8, 262144, 4096, 5120, False),
    ("f32_at_bf16_e8_n4096", "f32", 8, 262144, 4096, 6144, False),
    # main_halves, the fused accumulate: 8 to 16 groups, except 8 groups at N of 4096 and K of
    # 1024.
    ("acc_halves_e8_n4096_k1024", "acc", 8, 131072, 4096, 1024, False),
    ("acc_halves_e9_n4096_k1024", "acc", 9, 131072, 4096, 1024, True),
    ("acc_halves_e16_n4096_k1024", "acc", 16, 131072, 4096, 1024, True),
    ("acc_halves_e17_n4096_k1024", "acc", 17, 131072, 4096, 1024, False),
    ("acc_halves_e8_k_below", "acc", 8, 131072, 4096, 512, True),
    ("acc_halves_e8_k_above", "acc", 8, 131072, 4096, 1536, True),
    ("acc_halves_e8_n_below", "acc", 8, 131072, 3840, 1024, True),
    ("acc_halves_e8_n_above", "acc", 8, 131072, 4352, 1024, True),
    ("acc_halves_e8", "acc", 8, 131072, 6144, 2048, True),
    ("acc_halves_e7", "acc", 7, 131072, 6144, 2048, False),
    # bfloat16 at that call: the main_halves bfloat16 rules below name it.
    ("bf16_halves", "bf16", 8, 131072, 6144, 2048, True),
    ("bf16_halves_e16", "bf16", 16, 262144, 6144, 2048, False),
    # main_halves, bfloat16 (the bound programs of a bfloat16 accumulate included):
    # exactly N of 6144 or 7168, K of 2048, 8 groups and 131072 rows.
    ("bf16_halves_e8_n7168_in", "bf16", 8, 131072, 7168, 2048, True),
    ("bf16_halves_e8_rows_below", "bf16", 8, 131071, 6144, 2048, False),
    ("bf16_halves_e8_rows_above", "bf16", 8, 131073, 7168, 2048, False),
    ("bf16_halves_e7", "bf16", 7, 131072, 6144, 2048, False),
    ("bf16_halves_e9", "bf16", 9, 131072, 7168, 2048, False),
    ("bf16_halves_e8_n_below", "bf16", 8, 131072, 5888, 2048, False),
    ("bf16_halves_e8_n_between", "bf16", 8, 131072, 6400, 2048, False),
    ("bf16_halves_e8_n_above", "bf16", 8, 131072, 7424, 2048, False),
    ("bf16c_halves_e8_n6144_in", "bf16c", 8, 131072, 6144, 2048, True),
    ("bf16c_halves_e8_n7168_in", "bf16c", 8, 131072, 7168, 2048, True),
    # The fused bf16 accumulate binds where the bf16 rules name the call.
    ("bf16a_n2048_in", "bf16a", 8, 655360, 2048, 4608, True),
    ("bf16a_n2048_k_past", "bf16a", 8, 655360, 2048, 4096, False),
    ("bf16a_n2304_in", "bf16a", 8, 196608, 4096, 7168, True),
    ("bf16a_n2304_rows_past", "bf16a", 8, 196609, 4096, 7168, False),
    ("bf16a_e32_n4096_in", "bf16a", 32, 327680, 4096, 4096, True),
    ("bf16a_e32_n4096_e33", "bf16a", 33, 327680, 4096, 4096, False),
    ("bf16a_at_acc_e8_n4096", "bf16a", 8, 327680, 4096, 7168, False),
    ("bf16a_halves", "bf16a", 8, 131072, 6144, 2048, True),
    ("bf16a_halves_e8_n7168_in", "bf16a", 8, 131072, 7168, 2048, True),
    ("bf16a_halves_e8_rows_above", "bf16a", 8, 131073, 6144, 2048, False),
    ("bf16a_halves_e16", "bf16a", 16, 262144, 6144, 2048, False),
    # main_wave_halves, float32: N of 2048 to 4096, K of 5632 to 7168, 65536 to 196608 rows and
    # at least 4096 rows per group.
    ("f32_mwh_in", "f32", 8, 196608, 4096, 7168, True),
    ("f32_mwh_rows_past", "f32", 8, 196609, 4096, 7168, False),
    ("f32_mwh_rows_low", "f32", 8, 65536, 4096, 7168, True),
    ("f32_mwh_rows_below", "f32", 8, 65535, 4096, 7168, False),
    ("f32_mwh_rpg_edge", "f32", 32, 131072, 4096, 7168, True),
    ("f32_mwh_rpg_past", "f32", 32, 131071, 4096, 7168, False),
    ("f32_mwh_n_low", "f32", 8, 196608, 2048, 5632, True),
    ("f32_mwh_n_below", "f32", 8, 196608, 1792, 5632, False),
    ("f32_mwh_n_above", "f32", 8, 196608, 4352, 5632, False),
    ("f32_mwh_k_below", "f32", 8, 196608, 4096, 5120, False),
    ("f32_mwh_k_above", "f32", 8, 196608, 4096, 7680, False),
    ("f32_mwh_e3", "f32", 3, 65536, 4096, 7168, False),
    ("f32_mwh_e4", "f32", 4, 65536, 4096, 7168, True),
    ("f32_mwh_e33", "f32", 33, 196608, 4096, 7168, False),
    ("f32c_mwh_in", "f32c", 8, 196608, 4096, 7168, True),
    # ... and exactly at N of 2048, K of 7168, 4 groups and 16384 rows.
    ("f32_mwh_e4_m16384_in", "f32", 4, 16384, 2048, 7168, True),
    ("f32_mwh_e4_m16384_rows_below", "f32", 4, 16383, 2048, 7168, False),
    ("f32_mwh_e4_m16384_rows_above", "f32", 4, 16385, 2048, 7168, False),
    ("f32_mwh_e4_m16384_n_below", "f32", 4, 16384, 1792, 7168, False),
    ("f32_mwh_e4_m16384_n_above", "f32", 4, 16384, 2304, 7168, False),
    ("f32_mwh_e4_m16384_k_below", "f32", 4, 16384, 2048, 6656, False),
    ("f32_mwh_e4_m16384_k_above", "f32", 4, 16384, 2048, 7680, False),
    ("f32_mwh_e3_m16384", "f32", 3, 16384, 2048, 7168, False),
    ("f32_mwh_e5_m16384", "f32", 5, 16384, 2048, 7168, False),
    ("f32c_mwh_e4_m16384_in", "f32c", 4, 16384, 2048, 7168, True),
    # main_halves, float32: 8 to 16 groups, N of 6144 to 7168, K of 2048 and 8192 to 40960 rows
    # per group.
    ("f32_mh_in", "f32", 8, 327680, 6144, 2048, True),
    ("f32_mh_rpg_past", "f32", 8, 327681, 6144, 2048, False),
    ("f32_mh_rpg_low", "f32", 8, 65536, 6144, 2048, True),
    ("f32_mh_rpg_below", "f32", 8, 65535, 6144, 2048, False),
    ("f32_mh_n_edge", "f32", 8, 65536, 7168, 2048, True),
    ("f32_mh_n_above", "f32", 8, 65536, 7424, 2048, False),
    ("f32_mh_n_below", "f32", 8, 65536, 5888, 2048, False),
    ("f32_mh_k_below", "f32", 8, 65536, 6144, 1536, False),
    ("f32_mh_k_above", "f32", 8, 65536, 6144, 2560, False),
    ("f32_mh_e7", "f32", 7, 114688, 6144, 2048, False),
    ("f32_mh_e16", "f32", 16, 262144, 6144, 2048, True),
    ("f32_mh_e17", "f32", 17, 278528, 6144, 2048, False),
    ("f32c_mh_in", "f32c", 8, 327680, 6144, 2048, True),
)


@pytest.mark.parametrize(
    "label,output,groups,sum_m,n,k,binds",
    SM103_QUEUE_EDGES,
    ids=[case[0] for case in SM103_QUEUE_EDGES],
)
def test_sm103a_queue_rules_bind_inside_their_bounds(
    label, output, groups, sum_m, n, k, binds, monkeypatch
):
    """With the shipped ``queue_walk`` rules on the 152-SM sm_103a part, a weight gradient
    just inside each bound of a rule binds the queue walk (``cb.QUEUE_STAGE``, with ``_acc``
    for a fused accumulate) in place of the stage it selects with no rule, and one step
    past the bound keeps that stage unless another rule names the call; the plan and every
    later stage are those of the call with no rule.  The same calls keep their stage on the
    160-SM sm_103a part, and a float32 output keeps it on the 148-SM sm_100a part.  The
    calls prepare with no ``composed_accumulate_rules`` and no
    ``det_copy_accumulate_rules`` rule, so a ``"bf16a"`` call is this package's fused
    bf16 accumulate on every part (those rules have their own tests,
    ``test_composed_accumulate_rules_bind_exactly_their_calls`` and
    ``test_det_copy_shapes_bind_their_copies``), and with no ``det_copy_overwrite_rules``
    rule, whose deterministic copies stand in for the queue walk of the calls they name
    (their own test, ``test_overwrite_copies_plan_the_deterministic_launches``).  (A CPU
    check.)"""
    c = HOST_PLAN_CONSTANTS
    accumulate = output in ("acc", "bf16a", "bf16c", "f32c")
    fused = output in ("acc", "bf16a")
    out_dtype = torch.bfloat16 if output.startswith("bf16") else torch.float32
    selected = "main_wave_halves" if k >= int(c["wave_sync_min_k"]) else "main_halves"
    size = sum_m // groups
    sizes = [size] * (groups - 1) + [sum_m - size * (groups - 1)]
    g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
    parts = [("sm_103a", 152), ("sm_103a", 160)]
    if output in ("f32", "f32c"):
        parts.append(("sm_100a", 148))
    for arch, sms in parts:
        with monkeypatch.context() as mp:
            _fake_device(
                mp, arch, sms, checks=False, loadable=output not in ("bf16c", "f32c")
            )
            mp.setitem(c, "composed_accumulate_rules", [])
            mp.setitem(c, "det_copy_overwrite_rules", [])
            mp.setitem(c, "det_copy_accumulate_rules", [])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with mp.context() as plain_scope:
                    plain_scope.setitem(c, "queue_walk", [])
                    plain = prepare_wgrad(g, x, offs, out=out, accumulate=accumulate)
                launch = prepare_wgrad(g, x, offs, out=out, accumulate=accumulate)
        what = (label, arch, sms, plain.stages, launch.stages)
        suffix = ACC if fused else ""
        assert plain.plan["accumulate"] == (
            "fused" if fused else "composed" if accumulate else "off"
        ), what
        assert plain.plan["tile_k"] == 512, what
        assert plain.stages[0] == selected + suffix, what
        assert launch.plan == plain.plan, what
        assert launch.stages[1:] == plain.stages[1:], what
        want = binds and (arch, sms) == ("sm_103a", 152)
        assert launch.stages[0] == (
            cb.QUEUE_STAGE + suffix if want else plain.stages[0]
        ), what


# The part the first shipped ``composed_accumulate_rules`` rule names (``cb.wgrad_composed_rule``,
# every stage) and the bf16 accumulates it was timed at there: (groups, rows, N, K, skewed rows).
COMPOSED_RULE_PART = ("sm_103a", 152)
COMPOSED_RULE_CALLS = (
    (32, 131072, 4096, 2048, False),
    (32, 655360, 4096, 4096, False),
    (16, 327680, 6144, 2048, True),
    (32, 655360, 3840, 7168, False),
    (32, 131072, 4096, 6144, False),
    (4, 112576, 6144, 2048, False),
)
# The part the second shipped rule names, the selected stage it names there, and the bf16
# accumulates it was timed at there: (groups, rows, N, K, skewed rows, whether the call
# selects that stage).  The call at N 6144, K 2048, E4 and 112576 rows selects
# main_halves_k256t and stays fused.
COMPOSED_RULE_STAGE_PART = ("sm_107a", 212)
COMPOSED_RULE_STAGE = "main_halves"
COMPOSED_RULE_STAGE_CALLS = (
    (32, 131072, 4096, 4096, False, True),
    (32, 131072, 4096, 6144, False, True),
    (4, 112576, 6144, 2048, False, False),
)
# The parts a ``COMPOSED_RULE_CALLS`` call is also prepared on, where it keeps its route.
COMPOSED_RULE_OTHER_PARTS = (
    ("sm_103a", 148),
    ("sm_103a", 160),
    ("sm_100a", 148),
    ("sm_100a", 152),
    ("sm_107a", 208),
    ("sm_107a", 216),
)


def _rule_sizes(rows, groups, skewed):
    """``groups`` sizes summing to ``rows``: group i of weight ``groups - i`` (32-row
    aligned, the remainder to the first group) when ``skewed``, else equal sizes with the
    remainder in the last group."""
    if not skewed:
        each = rows // groups
        return [each] * (groups - 1) + [rows - each * (groups - 1)]
    weights = range(groups, 0, -1)
    sizes = [rows * w // sum(weights) // 32 * 32 for w in weights]
    sizes[0] += rows - sum(sizes)
    return sizes


def test_composed_accumulate_rules_bind_exactly_their_calls(monkeypatch):
    """Each rule of ``composed_accumulate_rules`` names an architecture, its SM counts,
    outputs among ``"bfloat16"`` / ``"float32"`` and a group range (open above where its
    ``max`` is None), and only a stage of
    ``QUEUE_SELECTED_STAGES`` and bounds of ``QUEUE_RULE_BOUNDS`` besides.  The first shipped
    rule names the bf16 accumulate on the 152-SM sm_103a part at every stage: at each call
    of ``COMPOSED_RULE_CALLS`` (``[E]`` and ``m_indptr`` row tables) the bf16 accumulate
    preparation there composes (``"rule"``) with the overwrite's route, plan and stages
    (the overwrite's queue walk with its tile order included), where the same call with no
    rule is fused (one launch of the overwrite's stage with ``_acc``).  An fp32 ``out``
    there, and a bf16 ``out`` on another part (``COMPOSED_RULE_OTHER_PARTS``), prepares as
    with no rule.  ``wgrad_accumulate_mode`` gives ``"rule"`` only when the call's
    keywords are passed, and after ``"alignment"``; ``wgrad_composed_rule`` names the call
    at every selected stage and the queue stage alike.  The second names the bf16 accumulate
    on the 212-SM sm_107a part (``COMPOSED_RULE_STAGE_PART``) whose selected stage is
    ``COMPOSED_RULE_STAGE``: each call of ``COMPOSED_RULE_STAGE_CALLS`` and
    ``COMPOSED_RULE_CALLS`` that selects that stage there composes (``"rule"``) with the
    overwrite's route, plan and stages, and every other call there (another stage, or an
    fp32 ``out``) prepares as with no rule; ``wgrad_composed_rule`` names that stage only,
    at that SM count only.  The calls on both parts prepare with no
    ``det_copy_accumulate_rules`` rule: with the shipped ones the calls the second rule
    names, and the calls of the first at the shapes of ``DET_COPY_SHAPES``, bind the
    deterministic copies (``test_det_copies_bind_where_they_can``,
    ``test_det_copy_shapes_bind_their_copies``), and the rules name only a call whose
    copies cannot bind.  (A CPU check.)"""
    c = HOST_PLAN_CONSTANTS
    rules = c["composed_accumulate_rules"]
    assert rules, "no composed_accumulate_rules rule"
    for rule in rules:
        assert rule["arch"] in cake_jit.ARCHES, rule
        stage = rule.get("stage", cb.QUEUE_SELECTED_STAGES[0])
        assert stage in cb.QUEUE_SELECTED_STAGES, rule
        assert set(rule["outputs"]) <= {"bfloat16", "float32"}, rule
        low, high = rule["groups"]
        assert 1 <= low and (high is None or low <= high), rule
        assert rule["sm_counts"] and all(int(v) > 0 for v in rule["sm_counts"]), rule
        bounds = set(rule) - {"arch", "sm_counts", "stage", "outputs", "groups"}
        assert bounds <= set(cb.QUEUE_RULE_BOUNDS), rule

    def prepare(
        arch, sms, sizes, n, k, out_dtype, *, indptr=False, rules=None, copies=None
    ):
        g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
        num_groups = None
        if indptr:
            offs = torch.empty(len(sizes) + 1, dtype=torch.int32, device=offs.device)
            num_groups = len(sizes)
        with monkeypatch.context() as mp:
            _fake_device(mp, arch, sms, checks=False)
            if rules is not None:
                mp.setitem(c, "composed_accumulate_rules", rules)
            if copies is not None:
                mp.setitem(c, "det_copy_accumulate_rules", copies)
            return _prepare_pair(g, x, offs, out, num_groups)

    def route(launch):
        return launch.plan["accumulate"], launch.plan.get("accumulate_reason")

    arch, sms = COMPOSED_RULE_PART
    for groups, rows, n, k, skewed in COMPOSED_RULE_CALLS:
        sizes = _rule_sizes(rows, groups, skewed)
        for indptr in (False, True):
            what = (arch, sms, groups, rows, n, k, skewed, indptr)
            ovw, acc = prepare(
                arch, sms, sizes, n, k, torch.bfloat16, indptr=indptr, copies=[]
            )
            _ovw, fused = prepare(
                arch,
                sms,
                sizes,
                n,
                k,
                torch.bfloat16,
                indptr=indptr,
                rules=[],
                copies=[],
            )
            assert route(acc) == ("composed", "rule"), what
            assert route(fused) == ("fused", None), what
            assert acc.stages == ovw.stages, (what, acc.stages, ovw.stages)
            assert _plan_without(acc.plan, "accumulate", "accumulate_reason") == (
                _plan_without(ovw.plan, "accumulate")
            ), what
            assert acc.add_from is not None and fused.add_from is None, what
            assert fused.stages == (ovw.stages[0] + ACC,), (what, fused.stages)
        _ovw, acc = prepare(arch, sms, sizes, n, k, torch.float32)
        _ovw, plain = prepare(arch, sms, sizes, n, k, torch.float32, rules=[])
        assert route(acc) == route(plain) == ("fused", None), (groups, rows, "fp32")
        assert acc.stages == plain.stages, (groups, rows, "fp32")
        for other_arch, other_sms in COMPOSED_RULE_OTHER_PARTS:
            what = (other_arch, other_sms, groups, rows)
            _ovw, acc = prepare(other_arch, other_sms, sizes, n, k, torch.bfloat16)
            _ovw, plain = prepare(
                other_arch, other_sms, sizes, n, k, torch.bfloat16, rules=[]
            )
            assert route(acc) == route(plain), what
            assert route(acc)[1] != "rule", what
            assert acc.stages == plain.stages, what
    stage_arch, stage_sms = COMPOSED_RULE_STAGE_PART
    stage_calls = COMPOSED_RULE_STAGE_CALLS + tuple(
        (*call, None) for call in COMPOSED_RULE_CALLS
    )
    for groups, rows, n, k, skewed, selects in stage_calls:
        sizes = _rule_sizes(rows, groups, skewed)
        for indptr in (False, True):
            what = (stage_arch, stage_sms, groups, rows, n, k, skewed, indptr)
            ovw, acc = prepare(
                stage_arch,
                stage_sms,
                sizes,
                n,
                k,
                torch.bfloat16,
                indptr=indptr,
                copies=[],
            )
            _ovw, fused = prepare(
                stage_arch,
                stage_sms,
                sizes,
                n,
                k,
                torch.bfloat16,
                indptr=indptr,
                rules=[],
                copies=[],
            )
            named = ovw.stages[0].removesuffix("_gaddr") == COMPOSED_RULE_STAGE
            if selects is not None:
                assert named == selects, (what, ovw.stages)
                assert route(fused) == ("fused", None), what
                assert fused.stages[0].removesuffix("_gaddr") == ovw.stages[0].removesuffix("_gaddr") + ACC, (what, fused.stages)
            if named and route(fused) == ("fused", None):
                assert route(acc) == ("composed", "rule"), what
                assert acc.stages == ovw.stages, (what, acc.stages, ovw.stages)
                assert _plan_without(acc.plan, "accumulate", "accumulate_reason") == (
                    _plan_without(ovw.plan, "accumulate")
                ), what
                assert acc.add_from is not None, what
            else:
                assert route(acc) == route(fused), what
                assert route(acc)[1] != "rule", what
                assert acc.stages == fused.stages, what
        _ovw, acc = prepare(
            stage_arch, stage_sms, sizes, n, k, torch.float32, copies=[]
        )
        _ovw, plain = prepare(
            stage_arch, stage_sms, sizes, n, k, torch.float32, rules=[], copies=[]
        )
        assert route(acc) == route(plain), (groups, rows, "fp32", stage_arch)
        assert route(acc)[1] != "rule", (groups, rows, "fp32", stage_arch)
        assert acc.stages == plain.stages, (groups, rows, "fp32", stage_arch)
    groups, rows, n, k, _skewed = COMPOSED_RULE_CALLS[0]
    name = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=512)
    stage, _wave = cb.select_wgrad_stage(
        name, k, 512, arch, c, sum_m=rows, num_groups=groups, n=n
    )
    call = {
        "output": "bfloat16",
        "sm_count": sms,
        "num_groups": groups,
        "total_rows": rows,
        "n": n,
        "k": k,
    }
    shape = {key: call[key] for key in ("total_rows", "n", "k")}
    with monkeypatch.context() as mp:
        _fake_device(mp, arch, sms, checks=False)
        mode = cb.wgrad_accumulate_mode
        assert mode(name, stage, 512, arch) == ("fused", None)
        assert mode(name, stage, 512, arch, **call) == ("composed", "rule")
        assert mode(name, stage, 512, arch, aligned=False, **call) == (
            "composed",
            "alignment",
        )
        for key in ("output", "sm_count", "num_groups"):
            assert mode(name, stage, 512, arch, **{**call, key: None}) == (
                "fused",
                None,
            ), key
        none = {**c, "composed_accumulate_rules": []}
        assert mode(name, stage, 512, arch, constants=none, **call) == ("fused", None)
        for named in cb.QUEUE_SELECTED_STAGES + (cb.QUEUE_STAGE,):
            assert (
                cb.wgrad_composed_rule(named, "bfloat16", arch, sms, groups, c, **shape)
                is not None
            ), named
        for args in (
            ("float32", arch, sms),
            ("bfloat16", arch, 148),
            ("bfloat16", "sm_100a", sms),
            ("bfloat16", "sm_107a", sms),
        ):
            other = cb.wgrad_composed_rule(stage, *args, groups, c, **shape)
            assert other is None, args
        for named in cb.QUEUE_SELECTED_STAGES + (cb.QUEUE_STAGE, "main_halves_k256t"):
            got = cb.wgrad_composed_rule(
                named, "bfloat16", stage_arch, stage_sms, groups, c, **shape
            )
            assert (got is not None) == (named == COMPOSED_RULE_STAGE), named
        for args in (
            ("float32", stage_arch, stage_sms),
            ("bfloat16", stage_arch, 208),
            ("bfloat16", stage_arch, 216),
            ("bfloat16", "sm_100a", stage_sms),
        ):
            other = cb.wgrad_composed_rule(
                COMPOSED_RULE_STAGE, *args, groups, c, **shape
            )
            assert other is None, args


@pytest.mark.parametrize("sm_count", SWEEP_SM_COUNTS)
@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_accumulate_plans_equal_the_overwrite_plans(arch, sm_count, monkeypatch):
    """Over every owner row (gate/up and down, E in {1, 4, 8, 16, 32}) and both output
    dtypes, at every SM count: the accumulate preparation selects the overwrite's route,
    tile, stage and plan (every plan key but ``accumulate`` / ``accumulate_reason``
    equal) and binds ``<stage>_acc``: owner rows take a halves stage whose build the
    shipped set has for both dtypes, so every owner row is fused, fp32 and bf16, with no
    tail-reduce stage, except the bf16 rows on the part the first shipped
    ``composed_accumulate_rules`` rule names (``COMPOSED_RULE_PART``), which compose
    (``"rule"``) with the overwrite's stages, and the rows the shipped
    ``det_copy_accumulate_rules`` rules name (a bf16 row at a stage of
    ``DET_COPY_RULE_FORMS`` on ``DET_COPY_PART``, a shape of ``DET_COPY_OUTPUT_SHAPES``
    for its dtype on its part), which bind the deterministic copies with the two-launch
    plan of the call
    (``_assert_det_copy_launch``) and are not composed.  The overwrite plans of the two
    output dtypes are equal (prepared with no ``det_copy_overwrite_rules`` rule,
    ``_prepare_pair``)."""
    _fake_device(monkeypatch, arch, sm_count, checks=False)
    for label, sizes in OWNER_ROWS:
        for proj, (n, k) in base.BENCH_PROJ.items():
            plans = {}
            for out_dtype in (torch.bfloat16, torch.float32):
                g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
                ovw, acc = _prepare_pair(g, x, offs, out)
                _assert_twin_launch(ovw, acc, arch, g.shape[0])
                assert ovw.plan["tile_k"] == 512, (label, proj, ovw.plan)
                assert "halves" in ovw.stages[0], (label, proj, ovw.stages)
                assert _promised(arch, ovw.stages[0], out_dtype), (label, proj)
                bf16 = out_dtype == torch.bfloat16
                selected = _selected_stage(ovw, arch, g.shape[0])
                key = (arch, sm_count, len(sizes), int(g.shape[0]), n, k, selected)
                copied = (
                    bf16
                    and (arch, sm_count) == DET_COPY_PART
                    and selected in DET_COPY_RULE_FORMS
                ) or key in {shape[:7] for shape in DET_COPY_OUTPUT_SHAPES[out_dtype]}
                ruled = bf16 and (arch, sm_count) == COMPOSED_RULE_PART and not copied
                assert (acc.plan["accumulate"], acc.plan.get("accumulate_reason")) == (
                    ("composed", "rule") if ruled else ("fused", None)
                ), (label, proj, acc.plan)
                assert acc.stages[0].endswith(cb.DET_COPY_SUFFIX) == copied, (
                    label,
                    proj,
                    acc.stages,
                )
                plans[out_dtype] = ovw.plan
            assert plans[torch.bfloat16] == plans[torch.float32], (label, proj)


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_k256_tile_and_forced_forms_compose(arch, monkeypatch):
    """The 256-wide k tile composes (``"tile_k"``), and so do the 512-wide k tile's forms
    without an accumulate build (``main``, ``main_wave``) when the constants force them
    (``"stage"``); both keep the overwrite plan."""
    _fake_device(monkeypatch, arch, 148 if arch != "sm_107a" else 212, checks=False)
    for out_dtype in (torch.bfloat16, torch.float32):
        g, x, offs, out = _meta_operands(
            base.K256_WAVE_SIZES, base.K256_WAVE_SHAPE[0], 768, out_dtype
        )
        ovw, acc = _prepare_pair(g, x, offs, out)
        assert ovw.plan["tile_k"] == 256
        _assert_twin_launch(ovw, acc, arch, g.shape[0])
        assert (acc.plan["accumulate"], acc.plan["accumulate_reason"]) == (
            "composed",
            "tile_k",
        )
    for form in ("main", "main_wave"):
        with pytest.MonkeyPatch.context() as mp:
            if not base._force_form(mp, form, arch):
                continue
            for out_dtype in (torch.bfloat16, torch.float32):
                k = base._form_ks(form)[0]
                g, x, offs, out = _meta_operands(base.K512_E3, 512, k, out_dtype)
                ovw, acc = _prepare_pair(g, x, offs, out)
                assert ovw.stages == (form,), (form, ovw.stages)
                _assert_twin_launch(ovw, acc, arch, g.shape[0])
                assert (acc.plan["accumulate"], acc.plan["accumulate_reason"]) == (
                    "composed",
                    "stage",
                )


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_two_launch_tail_never_fuses(arch):
    """An architecture whose 512-wide k tile takes neither one-launch tail (dropped from
    both ``ordered_tail_archs`` and ``unordered_tail_archs``) would sum its split tail
    with a second, overwriting tail-reduce launch, so its accumulate call composes
    (``"tail"``) although the stage's accumulate build is served and loadable; with the
    ordered one-launch tail (the shipped constants) the same stage is fused, and so it is
    with the unordered one (the architecture listed in ``unordered_tail_archs`` only)."""
    assert arch in HOST_PLAN_CONSTANTS["ordered_tail_archs"]
    assert arch not in HOST_PLAN_CONSTANTS["unordered_tail_archs"]
    two_launch = dict(
        HOST_PLAN_CONSTANTS, **_tail_lists(arch, ordered=False, unordered=False)
    )
    unordered = dict(
        HOST_PLAN_CONSTANTS, **_tail_lists(arch, ordered=False, unordered=True)
    )
    for route, stage in [
        (route, stage)
        for route, arches in SHIPPED_ACC_STAGES.items()
        for stage in arches[arch]
    ]:
        twin = stage[: -len(ACC)]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cb, "acc_library_loadable", lambda *args: True)
            assert cb.wgrad_accumulate_mode(
                route, twin, 512, arch, constants=two_launch
            ) == ("composed", "tail")
            assert cb.wgrad_accumulate_mode(route, twin, 512, arch) == ("fused", None)
            assert cb.wgrad_accumulate_mode(
                route, twin, 512, arch, constants=unordered
            ) == ("fused", None)


def test_plan_wgrad_takes_one_tail_form():
    """``plan_wgrad`` refuses both one-launch tails at once (``ValueError``) and records
    the form it plans: the ordered and the unordered one-launch tail plan the same split
    (one launch, no reduce grid, ``tail_splits`` slots per tail tile) and differ only in
    their form keys; neither form plans the two-launch tail (no slots)."""
    sizes = base.K512_E3
    n, k = base.CHANGED_SHAPES[0]
    common = dict(
        sum_m=sum(sizes),
        num_groups=len(sizes),
        n=n,
        k=k,
        tile_k=512,
        sm_count=148,
        reduce_threads=256,
        k256_tail=False,
        constants=HOST_PLAN_CONSTANTS,
    )
    with pytest.raises(ValueError, match="not both"):
        cb.plan_wgrad(**common, unordered_tail=True, ordered_tail=True)
    ordered = cb.plan_wgrad(**common, ordered_tail=True)
    unordered = cb.plan_wgrad(**common, unordered_tail=True)
    two_launch = cb.plan_wgrad(**common)
    assert ordered["ordered_tail"] and not ordered["unordered_tail"], ordered
    assert unordered["unordered_tail"] and not unordered["ordered_tail"], unordered
    forms = ("ordered_tail", "unordered_tail")
    assert _plan_without(ordered, *forms) == _plan_without(unordered, *forms)
    splits = ordered["tail_splits"]
    assert splits > 1 and ordered["launches"] == 1, ordered
    assert ordered["tail_reduce_grid"] is None, ordered
    slot = int(HOST_PLAN_CONSTANTS["cluster_m"]) * ordered["tail_tile_k"]
    assert ordered["tail_sum_elems"] == ordered["num_tail"] * splits * slot, ordered
    assert not two_launch["ordered_tail"] and not two_launch["unordered_tail"]
    assert two_launch["tail_sum_elems"] == 0 and two_launch["tail_ticket_words"] == 0


def _prepare_calls(g, x, offs, out):
    """The weight-gradient preparations of one call, overwrite and accumulate, through
    ``_prepare_wgrad`` and the public preparation."""
    return [
        lambda: cb._prepare_wgrad(g, x, offs, out, None, None),
        lambda: cb._prepare_wgrad(g, x, offs, out, None, None, accumulate=True),
        lambda: prepare_wgrad(g, x, offs, out=out),
        lambda: prepare_wgrad(g, x, offs, out=out, accumulate=True),
    ]


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_preparation_refuses_an_architecture_in_both_tail_lists(arch, monkeypatch):
    """An architecture listed in both ``ordered_tail_archs`` and ``unordered_tail_archs``
    is refused by the weight-gradient preparation of a 512-wide k tile shape
    (``ValueError`` naming both lists, before anything is bound), overwrite and
    accumulate, into a bf16 and an fp32 ``out``."""
    _fake_device(monkeypatch, arch, 148 if arch != "sm_107a" else 212, checks=False)
    bound = []
    monkeypatch.setattr(cb, "_bind", lambda *args, **kwargs: bound.append(args))
    _set_tail_lists(monkeypatch, arch, ordered=True, unordered=True)
    sizes = base.K512_E3
    for n, k in base.CHANGED_SHAPES:
        tile_k = cb.select_wgrad_tile(
            k,
            arch,
            sum(sizes),
            len(sizes),
            HOST_PLAN_CONSTANTS,
            n=n,
            out_dtype="bfloat16",
        )
        assert tile_k == 512, (n, k, tile_k)
        for out_dtype in (torch.bfloat16, torch.float32):
            g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
            for call in _prepare_calls(g, x, offs, out):
                with pytest.raises(ValueError, match="listed in both"):
                    call()
    assert bound == []


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_preparation_refuses_a_two_launch_tail_without_a_tail_reduce_stage(
    arch, monkeypatch
):
    """An architecture listed in neither ``ordered_tail_archs`` nor
    ``unordered_tail_archs`` takes the two-launch tail on the 512-wide k tile, whose
    routes serve no ``tail_reduce`` stage: the preparation of a ``main_halves`` weight
    gradient refuses it (``ValueError`` naming the route, before anything is bound),
    overwrite and accumulate, into a bf16 and an fp32 ``out``.  No
    ``det_copy_accumulate_rules`` rule: a deterministic copy plans its own two-launch
    tail, whatever the tail lists (``test_det_copies_bind_where_they_can``)."""
    _fake_device(monkeypatch, arch, 148 if arch != "sm_107a" else 212, checks=False)
    _no_copies(monkeypatch)
    bound = []
    monkeypatch.setattr(cb, "_bind", lambda *args, **kwargs: bound.append(args))
    assert base._force_form(monkeypatch, "main_halves", arch)
    _set_tail_lists(monkeypatch, arch, ordered=False, unordered=False)
    sizes = base.K512_E3
    n, k = 512, base._form_ks("main_halves")[0]
    tile_k = cb.select_wgrad_tile(
        k, arch, sum(sizes), len(sizes), HOST_PLAN_CONSTANTS, n=n, out_dtype="bfloat16"
    )
    assert tile_k == 512, (k, tile_k)
    for out_dtype in (torch.bfloat16, torch.float32):
        route = cake_jit.record_name(
            "wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512
        )
        assert not cake_jit.stage_served(route, "tail_reduce", arch), route
        stage, _wave = cb.select_wgrad_stage(
            route,
            k,
            512,
            arch,
            HOST_PLAN_CONSTANTS,
            sum_m=sum(sizes),
            num_groups=len(sizes),
            n=n,
        )
        assert stage == "main_halves", stage
        g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
        for call in _prepare_calls(g, x, offs, out):
            with pytest.raises(ValueError, match="serves no tail_reduce stage"):
                call()
    assert bound == []


def test_preparation_refuses_a_one_launch_build_planned_as_two_launches(monkeypatch):
    """sm_107a's ``main_halves_k256t`` binds a one-launch split-tail build, while its
    two-launch tail would be summed by the 256-wide k tile's route, which does serve a
    ``tail_reduce`` stage: with sm_107a in neither tail list the preparation still
    refuses it (``ValueError`` naming the one-launch build, before anything is bound),
    overwrite and accumulate, into a bf16 and an fp32 ``out``.  No
    ``det_copy_accumulate_rules`` rule: a deterministic copy plans its own two-launch
    tail, whatever the tail lists (``test_det_copies_bind_where_they_can``)."""
    arch = "sm_107a"
    _fake_device(monkeypatch, arch, 212, checks=False)
    _no_copies(monkeypatch)
    bound = []
    monkeypatch.setattr(cb, "_bind", lambda *args, **kwargs: bound.append(args))
    assert base._force_form(monkeypatch, "main_halves_k256t", arch)
    _set_tail_lists(monkeypatch, arch, ordered=False, unordered=False)
    sizes = base.K512_E3
    n, k = 512, base._form_ks("main_halves_k256t")[0]
    for out_dtype in (torch.bfloat16, torch.float32):
        dtype = DTYPE_NAMES[out_dtype]
        route = cake_jit.record_name("wgrad", out_dtype=dtype, tile_k=512)
        reduce_route = cake_jit.record_name(
            "wgrad", out_dtype=dtype, tile_k=cb.K256_TAIL_TILE_K
        )
        assert cake_jit.stage_served(reduce_route, "tail_reduce", arch), reduce_route
        stage, _wave = cb.select_wgrad_stage(
            route,
            k,
            512,
            arch,
            HOST_PLAN_CONSTANTS,
            sum_m=sum(sizes),
            num_groups=len(sizes),
            n=n,
        )
        assert stage == "main_halves_k256t", stage
        g, x, offs, out = _meta_operands(sizes, n, k, out_dtype)
        for call in _prepare_calls(g, x, offs, out):
            with pytest.raises(ValueError, match="binds a one-launch split-tail build"):
                call()
    assert bound == []


def _alignment_cases(e, n, k, out_dtype):
    """``(what, out, fused)``: ``out`` of ``[E, N, K]`` off the 32-byte vectors at its base,
    its row pitch or its expert pitch, by one element and by 16 bytes, and whether the
    accumulate builds of ``out_dtype`` take it (``cb._accumulate_aligned``: base, row pitch
    and expert pitch ``ACC_ALIGN``-byte aligned, for both dtypes; so none of these)."""
    size = torch.empty((), dtype=out_dtype).element_size()
    base_align, pitch = cb.ACC_ALIGN, cb.ACC_ALIGN
    flat = torch.zeros(e * (n + 1) * (k + 64) + 64, dtype=out_dtype)
    cases = []
    for step in (1, 16 // size):
        cases += [
            (f"base +{step}", flat[step : step + e * n * k].view(e, n, k)),
            (
                f"row pitch K + {step}",
                flat.as_strided((e, n, k), (n * (k + step), k + step, 1)),
            ),
            (
                f"expert pitch NK + {step}",
                flat.as_strided((e, n, k), (n * k + step, k, 1)),
            ),
        ]
    out = []
    for what, t in cases:
        ok = t.data_ptr() % base_align == 0 and (
            t.stride(1) * size % pitch == 0 and t.stride(0) * size % pitch == 0
        )
        out.append((what, t, ok))
    return out


def _c4_case(out):
    """Whether ``out`` is an fp32 tensor the accumulate builds cannot take (not 32-byte
    aligned) but the unaligned-C builds can: its base 4-byte and its row and (more than one
    expert) expert pitch 16-byte aligned (``cb.ACC_C4_ALIGN``), restated here."""
    if out.dtype != torch.float32 or cb._accumulate_aligned(out):
        return False
    base_align, pitch = cb.ACC_C4_ALIGN
    if out.data_ptr() % base_align or out.stride(1) * 4 % pitch:
        return False
    return out.shape[0] <= 1 or out.stride(0) * 4 % pitch == 0


def test_misaligned_out_composes_with_one_warning(monkeypatch):
    """An fp32 or bf16 ``out`` whose base, row pitch or expert pitch is not
    ``ACC_ALIGN``-byte aligned (``cb._accumulate_aligned``) takes the composed route
    (``"alignment"``) with the overwrite plan, and the first such preparation in the process
    warns once (``UserWarning`` naming the caller); an aligned ``out`` of either dtype is
    fused.  An fp32 ``out`` of ``cb.ACC_C4_ALIGN`` (``_c4_case``) binds the unaligned-C
    build instead (``test_unaligned_f32_out_binds_the_c4_build``)."""
    arch = "sm_100a"
    _fake_device(monkeypatch, arch, 148)
    _force_k512(monkeypatch, arch)
    sizes, n, k = [64, 0, 64], 256, 512
    e = len(sizes)
    assert cb.ACC_ALIGN == 32
    composed_seen, fused_seen = set(), set()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for out_dtype in FUSED_DTYPES:
            g, x, offs, aligned = _cpu_operands(sizes, n, k, out_dtype)
            ovw, acc = _prepare_pair(g, x, offs, aligned)
            _assert_twin_launch(ovw, acc, arch, g.shape[0])
            assert _promised(arch, ovw.stages[0], out_dtype), ovw.stages
            assert acc.plan["accumulate"] == "fused"
            assert "accumulate_reason" not in acc.plan
            for what, out, ok in _alignment_cases(e, n, k, out_dtype):
                assert cb._accumulate_aligned(out) == ok, (out_dtype, what)
                if _c4_case(out):
                    continue
                ovw, acc = _prepare_pair(g, x, offs, out)
                _assert_twin_launch(ovw, acc, arch, g.shape[0])
                want = ("fused", None) if ok else ("composed", "alignment")
                got = (acc.plan["accumulate"], acc.plan.get("accumulate_reason"))
                assert got == want, (out_dtype, what)
                (fused_seen if ok else composed_seen).add((out_dtype, what.split()[0]))
    # Every case off the 32-byte vectors composes, for both dtypes, but an fp32 ``out`` of
    # ``cb.ACC_C4_ALIGN``: every fp32 base case (4 and 16 bytes off) is one.
    want = {
        (dt, w)
        for dt in FUSED_DTYPES
        for w in ("base", "row", "expert")
        if not (dt == torch.float32 and w == "base")
    }
    assert want <= composed_seen
    assert not fused_seen
    user = [w for w in rec if w.category is UserWarning]
    assert len(user) == 1, [str(w.message) for w in user]
    assert "aligned" in str(user[0].message) and "composed" in str(user[0].message)
    assert os.path.samefile(user[0].filename, __file__), user[0].filename


def test_unaligned_f32_out_binds_the_c4_build(monkeypatch):
    """An fp32 ``out`` off the 32-byte vectors of the accumulate builds whose base is
    4-byte and whose row and expert pitch are 16-byte aligned (``cb.ACC_C4_ALIGN``,
    ``_c4_case``: the base 4 and 16 bytes off, the row and the expert pitch 16 bytes off)
    binds the unaligned-C build of the stage (``stage + "_acc_c4"``) with the overwrite
    plan, on every architecture of ``C4_ARCHS``, and warns nothing; elsewhere it composes
    (``"alignment"``).  ``wgrad_accumulate_mode`` composes
    such an ``out`` (``"alignment"``) without ``c4`` and on the bf16 route (no such build),
    and an unaligned-C build that cannot load composes it (``"min_cuda"``)."""
    assert cb.ACC_C4_ALIGN == (4, 16) and C4 == "_c4"
    sizes, n, k = [64, 0, 64], 256, 512
    e = len(sizes)
    seen = set()
    for arch in cake_jit.ARCHES:
        if arch not in C4_ARCHS:
            # No unaligned-C build: an fp32 ``out`` of ``ACC_C4_ALIGN`` composes.
            for stage in K512_ACC_STAGES[arch]:
                main = stage.removesuffix(ACC)
                if main == stage or main.startswith("tail_reduce"):
                    continue
                assert not cb.stage_served(F32_K512, stage + C4, arch), (arch, stage)
                assert cb.wgrad_accumulate_mode(
                    F32_K512, main, 512, arch, aligned=False, c4=True
                ) == ("composed", "alignment"), (arch, stage)
            continue
        _fake_device(monkeypatch, arch, 148)
        _force_k512(monkeypatch, arch)
        g, x, offs, _aligned = _cpu_operands(sizes, n, k, torch.float32)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            for what, out, _ok in _alignment_cases(e, n, k, torch.float32):
                if not _c4_case(out):
                    continue
                assert cb._accumulate_c4(out), (arch, what)
                ovw, acc = _prepare_pair(g, x, offs, out)
                _assert_twin_launch(ovw, acc, arch, g.shape[0])
                assert acc.plan["accumulate"] == "fused", (arch, what, acc.plan)
                assert acc.stages[0] in K512_C4_STAGES[arch], (arch, what, acc.stages)
                seen.add(what.split()[0])
        assert not [w for w in rec if w.category is UserWarning], arch
        stage = ovw.stages[0].removesuffix("_gaddr")
        mode = cb.wgrad_accumulate_mode
        assert mode(F32_K512, stage, 512, arch, aligned=False) == (
            "composed",
            "alignment",
        )
        assert mode(F32_K512, stage, 512, arch, aligned=False, c4=True) == (
            "fused",
            None,
        )
        assert mode(BF16_K512, stage, 512, arch, aligned=False, c4=True) == (
            "composed",
            "alignment",
        )
        monkeypatch.setattr(
            cb, "acc_library_loadable", lambda name, build, a: not build.endswith(C4)
        )
        assert mode(F32_K512, stage, 512, arch, aligned=False, c4=True) == (
            "composed",
            "min_cuda",
        )
    assert seen == {"base", "row", "expert"}, seen


def test_c4_bindings_are_the_shipped_set():
    """The registry serves exactly the unaligned-C builds of ``SHIPPED_C4_STAGES``: the
    fp32 512-wide k tile route serves ``<stage>_acc_c4`` beside each accumulate build of
    ``K512_ACC_STAGES``, the bf16 route none.  Each is another build with its accumulate
    build's argument plan, launch shape, FFI entry and specializations; no new name
    contains ``det``."""
    found = []
    for name, route in ROUTES.items():
        if cake_jit.is_lead_route(name):
            continue
        for item in route["stages"]:
            if not item["name"].endswith(C4):
                continue
            for arch in route["arches"]:
                if arch in PROGRAMS[item["program"]]["arches"]:
                    found.append((name, item["name"], arch))
    want = [
        (name, stage, arch)
        for name, arches in SHIPPED_C4_STAGES.items()
        for arch, stages in arches.items()
        for stage in stages
    ]
    assert sorted(found) == sorted(want)
    for name, stage, arch in found:
        acc = cake_jit.stage_binding(name, stage[: -len(C4)], arch)
        c4 = cake_jit.stage_binding(name, stage, arch)
        assert c4["specializations"] == acc["specializations"], (name, stage, arch)
        assert c4["program"] != acc["program"], (name, stage)
        c4_program, acc_program = PROGRAMS[c4["program"]], PROGRAMS[acc["program"]]
        assert c4_program["library"] != acc_program["library"]
        for key in ("arg_plan", "launch", "ffi_entry"):
            assert c4_program[key] == acc_program[key], (name, stage, key)
        for label in (name, stage, c4["program"], c4_program["library"]):
            assert "det" not in label.lower(), label


def test_docs_list_the_shipped_c4_builds():
    """The README feature-matrix row ``wgrad accumulate, fused into an unaligned fp32 out``
    names, per architecture, the twin forms of ``K512_C4_STAGES``."""
    readme = os.path.join(os.path.dirname(os.path.abspath(cb.__file__)), "README.md")
    row = _doc_matrix_row(readme, "`wgrad` accumulate, fused into an unaligned fp32")
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    per_arch = cells[1:]
    assert len(per_arch) == len(cake_jit.ARCHES), row
    for arch, cell in zip(cake_jit.ARCHES, per_arch, strict=True):
        if arch not in K512_C4_STAGES:
            assert cell.startswith("none"), (arch, cell)
            continue
        forms = {
            name + ACC + C4
            for name in cell.replace("`", "").replace(" ", "").split(",")
        }
        assert forms == set(K512_C4_STAGES[arch]), (arch, cell)


def test_unloadable_acc_build_composes_with_one_warning(monkeypatch):
    """Where an accumulate build's library cannot load by the loader's static rule (no
    prebuilt library and a JIT toolkit below its ``min_cuda``), the call composes
    (``"min_cuda"``) with the overwrite plan and binds only the twin, whose program loads,
    while loading the accumulate build would raise the loader's ``min_cuda`` error; the
    first such preparation warns once.  ``generated_program_available(accumulate=True)``
    follows the same rule."""
    arch = "sm_103a"
    _fake_device(monkeypatch, arch, 152, loadable=False)
    _force_k512(monkeypatch, arch)
    route = F32_K512
    acc_programs = {
        cake_jit.stage_binding(route, stage, arch)["program"]
        for stage in SHIPPED_ACC_STAGES[route][arch]
    }
    loaded = []

    def load(program, arch, specializations=None):
        if program in acc_programs:
            raise RuntimeError(
                f"{program} needs CUDA 13.4 or newer; the local toolkit is 13.0"
            )
        loaded.append(program)
        return base._NoModule()

    monkeypatch.setattr(cb, "load_module", load)
    sizes, n, k = [64, 0, 64], 256, 512
    g, x, offs, out = _cpu_operands(sizes, n, k, torch.float32)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for _ in range(2):
            ovw, acc = _prepare_pair(g, x, offs, out)
            _assert_twin_launch(ovw, acc, arch, g.shape[0])
            assert _promised(arch, ovw.stages[0], torch.float32), ovw.stages
            assert (acc.plan["accumulate"], acc.plan["accumulate_reason"]) == (
                "composed",
                "min_cuda",
            )
    assert loaded and not set(loaded) & acc_programs
    user = [w for w in rec if w.category is UserWarning]
    assert len(user) == 1, [str(w.message) for w in user]
    assert "min_cuda" in str(user[0].message) and "composed" in str(user[0].message)
    assert os.path.samefile(user[0].filename, __file__), user[0].filename
    device = torch.device("cpu")
    assert not cb.generated_program_available(
        device, "wgrad", torch.float32, accumulate=True
    )
    monkeypatch.setattr(cb, "acc_library_loadable", lambda *args: True)
    assert cb.generated_program_available(
        device, "wgrad", torch.float32, accumulate=True
    )


def _never_loads(*args, **kwargs):
    raise AssertionError("acc_library_loadable must not build or load a library")


class _Path:
    def __init__(self, exists):
        self.exists = exists

    def is_file(self):
        return self.exists


@pytest.mark.parametrize("name,stage,arch", _shipped_bindings())
def test_acc_library_loadable_is_the_loader_rule(name, stage, arch, monkeypatch):
    """``acc_library_loadable`` is the loader's own rule, decided without building,
    loading or probing anything: a prebuilt library under ``aot/`` loads whatever the
    toolkit; otherwise the JIT toolkit must reach the ``build.json`` entry's ``min_cuda``
    (13.4 for the fp32 accumulate builds, or their twin's floor where that is higher:
    13.5 on sm_107a; the bf16 accumulate builds use no reduction and keep their twin's
    floor); without the JIT shim nothing builds."""
    libraries = cake_jit.cake_build.libraries_by_name()
    binding = cake_jit.stage_binding(name, stage, arch)
    library = cake_jit.library_name(
        binding["program"], arch, binding["specializations"]
    )
    twin = cake_jit.stage_binding(name, stage[: -len(ACC)], arch)
    twin_library = cake_jit.library_name(twin["program"], arch, twin["specializations"])
    floor = _cuda_version(libraries[library]["min_cuda"])
    twin_floor = _cuda_version(libraries[twin_library]["min_cuda"])
    want_floor = max((13, 4), twin_floor) if name == F32_K512 else twin_floor
    assert floor == want_floor, (library, floor)
    toolkit_of_process = cb._jit_cuda_version
    for loader in ("load_library", "jit_spec"):
        monkeypatch.setattr(cake_jit.cake_build, loader, _never_loads)
    for prebuilt, toolkit, want in (
        (True, None, True),
        (True, (12, 9), True),
        (False, None, False),
        (False, (12, 7), False),
        (False, (13, 3), floor <= (13, 3)),
        (False, (13, 4), floor <= (13, 4)),
        (False, (13, 5), True),
    ):
        monkeypatch.setattr(
            cb,
            "prebuilt_path",
            lambda lib, prebuilt=prebuilt: _Path(prebuilt and lib == library),
        )
        monkeypatch.setattr(cb, "_jit_cuda_version", lambda toolkit=toolkit: toolkit)
        assert cb.acc_library_loadable(name, stage, arch) is want, (prebuilt, toolkit)
    with pytest.MonkeyPatch.context() as mp:
        # The package's JIT shim is not importable (a prebuilt-only or vendored copy):
        # the real ``cake_build._jit_toolchain`` path, whose error names a manifest
        # library.
        mp.delenv("CAKE_PPLX_DISABLE_JIT", raising=False)
        mp.setitem(sys.modules, f"{cb.__package__}._cake_pplx_jit", None)
        assert toolkit_of_process.__wrapped__() is None


def test_jit_toolkit_needs_nvcc_and_the_jit_enabled(tmp_path, monkeypatch):
    """The JIT shim's toolkit counts only where it can build: with ``CAKE_PPLX_DISABLE_JIT``
    set, without ``bin/nvcc`` under the shim's CUDA path, or when that path cannot be
    resolved (an ``OSError``),
    ``_jit_cuda_version`` is None and an accumulate build that is not prebuilt cannot load
    (the call composes, ``"min_cuda"``)."""
    # the package's JIT shim (``_cake_pplx_jit``), which answers the toolchain queries
    cpp_ext = importlib.import_module(f"{cb.__package__}._cake_pplx_jit")
    toolkit = cb._jit_cuda_version.__wrapped__
    monkeypatch.setattr(
        cpp_ext, "get_cuda_version", lambda: types.SimpleNamespace(major=99, minor=0)
    )
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: str(tmp_path))
    monkeypatch.setattr(cb, "_jit_cuda_version", toolkit)
    monkeypatch.setattr(cb, "prebuilt_path", lambda lib: _Path(False))
    monkeypatch.delenv("CAKE_PPLX_DISABLE_JIT", raising=False)
    shipped = _shipped_bindings()
    assert toolkit() is None  # no bin/nvcc
    assert not any(cb.acc_library_loadable(*binding) for binding in shipped)
    nvcc = tmp_path / "bin" / "nvcc"
    nvcc.parent.mkdir()
    nvcc.write_text("")
    assert toolkit() == (99, 0)
    assert all(cb.acc_library_loadable(*binding) for binding in shipped)
    for variable in ("CAKE_PPLX_DISABLE_JIT",):
        monkeypatch.setenv(variable, "1")
        assert toolkit() is None
        assert not any(cb.acc_library_loadable(*binding) for binding in shipped)
        monkeypatch.delenv(variable)

    def no_which():
        raise FileNotFoundError("which")

    monkeypatch.setattr(cpp_ext, "get_cuda_path", no_which)
    assert toolkit() is None
    assert not any(cb.acc_library_loadable(*binding) for binding in shipped)


def _reject_cases(sizes, n, k):
    """``(label, out, out_dtype, operands override, error pattern)`` of the refused
    accumulate calls."""
    e, sum_m = len(sizes), sum(sizes)
    f32 = torch.float32
    cases = [
        ("out_none", None, None, {}, "pass the"),
        (
            "dtype_mismatch",
            torch.zeros(e, n, k, dtype=f32),
            torch.bfloat16,
            {},
            "out_dtype",
        ),
        (
            "fp16_out",
            torch.zeros(e, n, k, dtype=torch.float16),
            None,
            {},
            "bfloat16 or float32",
        ),
        (
            "row_overlap",
            torch.zeros(e * n * k, dtype=f32).as_strided((e, n, k), (n * k, k // 2, 1)),
            None,
            {},
            "row stride",
        ),
        (
            "expert_overlap",
            torch.zeros(e * n * k, dtype=f32).as_strided((e, n, k), (n * k // 2, k, 1)),
            None,
            {},
            "expert stride",
        ),
        (
            "expanded",
            torch.zeros(1, n, k, dtype=f32).expand(e, n, k),
            None,
            {},
            "expert stride",
        ),
    ]
    # out sharing memory with g, x or offs.
    shared = torch.zeros(max(sum_m * n, sum_m * k) + e * n * k, dtype=torch.bfloat16)
    g_view = shared[: sum_m * n].view(sum_m, n)
    cases.append(
        (
            "overlaps_g",
            shared[sum_m * n // 2 :][: e * n * k].view(e, n, k),
            None,
            {"g": g_view},
            "with g",
        )
    )
    x_view = shared[: sum_m * k].view(sum_m, k)
    cases.append(
        ("overlaps_x", shared[: e * n * k].view(e, n, k), None, {"x": x_view}, "with x")
    )
    raw = torch.zeros(e * n * k * 4, dtype=torch.uint8)
    offs_view = raw[: 4 * e].view(torch.int32)
    cases.append(
        (
            "overlaps_offs",
            raw.view(torch.float32).view(e, n, k),
            None,
            {"offs": offs_view},
            "with offs",
        )
    )
    return cases


@pytest.mark.parametrize("route", ["fused", "composed"])
def test_accumulate_refuses_unsafe_outputs_on_both_routes(route, monkeypatch):
    """``accumulate=True`` refuses (``ValueError``, before anything is bound) a missing
    ``out``, an ``out_dtype`` other than ``out``'s, an ``out`` of another dtype, rows or
    experts that overlap (an expanded ``out`` included) and an ``out`` that shares memory
    with ``g``, ``x`` or ``offs``, on the fused route's shape and on the composed route's
    alike; and a non-bool ``accumulate``."""
    arch = "sm_100a"
    _fake_device(monkeypatch, arch, 148)
    bound = []
    monkeypatch.setattr(
        cb, "_bind", lambda *args, **kwargs: bound.append(args) or base._NoModule()
    )
    sizes, n = [64, 0, 64], 256
    if route == "fused":
        _force_k512(monkeypatch, arch)
        k = 512
    else:
        k = 256  # the 256-wide k tile: composed
    g0, x0, offs0, _ = _cpu_operands(sizes, n, k, torch.float32)
    for _label, out, out_dtype, override, pattern in _reject_cases(sizes, n, k):
        g, x, offs = (
            override.get("g", g0),
            override.get("x", x0),
            override.get("offs", offs0),
        )
        for call in (
            lambda: cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
                g,
                x,
                offs,
                out=out,
                out_dtype=out_dtype,
                accumulate=True,
            ),
            lambda: pkg.cake_moe_grouped_gemm_nondet_train_wgrad(
                g,
                x,
                offs,
                out=out,
                out_dtype=out_dtype,
                accumulate=True,
            ),
        ):
            with pytest.raises(ValueError, match=pattern):
                call()
    assert bound == []
    _, _, _, out = _cpu_operands(sizes, n, k, torch.float32)
    for value in (1, 0, None, "True"):
        with pytest.raises(ValueError, match="accumulate must be a bool"):
            cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
                g0, x0, offs0, out=out, accumulate=value
            )


@pytest.mark.parametrize("accumulate", [False, True])
def test_out_span_is_bounded_by_32_bit_addressing(accumulate, monkeypatch):
    """The kernels address ``out`` with 32-bit element offsets over its whole span, so the
    preparation bounds ``1 + sum((size - 1) * stride)``, not ``E`` times the expert stride: a
    one-group ``out`` with an expert stride of 0 and a row pitch of ``2 K`` whose span passes
    the limit is refused (``ValueError``, before any program is bound), as the overwrite and
    as the fused accumulate; at the limit it is accepted, unless its expert stride (which the
    binding takes as a 32-bit value but adds nothing to a one-group span) passes the limit."""
    arch = "sm_100a"
    _fake_device(monkeypatch, arch, 148)
    _force_k512(monkeypatch, arch)
    bound = []
    real = cb._bind

    def record(*args, **kwargs):
        bound.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(cb, "_bind", record)
    n, k = 256, 512
    g, x, offs, _ = _cpu_operands([128], n, k, torch.float32)
    out = torch.zeros(n * 2 * k).as_strided((1, n, k), (0, 2 * k, 1))
    span = (n - 1) * 2 * k + k
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "int32_elems", span - 1)
    with pytest.raises(ValueError, match="exceeds the 32-bit element addressing"):
        cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
            g, x, offs, out=out, accumulate=accumulate
        )
    assert bound == []
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "int32_elems", span)
    wide = out.as_strided(out.shape, (span + 1, 2 * k, 1))
    with pytest.raises(ValueError, match="exceeds the 32-bit element addressing"):
        cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
            g, x, offs, out=wide, accumulate=accumulate
        )
    assert bound == []
    launch = cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
        g, x, offs, out=out, accumulate=accumulate
    )
    assert launch.out is out
    assert launch.plan["accumulate"] == ("fused" if accumulate else "off")


def test_sum_m_zero_accumulates_nothing(monkeypatch):
    """No row: the accumulate preparation binds nothing, keeps no scratch and does not
    zero ``out`` (the overwrite zero-fills)."""
    arch = "sm_103a"
    _fake_device(monkeypatch, arch, 160)
    g, x, offs, out = _cpu_operands([0, 0], 256, 512, torch.float32)
    ovw, acc = _prepare_pair(g, x, offs, out)
    assert ovw.zero_fill and ovw.launches == ()
    assert acc.launches == () and acc.stages == ()
    assert not acc.zero_fill and acc.add_from is None and not acc.bump_version


@pytest.mark.parametrize("arch,sm_count", base.ARCH_SM_COUNTS)
def test_order_varying_follows_the_plan(arch, sm_count, monkeypatch):
    """A prepared weight gradient is ``order_varying`` (it alerts under torch's
    deterministic mode) exactly when its plan adds an unordered split tail
    (``unordered_tail`` and ``tail_splits > 1``) and it has a program to launch, in
    overwrite and accumulate mode alike (fused or composed).  Under the shipped
    constants the ``CHANGED_SHAPES`` on ``K512_E3`` split their ordered one-launch tail
    at every SM count and none of them varies; with the architecture listed in
    ``unordered_tail_archs`` instead of ``ordered_tail_archs`` (an override: no such
    build ships) the same calls plan the same split, unordered, and every one varies.
    The bf16 accumulate on ``DET_COPY_PART`` whose selected stage the shipped rules name
    (``DET_COPY_RULE_FORMS``) binds the deterministic copies instead: their two-launch
    plan never varies, whatever the tail lists.  The 256-wide k tile
    (two-launch ordered tail reduce) and no rows never vary."""
    _fake_device(monkeypatch, arch, sm_count, checks=False)
    shipped = {}
    copies = {}
    rows = sum(base.K512_E3)
    for n, k in base.CHANGED_SHAPES:
        for out_dtype in (torch.bfloat16, torch.float32):
            g, x, offs, out = _meta_operands(base.K512_E3, n, k, out_dtype)
            ovw, acc = _prepare_pair(g, x, offs, out)
            for mode, launch in (("overwrite", ovw), ("accumulate", acc)):
                plan = launch.plan
                copied = (
                    mode == "accumulate"
                    and out_dtype == torch.bfloat16
                    and (arch, sm_count) == DET_COPY_PART
                    and _selected_stage(ovw, arch, rows) in DET_COPY_RULE_FORMS
                )
                if copied:
                    _assert_det_copy_launch(ovw, launch, arch, rows)
                    assert not launch.order_varying, (n, k, out_dtype, mode, plan)
                    copies[n, k] = plan
                    continue
                assert plan["ordered_tail"] and not plan["unordered_tail"], plan
                assert plan["tail_splits"] > 1, (n, k, out_dtype, mode, plan)
                assert not launch.order_varying, (n, k, out_dtype, mode, plan)
                shipped[n, k, out_dtype, mode] = plan
    with pytest.MonkeyPatch.context() as mp:
        _set_tail_lists(mp, arch, ordered=False, unordered=True)
        forms = ("ordered_tail", "unordered_tail")
        for (n, k, out_dtype, mode), want in shipped.items():
            g, x, offs, out = _meta_operands(base.K512_E3, n, k, out_dtype)
            launch = cb._prepare_wgrad(
                g, x, offs, out, None, None, accumulate=mode == "accumulate"
            )
            plan = launch.plan
            assert plan["unordered_tail"] and not plan["ordered_tail"], plan
            assert _plan_without(plan, *forms) == _plan_without(want, *forms), mode
            assert launch.order_varying, (n, k, out_dtype, mode, plan)
        for (n, k), want in copies.items():
            g, x, offs, out = _meta_operands(base.K512_E3, n, k, torch.bfloat16)
            ovw, acc = _prepare_pair(g, x, offs, out)
            _assert_det_copy_launch(ovw, acc, arch, rows)
            assert acc.plan == want and not acc.order_varying, (n, k, acc.plan)
    for sizes, (n, k) in (
        (base.K256_WAVE_SIZES, base.K256_WAVE_SHAPE),
        ([0, 0], base.CHANGED_SHAPES[0]),
    ):
        g, x, offs, out = _meta_operands(sizes, n, k, torch.float32)
        for launch in _prepare_pair(g, x, offs, out):
            assert not launch.order_varying, (sizes, launch.plan)


def _recorded_acc_launch(monkeypatch, plan):
    """A composed accumulate ``CakeMoEGroupedGemmNondetLaunch`` whose program is a recorder and whose
    scratch holds ones: each launch adds one into ``out``; returns ``(launch, log)``."""
    monkeypatch.setattr(
        cb, "tvm_ffi", types.SimpleNamespace(use_torch_stream=contextlib.nullcontext)
    )
    log = []
    launch = cb.CakeMoEGroupedGemmNondetLaunch(
        op="wgrad",
        record_name="cake_moe_grouped_gemm_wgrad_f32_k512",
        stages=("main_halves",),
        plan={"accumulate": "composed", **plan},
        out=torch.zeros(4),
        launches=(cb._Launch(entry=lambda *args: log.append("launch"), arguments=()),),
        add_from=torch.ones(4),
    )
    return launch, log


def test_accumulate_alerts_only_before_an_order_varying_launch(monkeypatch):
    """Under torch's deterministic mode the accumulate entry points check ``out`` first
    and never alert while preparing (CPU operands: the ``out`` and device checks); an
    accumulate launch with an unordered split tail (the dormant alert: only an
    architecture listed in ``unordered_tail_archs`` plans one) alerts at ``launch()``
    before it runs anything (strict: ``RuntimeError``, ``out`` untouched; ``warn_only``:
    a ``UserWarning``, then it adds); one with a fixed order (an unsplit tail, or a split
    tail the ordered one-launch tail finishes) adds without an alert."""
    g, x, offs, _ = _cpu_operands([2, 2], 256, 64, torch.float32)
    with base._torch_deterministic():
        with pytest.raises(ValueError, match="pass the"):
            cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
                g, x, offs, accumulate=True
            )
        with pytest.raises(ValueError, match="pass the"):
            pkg.cake_moe_grouped_gemm_nondet_train_wgrad(g, x, offs, accumulate=True)
    split, log = _recorded_acc_launch(
        monkeypatch, {"unordered_tail": True, "tail_splits": 2}
    )
    assert split.order_varying
    strict = pytest.raises(RuntimeError, match="CakeMoEGroupedGemmNondetLaunch.launch")
    with base._torch_deterministic(), strict:
        split.launch()
    assert log == [] and torch.equal(split.out, torch.zeros(4))
    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            split.launch()
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
    alerts = [w for w in rec if w.category is UserWarning]
    assert len(alerts) == 1 and "CakeMoEGroupedGemmNondetLaunch.launch" in str(
        alerts[0].message
    )
    assert log == ["launch"] and torch.equal(split.out, torch.ones(4))
    for plan in (
        {"unordered_tail": True, "tail_splits": 1},
        {"unordered_tail": False, "ordered_tail": True, "tail_splits": 2},
    ):
        fixed, log = _recorded_acc_launch(monkeypatch, plan)
        assert not fixed.order_varying, plan
        with base._torch_deterministic(), warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            fixed.launch()
        assert [w for w in rec if w.category is UserWarning] == [], plan
        assert log == ["launch"] and torch.equal(fixed.out, torch.ones(4)), plan


def test_accumulate_keywords_and_signatures():
    """The new switches are keyword-only and off by default, in the package and in the
    facade, whose signatures stay the package's."""
    for fn, keyword in (
        (cb.cake_moe_grouped_gemm_nondet_train_prepare_wgrad, "accumulate"),
        (pkg.cake_moe_grouped_gemm_nondet_train_wgrad, "accumulate"),
        (cb._prepare_wgrad, "accumulate"),
        (cb.generated_program_available, "accumulate"),
        (pkg.cake_moe_grouped_gemm_nondet, "fuse_wgrad_accumulation"),
    ):
        parameter = inspect.signature(fn).parameters[keyword]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, fn
        assert parameter.default is False, fn
    forward = inspect.signature(
        cake_autograd.CakeMoEGroupedGemmNondetFunction.forward
    ).parameters
    assert forward["fuse_wgrad_accumulation"].default is False
    assert (
        "deterministic"
        not in inspect.signature(pkg.cake_moe_grouped_gemm_nondet).parameters
    )
    facade = pytest.importorskip("cake_pplx.cake_moe_grouped_gemm_nondet_train")
    for name in (
        "cake_moe_grouped_gemm_nondet_train_wgrad",
        "cake_moe_grouped_gemm_nondet",
    ):
        impl = (
            pkg.cake_moe_grouped_gemm_nondet_train_wgrad
            if name == "cake_moe_grouped_gemm_nondet_train_wgrad"
            else pkg.cake_moe_grouped_gemm_nondet
        )
        assert inspect.signature(getattr(facade, name)) == inspect.signature(impl), name


def test_generated_program_available_with_accumulate(monkeypatch):
    """``generated_program_available(..., accumulate=True)`` is True exactly where the
    512-wide k tile route of the dtype serves an accumulate stage on the architecture
    whose library can load (either dtype when ``out_dtype`` is None); False for a dtype
    the weight gradient does not write, and for every dtype where no accumulate build can
    load; it refuses a non-bool switch and another operation."""
    device = torch.device("cpu")
    for loadable in (True, False):
        monkeypatch.setattr(cb, "acc_library_loadable", lambda *args, ok=loadable: ok)
        for arch in cake_jit.ARCHES:
            monkeypatch.setattr(cb, "arch_for", lambda d, arch=arch: arch)
            served = {}
            for out_dtype, name in DTYPE_NAMES.items():
                route = cake_jit.record_name("wgrad", out_dtype=name, tile_k=512)
                served[out_dtype] = bool(SHIPPED_ACC_STAGES.get(route, {}).get(arch))
                got = cb.generated_program_available(
                    device, "wgrad", out_dtype, accumulate=True
                )
                assert got == (loadable and served[out_dtype]), (arch, out_dtype)
            assert cb.generated_program_available(
                device, "wgrad", None, accumulate=True
            ) == (loadable and any(served.values()))
            for other in (torch.float16, torch.int32):
                assert not cb.generated_program_available(
                    device, "wgrad", other, accumulate=True
                ), (arch, other)
    with pytest.raises(ValueError, match="weight gradient"):
        cb.generated_program_available(device, "fwd", accumulate=True)
    with pytest.raises(ValueError, match="accumulate must be a bool"):
        cb.generated_program_available(device, "wgrad", accumulate=1)


def _load_vendored_build(tmp_path):
    """``cake_build`` of a copy of the package's loader and ``build.json`` under another name."""
    source = cake_jit.cake_build.__file__
    root = tmp_path / "vendored_acc_build"
    root.mkdir()
    shutil.copy(source, root / "cake_build.py")
    shutil.copy(cake_jit.cake_build._MANIFEST_PATH, root / "build.json")
    spec = importlib.util.spec_from_file_location(
        "vendored_acc_build_loader", root / "cake_build.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cuda_version(text):
    major, minor = text.split(".")[:2]
    return int(major), int(minor)


def test_build_manifest_lists_the_acc_libraries(tmp_path):
    """``build.json`` has an entry for every shipped accumulate build (program,
    architecture, specializations), whose ``min_cuda`` is at least its twin's; the fp32
    builds (``WGRAD_OUT`` 32: the PTX ISA 9.4 ``.noftz.f32`` reduction) need CUDA 13.4,
    or their twin's floor where that is higher (13.5 on sm_107a); the bf16 builds (no
    ``WGRAD_OUT``: one writer per element, no reduction) need their twin's.  A vendored
    copy of the loader and the manifest lists them too."""
    libraries = cake_jit.cake_build.libraries_by_name()
    vendored = _load_vendored_build(tmp_path).libraries_by_name()
    found = set()
    for name, stage, arch in _shipped_bindings():
        binding = cake_jit.stage_binding(name, stage, arch)
        twin = cake_jit.stage_binding(name, stage[: -len(ACC)], arch)
        library = cake_jit.library_name(
            binding["program"], arch, binding["specializations"]
        )
        twin_library = cake_jit.library_name(
            twin["program"], arch, twin["specializations"]
        )
        assert library in libraries and library in vendored, library
        entry = libraries[library]
        assert entry["arch"] == arch
        floor = _cuda_version(entry["min_cuda"])
        assert floor >= _cuda_version(libraries[twin_library]["min_cuda"]), library
        fp32 = name == F32_K512
        assert binding["specializations"].get("WGRAD_OUT") == (32 if fp32 else None)
        twin_floor = _cuda_version(libraries[twin_library]["min_cuda"])
        want = max((13, 4), twin_floor) if fp32 else twin_floor
        assert floor == want, (library, entry["min_cuda"])
        found.add(library)
    assert len(found) == len(_shipped_bindings()) == 16


def test_fuse_flag_refusals_on_the_host():
    """``fuse_wgrad_accumulation`` must be a bool; with it, a ``w`` that requires grad
    needs a ``main_grad`` tensor of its shape, fp32 or bf16, on its device, with unit
    stride along the last dimension (``ValueError`` at the forward call, before any
    launch); a ``w`` that does not require grad needs none, and neither does a call
    under ``torch.no_grad()`` or inference mode, which autograd does not record."""
    e, n, k = 2, 256, 64
    x = torch.zeros(4, k, dtype=torch.bfloat16)
    offs = torch.tensor([2, 4], dtype=torch.int32)

    def call(w, flag=True):
        return pkg.cake_moe_grouped_gemm_nondet(
            x, w, offs, fuse_wgrad_accumulation=flag
        )

    w = torch.zeros(e, n, k, dtype=torch.bfloat16, requires_grad=True)
    for value in (1, None, "True"):
        with pytest.raises(ValueError, match="fuse_wgrad_accumulation must be a bool"):
            call(w, value)
        with pytest.raises(ValueError, match="fuse_wgrad_accumulation must be a bool"):
            cake_autograd.CakeMoEGroupedGemmNondetFunction.apply(
                x, w, offs, None, value
            )
    with pytest.raises(ValueError, match="no main_grad"):
        call(w)
    for bad in (
        torch.zeros(e, n, k + 1),
        torch.zeros(e, n, k, dtype=torch.float16),
        torch.zeros(e, n, 2 * k)[:, :, ::2],
        torch.zeros(e, n, k, device="meta"),
    ):
        w.main_grad = bad
        with pytest.raises(ValueError, match="w.main_grad must be"):
            call(w)
    frozen = torch.zeros(e, n, k, dtype=torch.bfloat16)
    with pytest.raises(
        ValueError
    ) as info:  # CPU operands: the device check, not main_grad
        call(frozen)
    assert "main_grad" not in str(info.value)
    bare = torch.zeros(e, n, k, dtype=torch.bfloat16, requires_grad=True)
    for mode in (torch.no_grad, torch.inference_mode):
        with mode(), pytest.raises(ValueError) as info:  # the device check again
            call(bare)
        assert "main_grad" not in str(info.value), mode.__name__


@pytest.mark.parametrize("mode", ["trace", "compile"])
def test_fuse_flag_is_refused_under_trace_and_compile(mode, monkeypatch):
    """``fuse_wgrad_accumulation=True`` raises ``NotImplementedError`` before ``apply``
    under ``torch.jit.trace`` and ``torch.compile``."""
    if mode == "trace":
        monkeypatch.setattr(torch.jit, "is_tracing", lambda: True)
    else:
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    w = torch.zeros(2, 256, 64, dtype=torch.bfloat16, requires_grad=True)
    w.main_grad = torch.zeros(2, 256, 64)
    with pytest.raises(NotImplementedError, match="fuse_wgrad_accumulation"):
        pkg.cake_moe_grouped_gemm_nondet(
            torch.zeros(4, 64, dtype=torch.bfloat16),
            w,
            torch.tensor([2, 4], dtype=torch.int32),
            fuse_wgrad_accumulation=True,
        )


def _det_tripwires(monkeypatch):
    """Replace the deterministic package's weight gradient and autograd wrapper by
    functions that fail the test when called: nothing may route there."""
    import cake_pplx._backends.cake_moe_grouped_gemm_det_train as det_pkg
    from cake_pplx._backends.cake_moe_grouped_gemm_det_train import (
        cake_autograd as det_autograd,
    )

    def tripwire(*args, **kwargs):
        raise AssertionError("the facade routed to the deterministic package")

    monkeypatch.setattr(det_pkg, "cake_moe_grouped_gemm_det_train_wgrad", tripwire)
    monkeypatch.setattr(det_autograd, "cake_moe_grouped_gemm_det", tripwire)


def _facade_recorders(monkeypatch):
    """Replace the package functions the facade hands the weight gradient and the autograd
    wrapper to by recorders (and the deterministic ones by tripwires); return the log."""
    _det_tripwires(monkeypatch)
    log = []

    def new_wgrad(*args, **kwargs):
        log.append(("new_wgrad", kwargs))
        return "new"

    def new_mm(*args, **kwargs):
        log.append(("new_mm", kwargs))
        return "new"

    monkeypatch.setattr(pkg, "cake_moe_grouped_gemm_nondet_train_wgrad", new_wgrad)
    monkeypatch.setattr(cake_autograd, "cake_moe_grouped_gemm_nondet", new_mm)
    return log


def test_facade_accumulate_rows(monkeypatch):
    """The facade hands ``accumulate`` and ``fuse_wgrad_accumulation`` to the package,
    also under torch's deterministic mode: no reroute to the deterministic package, no
    warning, no ``NotImplementedError``."""
    facade = pytest.importorskip("cake_pplx.cake_moe_grouped_gemm_nondet_train")
    log = _facade_recorders(monkeypatch)
    sizes, n, k = [2, 2], 256, 64
    g, x, offs, out = _cpu_operands(sizes, n, k, torch.float32)
    weight = torch.zeros(2, n, k, dtype=torch.bfloat16)
    for mode in (contextlib.nullcontext(), base._torch_deterministic()):
        with mode, warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert (
                facade.cake_moe_grouped_gemm_nondet_train_wgrad(
                    g, x, offs, out=out, accumulate=True
                )
                == "new"
            )
            assert log.pop() == (
                "new_wgrad",
                dict(
                    out=out,
                    out_dtype=None,
                    num_groups=None,
                    accumulate=True,
                ),
            )
            assert (
                facade.cake_moe_grouped_gemm_nondet(
                    x, weight, offs, fuse_wgrad_accumulation=True
                )
                == "new"
            )
            assert log.pop() == (
                "new_mm",
                dict(fuse_wgrad_accumulation=True),
            )
            assert log == []
        assert [r for r in rec if r.category is UserWarning] == []


@pytest.mark.parametrize("value", [True, False])
def test_facade_accumulate_rows_take_no_mode_keyword(value, monkeypatch):
    """The facade's accumulate rows take no ``deterministic`` keyword: either value
    raises Python's ``TypeError`` before the checks of ``out`` and before anything
    runs, also under torch's deterministic mode; the deterministic package is never
    called and ``out`` is untouched."""
    facade = pytest.importorskip("cake_pplx.cake_moe_grouped_gemm_nondet_train")
    _det_tripwires(monkeypatch)
    g, x, offs, out = _cpu_operands([2, 2], 256, 64, torch.float32)
    weight = torch.zeros(2, 256, 64, dtype=torch.bfloat16)
    calls = (
        lambda: facade.cake_moe_grouped_gemm_nondet_train_wgrad(
            g, x, offs, out=out, accumulate=True, deterministic=value
        ),
        lambda: facade.cake_moe_grouped_gemm_nondet(
            x, weight, offs, deterministic=value, fuse_wgrad_accumulation=True
        ),
    )
    for mode in (contextlib.nullcontext(), base._torch_deterministic()):
        with mode:
            for call in calls:
                with pytest.raises(TypeError, match="deterministic"):
                    call()
    assert torch.equal(out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


def _bits(t):
    return t.view(INT_VIEW[t.dtype])


def _assert_bitwise(out, want, what=""):
    """``out`` and ``want`` have the same bits, NaNs aside (both NaN, any payload)."""
    nan = torch.isnan(out)
    assert torch.equal(nan, torch.isnan(want)), f"{what}: NaN positions differ"
    differ = (_bits(out) != _bits(want)) & ~nan
    count = int(differ.sum())
    assert count == 0, (
        f"{what}: {count} elements differ from the oracle, e.g. {differ.nonzero()[:4].tolist()}"
    )


@contextlib.contextmanager
def _deterministic_mode(warn_only):
    """``torch.use_deterministic_algorithms(True, warn_only=warn_only)`` inside the block,
    the previous setting restored after it."""
    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])


def _rms(t):
    return float(t.double().pow(2).mean().sqrt().clamp_min(1e-30))


def _acc_route(device, form, out_dtype, monkeypatch):
    """Force the 512-wide k tile's ``form`` on the device (skip where the architecture has
    no such form) and return ``(arch, route)``: ``"fused"`` where this release ships the
    form's accumulate build for ``out_dtype`` on the architecture, else ``"composed"``.  A
    shipped build whose library cannot load here (neither prebuilt nor a JIT toolkit at
    its ``min_cuda``) skips with "cannot load" in the reason: that call composes
    (``"min_cuda"``), which the CPU tests and the composed GPU cases cover.  The case runs
    with no ``composed_accumulate_rules`` and no ``det_copy_accumulate_rules`` rule, so a
    shipped build is launched as the fused route on every part (a rule's composed calls:
    ``test_composed_rule_is_the_overwrite_plus_add`` and the CPU test of the shipped rule;
    the deterministic copies: ``test_det_copies_accumulate``)."""
    arch = base._arch(device)
    _no_rules(monkeypatch)
    if not base._force_form(monkeypatch, form, arch):
        pytest.skip(f"no {form} build on {arch}")
    if not _promised(arch, form, out_dtype):
        return arch, "composed"
    name = cake_jit.record_name("wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512)
    if not cb.acc_library_loadable(name, form + ACC, arch):
        pytest.skip(
            f"the {form}{ACC} library cannot load here (not prebuilt, and the JIT shim "
            "cannot build it at its build.json min_cuda): the call composes"
        )
    return arch, "fused"


def _require_fused(device, form, out_dtype, monkeypatch):
    """``_acc_route`` for a case of the fused route: this release must ship the build."""
    arch, route = _acc_route(device, form, out_dtype, monkeypatch)
    assert route == "fused", (
        f"no {form}{ACC} build for {out_dtype} on {arch} is shipped"
    )
    return arch


def _shape_with_splits(device, sizes, ks, split):
    """``(N, K)`` over ``ks`` (N up to 64 column blocks) whose weight-gradient plan on
    ``device`` takes the 512-wide k tile with ``tail_splits > 1`` (``split``) or 1, within
    the 32-bit element addressing; None when no candidate does."""
    if split:
        return base._split_tail_shape(device, sizes, ks)
    arch, sms = base._arch(device), cb.sm_count(device)
    span = int(HOST_PLAN_CONSTANTS["int32_elems"])
    for k in ks:
        for blocks in range(1, 65):
            n = 256 * blocks
            if len(sizes) * (n + 2) * (k + 32) > span:
                break
            _stage, plan = base._wgrad_plan(sizes, n, k, arch, sms)
            if plan["tile_k"] == 512 and plan["tail_splits"] == 1:
                return n, k
    return None


# The group sizes a split-tail case tries, in order: which sizes split a tail depends on
# the form and the SM count (``ACC_SIZES`` splits no k256t tail at 160 or 208 SMs).
SPLIT_SIZES = (ACC_SIZES,) + tuple([300 * m, 0, 1, 700 * m] for m in (4, 8, 16))


def _split_case(device, form):
    """``(sizes, n, k)``: the first group sizes of ``SPLIT_SIZES`` with a shape whose
    weight-gradient plan on ``device`` splits the ``form`` tail; None when none does."""
    for sizes in SPLIT_SIZES:
        shape = _shape_with_splits(device, sizes, base._form_ks(form), split=True)
        if shape is not None:
            return (list(sizes), *shape)
    return None


def _padded_out(e, n, k, dtype, device, fill_bits):
    """An ``[e, n, k]`` view of a row- and expert-padded buffer whose every element (the
    padding included) holds the bit pattern ``fill_bits``; returns ``(out, buffer)``."""
    buffer = torch.empty(e, n + 2, k + 32, dtype=dtype, device=device)
    _bits(buffer).fill_(fill_bits)
    return buffer[:, :n, :k], buffer


def _out0(kind, dw, sizes, dtype, gen):
    """The starting ``out`` of a case: ``"zeros"``, ``"randn"`` (randn x rms(dW)),
    ``"absorb"`` (randn x 2^12 x rms(dW)) or ``"specials"`` (randn x rms(dW) with -0.0
    and NaN at tile and group boundaries); empty groups hold random BF16 words (an fp32
    ``out``: in the high half, the low half zero) with -0.0 and a NaN payload in every
    case.  No subnormal or extreme value is planted (the owner's rule: no subnormal /
    extreme-value tests)."""
    e, n, k = dw.shape
    scale = _rms(dw)
    if kind == "zeros":
        out0 = torch.zeros(e, n, k, device=dw.device)
    else:
        out0 = torch.randn(e, n, k, generator=gen, device=dw.device) * scale
        if kind == "absorb":
            out0 *= 2.0**12
    out0 = out0.to(dtype)
    if kind == "specials":
        for group, rows in enumerate(sizes):
            if not rows:
                continue
            for (r, c), value in (
                ((0, 0), -0.0),
                ((0, 2), float("nan")),
                ((255, 256), float("nan")),
                ((n - 1, k - 1), -0.0),
            ):
                out0[group, r, c] = value
    nan_bits = 0x7FC01234 if dtype == torch.float32 else 0x7FC1
    for group, rows in enumerate(sizes):
        if rows:
            continue
        noise = torch.randint(
            -(1 << 15), 1 << 15, (n, k), generator=gen, device=dw.device
        )
        if dtype == torch.float32:
            noise = noise << 16
        _bits(out0[group]).copy_(noise.to(INT_VIEW[dtype]))
        out0[group, 0, 0] = -0.0
        _bits(out0[group])[0, 1] = nan_bits - (1 << 32 if nan_bits >= 1 << 31 else 0)
    return out0


def _overwrites(g, x, offs, out_dtype):
    """The overwrite weight gradients of the call in fp32 and in ``out_dtype`` (same plan)."""
    dw32 = prepare_wgrad(g, x, offs, out_dtype=torch.float32).launch().clone()
    dw = (
        dw32
        if out_dtype == torch.float32
        else prepare_wgrad(g, x, offs, out_dtype=out_dtype).launch().clone()
    )
    return dw32, dw


def _fused_oracle(out0, dw):
    """The bits of the fused accumulate on the groups with rows, every tile (whole, or
    split and finished by the ordered one-launch tail): ``out0.add_(dw)`` with ``dw`` the
    overwrite of the same plan in ``out0``'s dtype (README numerical contract: one fp32
    add of the fp32 ``dW``; for bf16 the bf16 ``dW`` added in fp32 and rounded once).
    Compare it on the groups with rows only: on an empty group ``add_`` turns a -0.0 of
    ``out0`` into +0.0, while the fused build leaves ``out[e]`` untouched."""
    assert dw.dtype == out0.dtype, (dw.dtype, out0.dtype)
    return out0.clone().add_(dw)


def _empty_group_add(out0):
    """The bits the deterministic package's accumulate leaves in an empty group (its
    README): ``out0.add_`` of the group's exact zeros, so a -0.0 becomes +0.0 and a NaN
    the canonical NaN.  The deterministic copies are its builds and leave the same bits;
    this package's own fused builds leave ``out[e]`` untouched."""
    return out0.clone().add_(torch.zeros_like(out0))


def _judge_accumulate(
    record_property,
    launch,
    out,
    x,
    g,
    offs,
    sizes,
    *,
    seed,
    gen_seed,
    kind="randn",
    adds=(1,),
    make_out0=None,
    before=None,
    name="out",
    misses=None,
):
    """Judge the accumulate ``launch`` (prepared on ``g``, ``x``, ``offs`` and ``out``)
    against the naive BF16 tier of ``out0 + count x dW`` over ``cake_naive.DRAWS`` inputs
    (``tests/cake/test_helpers/cake_moe_judge.py``).  Draw ``j`` writes the inputs of
    ``draw_seed(seed, j)`` (``base._inputs``) into ``x`` and ``g`` (a prepared launch
    stays valid when its operands are rewritten in place) and makes its ``out0`` with
    ``make_out0(gen, g, x)``, ``gen`` seeded ``draw_seed(gen_seed, j)`` (default: the
    ``_out0`` of ``kind`` scaled by the fp32 overwrite of the same plan).  For each
    ``count`` of ``adds`` it copies ``out0`` into ``out``, calls ``before()`` (if given),
    launches ``count`` times and reports ``out`` (as ``name``, or ``<name>_x<count>``).
    Draw 0, the last, is the case's own inputs and ``out0``.  ``misses``: collect the
    naive-tier misses (``judge_draws``)."""
    n, k = out.shape[1:]
    if make_out0 is None:
        overwrite = prepare_wgrad(g, x, offs, out_dtype=torch.float32)

        def make_out0(gen, g, x):
            return _out0(kind, overwrite.launch().float(), sizes, out.dtype, gen)

    def draw(d):
        nx, _nw, ng, _ = base._inputs(
            sizes, n, k, x.device, seed=draw_seed(seed, d.index)
        )
        x.copy_(nx)
        g.copy_(ng)
        gen = torch.Generator(device=x.device).manual_seed(draw_seed(gen_seed, d.index))
        out0 = make_out0(gen, g, x)
        for count in adds:
            out.copy_(out0)
            if before is not None:
                before()
            for _ in range(count):
                launch.launch()
            torch.cuda.synchronize()
            label = name if count == 1 else f"{name}_x{count}"
            d.op(label, out, "wgrad", g, x, sizes, start=out0, adds=count)

    judge_draws(record_property, draw, seed=seed, misses=misses)


# ---------------------------------------------------------------------------
# C. Precision (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["zeros", "randn", "absorb", "specials"])
@pytest.mark.parametrize("out_dtype", FUSED_DTYPES)
@pytest.mark.parametrize("form", TWIN_FORMS)
def test_fused_accumulate_matches_its_oracles(
    form, out_dtype, kind, monkeypatch, record_property
):
    """The fused route of every accumulate build the device's architecture ships, on an
    unsplit tail into a row- and expert-padded ``out``: bitwise ``out0.add_(dW32)`` with
    the overwrite of the same plan in ``out``'s dtype (README numerical contract; NaN
    payloads aside), empty
    groups and the padding bitwise untouched, the same bits on a second run; judged
    against the naive BF16 tier of ``out0 + dW`` over the draws (each draw its own inputs
    and ``out0``), and for ``"randn"`` four accumulates against the tier of
    ``out0 + 4 dW``."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    _require_fused(device, form, out_dtype, monkeypatch)
    shape = _shape_with_splits(device, ACC_SIZES, base._form_ks(form), split=False)
    assert shape is not None, f"no candidate shape leaves the {form} tail unsplit"
    n, k = shape
    x, _w, g, offs = base._inputs(ACC_SIZES, n, k, device, seed=31)
    dw32, dw = _overwrites(g, x, offs, out_dtype)
    gen = torch.Generator(device=device).manual_seed(32)
    out0 = _out0(kind, dw32, ACC_SIZES, out_dtype, gen)
    fill = 0x7FA5A5A5 if out_dtype == torch.float32 else 0x7FA5  # a NaN with a payload
    out, buffer = _padded_out(len(ACC_SIZES), n, k, out_dtype, device, fill)
    out.copy_(out0)
    padding = _bits(buffer).clone()
    padding[:, :n, :k] = 0
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert launch.plan["accumulate"] == "fused" and launch.stages[0].replace("_gaddr", "") == form + ACC
    assert launch.plan["tail_splits"] == 1
    launch.launch()
    torch.cuda.synchronize()
    oracle = _fused_oracle(out0, dw)
    rows = torch.tensor([r > 0 for r in ACC_SIZES], device=device)
    _assert_bitwise(out[rows], oracle[rows], f"{form} {out_dtype} {kind}")
    for group, count in enumerate(ACC_SIZES):
        if not count:
            assert torch.equal(_bits(out[group]), _bits(out0[group])), group
    rest = _bits(buffer).clone()
    rest[:, :n, :k] = 0
    assert torch.equal(rest, padding), "the padding was written"
    first = out.clone()
    out.copy_(out0)
    launch.launch()
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(first)), (
        "an unsplit fused accumulate changed run to run"
    )
    _judge_accumulate(
        record_property,
        launch,
        out,
        x,
        g,
        offs,
        ACC_SIZES,
        seed=31,
        gen_seed=32,
        kind=kind,
        adds=(1, 4) if kind == "randn" else (1,),
    )
    print(f"FUSED form={form} dtype={out_dtype} kind={kind} n={n} k={k}")


@pytest.mark.parametrize("out_dtype", FUSED_DTYPES)
@pytest.mark.parametrize("form", TWIN_FORMS)
def test_fused_split_tail_matches_its_oracles(
    form, out_dtype, monkeypatch, record_property
):
    """The fused route with a split tail (the ordered one-launch tail: not
    ``order_varying``): every repeat (reset by ``copy_``, the stream's tail slots
    garbage-filled first) is bitwise ``out0.add_(dW)`` with the overwrite of the same
    plan in ``out``'s dtype on the groups with rows, split tail tiles included, and
    leaves the empty groups bitwise untouched, so every repeat has the same bits; the
    stream's tail tickets rest at zero; judged against the naive BF16 tier of
    ``out0 + dW`` over the draws."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    _require_fused(device, form, out_dtype, monkeypatch)
    case = _split_case(device, form)
    assert case is not None, f"no candidate shape splits the {form} tail"
    sizes, n, k = case
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=33)
    dw32, dw = _overwrites(g, x, offs, out_dtype)
    gen = torch.Generator(device=device).manual_seed(34)
    out0 = _out0("randn", dw32, sizes, out_dtype, gen)
    out = out0.clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    assert plan["accumulate"] == "fused" and launch.stages[0].replace("_gaddr", "") == form + ACC, plan
    assert plan["ordered_tail"] and plan["tail_splits"] > 1, plan
    assert not launch.order_varying, plan
    oracle = _fused_oracle(out0, dw)
    rows = torch.tensor([r > 0 for r in sizes], device=device)
    for repeat in range(base.REPEATS):
        out.copy_(out0)
        assert base._poison_tail_sums(device), "no kept tail slots on this stream"
        launch.launch()
        torch.cuda.synchronize()
        base._assert_same_bits(out[rows], oracle[rows], f"{form} repeat {repeat}")
        for group, count in enumerate(sizes):
            if not count:
                assert torch.equal(_bits(out[group]), _bits(out0[group])), group
        base._assert_tail_at_rest(device)
    _judge_accumulate(
        record_property, launch, out, x, g, offs, sizes, seed=33, gen_seed=34
    )


# (case, out dtype) of the composed route: the 256-wide k tile, the forced ``main`` /
# ``main_wave`` forms and a misaligned ``out`` (a row pitch of K + 1) for both dtypes; a
# half-release form for a dtype without accumulate builds (none: both dtypes have them); a
# shipped build whose library cannot load.
COMPOSED_CASES = (
    [
        (case, dtype)
        for case in ("k256", "main", "main_wave", "misaligned")
        for dtype in (torch.float32, torch.bfloat16)
    ]
    + [("halves", dtype) for dtype in DTYPE_NAMES if dtype not in FUSED_DTYPES]
    + [("unloadable", dtype) for dtype in FUSED_DTYPES]
)


@pytest.mark.parametrize(
    "case,out_dtype",
    COMPOSED_CASES,
    ids=[f"{c}-{DTYPE_NAMES[d]}" for c, d in COMPOSED_CASES],
)
def test_composed_accumulate_is_the_overwrite_plus_add(
    case, out_dtype, monkeypatch, record_property
):
    """The composed route: the overwrite of the same plan into the launch's scratch, then
    ``out.add_``: bitwise ``out0.add_(dW)`` with the overwrite in ``out``'s dtype on an
    unsplit plan (for a bf16 ``out``, AccumulateGrad's bits), judged against the naive
    BF16 tier of ``out0 + dW`` over the draws; empty groups keep their values
    (``out.add_`` semantics).  The
    reason is the first condition of the fused route that fails: ``"tile_k"``,
    ``"stage"`` (the forced forms; every half-release form of a dtype without accumulate
    builds, misaligned or not), ``"min_cuda"`` or ``"alignment"``."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    monkeypatch.setattr(cb, "_WARNED", set())
    arch = base._arch(device)
    sizes = ACC_SIZES
    form = {"main": "main", "main_wave": "main_wave"}.get(case, "main_halves")
    if case == "k256":
        sizes, (n, k) = base.K256_WAVE_SIZES + [0], (base.K256_WAVE_SHAPE[0], 768)
        reason = "tile_k"
    else:
        if not base._force_form(monkeypatch, form, arch):
            pytest.skip(f"no {form} build on {arch}")
        shape = _shape_with_splits(device, sizes, base._form_ks(form), split=False)
        assert shape is not None
        n, k = shape
        promised = _promised(arch, form, out_dtype)
        reason = "stage"
        if case == "unloadable":
            assert promised, (arch, out_dtype)
            monkeypatch.setattr(cb, "acc_library_loadable", lambda *args: False)
            reason = "min_cuda"
        elif case == "misaligned" and promised:
            reason = "alignment"
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=35)
    dw = _overwrites(g, x, offs, out_dtype)[1]
    gen = torch.Generator(device=device).manual_seed(36)
    out0 = _out0("randn", dw.float(), sizes, out_dtype, gen)
    if case == "misaligned":
        # A row pitch of K + 1 elements: off the 32 bytes of the accumulate builds.
        e = len(sizes)
        flat = torch.empty(e * n * (k + 1) + 64, dtype=out_dtype, device=device)
        out = flat.as_strided((e, n, k), (n * (k + 1), k + 1, 1))
        assert not cb._accumulate_aligned(out)
    else:
        out = torch.empty_like(out0)
    out.copy_(out0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    assert (plan["accumulate"], plan["accumulate_reason"]) == ("composed", reason), plan
    if case != "k256":
        assert plan["tail_splits"] == 1
    launch.launch()
    torch.cuda.synchronize()
    _assert_bitwise(out, out0.clone().add_(dw), f"composed {case}")
    for group, rows in enumerate(sizes):
        if not rows:
            same = (out[group] == out0[group]) | (
                torch.isnan(out[group]) & torch.isnan(out0[group])
            )
            assert bool(same.all()), group
    overwrite = prepare_wgrad(g, x, offs, out_dtype=out_dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _judge_accumulate(
            record_property,
            launch,
            out,
            x,
            g,
            offs,
            sizes,
            seed=35,
            gen_seed=36,
            make_out0=lambda gen, g, x: _out0(
                "randn", overwrite.launch().float(), sizes, out_dtype, gen
            ),
        )


@pytest.mark.parametrize("out_dtype", FUSED_DTYPES)
def test_composed_rule_is_the_overwrite_plus_add(
    out_dtype, monkeypatch, record_property
):
    """A ``composed_accumulate_rules`` rule (forced here for the device's architecture and
    SM count, the forced ``main_halves`` stage and ``out``'s dtype, at any group count)
    sends a call that is fused without it to the composed route (``"rule"``) with the
    overwrite's stages and plan; a rule for the other dtype keeps it fused.  The launch is
    bitwise ``out0.add_(dW)`` with the overwrite of the same plan, empty groups keep their
    values, and it is judged against the naive BF16 tier of ``out0 + dW`` over the
    draws."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    monkeypatch.setattr(cb, "_WARNED", set())
    arch = _require_fused(device, "main_halves", out_dtype, monkeypatch)
    sizes = ACC_SIZES
    shape = _shape_with_splits(device, sizes, base._form_ks("main_halves"), split=False)
    assert shape is not None
    n, k = shape
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=39)
    dw = _overwrites(g, x, offs, out_dtype)[1]
    gen = torch.Generator(device=device).manual_seed(40)
    out0 = _out0("randn", dw.float(), sizes, out_dtype, gen)
    out = out0.clone()
    fused = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert fused.plan["accumulate"] == "fused", fused.plan
    rule = {
        "arch": arch,
        "sm_counts": [cb.sm_count(device)],
        "stage": "main_halves",
        "outputs": [DTYPE_NAMES[out_dtype]],
        "groups": [1, 1 << 30],
    }
    flip = "float32" if out_dtype == torch.bfloat16 else "bfloat16"
    monkeypatch.setitem(
        HOST_PLAN_CONSTANTS, "composed_accumulate_rules", [dict(rule, outputs=[flip])]
    )
    kept = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert kept.plan["accumulate"] == "fused", kept.plan
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "composed_accumulate_rules", [rule])
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    assert (plan["accumulate"], plan["accumulate_reason"]) == ("composed", "rule"), plan
    overwrite = prepare_wgrad(g, x, offs, out_dtype=out_dtype)
    assert launch.stages == overwrite.stages, (launch.stages, overwrite.stages)
    assert _plan_without(plan, "accumulate", "accumulate_reason") == _plan_without(
        overwrite.plan, "accumulate"
    )
    assert fused.stages[0].replace("_gaddr", "") == overwrite.stages[0].removesuffix("_gaddr") + ACC, fused.stages
    launch.launch()
    torch.cuda.synchronize()
    _assert_bitwise(out, out0.clone().add_(dw), "composed rule")
    for group, rows in enumerate(sizes):
        if not rows:
            same = (out[group] == out0[group]) | (
                torch.isnan(out[group]) & torch.isnan(out0[group])
            )
            assert bool(same.all()), group
    _judge_accumulate(
        record_property,
        launch,
        out,
        x,
        g,
        offs,
        sizes,
        seed=39,
        gen_seed=40,
        make_out0=lambda gen, g, x: _out0(
            "randn", overwrite.launch().float(), sizes, out_dtype, gen
        ),
    )


@pytest.mark.parametrize("split", [False, True], ids=["unsplit", "split"])
@pytest.mark.parametrize("layout", ["base16", "pitch1"])
def test_composed_overwrite_copy_is_the_copy_plus_add(
    layout, split, monkeypatch, record_property
):
    """A bf16 accumulate into an ``out`` off its 32-byte alignment (16 bytes past a
    512-byte aligned base, or a row pitch of K + 1 elements) that a
    ``det_copy_overwrite_rules`` rule with a true ``OVERWRITE_RULE_COMPOSED`` key names
    (forced here for the device's architecture and SM count, the forced ``main_halves``
    stage and the copy of the queue walk, at any group count; skips where the bf16 route
    serves no such copy) takes the composed route (``"alignment"``) on that copy: the
    launch binds it and, with a split tail, the tail reduce at the 512-wide k tile
    (``TAIL_REDUCE_ST``) with the two-launch plan.  The result is bitwise
    ``out0.add_(dW)`` with ``dW`` the same rule's overwrite into a contiguous ``out``,
    empty groups keep their values, and it is judged against the naive BF16 tier of
    ``out0 + dW`` over the draws."""
    out_dtype = torch.bfloat16
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    monkeypatch.setattr(cb, "_WARNED", set())
    arch = base._arch(device)
    stage = cb.QUEUE_STAGE + cb.DET_COPY_SUFFIX
    if not cake_jit.stage_served(BF16_K512, stage, arch):
        pytest.skip(f"no copy {stage} on {arch} for bf16")
    if not base._force_form(monkeypatch, "main_halves", arch):
        pytest.skip(f"no main_halves build on {arch}")
    for build in (stage, cb.TAIL_REDUCE_ST):
        if not cb.acc_library_loadable(BF16_K512, build, arch):
            pytest.skip(f"the {build} library cannot load here")
    rule = {
        "arch": arch,
        "sm_counts": [cb.sm_count(device)],
        "stage": "main_halves",
        "outputs": ["bfloat16"],
        "align": cb.ACC_ALIGN,
        "groups": [1, None],
        "copy": cb.QUEUE_STAGE,
        cb.OVERWRITE_RULE_COMPOSED: True,
    }
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "det_copy_overwrite_rules", [rule])
    found = base._overwrite_copy_case(
        device, "main_halves", cb.QUEUE_STAGE, split, out_dtype
    )
    assert found is not None, f"no candidate shape {'splits' if split else 'leaves'}"
    sizes, n, k = found
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=43)
    overwrite = prepare_wgrad(g, x, offs, out_dtype=out_dtype)
    assert overwrite.stages[0] == stage, overwrite.stages
    dw = overwrite.launch().clone()
    torch.cuda.synchronize()
    gen = torch.Generator(device=device).manual_seed(44)
    out0 = _out0("randn", dw.float(), sizes, out_dtype, gen)
    e = len(sizes)
    if layout == "pitch1":
        flat = torch.empty(e * n * (k + 1) + 64, dtype=out_dtype, device=device)
        out = flat.as_strided((e, n, k), (n * (k + 1), k + 1, 1))
    else:
        flat = torch.empty(e * n * k + 64, dtype=out_dtype, device=device)
        assert flat.data_ptr() % 512 == 0, flat.data_ptr()
        out = flat[8 : 8 + e * n * k].view(e, n, k)
    assert not cb._accumulate_aligned(out), layout
    out.copy_(out0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    want = ("composed", "alignment")
    assert (plan["accumulate"], plan["accumulate_reason"]) == want, plan
    assert launch.stages == (stage,) + ((cb.TAIL_REDUCE_ST,) if split else ())
    assert plan["tile_k"] == 512 and (plan["tail_splits"] > 1) == split, plan
    assert not plan["ordered_tail"] and not plan["unordered_tail"], plan
    assert _plan_without(plan, "accumulate", "accumulate_reason") == _plan_without(
        overwrite.plan, "accumulate"
    )
    launch.launch()
    torch.cuda.synchronize()
    _assert_bitwise(out, out0.clone().add_(dw), "composed overwrite copy")
    for group, rows in enumerate(sizes):
        if not rows:
            same = (out[group] == out0[group]) | (
                torch.isnan(out[group]) & torch.isnan(out0[group])
            )
            assert bool(same.all()), group
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _judge_accumulate(
            record_property,
            launch,
            out,
            x,
            g,
            offs,
            sizes,
            seed=43,
            gen_seed=44,
            make_out0=lambda gen, g, x: _out0(
                "randn", overwrite.launch().float(), sizes, out_dtype, gen
            ),
        )


@pytest.mark.parametrize("split", [False, True], ids=["unsplit", "split"])
@pytest.mark.parametrize("kind", ["overwrite", "accumulate", "composed"])
def test_det_copies_bind_their_lead_twins(kind, split, monkeypatch):
    """An ``m_indptr`` row table from 0 binds the lead twins of the deterministic copies
    (``base._assert_lead_binding``: the stages and plan of the ``[E]`` form, every route
    and program its lead twin) and gives the bits of the ``[E]`` form, with a split tail
    (and its tail reduce) and without: the bf16 overwrite copy of the queue walk into a
    16-byte class ``out`` (``"overwrite"``, ``TAIL_REDUCE_ST``), the bf16 accumulate
    copy of ``main_halves`` (``"accumulate"``, ``TAIL_REDUCE_ACC``), and the composed
    bf16 accumulate on the overwrite copy into an ``out`` 16 bytes past a 512-byte
    aligned base (``"composed"``, the ``"alignment"`` reason).  Each copy is bound by a
    rule forced for the device's architecture and SM count and the forced
    ``main_halves`` stage; the case skips where the bf16 route serves no such copy or
    its library cannot load."""
    out_dtype = torch.bfloat16
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    monkeypatch.setattr(cb, "_WARNED", set())
    arch, sms = base._arch(device), cb.sm_count(device)
    if kind == "accumulate":
        stage, tail = "main_halves" + COPY, cb.TAIL_REDUCE_ACC
    else:
        stage, tail = cb.QUEUE_STAGE + cb.DET_COPY_SUFFIX, cb.TAIL_REDUCE_ST
    if not cake_jit.stage_served(BF16_K512, stage, arch):
        pytest.skip(f"no copy {stage} on {arch} for bf16")
    _no_rules(monkeypatch)
    if not base._force_form(monkeypatch, "main_halves", arch):
        pytest.skip(f"no main_halves build on {arch}")
    for build in (stage, tail):
        if not cb.acc_library_loadable(BF16_K512, build, arch):
            pytest.skip(f"the {build} library cannot load here")
    rule = {
        "arch": arch,
        "sm_counts": [sms],
        "stage": "main_halves",
        "outputs": ["bfloat16"],
        "groups": [1, None],
    }
    if kind == "accumulate":
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "det_copy_accumulate_rules", [rule])
        found = _det_copy_case(device, "main_halves", split, out_dtype)
    else:
        rule["align"] = 16 if kind == "overwrite" else cb.ACC_ALIGN
        rule["copy"] = cb.QUEUE_STAGE
        if kind == "composed":
            rule[cb.OVERWRITE_RULE_COMPOSED] = True
        monkeypatch.setitem(HOST_PLAN_CONSTANTS, "det_copy_overwrite_rules", [rule])
        found = base._overwrite_copy_case(
            device, "main_halves", cb.QUEUE_STAGE, split, out_dtype
        )
    assert found is not None, f"no candidate shape {'splits' if split else 'leaves'}"
    sizes, n, k = found
    e = len(sizes)
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=91)
    gen = torch.Generator(device=device).manual_seed(92)
    out0 = torch.randn(e, n, k, generator=gen, device=device).to(out_dtype)

    def run(table, **kwargs):
        if kind == "overwrite":
            out, _buffer = base._class_out(e, n, k, out_dtype, device, 16, 0x7FA5)
        else:
            flat = torch.empty(e * n * k + 64, dtype=out_dtype, device=device)
            start = 8 if kind == "composed" else 0
            out = flat[start : start + e * n * k].view(e, n, k)
            out.copy_(out0)
            kwargs["accumulate"] = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            launch = prepare_wgrad(g, x, table, out=out, **kwargs)
        launch.launch()
        torch.cuda.synchronize()
        return launch, out

    launch, out = run(offs)
    assert tuple(s.replace("_gaddr", "") for s in launch.stages) == (stage,) + ((tail,) if split else ()), launch.stages
    assert (launch.plan["tail_splits"] > 1) == split, launch.plan
    if kind == "composed":
        assert launch.plan["accumulate_reason"] == "alignment", launch.plan
    lead, lead_out = run(base._m_indptr(sizes, device), num_groups=e)
    base._assert_lead_binding(lead, launch)
    assert torch.equal(_bits(lead_out), _bits(out)), (kind, split)
    print(
        f"LEADCOPY {kind} split={split} {arch} sizes={sizes} n={n} k={k} "
        f"stages={launch.stages} programs={lead.bound_programs}"
    )


def _differing_tiles(out, oracle, tile_k, sizes):
    """The ``(group, n block, k block)`` tiles (256 x ``tile_k``) of the groups with rows
    in which ``out`` and ``oracle`` differ in some bit (NaN payloads aside)."""
    e, n, k = out.shape
    nan = torch.isnan(out) & torch.isnan(oracle)
    differ = (_bits(out) != _bits(oracle)) & ~nan
    for group, rows in enumerate(sizes):
        if not rows:
            differ[group] = False
    tiles = differ.view(e, n // 256, 256, k // tile_k, tile_k).any(dim=4).any(dim=2)
    return tiles.nonzero().tolist()


BENCH_ROWS = [
    (label, sizes, proj)
    for label, sizes in base.BENCH_WGRAD_ROWS
    for proj in base.BENCH_PROJ
]


@pytest.mark.parametrize(
    "label,sizes,proj", BENCH_ROWS, ids=[f"{lab}-{p}" for lab, _s, p in BENCH_ROWS]
)
def test_fused_accumulate_on_the_benchmark_rows(
    label, sizes, proj, monkeypatch, record_property
):
    """Every benchmark weight-gradient row (E4 balanced / skewed / one-empty at two token
    counts, E8 / E16 / E32 at 131072 rows) of both projections into an fp32 ``out``, as the
    planner plans it (no forced form): the call is fused (``plan["accumulate"] ==
    "fused"``, a shipped half-release accumulate build, with the ordered one-launch
    tail), an empty group bitwise untouched, and bitwise ``out0.add_(dW32)`` (the
    overwrite of the same plan) on every tile of the groups with rows, split tail tiles
    included (the stream's tail slots garbage-filled before the launch, its tickets at
    rest after it); judged against the naive BF16 tier of ``out0 + dW`` over the draws
    (sampled rows: ``cake_moe_judge.FULL_ORACLE_MACS``)."""
    out_dtype = torch.float32
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    arch = base._arch(device)
    n, k = base.BENCH_PROJ[proj]
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=61)
    dw32 = _overwrites(g, x, offs, out_dtype)[0]
    gen = torch.Generator(device=device).manual_seed(62)
    out0 = _out0("randn", dw32, sizes, out_dtype, gen)
    out = out0.clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    twin = launch.stages[0].replace("_gaddr", "").removesuffix(ACC)
    assert twin in TWIN_FORMS and _promised(arch, twin, out_dtype), (
        label,
        launch.stages,
    )
    route = cake_jit.record_name("wgrad", out_dtype="float32", tile_k=512)
    if not cb.acc_library_loadable(route, twin + ACC, arch):
        assert plan["accumulate_reason"] == "min_cuda", plan
        pytest.skip(f"the {twin}{ACC} library cannot load here: the call composes")
    assert plan["accumulate"] == "fused" and launch.stages[0].replace("_gaddr", "") == twin + ACC, plan
    assert plan["ordered_tail"] and not launch.order_varying, plan
    split = plan["tail_splits"] > 1
    # The overwrite of the same plan launched on this stream: it kept slots iff split.
    assert base._poison_tail_sums(device) == split, plan
    launch.launch()
    torch.cuda.synchronize()
    for group, rows in enumerate(sizes):
        if not rows:
            assert torch.equal(_bits(out[group]), _bits(out0[group])), group
    tiles = _differing_tiles(out, _fused_oracle(out0, dw32), plan["tail_tile_k"], sizes)
    assert not tiles, (
        f"{len(tiles)} tiles differ from out0.add_(dW32) (split tail: {plan['num_tail']} "
        f"tiles, {plan['tail_splits']} splits), e.g. {tiles[:4]}"
    )
    if split:
        base._assert_tail_at_rest(device)
    del dw32
    _judge_accumulate(
        record_property, launch, out, x, g, offs, sizes, seed=61, gen_seed=62
    )
    print(
        f"BENCHROW {label} {proj} {arch} stage={launch.stages[0]} "
        f"splits={plan['tail_splits']} num_tail={plan['num_tail']} differing_tiles={len(tiles)}"
    )


@pytest.mark.parametrize(
    "label,sizes,proj", BENCH_ROWS, ids=[f"{lab}-{p}" for lab, _s, p in BENCH_ROWS]
)
def test_fused_bf16_accumulate_on_the_benchmark_rows(
    label, sizes, proj, monkeypatch, record_property
):
    """The same rows into a bf16 ``out`` (the inputs the known gaps of
    ``tests/known_gaps.py`` were measured on), as the planner plans it: the call is
    fused (``plan["accumulate"] == "fused"``, a shipped half-release bf16 accumulate
    build, with the ordered one-launch tail), an empty group bitwise untouched, and
    bitwise ``out0.add_(dW)`` (the bf16 overwrite of the same plan) on every tile of the
    groups with rows, split tail tiles included (the stream's tail slots garbage-filled
    before the launch, its tickets at rest after it); judged against the naive BF16 tier
    of ``out0 + dW`` over the draws (sampled rows:
    ``cake_moe_judge.FULL_ORACLE_MACS``).  The calls run with no
    ``composed_accumulate_rules`` and no ``det_copy_accumulate_rules`` rule: the shipped
    rules compose them on the 152-SM sm_103a part, with the same bits on the groups with
    rows (``out0.add_(dW)``, ``test_composed_rule_is_the_overwrite_plus_add``), and bind
    the deterministic copies at the main_halves stage on the 212-SM
    sm_107a part and at the shapes of ``DET_COPY_SHAPES`` on their parts
    (``test_det_copy_accumulate_on_the_benchmark_rows``)."""
    out_dtype = torch.bfloat16
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    _no_rules(monkeypatch)
    arch = base._arch(device)
    n, k = base.BENCH_PROJ[proj]
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=63)
    gen = torch.Generator(device=device).manual_seed(64)
    scale = _rms(product("wgrad", g[:4096], x[:4096], [4096], torch.float64))
    out0 = (torch.randn(len(sizes), n, k, generator=gen, device=device) * scale).to(
        out_dtype
    )
    dw = _overwrites(g, x, offs, out_dtype)[1]
    out = out0.clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    twin = launch.stages[0].replace("_gaddr", "").removesuffix(ACC)
    assert twin in TWIN_FORMS and _promised(arch, twin, out_dtype), (
        label,
        launch.stages,
    )
    route = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=512)
    if not cb.acc_library_loadable(route, twin + ACC, arch):
        assert plan["accumulate_reason"] == "min_cuda", plan
        pytest.skip(f"the {twin}{ACC} library cannot load here: the call composes")
    assert plan["accumulate"] == "fused" and launch.stages[0].replace("_gaddr", "") == twin + ACC, plan
    assert plan["ordered_tail"] and not launch.order_varying, plan
    split = plan["tail_splits"] > 1
    # The overwrite of the same plan launched on this stream: it kept slots iff split.
    assert base._poison_tail_sums(device) == split, plan
    launch.launch()
    torch.cuda.synchronize()
    for group, rows in enumerate(sizes):
        if not rows:
            assert torch.equal(_bits(out[group]), _bits(out0[group])), group
    tiles = _differing_tiles(out, _fused_oracle(out0, dw), plan["tail_tile_k"], sizes)
    assert not tiles, (
        f"{len(tiles)} tiles differ from out0.add_(dW) (split tail: {plan['num_tail']} "
        f"tiles, {plan['tail_splits']} splits), e.g. {tiles[:4]}"
    )
    if split:
        base._assert_tail_at_rest(device)
    del dw

    def make_out0(gen, g, x):
        rms = _rms(product("wgrad", g[:4096], x[:4096], [4096], torch.float64))
        out0 = torch.randn(len(sizes), n, k, generator=gen, device=device) * rms
        return out0.to(out_dtype)

    _judge_accumulate(
        record_property,
        launch,
        out,
        x,
        g,
        offs,
        sizes,
        seed=63,
        gen_seed=64,
        make_out0=make_out0,
    )
    print(
        f"BENCHROW {label} {proj} bfloat16 {arch} stage={launch.stages[0]} "
        f"splits={plan['tail_splits']} num_tail={plan['num_tail']} differing_tiles={len(tiles)}"
    )


def _check_det_copy_launch(launch, out, out0, sizes):
    """Launch ``launch``, prepared into ``out`` and bound to the deterministic copies,
    ``base.REPEATS`` times from ``out0`` and twice more as a CUDA graph replay from
    ``out0``: the copies' stages (the tail reduce's copy exactly when the tail is split)
    on the fused route with the two-launch plan, never ``order_varying``; every run has
    the first run's bits, and an empty group has the bits of ``_empty_group_add(out0)``
    (the copies add an empty group's exact zeros, as the deterministic package does).
    Returns the first run's ``out``."""
    plan = launch.plan
    form = launch.stages[0].replace("_gaddr", "").removesuffix(COPY)
    split = plan["tail_splits"] > 1
    assert form in COPY_FORMS, launch.stages
    assert tuple(s.replace("_gaddr", "") for s in launch.stages) == (form + COPY,) + ((cb.TAIL_REDUCE_ACC,) if split else ())
    assert plan["accumulate"] == "fused" and not plan["ordered_tail"], plan
    assert not launch.order_varying and launch.bump_version, plan
    device = out.device
    added = _empty_group_add(out0)
    first = None
    for repeat in range(base.REPEATS):
        out.copy_(out0)
        launch.launch()
        torch.cuda.synchronize()
        for group, rows in enumerate(sizes):
            if not rows:
                assert torch.equal(_bits(out[group]), _bits(added[group])), group
        if first is None:
            first = out.clone()
        else:
            base._assert_same_bits(out, first, f"{launch.stages} repeat {repeat}")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch.launch()
    for replay in range(2):
        out.copy_(out0)
        graph.replay()
        torch.cuda.synchronize(device)
        base._assert_same_bits(out, first, f"{launch.stages} graph replay {replay}")
    return first


def _det_copy_case(device, form, split, out_dtype=torch.bfloat16):
    """``(sizes, n, k)``: group sizes of ``SPLIT_SIZES`` and a shape on which ``device``
    selects ``form`` on the 512-wide k tile (the constants as the test set them) and the
    deterministic copies' two-launch plan splits the tail (``split``) or splits neither
    it nor the overwrite's; None when no candidate does.  ``out_dtype``: the dtype of the
    ``out`` whose route's tail reduce copy sums the split tail."""
    arch, sms = base._arch(device), cb.sm_count(device)
    route = cake_jit.record_name("wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512)
    tail = _tail_route(route, form, out_dtype)
    reduce = cake_jit.stage_binding(tail, cb.TAIL_REDUCE_ACC, arch)["program"]
    threads = int(PROGRAMS[reduce]["launch"]["block"][0])
    span = int(HOST_PLAN_CONSTANTS["int32_elems"])
    for sizes in SPLIT_SIZES:
        for k in base._form_ks(form):
            for blocks in range(1, 65):
                n = 256 * blocks
                if len(sizes) * (n + 2) * (k + 32) > span:
                    break
                stage, plan = base._wgrad_plan(sizes, n, k, arch, sms)
                if stage != form or plan["tile_k"] != 512:
                    continue
                copy = cb.plan_wgrad(
                    sum_m=sum(sizes),
                    num_groups=len(sizes),
                    n=n,
                    k=k,
                    tile_k=512,
                    sm_count=sms,
                    reduce_threads=threads,
                    k256_tail=form == "main_halves_k256t",
                )
                if split and copy["tail_splits"] > 1:
                    return list(sizes), n, k
                if not split and copy["tail_splits"] == plan["tail_splits"] == 1:
                    return list(sizes), n, k
    return None


# The copies the GPU cases bind: (selected form, whether the rule binds the queue walk's copy).
DET_COPY_GPU_CASES = [(form, False) for form in COPY_FORMS[:3]] + [
    ("main_halves", True)
]


@pytest.mark.parametrize("split", [False, True], ids=["unsplit", "split"])
@pytest.mark.parametrize(
    "form,queue",
    DET_COPY_GPU_CASES,
    ids=[f"{form}{'-queue' if queue else ''}" for form, queue in DET_COPY_GPU_CASES],
)
def test_det_copies_accumulate(form, queue, split, monkeypatch, record_property):
    """:func:`_check_det_copies_accumulate` into a bf16 ``out``."""
    _check_det_copies_accumulate(
        form, queue, split, torch.bfloat16, monkeypatch, record_property
    )


@pytest.mark.parametrize("split", [False, True], ids=["unsplit", "split"])
@pytest.mark.parametrize(
    "form,queue",
    DET_COPY_GPU_CASES,
    ids=[f"{form}{'-queue' if queue else ''}" for form, queue in DET_COPY_GPU_CASES],
)
def test_det_copies_accumulate_fp32(form, queue, split, monkeypatch, record_property):
    """:func:`_check_det_copies_accumulate` into an fp32 ``out`` (the fp32 accumulate
    copies)."""
    _check_det_copies_accumulate(
        form, queue, split, torch.float32, monkeypatch, record_property
    )


def _check_det_copies_accumulate(
    form, queue, split, out_dtype, monkeypatch, record_property
):
    """The deterministic copy of ``form``, or of the queue walk with ``queue``
    (``SHIPPED_DET_COPIES``; skips on an architecture or output without it), bound by a
    ``det_copy_accumulate_rules`` rule forced for the device's SM count, the output and
    the forced ``form`` (with ``"queue"``), into a row- and expert-padded ``out`` of
    ``out_dtype``, with a split tail and without (``_det_copy_case``):
    ``_check_det_copy_launch`` (run to run and graph replay bitwise, an empty group an
    add of exact zeros), the padding untouched;
    on an unsplit tail every tile is bitwise ``out0.add_(dW)`` with the overwrite of
    the call in ``out``'s dtype (README numerical contract), and the launch is judged
    against the naive BF16 tier of ``out0 + dW`` over the draws."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    arch = base._arch(device)
    copy = (cb.QUEUE_STAGE if queue else form) + COPY
    name = cake_jit.record_name("wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512)
    if not cake_jit.stage_served(name, copy, arch):
        pytest.skip(f"no deterministic copy {copy} on {arch} for {out_dtype}")
    _no_rules(monkeypatch)
    if not base._force_form(monkeypatch, form, arch):
        pytest.skip(f"no {form} build on {arch}")
    tail = _tail_route(name, form, out_dtype)
    for route, stage in ((name, copy), (tail, cb.TAIL_REDUCE_ACC)):
        if not cb.acc_library_loadable(route, stage, arch):
            pytest.skip(
                f"the {stage} library cannot load here: the call does not bind it"
            )
    rule = {
        "arch": arch,
        "sm_counts": [cb.sm_count(device)],
        "stage": form,
        "outputs": [DTYPE_NAMES[out_dtype]],
        "groups": [1, None],
    }
    if queue:
        rule["queue"] = True
    monkeypatch.setitem(HOST_PLAN_CONSTANTS, "det_copy_accumulate_rules", [rule])
    case = _det_copy_case(device, form, split, out_dtype)
    assert case is not None, (
        f"no candidate shape {'splits' if split else 'leaves'} the tail"
    )
    sizes, n, k = case
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=71)
    dw32, dw = _overwrites(g, x, offs, out_dtype)
    gen = torch.Generator(device=device).manual_seed(72)
    out0 = _out0("randn", dw32, sizes, out_dtype, gen)
    fill = 0x7FA5A5A5 if out_dtype == torch.float32 else 0x7FA5  # a NaN
    out, buffer = _padded_out(len(sizes), n, k, out_dtype, device, fill)
    padding = _bits(buffer).clone()
    padding[:, :n, :k] = 0
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert (launch.plan["tail_splits"] > 1) == split, launch.plan
    assert launch.stages[0].replace("_gaddr", "") == copy, launch.stages
    first = _check_det_copy_launch(launch, out, out0, sizes)
    rest = _bits(buffer).clone()
    rest[:, :n, :k] = 0
    assert torch.equal(rest, padding), "the padding was written"
    if not split:
        rows = torch.tensor([r > 0 for r in sizes], device=device)
        _assert_bitwise(first[rows], _fused_oracle(out0, dw)[rows], f"{form} unsplit")
    del dw32, dw
    _judge_accumulate(
        record_property, launch, out, x, g, offs, sizes, seed=71, gen_seed=72
    )
    print(
        f"DETCOPY form={form} queue={queue} split={split} {out_dtype} {arch} "
        f"sizes={sizes} n={n} k={k} "
        f"splits={launch.plan['tail_splits']} stages={launch.stages}"
    )


@pytest.mark.parametrize(
    "label,sizes,proj", BENCH_ROWS, ids=[f"{lab}-{p}" for lab, _s, p in BENCH_ROWS]
)
def test_det_copy_accumulate_on_the_benchmark_rows(
    label, sizes, proj, monkeypatch, record_property
):
    """The benchmark rows into a bf16 ``out`` as the planner plans them with the shipped
    rules: where the call binds the deterministic copies (``DET_COPY_PART``, and the shapes
    of ``DET_COPY_SHAPES`` on their parts; elsewhere the case skips),
    ``_check_det_copy_launch`` (run to run and graph replay bitwise, an empty
    group an add of exact zeros) and the naive BF16 tier of ``out0 + dW`` over the
    draws (sampled rows: ``cake_moe_judge.FULL_ORACLE_MACS``)."""
    out_dtype = torch.bfloat16
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    n, k = base.BENCH_PROJ[proj]
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=65)

    def make_out0(gen, g, x):
        rms = _rms(product("wgrad", g[:4096], x[:4096], [4096], torch.float64))
        out0 = torch.randn(len(sizes), n, k, generator=gen, device=device) * rms
        return out0.to(out_dtype)

    out0 = make_out0(torch.Generator(device=device).manual_seed(66), g, x)
    out = out0.clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    if not (launch.stages and launch.stages[0].endswith(cb.DET_COPY_SUFFIX)):
        pytest.skip(f"no deterministic copy binds here ({launch.stages})")
    _check_det_copy_launch(launch, out, out0, sizes)
    _judge_accumulate(
        record_property,
        launch,
        out,
        x,
        g,
        offs,
        sizes,
        seed=65,
        gen_seed=66,
        make_out0=make_out0,
    )
    print(
        f"DETCOPYROW {label} {proj} {base._arch(device)} stages={launch.stages} "
        f"splits={launch.plan['tail_splits']} num_tail={launch.plan['num_tail']}"
    )


# ---------------------------------------------------------------------------
# D. Contract (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sizes", EMPTY_TAIL_SIZES, ids=["planned", "split_tail"])
@pytest.mark.parametrize("out_dtype", FUSED_DTYPES)
@pytest.mark.parametrize("form", TWIN_FORMS)
def test_fused_leaves_empty_groups_untouched(
    form, out_dtype, sizes, monkeypatch, record_property
):
    """Empty groups placed where the k512 order puts them (the tail: planned walk engaged,
    split tail where a candidate shape splits it, the k256-tail halves) keep their bits
    on the fused route: random BF16 words, -0.0 and a NaN payload, compared as integers;
    the groups with rows are bitwise ``out0.add_(dW)`` (the overwrite in ``out``'s
    dtype) at every repeat (the stream's
    tail slots garbage-filled before each; the tickets at rest after a split tail);
    judged against the naive BF16 tier of ``out0 + dW`` over the draws."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    _require_fused(device, form, out_dtype, monkeypatch)
    ks = base._form_ks(form)
    shape = _shape_with_splits(device, sizes, ks, split=True) or _shape_with_splits(
        device, sizes, ks, split=False
    )
    assert shape is not None
    n, k = shape
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=37)
    dw32, dw = _overwrites(g, x, offs, out_dtype)
    gen = torch.Generator(device=device).manual_seed(38)
    out0 = _out0("randn", dw32, sizes, out_dtype, gen)
    out = out0.clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    assert plan["accumulate"] == "fused" and plan["ordered_tail"], plan
    assert not launch.order_varying, plan
    split = plan["tail_splits"] > 1
    oracle = _fused_oracle(out0, dw)
    rows = torch.tensor([r > 0 for r in sizes], device=device)
    for repeat in range(2):
        out.copy_(out0)
        # The overwrite of this plan launched on this stream: it kept slots iff split.
        assert base._poison_tail_sums(device) == split, plan
        launch.launch()
        torch.cuda.synchronize()
        for group, count in enumerate(sizes):
            if not count:
                assert torch.equal(_bits(out[group]), _bits(out0[group])), group
        base._assert_same_bits(
            out[rows], oracle[rows], f"{form} {sizes} repeat {repeat}"
        )
        if split:
            base._assert_tail_at_rest(device)
    _judge_accumulate(
        record_property, launch, out, x, g, offs, sizes, seed=37, gen_seed=38
    )
    print(
        f"EMPTY form={form} sizes={sizes} n={n} k={k} splits={launch.plan['tail_splits']}"
    )


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_no_rows_launch_nothing_and_leave_out(out_dtype):
    """``sum_m == 0``: the accumulate launch has no kernel and no add, and ``out`` keeps
    its bits (NaN padding included)."""
    device = base._require_program("wgrad", out_dtype)
    sizes, n, k = [0, 0], 256, 512
    x, _w, g, offs = base._inputs(sizes, n, k, device)
    out, buffer = _padded_out(
        2,
        n,
        k,
        out_dtype,
        device,
        0x7FC0 if out_dtype == torch.bfloat16 else 0x7FC00000,
    )
    before = _bits(buffer).clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert launch.launches == () and launch.add_from is None
    assert launch.launch() is out
    torch.cuda.synchronize()
    assert torch.equal(_bits(buffer), before)


def _short_accumulate(device, groups, form, out_dtype, monkeypatch, seed):
    """An accumulate launch of short groups (``SMALL_E512``) or short beside long groups
    (``MIXED_E128``, split tail), the 512-wide k tile forced into ``form`` (fused where
    the release ships its accumulate build for ``out_dtype``, else composed) or as planned
    (``form`` None: the 256-wide k tile, composed).  Returns ``(launch, out0, sizes, g, x,
    offs)``."""
    arch = base._arch(device)
    sizes, n, k = base.SMALL_E512, 512, 768
    want = "composed"
    if form is not None:
        arch, want = _acc_route(device, form, out_dtype, monkeypatch)
        if groups == "short":
            k = base._form_ks(form)[0]
        else:
            sizes = base.MIXED_E128
            shape = base._split_tail_shape(device, sizes, base._form_ks(form))
            assert shape is not None
            n, k = shape
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    out0 = (torch.randn(len(sizes), n, k, generator=gen, device=device)).to(out_dtype)
    out = out0.clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert launch.plan["accumulate"] == want, (arch, launch.plan)
    return launch, out0, sizes, g, x, offs


SHORT_ACC_CASES = [("short", None)] + [
    (groups, form) for groups in ("short", "mixed") for form in TWIN_FORMS
]


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "groups,form", SHORT_ACC_CASES, ids=[f"{g}-{f}" for g, f in SHORT_ACC_CASES]
)
def test_short_groups_accumulate_their_own_rows(
    groups, form, out_dtype, monkeypatch, record_property
):
    """#6570 in accumulate mode: groups shorter than one k-step, alone or beside long ones
    with a split ordered tail, over at least ``SMALL_GROUP_LAUNCHES`` launches of one
    prepared call spread over the draws (each reset by ``copy_``, the descriptor slots
    filled with garbage first and the stream's tail slots before every launch): each
    draw's first launch is judged against the naive BF16 tier of ``out0 + dW`` (a group
    that added the next group's rows misses it), and every later launch of the draw has
    the bits of its first."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    launch, out0, sizes, g, x, _ = _short_accumulate(
        device, groups, form, out_dtype, monkeypatch, seed=39
    )
    plan = launch.plan
    assert not launch.order_varying, plan
    split = plan["ordered_tail"] and plan["tail_splits"] > 1
    if groups == "mixed":
        assert split, plan
    launch.workspaces[0].fill_(0xFF)
    e, n, k = out0.shape
    per_draw = -(-base.SMALL_GROUP_LAUNCHES // DRAWS)
    changed, poisoned = [], 0

    def draw(d):
        nonlocal poisoned
        nx, _nw, ng, _ = base._inputs(sizes, n, k, device, seed=d.seed)
        x.copy_(nx)
        g.copy_(ng)
        gen = torch.Generator(device=device).manual_seed(d.seed)
        start = torch.randn(e, n, k, generator=gen, device=device).to(out_dtype)
        first = None
        for call in range(per_draw):
            launch.out.copy_(start)
            poisoned += base._poison_tail_sums(device)
            got = launch.launch()
            if first is None:
                torch.cuda.synchronize()
                d.op("out", got, "wgrad", g, x, sizes, start=start)
                first = got.clone()
            elif not torch.equal(_bits(got), _bits(first)):
                changed.append((d.index, call))

    def after():
        assert not changed, (
            f"{len(changed)} launches differ from their draw's first in some bit: {changed[:8]}"
        )
        if split:
            # Every launch after the first found the stream's kept slots to poison.
            assert poisoned == DRAWS * per_draw - 1, poisoned
            torch.cuda.synchronize()
            base._assert_tail_at_rest(device)

    judge_draws(record_property, draw, seed=39, then=after)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("form", TWIN_FORMS)
def test_accumulate_on_two_concurrent_streams(
    form, out_dtype, monkeypatch, record_property
):
    """Two prepared accumulates (fused where the release ships the form's accumulate build
    for the dtype, else composed) of the mixed short / long groups (split ordered tail)
    into separate outputs, launched interleaved on two streams (each stream's tail slots
    garbage-filled before every launch) while a kernel stays resident on a third and
    copies and GEMMs run on a fourth: every result has the bits of an isolated launch on
    the quiet current stream; each stream keeps its own tail slots and tickets, and the
    tickets rest at zero; the isolated launch is judged against the naive BF16 tier of
    ``out0 + dW`` over the draws."""
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    launch, out0, sizes, g, x, offs = _short_accumulate(
        device, "mixed", form, out_dtype, monkeypatch, seed=41
    )
    second = prepare_wgrad(g, x, offs, out=out0.clone(), accumulate=True)
    launches = [launch, second]
    assert second.stages == launch.stages
    for item in launches:
        plan = item.plan
        assert plan["ordered_tail"] and plan["tail_splits"] > 1, plan
        assert not item.order_varying, plan
    launch.out.copy_(out0)
    isolated = launch.launch().clone()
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
        torch.cuda._sleep(base.RESIDENT_SLEEP_CYCLES)
    results = [[], []]
    for _ in range(8):
        for index in range(2):
            base._poison_tail_sums(device, streams[index])
            with torch.cuda.stream(streams[index]):
                launches[index].out.copy_(out0)
                results[index].append(launches[index].launch().clone())
        with torch.cuda.stream(streams[3]):
            dst.copy_(src)
            torch.mm(a, a, out=c)
    for stream in streams:
        main.wait_stream(stream)
    torch.cuda.synchronize()
    for index in range(2):
        for call, out in enumerate(results[index]):
            base._assert_same_bits(out, isolated, f"stream {index} launch {call}")
    for stream in streams[:2]:
        base._assert_tail_at_rest(device, stream)
    kept = [cb.stream_workspace("tail_sums", device, stream) for stream in streams[:2]]
    assert kept[0].data_ptr() != kept[1].data_ptr(), "two streams share tail slots"
    _judge_accumulate(
        record_property,
        launch,
        launch.out,
        x,
        g,
        offs,
        sizes,
        seed=41,
        gen_seed=41,
        make_out0=lambda gen, g, x: torch.randn(
            out0.shape, generator=gen, device=device
        ).to(out_dtype),
    )


@pytest.mark.parametrize("route", ["fused", "composed"])
def test_graph_replay_accumulates_at_every_replay(route, monkeypatch, record_property):
    """A captured accumulate launch adds at every replay: two replays without a reset
    have the bits of two eager launches of the same prepared call from ``out0`` (the
    fused route on a split ordered tail, the eager stream's tail slots garbage-filled
    first), also after new group boundaries are written into ``offs`` (the same
    ``sum_m``) and after the first ones are written back; the composed route's add is
    captured with its kernel.  Two replays are judged against the naive BF16 tier of
    ``out0 + 2 dW`` over the draws, on both group layouts."""
    out_dtype = torch.float32
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    if route == "fused":
        _require_fused(device, "main_halves", out_dtype, monkeypatch)
        sizes = list(base.K512_E3)
        shape = base._split_tail_shape(device, sizes, base._form_ks("main_halves"))
        assert shape is not None
        n, k = shape
        second = [sizes[0] // 2, sizes[2], sizes[0] - sizes[0] // 2]
    else:
        sizes, (n, k) = list(base.K256_WAVE_SIZES), (base.K256_WAVE_SHAPE[0], 768)
        second = [1024, 3072] + sizes[2:]
    assert sum(second) == sum(sizes) and len(second) == len(sizes)
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=43)
    gen = torch.Generator(device=device).manual_seed(44)
    out0 = torch.randn(len(sizes), n, k, generator=gen, device=device)
    out = out0.clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    assert plan["accumulate"] == route and not launch.order_varying, plan
    if route == "fused":
        assert plan["ordered_tail"] and plan["tail_splits"] > 1, plan
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        launch.launch()  # the first launch on a stream outside the capture
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch.launch()
    for index, layout in enumerate((sizes, second, sizes)):
        offs.copy_(base._offs(layout, device))
        out.copy_(out0)
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        replayed = out.clone()
        out.copy_(out0)
        for _ in range(2):
            base._poison_tail_sums(device)
            launch.launch()
        torch.cuda.synchronize()
        base._assert_same_bits(
            replayed, out, f"{route} layout {index}: replay vs eager"
        )
    replay = types.SimpleNamespace(launch=graph.replay)
    missed = []  # the naive-tier misses of both layouts, raised last
    for index, layout in enumerate((sizes, second)):
        offs.copy_(base._offs(layout, device))
        _judge_accumulate(
            record_property,
            replay,
            out,
            x,
            g,
            offs,
            layout,
            seed=43,
            gen_seed=44,
            adds=(2,),
            name=f"out_layout{index}",
            make_out0=lambda gen, g, x: torch.randn(
                out0.shape, generator=gen, device=device
            ),
            misses=missed,
        )
    raise_misses(missed)


@pytest.mark.parametrize("route", ["fused", "composed"])
def test_prepared_accumulate_allocates_nothing_after_the_first_launch(
    route, monkeypatch
):
    """The composed scratch is allocated by the preparation; after the first launch on a
    stream neither route allocates device memory."""
    out_dtype = torch.float32
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    if route == "fused":
        _require_fused(device, "main_halves", out_dtype, monkeypatch)
        shape = base._split_tail_shape(
            device, base.K512_E3, base._form_ks("main_halves")
        )
        assert shape is not None
        sizes, (n, k) = base.K512_E3, shape
    else:
        sizes, (n, k) = base.K256_WAVE_SIZES, (base.K256_WAVE_SHAPE[0], 768)
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=45)
    out = torch.zeros(len(sizes), n, k, device=device)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(device)
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert launch.plan["accumulate"] == route
    torch.cuda.synchronize()
    if route == "composed":
        assert launch.add_from is not None
        assert (
            torch.cuda.memory_allocated(device) - before >= launch.add_from.numel() * 4
        )
    launch.launch()
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    for _ in range(3):
        launch.launch()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == stats


@pytest.mark.parametrize("route", ["fused", "composed"])
def test_accumulate_bumps_the_version_counter(route, monkeypatch, record_property):
    """Every accumulate launch bumps ``out._version`` once (the fused route through
    ``torch.autograd.graph.increment_version``, the composed one through ``out.add_``);
    an inference tensor is accumulated into without an error, its ``0 + dW`` judged
    against the naive BF16 tier over the draws."""
    out_dtype = torch.float32
    device = base._require_program("wgrad", out_dtype)
    if route == "fused":
        _require_fused(device, "main_halves", out_dtype, monkeypatch)
        sizes, n, k = ACC_SIZES, 256, 1024
    else:
        sizes, (n, k) = base.K256_WAVE_SIZES, (base.K256_WAVE_SHAPE[0], 768)
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=46)
    out = torch.zeros(len(sizes), n, k, device=device)
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    assert launch.plan["accumulate"] == route
    version = out._version
    launch.launch()
    launch.launch()
    assert out._version == version + 2
    with torch.inference_mode():
        frozen = torch.zeros(len(sizes), n, k, device=device)
    assert frozen.is_inference()
    inference = prepare_wgrad(g, x, offs, out=frozen, accumulate=True)

    def draw(d):
        nx, _nw, ng, _ = base._inputs(sizes, n, k, device, seed=d.seed)
        x.copy_(nx)
        g.copy_(ng)
        with torch.inference_mode():
            frozen.zero_()
        inference.launch()
        torch.cuda.synchronize()
        d.op("frozen", frozen, "wgrad", g, x, sizes)

    judge_draws(record_property, draw, seed=46)


# ---------------------------------------------------------------------------
# E. Autograd (GPU)
# ---------------------------------------------------------------------------


def _autograd_case(out_dtype, monkeypatch, form="main_halves"):
    """``(device, sizes, x0, w0, g1, g2, offs)`` of an unsplit 512-wide k tile shape in
    ``form``: its backward adds into an fp32 or a bf16 ``main_grad`` with the shipped
    accumulate build of that dtype (fused)."""
    base._require_program("fwd")
    base._require_program("dgrad")
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    _arch, route = _acc_route(device, form, out_dtype, monkeypatch)
    assert route == ("fused" if out_dtype in FUSED_DTYPES else "composed")
    shape = _shape_with_splits(device, ACC_SIZES, base._form_ks(form), split=False)
    assert shape is not None
    n, k = shape
    x0, w0, g1, offs = base._inputs(ACC_SIZES, n, k, device, seed=51)
    g2 = base._inputs(ACC_SIZES, n, k, device, seed=52)[2]
    return device, ACC_SIZES, x0, w0, g1, g2, offs


def _composed_main_grad(mg0, grads, x, offs):
    """``mg0`` plus each weight gradient of ``grads`` added in ``mg0``'s dtype (the composed
    contract: the overwrite in that dtype, then ``add_``)."""
    mg = mg0.clone()
    for g in grads:
        mg.add_(
            pkg.cake_moe_grouped_gemm_nondet_train_wgrad(
                g, x, offs, out_dtype=mg0.dtype
            )
        )
    return mg


def _fused_gemm(offs):
    return lambda a, b: pkg.cake_moe_grouped_gemm_nondet(
        a, b, offs, fuse_wgrad_accumulation=True
    )


def _run_micro_steps(fn, x0, w0, mg0, grads, ckpt, early_stop, attribute=None):
    """Micro-steps of ``fn(x, w)`` with ``w.main_grad = mg0.clone()``; returns ``(w, x
    grads per step)``."""
    w = w0.clone().requires_grad_(True)
    w.main_grad = mg0.clone()
    if attribute is not None:
        for key, value in attribute.items():
            setattr(w, key, value)
    dxs = []
    for g in grads:
        x = x0.clone().requires_grad_(True)
        with torch.utils.checkpoint.set_checkpoint_early_stop(early_stop):
            if ckpt is None:
                y = fn(x, w)
            elif ckpt == "nested":

                def inner(a, b):
                    return torch.utils.checkpoint.checkpoint(
                        fn, a, b, use_reentrant=False
                    )

                y = torch.utils.checkpoint.checkpoint(inner, x, w, use_reentrant=False)
            else:
                y = torch.utils.checkpoint.checkpoint(fn, x, w, use_reentrant=False)
            y.backward(g)
        dxs.append(x.grad)
    torch.cuda.synchronize()
    return w, dxs


@pytest.mark.parametrize(
    "early_stop", [True, False], ids=["early_stop", "no_early_stop"]
)
@pytest.mark.parametrize("ckpt", [None, "non_reentrant", "nested"])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_autograd_accumulates_into_main_grad(
    out_dtype, ckpt, early_stop, monkeypatch, record_property
):
    """Two micro-steps with ``fuse_wgrad_accumulation=True`` (plain, non-reentrant and
    nested checkpoints, early stop on and off) leave ``main_grad == mg0 + dW1 + dW2``:
    bitwise the composed adds on this unsplit shape (the fused route of either dtype;
    for a bf16 ``main_grad``, AccumulateGrad's bits), judged against the naive BF16
    tier of ``mg0 + dW1 + dW2`` over the draws; ``x.grad`` is bitwise the default
    mode's and ``w.grad`` stays None (no ``grad_added_to_main_grad``)."""
    device, sizes, x0, w0, g1, g2, offs = _autograd_case(out_dtype, monkeypatch)
    gen = torch.Generator(device=device).manual_seed(53)
    mg0 = torch.randn(w0.shape, generator=gen, device=device).to(out_dtype)
    w, dxs = _run_micro_steps(
        _fused_gemm(offs), x0, w0, mg0, (g1, g2), ckpt, early_stop
    )
    assert w.grad is None
    want = _composed_main_grad(mg0, (g1, g2), x0, offs)
    _assert_bitwise(w.main_grad, want, "main_grad")
    n, k = w0.shape[1:]

    def draw(d):
        nx, nw, ng, _ = base._inputs(sizes, n, k, device, seed=draw_seed(51, d.index))
        x0.copy_(nx)
        w0.copy_(nw)
        g1.copy_(ng)
        g2.copy_(base._inputs(sizes, n, k, device, seed=draw_seed(52, d.index))[2])
        gen_draw = torch.Generator(device=device).manual_seed(draw_seed(53, d.index))
        start = torch.randn(w0.shape, generator=gen_draw, device=device).to(out_dtype)
        got, _ = _run_micro_steps(
            _fused_gemm(offs), x0, w0, start, (g1, g2), ckpt, early_stop
        )
        dws64 = [product("wgrad", g, x0, sizes, torch.float64) for g in (g1, g2)]
        dws16 = [product("wgrad", g, x0, sizes, torch.bfloat16) for g in (g1, g2)]
        d.output(
            "main_grad",
            got.main_grad,
            oracle_sum(start, dws64),
            naive_sum(start, dws16),
        )

    # draw 0 (the last) restores the case's own inputs for the check of ``after``
    def after():
        _, default_dxs = _run_micro_steps(
            lambda a, b: pkg.cake_moe_grouped_gemm_nondet(a, b, offs),
            x0,
            w0,
            mg0,
            (g1, g2),
            ckpt,
            early_stop,
        )
        for got, expect in zip(dxs, default_dxs, strict=True):
            assert torch.equal(got, expect)

    judge_draws(record_property, draw, seed=51, then=after)


@pytest.mark.parametrize("zero_out", [False, True], ids=["empty", "zeros"])
def test_autograd_returns_megatron_placeholder(zero_out, monkeypatch):
    """With ``w.grad_added_to_main_grad``: the backward sets it, adds into ``main_grad``
    and returns a fresh gradient of ``w``'s shape and dtype (zeros under
    ``zero_out_wgrad``), which AccumulateGrad stores as ``w.grad``."""
    device, sizes, x0, w0, g1, g2, offs = _autograd_case(torch.float32, monkeypatch)
    mg0 = torch.zeros(w0.shape, device=device)
    attribute = {"grad_added_to_main_grad": False, "zero_out_wgrad": zero_out}
    w, _ = _run_micro_steps(
        _fused_gemm(offs), x0, w0, mg0, (g1,), None, True, attribute
    )
    assert w.grad_added_to_main_grad is True
    assert w.grad is not None and w.grad.shape == w0.shape and w.grad.dtype == w0.dtype
    if zero_out:
        assert int(w.grad.count_nonzero()) == 0
    _assert_bitwise(w.main_grad, _composed_main_grad(mg0, (g1,), x0, offs), "main_grad")


def test_graph_captures_the_fused_backward(monkeypatch):
    """The forward and the fused backward of ``cake_moe_grouped_gemm_nondet(...,
    fuse_wgrad_accumulation=True)`` capture into one CUDA graph (the backward binds the
    context without querying the captured stream): on an unsplit shape (one writer per
    element) ``r`` replays from ``mg0`` give bitwise ``mg0`` plus ``r`` composed adds of
    ``dW``, and ``x.grad`` holds the eager backward's bits."""
    device, _sizes, x0, w0, g1, _g2, offs = _autograd_case(torch.float32, monkeypatch)
    gen = torch.Generator(device=device).manual_seed(57)
    mg0 = torch.randn(w0.shape, generator=gen, device=device)
    w = w0.clone().requires_grad_(True)
    w.main_grad = mg0.clone()
    x = x0.clone().requires_grad_(True)
    fn = _fused_gemm(offs)
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        fn(x, w).backward(g1)  # every program loaded outside the capture
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize()
    eager_dx = x.grad.clone()
    x.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(x, w).backward(g1)
    torch.cuda.synchronize()
    assert w.grad is None
    for replays in (1, 3):
        w.main_grad.copy_(mg0)
        for _ in range(replays):
            graph.replay()
        torch.cuda.synchronize()
        want = _composed_main_grad(mg0, (g1,) * replays, x0, offs)
        _assert_bitwise(w.main_grad, want, f"{replays} replays")
        assert torch.equal(x.grad, eager_dx)


def test_autograd_flag_errors_and_side_effects(monkeypatch):
    """Missing ``main_grad`` at the forward and a wrong one at the backward raise
    ``ValueError``; ``w`` as a reentrant checkpoint's input arrives without ``main_grad``
    (``ValueError``); ``retain_graph`` twice adds twice; a frozen ``w`` leaves
    ``main_grad``; ``create_graph`` raises ``NotImplementedError``; a
    ``torch.autograd.grad`` whose ``inputs`` exclude ``w`` still adds into ``main_grad``;
    under torch's deterministic mode this unsplit (fixed-order) shape runs without an
    alert and adds the same bits."""
    device, sizes, x0, w0, g1, _g2, offs = _autograd_case(torch.float32, monkeypatch)
    gemm = _fused_gemm(offs)
    mg0 = torch.zeros(w0.shape, device=device)
    dw1 = pkg.cake_moe_grouped_gemm_nondet_train_wgrad(
        g1, x0, offs, out_dtype=torch.float32
    )

    def leaves(main_grad=True, requires_grad=True):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(requires_grad)
        if main_grad:
            w.main_grad = mg0.clone()
        return x, w

    x, w = leaves(main_grad=False)
    with pytest.raises(ValueError, match="main_grad"):
        gemm(x, w)
    x, w = leaves()
    y = gemm(x, w)
    w.main_grad = torch.zeros(1, device=device)
    with pytest.raises(ValueError, match="w.main_grad must be"):
        y.backward(g1)
    x, w = leaves()
    y = torch.utils.checkpoint.checkpoint(gemm, x, w, use_reentrant=True)
    with pytest.raises(ValueError, match="main_grad"):
        y.backward(g1)
    x, w = leaves()
    y = gemm(x, w)
    y.backward(g1, retain_graph=True)
    y.backward(g1)
    torch.cuda.synchronize()
    _assert_bitwise(w.main_grad, mg0.clone().add_(dw1).add_(dw1), "retain_graph")
    x, w = leaves(requires_grad=False)
    gemm(x, w).backward(g1)
    torch.cuda.synchronize()
    assert torch.equal(w.main_grad, mg0) and x.grad is not None
    x, w = leaves()
    with pytest.raises(NotImplementedError, match="create_graph"):
        torch.autograd.grad(gemm(x, w), (x, w), g1, create_graph=True)
    x, w = leaves()
    (dx,) = torch.autograd.grad(gemm(x, w), (x,), g1)
    torch.cuda.synchronize()
    _assert_bitwise(w.main_grad, mg0.clone().add_(dw1), "autograd.grad(inputs=(x,))")
    x, w = leaves()
    y = gemm(x, w)
    with base._torch_deterministic(), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        y.backward(g1)
    torch.cuda.synchronize()
    assert [w for w in rec if w.category is UserWarning] == []
    _assert_bitwise(w.main_grad, mg0.clone().add_(dw1), "torch deterministic mode")


@pytest.mark.parametrize("form", TWIN_FORMS)
def test_autograd_fuse_never_alerts_on_a_split_tail(form, monkeypatch, record_property):
    """With ``fuse_wgrad_accumulation=True`` on a shape whose ``form`` splits its tail
    (the ordered one-launch tail, fused: not ``order_varying``), the forward and the
    backward under torch's strict and ``warn_only`` deterministic modes raise no alert
    and warn nothing, set the placeholder flag and leave ``main_grad`` and ``x.grad``
    with the bits of the run with the mode off (the stream's tail slots garbage-filled
    before every backward); that ``main_grad`` is bitwise the composed add
    (``mg0.add_(dW32)``) on the groups with rows and keeps ``mg0``'s bits on the empty
    groups; the mode-off ``main_grad`` is judged against the naive BF16 tier of
    ``mg0 + dW`` over the draws."""
    base._require_program("fwd")
    base._require_program("dgrad")
    device = base._require_program("wgrad", torch.float32)
    base._fresh_stream_workspaces(monkeypatch)
    _arch, route = _acc_route(device, form, torch.float32, monkeypatch)
    assert route == "fused", (form, route)
    case = _split_case(device, form)
    assert case is not None, f"no candidate shape splits the {form} tail"
    sizes, n, k = case
    x0, w0, g, offs = base._inputs(sizes, n, k, device, seed=58)
    gen = torch.Generator(device=device).manual_seed(59)
    mg0 = torch.randn(w0.shape, generator=gen, device=device)
    # The backward prepares this accumulate (same operands, same plan).
    planned = prepare_wgrad(g, x0, offs, out=mg0.clone(), accumulate=True)
    plan = planned.plan
    assert plan["accumulate"] == "fused" and planned.stages[0].replace("_gaddr", "") == form + ACC, plan
    assert plan["ordered_tail"] and plan["tail_splits"] > 1, plan
    assert not planned.order_varying, plan
    gemm = _fused_gemm(offs)

    def run(mode):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        w.main_grad = mg0.clone()
        w.grad_added_to_main_grad = False
        with mode, warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            y = gemm(x, w)
            base._poison_tail_sums(device)
            y.backward(g)
        torch.cuda.synchronize()
        alerts = [r for r in rec if r.category is UserWarning]
        assert alerts == [], [str(r.message) for r in alerts]
        assert w.grad_added_to_main_grad is True and w.grad is not None
        return w.main_grad, x.grad

    want = run(contextlib.nullcontext())
    for warn_only in (False, True):
        main_grad, dx = run(_deterministic_mode(warn_only))
        base._assert_same_bits(main_grad, want[0], f"main_grad warn_only={warn_only}")
        base._assert_same_bits(dx, want[1], f"x.grad warn_only={warn_only}")
    rows = torch.tensor([r > 0 for r in sizes], device=device)
    composed = _composed_main_grad(mg0, (g,), x0, offs)
    base._assert_same_bits(
        want[0][rows], composed[rows], "main_grad vs the composed add"
    )
    for group, count in enumerate(sizes):
        if not count:
            assert torch.equal(_bits(want[0][group]), _bits(mg0[group])), group

    def draw(d):
        nx, nw, ng, _ = base._inputs(sizes, n, k, device, seed=d.seed)
        x0.copy_(nx)
        w0.copy_(nw)
        g.copy_(ng)
        gen_draw = torch.Generator(device=device).manual_seed(draw_seed(59, d.index))
        mg0.copy_(torch.randn(w0.shape, generator=gen_draw, device=device))
        start = mg0.clone()
        main_grad, _dx = run(contextlib.nullcontext())
        d.op("main_grad", main_grad, "wgrad", g, x0, sizes, start=start)

    judge_draws(record_property, draw, seed=58)


# ---------------------------------------------------------------------------
# Sanitizer runner (compute-sanitizer wraps ``python <this file> sanitize``)
# ---------------------------------------------------------------------------


def _sanitize():
    """One small accumulate launch of every accumulate build this release ships for the
    device's architecture, with an unsplit and a split tail, checked bitwise against
    ``out0.add_(dW)`` with the overwrite of the same plan in ``out``'s dtype on the groups
    with rows (the
    README numerical contract) and untouched on the empty groups; fails when such a build
    is missing or cannot load.  The launches run with no ``composed_accumulate_rules``
    and no ``det_copy_accumulate_rules`` rule, so every shipped build is launched.  Then
    one launch of the deterministic copies of every form of ``DET_COPY_FORMS`` the
    architecture serves (a rule forced for the device's SM count), unsplit and split
    (``_det_copy_case``): the unsplit one bitwise against ``out0.add_(dW)``, both an
    add of exact zeros on the empty groups (``_empty_group_add``)."""
    device = torch.device("cuda", 0)
    arch = base._arch(device)
    ran, missing = 0, []
    for out_dtype in FUSED_DTYPES:
        for form in TWIN_FORMS:
            if not _promised(arch, form, out_dtype):
                continue
            name = cake_jit.record_name(
                "wgrad", out_dtype=DTYPE_NAMES[out_dtype], tile_k=512
            )
            assert cake_jit.stage_served(name, form + ACC, arch), (form, arch)
            assert cb.acc_library_loadable(name, form + ACC, arch), (form, arch)
            for split in (False, True):
                with pytest.MonkeyPatch.context() as mp:
                    _no_rules(mp)
                    if not base._force_form(mp, form, arch):
                        continue
                    # The small groups never split a tail; the split case takes
                    # the split-tail tests' candidates.
                    if split:
                        case = _split_case(device, form)
                    else:
                        sizes = [300, 0, 1, 700]
                        shape = _shape_with_splits(
                            device, sizes, base._form_ks(form), split
                        )
                        case = None if shape is None else (sizes, *shape)
                    if case is None:
                        print(
                            f"SANITIZE skip {form} {out_dtype} split={split}: no shape"
                        )
                        missing.append((form, out_dtype, split))
                        continue
                    sizes, n, k = case
                    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=57)
                    out0 = torch.randn(len(sizes), n, k, device=device).to(out_dtype)
                    out = out0.clone()
                    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
                    assert launch.plan["accumulate"] == "fused", launch.plan
                    assert (launch.plan["tail_splits"] > 1) == split, launch.plan
                    launch.launch()
                    torch.cuda.synchronize()
                    dw = _overwrites(g, x, offs, out_dtype)[1]
                    oracle = _fused_oracle(out0, dw)
                    for group, rows in enumerate(sizes):
                        if rows:
                            _assert_bitwise(
                                out[group], oracle[group], f"sanitize {form}"
                            )
                        else:
                            assert torch.equal(_bits(out[group]), _bits(out0[group]))
                    ran += 1
                    print(
                        f"SANITIZE {arch} {form}{ACC} {out_dtype} n={n} k={k} "
                        f"splits={launch.plan['tail_splits']} ok"
                    )
    for form in DET_COPY_FORMS:
        if not cake_jit.stage_served(BF16_K512, form + COPY, arch):
            continue
        tail = _tail_route(BF16_K512, form, torch.bfloat16)
        for route, stage in ((BF16_K512, form + COPY), (tail, cb.TAIL_REDUCE_ACC)):
            assert cb.acc_library_loadable(route, stage, arch), (stage, arch)
        for split in (False, True):
            with pytest.MonkeyPatch.context() as mp:
                _no_rules(mp)
                if not base._force_form(mp, form, arch):
                    continue
                rule = {
                    "arch": arch,
                    "sm_counts": [cb.sm_count(device)],
                    "stage": form,
                    "outputs": ["bfloat16"],
                    "groups": [1, None],
                }
                mp.setitem(HOST_PLAN_CONSTANTS, "det_copy_accumulate_rules", [rule])
                case = _det_copy_case(device, form, split)
                if case is None:
                    print(f"SANITIZE skip {form}{COPY} split={split}: no shape")
                    missing.append((form + COPY, torch.bfloat16, split))
                    continue
                sizes, n, k = case
                x, _w, g, offs = base._inputs(sizes, n, k, device, seed=58)
                out0 = torch.randn(len(sizes), n, k, device=device).to(torch.bfloat16)
                out = out0.clone()
                launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
                want = (form + COPY,) + ((cb.TAIL_REDUCE_ACC,) if split else ())
                assert tuple(s.replace("_gaddr", "") for s in launch.stages) == want, (launch.stages, launch.plan)
                launch.launch()
                torch.cuda.synchronize()
                dw = _overwrites(g, x, offs, torch.bfloat16)[1]
                oracle = _fused_oracle(out0, dw)
                added = _empty_group_add(out0)
                for group, rows in enumerate(sizes):
                    if not rows:
                        assert torch.equal(_bits(out[group]), _bits(added[group]))
                    elif not split:
                        _assert_bitwise(out[group], oracle[group], f"sanitize {form}")
                ran += 1
                print(
                    f"SANITIZE {arch} {launch.stages} n={n} k={k} "
                    f"splits={launch.plan['tail_splits']} ok"
                )
    print(f"SANITIZE cases={ran} missing={len(missing)}")
    return 0 if ran and not missing else 1


# fp32 ``out`` layouts the accumulate builds cannot take and the unaligned-C builds can
# (``cb.ACC_C4_ALIGN``): (label, first element's offset into its buffer, row padding,
# expert padding), in elements.  "base4" is a dense ``out`` 4 bytes into a flat buffer (a
# ``main_grad`` viewed off a flat gradient buffer); "base12-row16" also starts each row 16
# bytes after the one before it would; "row48-expert16" starts on a 32-byte boundary with
# rows 48 bytes and experts 16 bytes longer than dense.
C4_LAYOUTS = (
    ("base4", 1, 0, 0),
    ("base12-row16", 3, 4, 0),
    ("row48-expert16", 0, 12, 4),
)
# The words around a ``C4_LAYOUTS`` view: a NaN with a payload.
C4_FILL = 0x7FA5A5A5


def _c4_out(e, n, k, device, lead, row_pad, expert_pad):
    """An fp32 ``[e, n, k]`` view ``lead`` elements into a buffer holding ``C4_FILL`` in
    every word, its rows ``k + row_pad`` and its experts ``n (k + row_pad) + expert_pad``
    elements apart; returns ``(out, buffer, view)``, ``view`` the buffer's words the view
    covers."""
    ldc = k + row_pad
    stride_e = n * ldc + expert_pad
    size = lead + e * stride_e + 8
    buffer = torch.empty(size, dtype=torch.float32, device=device)
    _bits(buffer).fill_(C4_FILL)
    view = torch.zeros(size, dtype=torch.bool, device=device)
    view.as_strided((e, n, k), (stride_e, ldc, 1), lead).fill_(True)
    return buffer.as_strided((e, n, k), (stride_e, ldc, 1), lead), buffer, view


@pytest.mark.parametrize("layout", C4_LAYOUTS, ids=[c[0] for c in C4_LAYOUTS])
@pytest.mark.parametrize("split", [False, True], ids=["unsplit", "split_tail"])
@pytest.mark.parametrize("form", TWIN_FORMS)
def test_unaligned_f32_out_fuses_with_the_composed_bits(
    form, split, layout, monkeypatch, record_property
):
    """An fp32 ``out`` off the 32-byte vectors of the accumulate builds but of
    ``cb.ACC_C4_ALIGN`` (``C4_LAYOUTS``) binds the unaligned-C build of the form
    (``stages == (form + "_acc_c4",)``) and gets the bits of the composed route: every
    repeat (reset by ``copy_``; on a split tail the stream's tail slots garbage-filled
    first, its tickets at rest after) is bitwise ``out0.add_(dW32)`` on the groups with
    rows and leaves the empty groups and every word of the buffer around the view
    untouched; two CUDA graph replays give the bits of two eager launches; judged against
    the naive BF16 tier of ``out0 + dW`` over the draws."""
    out_dtype = torch.float32
    device = base._require_program("wgrad", out_dtype)
    base._fresh_stream_workspaces(monkeypatch)
    arch = _require_fused(device, form, out_dtype, monkeypatch)
    build = form + ACC + C4
    if arch not in C4_ARCHS:
        pytest.skip(f"no unaligned-C build on {arch}: such an out composes")
    assert build in K512_C4_STAGES[arch], (form, arch)
    if not cb.acc_library_loadable(F32_K512, build, arch):
        pytest.skip(
            f"the {build} library cannot load here (not prebuilt, and the JIT shim cannot "
            "build it at its build.json min_cuda): the call composes"
        )
    if split:
        case = _split_case(device, form)
        assert case is not None, f"no candidate shape splits the {form} tail"
        sizes, n, k = case
    else:
        sizes = list(ACC_SIZES)
        shape = _shape_with_splits(device, sizes, base._form_ks(form), split=False)
        assert shape is not None, f"no candidate shape leaves the {form} tail unsplit"
        n, k = shape
    label, lead, row_pad, expert_pad = layout
    x, _w, g, offs = base._inputs(sizes, n, k, device, seed=45)
    dw32 = _overwrites(g, x, offs, out_dtype)[0]
    gen = torch.Generator(device=device).manual_seed(46)
    out0 = _out0("specials", dw32, sizes, out_dtype, gen)
    out, buffer, view = _c4_out(len(sizes), n, k, device, lead, row_pad, expert_pad)
    assert not cb._accumulate_aligned(out) and cb._accumulate_c4(out), label
    out.copy_(out0)
    around = _bits(buffer)[~view].clone()
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=True)
    plan = launch.plan
    assert plan["accumulate"] == "fused" and launch.stages == (build,), (
        launch.stages,
        plan,
    )
    assert (plan["tail_splits"] > 1) == split and plan["ordered_tail"], plan
    assert not launch.order_varying, plan
    oracle = _fused_oracle(out0, dw32)
    rows = torch.tensor([r > 0 for r in sizes], device=device)

    def check(what):
        _assert_bitwise(out[rows], oracle[rows], f"{form} {label} {what}")
        for group, count in enumerate(sizes):
            if not count:
                assert torch.equal(_bits(out[group]), _bits(out0[group])), (what, group)
        assert torch.equal(_bits(buffer)[~view], around), (
            f"{form} {label} {what}: a word around the view was written"
        )

    for repeat in range(base.REPEATS):
        out.copy_(out0)
        if split:
            assert base._poison_tail_sums(device), "no kept tail slots on this stream"
        launch.launch()
        torch.cuda.synchronize()
        check(f"repeat {repeat}")
        if split:
            base._assert_tail_at_rest(device)
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        launch.launch()  # the first launch on a stream outside the capture
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch.launch()
    out.copy_(out0)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    replayed = out.clone()
    out.copy_(out0)
    for _ in range(2):
        base._poison_tail_sums(device)
        launch.launch()
    torch.cuda.synchronize()
    base._assert_same_bits(replayed, out, f"{form} {label}: replay vs eager")
    assert torch.equal(_bits(buffer)[~view], around), "a replay wrote around the view"
    _judge_accumulate(
        record_property, launch, out, x, g, offs, sizes, seed=45, gen_seed=46
    )
    print(
        f"C4 form={form} split={split} layout={label} arch={arch} E={len(sizes)} n={n} "
        f"k={k} splits={plan['tail_splits']}"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["sanitize"]:
        sys.exit(_sanitize())
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
