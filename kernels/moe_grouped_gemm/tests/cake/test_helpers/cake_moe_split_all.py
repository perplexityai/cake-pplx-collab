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

Checks of the split-all weight gradient (``split_all_archs``, ``cake_backend.wgrad_split_all``) for the
deterministic and non-deterministic suites (both packages carry the same host plan):

* the constants: ``split_all_archs`` is :data:`SPLIT_ALL_ARCHS`, ``split_all_sm_counts`` is
  :data:`SPLIT_ALL_SMS`, ``split_all_min_rows`` is :data:`SPLIT_ALL_MIN_ROWS`, ``split_all_max_rows`` is
  :data:`SPLIT_ALL_MAX_ROWS` and
  ``split_all_tail_plan`` is :data:`SPLIT_ALL_TAIL`, and the 256-wide k
  tile's routes and their lead twins serve ``main_linef`` exactly on those architectures, after ``main``
  and right before ``tail_reduce``;
* the rule at its edges (:data:`EDGES`: the tile count against the SM pairs, the rows per group the
  cost model splits at, the fewest and the most rows of the group, one group against more, the other
  architectures,
  the 512-wide k tile) and over
  a grid of shapes, where
  the call's plan with the rule differs from its plan without it exactly where the written-out rule
  (:func:`oracle`, the units of :func:`oracle_splits`) holds; a route that serves no ``main_linef``
  keeps ``main``; at an SM count off ``split_all_sm_counts`` (:data:`OTHER_SMS`, a 216-SM
  device) no call takes the split-all launch and the call binds the plan it has without the rule;
  above ``split_all_max_rows`` (:data:`OVER_ROWS`: the calls timed slower than ``main`` and one tile a
  row past the bound) the model splits the call, yet the call binds the plan it has without the rule;
  below ``split_all_min_rows`` (:data:`UNDER_ROWS`: the calls timed slower than ``main`` and one tile a
  row below the bound) the model splits the call, yet the call binds the plan it has without the rule;
* the binding on meta tensors (a 212-SM sm_107a device): ``main_linef`` and the tail reduce on the
  route for an ``[E]`` table and on its lead twin for an ``m_indptr`` table, one cluster per SM pair,
  every tile split into the units of the split-all model, both outputs and the composed accumulate;
  with ``split_all_archs`` cleared, ``main`` on the grid capped by the tiles;
* on a GPU of a listed architecture: a call the rule names gives the bits of ``main`` on the same plan
  (``LINEF_STAGE`` set to ``main``), launch after launch, both outputs, an ``[E]`` table and an
  ``m_indptr`` table, and written in place into an ``out`` 32 bytes but not 64 bytes aligned;
* the split-all kernels write C only into an ``out`` whose base and row pitch are 32-byte aligned
  (``ACC_ALIGN``; the bf16 builds store C in 32-byte vectors): on meta tensors a row pitch 16 bytes
  past ``K`` keeps the split-all stages and plan and binds a contiguous scratch (``copy_from``; the
  fp32 accumulate stays composed); on a GPU of any architecture an ``out`` 16 bytes but not 32 bytes
  aligned (:data:`UNALIGNED`) gets, where the rule holds, the plan and the bits of the contiguous
  ``out`` through that scratch, and elsewhere the plan of the call without the rule.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.cake.test_helpers import cake_moe_device_slice as ds

#: The architectures whose 256-wide weight gradients of one group with fewer tiles than SM pairs launch
#: on every pair.
SPLIT_ALL_ARCHS = ["sm_107a"]
#: The SM counts per listed architecture of the devices the split-all launch was timed on (VR200).
SPLIT_ALL_SMS = {"sm_107a": [212]}
#: SM counts of a listed architecture off :data:`SPLIT_ALL_SMS` (a 216-SM R200): no split-all.
OTHER_SMS = (216,)
#: The most rows of the one group per listed architecture (``split_all_max_rows``): on the  # O13V(0)
#: 212-SM VR200 GPUs the launch was timed slower than ``main`` at 196607 and 262142 rows over 90  # O13V(0)
#: tiles, 524287 rows over 95 tiles (fp32 accumulate) and 1048576 rows over 99 tiles.  # O13V(0)
SPLIT_ALL_MAX_ROWS = {"sm_107a": 131071}  # O13V(0)
#: Calls of one group above :data:`SPLIT_ALL_MAX_ROWS` that the split-all model splits: (label,
#: architecture, N, K, rows, the fp32 accumulate).  Those timed slower than ``main`` and one  # O13V(0)
#: tile one row past the bound and at 262143 and 1048576 rows.  # O13V(0)
OVER_ROWS = (
    ("t90_m196607", "sm_107a", 1536, 3840, 196607, False),  # O13V(0)
    ("t90_m262142", "sm_107a", 1536, 3840, 262142, False),  # O13V(0)
    ("t90_m262144", "sm_107a", 1536, 3840, 262144, False),
    ("t95_acc_m524287", "sm_107a", 1280, 4864, 524287, True),
    ("t99_m1048576", "sm_107a", 2304, 2816, 1048576, False),
    ("t1_m131072", "sm_107a", 256, 256, 131072, False),  # O13V(0)
    ("t1_m262143", "sm_107a", 256, 256, 262143, False),
    ("t1_m1048576", "sm_107a", 256, 256, 1048576, False),
)
#: The fewest rows of the one group per listed architecture (``split_all_min_rows``): on the  # O13V(0)
#: 212-SM VR200 GPUs the launch was timed slower than ``main`` below them.  # O13V(0)
SPLIT_ALL_MIN_ROWS = {"sm_107a": 2561}  # O13V(0)
#: Calls of one group below :data:`SPLIT_ALL_MIN_ROWS` that the split-all model splits: (label,  # O13V(0)
#: architecture, N, K, rows, the fp32 accumulate).  Those timed slower than ``main`` and one tile  # O13V(0)
#: one row below the bound.  # O13V(0)
UNDER_ROWS = (  # O13V(0)
    ("t1_m1025", "sm_107a", 256, 256, 1025, False),  # O13V(0)
    ("t1_m2560", "sm_107a", 256, 256, 2560, False),  # O13V(0)
)  # O13V(0)
#: The stage of the whole-line f32 build.
LINEF = "main_linef"
#: The cost model of the split-all launch per listed architecture (``split_all_tail_plan``).
SPLIT_ALL_TAIL = {
    "sm_107a": {
        "max_splits": 16,
        "sm_clock_ghz": 1.8,
        "dram_tbps": 4.8,
        "launch_us": 2.7,
        "cycles_per_step": {256: 432, 512: 1024},
    },
}
#: The SM count of the meta device (VR200).
SMS = 212

#: The rule at its edges: (label, architecture, N, K, groups, sum_m, takes the split-all launch).  The
#: 212-SM device has 106 SM pairs; 4095 rows per group (64 k steps of the 256-wide tile, below the
#: 4096 rows of the 512-wide one) split up to 22 tiles (16 tiles into 3 units each); 3072 rows per
#: group up to 15; 1024 never.  Two or four groups of those rows over 16 tiles keep their plan.  One
#: tile splits up to :data:`SPLIT_ALL_MAX_ROWS` rows (131071) and not one row more, and from  # O13V(0)
#: :data:`SPLIT_ALL_MIN_ROWS` rows on and not one row fewer.  # O13V(0)
EDGES = (
    ("c01_n1024_k1024_e1_m4095", "sm_107a", 1024, 1024, 1, 4095, True),
    ("t22_m4095", "sm_107a", 2816, 512, 1, 4095, True),
    ("t23_m4095", "sm_107a", 5888, 256, 1, 4095, False),
    ("t15_m3072", "sm_107a", 3840, 256, 1, 3072, True),
    ("t16_m3072", "sm_107a", 1024, 1024, 1, 3072, False),
    ("t16_m1024", "sm_107a", 1024, 1024, 1, 1024, False),
    ("t1_m4095", "sm_107a", 256, 256, 1, 4095, True),
    ("t1_m131071", "sm_107a", 256, 256, 1, 131071, True),  # O13V(0)
    ("t1_m131072", "sm_107a", 256, 256, 1, 131072, False),  # O13V(0)
    ("t1_m262143", "sm_107a", 256, 256, 1, 262143, False),
    ("t1_m2560", "sm_107a", 256, 256, 1, 2560, False),  # O13V(0)
    ("t1_m2561", "sm_107a", 256, 256, 1, 2561, True),  # O13V(0)
    ("t16_e4_m15901", "sm_107a", 512, 512, 4, 15901, False),
    ("t16_e2_m8190", "sm_107a", 1024, 512, 2, 8190, False),
    ("t32_m4095", "sm_107a", 2048, 1024, 1, 4095, False),
    ("k512_m4096", "sm_107a", 1024, 1024, 1, 4096, False),
    ("c01_sm100a", "sm_100a", 1024, 1024, 1, 4095, False),
    ("c01_sm103a", "sm_103a", 1024, 1024, 1, 4095, False),
)

#: The grid: output rows N, columns K, groups and rows per group.
GRID_N = (256, 512, 1024, 2048, 3328)
GRID_K = (256, 512, 768, 1024, 2048)
GRID_GROUPS = (1, 2, 4)
GRID_ROWS = (1, 1024, 2048, 3072, 4095, 4096, 8191)

#: The GPU cases: (group sizes, N, K), one group each.  4095 rows over 16 tiles (the VR200 rows of
#: N = K = 1024), over 1 tile and 3072 rows over 15 tiles.
GPU_CASES = (([4095], 1024, 1024), ([4095], 256, 256), ([3072], 3840, 256))

#: The ``out`` layouts 16 bytes but not 32 bytes aligned: (label, bytes of the base past a 32-byte
#: boundary, bytes of the row pitch past ``K``).
UNALIGNED = (("off16", 16, 0), ("pitch16", 0, 16), ("pad16", 16, 16))


def oracle_splits(
    P: ds.Package,
    arch: str,
    n: int,
    k: int,
    groups: int,
    sum_m: int,
    sms: int,
    out_dtype: str = "bfloat16",
    output: str | None = None,
) -> int:
    """The rule written out: the units per tile of the split-all launch, 1 where the call does not
    take it.  A listed architecture at a listed SM count (:data:`SPLIT_ALL_SMS`), one group of at least
    :data:`SPLIT_ALL_MIN_ROWS` and at most :data:`SPLIT_ALL_MAX_ROWS` rows, the 256-wide k tile
    (``select_wgrad_tile`` with the
    preparation's values: ``out_dtype``, ``output``, ``"accumulate"`` for an accumulate, else
    ``out_dtype``, and ``sms``), fewer tiles than SM pairs and the split-all model (:data:`SPLIT_ALL_TAIL`)
    splitting every tile of the grid of every pair: the fewest units of the least time."""
    c = P.constants
    if arch not in SPLIT_ALL_ARCHS or sms not in SPLIT_ALL_SMS[arch] or groups != 1:
        return 1
    if sum_m > SPLIT_ALL_MAX_ROWS[arch] or sum_m < SPLIT_ALL_MIN_ROWS[arch]:  # O13V(0)
        return 1
    tile_k = P.cb.select_wgrad_tile(
        k,
        arch,
        sum_m,
        groups,
        c,
        n=n,
        out_dtype=out_dtype,
        output=output or out_dtype,
        sm_count=sms,
    )
    if tile_k != 256:
        return 1
    tiles = groups * (n // 256) * (k // 256)
    pairs = sms // 2
    if not 0 < tiles < pairs:
        return 1
    tail = SPLIT_ALL_TAIL[arch]
    kb = max(1, math.ceil(sum_m / groups / int(c["block_k"])))
    cyc = int(tail["cycles_per_step"][256])
    clock = float(tail["sm_clock_ghz"]) * 1e3
    best, units = kb * cyc / clock, 1
    for s in range(2, int(tail["max_splits"]) + 1):
        t = math.ceil(tiles * s / pairs) * math.ceil(kb / s) * cyc / clock
        t += 2 * tiles * s * 256 * 256 * 4 / (float(tail["dram_tbps"]) * 1e6)
        t += float(tail["launch_us"])
        if t < best:
            best, units = t, s
    return units


def oracle(
    P: ds.Package,
    arch: str,
    n: int,
    k: int,
    groups: int,
    sum_m: int,
    sms: int,
    out_dtype: str = "bfloat16",
    output: str | None = None,
) -> bool:
    """Whether the call takes the split-all launch (:func:`oracle_splits` above 1)."""
    return oracle_splits(P, arch, n, k, groups, sum_m, sms, out_dtype, output) > 1


def _rule(
    P: ds.Package,
    arch: str,
    n: int,
    k: int,
    groups: int,
    sum_m: int,
    out_dtype,
    constants=None,
    sms: int = SMS,
) -> bool:
    c = P.constants if constants is None else constants
    dtype = P.dtype_name(out_dtype)
    tile_k = P.cb.select_wgrad_tile(
        k, arch, sum_m, groups, c, n=n, out_dtype=dtype, output=dtype, sm_count=sms
    )
    name = P.jit.record_name("wgrad", out_dtype=dtype, tile_k=tile_k)
    stage, _wave = P.cb.select_wgrad_stage(
        name, k, tile_k, arch, c, sum_m=sum_m, num_groups=groups, n=n
    )
    return P.cb.wgrad_split_all(
        name, n, k, tile_k, stage, arch, sms, c, sum_m=sum_m, num_groups=groups
    )


def check_constants(P: ds.Package) -> None:
    """``split_all_archs`` is the measured list, ``split_all_sm_counts`` its devices' SM counts,
    ``split_all_min_rows`` and ``split_all_max_rows`` the fewest and the most rows of its group and
    ``split_all_tail_plan`` the fitted model
    (``tail_plan`` elsewhere), and the 256-wide k tile's routes
    (and their lead twins) serve ``main_linef`` exactly on its architectures, after ``main`` and right
    before ``tail_reduce``, with ``main``'s specializations."""
    c = P.constants
    assert c["split_all_archs"] == SPLIT_ALL_ARCHS
    assert c["split_all_sm_counts"] == SPLIT_ALL_SMS
    assert c["split_all_max_rows"] == SPLIT_ALL_MAX_ROWS
    assert c["split_all_min_rows"] == SPLIT_ALL_MIN_ROWS  # O13V(0)
    assert c["split_all_tail_plan"] == SPLIT_ALL_TAIL
    for arch in ("sm_100a", "sm_103a", "sm_107a"):
        want = SPLIT_ALL_TAIL.get(arch, c["tail_plan"])
        assert P.cb.split_all_tail(arch, c) == want, arch
    assert P.cb.LINEF_STAGE == LINEF
    checked = 0
    for dtype in ("bfloat16", "float32"):
        name = P.jit.record_name("wgrad", out_dtype=dtype, tile_k=256)
        for route in (name, P.jit.lead_route(name)):
            for arch in P.jit.ROUTES[name]["arches"]:
                served = P.jit.stage_served(route, LINEF, arch)
                assert served == (arch in SPLIT_ALL_ARCHS), (route, arch)
            stages = P.jit.ROUTES[route]["stages"]
            names = [stage["name"] for stage in stages]
            if LINEF in names:
                at = names.index(LINEF)
                assert names[at + 1] == "tail_reduce", (route, names)
                assert names.index("main") < at, (route, names)
                mains = [s for s in stages if s["name"] == "main"]
                assert stages[at]["specializations"] == mains[0]["specializations"], (
                    route
                )
                checked += 1
    assert checked == 4, checked
    for name, route in P.jit.ROUTES.items():
        if route["op"] != "wgrad" or name.endswith(
            ("_k256", "_k256" + P.jit.LEAD_SUFFIX)
        ):
            continue
        assert LINEF not in [stage["name"] for stage in route["stages"]], name


def check_edge(P: ds.Package, case) -> None:
    """One :data:`EDGES` case: the rule and the oracle agree with the table, both outputs."""
    label, arch, n, k, groups, sum_m, want = case
    for out_dtype in (torch.bfloat16, torch.float32):
        dtype = P.dtype_name(out_dtype)
        assert oracle(P, arch, n, k, groups, sum_m, SMS, dtype) == want, (
            label,
            out_dtype,
        )
        assert _rule(P, arch, n, k, groups, sum_m, out_dtype) == want, (
            label,
            out_dtype,
        )


def check_grid(P: ds.Package, arch: str) -> None:
    """Over the grid: the rule holds exactly where the oracle does (both outputs); on a listed
    architecture it holds somewhere, elsewhere nowhere."""
    hits = 0
    for n in GRID_N:
        for k in GRID_K:
            for groups in GRID_GROUPS:
                for rows in GRID_ROWS:
                    sum_m = rows * groups
                    for out_dtype in (torch.bfloat16, torch.float32):
                        dtype = P.dtype_name(out_dtype)
                        want = oracle(P, arch, n, k, groups, sum_m, SMS, dtype)
                        got = _rule(P, arch, n, k, groups, sum_m, out_dtype)
                        assert got == want, (arch, n, k, groups, rows, out_dtype)
                        hits += want
    assert (hits > 0) == (arch in SPLIT_ALL_ARCHS), (arch, hits)


def check_sm_counts(monkeypatch, P: ds.Package) -> None:
    """At an SM count of a listed architecture off ``split_all_sm_counts`` (:data:`OTHER_SMS`): no
    :data:`EDGES` case that takes the split-all launch on the 212-SM device takes it there (the rule
    and the oracle agree), and on meta tensors the call (an ``[E]`` table, both outputs) binds no
    ``main_linef``, with the stages and the plan of the call with ``split_all_archs`` cleared."""
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    checked = 0
    for label, arch, n, k, groups, sum_m, want in EDGES:
        if not want:
            continue
        g = torch.empty(sum_m, n, dtype=bf16, device=meta)
        x = torch.empty(sum_m, k, dtype=bf16, device=meta)
        table = torch.empty(groups, dtype=torch.int32, device=meta)
        for sms in OTHER_SMS:
            for out_dtype in (bf16, torch.float32):
                dtype = P.dtype_name(out_dtype)
                assert not oracle(P, arch, n, k, groups, sum_m, sms, dtype), (
                    label,
                    sms,
                )
                assert not _rule(P, arch, n, k, groups, sum_m, out_dtype, sms=sms), (
                    label,
                    sms,
                    out_dtype,
                )
                got = {}
                for on in (True, False):
                    with monkeypatch.context() as scope:
                        if not on:
                            scope.setitem(P.constants, "split_all_archs", [])
                        ds.fake_device(scope, P, arch, sms)
                        out = torch.empty(groups, n, k, dtype=out_dtype, device=meta)
                        with ds.quiet():
                            got[on] = P.prepare["wgrad"](g, x, table, out=out)
                what = (label, sms, out_dtype, got[True].stages, got[True].plan)
                assert LINEF not in got[True].stages, what
                assert got[True].stages == got[False].stages, what
                assert got[True].plan == got[False].plan, (what, got[False].plan)
                checked += 1
    assert checked, "no split-all case"


def check_max_rows(monkeypatch, P: ds.Package) -> None:
    """Above ``split_all_max_rows`` (:data:`OVER_ROWS`): with the bound lifted to the call's rows the
    rule holds (the split-all model splits the call), and with the bound the rule and the oracle do not,
    and on meta tensors (a 212-SM device, an ``[E]`` table; both outputs, or the fp32 accumulate where it
    was timed) the call binds no ``main_linef``, with the stages and the plan of the call with
    ``split_all_archs`` cleared."""
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    checked = 0
    for label, arch, n, k, sum_m, acc in OVER_ROWS:
        assert sum_m > SPLIT_ALL_MAX_ROWS[arch], label
        g = torch.empty(sum_m, n, dtype=bf16, device=meta)
        x = torch.empty(sum_m, k, dtype=bf16, device=meta)
        table = torch.empty(1, dtype=torch.int32, device=meta)
        cases = (
            ((torch.float32, True),) if acc else ((bf16, False), (torch.float32, False))
        )
        for out_dtype, accumulate in cases:
            dtype = P.dtype_name(out_dtype)
            with monkeypatch.context() as scope:
                scope.setitem(P.constants, "split_all_max_rows", {arch: sum_m})
                assert _rule(P, arch, n, k, 1, sum_m, out_dtype), (label, out_dtype)
            assert not _rule(P, arch, n, k, 1, sum_m, out_dtype), (label, out_dtype)
            assert not oracle(P, arch, n, k, 1, sum_m, SMS, dtype), (label, out_dtype)
            got = {}
            for on in (True, False):
                with monkeypatch.context() as scope:
                    if not on:
                        scope.setitem(P.constants, "split_all_archs", [])
                    ds.fake_device(scope, P, arch, SMS)
                    out = torch.empty(1, n, k, dtype=out_dtype, device=meta)
                    with ds.quiet():
                        got[on] = P.prepare["wgrad"](
                            g, x, table, out=out, accumulate=accumulate
                        )
            what = (label, out_dtype, accumulate, got[True].stages, got[True].plan)
            assert LINEF not in got[True].stages, what
            assert got[True].stages == got[False].stages, what
            assert got[True].plan == got[False].plan, (what, got[False].plan)
            checked += 1
    assert checked == 15, checked  # O13V(0)


def check_min_rows(monkeypatch, P: ds.Package) -> None:  # O13V(0): the whole function
    """Below ``split_all_min_rows`` (:data:`UNDER_ROWS`): with the bound lowered to the call's rows
    the rule holds (the split-all model splits the call), and with the bound the rule and the oracle
    do not, and on meta tensors (a 212-SM device, an ``[E]`` table; both outputs, or the fp32
    accumulate) the call binds no ``main_linef``, with the stages and the plan of the call with
    ``split_all_archs`` cleared."""
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    checked = 0
    for label, arch, n, k, sum_m, acc in UNDER_ROWS:
        assert sum_m < SPLIT_ALL_MIN_ROWS[arch], label
        g = torch.empty(sum_m, n, dtype=bf16, device=meta)
        x = torch.empty(sum_m, k, dtype=bf16, device=meta)
        table = torch.empty(1, dtype=torch.int32, device=meta)
        cases = (
            ((torch.float32, True),) if acc else ((bf16, False), (torch.float32, False))
        )
        for out_dtype, accumulate in cases:
            dtype = P.dtype_name(out_dtype)
            with monkeypatch.context() as scope:
                scope.setitem(P.constants, "split_all_min_rows", {arch: sum_m})
                assert _rule(P, arch, n, k, 1, sum_m, out_dtype), (label, out_dtype)
            assert not _rule(P, arch, n, k, 1, sum_m, out_dtype), (label, out_dtype)
            assert not oracle(P, arch, n, k, 1, sum_m, SMS, dtype), (label, out_dtype)
            got = {}
            for on in (True, False):
                with monkeypatch.context() as scope:
                    if not on:
                        scope.setitem(P.constants, "split_all_archs", [])
                    ds.fake_device(scope, P, arch, SMS)
                    out = torch.empty(1, n, k, dtype=out_dtype, device=meta)
                    with ds.quiet():
                        got[on] = P.prepare["wgrad"](
                            g, x, table, out=out, accumulate=accumulate
                        )
            what = (label, out_dtype, accumulate, got[True].stages, got[True].plan)
            assert LINEF not in got[True].stages, what
            assert got[True].stages == got[False].stages, what
            assert got[True].plan == got[False].plan, (what, got[False].plan)
            checked += 1
    assert checked == 4, checked


def check_unserved(monkeypatch, P: ds.Package) -> None:
    """Where the route serves no ``main_linef``, no call takes the split-all launch."""
    monkeypatch.setattr(
        P.cb,
        "stage_served",
        lambda name, stage, arch, _real=P.cb.stage_served: (
            stage != LINEF and _real(name, stage, arch)
        ),
    )
    checked = 0
    for label, arch, n, k, groups, sum_m, want in EDGES:
        if want:
            assert not _rule(P, arch, n, k, groups, sum_m, torch.bfloat16), label
            checked += 1
    assert checked


def check_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors (a 212-SM sm_107a device): each :data:`EDGES` case that takes the split-all
    launch binds ``main_linef`` and the tail reduce on the route for an ``[E]`` table and on its lead
    twin for an ``m_indptr`` table, one cluster per SM pair, every tile in the tail and split; an
    overwrite of both outputs and the composed fp32 accumulate.  With ``split_all_archs`` cleared the
    same call binds ``main`` on the grid capped by its tiles, and the tail is not split."""
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    c = P.constants
    checked = 0
    for label, arch, n, k, groups, sum_m, want in EDGES:
        if not want:
            continue
        tiles = groups * (n // 256) * (k // 256)
        for on in (True, False):
            with monkeypatch.context() as scope:
                if not on:
                    scope.setitem(c, "split_all_archs", [])
                ds.fake_device(scope, P, arch, SMS)
                binds = ds.record_binds(scope, P)
                g = torch.empty(sum_m, n, dtype=bf16, device=meta)
                x = torch.empty(sum_m, k, dtype=bf16, device=meta)
                for out_dtype, accumulate in (
                    (bf16, False),
                    (torch.float32, False),
                    (torch.float32, True),
                ):
                    for lead in (False, True):
                        binds.clear()
                        entries = groups + 1 if lead else groups
                        table = torch.empty(entries, dtype=torch.int32, device=meta)
                        out = torch.empty(groups, n, k, dtype=out_dtype, device=meta)
                        kwargs = {"num_groups": groups} if lead else {}
                        with ds.quiet():
                            launch = P.prepare["wgrad"](
                                g, x, table, out=out, accumulate=accumulate, **kwargs
                            )
                        name = P.jit.record_name(
                            "wgrad", out_dtype=P.dtype_name(out_dtype), tile_k=256
                        )
                        route = P.jit.lead_route(name) if lead else name
                        what = (
                            label,
                            on,
                            out_dtype,
                            accumulate,
                            lead,
                            launch.stages,
                            launch.plan,
                        )
                        assert binds and all(b == route for b, _, _ in binds), what
                        plan = launch.plan
                        if on:
                            assert launch.stages == (LINEF, "tail_reduce"), what
                            assert (
                                plan["grid"] == [SMS // 2 * 2, 1, 1]
                                and plan["clusters"] == SMS // 2
                            ), what
                            units = oracle_splits(
                                P,
                                arch,
                                n,
                                k,
                                groups,
                                sum_m,
                                SMS,
                                P.dtype_name(out_dtype),
                                "accumulate" if accumulate else None,
                            )
                            assert units > 1 and plan["num_tail"] == tiles, what
                            assert plan["tail_splits"] == units, what
                        else:
                            assert launch.stages[0] == "main", what
                            assert (
                                plan["grid"] == [tiles * 2, 1, 1]
                                and plan["num_tail"] == 0
                            ), what
                            assert plan["tail_splits"] == 1, what
                        if accumulate:
                            assert plan["accumulate"] == "composed", what
                        checked += 1
    assert checked, "no split-all case"


def check_bits(P: ds.Package, out_dtype: torch.dtype) -> None:
    """GPU: each :data:`GPU_CASES` call takes the split-all launch on a listed architecture and gives
    the bits of ``main`` on the same plan (``LINEF_STAGE`` set to ``main``), launch after launch, for an
    ``[E]`` table and an ``m_indptr`` table, and into an ``out`` 32 bytes but not 64 bytes aligned with
    a row pitch 32 bytes past K (the alignment its kernels write), written in place."""
    device = ds.require(P, "wgrad", out_dtype=out_dtype)
    arch = ds.arch_of(P, device)
    sms = P.cb.sm_count(device)
    listed = P.constants["split_all_sm_counts"].get(arch, ())
    if arch not in P.constants["split_all_archs"] or sms not in listed:
        pytest.skip(f"no split-all weight gradient on {sms}-SM {arch}")
    checked = 0
    for sizes, n, k in GPU_CASES:
        groups, sum_m = len(sizes), sum(sizes)
        if not oracle(P, arch, n, k, groups, sum_m, sms, P.dtype_name(out_dtype)):
            continue
        gen = torch.Generator(device="cpu").manual_seed(n + k + sum_m)
        g = torch.randn(sum_m, n, generator=gen).to(device, torch.bfloat16)
        x = (torch.randn(sum_m, k, generator=gen) / math.sqrt(k)).to(
            device, torch.bfloat16
        )
        ends = (
            torch.tensor(sizes, dtype=torch.int32)
            .cumsum(0, dtype=torch.int32)
            .to(device)
        )
        indptr = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), ends])
        for table, kwargs in ((ends, {}), (indptr, {"num_groups": groups})):
            launch = P.prepare["wgrad"](g, x, table, out_dtype=out_dtype, **kwargs)
            what = f"{arch} {sizes} {n} {k} {out_dtype} {kwargs} {launch.stages} {launch.plan}"
            assert launch.stages == (LINEF, "tail_reduce"), what
            first = launch.launch().clone()
            again = launch.launch().clone()
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(P.cb, "LINEF_STAGE", "main")
                ref = P.prepare["wgrad"](g, x, table, out_dtype=out_dtype, **kwargs)
            assert ref.stages == ("main", "tail_reduce") and ref.plan == launch.plan, (
                what,
                ref.stages,
            )
            ref.launch()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(first, ref.out, what)
            ds.assert_same_bits(again, ref.out, what + " again")
            # An ``out`` 32 bytes but not 64 bytes aligned (the alignment the split-all kernels write), with a
            # row pitch 32 bytes past K: written in place (no scratch copy), the same bits, the padding never
            # written.
            step = 32 // torch.empty((), dtype=out_dtype).element_size()
            size = groups * n * (k + step)
            flat = torch.full(
                (size + 2 * step,), float("nan"), dtype=out_dtype, device=device
            )
            rows = flat[step : step + size].view(groups, n, k + step)
            padded = P.prepare["wgrad"](g, x, table, out=rows[:, :, :k], **kwargs)
            assert (
                padded.stages == (LINEF, "tail_reduce") and padded.copy_from is None
            ), (what, padded.stages)
            padded.launch()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(rows[:, :, :k].contiguous(), ref.out, what + " padded")
            assert bool(torch.isnan(rows[:, :, k:]).all()) and bool(
                torch.isnan(flat[:step]).all()
            ), what
            assert bool(torch.isnan(flat[step + size :]).all()), what
            checked += 1
    assert checked, "no GPU case takes the split-all launch"


def _gpu_operands(sizes, n: int, k: int, device: torch.device):
    """The seeded operands and the ``[E]`` group ends of a :data:`GPU_CASES` call."""
    sum_m = sum(sizes)
    gen = torch.Generator(device="cpu").manual_seed(n + k + sum_m)
    g = torch.randn(sum_m, n, generator=gen).to(device, torch.bfloat16)
    x = (torch.randn(sum_m, k, generator=gen) / math.sqrt(k)).to(device, torch.bfloat16)
    ends = (
        torch.tensor(sizes, dtype=torch.int32).cumsum(0, dtype=torch.int32).to(device)
    )
    return g, x, ends


def _unaligned_out(groups: int, n: int, k: int, out_dtype, device, base: int, pad: int):
    """A NaN-filled buffer, the offset and the span of its ``[groups, n, k + pad]`` rows, whose base is
    ``base`` bytes past the buffer's (allocator-aligned) start, and the rows; the ``out`` is the rows'
    first ``k`` columns."""
    size = torch.empty((), dtype=out_dtype).element_size()
    off, padk = base // size, pad // size
    span = groups * n * (k + padk)
    flat = torch.full(
        (off + span + 32 // size,), float("nan"), dtype=out_dtype, device=device
    )
    return flat, off, span, flat[off : off + span].view(groups, n, k + padk)


def check_unaligned_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors (a 212-SM sm_107a device): each :data:`EDGES` case that takes the split-all
    launch, into an ``out`` whose row pitch is 16 bytes past ``K`` (not a multiple of 32 bytes), keeps the
    stages and the plan of the same call into a row pitch 32 bytes past ``K`` (``main_linef`` and the tail
    reduce): an overwrite of either output binds a contiguous scratch (``copy_from``) where the aligned
    ``out`` binds none, and the fp32 accumulate stays composed."""
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    checked = 0
    for label, arch, n, k, groups, sum_m, want in EDGES:
        if not want:
            continue
        g = torch.empty(sum_m, n, dtype=bf16, device=meta)
        x = torch.empty(sum_m, k, dtype=bf16, device=meta)
        table = torch.empty(groups, dtype=torch.int32, device=meta)
        for out_dtype, accumulate in (
            (bf16, False),
            (torch.float32, False),
            (torch.float32, True),
        ):
            size = torch.empty((), dtype=out_dtype).element_size()
            got = {}
            with monkeypatch.context() as scope:
                ds.fake_device(scope, P, arch, SMS)
                for pad in (16, 32):
                    rows = torch.empty(
                        groups, n, k + pad // size, dtype=out_dtype, device=meta
                    )
                    with ds.quiet():
                        got[pad] = P.prepare["wgrad"](
                            g, x, table, out=rows[:, :, :k], accumulate=accumulate
                        )
            off, wide = got[16], got[32]
            what = (label, out_dtype, accumulate, off.stages, off.plan)
            assert off.stages == (LINEF, "tail_reduce") == wide.stages, (
                what,
                wide.stages,
            )
            assert off.plan == wide.plan, (what, wide.plan)
            assert wide.copy_from is None, what
            if accumulate:
                assert off.plan["accumulate"] == "composed" and off.copy_from is None, (
                    what
                )
            else:
                assert off.copy_from is not None, what
            checked += 1
    assert checked, "no split-all case"


def check_unaligned(P: ds.Package, out_dtype: torch.dtype) -> None:
    """GPU, any architecture: each :data:`GPU_CASES` call into an ``out`` 16 bytes but not 32 bytes
    aligned (:data:`UNALIGNED`: the base, the row pitch or both).  Where the rule holds (a listed
    architecture and SM count): the split-all stages and the plan of the contiguous ``out``, written
    into a contiguous scratch (``copy_from``) and copied, with the contiguous ``out``'s bits, launch after
    launch, and
    nothing outside the view written.  Elsewhere: the stages and the plan of the call without the rule
    (``split_all_archs`` cleared), never ``main_linef``; an fp32 ``out`` launched with that call's bits, a
    bf16 one prepared only (on those plans the bf16 builds store C in 32-byte vectors)."""
    device = ds.require(P, "wgrad", out_dtype=out_dtype)
    arch = ds.arch_of(P, device)
    sms = P.cb.sm_count(device)
    checked = 0
    for sizes, n, k in GPU_CASES:
        groups, sum_m = len(sizes), sum(sizes)
        split = arch in P.constants["split_all_archs"] and oracle(
            P, arch, n, k, groups, sum_m, sms, P.dtype_name(out_dtype)
        )
        g, x, ends = _gpu_operands(sizes, n, k, device)
        for label, base, pad in UNALIGNED:
            flat, off, span, rows = _unaligned_out(
                groups, n, k, out_dtype, device, base, pad
            )
            out = rows[:, :, :k]
            assert out.data_ptr() % 32 or out.stride(1) * out.element_size() % 32, label
            launch = P.prepare["wgrad"](g, x, ends, out=out)
            what = f"{arch} {sizes} {n} {k} {out_dtype} {label} {launch.stages} {launch.plan}"
            if split:
                ref = P.prepare["wgrad"](g, x, ends, out_dtype=out_dtype)
                assert launch.stages == (LINEF, "tail_reduce") == ref.stages, what
                assert launch.plan == ref.plan and launch.copy_from is not None, what
                ref_out = ref.out
            else:
                _ref_flat, _off, _span, ref_rows = _unaligned_out(
                    groups, n, k, out_dtype, device, base, pad
                )
                with pytest.MonkeyPatch.context() as mp:
                    mp.setitem(P.constants, "split_all_archs", [])
                    ref = P.prepare["wgrad"](g, x, ends, out=ref_rows[:, :, :k])
                assert LINEF not in launch.stages, what
                assert launch.stages == ref.stages and launch.plan == ref.plan, what
                ref_out = ref_rows[:, :, :k]
            if split or out_dtype == torch.float32:
                ref.launch()
                launch.launch()
                torch.cuda.synchronize(device)
                first = out.clone()
                ds.assert_same_bits(first, ref_out, what)
                launch.launch()
                torch.cuda.synchronize(device)
                ds.assert_same_bits(out, first, what + " again")
                assert bool(torch.isnan(flat[:off]).all()), what
                assert bool(torch.isnan(flat[off + span :]).all()), what
                assert bool(torch.isnan(rows[:, :, k:]).all()), what
            checked += 1
    assert checked == len(GPU_CASES) * len(UNALIGNED), checked
