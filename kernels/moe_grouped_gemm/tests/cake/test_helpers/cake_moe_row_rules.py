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

Checks of two forward / data-gradient stage rules, shared by the deterministic and the
non-deterministic suites (both packages carry the same host plan):

* the 2 / 2 head / tail twin of the domain-scheduled wide tile (``main_wide_ts22``,
  ``cake_backend.wide_ts22``): the constants equal the measured regions and envelope below
  (:data:`TS22_REGIONS`, :data:`TS22_ENVELOPE`), the rule at the edges of each region and of the
  envelope (:data:`TS22_EDGES`), the envelope's one-launch bound at a row-padded ``out``
  (:data:`TS22_PITCH_EDGES`: a call whose span at its row stride passes ``int32_elems`` launches in
  row chunks of the stage it takes without the rule, its dense twin takes ``main_wide_ts22``), over
  a grid of shapes the rule changes only the calls inside a region (to ``main_wide_ts22``), and a
  call the rule names binds the stage on the route and on its lead twin (meta tensors; the stage is
  a stand-in on a registry rendered without it, ``cake_moe_device_slice.ensure_ts22_registry``); on
  a GPU the twin gives the bits of the stage the call takes without the rule;
* the sm_107a data-gradient evict-first band (``dgrad_evict_first_band``,
  ``cake_backend.dgrad_evict_first``): the constants, the band's edges (:data:`BAND_EDGES`), and
  over a grid of shapes the band changes only sm_107a data gradients inside it, from ``main_wide``
  to ``main_wide_ef``;
* the reduction floor of the wide programs (``wide_min_reduction``,
  ``cake_backend.wide_takes_reduction``): the constants (:data:`FLOOR`), and for each wide stage
  forced on each architecture and op the stage a reduction just at and below its floor takes
  (:data:`FLOOR_REDUCTIONS`): the stage at or above the floor, ``main`` below it;
* the short-reduction bands (``wide_main_bands``, ``cake_backend.wide_main_band``): the constants
  equal the measured bands (:data:`MAIN_BANDS`), the bands at their edges (:data:`MAIN_BAND_EDGES`),
  over a grid of shapes the bands change only the calls inside them (from their wide stage to
  ``main`` with the 256-column tile), a call in a band binds ``main`` on the route and on its lead
  twin, in row chunks too (meta tensors); on a GPU a call in a band gives the bits of the wide stage
  it takes without the bands.
"""

from __future__ import annotations

import pytest
import torch

from tests.cake.test_helpers import cake_moe_device_slice as ds

ROW_OPS = ("fwd", "dgrad")
TS22 = ds.TS22_STAGE

#: The ``main_wide_ts22`` regions: per architecture and op, rectangles ``[min reduction, max
#: reduction, min output width, max output width]`` (the reduction is the forward ``K`` and the
#: data-gradient ``N``; the output width the forward ``N`` and the data-gradient ``K``).
TS22_REGIONS = {
    "sm_103a": {"dgrad": [[1024, 2048, 1024, 2048]]},
}
#: The ops of :data:`ROW_OPS` a region names on some architecture (the GPU check of the twin's
#: bits runs only for these).
TS22_OPS = tuple(
    op for op in ROW_OPS if any(op in rules for rules in TS22_REGIONS.values())
)
#: The envelope of every region: group counts, rows per group (``sum_m // E``), the most
#: output elements (``sum_m`` times the output width) and one launch (``sum_m`` times the row
#: stride of ``out`` at most 2^31 - 1, ``int32_elems``: no row chunks).
TS22_ENVELOPE = {
    "groups": [4, 64],
    "rows_per_group": [1024, 65536],
    "max_out_elems": 2**31 - 1,
    "one_launch": True,
}

#: The rule at its edges: (label, architecture, op, reduction, output width, groups, sum_m,
#: takes ``main_wide_ts22``).  Each bound just inside and one step past it: a reduction by one
#: 64-column k step, a width by one 512-column tile, groups by one, rows by one group's worth
#: (``sum_m // E`` by one) and the output span by one row.
TS22_EDGES = (
    # sm_103a data gradient: reductions 1024 to 2048 with widths 1024 to 2048.
    ("d103_r1024_w1024", "sm_103a", "dgrad", 1024, 1024, 8, 65536, True),
    ("d103_r2048_w2048", "sm_103a", "dgrad", 2048, 2048, 8, 65536, True),
    ("d103_r1024_w512", "sm_103a", "dgrad", 1024, 512, 8, 65536, False),
    ("d103_r1024_w2560", "sm_103a", "dgrad", 1024, 2560, 8, 65536, False),
    ("d103_r960_w1536", "sm_103a", "dgrad", 960, 1536, 8, 65536, False),
    ("d103_r2112_w1536", "sm_103a", "dgrad", 2112, 1536, 8, 65536, False),
    ("d103_r1024_w4096", "sm_103a", "dgrad", 1024, 4096, 8, 65536, False),
    # No rule: sm_100a (both ops), the sm_103a forward pass and sm_107a.
    ("f100_r1024_w4096", "sm_100a", "fwd", 1024, 4096, 8, 65536, False),
    ("f100_r1536_w3072", "sm_100a", "fwd", 1536, 3072, 8, 65536, False),
    ("d100_r1024_w1024", "sm_100a", "dgrad", 1024, 1024, 8, 65536, False),
    ("d100_r1024_w7168", "sm_100a", "dgrad", 1024, 7168, 8, 65536, False),
    ("d100_r1536_w4096", "sm_100a", "dgrad", 1536, 4096, 8, 65536, False),
    ("d100_r2048_w2048", "sm_100a", "dgrad", 2048, 2048, 8, 65536, False),
    ("f103_r1024_w1024", "sm_103a", "fwd", 1024, 1024, 8, 65536, False),
    ("f103_r1024_w4096", "sm_103a", "fwd", 1024, 4096, 8, 65536, False),
    ("f107_r1024_w4096", "sm_107a", "fwd", 1024, 4096, 8, 65536, False),
    ("d107_r1024_w4096", "sm_107a", "dgrad", 1024, 4096, 8, 65536, False),
    ("d107_r1024_w2048", "sm_107a", "dgrad", 1024, 2048, 8, 65536, False),
    # The envelope: 4 to 64 groups ...
    ("d103_e3", "sm_103a", "dgrad", 1024, 2048, 3, 3072, False),
    ("d103_e4", "sm_103a", "dgrad", 1024, 2048, 4, 4096, True),
    ("d103_e64", "sm_103a", "dgrad", 1024, 2048, 64, 65536, True),
    ("d103_e65", "sm_103a", "dgrad", 1024, 2048, 65, 66560, False),
    # ... 1024 to 65536 rows per group (sum_m // E) ...
    ("d103_rpg1023", "sm_103a", "dgrad", 1024, 2048, 8, 8191, False),
    ("d103_rpg1024", "sm_103a", "dgrad", 1024, 2048, 8, 8192, True),
    ("d103_rpg65536", "sm_103a", "dgrad", 2048, 1024, 16, 1048576, True),
    ("d103_rpg65537", "sm_103a", "dgrad", 2048, 1024, 16, 1048592, False),
    # ... and at most 2^31 - 1 output elements (no row chunks).
    ("d103_span_in", "sm_103a", "dgrad", 2048, 2048, 64, 1048575, True),
    ("d103_span_past", "sm_103a", "dgrad", 2048, 2048, 64, 1048576, False),
)

#: The one-launch bound at a row-padded ``out``: (label, architecture, op, reduction, output
#: width, groups, sum_m, padding of each row of ``out``, takes ``main_wide_ts22``).  Every case has
#: at most 2^31 - 1 output elements and lies inside a region and the other envelope bounds; its
#: span at the row stride (width plus padding) is at most 2^31 - 1 where it takes the twin and
#: one row past it (row chunks) where it does not, and each case past it has a dense twin (no
#: padding, one launch).
TS22_PITCH_EDGES = (
    ("d103_pad64_fits", "sm_103a", "dgrad", 2048, 2048, 64, 1016800, 64, True),
    ("d103_pad64_chunks", "sm_103a", "dgrad", 2048, 2048, 64, 1016801, 64, False),
    ("d103_pad64_dense", "sm_103a", "dgrad", 2048, 2048, 64, 1016801, 0, True),
    ("d103_pad4096_fits", "sm_103a", "dgrad", 2048, 2048, 64, 349525, 4096, True),
    ("d103_pad4096_chunks", "sm_103a", "dgrad", 2048, 2048, 64, 349526, 4096, False),
    ("d103_pad4096_dense", "sm_103a", "dgrad", 2048, 2048, 64, 349526, 0, True),
)

#: The sm_107a data-gradient evict-first band.
BAND = {
    "sm_107a": {
        "min_rows": 5120,
        "max_rows": 16383,
        "min_n": 1536,
        "max_n": 4096,
        "min_k": 4096,
        "max_k": 7168,
        "min_groups": 8,
        "max_groups": 64,
    },
}

#: ``dgrad_evict_first`` on sm_107a at the band's edges: (label, rows per group, N, K, groups,
#: holds).  ``N`` None leaves the band out.  At 16384 rows per group and more the 0.3.5 rule
#: (``dgrad_evict_first_min_rows``, ``dgrad_evict_first_min_k``) holds whatever N and the group
#: count.
BAND_EDGES = (
    ("in", 8192, 2048, 4096, 32, True),
    ("rows_below", 5119, 2048, 4096, 32, False),
    ("rows_low", 5120, 2048, 4096, 32, True),
    ("rows_high", 16383, 2048, 4096, 32, True),
    ("rows_rule", 16384, 2048, 4096, 32, True),
    ("rows_rule_k_past", 16384, 2048, 7680, 32, True),
    ("rows_rule_n_past", 16384, 4608, 4096, 4, True),
    ("n_below", 8192, 1535, 4096, 32, False),
    ("n_low", 8192, 1536, 4096, 32, True),
    ("n_high", 8192, 4096, 4096, 32, True),
    ("n_above", 8192, 4097, 4096, 32, False),
    ("k_below", 8192, 2048, 4095, 32, False),
    ("k_low", 8192, 2048, 4096, 32, True),
    ("k_high", 8192, 2048, 7168, 32, True),
    ("k_above", 8192, 2048, 7169, 32, False),
    ("e7", 8192, 2048, 4096, 7, False),
    ("e8", 8192, 2048, 4096, 8, True),
    ("e64", 8192, 2048, 4096, 64, True),
    ("e65", 8192, 2048, 4096, 65, False),
    ("n_none", 8192, None, 4096, 32, False),
)

#: The grid of the "changes only its region" checks: output widths, reductions, groups and rows
#: per group, each on both sides of the bounds above.
GRID_WIDTHS = (512, 1024, 1536, 2048, 2560, 3072, 4096, 4608, 6144, 7168, 7680, 8192)
GRID_REDUCTIONS = (448, 512, 960, 1024, 1088, 1536, 2048, 2112, 3072, 4096, 4608)
GRID_GROUPS = (3, 4, 7, 8, 32, 64, 65)
GRID_ROWS = (1023, 1024, 4096, 5119, 5120, 8192, 16383, 16384, 65536, 65537)


def _dims(op: str, red: int, width: int) -> tuple[int, int]:
    """``(N, K)`` of ``w [E, N, K]`` for ``op`` with reduction ``red`` and output width ``width``."""
    return (width, red) if op == "fwd" else (red, width)


def _in_regions(arch: str, op: str, red: int, width: int) -> bool:
    return any(
        lo <= red <= hi and w_lo <= width <= w_hi
        for lo, hi, w_lo, w_hi in TS22_REGIONS.get(arch, {}).get(op, ())
    )


def _ts22_oracle(
    arch: str,
    op: str,
    red: int,
    width: int,
    groups: int,
    sum_m: int,
    ldc: int | None = None,
) -> bool:
    """The measured rule, written out from :data:`TS22_REGIONS` and :data:`TS22_ENVELOPE`
    (``ldc`` the row stride of ``out``; None for a dense ``out``)."""
    g_lo, g_hi = TS22_ENVELOPE["groups"]
    r_lo, r_hi = TS22_ENVELOPE["rows_per_group"]
    pitch = width if ldc is None else ldc
    return (
        _in_regions(arch, op, red, width)
        and g_lo <= groups <= g_hi
        and r_lo <= sum_m // groups <= r_hi
        and sum_m * width <= TS22_ENVELOPE["max_out_elems"]
        and sum_m * pitch <= 2**31 - 1
    )


def _band_oracle(arch: str, rows: int, n, k: int, groups: int) -> bool:
    band = BAND.get(arch)
    return (
        band is not None
        and n is not None
        and band["min_rows"] <= rows <= band["max_rows"]
        and band["min_n"] <= n <= band["max_n"]
        and band["min_k"] <= k <= band["max_k"]
        and band["min_groups"] <= groups <= band["max_groups"]
    )


def _stage(
    P: ds.Package, op: str, arch: str, red: int, width: int, groups: int, sum_m: int, c
):
    n, k = _dims(op, red, width)
    return P.cb.select_row_stage(
        P.jit.record_name(op), op, n, k, arch, c, sum_m=sum_m, num_groups=groups
    )


# ---------------------------------------------------------------------------
# main_wide_ts22
# ---------------------------------------------------------------------------


def check_ts22_constants(P: ds.Package) -> None:
    """The constants are the measured regions and envelope; the regions name only architectures
    and ops with a wide tile, and every rectangle's ends are ordered."""
    c = P.constants
    assert c["wide_ts22_regions"] == TS22_REGIONS
    assert c["wide_ts22_envelope"] == TS22_ENVELOPE
    for arch, ops in c["wide_ts22_regions"].items():
        for op, rects in ops.items():
            assert op in ROW_OPS and arch in c[f"wide_{op}_archs"], (arch, op)
            for lo, hi, w_lo, w_hi in rects:
                assert 0 < lo <= hi and 0 < w_lo <= w_hi, (arch, op, lo, hi, w_lo, w_hi)
    assert TS22_ENVELOPE["max_out_elems"] == int(c["int32_elems"])


def check_ts22_edge(monkeypatch, P: ds.Package, case) -> None:
    """One :data:`TS22_EDGES` case: ``wide_ts22`` and the oracle agree with the table, and with the
    stage served (stand-in where the registry has none) the call takes ``main_wide_ts22`` with the
    wide tile exactly where the rule holds, else the stage it takes without the rule."""
    label, arch, op, red, width, groups, sum_m, want = case
    c = P.constants
    n, k = _dims(op, red, width)
    assert P.cb.wide_ts22(op, n, k, arch, sum_m, groups, c) == want, label
    assert _ts22_oracle(arch, op, red, width, groups, sum_m) == want, label
    ds.ensure_ts22_registry(monkeypatch, P)
    plain = dict(c, wide_ts22_regions={})
    got = _stage(P, op, arch, red, width, groups, sum_m, c)
    base = _stage(P, op, arch, red, width, groups, sum_m, plain)
    assert got == ((TS22, int(c["wide_block_n"])) if want else base), (label, got, base)
    assert base[0] != TS22, (label, base)


def check_ts22_pitch_edge(monkeypatch, P: ds.Package, case) -> None:
    """One :data:`TS22_PITCH_EDGES` case: the call has at most 2^31 - 1 output elements, and
    ``row_chunked`` holds exactly where its span at the row stride passes 2^31 - 1, where
    ``wide_ts22`` and the oracle do not hold; with the stage served, ``select_row_stage`` at
    that row stride gives ``main_wide_ts22`` with the wide tile exactly where the rule holds, else
    the stage without the rule; on meta tensors (``out`` with the row padding) the call binds
    ``main_wide_ts22`` in one launch where the rule holds, else row chunks of the stage without
    the rule, for an ``[E]`` table on the route and an ``m_indptr`` on its lead twin."""
    label, arch, op, red, width, groups, sum_m, pad, want = case
    c = P.constants
    n, k = _dims(op, red, width)
    ldc = width + pad
    span = 2**31 - 1
    assert sum_m * width <= TS22_ENVELOPE["max_out_elems"], label
    assert want == (sum_m * ldc <= span), label
    assert P.cb.row_chunked(sum_m, ldc, c) == (sum_m * ldc > span), label
    assert P.cb.wide_ts22(op, n, k, arch, sum_m, groups, c, ldc=ldc) == want, label
    assert _ts22_oracle(arch, op, red, width, groups, sum_m, ldc) == want, label
    ds.ensure_lead_registry(monkeypatch, P)
    ds.ensure_ts22_registry(monkeypatch, P)
    plain = dict(c, wide_ts22_regions={})
    name = P.jit.record_name(op)
    got, base = (
        P.cb.select_row_stage(
            name, op, n, k, arch, consts, sum_m=sum_m, num_groups=groups, ldc=ldc
        )
        for consts in (c, plain)
    )
    assert base[0] != TS22, (label, base)
    assert got == ((TS22, int(c["wide_block_n"])) if want else base), (label, got)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    with monkeypatch.context() as scope:
        ds.fake_device(scope, P, arch, 148 if arch == "sm_100a" else 152)
        binds = ds.record_binds(scope, P)
        a = torch.empty(sum_m, k if op == "fwd" else n, dtype=bf16, device=meta)
        w = torch.empty(groups, n, k, dtype=bf16, device=meta)
        out = torch.empty(sum_m, ldc, dtype=bf16, device=meta)[:, :width]
        for lead in (False, True):
            binds.clear()
            entries = groups + 1 if lead else groups
            table = torch.empty(entries, dtype=torch.int32, device=meta)
            launch = P.prepare[op](a, w, table, out=out)
            route = P.jit.lead_route(name) if lead else name
            what = (label, lead, launch.stages, launch.plan["launches"])
            assert binds and all(bound == route for bound, _, _ in binds), what
            if want:
                assert launch.stages == (TS22,), what
                assert launch.plan["launches"] == 1, what
            else:
                chunks = int(launch.plan["launches"])
                assert chunks > 1 and launch.stages == (base[0],) * chunks, what


def check_ts22_grid(monkeypatch, P: ds.Package, arch: str) -> None:
    """Over the grid (:data:`GRID_WIDTHS` x :data:`GRID_REDUCTIONS` x :data:`GRID_GROUPS` x
    :data:`GRID_ROWS`, both ops), with the stage served: a call's stage with the rule differs from
    its stage without it exactly where the oracle holds, and there it is ``main_wide_ts22`` with
    the wide tile; sm_100a, the sm_103a forward pass and sm_107a never change."""
    ds.ensure_ts22_registry(monkeypatch, P)
    c = P.constants
    plain = dict(c, wide_ts22_regions={})
    changed = {op: 0 for op in ROW_OPS}
    for op in ROW_OPS:
        for width in GRID_WIDTHS:
            for red in GRID_REDUCTIONS:
                for groups in GRID_GROUPS:
                    for rows in GRID_ROWS:
                        sum_m = rows * groups
                        got = _stage(P, op, arch, red, width, groups, sum_m, c)
                        base = _stage(P, op, arch, red, width, groups, sum_m, plain)
                        want = _ts22_oracle(arch, op, red, width, groups, sum_m)
                        what = (op, arch, red, width, groups, rows, got, base)
                        if want:
                            assert got == (TS22, int(c["wide_block_n"])), what
                            assert base[0] != TS22, what
                            changed[op] += 1
                        else:
                            assert got == base, what
    expect = {op: op in TS22_REGIONS.get(arch, {}) for op in ROW_OPS}
    assert {op: n > 0 for op, n in changed.items()} == expect, (arch, changed)


def check_ts22_unserved(monkeypatch, P: ds.Package) -> None:
    """Where the route serves no ``main_wide_ts22`` stage, a call the rule names takes the stage it
    takes without the rule."""
    c = P.constants
    plain = dict(c, wide_ts22_regions={})
    monkeypatch.setattr(
        P.cb,
        "stage_served",
        lambda name, stage, arch, _real=P.cb.stage_served: (
            stage != TS22 and _real(name, stage, arch)
        ),
    )
    for label, arch, op, red, width, groups, sum_m, want in TS22_EDGES:
        if want:
            got = _stage(P, op, arch, red, width, groups, sum_m, c)
            assert got == _stage(P, op, arch, red, width, groups, sum_m, plain), label


def check_ts22_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors with the stage served: a data gradient inside the region binds
    ``main_wide_ts22`` on the route for an ``[E]`` table and on its lead twin for an
    ``m_indptr`` table, with the plan of the wide tile; the same call over 2^31 elements or more
    launches row chunks of the stage it takes without the rule."""
    ds.ensure_lead_registry(monkeypatch, P)
    ds.ensure_ts22_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    cases = (("sm_103a", "dgrad", 1024, 2048),)
    for arch, op, red, width in cases:
        n, k = _dims(op, red, width)
        for rows in (65536, 2**31 // width):
            groups = 64
            wide = rows * width > TS22_ENVELOPE["max_out_elems"]
            with monkeypatch.context() as scope:
                ds.fake_device(scope, P, arch, 148 if arch == "sm_100a" else 152)
                binds = ds.record_binds(scope, P)
                a = torch.empty(rows, k if op == "fwd" else n, dtype=bf16, device=meta)
                w = torch.empty(groups, n, k, dtype=bf16, device=meta)
                for lead in (False, True):
                    binds.clear()
                    entries = groups + 1 if lead else groups
                    table = torch.empty(entries, dtype=torch.int32, device=meta)
                    launch = P.prepare[op](a, w, table)
                    what = (arch, op, rows, lead, launch.stages)
                    name = P.jit.record_name(op)
                    route = P.jit.lead_route(name) if lead else name
                    assert binds and all(bound == route for bound, _, _ in binds), what
                    if wide:
                        assert (
                            launch.plan["launches"] > 1 and TS22 not in launch.stages
                        ), what
                    else:
                        assert launch.stages == (TS22,), what
                        assert launch.plan["tile_n"] == int(
                            P.constants["wide_block_n"]
                        ), what


def check_ts22_bits(P: ds.Package, op: str) -> None:
    """GPU: a call inside a ``main_wide_ts22`` region of the device's architecture takes the stage
    and gives the bits of the same call with the rule cleared (the stage it takes without the
    rule), for an ``[E]`` table and an ``m_indptr`` slice; ragged groups with an empty one."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    rects = TS22_REGIONS.get(arch, {}).get(op)
    if not rects:
        pytest.skip(f"no main_wide_ts22 rule for {op} on {arch}")
    if not P.jit.stage_served(P.jit.select_module(op, arch), TS22, arch):
        pytest.skip(f"the {op} route serves no {TS22} stage on {arch}")
    red, _hi, width, _w_hi = rects[0]
    n, k = _dims(op, red, width)
    sizes = [3000, 0, 1025, 4100, 2048, 1777, 5003, 2440]
    rows = sum(sizes)
    gen = torch.Generator(device="cpu").manual_seed(22)
    a = torch.randn(rows, k if op == "fwd" else n, generator=gen).to(
        device, torch.bfloat16
    )
    w = (torch.randn(len(sizes), n, k, generator=gen) / 16).to(device, torch.bfloat16)
    ends = (
        torch.tensor(sizes, dtype=torch.int32).cumsum(0, dtype=torch.int32).to(device)
    )
    indptr = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), ends])
    c = P.constants
    for table in (ends, indptr):
        launch = P.prepare[op](a, w, table)
        assert launch.stages == (TS22,), launch.stages
        launch.launch()
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(c, "wide_ts22_regions", {})
            ref = P.prepare[op](a, w, table)
        assert ref.stages[0] != TS22, ref.stages
        ref.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(
            launch.out, ref.out, f"{op} {arch} {launch.stages} {ref.stages}"
        )


# ---------------------------------------------------------------------------
# The sm_107a data-gradient evict-first band
# ---------------------------------------------------------------------------


def check_band_constants(P: ds.Package) -> None:
    """The band constants are the measured band, listed only for architectures of
    ``dgrad_evict_first_archs``, and the band ends just below ``dgrad_evict_first_min_rows``."""
    c = P.constants
    assert c["dgrad_evict_first_band"] == BAND
    for arch, band in c["dgrad_evict_first_band"].items():
        assert arch in c["dgrad_evict_first_archs"], arch
        assert band["max_rows"] + 1 == int(c["dgrad_evict_first_min_rows"][arch]), arch
        assert band["min_k"] >= int(c["dgrad_evict_first_min_k"]), arch


def check_band_edge(P: ds.Package, case) -> None:
    """One :data:`BAND_EDGES` case on sm_107a; on sm_100a and sm_103a the band changes nothing."""
    label, rows, n, k, groups, want = case
    c = P.constants
    sum_m = rows * groups
    assert P.cb.dgrad_evict_first(k, "sm_107a", sum_m, groups, c, n=n) == want, label
    plain = dict(c, dgrad_evict_first_band={})
    for arch in ("sm_100a", "sm_103a"):
        got = P.cb.dgrad_evict_first(k, arch, sum_m, groups, c, n=n)
        assert got == P.cb.dgrad_evict_first(k, arch, sum_m, groups, plain, n=n), (
            label,
            arch,
        )


def check_band_grid(P: ds.Package, arch: str) -> None:
    """Over the grid, a data gradient's stage with the band differs from its stage without it
    exactly on sm_107a where the band's oracle holds and the 0.3.5 rule does not, from
    ``main_wide`` to ``main_wide_ef``; forward passes never change."""
    c = P.constants
    plain = dict(c, dgrad_evict_first_band={})
    changed = 0
    for op in ROW_OPS:
        for width in GRID_WIDTHS:
            for red in GRID_REDUCTIONS:
                for groups in GRID_GROUPS:
                    for rows in GRID_ROWS:
                        sum_m = rows * groups
                        got = _stage(P, op, arch, red, width, groups, sum_m, c)
                        base = _stage(P, op, arch, red, width, groups, sum_m, plain)
                        n, k = _dims(op, red, width)
                        old = P.cb.dgrad_evict_first(k, arch, sum_m, groups, plain, n=n)
                        want = (
                            op == "dgrad"
                            and width % int(c["wide_block_n"]) == 0
                            and not old
                            and _band_oracle(arch, rows, n, k, groups)
                        )
                        what = (op, arch, red, width, groups, rows, got, base)
                        if want and base[0] == "main_wide":
                            assert got == ("main_wide_ef", base[1]), what
                            changed += 1
                        else:
                            assert got == base, what
    assert (changed > 0) == (arch in BAND), (arch, changed)


# ---------------------------------------------------------------------------
# Reduction floor of the wide programs
# ---------------------------------------------------------------------------

# The fewest k steps of 64 each wide program takes: its head and tail steps around the release of
# the accumulator's halves (4 + 3, 3 + 3 for main_wide_ts33, 2 + 2 for main_wide_ts22 and the
# sm_107a main_wide_ef), as reductions.
FLOOR = {
    "sm_100a": {"main_wide": 448, "main_wide_ef": 448, "main_wide_ts22": 256},
    "sm_103a": {
        "main_wide": 448,
        "main_wide_ef": 448,
        "main_wide_ts33": 384,
        "main_wide_ts22": 256,
    },
    "sm_107a": {"main_wide": 448, "main_wide_ef": 256},
}
# Reductions at, between and below the floors (multiples of 64, as N of a data gradient must be).
FLOOR_REDUCTIONS = (64, 128, 192, 256, 320, 384, 448, 512)

FLOOR_FORMS = ("main_wide", "main_wide_ef", "main_wide_ts33", TS22)


def check_floor_constants(P: ds.Package) -> None:
    """The floors are the values above."""
    assert P.constants["wide_min_reduction"] == FLOOR


def _floor_want(form: str, red: int, floor: int | None) -> str:
    return form if floor is None or red >= floor else "main"


def check_floor(monkeypatch, P: ds.Package, op: str, arch: str) -> None:
    """With each wide stage forced (``cake_moe_device_slice.force_row_form``) and served (a
    ``main_wide_ts22`` stand-in where the registry has none), a call of each
    :data:`FLOOR_REDUCTIONS` reduction (8 groups of 4096 rows, 4096 output columns) takes the stage
    at or above its floor, else ``main`` with the 256-column tile."""
    c = P.constants
    name = P.jit.record_name(op)
    wide_n, block_n = int(c["wide_block_n"]), int(c["block_n"])
    checked = 0
    for stand_in in (False, True):
        with monkeypatch.context() as scope:
            if stand_in:
                ds.ensure_ts22_registry(scope, P)
            for form in FLOOR_FORMS:
                with scope.context() as mp:
                    if not ds.force_row_form(mp, P, op, form, arch):
                        continue
                    if not P.jit.stage_served(name, form, arch):
                        continue
                    for red in FLOOR_REDUCTIONS:
                        got = _stage(P, op, arch, red, 4096, 8, 8 * 4096, c)
                        want = _floor_want(form, red, FLOOR[arch].get(form))
                        tile = block_n if want == "main" else wide_n
                        assert got == (want, tile), (op, arch, form, red, stand_in, got)
                        checked += 1
    assert checked, (op, arch)


# ---------------------------------------------------------------------------
# Short-reduction bands (main in place of the wide stage)
# ---------------------------------------------------------------------------

#: The short-reduction bands: per architecture and op, the bands whose calls take the 256-column tile
#: (``main``) in place of their wide stage: reductions (the forward ``K``, the data-gradient ``N``)
#: from ``min_reduction`` to ``max_reduction`` and, where named, at most ``max_rows_per_group`` rows
#: per group (``sum_m // E``), every end included.
MAIN_BANDS = {
    "sm_100a": {
        "fwd": [
            {"min_reduction": 448, "max_reduction": 512},
            {
                "min_reduction": 1024,
                "max_reduction": 1024,
                "max_rows_per_group": 1024,
            },
        ],
        "dgrad": [{"min_reduction": 448, "max_reduction": 512}],
    },
}

#: The bands at their edges: (label, architecture, op, reduction, output width, groups, sum_m, takes
#: ``main`` by a band).  A reduction by one 64-column k step past each end, rows per group by one past
#: the bound, and the other architectures.
MAIN_BAND_EDGES = (
    ("d100_r448", "sm_100a", "dgrad", 448, 4096, 8, 65536, True),
    ("d100_r512", "sm_100a", "dgrad", 512, 4096, 8, 65536, True),
    ("d100_r576", "sm_100a", "dgrad", 576, 4096, 8, 65536, False),
    ("d100_r384", "sm_100a", "dgrad", 384, 4096, 8, 65536, False),
    ("d100_r512_w512", "sm_100a", "dgrad", 512, 512, 8, 65536, True),
    ("d100_r448_e64_rpg1", "sm_100a", "dgrad", 448, 8192, 64, 64, True),
    ("d100_r512_e2_rpg131072", "sm_100a", "dgrad", 512, 8192, 2, 262144, True),
    ("d100_r1024_rpg512", "sm_100a", "dgrad", 1024, 4096, 64, 32768, False),
    ("f100_r448", "sm_100a", "fwd", 448, 4096, 8, 65536, True),
    ("f100_r512", "sm_100a", "fwd", 512, 4096, 8, 65536, True),
    ("f100_r576", "sm_100a", "fwd", 576, 4096, 8, 65536, False),
    ("f100_r1024_rpg512", "sm_100a", "fwd", 1024, 4096, 64, 32768, True),
    ("f100_r1024_rpg1024", "sm_100a", "fwd", 1024, 4096, 64, 65536, True),
    ("f100_r1024_rpg1025", "sm_100a", "fwd", 1024, 4096, 64, 65600, False),
    ("f100_r960_rpg512", "sm_100a", "fwd", 960, 4096, 64, 32768, False),
    ("f100_r1088_rpg512", "sm_100a", "fwd", 1088, 4096, 64, 32768, False),
    ("f103_r448", "sm_103a", "fwd", 448, 4096, 8, 65536, False),
    ("d103_r512", "sm_103a", "dgrad", 512, 4096, 8, 65536, False),
    ("f103_r1024_rpg512", "sm_103a", "fwd", 1024, 4096, 64, 32768, False),
    ("f107_r512", "sm_107a", "fwd", 512, 4096, 8, 65536, False),
    ("d107_r448", "sm_107a", "dgrad", 448, 4096, 8, 65536, False),
    ("f107_r1024_rpg512", "sm_107a", "fwd", 1024, 4096, 64, 32768, False),
)


def _main_band_oracle(arch: str, op: str, red: int, groups: int, sum_m: int) -> bool:
    """The measured bands, written out from :data:`MAIN_BANDS`."""
    rows = sum_m // groups
    return any(
        band["min_reduction"] <= red <= band["max_reduction"]
        and rows <= band.get("max_rows_per_group", rows)
        for band in MAIN_BANDS.get(arch, {}).get(op, ())
    )


def check_main_band_constants(P: ds.Package) -> None:
    """The constants are the measured bands, named only for architectures and ops with a wide tile,
    each with ordered reductions that the wide stages' floor admits."""
    c = P.constants
    assert c["wide_main_bands"] == MAIN_BANDS
    for arch, ops in c["wide_main_bands"].items():
        for op, bands in ops.items():
            assert op in ROW_OPS and arch in c[f"wide_{op}_archs"], (arch, op)
            for band in bands:
                lo, hi = band["min_reduction"], band["max_reduction"]
                assert 0 < lo <= hi, (arch, op, band)
                assert lo >= FLOOR[arch]["main_wide"], (arch, op, band)
                assert band.get("max_rows_per_group", 1) > 0, (arch, op, band)


def check_main_band_edge(P: ds.Package, case) -> None:
    """One :data:`MAIN_BAND_EDGES` case: ``wide_main_band`` and the oracle agree with the table; the
    call takes ``main`` with the 256-column tile where a band holds (its stage without the bands is a
    wide stage), else the stage it takes without the bands."""
    label, arch, op, red, width, groups, sum_m, want = case
    c = P.constants
    n, k = _dims(op, red, width)
    assert P.cb.wide_main_band(op, n, k, arch, sum_m, groups, c) == want, label
    assert _main_band_oracle(arch, op, red, groups, sum_m) == want, label
    plain = dict(c, wide_main_bands={})
    got = _stage(P, op, arch, red, width, groups, sum_m, c)
    base = _stage(P, op, arch, red, width, groups, sum_m, plain)
    if want:
        assert got == ("main", int(c["block_n"])), (label, got)
        assert base[0] != "main" and base[1] == int(c["wide_block_n"]), (label, base)
    else:
        assert got == base, (label, got, base)


def check_main_band_grid(P: ds.Package, arch: str) -> None:
    """Over the grid (:data:`GRID_WIDTHS` x :data:`GRID_REDUCTIONS` x :data:`GRID_GROUPS` x
    :data:`GRID_ROWS`, both ops): a call's stage with the bands differs from its stage without them
    exactly where the oracle holds and the call takes a wide stage without them, and there it is
    ``main`` with the 256-column tile; an architecture without bands never changes."""
    c = P.constants
    plain = dict(c, wide_main_bands={})
    changed = {op: 0 for op in ROW_OPS}
    for op in ROW_OPS:
        for width in GRID_WIDTHS:
            for red in GRID_REDUCTIONS:
                for groups in GRID_GROUPS:
                    for rows in GRID_ROWS:
                        sum_m = rows * groups
                        got = _stage(P, op, arch, red, width, groups, sum_m, c)
                        base = _stage(P, op, arch, red, width, groups, sum_m, plain)
                        want = base[1] == int(c["wide_block_n"]) and _main_band_oracle(
                            arch, op, red, groups, sum_m
                        )
                        what = (op, arch, red, width, groups, rows, got, base)
                        if want:
                            assert got == ("main", int(c["block_n"])), what
                            changed[op] += 1
                        else:
                            assert got == base, what
    expect = {op: op in MAIN_BANDS.get(arch, {}) for op in ROW_OPS}
    assert {op: n > 0 for op, n in changed.items()} == expect, (arch, changed)


def check_main_band_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors: a call at each end of each band binds ``main`` with the 256-column tile on the
    route for an ``[E]`` table and on its lead twin for an ``m_indptr`` table, in one launch and, over
    2^31 output elements, in row chunks of ``main``; with the bands cleared the same call takes the
    wide tile."""
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    c = P.constants
    block_n, wide_n = int(c["block_n"]), int(c["wide_block_n"])
    width = 4096
    checked = 0
    for arch, ops in MAIN_BANDS.items():
        for op, bands in ops.items():
            name = P.jit.record_name(op)
            for band in bands:
                for red in sorted({band["min_reduction"], band["max_reduction"]}):
                    n, k = _dims(op, red, width)
                    rpg = band.get("max_rows_per_group", 4096)
                    # one launch, then past 2^31 output elements (row chunks)
                    for groups, rows in ((8, 8 * rpg), (512, 512 * min(rpg, 1024))):
                        chunked = rows * width > int(c["int32_elems"])
                        for bands_on in (True, False):
                            with monkeypatch.context() as scope:
                                if not bands_on:
                                    scope.setitem(c, "wide_main_bands", {})
                                ds.fake_device(scope, P, arch, 148)
                                binds = ds.record_binds(scope, P)
                                cols = k if op == "fwd" else n
                                a = torch.empty(rows, cols, dtype=bf16, device=meta)
                                w = torch.empty(groups, n, k, dtype=bf16, device=meta)
                                for lead in (False, True):
                                    binds.clear()
                                    entries = groups + 1 if lead else groups
                                    table = torch.empty(
                                        entries, dtype=torch.int32, device=meta
                                    )
                                    launch = P.prepare[op](a, w, table)
                                    route = P.jit.lead_route(name) if lead else name
                                    what = (arch, op, red, rows, groups, lead, bands_on)
                                    what += (launch.stages, launch.plan["launches"])
                                    assert binds, what
                                    assert all(b == route for b, _, _ in binds), what
                                    count = int(launch.plan["launches"])
                                    assert (count > 1) == chunked, what
                                    if bands_on:
                                        assert launch.stages == ("main",) * count, what
                                        assert launch.plan["tile_n"] == block_n, what
                                    else:
                                        assert "main" not in launch.stages, what
                                        assert launch.plan["tile_n"] == wide_n, what
                                    checked += 1
    assert checked, "no band"


def check_main_band_bits(P: ds.Package, op: str) -> None:
    """GPU: a call at each end of each band of the device's architecture takes ``main`` and gives the
    bits of the same call with the bands cleared (its wide stage), for an ``[E]`` table and an
    ``m_indptr`` slice; ragged groups with an empty one, at most 1024 rows per group."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    bands = MAIN_BANDS.get(arch, {}).get(op)
    if not bands:
        pytest.skip(f"no short-reduction band for {op} on {arch}")
    c = P.constants
    sizes = [900, 0, 1025, 700, 1300, 333, 1100, 1000]
    rows = sum(sizes)
    assert rows // len(sizes) <= 1024
    width = 2048
    checked = 0
    for band in bands:
        for red in sorted({band["min_reduction"], band["max_reduction"]}):
            n, k = _dims(op, red, width)
            gen = torch.Generator(device="cpu").manual_seed(red)
            a = torch.randn(rows, k if op == "fwd" else n, generator=gen).to(
                device, torch.bfloat16
            )
            w = (torch.randn(len(sizes), n, k, generator=gen) / 16).to(
                device, torch.bfloat16
            )
            ends = (
                torch.tensor(sizes, dtype=torch.int32)
                .cumsum(0, dtype=torch.int32)
                .to(device)
            )
            indptr = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), ends])
            for table in (ends, indptr):
                launch = P.prepare[op](a, w, table)
                assert launch.stages == ("main",), (red, launch.stages)
                launch.launch()
                with pytest.MonkeyPatch.context() as mp:
                    mp.setitem(c, "wide_main_bands", {})
                    ref = P.prepare[op](a, w, table)
                assert ref.stages[0] != "main", (red, ref.stages)
                ref.launch()
                torch.cuda.synchronize(device)
                ds.assert_same_bits(
                    launch.out,
                    ref.out,
                    f"{op} {arch} {red} {launch.stages} {ref.stages}",
                )
                checked += 1
    assert checked
