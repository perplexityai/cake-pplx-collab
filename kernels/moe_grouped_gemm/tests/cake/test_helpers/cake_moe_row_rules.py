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

Checks of the forward / data-gradient stage rules, shared by the deterministic and the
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
* the 2 / 2 head / tail twin in the boxes of ``wide_ts22_boxes`` (``cake_backend.wide_ts22_box``,
  sm_100a: ranges of the reduction, output width, group count and rows per group, ``take`` boxes
  minus ``skip`` boxes): the constants (:data:`TS22_BOXES`), the boxes at their edges
  (:data:`TS22_BOX_EDGES`; a call in a short-reduction band keeps ``main``), over a grid of shapes
  and row strides the boxes change only the calls they hold (to ``main_wide_ts22``), and such a call
  binds the stage on the route and on its lead twin in one launch, in row chunks and at a row-padded
  ``out`` (meta tensors, :data:`TS22_BOX_CALLS`); on a GPU it gives the bits of the stage the call
  takes without the boxes (:data:`TS22_BOX_BITS`; the checks of the rectangles above leave the boxes
  out);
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
  it takes without the bands (these checks leave the swapped-tail bands below out);
* the staged main bands (``staged_main_bands``, ``cake_backend.staged_main``): the constants equal
  the measured bands (:data:`STAGED_BANDS`) and the routes serve ``main_stg`` where they name it,
  the bands at their edges (:data:`STAGED_EDGES`), over a grid of shapes the bands change only the
  calls that take ``main`` in one launch inside them (to ``main_stg``), an unserved stage leaves
  ``main``, and a call in a band binds ``main_stg`` on the route and on its lead twin in one launch
  and row chunks of ``main`` past ``int32_elems`` (meta tensors); on a GPU a call in a band gives the
  bits of ``main``, launch after launch, and leaves ``sched`` at rest;
* the swapped-tail bands (``swap_tail_bands``, ``cake_backend.swapped_tails``): the constants equal
  the measured bands (:data:`SWAP_BANDS`) and the routes serve ``main_sw`` where they name it, the
  bands at their edges (:data:`SWAP_EDGES`; they replace both ``main`` and ``main_wide``), over a
  grid of shapes the bands change only the calls inside them (to ``main_sw``), an unserved stage
  leaves the stage the call takes without them, and a call in a band binds ``main_sw`` on the route
  and on its lead twin in one launch and row chunks of its stage past ``int32_elems`` (meta
  tensors); on a GPU a call in a band gives the bits of the stage it takes without the bands, on a
  second launch and from CUDA graph replays, and leaves ``sched`` at rest.
"""

from __future__ import annotations

import itertools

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
    # No rectangle: sm_100a (both ops; its rule is :data:`TS22_BOXES`), the sm_103a
    # forward pass and sm_107a.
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
#: Rows per group of the short-reduction band grid: :data:`GRID_ROWS` and the rows per group of the
#: bands that name ``max_rows_per_group`` (512) and one past them.
MAIN_BAND_GRID_ROWS = (1, 256, 512, 513, *GRID_ROWS)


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


def _regions_only(P: ds.Package) -> dict:
    """The package's constants without the boxes of ``main_wide_ts22`` (``wide_ts22_boxes``):
    the checks of the rectangles and the envelope."""
    return dict(P.constants, wide_ts22_boxes={})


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
    c = _regions_only(P)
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
                assert ds.unposted(P, launch.stages) == (TS22,), what
                assert launch.plan["launches"] == 1, what
            else:
                chunks = int(launch.plan["launches"])
                assert (
                    chunks > 1 and ds.unposted(P, launch.stages) == (base[0],) * chunks
                ), what


def check_ts22_grid(monkeypatch, P: ds.Package, arch: str) -> None:
    """Over the grid (:data:`GRID_WIDTHS` x :data:`GRID_REDUCTIONS` x :data:`GRID_GROUPS` x
    :data:`GRID_ROWS`, both ops), with the stage served: a call's stage with the rule differs from
    its stage without it exactly where the oracle holds, and there it is ``main_wide_ts22`` with
    the wide tile; sm_100a, the sm_103a forward pass and sm_107a never change."""
    ds.ensure_ts22_registry(monkeypatch, P)
    c = _regions_only(P)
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
                        assert launch.plan["launches"] > 1 and TS22 not in ds.unposted(
                            P, launch.stages
                        ), what
                    else:
                        assert ds.unposted(P, launch.stages) == (TS22,), what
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
        assert ds.unposted(P, launch.stages) == (TS22,), launch.stages
        launch.launch()
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(c, "wide_ts22_regions", {})
            ref = P.prepare[op](a, w, table)
        assert ds.unposted(P, ref.stages)[0] != TS22, ref.stages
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
    at or above its floor, else ``main`` with the 256-column tile (``main_stg`` in a staged main
    band, :func:`_main_name`)."""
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
                        if want == "main":
                            want = _main_name(P, op, arch, red, 4096, 8 * 4096)
                        assert got == (want, tile), (op, arch, form, red, stand_in, got)
                        checked += 1
    assert checked, (op, arch)


# ---------------------------------------------------------------------------
# Short-reduction bands (main in place of the wide stage)
# ---------------------------------------------------------------------------

#: The short-reduction bands: per architecture and op, the bands whose calls take the 256-column tile
#: (``main``) in place of their wide stage: reductions (the forward ``K``, the data-gradient ``N``)
#: from ``min_reduction`` to ``max_reduction``, every end included, and, where named, at most
#: ``max_rows_per_group`` rows per group (``sum_m // E``), a wide stage in ``stages`` and one launch
#: (``one_launch``: the span at the row stride of ``out`` at most ``int32_elems``).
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
    "sm_103a": {
        "fwd": [
            {"min_reduction": 384, "max_reduction": 384},
            {"min_reduction": 448, "max_reduction": 448, "stages": ["main_wide"]},
            {
                "min_reduction": 448,
                "max_reduction": 448,
                "stages": ["main_wide_ts33"],
                "one_launch": True,
            },
            {"min_reduction": 512, "max_reduction": 512},
        ],
        "dgrad": [
            {"min_reduction": 384, "max_reduction": 512},
            {"min_reduction": 768, "max_reduction": 2048, "max_rows_per_group": 512},
            {
                "min_reduction": 576,
                "max_reduction": 2560,
                "max_rows_per_group": 512,
                "one_launch": True,
            },
        ],
    },
}

#: The keys a band may have.
MAIN_BAND_KEYS = {
    "min_reduction",
    "max_reduction",
    "max_rows_per_group",
    "stages",
    "one_launch",
}

#: The SM count each architecture's binding check fakes.
MAIN_BAND_SMS = {"sm_100a": 148, "sm_103a": 152, "sm_107a": 212}

#: The bands at their edges: (label, architecture, op, reduction, output width, groups, sum_m, row
#: padding of ``out``, takes ``main`` by a band).  A reduction by one 64-column k step past each end,
#: each wide stage a band replaces (``main_wide`` and ``main_wide_ts33``; a label with ``_ts33`` /
#: ``_wide`` names the stage the call takes without the bands), one launch and row chunks (a dense
#: and a row-padded ``out``), an output width that keeps the 256-column tile, and the other
#: architectures.
MAIN_BAND_EDGES = (
    ("d100_r448", "sm_100a", "dgrad", 448, 4096, 8, 65536, 0, True),
    ("d100_r512", "sm_100a", "dgrad", 512, 4096, 8, 65536, 0, True),
    ("d100_r576", "sm_100a", "dgrad", 576, 4096, 8, 65536, 0, False),
    ("d100_r384", "sm_100a", "dgrad", 384, 4096, 8, 65536, 0, False),
    ("d100_r512_w512", "sm_100a", "dgrad", 512, 512, 8, 65536, 0, True),
    ("d100_r448_e64_rpg1", "sm_100a", "dgrad", 448, 8192, 64, 64, 0, True),
    ("d100_r512_e2_rpg131072", "sm_100a", "dgrad", 512, 8192, 2, 262144, 0, True),
    ("d100_r1024_rpg512", "sm_100a", "dgrad", 1024, 4096, 64, 32768, 0, False),
    ("f100_r448", "sm_100a", "fwd", 448, 4096, 8, 65536, 0, True),
    ("f100_r512", "sm_100a", "fwd", 512, 4096, 8, 65536, 0, True),
    ("f100_r576", "sm_100a", "fwd", 576, 4096, 8, 65536, 0, False),
    ("f100_r1024_rpg512", "sm_100a", "fwd", 1024, 4096, 64, 32768, 0, True),
    ("f100_r1024_rpg1024", "sm_100a", "fwd", 1024, 4096, 64, 65536, 0, True),
    ("f100_r1024_rpg1025", "sm_100a", "fwd", 1024, 4096, 64, 65600, 0, False),
    ("f100_r960_rpg512", "sm_100a", "fwd", 960, 4096, 64, 32768, 0, False),
    ("f100_r1088_rpg512", "sm_100a", "fwd", 1088, 4096, 64, 32768, 0, False),
    ("d103_r384_ts33", "sm_103a", "dgrad", 384, 4096, 8, 65536, 0, True),
    ("d103_r384_ts33_chunks", "sm_103a", "dgrad", 384, 4096, 8, 524288, 0, True),
    ("d103_r448_ts33", "sm_103a", "dgrad", 448, 4096, 8, 65536, 0, True),
    ("d103_r448_wide", "sm_103a", "dgrad", 448, 4096, 16, 65536, 0, True),
    ("d103_r448_wide_chunks", "sm_103a", "dgrad", 448, 2048, 8, 1048576, 0, True),
    ("d103_r512", "sm_103a", "dgrad", 512, 4096, 8, 65536, 0, True),
    ("d103_r512_ts33", "sm_103a", "dgrad", 512, 4096, 8, 65536, 0, True),
    ("d103_r512_wide_k2048", "sm_103a", "dgrad", 512, 2048, 8, 65536, 0, True),
    ("d103_r512_wide_rpg512", "sm_103a", "dgrad", 512, 4096, 128, 65536, 0, True),
    ("d103_r576", "sm_103a", "dgrad", 576, 4096, 8, 65536, 0, False),
    ("d103_r320", "sm_103a", "dgrad", 320, 4096, 8, 65536, 0, False),
    ("d103_r448_w768", "sm_103a", "dgrad", 448, 768, 8, 65536, 0, True),
    ("f103_r384_ts33", "sm_103a", "fwd", 384, 4096, 16, 65536, 0, True),
    ("f103_r384_ts33_chunks", "sm_103a", "fwd", 384, 4096, 128, 524288, 0, True),
    ("f103_r448", "sm_103a", "fwd", 448, 4096, 8, 65536, 0, True),
    ("f103_r448_ts33", "sm_103a", "fwd", 448, 4096, 16, 65536, 0, True),
    ("f103_r448_ts33_chunks", "sm_103a", "fwd", 448, 4096, 128, 524288, 0, False),
    ("f103_r448_ts33_dense", "sm_103a", "fwd", 448, 4096, 128, 524160, 0, True),
    ("f103_r448_ts33_pad64", "sm_103a", "fwd", 448, 4096, 128, 524160, 64, False),
    ("f103_r448_wide", "sm_103a", "fwd", 448, 4096, 8, 65536, 0, True),
    ("f103_r448_wide_chunks", "sm_103a", "fwd", 448, 4096, 8, 524288, 0, True),
    ("f103_r448_wide_pad64", "sm_103a", "fwd", 448, 4096, 8, 524160, 64, True),
    ("f103_r512_ts33", "sm_103a", "fwd", 512, 4096, 8, 65536, 0, True),
    ("f103_r512_ts33_chunks", "sm_103a", "fwd", 512, 4096, 8, 524288, 0, True),
    ("f103_r576", "sm_103a", "fwd", 576, 4096, 8, 65536, 0, False),
    ("f103_r320", "sm_103a", "fwd", 320, 4096, 16, 65536, 0, False),
    ("f103_r1024_rpg512", "sm_103a", "fwd", 1024, 4096, 64, 32768, 0, False),
    ("d103_r768_rpg512", "sm_103a", "dgrad", 768, 4096, 64, 32768, 0, True),
    ("d103_r2048_rpg512", "sm_103a", "dgrad", 2048, 4096, 64, 32768, 0, True),
    ("d103_r704_rpg512", "sm_103a", "dgrad", 704, 4096, 64, 32768, 0, True),
    ("d103_r2112_rpg512", "sm_103a", "dgrad", 2112, 4096, 64, 32768, 0, True),
    ("d103_r1024_rpg512", "sm_103a", "dgrad", 1024, 4096, 64, 32768, 0, True),
    ("d103_r1024_rpg513", "sm_103a", "dgrad", 1024, 4096, 64, 32832, 0, False),
    ("d103_r1536_e16_rpg256", "sm_103a", "dgrad", 1536, 2048, 16, 4096, 0, True),
    ("d103_r1024_e64_rpg1", "sm_103a", "dgrad", 1024, 4096, 64, 64, 0, True),
    ("d103_r1024_w7168_rpg512", "sm_103a", "dgrad", 1024, 7168, 64, 32768, 0, True),
    ("d103_r1024_rpg1024", "sm_103a", "dgrad", 1024, 4096, 64, 65536, 0, False),
    ("d103_r576_rpg512", "sm_103a", "dgrad", 576, 4096, 64, 32768, 0, True),
    ("d103_r2560_rpg512", "sm_103a", "dgrad", 2560, 4096, 64, 32768, 0, True),
    ("d103_r2624_rpg512", "sm_103a", "dgrad", 2624, 4096, 64, 32768, 0, False),
    ("d103_r576_rpg513", "sm_103a", "dgrad", 576, 4096, 64, 32832, 0, False),
    ("d103_r2560_rpg513", "sm_103a", "dgrad", 2560, 4096, 64, 32832, 0, False),
    ("d103_r2560_w2048_rpg512", "sm_103a", "dgrad", 2560, 2048, 64, 32768, 0, True),
    ("d103_r576_e16_rpg512", "sm_103a", "dgrad", 576, 4096, 16, 8192, 0, True),
    ("d103_r576_chunks", "sm_103a", "dgrad", 576, 4096, 1024, 524288, 0, False),
    ("d103_r704_chunks", "sm_103a", "dgrad", 704, 4096, 1024, 524288, 0, False),
    ("d103_r768_chunks", "sm_103a", "dgrad", 768, 4096, 1024, 524288, 0, True),
    ("d103_r2048_chunks", "sm_103a", "dgrad", 2048, 4096, 1024, 524288, 0, True),
    ("d103_r2112_chunks", "sm_103a", "dgrad", 2112, 4096, 1024, 524288, 0, False),
    ("d103_r2560_chunks", "sm_103a", "dgrad", 2560, 4096, 1024, 524288, 0, False),
    ("d103_r2560_dense", "sm_103a", "dgrad", 2560, 4096, 1024, 524287, 0, True),
    ("d103_r2560_pad64", "sm_103a", "dgrad", 2560, 4096, 1024, 524287, 64, False),
    ("f107_r512", "sm_107a", "fwd", 512, 4096, 8, 65536, 0, False),
    ("d107_r448", "sm_107a", "dgrad", 448, 4096, 8, 65536, 0, False),
    ("f107_r1024_rpg512", "sm_107a", "fwd", 1024, 4096, 64, 32768, 0, False),
    ("f107_r384", "sm_107a", "fwd", 384, 4096, 16, 65536, 0, False),
)

#: The reductions of the band grid: both ends of each band, a 64-column k step past them, and longer
#: reductions.
MAIN_GRID_REDUCTIONS = (
    320,
    384,
    448,
    512,
    576,
    704,
    768,
    960,
    1024,
    1088,
    1536,
    2048,
    2112,
    2560,
    2624,
)

#: The row paddings of ``out`` in the band grid: a dense and a row-padded ``out``.
MAIN_GRID_PADS = (0, 64)


def _main_band_oracle(
    arch: str, op: str, red: int, groups: int, sum_m: int, stage, chunked: bool
) -> bool:
    """The measured bands, written out from :data:`MAIN_BANDS`, for a call whose wide stage is
    ``stage`` and that launches in row chunks where ``chunked``."""
    rows = sum_m // groups
    return any(
        band["min_reduction"] <= red <= band["max_reduction"]
        and rows <= band.get("max_rows_per_group", rows)
        and stage in band.get("stages", (stage,))
        and not (band.get("one_launch", False) and chunked)
        for band in MAIN_BANDS.get(arch, {}).get(op, ())
    )


def _stage_at(
    P: ds.Package,
    op: str,
    arch: str,
    red: int,
    width: int,
    groups: int,
    sum_m: int,
    ldc: int,
    c,
):
    n, k = _dims(op, red, width)
    return P.cb.select_row_stage(
        P.jit.record_name(op),
        op,
        n,
        k,
        arch,
        c,
        sum_m=sum_m,
        num_groups=groups,
        ldc=ldc,
    )


def check_main_band_constants(P: ds.Package) -> None:
    """The constants are the measured bands, named only for architectures and ops with a wide tile,
    each with known keys, ordered reductions that some wide stage's floor admits, and named stages
    that are wide stages of the architecture."""
    c = P.constants
    assert c["wide_main_bands"] == MAIN_BANDS
    for arch, ops in c["wide_main_bands"].items():
        for op, bands in ops.items():
            assert op in ROW_OPS and arch in c[f"wide_{op}_archs"], (arch, op)
            for band in bands:
                assert set(band) <= MAIN_BAND_KEYS, (arch, op, band)
                lo, hi = band["min_reduction"], band["max_reduction"]
                assert 0 < lo <= hi, (arch, op, band)
                assert lo >= min(FLOOR[arch].values()), (arch, op, band)
                assert band.get("max_rows_per_group", 1) > 0, (arch, op, band)
                assert set(band.get("stages", ())) <= set(FLOOR[arch]), (arch, op, band)
                assert band.get("one_launch", True) is True, (arch, op, band)


def check_main_band_edge(P: ds.Package, case) -> None:
    """One :data:`MAIN_BAND_EDGES` case: a case named for a wide stage takes it without the bands;
    ``wide_main_band`` for the stage without the bands and the row stride, and the oracle, agree with
    the table; a call in a band takes ``main`` with the 256-column tile (and, at an output width that
    is a multiple of the wide tile, a wide stage without the bands), a call outside every band the
    stage it takes without the bands.  The swapped-tail bands are left out (:func:`_plain`)."""
    label, arch, op, red, width, groups, sum_m, pad, want = case
    c = _plain(P.constants)
    n, k = _dims(op, red, width)
    ldc = width + pad
    block_n, wide_n = int(c["block_n"]), int(c["wide_block_n"])
    plain = dict(c, wide_main_bands={})
    got = _stage_at(P, op, arch, red, width, groups, sum_m, ldc, c)
    base = _stage_at(P, op, arch, red, width, groups, sum_m, ldc, plain)
    if "_ts33" in label or "_wide" in label:
        named = "main_wide_ts33" if "_ts33" in label else "main_wide"
        assert base == (named, wide_n), (label, base)
    chunked = P.cb.row_chunked(sum_m, ldc, c)
    band = P.cb.wide_main_band(op, n, k, arch, sum_m, groups, c, stage=base[0], ldc=ldc)
    assert band == want, label
    oracle = _main_band_oracle(arch, op, red, groups, sum_m, base[0], chunked)
    assert oracle == want, label
    if want:
        assert got == ("main", block_n), (label, got)
        if width % wide_n == 0:
            assert base[0] != "main" and base[1] == wide_n, (label, base)
    else:
        assert got == base, (label, got, base)


def check_main_band_grid(P: ds.Package, arch: str) -> None:
    """Over the grid (:data:`GRID_WIDTHS` x :data:`MAIN_GRID_REDUCTIONS` x :data:`GRID_GROUPS` x
    :data:`MAIN_BAND_GRID_ROWS` x :data:`MAIN_GRID_PADS`, both ops): a call's stage with the bands
    differs from its stage without them exactly where the call takes a wide stage without them and
    the oracle holds for that stage and launch, and there it is ``main`` with the 256-column tile;
    an architecture without bands never changes.  The swapped-tail bands are left out
    (:func:`_plain`)."""
    c = _plain(P.constants)
    plain = dict(c, wide_main_bands={})
    changed = {op: 0 for op in ROW_OPS}
    grid = itertools.product(
        ROW_OPS,
        GRID_WIDTHS,
        MAIN_GRID_REDUCTIONS,
        GRID_GROUPS,
        MAIN_BAND_GRID_ROWS,
        MAIN_GRID_PADS,
    )
    for op, width, red, groups, rows, pad in grid:
        sum_m, ldc = rows * groups, width + pad
        got = _stage_at(P, op, arch, red, width, groups, sum_m, ldc, c)
        base = _stage_at(P, op, arch, red, width, groups, sum_m, ldc, plain)
        chunked = P.cb.row_chunked(sum_m, ldc, c)
        want = base[1] == int(c["wide_block_n"]) and _main_band_oracle(
            arch, op, red, groups, sum_m, base[0], chunked
        )
        what = (op, arch, red, width, groups, rows, pad, got, base)
        if want:
            assert got == ("main", int(c["block_n"])), what
            changed[op] += 1
        else:
            assert got == base, what
    expect = {op: op in MAIN_BANDS.get(arch, {}) for op in ROW_OPS}
    assert {op: n > 0 for op, n in changed.items()} == expect, (arch, changed)


#: Candidate (groups, rows) of the binding check, in order: for each band, the first single-launch
#: and the first row-chunked candidate whose call takes a wide stage the band names without the bands
#: (and whose groups average at most the band's ``max_rows_per_group`` rows where it names one) are
#: used; 1024 groups of 512 rows pass 2^31 output elements at the output width 4096.
MAIN_BAND_SHAPES = (
    (8, 65536),
    (16, 65536),
    (8, 32768),
    (64, 32768),
    (8, 524288),
    (64, 524288),
    (128, 524288),
    (512, 524288),
    (1024, 524288),
)


def check_main_band_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors: at each end of each band, a call in one launch and a call over 2^31 output
    elements (row chunks), each taking a wide stage the band names without the bands, bind on the
    route for an ``[E]`` table and on its lead twin for an ``m_indptr`` table: ``main`` with the
    256-column tile in every launch where the oracle holds (a band with ``one_launch`` holds for no
    call in row chunks), else the wide stage; with the bands cleared, the wide stage.  The 64-bit
    row twins are off (``rows64_stages`` emptied), so a wide call keeps the row chunks of the stage
    the bands select (the wide-rows helper's ``check_rows64_binding`` checks the twins).  The
    swapped-tail bands are cleared (their calls take ``main_sw``; :func:`check_swap_binding`)."""
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    c = P.constants
    block_n, wide_n = int(c["block_n"]), int(c["wide_block_n"])
    plain = dict(c, wide_main_bands={}, swap_tail_bands={})
    width = 4096
    checked = {True: 0, False: 0}
    for arch, ops in MAIN_BANDS.items():
        for op, bands in ops.items():
            name = P.jit.record_name(op)
            for band in bands:
                for red in sorted({band["min_reduction"], band["max_reduction"]}):
                    n, k = _dims(op, red, width)
                    rpg = band.get("max_rows_per_group")
                    shapes = []
                    for chunked in (False, True):
                        for groups, rows in MAIN_BAND_SHAPES:
                            if (rows * width > int(c["int32_elems"])) != chunked:
                                continue
                            if rpg is not None and rows // groups > rpg:
                                continue
                            base = _stage(P, op, arch, red, width, groups, rows, plain)
                            named = band.get("stages", (base[0],))
                            if base[1] == wide_n and base[0] in named:
                                shapes.append((groups, rows, base[0]))
                                break
                    assert len(shapes) == 2, (arch, op, red, band, shapes)
                    for groups, rows, wide_stage in shapes:
                        chunked = rows * width > int(c["int32_elems"])
                        want = _main_band_oracle(
                            arch, op, red, groups, rows, wide_stage, chunked
                        )
                        for bands_on in (True, False):
                            with monkeypatch.context() as scope:
                                scope.setitem(c, "rows64_stages", {})
                                scope.setitem(c, "swap_tail_bands", {})
                                if not bands_on:
                                    scope.setitem(c, "wide_main_bands", {})
                                ds.fake_device(scope, P, arch, MAIN_BAND_SMS[arch])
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
                                    on = bands_on and want
                                    stage = "main" if on else wide_stage
                                    assert (
                                        ds.unposted(P, launch.stages)
                                        == (stage,) * count
                                    ), what
                                    tile = block_n if on else wide_n
                                    assert launch.plan["tile_n"] == tile, what
                                    checked[on] += 1
    assert checked[True] and checked[False], checked


#: Ragged group sizes of the GPU check (one empty group): averages of 849, 8197 and 397 rows per
#: group, so that each end of each band takes a wide stage it names without the bands at one of them
#: (the last for a band of at most 512 rows per group).
MAIN_BAND_BITS_SIZES = (
    (900, 0, 1025, 700, 1300, 333, 1100, 1000),
    (9000, 0, 10250, 7000, 13000, 3330, 11000, 12000),
    (450, 0, 512, 350, 650, 166, 550, 500),
)


def check_main_band_bits(P: ds.Package, op: str) -> None:
    """GPU: a call at each end of each band of the device's architecture takes ``main`` and gives the
    bits of the same call with the bands cleared (its wide stage), for an ``[E]`` table and an
    ``m_indptr`` slice; ragged groups with an empty one (:data:`MAIN_BAND_BITS_SIZES`, the first
    sizes, averaging at most the band's ``max_rows_per_group`` rows where it names one, and output
    width, 2048 or 4096, at which the call takes a wide stage the band names without the bands), in
    one launch.  The swapped-tail bands are cleared (their calls take ``main_sw``;
    :func:`check_swap_bits`)."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    bands = MAIN_BANDS.get(arch, {}).get(op)
    if not bands:
        pytest.skip(f"no short-reduction band for {op} on {arch}")
    with pytest.MonkeyPatch.context() as no_swap:
        no_swap.setitem(P.constants, "swap_tail_bands", {})
        _main_band_bits(P, op, device, arch, bands)


def _main_band_bits(P: ds.Package, op: str, device, arch: str, bands) -> None:
    """:func:`check_main_band_bits` with the swapped-tail bands cleared."""
    c = P.constants
    plain = dict(c, wide_main_bands={})
    checked = 0
    for band in bands:
        for red in sorted({band["min_reduction"], band["max_reduction"]}):
            pick = None
            for sizes in MAIN_BAND_BITS_SIZES:
                rows = sum(sizes)
                rpg = band.get("max_rows_per_group")
                if rpg is not None and rows // len(sizes) > rpg:
                    continue
                for width in (2048, 4096):
                    base = _stage(P, op, arch, red, width, len(sizes), rows, plain)
                    named = band.get("stages", (base[0],))
                    if base[1] == int(c["wide_block_n"]) and base[0] in named:
                        pick = (sizes, width)
                        break
                if pick:
                    break
            assert pick, (op, arch, red, band)
            sizes, width = pick
            rows = sum(sizes)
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
                assert ds.unposted(P, launch.stages) == ("main",), (red, launch.stages)
                launch.launch()
                with pytest.MonkeyPatch.context() as mp:
                    mp.setitem(c, "wide_main_bands", {})
                    ref = P.prepare[op](a, w, table)
                assert ds.unposted(P, ref.stages)[0] != "main", (red, ref.stages)
                ref.launch()
                torch.cuda.synchronize(device)
                ds.assert_same_bits(
                    launch.out,
                    ref.out,
                    f"{op} {arch} {red} {launch.stages} {ref.stages}",
                )
                checked += 1
    assert checked


# ---------------------------------------------------------------------------
# main_wide_ts22 in the boxes of wide_ts22_boxes (sm_100a)
# ---------------------------------------------------------------------------

#: The box fields: ``[min, max]`` ranges, both ends included, of the reduction (the forward ``K``,
#: the data-gradient ``N``), the output width (the forward ``N``, the data-gradient ``K``), the group
#: count and the rows per group (``sum_m // E``).
BOX_FIELDS = {"reduction", "width", "groups", "rows_per_group"}
#: The measured boxes of ``main_wide_ts22``: per architecture and op, a call takes the twin where a
#: box of ``take`` holds it and no box of ``skip`` does; a field a box leaves out holds any value.
TS22_BOXES = {
    "sm_100a": {
        "fwd": {
            "take": [
                {"reduction": [1024, 1024]},
                {
                    "reduction": [1088, 1984],
                    "width": [512, 3584],
                    "groups": [17, 32],
                    "rows_per_group": [4097, 8192],
                },
                {"reduction": [2048, 2048], "rows_per_group": [0, 1024]},
            ],
        },
        "dgrad": {
            "take": [
                {"reduction": [1024, 1984]},
                {"reduction": [2048, 2048], "width": [4096, 2147483647]},
                {"reduction": [2048, 2048], "rows_per_group": [0, 1024]},
            ],
            "skip": [
                {"reduction": [1088, 1984], "width": [0, 2048]},
                {
                    "reduction": [2048, 2048],
                    "width": [4608, 8192],
                    "groups": [9, 16],
                },
                {"reduction": [2048, 2048], "rows_per_group": [65537, 2147483647]},
            ],
        },
    },
}

#: The boxes at their edges: (label, architecture, op, reduction, output width, groups, sum_m, takes
#: ``main_wide_ts22``).  One 64-column k step past each reduction end, one row per group, one group
#: and one 512-column width past each end of a box or skip box, a call in a short-reduction band (it
#: keeps ``main``), the evict-first twin a box replaces, and the other architectures.
TS22_BOX_EDGES = (
    ("f100_r1024_e8", "sm_100a", "fwd", 1024, 4096, 8, 65536, True),
    ("f100_r960", "sm_100a", "fwd", 960, 4096, 8, 65536, False),
    ("f100_r1088_w4096", "sm_100a", "fwd", 1088, 4096, 8, 65536, False),
    ("f100_r1024_e32_rpg8192", "sm_100a", "fwd", 1024, 4096, 32, 262144, True),
    ("f100_r1024_e32_rpg8193", "sm_100a", "fwd", 1024, 4096, 32, 262176, True),
    ("f100_r1024_e32_rpg16384", "sm_100a", "fwd", 1024, 4096, 32, 524288, True),
    ("f100_r1024_e32_rpg16385", "sm_100a", "fwd", 1024, 4096, 32, 524320, True),
    ("f100_r1024_e16_rpg16384", "sm_100a", "fwd", 1024, 4096, 16, 262144, True),
    ("f100_r1024_e17_rpg16384", "sm_100a", "fwd", 1024, 4096, 17, 278528, True),
    ("f100_r1024_w3584_e32_rpg16384", "sm_100a", "fwd", 1024, 3584, 32, 524288, True),
    ("f100_r1024_w4608_e32_rpg16384", "sm_100a", "fwd", 1024, 4608, 32, 524288, True),
    ("f100_r1024_e64_rpg4096", "sm_100a", "fwd", 1024, 4096, 64, 262144, True),
    ("f100_r1024_e64_rpg4097", "sm_100a", "fwd", 1024, 4096, 64, 262208, True),
    ("f100_r1024_e64_rpg8192", "sm_100a", "fwd", 1024, 4096, 64, 524288, True),
    ("f100_r1024_e64_rpg8193", "sm_100a", "fwd", 1024, 4096, 64, 524352, True),
    ("f100_r1024_e33_rpg8192", "sm_100a", "fwd", 1024, 4096, 33, 270336, True),
    ("f100_r1024_e65_rpg5120", "sm_100a", "fwd", 1024, 4096, 65, 332800, True),
    ("f100_r1024_rpg1024_band", "sm_100a", "fwd", 1024, 4096, 64, 65536, False),
    ("f100_r1088_w2560_e17_rpg4097", "sm_100a", "fwd", 1088, 2560, 17, 69649, True),
    ("f100_r1984_w3584_e32_rpg8192", "sm_100a", "fwd", 1984, 3584, 32, 262144, True),
    ("f100_r1536_w2048_e32_rpg8192", "sm_100a", "fwd", 1536, 2048, 32, 262144, True),
    ("f100_r1088_w512_e17_rpg4097", "sm_100a", "fwd", 1088, 512, 17, 69649, True),
    ("f100_r1984_w2048_e32_rpg8193", "sm_100a", "fwd", 1984, 2048, 32, 262176, False),
    ("f100_r1536_w1536_e16_rpg8192", "sm_100a", "fwd", 1536, 1536, 16, 131072, False),
    ("f100_r1536_w4096_e32_rpg8192", "sm_100a", "fwd", 1536, 4096, 32, 262144, False),
    ("f100_r1536_w3072_e16_rpg8192", "sm_100a", "fwd", 1536, 3072, 16, 131072, False),
    ("f100_r1536_w3072_e33_rpg8192", "sm_100a", "fwd", 1536, 3072, 33, 270336, False),
    ("f100_r1536_w3072_e32_rpg4096", "sm_100a", "fwd", 1536, 3072, 32, 131072, False),
    ("f100_r1536_w3072_e32_rpg8193", "sm_100a", "fwd", 1536, 3072, 32, 262176, False),
    ("f100_r2048_rpg1024", "sm_100a", "fwd", 2048, 4096, 32, 32768, True),
    ("f100_r2048_rpg1025", "sm_100a", "fwd", 2048, 4096, 32, 32800, False),
    ("f100_r2048_w512_e1_rpg512", "sm_100a", "fwd", 2048, 512, 1, 512, True),
    ("f100_r2112_rpg512", "sm_100a", "fwd", 2112, 4096, 32, 16384, False),
    ("d100_r1024_w1024", "sm_100a", "dgrad", 1024, 1024, 32, 262144, True),
    ("d100_r960", "sm_100a", "dgrad", 960, 4096, 8, 65536, False),
    ("d100_r1088_w2048", "sm_100a", "dgrad", 1088, 2048, 32, 262144, False),
    ("d100_r1088_w2560", "sm_100a", "dgrad", 1088, 2560, 32, 262144, True),
    ("d100_r1088_ef", "sm_100a", "dgrad", 1088, 4096, 8, 65536, True),
    ("d100_r1984_w4096_e16", "sm_100a", "dgrad", 1984, 4096, 16, 262144, True),
    ("d100_r1984_w2048", "sm_100a", "dgrad", 1984, 2048, 16, 262144, False),
    ("d100_r2048_w4096_e16", "sm_100a", "dgrad", 2048, 4096, 16, 262144, True),
    ("d100_r2048_w3584_rpg8192", "sm_100a", "dgrad", 2048, 3584, 32, 262144, False),
    ("d100_r2048_w2048_rpg1024", "sm_100a", "dgrad", 2048, 2048, 32, 32768, True),
    ("d100_r2048_w2048_rpg1025", "sm_100a", "dgrad", 2048, 2048, 32, 32800, False),
    ("d100_r2048_w4608_e16", "sm_100a", "dgrad", 2048, 4608, 16, 262144, False),
    ("d100_r2048_w4608_e17", "sm_100a", "dgrad", 2048, 4608, 17, 278528, True),
    ("d100_r2048_w4608_e8", "sm_100a", "dgrad", 2048, 4608, 8, 131072, True),
    ("d100_r2048_w8192_e16", "sm_100a", "dgrad", 2048, 8192, 16, 262144, False),
    ("d100_r2048_w8704_e16", "sm_100a", "dgrad", 2048, 8704, 16, 262144, True),
    ("d100_r2048_w4096_rpg65536", "sm_100a", "dgrad", 2048, 4096, 4, 262144, True),
    ("d100_r2048_w4096_rpg65537", "sm_100a", "dgrad", 2048, 4096, 4, 262148, False),
    ("d100_r2048_w1024_rpg512_e128", "sm_100a", "dgrad", 2048, 1024, 128, 65536, True),
    ("d100_r2112", "sm_100a", "dgrad", 2112, 4096, 8, 65536, False),
    ("f103_r1024", "sm_103a", "fwd", 1024, 4096, 8, 65536, False),
    ("d103_r1024_w4096", "sm_103a", "dgrad", 1024, 4096, 8, 65536, False),
    ("f107_r1024", "sm_107a", "fwd", 1024, 4096, 8, 65536, False),
    ("d107_r1536", "sm_107a", "dgrad", 1536, 4096, 8, 65536, False),
)

#: Calls in the boxes for the meta-tensor binding check: (reduction, output width, groups, rows,
#: padding of each row of ``out``) per op on sm_100a; one launch, row chunks past 2^31 output
#: elements and row chunks by the pitch of a row-padded ``out``.
TS22_BOX_CALLS = {
    "fwd": (
        (1024, 4096, 8, 65536, 0),
        (1024, 4096, 64, 655360, 0),
        (1024, 4096, 8, 524000, 64),
        (1088, 3072, 32, 262144, 0),
        (1984, 2560, 17, 69649, 0),
        (2048, 4096, 32, 32768, 0),
        (1024, 4096, 32, 524256, 0),
        (1024, 4096, 64, 327680, 0),
        (1536, 2048, 32, 262144, 0),
    ),
    "dgrad": (
        (1024, 4096, 8, 65536, 0),
        (1984, 4096, 64, 655360, 0),
        (1024, 4096, 8, 524000, 64),
        (2048, 4096, 8, 65536, 0),
        (2048, 2048, 32, 32768, 0),
        (2048, 8192, 32, 262144, 0),
    ),
}

#: GPU calls for the bits check: (label, reduction, output width, group sizes) per op on sm_100a,
#: one per box at its reduction ends; ragged groups with an empty one.
_SIZES8 = (3000, 0, 1025, 4100, 2048, 1777, 5003, 2440)
_SMALL8 = (1000, 0, 1025, 900, 1024, 777, 1003, 440)
_MID17 = (0, 8000, 4100, 5000, 3000, 4097, 6000, 4500, 4200)
_MID17 += (4400, 4300, 4600, 4700, 4800, 4900, 5100, 5200)
TS22_BOX_BITS = {
    "fwd": (
        ("r1024", 1024, 1536, _SIZES8),
        ("r1088_w2560_e17", 1088, 2560, _MID17),
        ("r1984_w3584_e17", 1984, 3584, _MID17),
        ("r1536_w2048_e17", 1536, 2048, _MID17),
        ("r2048_rpg771", 2048, 1536, _SMALL8),
    ),
    "dgrad": (
        ("r1024_w1536", 1024, 1536, _SIZES8),
        ("r1984_w2560", 1984, 2560, _SIZES8),
        ("r2048_w4096", 2048, 4096, _SIZES8),
        ("r2048_rpg771", 2048, 1536, _SMALL8),
    ),
}


def _ts22_box_oracle(
    arch: str, op: str, red: int, width: int, groups: int, sum_m: int
) -> bool:
    """The measured boxes, written out as conditions (not read from :data:`TS22_BOXES`)."""
    if arch != "sm_100a":
        return False
    rows = sum_m // max(groups, 1)
    if op == "fwd":
        if red == 1024:
            return True
        if 1088 <= red <= 1984:
            return 512 <= width <= 3584 and 17 <= groups <= 32 and 4097 <= rows <= 8192
        return red == 2048 and rows <= 1024
    if 1024 <= red <= 1984:
        return red == 1024 or width > 2048
    if red != 2048 or rows > 65536 or (4608 <= width <= 8192 and 9 <= groups <= 16):
        return False
    return width >= 4096 or rows <= 1024


def check_ts22_box_constants(P: ds.Package) -> None:
    """The constants are the measured boxes, named only for architectures and ops with a wide tile
    whose routes serve ``main_wide_ts22`` there; every box names known fields with ordered ends,
    every ``take`` box a reduction at or above the twin's reduction floor."""
    c = P.constants
    assert c["wide_ts22_boxes"] == TS22_BOXES
    for arch, ops in c["wide_ts22_boxes"].items():
        for op, rule in ops.items():
            assert op in ROW_OPS and arch in c[f"wide_{op}_archs"], (arch, op)
            assert set(rule) <= {"take", "skip"} and rule["take"], (arch, op, rule)
            for box in rule["take"] + rule.get("skip", []):
                assert box and set(box) <= BOX_FIELDS, (arch, op, box)
                assert all(0 <= lo <= hi for lo, hi in box.values()), (arch, op, box)
            for box in rule["take"]:
                assert box["reduction"][0] >= FLOOR[arch][TS22], (arch, op, box)
            name = P.jit.record_name(op)
            for route in (name, P.jit.lead_route(name)):
                assert P.jit.stage_served(route, TS22, arch), (route, arch)


def check_ts22_box_edge(P: ds.Package, case) -> None:
    """One :data:`TS22_BOX_EDGES` case: ``wide_ts22_box`` agrees with the oracle; the call takes
    ``main_wide_ts22`` with the wide tile exactly where the table says (the oracle holds, no
    short-reduction band holds and the call takes the wide tile without the boxes), else the stage
    it takes without them."""
    label, arch, op, red, width, groups, sum_m, want = case
    c = P.constants
    wide_n = int(c["wide_block_n"])
    n, k = _dims(op, red, width)
    oracle = _ts22_box_oracle(arch, op, red, width, groups, sum_m)
    assert P.cb.wide_ts22_box(op, n, k, arch, sum_m, groups, c) == oracle, label
    plain = dict(c, wide_ts22_boxes={})
    got = _stage(P, op, arch, red, width, groups, sum_m, c)
    base = _stage(P, op, arch, red, width, groups, sum_m, plain)
    chunked = P.cb.row_chunked(sum_m, width, c)
    expect = (
        oracle
        and not _main_band_oracle(arch, op, red, groups, sum_m, TS22, chunked)
        and base[1] == wide_n
    )
    assert expect == want, (label, base)
    if want:
        assert got == (TS22, wide_n), (label, got)
        assert base[0] != TS22, (label, base)
    else:
        assert got == base, (label, got, base)


def check_ts22_box_grid(P: ds.Package, arch: str) -> None:
    """Over the grid (:data:`GRID_WIDTHS` x :data:`GRID_REDUCTIONS` x :data:`GRID_GROUPS` x
    :data:`GRID_ROWS`, both ops, a dense ``out`` and one padded by 64 elements a row): a call's stage
    with the boxes differs from its stage without them exactly where the oracle holds and the call
    takes a wide stage other than ``main_wide_ts22`` without them, and there it is
    ``main_wide_ts22`` with the wide tile; on an architecture with boxes the grid holds calls that
    change and calls in the boxes' reductions that a skip box or a missing take box keeps; an
    architecture without boxes never changes."""
    c = P.constants
    plain = dict(c, wide_ts22_boxes={})
    wide_n = int(c["wide_block_n"])
    changed = {op: 0 for op in ROW_OPS}
    kept = {op: 0 for op in ROW_OPS}
    for op in ROW_OPS:
        name = P.jit.record_name(op)
        for width in GRID_WIDTHS:
            for red in GRID_REDUCTIONS:
                n, k = _dims(op, red, width)
                for groups in GRID_GROUPS:
                    for rows in GRID_ROWS:
                        sum_m = rows * groups
                        for ldc in (None, width + 64):
                            got, base = (
                                P.cb.select_row_stage(
                                    name,
                                    op,
                                    n,
                                    k,
                                    arch,
                                    consts,
                                    sum_m=sum_m,
                                    num_groups=groups,
                                    ldc=ldc,
                                )
                                for consts in (c, plain)
                            )
                            wide = base[1] == wide_n and base[0] != TS22
                            oracle = _ts22_box_oracle(
                                arch, op, red, width, groups, sum_m
                            )
                            what = (op, arch, red, width, groups, rows, ldc, got, base)
                            if wide and oracle:
                                assert got == (TS22, wide_n), what
                                changed[op] += 1
                            else:
                                assert got == base, what
                                kept[op] += wide and 1024 <= red <= 2048
    expect = {op: op in TS22_BOXES.get(arch, {}) for op in ROW_OPS}
    assert {op: n > 0 for op, n in changed.items()} == expect, (arch, changed)
    assert {op: kept[op] > 0 and expect[op] for op in ROW_OPS} == expect, (arch, kept)


def check_ts22_box_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors: each call of :data:`TS22_BOX_CALLS` binds ``main_wide_ts22`` with the wide
    tile on the route for an ``[E]`` table and on its lead twin for an ``m_indptr`` table, in one
    launch, in row chunks past 2^31 output elements and in row chunks at a row-padded ``out`` whose
    span passes 2^31 elements; with the boxes cleared the same call takes no ``main_wide_ts22``.
    The 64-bit row twins are off (``rows64_stages`` emptied), so a wide call keeps the row chunks
    of the stage the boxes select (the wide-rows helper's ``check_rows64_binding`` checks the
    twins)."""
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    c = P.constants
    wide_n, span = int(c["wide_block_n"]), int(c["int32_elems"])
    checked = 0
    for arch, ops in TS22_BOXES.items():
        for op in ops:
            name = P.jit.record_name(op)
            for red, width, groups, rows, pad in TS22_BOX_CALLS[op]:
                assert _ts22_box_oracle(arch, op, red, width, groups, rows), (op, red)
                n, k = _dims(op, red, width)
                chunked = rows * (width + pad) > span
                for rule_on in (True, False):
                    with monkeypatch.context() as scope:
                        scope.setitem(c, "rows64_stages", {})
                        if not rule_on:
                            scope.setitem(c, "wide_ts22_boxes", {})
                        ds.fake_device(scope, P, arch, 148)
                        binds = ds.record_binds(scope, P)
                        cols = k if op == "fwd" else n
                        a = torch.empty(rows, cols, dtype=bf16, device=meta)
                        w = torch.empty(groups, n, k, dtype=bf16, device=meta)
                        out = torch.empty(rows, width + pad, dtype=bf16, device=meta)
                        out = out[:, :width]
                        for lead in (False, True):
                            binds.clear()
                            entries = groups + 1 if lead else groups
                            table = torch.empty(entries, dtype=torch.int32, device=meta)
                            launch = P.prepare[op](a, w, table, out=out)
                            route = P.jit.lead_route(name) if lead else name
                            count = int(launch.plan["launches"])
                            what = (arch, op, red, width, groups, rows, pad, lead)
                            what += (rule_on, launch.stages, count)
                            assert binds, what
                            assert all(b == route for b, _, _ in binds), what
                            assert (count > 1) == chunked, what
                            assert launch.plan["tile_n"] == wide_n, what
                            if rule_on:
                                assert (
                                    ds.unposted(P, launch.stages) == (TS22,) * count
                                ), what
                            else:
                                assert TS22 not in ds.unposted(P, launch.stages), what
                            checked += 1
    assert checked, "no boxes"


def check_ts22_box_bits(P: ds.Package, op: str) -> None:
    """GPU: each call of :data:`TS22_BOX_BITS` for the device architecture (one per box at its
    reduction ends) takes ``main_wide_ts22`` and gives the bits of the same call with the boxes
    cleared (the stage it takes without them), for an ``[E]`` table and an ``m_indptr`` slice;
    ragged groups with an empty one."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    if op not in TS22_BOXES.get(arch, {}):
        pytest.skip(f"no main_wide_ts22 boxes for {op} on {arch}")
    c = P.constants
    for label, red, width, sizes in TS22_BOX_BITS[op]:
        rows = sum(sizes)
        assert _ts22_box_oracle(arch, op, red, width, len(sizes), rows), label
        n, k = _dims(op, red, width)
        gen = torch.Generator(device="cpu").manual_seed(red + width + 22)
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
            assert ds.unposted(P, launch.stages) == (TS22,), (label, launch.stages)
            launch.launch()
            with pytest.MonkeyPatch.context() as mp:
                mp.setitem(c, "wide_ts22_boxes", {})
                ref = P.prepare[op](a, w, table)
            assert ds.unposted(P, ref.stages)[0] != TS22, (label, ref.stages)
            ref.launch()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(
                launch.out,
                ref.out,
                f"{op} {arch} {label} {launch.stages} {ref.stages}",
            )


# ---------------------------------------------------------------------------
# Posted wide twins (wide_posted_stages)
# ---------------------------------------------------------------------------

#: The posted twin of each wide stage by architecture: a call whose reduction (the forward ``K``, the
#: data-gradient ``N``) is at least :data:`POSTED_MIN_REDUCTION` binds it in place of the stage where
#: the route serves it.
POSTED_STAGES = {
    "sm_100a": {
        "main_wide": "main_wide_pw",
        "main_wide_ts22": "main_wide_ts22_pw",
        "main_wide_ef": "main_wide_ef_pw",
        "main_wide_ts22_r64": "main_wide_ts22_r64_pw",
    },
    "sm_103a": {
        "main_wide": "main_wide_pw",
        "main_wide_ts33": "main_wide_ts33_pw",
        "main_wide_ts22": "main_wide_ts22_pw",
        "main_wide_ef": "main_wide_ef_pw",
    },
}
POSTED_MIN_REDUCTION = 513
#: The reductions of :func:`check_posted_binding`: below, at and above 512, and the long ones.
POSTED_REDUCTIONS = (448, 512, 576, 1024, 2048)
#: The stages :func:`check_posted_binding` and :func:`check_posted_bits` force (``main`` has no twin).
POSTED_FORMS = ("main", "main_wide", "main_wide_ef", "main_wide_ts33", "main_wide_ts22")


def _posted_want(
    P: ds.Package, route: str, op: str, n: int, k: int, arch: str, stage: str
) -> str:
    """The rule of ``wide_posted_stages`` / ``wide_posted_min_reduction`` spelled out: the stage a call
    that selects ``stage`` binds."""
    twin = POSTED_STAGES.get(arch, {}).get(stage)
    reduction = k if op == "fwd" else n
    if twin is None or reduction < POSTED_MIN_REDUCTION:
        return stage
    return twin if P.jit.stage_served(route, twin, arch) else stage


def check_posted_constants(P: ds.Package) -> None:
    """The shipped posted-twin constants, and the registry: every forward and data-gradient route and
    its lead twin serve the posted twin of a wide stage of :data:`POSTED_STAGES` on an architecture
    exactly where they serve the stage, with the stage's argument plan, entry and architectures; no
    posted twin is served on sm_107a."""
    c = P.constants
    assert c["wide_posted_stages"] == POSTED_STAGES
    assert int(c["wide_posted_min_reduction"]) == POSTED_MIN_REDUCTION
    jit = P.jit
    twins = {twin for table in POSTED_STAGES.values() for twin in table.values()}
    served = 0
    for op in ROW_OPS:
        for arch in ds.ARCHES:
            name = jit.select_module(op, arch)
            for route in (name, jit.lead_route(name)):
                table = POSTED_STAGES.get(arch, {})
                for twin in sorted(twins - set(table.values())):
                    assert not jit.stage_served(route, twin, arch), (route, twin, arch)
                for stage, twin in table.items():
                    has = jit.stage_served(route, stage, arch)
                    assert jit.stage_served(route, twin, arch) == has, (
                        route,
                        stage,
                        arch,
                    )
                    if not has:
                        continue
                    served += 1
                    got = jit.PROGRAMS[jit.stage_binding(route, twin, arch)["program"]]
                    base = jit.PROGRAMS[
                        jit.stage_binding(route, stage, arch)["program"]
                    ]
                    for field in ("arg_plan", "ffi_entry", "arches"):
                        assert got[field] == base[field], (route, stage, arch, field)
    # fwd: main_wide x 2, ts33, ts22, ef x 2, ts22_r64; dgrad: main_wide x 2, ts33, ts22 x 2,
    # ef, ts22_r64; each on the route and its lead twin.
    assert served == 2 * (7 + 7), served


def check_posted_binding(monkeypatch, P: ds.Package, op: str) -> None:
    """On meta tensors, every architecture, each stage of :data:`POSTED_FORMS` forced
    (``force_row_form``) at the reductions of :data:`POSTED_REDUCTIONS`, both row tables, within the span
    and at 524,288 rows of 4096 columns (in row chunks, ``main_r64`` for ``main`` where its 64-bit row
    twin serves): the call binds the stage the rule (:func:`_posted_want`) names for the stage it binds
    with ``wide_posted_stages`` emptied, with the same plan; ``wide_posted_stage`` returns it.  No call
    binds ``main_wide_ts22_r64_pw``: ``rows64_stages`` names its stage for no stage."""
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    width, groups = 4096, 64
    seen = set()
    for arch in ds.ARCHES:
        for form in POSTED_FORMS:
            with monkeypatch.context() as scope:
                if not ds.force_row_form(scope, P, op, form, arch):
                    continue
                ds.fake_device(scope, P, arch, 148)
                binds = ds.record_binds(scope, P)
                name = P.jit.select_module(op, arch)
                for red in POSTED_REDUCTIONS:
                    n, k = _dims(op, red, width)
                    cols = k if op == "fwd" else n
                    w = torch.empty(groups, n, k, dtype=bf16, device=meta)
                    for rows in (8 * 4096, 524_288):
                        a = torch.empty(rows, cols, dtype=bf16, device=meta)
                        for lead in (False, True):
                            entries = groups + 1 if lead else groups
                            table = torch.empty(entries, dtype=torch.int32, device=meta)
                            route = P.jit.lead_route(name) if lead else name
                            with monkeypatch.context() as off:
                                off.setitem(P.constants, "wide_posted_stages", {})
                                plain = P.prepare[op](a, w, table)
                            binds.clear()
                            launch = P.prepare[op](a, w, table)
                            what = (arch, op, form, red, rows, lead, plain.stages)
                            want = tuple(
                                _posted_want(P, route, op, n, k, arch, stage)
                                for stage in plain.stages
                            )
                            assert launch.stages == want, (what, launch.stages)
                            assert launch.plan == plain.plan, what
                            assert [s for _r, s, _kw in binds] == list(want), what
                            got = P.cb.wide_posted_stage(
                                route, op, n, k, arch, plain.stages[0], P.constants
                            )
                            assert got == want[0], (what, got)
                            if want[0] != plain.stages[0]:
                                seen.add((arch, want[0]))
    if op == "fwd":
        expect = {
            ("sm_100a", "main_wide_pw"),
            ("sm_100a", "main_wide_ef_pw"),
            ("sm_100a", "main_wide_ts22_pw"),
            ("sm_103a", "main_wide_pw"),
            ("sm_103a", "main_wide_ef_pw"),
            ("sm_103a", "main_wide_ts33_pw"),
        }
    else:
        expect = {
            ("sm_100a", "main_wide_pw"),
            ("sm_100a", "main_wide_ef_pw"),
            ("sm_100a", "main_wide_ts22_pw"),
            ("sm_103a", "main_wide_pw"),
            ("sm_103a", "main_wide_ts33_pw"),
            ("sm_103a", "main_wide_ts22_pw"),
        }
    assert seen == expect, sorted(seen ^ expect)


#: The calls that keep their wide stage in place of its posted twin, by architecture and op.
POSTED_SKIP_BOXES = {
    "sm_100a": {
        "fwd": [
            {
                "reduction": [1344, 1344],
                "width": [4096, 4096],
                "groups": [32, 32],
                "rows_per_group": [16383, 16383],
            },
            {
                "reduction": [1600, 1600],
                "width": [4096, 4096],
                "groups": [32, 32],
                "rows_per_group": [16383, 16383],
            },
        ],
        "dgrad": [
            {
                "reduction": [2048, 2048],
                "width": [4096, 4096],
                "groups": [16, 16],
                "rows_per_group": [131072, 131072],
            },
        ],
    },
}
#: ``(reduction, width, groups, rows, in a box on sm_100a)`` of :func:`check_posted_skip` per op: each
#: box, and calls one step past each of its edges.
POSTED_SKIP_CALLS = {
    "fwd": (
        (1344, 4096, 32, 524_287, True),
        (1600, 4096, 32, 524_287, True),
        (1408, 4096, 32, 524_287, False),
        (1344, 4608, 32, 524_287, False),
        (1600, 4096, 31, 507_903, False),
        (1344, 4096, 32, 524_288, False),
        (1600, 4096, 32, 524_255, False),
    ),
    "dgrad": (
        (2048, 4096, 16, 2_097_152, True),
        (1984, 4096, 16, 2_097_152, False),
        (2048, 4608, 16, 2_097_152, False),
        (2048, 4096, 17, 2_228_224, False),
        (2048, 4096, 16, 2_097_168, False),
        (2048, 4096, 16, 2_097_151, False),
    ),
}


def check_posted_skip(monkeypatch, P: ds.Package, op: str) -> None:
    """The shipped skip boxes; on meta tensors, every architecture, both row tables, each call of
    :data:`POSTED_SKIP_CALLS`: a call in a box on sm_100a binds the stage it binds with
    ``wide_posted_stages`` emptied, every other call the stage the twin rule (:func:`_posted_want`)
    names, with the same plan; ``wide_posted_skip`` holds exactly for the calls in a box on
    sm_100a."""
    assert P.constants["wide_posted_skip_boxes"] == POSTED_SKIP_BOXES
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    kept = twins = 0
    for arch in ds.ARCHES:
        with monkeypatch.context() as scope:
            ds.fake_device(scope, P, arch, 148)
            name = P.jit.select_module(op, arch)
            for red, width, groups, rows, boxed in POSTED_SKIP_CALLS[op]:
                n, k = _dims(op, red, width)
                w = torch.empty(groups, n, k, dtype=bf16, device=meta)
                a = torch.empty(rows, k if op == "fwd" else n, dtype=bf16, device=meta)
                skip = boxed and arch == "sm_100a"
                got = P.cb.wide_posted_skip(op, n, k, arch, rows, groups, P.constants)
                assert got == skip, (arch, op, red, width, groups, rows, got)
                for lead in (False, True):
                    entries = groups + 1 if lead else groups
                    table = torch.empty(entries, dtype=torch.int32, device=meta)
                    route = P.jit.lead_route(name) if lead else name
                    with monkeypatch.context() as off:
                        off.setitem(P.constants, "wide_posted_stages", {})
                        plain = P.prepare[op](a, w, table)
                    launch = P.prepare[op](a, w, table)
                    what = (arch, op, red, width, groups, rows, lead, plain.stages)
                    if skip:
                        want = tuple(plain.stages)
                    else:
                        want = tuple(
                            _posted_want(P, route, op, n, k, arch, stage)
                            for stage in plain.stages
                        )
                    assert launch.stages == want, (what, launch.stages)
                    assert launch.plan == plain.plan, what
                    twin = _posted_want(P, route, op, n, k, arch, plain.stages[0])
                    if skip and twin != plain.stages[0]:
                        kept += 1
                    if not skip and want[0] != plain.stages[0]:
                        twins += 1
    # Each sm_100a box call has a posted twin it no longer binds (both row tables), and the calls
    # past the box edges still bind theirs.
    assert kept == 2 * sum(boxed for *_, boxed in POSTED_SKIP_CALLS[op]), kept
    assert twins > 0, twins


def check_posted_bits(monkeypatch, P: ds.Package, op: str, form: str) -> None:
    """GPU: stage ``form`` forced (``force_row_form``) at a reduction of 1024 over ragged groups with an
    empty one, for an ``[E]`` table and an ``m_indptr`` table: the call binds the posted twin of the
    stage and gives the bits of the same call with ``wide_posted_stages`` emptied (the stage), on a
    second launch and from two replays of one CUDA graph that captured it.  The swapped-tail bands
    are cleared: the sm_103a data-gradient call (794 rows per group, width 2048) is in them and
    takes ``main_sw`` (:func:`check_swap_bits`)."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    if not ds.force_row_form(monkeypatch, P, op, form, arch):
        pytest.skip(f"no {form} {op} form on {arch}")
    name = P.jit.select_module(op, arch)
    twin = POSTED_STAGES.get(arch, {}).get(form)
    if twin is None or not P.jit.stage_served(name, twin, arch):
        pytest.skip(f"no posted twin of {form} for {op} on {arch}")
    monkeypatch.setitem(P.constants, "swap_tail_bands", {})
    sizes = [900, 0, 1025, 700, 1300, 333, 1100, 1000]
    rows, red, width = sum(sizes), 1024, 2048
    n, k = _dims(op, red, width)
    gen = torch.Generator(device="cpu").manual_seed(513)
    a = torch.randn(rows, k if op == "fwd" else n, generator=gen).to(
        device, torch.bfloat16
    )
    w = (torch.randn(len(sizes), n, k, generator=gen) / 16).to(device, torch.bfloat16)
    ends = (
        torch.tensor(sizes, dtype=torch.int32).cumsum(0, dtype=torch.int32).to(device)
    )
    indptr = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), ends])
    for label, table in (("[E]", ends), ("m_indptr", indptr)):
        what = f"{op} {arch} {form} {label}"
        launch = P.prepare[op](a, w, table)
        assert launch.stages == (twin,), (what, launch.stages)
        with monkeypatch.context() as off:
            off.setitem(P.constants, "wide_posted_stages", {})
            ref = P.prepare[op](a, w, table)
        assert ref.stages == (form,), (what, ref.stages)
        assert launch.plan == ref.plan, what
        ref.launch()
        launch.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(launch.out, ref.out, what)
        first = launch.out.clone()
        ds.fill_word(launch.out, ds.SENTINEL[torch.bfloat16])
        launch.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(launch.out, first, f"{what}: second launch")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch.launch()
        for replay in range(2):
            ds.fill_word(launch.out, ds.SENTINEL[torch.bfloat16])
            graph.replay()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(launch.out, first, f"{what}: graph replay {replay}")
        del graph


# ---------------------------------------------------------------------------
# Staged main (main_stg in place of main)
# ---------------------------------------------------------------------------

#: The posted build with staged stores.
STG = "main_stg"

#: The staged main bands: per architecture and op, the ranges ``[lo, hi]`` of reductions (the forward
#: ``K``, the data-gradient ``N``; both ends included) whose calls that take ``main`` in one launch
#: take ``main_stg`` in its place.
STAGED_BANDS = {
    "sm_107a": {"fwd": [[64, 128]]},
}

#: The bands at their edges: (label, architecture, op, reduction, output width, groups, sum_m, takes
#: ``main_stg``).  A reduction one 64-column k step past each end, an output width that is not a
#: multiple of the wide tile, one group, a span past ``int32_elems`` (row chunks), the data gradient
#: and the other architectures.
STAGED_EDGES = (
    ("f107_r64", "sm_107a", "fwd", 64, 4096, 8, 65536, True),
    ("f107_r128", "sm_107a", "fwd", 128, 4096, 8, 65536, True),
    ("f107_r192", "sm_107a", "fwd", 192, 4096, 8, 65536, False),
    ("f107_r256", "sm_107a", "fwd", 256, 4096, 8, 65536, False),
    ("f107_r128_w4352", "sm_107a", "fwd", 128, 4352, 8, 65536, True),
    ("f107_r64_e1_rows256", "sm_107a", "fwd", 64, 512, 1, 256, True),
    ("f107_r64_e64_rows1", "sm_107a", "fwd", 64, 8192, 64, 64, True),
    ("f107_r64_rows524287", "sm_107a", "fwd", 64, 4096, 7, 524287, True),
    ("f107_r64_rows524288", "sm_107a", "fwd", 64, 4096, 8, 524288, False),
    ("d107_r64", "sm_107a", "dgrad", 64, 4096, 8, 65536, False),
    ("f100_r64", "sm_100a", "fwd", 64, 4096, 8, 65536, False),
    ("f103_r64", "sm_103a", "fwd", 64, 4096, 8, 65536, False),
)

#: The reductions of the grid: the bands' ends and their neighbours, the wide stages' floors and
#: reductions far above them.
STAGED_REDUCTIONS = tuple(sorted({64, 128, 192, 256, 320, 384, 448, 512, 1024, 2048}))


def _staged_oracle(arch: str, op: str, red: int, width: int, sum_m: int, c) -> bool:
    """The measured bands, written out from :data:`STAGED_BANDS`, for a call in one launch."""
    return any(
        band[0] <= red <= band[1] for band in STAGED_BANDS.get(arch, {}).get(op, ())
    ) and sum_m * width <= int(c["int32_elems"])


def _main_name(
    P: ds.Package, op: str, arch: str, red: int, width: int, sum_m: int
) -> str:
    """The 256-column stage of a call: ``main_stg`` where :func:`_staged_oracle` holds and the
    route serves it, else ``main``."""
    served = P.jit.stage_served(P.jit.record_name(op), STG, arch)
    if served and _staged_oracle(arch, op, red, width, sum_m, P.constants):
        return STG
    return "main"


def check_staged_constants(P: ds.Package) -> None:
    """The constants are the measured bands: ordered reductions that are positive multiples of the
    k step, named only for an op the route of which (and its lead twin) serves ``main_stg`` on the
    architecture; no route serves ``main_stg`` on an architecture without a band."""
    c = P.constants
    assert c["staged_main_bands"] == STAGED_BANDS
    step = int(c["block_k"])
    for arch, ops in c["staged_main_bands"].items():
        for op, bands in ops.items():
            assert op in ROW_OPS, (arch, op)
            name = P.jit.record_name(op)
            assert P.jit.stage_served(name, STG, arch), (arch, op)
            assert P.jit.stage_served(P.jit.lead_route(name), STG, arch), (arch, op)
            for band in bands:
                lo, hi = (int(v) for v in band)
                assert 0 < lo <= hi and lo % step == 0 and hi % step == 0, (arch, op)
    for op in ROW_OPS:
        name = P.jit.record_name(op)
        for arch in P.jit.ROUTES[name]["arches"]:
            if op not in STAGED_BANDS.get(arch, {}):
                assert not P.jit.stage_served(name, STG, arch), (arch, op)


def check_staged_edge(P: ds.Package, case) -> None:
    """One :data:`STAGED_EDGES` case: ``staged_main`` and the oracle agree with the table; the call
    takes ``main_stg`` with the 256-column tile where a band holds (``main`` without the bands), else
    the stage it takes without the bands."""
    label, arch, op, red, width, groups, sum_m, want = case
    c = P.constants
    n, k = _dims(op, red, width)
    name = P.jit.record_name(op)
    assert P.cb.staged_main(name, op, n, k, arch, sum_m, c) == want, label
    assert _staged_oracle(arch, op, red, width, sum_m, c) == want, label
    plain = dict(c, staged_main_bands={})
    got = _stage(P, op, arch, red, width, groups, sum_m, c)
    base = _stage(P, op, arch, red, width, groups, sum_m, plain)
    if want:
        assert got == (STG, int(c["block_n"])), (label, got)
        assert base == ("main", int(c["block_n"])), (label, base)
    else:
        assert got == base, (label, got, base)


def check_staged_grid(P: ds.Package, arch: str) -> None:
    """Over the grid (:data:`GRID_WIDTHS` x :data:`STAGED_REDUCTIONS` x :data:`GRID_GROUPS` x
    :data:`GRID_ROWS`, both ops): a call's stage with the bands differs from its stage without them
    exactly where the call takes ``main`` without them and the oracle holds, and there it is
    ``main_stg`` with the 256-column tile; an architecture without bands never changes."""
    c = P.constants
    plain = dict(c, staged_main_bands={})
    changed = {op: 0 for op in ROW_OPS}
    for op in ROW_OPS:
        for width in GRID_WIDTHS:
            for red in STAGED_REDUCTIONS:
                for groups in GRID_GROUPS:
                    for rows in GRID_ROWS:
                        sum_m = rows * groups
                        got = _stage(P, op, arch, red, width, groups, sum_m, c)
                        base = _stage(P, op, arch, red, width, groups, sum_m, plain)
                        want = base[0] == "main" and _staged_oracle(
                            arch, op, red, width, sum_m, c
                        )
                        what = (op, arch, red, width, groups, rows, got, base)
                        if want:
                            assert got == (STG, int(c["block_n"])), what
                            changed[op] += 1
                        else:
                            assert got == base, what
    expect = {op: op in STAGED_BANDS.get(arch, {}) for op in ROW_OPS}
    assert {op: n > 0 for op, n in changed.items()} == expect, (arch, changed)


def check_staged_unserved(monkeypatch, P: ds.Package) -> None:
    """Where the route serves no ``main_stg`` stage, a call in a band takes ``main``."""
    c = P.constants
    monkeypatch.setattr(
        P.cb,
        "stage_served",
        lambda name, stage, arch, _real=P.cb.stage_served: (
            stage != STG and _real(name, stage, arch)
        ),
    )
    checked = 0
    for label, arch, op, red, width, groups, sum_m, want in STAGED_EDGES:
        if want:
            got = _stage(P, op, arch, red, width, groups, sum_m, c)
            assert got == ("main", int(c["block_n"])), (label, got)
            checked += 1
    assert checked


def check_staged_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors (a 212-SM device): a call at each end of each band binds ``main_stg`` with
    the 256-column tile and the even split of the clusters on the route for an ``[E]`` table and on
    its lead twin for an ``m_indptr`` table, in one launch; the same call over 2^31 output elements
    launches row chunks of ``main``, and with the bands cleared the one-launch call binds ``main``."""
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    c = P.constants
    block_n = int(c["block_n"])
    width = 4096
    checked = 0
    for arch, ops in STAGED_BANDS.items():
        for op, bands in ops.items():
            name = P.jit.record_name(op)
            for band in bands:
                for red in sorted({int(band[0]), int(band[1])}):
                    n, k = _dims(op, red, width)
                    for groups, rows in ((8, 65536), (8, 524288)):
                        chunked = rows * width > int(c["int32_elems"])
                        for bands_on in (True, False):
                            with monkeypatch.context() as scope:
                                if not bands_on:
                                    scope.setitem(c, "staged_main_bands", {})
                                ds.fake_device(scope, P, arch, 212)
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
                                    what = (arch, op, red, rows, lead, bands_on)
                                    what += (launch.stages, launch.plan["launches"])
                                    assert binds, what
                                    assert all(b == route for b, _, _ in binds), what
                                    count = int(launch.plan["launches"])
                                    assert (count > 1) == chunked, what
                                    assert launch.plan["tile_n"] == block_n, what
                                    stage = STG if bands_on and not chunked else "main"
                                    assert launch.stages == (stage,) * count, what
                                    if stage == STG:
                                        kw = binds[0][2]
                                        clusters = int(launch.plan["clusters"])
                                        assert kw["c0"] == clusters // 2, what
                                        assert kw["c0"] + kw["c1"] == clusters, what
                                    checked += 1
    assert checked, "no band"


def check_staged_bits(P: ds.Package, op: str) -> None:
    """GPU: a call at each end of each band of the device's architecture takes ``main_stg`` and gives
    the bits of the same call with the bands cleared (``main``), launch after launch, for an ``[E]``
    table and an ``m_indptr`` slice, and leaves the stream's ``sched`` at rest; ragged groups with an
    empty one."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    bands = STAGED_BANDS.get(arch, {}).get(op)
    if not bands:
        pytest.skip(f"no staged main band for {op} on {arch}")
    c = P.constants
    sizes = [3000, 0, 1025, 4100, 2048, 1777, 5003, 2440]
    rows = sum(sizes)
    width = 2048
    checked = 0
    for band in bands:
        for red in sorted({int(band[0]), int(band[1])}):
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
                assert launch.stages == (STG,), (red, launch.stages)
                first = launch.launch().clone()
                again = launch.launch()
                with pytest.MonkeyPatch.context() as mp:
                    mp.setitem(c, "staged_main_bands", {})
                    ref = P.prepare[op](a, w, table)
                assert ref.stages == ("main",), (red, ref.stages)
                ref.launch()
                torch.cuda.synchronize(device)
                what = f"{op} {arch} {red} {launch.stages} {ref.stages}"
                ds.assert_same_bits(first, ref.out, what)
                ds.assert_same_bits(again, ref.out, what + " again")
                sched = P.cb.stream_workspace("sched", device)
                assert sched is not None, what
                words = [v & 0xFFFFFFFF for v in sched[:3].view(torch.int32).tolist()]
                assert words == [int(v) for v in c["sched_rest"]], what
                checked += 1
    assert checked


# ---------------------------------------------------------------------------
# Swapped tails (main_sw in place of main or main_wide)
# ---------------------------------------------------------------------------

#: The swapped-tail build.
SW = "main_sw"

#: The swapped-tail bands: per architecture and op, the calls (reduction, output width, rows per
#: group and, where the band names it, rows; every end included) that take ``main_sw`` in place of
#: ``main`` in one launch, and in place of the wide stages the band's ``stages`` name.
SWAP_BANDS = {
    "sm_100a": {
        "dgrad": [
            {
                "min_reduction": 576,
                "max_reduction": 1024,
                "min_width": 4096,
                "max_width": 4096,
                "min_rows_per_group": 257,
                "max_rows_per_group": 385,
                "stages": ["main_wide", "main_wide_ts22"],
            },
            {
                "min_reduction": 1024,
                "max_reduction": 4096,
                "min_width": 2048,
                "max_width": 7168,
                "min_rows_per_group": 257,
                "max_rows_per_group": 480,
                "stages": ["main_wide", "main_wide_ts22"],
            },
            {
                "min_reduction": 1024,
                "max_reduction": 4096,
                "min_width": 2048,
                "max_width": 7168,
                "min_rows_per_group": 513,
                "max_rows_per_group": 704,
                "stages": ["main_wide", "main_wide_ts22"],
            },
        ],
    },
    "sm_103a": {
        "dgrad": [
            {
                "min_reduction": 576,
                "max_reduction": 2624,
                "min_width": 1280,
                "max_width": 7168,
                "max_rows_per_group": 832,
                "stages": ["main_wide"],
            },
            {
                "min_reduction": 576,
                "max_reduction": 3584,
                "min_width": 2048,
                "max_width": 7168,
                "max_rows_per_group": 832,
                "stages": ["main_wide"],
            },
            {
                "min_reduction": 3648,
                "max_reduction": 3712,
                "min_width": 2048,
                "max_width": 7168,
                "max_rows_per_group": 832,
                "max_rows": 32768,
                "stages": ["main_wide"],
            },
            {
                "min_reduction": 3648,
                "max_reduction": 4096,
                "min_width": 2048,
                "max_width": 3072,
                "max_rows_per_group": 768,
                "stages": ["main_wide"],
            },
            {
                "min_reduction": 3648,
                "max_reduction": 4096,
                "min_width": 3584,
                "max_width": 7168,
                "min_rows_per_group": 257,
                "max_rows_per_group": 480,
                "stages": ["main_wide"],
            },
            {
                "min_reduction": 3648,
                "max_reduction": 4096,
                "min_width": 3584,
                "max_width": 7168,
                "min_rows_per_group": 513,
                "max_rows_per_group": 704,
                "stages": ["main_wide"],
            },
        ],
    },
}

#: The keys a band may hold.
SWAP_BAND_KEYS = {
    "min_reduction",
    "max_reduction",
    "min_width",
    "max_width",
    "min_rows_per_group",
    "max_rows_per_group",
    "max_rows",
    "stages",
}

#: The bands at their edges: (label, architecture, op, reduction, output width, groups, sum_m, takes
#: ``main_sw``).  A reduction one 64-column k step past each end, an output width one 256-column step
#: past each end, a group of one row past the rows-per-group bound, one row past the third band's
#: rows bound (and the same rows in the second band, which names none), the corners where the bands
#: meet, calls that take ``main`` and ``main_wide`` without the bands, one group, a span past
#: ``int32_elems`` (row chunks), the forward pass and the other architectures.
SWAP_EDGES = (
    ("d103_r576_rows512", "sm_103a", "dgrad", 576, 4096, 64, 32768, True),
    ("d103_r512_rows512", "sm_103a", "dgrad", 512, 4096, 64, 32768, False),
    ("d103_r1024_rows64", "sm_103a", "dgrad", 1024, 4096, 128, 8192, True),
    ("d103_r1024_rows257", "sm_103a", "dgrad", 1024, 4096, 64, 16448, True),
    ("d103_r1024_rows513", "sm_103a", "dgrad", 1024, 4096, 64, 32832, True),
    ("d103_r1024_rows768", "sm_103a", "dgrad", 1024, 4096, 64, 49152, True),
    ("d103_r1024_rows769", "sm_103a", "dgrad", 1024, 4096, 64, 49216, True),
    ("d103_r1024_rows800", "sm_103a", "dgrad", 1024, 4096, 64, 51200, True),
    ("d103_r1024_rows801", "sm_103a", "dgrad", 1024, 4096, 64, 51264, True),
    ("d103_r1024_rows832", "sm_103a", "dgrad", 1024, 4096, 64, 53248, True),
    ("d103_r1024_rows833", "sm_103a", "dgrad", 1024, 4096, 64, 53312, False),
    ("d103_r704_rows513", "sm_103a", "dgrad", 704, 4096, 64, 32832, True),
    ("d103_r2560_rows320", "sm_103a", "dgrad", 2560, 4096, 64, 20480, True),
    ("d103_r2624_rows257", "sm_103a", "dgrad", 2624, 4096, 64, 16448, True),
    ("d103_r2688_rows257", "sm_103a", "dgrad", 2688, 4096, 64, 16448, True),
    ("d103_r3072_rows768", "sm_103a", "dgrad", 3072, 4096, 64, 49152, True),
    ("d103_r3072_rows769", "sm_103a", "dgrad", 3072, 4096, 64, 49216, True),
    ("d103_r3072_rows800", "sm_103a", "dgrad", 3072, 4096, 64, 51200, True),
    ("d103_r3072_rows801", "sm_103a", "dgrad", 3072, 4096, 64, 51264, True),
    ("d103_r3072_rows832", "sm_103a", "dgrad", 3072, 4096, 64, 53248, True),
    ("d103_r3072_rows833", "sm_103a", "dgrad", 3072, 4096, 64, 53312, False),
    ("d103_r3584_rows257", "sm_103a", "dgrad", 3584, 4096, 64, 16448, True),
    ("d103_r3648_rows257", "sm_103a", "dgrad", 3648, 4096, 64, 16448, True),
    ("d103_r3712_rows257", "sm_103a", "dgrad", 3712, 4096, 64, 16448, True),
    ("d103_r3776_rows257", "sm_103a", "dgrad", 3776, 4096, 64, 16448, True),
    ("d103_r4160_rows257", "sm_103a", "dgrad", 4160, 4096, 64, 16448, False),
    ("d103_r3648_w1792", "sm_103a", "dgrad", 3648, 1792, 64, 16448, False),
    ("d103_r3648_w2048", "sm_103a", "dgrad", 3648, 2048, 64, 16448, True),
    ("d103_r3648_w4352", "sm_103a", "dgrad", 3648, 4352, 64, 16448, True),
    ("d103_r3712_w7168", "sm_103a", "dgrad", 3712, 7168, 64, 16448, True),
    ("d103_r3712_w7424", "sm_103a", "dgrad", 3712, 7424, 64, 16448, False),
    ("d103_r3648_rows832", "sm_103a", "dgrad", 3648, 4096, 32, 26624, True),
    ("d103_r3648_rows833", "sm_103a", "dgrad", 3648, 4096, 32, 26656, False),
    ("d103_r3648_sum32768", "sm_103a", "dgrad", 3648, 4096, 64, 32768, True),
    ("d103_r3648_sum32769", "sm_103a", "dgrad", 3648, 4096, 64, 32769, False),
    ("d103_r3712_sum32768", "sm_103a", "dgrad", 3712, 4096, 64, 32768, True),
    ("d103_r3712_sum32769", "sm_103a", "dgrad", 3712, 4096, 64, 32769, False),
    ("d103_r3584_sum32769", "sm_103a", "dgrad", 3584, 4096, 64, 32769, True),
    ("d103_r3584_w2048", "sm_103a", "dgrad", 3584, 2048, 64, 16448, True),
    ("d103_r3584_w7168", "sm_103a", "dgrad", 3584, 7168, 64, 16448, True),
    ("d103_r3584_w7424", "sm_103a", "dgrad", 3584, 7424, 64, 16448, False),
    ("d103_r2688_w1792", "sm_103a", "dgrad", 2688, 1792, 64, 16448, False),
    ("d103_r2624_w1280", "sm_103a", "dgrad", 2624, 1280, 64, 16448, True),
    ("d103_r576_w1280", "sm_103a", "dgrad", 576, 1280, 64, 16448, True),
    ("d103_w1792", "sm_103a", "dgrad", 1024, 1792, 64, 16448, True),
    ("d103_w1280", "sm_103a", "dgrad", 1024, 1280, 64, 16448, True),
    ("d103_w1280_rows768", "sm_103a", "dgrad", 1024, 1280, 64, 49152, True),
    ("d103_w1280_rows769", "sm_103a", "dgrad", 1024, 1280, 64, 49216, True),
    ("d103_w1280_rows800", "sm_103a", "dgrad", 1024, 1280, 64, 51200, True),
    ("d103_w1280_rows801", "sm_103a", "dgrad", 1024, 1280, 64, 51264, True),
    ("d103_w1280_rows832", "sm_103a", "dgrad", 1024, 1280, 64, 53248, True),
    ("d103_w1280_rows833", "sm_103a", "dgrad", 1024, 1280, 64, 53312, False),
    ("d103_w1024", "sm_103a", "dgrad", 1024, 1024, 64, 16448, False),
    ("d103_w2048", "sm_103a", "dgrad", 704, 2048, 128, 16384, True),
    ("d103_w2304", "sm_103a", "dgrad", 1024, 2304, 64, 16448, True),
    ("d103_w7168", "sm_103a", "dgrad", 2112, 7168, 64, 16448, True),
    ("d103_w7424", "sm_103a", "dgrad", 2112, 7424, 64, 16448, False),
    ("d103_e1_rows256", "sm_103a", "dgrad", 1024, 4096, 1, 256, True),
    ("d103_e8_rows128", "sm_103a", "dgrad", 640, 4096, 8, 1024, True),
    ("d103_rows750_chunked", "sm_103a", "dgrad", 1024, 7168, 400, 300000, False),
    ("f103_r1024_rows257", "sm_103a", "fwd", 1024, 4096, 64, 16448, False),
    ("d100_r1024_rows257", "sm_100a", "dgrad", 1024, 4096, 64, 16448, True),
    ("d100_r576_rows257", "sm_100a", "dgrad", 576, 4096, 64, 16448, True),
    ("d100_r512_rows257", "sm_100a", "dgrad", 512, 4096, 64, 16448, False),
    ("d100_r1088_rows257", "sm_100a", "dgrad", 1088, 4096, 64, 16448, True),
    ("d100_r4160_rows257", "sm_100a", "dgrad", 4160, 4096, 64, 16448, False),
    ("d100_r1024_rows256", "sm_100a", "dgrad", 1024, 4096, 64, 16384, False),
    ("d100_r1024_rows385", "sm_100a", "dgrad", 1024, 4096, 64, 24640, True),
    ("d100_r1024_rows386", "sm_100a", "dgrad", 1024, 4096, 64, 24704, True),
    ("d100_r1024_rows512", "sm_100a", "dgrad", 1024, 4096, 64, 32768, False),
    ("d100_r1024_rows513", "sm_100a", "dgrad", 1024, 4096, 64, 32832, True),
    ("d100_r1024_rows705", "sm_100a", "dgrad", 1024, 4096, 64, 45120, False),
    ("d100_r576_rows385", "sm_100a", "dgrad", 576, 4096, 64, 24640, True),
    ("d100_w3840_rows257", "sm_100a", "dgrad", 1024, 3840, 64, 16448, True),
    ("d100_w1792_rows257", "sm_100a", "dgrad", 1024, 1792, 64, 16448, False),
    ("d100_w4352_rows257", "sm_100a", "dgrad", 1024, 4352, 64, 16448, True),
    ("d100_w7424_rows257", "sm_100a", "dgrad", 1024, 7424, 64, 16448, False),
    ("d100_e1_rows385", "sm_100a", "dgrad", 576, 4096, 1, 385, True),
    ("d100_e128_rows320", "sm_100a", "dgrad", 768, 4096, 128, 40960, True),
    ("d107_r1024_rows257", "sm_107a", "dgrad", 1024, 4096, 64, 16448, False),
)

#: The grid: reductions and rows per group at and around the bands' ends and the bounds of
#: ``wide_main_bands`` (the widths of the other grids).
SWAP_REDUCTIONS = (
    512,
    576,
    640,
    704,
    1024,
    1088,
    2048,
    2112,
    2560,
    2624,
    2688,
    3072,
    3584,
    3648,
    3712,
    3776,
    4096,
)
SWAP_GRID_ROWS = (
    1,
    64,
    128,
    255,
    256,
    257,
    320,
    385,
    386,
    512,
    513,
    640,
    768,
    769,
    800,
    801,
    832,
    833,
    1024,
    4097,
)
#: The groups of the grid: :data:`GRID_GROUPS` and group counts whose calls pass the third band's
#: rows bound inside its rows per group (128 x 256 = 32768 rows; 128 x 257 and 192 x 255 past it).
SWAP_GRID_GROUPS = (*GRID_GROUPS, 128, 192, 256)


def _plain(c) -> dict:
    """The constants without the swapped-tail bands: the stage a call takes without them."""
    return dict(c, swap_tail_bands={})


def _swap_oracle(
    arch: str, op: str, red: int, width: int, groups: int, sum_m: int, stage: str, c
) -> bool:
    """The measured bands, written out from :data:`SWAP_BANDS`, for a call in one launch that takes
    ``stage`` without them (``main``, or a wide stage the band names)."""
    rows = sum_m // max(groups, 1)
    return any(
        band["min_reduction"] <= red <= band["max_reduction"]
        and band["min_width"] <= width <= band["max_width"]
        and band.get("min_rows_per_group", 0) <= rows
        and rows <= band.get("max_rows_per_group", rows)
        and sum_m <= band.get("max_rows", sum_m)
        and (stage == "main" or stage in band.get("stages", ()))
        for band in SWAP_BANDS.get(arch, {}).get(op, ())
    ) and sum_m * width <= int(c["int32_elems"])


def check_swap_constants(P: ds.Package) -> None:
    """The constants are the measured bands: known keys, ordered reductions that are positive
    multiples of the k step, widths that are multiples of the 256-column tile and a positive rows
    bound where a band names one, named only for the
    data gradient on an architecture with a wide data-gradient tile whose route (and its lead twin)
    serves ``main_sw``, and named stages that are wide stages of the route there; the forward route
    serves no ``main_sw`` stage."""
    c = P.constants
    assert c["swap_tail_bands"] == SWAP_BANDS
    step, block_n = int(c["block_k"]), int(c["block_n"])
    for arch, ops in c["swap_tail_bands"].items():
        for op, bands in ops.items():
            assert op == "dgrad" and arch in c["wide_dgrad_archs"], (arch, op)
            name = P.jit.record_name(op)
            assert P.jit.stage_served(name, SW, arch), (arch, op)
            assert P.jit.stage_served(P.jit.lead_route(name), SW, arch), (arch, op)
            for band in bands:
                assert set(band) <= SWAP_BAND_KEYS, (arch, op, band)
                lo, hi = int(band["min_reduction"]), int(band["max_reduction"])
                assert 0 < lo <= hi and lo % step == 0 and hi % step == 0, (arch, op)
                w_lo, w_hi = int(band["min_width"]), int(band["max_width"])
                assert 0 < w_lo <= w_hi, (arch, op)
                assert w_lo % block_n == 0 and w_hi % block_n == 0, (arch, op)
                r_lo = int(band.get("min_rows_per_group", 0))
                r_hi = int(band.get("max_rows_per_group", r_lo))
                assert 0 <= r_lo <= r_hi, (arch, op)
                assert int(band.get("max_rows", 1)) > 0, (arch, op)
                for stage in band.get("stages", ()):
                    assert stage.startswith("main_wide"), (arch, op, stage)
                    assert P.jit.stage_served(name, stage, arch), (arch, op, stage)
    fwd = P.jit.record_name("fwd")
    for arch in P.jit.ROUTES[fwd]["arches"]:
        assert not P.jit.stage_served(fwd, SW, arch), arch


def check_swap_edge(P: ds.Package, case) -> None:
    """One :data:`SWAP_EDGES` case: ``swapped_tails`` (for the stage the call takes without the
    bands) and the oracle agree with the table; the call takes ``main_sw`` with the 256-column tile
    where a band holds, else the stage it takes without the bands."""
    label, arch, op, red, width, groups, sum_m, want = case
    c = P.constants
    n, k = _dims(op, red, width)
    name = P.jit.record_name(op)
    base = _stage(P, op, arch, red, width, groups, sum_m, _plain(c))
    got = _stage(P, op, arch, red, width, groups, sum_m, c)
    rule = P.cb.swapped_tails(name, op, n, k, arch, sum_m, groups, c, stage=base[0])
    assert rule == want, (label, base)
    assert _swap_oracle(arch, op, red, width, groups, sum_m, base[0], c) == want, label
    if want:
        assert got == (SW, int(c["block_n"])), (label, got, base)
    else:
        assert got == base, (label, got, base)


def check_swap_bases(P: ds.Package) -> None:
    """Without the bands, the in-band edges take ``main`` (at most 512 rows per group at N 576 to
    2560, or an output width that is no multiple of 512) and ``main_wide`` (513 to 832 rows per
    group, or N past 2560, at an output width that is a multiple of 512): the bands replace both.
    The sm_100a edges take ``main_wide`` below N 1024 and ``main_wide_ts22`` at N 1024."""
    c = _plain(P.constants)
    bases = {}
    for label, arch, op, red, width, groups, sum_m, want in SWAP_EDGES:
        if want:
            bases[label] = _stage(P, op, arch, red, width, groups, sum_m, c)[0]
    assert bases["d103_r576_rows512"] == "main", bases
    assert bases["d103_r1024_rows257"] == "main", bases
    assert bases["d103_r1024_rows513"] == "main_wide", bases
    assert bases["d103_r1024_rows768"] == "main_wide", bases
    assert bases["d103_r2624_rows257"] == "main_wide", bases
    assert bases["d103_r3584_rows257"] == "main_wide", bases
    assert bases["d103_r1024_rows800"] == "main_wide", bases
    assert bases["d103_w1280_rows800"] == "main", bases
    assert bases["d103_r1024_rows832"] == "main_wide", bases
    assert bases["d103_w1280_rows832"] == "main", bases
    assert bases["d103_r3648_rows257"] == "main_wide", bases
    assert bases["d103_r3648_w4352"] == "main", bases
    assert bases["d103_r3712_sum32768"] == "main_wide", bases
    assert bases["d103_w1280"] == "main", bases
    assert bases["d103_w1280_rows768"] == "main", bases
    sm103 = {v for label, v in bases.items() if label.startswith("d103")}
    assert sm103 == {"main", "main_wide"}, bases
    assert bases["d100_r576_rows257"] == "main_wide", bases
    assert bases["d100_r1024_rows257"] == "main_wide_ts22", bases
    assert bases["d100_r1024_rows385"] == "main_wide_ts22", bases
    sm100 = {v for label, v in bases.items() if label.startswith("d100")}
    assert sm100 == {"main", "main_wide", "main_wide_ts22"}, bases


def check_swap_grid(P: ds.Package, arch: str) -> None:
    """Over the grid (:data:`GRID_WIDTHS` x :data:`SWAP_REDUCTIONS` x :data:`SWAP_GRID_GROUPS` x
    :data:`SWAP_GRID_ROWS`, both ops): a call's stage with the bands differs from its stage without
    them exactly where the oracle holds for that stage, and there it is ``main_sw`` with the
    256-column tile; an architecture without bands never changes."""
    c = P.constants
    plain = _plain(c)
    changed = {op: 0 for op in ROW_OPS}
    grid = itertools.product(
        ROW_OPS, GRID_WIDTHS, SWAP_REDUCTIONS, SWAP_GRID_GROUPS, SWAP_GRID_ROWS
    )
    for op, width, red, groups, rows in grid:
        sum_m = rows * groups
        got = _stage(P, op, arch, red, width, groups, sum_m, c)
        base = _stage(P, op, arch, red, width, groups, sum_m, plain)
        want = _swap_oracle(arch, op, red, width, groups, sum_m, base[0], c)
        what = (op, arch, red, width, groups, rows, got, base)
        if want:
            assert got == (SW, int(c["block_n"])), what
            changed[op] += 1
        else:
            assert got == base, what
    expect = {op: op in SWAP_BANDS.get(arch, {}) for op in ROW_OPS}
    assert {op: n > 0 for op, n in changed.items()} == expect, (arch, changed)


def check_swap_unserved(monkeypatch, P: ds.Package) -> None:
    """Where the route serves no ``main_sw`` stage, a call in a band takes the stage it takes
    without the bands."""
    c = P.constants
    monkeypatch.setattr(
        P.cb,
        "stage_served",
        lambda name, stage, arch, _real=P.cb.stage_served: (
            stage != SW and _real(name, stage, arch)
        ),
    )
    checked = 0
    for label, arch, op, red, width, groups, sum_m, want in SWAP_EDGES:
        if want:
            got = _stage(P, op, arch, red, width, groups, sum_m, c)
            base = _stage(P, op, arch, red, width, groups, sum_m, _plain(c))
            assert got == base and got[0] != SW, (label, got, base)
            checked += 1
    assert checked


#: The calls of the binding check: (label, reduction, output width, groups, sum_m) of the in-band
#: edges that take ``main`` and ``main_wide`` without the bands, and the first one over 2^31 output
#: elements (row chunks of the stage it takes without the bands).
SWAP_BIND_CALLS = (
    ("main_r576", 576, 4096, 64, 32768),
    ("main_r2560", 2560, 4096, 64, 20480),
    ("wide_r1024_rows768", 1024, 4096, 64, 49152),
    ("wide_r2624", 2624, 4096, 64, 16448),
    ("main_w1280", 1024, 1280, 64, 16448),
    ("wide_r3584", 3584, 4096, 64, 16448),
    ("wide_r1024_rows800", 1024, 4096, 64, 51200),
    ("wide_r1024_rows832", 1024, 4096, 64, 53248),
    ("wide_r3648", 3648, 4096, 64, 16448),
    ("wide_r3712_sum32768", 3712, 4096, 64, 32768),
    ("chunked_rows750", 1024, 7168, 400, 300000),
)

#: The sm_100a calls of the binding check (148 SMs): the band's corners at 64 groups, taking the
#: posted twins of ``main_wide`` (N 576) and ``main_wide_ts22`` (N 1024) without it.
SWAP_BIND_CALLS_SM100 = (
    ("wide_r576_rows257", 576, 4096, 64, 16448),
    ("ts22_r1024_rows257", 1024, 4096, 64, 16448),
    ("wide_r576_rows385", 576, 4096, 64, 24640),
    ("ts22_r1024_rows385", 1024, 4096, 64, 24640),
)


def check_swap_binding(monkeypatch, P: ds.Package) -> None:
    """On meta tensors (a 152-SM sm_103a device for :data:`SWAP_BIND_CALLS`, a 148-SM sm_100a device
    for :data:`SWAP_BIND_CALLS_SM100`): each call in one launch
    binds ``main_sw`` with the 256-column tile on the route for an ``[E]`` table and on its lead twin
    for an ``m_indptr`` table; with the bands cleared it binds the
    stage it takes without them (``main``, or the posted twin of ``main_wide``); the call over 2^31
    output elements binds the row chunks of that stage either way."""
    ds.ensure_lead_registry(monkeypatch, P)
    meta = torch.device("meta")
    bf16 = torch.bfloat16
    c = P.constants
    block_n = int(c["block_n"])
    op = "dgrad"
    name = P.jit.record_name(op)
    checked = {True: 0, False: 0}
    devices = (
        ("sm_103a", 152, SWAP_BIND_CALLS),
        ("sm_100a", 148, SWAP_BIND_CALLS_SM100),
    )
    calls = [(arch, sms, *call) for arch, sms, group in devices for call in group]
    for arch, sms, label, red, width, groups, rows in calls:
        n, k = _dims(op, red, width)
        chunked = rows * width > int(c["int32_elems"])
        base = _stage(P, op, arch, red, width, groups, rows, _plain(c))
        for bands_on in (True, False):
            with monkeypatch.context() as scope:
                scope.setitem(c, "rows64_stages", {})
                if not bands_on:
                    scope.setitem(c, "swap_tail_bands", {})
                ds.fake_device(scope, P, arch, sms)
                binds = ds.record_binds(scope, P)
                a = torch.empty(rows, n, dtype=bf16, device=meta)
                w = torch.empty(groups, n, k, dtype=bf16, device=meta)
                for lead in (False, True):
                    binds.clear()
                    entries = groups + 1 if lead else groups
                    table = torch.empty(entries, dtype=torch.int32, device=meta)
                    launch = P.prepare[op](a, w, table)
                    route = P.jit.lead_route(name) if lead else name
                    what = (label, rows, lead, bands_on, launch.stages)
                    assert binds, what
                    assert all(b == route for b, _, _ in binds), what
                    count = int(launch.plan["launches"])
                    assert (count > 1) == chunked, what
                    on = bands_on and not chunked
                    stage = SW if on else base[0]
                    assert ds.unposted(P, launch.stages) == (stage,) * count, what
                    tile = block_n if on else base[1]
                    assert launch.plan["tile_n"] == tile, what
                    checked[on] += 1
    assert checked[True] and checked[False], checked


#: Ragged group sizes of the GPU check (one empty group, groups that end in a tail tile of 1 to 255
#: rows and groups of whole 256-row tiles): averages of 297, 539, 777, 350 and 805 rows per group.
SWAP_BITS_SIZES = (
    (513, 0, 257, 1, 256, 383, 129, 511, 255, 768, 200),
    (1025, 0, 513, 767, 640, 300, 1, 768, 257, 639, 1023),
    (1025, 0, 513, 767, 1600, 300, 1, 768, 1281, 1279, 1023),
    (385, 0, 300, 1, 512, 385, 129, 640, 255, 768, 475),
    (1025, 0, 513, 767, 1600, 600, 1, 768, 1281, 1279, 1023),
)

#: The (reduction, output width) of the GPU check: the ends of the bands and a reduction between.
SWAP_BITS_DIMS = (
    (576, 2048),
    (576, 4096),
    (1024, 4096),
    (2624, 2048),
    (1024, 1280),
    (3584, 2048),
    (3648, 2048),
    (3712, 4352),
)


def check_swap_bits(P: ds.Package, op: str) -> None:
    """GPU: a call in a band of the device's architecture takes ``main_sw`` and gives the bits of the
    same call with the bands cleared (``main``, or the posted twin of ``main_wide``) for an ``[E]``
    table and an ``m_indptr`` slice, leaves the stream's ``sched`` at rest, and gives the same bits
    on a second launch and from two replays of one CUDA graph that captured it
    (:data:`SWAP_BITS_SIZES` x :data:`SWAP_BITS_DIMS`)."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    if not SWAP_BANDS.get(arch, {}).get(op):
        pytest.skip(f"no swapped-tail band for {op} on {arch}")
    c = P.constants
    checked = 0
    for sizes in SWAP_BITS_SIZES:
        rows = sum(sizes)
        for red, width in SWAP_BITS_DIMS:
            if not _swap_oracle(arch, op, red, width, len(sizes), rows, "main", c):
                continue
            n, k = _dims(op, red, width)
            gen = torch.Generator(device="cpu").manual_seed(red + rows)
            a = torch.randn(rows, n, generator=gen).to(device, torch.bfloat16)
            w = (torch.randn(len(sizes), n, k, generator=gen) / 16).to(
                device, torch.bfloat16
            )
            ends = (
                torch.tensor(sizes, dtype=torch.int32)
                .cumsum(0, dtype=torch.int32)
                .to(device)
            )
            indptr = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), ends])
            for label, table in (("[E]", ends), ("m_indptr", indptr)):
                what = f"{op} {arch} {red} {width} {rows} {label}"
                launch = P.prepare[op](a, w, table)
                assert launch.stages == (SW,), (what, launch.stages)
                with pytest.MonkeyPatch.context() as off:
                    off.setitem(c, "swap_tail_bands", {})
                    ref = P.prepare[op](a, w, table)
                assert SW not in ref.stages, (what, ref.stages)
                ref.launch()
                launch.launch()
                torch.cuda.synchronize(device)
                ds.assert_same_bits(launch.out, ref.out, what)
                sched = P.cb.stream_workspace("sched", device)
                assert sched is not None, what
                words = [v & 0xFFFFFFFF for v in sched[:3].view(torch.int32).tolist()]
                assert words == [int(v) for v in c["sched_rest"]], what
                first = launch.out.clone()
                ds.fill_word(launch.out, ds.SENTINEL[torch.bfloat16])
                launch.launch()
                torch.cuda.synchronize(device)
                ds.assert_same_bits(launch.out, first, f"{what}: second launch")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    launch.launch()
                for replay in range(2):
                    ds.fill_word(launch.out, ds.SENTINEL[torch.bfloat16])
                    graph.replay()
                    torch.cuda.synchronize(device)
                    ds.assert_same_bits(
                        launch.out, first, f"{what}: graph replay {replay}"
                    )
                del graph
                checked += 1
    assert checked
