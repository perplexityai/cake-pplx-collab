# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION
"""Wide outputs of the ragged MoE grouped GEMM packages: the checks the deterministic and the
non-deterministic suites share (``tests/experimental/test_cake_moe_grouped_gemm_{det,nondet}_train_wide_rows.py``).

A wide output is a forward or data-gradient ``out`` whose span ``sum_m * out.stride(0)`` passes
``int32_elems`` (2^31 - 1) elements, the kernels' 32-bit element addressing.  On the architectures of
``wide_rows_archs`` the host launches the stage selected on the whole call once per row chunk
(``cake_backend.row_chunks``; ``cake_backend`` module docstring, wide outputs), each chunk with its row
table computed on the device; on the other architectures it refuses the call.

On the CPU: the chunk arithmetic (:func:`check_row_chunks`), the row tables a chunk computes against the
rows of each group in the chunk (:func:`check_row_tables`), the plan and binding of a call within the span
(one launch, bound as a call that never chunks: :func:`check_within_span`), the binding of a wide call on
meta tensors (:func:`check_wide_binding`), the order of a wide call's launch: every chunk's stream
workspaces first, then each chunk's row table right before its launch (:func:`check_launch_order`), and
the refusals (:func:`check_refusals`).

On a GPU (an architecture of ``wide_rows_archs``, but :func:`check_forced_chunks`, which runs on every
architecture):

* :func:`check_forced_chunks`: ``int32_elems`` lowered so that a small call takes several chunks; every
  forward and data-gradient stage the route serves, ``[E]`` and ``m_indptr`` tables, a chunk of no row and
  a first group past the first chunk give the bits of the same call in one launch;
* :func:`check_chunk_limits`: ``int32_elems`` lowered to :data:`LIMIT_ROWS` rows; one row below, at and
  one row above 1, 2 and 3 times that limit, with zero-row groups at row 0, at every chunk start and at
  the end, a two-row group across every chunk start and rows of no group after the last group, both row
  tables: the chunked call gives the bits of the same call in one launch eager, again on a second launch
  and from two replays of a CUDA graph that captured it, and leaves the rows of no group untouched;
* :func:`check_issue_rows`: the issue's shapes (4096 output columns over a reduction of 1024: the down
  projection's forward and the gate/up projection's data gradient) at 655,360 rows over 64 or 32 skewed
  groups (empty groups, one group of 90 % of the rows) and at the boundary row counts 524,287 (one
  launch), 524,288, 524,289 and 1,048,576 (2^32 elements): judged against the naive BF16 tier over the
  family's draws (:func:`cake_moe_judge.judge_draws`; the whole output poisoned with :data:`SENTINEL`
  before each launch, so an unwritten row fails its contract), and windows of rows (the first and last
  rows, each chunk boundary, row 524,288) bitwise against an independent call within the span over the
  window's rows alone (:func:`check_windows`); at 524,287 rows the one launch gives the bits of the same
  call in forced chunks; the same checks one row below, at and one row above twice the rows of one
  launch and at 524,286 rows (:data:`CHUNK_LIMIT_ROWS`);
* :func:`check_slice`: an ``m_indptr`` device slice (first entry above 0, a group across a chunk
  boundary) into ``out`` as a slice of a taller and wider buffer: bitwise the ``[E]`` call over the whole
  table on the slice's rows, every other element of the buffer untouched;
* :func:`check_dynamic_rows`: one prepared launch over device routings of 300,000, 524,288 and 655,360
  used rows, eager and replayed from one CUDA graph, under ``torch.cuda.set_sync_debug_mode("error")``:
  bitwise a fresh preparation per routing, the rows past the routing untouched, no program loaded
  after the first launch;
* :func:`check_checkpoint_block`: an MoE expert block (gate/up, ``silu(a) * b``, down) through the
  autograd entry under ``torch.utils.checkpoint(..., use_reentrant=False)``, bitwise the same block
  without the checkpoint (its data gradients and forward wide, its weight gradients reading operands of
  more than 2^31 elements); :func:`check_wgrad_operands` judges such a weight gradient against the
  naive BF16 tier;
* :func:`check_repeat`: three launches into outputs prefilled with zero words and with
  :data:`SENTINEL`, and a fresh preparation, give the same bits.

64-bit row twins (``rows64_stages``): where ``rows64_stages`` names the twin of a wide call's stage
and the route serves it, the host launches the twin once over the whole call instead of the stage in
row chunks (``main_r64`` of ``main``; ``main_wide_ts22_r64``, served on sm_100a, is named for no
stage, so a call that selects ``main_wide_ts22`` keeps its row chunks).  The chunk checks
above empty ``rows64_stages`` wherever they force or expect row chunks (:func:`no_rows64`), so they
keep checking the chunks; the checks of the issue's calls accept the twin's one launch where the host
binds it.  :func:`check_rows64_constants` holds the shipped twin constants and registry,
:func:`check_rows64_binding` the twin each wide call binds (meta tensors, every architecture) and
:func:`check_rows64_wide` each served twin at 524,288 rows bitwise against the same call in 32-bit
row chunks, both row tables, eager, on a second launch and from two replays of one CUDA graph.

``main_r64`` within the span (``main_r64_bands``): a call whose span fits and that a band of its
architecture and op holds launches ``main_r64`` with the 256-column tile in place of the stage it
selects.  :func:`check_main_r64_band_constants` holds the shipped bands,
:func:`check_main_r64_band_edge` the bands at their edges, :func:`check_main_r64_band_binding` the
bind of each call (meta tensors, every architecture, both row tables) and
:func:`check_main_r64_band_bits` such a call on a GPU bitwise against the same call with the bands
cleared (both row tables, eager, a second launch and two graph replays).  The forced stages of
:func:`cake_moe_device_slice.force_row_form` clear the bands.

One claim queue (``one_queue_fwd_min_rows``): on the architectures it names, a forward pass with the
512-column tile over at least that many rows passes every cluster to claim queue 0 (``c0 =
clusters``, ``c1 = 0``) in place of the even split; the split only orders the claims, so the bits do
not depend on it.  :func:`check_one_queue_constants` holds the shipped rows,
:func:`check_one_queue_edge` the rule at its edges, :func:`check_one_queue_binding` the split each
forward call binds (meta tensors, every architecture, both row tables) and
:func:`check_one_queue_bits` such a call on a GPU bitwise against the same call with the rule
cleared (both row tables, eager, a second launch and two graph replays).

Captured one claim queue (``one_queue_fwd_capture_min_rows``): on the architectures it names, a
forward pass with the 512-column tile over at least that many rows per launch and a group weight of
at most ``one_queue_fwd_capture_max_weight_elems`` elements plans ``capture_queue_split ==
"die_gated"`` and each launch keeps its capture slots; captured on a reserved workspace whose probed
split differs by at least ``one_queue_fwd_capture_min_pair_gap`` SM pairs, it passes every cluster
to claim queue 0 (``cake_moe_capture.py`` checks that split).  :func:`check_capture_one_queue_constants`
holds the shipped rule, :func:`check_capture_one_queue_edge` the rule at its edges and
:func:`check_capture_one_queue_binding` the slots each forward call binds (meta tensors, every
architecture, both row tables).

Each GPU check skips when the device has less free memory than it needs (:func:`require_memory`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import math
import random
import types
from collections.abc import Sequence
from typing import Any

import pytest
import torch
import torch.utils.checkpoint

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.cake.test_helpers.cake_moe_judge import OUTPUT_NAMES, judge_draws

ROW_OPS = ("fwd", "dgrad")
#: The output columns and the reduction of the issue's shapes: the down projection's forward
#: (``w [E, 4096, 1024]``) and the gate/up projection's data gradient (``w [E, 1024, 4096]``).
OUT_COLS = 4096
REDUCTION = 1024
#: The receive buffer of the issue, the most rows whose span fits at 4096 columns, and the boundary
#: row counts: that one (one launch), the next two and 2^20 (2^32 elements).
ISSUE_ROWS = 655_360
LAST_FIT = (2**31 - 1) // OUT_COLS
BOUNDARY_ROWS = (LAST_FIT, LAST_FIT + 1, LAST_FIT + 2, 1 << 20)
# One row below the rows of one launch, and one row below, at and one row above twice them (two
# chunks up to 2 * LAST_FIT rows, three past it).
CHUNK_LIMIT_ROWS = (LAST_FIT - 1, 2 * LAST_FIT - 1, 2 * LAST_FIT, 2 * LAST_FIT + 1)
#: The group counts of the issue (64 and 32 local experts).
ISSUE_GROUPS = (64, 32)
#: The share of the rows the dominant group of a skewed distribution holds.
DOMINANT_FRACTION = 0.9
#: Rows on each side of a window centre (:func:`check_windows`).
WINDOW = 512
#: The forced chunks (:func:`check_forced_chunks`): groups with empty and one-row groups, rows of no
#: group after them (a whole chunk of them), the columns and the rows per chunk.
FORCED_SIZES = (0, 700, 1, 2900, 0, 1500, 333, 1200)
FORCED_TAIL = 1000
FORCED_OUT_COLS = 1024
FORCED_REDUCTION = 512
FORCED_CHUNK_ROWS = 1000
# The row limit of :func:`check_chunk_limits` (``int32_elems`` lowered to this many rows of
# :data:`FORCED_OUT_COLS` columns) and the multiples of it whose neighbours it calls.
LIMIT_ROWS = 1000
LIMIT_MULTIPLES = (1, 2, 3)
#: The routings of :func:`check_dynamic_rows`: rows used and the seed of their skewed groups.
DYNAMIC_ROUTINGS = ((300_000, 1), (LAST_FIT + 1, 2), (ISSUE_ROWS, 3))
GIB = 1 << 30
BF16 = torch.bfloat16


# ---------------------------------------------------------------------------
# Shapes, groups and operands
# ---------------------------------------------------------------------------


def dims(
    op: str, out_cols: int = OUT_COLS, reduction: int = REDUCTION
) -> tuple[int, int, int]:
    """``(N, K, columns of the row operand)`` of ``op`` with ``out_cols`` output columns over a
    reduction of ``reduction`` (``w [E, N, K]``; the forward's row operand is ``x [rows, K]``, the data
    gradient's ``g [rows, N]``)."""
    if op == "fwd":
        return out_cols, reduction, reduction
    return reduction, out_cols, reduction


def sizes(rows: int, groups: int, dist: str = "skewed", seed: int = 260) -> list[int]:
    """``groups`` group sizes summing to ``rows``: ``"balanced"`` (equal, the first ``rows % groups`` one
    row more) or ``"skewed"``: one group of ``round(0.9 * rows)`` rows, ``max(2, groups // 8)`` empty
    groups and the rest ragged (log-normal weights, at least one row each), the indices drawn from
    ``seed``."""
    if dist == "balanced":
        q, r = divmod(rows, groups)
        return [q + (1 if e < r else 0) for e in range(groups)]
    rng = random.Random(seed * 1_000_003 + rows * 131 + groups)
    order = list(range(groups))
    rng.shuffle(order)
    dominant, empty = order[0], set(order[1 : 1 + max(2, groups // 8)])
    rest = [e for e in range(groups) if e != dominant and e not in empty]
    big = round(DOMINANT_FRACTION * rows)
    left = rows - big
    out = [0] * groups
    out[dominant] = big
    weights = [math.exp(rng.gauss(0.0, 1.5)) for _ in rest]
    total = sum(weights)
    parts = [1 + int((left - len(rest)) * x / total) for x in weights]
    for _ in range(left - sum(parts)):
        parts[rng.randrange(len(rest))] += 1
    for e, part in zip(rest, parts, strict=True):
        out[e] = part
    assert sum(out) == rows and min(out) >= 0
    return out


def bounds(group_sizes: Sequence[int], first: int = 0) -> list[tuple[int, int]]:
    """``(start, end)`` rows of each group, the first from row ``first``."""
    out, row = [], first
    for size in group_sizes:
        out.append((row, row + size))
        row += size
    return out


def ends(
    group_sizes: Sequence[int], device, *, first: int | None = None
) -> torch.Tensor:
    """The device row table of ``group_sizes``: ``offs[E]`` (cumulative ends), or with ``first``
    the ``m_indptr[E + 1]`` whose groups start at row ``first``."""
    table = [] if first is None else [first]
    row = 0 if first is None else first
    for size in group_sizes:
        row += size
        table.append(row)
    return torch.tensor(table, dtype=torch.int32, device=device)


def fill_operands(op: str, a: torch.Tensor, w: torch.Tensor, seed: int) -> None:
    """Draw the row operand ``a`` and ``w [E, N, K]`` in place from ``seed`` (BF16 normal; ``x`` and ``w``
    scaled by ``1 / sqrt(K)`` as in the sibling suites)."""
    gen = torch.Generator(device=a.device).manual_seed(seed)
    scale = 1.0 / math.sqrt(w.shape[2])
    a.normal_(generator=gen)
    w.normal_(generator=gen).mul_(scale)
    if op == "fwd":
        a.mul_(scale)


def operands(
    op: str,
    rows: int,
    groups: int,
    device,
    seed: int,
    *,
    out_cols: int = OUT_COLS,
    reduction: int = REDUCTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(a, w)``: the row operand ``[rows, cols]`` and ``w [groups, N, K]`` of ``op``
    (:func:`dims`), drawn from ``seed`` (:func:`fill_operands`)."""
    n, k, cols = dims(op, out_cols, reduction)
    a = torch.empty(rows, cols, dtype=BF16, device=device)
    w = torch.empty(groups, n, k, dtype=BF16, device=device)
    fill_operands(op, a, w, seed)
    return a, w


def out_cols_of(op: str, w: torch.Tensor) -> int:
    """The output columns of ``op`` with weights ``w [E, N, K]``."""
    return int(w.shape[1] if op == "fwd" else w.shape[2])


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------


def require_memory(device, gib: float) -> None:
    """Skip unless ``device`` has ``gib`` GiB free (after torch returns its cached blocks)."""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free, _total = torch.cuda.mem_get_info(device)
    if free < gib * GIB:
        pytest.skip(
            f"needs {gib:.0f} GiB of free device memory, {free / GIB:.1f} GiB free"
        )


def require_wide(P: ds.Package, *ops: str) -> tuple[torch.device, str]:
    """The CUDA device and its architecture, after skipping unless the package serves ``ops`` there
    (:func:`cake_moe_device_slice.require`) and lists the architecture in ``wide_rows_archs``."""
    device = ds.require(P, *ops)
    arch = ds.arch_of(P, device)
    if arch not in P.constants["wide_rows_archs"]:
        pytest.skip(
            f"wide outputs are refused on {arch} (not in wide_rows_archs): their row chunks are not "
            "validated there"
        )
    return device, arch


def no_rows64(scope, P: ds.Package) -> None:
    """Under ``scope`` (a monkeypatch context) the host binds no 64-bit row twin: every wide call
    launches its stage in row chunks."""
    scope.setitem(P.constants, "rows64_stages", {})


def rows64_twins(P: ds.Package) -> set[str]:
    """The 64-bit row twin stages the shipped constants name on any architecture."""
    return {
        twin
        for table in P.constants["rows64_stages"].values()
        for twin in table.values()
    }


def binds_rows64(P: ds.Package, launch) -> bool:
    """Whether ``launch`` binds a 64-bit row twin (one launch over the whole call)."""
    return bool(launch.stages) and ds.unposted(P, launch.stages)[0] in rows64_twins(P)


def wide_record(launch) -> dict[str, Any]:
    """:func:`cake_moe_device_slice.launch_record` with the row chunks, for ``record_property``."""
    record = ds.launch_record(launch)
    record["launches"] = launch.plan["launches"]
    if "row_chunks" in launch.plan:
        record["row_chunks"] = [list(c) for c in launch.plan["row_chunks"]]
    return record


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def check_constants(P: ds.Package) -> None:
    """The shipped constants chunk on sm_100a, sm_103a and sm_107a, at the 32-bit element limit."""
    c = P.constants
    assert c["wide_rows_archs"] == ["sm_100a", "sm_103a", "sm_107a"], c[
        "wide_rows_archs"
    ]
    assert int(c["int32_elems"]) == 2**31 - 1


def check_row_chunks(P: ds.Package) -> None:
    """``row_chunks``: the issue's row counts, and over a grid of rows and pitches the chunks tile the
    rows in order, each fits the span, there are ``ceil(sum_m / R)`` of them, all but the last of
    ``ceil(sum_m / n)`` rows; one chunk when the span fits; a pitch past the span is refused."""
    row_chunks = P.cb.row_chunks
    span = int(P.constants["int32_elems"])
    assert row_chunks(ISSUE_ROWS, OUT_COLS, span) == ((0, 327_680), (327_680, 327_680))
    assert row_chunks(LAST_FIT, OUT_COLS, span) == ((0, LAST_FIT),)
    assert row_chunks(LAST_FIT + 1, OUT_COLS, span) == (
        (0, 262_144),
        (262_144, 262_144),
    )
    assert row_chunks(LAST_FIT + 2, OUT_COLS, span) == (
        (0, 262_145),
        (262_145, 262_144),
    )
    assert row_chunks(1 << 20, OUT_COLS, span) == (
        (0, 349_526),
        (349_526, 349_526),
        (699_052, 349_524),
    )
    assert row_chunks(699_060, OUT_COLS + 64, span) == (
        (0, 349_530),
        (349_530, 349_530),
    )
    for ldc in (1, 7, 256, 4096, 4160, 7168, 1 << 20):
        most = span // ldc
        for sum_m in (
            0,
            1,
            most - 1,
            most,
            most + 1,
            2 * most,
            2 * most + 1,
            5 * most + 3,
        ):
            chunks = row_chunks(sum_m, ldc, span)
            what = (sum_m, ldc, chunks[:3])
            count = max(1, -(-sum_m // most))
            assert len(chunks) == count, what
            rows = -(-sum_m // count)
            row = 0
            for i, (start, r) in enumerate(chunks):
                assert start == row and r * ldc <= span, what
                assert r == rows or (i == count - 1 and r <= rows), what
                row += r
            assert row == sum_m, what
    with pytest.raises(ValueError, match="row stride exceeds"):
        row_chunks(2, span + 1, span)


def _group_rows(lo: int, hi: int, start: int, rows: int) -> int:
    """Rows of the group ``[lo, hi)`` inside the chunk ``[start, start + rows)``."""
    return max(0, min(hi, start + rows) - max(lo, start))


def check_row_tables(P: ds.Package) -> None:
    """``_RowChunkTable.fill`` on host tensors: for ``[E]`` and ``m_indptr`` tables (empty groups, a first
    entry above 0, rows of no group after the last group) and every chunk of several chunkings, group
    ``e`` of the chunk's table holds exactly the rows of group ``e`` inside the chunk, from its first
    row less the chunk's start; the caller's table is unchanged."""
    cb = P.cb
    rng = random.Random(7)
    layouts = [
        ([0, 700, 1, 2900, 0, 1500, 333, 1200], 0, 1000),
        ([5, 0, 0, 9000, 17, 0], 2500, 300),
        ([4000], 0, 0),
        ([0, 0, 0], 100, 50),
        ([2, 0, 3], 1, 2),
        ([rng.randrange(0, 900) for _ in range(40)], 1234, 777),
    ]
    for group_sizes, first, tail in layouts:
        total = first + sum(group_sizes) + tail
        for lead in (False, True):
            if not lead and first:
                continue
            if lead:
                table = ends(group_sizes, "cpu", first=first)
                spans = bounds(group_sizes, first)
            else:
                table = ends(group_sizes, "cpu")
                spans = bounds(group_sizes)
            keep = table.clone()
            for most in (1, 7, 333, 1000, max(1, total // 2), total, total + 1):
                if -(-total // most) > 64:
                    continue
                for start, rows in cb.row_chunks(total, 1, most):
                    buffer = torch.full_like(table, -12345)
                    cb._RowChunkTable(table, start, rows, buffer).fill()
                    got = buffer.tolist()
                    what = (group_sizes, first, tail, lead, most, start, rows, got)
                    assert all(0 <= v <= rows for v in got), what
                    for e, (lo, hi) in enumerate(spans):
                        if lead:
                            c_lo, c_hi = got[e], got[e + 1]
                        else:
                            c_lo, c_hi = (got[e - 1] if e else 0), got[e]
                        count = _group_rows(lo, hi, start, rows)
                        assert c_hi - c_lo == count, (e, what)
                        if count:
                            assert c_lo == max(lo, start) - start, (e, what)
            assert torch.equal(table, keep)


def meta_call(
    P: ds.Package,
    op: str,
    rows: int,
    groups: int,
    *,
    lead: bool = False,
    out_cols: int = OUT_COLS,
    reduction: int = REDUCTION,
    row_pad: int = 0,
):
    """Prepare ``op`` on meta tensors (under :func:`cake_moe_device_slice.fake_device`): ``rows`` rows,
    ``groups`` groups, an ``[E]`` table or (``lead``) an ``m_indptr`` view into a larger table, ``out``
    rows of ``out_cols + row_pad`` elements.  Returns ``(launch, a, w, table, out)``."""
    meta = torch.device("meta")
    n, k, cols = dims(op, out_cols, reduction)
    a = torch.empty(rows, cols, dtype=BF16, device=meta)
    w = torch.empty(groups, n, k, dtype=BF16, device=meta)
    if lead:
        table = torch.empty(groups + 3, dtype=torch.int32, device=meta)[1 : groups + 2]
    else:
        table = torch.empty(groups, dtype=torch.int32, device=meta)
    out = torch.empty(rows, out_cols + row_pad, dtype=BF16, device=meta)[:, :out_cols]
    return P.prepare[op](a, w, table, out=out), a, w, table, out


def _plan(
    P: ds.Package, op: str, rows: int, groups: int, sms: int, arch: str, n: int, k: int
):
    """``(stage, plan)`` of one launch of ``op`` over ``rows`` rows (the host's choice)."""
    cb, c = P.cb, P.constants
    name = P.jit.select_module(op, arch)
    stage, tile_n = cb.select_row_stage(
        name, op, n, k, arch, c, sum_m=rows, num_groups=groups
    )
    plan = cb.plan_fwd_dgrad(
        op,
        sum_m=rows,
        num_groups=groups,
        n=n,
        k=k,
        sm_count=sms,
        tile_n=tile_n,
        constants=c,
        arch=arch,
    )
    return stage, plan


def check_within_span(monkeypatch, P: ds.Package, op: str) -> None:
    """A call whose span fits (up to 524,287 rows of 4096 columns, every architecture) plans and binds
    one launch as a call that never chunks: the plan of ``plan_fwd_dgrad`` (no ``row_chunks``), one
    stage, no row table and no buffer, the operands, ``out`` and the caller's table themselves."""
    ds.ensure_lead_registry(monkeypatch, P)
    n, k, _cols = dims(op)
    for arch in ds.ARCHES:
        for sms in (148, 152, 216):
            with monkeypatch.context() as scope:
                ds.fake_device(scope, P, arch, sms)
                binds = ds.record_binds(scope, P)
                for rows in (1, 300_000, LAST_FIT):
                    for groups in ISSUE_GROUPS:
                        for lead in (False, True):
                            binds.clear()
                            launch, a, w, table, out = meta_call(
                                P, op, rows, groups, lead=lead
                            )
                            what = (arch, sms, op, rows, groups, lead)
                            stage, plan = _plan(P, op, rows, groups, sms, arch, n, k)
                            assert launch.plan == plan, (what, launch.plan, plan)
                            assert ds.unposted(P, launch.stages) == (stage,), what
                            assert (
                                launch.row_tables == () and launch.workspaces == ()
                            ), what
                            assert len(binds) == 1, what
                            kwargs = binds[0][2]
                            assert kwargs["A"] is a and kwargs["B"] is w, what
                            assert kwargs["C"] is out, what
                            assert kwargs["sum_m"] == rows, what
                            assert kwargs["ldc"] == out.stride(0), what
                            assert kwargs["grid"] == plan["grid"], what
                            assert (kwargs["c0"], kwargs["c1"]) == (
                                plan["c0"],
                                plan["c1"],
                            )
                            if lead:
                                ds.assert_m_begin_view(binds, table, str(what))
                            else:
                                assert (
                                    kwargs["offs"] is table and "m_begin" not in kwargs
                                )


#: The wide calls of :func:`check_wide_binding`: rows and the padding of each row of ``out``.
WIDE_BINDING_CASES = (
    (LAST_FIT + 1, 0),
    (ISSUE_ROWS, 0),
    (1 << 20, 0),
    (ISSUE_ROWS, 64),
)


def _assert_wide_binds(
    P: ds.Package, op, arch, sms, rows, groups, lead, row_pad, binds
):
    """One case of :func:`check_wide_binding` (``binds`` empty before it)."""
    span = int(P.constants["int32_elems"])
    n, k, cols = dims(op)
    launch, a, w, table, out = meta_call(
        P, op, rows, groups, lead=lead, row_pad=row_pad
    )
    what = (arch, sms, op, rows, row_pad, groups, lead)
    ldc = out.stride(0)
    chunks = P.cb.row_chunks(rows, ldc, span)
    assert len(chunks) >= 2, what
    stage, plan = _plan(P, op, rows, groups, sms, arch, n, k)
    plans = [_plan(P, op, r, groups, sms, arch, n, k)[1] for _s, r in chunks]
    grids = tuple(p["grid"] for p in plans)
    want = dict(plan, launches=len(chunks), row_chunks=chunks, grids=grids)
    assert launch.plan == want, (what, launch.plan)
    assert ds.unposted(P, launch.stages) == (stage,) * len(chunks), what
    assert len(binds) == len(chunks) == len(launch.row_tables), what
    name = P.jit.select_module(op, arch)
    route = P.jit.lead_route(name) if lead else name
    assert launch.bound_routes == (route,) * len(chunks), what
    buffers = tuple(rt.buffer for rt in launch.row_tables)
    assert launch.workspaces == buffers, what
    for (start, r), cplan, (bname, bstage, kw), rt in zip(
        chunks, plans, binds, launch.row_tables, strict=True
    ):
        where = (what, start, r)
        assert bname == route and ds.unposted(P, (bstage,))[0] == stage, where
        assert kw["A"].shape == (r, cols), where
        assert kw["A"].storage_offset() == start * a.stride(0), where
        assert kw["B"] is w, where
        # a dense out's rows, else the flat span of the rows
        span_shape = ((r - 1) * ldc + OUT_COLS,) if row_pad else (r, OUT_COLS)
        assert kw["C"].shape == span_shape, where
        assert kw["C"].storage_offset() == start * ldc, where
        assert kw["sum_m"] == r and kw["ldc"] == ldc, where
        assert kw["grid"] == cplan["grid"], where
        assert (kw["c0"], kw["c1"]) == (cplan["c0"], cplan["c1"]), where
        assert rt.table is table and (rt.start, rt.rows) == (start, r), where
        buf = rt.buffer
        assert buf.shape == table.shape and buf.dtype == torch.int32, where
        if lead:
            assert kw["m_begin"]._base is buf and kw["offs"]._base is buf, where
            assert kw["m_begin"].storage_offset() == 0, where
            assert kw["offs"].storage_offset() == 1, where
            assert kw["offs"].shape == (groups,), where
        else:
            assert kw["offs"] is buf and "m_begin" not in kw, where


def check_wide_binding(monkeypatch, P: ds.Package, op: str) -> None:
    """A wide call on the architectures of ``wide_rows_archs`` (meta tensors; :data:`WIDE_BINDING_CASES`:
    524,288, 655,360 and 1,048,576 rows of 4096 columns, and 655,360 rows at a padded pitch): the whole
    call's plan and stage with ``launches``, ``row_chunks`` and ``grids``; per chunk one bind of that
    stage on the route (the lead twin for an ``m_indptr``) over its rows of the row operand and of
    ``out``, ``sum_m`` its rows, the grid and queue split planned for its rows, and its row table: a
    buffer of the caller's table's shape (``offs``, or ``m_begin`` and the ends), retained by the launch
    and filled from the caller's table by ``launch()``.  The 64-bit row twins are off
    (:func:`no_rows64`; :func:`check_rows64_binding` checks them)."""
    ds.ensure_lead_registry(monkeypatch, P)
    for arch in P.constants["wide_rows_archs"]:
        for sms in (148, 152, 216):
            with monkeypatch.context() as scope:
                no_rows64(scope, P)
                ds.fake_device(scope, P, arch, sms)
                binds = ds.record_binds(scope, P)
                for rows, row_pad in WIDE_BINDING_CASES:
                    for groups in ISSUE_GROUPS:
                        for lead in (False, True):
                            binds.clear()
                            _assert_wide_binds(
                                P, op, arch, sms, rows, groups, lead, row_pad, binds
                            )


def check_refusals(monkeypatch, P: ds.Package, op: str) -> None:
    """A wide call on an architecture outside ``wide_rows_archs`` (every architecture is in the shipped
    constants, so each one is taken out of them in turn) is refused with ``ValueError`` before anything
    is bound, while a call within the span there binds; an ``out`` whose row stride alone passes the
    span is refused on sm_100a too, where a 64-bit row twin would serve the call (a twin takes the row
    stride as a 32-bit value)."""
    ds.ensure_lead_registry(monkeypatch, P)
    c = P.constants
    outside = [a for a in ds.ARCHES if a not in c["wide_rows_archs"]]
    assert outside == [], outside
    span = int(c["int32_elems"])
    for arch in ds.ARCHES:
        with monkeypatch.context() as scope:
            scope.setitem(
                c, "wide_rows_archs", [a for a in c["wide_rows_archs"] if a != arch]
            )
            ds.fake_device(scope, P, arch, 216)
            binds = ds.record_binds(scope, P)
            for rows in (LAST_FIT + 1, ISSUE_ROWS):
                for lead in (False, True):
                    with pytest.raises(
                        ValueError,
                        match=f"exceeds the 32-bit element addressing.*not yet validated on {arch}",
                    ):
                        meta_call(P, op, rows, 64, lead=lead)
            assert binds == []
            launch = meta_call(P, op, LAST_FIT, 64)[0]
            assert launch.plan["launches"] == 1 and len(binds) == 1
    with monkeypatch.context() as scope:
        ds.fake_device(scope, P, "sm_100a", 148)
        binds = ds.record_binds(scope, P)
        meta = torch.device("meta")
        n, k, cols = dims(op)
        storage = torch.empty(span + 1 + OUT_COLS, dtype=BF16, device=meta)
        out = storage.as_strided((2, OUT_COLS), (span + 1, 1))
        a = torch.empty(2, cols, dtype=BF16, device=meta)
        w = torch.empty(1, n, k, dtype=BF16, device=meta)
        table = torch.empty(1, dtype=torch.int32, device=meta)
        with pytest.raises(ValueError, match="row stride exceeds"):
            P.prepare[op](a, w, table, out=out)
        assert binds == []


def check_launch_order(monkeypatch, P: ds.Package, op: str) -> None:
    """``launch()`` of a call (meta tensors; 524,287 rows and :data:`WIDE_BINDING_CASES` over both row
    tables on the architectures of ``wide_rows_archs``) with its entries, stream workspaces, queue splits
    and row-table fills recorded: the stream workspaces (and queue splits) of every launch first, then for
    each row chunk in order its row table and right after it its launch, so no host work but one launch
    follows the first device op before the first chunk's kernel (``cake_backend`` module docstring, wide
    outputs); a call within the span resolves its workspaces, then launches once and writes no table."""
    ds.ensure_lead_registry(monkeypatch, P)
    cb = P.cb
    events: list[tuple[Any, ...]] = []
    workspace = torch.empty(64, dtype=torch.uint8, device=torch.device("meta"))

    def launch_workspace(kind, *_args):
        events.append(("workspace", kind))
        return workspace

    def probed_split(_sched, _index):
        events.append(("split",))

    def fill(table):
        events.append(("table", table.start))

    def entry(index):
        return lambda *_args: events.append(("launch", index))

    for arch, twins in itertools.product(P.constants["wide_rows_archs"], (True, False)):
        with monkeypatch.context() as scope:
            if not twins:
                no_rows64(scope, P)
            ds.fake_device(scope, P, arch, 148)
            scope.setattr(cb, "_keeps_workspaces", lambda _index: True)
            scope.setattr(cb, "_launch_workspace", launch_workspace)
            scope.setattr(cb, "_probed_queue_split", probed_split)
            scope.setattr(cb._RowChunkTable, "fill", fill)
            scope.setattr(
                cb,
                "tvm_ffi",
                types.SimpleNamespace(use_torch_stream=contextlib.nullcontext),
            )
            for rows, row_pad in ((LAST_FIT, 0), *WIDE_BINDING_CASES):
                for lead in (False, True):
                    launch = meta_call(P, op, rows, 64, lead=lead, row_pad=row_pad)[0]
                    recorded = dataclasses.replace(
                        launch,
                        launches=tuple(
                            dataclasses.replace(item, entry=entry(index))
                            for index, item in enumerate(launch.launches)
                        ),
                    )
                    what = (arch, twins, op, rows, row_pad, lead)
                    events.clear()
                    assert recorded.launch() is launch.out, what
                    slots = sum(len(item.workspace_slots) for item in launch.launches)
                    splits = sum(bool(item.split_slots) for item in launch.launches)
                    first = len(events) - (2 * len(launch.row_tables) or 1)
                    assert slots >= len(launch.launches) >= 1, what
                    assert first == slots + splits, (what, events)
                    resolved = {e[0] for e in events[:first]}
                    assert resolved <= {"workspace", "split"}, (what, events)
                    chunks = launch.plan.get("row_chunks", ())
                    if chunks:
                        want = [
                            event
                            for index, (start, _rows) in enumerate(chunks)
                            for event in (("table", start), ("launch", index))
                        ]
                    else:
                        want = [("launch", 0)]
                    assert events[first:] == want, (what, events)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


def check_forced_chunks(
    monkeypatch, P: ds.Package, op: str, form: str, record_property
) -> None:
    """Stage ``form`` forced (:func:`cake_moe_device_slice.force_row_form`) and ``int32_elems`` lowered
    to :data:`FORCED_CHUNK_ROWS` rows of the output: the chunked call gives the bits of the same call
    in one launch (both into :data:`SENTINEL`, so the rows of no group stay unwritten in both), for
    the ``[E]`` table from row 0 (rows of no group fill the last chunk) and for an ``m_indptr`` slice
    whose first group starts past the first chunks (chunks of no row).  The device's architecture is
    added to ``wide_rows_archs`` for the test when it is not listed, so the chunking itself is checked
    on every architecture."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    c = P.constants
    if not ds.force_row_form(monkeypatch, P, op, form, arch):
        pytest.skip(f"no {form} {op} form on {arch}")
    if not P.jit.stage_served(P.jit.select_module(op, arch), form, arch):
        pytest.skip(f"the {op} route serves no {form} stage on {arch}")
    if arch not in c["wide_rows_archs"]:
        monkeypatch.setitem(c, "wide_rows_archs", [*c["wide_rows_archs"], arch])
    rows = sum(FORCED_SIZES) + FORCED_TAIL
    groups = len(FORCED_SIZES)
    a, w = operands(
        op,
        rows,
        groups,
        device,
        seed=31,
        out_cols=FORCED_OUT_COLS,
        reduction=FORCED_REDUCTION,
    )
    table = ends(FORCED_SIZES, device, first=0)
    e0 = 4  # the slice's first group starts at row 3601, past the first three chunks
    cases = (("[E]", w, table[1:]), ("m_indptr", w[e0:], table[e0:]))
    limit = FORCED_CHUNK_ROWS * FORCED_OUT_COLS
    record = {}
    for label, wc, tc in cases:
        what = f"{op} {form} {label}"
        one = P.prepare[op](
            a, wc, tc, out=ds.sentinel((rows, FORCED_OUT_COLS), BF16, device)
        )
        with monkeypatch.context() as scope:
            scope.setitem(c, "int32_elems", limit)
            no_rows64(scope, P)
            chunked = P.prepare[op](
                a, wc, tc, out=ds.sentinel((rows, FORCED_OUT_COLS), BF16, device)
            )
        with monkeypatch.context() as scope:
            scope.setitem(c, "int32_elems", limit)
            twin = P.prepare[op](
                a, wc, tc, out=ds.sentinel((rows, FORCED_OUT_COLS), BF16, device)
            )
        chunks = P.cb.row_chunks(rows, FORCED_OUT_COLS, limit)
        assert one.plan["launches"] == 1 and "row_chunks" not in one.plan, what
        assert chunked.plan["row_chunks"] == chunks and len(chunks) >= 7, what
        assert ds.unposted(P, one.stages) == (form,), what
        assert ds.unposted(P, chunked.stages) == (form,) * len(chunks), what
        if label == "m_indptr":
            first = sum(FORCED_SIZES[:e0])
            assert first >= 3 * chunks[0][1], (what, first, chunks[:3])
        else:
            assert chunks[-1][0] >= sum(FORCED_SIZES), (what, chunks[-1])
        one.launch()
        chunked.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(chunked.out, one.out, what)
        # Where the host binds the 64-bit row twin of the stage, the wide call is one launch of it.
        if binds_rows64(P, twin):
            assert twin.plan["launches"] == 1 and "row_chunks" not in twin.plan, what
            twin.launch()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(twin.out, one.out, f"{what}: {twin.stages[0]}")
            record[f"{label} twin"] = wide_record(twin)
        else:
            assert twin.stages == chunked.stages, (what, twin.stages)
        start = 0 if label == "[E]" else sum(FORCED_SIZES[:e0])
        ds.assert_untouched(one.out[:start], f"{what}: rows before the groups")
        ds.assert_untouched(
            one.out[sum(FORCED_SIZES) :], f"{what}: rows after the groups"
        )
        record[label] = wide_record(chunked)
    record_property("bound", record)


def limit_layouts(
    rows: int, chunks: Sequence[tuple[int, int]]
) -> list[tuple[str, list[int]]]:
    """The group layouts of :func:`check_chunk_limits` over ``rows`` rows cut into ``chunks``:
    ``"edges"``, a zero-row group at row 0, then each chunk's rows as one group followed by a zero-row
    group (a group ends and a zero-row group sits at every chunk start and at the end); ``"straddle"``, a
    zero-row group, then groups cut one row before and one row after every chunk start (a two-row group
    across each start), each followed by a zero-row group; ``"tail"``, a zero-row group and one group up to
    one row past the last chunk's start (one row for one chunk), then a zero-row group, the rows after it
    in no group."""
    starts = [start for start, _rows in chunks[1:]]
    edges = [0]
    for _start, part in chunks:
        edges += [part, 0]
    cuts = {cut for start in starts for cut in (start - 1, start + 1)}
    marks = [0, *sorted(cut for cut in cuts if 0 < cut < rows), rows]
    straddle = [0]
    for lo, hi in itertools.pairwise(marks):
        straddle += [hi - lo, 0]
    tail = [0, (starts[-1] if starts else 0) + 1, 0]
    return [("edges", edges), ("straddle", straddle), ("tail", tail)]


def check_chunk_limits(monkeypatch, P: ds.Package, op: str, record_property) -> None:
    """``int32_elems`` lowered to :data:`LIMIT_ROWS` rows of :data:`FORCED_OUT_COLS` columns: one row below,
    at and one row above each multiple of :data:`LIMIT_MULTIPLES` of that limit, over each layout of
    :func:`limit_layouts`, for the ``[E]`` table and for an ``m_indptr`` slice from the third group (its
    first entry the end of the second), the call gives ``ceil(rows / LIMIT_ROWS)`` launches with the bits
    of the same call in one launch eager, again on a second launch and from two replays of one CUDA graph
    that captured it (each into ``out`` refilled with :data:`SENTINEL`), and leaves the rows of no group
    untouched.  The device's architecture is added to ``wide_rows_archs`` for the test when it is not
    listed, as in :func:`check_forced_chunks`."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    c = P.constants
    if arch not in c["wide_rows_archs"]:
        monkeypatch.setitem(c, "wide_rows_archs", [*c["wide_rows_archs"], arch])
    limit = LIMIT_ROWS * FORCED_OUT_COLS
    shape = (FORCED_OUT_COLS,)
    record = {}
    for multiple in LIMIT_MULTIPLES:
        for rows in (multiple * LIMIT_ROWS + d for d in (-1, 0, 1)):
            chunks = P.cb.row_chunks(rows, FORCED_OUT_COLS, limit)
            assert len(chunks) == -(-rows // LIMIT_ROWS), (rows, chunks)
            for name, group_sizes in limit_layouts(rows, chunks):
                groups = len(group_sizes)
                a, w = operands(
                    op,
                    rows,
                    groups,
                    device,
                    seed=37 + rows,
                    out_cols=FORCED_OUT_COLS,
                    reduction=FORCED_REDUCTION,
                )
                table = ends(group_sizes, device, first=0)
                e0 = 2
                for form, wc, tc, lo in (
                    ("[E]", w, table[1:], 0),
                    ("m_indptr", w[e0:], table[e0:], sum(group_sizes[:e0])),
                ):
                    what = f"{op} rows={rows} {name} {form}"
                    one = P.prepare[op](
                        a, wc, tc, out=ds.sentinel((rows, *shape), BF16, device)
                    )
                    with monkeypatch.context() as scope:
                        scope.setitem(c, "int32_elems", limit)
                        no_rows64(scope, P)
                        chunked = P.prepare[op](
                            a, wc, tc, out=ds.sentinel((rows, *shape), BF16, device)
                        )
                    assert one.plan["launches"] == 1, what
                    assert "row_chunks" not in one.plan, what
                    if len(chunks) == 1:
                        assert chunked.plan["launches"] == 1, what
                        assert "row_chunks" not in chunked.plan, what
                    else:
                        assert chunked.plan["row_chunks"] == chunks, what
                        assert len(chunked.row_tables) == len(chunks), what
                    one.launch()
                    chunked.launch()
                    torch.cuda.synchronize(device)
                    ds.assert_same_bits(chunked.out, one.out, what)
                    ds.assert_untouched(one.out[:lo], f"{what}: rows before the groups")
                    ds.assert_untouched(
                        one.out[sum(group_sizes) :], f"{what}: rows after the groups"
                    )
                    ds.fill_word(chunked.out, ds.SENTINEL[BF16])
                    chunked.launch()
                    torch.cuda.synchronize(device)
                    ds.assert_same_bits(chunked.out, one.out, f"{what}: second launch")
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        chunked.launch()
                    for replay in range(2):
                        ds.fill_word(chunked.out, ds.SENTINEL[BF16])
                        graph.replay()
                        torch.cuda.synchronize(device)
                        ds.assert_same_bits(
                            chunked.out, one.out, f"{what}: graph replay {replay}"
                        )
                    del graph
                    record[what] = chunked.plan["launches"]
    record_property("launches", record)


def windows(total: int, chunks: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """The windows of :func:`check_windows`: the first and the last :data:`WINDOW` * 2 rows, and
    :data:`WINDOW` rows on each side of every chunk start and of row ``LAST_FIT + 1`` (524,288)."""
    centres = {start for start, _rows in chunks[1:]}
    if LAST_FIT + 1 < total:
        centres.add(LAST_FIT + 1)
    spans = {(0, min(total, 2 * WINDOW)), (max(0, total - 2 * WINDOW), total)}
    for centre in centres:
        spans.add((max(0, centre - WINDOW), min(total, centre + WINDOW)))
    return sorted(spans)


def check_windows(
    P: ds.Package,
    op: str,
    a: torch.Tensor,
    w: torch.Tensor,
    group_sizes: Sequence[int],
    out: torch.Tensor,
    chunks: Sequence[tuple[int, int]],
    what: str,
) -> None:
    """Each window of :func:`windows` of ``out`` (the output of a call over ``group_sizes`` from row 0,
    every row in a group) holds the bits of an independent call within the span over the window's rows
    alone (``a[lo:hi]``, each group clipped to the window): every stage of a route gives the same bits,
    and a row's bits do not depend on its position."""
    total = sum(group_sizes)
    spans = bounds(group_sizes)
    for lo, hi in windows(total, chunks):
        clipped = [_group_rows(s, t, lo, hi - lo) for s, t in spans]
        sub = P.prepare[op](a[lo:hi], w, ends(clipped, a.device))
        assert sub.plan["launches"] == 1, (what, lo, hi)
        sub.launch()
        torch.cuda.synchronize(a.device)
        ds.assert_same_bits(out[lo:hi], sub.out, f"{what}: rows [{lo}, {hi})")


def check_issue_rows(
    monkeypatch,
    P: ds.Package,
    op: str,
    rows: int,
    groups: int,
    record_property,
    *,
    dist: str = "skewed",
) -> None:
    """``op`` at the issue's shape over ``rows`` rows in ``groups`` groups of ``dist``: the plan chunks
    as ``row_chunks`` says (one launch at 524,287 rows), every output judged against the naive BF16 tier
    over the family's draws with the whole output poisoned before each launch, then (on draw 0's
    inputs) the windows of :func:`check_windows`, and for a call within the span the bits of the same
    call in two forced chunks."""
    device, _arch = require_wide(P, op)
    _n, _k, cols = dims(op)
    out_cols = OUT_COLS
    need = rows * (cols * 2 + out_cols * 6) * 1.3 / GIB + 4
    require_memory(device, need)
    group_sizes = sizes(rows, groups, dist)
    table = ends(group_sizes, device)
    seed = 260_000 + rows % 1000 + groups
    a, w = operands(op, rows, groups, device, seed)
    out = ds.sentinel((rows, out_cols), BF16, device)
    launch = P.prepare[op](a, w, table, out=out)
    span = int(P.constants["int32_elems"])
    chunks = P.cb.row_chunks(rows, out_cols, span)
    what = f"{op} rows={rows} E={groups} {dist}"
    if len(chunks) == 1 or binds_rows64(P, launch):
        assert launch.plan["launches"] == 1 and "row_chunks" not in launch.plan, what
    else:
        assert launch.plan["row_chunks"] == chunks, (what, launch.plan)
    record_property("bound", wide_record(launch))
    record_property("group_sizes", group_sizes)

    def draw(d) -> None:
        fill_operands(op, a, w, d.seed)
        ds.fill_word(out, ds.SENTINEL[BF16])
        launch.launch()
        d.op(OUTPUT_NAMES[op], out, op, a, w, group_sizes)

    def then() -> None:
        torch.cuda.synchronize(device)
        check_windows(P, op, a, w, group_sizes, out, chunks, what)
        if len(chunks) == 1:
            with monkeypatch.context() as scope:
                scope.setitem(P.constants, "int32_elems", (rows // 2 + 1) * out_cols)
                no_rows64(scope, P)
                forced = P.prepare[op](
                    a, w, table, out=ds.sentinel((rows, out_cols), BF16, device)
                )
            assert (
                forced.plan["launches"] == 2 and forced.stages == launch.stages * 2
            ), what
            forced.launch()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(forced.out, out, f"{what}: forced chunks")

    judge_draws(record_property, draw, seed=seed, then=then)


def _straddling_sizes(rows: int, groups: int) -> list[int]:
    """Skewed sizes with the dominant group in the middle and the first and last groups not empty, so
    the slice ``[1, groups - 1)`` starts above row 0, ends before the last row and holds the dominant
    group, which spans the middle row."""
    s = sizes(rows, groups, "skewed", seed=261)
    dom = s.index(max(s))
    mid = groups // 2
    s[dom], s[mid] = s[mid], s[dom]
    for edge in (0, groups - 1):
        if s[edge] == 0:
            donor = next(e for e in range(1, groups - 1) if e != mid and s[e] > 1)
            s[edge], s[donor] = 1, s[donor] - 1
    assert sum(s) == rows and s[0] and s[-1]
    return s


def check_slice(P: ds.Package, op: str, record_property) -> None:
    """An ``m_indptr`` device slice of groups ``[1, E - 1)`` (first entry above 0, the dominant group
    across the chunk boundary) at 655,360 rows into ``out`` = rows ``[64, 64 + rows)`` and the first
    4096 columns of a :data:`SENTINEL` buffer 128 rows taller and 64 columns wider (row pitch 4160):
    the lead twin binds every chunk, the slice's rows hold the bits of the ``[E]`` call over the
    whole table into a dense ``out`` (whose windows are checked as in :func:`check_issue_rows`), and
    every other element of the buffer keeps :data:`SENTINEL`."""
    device, _arch = require_wide(P, op)
    rows, groups, guard, pad = ISSUE_ROWS, 64, 64, 64
    _n, _k, cols = dims(op)
    require_memory(device, rows * (cols * 2 + OUT_COLS * 6) * 1.3 / GIB + 4)
    group_sizes = _straddling_sizes(rows, groups)
    table = ends(group_sizes, device, first=0)
    a, w = operands(op, rows, groups, device, seed=262)
    buffer = ds.sentinel((rows + 2 * guard, OUT_COLS + pad), BF16, device)
    out = buffer[guard : guard + rows, :OUT_COLS]
    e0, e1 = 1, groups - 1
    lead = P.prepare[op](a, w[e0:e1], table[e0 : e1 + 1], out=out)
    assert all(P.jit.is_lead_route(r) for r in lead.bound_routes), lead.bound_routes
    span = int(P.constants["int32_elems"])
    # The 32-bit row chunks of the call (one launch of the 64-bit row twin where the host binds it).
    chunks = P.cb.row_chunks(rows, out.stride(0), span)
    assert lead.plan.get("row_chunks", chunks) == chunks, lead.plan
    assert len(chunks) >= 2 and (lead.plan["launches"] == 1) == binds_rows64(P, lead), (
        lead.plan
    )
    spans = bounds(group_sizes)
    r0, r1 = spans[e0][0], spans[e1 - 1][1]
    assert r0 > 0 and r1 < rows, (r0, r1)
    assert any(s < start < t for s, t in spans[e0:e1] for start, _r in chunks[1:]), (
        chunks,
        r0,
        r1,
    )
    whole = P.prepare[op](
        a, w, table[1:], out=ds.sentinel((rows, OUT_COLS), BF16, device)
    )
    lead.launch()
    whole.launch()
    torch.cuda.synchronize(device)
    what = f"{op} slice [{e0}, {e1}) rows [{r0}, {r1})"
    ds.assert_same_bits(out[r0:r1], whole.out[r0:r1], what)
    ds.assert_untouched(buffer[: guard + r0], f"{what}: rows before the slice")
    ds.assert_untouched(buffer[guard + r1 :], f"{what}: rows after the slice")
    ds.assert_untouched(buffer[guard + r0 : guard + r1, OUT_COLS:], f"{what}: padding")
    check_windows(
        P, op, a, w, group_sizes, whole.out, P.cb.row_chunks(rows, OUT_COLS, span), what
    )
    record_property("bound", {"slice": wide_record(lead), "whole": wide_record(whole)})


def check_dynamic_rows(P: ds.Package, op: str, record_property) -> None:
    """One launch prepared over a 655,360-row buffer (64 groups, ``offs[E]`` on the device): for each
    routing of :data:`DYNAMIC_ROUTINGS` copied into ``offs`` on the device, a ``launch()`` and a replay
    of one CUDA graph that captured it (each into ``out`` refilled with :data:`SENTINEL`, under
    ``torch.cuda.set_sync_debug_mode("error")``) give the bits of a fresh preparation over that
    routing, leave the rows past the routing untouched, and load no program after the first launch
    (``cake_jit._load_module``)."""
    device, _arch = require_wide(P, op)
    rows, groups = ISSUE_ROWS, 64
    _n, _k, cols = dims(op)
    require_memory(device, rows * (cols * 2 + OUT_COLS * 6) * 1.3 / GIB + 4)
    a, w = operands(op, rows, groups, device, seed=263)
    routings = []
    for used, seed in DYNAMIC_ROUTINGS:
        routings.append((used, ends(sizes(used, groups, "skewed", seed=seed), device)))
    offs = routings[-1][1].clone()
    out = ds.sentinel((rows, OUT_COLS), BF16, device)
    with ds.no_host_sync():
        launch = P.prepare[op](a, w, offs, out=out)
        launch.launch()  # stream workspaces (and the queue probe) before the capture
    torch.cuda.synchronize(device)
    assert launch.plan["launches"] == (1 if binds_rows64(P, launch) else 2), launch.plan
    loads = P.jit._load_module.cache_info().misses
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch.launch()
    torch.cuda.synchronize(device)
    reference = ds.sentinel((rows, OUT_COLS), BF16, device)
    for used, routed in routings:
        fresh = P.prepare[op](
            a, w, routed, out=ds.fill_word(reference, ds.SENTINEL[BF16])
        )
        fresh.launch()
        for mode in ("eager", "graph"):
            with ds.no_host_sync():
                offs.copy_(routed)
                ds.fill_word(out, ds.SENTINEL[BF16])
                if mode == "eager":
                    launch.launch()
                else:
                    graph.replay()
            torch.cuda.synchronize(device)
            what = f"{op} {mode} over {used} rows"
            ds.assert_same_bits(out[:used], reference[:used], what)
            ds.assert_untouched(out[used:], f"{what}: rows past the routing")
    assert P.jit._load_module.cache_info().misses == loads
    record_property("bound", wide_record(launch))


def check_checkpoint_block(P: ds.Package, record_property) -> None:
    """An MoE expert block through the autograd entry at 655,360 rows over 64 skewed groups (hidden
    4096, expert width 1024): ``h = mm(x, w1)`` (gate/up, ``w1 [E, 2048, 4096]``), ``silu(a) * b`` on
    its halves, ``y = mm(., w2)`` (down, ``w2 [E, 4096, 1024]``: a wide forward), and its backward
    with ``dy`` (a wide data gradient of gate/up; weight gradients whose operands ``dy`` and ``x``
    pass 2^31 elements): under ``torch.utils.checkpoint(..., use_reentrant=False)`` ``y`` and the
    gradients of ``x``, ``w1`` and ``w2`` are the bits of the block without the checkpoint, and
    finite."""
    device, _arch = require_wide(P, "fwd", "dgrad", "wgrad")
    rows, groups, hidden, inter = ISSUE_ROWS, 64, OUT_COLS, REDUCTION
    require_memory(device, 72)
    group_sizes = sizes(rows, groups, "skewed", seed=264)
    offs = ends(group_sizes, device)
    gen = torch.Generator(device=device).manual_seed(264)
    x0 = torch.empty(rows, hidden, dtype=BF16, device=device).normal_(generator=gen)
    x0.mul_(1.0 / math.sqrt(hidden))
    w1 = torch.empty(groups, 2 * inter, hidden, dtype=BF16, device=device)
    w1.normal_(generator=gen).mul_(1.0 / math.sqrt(hidden))
    w2 = torch.empty(groups, hidden, inter, dtype=BF16, device=device)
    w2.normal_(generator=gen).mul_(1.0 / math.sqrt(inter))
    dy = torch.empty(rows, hidden, dtype=BF16, device=device).normal_(generator=gen)

    def block(x, w_1, w_2, table):
        a, b = P.gemm(x, w_1, table).chunk(2, -1)
        return P.gemm(torch.nn.functional.silu(a) * b, w_2, table)

    def run(checkpoint: bool) -> list[torch.Tensor]:
        leaves = [t.detach().requires_grad_(True) for t in (x0, w1, w2)]
        if checkpoint:
            y = torch.utils.checkpoint.checkpoint(
                block, *leaves, offs, use_reentrant=False
            )
        else:
            y = block(*leaves, offs)
        y.backward(dy)
        return [y.detach()] + [leaf.grad for leaf in leaves]

    plain = run(False)
    torch.cuda.synchronize(device)
    ckpt = run(True)
    torch.cuda.synchronize(device)
    for name, got, want in zip(
        ("y", "x.grad", "w1.grad", "w2.grad"), ckpt, plain, strict=True
    ):
        ds.assert_same_bits(got, want, f"checkpointed block {name}")
        bad = int((~want.isfinite()).sum())
        assert bad == 0, f"block {name}: {bad} elements not finite"
    record_property("group_sizes", group_sizes)


def check_wgrad_operands(P: ds.Package, record_property) -> None:
    """A weight gradient whose operands pass 2^31 elements (``g [655,360, 4096]``, ``x [655,360,
    1024]``, 64 skewed groups, an fp32 ``dW``): judged against the naive BF16 tier over the family's
    draws.  The weight gradient's own output ``[E, N, K]`` is far within the span; its operands are
    read through 64-bit TMA descriptors."""
    device, _arch = require_wide(P, "wgrad")
    rows, groups = ISSUE_ROWS, 64
    require_memory(device, rows * (OUT_COLS + REDUCTION) * 2 * 1.5 / GIB + 8)
    group_sizes = sizes(rows, groups, "skewed", seed=265)
    table = ends(group_sizes, device)
    g = torch.empty(rows, OUT_COLS, dtype=BF16, device=device)
    x = torch.empty(rows, REDUCTION, dtype=BF16, device=device)
    out = torch.empty(groups, OUT_COLS, REDUCTION, dtype=torch.float32, device=device)
    launch = P.prepare["wgrad"](g, x, table, out=out)
    record_property("bound", ds.launch_record(launch))

    def draw(d) -> None:
        gen = torch.Generator(device=device).manual_seed(d.seed)
        g.normal_(generator=gen)
        x.normal_(generator=gen).mul_(1.0 / math.sqrt(REDUCTION))
        ds.fill_word(out, ds.SENTINEL[torch.float32])
        launch.launch()
        d.op(OUTPUT_NAMES["wgrad"], out, "wgrad", g, x, group_sizes)

    judge_draws(record_property, draw, seed=265_000)


def check_repeat(P: ds.Package, op: str, record_property) -> None:
    """At 655,360 rows over 64 skewed groups: three launches of one prepared launch into ``out``
    prefilled with zero words, :data:`SENTINEL` and zero words again, and a fresh preparation, give
    the same bits."""
    device, _arch = require_wide(P, op)
    rows, groups = ISSUE_ROWS, 64
    _n, _k, cols = dims(op)
    require_memory(device, rows * (cols * 2 + OUT_COLS * 6) * 1.3 / GIB + 4)
    group_sizes = sizes(rows, groups, "skewed", seed=266)
    table = ends(group_sizes, device)
    a, w = operands(op, rows, groups, device, seed=266)
    out = torch.empty(rows, OUT_COLS, dtype=BF16, device=device)
    launch = P.prepare[op](a, w, table, out=out)
    first = None
    for word in (ds.POS_ZERO, ds.SENTINEL[BF16], ds.POS_ZERO):
        ds.fill_word(out, word)
        launch.launch()
        torch.cuda.synchronize(device)
        if first is None:
            first = out.clone()
        else:
            ds.assert_same_bits(out, first, f"{op} repeat into {word:#x}")
    fresh = P.prepare[op](a, w, table, out=ds.sentinel((rows, OUT_COLS), BF16, device))
    fresh.launch()
    torch.cuda.synchronize(device)
    ds.assert_same_bits(fresh.out, first, f"{op} fresh preparation")
    record_property("bound", wide_record(launch))


# ---------------------------------------------------------------------------
# 64-bit row twins
# ---------------------------------------------------------------------------

#: The reductions of :func:`check_rows64_binding`: below, in and above the bands and the reduction
#: limit of ``main``'s twin, and the issue's.
RO64_REDUCTIONS = (256, 384, 448, 512, 576, 1024, 2048)


#: The architectures whose forward and data-gradient routes serve each 64-bit row twin.
#: ``rows64_stages`` names ``main_r64`` (of ``main``) on both of its architectures and
#: ``main_wide_ts22_r64`` for no stage: a wide call that selects ``main_wide_ts22`` keeps its row
#: chunks.
RO64_SERVED = {"main_r64": ("sm_100a", "sm_103a"), "main_wide_ts22_r64": ("sm_100a",)}


def check_rows64_constants(P: ds.Package) -> None:
    """The shipped twin constants, and the registry: every forward and data-gradient route and its lead
    twin serve ``main_r64`` on sm_100a and sm_103a and ``main_wide_ts22_r64`` on sm_100a
    (:data:`RO64_SERVED`), and no twin on sm_107a; ``rows64_stages`` names ``main_r64`` alone; a
    twin's program takes its stage's argument plan (the lead twin's, with ``m_begin``)."""
    c = P.constants
    assert c["rows64_stages"] == {
        "sm_100a": {"main": "main_r64"},
        "sm_103a": {"main": "main_r64"},
    }
    assert int(c["rows64_main_max_reduction"]) == 512
    assert c["rows64_main_bands"] == {
        "sm_103a": {"fwd": [384, 512], "dgrad": [384, 512]}
    }
    jit = P.jit
    for op in ROW_OPS:
        for arch in ds.ARCHES:
            name = jit.select_module(op, arch)
            for route in (name, jit.lead_route(name)):
                for stage, twin in (
                    ("main", "main_r64"),
                    ("main_wide_ts22", "main_wide_ts22_r64"),
                ):
                    served = jit.stage_served(route, twin, arch)
                    assert served == (arch in RO64_SERVED[twin]), (route, twin, arch)
                    if not served:
                        continue
                    have = jit.PROGRAMS[jit.stage_binding(route, twin, arch)["program"]]
                    base = jit.PROGRAMS[
                        jit.stage_binding(route, stage, arch)["program"]
                    ]
                    assert have["arg_plan"] == base["arg_plan"], (route, twin, arch)
                    assert have["ffi_entry"] == base["ffi_entry"], (route, twin, arch)


def _rows64_want(
    P: ds.Package,
    route: str,
    op: str,
    arch: str,
    stage: str,
    tile_n: int,
    reduction: int,
):
    """The rule of ``rows64_stages`` / ``rows64_main_bands`` / ``rows64_main_max_reduction`` spelled
    out: ``(twin, tile_n)`` of a wide call that selects ``stage`` with ``tile_n``, or None."""
    c = P.constants
    band = c["rows64_main_bands"].get(arch, {}).get(op)
    if band is not None and band[0] <= reduction <= band[1]:
        stage, tile_n = "main", int(c["block_n"])
    twin = c["rows64_stages"].get(arch, {}).get(stage)
    if twin is None or not P.jit.stage_served(route, twin, arch):
        return None
    if stage == "main" and reduction > int(c["rows64_main_max_reduction"]):
        return None
    return twin, tile_n


def check_rows64_binding(monkeypatch, P: ds.Package, op: str) -> None:
    """A wide call (meta tensors; 524,288 rows of 4096 columns and 655,360 rows at a padded pitch, the
    reductions of :data:`RO64_REDUCTIONS`, both row tables) on every architecture of ``wide_rows_archs``:
    where the rule (:func:`_rows64_want`) names a twin, one bind of it over the whole call, planned as
    one launch of the call (``sum_m`` its rows, the grid of its rows, the caller's table, no row table);
    elsewhere the row chunks of the stage the call selects.  ``rows64_stage`` returns the rule's twin."""
    ds.ensure_lead_registry(monkeypatch, P)
    cb = P.cb
    seen = set()
    for arch in P.constants["wide_rows_archs"]:
        for sms in (148, 152):
            with monkeypatch.context() as scope:
                ds.fake_device(scope, P, arch, sms)
                binds = ds.record_binds(scope, P)
                for reduction in RO64_REDUCTIONS:
                    n, k, _cols = dims(op, OUT_COLS, reduction)
                    for rows, row_pad in ((LAST_FIT + 1, 0), (ISSUE_ROWS, 64)):
                        for lead in (False, True):
                            binds.clear()
                            launch, a, w, table, out = meta_call(
                                P,
                                op,
                                rows,
                                64,
                                lead=lead,
                                reduction=reduction,
                                row_pad=row_pad,
                            )
                            name = P.jit.select_module(op, arch)
                            route = P.jit.lead_route(name) if lead else name
                            stage, tile_n = cb.select_row_stage(
                                name,
                                op,
                                n,
                                k,
                                arch,
                                P.constants,
                                sum_m=rows,
                                num_groups=64,
                                ldc=out.stride(0),
                            )
                            want = _rows64_want(
                                P, route, op, arch, stage, tile_n, reduction
                            )
                            got = cb.rows64_stage(
                                route, op, n, k, arch, stage, tile_n, P.constants
                            )
                            what = (
                                arch,
                                sms,
                                op,
                                reduction,
                                rows,
                                row_pad,
                                lead,
                                stage,
                                want,
                            )
                            assert got == want, (what, got)
                            if want is None:
                                assert (
                                    ds.unposted(P, launch.stages)[0] == stage
                                    and "row_chunks" in launch.plan
                                ), what
                                continue
                            seen.add((arch, want[0]))
                            plan = cb.plan_fwd_dgrad(
                                op,
                                sum_m=rows,
                                num_groups=64,
                                n=n,
                                k=k,
                                sm_count=sms,
                                tile_n=want[1],
                                constants=P.constants,
                                arch=arch,
                            )
                            assert launch.plan == plan and ds.unposted(
                                P, launch.stages
                            ) == (want[0],), (what, launch.plan)
                            assert (
                                launch.row_tables == () and launch.workspaces == ()
                            ), what
                            assert len(binds) == 1, what
                            bname, bstage, kw = binds[0]
                            assert bname == route, what
                            assert ds.unposted(P, (bstage,))[0] == want[0], what
                            assert (
                                kw["A"] is a and kw["B"] is w and kw["sum_m"] == rows
                            ), what
                            assert (
                                kw["ldc"] == out.stride(0)
                                and kw["grid"] == plan["grid"]
                            ), what
                            span_shape = (
                                ((rows - 1) * out.stride(0) + OUT_COLS,)
                                if row_pad
                                else (rows, OUT_COLS)
                            )
                            assert tuple(kw["C"].shape) == span_shape, what
                            if lead:
                                ds.assert_m_begin_view(binds, table, str(what))
                            else:
                                assert kw["offs"] is table and "m_begin" not in kw, what
    want_seen = {
        (arch, twin)
        for arch, table in P.constants["rows64_stages"].items()
        for twin in table.values()
    }
    assert want_seen <= seen, sorted(want_seen - seen)


#: The forms of :func:`check_rows64_wide`, the reduction each is called at (``main``'s twin serves
#: reductions of at most 512) and the twin of each.
RO64_FORMS = {
    "main": (512, "main_r64"),
    "main_wide_ts22": (REDUCTION, "main_wide_ts22_r64"),
}


def check_rows64_wide(
    monkeypatch, P: ds.Package, op: str, form: str, record_property
) -> None:
    """Stage ``form`` forced (:func:`cake_moe_device_slice.force_row_form`) at 524,288 rows of 4096
    columns over 64 skewed groups (an ``[E]`` table) and over its groups from the fifth on (an
    ``m_indptr`` slice): where the route serves the 64-bit row twin of the stage, its one launch gives
    the bits of the same call in 32-bit row chunks (:func:`no_rows64`), again on a second launch and
    from two replays of one CUDA graph that captured it (each into ``out`` refilled with
    :data:`SENTINEL`), and leaves the rows of no group untouched.  A served twin that
    ``rows64_stages`` names for no stage (``main_wide_ts22_r64``) is named for its stage within this
    check only, so its shipped build keeps its bit check."""
    device, arch = require_wide(P, op)
    reduction, twin = RO64_FORMS[form]
    if not ds.force_row_form(monkeypatch, P, op, form, arch):
        pytest.skip(f"no {form} {op} form on {arch}")
    name = P.jit.select_module(op, arch)
    if not P.jit.stage_served(name, twin, arch):
        pytest.skip(f"no 64-bit row twin of {form} on {arch}")
    table = P.constants["rows64_stages"].get(arch, {})
    if table.get(form) != twin:
        monkeypatch.setitem(P.constants["rows64_stages"], arch, {**table, form: twin})
    rows, groups, e0 = LAST_FIT + 1, 64, 4
    _n, _k, cols = dims(op, OUT_COLS, reduction)
    require_memory(device, rows * (cols * 2 + OUT_COLS * 6) * 1.3 / GIB + 4)
    group_sizes = sizes(rows, groups, seed=267)
    table = ends(group_sizes, device, first=0)
    a, w = operands(
        op, rows, groups, device, seed=267, out_cols=OUT_COLS, reduction=reduction
    )
    record = {}
    for label, wc, tc, lo in (
        ("[E]", w, table[1:], 0),
        ("m_indptr", w[e0:], table[e0:], sum(group_sizes[:e0])),
    ):
        what = f"{op} {form} {label}"
        one = P.prepare[op](a, wc, tc, out=ds.sentinel((rows, OUT_COLS), BF16, device))
        with monkeypatch.context() as scope:
            no_rows64(scope, P)
            chunked = P.prepare[op](
                a, wc, tc, out=ds.sentinel((rows, OUT_COLS), BF16, device)
            )
        assert ds.unposted(P, one.stages) == (twin,) and one.plan["launches"] == 1, (
            what,
            one.stages,
            one.plan,
        )
        assert ds.unposted(P, chunked.stages)[0] == form, (what, chunked.stages)
        assert len(chunked.plan["row_chunks"]) >= 2, (what, chunked.plan)
        chunked.launch()
        one.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(one.out, chunked.out, what)
        ds.assert_untouched(one.out[:lo], f"{what}: rows before the groups")
        ds.assert_untouched(
            one.out[sum(group_sizes) :], f"{what}: rows after the groups"
        )
        ds.fill_word(one.out, ds.SENTINEL[BF16])
        one.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(one.out, chunked.out, f"{what}: second launch")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            one.launch()
        for replay in range(2):
            ds.fill_word(one.out, ds.SENTINEL[BF16])
            graph.replay()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(one.out, chunked.out, f"{what}: graph replay {replay}")
        del graph
        record[label] = {"twin": wide_record(one), "chunks": wide_record(chunked)}
    record_property("bound", record)


# ---------------------------------------------------------------------------
# main_r64 within the span (main_r64_bands)
# ---------------------------------------------------------------------------

#: The bands of ``main_r64_bands``: per architecture and op, the calls within the span that launch
#: ``main_r64`` with the 256-column tile in place of the stage they select: reductions (the forward
#: ``K``, the data-gradient ``N``) from ``min_reduction`` to ``max_reduction``, at least ``min_rows``
#: rows and at least ``min_rows_per_group`` rows per group (``sum_m // E``), every end included.
MAIN_R64_BANDS = {
    "sm_100a": {
        "fwd": [
            {
                "min_reduction": 64,
                "max_reduction": 512,
                "min_rows": 262144,
                "min_rows_per_group": 4096,
            }
        ],
        "dgrad": [
            {
                "min_reduction": 64,
                "max_reduction": 512,
                "min_rows": 262144,
                "min_rows_per_group": 4096,
            }
        ],
    },
    "sm_103a": {
        "fwd": [
            {
                "min_reduction": 64,
                "max_reduction": 512,
                "min_rows": 262144,
                "min_rows_per_group": 4096,
            }
        ],
        "dgrad": [
            {
                "min_reduction": 64,
                "max_reduction": 512,
                "min_rows": 262144,
                "min_rows_per_group": 4096,
            }
        ],
    },
}

#: The bands at their edges: (label, architecture, op, reduction, groups, sum_m, in a band).  Each
#: end of the reductions and one 64-column k step past the upper one, rows and rows per group at
#: their bounds and one below, shapes of the timed gap rows, and sm_107a (no band).
MAIN_R64_EDGES = (
    ("d100_r384_e64_rpg4096", "sm_100a", "dgrad", 384, 64, 262144, True),
    ("d100_r384_e65_rpg4032", "sm_100a", "dgrad", 384, 65, 262144, False),
    ("d100_r384_rows262143", "sm_100a", "dgrad", 384, 8, 262143, False),
    ("d100_r64_e16", "sm_100a", "dgrad", 64, 16, 262144, True),
    ("d100_r512_e8", "sm_100a", "dgrad", 512, 8, 524287, True),
    ("d100_r576_e8", "sm_100a", "dgrad", 576, 8, 524287, False),
    ("f100_r448_e8", "sm_100a", "fwd", 448, 8, 524287, True),
    ("f100_r1024_e8", "sm_100a", "fwd", 1024, 8, 524287, False),
    ("f100_r64_e1_rows1048575", "sm_100a", "fwd", 64, 1, 1048575, True),
    ("d103_r384_e8", "sm_103a", "dgrad", 384, 8, 524287, True),
    ("d103_r512_e128_rpg512", "sm_103a", "dgrad", 512, 128, 65536, False),
    ("d103_r320_e32_rows163808", "sm_103a", "dgrad", 320, 32, 163808, False),
    ("d103_r576_e8", "sm_103a", "dgrad", 576, 8, 524287, False),
    ("f103_r448_e8_rows65536", "sm_103a", "fwd", 448, 8, 65536, False),
    ("f103_r448_e8", "sm_103a", "fwd", 448, 8, 524287, True),
    ("f103_r512_e64_rpg4096", "sm_103a", "fwd", 512, 64, 262144, True),
    ("f107_r448_e8", "sm_107a", "fwd", 448, 8, 524287, False),
    ("d107_r384_e8", "sm_107a", "dgrad", 384, 8, 524287, False),
)

#: The calls of :func:`check_main_r64_band_binding` (meta tensors): rows, groups, reduction, output
#: columns and the row padding of ``out``.  In the bands (each end of the reductions, rows and rows per
#: group at their bounds, 2048 output columns up to the span, a padded ``out`` within the span), one
#: step below a bound or past the reductions, and wide calls (dense and padded) that the bands leave to
#: the 64-bit row twins and the row chunks.
MAIN_R64_BIND_CASES = (
    (262144, 64, 384, 4096, 0),
    (262144, 65, 384, 4096, 0),
    (262143, 8, 384, 4096, 0),
    (LAST_FIT, 8, 512, 4096, 0),
    (LAST_FIT, 8, 448, 4096, 0),
    (LAST_FIT, 8, 576, 4096, 0),
    (262144, 16, 64, 2048, 0),
    ((2**31 - 1) // 2048, 8, 448, 2048, 0),
    (262144, 8, 384, 4096, 64),
    (LAST_FIT + 1, 8, 384, 4096, 0),
    (516223, 8, 384, 4096, 64),
)


def main_r64_oracle(arch: str, op: str, red: int, groups: int, sum_m: int) -> bool:
    """The bands of :data:`MAIN_R64_BANDS` written out."""
    rows = sum_m // max(groups, 1)
    return any(
        band["min_reduction"] <= red <= band["max_reduction"]
        and sum_m >= band["min_rows"]
        and rows >= band["min_rows_per_group"]
        for band in MAIN_R64_BANDS.get(arch, {}).get(op, ())
    )


def no_main_r64_bands(scope, P: ds.Package) -> None:
    """Under ``scope`` (a monkeypatch context) no call within the span takes ``main_r64`` by a
    band."""
    scope.setitem(P.constants, "main_r64_bands", {})


def check_main_r64_band_constants(P: ds.Package) -> None:
    """The shipped bands are :data:`MAIN_R64_BANDS`, named only for the architectures where
    ``main_r64`` is ``main``'s 64-bit row twin (``rows64_stages``) and every forward and
    data-gradient route and its lead twin serve it, with ordered reductions of at most
    ``rows64_main_max_reduction`` and positive row bounds."""
    c = P.constants
    assert c["main_r64_bands"] == MAIN_R64_BANDS
    jit = P.jit
    for arch, ops in c["main_r64_bands"].items():
        assert c["rows64_stages"].get(arch, {}).get("main") == "main_r64", arch
        for op, bands in ops.items():
            assert op in ROW_OPS, (arch, op)
            name = jit.select_module(op, arch)
            for route in (name, jit.lead_route(name)):
                assert jit.stage_served(route, "main_r64", arch), (route, arch)
            for band in bands:
                lo, hi = int(band["min_reduction"]), int(band["max_reduction"])
                assert 0 < lo <= hi <= int(c["rows64_main_max_reduction"]), (
                    arch,
                    op,
                    band,
                )
                assert int(band["min_rows"]) > 0, (arch, op, band)
                assert int(band["min_rows_per_group"]) > 0, (arch, op, band)


def check_main_r64_band_edge(P: ds.Package, case) -> None:
    """One :data:`MAIN_R64_EDGES` case: ``main_r64_band`` and the oracle agree with the table."""
    label, arch, op, red, groups, sum_m, want = case
    n, k, _cols = dims(op, OUT_COLS, red)
    assert P.cb.main_r64_band(op, n, k, arch, sum_m, groups, P.constants) == want, label
    assert main_r64_oracle(arch, op, red, groups, sum_m) == want, label


def check_main_r64_band_binding(monkeypatch, P: ds.Package, op: str) -> None:
    """Each :data:`MAIN_R64_BIND_CASES` call (meta tensors, every architecture, both row tables): where
    the call fits the span and the oracle holds, one bind of ``main_r64`` on the route (its lead twin
    for an ``m_indptr``) over the whole call, planned with the 256-column tile (``sum_m`` its rows, the
    grid of its rows, the caller's operands, ``out`` and table, no row table); with the bands cleared the
    same call binds the stage it selects, never ``main_r64``.  Every other call binds as with the bands
    cleared.  The bands change a call on sm_100a and sm_103a and none on sm_107a."""
    ds.ensure_lead_registry(monkeypatch, P)
    cb, c = P.cb, P.constants
    block_n = int(c["block_n"])
    changed = {arch: 0 for arch in ds.ARCHES}
    for arch in ds.ARCHES:
        for sms in (148, 152):
            with monkeypatch.context() as scope:
                ds.fake_device(scope, P, arch, sms)
                binds = ds.record_binds(scope, P)
                for rows, groups, red, out_cols, row_pad in MAIN_R64_BIND_CASES:
                    n, k, _cols = dims(op, out_cols, red)
                    for lead in (False, True):
                        what = (
                            arch,
                            sms,
                            op,
                            rows,
                            groups,
                            red,
                            out_cols,
                            row_pad,
                            lead,
                        )
                        binds.clear()
                        launch, a, w, table, out = meta_call(
                            P,
                            op,
                            rows,
                            groups,
                            lead=lead,
                            out_cols=out_cols,
                            reduction=red,
                            row_pad=row_pad,
                        )
                        got = list(binds)
                        with scope.context() as off:
                            no_main_r64_bands(off, P)
                            binds.clear()
                            plain = meta_call(
                                P,
                                op,
                                rows,
                                groups,
                                lead=lead,
                                out_cols=out_cols,
                                reduction=red,
                                row_pad=row_pad,
                            )[0]
                        fits = not cb.row_chunked(rows, out.stride(0), c)
                        if fits:
                            assert "main_r64" not in plain.stages, (what, plain.stages)
                        if not (fits and main_r64_oracle(arch, op, red, groups, rows)):
                            assert launch.stages == plain.stages, (what, launch.stages)
                            assert launch.plan == plain.plan, what
                            continue
                        changed[arch] += 1
                        name = P.jit.select_module(op, arch)
                        route = P.jit.lead_route(name) if lead else name
                        plan = cb.plan_fwd_dgrad(
                            op,
                            sum_m=rows,
                            num_groups=groups,
                            n=n,
                            k=k,
                            sm_count=sms,
                            tile_n=block_n,
                            constants=c,
                            arch=arch,
                        )
                        assert launch.stages == ("main_r64",), (what, launch.stages)
                        assert launch.plan == plan, (what, launch.plan)
                        assert launch.row_tables == () and launch.workspaces == (), what
                        assert len(got) == 1, (what, len(got))
                        bname, bstage, kw = got[0]
                        assert bname == route and bstage == "main_r64", what
                        assert kw["A"] is a and kw["B"] is w, what
                        assert kw["sum_m"] == rows and kw["ldc"] == out.stride(0), what
                        assert kw["grid"] == plan["grid"], what
                        assert (kw["c0"], kw["c1"]) == (plan["c0"], plan["c1"]), what
                        span_shape = (
                            ((rows - 1) * out.stride(0) + out_cols,)
                            if row_pad
                            else (rows, out_cols)
                        )
                        assert tuple(kw["C"].shape) == span_shape, what
                        if lead:
                            ds.assert_m_begin_view(got, table, str(what))
                        else:
                            assert kw["offs"] is table and "m_begin" not in kw, what
    want = {arch: arch in MAIN_R64_BANDS for arch in ds.ARCHES}
    assert {arch: n > 0 for arch, n in changed.items()} == want, changed


#: The calls of :func:`check_main_r64_band_bits`: rows, groups and output columns (skewed groups), and
#: the reductions (each end of the bands and one inside).
R64_BAND_BITS_SHAPE = (262144, 8, 2048)
R64_BAND_BITS_REDUCTIONS = (64, 384, 512)


def check_main_r64_band_bits(
    monkeypatch, P: ds.Package, op: str, record_property
) -> None:
    """GPU: a call in a band of the device's architecture (262,144 rows over 8 skewed groups with empty
    ones, 2048 output columns, the reductions of :data:`R64_BAND_BITS_REDUCTIONS`), over an ``[E]``
    table and over its groups from the second on (an ``m_indptr`` slice), launches ``main_r64`` once and
    gives the bits of the same call with the bands cleared (the stage it selects), again on a second
    launch and from two replays of one CUDA graph that captured it (each into ``out`` refilled with
    :data:`SENTINEL`), and leaves the rows of no group untouched."""
    device = ds.require(P, op)
    arch = ds.arch_of(P, device)
    if not P.constants["main_r64_bands"].get(arch, {}).get(op):
        pytest.skip(f"no main_r64 band for {op} on {arch}")
    rows, groups, out_cols = R64_BAND_BITS_SHAPE
    e0 = 1
    group_sizes = sizes(rows, groups, seed=271)
    table = ends(group_sizes, device, first=0)
    record = {}
    for red in R64_BAND_BITS_REDUCTIONS:
        _n, _k, cols = dims(op, out_cols, red)
        require_memory(device, rows * (cols * 2 + out_cols * 4) * 1.3 / GIB + 2)
        a, w = operands(
            op, rows, groups, device, seed=271 + red, out_cols=out_cols, reduction=red
        )
        for label, wc, tc, lo in (
            ("[E]", w, table[1:], 0),
            ("m_indptr", w[e0:], table[e0:], sum(group_sizes[:e0])),
        ):
            what = f"{op} {arch} N/K {red} {label}"
            one = P.prepare[op](
                a, wc, tc, out=ds.sentinel((rows, out_cols), BF16, device)
            )
            with monkeypatch.context() as scope:
                no_main_r64_bands(scope, P)
                plain = P.prepare[op](
                    a, wc, tc, out=ds.sentinel((rows, out_cols), BF16, device)
                )
            assert one.stages == ("main_r64",) and one.plan["launches"] == 1, (
                what,
                one.stages,
                one.plan,
            )
            assert plain.stages[0] != "main_r64" and plain.plan["launches"] == 1, (
                what,
                plain.stages,
            )
            plain.launch()
            one.launch()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(one.out, plain.out, what)
            ds.assert_untouched(one.out[:lo], f"{what}: rows before the groups")
            ds.assert_untouched(
                one.out[sum(group_sizes) :], f"{what}: rows after the groups"
            )
            ds.fill_word(one.out, ds.SENTINEL[BF16])
            one.launch()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(one.out, plain.out, f"{what}: second launch")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                one.launch()
            for replay in range(2):
                ds.fill_word(one.out, ds.SENTINEL[BF16])
                graph.replay()
                torch.cuda.synchronize(device)
                ds.assert_same_bits(
                    one.out, plain.out, f"{what}: graph replay {replay}"
                )
            del graph
            record[f"{red} {label}"] = {
                "band": wide_record(one),
                "plain": wide_record(plain),
            }
            del one, plain
        del a, w
    record_property("bound", record)


# ---------------------------------------------------------------------------
# One claim queue (one_queue_fwd_min_rows)
# ---------------------------------------------------------------------------

#: The rows of ``one_queue_fwd_min_rows``: per architecture, a forward pass with the
#: 512-column tile over at least that many rows passes every cluster to claim queue 0
#: (``c0 = clusters``, ``c1 = 0``) in place of the even split.
ONE_QUEUE_FWD_MIN_ROWS = {"sm_100a": 262144}

#: (label, architecture, op, rows, tile, one queue): the floor and one row below it, a
#: long call, the 256-column tile, the data gradient, the architectures without the
#: rule and no architecture.
ONE_QUEUE_EDGES = (
    ("f100_wide_rows262144", "sm_100a", "fwd", 262144, "wide", True),
    ("f100_wide_rows262143", "sm_100a", "fwd", 262143, "wide", False),
    ("f100_wide_rows2097024", "sm_100a", "fwd", 2097024, "wide", True),
    ("f100_main_rows524287", "sm_100a", "fwd", 524287, "main", False),
    ("d100_wide_rows524287", "sm_100a", "dgrad", 524287, "wide", False),
    ("f103_wide_rows524287", "sm_103a", "fwd", 524287, "wide", False),
    ("f107_wide_rows524287", "sm_107a", "fwd", 524287, "wide", False),
    ("fnone_wide_rows524287", None, "fwd", 524287, "wide", False),
)

#: The forward calls of :func:`check_one_queue_binding` (meta tensors): rows, groups,
#: output columns and reduction.  The floor, one row below it and a long call.
ONE_QUEUE_BIND_CASES = (
    (262144, 32, 1536, 1536),
    (262143, 32, 1536, 1536),
    (524287, 32, 4096, 1024),
)

#: The call of :func:`check_one_queue_bits`: rows, groups (skewed), output columns and
#: reduction.
ONE_QUEUE_BITS_SHAPE = (262144, 32, 1536, 1536)


def even_split(clusters: int) -> tuple[int, int]:
    """``(c0, c1)`` of the even split of ``clusters`` clusters over the two queues."""
    return clusters // 2, clusters - clusters // 2


def one_queue_oracle(arch, op: str, rows: int, tile_n: int, wide_n: int) -> bool:
    """The rule of :data:`ONE_QUEUE_FWD_MIN_ROWS` written out."""
    floor = ONE_QUEUE_FWD_MIN_ROWS.get(arch)
    return op == "fwd" and floor is not None and tile_n == wide_n and rows >= floor


def no_one_queue(scope, P: ds.Package) -> None:
    """Under ``scope`` (a monkeypatch context) every launch passes the even split."""
    scope.setitem(P.constants, "one_queue_fwd_min_rows", {})


def check_one_queue_constants(P: ds.Package) -> None:
    """The shipped rows are :data:`ONE_QUEUE_FWD_MIN_ROWS`, named only for architectures whose
    forward pass takes the wide tile (``wide_fwd_archs``) and whose clusters claim from two
    queues, one per locality domain (``domain_split_archs``), with positive rows."""
    c = P.constants
    assert c["one_queue_fwd_min_rows"] == ONE_QUEUE_FWD_MIN_ROWS
    for arch, floor in c["one_queue_fwd_min_rows"].items():
        assert arch in c["wide_fwd_archs"], arch
        assert arch in c["domain_split_archs"], arch
        assert int(floor) > 0, (arch, floor)


def check_one_queue_edge(monkeypatch, P: ds.Package, case) -> None:
    """One :data:`ONE_QUEUE_EDGES` case: ``one_queue_fwd`` and the oracle agree with the
    table; at 148 and 152 SMs the plan passes ``c0 = clusters``, ``c1 = 0`` where the rule
    holds and the even split elsewhere, and every other field of the plan is the field of
    the plan with the rule cleared."""
    label, arch, op, rows, tile, want = case
    cb, c = P.cb, P.constants
    wide_n = int(c["wide_block_n"])
    tile_n = wide_n if tile == "wide" else int(c["block_n"])
    assert cb.one_queue_fwd(op, arch, rows, tile_n, c) == want, label
    assert one_queue_oracle(arch, op, rows, tile_n, wide_n) == want, label
    for sms in (148, 152):
        what = (label, sms)
        kw = {"sum_m": rows, "num_groups": 32, "n": 4096, "k": 1024, "sm_count": sms}
        kw.update(tile_n=tile_n, constants=c, arch=arch)
        plan = cb.plan_fwd_dgrad(op, **kw)
        with monkeypatch.context() as off:
            no_one_queue(off, P)
            even = cb.plan_fwd_dgrad(op, **kw)
        clusters = int(plan["clusters"])
        split = (clusters, 0) if want else even_split(clusters)
        assert (plan["c0"], plan["c1"]) == split, (what, plan)
        assert (even["c0"], even["c1"]) == even_split(clusters), (what, even)
        rest = {k: v for k, v in plan.items() if k not in ("c0", "c1")}
        assert rest == {k: v for k, v in even.items() if k not in ("c0", "c1")}, what


def check_one_queue_binding(monkeypatch, P: ds.Package) -> None:
    """Each :data:`ONE_QUEUE_BIND_CASES` forward call (meta tensors, every architecture,
    both row tables) binds the stages of the same call with the rule cleared in one launch,
    whose plan and bind pass ``c0 = clusters``, ``c1 = 0`` where the oracle holds for the
    plan's tile and the even split elsewhere.  The rule changes a call on sm_100a and none
    on sm_103a or sm_107a."""
    ds.ensure_lead_registry(monkeypatch, P)
    wide_n = int(P.constants["wide_block_n"])
    changed = {arch: 0 for arch in ds.ARCHES}
    for arch in ds.ARCHES:
        with monkeypatch.context() as scope:
            ds.fake_device(scope, P, arch, 148)
            binds = ds.record_binds(scope, P)
            for rows, groups, out_cols, red in ONE_QUEUE_BIND_CASES:
                for lead in (False, True):
                    what = (arch, rows, groups, out_cols, red, lead)
                    kw = {"lead": lead, "out_cols": out_cols, "reduction": red}
                    binds.clear()
                    launch = meta_call(P, "fwd", rows, groups, **kw)[0]
                    got = list(binds)
                    with scope.context() as off:
                        no_one_queue(off, P)
                        plain = meta_call(P, "fwd", rows, groups, **kw)[0]
                    assert launch.stages == plain.stages, (what, launch.stages)
                    assert launch.plan["launches"] == plain.plan["launches"] == 1, what
                    tile_n = int(launch.plan["tile_n"])
                    one = one_queue_oracle(arch, "fwd", rows, tile_n, wide_n)
                    clusters = int(launch.plan["clusters"])
                    split = (clusters, 0) if one else even_split(clusters)
                    assert (launch.plan["c0"], launch.plan["c1"]) == split, what
                    plain_split = (plain.plan["c0"], plain.plan["c1"])
                    assert plain_split == even_split(clusters), what
                    assert len(got) == 1, (what, len(got))
                    assert (got[0][2]["c0"], got[0][2]["c1"]) == split, what
                    changed[arch] += int(one)
    want = {arch: arch in ONE_QUEUE_FWD_MIN_ROWS for arch in ds.ARCHES}
    assert {arch: n > 0 for arch, n in changed.items()} == want, changed


def check_one_queue_bits(monkeypatch, P: ds.Package, record_property) -> None:
    """GPU: a forward call with the wide tile at the rows of :data:`ONE_QUEUE_BITS_SHAPE`
    (at least the device architecture's ``one_queue_fwd_min_rows``), over an ``[E]`` table
    and an ``m_indptr`` slice from its second group, passes ``c0 = clusters``, ``c1 = 0``
    and gives the bits of the same call with the rule cleared (the even split), again on a
    second launch and from two replays of one CUDA graph that captured it (each into
    ``out`` refilled with :data:`SENTINEL`), and leaves the rows of no group untouched."""
    device = ds.require(P, "fwd")
    arch = ds.arch_of(P, device)
    floor = P.constants["one_queue_fwd_min_rows"].get(arch)
    if floor is None:
        pytest.skip(f"every forward launch passes the even split on {arch}")
    rows, groups, out_cols, red = ONE_QUEUE_BITS_SHAPE
    rows = max(rows, int(floor))
    e0 = 1
    group_sizes = sizes(rows, groups, seed=307)
    table = ends(group_sizes, device, first=0)
    _n, _k, cols = dims("fwd", out_cols, red)
    require_memory(device, rows * (cols * 2 + out_cols * 4) * 1.3 / GIB + 2)
    kw = {"seed": 307, "out_cols": out_cols, "reduction": red}
    a, w = operands("fwd", rows, groups, device, **kw)
    wide_n = int(P.constants["wide_block_n"])
    shape = (rows, out_cols)
    end = sum(group_sizes)
    record = {}
    for label, wc, tc, lo in (
        ("[E]", w, table[1:], 0),
        ("m_indptr", w[e0:], table[e0:], sum(group_sizes[:e0])),
    ):
        what = f"fwd {arch} {label}"
        one = P.prepare["fwd"](a, wc, tc, out=ds.sentinel(shape, BF16, device))
        with monkeypatch.context() as scope:
            no_one_queue(scope, P)
            plain = P.prepare["fwd"](a, wc, tc, out=ds.sentinel(shape, BF16, device))
        assert one.stages == plain.stages, (what, one.stages, plain.stages)
        assert int(one.plan["tile_n"]) == wide_n, (what, one.stages)
        clusters = int(one.plan["clusters"])
        assert (one.plan["c0"], one.plan["c1"]) == (clusters, 0), (what, one.plan)
        assert (plain.plan["c0"], plain.plan["c1"]) == even_split(clusters), what
        plain.launch()
        one.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(one.out, plain.out, what)
        ds.assert_untouched(one.out[:lo], f"{what}: rows before the groups")
        ds.assert_untouched(one.out[end:], f"{what}: rows after the groups")
        ds.fill_word(one.out, ds.SENTINEL[BF16])
        one.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(one.out, plain.out, f"{what}: second launch")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            one.launch()
        for replay in range(2):
            ds.fill_word(one.out, ds.SENTINEL[BF16])
            graph.replay()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(one.out, plain.out, f"{what}: graph replay {replay}")
        del graph
        record[label] = {"one_queue": wide_record(one), "even": wide_record(plain)}
        del one, plain
    del a, w
    record_property("bound", record)


# ---------------------------------------------------------------------------  # O13D(g80)
# Captured one claim queue (one_queue_fwd_capture_min_rows)  # O13D(g80)
# ---------------------------------------------------------------------------  # O13D(g80)

#: Per architecture, the rule of ``one_queue_fwd_capture``: the least rows per launch,  # O13D(g80)
#: the least SM-pair gap of a probed split and the largest group weight (``N * K``).  # O13D(g80)
CAPTURE_ONE_QUEUE = {"sm_103a": (131072, 4, 12582912)}  # O13D(g80)

#: (label, architecture, op, rows, tile, N, K, die-gated): the floor and one row below  # O13D(g80)
#: it, a long call, the weight bound and a weight above it, the 256-column tile, the  # O13D(g80)
#: data gradient, the architectures without the rule and no architecture.  # O13D(g80)
CAPTURE_ONE_QUEUE_EDGES = (  # O13D(g80)
    ("f103_r131072", "sm_103a", "fwd", 131072, "wide", 4096, 1024, True),  # O13D(g80)
    ("f103_r131071", "sm_103a", "fwd", 131071, "wide", 4096, 1024, False),  # O13D(g80)
    ("f103_r655360", "sm_103a", "fwd", 655360, "wide", 4096, 1024, True),  # O13D(g80)
    ("f103_wmax", "sm_103a", "fwd", 262144, "wide", 6144, 2048, True),  # O13D(g80)
    ("f103_wover", "sm_103a", "fwd", 262144, "wide", 6144, 2112, False),  # O13D(g80)
    ("f103_main", "sm_103a", "fwd", 524287, "main", 4096, 1024, False),  # O13D(g80)
    ("d103_wide", "sm_103a", "dgrad", 524287, "wide", 4096, 1024, False),  # O13D(g80)
    ("f100_wide", "sm_100a", "fwd", 524287, "wide", 4096, 1024, False),  # O13D(g80)
    ("f107_wide", "sm_107a", "fwd", 524287, "wide", 4096, 1024, False),  # O13D(g80)
    ("fnone_wide", None, "fwd", 524287, "wide", 4096, 1024, False),  # O13D(g80)
)  # O13D(g80)

#: The forward calls of :func:`check_capture_one_queue_binding` (meta tensors): rows,  # O13D(g80)
#: groups, output columns, reduction and whether the rule holds for every launch on  # O13D(g80)
#: an architecture that has it.  The floor, one row below it, a call of two row  # O13D(g80)
#: chunks of 327680 rows and a weight above the bound.  # O13D(g80)
CAPTURE_ONE_QUEUE_BIND_CASES = (  # O13D(g80)
    (131072, 32, 4096, 1024, True),  # O13D(g80)
    (131071, 32, 4096, 1024, False),  # O13D(g80)
    (655360, 32, 4096, 1024, True),  # O13D(g80)
    (262144, 32, 7168, 2048, False),  # O13D(g80)
)  # O13D(g80)


def capture_one_queue_oracle(  # O13D(g80)
    arch,  # O13D(g80)
    op: str,  # O13D(g80)
    rows: int,  # O13D(g80)
    tile_n: int,  # O13D(g80)
    wide_n: int,  # O13D(g80)
    n: int,  # O13D(g80)
    k: int,  # O13D(g80)
) -> bool:  # O13D(g80)
    """The rule of :data:`CAPTURE_ONE_QUEUE` written out."""
    rule = CAPTURE_ONE_QUEUE.get(arch)  # O13D(g80)
    if op != "fwd" or rule is None or tile_n != wide_n:  # O13D(g80)
        return False  # O13D(g80)
    floor, _gap, weight = rule  # O13D(g80)
    return rows >= floor and n * k <= weight  # O13D(g80)


def no_capture_one_queue(scope, P: ds.Package) -> None:  # O13D(g80)
    """Under ``scope`` (a monkeypatch context) no plan is die-gated."""
    scope.setitem(P.constants, "one_queue_fwd_capture_min_rows", {})  # O13D(g80)


def check_capture_one_queue_constants(P: ds.Package) -> None:  # O13D(g80)
    """The shipped rule is :data:`CAPTURE_ONE_QUEUE`, named only for architectures whose
    forward pass takes the wide tile (``wide_fwd_archs``) and whose capture reserve probes
    its workspaces (``domain_split_archs``), with positive values; the forward is not in
    ``domain_split_ops``, so no launch is both probed and die-gated."""
    c = P.constants  # O13D(g80)
    keys = ("min_rows", "min_pair_gap", "max_weight_elems")  # O13D(g80)
    tables = [c[f"one_queue_fwd_capture_{key}"] for key in keys]  # O13D(g80)
    assert all(set(t) == set(CAPTURE_ONE_QUEUE) for t in tables), tables  # O13D(g80)
    for arch, rule in CAPTURE_ONE_QUEUE.items():  # O13D(g80)
        assert tuple(int(t[arch]) for t in tables) == rule, (arch, tables)  # O13D(g80)
        assert arch in c["wide_fwd_archs"], arch  # O13D(g80)
        assert arch in c["domain_split_archs"], arch  # O13D(g80)
        assert all(v > 0 for v in rule), (arch, rule)  # O13D(g80)
    assert "fwd" not in c["domain_split_ops"], c["domain_split_ops"]  # O13D(g80)


def check_capture_one_queue_edge(monkeypatch, P: ds.Package, case) -> None:  # O13D(g80)
    """One :data:`CAPTURE_ONE_QUEUE_EDGES` case: ``one_queue_fwd_capture`` and the oracle
    agree with the table; at 148 and 152 SMs the plan has ``capture_queue_split ==
    "die_gated"`` where the rule holds and no such key elsewhere, and is otherwise the plan
    with the rule cleared (the split an eager launch passes is unchanged)."""
    label, arch, op, rows, tile, n, k, want = case  # O13D(g80)
    cb, c = P.cb, P.constants  # O13D(g80)
    wide_n = int(c["wide_block_n"])  # O13D(g80)
    tile_n = wide_n if tile == "wide" else int(c["block_n"])  # O13D(g80)
    got = cb.one_queue_fwd_capture(op, arch, rows, tile_n, n, k, c)  # O13D(g80)
    assert got == want, label  # O13D(g80)
    oracle = capture_one_queue_oracle(arch, op, rows, tile_n, wide_n, n, k)  # O13D(g80)
    assert oracle == want, label  # O13D(g80)
    for sms in (148, 152):  # O13D(g80)
        kw = {"sum_m": rows, "num_groups": 32, "n": n, "k": k}  # O13D(g80)
        kw.update(sm_count=sms, tile_n=tile_n, constants=c, arch=arch)  # O13D(g80)
        plan = cb.plan_fwd_dgrad(op, **kw)  # O13D(g80)
        with monkeypatch.context() as off:  # O13D(g80)
            no_capture_one_queue(off, P)  # O13D(g80)
            plain = cb.plan_fwd_dgrad(op, **kw)  # O13D(g80)
        assert "capture_queue_split" not in plain, (label, sms, plain)  # O13D(g80)
        gated = plan.pop("capture_queue_split", None)  # O13D(g80)
        expect = "die_gated" if want else None  # O13D(g80)
        assert gated == expect, (label, sms, gated)  # O13D(g80)
        assert plan == plain, (label, sms, plan, plain)  # O13D(g80)


def _bind_key(bound) -> tuple:  # O13D(g80)
    """The route, stage, split and grid of one recorded bind (:func:`record_binds`)."""
    name, stage, kwargs = bound  # O13D(g80)
    return name, stage, kwargs["c0"], kwargs["c1"], kwargs["grid"]  # O13D(g80)


def _gated_call(scope, P: ds.Package, binds, arch, case, lead) -> bool:  # O13D(g80)
    """One forward call of :func:`check_capture_one_queue_binding`; whether the rule holds
    for every launch of it."""
    rows, groups, out_cols, red, _want = case  # O13D(g80)
    n, k = out_cols, red  # O13D(g80)
    c = P.constants  # O13D(g80)
    what = (arch, case, lead)  # O13D(g80)
    kw = {"lead": lead, "out_cols": out_cols, "reduction": red}  # O13D(g80)
    binds.clear()  # O13D(g80)
    launch = meta_call(P, "fwd", rows, groups, **kw)[0]  # O13D(g80)
    got = [_bind_key(b) for b in binds]  # O13D(g80)
    binds.clear()  # O13D(g80)
    with scope.context() as off:  # O13D(g80)
        no_capture_one_queue(off, P)  # O13D(g80)
        plain = meta_call(P, "fwd", rows, groups, **kw)[0]  # O13D(g80)
    want = [_bind_key(b) for b in binds]  # O13D(g80)
    assert got == want and launch.stages == plain.stages, what  # O13D(g80)
    assert not any(item.capture_slots for item in plain.launches), what  # O13D(g80)
    tile_n, wide = int(launch.plan["tile_n"]), int(c["wide_block_n"])  # O13D(g80)
    chunks = launch.plan.get("row_chunks", ((0, rows),))  # O13D(g80)
    assert len(chunks) == len(launch.launches) == len(got), what  # O13D(g80)
    gated = []  # O13D(g80)
    for item, (_start, r), bound in zip(launch.launches, chunks, got):  # O13D(g80)
        one = capture_one_queue_oracle(arch, "fwd", r, tile_n, wide, n, k)  # O13D(g80)
        gated.append(one)  # O13D(g80)
        if not one:  # O13D(g80)
            assert item.capture_slots == (), (what, item.capture_slots)  # O13D(g80)
            continue  # O13D(g80)
        plan_args = P.jit.PROGRAMS[item.program]["arg_plan"]  # O13D(g80)
        names = [arg for _kind, arg in plan_args]  # O13D(g80)
        slots = tuple(names.index(arg) for arg in ("sched", "c0", "c1"))  # O13D(g80)
        clusters = int(bound[2]) + int(bound[3])  # O13D(g80)
        gap = CAPTURE_ONE_QUEUE[arch][1]  # O13D(g80)
        assert item.capture_slots == (*slots, clusters, gap), what  # O13D(g80)
    key = launch.plan.get("capture_queue_split")  # O13D(g80)
    assert key == ("die_gated" if all(gated) else None), (what, key)  # O13D(g80)
    assert "capture_queue_split" not in plain.plan, what  # O13D(g80)
    return all(gated)  # O13D(g80)


def check_capture_one_queue_binding(monkeypatch, P: ds.Package) -> None:  # O13D(g80)
    """Each :data:`CAPTURE_ONE_QUEUE_BIND_CASES` forward call (meta tensors, every
    architecture, both row tables) binds the routes, stages, splits and grids of the same call
    with the rule cleared, in the same launches; each launch keeps the capture slots of the
    rule (the positions of ``sched``, ``c0`` and ``c1`` among its program's arguments, its
    clusters and the gap) where the oracle holds for its rows and tile, and none elsewhere,
    and the plan has ``capture_queue_split`` where every launch has them.  The rule holds
    for the calls the table names on the architectures of :data:`CAPTURE_ONE_QUEUE` and for
    none elsewhere."""
    ds.ensure_lead_registry(monkeypatch, P)  # O13D(g80)
    for arch in ds.ARCHES:  # O13D(g80)
        with monkeypatch.context() as scope:  # O13D(g80)
            ds.fake_device(scope, P, arch, 148)  # O13D(g80)
            binds = ds.record_binds(scope, P)  # O13D(g80)
            for case in CAPTURE_ONE_QUEUE_BIND_CASES:  # O13D(g80)
                want = case[4] and arch in CAPTURE_ONE_QUEUE  # O13D(g80)
                for lead in (False, True):  # O13D(g80)
                    got = _gated_call(scope, P, binds, arch, case, lead)  # O13D(g80)
                    assert got == want, (arch, case, lead, got)  # O13D(g80)
