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

Wide outputs of the non-deterministic ragged BF16 MoE grouped GEMM: forward and data-gradient
outputs whose span passes 2^31 - 1 elements launch in row chunks on the architectures of
``wide_rows_archs`` (``tests/cake/test_helpers/cake_moe_wide_rows.py`` has the checks).

On the CPU: the shipped constants, the chunk arithmetic, the row tables of the chunks, a call
within the span planned and bound as one launch, a wide call's chunks, rows and row tables (meta
tensors over sm_100a, sm_103a and sm_107a), the order of a wide call's launch (every chunk's
stream workspaces first, then each chunk's row table right before its launch), and the refusals
(an architecture taken out of ``wide_rows_archs``, a row pitch past the span).  On a GPU:
forced chunks of every served stage against one launch (bitwise), one row below, at and one row
above 1, 2 and 3 times a lowered row limit with zero-row groups at the chunk starts against one
launch (bitwise, eager, a second launch and graph replays), the issue's 655,360 rows over 64
and 32 skewed groups and the boundary row counts 524,286 / 524,287 / 524,288 / 524,289 /
1,048,573 / 1,048,574 / 1,048,575 / 1,048,576 judged
against the naive BF16 tier and windowed bitwise against independent calls within the span, an
``m_indptr`` device slice into a slice of a larger ``out``, dynamic routings eager and from one
CUDA graph with no host synchronization, a checkpointed MoE block, a weight gradient whose operands
pass 2^31 elements, and repeats.  Where ``rows64_stages`` names the 64-bit row twin of its stage
and the route serves it, a wide call launches the twin once instead (``main_r64`` of ``main``; a
call that selects ``main_wide_ts22`` keeps its row chunks): on the CPU the twin constants and
registry and the twin each wide call binds; on a GPU each served twin at 524,288 rows bitwise
against the same call in 32-bit row chunks (both row tables, eager, a second launch and graph
replays).  The chunk checks turn the twins off where they force or expect chunks.  A call within
the span in a band of ``main_r64_bands`` launches ``main_r64``: on the CPU the band constants, the
bands at their edges and the bind of each call (meta tensors, every architecture); on a GPU such a
call bitwise against the same call with the bands cleared (both row tables, eager, a second launch
and graph replays).
A forward pass with the 512-column tile over at least ``one_queue_fwd_min_rows`` rows passes every
cluster to claim queue 0: on the CPU the shipped rows, the rule at its edges and the split each call
binds (meta tensors, every architecture); on a GPU such a call bitwise against the same call with
the even split (both row tables, eager, a second launch and graph replays).
A forward pass with the 512-column tile over at least ``one_queue_fwd_capture_min_rows`` rows per
launch and a weight of at most ``one_queue_fwd_capture_max_weight_elems`` elements plans
``capture_queue_split == "die_gated"``: on the CPU the shipped rule, the rule at its edges and the
capture slots each call binds (meta tensors, every architecture);
``test_cake_moe_grouped_gemm_nondet_train_capture.py`` checks the split a captured launch passes.
"""

import pytest

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.cake.test_helpers import cake_moe_wide_rows as wr

P = ds.Package("cake_moe_grouped_gemm_nondet_train")


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_wide_rows_constants():
    wr.check_constants(P)


@pytest.mark.cpu_only
def test_row_chunks_fit_the_span():
    wr.check_row_chunks(P)


@pytest.mark.cpu_only
def test_row_tables_hold_each_chunks_rows():
    wr.check_row_tables(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_within_span_binds_one_launch(op, monkeypatch):
    wr.check_within_span(monkeypatch, P, op)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_wide_call_binds_row_chunks(op, monkeypatch):
    wr.check_wide_binding(monkeypatch, P, op)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_wide_call_refusals(op, monkeypatch):
    wr.check_refusals(monkeypatch, P, op)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_wide_launch_writes_each_table_before_its_chunk(op, monkeypatch):
    wr.check_launch_order(monkeypatch, P, op)


@pytest.mark.cpu_only
def test_rows64_twin_constants_and_registry():
    wr.check_rows64_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_wide_call_binds_the_rows64_twin(op, monkeypatch):
    wr.check_rows64_binding(monkeypatch, P, op)


@pytest.mark.cpu_only
def test_main_r64_band_constants():
    wr.check_main_r64_band_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", wr.MAIN_R64_EDGES, ids=[case[0] for case in wr.MAIN_R64_EDGES]
)
def test_main_r64_band_at_its_edges(case):
    wr.check_main_r64_band_edge(P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_call_in_a_main_r64_band_binds_main_r64(op, monkeypatch):
    wr.check_main_r64_band_binding(monkeypatch, P, op)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op,form", ds.row_form_cases(P, wr.ROW_OPS))
def test_forced_chunks_give_one_launch_bits(op, form, monkeypatch, record_property):
    wr.check_forced_chunks(monkeypatch, P, op, form, record_property)


@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_chunk_limits_give_one_launch_bits(op, monkeypatch, record_property):
    wr.check_chunk_limits(monkeypatch, P, op, record_property)


@pytest.mark.parametrize("form", tuple(wr.RO64_FORMS))
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_rows64_twin_gives_the_row_chunks_bits(op, form, monkeypatch, record_property):
    wr.check_rows64_wide(monkeypatch, P, op, form, record_property)


@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_main_r64_band_gives_the_stage_bits(op, monkeypatch, record_property):
    wr.check_main_r64_band_bits(monkeypatch, P, op, record_property)


@pytest.mark.parametrize("groups", wr.ISSUE_GROUPS)
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_issue_rows_meet_the_naive_tier(op, groups, monkeypatch, record_property):
    wr.check_issue_rows(monkeypatch, P, op, wr.ISSUE_ROWS, groups, record_property)


@pytest.mark.parametrize("rows", wr.BOUNDARY_ROWS)
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_boundary_rows_meet_the_naive_tier(op, rows, monkeypatch, record_property):
    wr.check_issue_rows(monkeypatch, P, op, rows, 64, record_property)


@pytest.mark.parametrize("rows", wr.CHUNK_LIMIT_ROWS)
@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_chunk_limit_rows_meet_the_naive_tier(op, rows, monkeypatch, record_property):
    wr.check_issue_rows(monkeypatch, P, op, rows, 64, record_property)


@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_device_slice_into_a_slice_of_out(op, record_property):
    wr.check_slice(P, op, record_property)


@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_dynamic_rows_graph_and_no_host_sync(op, record_property):
    wr.check_dynamic_rows(P, op, record_property)


def test_checkpointed_block_gives_the_plain_bits(record_property):
    wr.check_checkpoint_block(P, record_property)


def test_wgrad_operands_past_the_span_meet_the_naive_tier(record_property):
    wr.check_wgrad_operands(P, record_property)


@pytest.mark.parametrize("op", wr.ROW_OPS)
def test_wide_launch_repeats_bit_for_bit(op, record_property):
    wr.check_repeat(P, op, record_property)


# ---------------------------------------------------------------------------
# One claim queue (one_queue_fwd_min_rows)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_one_queue_constants():
    wr.check_one_queue_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", wr.ONE_QUEUE_EDGES, ids=[case[0] for case in wr.ONE_QUEUE_EDGES]
)
def test_one_queue_at_its_edges(case, monkeypatch):
    wr.check_one_queue_edge(monkeypatch, P, case)


@pytest.mark.cpu_only
def test_long_wide_forward_binds_one_queue(monkeypatch):
    wr.check_one_queue_binding(monkeypatch, P)


def test_one_queue_gives_the_bits_of_the_even_split(monkeypatch, record_property):
    wr.check_one_queue_bits(monkeypatch, P, record_property)


# ---------------------------------------------------------------------------  # O13D(g80)
# Captured one claim queue (one_queue_fwd_capture_min_rows)  # O13D(g80)
# ---------------------------------------------------------------------------  # O13D(g80)


@pytest.mark.cpu_only  # O13D(g80)
def test_capture_one_queue_constants():  # O13D(g80)
    wr.check_capture_one_queue_constants(P)  # O13D(g80)


@pytest.mark.cpu_only  # O13D(g80)
@pytest.mark.parametrize(  # O13D(g80)
    "case",  # O13D(g80)
    wr.CAPTURE_ONE_QUEUE_EDGES,  # O13D(g80)
    ids=[case[0] for case in wr.CAPTURE_ONE_QUEUE_EDGES],  # O13D(g80)
)  # O13D(g80)
def test_capture_one_queue_at_its_edges(case, monkeypatch):  # O13D(g80)
    wr.check_capture_one_queue_edge(monkeypatch, P, case)  # O13D(g80)


@pytest.mark.cpu_only  # O13D(g80)
def test_long_wide_forward_binds_capture_slots(monkeypatch):  # O13D(g80)
    wr.check_capture_one_queue_binding(monkeypatch, P)  # O13D(g80)
