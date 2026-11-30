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

Forward and data-gradient stage rules of the non-deterministic ragged BF16 MoE grouped GEMM
(``tests/cake/test_helpers/cake_moe_row_rules.py`` has the checks): the 2 / 2 head / tail twin
of the domain-scheduled wide tile (``main_wide_ts22``) and the sm_107a data-gradient evict-first
band, and the reduction floor of the wide programs.  On the CPU: the constants, the edges of
each rule, the one-launch bound of ``main_wide_ts22`` at a row-padded ``out``, a grid of shapes
on which each rule changes only its own calls, the binding of ``main_wide_ts22`` on the route
and its lead twin (meta tensors), the stage of each forced wide stage at and below its
floor, the short-reduction bands that take ``main``, the sm_100a boxes of
``main_wide_ts22``, the staged main bands that take ``main_stg`` in place of ``main`` and
the swapped-tail bands that take ``main_sw`` (constants, edges, grid, binding).  On a GPU:
``main_wide_ts22`` gives the bits of the stage the call takes without the rule (either rule),
a call in a short-reduction band the bits of its wide stage, a call in a staged main band the
bits of ``main``, and a call in a swapped-tail band (``main_sw``, in place of ``main`` or
``main_wide``) the bits of the stage it takes without the bands.
"""

import pytest

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.cake.test_helpers import cake_moe_row_rules as rr

P = ds.Package("cake_moe_grouped_gemm_nondet_train")
ARCHES = ("sm_100a", "sm_103a", "sm_107a")


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_ts22_constants_are_the_measured_regions():
    rr.check_ts22_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", rr.TS22_EDGES, ids=[case[0] for case in rr.TS22_EDGES])
def test_ts22_rule_at_its_edges(case, monkeypatch):
    rr.check_ts22_edge(monkeypatch, P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", rr.TS22_PITCH_EDGES, ids=[case[0] for case in rr.TS22_PITCH_EDGES]
)
def test_ts22_needs_one_launch(case, monkeypatch):
    rr.check_ts22_pitch_edge(monkeypatch, P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_ts22_changes_only_its_regions(arch, monkeypatch):
    rr.check_ts22_grid(monkeypatch, P, arch)


@pytest.mark.cpu_only
def test_ts22_needs_its_stage_served(monkeypatch):
    rr.check_ts22_unserved(monkeypatch, P)


@pytest.mark.cpu_only
def test_ts22_binds_on_the_route_and_its_lead_twin(monkeypatch):
    rr.check_ts22_binding(monkeypatch, P)


@pytest.mark.cpu_only
def test_evict_first_band_constants():
    rr.check_band_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", rr.BAND_EDGES, ids=[case[0] for case in rr.BAND_EDGES])
def test_evict_first_band_at_its_edges(case):
    rr.check_band_edge(P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_evict_first_band_changes_only_its_calls(arch):
    rr.check_band_grid(P, arch)


@pytest.mark.cpu_only
def test_wide_floor_constants():
    rr.check_floor_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("op", rr.ROW_OPS)
def test_wide_stages_keep_their_reduction_floor(op, arch, monkeypatch):
    rr.check_floor(monkeypatch, P, op, arch)


@pytest.mark.cpu_only
def test_ts22_boxes_are_the_measured_boxes():
    rr.check_ts22_box_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", rr.TS22_BOX_EDGES, ids=[case[0] for case in rr.TS22_BOX_EDGES]
)
def test_ts22_boxes_at_their_edges(case):
    rr.check_ts22_box_edge(P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_ts22_boxes_change_only_their_calls(arch):
    rr.check_ts22_box_grid(P, arch)


@pytest.mark.cpu_only
def test_ts22_boxes_bind_in_one_launch_and_in_row_chunks(monkeypatch):
    rr.check_ts22_box_binding(monkeypatch, P)


@pytest.mark.cpu_only
def test_main_bands_are_the_measured_bands():
    rr.check_main_band_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", rr.MAIN_BAND_EDGES, ids=[case[0] for case in rr.MAIN_BAND_EDGES]
)
def test_main_band_at_its_edges(case):
    rr.check_main_band_edge(P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_main_bands_change_only_their_calls(arch):
    rr.check_main_band_grid(P, arch)


@pytest.mark.cpu_only
def test_main_band_binds_main_on_the_route_and_its_lead_twin(monkeypatch):
    rr.check_main_band_binding(monkeypatch, P)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", rr.TS22_OPS)
def test_ts22_gives_the_bits_without_the_rule(op):
    rr.check_ts22_bits(P, op)


@pytest.mark.parametrize("op", rr.ROW_OPS)
def test_main_band_gives_the_bits_of_the_wide_stage(op):
    rr.check_main_band_bits(P, op)


@pytest.mark.parametrize("op", rr.ROW_OPS)
def test_ts22_boxes_give_the_bits_without_the_rule(op):
    rr.check_ts22_box_bits(P, op)


# ---------------------------------------------------------------------------
# Posted wide twins
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_posted_constants_and_registry():
    rr.check_posted_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", rr.ROW_OPS)
def test_posted_twin_binds_for_a_long_reduction(op, monkeypatch):
    rr.check_posted_binding(monkeypatch, P, op)


@pytest.mark.parametrize("form", rr.POSTED_FORMS[1:])
@pytest.mark.parametrize("op", rr.ROW_OPS)
def test_posted_twin_gives_the_bits_of_its_stage(op, form, monkeypatch):
    rr.check_posted_bits(monkeypatch, P, op, form)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", rr.ROW_OPS)
def test_posted_skip_boxes_keep_the_stage(op, monkeypatch):
    rr.check_posted_skip(monkeypatch, P, op)


# ---------------------------------------------------------------------------
# Staged main (main_stg)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_staged_main_constants_are_the_measured_bands():
    rr.check_staged_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", rr.STAGED_EDGES, ids=[case[0] for case in rr.STAGED_EDGES]
)
def test_staged_main_at_its_edges(case):
    rr.check_staged_edge(P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_staged_main_changes_only_main_in_its_bands(arch):
    rr.check_staged_grid(P, arch)


@pytest.mark.cpu_only
def test_staged_main_needs_its_stage_served(monkeypatch):
    rr.check_staged_unserved(monkeypatch, P)


@pytest.mark.cpu_only
def test_staged_main_binds_on_the_route_and_its_lead_twin(monkeypatch):
    rr.check_staged_binding(monkeypatch, P)


@pytest.mark.parametrize("op", ["fwd", "dgrad"])
def test_staged_main_gives_the_bits_of_main(op):
    rr.check_staged_bits(P, op)


# ---------------------------------------------------------------------------
# Swapped tails (main_sw)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_swapped_tail_constants_are_the_measured_bands():
    rr.check_swap_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", rr.SWAP_EDGES, ids=[case[0] for case in rr.SWAP_EDGES])
def test_swapped_tails_at_their_edges(case):
    rr.check_swap_edge(P, case)


@pytest.mark.cpu_only
def test_swapped_tails_replace_main_and_main_wide():
    rr.check_swap_bases(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_swapped_tails_change_only_the_calls_in_their_bands(arch):
    rr.check_swap_grid(P, arch)


@pytest.mark.cpu_only
def test_swapped_tails_need_their_stage_served(monkeypatch):
    rr.check_swap_unserved(monkeypatch, P)


@pytest.mark.cpu_only
def test_swapped_tails_bind_on_the_route_and_its_lead_twin(monkeypatch):
    rr.check_swap_binding(monkeypatch, P)


def test_swapped_tails_give_the_bits_of_their_stage():
    rr.check_swap_bits(P, "dgrad")
