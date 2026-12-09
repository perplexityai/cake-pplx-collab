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

Device slices of the deterministic ragged BF16 MoE grouped GEMM: ``m_indptr[E + 1]``
row tables whose first entry is above 0 (``tests/cake/test_helpers/cake_moe_device_slice.py``
has the checks and the two references).

On the CPU: the registry's lead twins mirror the routes, their builds share the
CUDA floor, the row table is read on the shape alone and passed as views, an ``m_indptr``
never falls back to a route without its lead twin, ``_bind`` refuses a wrong pairing of
route and row table, the availability query needs the lead twins, no BF16 weight
gradient has an accumulate build, a sweep of architectures and SM counts binds
the lead twins with reference 1's plan, and a sweep of the queue walk's rules binds the
lead twin of the queue stage where a rule names the call, its optional bounds reading the
call's shape (every row of the operands for a slice).  On a GPU (the device's SM
count and the bound programs recorded as test properties):
reference 1's bits always and reference 2's where it plans the same, every
forced stage from an odd row and from row 0 (the queue walk, the split tail with group 0
in it, its tail reduce wherever a route serves one, the probed queue split), CUDA graphs
over device-copied routings, edges and whole-empty chunks with the rows outside poisoned
(the ``-0.0`` exception of equal values), padded rows, two streams (each with its own
``out``, and both writing disjoint rows of one ``out``), the bits of the judged
``[E]`` cases, the autograd function, accumulation (main_halves, the wave form, the
k256 tail and the queue walk, their split tails) and the binding before row tables
(negative control).
"""

import pytest
import torch

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.experimental import test_cake_moe_grouped_gemm_det_train as suite

P = ds.Package("cake_moe_grouped_gemm_det_train")

# The cases test_{fwd,dgrad,wgrad}_matches_reference judge
# (test_judged_cases_are_the_suite_cases).
JUDGED = {
    "fwd": [
        (suite.RAGGED_E4, 512, 256),
        (suite.RAGGED_E6, 1024, 512),
        (suite.TINY_E5, 256, 64),
    ],
    "dgrad": [
        (suite.RAGGED_E4, 256, 512),
        (suite.RAGGED_E6, 1024, 512),
        (suite.TINY_E5, 64, 256),
    ],
    "wgrad": [
        (suite.RAGGED_E4, 512, 256),
        (suite.RAGGED_E6, 512, 256),
        (suite.TINY_E5, 256, 512),
    ],
}
JUDGED_TESTS = {
    "fwd": suite.test_fwd_matches_reference,
    "dgrad": suite.test_dgrad_matches_reference,
    "wgrad": suite.test_wgrad_matches_reference,
}
WGRAD_FORMS = ds.WGRAD_FORMS
ACC_FORMS = ds.ACC_FORMS


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def test_lead_routes_mirror_their_routes():
    ds.check_registry_mirror(P)


def test_lead_builds_share_the_cuda_floor():
    ds.check_lead_builds(P)


def test_row_table_is_read_on_the_shape_as_views():
    ds.check_row_table(P)


def test_m_indptr_never_falls_back_to_the_route(monkeypatch):
    ds.check_bound_route(monkeypatch, P)


def test_availability_needs_the_lead_twins(monkeypatch):
    ds.check_available_needs_lead(monkeypatch, P)


def test_bind_refuses_a_wrong_row_table(monkeypatch):
    ds.check_bind_mismatch(monkeypatch, P)


def test_bfloat16_accumulate_builds_mirror_float32():
    ds.check_bfloat16_accumulate_builds(P)


@pytest.mark.parametrize("op", ds.OPS)
def test_host_binds_the_lead_twins(op, monkeypatch):
    ds.check_host_binding(monkeypatch, P, op)


def test_host_binds_the_queue_walk_lead_twins(monkeypatch):
    """CPU sweep of the ``queue_walk`` rules: on each rule's architecture and SM counts, under
    constants that select the rule's stage, a slice of the rule's output whose group count is
    an end of the rule's range, with the least ``N`` and ``K`` the rule's ``"n"`` / ``"k"``
    bounds and the stage take (rows no group holds bring the operands up to the rule's
    least ``"rows"`` bound), binds the lead twin of reference 1's queue stage (its
    accumulate stage for ``"accumulate"``) with reference 1's plan (``ds.assert_lead``)
    where the rule's optional bounds hold the slice's shape (``ds.queue_bounds_hold``: the
    rows of the operands, ``N``, ``K``); one group below the range keeps the selected stage.
    Every rule binds the queue walk at least once."""
    cb, c = P.cb, P.constants
    rules = list(c["queue_walk"])
    assert rules, "no queue_walk rule"
    seen = set()
    for index, rule in enumerate(rules):
        arch, stage = rule["arch"], rule["stage"]
        form = "k512_" + stage
        low, high = (int(v) for v in rule["groups"])
        # The least N (of 256) and K (of 512) a weight gradient takes in the bounds.
        n = max(512, -(-(rule.get("n", [None])[0] or 0) // 256) * 256)
        k = max(ds.form_k(P, form), -(-(rule.get("k", [None])[0] or 0) // 512) * 512)
        for sms in rule["sm_counts"]:
            with monkeypatch.context() as scope:
                ds.fake_device(scope, P, arch, int(sms))
                assert ds.force_wgrad_form(scope, P, form, arch) == (512, stage), rule
                scope.setitem(c, "queue_walk", rules)
                for output in rule["outputs"]:
                    accumulate = output == "accumulate"
                    out_dtype = (
                        torch.bfloat16 if output == "bfloat16" else torch.float32
                    )
                    suffix = cb.ACC_SUFFIX if accumulate else ""
                    for groups in sorted({low - 1, low, high} - {0}):
                        what = (rule, sms, output, groups)
                        least = (rule.get("rows") or [None])[0] or 0
                        tail = max(0, least - 600 * (groups + 1))
                        layout = ds.Layout((600,) * (groups + 1), n=n, k=k, tail=tail)
                        lead, ref1, _ref2, _chunk = ds.meta_calls(
                            P,
                            "wgrad",
                            layout,
                            1,
                            groups + 1,
                            out_dtype=out_dtype,
                            accumulate=accumulate,
                        )
                        ds.assert_lead(P, lead, ref1, str(what))
                        inside = any(
                            other["arch"] == arch
                            and int(sms) in other["sm_counts"]
                            and other["stage"] == stage
                            and output in other["outputs"]
                            and other["groups"][0] <= groups <= other["groups"][1]
                            and ds.queue_bounds_hold(
                                other, groups, layout.rows, layout.n, layout.k
                            )
                            for other in rules
                        )
                        want = (cb.QUEUE_STAGE if inside else stage) + suffix
                        assert lead.stages[0] == want, (what, lead.stages)
                        if (
                            inside
                            and low <= groups <= high
                            and ds.queue_bounds_hold(
                                rule, groups, layout.rows, layout.n, layout.k
                            )
                        ):
                            seen.add(index)
    assert seen == set(range(len(rules))), sorted(set(range(len(rules))) - seen)


def test_host_gives_the_queue_walk_bounds_the_call_shape(monkeypatch):
    ds.check_queue_bounds(monkeypatch, P)


def test_two_reference_chunks_plan_as_reference_2(monkeypatch):
    ds.check_reference_2_plans(monkeypatch, P)


@pytest.mark.parametrize("op", ds.OPS)
def test_judged_cases_are_the_suite_cases(op):
    assert JUDGED[op] == ds.judged_cases(JUDGED_TESTS[op])


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op,out_dtype",
    [
        ("fwd", None),
        ("dgrad", None),
        ("wgrad", torch.bfloat16),
        ("wgrad", torch.float32),
    ],
)
def test_slices_give_both_references_bits(op, out_dtype, record_property):
    ds.check_two_references(P, op, out_dtype or torch.bfloat16, record_property)


@pytest.mark.parametrize("out_dtype", ds.OUT_DTYPES)
def test_plan_divergent_slice_gives_reference_1_bits(out_dtype, record_property):
    ds.check_plan_divergent(P, out_dtype, record_property)


@pytest.mark.parametrize("op,form", ds.row_form_cases(P, ("fwd", "dgrad")))
def test_forced_row_stage_slices(op, form, monkeypatch, record_property):
    ds.check_row_form(monkeypatch, P, op, form, record_property)


@pytest.mark.parametrize("out_dtype", ds.OUT_DTYPES)
@pytest.mark.parametrize("form", WGRAD_FORMS)
def test_forced_wgrad_form_slices(form, out_dtype, monkeypatch, record_property):
    ds.check_wgrad_form(monkeypatch, P, form, out_dtype, record_property)


@pytest.mark.parametrize("out_dtype", ds.OUT_DTYPES)
def test_split_tail_holds_group_0(out_dtype, monkeypatch, record_property):
    ds.check_split_tail_holds_group_0(monkeypatch, P, out_dtype, record_property)


def test_slice_takes_the_probed_queue_split(monkeypatch):
    ds.check_probed_queue_split(monkeypatch, P)


@pytest.mark.parametrize(
    "op,out_dtype",
    [
        ("fwd", None),
        ("dgrad", None),
        ("wgrad", torch.bfloat16),
        ("wgrad", torch.float32),
    ],
)
def test_graph_follows_device_copied_routings(op, out_dtype, monkeypatch):
    ds.check_graph(monkeypatch, P, op, out_dtype or torch.bfloat16)


@pytest.mark.parametrize(
    "op,out_dtype",
    [
        ("fwd", None),
        ("dgrad", None),
        ("wgrad", torch.bfloat16),
        ("wgrad", torch.float32),
    ],
)
def test_edges_with_poisoned_rows(op, out_dtype):
    ds.check_edges(P, op, out_dtype or torch.bfloat16)


@pytest.mark.parametrize("out_dtype,route", ds.ACC_CASES, ids=ds.ACC_IDS)
def test_whole_empty_accumulate_signed_zero(out_dtype, route, monkeypatch):
    ds.check_empty_accumulate(monkeypatch, P, out_dtype, route)


@pytest.mark.parametrize(
    "op,form",
    [
        ("fwd", None),
        ("dgrad", None),
        ("wgrad", "k256_main"),
        ("wgrad", "k512_main_halves"),
    ],
)
def test_unaligned_row_padded_slices(op, form, monkeypatch):
    ds.check_row_padded(monkeypatch, P, op, form)


@pytest.mark.parametrize("shared_out", [False, True], ids=["own-out", "shared-out"])
@pytest.mark.parametrize("op", ds.OPS)
def test_two_streams(op, shared_out, monkeypatch):
    ds.check_two_streams(monkeypatch, P, op, shared_out=shared_out)


@pytest.mark.parametrize(
    "op,case",
    [(op, case) for op, cases in JUDGED.items() for case in range(len(cases))],
)
def test_slices_give_the_judged_bits(op, case, record_property):
    sizes, n, k = JUDGED[op][case]
    dtypes = ds.OUT_DTYPES if op == "wgrad" else (torch.bfloat16,)
    for out_dtype in dtypes:
        lead_rows = ds.check_judged_bits(P, suite._inputs, op, sizes, n, k, out_dtype)
        record_property(f"lead_rows_{out_dtype}", lead_rows)


def test_autograd_slice():
    ds.check_autograd_slice(P)


def test_autograd_chunks_of_one_weight():
    ds.check_autograd_chunks(P)


@pytest.mark.parametrize("form", ACC_FORMS)
@pytest.mark.parametrize("out_dtype,route", ds.ACC_CASES, ids=ds.ACC_IDS)
def test_accumulate_slices(out_dtype, route, form, monkeypatch, record_property):
    ds.check_accumulate(monkeypatch, P, out_dtype, route, form, record_property)


@pytest.mark.parametrize("op", ds.OPS)
def test_binding_before_row_tables_misses_group_0(op, monkeypatch):
    ds.check_base_host(monkeypatch, P, op)
