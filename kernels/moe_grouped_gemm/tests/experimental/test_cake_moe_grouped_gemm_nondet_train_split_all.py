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

The split-all weight gradient of the non-deterministic ragged BF16 MoE grouped GEMM
(``tests/cake/test_helpers/cake_moe_split_all.py`` has the checks): on the architectures of
``split_all_archs``, on a device of an SM count of ``split_all_sm_counts`` (212), a weight gradient
of one group of at least ``split_all_min_rows`` and at most ``split_all_max_rows`` rows that takes the
256-wide k tile and ``main`` with
fewer tiles than SM pairs launches on every SM pair, every tile split as its cost model (``split_all_tail_plan``)
picks, in the whole-line f32 build ``main_linef``.  On the CPU: the constants and the routes that serve ``main_linef``, the
rule at its edges and over a grid of shapes, no split at another SM count (216), no split above the
most rows and below the fewest (the calls timed slower than ``main``), an unserved stage,
the binding on the route and its lead twin (meta tensors), an ``out`` whose row pitch is off 32 bytes
(the same plan, a scratch).  On a
GPU: the bits of ``main`` on the same plan, launch after launch; on any architecture an ``out`` 16 bytes
but not 32 bytes aligned (where the rule holds: the plan and bits of the contiguous ``out``).
"""

import pytest
import torch

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.cake.test_helpers import cake_moe_split_all as sa

P = ds.Package("cake_moe_grouped_gemm_nondet_train")
ARCHES = ("sm_100a", "sm_103a", "sm_107a")


@pytest.mark.cpu_only
def test_split_all_constants_and_routes():
    sa.check_constants(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", sa.EDGES, ids=[case[0] for case in sa.EDGES])
def test_split_all_at_its_edges(case):
    sa.check_edge(P, case)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_split_all_over_a_grid(arch):
    sa.check_grid(P, arch)


@pytest.mark.cpu_only
def test_split_all_only_at_the_timed_sm_counts(monkeypatch):
    sa.check_sm_counts(monkeypatch, P)


@pytest.mark.cpu_only
def test_split_all_only_up_to_its_most_rows(monkeypatch):
    sa.check_max_rows(monkeypatch, P)


@pytest.mark.cpu_only  # O13V(0)
def test_split_all_only_from_its_fewest_rows(monkeypatch):  # O13V(0)
    sa.check_min_rows(monkeypatch, P)  # O13V(0)


@pytest.mark.cpu_only
def test_split_all_needs_its_stage_served(monkeypatch):
    sa.check_unserved(monkeypatch, P)


@pytest.mark.cpu_only
def test_split_all_binds_on_the_route_and_its_lead_twin(monkeypatch):
    sa.check_binding(monkeypatch, P)


@pytest.mark.cpu_only
def test_split_all_binds_a_scratch_for_an_out_off_32_bytes(monkeypatch):
    sa.check_unaligned_binding(monkeypatch, P)


@pytest.mark.parametrize(
    "out_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"]
)
def test_split_all_gives_the_bits_of_main_on_its_plan(out_dtype):
    sa.check_bits(P, out_dtype)


@pytest.mark.parametrize(
    "out_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"]
)
def test_an_out_off_32_bytes_keeps_the_plan_and_bits(out_dtype):
    sa.check_unaligned(P, out_dtype)
