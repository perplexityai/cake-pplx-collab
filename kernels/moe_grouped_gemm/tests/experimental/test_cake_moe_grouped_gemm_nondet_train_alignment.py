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

Output alignment of the non-deterministic ragged BF16 MoE grouped GEMM
(``tests/cake/test_helpers/cake_moe_alignment.py`` has the checks): an ``out`` less aligned
than a bound stage stores (its base, row pitch or expert pitch) is written through a contiguous
scratch that the launch copies into ``out``.  On the CPU: the source reader of the store widths,
the widths of every build, the rule on every architecture (meta tensors), facts of the shipped
builds, and the row copy.  On a GPU: every ``out`` layout of each op, row-table form and dtype
against the naive BF16 tier, bitwise the contiguous ``out``, the rest of its buffer untouched, a
second launch and graph replays bitwise; each program class (a split tail over trailing empty groups,
the 512-wide k tile's k256 tail, row chunks) forced at a moderate shape, likewise, binding its class.
"""

import pytest

from tests.cake.test_helpers import cake_moe_alignment as al
from tests.cake.test_helpers import cake_moe_device_slice as ds

P = ds.Package("cake_moe_grouped_gemm_nondet_train")


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_store_width_reader(monkeypatch, tmp_path):
    al.check_reader(monkeypatch, tmp_path, P)


@pytest.mark.cpu_only
def test_store_width_of_every_build():
    al.check_store_bytes(P)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", al.ARCHES)
def test_misaligned_out_takes_a_scratch_exactly(arch, monkeypatch):
    al.check_rule(monkeypatch, P, arch)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", al.ARCHES)
def test_alignment_facts_of_the_shipped_builds(arch, monkeypatch):
    al.check_anchors(monkeypatch, P, arch)


@pytest.mark.cpu_only
def test_row_copy_writes_the_rows_of_the_table_only():
    al.check_row_copy(P)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", al.GPU_CASES, ids=[al.gpu_case_id(c) for c in al.GPU_CASES]
)
def test_out_layout(case, record_property):
    al.check_layout(P, *case, record_property)


@pytest.mark.parametrize(
    "case", al.CLASS_CASES, ids=[al.class_case_id(c) for c in al.CLASS_CASES]
)
def test_program_class(case, monkeypatch, record_property):
    al.check_class(monkeypatch, P, *case, record_property)
