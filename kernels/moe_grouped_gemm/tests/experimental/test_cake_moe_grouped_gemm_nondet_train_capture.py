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

Capture reserve of the non-deterministic ragged BF16 MoE grouped GEMM: a forward or data-gradient
launch captured into a CUDA graph takes a scheduler workspace set to its rest state outside the
capture, so the graph records no set of it (``tests/cake/test_helpers/cake_moe_capture.py`` has
the checks).

On the CPU: every shipped program that takes ``sched`` leaves it at rest, and the reserve's
bookkeeping with stand-ins for the CUDA queries, events and the queue probe.  On a GPU: captured
launches take reserved workspaces (no set in their replays, the eager bits, the workspaces at rest
after the replays), a used-up or empty reserve sets in the graph, one capture shares one workspace,
the probed split of a reserved workspace, and a capture on a second device.  A die-gated forward
pass (``capture_queue_split == "die_gated"``): on the CPU the split it passes eager and captured
for each probed split of its workspace; on a GPU of an architecture of
``one_queue_fwd_capture_min_rows`` every cluster in queue 0 where its reserved workspace's probed
split differs by at least ``one_queue_fwd_capture_min_pair_gap`` SM pairs, the plan's split eager,
in the fallback and for another device, and the eager bits from every replay.
"""

import pytest

from tests.cake.test_helpers import cake_moe_capture as cap
from tests.cake.test_helpers import cake_moe_device_slice as ds

P = ds.Package("cake_moe_grouped_gemm_nondet_train")


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_programs_leave_sched_at_rest():
    cap.check_programs_rest(P)


@pytest.mark.cpu_only
def test_captured_launches_take_reserved_workspaces(monkeypatch):
    cap.check_take(P, monkeypatch)


@pytest.mark.cpu_only
def test_eager_launches_refill_the_reserve(monkeypatch):
    cap.check_refill(P, monkeypatch)


@pytest.mark.cpu_only  # O13D(g80)
def test_die_gated_forward_passes_one_queue_when_captured(monkeypatch):  # O13D(g80)
    cap.check_die_gate_arguments(P, monkeypatch)  # O13D(g80)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("table", cap.TABLES)
@pytest.mark.parametrize("op", cap.ROW_OPS)
def test_capture_records_no_set(op, table, monkeypatch, record_property):
    cap.check_capture(P, op, table, monkeypatch, record_property)


@pytest.mark.parametrize("reserve", [cap.SMALL_RESERVE, 0])
@pytest.mark.parametrize("op", cap.ROW_OPS)
def test_capture_without_a_ready_workspace_sets_its_own(
    op, reserve, monkeypatch, record_property
):
    cap.check_exhaustion(P, op, reserve, monkeypatch, record_property)


def test_one_capture_shares_one_workspace(monkeypatch, record_property):
    cap.check_shared(P, monkeypatch, record_property)


def test_captured_probed_launch_passes_its_workspace_split(
    monkeypatch, record_property
):
    cap.check_probed_split(P, monkeypatch, record_property)


@pytest.mark.parametrize("op", cap.ROW_OPS)
def test_capture_on_a_second_device(op, monkeypatch, record_property):
    cap.check_other_device(P, op, monkeypatch, record_property)


def test_captured_one_queue_die_gate(monkeypatch, record_property):  # O13D(g80)
    cap.check_die_gate(P, monkeypatch, record_property)  # O13D(g80)
