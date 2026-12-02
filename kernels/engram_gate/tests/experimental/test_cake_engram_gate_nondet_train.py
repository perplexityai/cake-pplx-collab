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

Backend suite of ``cake_pplx._backends.cake_engram_gate_nondet_train``, the non-deterministic package of the Engram
context gate (four streams of width 5120).

Without a device: the registry's records, stages, architectures and launch facts; the record of each stage and dot
product summation (two forwards, one backward), and the forward record of each ``dot_sum`` choice; the persistent grid
sizes and the resident cluster table they come from, and the B300 forward grids; the launch plans a call takes its
record and grid from give the registry's record and grid at every token count and mask choice; every stage launcher
passes every kernel parameter of its records in plan order (the FFI entry replaced by a recorder); ``build.json``
covers every record on every architecture and its source digests; the loader imports standalone; a prebuilt library
is preferred; the package reads no environment variable but the JIT shim's; the route tables name delivered bound
records; the routed forward launcher passes every kernel parameter of its records, and a bound record its unrouted
record's.

On SM100 / SM103 / SM107: every record loads; each forward record writes every element of a NaN-filled ``out`` and
meets the naive BF16 tier against an FP64 oracle (``tests/cake_naive.py``, 32 draws); the backward meets the tier for
``dx``, ``dkey``, ``dvalue``, ``dq_weight`` and ``dk_weight``; ``dw_reduce`` alone meets the tier on random partial
rows, with FP32 and BF16 weights; its BF16 weight gradients hold the bits of torch's ``.to(torch.bfloat16)`` of its
FP32 ones over 2^24 FP32 patterns.  The routed forward records (forced to each walk) and their bound records write
the bits of their unrouted records.
"""

from __future__ import annotations

import ast
import bisect
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.cake.test_helpers.cake_engram_gate_naive import HIDDEN, STREAMS, judge_draws, make_inputs
from tests.cake.test_helpers.cake_package import cake_package

PACKAGE = "cake.cake_engram_gate_nondet_train"
pkg = cake_package(PACKAGE)
cake_backend = cake_package(PACKAGE, "cake_backend")
cake_jit = cake_package(PACKAGE, "cake_jit")
PACKAGE_DIR = Path(cake_jit.__file__).resolve().parent
PACKAGE_IMPORT = cake_jit.PACKAGE
ARCHES = ("sm_100a", "sm_103a", "sm_107a")
# The bound records of this build: name -> (routed record, route_min, route_shift).
BOUND = {
    "fwd_f32_cta1_route_424_3": ("fwd_f32_cta1_route", 424, 3),
    "fwd_f32_route_250_3": ("fwd_f32_route", 250, 3),
    "fwd_f32_route_284_3": ("fwd_f32_route", 284, 3),
    "fwd_f32_route_296_3": ("fwd_f32_route", 296, 3),
    "fwd_f32_route_368_3": ("fwd_f32_route", 368, 3),
}
RECORDS = (
    "bwd_dot2",
    "bwd_dot2_order",
    "bwd_dot2_stage",
    "dw_reduce",
    "fwd_dot2",
    "fwd_f32",
    "fwd_f32_cta1",
    "fwd_f32_cta1_route",
    "fwd_f32_route",
    *BOUND,
)
# The records delivered for some of the architectures only (every other record: all of ARCHES).
RECORD_ARCHES = {
    "fwd_f32_cta1_route": ("sm_107a",),
    "fwd_f32_cta1_route_424_3": ("sm_107a",),
}
# The routed forward's window end of this build (cake_jit.ROUTE_FWD_MAX_TOKENS) and its window starts
# (cake_jit.ROUTE_FWD_MIN_TOKENS).
ROUTE_FWD_MAX = 2**30
ROUTE_FWD: dict = {
    ("sm_103a", 148, "cluster"): 4096,
    ("sm_103a", 152, "cluster"): 4096,
}
# The summations of the dot product each stage ships: the forward both, the backward the compensated one only.
ACC_MODES = {"fwd": ("f32", "dot2"), "bwd": ("dot2",)}
FWD_ACCS = ACC_MODES["fwd"]
# The public ``dot_sum`` choices and the forward record suffix each launches; the first is the default.
DOT_SUMS = {"fp32": "f32", "compensated": "dot2"}
ENTRIES = (
    "cake_engram_gate_nondet",
    "cake_engram_gate_nondet_kv",
    "cake_engram_gate_nondet_train_backward",
    "cake_engram_gate_nondet_train_forward",
    "cake_engram_gate_nondet_train_workspace_bytes",
    "is_cake_engram_gate_nondet_train_supported",
)


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    capability = torch.cuda.get_device_capability(0)
    if cake_backend.arch_for_capability(capability) is None:
        pytest.skip(f"the package ships {ARCHES}; this device is {capability}")
    if not (PACKAGE_DIR / "build.json").is_file():
        pytest.skip("the package has no build.json yet (not rendered)")
    return torch.device("cuda:0")


@pytest.fixture(scope="module")
def device() -> torch.device:
    dev = _device_or_skip()
    # Build the local architecture's libraries before the first judged call.
    for spec in cake_backend.specs_for_arch(cake_backend.device_arch(dev.index)):
        spec.build_and_load()
    return dev


def _manifest_or_skip() -> dict:
    path = PACKAGE_DIR / "build.json"
    if not path.is_file():
        pytest.skip("the package has no build.json yet (not rendered)")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------------------------------------------
# Without a device: the registry and the host plan


def test_registry_records_are_well_formed() -> None:
    assert tuple(cake_jit.ARCHES) == ARCHES
    assert cake_jit.ARCH_BY_CAPABILITY == {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
    assert cake_jit.STAGES == ("fwd", "bwd", "dw_reduce")
    assert cake_jit.ACC_MODES == ACC_MODES
    assert sorted(cake_jit.MODULES) == sorted(RECORDS)
    for name, rec in cake_jit.MODULES.items():
        assert rec["arches"] == list(RECORD_ARCHES.get(name, ARCHES)), name
        assert rec["ffi_entry"] == "run", name
        assert rec["stage"] in cake_jit.STAGES, name
        assert name == rec["stage"] or name.startswith(rec["stage"] + "_"), name
        assert rec["library"].startswith(cake_jit.LIBRARY_PREFIX + "_"), name
        # a bound record launches its routed record's kernel
        own = cake_jit.MODULES[BOUND[name][0]] if name in BOUND else rec
        assert rec["kernel_symbol"] == f"kernel_{own['library']}", name
        launch = rec["launch"]
        assert set(launch) == {"block", "cluster", "cooperative", "dynamic_smem_bytes", "use_pdl"}, name
        assert launch["cooperative"] is False, name
        if rec["stage"] != "dw_reduce":
            # a cta1 forward is one CTA of 640 threads a token, with its cluster program's argument plan
            cta1 = name in cake_jit.CTA1_RECORDS
            assert tuple(launch["cluster"]) == (1 if cta1 else cake_jit.CLUSTER_CTAS, 1, 1), name
            assert cake_jit.unit_ctas(name) == launch["cluster"][0], name
            if cta1:
                assert tuple(launch["block"]) == (640, 1, 1), name
            if cta1 and name not in BOUND:
                assert rec["arg_plan"] == cake_jit.MODULES[name.replace("_cta1", "")]["arg_plan"], name
        kinds = [kind for kind, _ in rec["arg_plan"]]
        assert kinds[-3:] == ["grid", "grid", "grid"], name
        assert cake_backend.parameters(name), name
    # one library a record
    assert len({rec["library"] for rec in cake_jit.MODULES.values()}) == len(cake_jit.MODULES)


def test_each_bound_record_is_its_routed_kernel_with_the_unrouted_parameters() -> None:
    """Each bound record (a record with a ``bound`` entry, ``BOUND_RECORDS``) is named
    ``<routed>_<route_min>_<route_shift>`` after its routed record and the two values its binding holds
    (``route_arguments``), launches the routed record's kernel with its launch on its architectures under a library of
    its own, has its form, and takes its unrouted record's parameters; a record that is not bound has no route
    arguments."""
    assert cake_jit.BOUND_RECORDS == {name: routed for name, (routed, _, _) in BOUND.items()}
    unrouted = {routed: name for name, routed in cake_jit.ROUTE_RECORDS.items()}
    for name, (routed, least, shift) in BOUND.items():
        rec, own = cake_jit.MODULES[name], cake_jit.MODULES[routed]
        assert rec["bound"] == {"record": routed, "route_min": least, "route_shift": shift}, name
        assert cake_jit.bound_record(routed, least, shift) == name
        assert cake_jit.route_arguments(name) == (least, shift)
        assert rec["kernel_symbol"] == own["kernel_symbol"] and rec["launch"] == own["launch"], name
        assert rec["arches"] == own["arches"] and rec["stage"] == own["stage"] == "fwd", name
        assert rec["library"] != own["library"], name
        assert rec["arg_plan"] == cake_jit.MODULES[unrouted[routed]]["arg_plan"], name
        assert cake_backend.parameters(name) == cake_backend.parameters(unrouted[routed]), name
        assert cake_jit.route_form(name) == cake_jit.route_form(routed), name
    for name in cake_jit.MODULES:
        if name not in BOUND:
            with pytest.raises(KeyError):
                cake_jit.route_arguments(name)


def test_each_dot_sum_has_a_forward_record_and_one_backward_serves_both() -> None:
    """Each ``dot_sum`` choice names one forward record (``"compensated"``: ``fwd_dot2``, ``"fp32"``: ``fwd_f32``);
    the backward ships ``bwd_dot2`` only (no one-word backward record); another choice or summation is refused."""
    assert cake_backend._DOT_SUMS == DOT_SUMS
    assert sorted(DOT_SUMS.values()) == sorted(FWD_ACCS)
    for choice, acc in DOT_SUMS.items():
        assert cake_backend._dot_acc(choice) == acc
        assert cake_jit.record("fwd", acc) == f"fwd_{acc}"
        assert cake_jit.MODULES[f"fwd_{acc}"]["stage"] == "fwd"
    for bad in ("dot2", "f32", "FP32", "", "compensated "):
        with pytest.raises(ValueError, match=r"dot_sum must be one of \['fp32', 'compensated'\]"):
            cake_backend._dot_acc(bad)
    for bad in (None, 1, b"fp32", ("fp32",)):
        with pytest.raises(TypeError, match=r"dot_sum must be a str, one of \['fp32', 'compensated'\]"):
            cake_backend._dot_acc(bad)
    assert cake_jit.record("bwd", "dot2") == cake_jit.record("bwd") == "bwd_dot2"
    bwd = {cake_jit.MODULES[name]["stage"] for name in ("bwd_dot2", "bwd_dot2_stage", "bwd_dot2_order")}
    assert bwd == {"bwd"}
    # the three backward programs: a call without a token mask launches bwd_dot2_stage from STAGE_BWD_MIN_TOKENS
    # tokens on the architectures where it is the faster one; a call with one launches bwd_dot2_order from the
    # ORDER_BWD_MIN_TOKENS tokens of its architecture; every other call launches bwd_dot2
    assert cake_jit.STAGE_BWD_ARCHES <= set(ARCHES)
    assert set(cake_jit.ORDER_BWD_MIN_TOKENS) <= set(ARCHES)
    assert cake_jit.ORDER_BWD_MIN_TOKENS == {"sm_100a": 4096, "sm_103a": 6144, "sm_107a": 4096}
    least = cake_jit.STAGE_BWD_MIN_TOKENS
    for arch in ARCHES:
        order = cake_jit.ORDER_BWD_MIN_TOKENS.get(arch)
        for T in sorted({1, least - 1, least, 2**31 - 1} | ({order - 1, order} if order else set())):
            ordered = order is not None and T >= order
            assert cake_jit.backward_record(arch, masked=True, T=T) == ("bwd_dot2_order" if ordered else "bwd_dot2")
            staged = arch in cake_jit.STAGE_BWD_ARCHES and T >= least
            want = "bwd_dot2_stage" if staged else "bwd_dot2"
            assert cake_jit.backward_record(arch, masked=False, T=T) == want, (arch, T)
    assert "bwd_f32" not in cake_jit.MODULES
    # fwd_f32's cta1 form (the same bits; fwd_dot2 has none): a call launches it from CTA1_FWD_MIN_TOKENS tokens on
    # the devices (architecture, SM count) and summations that table holds, the cluster program everywhere else
    assert cake_jit.CTA1_RECORDS == {
        "fwd_f32_cta1",
        "fwd_f32_cta1_route",
        "fwd_f32_cta1_route_424_3",
    }
    assert "fwd_dot2_cta1" not in cake_jit.MODULES
    assert cake_jit.CTA1_FWD_MIN_TOKENS == {("sm_107a", 212, "f32"): 16384}
    for arch in ARCHES:
        for sms in (148, 152, 160, 212, 216):
            for acc in FWD_ACCS:
                least = cake_jit.CTA1_FWD_MIN_TOKENS.get((arch, sms, acc))
                edges = {e for (a, n, _), t in ROUTE_FWD.items() if (a, n) == (arch, sms) for e in (t - 1, t)}
                edges |= {ROUTE_FWD_MAX, ROUTE_FWD_MAX + 1}
                for T in sorted({1, 4096, 16384, 65536, 2**31 - 1} | ({least - 1, least} if least else set()) | edges):
                    want = f"fwd_{acc}_cta1" if least is not None and T >= least else f"fwd_{acc}"
                    assert cake_jit.forward_record(arch, sms, acc, T) == want, (arch, sms, acc, T)
                    assert cake_jit.forward_record(arch, sms, acc, T, masked=False) == want, (arch, sms, acc, T)
                    assert cake_jit.MODULES[want]["stage"] == "fwd"
                    # with a token mask: in its device's and form's window, the bound form of the routed record at the
                    # device's arguments
                    key = (arch, sms, cake_jit.route_form(want))
                    if want in cake_jit.ROUTE_RECORDS and key in ROUTE_FWD and ROUTE_FWD[key] <= T <= ROUTE_FWD_MAX:
                        want = cake_jit.bound_record(cake_jit.ROUTE_RECORDS[want], *cake_jit.ROUTE_FWD_ARGUMENTS[key])
                        assert want in BOUND and arch in cake_jit.MODULES[want]["arches"], (arch, sms, T, want)
                    assert cake_jit.forward_record(arch, sms, acc, T, masked=True) == want, (arch, sms, acc, T)
    with pytest.raises(ValueError):
        cake_jit.forward_record("sm_107a", 212, "f64", 65536)
    with pytest.raises(ValueError, match=r"unknown acc 'f32' for 'bwd'; it ships \['dot2'\]"):
        cake_jit.record("bwd", "f32")
    for acc in FWD_ACCS:
        assert cake_jit.record("dw_reduce", acc) == "dw_reduce"
    assert cake_jit.record("dw_reduce") == "dw_reduce"
    with pytest.raises(ValueError):
        cake_jit.record("fwd", "f64")
    with pytest.raises(ValueError):
        cake_jit.record("main", "f32")


def test_the_route_tables_name_delivered_bound_records() -> None:
    """The routed form of ``fwd_f32`` and of ``fwd_f32_cta1`` (``ROUTE_RECORDS``) takes its record's parameters
    and then ``route_min`` and ``route_shift``, is delivered for no architecture its record is not, and has its
    record's form; ``ROUTE_FWD_MIN_TOKENS`` and ``ROUTE_FWD_ARGUMENTS`` hold the same keys (device and form), each a
    window start of two to ``ROUTE_FWD_MAX_TOKENS`` (2^30) tokens; every ``ROUTE_FWD_ARGUMENTS`` entry is ``(twice
    the units of the form the device holds with a token mask, a shift of 0 to 31)`` and names a bound record of the
    form's routed record delivered for the device's architecture."""
    assert cake_jit.ROUTE_RECORDS == {"fwd_f32": "fwd_f32_route", "fwd_f32_cta1": "fwd_f32_cta1_route"}
    assert cake_jit.ROUTE_FWD_MIN_TOKENS == ROUTE_FWD
    assert cake_jit.ROUTE_FWD_MAX_TOKENS == ROUTE_FWD_MAX
    for name, routed in cake_jit.ROUTE_RECORDS.items():
        assert cake_jit.MODULES[routed]["stage"] == "fwd", routed
        assert cake_jit.route_form(routed) == cake_jit.route_form(name), routed
        assert set(cake_jit.MODULES[routed]["arches"]) <= set(cake_jit.MODULES[name]["arches"]), routed
        assert cake_backend.parameters(routed) == (*cake_backend.parameters(name), "route_min", "route_shift")
    assert sorted(cake_jit.ROUTE_FWD_MIN_TOKENS) == sorted(cake_jit.ROUTE_FWD_ARGUMENTS)
    for (arch, sms, form), least in cake_jit.ROUTE_FWD_MIN_TOKENS.items():
        assert form in ("cluster", "cta1") and 2 <= least <= cake_jit.ROUTE_FWD_MAX_TOKENS, (arch, sms, form)
    for (arch, sms, form), (least, shift) in cake_jit.ROUTE_FWD_ARGUMENTS.items():
        name = "fwd_f32_cta1" if form == "cta1" else "fwd_f32"
        units = sms if form == "cta1" else cake_jit.persistent_clusters(name, arch, sms, 2**31 - 1, True)
        assert least == 2 * units and 0 <= shift <= 31, (arch, sms, form)
        bound = cake_jit.bound_record(cake_jit.ROUTE_RECORDS[name], least, shift)
        assert bound in BOUND and arch in cake_jit.MODULES[bound]["arches"], (arch, sms, form, bound)
        assert cake_jit.route_arguments(bound) == (least, shift)


def test_no_record_is_delivered_outside_the_architectures() -> None:
    for name in cake_jit.MODULES:
        for arch in ARCHES:
            if arch in RECORD_ARCHES.get(name, ARCHES):
                assert cake_backend.library_name(name, arch) == f"{cake_jit.MODULES[name]['library']}_{arch}"
            else:
                with pytest.raises(RuntimeError):
                    cake_backend.library_name(name, arch)
        with pytest.raises(RuntimeError):
            cake_backend.library_name(name, "sm_90a")
    with pytest.raises(KeyError):
        cake_backend.record("bwd_main")


# The measured resident four-CTA clusters of the shipped programs: (architecture, SM count, record) -> clusters.
MEASURED = {
    ("sm_100a", 148, "fwd_dot2"): 142,
    ("sm_100a", 148, "fwd_f32"): 142,
    ("sm_100a", 148, "bwd_dot2"): 104,
    ("sm_100a", 148, "bwd_dot2_stage"): 104,
    ("sm_100a", 148, "bwd_dot2_order"): 104,
    ("sm_100a", 152, "fwd_dot2"): 148,
    ("sm_100a", 152, "fwd_f32"): 148,
    ("sm_100a", 152, "bwd_dot2"): 110,
    ("sm_100a", 152, "bwd_dot2_stage"): 110,
    ("sm_103a", 152, "fwd_dot2"): 148,
    ("sm_103a", 152, "fwd_f32"): 148,
    ("sm_103a", 152, "bwd_dot2"): 110,
    ("sm_103a", 152, "bwd_dot2_stage"): 110,
    ("sm_103a", 152, "bwd_dot2_order"): 110,
    ("sm_107a", 212, "fwd_dot2"): 184,
    ("sm_107a", 212, "fwd_f32"): 184,
    ("sm_107a", 212, "bwd_dot2"): 138,
    ("sm_107a", 212, "bwd_dot2_stage"): 138,
    ("sm_107a", 212, "bwd_dot2_order"): 138,
}
PERSISTENT_RECORDS = (
    "bwd_dot2",
    "bwd_dot2_order",
    "bwd_dot2_stage",
    "fwd_dot2",
    "fwd_f32",
    "fwd_f32_route",
    *(name for name, (routed, _, _) in BOUND.items() if routed == "fwd_f32_route"),
)


def test_the_resident_cluster_table_holds_the_measured_devices() -> None:
    """Every ``fwd`` / ``bwd`` record has its CTAs per SM; the measured devices give their measured clusters; every
    table entry is at most CTAs per SM * SMs / 4 clusters, and the fallback stays below every table entry (a grid
    never exceeds what a measured device holds)."""
    assert sorted(cake_jit.CTAS_PER_SM) == sorted(PERSISTENT_RECORDS)
    assert sorted(name for name, rec in cake_jit.MODULES.items() if rec["stage"] != "dw_reduce") == sorted(
        PERSISTENT_RECORDS + tuple(cake_jit.CTA1_RECORDS)
    )
    for (arch, sms, name), want in MEASURED.items():
        assert cake_jit.resident_clusters(name, arch, sms) == want, (arch, sms, name)
    fraction = cake_jit.UNMEASURED_CLUSTER_FRACTION
    for (arch, sms), table in cake_jit.RESIDENT_CLUSTERS.items():
        assert arch in ARCHES
        for per_sm, held in table.items():
            assert 1 <= held <= per_sm * sms // cake_jit.CLUSTER_CTAS, (arch, sms, per_sm)
            assert int(fraction * per_sm * sms) // cake_jit.CLUSTER_CTAS <= held, (arch, sms, per_sm)
    # A device the table does not hold takes the fallback fraction (a 148-SM sm_103a part: 94 and 125).
    assert cake_jit.resident_clusters("bwd_dot2", "sm_103a", 148) == int(fraction * 3 * 148) // 4 == 94
    assert cake_jit.resident_clusters("fwd_dot2", "sm_103a", 148) == int(fraction * 4 * 148) // 4 == 125
    assert cake_jit.resident_clusters("bwd_dot2", "sm_103a", 160) == int(fraction * 3 * 160) // 4
    assert cake_jit.resident_clusters("fwd_f32", "sm_107a", 1) == 1


@pytest.mark.parametrize("sms", (1, 148, 152, 160, 212))
@pytest.mark.parametrize("T", (1, 2, 3, 126, 129, 142, 143, 2047, 2048, 4096, 8192, 16384, 65536, 2**31 - 1))
def test_grids_are_persistent_clusters(T, sms) -> None:
    """``fwd`` and ``bwd`` run ``min(T, resident clusters)`` clusters (at least one) of four CTAs, but a ``bwd`` call of
    at least ``LARGE_BWD_MIN_TOKENS`` tokens on a device of ``LARGE_BWD_CLUSTERS`` runs ``min(T, its entry)``, and a
    ``fwd`` call on a device of ``HELD_FWD_CLUSTERS`` of at most its entry tokens, or without a token mask of at least
    ``HELD_FWD_UNMASKED_MIN_TOKENS`` tokens, runs ``min(T, its entry)``; ``dw_reduce`` covers the 20480
    weight-gradient columns on any device."""
    for arch in ARCHES:
        held = cake_jit.HELD_FWD_CLUSTERS.get((arch, sms))
        for name in PERSISTENT_RECORDS:
            stage = cake_jit.MODULES[name]["stage"]
            resident = cake_jit.resident_clusters(name, arch, sms)
            assert resident <= max(1, cake_jit.CTAS_PER_SM[name] * sms // cake_jit.CLUSTER_CTAS)
            for masked in (False, True):
                want = resident
                if stage == "bwd" and T >= cake_jit.LARGE_BWD_MIN_TOKENS:
                    want = cake_jit.LARGE_BWD_CLUSTERS.get((arch, sms), resident)
                if stage == "fwd" and held is not None and (
                    T <= held or (not masked and T >= cake_jit.HELD_FWD_UNMASKED_MIN_TOKENS)
                ):
                    want = held
                assert cake_jit.persistent_clusters(name, arch, sms, T, masked) == want, (arch, name, masked)
                clusters = cake_jit.clusters(name, T, arch, sms, masked)
                assert 1 <= clusters <= T
                assert clusters == max(1, min(T, want))
                assert want <= max(1, cake_jit.CTAS_PER_SM[name] * sms // cake_jit.CLUSTER_CTAS)
                assert cake_jit.grid(name, T, arch, sms, masked) == (cake_jit.CLUSTER_CTAS * clusters, 1, 1)
            if stage == "bwd" or held is None:
                # the grid follows the mask choice only in a forward call on a device of HELD_FWD_CLUSTERS
                assert cake_jit.grid(name, T, arch, sms, True) == cake_jit.grid(name, T, arch, sms, False)
        for masked in (False, True):
            assert cake_jit.grid("dw_reduce", T, arch, sms, masked) == cake_jit.dw_reduce_grid()
    assert cake_jit.dw_reduce_grid() == (STREAMS * HIDDEN // cake_jit.DW_REDUCE_COLUMNS_PER_CTA, 1, 1)
    assert STREAMS * HIDDEN % cake_jit.DW_REDUCE_COLUMNS_PER_CTA == 0


def test_b300_backward_of_many_tokens_runs_its_own_grid() -> None:
    """B300 (``sm_103a``, 148 SMs) has no resident entry: below ``LARGE_BWD_MIN_TOKENS`` tokens the backward keeps the
    fallback grid (94 clusters), with a token mask or without one; from it the backward runs 104 clusters (it holds
    104)."""
    assert cake_jit.LARGE_BWD_MIN_TOKENS == 2048
    assert cake_jit.LARGE_BWD_CLUSTERS == {("sm_103a", 148): 104}
    assert ("sm_103a", 148) not in cake_jit.RESIDENT_CLUSTERS
    for name in ("bwd_dot2", "bwd_dot2_stage", "bwd_dot2_order"):
        for masked in (False, True):
            got = [cake_jit.clusters(name, T, "sm_103a", 148, masked) for T in (1, 94, 129, 2047)]
            assert got == [1, 94, 94, 94]
            got = [cake_jit.clusters(name, T, "sm_103a", 148, masked) for T in (2048, 4096, 65536, 2**31 - 1)]
            assert got == [104] * 4
    for (arch, sms), entry in cake_jit.LARGE_BWD_CLUSTERS.items():
        assert arch in ARCHES
        assert 1 <= entry <= 3 * sms // cake_jit.CLUSTER_CTAS, (arch, sms)


def test_b300_forward_runs_one_wave_and_its_held_grid_without_a_mask() -> None:
    """B300 (``sm_103a``, 148 SMs) holds 142 forward clusters (``HELD_FWD_CLUSTERS``) where the fallback gives 125: a
    forward call of at most 142 tokens runs one cluster a token, with a token mask or without one; from 143 tokens a
    call with a token mask runs 125 clusters, and a call without one runs 142 from ``HELD_FWD_UNMASKED_MIN_TOKENS``
    tokens and 125 below.  No other device has an entry, and an entry is more than the fallback and at most what
    four CTAs per SM allow."""
    assert cake_jit.HELD_FWD_CLUSTERS == {("sm_103a", 148): 142}
    assert cake_jit.HELD_FWD_UNMASKED_MIN_TOKENS == 4096
    least = cake_jit.HELD_FWD_UNMASKED_MIN_TOKENS
    few = (1, 2, 125, 126, 129, 141, 142)
    many = {143, 144, 200, 256, 1024, 2047, 2048, 4095, 4096, 6144, 8191, 8192, 16383, 16384, 65536, 2**31 - 1}
    many = sorted(T for T in many | {least - 1, least} if T > 142)
    for name in ("fwd_dot2", "fwd_f32", "fwd_f32_route", "fwd_f32_route_250_3"):
        for masked in (False, True):
            assert [cake_jit.clusters(name, T, "sm_103a", 148, masked) for T in few] == list(few)
            assert [cake_jit.grid(name, T, "sm_103a", 148, masked)[0] for T in few] == [4 * T for T in few]
        assert [cake_jit.clusters(name, T, "sm_103a", 148, True) for T in many] == [125] * len(many)
        want = [142 if T >= least else 125 for T in many]
        assert [cake_jit.clusters(name, T, "sm_103a", 148, False) for T in many] == want
    assert cake_jit.clusters("fwd_f32_cta1", 142, "sm_103a", 148, True) == 142  # one CTA an SM: no held entry
    assert cake_jit.clusters("fwd_f32_cta1", 148, "sm_103a", 148, False) == 148
    fraction = cake_jit.UNMEASURED_CLUSTER_FRACTION
    for (arch, sms), entry in cake_jit.HELD_FWD_CLUSTERS.items():
        assert arch in ARCHES and (arch, sms) not in cake_jit.RESIDENT_CLUSTERS
        assert int(fraction * 4 * sms) // cake_jit.CLUSTER_CTAS < entry <= 4 * sms // cake_jit.CLUSTER_CTAS, (arch, sms)
    bounds = cake_jit.token_bounds("sm_103a", 148)
    assert 143 in bounds and least in bounds


# Devices (architecture, SM count) the launch plans are checked on: every measured kind, B300 (no resident entry, its
# own backward grid of many tokens) and SM counts no table holds.
PLAN_DEVICES = (
    ("sm_100a", 148),
    ("sm_100a", 152),
    ("sm_100a", 160),
    ("sm_103a", 148),
    ("sm_103a", 152),
    ("sm_107a", 212),
    ("sm_107a", 216),
)


def _clear_plans() -> None:
    cake_backend._forward_classes.cache_clear()
    cake_backend._backward_classes.cache_clear()


def _fake_device(monkeypatch, arch: str, sms: int) -> None:
    """Device 0 reads as ``arch`` with ``sms`` SMs; the launch plans built so far are dropped."""
    monkeypatch.setattr(cake_backend, "device_arch", lambda index, arch=arch: arch)
    monkeypatch.setattr(cake_backend, "sm_count", lambda index, sms=sms: sms)
    _clear_plans()


# Token counts the plans are checked at besides every count up to twice the largest bound (with their
# neighbours): the B300 one-wave forward bound, and counts at and between the record and grid thresholds.
PLAN_TOKENS = (126, 129, 142, 143, 2048, 4096, 6144, 8191, 8192, 16384)


def _plan_tokens(bounds: tuple[int, ...]) -> list[int]:
    """Every token count from 1 to twice the largest bound up to ``ROUTE_FWD_MAX_TOKENS`` (at least 16384), each
    bound, each count of ``PLAN_TOKENS`` and their neighbours, and every power of two up to 2^30 with its neighbours
    and 2^31 - 1, the largest count."""
    top = max((16384, *(2 * least for least in bounds if least <= cake_jit.ROUTE_FWD_MAX_TOKENS)))
    tokens = set(range(1, top + 1)) | {2**31 - 1}
    for least in (*bounds, *PLAN_TOKENS, *(2**e for e in range(31))):
        tokens |= {least - 1, least, least + 1}
    return sorted(t for t in tokens if 1 <= t <= 2**31 - 1)


def _launch(plan, T: int) -> tuple[str, int]:
    """The record and the grid (CTAs) of a call of ``T`` tokens with the launch plan ``plan``, looked up as
    ``_forward`` and ``_launch_backward`` look them up."""
    bounds, classes = plan
    name, units, ctas = classes[bisect.bisect_right(bounds, T)]
    return name, ctas * (T if T < units else units)


def _check_plans(arch: str, sms: int) -> None:
    """Every forward plan (each summation, with and without a token mask) and backward plan (with and without a token
    mask) of device 0 gives, for every token count of :func:`_plan_tokens`, the record of ``cake_jit.forward_record``
    / ``backward_record`` and the grid of ``cake_jit.grid``, with a record delivered for ``arch``; the bounds are
    ``cake_jit.token_bounds`` (ascending, each above one token), with the route bounds only in a forward plan with a
    token mask summing as FP32 (the plans that may launch a routed record).  On a device without a
    ``HELD_FWD_CLUSTERS`` or ``ROUTE_FWD_MIN_TOKENS`` entry the two forward plans of a summation are one plan."""
    bounds = cake_jit.token_bounds(arch, sms)
    assert list(bounds) == sorted(set(bounds)) and all(least > 1 for least in bounds), bounds
    tokens = _plan_tokens(bounds)
    for acc in FWD_ACCS:
        for masked in (False, True):
            plan = cake_backend._forward_classes(arch, 0, acc, masked)
            routed = masked and cake_jit.record("fwd", acc) in cake_jit.ROUTE_RECORDS
            assert plan[0] == cake_jit.token_bounds(arch, sms, routed), (arch, sms, acc, masked)
            assert set(plan[0]) <= set(bounds) and len(plan[1]) == len(plan[0]) + 1, (arch, sms, acc, masked)
            for name, _, _ in plan[1]:
                assert arch in cake_jit.MODULES[name]["arches"], (arch, sms, name)
            for T in tokens:
                name = cake_jit.forward_record(arch, sms, acc, T, masked)
                grid = cake_jit.grid(name, T, arch, sms, masked)[0]
                assert _launch(plan, T) == (name, grid), (arch, sms, acc, masked, T)
        routes = any((at, n) == (arch, sms) for at, n, _ in cake_jit.ROUTE_FWD_MIN_TOKENS)
        if (arch, sms) not in cake_jit.HELD_FWD_CLUSTERS and not routes:
            masked_plan = cake_backend._forward_classes(arch, 0, acc, True)
            assert masked_plan == cake_backend._forward_classes(arch, 0, acc, False), (arch, sms, acc)
    for masked in (False, True):
        plan = cake_backend._backward_classes(arch, 0, masked)
        assert plan[0] == cake_jit.token_bounds(arch, sms, False), (arch, sms, masked)
        assert set(plan[0]) <= set(bounds) and len(plan[1]) == len(plan[0]) + 1, (arch, sms, masked)
        for T in tokens:
            name = cake_jit.backward_record(arch, masked, T)
            assert _launch(plan, T) == (name, cake_jit.grid(name, T, arch, sms, masked)[0]), (arch, sms, masked, T)


def test_the_launch_plan_gives_the_record_and_the_grid_of_cake_jit(monkeypatch) -> None:
    """On a faked device of each kind of ``PLAN_DEVICES`` (nothing launched), the plans a forward and a backward call
    look their record and grid up in (built once per device, summation or mask choice and token class) give the record
    and the grid the ``cake_jit`` functions give for every token count up to twice the largest bound and around every
    bound and power of two; the workspace query gives ``cake_jit.clusters`` of the backward.  A plan is built from the
    tables: after a table changes (a ``cta1`` entry, an ordered or staged threshold, a backward grid of many tokens, a
    held forward grid and its threshold without a token mask, a routed forward's window start and arguments) and the
    plans are cleared, the plans follow the changed tables, and the shipped ones again after the undo."""
    workspace = cake_backend.cake_engram_gate_nondet_train_workspace_bytes
    try:
        for arch, sms in PLAN_DEVICES:
            _fake_device(monkeypatch, arch, sms)
            _check_plans(arch, sms)
            for T in (1, 129, 142, 143, 2047, 2048, 4096, 65536):
                rows = cake_jit.clusters("bwd_dot2", T, arch, sms, True)
                assert rows == cake_jit.clusters("bwd_dot2", T, arch, sms, False)
                assert workspace(T, 0) == rows * STREAMS * HIDDEN * 4, (arch, T)
        _fake_device(monkeypatch, "sm_100a", 148)
        plans = [(acc, masked) for acc in FWD_ACCS for masked in (False, True)]
        shipped = {key: cake_backend._forward_classes("sm_100a", 0, *key) for key in plans}
        monkeypatch.setitem(cake_jit.CTA1_FWD_MIN_TOKENS, ("sm_100a", 148, "f32"), 3000)
        monkeypatch.setitem(cake_jit.ORDER_BWD_MIN_TOKENS, "sm_100a", 5000)
        monkeypatch.setitem(cake_jit.LARGE_BWD_CLUSTERS, ("sm_100a", 148), 100)
        monkeypatch.setitem(cake_jit.HELD_FWD_CLUSTERS, ("sm_100a", 148), 140)
        monkeypatch.setattr(cake_jit, "STAGE_BWD_MIN_TOKENS", 6000)
        monkeypatch.setattr(cake_jit, "HELD_FWD_UNMASKED_MIN_TOKENS", 7000)
        monkeypatch.setitem(cake_jit.ROUTE_FWD_MIN_TOKENS, ("sm_100a", 148, "cluster"), 2500)
        monkeypatch.setitem(cake_jit.ROUTE_FWD_ARGUMENTS, ("sm_100a", 148, "cluster"), (284, 3))
        _clear_plans()
        assert cake_jit.token_bounds("sm_100a", 148) == (141, 2048, 2500, 3000, 5000, 6000, 7000, 2**30 + 1)
        assert cake_jit.token_bounds("sm_100a", 148, False) == (141, 2048, 3000, 5000, 6000, 7000)
        assert cake_backend._forward_classes("sm_100a", 0, "f32", False)[0] == (141, 2048, 3000, 5000, 6000, 7000)
        assert cake_backend._forward_classes("sm_100a", 0, "dot2", True)[0] == (141, 2048, 3000, 5000, 6000, 7000)
        assert cake_backend._backward_classes("sm_100a", 0, True)[0] == (141, 2048, 3000, 5000, 6000, 7000)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "f32", True), 3000) == ("fwd_f32_cta1", 148)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "f32", True), 2499) == ("fwd_f32", 568)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "f32", True), 2500) == ("fwd_f32_route_284_3", 568)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "f32", False), 2500) == ("fwd_f32", 568)
        assert cake_jit.route_arguments("fwd_f32_route_284_3") == (284, 3)
        assert _launch(cake_backend._backward_classes("sm_100a", 0, True), 5000) == ("bwd_dot2_order", 400)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "dot2", True), 140) == ("fwd_dot2", 560)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "dot2", True), 7000) == ("fwd_dot2", 568)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "dot2", False), 6999) == ("fwd_dot2", 568)
        assert _launch(cake_backend._forward_classes("sm_100a", 0, "dot2", False), 7000) == ("fwd_dot2", 560)
        _check_plans("sm_100a", 148)
        monkeypatch.undo()
        _fake_device(monkeypatch, "sm_100a", 148)
        assert {key: cake_backend._forward_classes("sm_100a", 0, *key) for key in plans} == shipped
        _check_plans("sm_100a", 148)
    finally:
        monkeypatch.undo()
        _clear_plans()


@pytest.mark.parametrize("sms", (1, 148, 152, 160, 212))
@pytest.mark.parametrize("T", (1, 2, 3, 129, 4096, 16384, 65536, 2**31 - 1))
def test_cta1_grids_are_one_cta_an_sm(T, sms) -> None:
    """A ``cta1`` forward runs ``min(T, SMs)`` CTAs (at least one) of 640 threads, one an SM; every other ``fwd`` /
    ``bwd`` record's resident units are its resident four-CTA clusters."""
    for arch in ARCHES:
        for name in sorted(cake_jit.CTA1_RECORDS):
            assert cake_jit.resident_units(name, arch, sms) == sms
            for masked in (False, True):
                assert cake_jit.clusters(name, T, arch, sms, masked) == max(1, min(T, sms))
                assert cake_jit.grid(name, T, arch, sms, masked) == (max(1, min(T, sms)), 1, 1)
        for name in PERSISTENT_RECORDS:
            assert cake_jit.resident_units(name, arch, sms) == cake_jit.resident_clusters(name, arch, sms)


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def entry(self, name: str, arch: str):
        return lambda *args: self.calls.append((name, args))


def _cpu_operands(T: int) -> dict:
    bf16 = dict(dtype=torch.bfloat16)
    return {
        "x": torch.zeros(T, STREAMS, HIDDEN, **bf16),
        "key": torch.zeros(T, STREAMS, HIDDEN, **bf16),
        "value": torch.zeros(T, HIDDEN, **bf16),
        "q_words": torch.zeros(STREAMS, HIDDEN // 2, dtype=torch.int32),
        "k_words": torch.zeros(STREAMS, HIDDEN, dtype=torch.int32),
        "dout": torch.zeros(T, STREAMS, HIDDEN, **bf16),
    }


@pytest.mark.parametrize("masked", (False, True), ids=("no-mask", "mask"))
@pytest.mark.parametrize("acc", FWD_ACCS)
def test_stage_launchers_pass_every_kernel_parameter(acc, masked, monkeypatch) -> None:
    """Each stage launcher passes every parameter of its records' argument plans, in order, then the grid
    (``_entry`` replaced by a recorder; nothing is launched): the forward record of ``acc``, the backward, then
    ``dw_reduce``; the weights as their words (a BF16 ``q_weight``, an FP32 ``k_weight``) with their mode word."""
    recorder = _Recorder()
    monkeypatch.setattr(cake_backend, "_entry", recorder.entry)
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: "sm_100a")
    T, clusters = 5, 2
    ops = _cpu_operands(T)
    mask = torch.ones(T, dtype=torch.bool) if masked else None
    out = torch.empty_like(ops["x"])
    cake_backend.launch_fwd(
        cake_jit.record("fwd", acc),
        x=ops["x"],
        key=ops["key"],
        value=ops["value"],
        q_weight=ops["q_words"],
        k_weight=ops["k_words"],
        wmode=1,
        mask=mask,
        out=out,
        eps=1e-20,
        clamp_value=1e-6,
        clusters=clusters,
    )
    rows = clusters  # one partial row per cluster
    dw = torch.zeros(rows, STREAMS, HIDDEN)
    cake_backend.launch_bwd(
        cake_jit.record("bwd"),
        dout=ops["dout"],
        x=ops["x"],
        key=ops["key"],
        value=ops["value"],
        q_weight=ops["q_words"],
        k_weight=ops["k_words"],
        wmode=1,
        mask=mask,
        dx=torch.empty_like(ops["x"]),
        dkey=torch.empty_like(ops["x"]),
        dvalue=torch.empty_like(ops["value"]),
        dw=dw,
        eps=1e-20,
        clamp_value=1e-6,
        clusters=clusters,
    )
    dq = torch.zeros(STREAMS, HIDDEN // 2, dtype=torch.int32)
    dk = torch.zeros(STREAMS, HIDDEN, dtype=torch.int32)
    cake_backend.launch_dw_reduce(
        "dw_reduce", dw=dw, q_weight=ops["q_words"], k_weight=ops["k_words"], dq=dq, dk=dk, wmode=0b0101
    )
    cta1 = f"fwd_{acc}_cta1"
    if cta1 in cake_jit.CTA1_RECORDS:  # fwd_f32 only: fwd_dot2 has no cta1 form
        cake_backend.launch_fwd(
            cta1,
            x=ops["x"],
            key=ops["key"],
            value=ops["value"],
            q_weight=ops["q_words"],
            k_weight=ops["k_words"],
            wmode=1,
            mask=mask,
            out=out,
            eps=1e-20,
            clamp_value=1e-6,
            clusters=clusters,
        )
        *calls, (cta1_name, cta1_args) = recorder.calls
        recorder.calls = calls
        # the cta1 form takes its cluster program's parameters on ``clusters`` CTAs of 640 threads
        assert cta1_name == cta1 and cta1_args[-3:] == (clusters, 1, 1)
        first = dict(recorder.calls)[f"fwd_{acc}"]
        assert len(cta1_args) == len(first)
        for mine, theirs in zip(cta1_args[:-3], first[:-3], strict=True):
            assert mine is theirs or (not isinstance(mine, torch.Tensor) and mine == theirs)
    assert [name for name, _ in recorder.calls] == [f"fwd_{acc}", "bwd_dot2", "dw_reduce"]
    for name, args in recorder.calls:
        params = cake_backend.parameters(name)
        assert len(args) == len(params) + 3, (name, params)
        grid = args[-3:]
        if name == "dw_reduce":
            assert grid == cake_jit.dw_reduce_grid()
        else:
            assert grid == (cake_jit.CLUSTER_CTAS * clusters, 1, 1)
        named = dict(zip(params, args, strict=False))
        if "T" in named:
            assert named["T"] == T
        if "mask" in named:
            assert named["mask"] is mask
        if name in (f"fwd_{acc}", "bwd_dot2"):
            assert named["q_weight"] is ops["q_words"] and named["k_weight"] is ops["k_words"]
            assert named["wmode"] == 1
        if name == "dw_reduce":
            assert named["dq"] is dq and named["dk"] is dk
            assert (named["wmode"], named["NP"]) == (0b0101, rows)


@pytest.mark.parametrize("masked", (False, True), ids=("no-mask", "mask"))
def test_the_routed_launcher_passes_every_kernel_parameter(masked, monkeypatch) -> None:
    """``launch_fwd`` of a routed record passes its unrouted record's arguments, then ``route_min`` and
    ``route_shift``, then the same grid, and refuses a routed record without the two or an unrouted one with them; a
    bound record takes its unrouted record's arguments and grid and refuses the two (``_entry`` replaced by a recorder;
    nothing is launched)."""
    recorder = _Recorder()
    monkeypatch.setattr(cake_backend, "_entry", recorder.entry)
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: "sm_107a")
    ops = _cpu_operands(1)
    mask = torch.ones(1, dtype=torch.bool) if masked else None
    common = {
        "x": ops["x"],
        "key": ops["key"],
        "value": ops["value"],
        "q_weight": ops["q_words"],
        "k_weight": ops["k_words"],
        "wmode": 1,
        "mask": mask,
        "out": torch.empty_like(ops["x"]),
        "eps": 1e-20,
        "clamp_value": 1e-6,
        "clusters": 2,
    }
    for name, routed in sorted(cake_jit.ROUTE_RECORDS.items()):
        recorder.calls.clear()
        cake_backend.launch_fwd(routed, **common, route=(7, 31))
        cake_backend.launch_fwd(name, **common)
        (got_name, got), (base_name, base) = recorder.calls
        assert (got_name, base_name) == (routed, name)
        params = cake_backend.parameters(routed)
        assert len(got) == len(params) + 3 and params[-2:] == ("route_min", "route_shift"), params
        assert dict(zip(params, got, strict=False))["route_min"] == 7 and got[len(params) - 1] == 31
        assert got[-3:] == base[-3:] == (cake_jit.unit_ctas(name) * 2, 1, 1)
        for mine, theirs in zip(got[: len(base) - 3], base[:-3], strict=True):
            assert mine is theirs or (not isinstance(mine, torch.Tensor) and mine == theirs)
        with pytest.raises(ValueError, match="route arguments"):
            cake_backend.launch_fwd(routed, **common)
        with pytest.raises(ValueError, match="route arguments"):
            cake_backend.launch_fwd(name, **common, route=(7, 31))
    unrouted = {routed: name for name, routed in cake_jit.ROUTE_RECORDS.items()}
    for name, (routed, _, _) in sorted(BOUND.items()):
        recorder.calls.clear()
        cake_backend.launch_fwd(name, **common)
        cake_backend.launch_fwd(unrouted[routed], **common)
        (got_name, got), (base_name, base) = recorder.calls
        assert (got_name, base_name) == (name, unrouted[routed])
        assert len(got) == len(base) and got[-3:] == base[-3:] == (cake_jit.unit_ctas(name) * 2, 1, 1)
        for mine, theirs in zip(got[:-3], base[:-3], strict=True):
            assert mine is theirs or (not isinstance(mine, torch.Tensor) and mine == theirs)
        with pytest.raises(ValueError, match="route arguments"):
            cake_backend.launch_fwd(name, **common, route=(7, 31))


@pytest.mark.parametrize("T", (0, 1, 2, 3))
@pytest.mark.parametrize("layout", ("contiguous", "wider"))
def test_the_kv_views_are_the_slices(T, layout) -> None:
    """The backend's ``key`` and ``value`` views of a packed ``kv`` address what the slices
    ``kv[:, :20480].unflatten(1, (4, 5120))`` and ``kv[:, 20480:]`` address: the same storage, offsets and sizes and the
    same strides on every dimension with more than one element, for a contiguous ``kv`` and for a view into a wider
    buffer. Both views carry ``kv``'s row stride; a dimension of size 0 or 1 addresses no second element, and torch's
    view rules may give the sliced key another stride there."""
    width = (STREAMS + 1) * HIDDEN
    if layout == "contiguous":
        kv = torch.zeros(T, width, dtype=torch.bfloat16)
    else:
        kv = torch.zeros(T, width + 24, dtype=torch.bfloat16)[:, 8 : 8 + width]
    sliced = (kv[:, : STREAMS * HIDDEN].unflatten(1, (STREAMS, HIDDEN)), kv[:, STREAMS * HIDDEN :])
    made = (*cake_backend._split_kv(kv), *cake_backend._kv_views(kv))
    for got, want in zip(made, sliced * 2, strict=True):
        assert got.shape == want.shape and got.stride(0) == kv.stride(0), (tuple(got.shape), got.stride())
        for dim, size in enumerate(want.shape):
            if size > 1:
                assert got.stride(dim) == want.stride(dim), (dim, got.stride(), want.stride())
        assert got.storage_offset() == want.storage_offset()
        assert got.untyped_storage().data_ptr() == want.untyped_storage().data_ptr()


def test_the_package_exports_the_backend_entries() -> None:
    for name in ENTRIES:
        assert getattr(pkg, name) is getattr(cake_backend, name), name
        assert name in pkg.__all__ and name in cake_backend.__all__, name


def test_manifest_covers_every_record_and_its_sources() -> None:
    manifest = _manifest_or_skip()
    assert manifest["schema"] == "cake-build/1"
    assert manifest["package"] == PACKAGE_IMPORT
    entries = {entry["name"]: entry for entry in manifest["libraries"]}
    wanted = {f"{rec['library']}_{arch}" for rec in cake_jit.MODULES.values() for arch in rec["arches"]}
    assert set(entries) == wanted
    for name, entry in entries.items():
        assert entry["arch"] in ARCHES, name
        assert name.endswith("_" + entry["arch"]), name
        assert entry["path"] == f"aot/{name}.so", name
        assert entry["entry"] == "run", name
        for rel, digest in entry["sha256"].items():
            assert hashlib.sha256((PACKAGE_DIR / rel).read_bytes()).hexdigest() == digest, (name, rel)
    assert (PACKAGE_DIR / "csrc" / "cake_ffi_checks.h").is_file()
    sm107 = [entry for entry in manifest["libraries"] if entry["arch"] == "sm_107a"]
    assert all(entry["gencode"] == "-gencode=arch=compute_107a,code=sm_107a" for entry in sm107)


def test_the_loader_imports_standalone_by_path() -> None:
    """The vendorable form: ``cake_build.py`` loaded by path in a fresh process reads the manifest."""
    _manifest_or_skip()
    loader = str(PACKAGE_DIR / "cake_build.py")
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('vendored_cake_build', {loader!r})\n"
        "b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)\n"
        "m = b.manifest(); assert m['schema'] == 'cake-build/1'\n"
        "print('ok', m['package'], len(m['libraries']))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    libraries = len({f"{rec['library']}_{arch}" for rec in cake_jit.MODULES.values() for arch in rec["arches"]})
    assert result.stdout.strip() == f"ok {PACKAGE_IMPORT} {libraries}"


def test_the_prebuilt_library_is_preferred() -> None:
    """A builder's ``aot/<name>.so`` is served before the JIT path."""
    _manifest_or_skip()
    cake_build = cake_package(PACKAGE, "cake_build")
    for name, rec in cake_jit.MODULES.items():
        for arch in rec["arches"]:
            library = cake_backend.library_name(name, arch)
            assert cake_build.prebuilt_path(library) == PACKAGE_DIR / "aot" / f"{library}.so"
            assert cake_backend.is_prebuilt(name, arch) == cake_build.prebuilt_path(library).is_file()


# The variables the JIT shim (``_cake_pplx_jit.py``) reads: the toolchain, cache and JIT switches.
JIT_SHIM_ENVIRONMENT_VARIABLES = frozenset(
    {
        "CUDA_HOME",
        "CUDA_PATH",
        "CAKE_PPLX_CACHE_DIR",
        "CAKE_PPLX_NVCC",
        "CXX",
        "CAKE_PPLX_JIT_WORKERS",
        "CAKE_PPLX_DISABLE_JIT",
    }
)


def _environment_reads(tree: ast.AST) -> tuple[set[str], list[int]]:
    """``(names, unresolved)``: the variable names ``tree`` reads through ``os.environ.get(...)``,
    ``os.environ[...]``, ``... in os.environ`` or ``os.getenv(...)`` by a string literal or a loop variable over a
    tuple / list of string literals, and the lines of every other ``environ`` / ``getenv`` use."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def keys(expr: ast.AST, at: ast.AST):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return {expr.value}
        if isinstance(expr, ast.Name):
            node = parents.get(at)
            while node is not None:
                if (
                    isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name)
                    and node.target.id == expr.id
                    and isinstance(node.iter, (ast.Tuple, ast.List))
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.iter.elts)
                ):
                    return {e.value for e in node.iter.elts}
                node = parents.get(node)
        return None

    names: set[str] = set()
    unresolved: list[int] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv")):
            continue
        parent = parents.get(node)
        found = None
        if node.attr == "getenv":
            if isinstance(parent, ast.Call) and parent.func is node and parent.args:
                found = keys(parent.args[0], parent)
        elif isinstance(parent, ast.Attribute) and parent.attr == "get":
            call = parents.get(parent)
            if isinstance(call, ast.Call) and call.func is parent and call.args:
                found = keys(call.args[0], call)
        elif isinstance(parent, ast.Subscript) and parent.value is node:
            found = keys(parent.slice, parent)
        elif (
            isinstance(parent, ast.Compare)
            and len(parent.ops) == 1
            and isinstance(parent.ops[0], (ast.In, ast.NotIn))
            and parent.comparators[0] is node
        ):
            found = keys(parent.left, parent)
        if found is None:
            unresolved.append(node.lineno)
        else:
            names |= found
    return names, unresolved


def test_the_package_reads_no_environment_variable() -> None:
    """No module of the package reads an environment variable, except the JIT shim, which reads exactly
    :data:`JIT_SHIM_ENVIRONMENT_VARIABLES`."""
    offenders = []
    shim = None
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        names, unresolved = _environment_reads(ast.parse(path.read_text()))
        if path.name == "_cake_pplx_jit.py":
            shim = names
            offenders += [f"{path.name}:{line} (variable not resolved)" for line in unresolved]
        else:
            offenders += [f"{path.name}:{line}" for line in unresolved]
            offenders += [f"{path.name}: {name}" for name in sorted(names)]
    assert not offenders, offenders
    assert shim == JIT_SHIM_ENVIRONMENT_VARIABLES


# ----------------------------------------------------------------------------------------------------------------
# On SM100 / SM103 / SM107


def test_every_record_loads(device) -> None:
    arch = cake_backend.device_arch(device.index)
    for name, rec in cake_jit.MODULES.items():
        if arch in rec["arches"]:
            assert callable(cake_backend.load(name, arch).run), name


# (T, weights, mask, layout): one token, two, a token count past one wave of clusters, an odd count.
CASES = (
    (1, "fp32", "none", "contiguous"),
    (2, "bf16", "some", "kv"),
    (129, "mixed", "some", "kv"),
    (1031, "fp32", "none", "contiguous"),
)
CASE_IDS = [f"T{T}-{w}-{m}-{lay}" for T, w, m, lay in CASES]


def _record_failures(judge, failures, record_property) -> None:
    judge.record(record_property)
    assert not failures, failures


@pytest.mark.parametrize("acc", FWD_ACCS)
@pytest.mark.parametrize(("T", "weights", "mask", "layout"), CASES, ids=CASE_IDS)
def test_the_forward_record_matches_the_reference(acc, T, weights, mask, layout, device, record_property) -> None:
    """The forward record of ``acc`` launched directly writes every element of a NaN-filled ``out`` and meets the
    tier."""
    name, arch = cake_jit.record("fwd", acc), cake_backend.device_arch(device.index)

    def run(ns):
        out = torch.full_like(ns.x, math.nan)
        cake_backend.launch_fwd(
            name,
            x=ns.x,
            key=ns.key,
            value=ns.value,
            q_weight=cake_backend._words(ns.q_weight),
            k_weight=cake_backend._words(ns.k_weight),
            wmode=cake_backend._wmode(ns.q_weight.dtype, ns.k_weight.dtype),
            mask=ns.token_mask,
            out=out,
            eps=1e-20,
            clamp_value=1e-6,
            clusters=cake_jit.clusters(name, T, arch, cake_backend.sm_count(device.index), mask != "none"),
        )
        torch.cuda.synchronize(device)
        return {"out": out}

    def make(seed):
        return make_inputs(T, seed=seed, device=device, weights=weights, mask=mask, layout=layout)

    _record_failures(*judge_draws(run, make, seed=11 + T), record_property)


@pytest.mark.parametrize(("T", "weights", "mask", "layout"), CASES, ids=CASE_IDS)
def test_the_backward_matches_the_reference(T, weights, mask, layout, device, record_property) -> None:
    """The backward (``bwd_dot2`` then ``dw_reduce``), with NaN-filled ``dx``, ``dkey`` and ``dvalue``, meets the
    tier for every gradient."""

    def run(ns):
        dx = torch.full_like(ns.x, math.nan)
        dkey = torch.full_like(ns.x, math.nan)
        dvalue = torch.full_like(ns.value.contiguous(), math.nan)
        got = cake_backend.cake_engram_gate_nondet_train_backward(
            ns.dout,
            ns.x,
            ns.key,
            ns.value,
            ns.q_weight,
            ns.k_weight,
            ns.token_mask,
            dx=dx,
            dkey=dkey,
            dvalue=dvalue,
        )
        torch.cuda.synchronize(device)
        return dict(zip(("dx", "dkey", "dvalue", "dq", "dk"), got, strict=True))

    def make(seed):
        return make_inputs(T, seed=seed, device=device, weights=weights, mask=mask, layout=layout)

    _record_failures(*judge_draws(run, make, seed=23 + T), record_property)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bit pattern of a BF16 or FP32 tensor (int16 / int32 view of a contiguous copy)."""
    t = t.contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _forward_out(name: str, ns, mask, clusters: int, route: tuple[int, ...]) -> torch.Tensor:
    """``out`` of the forward record ``name`` launched directly on ``clusters`` units (NaN-filled first)."""
    out = torch.full_like(ns.x, math.nan)
    cake_backend.launch_fwd(
        name,
        x=ns.x,
        key=ns.key,
        value=ns.value,
        q_weight=cake_backend._words(ns.q_weight),
        k_weight=cake_backend._words(ns.k_weight),
        wmode=cake_backend._wmode(ns.q_weight.dtype, ns.k_weight.dtype),
        mask=mask,
        out=out,
        eps=1e-20,
        clamp_value=1e-6,
        clusters=clusters,
        route=route,
    )
    return out


def _bit_masks(T: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Token masks of ``T`` tokens: every fourth token masked, a random half, every token kept, none kept."""
    generator = torch.Generator().manual_seed(T)
    masks = {
        "every4": torch.arange(T) % 4 != 0,
        "half": torch.rand(T, generator=generator) < 0.5,
        "kept": torch.ones(T, dtype=torch.bool),
        "none-kept": torch.zeros(T, dtype=torch.bool),
    }
    return {label: mask.to(device) for label, mask in masks.items()}


@pytest.mark.parametrize("T", (129, 4096))
def test_the_routed_forward_gives_the_bits_of_its_record(T, device) -> None:
    """Each routed record delivered for the device's architecture, forced to each walk (``route_min`` 2^31 - 1: no
    kept-first walk; ``route_min`` 1 with ``route_shift`` 31: a mask with a masked token walks its kept tokens first),
    and each of its bound records (the values its binding holds) write the bits of its unrouted record on the same
    grid, with FP32 and BF16 weights and every mask of :func:`_bit_masks` (every token kept: the walk with no mask
    byte read a token)."""
    arch, sms = cake_backend.device_arch(device.index), cake_backend.sm_count(device.index)
    checked = 0
    for name, routed in sorted(cake_jit.ROUTE_RECORDS.items()):
        if arch not in cake_jit.MODULES[routed]["arches"]:
            continue
        forced = [(2**31 - 1, 0), (1, 31)]
        bound = sorted(held for held, of in cake_jit.BOUND_RECORDS.items() if of == routed)
        units = cake_jit.clusters(name, T, arch, sms, True)
        for weights in ("fp32", "bf16"):
            ns = make_inputs(T, seed=101 + T, device=device, weights=weights, mask="none", layout="kv")
            for label, mask in _bit_masks(T, device).items():
                want = _forward_out(name, ns, mask, units, ())
                for route in forced:
                    got = _forward_out(routed, ns, mask, units, route)
                    torch.cuda.synchronize(device)
                    assert torch.equal(_bits(got), _bits(want)), (routed, weights, label, route)
                    checked += 1
                for held in bound:
                    got = _forward_out(held, ns, mask, units, ())
                    torch.cuda.synchronize(device)
                    assert torch.equal(_bits(got), _bits(want)), (held, weights, label)
                    checked += 1
    if not checked:
        pytest.skip(f"no routed record is delivered for {arch}")


@pytest.mark.parametrize("weights", ("fp32", "bf16"))
@pytest.mark.parametrize("parts", (1, 7, 296))
def test_dw_reduce_matches_the_reference(parts, weights, device, record_property) -> None:
    """``dw_reduce`` alone: ``dq = (sum_p dw[p]) * k_weight`` and ``dk = (sum_p dw[p]) * q_weight`` (FP32) from random
    partial rows and the weights stored as ``weights`` meet the tier (BF16 tier: the rows, weights and sum in BF16)."""
    from tests.cake_naive import judge_case

    cache = {}
    dtype = torch.bfloat16 if weights == "bf16" else torch.float32

    def run(j, s):
        gen = torch.Generator(device=device).manual_seed(s)
        dw = torch.randn(parts, STREAMS, HIDDEN, device=device, generator=gen)
        qw = (1.0 + 0.1 * torch.randn(STREAMS, HIDDEN, device=device, generator=gen)).to(dtype)
        kw = (1.0 + 0.1 * torch.randn(STREAMS, HIDDEN, device=device, generator=gen)).to(dtype)
        dq = torch.full((STREAMS, HIDDEN), math.nan, device=device)
        dk = torch.full_like(dq, math.nan)
        words = [t.view(torch.int32) for t in (qw, kw, dq, dk)]
        mode = cake_backend._wmode(qw.dtype, kw.dtype)
        cake_backend.launch_dw_reduce(
            "dw_reduce", dw=dw, q_weight=words[0], k_weight=words[1], dq=words[2], dk=words[3], wmode=mode
        )
        torch.cuda.synchronize(device)
        cache[j] = (dw, qw, kw)
        total = dw.double().sum(0)
        return {"dq": dq, "dk": dk}, {"dq": total * kw.double(), "dk": total * qw.double()}

    def naive(j, tier):
        dw, qw, kw = cache.pop(j)
        total = dw.bfloat16().sum(0)
        return {"dq": total * kw.bfloat16(), "dk": total * qw.bfloat16()}

    judge, failures = judge_case(run, naive, seed=31 + parts)
    _record_failures(judge, failures, record_property)


# The FP32 patterns of the rounding test: every upper half (each sign, exponent and leading mantissa: zeros,
# subnormals, the largest finite values, infinities and NaNs), each with these lower halves (zero, the smallest, the
# largest below the tie, the tie, past it, the largest, two more) and random ones up to 256.
_LOWER_FIXED = (0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0x4000, 0xC000)
_LOWER_HALVES = 256


def _fp32_patterns(device: torch.device, row: int) -> torch.Tensor:
    """The 2^24 FP32 patterns as int32 words, then the first ones again up to a whole number of ``row`` words."""
    generator = torch.Generator().manual_seed(5)
    random = torch.randint(0, 1 << 16, (_LOWER_HALVES - len(_LOWER_FIXED),), generator=generator)
    lower = torch.cat((torch.tensor(_LOWER_FIXED), random)).to(device=device, dtype=torch.int64)
    upper = torch.arange(1 << 16, device=device, dtype=torch.int64)
    bits = ((upper.view(-1, 1) << 16) | lower.view(1, -1)).flatten()
    bits = torch.cat((bits, bits[: -bits.numel() % row]))
    return torch.where(bits >= 1 << 31, bits - (1 << 32), bits).to(torch.int32)


@pytest.mark.parametrize("weights", ("fp32", "bf16", "mixed"))
def test_bf16_weight_gradients_round_as_torch(weights, device) -> None:
    """``dw_reduce`` with unit weights (stored as ``weights`` says) and one partial row of FP32 patterns: its BF16
    ``dq_weight`` and ``dk_weight`` (mode bits 2 and 3, together and alone) hold the bits of its FP32 ones (both bits
    clear) rounded by torch's ``.to(torch.bfloat16)``, the cast the autograd entries applied before, on every
    pattern of 2^24 (ties, NaN, infinities, subnormals, overflow)."""
    q_dtype = torch.float32 if weights == "fp32" else torch.bfloat16
    k_dtype = torch.bfloat16 if weights == "bf16" else torch.float32
    qw = torch.ones(STREAMS, HIDDEN, dtype=q_dtype, device=device).view(torch.int32)
    kw = torch.ones(STREAMS, HIDDEN, dtype=k_dtype, device=device).view(torch.int32)
    mode = cake_backend._wmode(q_dtype, k_dtype)
    dw = torch.empty(1, STREAMS, HIDDEN, device=device)
    row = dw.view(torch.int32).flatten()
    patterns = _fp32_patterns(device, row.numel())
    f32 = torch.empty(2, STREAMS, HIDDEN, device=device)
    bf = torch.empty(2, STREAMS, HIDDEN, dtype=torch.bfloat16, device=device)
    words = {False: f32.view(torch.int32), True: bf.view(torch.int32)}
    mismatches = {grads: torch.zeros((), dtype=torch.int64, device=device) for grads in (0b0100, 0b1000, 0b1100)}
    for at in range(0, patterns.numel(), row.numel()):
        row.copy_(patterns[at : at + row.numel()])
        cake_backend.launch_dw_reduce(
            "dw_reduce", dw=dw, q_weight=qw, k_weight=kw, dq=words[False][0], dk=words[False][1], wmode=mode
        )
        expected = f32.to(torch.bfloat16).view(torch.int16)
        for grads, count in mismatches.items():
            bf.fill_(math.nan)
            dq_bf16, dk_bf16 = bool(grads & 0b0100), bool(grads & 0b1000)
            cake_backend.launch_dw_reduce(
                "dw_reduce",
                dw=dw,
                q_weight=qw,
                k_weight=kw,
                dq=words[dq_bf16][0],
                dk=words[dk_bf16][1],
                wmode=mode | grads,
            )
            got = bf.view(torch.int16)
            if dq_bf16:
                count += (got[0] != expected[0]).sum()
            if dk_bf16:
                count += (got[1] != expected[1]).sum()
    torch.cuda.synchronize(device)
    assert patterns.numel() >= 1 << 24
    assert {grads: int(count) for grads, count in mismatches.items()} == {0b0100: 0, 0b1000: 0, 0b1100: 0}
