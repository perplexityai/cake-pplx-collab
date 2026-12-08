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

Backend suite of ``cake_pplx._backends.cake_attn_res_nondet_train``, the non-deterministic package of the attention
residual (values of width 7168).

Without a device: the registry's records, stages, architectures and launch facts; the persistent grid sizes; every
stage launcher passes every argument of its records in plan order, the first value in the slots past ``n`` and ``dw``
again as the atomic backward binding's zeroed region, or the rows of ``dw`` partial sums for one or two values (the
FFI entry replaced by a recorder); the workspace and retained-state sizes; ``build.json`` covers every record on
every architecture and its source digests; the loader imports standalone; a prebuilt library is preferred; the package
reads no environment variable but the JIT shim's.

On SM100 / SM103 / SM107: every record loads; the forward record writes every element of NaN-filled ``out``, ``p``,
``r`` and ``d`` and meets the naive BF16 tier against an FP64 oracle (``tests/cake_naive.py``, 32 draws); the backward
from the kernel's own forward state writes every element of NaN-filled ``dv_j`` and meets the tier for every ``dv_j``
and ``dw``, also launched directly: from three values on into a NaN-filled ``dw`` (its binding zeroes it), for one or
two values into NaN-filled rows that ``dw_reduce`` adds into a NaN-filled ``dw``; ``n`` from 1 to 9, scaled, peaked
and all-zero-row values.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.cake.test_helpers.cake_attn_res_naive import HIDDEN, MAX_VALUES, judge_draws, make_inputs
from tests.cake.test_helpers.cake_attn_res_occupancy import max_active_clusters, unreachable
from tests.cake.test_helpers.cake_package import cake_package

PACKAGE = "cake.cake_attn_res_nondet_train"
pkg = cake_package(PACKAGE)
cake_backend = cake_package(PACKAGE, "cake_backend")
cake_jit = cake_package(PACKAGE, "cake_jit")
PACKAGE_DIR = Path(cake_jit.__file__).resolve().parent
PACKAGE_IMPORT = cake_jit.PACKAGE
ARCHES = ("sm_100a", "sm_103a", "sm_107a")
STAGES = ("fwd", "bwd", "dw_reduce")
NMAX = (2, 3, 4, 5, 6, 7, 8, 9)
# Default records and per-architecture variants of the non-deterministic package.
PERSISTENT_VARIANTS = ("fwd_n6_st2", "bwd_n3_c224", "bwd_n4_rows", "bwd_n5_rows", "bwd_n7_rows", "bwd_n9_r12")
PERSISTENT_RECORDS = tuple(sorted((*(f"{stage}_n{k}" for stage in ("fwd", "bwd") for k in NMAX), *PERSISTENT_VARIANTS)))
# The forwards of 5 to 9 values and every backward launch one CTA per group (no cluster); the forwards of 2 to 4 values
# a cluster of four.
ONE_CTA_RECORDS = (*(f"fwd_n{k}" for k in (5, 6, 7, 8, 9)), *(f"bwd_n{k}" for k in NMAX), *PERSISTENT_VARIANTS)
FOUR_CTA_RECORDS = tuple(name for name in PERSISTENT_RECORDS if name not in ONE_CTA_RECORDS)
# The backward of one or two values: the deterministic package's program of two values, its rows of dw partial sums
# added by dw_reduce.
ROWS_RECORD = "bwd_n2"
TWO_CTA_BWD_RECORDS = ("bwd_n2", "bwd_n3_c224")
RECORDS = (*PERSISTENT_RECORDS, "dw_reduce", "dw_reduce_c32")
ENTRIES = (
    "cake_attn_res_nondet",
    "cake_attn_res_nondet_train_backward",
    "cake_attn_res_nondet_train_forward",
    "cake_attn_res_nondet_train_retained_bytes",
    "cake_attn_res_nondet_train_workspace_bytes",
    "is_cake_attn_res_nondet_train_supported",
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


def _bound(name: str) -> tuple[str, int, str]:
    """``(stage, nmax, variant)`` of a record name ``<stage>_n<nmax>[_<variant>]`` (nmax 0 for
    ``dw_reduce[_<variant>]``)."""
    found = re.fullmatch(r"(fwd|bwd)_n(\d)(?:_(\w+))?|(dw_reduce)(?:_(\w+))?", name)
    assert found is not None, name
    if found.group(4):
        return "dw_reduce", 0, found.group(5) or ""
    return found.group(1), int(found.group(2)), found.group(3) or ""


# The SM counts of the boards of each architecture: B200 (148) and GB200 (152); GB300 (152); R200 (208) and VR200
# (212).
SMS = {"sm_100a": (148, 152), "sm_103a": (152,), "sm_107a": (208, 212)}


def test_registry_records_are_well_formed() -> None:
    assert tuple(cake_jit.ARCHES) == ARCHES
    assert cake_jit.ARCH_BY_CAPABILITY == {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
    assert cake_jit.STAGES == STAGES
    assert cake_jit.HIDDEN == HIDDEN and cake_jit.MAX_VALUES == MAX_VALUES == 9
    assert sorted(cake_jit.MODULES) == sorted(RECORDS)
    for name, rec in cake_jit.MODULES.items():
        # a record serves a non-empty subset of the architectures, in their order
        assert rec["arches"] and rec["arches"] == [arch for arch in ARCHES if arch in rec["arches"]], name
        assert rec["ffi_entry"] == "run", name
        stage, _, _ = _bound(name)
        assert rec["stage"] == stage, name
        assert rec["library"].startswith(cake_jit.LIBRARY_PREFIX + "_"), name
        assert rec["kernel_symbol"] == f"kernel_{rec['library']}", name
        launch = rec["launch"]
        assert set(launch) == {"block", "cluster", "cooperative", "dynamic_smem_bytes", "use_pdl"}, name
        assert launch["cooperative"] is False and type(launch["use_pdl"]) is bool, name
        kinds = [kind for kind, _ in rec["arg_plan"]]
        assert kinds[-3:] == ["grid", "grid", "grid"], name
        # an atomic backward's binding zeroes a region (the host passes dw) right before the launch; the rows and fold
        # backwards, dw_reduce and a forward zero none
        atomic = rec["stage"] == "bwd" and cake_backend.bwd_form(name) == "atomic"
        zeroed = [["zero", "zero_region"]] if atomic else []
        assert [slot for slot in rec["arg_plan"] if slot[0] == "zero"] == zeroed, name
        if zeroed:
            assert rec["arg_plan"][-4] == zeroed[0], name  # the last argument before the grid
        if rec["stage"] == "bwd":
            buffers = {key for kind, key in rec["arg_plan"] if kind == "buffer"}
            assert ("dw_rows" in buffers) == (not atomic), name
        assert cake_backend.parameters(name), name
        cake_backend._plan(name, rec["stage"])
    # this version: the backward of two values is the rows backward, those of three to nine values the atomic ones
    assert [cake_backend.bwd_form(f"bwd_n{k}") for k in NMAX] == ["rows"] + ["atomic"] * 7
    assert cake_backend.parameters("dw_reduce") == ("dw_rows", "dw", "G")
    assert cake_jit.record("dw_reduce") == "dw_reduce"
    with pytest.raises(ValueError):
        cake_jit.record("main")
def test_each_device_runs_one_record_of_each_stage_and_bound() -> None:
    """Every (stage, bound) has, on every device (architecture and SM count), one record that serves the device's
    architecture and the bound (:func:`cake_jit.record`); every record is the one of some device, and its ``arches``
    are exactly the architectures it is chosen on."""
    chosen_on: dict[str, set[str]] = {}
    for stage in STAGES:
        for nmax in NMAX if stage != "dw_reduce" else (NMAX[-1],):
            for arch in ARCHES:
                for sms in SMS[arch]:
                    name = cake_jit.record(stage, nmax, arch, sms)
                    rec = cake_jit.MODULES[name]
                    assert rec["stage"] == stage and arch in rec["arches"], (stage, nmax, arch, sms, name)
                    if stage != "dw_reduce":
                        assert _bound(name)[1] == nmax, (stage, nmax, name)
                    chosen_on.setdefault(name, set()).add(arch)
    assert set(chosen_on) == set(cake_jit.MODULES)
    for name, arches in chosen_on.items():
        assert set(cake_jit.MODULES[name]["arches"]) == arches, name
    for default, choices in cake_jit.ARCH_RECORDS.items():
        for arch, name in choices.items():
            assert arch in ARCHES and name in cake_jit.MODULES, (default, arch, name)
    for (arch, sms), choices in cake_jit.SM_RECORDS.items():
        for default, name in choices.items():
            assert arch in ARCHES and name in cake_jit.MODULES, (arch, sms, default, name)


def test_the_choice_tables_pick_the_record_of_a_device(monkeypatch) -> None:
    """:func:`cake_jit.record` takes the ``SM_RECORDS`` entry of the device's (architecture, SM count) first, then the
    ``ARCH_RECORDS`` entry of its architecture, then the default record; without an architecture, the default record.
    The backend's :func:`stage_record` asks it for the device's architecture and SM count."""
    monkeypatch.setitem(cake_jit.ARCH_RECORDS, "bwd_n7", {"sm_107a": "bwd_n7_a"})
    monkeypatch.setitem(cake_jit.ARCH_RECORDS, "dw_reduce", {"sm_100a": "dw_reduce_a"})
    monkeypatch.setitem(cake_jit.SM_RECORDS, ("sm_107a", 212), {"bwd_n7": "bwd_n7_b"})
    assert cake_jit.record("bwd", 7) == "bwd_n7"
    assert cake_jit.record("bwd", 6, "sm_107a", 208) == "bwd_n6"
    for arch, sms in (("sm_100a", 148), ("sm_103a", 152)):
        assert cake_jit.record("bwd", 7, arch, sms) == "bwd_n7"
    assert cake_jit.record("bwd", 7, "sm_107a", 208) == cake_jit.record("bwd", 7, "sm_107a") == "bwd_n7_a"
    assert cake_jit.record("bwd", 7, "sm_107a", 212) == "bwd_n7_b"
    assert cake_jit.record("fwd", 7, "sm_107a", 212) == "fwd_n7"
    assert cake_jit.record("dw_reduce", 3, "sm_100a", 148) == "dw_reduce_a"
    assert cake_jit.record("dw_reduce", 3, "sm_103a", 152) == "dw_reduce"
    _device_is(monkeypatch, "sm_107a", 212)
    assert cake_backend.stage_record("bwd", 7, 0) == "bwd_n7_b"
    _device_is(monkeypatch, "sm_107a", 208)
    assert cake_backend.stage_record("bwd", 7, 0) == "bwd_n7_a"
    assert cake_backend.stage_record("fwd", 1, 0) == "fwd_n2"


def test_each_value_count_runs_the_program_of_the_smallest_bound() -> None:
    """``n`` values run the ``fwd`` / ``bwd`` program of the smallest bound at least ``n`` (``n = 1`` the bound 2
    one); ``n`` outside 1 to 9 is a ``ValueError``."""
    assert cake_jit.NMAX == NMAX
    for n in range(1, MAX_VALUES + 1):
        assert cake_jit.nmax_for(n) == max(n, 2)
        for stage in ("fwd", "bwd"):
            assert cake_jit.record(stage, n) == f"{stage}_n{max(n, 2)}"
    assert cake_jit.record("fwd") == "fwd_n9"
    for bad in (0, 10):
        with pytest.raises(ValueError):
            cake_jit.nmax_for(bad)
        with pytest.raises(ValueError):
            cake_jit.record("bwd", bad)


def test_no_record_is_delivered_outside_its_architectures() -> None:
    for name, rec in cake_jit.MODULES.items():
        for arch in ARCHES:
            if arch in rec["arches"]:
                assert cake_backend.library_name(name, arch) == f"{rec['library']}_{arch}"
            else:
                with pytest.raises(RuntimeError):
                    cake_backend.library_name(name, arch)
        with pytest.raises(RuntimeError):
            cake_backend.library_name(name, "sm_90a")
    with pytest.raises(KeyError):
        cake_backend.record("bwd_main")


def test_the_resident_group_table_is_bounded() -> None:
    """Every persistent record has its CTAs per SM; every table entry is at most CTAs per SM * SMs / 4 groups of a
    four-CTA record; a device the table does not hold takes the fallback fraction for those records.  A one-CTA record
    (``fwd_n5`` .. ``fwd_n9`` and every ``bwd``) takes CTAs per SM * SMs groups on every device, in the table or
    not."""
    assert sorted(cake_jit.CTAS_PER_SM) == sorted(PERSISTENT_RECORDS)
    fraction = cake_jit.UNMEASURED_FRACTION
    for (arch, sms), table in cake_jit.RESIDENT_GROUPS.items():
        assert arch in ARCHES
        # More CTAs per SM never hold fewer clusters.
        counts = [table[k] for k in sorted(table)]
        assert counts == sorted(counts), (arch, sms)
        for per_sm, held in table.items():
            # The fallback stays at or under every measured count.
            capped = min(per_sm, cake_jit.UNMEASURED_MAX_CTAS_PER_SM)
            assert int(fraction * capped * sms) // 4 <= held, (arch, sms, per_sm)
            for name in FOUR_CTA_RECORDS:
                assert 1 <= held <= per_sm * sms // cake_jit.cluster_ctas(name), (arch, sms, per_sm)
    # A cap only lowers a measured device's resident groups of one program; the other programs keep theirs.
    for (arch, sms), caps in cake_jit.GROUP_CAPS.items():
        assert (arch, sms) in cake_jit.RESIDENT_GROUPS, (arch, sms)
        table = cake_jit.RESIDENT_GROUPS[(arch, sms)]
        for name, cap in caps.items():
            assert name in FOUR_CTA_RECORDS, name
            assert 1 <= cap < table[cake_jit.CTAS_PER_SM[name]], (arch, sms, name, cap)
            assert cake_jit.resident_groups(name, arch, sms) == cap, (arch, sms, name)
        for name in set(FOUR_CTA_RECORDS) - set(caps):
            assert cake_jit.resident_groups(name, arch, sms) == table[cake_jit.CTAS_PER_SM[name]], (arch, sms, name)
        for name in ONE_CTA_RECORDS:
            assert cake_jit.resident_groups(name, arch, sms) == cake_jit.CTAS_PER_SM[name] * sms, (arch, sms, name)
    for name in PERSISTENT_RECORDS:
        ctas = cake_jit.cluster_ctas(name)
        per_sm = cake_jit.CTAS_PER_SM[name]
        if ("sm_103a", 160) not in cake_jit.RESIDENT_GROUPS:
            capped = min(per_sm, cake_jit.UNMEASURED_MAX_CTAS_PER_SM)
            fallback = per_sm * 160 if ctas == 1 else max(1, int(fraction * capped * 160) // ctas)
            assert cake_jit.resident_groups(name, "sm_103a", 160) == fallback, name
        assert cake_jit.resident_groups(name, "sm_107a", 1) >= 1


def test_the_one_cta_programs_take_their_ctas_per_sm() -> None:
    """``fwd_n5`` .. ``fwd_n9`` and every ``bwd`` program launch one CTA per group, without a cluster:
    ``fwd_n5`` .. ``fwd_n9`` and ``bwd_n3`` .. ``bwd_n9`` 448 threads at one CTA per SM, ``bwd_n2`` 224 threads at two.
    On every device, in the tables or not, they take CTAs per SM * SMs groups, so their grid is
    ``min(T, CTAs per SM * SMs)`` CTAs.  ``fwd_n2`` .. ``fwd_n4`` launch clusters of four 224-thread CTAs."""
    for name in PERSISTENT_RECORDS:
        launch = cake_jit.MODULES[name]["launch"]
        if name in ONE_CTA_RECORDS:
            per_sm = 2 if name in TWO_CTA_BWD_RECORDS else 1
            threads = 224 if name in TWO_CTA_BWD_RECORDS else 448
            assert tuple(launch["block"]) == (threads, 1, 1) and tuple(launch["cluster"]) == (1, 1, 1), name
            assert cake_jit.CTAS_PER_SM[name] == per_sm, name
        else:
            assert tuple(launch["block"]) == (224, 1, 1) and tuple(launch["cluster"]) == (4, 1, 1), name
        assert cake_jit.cluster_ctas(name) == launch["cluster"][0], name
    for arch in ARCHES:
        for sms in (1, 148, 152, 160, 208, 212):
            for name in ONE_CTA_RECORDS:
                held = cake_jit.CTAS_PER_SM[name] * sms
                assert cake_jit.GROUP_CAPS.get((arch, sms), {}).get(name) is None, (arch, sms, name)
                assert cake_jit.resident_groups(name, arch, sms) == held, (arch, sms, name)
                for T in (1, 147, 4097, 2**31 - 1):
                    assert cake_jit.grid(name, T, arch, sms) == (min(T, held), 1, 1), (arch, sms, name, T)


@pytest.mark.parametrize("sms", (1, 148, 152, 160, 212))
@pytest.mark.parametrize("T", (1, 2, 3, 129, 4097, 16380, 32768, 2**31 - 1))
def test_grids_are_persistent_groups(T, sms) -> None:
    """``fwd`` and ``bwd`` run ``min(T, resident groups)`` groups (at least one) of whole clusters."""
    for arch in ARCHES:
        for name in PERSISTENT_RECORDS:
            resident = cake_jit.resident_groups(name, arch, sms)
            groups = cake_jit.groups(name, T, arch, sms)
            assert 1 <= groups <= T
            assert groups == max(1, min(T, resident))
            assert cake_jit.grid(name, T, arch, sms) == (cake_jit.cluster_ctas(name) * groups, 1, 1)
        assert cake_jit.grid("dw_reduce", T, arch, sms) == cake_jit.dw_reduce_grid()
    assert cake_jit.dw_reduce_grid() == (HIDDEN // cake_jit.DW_REDUCE_COLUMNS_PER_CTA, 1, 1)
    assert HIDDEN % cake_jit.DW_REDUCE_COLUMNS_PER_CTA == 0


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def entry(self, name: str, arch: str):
        return lambda *args: self.calls.append((name, args))


@pytest.mark.parametrize("n", (1, 2, 5, 9))
def test_stage_launchers_pass_every_kernel_parameter(n, monkeypatch) -> None:
    """Each stage launcher passes every parameter of its record's argument plan, in order, then the grid (``_entry``
    replaced by a recorder; nothing is launched): the values in their slots and the first value in every slot past
    ``n``, the token count, ``n`` and ``eps``; for the rows backward (the program of two values, which also serves one)
    the rows and ``dw_reduce``."""
    recorder = _Recorder()
    monkeypatch.setattr(cake_backend, "_entry", recorder.entry)
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: "sm_100a")
    T, groups = 5, 2
    bf16 = dict(dtype=torch.bfloat16)
    values = [torch.zeros(T, HIDDEN, **bf16) for _ in range(n)]
    dv = [torch.zeros(T, HIDDEN, **bf16) for _ in range(n)]
    w = torch.zeros(HIDDEN)
    out = torch.zeros(T, HIDDEN, **bf16)
    p, r, d = (torch.zeros(T, n) for _ in range(3))
    dout = torch.zeros(T, HIDDEN, **bf16)
    dw = torch.zeros(HIDDEN)
    dw_rows = torch.zeros(groups, HIDDEN)
    fwd, bwd = cake_jit.record("fwd", n), cake_jit.record("bwd", n)
    cake_backend.launch_fwd(fwd, values=values, w=w, out=out, p=p, r=r, d=d, eps=1e-5, groups=groups)
    if cake_backend.bwd_form(bwd) == "rows":
        assert bwd == ROWS_RECORD
        launch = dict(dout=dout, values=values, w=w, p=p, r=r, d=d, dv=dv, dw_rows=dw_rows, groups=groups)
        cake_backend.launch_bwd_rows(bwd, **launch)
        cake_backend.launch_dw_reduce("dw_reduce", dw_rows=dw_rows, dw=dw)
        assert [name for name, _ in recorder.calls] == [fwd, bwd, "dw_reduce"]
    else:
        cake_backend.launch_bwd(bwd, dout=dout, values=values, w=w, p=p, r=r, d=d, dv=dv, dw=dw, groups=groups)
        assert [name for name, _ in recorder.calls] == [fwd, bwd]
    for name, args in recorder.calls:
        params = cake_backend.parameters(name)
        assert len(args) == len(params) + 3, (name, params)
        named = dict(zip(params, args, strict=False))
        if name == "dw_reduce":
            assert args[-3:] == cake_jit.dw_reduce_grid()
            assert named["dw_rows"] is dw_rows and named["dw"] is dw and named["G"] == groups
            continue
        assert args[-3:] == (cake_jit.cluster_ctas(name) * groups, 1, 1)
        assert named["T"] == T and named["n"] == n
        assert named["w"] is w and named["p"] is p and named["r"] is r and named["d"] is d
        for j in range(MAX_VALUES):
            assert named[f"v{j}"] is values[j if j < n else 0], (name, j)
        if name.startswith("fwd_"):
            assert named["out"] is out and named["eps"] == 1e-5
        else:
            assert named["dout"] is dout
            if name == ROWS_RECORD:
                assert named["dw_rows"] is dw_rows and "dw" not in named and "zero_region" not in named
            else:
                assert named["dw"] is dw and named["zero_region"] is dw
            for j in range(MAX_VALUES):
                assert named[f"dv{j}"] is dv[j if j < n else 0], (name, j)


def _device_is(monkeypatch, arch: str, sms: int) -> None:
    """The backend sees CUDA device 0 as a device of ``arch`` with ``sms`` SMs (nothing is queried)."""
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: arch)
    monkeypatch.setattr(cake_backend, "sm_count", lambda index: sms)
    monkeypatch.setattr(cake_backend, "_resident", lambda name, index: cake_jit.resident_groups(name, arch, sms))


def test_workspace_and_retained_bytes(monkeypatch) -> None:
    """A backward of the atomic form (three to nine values in this version) allocates no workspace; one of the rows
    form (two values) one FP32 ``[7168]`` row per CTA of the grid of the rows backward (on B200 at ``T = 16380``: 296
    rows, two CTAs per SM); 0 for ``T = 0`` and for one value (no kernel).  The forward keeps ``p``, ``r``, ``d``:
    ``12 T n`` bytes."""
    _device_is(monkeypatch, "sm_103a", 152)
    for T in (0, 1, 16380):
        for n in (1, 2, 4, 5, 9):
            assert pkg.cake_attn_res_nondet_train_retained_bytes(T, n) == 12 * T * n
            rec = cake_jit.record("bwd", n, "sm_103a", 152)
            uses_rows = T and n > 1 and cake_backend.bwd_form(rec) in ("rows", "fold")
            rows = cake_jit.groups(rec, T, "sm_103a", 152) if uses_rows else 0
            assert pkg.cake_attn_res_nondet_train_workspace_bytes(T, n, "cuda:0") == 4 * HIDDEN * rows
    _device_is(monkeypatch, "sm_100a", 148)
    rows = {n: pkg.cake_attn_res_nondet_train_workspace_bytes(16380, n, "cuda:0") // (4 * HIDDEN) for n in range(1, 10)}
    assert rows == {1: 0, 2: 296, 3: 0, 4: 0, 5: 148, 6: 0, 7: 0, 8: 0, 9: 0}, rows
    for bad in ((-1, 2), (1, 0), (1, 10)):
        with pytest.raises(ValueError):
            pkg.cake_attn_res_nondet_train_retained_bytes(*bad)
        with pytest.raises(ValueError):
            pkg.cake_attn_res_nondet_train_workspace_bytes(*bad)
    with pytest.raises(ValueError, match="CUDA"):
        pkg.cake_attn_res_nondet_train_workspace_bytes(1, 2, "cpu")


def _one_value_operands(T: int = 5):
    """CPU operands of a backward of one value: ``dout`` holds -0, +-inf and NaN among random values."""
    gen = torch.Generator().manual_seed(5)
    dout = torch.randn(T, HIDDEN, generator=gen).bfloat16()
    dout[0, :4] = torch.tensor([-0.0, math.inf, -math.inf, math.nan]).bfloat16()
    values = [torch.randn(T, HIDDEN, generator=gen).bfloat16()]
    p, r, d = (torch.ones(T, 1) for _ in range(3))
    return dout, values, torch.randn(HIDDEN, generator=gen), p, r, d


def test_a_backward_of_one_value_launches_no_kernel(monkeypatch) -> None:
    """``n = 1``: ``p = 1``, so ``ds = 0``: the backward looks up and launches no Cake program; ``dv_0`` is ``dout``
    bit for bit (-0, infinities and NaN included) and ``dw`` is +0 in all 7168 columns.  It returns a new tensor, or
    ``dv[0]`` written in place when ``dv`` is given."""
    monkeypatch.setattr(cake_backend, "_entry", lambda name, arch: pytest.fail(f"Cake program {name} looked up"))
    _device_is(monkeypatch, "sm_100a", 148)
    dout, values, w, p, r, d = _one_value_operands()
    bits = dout.view(torch.int16).clone()
    dv, dw = cake_backend._launch_backward(dout, values, w, p, r, d, 5, None)
    assert len(dv) == 1 and dv[0] is not dout and dv[0].data_ptr() != dout.data_ptr()
    assert torch.equal(dv[0].view(torch.int16), bits)
    assert dw.dtype == torch.float32 and tuple(dw.shape) == (HIDDEN,)
    assert not dw.view(torch.int32).any()  # +0 everywhere, no -0
    given = [torch.full_like(dout, math.nan)]
    dv, dw = cake_backend._launch_backward(dout, values, w, p, r, d, 5, given)
    assert dv is given and torch.equal(given[0].view(torch.int16), bits) and not dw.view(torch.int32).any()
    assert torch.equal(dout.view(torch.int16), bits)  # dout untouched


def _with_record(monkeypatch, default: str, arch: str, name: str, rec: dict) -> None:
    """A record ``name`` (``rec``, served on ``arch`` alone) chosen for ``arch`` in place of ``default`` (registry
    patched)."""
    monkeypatch.setitem(cake_jit.MODULES, name, {**rec, "arches": [arch]})
    monkeypatch.setitem(cake_jit.CTAS_PER_SM, name, cake_jit.CTAS_PER_SM[default])
    monkeypatch.setitem(cake_jit.ARCH_RECORDS, default, {arch: name})


def _backward_operands(T: int, n: int):
    bf16 = dict(dtype=torch.bfloat16)
    values = [torch.zeros(T, HIDDEN, **bf16) for _ in range(n)]
    dout = torch.zeros(T, HIDDEN, **bf16)
    p, r, d = (torch.zeros(T, n) for _ in range(3))
    return dout, values, torch.zeros(HIDDEN), p, r, d


def test_a_rows_or_fold_backward_chosen_for_a_device_sums_in_a_fixed_order(monkeypatch) -> None:
    """A ``bwd`` record of the rows form chosen for a device at a bound above two (the deterministic package's form,
    its plan read off the record) runs with ``dw_reduce`` and the workspace of its rows; one of the fold form runs
    alone, with the device's and stream's sync words, and the workspace of its rows; another architecture keeps the
    atomic backward and no workspace."""
    recorder = _Recorder()
    monkeypatch.setattr(cake_backend, "_entry", recorder.entry)
    sync = torch.zeros(cake_jit.FOLD_SYNC_WORDS, dtype=torch.int32)
    monkeypatch.setattr(cake_backend, "_sync_words", lambda index: sync)
    rows = {**cake_jit.MODULES[ROWS_RECORD], "launch": cake_jit.MODULES["bwd_n5"]["launch"]}
    _with_record(monkeypatch, "bwd_n5", "sm_107a", "bwd_n5_rowstest", rows)
    plan = [list(slot) for slot in rows["arg_plan"]]
    at = plan.index(["buffer", "dw_rows"])
    fold = {**rows, "arg_plan": [*plan[:at], ["buffer", "dw"], plan[at], ["buffer", "sync"], *plan[at + 1 :]]}
    _with_record(monkeypatch, "bwd_n3", "sm_103a", "bwd_n3_foldtest", fold)
    assert cake_backend.bwd_form("bwd_n5_rowstest") == "rows" and cake_backend.bwd_form("bwd_n3_foldtest") == "fold"
    T = 300
    _device_is(monkeypatch, "sm_107a", 212)
    dv, dw = cake_backend._launch_backward(*_backward_operands(T, 5), T, None)
    assert [name for name, _ in recorder.calls] == ["bwd_n5_rowstest", cake_jit.record("dw_reduce", 5, "sm_107a", 212)]
    named = dict(zip(cake_backend.parameters("bwd_n5_rowstest"), recorder.calls[0][1], strict=False))
    assert tuple(named["dw_rows"].shape) == (212, HIDDEN) and "zero_region" not in named
    assert recorder.calls[1][1][1] is dw and recorder.calls[1][1][2] == 212
    assert pkg.cake_attn_res_nondet_train_workspace_bytes(T, 5, "cuda:0") == 4 * HIDDEN * 212
    assert pkg.cake_attn_res_nondet_train_workspace_bytes(T, 6, "cuda:0") == 0
    recorder.calls.clear()
    _device_is(monkeypatch, "sm_103a", 152)
    dv, dw = cake_backend._launch_backward(*_backward_operands(T, 3), T, None)
    assert [name for name, _ in recorder.calls] == ["bwd_n3_foldtest"]
    named = dict(zip(cake_backend.parameters("bwd_n3_foldtest"), recorder.calls[0][1], strict=False))
    assert named["dw"] is dw and named["sync"] is sync and tuple(named["dw_rows"].shape) == (152, HIDDEN)
    assert pkg.cake_attn_res_nondet_train_workspace_bytes(T, 3, "cuda:0") == 4 * HIDDEN * 152
    assert pkg.cake_attn_res_nondet_train_workspace_bytes(T, 5, "cuda:0") == 0
    recorder.calls.clear()
    cake_backend._launch_backward(*_backward_operands(T, 5), T, None)
    assert [name for name, _ in recorder.calls] == ["bwd_n5"]
    with pytest.raises(ValueError, match="the rows form, not of the atomic form"):
        cake_backend.launch_bwd(
            "bwd_n5_rowstest", dout=dw, values=[dw], w=dw, p=dw, r=dw, d=dw, dv=[dw], dw=dw, groups=1
        )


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


def test_ctas_per_sm_is_the_launch_bound_of_each_program() -> None:
    """``CTAS_PER_SM`` (the key of the resident-cluster table) is the launch bound each rendered ``fwd`` / ``bwd``
    program is compiled with (``LAUNCH_MIN_BLOCKS`` of its device source)."""
    _manifest_or_skip()
    for name in PERSISTENT_RECORDS:
        source = (PACKAGE_DIR / "csrc" / f"{cake_jit.MODULES[name]['library']}_kernel.cu").read_text()
        bounds = set(re.findall(r"^#define LAUNCH_MIN_BLOCKS (\d+)$", source, flags=re.MULTILINE))
        assert bounds == {str(cake_jit.CTAS_PER_SM[name])}, (name, bounds)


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
            # Resolved on both sides: an install under a symlinked directory names the same file twice.
            assert cake_build.prebuilt_path(library).resolve() == (PACKAGE_DIR / "aot" / f"{library}.so").resolve()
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
    for name in [name for name, rec in cake_jit.MODULES.items() if arch in rec["arches"]]:
        assert callable(cake_backend.load(name, arch).run), name


def test_the_grid_never_exceeds_the_resident_clusters(device) -> None:
    """On this GPU, the grid of every ``fwd`` / ``bwd`` program at a large token count is at most the clusters the
    driver's ``cuOccupancyMaxActiveClusters`` reports for the loaded program (for ``fwd_n5`` .. ``fwd_n9`` and every
    ``bwd``, which launch without a cluster, a cluster of one CTA), and so is the measured table entry of this device,
    when it has one: the entry holds the least count measured over the boards of its SM count, which can differ by a
    cluster (two R200 boards of 208 SMs hold 153 and 154 clusters at 3 CTAs per SM).  The grid of a four-CTA program is
    that entry, or the program's cap (``cake_jit.GROUP_CAPS``) when the device has one for it; the grid of a one-CTA
    program is CTAs per SM * SMs.  Skipped only when the query cannot run on this host (no ``cuobjdump``, no driver
    library); a query that fails for one program fails the test."""
    why = unreachable()
    if why is not None:
        pytest.skip(f"the occupancy query is not reachable: {why}")
    index = device.index
    arch = cake_backend.device_arch(index)
    sms = cake_backend.sm_count(index)
    cake_build = cake_package(PACKAGE, "cake_build")
    problems = []
    for name in PERSISTENT_RECORDS:
        if arch not in cake_jit.MODULES[name]["arches"]:
            continue
        cake_backend.load(name, arch)
        library = cake_build.library_path(cake_backend.library_name(name, arch))
        found, why = max_active_clusters(library, cake_jit.MODULES[name], index)
        grid = cake_backend._groups(name, 2**31 - 1, index)
        ctas = cake_jit.cluster_ctas(name)
        per_sm = cake_jit.CTAS_PER_SM[name]
        table = None if ctas == 1 else cake_jit.RESIDENT_GROUPS.get((arch, sms), {}).get(per_sm)
        cap = cake_jit.GROUP_CAPS.get((arch, sms), {}).get(name)
        print(
            f"OCCUPANCY nondet {arch} sms={sms} {name} cluster={ctas} driver={found} grid_groups={grid} table={table} "
            f"cap={cap} ctas_per_sm={per_sm} ({why})"
        )
        if found is None:
            problems.append(f"{name}: {why}")
            continue
        if grid > found:
            problems.append(f"{name}: grid {grid} groups > {found} resident")
        if ctas == 1 and grid != min(per_sm * sms, cap or per_sm * sms):
            problems.append(f"{name}: grid {grid} groups != CTAs per SM {per_sm} * {sms} SMs")
        if table is not None and table > found:
            problems.append(f"{name}: measured table {table} > driver {found}")
        if table is not None and grid != min(table, cap or table):
            problems.append(f"{name}: grid {grid} groups != table {table} capped at {cap}")
    assert not problems, problems


# (n, T, data, weights): every value count 1 to 9 (every program); one token, a few, past one wave of groups.
CASES = (
    (1, 7, "scaled", "small"),
    (2, 1, "scaled", "small"),
    (2, 129, "peaked", "normproj"),
    (3, 1025, "zero_rows", "small"),
    (4, 33, "scaled", "normproj"),
    (5, 129, "scaled", "normproj"),
    (5, 1025, "peaked", "small"),
    (6, 257, "zero_rows", "small"),
    (7, 129, "scaled", "small"),
    (7, 1025, "peaked", "normproj"),
    (8, 7, "zero_rows", "normproj"),
    (8, 1025, "scaled", "small"),
    (9, 129, "zero_rows", "small"),
    (9, 1025, "scaled", "small"),
)
CASE_IDS = [f"n{n}-T{T}-{data}-{w}" for n, T, data, w in CASES]


def _record_failures(judge, failures, record_property) -> None:
    judge.record(record_property)
    assert not failures, failures


def _forward_state(ns, device):
    """The forward record launched directly into NaN-filled outputs: ``(out, p, r, d)``."""
    T, n = ns.T, ns.n
    out = torch.full((T, HIDDEN), math.nan, dtype=torch.bfloat16, device=device)
    p, r, d = (torch.full((T, n), math.nan, device=device) for _ in range(3))
    arch = cake_backend.device_arch(device.index)
    name = cake_backend.stage_record("fwd", n, device.index)
    groups = cake_jit.groups(name, T, arch, cake_backend.sm_count(device.index))
    cake_backend.launch_fwd(name, values=ns.values, w=ns.w, out=out, p=p, r=r, d=d, eps=1e-5, groups=groups)
    return out, p, r, d


@pytest.mark.parametrize(("n", "T", "data", "weights"), CASES, ids=CASE_IDS)
def test_the_forward_record_matches_the_reference(n, T, data, weights, device, record_property) -> None:
    """The forward record launched directly writes every element of NaN-filled ``out``, ``p``, ``r`` and ``d`` and
    meets the tier for each."""

    def run(ns):
        out, p, r, d = _forward_state(ns, device)
        torch.cuda.synchronize(device)
        return {"out": out, "p": p, "r": r, "d": d}

    def make(seed):
        return make_inputs(T, n, seed=seed, device=device, data=data, weights=weights)

    _record_failures(*judge_draws(run, make, seed=11 + T + 100 * n), record_property)


@pytest.mark.parametrize(("n", "T", "data", "weights"), CASES, ids=CASE_IDS)
def test_the_backward_matches_the_reference(n, T, data, weights, device, record_property) -> None:
    """The explicit backward (``bwd``, whose binding zeroes ``dw``) from the kernel's own forward state, with
    NaN-filled ``dv_j``, meets the tier for every ``dv_j`` and ``dw``."""

    def run(ns):
        _, p, r, d = _forward_state(ns, device)
        dv = [torch.full((T, HIDDEN), math.nan, dtype=torch.bfloat16, device=device) for _ in range(n)]
        got_dv, dw = cake_backend.cake_attn_res_nondet_train_backward(ns.dout, ns.values, ns.w, p, r, d, dv=dv)
        torch.cuda.synchronize(device)
        assert all(a is b for a, b in zip(got_dv, dv, strict=True))
        return {**{f"dv{j}": g for j, g in enumerate(got_dv)}, "dw": dw}

    def make(seed):
        return make_inputs(T, n, seed=seed, device=device, data=data, weights=weights)

    _record_failures(*judge_draws(run, make, seed=23 + T + 100 * n), record_property)


# The cases of three or more values (the atomic backwards) and of one or two (the rows backward and dw_reduce).
ATOMIC_CASES = tuple(case for case in CASES if case[0] > 2)
ROWS_CASES = tuple(case for case in CASES if case[0] <= 2)
ATOMIC_IDS = [f"n{n}-T{T}-{data}-{w}" for n, T, data, w in ATOMIC_CASES]
ROWS_IDS = [f"n{n}-T{T}-{data}-{w}" for n, T, data, w in ROWS_CASES]


@pytest.mark.parametrize(("n", "T", "data", "weights"), ATOMIC_CASES, ids=ATOMIC_IDS)
def test_the_backward_record_zeroes_dw(n, T, data, weights, device, record_property) -> None:
    """The atomic backward record launched directly into NaN-filled ``dv_j`` and a NaN-filled ``dw`` (the binding
    zeroes ``dw``, its ``zero_region``, right before the launch) from the kernel's own forward state meets the tier for
    every ``dv_j`` and ``dw``."""
    arch = cake_backend.device_arch(device.index)
    name = cake_backend.stage_record("bwd", n, device.index)
    if cake_backend.bwd_form(name) != "atomic":
        pytest.skip(f"{name}, the backward of {n} values on {arch}, is of the {cake_backend.bwd_form(name)} form")
    groups = cake_jit.groups(name, T, arch, cake_backend.sm_count(device.index))

    def run(ns):
        _, p, r, d = _forward_state(ns, device)
        dv = [torch.full((T, HIDDEN), math.nan, dtype=torch.bfloat16, device=device) for _ in range(n)]
        dw = torch.full((HIDDEN,), math.nan, device=device)
        cake_backend.launch_bwd(
            name, dout=ns.dout, values=ns.values, w=ns.w, p=p, r=r, d=d, dv=dv, dw=dw, groups=groups
        )
        torch.cuda.synchronize(device)
        return {**{f"dv{j}": g for j, g in enumerate(dv)}, "dw": dw}

    def make(seed):
        return make_inputs(T, n, seed=seed, device=device, data=data, weights=weights)

    _record_failures(*judge_draws(run, make, seed=29 + T + 100 * n), record_property)


@pytest.mark.parametrize(("n", "T", "data", "weights"), ROWS_CASES, ids=ROWS_IDS)
def test_the_rows_backward_and_dw_reduce_write_every_row(n, T, data, weights, device, record_property) -> None:
    """The rows backward record (one or two values) launched directly into NaN-filled ``dv_j`` and NaN-filled rows of
    ``dw`` partial sums, every row of the grid written, then ``dw_reduce`` into a NaN-filled ``dw``, from the kernel's
    own forward state, meets the tier for every ``dv_j`` and ``dw``."""
    arch = cake_backend.device_arch(device.index)
    name = cake_backend.stage_record("bwd", n, device.index)
    if cake_backend.bwd_form(name) != "rows":
        pytest.skip(f"{name}, the backward of {n} values on {arch}, is of the {cake_backend.bwd_form(name)} form")
    groups = cake_jit.groups(name, T, arch, cake_backend.sm_count(device.index))

    def run(ns):
        _, p, r, d = _forward_state(ns, device)
        dv = [torch.full((T, HIDDEN), math.nan, dtype=torch.bfloat16, device=device) for _ in range(n)]
        rows = torch.full((groups, HIDDEN), math.nan, device=device)
        dw = torch.full((HIDDEN,), math.nan, device=device)
        cake_backend.launch_bwd_rows(
            name, dout=ns.dout, values=ns.values, w=ns.w, p=p, r=r, d=d, dv=dv, dw_rows=rows, groups=groups
        )
        cake_backend.launch_dw_reduce(cake_backend.stage_record("dw_reduce", n, device.index), dw_rows=rows, dw=dw)
        torch.cuda.synchronize(device)
        assert not rows.isnan().any()
        return {**{f"dv{j}": g for j, g in enumerate(dv)}, "dw": dw}

    def make(seed):
        return make_inputs(T, n, seed=seed, device=device, data=data, weights=weights)

    _record_failures(*judge_draws(run, make, seed=31 + T + 100 * n), record_property)
