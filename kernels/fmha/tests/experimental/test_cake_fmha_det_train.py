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

Backend suite of the Cake deterministic (``det``) dense multi-head attention backward package
(``cake_pplx._backends.cake_fmha_det_train``, the backend of ``cake_pplx.cake_fmha_det_train``): head dimension 64 or
128, any head count, query and key lengths multiples of 128, causal (top-left, ``Sq == Skv``) or not, on SM100, SM103
and SM107.  The package promises bits: for the same inputs, shape, mask and scale on one GPU architecture and build,
``dq``, ``dk`` and ``dv`` are bitwise identical from run to run, on every route and every workspace path.

Without a device: the registry (the deterministic records of the preprocess and the two main kernels, their argument
plans with the turn words, the work ticket and the ticket sections; the postprocess and one-launch records of the
non-deterministic package), the routing table and its host sequences, the route of a call (on ``sm_100a``
``variant`` and ``fused_record`` are the non-deterministic package's without its split route; on ``sm_103a`` and
``sm_107a`` they give each call of a list measured on GB300 and on VR200 its measured route; a call that both packages
route to a one-launch record takes the same record in both), the release bands of the
1-CTA main kernel by value and at their edges, the ticket sections (``det_sections``), the workspace sizes, the stage
launchers' positional launch of every record (the FFI arguments and grid), the build manifest, and no environment read.

On SM100 / SM103 / SM107: the backward judged against the naive BF16 tier (``tests/cake_naive.py``) on the cases of
every variant and of the one-launch route, and on the shipped route of calls that take the longest-walk-first records
on ``sm_103a`` (their bits also the same over twenty calls; two of them with the same plan and bits whatever SM count
the backend reads); the bits of every route the same over twenty calls in one process and in a
second process, through the host sequence, ``run_with_workspace`` and the stage launchers, on a side stream, in a
CUDA-graph replay, under ``torch.use_deterministic_algorithms(True)``, with the caching allocator's blocks poisoned,
with one caller-owned turn workspace reused (it reads 0 after every call), and while another stream keeps the GPU
busy; calls with more (head, batch) pairs or key blocks than SMs finish within a process timeout.

The suite names its package once, through the shared alias helper, and imports nothing else from ``cake_pplx``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.cake.test_helpers.cake_fmha_naive import (
    Case,
    assert_backward_contract,
    judge_draws,
    judged_backward,
    make_inputs,
)
from tests.cake.test_helpers.cake_package import cake_package

pkg = cake_package("cake.cake_fmha_det_train")
cake_backend = cake_package("cake.cake_fmha_det_train", "cake_backend")
cake_jit = cake_package("cake.cake_fmha_det_train", "cake_jit")
nondet_jit = cake_package("cake.cake_fmha_nondet_train", "cake_jit")

PACKAGE_DIR = Path(cake_jit.__file__).resolve().parent
PACKAGE_IMPORT = cake_jit.PACKAGE
ARCHES = ("sm_100a", "sm_103a", "sm_107a")
STAGES = ("bwd_pre", "bwd_main", "bwd_post", "bwd_fused")
HEAD_DIMS = (128, 64)
# The architectures whose route tables are the non-deterministic package's without its split route.
NONDET_TABLE_ARCHES = ("sm_100a",)
# The SM count of GB300, the device of the ``sm_103a`` measurements.
GB300_SMS = 152
# The SM count of VR200, the device of the ``sm_107a`` measurements.
VR200_SMS = 212
# (head dim, causal, pair) of every variant of RECORD_OF, in its order.
VARIANTS = (
    (128, False, False),
    (128, True, False),
    (64, False, False),
    (64, True, False),
    (128, False, True),
    (128, True, True),
)
VARIANT_IDS = ["d128", "d128_causal", "d64", "d64_causal", "d128_pair", "d128_pair_causal"]
PAIR_MAINS = ("bwd_main_2cta", "bwd_main_2cta_causal")
ONE_CTA_MAINS = ("bwd_main", "bwd_main_causal", "bwd_main_hd64", "bwd_main_hd64_causal")
# The 1-CTA main records' delayed turn-release forms, and their RECORD_OF keys.
DELAYED_MAINS = tuple(f"{name}_delayed" for name in ONE_CTA_MAINS)
DELAYED_VARIANTS = tuple((*variant, "delayed") for variant in VARIANTS if not variant[2])
VERBATIM = (
    "bwd_post",
    "bwd_post_hd64",
    "bwd_post_pair",
    "bwd_fused",
    "bwd_fused_hd64",
    "bwd_fused_causal",
    "bwd_fused_hd64_causal",
    "bwd_fused_lpt",
    "bwd_fused_hd64_k3v2_lpt",
    "bwd_fused_causal_lpt",
    "bwd_fused_hd64_causal_lpt",
)
# The kernel parameters of the deterministic records, in order (before the grid).
PRE_PLAN = ("O", "dO", "LSE", "LSE_log2", "dPsum", "dQ_accum", "dQ_turn", "dQ_ticket", "seqlen_q", "num_heads")
MAIN_PLAN = (
    "dQ_accum",
    "dQ_turn",
    "dQ_ticket",
    "LSE_log2_gmem",
    "dPsum_gmem",
    "dK_gmem",
    "dV_gmem",
    "Q",
    "K",
    "V",
    "dO",
    "dK",
    "dV",
    "seqlen_q",
    "seqlen_kv",
    "softmax_scale",
    "softmax_scale_log2",
    "num_m_blocks",
    "num_heads",
    "det_wide_heads",
    "det_wide_width",
    "det_width",
)
# The bytes of a head's Q, dO and dQ accumulator rows one L2 section keeps (the kernels' rule).
SECTION_BYTES = 50 * 2**20
REPEATS = 20


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    capability = torch.cuda.get_device_capability(0)
    if cake_backend.arch_for_capability(capability) is None:
        pytest.skip(f"the package ships {ARCHES}; this device is {capability}")
    if not (PACKAGE_DIR / "build.json").is_file():
        pytest.skip("the package has no build.json yet (not exported)")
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
        pytest.skip("the package has no build.json yet (not exported)")
    return json.loads(path.read_text())


def _plan(name: str) -> tuple[str, ...]:
    return tuple(key for kind, key in cake_jit.MODULES[name]["arg_plan"] if kind != "grid")


# ----------------------------------------------------------------------------------------------------------------
# Registry and routes (no device)


@pytest.mark.cpu_only
def test_registry_records_are_well_formed() -> None:
    """Every record serves one stage on the three architectures with a plain launch; the deterministic records take
    the turn words, the work ticket and (the main kernels) the ticket sections, then the key-block count (1-CTA) or the
    pair count (2-CTA, clusters of two CTAs); the postprocess and one-launch records are the non-deterministic
    package's records."""
    assert set(cake_jit.MODULES) == {name for name in nondet_jit.MODULES if "qsplit" not in name} | set(DELAYED_MAINS)
    for name, rec in cake_jit.MODULES.items():
        assert rec["stage"] in STAGES, name
        assert name == rec["stage"] or name.startswith(rec["stage"] + "_"), name
        assert tuple(rec["arches"]) == ARCHES, name
        assert rec["ffi_entry"] == "run", name
        assert rec["launch"]["cooperative"] is False and rec["launch"]["use_pdl"] is False, name
        assert [kind for kind, _ in rec["arg_plan"]][-3:] == ["grid", "grid", "grid"], name
        assert rec["library"].startswith(cake_jit.LIBRARY_PREFIX + "_"), name
        assert rec["kernel_symbol"] == "kernel_" + rec["library"], name
    for name in ("bwd_pre", "bwd_pre_hd64"):
        assert _plan(name) == PRE_PLAN, name
    for name in (*ONE_CTA_MAINS, *DELAYED_MAINS):
        assert _plan(name) == (*MAIN_PLAN, "det_kv_blocks"), name
        assert tuple(cake_jit.MODULES[name]["launch"]["cluster"]) == (1, 1, 1), name
    for name in PAIR_MAINS:
        assert _plan(name) == (*MAIN_PLAN, "det_pairs"), name
        assert tuple(cake_jit.MODULES[name]["launch"]["cluster"]) == (2, 1, 1), name
    for name in VERBATIM:
        mine, theirs = cake_jit.MODULES[name], nondet_jit.MODULES[name]
        assert mine["library"][-20:] == theirs["library"][-20:], name
        assert mine["arg_plan"] == theirs["arg_plan"] and mine["launch"] == theirs["launch"], name


@pytest.mark.cpu_only
def test_routing_table_names_three_records_per_variant() -> None:
    """``RECORD_OF`` holds the six variants of the non-deterministic package without its split variants, then the
    delayed release form of each 1-CTA variant; a 2-CTA main stage goes with the pair-row postprocess and no other;
    each host sequence runs its variant's records; no variant names a one-launch record."""
    assert list(cake_jit.RECORD_OF) == [*VARIANTS, *DELAYED_VARIANTS]
    assert cake_jit.DELAYED == {(D, causal) for D, causal, _, _ in DELAYED_VARIANTS}
    for key, (pre, main, post) in cake_jit.RECORD_OF.items():
        stages = tuple(cake_jit.MODULES[name]["stage"] for name in (pre, main, post))
        assert stages == ("bwd_pre", "bwd_main", "bwd_post"), key
        assert (main in PAIR_MAINS) == (post == "bwd_post_pair"), key
        if len(key) == 4:
            # the immediate variant's records with the main record's delayed form
            immediate = cake_jit.RECORD_OF[key[:3]]
            assert (pre, main, post) == (immediate[0], f"{immediate[1]}_delayed", immediate[2]), key
        else:
            assert (pre, main, post) == nondet_jit.RECORD_OF[key], key
    assert set(cake_jit.SEQUENCES) == set(cake_jit.RECORD_OF)
    for key, seq in cake_jit.SEQUENCES.items():
        assert tuple(seq["records"]) == tuple(cake_jit.RECORD_OF[key]), key
        assert tuple(seq["arches"]) == ARCHES, key
    assert cake_jit.FUSED_OF == nondet_jit.FUSED_OF
    assert cake_jit.FUSED_LPT_OF == nondet_jit.FUSED_LPT_OF
    used = {name for records in cake_jit.RECORD_OF.values() for name in records}
    used |= set(cake_jit.FUSED_OF.values()) | set(cake_jit.FUSED_LPT_OF.values())
    assert used == set(cake_jit.MODULES)


def _calls():
    """A grid of calls over the route tables' bounds: (B, H, Sq, Skv) at both masks and head dimensions."""
    lengths = (128, 256, 384, 512, 1024, 2048, 3072, 4096, 7936, 8192, 16384)
    for B, H in ((1, 1), (1, 2), (1, 4), (1, 8), (2, 4), (1, 16), (1, 32), (4, 32), (1, 64), (1, 128), (2, 128)):
        for Sq in lengths:
            for Skv in lengths:
                if 2 * Sq < Skv or Sq > 4 * Skv:
                    continue
                yield B, H, Sq, Skv


# Calls measured on GB300 (152 SMs) whose measured route is the route of the ``sm_103a`` tables, inside the ``sm_103a``
# regions and release bands and next to some of their bounds: (B, H, Sq, Skv, D, causal, route), the route one of
# ``fused`` (the one-launch route), ``pair``, ``1cta`` (the 1-CTA immediate form) and ``delayed`` (the 1-CTA delayed
# form).
SM103A_ROUTES: tuple[tuple[int, int, int, int, int, bool, str], ...] = (
    (1, 1, 128, 256, 128, False, "fused"),
    (1, 1, 128, 1024, 128, False, "fused"),
    (1, 1, 128, 1152, 128, False, "fused"),
    (1, 1, 128, 4096, 128, False, "fused"),
    (1, 1, 128, 8448, 128, False, "fused"),
    (1, 1, 128, 8576, 128, False, "fused"),
    (1, 1, 128, 16512, 128, False, "fused"),
    (1, 1, 768, 768, 128, False, "fused"),
    (1, 1, 1024, 128, 128, False, "fused"),
    (1, 1, 1024, 1024, 128, False, "fused"),
    (1, 1, 1024, 1152, 128, False, "fused"),
    (1, 1, 1152, 128, 128, False, "fused"),
    (1, 1, 1152, 1024, 128, False, "fused"),
    (1, 1, 1792, 1792, 128, False, "fused"),
    (1, 1, 2048, 2048, 128, False, "fused"),
    (1, 1, 2048, 4096, 128, False, "fused"),
    (1, 1, 16384, 128, 128, False, "fused"),
    (1, 1, 16384, 256, 128, False, "fused"),
    (1, 1, 16384, 8448, 128, False, "fused"),
    (1, 1, 16384, 8576, 128, False, "fused"),
    (1, 1, 16384, 16384, 128, False, "fused"),
    (1, 1, 16384, 16512, 128, False, "fused"),
    (1, 1, 16512, 128, 128, False, "fused"),
    (1, 1, 16512, 8448, 128, False, "fused"),
    (1, 1, 16512, 16384, 128, False, "fused"),
    (1, 2, 128, 3840, 128, False, "fused"),
    (1, 2, 128, 4096, 128, False, "fused"),
    (1, 2, 1920, 4096, 128, False, "fused"),
    (1, 2, 2048, 3840, 128, False, "fused"),
    (1, 2, 2048, 4096, 128, False, "fused"),
    (1, 2, 2048, 8192, 128, False, "fused"),
    (1, 2, 2048, 8448, 128, False, "fused"),
    (1, 2, 8192, 8448, 128, False, "fused"),
    (1, 2, 16384, 128, 128, False, "fused"),
    (1, 3, 16384, 128, 128, False, "fused"),
    (1, 33, 1024, 1024, 128, False, "fused"),
    (1, 58, 128, 1024, 128, False, "fused"),
    (1, 58, 1024, 128, 128, False, "fused"),
    (1, 128, 128, 128, 128, False, "fused"),
    (2, 72, 128, 128, 128, False, "fused"),
    (2, 96, 128, 128, 128, False, "fused"),
    (2, 97, 128, 128, 128, False, "fused"),
    (3, 43, 128, 128, 128, False, "fused"),
    (3, 88, 128, 128, 128, False, "fused"),
    (5, 29, 128, 128, 128, False, "fused"),
    (1, 1, 128, 128, 128, True, "fused"),
    (1, 1, 256, 256, 128, True, "fused"),
    (1, 1, 384, 384, 128, True, "fused"),
    (1, 1, 2048, 2048, 128, True, "fused"),
    (1, 1, 2176, 2176, 128, True, "fused"),
    (1, 1, 3840, 3840, 128, True, "fused"),
    (1, 1, 4096, 4096, 128, True, "fused"),
    (1, 1, 16256, 16256, 128, True, "fused"),
    (1, 1, 16384, 16384, 128, True, "fused"),
    (1, 1, 16512, 16512, 128, True, "fused"),
    (1, 2, 16384, 16384, 128, True, "fused"),
    (1, 17, 2048, 2048, 128, True, "fused"),
    (2, 65, 128, 128, 128, True, "fused"),
    (3, 43, 128, 128, 128, True, "fused"),
    (3, 91, 128, 128, 128, True, "fused"),
    (4, 68, 128, 128, 128, True, "fused"),
    (4, 114, 128, 128, 128, True, "fused"),
    (8, 76, 256, 256, 128, True, "fused"),
    (8, 152, 128, 128, 128, True, "fused"),
    (1, 1, 128, 4096, 64, False, "fused"),
    (1, 1, 128, 4224, 64, False, "fused"),
    (1, 1, 128, 16512, 64, False, "fused"),
    (1, 1, 4096, 128, 64, False, "fused"),
    (1, 1, 4096, 4096, 64, False, "fused"),
    (1, 1, 4096, 4224, 64, False, "fused"),
    (1, 1, 4224, 128, 64, False, "fused"),
    (1, 1, 4224, 4096, 64, False, "fused"),
    (1, 1, 16512, 128, 64, False, "fused"),
    (1, 1, 16512, 16512, 64, False, "fused"),
    (1, 8, 4096, 4096, 64, False, "fused"),
    (1, 16, 128, 4096, 64, False, "fused"),
    (1, 16, 4096, 128, 64, False, "fused"),
    (2, 65, 128, 128, 64, False, "fused"),
    (3, 43, 128, 128, 64, False, "fused"),
    (3, 88, 128, 128, 64, False, "fused"),
    (1, 1, 16512, 16512, 64, True, "fused"),
    (1, 2, 16512, 16512, 64, True, "fused"),
    (1, 128, 256, 256, 64, True, "fused"),
    (3, 128, 128, 128, 64, True, "fused"),
    (1, 2, 16384, 8448, 128, False, "pair"),
    (1, 2, 16384, 16384, 128, False, "pair"),
    (1, 34, 16384, 16384, 128, False, "pair"),
    (1, 64, 1792, 1792, 128, False, "pair"),
    (1, 64, 2048, 1024, 128, False, "pair"),
    (1, 64, 3584, 1792, 128, False, "pair"),
    (1, 128, 1024, 1024, 128, False, "pair"),
    (1, 128, 1792, 1792, 128, False, "pair"),
    (1, 128, 2048, 1024, 128, False, "pair"),
    (1, 128, 3584, 1792, 128, False, "pair"),
    (2, 128, 2048, 2048, 128, False, "pair"),
    (2, 128, 2048, 4096, 128, False, "pair"),
    (2, 128, 2048, 8192, 128, False, "pair"),
    (2, 128, 8192, 8448, 128, False, "pair"),
    (2, 128, 8192, 16384, 128, False, "pair"),
    (2, 128, 16384, 16384, 128, False, "pair"),
    (3, 85, 16384, 16384, 128, False, "pair"),
    (1, 3, 16384, 16384, 128, True, "pair"),
    (2, 128, 4096, 4096, 128, True, "pair"),
    (2, 128, 16384, 16384, 128, True, "pair"),
    (4, 114, 128, 128, 128, False, "1cta"),
    (1, 2, 16512, 16512, 64, False, "1cta"),
    (1, 9, 4096, 4096, 64, False, "1cta"),
    (8, 76, 128, 128, 64, False, "1cta"),
    (1, 192, 1024, 1024, 128, False, "delayed"),
    (2, 127, 1024, 1024, 128, False, "delayed"),
    (2, 128, 1024, 1024, 128, False, "delayed"),
    (3, 51, 384, 384, 128, False, "delayed"),
    (4, 32, 8320, 8320, 128, False, "delayed"),
    (1, 32, 8320, 8320, 128, True, "delayed"),
    (8, 32, 8192, 8192, 64, False, "delayed"),
    (8, 32, 8192, 8192, 64, True, "delayed"),
)

# Calls measured on VR200 (212 SMs) whose latest measured route is the route of the ``sm_107a`` tables, inside the
# ``sm_107a`` regions and release bands and next to some of their bounds: (B, H, Sq, Skv, D, causal, route), the route
# one of ``fused``, ``pair``, ``1cta`` and ``delayed`` (as for ``SM103A_ROUTES``).
SM107A_ROUTES: tuple[tuple[int, int, int, int, int, bool, str], ...] = (
    (1, 1, 128, 128, 128, False, "fused"),
    (1, 1, 128, 2048, 128, False, "fused"),
    (1, 1, 128, 2176, 128, False, "fused"),
    (1, 1, 128, 4096, 128, False, "fused"),
    (1, 1, 128, 8192, 128, False, "fused"),
    (1, 1, 128, 8320, 128, False, "fused"),
    (1, 1, 128, 16384, 128, False, "fused"),
    (1, 1, 1792, 1792, 128, False, "fused"),
    (1, 1, 2048, 128, 128, False, "fused"),
    (1, 1, 2048, 2048, 128, False, "fused"),
    (1, 1, 2048, 2176, 128, False, "fused"),
    (1, 1, 2048, 4096, 128, False, "fused"),
    (1, 1, 2176, 128, 128, False, "fused"),
    (1, 1, 2176, 2048, 128, False, "fused"),
    (1, 1, 4096, 128, 128, False, "fused"),
    (1, 1, 4096, 4096, 128, False, "fused"),
    (1, 1, 4096, 4224, 128, False, "fused"),
    (1, 1, 4224, 128, 128, False, "fused"),
    (1, 1, 4224, 4096, 128, False, "fused"),
    (1, 1, 8192, 128, 128, False, "fused"),
    (1, 1, 8192, 8192, 128, False, "fused"),
    (1, 1, 8192, 8320, 128, False, "fused"),
    (1, 1, 8320, 128, 128, False, "fused"),
    (1, 1, 8320, 8192, 128, False, "fused"),
    (1, 1, 16384, 128, 128, False, "fused"),
    (1, 1, 16384, 16384, 128, False, "fused"),
    (1, 2, 128, 3840, 128, False, "fused"),
    (1, 2, 128, 4096, 128, False, "fused"),
    (1, 2, 128, 16384, 128, False, "fused"),
    (1, 2, 1920, 4096, 128, False, "fused"),
    (1, 2, 2048, 3840, 128, False, "fused"),
    (1, 2, 2048, 4096, 128, False, "fused"),
    (1, 2, 2048, 8192, 128, False, "fused"),
    (1, 2, 2048, 8448, 128, False, "fused"),
    (1, 2, 8192, 8448, 128, False, "fused"),
    (1, 2, 8192, 16384, 128, False, "fused"),
    (1, 3, 128, 16384, 128, False, "fused"),
    (1, 3, 16384, 128, 128, False, "fused"),
    (1, 4, 8192, 8192, 128, False, "fused"),
    (1, 7, 8192, 128, 128, False, "fused"),
    (1, 12, 4096, 4096, 128, False, "fused"),
    (1, 13, 4096, 4096, 128, False, "fused"),
    (1, 23, 4096, 128, 128, False, "fused"),
    (1, 24, 4096, 128, 128, False, "fused"),
    (1, 25, 4096, 128, 128, False, "fused"),
    (1, 32, 2048, 2048, 128, False, "fused"),
    (1, 45, 128, 2048, 128, False, "fused"),
    (1, 46, 128, 2048, 128, False, "fused"),
    (1, 48, 128, 2048, 128, False, "fused"),
    (1, 49, 128, 2048, 128, False, "fused"),
    (1, 60, 128, 2048, 128, False, "fused"),
    (1, 60, 2048, 128, 128, False, "fused"),
    (2, 120, 128, 128, 128, False, "fused"),
    (2, 121, 128, 128, 128, False, "fused"),
    (2, 128, 128, 128, 128, False, "fused"),
    (3, 86, 128, 128, 128, False, "fused"),
    (3, 128, 128, 128, 128, False, "fused"),
    (4, 104, 128, 128, 128, False, "fused"),
    (4, 105, 128, 128, 128, False, "fused"),
    (4, 128, 128, 128, 128, False, "fused"),
    (5, 77, 128, 128, 128, False, "fused"),
    (1, 1, 128, 128, 128, True, "fused"),
    (1, 1, 1792, 1792, 128, True, "fused"),
    (1, 1, 2048, 2048, 128, True, "fused"),
    (1, 1, 2176, 2176, 128, True, "fused"),
    (1, 1, 4096, 4096, 128, True, "fused"),
    (1, 1, 4224, 4224, 128, True, "fused"),
    (1, 1, 16384, 16384, 128, True, "fused"),
    (1, 8, 4096, 4096, 128, True, "fused"),
    (1, 9, 4096, 4096, 128, True, "fused"),
    (1, 64, 2048, 2048, 128, True, "fused"),
    (1, 65, 2048, 2048, 128, True, "fused"),
    (2, 66, 128, 128, 128, True, "fused"),
    (2, 128, 128, 128, 128, True, "fused"),
    (3, 86, 128, 128, 128, True, "fused"),
    (3, 96, 128, 128, 128, True, "fused"),
    (5, 58, 128, 128, 128, True, "fused"),
    (7, 19, 128, 128, 128, True, "fused"),
    (8, 128, 128, 128, 128, True, "fused"),
    (8, 130, 128, 128, 128, True, "fused"),
    (1, 1, 128, 128, 64, False, "fused"),
    (1, 1, 128, 8192, 64, False, "fused"),
    (1, 1, 128, 8320, 64, False, "fused"),
    (1, 1, 128, 16384, 64, False, "fused"),
    (1, 1, 8192, 128, 64, False, "fused"),
    (1, 1, 8192, 8192, 64, False, "fused"),
    (1, 1, 8192, 8320, 64, False, "fused"),
    (1, 1, 8320, 128, 64, False, "fused"),
    (1, 1, 8320, 8192, 64, False, "fused"),
    (1, 1, 16384, 128, 64, False, "fused"),
    (1, 1, 16384, 16384, 64, False, "fused"),
    (1, 5, 128, 16384, 64, False, "fused"),
    (1, 5, 16384, 128, 64, False, "fused"),
    (1, 8, 8192, 8192, 64, False, "fused"),
    (1, 9, 8192, 8192, 64, False, "fused"),
    (1, 15, 128, 8192, 64, False, "fused"),
    (1, 15, 8192, 128, 64, False, "fused"),
    (1, 16, 128, 8192, 64, False, "fused"),
    (1, 16, 8192, 128, 64, False, "fused"),
    (1, 17, 128, 8192, 64, False, "fused"),
    (1, 17, 8192, 128, 64, False, "fused"),
    (3, 128, 128, 128, 64, False, "fused"),
    (4, 128, 128, 128, 64, False, "fused"),
    (5, 77, 128, 128, 64, False, "fused"),
    (5, 103, 128, 128, 64, False, "fused"),
    (6, 96, 128, 128, 64, False, "fused"),
    (1, 1, 128, 128, 64, True, "fused"),
    (1, 1, 2048, 2048, 64, True, "fused"),
    (1, 1, 2176, 2176, 64, True, "fused"),
    (1, 1, 16384, 16384, 64, True, "fused"),
    (1, 2, 16384, 16384, 64, True, "fused"),
    (1, 3, 16384, 16384, 64, True, "fused"),
    (1, 6, 8192, 8192, 64, True, "fused"),
    (1, 12, 4096, 4096, 64, True, "fused"),
    (1, 32, 2048, 2048, 64, True, "fused"),
    (1, 33, 2048, 2048, 64, True, "fused"),
    (1, 64, 256, 256, 64, True, "fused"),
    (2, 128, 128, 128, 64, True, "fused"),
    (3, 86, 128, 128, 64, True, "fused"),
    (3, 128, 128, 128, 64, True, "fused"),
    (4, 128, 128, 128, 64, True, "fused"),
    (5, 77, 128, 128, 64, True, "fused"),
    (5, 103, 128, 128, 64, True, "fused"),
    (6, 88, 128, 128, 64, True, "fused"),
    (1, 2, 16384, 16384, 128, False, "pair"),
    (1, 14, 4096, 4096, 128, False, "pair"),
    (1, 24, 2304, 2304, 128, False, "pair"),
    (2, 128, 2048, 2048, 128, False, "pair"),
    (2, 128, 2048, 4096, 128, False, "pair"),
    (2, 128, 2048, 8192, 128, False, "pair"),
    (2, 128, 8192, 8448, 128, False, "pair"),
    (2, 128, 8192, 16384, 128, False, "pair"),
    (2, 128, 16384, 16384, 128, False, "pair"),
    (2, 128, 2048, 2048, 128, True, "pair"),
    (2, 128, 16384, 16384, 128, True, "pair"),
    (1, 64, 6784, 6784, 128, False, "1cta"),
    (1, 64, 6784, 6784, 128, True, "1cta"),
    (1, 4, 16384, 16384, 64, False, "1cta"),
    (1, 10, 8192, 8192, 64, False, "1cta"),
    (8, 106, 256, 256, 64, False, "1cta"),
    (8, 106, 1024, 1024, 64, True, "1cta"),
    (8, 32, 8192, 8192, 64, False, "delayed"),
    (5, 59, 2944, 2944, 64, True, "delayed"),
    (8, 32, 8192, 8192, 64, True, "delayed"),
)


def _route_name(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool, sms: int) -> str:
    """The route of a call by ``fused_record`` and ``variant``: ``fused``, ``pair``, ``1cta`` or ``delayed``."""
    if cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal) is not None:
        return "fused"
    key = cake_jit.variant(D, causal, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch, sms=sms)
    if key[2]:
        return "pair"
    return "delayed" if len(key) == 4 else "1cta"


@pytest.mark.cpu_only
def test_the_route_of_a_call_is_the_nondet_route_without_the_split(monkeypatch) -> None:
    """On ``sm_100a`` ``fused_record`` and ``variant`` give every call the route of the non-deterministic package's
    tables with no split piece (``QSPLIT_REGION`` empty): the same one-launch record, else the same 1-CTA or pair
    variant.  A call the non-deterministic package splits takes the det one-launch route where its region holds it,
    else the pair or 1-CTA route."""
    monkeypatch.setattr(nondet_jit, "QSPLIT_REGION", {})
    sms = 10**6  # one wave: the release-form rule keeps the immediate form
    count = 0
    for arch in NONDET_TABLE_ARCHES:
        for D in HEAD_DIMS:
            for causal in (False, True):
                for B, H, Sq, Skv in _calls():
                    if causal and Sq != Skv:
                        continue
                    count += 1
                    det_fused = cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
                    nondet_fused = nondet_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
                    assert det_fused == nondet_fused, (arch, D, causal, B, H, Sq, Skv)
                    want = nondet_jit.variant(D, causal, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
                    got = cake_jit.variant(D, causal, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch, sms=sms)
                    assert got == want, (arch, D, causal, B, H, Sq, Skv)
    assert count > 1000


@pytest.mark.cpu_only
def test_the_sm_103a_route_of_a_measured_call_is_its_measured_route() -> None:
    """On ``sm_103a`` (GB300, 152 SMs) ``fused_record`` and ``variant`` give each call of ``SM103A_ROUTES`` the route
    its measurement picked: the one-launch, pair, 1-CTA immediate and 1-CTA delayed routes, inside the ``sm_103a``
    regions and release bands and next to some of their bounds."""
    for B, H, Sq, Skv, D, causal, route in SM103A_ROUTES:
        got = _route_name("sm_103a", B, H, Sq, Skv, D, causal, GB300_SMS)
        assert got == route, (B, H, Sq, Skv, D, causal, got)
    assert {route for *_, route in SM103A_ROUTES} == {"fused", "pair", "1cta", "delayed"}


# Calls on ``sm_103a`` and the record ``fused_record`` gives each (None: the route of ``variant``), inside and next to
# the ``FUSED_LPT_REGION`` and ``FUSED_LPT_BEYOND`` pieces, measured on GB300: (B, H, Sq, Skv, D, causal, record).
SM103A_LPT: tuple[tuple[int, int, int, int, int, bool, str | None], ...] = (
    (1, 2, 8192, 4096, 128, False, "bwd_fused_lpt"),  # 192 CTAs, Sq = 2 Skv
    (1, 19, 1024, 256, 128, False, "bwd_fused_lpt"),  # 190 CTAs, Sq = 4 Skv
    (1, 43, 768, 128, 128, False, "bwd_fused_lpt"),  # 301 CTAs, Sq = 6 Skv
    (1, 40, 1024, 512, 128, False, "bwd_fused"),  # 480 CTAs, Sq = 2 Skv: measured slower
    (1, 1, 8192, 4096, 128, False, "bwd_fused"),  # 96 CTAs, Sq = 2 Skv: one wave
    (1, 2, 8192, 8192, 128, False, "bwd_fused"),  # 256 CTAs, Sq = Skv
    (1, 3, 4096, 8192, 128, False, "bwd_fused"),  # 288 CTAs, Skv = 2 Sq
    (1, 1, 4096, 8192, 128, False, "bwd_fused_lpt"),  # 96 CTAs, Skv = 2 Sq
    (1, 12, 512, 1024, 128, False, "bwd_fused"),  # 144 CTAs, Skv = 2 Sq: measured slower
    (1, 4, 4096, 4096, 128, True, "bwd_fused_causal_lpt"),  # 256 CTAs
    (1, 3, 4096, 4096, 128, True, "bwd_fused_causal_lpt"),  # 192 CTAs
    (1, 16, 1024, 1024, 128, True, "bwd_fused_causal_lpt"),  # 256 CTAs, S = 1024
    (1, 64, 256, 256, 128, True, "bwd_fused_causal"),  # 256 CTAs, S = 256
    (1, 2, 4096, 4096, 128, True, "bwd_fused_causal"),  # 128 CTAs
    (1, 4, 4096, 4096, 64, True, "bwd_fused_hd64_causal_lpt"),  # 256 CTAs
    (1, 48, 1024, 1024, 64, True, "bwd_fused_hd64_causal_lpt"),  # 768 CTAs, S = 1024
    (1, 64, 256, 256, 64, True, "bwd_fused_hd64_causal"),  # 256 CTAs, S = 256: measured slower
    (1, 2, 4096, 4096, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs
    (1, 16, 128, 4096, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 528 CTAs, Skv = 32 Sq
    (1, 19, 256, 768, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 152 CTAs, Skv = 3 Sq
    (1, 26, 256, 512, 64, False, "bwd_fused_hd64"),  # 156 CTAs, Skv = 2 Sq: measured slower
    (1, 34, 512, 256, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 204 CTAs, Sq = 2 Skv
    (1, 15, 768, 512, 64, False, "bwd_fused_hd64"),  # 150 CTAs, Sq = 1.5 Skv: measured slower
    (1, 9, 1024, 1024, 64, False, "bwd_fused_hd64"),  # 144 CTAs, Sq = Skv: measured slower
    (1, 1, 128, 128, 64, False, "bwd_fused_hd64"),  # 2 CTAs, Sq = Skv: measured slower
    (1, 8, 128, 9728, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 616 CTAs outside the region: FUSED_LPT_BEYOND
    (1, 4, 1024, 8192, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 288 CTAs outside the region, Skv = 8 Sq
    (1, 32, 128, 4096, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 1056 CTAs outside the region
    (1, 33, 128, 4096, 64, False, None),  # 1089 CTAs: above the piece
    (1, 4, 128, 16512, 64, False, None),  # Skv above 16384
    (1, 4, 4096, 8192, 64, False, None),  # 384 CTAs outside the region, Skv = 2 Sq
    (1, 8, 128, 9728, 128, False, None),  # head dimension 128 has no FUSED_LPT_BEYOND piece
)


@pytest.mark.cpu_only
def test_the_longest_walk_first_record_serves_its_pieces_only() -> None:
    """``fused_record`` gives ``FUSED_LPT_OF[(D, causal)]`` to a one-launch call inside a piece of
    ``FUSED_LPT_REGION[(arch, D, causal)]`` and ``FUSED_OF[(D, causal)]`` to every other one-launch call; each piece
    list of the non-deterministic package is this package's or None; ``sm_100a`` and ``sm_107a`` have no piece; and
    each call of ``SM103A_LPT`` takes its record.  The pieces read the shapes only, so the record never depends on the
    SM count."""
    assert set(nondet_jit.FUSED_LPT_REGION) == set(cake_jit.FUSED_LPT_REGION)
    assert all(nondet_jit.FUSED_LPT_REGION[key] in (None, pieces) for key, pieces in cake_jit.FUSED_LPT_REGION.items())
    assert set(cake_jit.FUSED_LPT_REGION) == {(a, D, c) for a in ARCHES for D in HEAD_DIMS for c in (False, True)}
    assert all(
        cake_jit.FUSED_LPT_REGION[(a, D, c)] is None
        for a in NONDET_TABLE_ARCHES
        for D in HEAD_DIMS
        for c in (False, True)
    )
    count = 0
    for arch in ARCHES:
        for D in HEAD_DIMS:
            for causal in (False, True):
                pieces = cake_jit.FUSED_LPT_REGION[(arch, D, causal)] or ()
                for B, H, Sq, Skv in _calls():
                    if causal and Sq != Skv:
                        continue
                    got = cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
                    if got is None:
                        continue
                    ctas = B * H * (Sq // 128 + Skv // 128)
                    inside = any(
                        lo <= ctas <= hi and Sq >= least_sq and Sq >= q * Skv and Skv >= k * Sq
                        for lo, hi, least_sq, q, k in pieces
                    )
                    want = (cake_jit.FUSED_LPT_OF if inside else cake_jit.FUSED_OF)[(D, causal)]
                    assert got == want, (arch, D, B, H, Sq, Skv, causal)
                    count += inside
    assert count > 0
    for B, H, Sq, Skv, D, causal, record in SM103A_LPT:
        assert cake_jit.fused_record("sm_103a", B, H, Sq, Skv, D, causal) == record, (B, H, Sq, Skv, D, causal)


@pytest.mark.cpu_only
def test_a_call_on_the_one_launch_route_of_both_packages_takes_the_same_build() -> None:
    """A call that both packages route to a one-launch record takes the same record in both, and the
    non-deterministic package gives a ``FUSED_LPT_OF`` record only to a call that this package gives the same record:
    its longest-walk-first pieces hold only calls that both packages route to the same one-launch build."""
    one_launch = set(cake_jit.FUSED_OF.values()) | set(cake_jit.FUSED_LPT_OF.values())
    lpt_records = set(cake_jit.FUSED_LPT_OF.values())
    lengths = (128, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 16384)
    heads = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 8), (2, 8), (1, 16), (1, 19), (1, 24), (1, 32), (1, 43), (1, 64))
    both = lpt = 0
    for arch in ARCHES:
        for D in HEAD_DIMS:
            for causal in (False, True):
                for B, H in heads:
                    for Sq in lengths:
                        for Skv in lengths if not causal else (Sq,):
                            ours = cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
                            theirs = nondet_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
                            if theirs in one_launch and (ours in one_launch or theirs in lpt_records):
                                assert ours == theirs, (arch, D, causal, B, H, Sq, Skv, ours, theirs)
                                both += 1
                                lpt += theirs in lpt_records
    assert both > 0 and lpt > 0


@pytest.mark.cpu_only
def test_the_sm_107a_route_of_a_measured_call_is_its_measured_route() -> None:
    """On ``sm_107a`` (VR200, 212 SMs) ``fused_record`` and ``variant`` give each call of ``SM107A_ROUTES`` the route
    its latest measurement picked: the one-launch, pair, 1-CTA immediate and 1-CTA delayed routes, inside the
    ``sm_107a`` regions and release bands and next to some of their bounds."""
    for B, H, Sq, Skv, D, causal, route in SM107A_ROUTES:
        got = _route_name("sm_107a", B, H, Sq, Skv, D, causal, VR200_SMS)
        assert got == route, (B, H, Sq, Skv, D, causal, got)
    assert {route for *_, route in SM107A_ROUTES} == {"fused", "pair", "1cta", "delayed"}


@pytest.mark.cpu_only
def test_the_longest_walk_first_record_serves_its_pieces_outside_the_region(monkeypatch) -> None:
    """A call without the mask outside the one-launch region takes ``FUSED_LPT_OF[(D, False)]`` exactly when it is
    inside a piece of ``FUSED_LPT_BEYOND[(arch, D)]``; only ``(sm_103a, 64)`` has pieces; the non-deterministic package
    has none (its own routes serve these calls); the pieces read the shapes only."""
    assert set(cake_jit.FUSED_LPT_BEYOND) == {(a, D) for a in ARCHES for D in HEAD_DIMS}
    assert {key for key, pieces in cake_jit.FUSED_LPT_BEYOND.items() if pieces is not None} == {("sm_103a", 64)}
    assert not hasattr(nondet_jit, "FUSED_LPT_BEYOND")
    lengths = (128, 256, 1024, 2048, 4096, 8192, 9728, 16384, 16512)
    heads = ((1, 1), (1, 4), (1, 8), (2, 4), (1, 16), (1, 32), (1, 33))
    calls = [(B, H, Sq, Skv) for B, H in heads for Sq in lengths for Skv in lengths]
    count = 0
    for arch in ARCHES:
        for D in HEAD_DIMS:
            pieces = cake_jit.FUSED_LPT_BEYOND[(arch, D)] or ()
            for B, H, Sq, Skv in calls:
                with monkeypatch.context() as m:
                    m.setitem(cake_jit.FUSED_LPT_BEYOND, (arch, D), None)
                    inside_region = cake_jit.fused_record(arch, B, H, Sq, Skv, D, False) is not None
                got = cake_jit.fused_record(arch, B, H, Sq, Skv, D, False)
                if inside_region:
                    continue
                ctas = B * H * (Sq // 128 + Skv // 128)
                inside = any(ctas <= c and max(Sq, Skv) <= s and Skv >= k * Sq for c, s, k in pieces)
                assert got == (cake_jit.FUSED_LPT_OF[(D, False)] if inside else None), (arch, D, B, H, Sq, Skv)
                count += inside
    assert count > 0


@pytest.mark.cpu_only
def test_the_release_form_rule(monkeypatch) -> None:
    """A 1-CTA call of a (head dim, causal) with a delayed-form key in ``RECORD_OF`` takes it exactly when its main
    grid ``(Skv / 128, H, B)`` holds more than ``least`` and at most ``most`` waves of resident CTAs, ``(least, most)``
    the ``RELEASE_WAVES`` band of its architecture, head dim and mask (``most`` None bounds nothing); a ``(arch, D,
    causal)`` entry comes before the ``(arch, D)`` entry; the pair route and the variants without a delayed form keep
    their keys."""
    assert cake_jit.MAIN_CTAS_PER_SM >= 1
    for arch in ARCHES:
        for D in HEAD_DIMS:
            for causal in (False, True):
                least, most = cake_jit.release_band(arch, D, causal)
                assert least >= 1 and (most is None or most > least), (arch, D, causal, least, most)
    monkeypatch.setattr(cake_jit, "DELAYED", frozenset({(128, False)}))
    monkeypatch.setattr(cake_jit, "RELEASE_WAVES", {("sm_103a", 128): (2, 5)})
    monkeypatch.setitem(cake_jit.PAIR_REGIONS, "sm_103a", {False: (), True: ()})
    monkeypatch.setitem(cake_jit.PAIR_LEAST, "sm_103a", {False: None, True: None})
    sms = 148
    wave = cake_jit.MAIN_CTAS_PER_SM * sms
    forms = set()
    for B, H, S in ((1, 1, 1024), (1, 4, 8192), (1, 5, 8192), (1, 11, 8192), (1, 12, 8192), (4, 32, 8192)):
        got = cake_jit.variant(128, False, batch=B, heads=H, seqlen_q=S, seqlen_kv=S, arch="sm_103a", sms=sms)
        ctas = B * H * (S // cake_jit.BLOCK)
        want = (128, False, False, "delayed") if 2 * wave < ctas <= 5 * wave else (128, False, False)
        assert got == want, (B, H, S, got)
        forms.add(len(got))
        masked = cake_jit.variant(128, True, batch=B, heads=H, seqlen_q=S, seqlen_kv=S, arch="sm_103a", sms=sms)
        assert masked == (128, True, False), (B, H, S, masked)
    assert forms == {3, 4}
    for ctas, delayed in ((2 * wave, False), (2 * wave + 1, True), (5 * wave, True), (5 * wave + 1, False)):
        assert cake_jit.delayed_release("sm_103a", 128, False, 1, 1, ctas * cake_jit.BLOCK, sms) == delayed, ctas
    monkeypatch.setitem(cake_jit.RELEASE_WAVES, ("sm_103a", 128, True), (1, None))
    assert cake_jit.release_band("sm_103a", 128, True) == (1, None)
    assert cake_jit.release_band("sm_103a", 128, False) == (2, 5)
    assert cake_jit.delayed_release("sm_103a", 128, True, 1, 1, 10**4 * wave * cake_jit.BLOCK, sms)


@pytest.mark.cpu_only
def test_each_one_cta_variant_takes_its_delayed_form_inside_its_release_band(monkeypatch) -> None:
    """Head dimension 128 and 64, non-causal and causal, on every architecture: a 1-CTA call whose main grid holds
    more than ``least`` and at most ``most`` waves of resident CTAs (the variant's ``release_band``) takes the
    variant's delayed form; a call of ``least`` waves or fewer, or of more than ``most`` waves, takes the immediate
    form.  An infinite ``least`` (no band) keeps every call on the immediate form."""
    sms = GB300_SMS
    wave = cake_jit.MAIN_CTAS_PER_SM * sms
    S = 1024
    blocks = S // cake_jit.BLOCK
    for arch in ARCHES:
        monkeypatch.setitem(cake_jit.PAIR_REGIONS, arch, {False: (), True: ()})
        monkeypatch.setitem(cake_jit.PAIR_LEAST, arch, {False: None, True: None})
        for D, causal, pair, form in DELAYED_VARIANTS:
            least, most = cake_jit.release_band(arch, D, causal)
            if math.isinf(least):
                for heads in (1, wave, 10**4 * wave):
                    got = cake_jit.variant(D, causal, batch=1, heads=heads, seqlen_q=S, seqlen_kv=S, arch=arch, sms=sms)
                    assert got == (D, causal, pair), (arch, D, causal, heads, got)
                continue
            low = math.floor(least * wave) // blocks
            cases = [(low, (D, causal, pair)), (low + 1, (D, causal, pair, form))]
            if most is not None:
                high = math.floor(most * wave) // blocks
                cases += [(high, (D, causal, pair, form)), (high + 1, (D, causal, pair))]
            for heads, want in cases:
                got = cake_jit.variant(D, causal, batch=1, heads=heads, seqlen_q=S, seqlen_kv=S, arch=arch, sms=sms)
                assert got == want, (arch, D, causal, heads, got)


# (architecture, head dim, causal, least, most, SM count of the measuring device, main-grid CTA counts that take the
# delayed form, counts that take the immediate form): one CTA on each side of ``least`` and of ``most`` waves.
RELEASE_PINS: tuple[tuple[str, int, bool, float, float | None, int, tuple[int, ...], tuple[int, ...]], ...] = (
    ("sm_100a", 128, False, 1, None, 148, (149, 1480000), (148,)),
    ("sm_100a", 128, True, 1, None, 148, (149, 1480000), (148,)),
    ("sm_100a", 64, False, 1, None, 148, (149, 1480000), (148,)),
    ("sm_100a", 64, True, 1, None, 148, (149, 1480000), (148,)),
    ("sm_103a", 128, False, 3, 855.579, GB300_SMS, (457, 130048), (456, 130049)),
    ("sm_103a", 128, True, 3, 855.579, GB300_SMS, (457, 130048), (456, 130049)),
    ("sm_103a", 64, False, 4, 862.316, GB300_SMS, (609, 131072), (608, 131073)),
    ("sm_103a", 64, True, 8, 862.316, GB300_SMS, (1217, 131072), (1216, 131073)),
    ("sm_107a", 128, False, float("inf"), None, VR200_SMS, (), (213, 6785, 131072, 2120000)),
    ("sm_107a", 128, True, float("inf"), None, VR200_SMS, (), (213, 6785, 131072, 2120000)),
    ("sm_107a", 64, False, 8, 618.265, VR200_SMS, (1697, 131072), (1696, 131073)),
    ("sm_107a", 64, True, 32, 618.265, VR200_SMS, (6785, 131072), (6784, 131073)),
)


@pytest.mark.cpu_only
def test_the_release_bands_by_value() -> None:
    """The ``release_band`` of every (architecture, head dim, causal) by value, and the form of a 1-CTA main grid one
    CTA on each side of its ``least`` and ``most`` waves on the SM count of the measuring device: ``sm_100a`` from one
    wave with no upper bound; the measured ``sm_103a`` (GB300, 152 SMs) and ``sm_107a`` (VR200, 212 SMs) bands end at
    the largest measured grid, 131072 CTAs or fewer; ``sm_107a`` head dim 128 has no band (the immediate form only)."""
    assert cake_jit.MAIN_CTAS_PER_SM == 1  # the pins count one resident main CTA per SM
    keys = {(arch, D, causal) for arch in ARCHES for D in HEAD_DIMS for causal in (False, True)}
    assert sorted(row[:3] for row in RELEASE_PINS) == sorted(keys)
    for arch, D, causal, least, most, sms, delayed, immediate in RELEASE_PINS:
        assert cake_jit.release_band(arch, D, causal) == (least, most), (arch, D, causal)
        for ctas in delayed + immediate:
            got = cake_jit.delayed_release(arch, D, causal, 1, 1, ctas * cake_jit.BLOCK, sms)
            assert got == (ctas in delayed), (arch, D, causal, ctas)
    for causal in (False, True):  # 16 waves on VR200, a key length that is not a multiple of 256: the 1-CTA route
        key = cake_jit.variant(
            128, causal, batch=1, heads=64, seqlen_q=6784, seqlen_kv=6784, arch="sm_107a", sms=VR200_SMS
        )
        assert key == (128, causal, False), (causal, key)


def _sections(B: int, H: int, S: int, D: int) -> tuple[int, int, int]:
    """The ticket sections by the kernels' rule, spelled here on its own."""
    heads = B * H
    fit = SECTION_BYTES // (8 * D * S)
    most = 1
    while most * 2 <= fit:
        most *= 2
    most = max(1, min(most, heads))
    count = (heads + most - 1) // most
    width = heads // count
    wide = heads - width * count
    return wide * (width + 1), width + 1, width


@pytest.mark.cpu_only
def test_the_ticket_sections() -> None:
    """``det_sections`` splits the ``B * H`` heads into sections of at most G heads (G the largest power of two whose
    rows fit the section budget), the wide sections first, no section more than one head wider than another."""
    for B in (1, 2, 3, 4, 8):
        for H in (1, 2, 3, 5, 8, 16, 32, 48, 64, 96, 128):
            for S in (128, 256, 1024, 4096, 8192, 16384, 32768):
                for D in HEAD_DIMS:
                    got = cake_jit.det_sections(B, H, S, D)
                    assert got == _sections(B, H, S, D), (B, H, S, D, got)
                    wide_heads, wide_width, width = got
                    assert wide_width == width + 1 and width >= 1
                    assert wide_heads % wide_width == 0
                    assert (B * H - wide_heads) % width == 0


@pytest.mark.cpu_only
def test_the_workspace_sizes() -> None:
    """``dq_turn`` holds four int32 words per query tile of each (head, batch); ``dq_ticket`` one word."""
    assert cake_jit.TURN_SLOT_WORDS == 4 and cake_jit.TICKET_WORDS == 1
    for B, H, Sq in ((1, 1, 128), (2, 5, 384), (4, 32, 8192)):
        assert cake_backend.turn_words(B, H, Sq) == 4 * B * H * (Sq // 128)


@pytest.mark.cpu_only
def test_grids_cover_every_tile() -> None:
    for B, H, Sq, Skv in ((1, 1, 128, 128), (2, 3, 384, 640), (3, 5, 1024, 256)):
        assert cake_jit.grid("bwd_pre", B, H, Sq, Skv) == (Sq // 128, H, B)
        assert cake_jit.grid("bwd_main", B, H, Sq, Skv) == (Skv // 128, H, B)
        assert cake_jit.grid("bwd_post", B, H, Sq, Skv) == (Sq // 128, H, B)
        assert cake_jit.grid("bwd_fused", B, H, Sq, Skv) == (Sq // 128 + Skv // 128, H, B)
    with pytest.raises(ValueError):
        cake_jit.grid("bwd_fold", 1, 1, 128, 128)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("D", "causal", "pair"), VARIANTS, ids=VARIANT_IDS)
def test_stage_launchers_pass_the_registry_arguments_positionally(D, causal, pair, monkeypatch) -> None:
    """Each stage launcher passes its record's parameters in the order of the argument plan, then the grid: the
    preprocess the turn words and the ticket after the accumulator; the main kernel its ticket sections
    (``det_sections``) and its key-block or pair count."""
    calls = []
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: "sm_103a")
    monkeypatch.setattr(cake_backend, "_entry", lambda name, arch: lambda *args: calls.append((name, args)))
    B, H, S = 2, 3, 512
    q = torch.zeros(B, S, H, D, dtype=torch.bfloat16)
    lse = torch.zeros(B, H, S)
    acc = torch.zeros(B * H * S * D)
    rows = torch.zeros(B * H, S)
    turn = torch.zeros(cake_backend.turn_words(B, H, S), dtype=torch.int32)
    ticket = torch.zeros(1, dtype=torch.int32)
    pre, main, post = cake_jit.RECORD_OF[(D, causal, pair)]
    cake_backend.launch_bwd_pre(
        pre, out=q, dout=q, lse=lse, lse_log2=rows, dpsum=rows, dq_accum=acc, dq_turn=turn, dq_ticket=ticket
    )
    cake_backend.launch_bwd_main(
        main,
        q=q,
        k=q,
        v=q,
        dout=q,
        lse_log2=rows,
        dpsum=rows,
        dq_accum=acc,
        dq_turn=turn,
        dq_ticket=ticket,
        dk=q,
        dv=q,
        softmax_scale=0.125,
    )
    cake_backend.launch_bwd_post(post, dq_accum=acc, dq=q, softmax_scale=0.125)
    assert [name for name, _ in calls] == [pre, main, post]
    pre_args, main_args, post_args = (args for _, args in calls)
    assert pre_args[6] is turn and pre_args[7] is ticket and pre_args[-3:] == (S // 128, H, B)
    assert main_args[1] is turn and main_args[2] is ticket
    sections = cake_jit.det_sections(B, H, S, D)
    blocks = S // 256 if pair else S // 128
    assert tuple(main_args[19:23]) == (*sections, blocks), main_args[19:23]
    assert main_args[-3:] == (S // 128, H, B)
    assert len(main_args) == len(_plan(main)) + 3
    assert len(pre_args) == len(_plan(pre)) + 3 and len(post_args) == len(_plan(post)) + 3


@pytest.mark.cpu_only
def test_the_package_reads_no_environment_variable() -> None:
    """No hand-written module of the package reads the environment (the JIT shim and the pinned loader read only the
    cache directory, as in every package)."""
    for name in ("__init__.py", "cake_backend.py", "cake_jit.py"):
        tree = ast.parse((PACKAGE_DIR / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("environ", "getenv", "environb"), (name, node.lineno)
            if isinstance(node, ast.Name):
                assert node.id not in ("environ", "getenv"), (name, node.lineno)


@pytest.mark.cpu_only
def test_manifest_covers_every_record_and_its_sources() -> None:
    manifest = _manifest_or_skip()
    assert manifest["schema"] == "cake-build/1"
    assert manifest["package"] == PACKAGE_IMPORT
    entries = {entry["name"]: entry for entry in manifest["libraries"]}
    libraries = (*cake_jit.MODULES.values(), *cake_jit.SEQUENCES.values())
    assert set(entries) == {f"{rec['library']}_{arch}" for rec in libraries for arch in rec["arches"]}
    for name, entry in entries.items():
        assert entry["arch"] in ARCHES and name.endswith("_" + entry["arch"]), name
        assert entry["entry"] == "run", name
        for rel, digest in entry["sha256"].items():
            assert hashlib.sha256((PACKAGE_DIR / rel).read_bytes()).hexdigest() == digest, (name, rel)


# ----------------------------------------------------------------------------------------------------------------
# The backward on a device


def _pin_route(monkeypatch, pin: bool | None) -> None:
    """The pair regions a test runs under: True, one region holding every call (the pair route wherever the head
    dimension, the key length and ``Sq >= Skv`` allow it); False, none (the 1-CTA route); None, the shipped tables."""
    if pin is None:
        return
    regions = ((1, None, 2 * cake_jit.BLOCK),) if pin else ()
    least = 2 * cake_jit.BLOCK if pin else None
    for arch in ARCHES:
        monkeypatch.setitem(cake_jit.PAIR_REGIONS, arch, {False: regions, True: regions})
        monkeypatch.setitem(cake_jit.PAIR_LEAST, arch, {False: least, True: least})
        monkeypatch.setitem(cake_jit.PAIR_FEWER_QUERIES, arch, None)


def _main_cases(causal: bool, pair: bool) -> list[Case]:
    if pair:
        if causal:
            return [Case(1, 4, 256), Case(2, 4, 512), Case(1, 4, 768), Case(2, 1, 512), Case(2, 5, 512)]
        return [Case(1, 4, 256), Case(2, 4, 512), Case(1, 4, 384, 512), Case(2, 4, 768, 256), Case(2, 5, 512)]
    uneven = Case(1, 4, 640) if causal else Case(1, 4, 384, 640)
    return [Case(1, 4, 128), Case(2, 4, 256), uneven, Case(3, 4, 1024), Case(3, 1, 256), Case(2, 5, 640)]


BACKWARD_PARAMS = [
    pytest.param(D, causal, pair, case, id=f"{VARIANT_IDS[VARIANTS.index((D, causal, pair))]}-{case.id}")
    for D, causal, pair in VARIANTS
    for case in _main_cases(causal, pair)
]
FUSED_CASES = (Case(1, 1, 128), Case(1, 4, 128), Case(2, 4, 256), Case(1, 4, 384, 640), Case(3, 4, 1024))
# One call per route for the bit tests: (D, causal, pair or None for the one-launch route, case).
BIT_PARAMS = [
    pytest.param(128, False, None, Case(1, 2, 256), id="fused-d128"),
    pytest.param(64, True, None, Case(1, 2, 256), id="fused-d64_causal"),
    pytest.param(128, False, False, Case(2, 3, 1024), id="d128"),
    pytest.param(128, True, False, Case(2, 3, 1024), id="d128_causal"),
    pytest.param(64, False, False, Case(2, 3, 1024), id="d64"),
    pytest.param(64, True, False, Case(2, 3, 1024), id="d64_causal"),
    pytest.param(128, False, True, Case(2, 3, 1024), id="d128_pair"),
    pytest.param(128, True, True, Case(2, 3, 1024), id="d128_pair_causal"),
    pytest.param(128, False, False, Case(1, 3, 384, 1280), id="d128-Skv1280"),
]


def _route(monkeypatch, pair: bool | None) -> None:
    """Pin the route of a bit test: the one-launch route (``pair`` None: every call fused where ``FUSED_OF`` has a
    record), else no one-launch route and the pair or 1-CTA route."""
    if pair is None:
        monkeypatch.setattr(
            cake_jit, "fused_record", lambda arch, B, H, Sq, Skv, D, causal: cake_jit.FUSED_OF[(D, causal)]
        )
        return
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: None)
    _pin_route(monkeypatch, pair)


def _call(x, causal: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return cake_backend.cake_fmha_det_train_backward(
        x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=causal
    )


def _bits(grads) -> tuple[torch.Tensor, ...]:
    return tuple(g.view(torch.int16).clone() for g in grads)


def _same_bits(first, second, label: str) -> None:
    for name, a, b in zip(("dq", "dk", "dv"), first, second, strict=True):
        assert torch.equal(a, b), f"{label}: {name} bits differ ({int((a != b).sum())} elements)"


def _digest(grads) -> list[str]:
    return [hashlib.sha256(g.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for g in grads]


# The fresh interpreter of the second-process and wide-call tests: it pins the route as ``_route`` does (no one-launch
# route; every call in a pair region, or none), makes the inputs of CASE at head dimension D with SEED, runs the
# backward RUNS times and prints the digests of each run's ``dq``, ``dk`` and ``dv`` as JSON.
_FRESH = """\
import hashlib, json, torch
from tests.cake.test_helpers.cake_package import cake_package
from tests.cake.test_helpers.cake_fmha_naive import Case, make_inputs
jit = cake_package("cake.cake_fmha_det_train", "cake_jit")
be = cake_package("cake.cake_fmha_det_train", "cake_backend")
jit.fused_record = lambda *args: None
least = 256 if {pin} else None
regions = ((1, None, 256),) if {pin} else ()
for arch in jit.ARCHES:
    jit.PAIR_REGIONS[arch] = {{False: regions, True: regions}}
    jit.PAIR_LEAST[arch] = {{False: least, True: least}}
    jit.PAIR_FEWER_QUERIES[arch] = None
x = make_inputs(Case{case}, {D}, causal={causal}, seed={seed}, device=torch.device("cuda:0"))
runs = []
for _ in range({runs}):
    g = be.cake_fmha_det_train_backward(
        x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal={causal}
    )
    torch.cuda.synchronize()
    runs.append([hashlib.sha256(t.view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for t in g])
print(json.dumps(runs))
"""


def _fresh(D: int, causal: bool, pair: bool, case: Case, *, seed: int, runs: int, timeout: float) -> list:
    """The digests of ``runs`` backward calls in a fresh interpreter (``_FRESH``), bounded by ``timeout``."""
    code = _FRESH.format(pin=bool(pair), case=tuple(case), D=D, causal=causal, seed=seed, runs=runs)
    repo = str(Path(__file__).resolve().parents[2])
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=repo, timeout=timeout, check=False
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BACKWARD_PARAMS)
def test_the_backward_matches_the_reference(D, causal, pair, case, device, monkeypatch, record_property) -> None:
    """``dq``, ``dk`` and ``dv`` hold the contract and meet the naive BF16 tier on the cases of each variant, each
    call on that variant's route with the one-launch route turned off."""
    _pin_route(monkeypatch, pair)
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: None)
    arch = cake_backend.device_arch(device.index)
    sms = cake_backend.device_sms(device.index)
    found = cake_jit.variant(
        D, causal, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.kv, arch=arch, sms=sms
    )
    assert found[:3] == (D, causal, pair and case.S >= case.kv), (arch, found)

    def draw(seed: int):
        x = make_inputs(case, D, causal=causal, seed=seed, device=device)
        dq, dk, dv = _call(x, causal)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


@pytest.mark.parametrize("D", HEAD_DIMS)
@pytest.mark.parametrize("case", FUSED_CASES, ids=[case.id for case in FUSED_CASES])
def test_the_one_launch_backward_matches_the_reference(D, case, device, monkeypatch, record_property) -> None:
    _route(monkeypatch, None)

    def draw(seed: int):
        x = make_inputs(case, D, causal=False, seed=seed, device=device)
        dq, dk, dv = _call(x, False)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


# Calls on the shipped route (``fused_record`` and ``variant`` unpatched) and the record each takes on ``sm_103a``:
# three head-dimension 64 calls without the mask outside the one-launch region, inside the ``FUSED_LPT_BEYOND``
# piece (616 CTAs, and the measured calls of the piece with the most CTAs and with the longest keys), and one call
# inside a ``FUSED_LPT_REGION`` piece per record.  On the other architectures each call takes the route of their
# tables.
SHIPPED_PARAMS = [
    pytest.param(64, False, Case(1, 8, 128, 9728), "bwd_fused_hd64_k3v2_lpt", id="d64-outside-616ctas"),
    pytest.param(64, False, Case(1, 32, 128, 4096), "bwd_fused_hd64_k3v2_lpt", id="d64-outside-1056ctas"),
    pytest.param(64, False, Case(1, 8, 128, 16384), "bwd_fused_hd64_k3v2_lpt", id="d64-outside-Skv16384"),
    pytest.param(128, False, Case(1, 43, 768, 128), "bwd_fused_lpt", id="d128-lpt-301ctas"),
    pytest.param(64, False, Case(1, 19, 256, 768), "bwd_fused_hd64_k3v2_lpt", id="d64-lpt-152ctas"),
    pytest.param(128, True, Case(1, 16, 1024), "bwd_fused_causal_lpt", id="d128_causal-lpt-256ctas"),
    pytest.param(64, True, Case(1, 24, 1024), "bwd_fused_hd64_causal_lpt", id="d64_causal-lpt-384ctas"),
]
# The SM counts of B200, GB300 and VR200.
SM_COUNTS = (148, 152, 212)


def _recorded_launches(monkeypatch) -> list:
    """Every ``launch_bwd_fused`` call from now on appends its record name to the returned list."""
    launches = []
    launch = cake_backend.launch_bwd_fused

    def recorded(name, **kwargs):
        launches.append(name)
        return launch(name, **kwargs)

    monkeypatch.setattr(cake_backend, "launch_bwd_fused", recorded)
    return launches


@pytest.mark.parametrize(("D", "causal", "case", "record"), SHIPPED_PARAMS)
def test_the_shipped_route_matches_the_reference(D, causal, case, record, device, monkeypatch, record_property) -> None:
    """On the shipped route ``dq``, ``dk`` and ``dv`` hold the contract and meet the naive BF16 tier, and the call
    takes the one-launch record ``fused_record`` gives it on the device's architecture (``record`` on ``sm_103a``), or
    none."""
    assert cake_jit.fused_record("sm_103a", case.B, case.H, case.S, case.kv, D, causal) == record
    arch = cake_backend.device_arch(device.index)
    want = cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, D, causal)
    launches = _recorded_launches(monkeypatch)

    def draw(seed: int):
        x = make_inputs(case, D, causal=causal, seed=seed, device=device)
        dq, dk, dv = _call(x, causal)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)
    assert set(launches) == ({want} if want is not None else set()), (arch, want, launches)


@pytest.mark.parametrize(("D", "causal", "case", "record"), SHIPPED_PARAMS)
def test_the_bits_of_the_shipped_route_repeat_run_to_run(D, causal, case, record, device) -> None:
    """Twenty calls on the shipped route give the same bits of ``dq``, ``dk`` and ``dv``, every element finite."""
    assert cake_jit.fused_record("sm_103a", case.B, case.H, case.S, case.kv, D, causal) == record
    x = make_inputs(case, D, causal=causal, seed=11, device=device)
    first = _call(x, causal)
    assert_backward_contract("first", x, dict(zip(("dq", "dk", "dv"), first, strict=True)))
    first = _bits(first)
    for i in range(REPEATS):
        _same_bits(first, _bits(_call(x, causal)), f"call {i + 2}")


@pytest.mark.parametrize(("D", "causal", "case", "record"), [SHIPPED_PARAMS[0], SHIPPED_PARAMS[3]])
def test_the_plan_and_bits_do_not_depend_on_the_sm_count(D, causal, case, record, device, monkeypatch) -> None:
    """With ``device_sms`` reading each of ``SM_COUNTS``, a call outside the one-launch region inside the
    ``FUSED_LPT_BEYOND`` piece and a call inside a ``FUSED_LPT_REGION`` piece take the same plan (the one-launch
    records launched and the ``variant`` keys read; on ``sm_103a`` the one launch of ``record``) and give the same
    bits."""
    arch = cake_backend.device_arch(device.index)
    launches = _recorded_launches(monkeypatch)
    keys = []
    variant = cake_jit.variant

    def recorded(*args, **kwargs):
        keys.append(variant(*args, **kwargs))
        return keys[-1]

    monkeypatch.setattr(cake_jit, "variant", recorded)
    x = make_inputs(case, D, causal=causal, seed=17, device=device)
    plans, bits = [], []
    for sms in SM_COUNTS:
        monkeypatch.setattr(cake_backend, "device_sms", lambda index, sms=sms: sms)
        launches.clear()
        keys.clear()
        bits.append(_bits(_call(x, causal)))
        plans.append((tuple(launches), tuple(keys)))
    assert all(plan == plans[0] for plan in plans), (arch, plans)
    if arch == "sm_103a":
        assert plans[0] == ((record,), ()), plans[0]
    for sms, got in zip(SM_COUNTS[1:], bits[1:], strict=True):
        _same_bits(bits[0], got, f"{sms} SMs")


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BIT_PARAMS)
def test_the_bits_repeat_run_to_run(D, causal, pair, case, device, monkeypatch) -> None:
    """Twenty calls on the same inputs give the same bits of ``dq``, ``dk`` and ``dv``, every element finite."""
    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=11, device=device)
    first = _call(x, causal)
    assert_backward_contract("first", x, dict(zip(("dq", "dk", "dv"), first, strict=True)))
    first = _bits(first)
    for i in range(REPEATS):
        _same_bits(first, _bits(_call(x, causal)), f"call {i + 2}")


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BIT_PARAMS)
def test_the_bits_do_not_depend_on_the_workspace_path(D, causal, pair, case, device, monkeypatch) -> None:
    """The host sequence's ``run`` (the environment allocator), its ``run_with_workspace`` (the backward's own
    buffers) and the stage launchers give the same bits."""
    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=13, device=device)
    runs = {"run": _bits(_call(x, causal))}
    if pair is not None:
        real = cake_backend._sequence

        def no_allocator(variant, arch):
            found = real(variant, arch)
            return None if found is None else (found[0], lambda *args: False, found[2])

        monkeypatch.setattr(cake_backend, "_sequence", no_allocator)
        runs["run_with_workspace"] = _bits(_call(x, causal))
        monkeypatch.setattr(cake_backend, "_sequence", lambda variant, arch: None)
        runs["stage launchers"] = _bits(_call(x, causal))
    for label, got in runs.items():
        _same_bits(runs["run"], got, label)


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BIT_PARAMS[2:4] + BIT_PARAMS[6:7])
def test_the_bits_repeat_in_a_second_process(D, causal, pair, case, device, monkeypatch) -> None:
    """A fresh interpreter computes the same bits on the same inputs (the digests of ``dq``, ``dk`` and ``dv``)."""
    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=17, device=device)
    here = _digest(_call(x, causal))
    assert _fresh(D, causal, pair, case, seed=17, runs=1, timeout=1800) == [here]


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BIT_PARAMS)
def test_the_bits_under_torch_deterministic_mode(D, causal, pair, case, device, monkeypatch) -> None:
    """Under ``torch.use_deterministic_algorithms(True)`` the call neither raises nor warns and gives the bits it gives
    outside the mode."""
    import warnings

    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=19, device=device)
    outside = _bits(_call(x, causal))
    was, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            inside = _bits(_call(x, causal))
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn_only)
    _same_bits(outside, inside, "deterministic mode")


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BIT_PARAMS)
def test_the_bits_on_a_side_stream_and_in_a_graph_replay(D, causal, pair, case, device, monkeypatch) -> None:
    """A call on a side stream, two calls in flight on two streams (each with its own workspace), and the replays of a
    CUDA graph captured on a side stream give the bits of a call on the default stream."""
    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=23, device=device)
    want = _bits(_call(x, causal))
    side, other = torch.cuda.Stream(device), torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    other.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        a = _call(x, causal)
    with torch.cuda.stream(other):
        b = _call(x, causal)
    torch.cuda.synchronize(device)
    _same_bits(want, _bits(a), "side stream")
    _same_bits(want, _bits(b), "second stream")
    _call(x, causal)  # warm the libraries before the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        captured = _call(x, causal)
    for i in range(3):
        graph.replay()
        torch.cuda.synchronize(device)
        _same_bits(want, _bits(captured), f"graph replay {i + 1}")


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BIT_PARAMS)
def test_the_bits_with_poisoned_scratch(D, causal, pair, case, device, monkeypatch) -> None:
    """With every free block of the caching allocator filled with 0xFF before each call (an FP32 accumulator of NaN,
    turn words of -1), each call gives the bits of a clean call: the preprocess clears what the main kernel reads."""
    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=29, device=device)
    want = _bits(_call(x, causal))
    for i in range(3):
        free = torch.cuda.mem_get_info(device)[0]
        poison = torch.empty(min(free // 2, 1 << 30), dtype=torch.uint8, device=device)
        poison.fill_(0xFF)
        del poison
        _same_bits(want, _bits(_call(x, causal)), f"poisoned call {i + 1}")


@pytest.mark.parametrize(("D", "causal", "pair", "case"), [p for p in BIT_PARAMS if p.values[2] is not None])
def test_one_turn_workspace_serves_calls_one_after_another(D, causal, pair, case, device, monkeypatch) -> None:
    """One caller-owned ``dq_turn`` / ``dq_ticket`` pair through ``run_with_workspace`` for twenty calls in a row: the
    same bits each time, and every word reads 0 after every call."""
    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=31, device=device)
    want = _bits(_call(x, causal))
    arch = cake_backend.device_arch(device.index)
    variant = cake_jit.variant(
        D,
        causal,
        batch=case.B,
        heads=case.H,
        seqlen_q=case.S,
        seqlen_kv=case.kv,
        arch=arch,
        sms=cake_backend.device_sms(device.index),
    )
    found = cake_backend._sequence(variant, arch)
    assert found is not None, variant
    B, H, Sq, D_ = x.q.shape[0], x.q.shape[2], x.q.shape[1], x.q.shape[3]
    lse_log2, dpsum, dq_accum, dq_turn, dq_ticket = cake_backend._workspace(B, H, Sq, D_, device)
    sections = cake_jit.det_sections(B, H, Sq, D_)
    scale_log2 = cake_backend._fp32(x.softmax_scale * cake_backend.LOG2_E)
    for i in range(REPEATS):
        dq, dk, dv = (torch.empty_like(t) for t in (x.q, x.k, x.v))
        found[2](
            x.q,
            x.k,
            x.v,
            x.out,
            x.lse,
            x.dout,
            dq,
            dk,
            dv,
            lse_log2,
            dpsum,
            dq_accum,
            dq_turn,
            dq_ticket,
            x.softmax_scale,
            scale_log2,
            *sections,
        )
        torch.cuda.synchronize(device)
        assert int(dq_turn.abs().sum()) == 0 and int(dq_ticket.abs().sum()) == 0, f"call {i + 1}: turn words left"
        _same_bits(want, _bits((dq, dk, dv)), f"reused workspace, call {i + 1}")


@pytest.mark.parametrize(("D", "causal", "pair", "case"), BIT_PARAMS)
def test_the_bits_while_another_stream_keeps_the_gpu_busy(D, causal, pair, case, device, monkeypatch) -> None:
    """Calls issued while matrix products on another stream occupy a varying share of the SMs give the bits of a call
    on an idle GPU."""
    _route(monkeypatch, pair)
    x = make_inputs(case, D, causal=causal, seed=37, device=device)
    want = _bits(_call(x, causal))
    busy = torch.cuda.Stream(device)
    for n in (512, 2048, 4096):
        a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
        with torch.cuda.stream(busy):
            for _ in range(8):
                a = a @ a
                a = a / a.abs().amax().clamp_min(1)
        got = _bits(_call(x, causal))
        torch.cuda.synchronize(device)
        _same_bits(want, got, f"busy GPU, {n}^2 products")


# Calls with more (head, batch) pairs, or more key blocks, than any shipped device has SMs.
DEADLOCK_PARAMS = [
    pytest.param(128, False, False, Case(2, 160, 1024), id="d128-BH320"),
    pytest.param(128, True, False, Case(2, 160, 1024), id="d128_causal-BH320"),
    pytest.param(64, False, False, Case(2, 160, 1024), id="d64-BH320"),
    pytest.param(128, False, True, Case(2, 160, 1024), id="d128_pair-BH320"),
    pytest.param(128, False, False, Case(1, 2, 32768), id="d128-S32768"),
    pytest.param(64, True, False, Case(1, 2, 32768), id="d64_causal-S32768"),
    pytest.param(128, True, True, Case(1, 2, 32768), id="d128_pair_causal-S32768"),
    # 8192 main CTAs: the causal head-dim-64 delayed form on every architecture (above 148, 8 x 152 and 32 x 212 CTAs)
    pytest.param(64, True, False, Case(8, 128, 1024), id="d64_causal-BH1024"),
]


@pytest.mark.parametrize(("D", "causal", "pair", "case"), DEADLOCK_PARAMS)
def test_calls_wider_than_the_gpu_finish(D, causal, pair, case, device) -> None:
    """A call whose grid holds more CTAs than the GPU keeps resident finishes, twice with the same bits, in a fresh
    interpreter bounded by a timeout (a turn wait that never ends fails the item, not the session)."""
    first, second = _fresh(D, causal, pair, case, seed=41, runs=2, timeout=900)
    assert first == second
