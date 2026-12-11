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
non-deterministic package), the routing table and its host sequences, the route of a call (on each architecture
``variant`` and ``fused_record`` give each call of a list measured on GB200, GB300 and VR200 its measured route; the
longest-walk-first record on the calls of its measurement on each architecture and on both sides of each bound of
its pieces; a call that both packages route to a one-launch build takes the same build in both, here its
longest-walk-first record where this package's pieces hold the call; the one-launch pieces this version adds or widens:
each call they change takes its measured record, and the calls next to it and the calls that the release A/B measured
slower than 0.2.1 keep theirs), the release bands of the 1-CTA main kernel by value and at their edges, the ticket
sections (``det_sections``), the workspace sizes, the stage launchers' positional launch of every record (the FFI
arguments and grid), the build manifest, and no environment read.
The planes route without a device: its records (the PDL postprocess records among them) and variants, its rule
(``planes_variant`` over the sizes of ``DD_WIDE``, read first, then the boxes of ``DD_S_REGION``, then
``planes_split`` over ``DD_REGION``, ``DD_CTAS`` and the workspace cap) on a grid of calls and on every listed call;
the sizes of ``DD_WIDE`` above the workspace cap on ``sm_107a`` in every batch split of their heads, the calls next to
them and the workspace their backward passes when an allocation fails; the pieces of ``DD_REGION`` without
the boxes on the calls measured on GB200, GB300 and VR200, next to the bounds of the region of each architecture and
at the CTA caps of ``DD_CTAS`` (on ``sm_103a`` also the calls whose S its second cap changes, and their neighbours);
the boxes on the calls of the q_split measurement (the S measured fastest, or the route of 0.2.1 kept), on calls
between measured calls inside a box (its S), next to the boxes and on the calls that the release A/B measured slower
than 0.2.1 (the route of 0.2.1), and on both sides of each box bound; and the backward with meta operands: the planes
route read before the one-launch route and without the SM count, and the workspace it passes to ``run_with_workspace``.
The one-key-block route without a device: ``direct_record`` (one rule with the non-deterministic package) on both sides
of each bound for 148, 152 and 212 SMs, in every split of ``B * H`` and next to its domain; its record; the backward
with meta operands (one launch of the record with the outputs it returns, read after the one-launch route and with the
SM count), and the positional launch of the record.

On SM100 / SM103 / SM107: the backward judged against the naive BF16 tier (``tests/cake_naive.py``) on the cases of
every variant and of the one-launch route, and on the shipped route of calls that take the longest-walk-first records
on the architecture of their measurement, GB200, GB300 or VR200 (their bits also the same over twenty calls; four of
them with the same bits and the same one-launch records whatever SM count the backend reads, while on the 1-CTA
route the release form follows the SM count); the
bits of every route the same over twenty calls in one process and in a
second process, through the host sequence, ``run_with_workspace`` and the stage launchers, on a side stream, in a
CUDA-graph replay, under ``torch.use_deterministic_algorithms(True)``, with the caching allocator's blocks poisoned,
with one caller-owned turn workspace reused (it reads 0 after every call), and while another stream keeps the GPU
busy; calls with more (head, batch) pairs or key blocks than SMs finish within a process timeout.  Each of the five
planes variants, forced on small calls (one key pair, query ranges of unequal lengths, two batches of three heads,
one query tile), and the shipped planes route of small calls measured on GB200, GB300 and VR200 and of one size of
``DD_WIDE`` (1 GiB of planes) on VR200: the naive BF16 tier
and the same bits over twenty calls; on a side stream, in a CUDA-graph replay, under
``torch.use_deterministic_algorithms(True)`` and through ``run_with_workspace`` on a poisoned workspace whose arrival
words read the pair count after every call, the bits of ``run``.  The one-key-block record, forced on six calls of
128 keys: the naive BF16 tier and the same bits over twenty calls, on two other streams, in a CUDA-graph replay and with
the caching allocator's blocks poisoned; the call of 608 CTAs on the route of the device's architecture and SM count.

The turn scout: without a device, its records and variants (the records of the variant without the scout, the main
record's ``_scout`` build in its place) and its rule (``variant`` on ``SCOUT_ARCHES`` for a causal 1-CTA call with at
least ``SCOUT_LEAST_KV`` keys, in both release forms, on all three architectures; fewer keys, no mask and the pair
route keep their keys).  On SM100 / SM103 / SM107, causal calls of 16 and 18 key blocks in both release forms: the
scout records write the bytes of the records without the scout, and the backward on its route gives them over twenty
calls and in a CUDA-graph replay and meets the naive BF16 tier; two such calls also run the bit tests of every route.

The causal backward with FP32 ``dk`` and ``dv`` (``dkv_fp32=True``): without a device, the FP32 dK / dV build of
each causal main record (``DKV_F32_OF``) and, with meta operands, the call's launches (the variant's preprocess, FP32
main build and postprocess through the stage launchers; never the planes or one-launch route or a host sequence), an
empty batch and a variant without an FP32 build.  On SM100 / SM103 / SM107, on the 1-CTA route in its immediate form,
in its delayed form where the architecture has a release band, and on the pair route where it has a causal pair
region: ``dq``, ``dk`` and ``dv`` meet the tier (``dk`` and ``dv`` at FP32), a second call gives the same bytes, and
``dq`` and ``dk`` and ``dv`` rounded to BF16 are the bytes of the BF16 records' outputs.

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
# The SM count of GB300, the device of the ``sm_103a`` measurements.
GB300_SMS = 152
# The SM count of VR200, the device of the ``sm_107a`` measurements.
VR200_SMS = 212
# The SM count of GB200, the device of the ``sm_100a`` measurements.
GB200_SMS = 152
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
# The causal 1-CTA main records' turn-scout builds, in both release forms, and their RECORD_OF keys: the key of the
# record without the scout, then "scout".
SCOUT_MAINS = (
    "bwd_main_causal_scout",
    "bwd_main_hd64_causal_scout",
    "bwd_main_causal_delayed_scout",
    "bwd_main_hd64_causal_delayed_scout",
)
SCOUT_VARIANTS = (
    (128, True, False, "scout"),
    (64, True, False, "scout"),
    (128, True, False, "delayed", "scout"),
    (64, True, False, "delayed", "scout"),
)
# The causal variants, and the FP32 dK / dV build of each one's main record (``DKV_F32_OF``): the same kernel, its dQ
# adds in the same turns, storing ``dK`` (times the softmax scale) and ``dV`` as FP32 ``[B, Skv, H, D]``, unrounded.
# A ``dkv_fp32=True`` call runs it in place of its variant's main record.  A turn-scout main record maps to the FP32
# build of the record without the scout.
DKV_F32_VARIANTS = (
    (128, True, False),
    (64, True, False),
    (128, True, True),
    (128, True, False, "delayed"),
    (64, True, False, "delayed"),
    *SCOUT_VARIANTS,
)
DKV_F32_OF = {
    "bwd_main_causal": "bwd_main_causal_dkvf32",
    "bwd_main_hd64_causal": "bwd_main_hd64_causal_dkvf32",
    "bwd_main_2cta_causal": "bwd_main_2cta_causal_dkvf32",
    "bwd_main_causal_delayed": "bwd_main_causal_delayed_dkvf32",
    "bwd_main_hd64_causal_delayed": "bwd_main_hd64_causal_delayed_dkvf32",
    "bwd_main_causal_scout": "bwd_main_causal_dkvf32",
    "bwd_main_hd64_causal_scout": "bwd_main_hd64_causal_dkvf32",
    "bwd_main_causal_delayed_scout": "bwd_main_causal_delayed_dkvf32",
    "bwd_main_hd64_causal_delayed_scout": "bwd_main_hd64_causal_delayed_dkvf32",
}
# The planes route's records: its preprocess, the 2-CTA main kernel's planes build per q_split S and the postprocess's
# planes build per (S, fold slice width W), and its RECORD_OF keys (128, False, True, "planes", S, W), in their order.
PLANES_PRE = "bwd_pre_dqplanes"
PLANES_MAINS = {
    1: "bwd_main_2cta_dqplanes",
    2: "bwd_main_2cta_dqplanes_qsplit2",
    4: "bwd_main_2cta_dqplanes_qsplit4",
    8: "bwd_main_2cta_dqplanes_qsplit8",
}
PLANES_POSTS = {
    (1, 32): "bwd_post_dqplanes",
    (1, 16): "bwd_post_dqplanes_slice16",
    (2, 32): "bwd_post_dqplanes_qsplit2",
    (4, 32): "bwd_post_dqplanes_qsplit4",
    (8, 32): "bwd_post_dqplanes_qsplit8",
}
PLANES_VARIANTS = tuple((128, False, True, "planes", split, width) for split, width in PLANES_POSTS)
PLANES_RECORDS = (PLANES_PRE, *PLANES_MAINS.values(), *PLANES_POSTS.values())
# The non-deterministic package's own longest-first main record (its key (128, True, False, "lpt")): this package does
# not ship it.
NONDET_LPT_MAINS = ("bwd_main_causal_lpt",)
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
    """Every record serves one stage on the three architectures, never cooperative, and with PDL exactly when it is a
    postprocess record of the planes route; the deterministic records take the turn words, the work ticket and (the
    main kernels) the ticket sections, then the key-block count (1-CTA) or the pair count (2-CTA, clusters of two
    CTAs); the accumulator postprocess and one-launch records are the non-deterministic package's records.  The planes
    records take the arrival words and no accumulator, turn word or ticket: the main kernels (clusters of two CTAs)
    and the postprocess records the dQ planes, and with ``q_split`` above 1 the dK / dV partials.  The FP32 dK / dV
    builds of ``DKV_F32_OF`` are records too, and so are the causal 1-CTA main records' turn-scout builds, each with
    the argument plan and launch of the record without the scout (its few more shared-memory bytes fit the same
    dynamic shared memory) and a program of its own.  The non-deterministic package's split and longest-first main
    records are its own."""
    lpt = {nondet_jit.RECORD_OF[key][1] for key in nondet_jit.RECORD_OF if key[-1] == "lpt"}
    assert lpt == set(NONDET_LPT_MAINS) and not lpt & set(cake_jit.MODULES)
    nondet = {name for name in nondet_jit.MODULES if "qsplit" not in name and name not in lpt}
    dkv_f32 = set(cake_jit.DKV_F32_OF.values())
    own = set(DELAYED_MAINS) | set(SCOUT_MAINS) | set(PLANES_RECORDS)
    assert set(cake_jit.MODULES) == nondet | own | dkv_f32
    for name in SCOUT_MAINS:
        mine, twin = cake_jit.MODULES[name], cake_jit.MODULES[name.removesuffix("_scout")]
        assert mine["arg_plan"] == twin["arg_plan"] and mine["launch"] == twin["launch"], name
        assert mine["library"] != twin["library"], name
    pdl = set(PLANES_POSTS.values())
    for name, rec in cake_jit.MODULES.items():
        assert rec["stage"] in STAGES, name
        assert name == rec["stage"] or name.startswith(rec["stage"] + "_"), name
        assert tuple(rec["arches"]) == ARCHES, name
        assert rec["ffi_entry"] == "run", name
        assert rec["launch"]["cooperative"] is False and rec["launch"]["use_pdl"] is (name in pdl), name
        assert [kind for kind, _ in rec["arg_plan"]][-3:] == ["grid", "grid", "grid"], name
        assert rec["library"].startswith(cake_jit.LIBRARY_PREFIX + "_"), name
        assert rec["kernel_symbol"] == "kernel_" + rec["library"], name
    for name in ("bwd_pre", "bwd_pre_hd64"):
        assert _plan(name) == PRE_PLAN, name
    for name in (*ONE_CTA_MAINS, *DELAYED_MAINS, *SCOUT_MAINS):
        assert _plan(name) == (*MAIN_PLAN, "det_kv_blocks"), name
        assert tuple(cake_jit.MODULES[name]["launch"]["cluster"]) == (1, 1, 1), name
    for name in PAIR_MAINS:
        assert _plan(name) == (*MAIN_PLAN, "det_pairs"), name
        assert tuple(cake_jit.MODULES[name]["launch"]["cluster"]) == (2, 1, 1), name
    for name in VERBATIM:
        mine, theirs = cake_jit.MODULES[name], nondet_jit.MODULES[name]
        assert mine["library"][-20:] == theirs["library"][-20:], name
        assert mine["arg_plan"] == theirs["arg_plan"] and mine["launch"] == theirs["launch"], name
    unused = {"dQ_accum", "dQ_turn", "dQ_ticket"}
    for name in PLANES_RECORDS:
        buffers = {key for kind, key in cake_jit.MODULES[name]["arg_plan"] if kind == "buffer"}
        assert "dQ_arrive" in buffers and not unused & buffers, (name, sorted(buffers))
    for split, name in PLANES_MAINS.items():
        buffers = {key for kind, key in cake_jit.MODULES[name]["arg_plan"] if kind == "buffer"}
        assert tuple(cake_jit.MODULES[name]["launch"]["cluster"]) == (2, 1, 1), name
        assert "dQ_part" in buffers and ({"dK_part", "dV_part"} <= buffers) == (split > 1), (name, sorted(buffers))
    for (split, _), name in PLANES_POSTS.items():
        buffers = {key for kind, key in cake_jit.MODULES[name]["arg_plan"] if kind == "buffer"}
        assert {"dQ_part", "dQ"} <= buffers, (name, sorted(buffers))
        assert ({"dK_part", "dV_part", "dK", "dV"} <= buffers) == (split > 1), (name, sorted(buffers))


@pytest.mark.cpu_only
def test_routing_table_names_three_records_per_variant() -> None:
    """``RECORD_OF`` holds the six variants of the non-deterministic package without its split and longest-first
    variants, then the delayed release form of each 1-CTA variant, then the turn-scout form of each causal 1-CTA
    variant in both release forms, then the five planes variants; a 2-CTA main stage of the pair route goes with the
    pair-row postprocess and no other; a scout variant names the records of the variant without the scout, its main
    record's ``_scout`` build in place of the main record; a planes variant names the planes preprocess, the planes
    main kernel of its ``q_split`` and the planes postprocess of its ``q_split`` and fold slice width; each host
    sequence runs its variant's records; no variant names a one-launch record; every record no variant names is a
    one-launch record, an FP32 dK / dV build of ``DKV_F32_OF`` or the one-key-block main record."""
    assert list(cake_jit.RECORD_OF) == [*VARIANTS, *DELAYED_VARIANTS, *SCOUT_VARIANTS, *PLANES_VARIANTS]
    assert cake_jit.DELAYED == {(D, causal) for D, causal, _, _ in DELAYED_VARIANTS}
    assert cake_jit.SCOUTED == {key[:-1] for key in SCOUT_VARIANTS}
    for key, (pre, main, post) in cake_jit.RECORD_OF.items():
        stages = tuple(cake_jit.MODULES[name]["stage"] for name in (pre, main, post))
        assert stages == ("bwd_pre", "bwd_main", "bwd_post"), key
        assert (main in PAIR_MAINS) == (post == "bwd_post_pair"), key
        if key in PLANES_VARIANTS:
            split, width = key[4:]
            assert (pre, main, post) == (PLANES_PRE, PLANES_MAINS[split], PLANES_POSTS[(split, width)]), key
        elif key in SCOUT_VARIANTS:
            twin = cake_jit.RECORD_OF[key[:-1]]
            assert (pre, main, post) == (twin[0], f"{twin[1]}_scout", twin[2]), key
        elif len(key) == 4:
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
    assert cake_jit.DIRECT_RECORD not in used
    assert used | set(cake_jit.DKV_F32_OF.values()) | {cake_jit.DIRECT_RECORD} == set(cake_jit.MODULES)


@pytest.mark.cpu_only
def test_the_fp32_dkv_builds_of_the_causal_main_records() -> None:
    """``DKV_F32_OF`` maps exactly the main records of the causal ``RECORD_OF`` variants (``DKV_F32_VARIANTS``: the
    1-CTA route in both release forms at both head dimensions, with and without the turn scout, the pair route at
    128) to their FP32 dK / dV builds, each named ``<main>_dkvf32`` (``main`` without its ``_scout`` suffix: a scout
    record maps to the FP32 build of the record whose bits it keeps): a ``MODULES`` record of stage ``bwd_main`` on
    the main record's architectures with its kernel parameters and cluster, which no ``RECORD_OF`` variant and no
    host sequence names.  Without the delayed and scout records the table is the non-deterministic package's."""
    assert {variant for variant in cake_jit.RECORD_OF if variant[1]} == set(DKV_F32_VARIANTS)
    assert dict(cake_jit.DKV_F32_OF) == DKV_F32_OF
    assert set(DKV_F32_OF) == {cake_jit.RECORD_OF[variant][1] for variant in DKV_F32_VARIANTS}
    own = set(DELAYED_MAINS) | set(SCOUT_MAINS)
    immediate = {main: f32 for main, f32 in cake_jit.DKV_F32_OF.items() if main not in own}
    assert immediate == dict(nondet_jit.DKV_F32_OF)
    named = {name for records in cake_jit.RECORD_OF.values() for name in records}
    named |= {name for seq in cake_jit.SEQUENCES.values() for name in seq["records"]}
    for main, f32 in DKV_F32_OF.items():
        assert f32 == main.removesuffix("_scout") + "_dkvf32" and f32 not in named, (main, f32)
        assert f32 in cake_jit.MODULES, f"{f32} is not a record of MODULES"
        mine, theirs = cake_jit.MODULES[f32], cake_jit.MODULES[main]
        assert mine["stage"] == "bwd_main" and mine["arches"] == theirs["arches"], f32
        assert cake_backend.parameters(f32) == cake_backend.parameters(main), f32
        assert tuple(mine["launch"]["cluster"]) == tuple(theirs["launch"]["cluster"]), f32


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
# ``fused`` (the one-launch route), ``direct`` (the one-key-block route), ``pair``, ``1cta`` (the 1-CTA immediate form)
# and ``delayed`` (the 1-CTA delayed form).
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
    (8, 76, 128, 128, 64, False, "direct"),  # 608 CTAs: four whole waves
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
    # Since 0.2.4 this call takes the planes route of DD_WIDE, which the backward reads before these routes.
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

# Calls measured on GB200 (152 SMs) whose latest measured route is the route of the ``sm_100a`` tables, inside the
# ``sm_100a`` regions and release bands and next to some of their bounds: (B, H, Sq, Skv, D, causal, route), the route
# one of ``fused``, ``direct``, ``pair``, ``1cta`` and ``delayed`` (as for ``SM103A_ROUTES``).
SM100A_ROUTES: tuple[tuple[int, int, int, int, int, bool, str], ...] = (
    (1, 1, 16512, 16512, 128, False, "fused"),
    (1, 2, 128, 16512, 128, False, "fused"),
    (1, 34, 1024, 128, 128, False, "fused"),
    (1, 107, 512, 256, 128, False, "fused"),
    (3, 51, 128, 128, 128, False, "fused"),
    (5, 43, 128, 256, 128, False, "fused"),
    (7, 46, 128, 128, 128, False, "fused"),
    (1, 1, 16512, 16512, 64, False, "fused"),
    (1, 33, 1024, 1024, 64, False, "fused"),
    (2, 102, 256, 128, 64, False, "fused"),
    (1, 1, 256, 256, 128, True, "fused"),
    (1, 1, 512, 512, 128, True, "fused"),
    (1, 1, 16512, 16512, 128, True, "fused"),
    (1, 33, 1024, 1024, 128, True, "fused"),
    (2, 65, 256, 256, 128, True, "fused"),
    (7, 87, 256, 256, 128, True, "fused"),
    (8, 76, 256, 256, 128, True, "fused"),
    (8, 128, 512, 512, 128, True, "fused"),
    (1, 1, 16384, 16384, 64, True, "fused"),
    (1, 1, 16512, 16512, 64, True, "fused"),
    (1, 2, 16384, 16384, 64, True, "fused"),
    (1, 33, 1024, 1024, 64, True, "fused"),
    (1, 2, 16384, 8192, 128, False, "pair"),
    (1, 4, 8192, 4096, 128, False, "pair"),
    (1, 7, 4096, 8192, 128, False, "pair"),
    (1, 7, 8192, 16384, 128, False, "pair"),
    (1, 8, 4096, 7936, 128, False, "pair"),
    (1, 16, 2048, 1024, 128, False, "pair"),
    (1, 65, 1024, 1024, 128, False, "pair"),
    (1, 65, 16384, 16384, 128, False, "pair"),
    (2, 128, 4096, 8192, 128, False, "pair"),
    (2, 128, 16384, 16384, 128, False, "pair"),
    (1, 2, 16384, 16384, 128, True, "pair"),
    (1, 4, 8192, 8192, 128, True, "pair"),
    (1, 7, 3840, 3840, 128, True, "pair"),
    (1, 31, 1792, 1792, 128, True, "pair"),
    (1, 65, 1792, 1792, 128, True, "pair"),
    (1, 65, 3840, 3840, 128, True, "pair"),
    (1, 65, 16384, 16384, 128, True, "pair"),
    (2, 128, 16384, 16384, 128, True, "pair"),
    (4, 32, 8192, 8192, 128, True, "pair"),
    (3, 43, 512, 128, 128, False, "1cta"),
    (4, 114, 128, 128, 128, False, "1cta"),
    (1, 10, 2048, 2048, 64, False, "1cta"),
    (1, 16, 2048, 1024, 64, False, "1cta"),
    (1, 38, 2048, 2048, 64, False, "1cta"),
    (8, 76, 128, 128, 64, False, "direct"),  # 608 CTAs: four whole waves
    (1, 9, 2048, 2048, 128, True, "1cta"),
    (1, 10, 2048, 2048, 128, True, "1cta"),
    (1, 31, 1536, 1536, 128, True, "1cta"),
    (1, 9, 2048, 2048, 64, True, "1cta"),
    (1, 10, 2048, 2048, 64, True, "1cta"),
    (8, 76, 256, 256, 64, True, "1cta"),
    (1, 32, 1024, 2048, 128, False, "delayed"),
    (4, 32, 8320, 8320, 128, False, "delayed"),
    (8, 128, 1664, 1664, 128, False, "delayed"),
    (1, 10, 8192, 8192, 64, False, "delayed"),
    (1, 47, 1664, 1664, 64, False, "delayed"),
    (8, 32, 8192, 8192, 64, False, "delayed"),
    (8, 128, 512, 512, 64, False, "delayed"),
    (8, 128, 16384, 16384, 64, False, "delayed"),
    (1, 32, 8320, 8320, 128, True, "delayed"),
    (1, 94, 1664, 1664, 128, True, "delayed"),
    (8, 128, 1664, 1664, 128, True, "delayed"),
    (3, 51, 1024, 1024, 64, True, "delayed"),
    (8, 32, 8192, 8192, 64, True, "delayed"),
    (8, 128, 16384, 16384, 64, True, "delayed"),
)


def _route_name(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool, sms: int) -> str:
    """The route of a call by ``fused_record``, ``direct_record`` and ``variant``: ``fused``, ``direct``, ``pair``,
    ``1cta`` or ``delayed`` (the turn scout aside: it keeps the release form)."""
    if cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal) is not None:
        return "fused"
    if cake_jit.direct_record(arch, B, H, Sq, Skv, D, causal, sms) is not None:
        return "direct"
    key = cake_jit.variant(D, causal, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch, sms=sms)
    if key[2]:
        return "pair"
    return "delayed" if "delayed" in key else "1cta"


@pytest.mark.cpu_only
def test_the_sm_103a_route_of_a_measured_call_is_its_measured_route() -> None:
    """On ``sm_103a`` (GB300, 152 SMs) ``fused_record``, ``direct_record`` and ``variant`` give each call of
    ``SM103A_ROUTES`` the route its measurement picked: the one-launch, one-key-block, pair, 1-CTA immediate and 1-CTA
    delayed routes, inside the ``sm_103a`` regions and release bands and next to some of their bounds."""
    for B, H, Sq, Skv, D, causal, route in SM103A_ROUTES:
        got = _route_name("sm_103a", B, H, Sq, Skv, D, causal, GB300_SMS)
        assert got == route, (B, H, Sq, Skv, D, causal, got)
    assert {route for *_, route in SM103A_ROUTES} == {"fused", "direct", "pair", "1cta", "delayed"}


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
# Calls of the longest-walk-first measurement on GB200 (``sm_100a``) that the longest-walk-first record beat
# the shipped route on in every paired round, with CUDA graphs and eager, and that a piece holds: each takes
# ``FUSED_LPT_OF[(D, causal)]``.  A second measurement of causal calls, with the same rule, is marked.  (B, H, Sq, Skv,
# D, causal).
SM100A_LPT: tuple[tuple[int, int, int, int, int, bool], ...] = (
    (1, 1, 8192, 8192, 128, True),  # 128 CTAs
    (1, 2, 8192, 8192, 128, True),  # 256 CTAs
    (1, 4, 4096, 4096, 128, True),  # 256 CTAs
    (1, 8, 2048, 2048, 128, True),  # 256 CTAs
    (1, 32, 512, 512, 128, True),  # 256 CTAs; second measurement
    (1, 16, 1024, 1024, 128, True),  # 256 CTAs; second measurement
    (1, 2, 8192, 8192, 64, True),  # 256 CTAs
    (1, 4, 4096, 4096, 64, True),  # 256 CTAs
    (1, 8, 2048, 2048, 64, True),  # 256 CTAs
    (1, 2, 256, 16384, 64, False),  # 260 CTAs, outside the region
    (1, 2, 512, 16384, 64, False),  # 264 CTAs, outside the region
    (1, 4, 128, 8192, 64, False),  # 260 CTAs, outside the region
    (1, 4, 128, 9728, 64, False),  # 308 CTAs, outside the region
    (1, 4, 128, 13568, 64, False),  # 428 CTAs, outside the region
    (1, 4, 128, 16384, 64, False),  # 516 CTAs, outside the region
    (1, 4, 256, 8192, 64, False),  # 264 CTAs, outside the region
    (1, 4, 256, 9728, 64, False),  # 312 CTAs, outside the region
    (1, 4, 256, 13568, 64, False),  # 432 CTAs, outside the region
    (1, 4, 256, 16384, 64, False),  # 520 CTAs, outside the region
    (1, 4, 512, 8192, 64, False),  # 272 CTAs, outside the region
    (1, 4, 512, 9728, 64, False),  # 320 CTAs, outside the region
    (1, 4, 512, 13568, 64, False),  # 440 CTAs, outside the region
    (1, 4, 512, 16384, 64, False),  # 528 CTAs, outside the region
    (1, 8, 128, 4096, 64, False),  # 264 CTAs, outside the region
    (1, 8, 128, 8192, 64, False),  # 520 CTAs, outside the region
    (1, 8, 128, 9728, 64, False),  # 616 CTAs, outside the region
    (1, 8, 128, 13568, 64, False),  # 856 CTAs, outside the region
    (1, 8, 128, 16384, 64, False),  # 1032 CTAs, outside the region
    (1, 8, 256, 4096, 64, False),  # 272 CTAs, outside the region
    (1, 8, 256, 8192, 64, False),  # 528 CTAs, outside the region
    (1, 8, 256, 9728, 64, False),  # 624 CTAs, outside the region
    (1, 8, 256, 13568, 64, False),  # 864 CTAs, outside the region
    (1, 8, 256, 16384, 64, False),  # 1040 CTAs, outside the region
    (1, 8, 512, 4096, 64, False),  # 288 CTAs, outside the region
    (1, 8, 512, 8192, 64, False),  # 544 CTAs, outside the region
    (1, 8, 512, 9728, 64, False),  # 640 CTAs, outside the region
    (1, 8, 512, 13568, 64, False),  # 880 CTAs, outside the region
    (1, 8, 512, 16384, 64, False),  # 1056 CTAs, outside the region
    (1, 16, 128, 2048, 64, False),  # 272 CTAs, outside the region
    (1, 16, 128, 4096, 64, False),  # 528 CTAs, outside the region
    (1, 16, 128, 8192, 64, False),  # 1040 CTAs, outside the region
    (1, 16, 128, 9728, 64, False),  # 1232 CTAs, outside the region
    (1, 16, 128, 13568, 64, False),  # 1712 CTAs, outside the region
    (1, 16, 128, 16384, 64, False),  # 2064 CTAs, outside the region
    (1, 16, 256, 2048, 64, False),  # 288 CTAs, outside the region
    (1, 16, 256, 4096, 64, False),  # 544 CTAs, outside the region
    (1, 16, 256, 8192, 64, False),  # 1056 CTAs, outside the region
    (1, 16, 256, 9728, 64, False),  # 1248 CTAs, outside the region
    (1, 16, 256, 13568, 64, False),  # 1728 CTAs, outside the region
    (1, 16, 256, 16384, 64, False),  # 2080 CTAs, outside the region
    (1, 16, 512, 2048, 64, False),  # 320 CTAs, outside the region
    (1, 16, 512, 4096, 64, False),  # 576 CTAs, outside the region
    (1, 16, 512, 8192, 64, False),  # 1088 CTAs, outside the region
    (1, 16, 512, 9728, 64, False),  # 1280 CTAs, outside the region
    (1, 16, 512, 13568, 64, False),  # 1760 CTAs, outside the region
    (1, 16, 512, 16384, 64, False),  # 2112 CTAs, outside the region
    (1, 1, 2048, 16384, 128, False),  # 144 CTAs
    (1, 1, 4096, 16384, 128, False),  # 160 CTAs
    (1, 2, 2048, 16384, 128, False),  # 288 CTAs
    (1, 4, 1024, 8192, 128, False),  # 288 CTAs
    (1, 4, 2048, 4096, 128, False),  # 192 CTAs
    (1, 4, 4096, 1024, 128, False),  # 160 CTAs
    (1, 4, 8192, 1024, 128, False),  # 288 CTAs
    (1, 8, 1024, 2048, 128, False),  # 192 CTAs
    (1, 8, 2048, 512, 128, False),  # 160 CTAs
    (1, 8, 2048, 1024, 128, False),  # 192 CTAs
    (1, 8, 4096, 512, 128, False),  # 288 CTAs
    (1, 16, 256, 2048, 128, False),  # 288 CTAs
    (1, 16, 512, 1024, 128, False),  # 192 CTAs
    (1, 16, 1024, 256, 128, False),  # 160 CTAs
    (1, 16, 1024, 512, 128, False),  # 192 CTAs
    (1, 16, 2048, 256, 128, False),  # 288 CTAs
    (1, 128, 512, 128, 128, False),  # 640 CTAs
)
# The other calls of that measurement and the record each takes: measured slower, without a reading, or measured faster
# but in no piece: a piece holding it would hold a slower call, or the call ran slower than with 0.2.0 when the two
# packages were timed on the same GPU.  (B, H, Sq, Skv, D, causal, record).
SM100A_NOT_LPT: tuple[tuple[int, int, int, int, int, bool, str | None], ...] = (
    (1, 1, 4096, 4096, 128, True, "bwd_fused_causal"),  # 64 CTAs, measured faster, in no piece: slower than 0.2.0
    (1, 3, 4096, 4096, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 4, 3072, 3072, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 6, 2048, 2048, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 1, 1024, 1024, 128, True, "bwd_fused_causal"),  # 16 CTAs, measured slower
    (1, 1, 2048, 2048, 128, True, "bwd_fused_causal"),  # 32 CTAs, measured slower
    (1, 1, 3072, 3072, 128, True, "bwd_fused_causal"),  # 48 CTAs, measured slower
    (1, 1, 6144, 6144, 128, True, "bwd_fused_causal"),  # 96 CTAs, measured slower
    (1, 2, 1024, 1024, 128, True, "bwd_fused_causal"),  # 32 CTAs, measured slower
    (1, 2, 2048, 2048, 128, True, "bwd_fused_causal"),  # 64 CTAs, measured slower
    (1, 2, 3072, 3072, 128, True, "bwd_fused_causal"),  # 96 CTAs, measured slower
    (1, 2, 4096, 4096, 128, True, "bwd_fused_causal"),  # 128 CTAs, measured slower
    (1, 2, 6144, 6144, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured slower
    (1, 3, 1024, 1024, 128, True, "bwd_fused_causal"),  # 48 CTAs, measured slower
    (1, 3, 2048, 2048, 128, True, "bwd_fused_causal"),  # 96 CTAs, measured slower
    (1, 3, 3072, 3072, 128, True, "bwd_fused_causal"),  # 144 CTAs, measured slower
    (1, 4, 1024, 1024, 128, True, "bwd_fused_causal"),  # 64 CTAs, measured slower
    (1, 4, 2048, 2048, 128, True, "bwd_fused_causal"),  # 128 CTAs, measured slower
    (1, 8, 1024, 1024, 128, True, "bwd_fused_causal"),  # 128 CTAs, measured slower
    (1, 6, 1024, 1024, 128, True, "bwd_fused_causal"),  # 96 CTAs, no reading
    (1, 31, 512, 512, 128, True, "bwd_fused_causal"),  # 248 CTAs, second measurement: faster, in no piece
    (1, 33, 512, 512, 128, True, "bwd_fused_causal"),  # 264 CTAs, second measurement: not faster in every round
    (1, 32, 384, 384, 128, True, "bwd_fused_causal"),  # 192 CTAs, second measurement: faster, in no piece
    (1, 32, 640, 640, 128, True, "bwd_fused_causal"),  # 320 CTAs, second measurement: not faster in every round
    (1, 3, 4096, 4096, 64, True, "bwd_fused_hd64_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 4, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 6, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 1, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 16 CTAs, measured slower
    (1, 1, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 32 CTAs, measured slower
    (1, 1, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 48 CTAs, measured slower
    (1, 1, 4096, 4096, 64, True, "bwd_fused_hd64_causal"),  # 64 CTAs, measured slower
    (1, 1, 6144, 6144, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 1, 8192, 8192, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 2, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 32 CTAs, measured slower
    (1, 2, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 64 CTAs, measured slower
    (1, 2, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 2, 4096, 4096, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 2, 6144, 6144, 64, True, "bwd_fused_hd64_causal"),  # 192 CTAs, measured slower
    (1, 3, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 48 CTAs, measured slower
    (1, 3, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 3, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 144 CTAs, measured slower
    (1, 4, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 64 CTAs, measured slower
    (1, 4, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 6, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 8, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 2, 1024, 16384, 128, False, "bwd_fused"),  # 272 CTAs, measured faster, in no piece: slower than 0.2.0
    (1, 4, 8192, 256, 128, False, "bwd_fused"),  # 264 CTAs, measured faster, in no piece
    (1, 4, 8192, 512, 128, False, "bwd_fused"),  # 272 CTAs, measured faster, in no piece
    (1, 8, 4096, 256, 128, False, "bwd_fused"),  # 272 CTAs, measured faster, in no piece
    (1, 1, 256, 256, 128, False, "bwd_fused"),  # 4 CTAs, measured slower
    (1, 1, 256, 512, 128, False, "bwd_fused"),  # 6 CTAs, measured slower
    (1, 1, 256, 1024, 128, False, "bwd_fused"),  # 10 CTAs, measured slower
    (1, 1, 256, 2048, 128, False, "bwd_fused"),  # 18 CTAs, measured slower
    (1, 1, 512, 256, 128, False, "bwd_fused"),  # 6 CTAs, measured slower
    (1, 1, 512, 512, 128, False, "bwd_fused"),  # 8 CTAs, measured slower
    (1, 1, 512, 1024, 128, False, "bwd_fused"),  # 12 CTAs, measured slower
    (1, 1, 512, 2048, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 1, 1024, 256, 128, False, "bwd_fused"),  # 10 CTAs, measured slower
    (1, 1, 1024, 512, 128, False, "bwd_fused"),  # 12 CTAs, measured slower
    (1, 1, 1024, 1024, 128, False, "bwd_fused"),  # 16 CTAs, measured slower
    (1, 1, 1024, 2048, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 1, 1024, 4096, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 1, 1024, 8192, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 1, 1024, 16384, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 1, 2048, 256, 128, False, "bwd_fused"),  # 18 CTAs, measured slower
    (1, 1, 2048, 512, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 1, 2048, 1024, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 1, 2048, 2048, 128, False, "bwd_fused"),  # 32 CTAs, measured slower
    (1, 1, 2048, 4096, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 1, 2048, 8192, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 1, 4096, 256, 128, False, "bwd_fused"),  # 34 CTAs, measured slower
    (1, 1, 4096, 512, 128, False, "bwd_fused"),  # 36 CTAs, measured slower
    (1, 1, 4096, 1024, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 1, 8192, 256, 128, False, "bwd_fused"),  # 66 CTAs, measured slower
    (1, 1, 8192, 512, 128, False, "bwd_fused"),  # 68 CTAs, measured slower
    (1, 1, 8192, 1024, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 1, 16384, 256, 128, False, "bwd_fused"),  # 130 CTAs, measured slower
    (1, 1, 16384, 512, 128, False, "bwd_fused"),  # 132 CTAs, measured slower
    (1, 1, 16384, 1024, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 2, 256, 256, 128, False, "bwd_fused"),  # 8 CTAs, measured slower
    (1, 2, 256, 512, 128, False, "bwd_fused"),  # 12 CTAs, measured slower
    (1, 2, 256, 1024, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 2, 256, 2048, 128, False, "bwd_fused"),  # 36 CTAs, measured slower
    (1, 2, 512, 512, 128, False, "bwd_fused"),  # 16 CTAs, measured slower
    (1, 2, 512, 1024, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 2, 512, 2048, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 2, 1024, 256, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 2, 1024, 512, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 2, 1024, 1024, 128, False, "bwd_fused"),  # 32 CTAs, measured slower
    (1, 2, 1024, 2048, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 2, 1024, 4096, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 2, 1024, 8192, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 2, 2048, 256, 128, False, "bwd_fused"),  # 36 CTAs, measured slower
    (1, 2, 2048, 512, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 2, 2048, 1024, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 2, 2048, 2048, 128, False, "bwd_fused"),  # 64 CTAs, measured slower
    (1, 2, 2048, 4096, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 2, 2048, 8192, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 2, 4096, 256, 128, False, "bwd_fused"),  # 68 CTAs, measured slower
    (1, 2, 4096, 512, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 2, 4096, 1024, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 2, 8192, 256, 128, False, "bwd_fused"),  # 132 CTAs, measured slower
    (1, 2, 8192, 512, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 2, 8192, 1024, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 2, 16384, 256, 128, False, "bwd_fused"),  # 260 CTAs, measured slower
    (1, 2, 16384, 512, 128, False, "bwd_fused"),  # 264 CTAs, measured slower
    (1, 2, 16384, 1024, 128, False, "bwd_fused"),  # 272 CTAs, measured slower
    (1, 3, 4096, 8192, 128, False, "bwd_fused"),  # 288 CTAs, measured slower
    (1, 4, 128, 4096, 128, False, "bwd_fused"),  # 132 CTAs, measured slower
    (1, 4, 256, 256, 128, False, "bwd_fused"),  # 16 CTAs, measured slower
    (1, 4, 256, 512, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 4, 256, 1024, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 4, 256, 2048, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 4, 512, 256, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 4, 512, 512, 128, False, "bwd_fused"),  # 32 CTAs, measured slower
    (1, 4, 512, 1024, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 4, 512, 2048, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 4, 1024, 256, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 4, 1024, 512, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 4, 1024, 1024, 128, False, "bwd_fused"),  # 64 CTAs, measured slower
    (1, 4, 1024, 2048, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 4, 1024, 4096, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 4, 2048, 256, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 4, 2048, 512, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 4, 2048, 1024, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 4, 2048, 2048, 128, False, "bwd_fused"),  # 128 CTAs, measured slower
    (1, 4, 4096, 256, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 4, 4096, 512, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 8, 256, 256, 128, False, "bwd_fused"),  # 32 CTAs, measured slower
    (1, 8, 256, 512, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 8, 256, 1024, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 8, 256, 2048, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 8, 512, 256, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 8, 512, 512, 128, False, "bwd_fused"),  # 64 CTAs, measured slower
    (1, 8, 512, 1024, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 8, 512, 2048, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 8, 1024, 256, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 8, 1024, 512, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 8, 1024, 1024, 128, False, "bwd_fused"),  # 128 CTAs, measured slower
    (1, 8, 2048, 256, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 8, 2048, 2048, 128, False, "bwd_fused"),  # 256 CTAs, measured slower
    (1, 16, 256, 512, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 16, 256, 1024, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 16, 512, 256, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 16, 512, 512, 128, False, "bwd_fused"),  # 128 CTAs, measured slower
    (1, 16, 1024, 1024, 128, False, "bwd_fused"),  # 256 CTAs, measured slower
    (1, 160, 256, 256, 128, False, "bwd_fused"),  # 640 CTAs, measured slower
    (1, 2, 512, 256, 128, False, "bwd_fused"),  # 12 CTAs, no reading
    (1, 16, 256, 256, 128, False, "bwd_fused"),  # 64 CTAs, no reading
)
# Calls on both sides of each bound of each ``FUSED_LPT_REGION`` and ``FUSED_LPT_BEYOND`` piece of ``sm_100a`` (pieces
# counted from 0 in the order of their table) and the record each takes: (B, H, Sq, Skv, D, causal, record).
SM100A_LPT_EDGES: tuple[tuple[int, int, int, int, int, bool, str | None], ...] = (
    (1, 2, 8192, 8192, 128, True, "bwd_fused_causal_lpt"),  # 256 CTAs; piece 0: least_ctas, inside
    (1, 1, 8192, 8192, 128, True, "bwd_fused_causal_lpt"),  # 128 CTAs; piece 0: least_ctas, outside, inside piece 1
    (1, 3, 8192, 8192, 128, True, None),  # 384 CTAs; piece 0: most_ctas, outside, outside the region
    (1, 8, 2048, 2048, 128, True, "bwd_fused_causal_lpt"),  # 256 CTAs; piece 0: inside
    (1, 16, 1024, 1024, 128, True, "bwd_fused_causal_lpt"),  # 256 CTAs; piece 0: inside
    (1, 32, 512, 512, 128, True, "bwd_fused_causal_lpt"),  # 256 CTAs; piece 0: least_sq, inside
    (1, 64, 256, 256, 128, True, "bwd_fused_causal"),  # 256 CTAs; piece 0: least_sq, outside
    (1, 31, 512, 512, 128, True, "bwd_fused_causal"),  # 248 CTAs; piece 0: least_ctas, outside
    (1, 33, 512, 512, 128, True, "bwd_fused_causal"),  # 264 CTAs; piece 0: most_ctas, outside
    (1, 2, 4096, 4096, 128, True, "bwd_fused_causal"),  # 128 CTAs; piece 1: least_sq, outside
    (1, 2, 8192, 8192, 64, True, "bwd_fused_hd64_causal_lpt"),  # 256 CTAs; piece 0: least_ctas, inside
    (1, 1, 8192, 8192, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs; piece 0: least_ctas, outside
    (1, 3, 8192, 8192, 64, True, None),  # 384 CTAs; piece 0: most_ctas, outside, outside the region
    (1, 8, 2048, 2048, 64, True, "bwd_fused_hd64_causal_lpt"),  # 256 CTAs; piece 0: least_sq, inside
    (1, 16, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 256 CTAs; piece 0: least_sq, outside
    (1, 16, 1024, 256, 128, False, "bwd_fused_lpt"),  # 160 CTAs; piece 0: least_ctas, inside
    (1, 15, 1024, 256, 128, False, "bwd_fused"),  # 150 CTAs; piece 0: least_ctas, outside
    (1, 19, 1024, 256, 128, False, "bwd_fused_lpt"),  # 190 CTAs; piece 0: most_ctas, inside
    (1, 20, 1024, 256, 128, False, "bwd_fused"),  # 200 CTAs; piece 0: most_ctas, outside
    (1, 18, 896, 256, 128, False, "bwd_fused"),  # 162 CTAs; piece 0: least_sq, outside
    (1, 16, 1024, 512, 128, False, "bwd_fused_lpt"),  # 192 CTAs; piece 0: sq_per_skv, inside
    (1, 14, 1024, 640, 128, False, "bwd_fused"),  # 182 CTAs; piece 0: sq_per_skv, outside
    (1, 16, 256, 2048, 128, False, "bwd_fused_lpt"),  # 288 CTAs; piece 1: least_ctas, inside
    (1, 15, 256, 2048, 128, False, "bwd_fused"),  # 270 CTAs; piece 1: least_ctas, outside
    (1, 17, 256, 2048, 128, False, "bwd_fused"),  # 306 CTAs; piece 1: most_ctas, outside
    (1, 18, 256, 1792, 128, False, "bwd_fused"),  # 288 CTAs; piece 1: skv_per_sq, outside
    (1, 58, 512, 128, 128, False, "bwd_fused_lpt"),  # 290 CTAs; piece 2: least_ctas, inside
    (1, 57, 512, 128, 128, False, "bwd_fused"),  # 285 CTAs; piece 2: least_ctas, outside
    (1, 128, 512, 128, 128, False, "bwd_fused_lpt"),  # 640 CTAs; piece 2: most_ctas, inside
    (1, 129, 512, 128, 128, False, None),  # 645 CTAs; piece 2: most_ctas, outside, outside the region
    (1, 106, 512, 256, 128, False, "bwd_fused"),  # 636 CTAs; piece 2: sq_per_skv, outside
    (1, 16, 512, 1024, 128, False, "bwd_fused_lpt"),  # 192 CTAs; piece 3: least_ctas, inside
    (1, 15, 512, 1024, 128, False, "bwd_fused"),  # 180 CTAs; piece 3: least_ctas, outside
    (1, 17, 512, 1024, 128, False, "bwd_fused"),  # 204 CTAs; piece 3: most_ctas, outside
    (1, 24, 512, 512, 128, False, "bwd_fused"),  # 192 CTAs; piece 3: skv_per_sq, outside
    (1, 1, 2048, 16384, 128, False, "bwd_fused_lpt"),  # 144 CTAs; piece 4: least_ctas, inside
    (1, 2, 2048, 16384, 128, False, "bwd_fused_lpt"),  # 288 CTAs; piece 4: most_ctas, outside, inside piece 1
    (1, 2, 2048, 7168, 128, False, "bwd_fused"),  # 144 CTAs; piece 4: skv_per_sq, outside
    (1, 1, 4096, 16384, 128, False, "bwd_fused_lpt"),  # 160 CTAs; piece 5: least_ctas, inside
    (1, 2, 4096, 16384, 128, False, None),  # 320 CTAs; piece 5: most_ctas, outside, outside the region
    (1, 2, 4096, 6144, 128, False, "bwd_fused"),  # 160 CTAs; piece 5: skv_per_sq, outside
    (1, 19, 512, 13568, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 2090 CTAs; piece 0: most_ctas, inside
    (1, 20, 512, 13568, 64, False, None),  # 2200 CTAs; piece 0: most_ctas, outside
    (1, 16, 512, 16384, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 2112 CTAs; piece 0: most_s, inside
    (1, 15, 512, 16512, 64, False, None),  # 1995 CTAs; piece 0: most_s, outside
    (1, 16, 512, 2048, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 320 CTAs; piece 0: skv_per_sq, inside
    (1, 16, 512, 1920, 64, False, None),  # 304 CTAs; piece 0: skv_per_sq, outside
)
# Calls of the longest-walk-first measurement on VR200 (``sm_107a``) that the longest-walk-first record beat
# the shipped route on in every paired round, with CUDA graphs and eager, and that a piece holds: each takes
# ``FUSED_LPT_OF[(D, causal)]``.  (B, H, Sq, Skv, D, causal).
SM107A_LPT: tuple[tuple[int, int, int, int, int, bool], ...] = (
    (1, 6, 3072, 3072, 128, True),  # 288 CTAs
    (1, 6, 4096, 4096, 128, True),  # 384 CTAs
    (1, 8, 3072, 3072, 128, True),  # 384 CTAs
    (1, 8, 4096, 4096, 128, True),  # 512 CTAs
    (1, 2, 6144, 6144, 64, True),  # 192 CTAs
    (1, 3, 4096, 4096, 64, True),  # 192 CTAs
    (1, 3, 6144, 6144, 64, True),  # 288 CTAs
    (1, 3, 8192, 8192, 64, True),  # 384 CTAs
    (1, 4, 6144, 6144, 64, True),  # 384 CTAs
    (1, 4, 8192, 8192, 64, True),  # 512 CTAs
    (1, 6, 3072, 3072, 64, True),  # 288 CTAs
    (1, 6, 4096, 4096, 64, True),  # 384 CTAs
    (1, 6, 6144, 6144, 64, True),  # 576 CTAs
    (1, 6, 8192, 8192, 64, True),  # 768 CTAs
    (1, 8, 3072, 3072, 64, True),  # 384 CTAs
    (1, 8, 4096, 4096, 64, True),  # 512 CTAs
    (1, 8, 6144, 6144, 64, True),  # 768 CTAs
    (1, 8, 128, 13568, 64, False),  # 856 CTAs, outside the region
    (1, 8, 128, 16384, 64, False),  # 1032 CTAs, outside the region
    (1, 8, 256, 13568, 64, False),  # 864 CTAs, outside the region
    (1, 8, 256, 16384, 64, False),  # 1040 CTAs, outside the region
    (1, 8, 512, 13568, 64, False),  # 880 CTAs, outside the region
    (1, 8, 512, 16384, 64, False),  # 1056 CTAs, outside the region
    (1, 16, 128, 9728, 64, False),  # 1232 CTAs, outside the region
    (1, 16, 128, 13568, 64, False),  # 1712 CTAs, outside the region
    (1, 16, 128, 16384, 64, False),  # 2064 CTAs, outside the region
    (1, 16, 256, 9728, 64, False),  # 1248 CTAs, outside the region
    (1, 16, 256, 13568, 64, False),  # 1728 CTAs, outside the region
    (1, 16, 256, 16384, 64, False),  # 2080 CTAs, outside the region
    (1, 16, 512, 9728, 64, False),  # 1280 CTAs, outside the region
    (1, 16, 512, 13568, 64, False),  # 1760 CTAs, outside the region
    (1, 16, 512, 16384, 64, False),  # 2112 CTAs, outside the region
    (1, 2, 2048, 16384, 128, False),  # 288 CTAs
    (1, 2, 16384, 1024, 128, False),  # 272 CTAs
    (1, 4, 1024, 8192, 128, False),  # 288 CTAs
    (1, 4, 8192, 1024, 128, False),  # 288 CTAs
    (1, 8, 2048, 4096, 128, False),  # 384 CTAs
    (1, 8, 4096, 512, 128, False),  # 288 CTAs
    (1, 8, 4096, 1024, 128, False),  # 320 CTAs
    (1, 16, 256, 2048, 128, False),  # 288 CTAs
    (1, 16, 1024, 2048, 128, False),  # 384 CTAs
    (1, 16, 2048, 256, 128, False),  # 288 CTAs
    (1, 16, 2048, 512, 128, False),  # 320 CTAs
    (1, 16, 2048, 1024, 128, False),  # 384 CTAs
    (1, 16, 4096, 512, 128, False),  # 576 CTAs
    (1, 16, 4096, 1024, 128, False),  # 640 CTAs
)
# The other calls of that measurement and the record each takes: measured slower, without a reading, or measured faster
# but in no piece: a piece holding it would hold a slower call, or the call ran slower than with 0.2.0 when the two
# packages were timed on the same GPU.  (B, H, Sq, Skv, D, causal, record).
SM107A_NOT_LPT: tuple[tuple[int, int, int, int, int, bool, str | None], ...] = (
    (1, 3, 4096, 4096, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 4, 3072, 3072, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured faster, in no piece
    (1, 4, 4096, 4096, 128, True, "bwd_fused_causal"),  # 256 CTAs, measured faster, in no piece
    (1, 8, 2048, 2048, 128, True, "bwd_fused_causal"),  # 256 CTAs, measured faster, in no piece
    (1, 1, 1024, 1024, 128, True, "bwd_fused_causal"),  # 16 CTAs, measured slower
    (1, 1, 2048, 2048, 128, True, "bwd_fused_causal"),  # 32 CTAs, measured slower
    (1, 1, 3072, 3072, 128, True, "bwd_fused_causal"),  # 48 CTAs, measured slower
    (1, 1, 4096, 4096, 128, True, "bwd_fused_causal"),  # 64 CTAs, measured slower
    (1, 1, 6144, 6144, 128, True, "bwd_fused_causal"),  # 96 CTAs, measured slower
    (1, 1, 8192, 8192, 128, True, "bwd_fused_causal"),  # 128 CTAs, measured slower
    (1, 2, 1024, 1024, 128, True, "bwd_fused_causal"),  # 32 CTAs, measured slower
    (1, 2, 2048, 2048, 128, True, "bwd_fused_causal"),  # 64 CTAs, measured slower
    (1, 2, 3072, 3072, 128, True, "bwd_fused_causal"),  # 96 CTAs, measured slower
    (1, 2, 4096, 4096, 128, True, "bwd_fused_causal"),  # 128 CTAs, measured slower
    (1, 2, 6144, 6144, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured slower
    (1, 2, 8192, 8192, 128, True, "bwd_fused_causal"),  # 256 CTAs, measured slower
    (1, 3, 1024, 1024, 128, True, "bwd_fused_causal"),  # 48 CTAs, measured slower
    (1, 3, 2048, 2048, 128, True, "bwd_fused_causal"),  # 96 CTAs, measured slower
    (1, 3, 3072, 3072, 128, True, "bwd_fused_causal"),  # 144 CTAs, measured slower
    (1, 4, 1024, 1024, 128, True, "bwd_fused_causal"),  # 64 CTAs, measured slower
    (1, 4, 2048, 2048, 128, True, "bwd_fused_causal"),  # 128 CTAs, measured slower
    (1, 6, 1024, 1024, 128, True, "bwd_fused_causal"),  # 96 CTAs, measured slower
    (1, 6, 2048, 2048, 128, True, "bwd_fused_causal"),  # 192 CTAs, measured slower
    (1, 8, 1024, 1024, 128, True, "bwd_fused_causal"),  # 128 CTAs, measured slower
    (1, 1, 4096, 4096, 64, True, "bwd_fused_hd64_causal"),  # 64 CTAs, measured faster, in no piece: slower than 0.2.0
    (1, 4, 4096, 4096, 64, True, "bwd_fused_hd64_causal"),  # 256 CTAs, measured faster, in no piece
    (1, 8, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 256 CTAs, measured faster, in no piece
    (1, 1, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 16 CTAs, measured slower
    (1, 1, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 32 CTAs, measured slower
    (1, 1, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 48 CTAs, measured slower
    (1, 1, 6144, 6144, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 1, 8192, 8192, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 2, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 32 CTAs, measured slower
    (1, 2, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 64 CTAs, measured slower
    (1, 2, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 2, 4096, 4096, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 2, 8192, 8192, 64, True, "bwd_fused_hd64_causal"),  # 256 CTAs, measured slower
    (1, 3, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 48 CTAs, measured slower
    (1, 3, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 3, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 144 CTAs, measured slower
    (1, 4, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 64 CTAs, measured slower
    (1, 4, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 4, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 192 CTAs, measured slower
    (1, 6, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs, measured slower
    (1, 6, 2048, 2048, 64, True, "bwd_fused_hd64_causal"),  # 192 CTAs, measured slower
    (1, 8, 1024, 1024, 64, True, "bwd_fused_hd64_causal"),  # 128 CTAs, measured slower
    (1, 4, 256, 2048, 128, False, "bwd_fused"),  # 72 CTAs, measured faster, in no piece
    (1, 4, 2048, 8192, 128, False, "bwd_fused"),  # 320 CTAs, measured faster, in no piece
    (1, 8, 1024, 4096, 128, False, "bwd_fused"),  # 320 CTAs, measured faster, in no piece
    (1, 8, 4096, 256, 128, False, "bwd_fused"),  # 272 CTAs, measured faster, in no piece
    (1, 16, 512, 2048, 128, False, "bwd_fused"),  # 320 CTAs, measured faster, in no piece
    (1, 1, 256, 256, 128, False, "bwd_fused"),  # 4 CTAs, measured slower
    (1, 1, 256, 512, 128, False, "bwd_fused"),  # 6 CTAs, measured slower
    (1, 1, 256, 1024, 128, False, "bwd_fused"),  # 10 CTAs, measured slower
    (1, 1, 256, 2048, 128, False, "bwd_fused"),  # 18 CTAs, measured slower
    (1, 1, 512, 256, 128, False, "bwd_fused"),  # 6 CTAs, measured slower
    (1, 1, 512, 512, 128, False, "bwd_fused"),  # 8 CTAs, measured slower
    (1, 1, 512, 1024, 128, False, "bwd_fused"),  # 12 CTAs, measured slower
    (1, 1, 512, 2048, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 1, 1024, 256, 128, False, "bwd_fused"),  # 10 CTAs, measured slower
    (1, 1, 1024, 512, 128, False, "bwd_fused"),  # 12 CTAs, measured slower
    (1, 1, 1024, 1024, 128, False, "bwd_fused"),  # 16 CTAs, measured slower
    (1, 1, 1024, 2048, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 1, 1024, 4096, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 1, 1024, 8192, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 1, 1024, 16384, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 1, 2048, 256, 128, False, "bwd_fused"),  # 18 CTAs, measured slower
    (1, 1, 2048, 512, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 1, 2048, 1024, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 1, 2048, 4096, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 1, 2048, 8192, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 1, 2048, 16384, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 1, 4096, 256, 128, False, "bwd_fused"),  # 34 CTAs, measured slower
    (1, 1, 4096, 512, 128, False, "bwd_fused"),  # 36 CTAs, measured slower
    (1, 1, 4096, 1024, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 1, 4096, 16384, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 1, 8192, 256, 128, False, "bwd_fused"),  # 66 CTAs, measured slower
    (1, 1, 8192, 512, 128, False, "bwd_fused"),  # 68 CTAs, measured slower
    (1, 1, 8192, 1024, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 1, 16384, 256, 128, False, "bwd_fused"),  # 130 CTAs, measured slower
    (1, 1, 16384, 512, 128, False, "bwd_fused"),  # 132 CTAs, measured slower
    (1, 1, 16384, 1024, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 2, 256, 256, 128, False, "bwd_fused"),  # 8 CTAs, measured slower
    (1, 2, 256, 512, 128, False, "bwd_fused"),  # 12 CTAs, measured slower
    (1, 2, 256, 1024, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 2, 256, 2048, 128, False, "bwd_fused"),  # 36 CTAs, measured slower
    (1, 2, 512, 256, 128, False, "bwd_fused"),  # 12 CTAs, measured slower
    (1, 2, 512, 512, 128, False, "bwd_fused"),  # 16 CTAs, measured slower
    (1, 2, 512, 1024, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 2, 512, 2048, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 2, 1024, 256, 128, False, "bwd_fused"),  # 20 CTAs, measured slower
    (1, 2, 1024, 512, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 2, 1024, 1024, 128, False, "bwd_fused"),  # 32 CTAs, measured slower
    (1, 2, 1024, 2048, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 2, 1024, 4096, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 2, 1024, 8192, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 2, 1024, 16384, 128, False, "bwd_fused"),  # 272 CTAs, measured slower
    (1, 2, 2048, 256, 128, False, "bwd_fused"),  # 36 CTAs, measured slower
    (1, 2, 2048, 512, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 2, 2048, 1024, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 2, 2048, 4096, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 2, 2048, 8192, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 2, 4096, 256, 128, False, "bwd_fused"),  # 68 CTAs, measured slower
    (1, 2, 4096, 512, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 2, 4096, 1024, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 2, 4096, 16384, 128, False, "bwd_fused"),  # 320 CTAs, measured slower
    (1, 2, 8192, 256, 128, False, "bwd_fused"),  # 132 CTAs, measured slower
    (1, 2, 8192, 512, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 2, 8192, 1024, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 2, 16384, 256, 128, False, "bwd_fused"),  # 260 CTAs, measured slower
    (1, 2, 16384, 512, 128, False, "bwd_fused"),  # 264 CTAs, measured slower
    (1, 3, 4096, 3072, 128, False, "bwd_fused"),  # 168 CTAs, measured slower
    (1, 3, 4096, 4096, 128, False, "bwd_fused"),  # 192 CTAs, measured slower
    (1, 4, 128, 13568, 128, False, "bwd_fused"),  # 428 CTAs, measured slower
    (1, 4, 256, 256, 128, False, "bwd_fused"),  # 16 CTAs, measured slower
    (1, 4, 256, 512, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 4, 256, 1024, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 4, 512, 256, 128, False, "bwd_fused"),  # 24 CTAs, measured slower
    (1, 4, 512, 512, 128, False, "bwd_fused"),  # 32 CTAs, measured slower
    (1, 4, 512, 1024, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 4, 512, 2048, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 4, 1024, 256, 128, False, "bwd_fused"),  # 40 CTAs, measured slower
    (1, 4, 1024, 512, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 4, 1024, 1024, 128, False, "bwd_fused"),  # 64 CTAs, measured slower
    (1, 4, 1024, 2048, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 4, 1024, 4096, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 4, 2048, 256, 128, False, "bwd_fused"),  # 72 CTAs, measured slower
    (1, 4, 2048, 512, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 4, 2048, 1024, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 4, 2048, 4096, 128, False, "bwd_fused"),  # 192 CTAs, measured slower
    (1, 4, 4096, 256, 128, False, "bwd_fused"),  # 136 CTAs, measured slower
    (1, 4, 4096, 512, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 4, 4096, 1024, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 4, 4096, 2304, 128, False, "bwd_fused"),  # 200 CTAs, measured slower
    (1, 4, 8192, 256, 128, False, "bwd_fused"),  # 264 CTAs, measured slower
    (1, 4, 8192, 512, 128, False, "bwd_fused"),  # 272 CTAs, measured slower
    (1, 8, 256, 256, 128, False, "bwd_fused"),  # 32 CTAs, measured slower
    (1, 8, 256, 512, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 8, 256, 1024, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 8, 256, 2048, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 8, 512, 256, 128, False, "bwd_fused"),  # 48 CTAs, measured slower
    (1, 8, 512, 512, 128, False, "bwd_fused"),  # 64 CTAs, measured slower
    (1, 8, 512, 1024, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 8, 512, 2048, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 8, 1024, 256, 128, False, "bwd_fused"),  # 80 CTAs, measured slower
    (1, 8, 1024, 512, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 8, 1024, 1024, 128, False, "bwd_fused"),  # 128 CTAs, measured slower
    (1, 8, 1024, 2048, 128, False, "bwd_fused"),  # 192 CTAs, measured slower
    (1, 8, 2048, 256, 128, False, "bwd_fused"),  # 144 CTAs, measured slower
    (1, 8, 2048, 512, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 8, 2048, 1024, 128, False, "bwd_fused"),  # 192 CTAs, measured slower
    (1, 8, 4096, 4096, 128, False, "bwd_fused"),  # 512 CTAs, measured slower
    (1, 16, 256, 256, 128, False, "bwd_fused"),  # 64 CTAs, measured slower
    (1, 16, 256, 512, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 16, 256, 1024, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 16, 512, 256, 128, False, "bwd_fused"),  # 96 CTAs, measured slower
    (1, 16, 512, 512, 128, False, "bwd_fused"),  # 128 CTAs, measured slower
    (1, 16, 512, 1024, 128, False, "bwd_fused"),  # 192 CTAs, measured slower
    (1, 16, 1024, 256, 128, False, "bwd_fused"),  # 160 CTAs, measured slower
    (1, 16, 1024, 512, 128, False, "bwd_fused"),  # 192 CTAs, measured slower
    (1, 16, 1024, 1024, 128, False, "bwd_fused"),  # 256 CTAs, measured slower
    (1, 16, 2048, 2048, 128, False, "bwd_fused"),  # 512 CTAs, measured slower
    (1, 16, 4096, 256, 128, False, "bwd_fused"),  # 544 CTAs, measured slower
    (1, 16, 4096, 2048, 128, False, "bwd_fused"),  # 768 CTAs, measured slower
)
# Calls on both sides of each bound of each ``FUSED_LPT_REGION`` and ``FUSED_LPT_BEYOND`` piece of ``sm_107a`` (pieces
# counted from 0 in the order of their table) and the record each takes: (B, H, Sq, Skv, D, causal, record).
SM107A_LPT_EDGES: tuple[tuple[int, int, int, int, int, bool, str | None], ...] = (
    (1, 6, 3072, 3072, 128, True, "bwd_fused_causal_lpt"),  # 288 CTAs; piece 0: least_ctas, inside
    (1, 5, 3072, 3072, 128, True, "bwd_fused_causal"),  # 240 CTAs; piece 0: least_ctas, outside
    (1, 10, 3072, 3072, 128, True, "bwd_fused_causal_lpt"),  # 480 CTAs; piece 0: most_ctas, inside
    (1, 11, 3072, 3072, 128, True, "bwd_fused_causal"),  # 528 CTAs; piece 0: most_ctas, outside
    (1, 7, 2944, 2944, 128, True, "bwd_fused_causal"),  # 322 CTAs; piece 0: least_sq, outside
    (1, 3, 6144, 6144, 64, True, "bwd_fused_hd64_causal_lpt"),  # 288 CTAs; piece 0: least_ctas, inside
    (1, 2, 6144, 6144, 64, True, "bwd_fused_hd64_causal_lpt"),  # 192 CTAs; piece 0: least_ctas, outside, inside piece 1
    (1, 8, 6144, 6144, 64, True, "bwd_fused_hd64_causal_lpt"),  # 768 CTAs; piece 0: most_ctas, inside
    (1, 9, 6144, 6144, 64, True, None),  # 864 CTAs; piece 0: most_ctas, outside, outside the region
    (1, 6, 3072, 3072, 64, True, "bwd_fused_hd64_causal_lpt"),  # 288 CTAs; piece 0: least_sq, inside
    (1, 7, 2944, 2944, 64, True, "bwd_fused_hd64_causal"),  # 322 CTAs; piece 0: least_sq, outside
    (1, 1, 6144, 6144, 64, True, "bwd_fused_hd64_causal"),  # 96 CTAs; piece 1: least_ctas, outside
    (1, 3, 4096, 4096, 64, True, "bwd_fused_hd64_causal_lpt"),  # 192 CTAs; piece 1: least_sq, inside
    (1, 4, 3072, 3072, 64, True, "bwd_fused_hd64_causal"),  # 192 CTAs; piece 1: least_sq, outside
    (1, 12, 2048, 1024, 128, False, "bwd_fused_lpt"),  # 288 CTAs; piece 0: least_ctas, inside
    (1, 11, 2048, 1024, 128, False, "bwd_fused"),  # 264 CTAs; piece 0: least_ctas, outside
    (1, 16, 2048, 1024, 128, False, "bwd_fused_lpt"),  # 384 CTAs; piece 0: most_ctas, inside
    (1, 17, 2048, 1024, 128, False, "bwd_fused"),  # 408 CTAs; piece 0: most_ctas, outside
    (1, 16, 1920, 896, 128, False, "bwd_fused"),  # 352 CTAs; piece 0: least_sq, outside
    (1, 15, 2048, 1152, 128, False, "bwd_fused"),  # 375 CTAs; piece 0: sq_per_skv, outside
    (1, 16, 256, 2048, 128, False, "bwd_fused_lpt"),  # 288 CTAs; piece 1: least_ctas, inside
    (1, 15, 256, 2048, 128, False, "bwd_fused"),  # 270 CTAs; piece 1: least_ctas, outside
    (1, 17, 256, 2048, 128, False, "bwd_fused"),  # 306 CTAs; piece 1: most_ctas, outside
    (1, 18, 256, 1792, 128, False, "bwd_fused"),  # 288 CTAs; piece 1: skv_per_sq, outside
    (1, 15, 4096, 1024, 128, False, "bwd_fused_lpt"),  # 600 CTAs; piece 2: least_ctas, inside
    (1, 14, 4096, 1024, 128, False, "bwd_fused"),  # 560 CTAs; piece 2: least_ctas, outside
    (1, 16, 4096, 1024, 128, False, "bwd_fused_lpt"),  # 640 CTAs; piece 2: most_ctas, inside
    (1, 17, 4096, 1024, 128, False, "bwd_fused"),  # 680 CTAs; piece 2: most_ctas, outside
    (1, 16, 3968, 896, 128, False, "bwd_fused"),  # 608 CTAs; piece 2: least_sq, outside
    (1, 15, 4096, 1152, 128, False, "bwd_fused"),  # 615 CTAs; piece 2: sq_per_skv, outside
    (1, 16, 1024, 2048, 128, False, "bwd_fused_lpt"),  # 384 CTAs; piece 3: least_ctas, inside
    (1, 15, 1024, 2048, 128, False, "bwd_fused"),  # 360 CTAs; piece 3: least_ctas, outside
    (1, 17, 1024, 2048, 128, False, "bwd_fused"),  # 408 CTAs; piece 3: most_ctas, outside
    (1, 24, 1024, 1024, 128, False, "bwd_fused"),  # 384 CTAs; piece 3: skv_per_sq, outside
    (1, 2, 16384, 1024, 128, False, "bwd_fused_lpt"),  # 272 CTAs; piece 4: least_ctas, inside
    (1, 1, 16384, 1024, 128, False, "bwd_fused"),  # 136 CTAs; piece 4: least_ctas, outside
    (1, 3, 16384, 1024, 128, False, "bwd_fused"),  # 408 CTAs; piece 4: most_ctas, outside
    (1, 4, 7808, 896, 128, False, "bwd_fused"),  # 272 CTAs; piece 4: least_sq, outside
    (1, 19, 512, 13568, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 2090 CTAs; piece 0: most_ctas, inside
    (1, 20, 512, 13568, 64, False, None),  # 2200 CTAs; piece 0: most_ctas, outside
    (1, 16, 512, 16384, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 2112 CTAs; piece 0: most_s, inside
    (1, 15, 512, 16512, 64, False, None),  # 1995 CTAs; piece 0: most_s, outside
    (1, 17, 512, 8192, 64, False, "bwd_fused_hd64_k3v2_lpt"),  # 1156 CTAs; piece 0: skv_per_sq, inside
    (1, 18, 512, 8064, 64, False, None),  # 1206 CTAs; piece 0: skv_per_sq, outside
)
# The longest-walk-first lists of ``sm_100a`` and ``sm_107a``: (measured faster, the other measured calls, edges).
LPT_CALLS = {
    "sm_100a": (SM100A_LPT, SM100A_NOT_LPT, SM100A_LPT_EDGES),
    "sm_107a": (SM107A_LPT, SM107A_NOT_LPT, SM107A_LPT_EDGES),
}


@pytest.mark.cpu_only
def test_the_longest_walk_first_record_serves_its_pieces_only() -> None:
    """``fused_record`` gives ``FUSED_LPT_OF[(D, causal)]`` to a one-launch call inside a piece of
    ``FUSED_LPT_REGION[(arch, D, causal)]`` and ``FUSED_OF[(D, causal)]`` to every other one-launch call; each piece
    list of the non-deterministic package is this package's or None; every key has pieces but head dimension 64
    without the mask on ``sm_100a`` and ``sm_107a``; and each call of ``SM103A_LPT`` takes its record.  The pieces
    read the shapes only, so the record never depends on the SM count."""
    assert set(nondet_jit.FUSED_LPT_REGION) == set(cake_jit.FUSED_LPT_REGION)
    assert all(nondet_jit.FUSED_LPT_REGION[key] in (None, pieces) for key, pieces in cake_jit.FUSED_LPT_REGION.items())
    assert set(cake_jit.FUSED_LPT_REGION) == {(a, D, c) for a in ARCHES for D in HEAD_DIMS for c in (False, True)}
    assert {key for key, pieces in cake_jit.FUSED_LPT_REGION.items() if pieces is None} == {
        ("sm_100a", 64, False),
        ("sm_107a", 64, False),
    }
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
@pytest.mark.parametrize("arch", sorted(LPT_CALLS))
def test_the_longest_walk_first_route_of_a_measured_call(arch) -> None:
    """On ``sm_100a`` (GB200) and ``sm_107a`` (VR200) ``fused_record`` gives each call that the longest-walk-first
    record beat the shipped route on, held by a piece, ``FUSED_LPT_OF[(D, causal)]``; each call measured slower,
    without a reading, or faster but in no piece another record; and each call on either side of a piece bound its
    record, inside and outside the pieces."""
    faster, other, edges = LPT_CALLS[arch]
    lpt_records = set(cake_jit.FUSED_LPT_OF.values())
    for B, H, Sq, Skv, D, causal in faster:
        got = cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
        assert got == cake_jit.FUSED_LPT_OF[(D, causal)], (arch, B, H, Sq, Skv, D, causal, got)
    for B, H, Sq, Skv, D, causal, record in (*other, *edges):
        assert cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal) == record, (arch, B, H, Sq, Skv, D, causal)
    assert not {record for *_, record in other} & lpt_records
    assert {record in lpt_records for *_, record in edges} == {False, True}


@pytest.mark.cpu_only
def test_a_call_on_the_one_launch_route_of_both_packages_takes_the_same_build() -> None:
    """A call that both packages route to a one-launch build takes the same build in both: the same record, or on
    ``sm_100a`` and ``sm_107a``, where a piece of this package holds the call, this package's longest-walk-first record
    of it (``FUSED_LPT_OF``: the same CTAs over the same blocks in the same order, launched longest walk first, so the
    same bits).  The non-deterministic package gives a ``FUSED_LPT_OF`` record only to a call that this package gives
    the same record: its longest-walk-first pieces hold only calls that both packages route to the same build."""
    one_launch = set(cake_jit.FUSED_OF.values()) | set(cake_jit.FUSED_LPT_OF.values())
    lpt_records = set(cake_jit.FUSED_LPT_OF.values())
    lengths = (128, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 16384)
    heads = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 8), (2, 8), (1, 16), (1, 19), (1, 24), (1, 32), (1, 43), (1, 64))
    both = lpt = ours_only = 0
    for arch in ARCHES:
        for D in HEAD_DIMS:
            for causal in (False, True):
                for B, H in heads:
                    for Sq in lengths:
                        for Skv in lengths if not causal else (Sq,):
                            ours = cake_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
                            theirs = nondet_jit.fused_record(arch, B, H, Sq, Skv, D, causal)
                            if theirs in one_launch and (ours in one_launch or theirs in lpt_records):
                                own_lpt = (
                                    arch in LPT_CALLS
                                    and theirs == cake_jit.FUSED_OF[(D, causal)]
                                    and ours == cake_jit.FUSED_LPT_OF[(D, causal)]
                                )
                                assert ours == theirs or own_lpt, (arch, D, causal, B, H, Sq, Skv, ours, theirs)
                                both += 1
                                lpt += theirs in lpt_records
                                ours_only += own_lpt
    assert both > 0 and lpt > 0 and ours_only > 0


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
def test_the_sm_100a_route_of_a_measured_call_is_its_measured_route() -> None:
    """On ``sm_100a`` (GB200, 152 SMs) ``fused_record``, ``direct_record`` and ``variant`` give each call of
    ``SM100A_ROUTES`` the route its latest measurement picked: the one-launch, one-key-block, pair, 1-CTA immediate
    and 1-CTA delayed routes, inside the ``sm_100a`` regions and release bands and next to some of their bounds."""
    for B, H, Sq, Skv, D, causal, route in SM100A_ROUTES:
        got = _route_name("sm_100a", B, H, Sq, Skv, D, causal, GB200_SMS)
        assert got == route, (B, H, Sq, Skv, D, causal, got)
    assert {route for *_, route in SM100A_ROUTES} == {"fused", "direct", "pair", "1cta", "delayed"}


# The one-key-block route at both sides of each bound of ``direct_record``: one wave (``B * H`` one below and at the SM
# count) and a mean fill of three quarters over two and three waves (``4 * B * H`` just below and at ``3 * sms * W``,
# ``W = ceil(B * H / sms)``), and calls past whole waves, for the SM counts of B200 (148), GB200 and GB300 (152) and
# VR200 (212): (sms, B * H, the route on ``sm_100a`` and ``sm_103a``).
DIRECT_EDGES: tuple[tuple[int, int, bool], ...] = (
    (148, 147, False),
    (148, 148, True),
    (148, 221, False),  # W 2: 4 * 221 = 884 < 888
    (148, 222, True),
    (148, 332, False),  # W 3: 1328 < 1332
    (148, 333, True),
    (152, 151, False),
    (152, 152, True),
    (152, 153, False),  # W 2, a wave and one CTA
    (152, 227, False),  # W 2: 908 < 912
    (152, 228, True),
    (152, 304, True),
    (152, 305, False),  # W 3: 1220 < 1368
    (152, 341, False),  # W 3: 1364 < 1368
    (152, 342, True),
    (152, 457, True),  # W 4: every B * H past three whole waves
    (152, 608, True),
    (212, 211, False),
    (212, 212, True),
    (212, 317, False),  # W 2: 1268 < 1272
    (212, 318, True),
    (212, 476, False),  # W 3: 1904 < 1908
    (212, 477, True),
)
# Calls next to the one-key-block route that never take it: (Skv, D, causal).
DIRECT_NEIGHBOURS = ((128, 64, True), (128, 128, False), (128, 128, True), (256, 64, False), (384, 64, False))


@pytest.mark.cpu_only
def test_the_one_key_block_route_of_a_call() -> None:
    """``direct_record`` gives ``bwd_main_hd64_direct`` to a head-dimension 64 call without the mask and with 128 keys,
    on ``sm_100a`` and ``sm_103a``, exactly when its ``B * H`` CTAs make at least one wave of the device's SMs and fill
    the ``W = ceil(B * H / sms)`` waves at least three quarters on average: each call of ``DIRECT_EDGES``, on both
    sides of each bound, in every split of ``B * H`` into batches and heads and at any query length.  It never gives
    it on ``sm_107a`` or to a call of ``DIRECT_NEIGHBOURS`` (the causal mask, head dimension 128, another key length).
    The non-deterministic package gives the same record to the same calls (one rule for both packages)."""
    assert cake_jit.DIRECT_RECORD == "bwd_main_hd64_direct"
    assert tuple(cake_jit.DIRECT_ARCHES) == ("sm_100a", "sm_103a")
    assert {takes for *_, takes in DIRECT_EDGES} == {False, True}
    for sms, ctas, takes in DIRECT_EDGES:
        splits = {(1, ctas), (ctas, 1)} | {(b, ctas // b) for b in (2, 3, 4) if ctas % b == 0}
        for B, H in sorted(splits):
            for Sq in (128, 1024, 16384):
                for arch in ARCHES:
                    want = cake_jit.DIRECT_RECORD if takes and arch in cake_jit.DIRECT_ARCHES else None
                    got = cake_jit.direct_record(arch, B, H, Sq, 128, 64, False, sms)
                    assert got == want, (arch, sms, B, H, Sq, got)
                    assert nondet_jit.direct_record(arch, B, H, Sq, 128, 64, False, sms) == got, (arch, sms, B, H)
                    for Skv, D, causal in DIRECT_NEIGHBOURS:
                        found = cake_jit.direct_record(arch, B, H, Sq, Skv, D, causal, sms)
                        assert found is None, (arch, sms, B, H, Sq, Skv, D, causal, found)


@pytest.mark.cpu_only
def test_the_one_key_block_record_is_a_main_record_of_its_own() -> None:
    """``bwd_main_hd64_direct`` is a main-stage record built for the three architectures (``sm_107a`` ships it without
    a route), the non-deterministic package's program under this package's prefix; no ``RECORD_OF`` variant, one-launch
    table or host sequence names it, so only ``direct_record`` routes to it."""
    rec = cake_jit.MODULES[cake_jit.DIRECT_RECORD]
    assert rec["stage"] == "bwd_main" and tuple(rec["arches"]) == ARCHES
    assert rec["library"] == "cake_fmha_det_train_d85997650e64a04a97d0"
    assert all(cake_jit.DIRECT_RECORD not in records for records in cake_jit.RECORD_OF.values())
    assert cake_jit.DIRECT_RECORD not in set(cake_jit.FUSED_OF.values()) | set(cake_jit.FUSED_LPT_OF.values())
    assert all(cake_jit.DIRECT_RECORD not in str(seq) for seq in cake_jit.SEQUENCES.values())


def _meta_operands(monkeypatch, arch: str, sms: int, B: int, H: int, Sq: int, Skv: int, D: int = 64) -> tuple:
    """Meta tensors ``(q, k, lse)`` for a call of these sizes without the mask on ``arch`` with ``sms`` SMs (no
    device): the operand checks give the sizes and the scale ``D ** -0.5``, ``device_arch`` gives ``arch`` and
    ``device_sms`` gives ``sms``.  The caller patches what the call launches."""
    monkeypatch.setattr(cake_backend, "_accepted", lambda *args: (B, H, Sq, Skv, D, D**-0.5))
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: arch)
    monkeypatch.setattr(cake_backend, "device_sms", lambda index: sms)
    monkeypatch.setattr(
        cake_backend, "_uninitialized", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device="meta")
    )
    q = torch.empty(B, Sq, H, D, dtype=torch.bfloat16, device="meta")
    k = torch.empty(B, Skv, H, D, dtype=torch.bfloat16, device="meta")
    lse = torch.empty(B, H, Sq, dtype=torch.float32, device="meta")
    return q, k, lse


def _recorded_routes(monkeypatch) -> list:
    """Every launch of the backward from now on (the one-key-block and one-launch launchers, a host sequence lookup,
    the stage launchers) appends ``(what, name, keywords)`` to the returned list instead of launching."""
    calls = []
    monkeypatch.setattr(cake_backend, "launch_bwd_main_direct", lambda name, **kw: calls.append(("direct", name, kw)))
    monkeypatch.setattr(cake_backend, "launch_bwd_fused", lambda name, **kw: calls.append(("fused", name, kw)))
    monkeypatch.setattr(cake_backend, "_sequence", lambda variant, arch: calls.append(("sequence", variant, {})))
    for stage in ("launch_bwd_pre", "launch_bwd_main", "launch_bwd_post"):
        monkeypatch.setattr(cake_backend, stage, lambda name, stage=stage, **kw: calls.append((stage, name, kw)))
    return calls


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ("sm_100a", "sm_103a"))
def test_the_backward_takes_the_one_key_block_route(arch, monkeypatch) -> None:
    """A call that ``direct_record`` places on the one-key-block route (``B * H`` 608 with 128 queries and keys, four
    whole waves of 152 SMs, outside the planes route and the one-launch region) launches ``bwd_main_hd64_direct``
    once through ``launch_bwd_main_direct``, with the six operands, the three outputs it returns and the scale, and
    nothing else: no one-launch record, host sequence, stage launcher or workspace.  The route reads the SM count:
    with 1024 SMs (less than one wave) the same call takes the route of ``variant``.  Meta tensors stand for the
    operands."""
    B, H, Sq, Skv = 8, 76, 128, 128
    assert cake_jit.planes_variant(arch, B, H, Sq, Skv, 64, False) is None
    assert cake_jit.fused_record(arch, B, H, Sq, Skv, 64, False) is None
    calls = _recorded_routes(monkeypatch)
    q, k, lse = _meta_operands(monkeypatch, arch, GB300_SMS, B, H, Sq, Skv)
    dq, dk, dv = cake_backend.cake_fmha_det_train_backward(q, k, k, q, lse, q)
    assert [(what, name) for what, name, _ in calls] == [("direct", cake_jit.DIRECT_RECORD)], calls
    kw = calls[0][2]
    assert kw["q"] is q and kw["k"] is k and kw["v"] is k and kw["out"] is q and kw["dout"] is q and kw["lse"] is lse
    assert kw["dq"] is dq and kw["dk"] is dk and kw["dv"] is dv and kw["softmax_scale"] == 64**-0.5
    assert tuple(dq.shape) == (B, Sq, H, 64) and tuple(dk.shape) == tuple(dv.shape) == (B, Skv, H, 64)
    assert dq.dtype == dk.dtype == dv.dtype == torch.bfloat16
    calls.clear()
    q, k, lse = _meta_operands(monkeypatch, arch, 1024, B, H, Sq, Skv)
    cake_backend.cake_fmha_det_train_backward(q, k, k, q, lse, q)
    assert calls and all(what != "direct" for what, *_ in calls), calls


@pytest.mark.cpu_only
def test_the_backward_reads_the_one_launch_route_before_the_one_key_block_route(monkeypatch) -> None:
    """A call that ``fused_record`` gives a one-launch record takes it and never reads ``direct_record``: the measured
    one-launch call ``(3, 88, 128, 128)`` of ``SM103A_ROUTES`` (264 CTAs, inside the one-key-block rule on 152 SMs),
    and the call of 608 CTAs with ``fused_record`` patched to give ``FUSED_OF[(64, False)]``."""
    assert cake_jit.direct_record("sm_103a", 3, 88, 128, 128, 64, False, GB300_SMS) == cake_jit.DIRECT_RECORD
    assert (3, 88, 128, 128, 64, False, "fused") in SM103A_ROUTES
    read = []
    calls = _recorded_routes(monkeypatch)
    monkeypatch.setattr(cake_jit, "direct_record", lambda *args: read.append(args))
    for B, H, patched in ((3, 88, False), (8, 76, True)):
        if patched:
            monkeypatch.setattr(cake_jit, "fused_record", lambda *args: cake_jit.FUSED_OF[(64, False)])
        want = cake_jit.fused_record("sm_103a", B, H, 128, 128, 64, False)
        calls.clear()
        q, k, lse = _meta_operands(monkeypatch, "sm_103a", GB300_SMS, B, H, 128, 128)
        cake_backend.cake_fmha_det_train_backward(q, k, k, q, lse, q)
        assert [(what, name) for what, name, _ in calls] == [("fused", want)], (B, H, calls)
    assert read == [], read


@pytest.mark.cpu_only
def test_the_one_key_block_launcher_passes_the_registry_arguments_positionally(monkeypatch) -> None:
    """``launch_bwd_main_direct`` launches ``bwd_main_hd64_direct`` positionally (``_POSITIONAL["bwd_main_direct"]``),
    and its FFI entry gets the same arguments and grid, of the same types, as through the registry-ordered launch of
    ``_launch`` (no device: the FFI entry is a recorder); the grid is ``(1, H, B)``."""
    calls = []
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: ARCHES[0])
    monkeypatch.setattr(cake_backend, "_entry", lambda name, arch: lambda *args: calls.append((name, args)))
    # Sizes all distinct from each other and from the grid's 1, so a swapped integer argument changes the call.
    B, H, Sq, Skv, D = 2, 3, 5 * cake_jit.BLOCK, cake_jit.BLOCK, 64
    bf16 = {"dtype": torch.bfloat16}
    q, out, dout, dq = (torch.empty(B, Sq, H, D, **bf16) for _ in range(4))
    k, v, dk, dv = (torch.empty(B, Skv, H, D, **bf16) for _ in range(4))
    lse = torch.empty(B, H, Sq, dtype=torch.float32)
    name = cake_jit.DIRECT_RECORD

    def launch() -> list:
        calls.clear()
        cake_backend.launch_bwd_main_direct(
            name, q=q, k=k, v=v, out=out, lse=lse, dout=dout, dq=dq, dk=dk, dv=dv, softmax_scale=0.125
        )
        return list(calls)

    assert cake_backend._positional(name, "bwd_main", "bwd_main_direct"), name
    positional = launch()
    monkeypatch.setattr(cake_backend, "_positional", lambda *args: False)
    registry = launch()
    assert [found for found, _ in positional] == [found for found, _ in registry] == [name]
    (_, got), (_, want) = positional[0], registry[0]
    assert len(got) == len(want) == len(cake_backend._POSITIONAL["bwd_main_direct"]) + 3
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        assert type(a) is type(b), (i, type(a), type(b))
        assert a is b if isinstance(a, torch.Tensor) else a == b, (i, a, b)
    assert tuple(got[-3:]) == (1, H, B), got[-3:]


@pytest.mark.cpu_only
def test_the_longest_walk_first_record_serves_its_pieces_outside_the_region(monkeypatch) -> None:
    """A call without the mask outside the one-launch region takes ``FUSED_LPT_OF[(D, False)]`` exactly when it is
    inside a piece of ``FUSED_LPT_BEYOND[(arch, D)]``; head dimension 64 has pieces on each architecture and head
    dimension 128 none; the non-deterministic package has none (its own routes serve these calls); the pieces read the
    shapes only."""
    assert set(cake_jit.FUSED_LPT_BEYOND) == {(a, D) for a in ARCHES for D in HEAD_DIMS}
    assert {key for key, pieces in cake_jit.FUSED_LPT_BEYOND.items() if pieces is not None} == {(a, 64) for a in ARCHES}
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


# The one-launch pieces that this version adds at the end of the tables of 0.2.1 (one-launch and longest-walk-first,
# measured on GB200, GB300 and VR200): (table name, key) -> the added pieces, in their order.
ONE_LAUNCH_ADDED: dict[tuple[str, tuple], tuple[tuple[int, ...], ...]] = {
    ("FUSED_REGION", ("sm_103a", 128)): ((531, 1024, 128, 0), (530, 128, 128, 0), (540, 128, 128, 0)),
    ("FUSED_CAUSAL_REGION", ("sm_103a", 128)): (
        (912, 912, 384, 384),
        (918, 918, 384, 384),
        (2436, 2436, 256, 256),
        (3654, 3654, 384, 384),
        (2464, 2464, 256, 256),
    ),
    ("FUSED_REGION", ("sm_103a", 64)): ((530, 128, 128, 0), (540, 128, 128, 0)),
    ("FUSED_CAUSAL_REGION", ("sm_103a", 64)): (
        (770, 770, 128, 128),
        (1540, 1540, 256, 256),
        (780, 780, 128, 128),
        (2436, 2436, 256, 256),
        (2432, 2432, 256, 256),
    ),
    ("FUSED_CAUSAL_REGION", ("sm_100a", 128)): (
        (544, 544, 1024, 1024),
        (612, 612, 1152, 1152),
        (560, 560, 1024, 1024),
        (1824, 1824, 768, 768),
        (2440, 2440, 256, 256),
        (3660, 3660, 384, 384),
        (2460, 2460, 256, 256),
        (8200, 8200, 512, 512),
        (10250, 10250, 640, 640),
        (8240, 8240, 512, 512),
        (530, 530, 128, 128),
        (540, 540, 128, 128),
        (2436, 2436, 384, 384),
    ),
    ("FUSED_CAUSAL_REGION", ("sm_100a", 64)): (
        (612, 612, 1152, 1152),
        (1060, 1060, 256, 256),
        (2436, 2436, 256, 256),
    ),
    ("FUSED_REGION", ("sm_100a", 128)): (
        (648, 256, 256, 0),
        (648, 256, 128, 0),
        (654, 256, 128, 0),
        (648, 128, 128, 0),
        (654, 128, 128, 0),
    ),
    ("FUSED_REGION", ("sm_100a", 64)): ((616, 128, 128, 0), (624, 128, 128, 0), (615, 256, 128, 0)),
    ("FUSED_CAUSAL_REGION", ("sm_107a", 128)): ((960, 960, 4096, 4096), (3392, 3392, 256, 256)),
    ("FUSED_LPT_REGION", ("sm_107a", 128, True)): ((960, 960, 4096, 0, 0),),
}
# The longest-walk-first table of 0.2.1 that this version changes in place, measured on GB200: (table name, key) -> its
# table of 0.2.1 and its shipped table.  The new piece holds every call of the piece it replaces.
ONE_LAUNCH_WIDENED: dict[tuple[str, tuple], tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]] = {
    ("FUSED_LPT_REGION", ("sm_100a", 128, True)): (
        ((256, 256, 2048, 0, 0), (128, 128, 8192, 0, 0)),
        ((256, 256, 512, 0, 0), (128, 128, 8192, 0, 0)),
    ),
}
# The calls whose one-launch record the added and widened pieces change, with ``B = 1`` (the pieces read ``B * H``
# only): each was faster on its new record than on its route of 0.2.1 in every paired round, with CUDA graphs and
# eager, on the GPU of its architecture: (arch, B * H, Sq, Skv, D, causal, record of 0.2.1 (None: the route of
# ``variant``), record).
ONE_LAUNCH_CHANGED: tuple[tuple[str, int, int, int, int, bool, str | None, str], ...] = (
    ("sm_100a", 307, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_100a", 308, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_100a", 309, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_100a", 310, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_100a", 311, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_100a", 312, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_100a", 205, 256, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_100a", 265, 256, 256, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_100a", 609, 256, 256, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_100a", 34, 1152, 1152, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_100a", 323, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 324, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 325, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 326, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 327, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 216, 256, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 217, 256, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 218, 256, 128, 128, False, None, "bwd_fused"),
    ("sm_100a", 216, 128, 256, 128, False, None, "bwd_fused"),
    ("sm_100a", 162, 256, 256, 128, False, None, "bwd_fused"),
    ("sm_100a", 265, 128, 128, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 270, 128, 128, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 610, 256, 256, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 615, 256, 256, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 406, 384, 384, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 610, 384, 384, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 32, 512, 512, 128, True, "bwd_fused_causal", "bwd_fused_causal_lpt"),
    ("sm_100a", 1025, 512, 512, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 1030, 512, 512, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 1025, 640, 640, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 152, 768, 768, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 16, 1024, 1024, 128, True, "bwd_fused_causal", "bwd_fused_causal_lpt"),
    ("sm_100a", 34, 1024, 1024, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 35, 1024, 1024, 128, True, None, "bwd_fused_causal"),
    ("sm_100a", 34, 1152, 1152, 128, True, None, "bwd_fused_causal"),
    ("sm_103a", 265, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_103a", 266, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_103a", 267, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_103a", 268, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_103a", 269, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_103a", 270, 128, 128, 64, False, None, "bwd_fused_hd64"),
    ("sm_103a", 385, 128, 128, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_103a", 390, 128, 128, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_103a", 385, 256, 256, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_103a", 608, 256, 256, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_103a", 609, 256, 256, 64, True, None, "bwd_fused_hd64_causal"),
    ("sm_103a", 265, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 266, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 267, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 268, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 269, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 270, 128, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 177, 256, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 106, 512, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 59, 1024, 128, 128, False, None, "bwd_fused"),
    ("sm_103a", 609, 256, 256, 128, True, None, "bwd_fused_causal"),
    ("sm_103a", 616, 256, 256, 128, True, None, "bwd_fused_causal"),
    ("sm_103a", 152, 384, 384, 128, True, None, "bwd_fused_causal"),
    ("sm_103a", 153, 384, 384, 128, True, None, "bwd_fused_causal"),
    ("sm_103a", 609, 384, 384, 128, True, None, "bwd_fused_causal"),
    ("sm_107a", 848, 256, 256, 128, True, None, "bwd_fused_causal"),
    ("sm_107a", 15, 4096, 4096, 128, True, None, "bwd_fused_causal_lpt"),
)
# Calls that a piece added in this version held until the release A/B counted them slower than on their route of 0.2.1
# (GB200, ``sm_100a``: with CUDA graphs, a paired round on the slower side in a cell whose A/A noise band was wide in
# each run): the pieces leave them out, and each keeps its record of 0.2.1, with ``B = 1``: (arch, B * H, Sq, Skv, D,
# causal, record of 0.2.1 (None: the route of ``variant``)).
ONE_LAUNCH_SLOWER_IN_RELEASE: tuple[tuple[str, int, int, int, int, bool, str | None], ...] = (
    ("sm_100a", 35, 1024, 1024, 64, True, None),
)


@pytest.mark.cpu_only
def test_the_one_launch_pieces_added_in_this_version(monkeypatch) -> None:
    """Each table key of ``ONE_LAUNCH_ADDED`` ends with its added pieces, and each key of ``ONE_LAUNCH_WIDENED``
    holds its shipped table.  ``fused_record`` gives each call of ``ONE_LAUNCH_CHANGED`` its record, as one batch of
    ``B * H`` heads and as ``B * H`` batches of one head, and its record of 0.2.1 with the tables of 0.2.1 (the added
    pieces removed, the widened tables of 0.2.1 back); no planes route takes these calls.  The calls next to them (one
    head, one query tile or one key tile more or less; the causal calls one tile more or less of both) keep their record
    with the tables of 0.2.1, unless they are listed too.  Each call of ``ONE_LAUNCH_SLOWER_IN_RELEASE`` keeps its
    record of 0.2.1 with both tables, as one batch of ``B * H`` heads and as ``B * H`` batches of one head, and no
    planes route takes it."""
    before = {}
    for (table, key), pieces in ONE_LAUNCH_ADDED.items():
        shipped = getattr(cake_jit, table)[key]
        assert shipped[len(shipped) - len(pieces) :] == pieces, (table, key, shipped)
        before[(table, key)] = shipped[: len(shipped) - len(pieces)]
    for (table, key), (old, new) in ONE_LAUNCH_WIDENED.items():
        assert getattr(cake_jit, table)[key] == new, (table, key, getattr(cake_jit, table)[key])
        before[(table, key)] = old
    listed = {(arch, BH, Sq, Skv, D, causal) for arch, BH, Sq, Skv, D, causal, *_ in ONE_LAUNCH_CHANGED}
    changed, others = {}, set()
    for arch, BH, Sq, Skv, D, causal, old, new in ONE_LAUNCH_CHANGED:
        assert cake_jit.planes_variant(arch, 1, BH, Sq, Skv, D, causal) is None, (arch, BH, Sq, Skv, D, causal)
        changed[(arch, 1, BH, Sq, Skv, D, causal)] = (old, new)
        changed[(arch, BH, 1, Sq, Skv, D, causal)] = (old, new)
        steps = ((-1, 0, 0), (1, 0, 0), (0, -128, -128), (0, 128, 128))
        if not causal:
            steps += ((0, -128, 0), (0, 128, 0), (0, 0, -128), (0, 0, 128))
        for dh, dq, dk in steps:
            call = (arch, BH + dh, Sq + dq, Skv + dk, D, causal)
            if BH + dh >= 1 and Sq + dq >= 128 and Skv + dk >= 128 and call not in listed:
                others.add((arch, 1, *call[1:]))
    slower = {}
    for arch, BH, Sq, Skv, D, causal, old in ONE_LAUNCH_SLOWER_IN_RELEASE:
        assert (arch, BH, Sq, Skv, D, causal) not in listed, (arch, BH, Sq, Skv, D, causal)
        assert cake_jit.planes_variant(arch, 1, BH, Sq, Skv, D, causal) is None, (arch, BH, Sq, Skv, D, causal)
        slower[(arch, 1, BH, Sq, Skv, D, causal)] = old
        slower[(arch, BH, 1, Sq, Skv, D, causal)] = old
    calls = sorted(changed) + sorted(others) + sorted(slower)
    shipped = {call: cake_jit.fused_record(*call) for call in calls}
    for (table, key), pieces in before.items():
        monkeypatch.setitem(getattr(cake_jit, table), key, pieces)
    without = {call: cake_jit.fused_record(*call) for call in calls}
    for call, (old, new) in changed.items():
        assert (shipped[call], without[call]) == (new, old), (call, shipped[call], without[call])
    for call in others:
        assert shipped[call] == without[call], (call, shipped[call], without[call])
    for call, old in slower.items():
        assert shipped[call] == without[call] == old, (call, shipped[call], without[call])
    assert len(listed) == len(ONE_LAUNCH_CHANGED) and others and slower


# The shipped tables of the planes route: ``DD_REGION`` and ``DD_CTAS`` must be these.
SHIPPED_DD_REGION = {
    "sm_100a": (
        (1, 16, 128, 512, 8192, 16384),
        (1, 6, 4096, 16384, 1792, 3072),
        (5, 16, 128, 512, 4096, 4096),
        (1, 8, 8192, 16384, 3840, 16384),
        (1, 4, 256, 512, 4096, 4096),
        (8, 8, 4096, 16384, 1792, 2048),
        (1, 2, 4096, 4096, 4096, 8192),
        (8, 8, 4096, 4096, 2304, 4096),
        (3, 4, 4096, 4096, 4096, 4096),
        (1, 2, 128, 128, 4096, 4096),
        (4, 4, 4096, 4096, 8192, 8192),
        (5, 5, 4096, 4096, 3840, 3840),
        (6, 6, 4096, 4096, 4096, 4096),
        (8, 8, 8192, 8192, 3072, 3072),
    ),
    "sm_103a": (
        (1, 2, 4096, 16384, 1792, 16384),
        (1, 8, 4096, 16384, 1792, 2304),
        (4, 4, 4096, 16384, 1792, 16384),
        (6, 6, 4096, 16384, 1792, 8192),
        (4, 16, 128, 128, 4096, 14592),
    ),
    "sm_107a": (
        (5, 16, 128, 512, 4096, 16384),
        (1, 8, 8192, 16384, 1792, 16384),
        (1, 3, 128, 512, 4096, 16384),
        (1, 2, 2048, 4096, 1792, 8192),
        (8, 9, 2048, 4096, 1792, 2304),
        (4, 4, 256, 512, 4096, 16384),
        (4, 6, 4096, 4096, 3072, 8192),
        (3, 5, 4096, 4096, 1792, 2048),
        (7, 8, 2048, 2048, 2048, 3072),
        (4, 4, 128, 128, 4096, 9728),
        (4, 4, 128, 128, 14592, 16384),
        (3, 3, 4096, 4096, 2304, 2304),
        (3, 3, 4096, 4096, 8192, 8192),
        (6, 6, 4096, 4096, 1792, 1792),
        (8, 8, 4096, 4096, 3072, 3072),
        (8, 8, 4096, 4096, 8192, 8192),
    ),
}
SHIPPED_DD_CTAS = {"sm_100a": (136, 128), "sm_103a": (144, 136), "sm_107a": (192, 176)}
# The shipped boxes of the planes route: ``DD_S_REGION`` must be these.
SHIPPED_DD_S_REGION = {
    "sm_100a": (
        (1, 2, 8, 1024, 2048, 6144, 8192),
        (1, 1, 8, 1024, 2048, 16384, 16384),
        (1, 7, 7, 1024, 16384, 1792, 2048),
        (1, 3, 6, 1024, 1024, 3840, 4096),
        (1, 6, 9, 1024, 2048, 4096, 4096),
        (1, 5, 6, 2048, 2048, 2048, 2304),
        (1, 3, 4, 2048, 2048, 3840, 4096),
        (1, 8, 9, 1024, 2048, 2048, 2048),
        (1, 1, 4, 512, 512, 2048, 2048),
        (1, 1, 4, 4096, 4096, 16384, 16384),
        (1, 7, 7, 4096, 4096, 3840, 6144),
        (1, 7, 8, 512, 512, 2048, 2048),
        (1, 5, 6, 4096, 4096, 8192, 8192),
        (1, 6, 8, 2048, 2048, 1792, 1792),
        (1, 1, 1, 1024, 2048, 12288, 12288),
        (1, 9, 9, 1024, 2048, 8192, 8192),
        (1, 3, 3, 4096, 4096, 6144, 6144),
        (1, 3, 3, 4096, 4096, 12288, 12288),
        (1, 5, 5, 4096, 4096, 12288, 12288),
        (1, 6, 6, 2048, 2048, 3840, 3840),
        (1, 6, 6, 4096, 4096, 6144, 6144),
        (1, 8, 8, 1024, 1024, 1792, 1792),
        (1, 9, 9, 1024, 1024, 16384, 16384),
        (2, 5, 9, 4096, 16384, 1024, 1024),
        (2, 2, 4, 1024, 1024, 2048, 2304),
        (2, 5, 5, 4096, 16384, 1536, 1792),
        (2, 1, 1, 1024, 2048, 6144, 8192),
        (2, 2, 2, 2048, 2048, 3072, 4096),
        (2, 4, 4, 4096, 16384, 1536, 1536),
        (2, 6, 6, 4096, 4096, 3840, 4096),
        (2, 1, 2, 1024, 1024, 4096, 4096),
        (2, 3, 3, 4096, 8192, 8192, 8192),
        (2, 1, 1, 1024, 1024, 2048, 2048),
        (2, 6, 6, 8192, 8192, 4096, 4096),
        (2, 9, 9, 16384, 16384, 512, 512),
        (4, 5, 8, 2048, 16384, 512, 512),
        (4, 1, 2, 2048, 2048, 512, 2304),
        (4, 3, 4, 2048, 16384, 1024, 1024),
        (4, 2, 3, 2048, 16384, 1536, 1536),
        (4, 3, 9, 2048, 2048, 512, 512),
        (4, 1, 1, 2048, 2048, 3840, 4096),
        (4, 2, 2, 4096, 8192, 2304, 2304),
        (4, 9, 9, 4096, 8192, 512, 512),
        (4, 5, 5, 8192, 8192, 4096, 4096),
        (8, 1, 2, 4096, 16384, 512, 1024),
        (8, 3, 4, 4096, 16384, 512, 512),
        (8, 1, 1, 4096, 16384, 1536, 1536),
        (8, 1, 1, 4096, 16384, 2304, 2304),
        (1, 6, 6, 1024, 1024, 11520, 11520),
        (1, 9, 9, 1024, 1024, 11520, 11520),
        (1, 8, 8, 1408, 1408, 11520, 11520),
        (1, 6, 6, 1920, 1920, 11520, 11520),
        (1, 5, 5, 1408, 1408, 11520, 11520),
        (1, 4, 4, 1920, 1920, 11520, 11520),
        (1, 5, 5, 3072, 3072, 16384, 16384),
        (1, 4, 4, 2816, 2816, 12288, 12288),
        (1, 9, 9, 2048, 2048, 11776, 11776),
        (1, 9, 9, 1408, 1408, 5120, 5120),
        (1, 1, 1, 1408, 1408, 14080, 14080),
        (1, 3, 3, 1536, 1536, 11264, 11264),
        (1, 2, 2, 1024, 1024, 11264, 11264),
        (1, 5, 5, 2048, 2048, 3072, 3072),
        (1, 5, 5, 4096, 4096, 6656, 6656),
        (1, 1, 1, 3072, 3072, 12288, 12288),
        (1, 7, 7, 2816, 2816, 3584, 3584),
        (2, 9, 9, 5760, 5760, 1536, 1536),
        (1, 3, 3, 2944, 2944, 4864, 4864),
        (1, 2, 2, 1408, 1408, 11520, 11520),
        (1, 9, 9, 3072, 3072, 5120, 5120),
        (2, 6, 6, 10752, 10752, 1280, 1280),
        (2, 6, 6, 5760, 5760, 3840, 3840),
        (2, 7, 7, 6528, 6528, 1280, 1280),
        (2, 8, 8, 2944, 2944, 1792, 1792),
    ),
    "sm_103a": (
        (1, 3, 4, 2048, 2048, 6144, 12288),
        (1, 7, 9, 2048, 2048, 2048, 2048),
        (1, 7, 7, 8192, 8192, 3840, 4096),
        (1, 9, 9, 4096, 4096, 1792, 2048),
        (1, 8, 8, 2048, 2048, 1792, 2304),
        (1, 3, 3, 4096, 4096, 12288, 16384),
        (1, 3, 4, 1024, 1024, 8192, 8192),
        (1, 3, 3, 4096, 4096, 4096, 6144),
        (1, 5, 5, 4096, 8192, 6144, 6144),
        (1, 2, 5, 2048, 2048, 8192, 8192),
        (1, 3, 3, 8192, 8192, 6144, 6144),
        (1, 5, 5, 8192, 8192, 3840, 3840),
        (1, 6, 6, 2048, 2048, 4096, 4096),
        (1, 7, 7, 4096, 4096, 4096, 4096),
        (1, 8, 8, 1024, 1024, 2048, 2048),
        (1, 8, 8, 8192, 8192, 4096, 4096),
        (2, 6, 6, 8192, 8192, 3840, 4096),
        (2, 2, 2, 4096, 8192, 12288, 12288),
        (2, 3, 3, 4096, 8192, 8192, 8192),
        (2, 4, 4, 4096, 8192, 6144, 6144),
        (2, 6, 6, 4096, 4096, 4096, 4096),
        (2, 9, 9, 4096, 4096, 2304, 2304),
        (2, 10, 10, 4096, 4096, 2048, 2048),
        (4, 5, 5, 8192, 8192, 4096, 4096),
        (1, 3, 3, 1152, 1152, 12288, 12288),
        (1, 7, 7, 1408, 1408, 12288, 12288),
        (1, 9, 9, 1152, 1152, 12288, 12288),
        (1, 6, 6, 1920, 1920, 11776, 11776),
        (1, 5, 5, 1280, 1280, 11520, 11520),
        (1, 9, 9, 1280, 1280, 7680, 7680),
        (1, 9, 9, 1536, 1536, 10240, 10240),
        (1, 7, 7, 1024, 1024, 8192, 8192),
        (1, 6, 6, 1792, 1792, 5888, 5888),
        (1, 5, 5, 1408, 1408, 7936, 7936),
        (1, 7, 7, 1408, 1408, 4864, 4864),
        (1, 9, 9, 2048, 2048, 8448, 8448),
        (1, 7, 7, 1536, 1536, 8192, 8192),
        (1, 9, 9, 1024, 1024, 5888, 5888),
        (1, 9, 9, 2048, 2048, 12288, 12288),
        (1, 3, 3, 6272, 6272, 6144, 6144),
        (1, 9, 9, 1536, 1536, 3840, 3840),
        (1, 9, 9, 1152, 1152, 3072, 3072),
        (1, 9, 9, 1664, 1664, 6400, 6400),
        (1, 7, 7, 2048, 2048, 7168, 7168),
        (1, 2, 2, 1280, 1280, 12288, 12288),
        (1, 5, 5, 1280, 1280, 5632, 5632),
        (1, 7, 7, 1024, 1024, 4096, 4096),
        (1, 3, 3, 1024, 1024, 4864, 4864),
        (1, 8, 8, 5760, 5760, 3840, 3840),
        (2, 2, 2, 1280, 1280, 5120, 5120),
        (2, 2, 2, 1280, 1280, 7936, 7936),
        (2, 6, 6, 1408, 1408, 2816, 2816),
        (2, 6, 6, 5760, 5760, 3840, 3840),
        (2, 6, 6, 6784, 6784, 4096, 4096),
    ),
    "sm_107a": (
        (1, 4, 6, 1024, 2048, 3840, 8192),
        (1, 1, 8, 1024, 2048, 16384, 16384),
        (1, 3, 8, 1024, 2048, 6144, 8192),
        (1, 1, 8, 512, 512, 2048, 2048),
        (1, 6, 8, 1024, 1024, 2048, 2048),
        (1, 4, 5, 2048, 4096, 12288, 12288),
        (1, 3, 9, 1024, 1024, 4096, 4096),
        (1, 7, 9, 4096, 4096, 6144, 6144),
        (1, 10, 10, 4096, 4096, 1792, 2304),
        (1, 7, 7, 4096, 4096, 2304, 3840),
        (1, 9, 10, 8192, 8192, 2048, 2048),
        (1, 3, 4, 4096, 4096, 16384, 16384),
        (1, 6, 6, 1024, 2048, 3072, 3072),
        (1, 9, 9, 1024, 2048, 8192, 8192),
        (1, 1, 1, 1024, 1024, 12288, 12288),
        (1, 1, 1, 4096, 4096, 16384, 16384),
        (1, 2, 2, 1024, 1024, 8192, 8192),
        (1, 2, 2, 4096, 4096, 12288, 12288),
        (1, 6, 6, 4096, 4096, 2304, 2304),
        (1, 9, 9, 1024, 1024, 16384, 16384),
        (1, 9, 9, 8192, 8192, 2304, 2304),
        (1, 10, 10, 2048, 2048, 2048, 2048),
        (1, 11, 11, 4096, 4096, 2048, 2048),
        (2, 6, 8, 4096, 16384, 1536, 1536),
        (2, 7, 9, 4096, 8192, 1024, 1024),
        (2, 3, 4, 1024, 1024, 2048, 2304),
        (2, 1, 2, 1024, 1024, 1792, 2048),
        (2, 1, 2, 1024, 1024, 4096, 6144),
        (2, 1, 1, 2048, 16384, 12288, 12288),
        (2, 6, 6, 4096, 16384, 2048, 2048),
        (2, 3, 3, 2048, 2048, 3840, 4096),
        (2, 8, 8, 8192, 8192, 3840, 4096),
        (2, 7, 8, 4096, 4096, 4096, 4096),
        (2, 4, 5, 4096, 4096, 2304, 2304),
        (2, 2, 2, 4096, 8192, 16384, 16384),
        (2, 2, 2, 8192, 16384, 6144, 6144),
        (2, 4, 4, 2048, 2048, 3072, 3072),
        (2, 4, 4, 4096, 4096, 3072, 3072),
        (2, 4, 4, 4096, 8192, 8192, 8192),
        (2, 5, 5, 4096, 8192, 1536, 1536),
        (2, 5, 5, 4096, 8192, 6144, 6144),
        (2, 7, 7, 8192, 16384, 1792, 1792),
        (2, 1, 1, 1024, 1024, 8192, 8192),
        (2, 3, 3, 1024, 1024, 3840, 3840),
        (2, 5, 5, 8192, 8192, 2304, 2304),
        (2, 9, 9, 16384, 16384, 1024, 1024),
        (4, 1, 5, 2048, 2048, 512, 1024),
        (4, 7, 9, 4096, 16384, 512, 512),
        (4, 4, 6, 4096, 16384, 1024, 1024),
        (4, 3, 4, 4096, 16384, 1536, 1536),
        (4, 8, 9, 8192, 16384, 1792, 1792),
        (4, 6, 8, 2048, 2048, 512, 512),
        (4, 1, 2, 2048, 2048, 1536, 1536),
        (4, 1, 1, 16384, 16384, 6144, 6144),
        (4, 1, 1, 16384, 16384, 16384, 16384),
        (4, 2, 2, 16384, 16384, 8192, 8192),
        (4, 6, 6, 8192, 8192, 2304, 2304),
        (4, 7, 7, 8192, 8192, 2048, 2048),
        (4, 7, 7, 8192, 8192, 4096, 4096),
        (4, 7, 7, 16384, 16384, 2304, 2304),
        (4, 8, 8, 16384, 16384, 2048, 2048),
        (8, 1, 2, 4096, 16384, 512, 1536),
        (8, 3, 6, 4096, 16384, 512, 512),
        (8, 3, 3, 4096, 16384, 1024, 1024),
        (8, 7, 8, 16384, 16384, 1024, 1024),
        (8, 5, 5, 16384, 16384, 1536, 1536),
        (8, 7, 7, 16384, 16384, 2048, 2048),
        (1, 4, 4, 1408, 1408, 14080, 14080),
        (1, 6, 6, 1024, 1024, 11520, 11520),
        (1, 6, 6, 1408, 1408, 14080, 14080),
        (1, 9, 9, 1024, 1024, 11520, 11520),
        (1, 7, 7, 1408, 1408, 8448, 8448),
        (1, 8, 8, 1408, 1408, 11520, 11520),
        (1, 9, 9, 1408, 1408, 15616, 15616),
        (1, 9, 9, 1408, 1408, 6912, 6912),
        (1, 9, 9, 2048, 2048, 11776, 11776),
        (1, 11, 11, 5888, 5888, 1792, 1792),
        (1, 2, 2, 1280, 1280, 11520, 11520),
        (1, 5, 5, 1408, 1408, 10496, 10496),
        (1, 2, 2, 1920, 1920, 12288, 12288),
        (1, 3, 3, 1408, 1408, 11520, 11520),
        (1, 3, 3, 1024, 1024, 11264, 11264),
        (1, 10, 10, 5504, 5504, 2304, 2304),
        (1, 2, 2, 2816, 2816, 12288, 12288),
        (1, 11, 11, 2816, 2816, 1792, 1792),
        (2, 2, 2, 1664, 1664, 8192, 8192),
        (2, 2, 2, 2816, 2816, 8448, 8448),
        (2, 8, 8, 6784, 6784, 4096, 4096),
        (4, 7, 7, 11392, 11392, 2304, 2304),
        (2, 9, 9, 5760, 5760, 1280, 1280),
        (4, 6, 6, 13824, 13824, 2304, 2304),
        (2, 8, 8, 5760, 5760, 3840, 3840),
    ),
}
# The sizes ``(B * H, Sq, Skv)`` that the planes route leaves for the route of ``fused_record``: ``DD_EXCLUDED`` must
# be these.
SHIPPED_DD_EXCLUDED = {
    "sm_100a": None,
    "sm_103a": None,
    "sm_107a": (
        (3, 8192, 4096),
        (4, 8192, 3072),
        (8, 4096, 1792),
    ),
}
# The sizes ``(B * H, Sq, Skv)`` that take the planes variant of their q_split S although their dq_part needs more than
# ``DD_WORKSPACE_CAP``: ``DD_WIDE`` must be these.
SHIPPED_DD_WIDE = {
    "sm_100a": {
        (4, 16384, 8192): 1,
        (2, 16384, 16384): 1,
    },
    "sm_103a": {
        (4, 16384, 8192): 1,
        (2, 16384, 16384): 1,
    },
    "sm_107a": {
        (8, 32768, 2048): 4,
        (4, 16384, 8192): 2,
        (2, 16384, 16384): 2,
    },
}

# Calls measured on GB300 (sm_103a) that take the planes route, and the q_split S and fold slice width W the route
# gives each: (B, H, Sq, Skv, S, W).
SM103A_PLANES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 2, 8192, 8192, 1, 32),
    (1, 4, 4096, 4096, 1, 32),
    (1, 8, 4096, 2048, 1, 32),
    (1, 1, 16384, 16384, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 4, 8192, 4096, 1, 32),
    (1, 4, 4096, 8192, 1, 32),
    (2, 2, 4096, 8192, 1, 32),
    (1, 2, 8192, 16384, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 6, 4096, 8192, 1, 32),
    (1, 6, 5376, 8192, 1, 32),  # dq_part 504 MiB: the B * H 6 piece at its key bound
    (1, 4, 4096, 16384, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 4, 8192, 8192, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 2, 4096, 16384, 1, 32),
    (1, 2, 16384, 8192, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 2, 4096, 8192, 1, 32),
    (1, 16, 128, 9728, 1, 16),
    (1, 4, 128, 14592, 1, 16),
    (1, 8, 128, 9728, 1, 16),
    (1, 16, 128, 4096, 1, 16),
    (1, 16, 128, 8192, 1, 16),
    (1, 4, 128, 4096, 1, 16),
    (1, 4, 128, 8192, 1, 16),
    (1, 1, 16384, 8192, 2, 32),
    (1, 4, 4096, 2048, 2, 32),  # dq_part 64 MiB: the CTA cap of DD_SMALL
    (1, 1, 4096, 8192, 2, 32),
    (1, 3, 8192, 2048, 2, 32),
    (1, 3, 4096, 2304, 2, 32),  # B * H 3 at the key bound of the B * H 1-8 piece
    (1, 2, 8192, 4096, 2, 32),
    (1, 2, 4096, 2048, 4, 32),
    (1, 1, 8192, 3072, 4, 32),
    (1, 1, 8192, 3840, 4, 32),
    (1, 1, 4096, 3072, 4, 32),
    (1, 2, 8192, 2048, 4, 32),
    (1, 2, 4096, 2304, 4, 32),
    (1, 1, 8192, 4096, 4, 32),
    (1, 1, 8192, 2304, 8, 32),
    (1, 1, 8192, 1792, 8, 32),
    (1, 1, 8192, 2048, 8, 32),
)
# Calls on the inner side of bounds of the sm_103a planes region: (B, H, Sq, Skv, S, W).
SM103A_PLANES_EDGES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 8, 4096, 1792, 1, 32),  # B * H 8, the upper bound of the B * H 1-8 piece, Sq and Skv at their lower bounds
    (1, 1, 4096, 1792, 8, 32),  # q_split 8 with four query tiles per range
    (4, 1, 4096, 2048, 2, 32),  # four batches of one head
    (2, 2, 16384, 4096, 1, 32),  # dq_part at the cap, two batches of two heads
    (1, 16, 128, 14592, 1, 16),  # the upper bounds of the one-query-tile piece
    (2, 2, 128, 4096, 1, 16),  # the lower bounds of the one-query-tile piece, two batches of two heads
    (1, 8, 4096, 2304, 1, 32),  # B * H 8 at the key bound of the B * H 1-8 piece
    (1, 7, 4096, 2304, 1, 32),  # B * H 7, the same
    (1, 5, 4096, 2304, 1, 32),  # B * H 5, the same
    (1, 8, 14464, 2304, 1, 32),  # B * H 8 at the same bound, dq_part 508.5 MiB below the cap
    (1, 6, 4096, 2560, 1, 32),  # B * H 6 one key pair above the B * H 1-8 piece: the B * H 6 piece
    (2, 3, 4096, 8192, 1, 32),  # the B * H 6 piece in two batches of three heads
)
# Calls next to the bounds of the sm_103a planes region that take no planes route: (B, H, Sq, Skv, D, causal).
SM103A_NOT_PLANES: tuple[tuple[int, int, int, int, int, bool], ...] = (
    (1, 9, 4096, 2048, 128, False),  # B * H 9 above the B * H 1-8 piece
    (3, 3, 4096, 2048, 128, False),  # B * H 9 in three batches
    (1, 1, 2048, 2048, 128, False),  # Sq below the B * H 1-2 piece
    (1, 1, 3968, 2048, 128, False),  # Sq one query tile below the B * H 1-2 piece
    (1, 1, 16512, 2048, 128, False),  # Sq one query tile above the B * H 1-2 piece
    (1, 1, 8192, 1536, 128, False),  # Skv below the B * H 1-2 piece
    (1, 1, 4096, 16640, 128, False),  # Skv one key pair above the B * H 1-2 piece
    (1, 1, 8192, 1920, 128, False),  # Skv not a multiple of 256
    (1, 8, 16384, 16384, 128, False),  # dq_part 4 GiB, above the cap
    (1, 2, 8448, 16384, 128, False),  # dq_part 528 MiB, above the cap
    (1, 3, 128, 8192, 128, False),  # B * H below the one-query-tile piece
    (1, 17, 128, 8192, 128, False),  # B * H above the one-query-tile piece
    (1, 4, 256, 14592, 128, False),  # Sq above the one-query-tile piece
    (1, 4, 128, 3840, 128, False),  # Skv below the one-query-tile piece
    (1, 4, 128, 14848, 128, False),  # Skv above the one-query-tile piece
    (1, 1, 8192, 8192, 128, True),  # the mask
    (1, 2, 8192, 8192, 64, False),  # head dimension 64
    (1, 4, 128, 4096, 64, False),  # head dimension 64, one query tile
    (1, 3, 4096, 2560, 128, False),  # B * H 3 one key pair above the B * H 1-8 piece
    (1, 5, 4096, 2560, 128, False),  # B * H 5, the same
    (1, 7, 4096, 2560, 128, False),  # B * H 7, the same
    (1, 8, 4096, 2560, 128, False),  # B * H 8, the same
    (1, 8, 14592, 2304, 128, False),  # dq_part 513 MiB, above the cap
    (1, 7, 4096, 3072, 128, False),  # B * H 7 above the B * H 1-8 piece
    (1, 3, 4096, 7680, 128, False),
    (1, 8, 4096, 7680, 128, False),
    (1, 3, 4096, 8192, 128, False),
    (1, 5, 4096, 8192, 128, False),
    (1, 7, 4096, 8192, 128, False),
    (7, 1, 4096, 8192, 128, False),  # B * H 7 in seven batches
    (1, 8, 4096, 8192, 128, False),  # dq_part at the cap
    (1, 6, 4096, 8448, 128, False),  # B * H 6 one key pair above the B * H 6 piece
    (1, 6, 4096, 10752, 128, False),  # B * H 6 near the cap, above the B * H 6 piece
)
# Calls measured on GB200 (sm_100a) that take the planes route, and the q_split S and fold slice width W the route
# gives each: (B, H, Sq, Skv, S, W).  The planes route is faster than the route the call takes without it in every
# paired round, CUDA graphs and eager.
SM100A_PLANES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 1, 128, 4096, 1, 16),
    (1, 1, 128, 8192, 1, 16),
    (1, 1, 128, 9728, 1, 16),
    (1, 1, 128, 13568, 1, 16),
    (1, 1, 128, 14592, 1, 16),
    (1, 1, 128, 16384, 1, 16),
    (1, 1, 256, 4096, 1, 32),
    (1, 1, 256, 8192, 1, 32),
    (1, 1, 256, 9728, 1, 32),
    (1, 1, 256, 13568, 1, 32),
    (1, 1, 256, 14592, 1, 32),
    (1, 1, 256, 16384, 1, 32),
    (1, 1, 512, 4096, 1, 32),
    (1, 1, 512, 8192, 1, 32),
    (1, 1, 512, 9728, 1, 32),
    (1, 1, 512, 13568, 1, 32),
    (1, 1, 512, 14592, 1, 32),
    (1, 1, 512, 16384, 1, 32),
    (1, 1, 4096, 1792, 8, 32),
    (1, 1, 4096, 2048, 8, 32),
    (1, 1, 4096, 2304, 4, 32),
    (1, 1, 4096, 3072, 4, 32),
    (1, 1, 4096, 4096, 4, 32),
    (1, 1, 4096, 8192, 2, 32),
    (1, 1, 8192, 1792, 8, 32),
    (1, 1, 8192, 2048, 8, 32),
    (1, 1, 8192, 2304, 4, 32),
    (1, 1, 8192, 3072, 4, 32),
    (1, 1, 8192, 3840, 4, 32),
    (1, 1, 8192, 4096, 4, 32),
    (1, 1, 8192, 8192, 2, 32),
    (1, 1, 16384, 1792, 8, 32),
    (1, 1, 16384, 2048, 8, 32),
    (1, 1, 16384, 2304, 4, 32),
    (1, 1, 16384, 3072, 4, 32),
    (1, 1, 16384, 4096, 4, 32),
    (1, 1, 16384, 8192, 2, 32),
    (1, 1, 16384, 16384, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 2, 128, 4096, 1, 16),
    (1, 2, 128, 8192, 1, 16),
    (1, 2, 128, 9728, 1, 16),
    (1, 2, 128, 13568, 1, 16),
    (1, 2, 128, 14592, 1, 16),
    (1, 2, 128, 16384, 1, 16),
    (1, 2, 256, 4096, 1, 32),
    (1, 2, 256, 8192, 1, 32),
    (1, 2, 256, 9728, 1, 32),
    (1, 2, 256, 13568, 1, 32),
    (1, 2, 256, 14592, 1, 32),
    (1, 2, 256, 16384, 1, 32),
    (1, 2, 512, 4096, 1, 32),
    (1, 2, 512, 8192, 1, 32),
    (1, 2, 512, 9728, 1, 32),
    (1, 2, 512, 13568, 1, 32),
    (1, 2, 512, 14592, 1, 32),
    (1, 2, 512, 16384, 1, 32),
    (1, 2, 4096, 1792, 4, 32),
    (1, 2, 4096, 2048, 4, 32),
    (1, 2, 4096, 2304, 2, 32),
    (1, 2, 4096, 3072, 2, 32),
    (1, 2, 4096, 4096, 2, 32),
    (1, 2, 4096, 8192, 1, 32),
    (1, 2, 8192, 1792, 4, 32),
    (1, 2, 8192, 2048, 4, 32),
    (1, 2, 8192, 2304, 2, 32),
    (1, 2, 8192, 3072, 2, 32),
    (1, 2, 8192, 4096, 2, 32),
    (1, 2, 8192, 8192, 1, 32),
    (1, 2, 16384, 1792, 4, 32),
    (1, 2, 16384, 2048, 4, 32),
    (1, 2, 16384, 2304, 2, 32),
    (1, 2, 16384, 3072, 2, 32),
    (1, 2, 16384, 4096, 2, 32),
    (1, 2, 16384, 8192, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 3, 128, 8192, 1, 16),
    (1, 3, 128, 16384, 1, 16),
    (1, 3, 256, 4096, 1, 32),
    (1, 3, 256, 9728, 1, 32),
    (1, 3, 256, 13568, 1, 32),
    (1, 3, 256, 14592, 1, 32),
    (1, 3, 512, 4096, 1, 32),
    (1, 3, 512, 8192, 1, 32),
    (1, 3, 512, 16384, 1, 32),
    (1, 3, 4096, 1792, 2, 32),
    (1, 3, 4096, 2048, 2, 32),
    (1, 3, 4096, 2304, 2, 32),
    (1, 3, 4096, 3072, 1, 32),
    (1, 3, 4096, 4096, 1, 32),
    (1, 3, 8192, 1792, 2, 32),
    (1, 3, 8192, 2048, 2, 32),
    (1, 3, 8192, 2304, 2, 32),
    (1, 3, 8192, 3072, 1, 32),
    (1, 3, 8192, 4096, 1, 32),
    (1, 3, 8192, 8192, 1, 32),
    (1, 3, 16384, 1792, 2, 32),
    (1, 3, 16384, 2048, 2, 32),
    (1, 3, 16384, 2304, 2, 32),
    (1, 3, 16384, 3072, 1, 32),
    (1, 3, 16384, 4096, 1, 32),
    (1, 4, 128, 8192, 1, 16),
    (1, 4, 128, 9728, 1, 16),
    (1, 4, 128, 13568, 1, 16),
    (1, 4, 128, 14592, 1, 16),
    (1, 4, 128, 16384, 1, 16),
    (1, 4, 256, 4096, 1, 32),
    (1, 4, 256, 8192, 1, 32),
    (1, 4, 256, 9728, 1, 32),
    (1, 4, 256, 13568, 1, 32),
    (1, 4, 256, 14592, 1, 32),
    (1, 4, 256, 16384, 1, 32),
    (1, 4, 512, 4096, 1, 32),
    (1, 4, 512, 8192, 1, 32),
    (1, 4, 512, 9728, 1, 32),
    (1, 4, 512, 13568, 1, 32),
    (1, 4, 512, 14592, 1, 32),
    (1, 4, 512, 16384, 1, 32),
    (1, 4, 4096, 1792, 2, 32),
    (1, 4, 4096, 2048, 2, 32),
    (1, 4, 4096, 2304, 1, 32),
    (1, 4, 4096, 3072, 1, 32),
    (1, 4, 4096, 4096, 1, 32),
    (1, 4, 4096, 8192, 1, 32),
    (1, 4, 8192, 1792, 2, 32),
    (1, 4, 8192, 2048, 2, 32),
    (1, 4, 8192, 2304, 1, 32),
    (1, 4, 8192, 3072, 1, 32),
    (1, 4, 8192, 4096, 1, 32),
    (1, 4, 8192, 8192, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 4, 16384, 1792, 2, 32),
    (1, 4, 16384, 2048, 2, 32),
    (1, 4, 16384, 2304, 1, 32),
    (1, 4, 16384, 3072, 1, 32),
    (1, 4, 16384, 4096, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 5, 128, 4096, 1, 16),
    (1, 5, 128, 8192, 1, 16),
    (1, 5, 128, 16384, 1, 16),
    (1, 5, 256, 4096, 1, 32),
    (1, 5, 256, 9728, 1, 32),
    (1, 5, 256, 13568, 1, 32),
    (1, 5, 256, 14592, 1, 32),
    (1, 5, 512, 4096, 1, 32),
    (1, 5, 512, 8192, 1, 32),
    (1, 5, 512, 16384, 1, 32),
    (1, 5, 4096, 1792, 1, 32),
    (1, 5, 4096, 2048, 1, 32),
    (1, 5, 4096, 2304, 1, 32),
    (1, 5, 4096, 3072, 1, 32),
    (1, 5, 4096, 3840, 1, 32),
    (1, 5, 8192, 1792, 1, 32),
    (1, 5, 8192, 2048, 1, 32),
    (1, 5, 8192, 2304, 1, 32),
    (1, 5, 8192, 3072, 1, 32),
    (1, 5, 8192, 3840, 1, 32),
    (1, 5, 16384, 1792, 1, 32),
    (1, 5, 16384, 2048, 1, 32),
    (1, 5, 16384, 2304, 1, 32),
    (1, 5, 16384, 3072, 1, 32),
    (1, 6, 128, 4096, 1, 16),
    (1, 6, 128, 8192, 1, 16),
    (1, 6, 128, 16384, 1, 16),
    (1, 6, 256, 4096, 1, 32),
    (1, 6, 256, 9728, 1, 32),
    (1, 6, 256, 13568, 1, 32),
    (1, 6, 256, 14592, 1, 32),
    (1, 6, 512, 4096, 1, 32),
    (1, 6, 512, 8192, 1, 32),
    (1, 6, 512, 16384, 1, 32),
    (1, 6, 4096, 1792, 1, 32),
    (1, 6, 4096, 2048, 1, 32),
    (1, 6, 4096, 2304, 1, 32),
    (1, 6, 4096, 3072, 1, 32),
    (1, 6, 4096, 4096, 1, 32),
    (1, 6, 8192, 1792, 1, 32),
    (1, 6, 8192, 2048, 1, 32),
    (1, 6, 8192, 2304, 1, 32),
    (1, 6, 8192, 3072, 1, 32),
    (1, 6, 8192, 3840, 1, 32),
    (1, 6, 16384, 1792, 1, 32),
    (1, 6, 16384, 2048, 1, 32),
    (1, 6, 16384, 2304, 1, 32),
    (1, 7, 128, 4096, 1, 16),
    (1, 7, 128, 8192, 1, 16),
    (1, 7, 128, 16384, 1, 16),
    (1, 7, 256, 4096, 1, 32),
    (1, 7, 256, 9728, 1, 32),
    (1, 7, 256, 13568, 1, 32),
    (1, 7, 256, 14592, 1, 32),
    (1, 7, 512, 4096, 1, 32),
    (1, 7, 512, 8192, 1, 32),
    (1, 7, 512, 16384, 1, 32),
    (1, 7, 8192, 3840, 1, 32),
    (1, 8, 128, 4096, 1, 16),
    (1, 8, 128, 8192, 1, 16),
    (1, 8, 128, 9728, 1, 16),
    (1, 8, 128, 13568, 1, 16),
    (1, 8, 128, 14592, 1, 16),
    (1, 8, 128, 16384, 1, 16),
    (1, 8, 256, 4096, 1, 32),
    (1, 8, 256, 8192, 1, 32),
    (1, 8, 256, 9728, 1, 32),
    (1, 8, 256, 13568, 1, 32),
    (1, 8, 256, 14592, 1, 32),
    (1, 8, 256, 16384, 1, 32),
    (1, 8, 512, 4096, 1, 32),
    (1, 8, 512, 8192, 1, 32),
    (1, 8, 512, 9728, 1, 32),
    (1, 8, 512, 13568, 1, 32),
    (1, 8, 512, 14592, 1, 32),
    (1, 8, 512, 16384, 1, 32),
    (1, 8, 4096, 1792, 1, 32),
    (1, 8, 4096, 2048, 1, 32),
    (1, 8, 4096, 2304, 1, 32),
    (1, 8, 4096, 3072, 1, 32),
    (1, 8, 4096, 4096, 1, 32),
    (1, 8, 8192, 1792, 1, 32),
    (1, 8, 8192, 2048, 1, 32),
    (1, 8, 8192, 3072, 1, 32),
    (1, 8, 8192, 4096, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 8, 16384, 1792, 1, 32),
    (1, 8, 16384, 2048, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 9, 128, 4096, 1, 16),
    (1, 9, 128, 8192, 1, 16),
    (1, 9, 128, 16384, 1, 16),
    (1, 9, 256, 4096, 1, 32),
    (1, 9, 256, 9728, 1, 32),
    (1, 9, 256, 13568, 1, 32),
    (1, 9, 256, 14592, 1, 32),
    (1, 9, 512, 4096, 1, 32),
    (1, 9, 512, 8192, 1, 32),
    (1, 9, 512, 16384, 1, 32),
    (1, 10, 128, 4096, 1, 16),
    (1, 10, 128, 8192, 1, 16),
    (1, 10, 128, 16384, 1, 16),
    (1, 10, 256, 4096, 1, 32),
    (1, 10, 256, 9728, 1, 32),
    (1, 10, 256, 13568, 1, 32),
    (1, 10, 256, 14592, 1, 32),
    (1, 10, 512, 4096, 1, 32),
    (1, 10, 512, 8192, 1, 32),
    (1, 10, 512, 16384, 1, 32),
    (1, 11, 128, 4096, 1, 16),
    (1, 11, 128, 8192, 1, 16),
    (1, 11, 128, 16384, 1, 16),
    (1, 11, 256, 4096, 1, 32),
    (1, 11, 256, 9728, 1, 32),
    (1, 11, 256, 13568, 1, 32),
    (1, 11, 256, 14592, 1, 32),
    (1, 11, 512, 4096, 1, 32),
    (1, 11, 512, 8192, 1, 32),
    (1, 11, 512, 16384, 1, 32),
    (1, 12, 128, 4096, 1, 16),
    (1, 12, 128, 8192, 1, 16),
    (1, 12, 128, 16384, 1, 16),
    (1, 12, 256, 4096, 1, 32),
    (1, 12, 256, 9728, 1, 32),
    (1, 12, 256, 13568, 1, 32),
    (1, 12, 256, 14592, 1, 32),
    (1, 12, 512, 4096, 1, 32),
    (1, 12, 512, 8192, 1, 32),
    (1, 12, 512, 16384, 1, 32),
    (1, 13, 128, 4096, 1, 16),
    (1, 13, 128, 8192, 1, 16),
    (1, 13, 128, 16384, 1, 16),
    (1, 13, 256, 4096, 1, 32),
    (1, 13, 256, 9728, 1, 32),
    (1, 13, 256, 13568, 1, 32),
    (1, 13, 256, 14592, 1, 32),
    (1, 13, 512, 4096, 1, 32),
    (1, 13, 512, 8192, 1, 32),
    (1, 13, 512, 16384, 1, 32),
    (1, 14, 128, 4096, 1, 16),
    (1, 14, 128, 8192, 1, 16),
    (1, 14, 128, 16384, 1, 16),
    (1, 14, 256, 4096, 1, 32),
    (1, 14, 256, 9728, 1, 32),
    (1, 14, 256, 13568, 1, 32),
    (1, 14, 256, 14592, 1, 32),
    (1, 14, 512, 4096, 1, 32),
    (1, 14, 512, 8192, 1, 32),
    (1, 14, 512, 16384, 1, 32),
    (1, 15, 128, 4096, 1, 16),
    (1, 15, 128, 8192, 1, 16),
    (1, 15, 128, 16384, 1, 16),
    (1, 15, 256, 4096, 1, 32),
    (1, 15, 256, 9728, 1, 32),
    (1, 15, 256, 13568, 1, 32),
    (1, 15, 256, 14592, 1, 32),
    (1, 15, 512, 4096, 1, 32),
    (1, 15, 512, 8192, 1, 32),
    (1, 15, 512, 16384, 1, 32),
    (1, 16, 128, 4096, 1, 16),
    (1, 16, 128, 8192, 1, 16),
    (1, 16, 128, 9728, 1, 16),
    (1, 16, 128, 13568, 1, 16),
    (1, 16, 128, 14592, 1, 16),
    (1, 16, 128, 16384, 1, 16),
    (1, 16, 256, 4096, 1, 32),
    (1, 16, 256, 8192, 1, 32),
    (1, 16, 256, 9728, 1, 32),
    (1, 16, 256, 13568, 1, 32),
    (1, 16, 256, 14592, 1, 32),
    (1, 16, 256, 16384, 1, 32),
    (1, 16, 512, 4096, 1, 32),
    (1, 16, 512, 8192, 1, 32),
    (1, 16, 512, 9728, 1, 32),
    (1, 16, 512, 13568, 1, 32),
    (1, 16, 512, 14592, 1, 32),
    (1, 16, 512, 16384, 1, 32),
)
# Calls measured on VR200 (sm_107a) that take the planes route, as ``SM100A_PLANES``.
SM107A_PLANES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 1, 128, 4096, 1, 16),
    (1, 1, 128, 8192, 1, 16),
    (1, 1, 128, 9728, 1, 16),
    (1, 1, 128, 13568, 1, 16),
    (1, 1, 128, 14592, 1, 16),
    (1, 1, 128, 16384, 1, 16),
    (1, 1, 256, 4096, 1, 32),
    (1, 1, 256, 8192, 1, 32),
    (1, 1, 256, 9728, 1, 32),
    (1, 1, 256, 13568, 1, 32),
    (1, 1, 256, 14592, 1, 32),
    (1, 1, 256, 16384, 1, 32),
    (1, 1, 512, 4096, 1, 32),
    (1, 1, 512, 8192, 1, 32),
    (1, 1, 512, 9728, 1, 32),
    (1, 1, 512, 13568, 1, 32),
    (1, 1, 512, 14592, 1, 32),
    (1, 1, 512, 16384, 1, 32),
    (1, 1, 2048, 2048, 4, 32),
    (1, 1, 2048, 2304, 4, 32),
    (1, 1, 2048, 3072, 4, 32),
    (1, 1, 2048, 4096, 4, 32),
    (1, 1, 2048, 8192, 2, 32),
    (1, 1, 3072, 2304, 4, 32),
    (1, 1, 3072, 3072, 4, 32),
    (1, 1, 3072, 4096, 4, 32),
    (1, 1, 3072, 8192, 2, 32),
    (1, 1, 4096, 1792, 8, 32),
    (1, 1, 4096, 2048, 8, 32),
    (1, 1, 4096, 2304, 8, 32),
    (1, 1, 4096, 3072, 8, 32),
    (1, 1, 4096, 4096, 4, 32),
    (1, 1, 4096, 8192, 2, 32),
    (1, 1, 8192, 1792, 8, 32),
    (1, 1, 8192, 2048, 8, 32),
    (1, 1, 8192, 2304, 8, 32),
    (1, 1, 8192, 3072, 8, 32),
    (1, 1, 8192, 4096, 4, 32),
    (1, 1, 8192, 8192, 2, 32),
    (1, 1, 16384, 1792, 8, 32),
    (1, 1, 16384, 2048, 8, 32),
    (1, 1, 16384, 2304, 8, 32),
    (1, 1, 16384, 3072, 4, 32),
    (1, 1, 16384, 4096, 4, 32),
    (1, 1, 16384, 8192, 2, 32),
    (1, 1, 16384, 16384, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 2, 128, 4096, 1, 16),
    (1, 2, 128, 8192, 1, 16),
    (1, 2, 128, 9728, 1, 16),
    (1, 2, 128, 13568, 1, 16),
    (1, 2, 128, 14592, 1, 16),
    (1, 2, 128, 16384, 1, 16),
    (1, 2, 256, 4096, 1, 32),
    (1, 2, 256, 8192, 1, 32),
    (1, 2, 256, 9728, 1, 32),
    (1, 2, 256, 13568, 1, 32),
    (1, 2, 256, 14592, 1, 32),
    (1, 2, 256, 16384, 1, 32),
    (1, 2, 512, 4096, 1, 32),
    (1, 2, 512, 8192, 1, 32),
    (1, 2, 512, 9728, 1, 32),
    (1, 2, 512, 13568, 1, 32),
    (1, 2, 512, 14592, 1, 32),
    (1, 2, 512, 16384, 1, 32),
    (1, 2, 2048, 2304, 4, 32),
    (1, 2, 2048, 3072, 4, 32),
    (1, 2, 2048, 4096, 2, 32),
    (1, 2, 2048, 8192, 1, 32),
    (1, 2, 3072, 2304, 4, 32),
    (1, 2, 3072, 3072, 4, 32),
    (1, 2, 3072, 4096, 2, 32),
    (1, 2, 3072, 8192, 1, 32),
    (1, 2, 4096, 1792, 4, 32),
    (1, 2, 4096, 2048, 4, 32),
    (1, 2, 4096, 2304, 4, 32),
    (1, 2, 4096, 3072, 4, 32),
    (1, 2, 4096, 4096, 2, 32),
    (1, 2, 4096, 8192, 1, 32),
    (1, 2, 8192, 1792, 4, 32),
    (1, 2, 8192, 2048, 4, 32),
    (1, 2, 8192, 2304, 4, 32),
    (1, 2, 8192, 3072, 2, 32),
    (1, 2, 8192, 4096, 2, 32),
    (1, 2, 8192, 8192, 1, 32),
    (1, 2, 8192, 16384, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 2, 16384, 1792, 4, 32),
    (1, 2, 16384, 2048, 4, 32),
    (1, 2, 16384, 2304, 4, 32),
    (1, 2, 16384, 3072, 2, 32),
    (1, 2, 16384, 4096, 2, 32),
    (1, 2, 16384, 8192, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 3, 128, 4096, 1, 16),
    (1, 3, 128, 8192, 1, 16),
    (1, 3, 128, 9728, 1, 16),
    (1, 3, 128, 13568, 1, 16),
    (1, 3, 128, 14592, 1, 16),
    (1, 3, 128, 16384, 1, 16),
    (1, 3, 256, 4096, 1, 32),
    (1, 3, 256, 8192, 1, 32),
    (1, 3, 256, 13568, 1, 32),
    (1, 3, 256, 16384, 1, 32),
    (1, 3, 512, 4096, 1, 32),
    (1, 3, 512, 9728, 1, 32),
    (1, 3, 512, 14592, 1, 32),
    (1, 3, 512, 16384, 1, 32),
    (1, 3, 4096, 1792, 4, 32),
    (1, 3, 4096, 2048, 4, 32),
    (1, 3, 4096, 2304, 2, 32),
    (1, 3, 4096, 8192, 1, 32),
    (1, 3, 8192, 1792, 4, 32),
    (1, 3, 8192, 2048, 2, 32),
    (1, 3, 8192, 2304, 2, 32),
    (1, 3, 8192, 3072, 2, 32),
    (1, 3, 8192, 4096, 1, 32),
    (1, 3, 8192, 8192, 1, 32),
    (1, 3, 16384, 1792, 4, 32),
    (1, 3, 16384, 2048, 2, 32),
    (1, 3, 16384, 2304, 2, 32),
    (1, 3, 16384, 3072, 2, 32),
    (1, 3, 16384, 4096, 1, 32),
    (1, 4, 128, 4096, 1, 16),
    (1, 4, 128, 8192, 1, 16),
    (1, 4, 128, 9728, 1, 16),
    (1, 4, 128, 14592, 1, 16),
    (1, 4, 128, 16384, 1, 16),
    (1, 4, 256, 4096, 1, 32),
    (1, 4, 256, 8192, 1, 32),
    (1, 4, 256, 9728, 1, 32),
    (1, 4, 256, 13568, 1, 32),
    (1, 4, 256, 14592, 1, 32),
    (1, 4, 256, 16384, 1, 32),
    (1, 4, 512, 4096, 1, 32),
    (1, 4, 512, 8192, 1, 32),
    (1, 4, 512, 9728, 1, 32),
    (1, 4, 512, 13568, 1, 32),
    (1, 4, 512, 14592, 1, 32),
    (1, 4, 512, 16384, 1, 32),
    (1, 4, 4096, 1792, 2, 32),
    (1, 4, 4096, 2048, 2, 32),
    (1, 4, 4096, 3072, 1, 32),
    (1, 4, 4096, 4096, 1, 32),
    (1, 4, 4096, 8192, 1, 32),
    (1, 4, 8192, 1792, 2, 32),
    (1, 4, 8192, 2048, 2, 32),
    (1, 4, 8192, 2304, 2, 32),
    (1, 4, 8192, 3072, 1, 32),
    (1, 4, 8192, 4096, 1, 32),
    (1, 4, 8192, 8192, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 4, 16384, 1792, 2, 32),
    (1, 4, 16384, 2048, 2, 32),
    (1, 4, 16384, 2304, 2, 32),
    (1, 4, 16384, 3072, 1, 32),
    (1, 4, 16384, 4096, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 5, 128, 4096, 1, 16),
    (1, 5, 128, 8192, 1, 16),
    (1, 5, 128, 9728, 1, 16),
    (1, 5, 128, 13568, 1, 16),
    (1, 5, 128, 14592, 1, 16),
    (1, 5, 128, 16384, 1, 16),
    (1, 5, 256, 4096, 1, 32),
    (1, 5, 256, 8192, 1, 32),
    (1, 5, 256, 13568, 1, 32),
    (1, 5, 256, 16384, 1, 32),
    (1, 5, 512, 4096, 1, 32),
    (1, 5, 512, 9728, 1, 32),
    (1, 5, 512, 14592, 1, 32),
    (1, 5, 512, 16384, 1, 32),
    (1, 5, 4096, 1792, 2, 32),
    (1, 5, 4096, 2048, 2, 32),
    (1, 5, 4096, 3072, 1, 32),
    (1, 5, 4096, 4096, 1, 32),
    (1, 5, 4096, 8192, 1, 32),
    (1, 5, 8192, 1792, 2, 32),
    (1, 5, 8192, 2048, 2, 32),
    (1, 5, 8192, 3072, 1, 32),
    (1, 5, 16384, 1792, 2, 32),
    (1, 5, 16384, 2304, 1, 32),
    (1, 6, 128, 4096, 1, 16),
    (1, 6, 128, 8192, 1, 16),
    (1, 6, 128, 9728, 1, 16),
    (1, 6, 128, 13568, 1, 16),
    (1, 6, 128, 14592, 1, 16),
    (1, 6, 128, 16384, 1, 16),
    (1, 6, 256, 4096, 1, 32),
    (1, 6, 256, 8192, 1, 32),
    (1, 6, 256, 13568, 1, 32),
    (1, 6, 256, 16384, 1, 32),
    (1, 6, 512, 4096, 1, 32),
    (1, 6, 512, 9728, 1, 32),
    (1, 6, 512, 14592, 1, 32),
    (1, 6, 512, 16384, 1, 32),
    (1, 6, 4096, 1792, 2, 32),
    (1, 6, 4096, 3072, 1, 32),
    (1, 6, 4096, 4096, 1, 32),
    (1, 6, 4096, 8192, 1, 32),
    (1, 6, 8192, 1792, 2, 32),
    (1, 6, 8192, 2048, 1, 32),
    (1, 6, 8192, 3072, 1, 32),
    (1, 6, 16384, 1792, 2, 32),
    (1, 6, 16384, 2304, 1, 32),
    (1, 7, 128, 4096, 1, 16),
    (1, 7, 128, 8192, 1, 16),
    (1, 7, 128, 9728, 1, 16),
    (1, 7, 128, 13568, 1, 16),
    (1, 7, 128, 14592, 1, 16),
    (1, 7, 128, 16384, 1, 16),
    (1, 7, 256, 4096, 1, 32),
    (1, 7, 256, 8192, 1, 32),
    (1, 7, 256, 13568, 1, 32),
    (1, 7, 256, 16384, 1, 32),
    (1, 7, 512, 4096, 1, 32),
    (1, 7, 512, 9728, 1, 32),
    (1, 7, 512, 14592, 1, 32),
    (1, 7, 512, 16384, 1, 32),
    (1, 7, 2048, 2048, 1, 32),
    (1, 7, 2048, 2304, 1, 32),
    (1, 7, 2048, 3072, 1, 32),
    (1, 7, 8192, 1792, 1, 32),
    (1, 7, 8192, 2048, 1, 32),
    (1, 7, 8192, 3072, 1, 32),
    (1, 7, 16384, 1792, 1, 32),
    (1, 7, 16384, 2304, 1, 32),
    (1, 8, 128, 4096, 1, 16),
    (1, 8, 128, 8192, 1, 16),
    (1, 8, 128, 9728, 1, 16),
    (1, 8, 128, 13568, 1, 16),
    (1, 8, 128, 14592, 1, 16),
    (1, 8, 128, 16384, 1, 16),
    (1, 8, 256, 4096, 1, 32),
    (1, 8, 256, 8192, 1, 32),
    (1, 8, 256, 9728, 1, 32),
    (1, 8, 256, 13568, 1, 32),
    (1, 8, 256, 14592, 1, 32),
    (1, 8, 256, 16384, 1, 32),
    (1, 8, 512, 4096, 1, 32),
    (1, 8, 512, 8192, 1, 32),
    (1, 8, 512, 9728, 1, 32),
    (1, 8, 512, 13568, 1, 32),
    (1, 8, 512, 14592, 1, 32),
    (1, 8, 512, 16384, 1, 32),
    (1, 8, 2048, 2048, 1, 32),
    (1, 8, 2048, 2304, 1, 32),
    (1, 8, 2048, 3072, 1, 32),
    (1, 8, 3072, 2304, 1, 32),
    (1, 8, 4096, 1792, 1, 32),
    (1, 8, 4096, 2048, 1, 32),
    (1, 8, 4096, 2304, 1, 32),
    (1, 8, 4096, 3072, 1, 32),
    (1, 8, 4096, 8192, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 8, 8192, 1792, 1, 32),
    (1, 8, 8192, 2048, 1, 32),
    (1, 8, 8192, 2304, 1, 32),
    (1, 8, 8192, 3072, 1, 32),
    (1, 8, 8192, 4096, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 8, 16384, 1792, 1, 32),
    (1, 8, 16384, 2048, 1, 32),  # dq_part at the cap, 512 MiB
    (1, 9, 128, 4096, 1, 16),
    (1, 9, 128, 8192, 1, 16),
    (1, 9, 128, 9728, 1, 16),
    (1, 9, 128, 13568, 1, 16),
    (1, 9, 128, 14592, 1, 16),
    (1, 9, 128, 16384, 1, 16),
    (1, 9, 256, 4096, 1, 32),
    (1, 9, 256, 8192, 1, 32),
    (1, 9, 256, 13568, 1, 32),
    (1, 9, 256, 16384, 1, 32),
    (1, 9, 512, 4096, 1, 32),
    (1, 9, 512, 9728, 1, 32),
    (1, 9, 512, 14592, 1, 32),
    (1, 9, 512, 16384, 1, 32),
    (1, 9, 2048, 2304, 1, 32),
    (1, 9, 3072, 2304, 1, 32),
    (1, 9, 4096, 2048, 1, 32),
    (1, 9, 4096, 2304, 1, 32),
    (1, 10, 128, 4096, 1, 16),
    (1, 10, 128, 8192, 1, 16),
    (1, 10, 128, 9728, 1, 16),
    (1, 10, 128, 13568, 1, 16),
    (1, 10, 128, 14592, 1, 16),
    (1, 10, 128, 16384, 1, 16),
    (1, 10, 256, 4096, 1, 32),
    (1, 10, 256, 8192, 1, 32),
    (1, 10, 256, 13568, 1, 32),
    (1, 10, 256, 16384, 1, 32),
    (1, 10, 512, 4096, 1, 32),
    (1, 10, 512, 9728, 1, 32),
    (1, 10, 512, 14592, 1, 32),
    (1, 10, 512, 16384, 1, 32),
    (1, 11, 128, 4096, 1, 16),
    (1, 11, 128, 8192, 1, 16),
    (1, 11, 128, 9728, 1, 16),
    (1, 11, 128, 13568, 1, 16),
    (1, 11, 128, 14592, 1, 16),
    (1, 11, 128, 16384, 1, 16),
    (1, 11, 256, 4096, 1, 32),
    (1, 11, 256, 8192, 1, 32),
    (1, 11, 256, 13568, 1, 32),
    (1, 11, 256, 16384, 1, 32),
    (1, 11, 512, 4096, 1, 32),
    (1, 11, 512, 9728, 1, 32),
    (1, 11, 512, 14592, 1, 32),
    (1, 11, 512, 16384, 1, 32),
    (1, 12, 128, 4096, 1, 16),
    (1, 12, 128, 8192, 1, 16),
    (1, 12, 128, 9728, 1, 16),
    (1, 12, 128, 13568, 1, 16),
    (1, 12, 128, 14592, 1, 16),
    (1, 12, 128, 16384, 1, 16),
    (1, 12, 256, 4096, 1, 32),
    (1, 12, 256, 8192, 1, 32),
    (1, 12, 256, 13568, 1, 32),
    (1, 12, 256, 16384, 1, 32),
    (1, 12, 512, 4096, 1, 32),
    (1, 12, 512, 9728, 1, 32),
    (1, 12, 512, 14592, 1, 32),
    (1, 12, 512, 16384, 1, 32),
    (1, 13, 128, 4096, 1, 16),
    (1, 13, 128, 8192, 1, 16),
    (1, 13, 128, 9728, 1, 16),
    (1, 13, 128, 13568, 1, 16),
    (1, 13, 128, 14592, 1, 16),
    (1, 13, 128, 16384, 1, 16),
    (1, 13, 256, 4096, 1, 32),
    (1, 13, 256, 8192, 1, 32),
    (1, 13, 256, 13568, 1, 32),
    (1, 13, 256, 16384, 1, 32),
    (1, 13, 512, 4096, 1, 32),
    (1, 13, 512, 9728, 1, 32),
    (1, 13, 512, 14592, 1, 32),
    (1, 13, 512, 16384, 1, 32),
    (1, 14, 128, 4096, 1, 16),
    (1, 14, 128, 8192, 1, 16),
    (1, 14, 128, 9728, 1, 16),
    (1, 14, 128, 13568, 1, 16),
    (1, 14, 128, 14592, 1, 16),
    (1, 14, 128, 16384, 1, 16),
    (1, 14, 256, 4096, 1, 32),
    (1, 14, 256, 8192, 1, 32),
    (1, 14, 256, 13568, 1, 32),
    (1, 14, 256, 16384, 1, 32),
    (1, 14, 512, 4096, 1, 32),
    (1, 14, 512, 9728, 1, 32),
    (1, 14, 512, 14592, 1, 32),
    (1, 14, 512, 16384, 1, 32),
    (1, 15, 128, 4096, 1, 16),
    (1, 15, 128, 8192, 1, 16),
    (1, 15, 128, 9728, 1, 16),
    (1, 15, 128, 13568, 1, 16),
    (1, 15, 128, 14592, 1, 16),
    (1, 15, 128, 16384, 1, 16),
    (1, 15, 256, 4096, 1, 32),
    (1, 15, 256, 8192, 1, 32),
    (1, 15, 256, 13568, 1, 32),
    (1, 15, 256, 16384, 1, 32),
    (1, 15, 512, 4096, 1, 32),
    (1, 15, 512, 9728, 1, 32),
    (1, 15, 512, 14592, 1, 32),
    (1, 15, 512, 16384, 1, 32),
    (1, 16, 128, 4096, 1, 16),
    (1, 16, 128, 8192, 1, 16),
    (1, 16, 128, 9728, 1, 16),
    (1, 16, 128, 13568, 1, 16),
    (1, 16, 128, 14592, 1, 16),
    (1, 16, 128, 16384, 1, 16),
    (1, 16, 256, 4096, 1, 32),
    (1, 16, 256, 8192, 1, 32),
    (1, 16, 256, 9728, 1, 32),
    (1, 16, 256, 13568, 1, 32),
    (1, 16, 256, 14592, 1, 32),
    (1, 16, 256, 16384, 1, 32),
    (1, 16, 512, 4096, 1, 32),
    (1, 16, 512, 8192, 1, 32),
    (1, 16, 512, 9728, 1, 32),
    (1, 16, 512, 13568, 1, 32),
    (1, 16, 512, 14592, 1, 32),
    (1, 16, 512, 16384, 1, 32),
    (2, 4, 4096, 2048, 1, 32),
    (8, 1, 4096, 2048, 1, 32),
)
# Calls on both sides of the bounds of the pieces of the sm_100a and sm_107a planes regions.  "piece k" is the k-th
# piece of ``SHIPPED_DD_REGION[arch]`` (from 1); "lo" / "hi": at its lower / upper bound of B * H, Sq or Skv; "- n" /
# "+ n": n below / above it.  Calls that take the planes route: (B, H, Sq, Skv, S, W).
SM100A_PLANES_EDGES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 1, 128, 8192, 1, 16),  # piece 1: B * H lo, Sq lo, Skv lo
    (1, 16, 128, 8192, 1, 16),  # piece 1: B * H hi
    (1, 1, 512, 8192, 1, 32),  # piece 1: Sq hi
    (1, 1, 128, 16384, 1, 16),  # piece 1: Skv hi
    (1, 1, 4096, 1792, 8, 32),  # piece 2: B * H lo, Sq lo, Skv lo
    (1, 6, 4096, 1792, 1, 32),  # piece 2: B * H hi
    (1, 1, 16384, 1792, 8, 32),  # piece 2: Sq hi
    (1, 1, 4096, 3072, 4, 32),  # piece 2: Skv hi
    (1, 5, 128, 4096, 1, 16),  # piece 3: B * H lo, Sq lo, Skv lo, Skv hi
    (1, 16, 128, 4096, 1, 16),  # piece 3: B * H hi
    (1, 5, 512, 4096, 1, 32),  # piece 3: Sq hi
    (1, 1, 8192, 3840, 4, 32),  # piece 4: B * H lo, Sq lo, Skv lo
    (1, 8, 8192, 3840, 1, 32),  # piece 4: B * H hi
    (1, 1, 16384, 3840, 4, 32),  # piece 4: Sq hi
    (1, 1, 8192, 16384, 1, 32),  # piece 4: Skv hi
    (1, 1, 256, 4096, 1, 32),  # piece 5: B * H lo, Skv lo, Skv hi; piece 10: Sq + 128
    (1, 4, 256, 4096, 1, 32),  # piece 5: B * H hi
    (1, 5, 256, 4096, 1, 32),  # piece 5: B * H + 1
    (1, 3, 256, 4096, 1, 32),  # piece 5: Sq lo
    (1, 1, 512, 4096, 1, 32),  # piece 5: Sq hi
    (1, 8, 4096, 1792, 1, 32),  # piece 6: B * H lo, B * H hi, Sq lo, Skv lo
    (1, 8, 16384, 1792, 1, 32),  # piece 6: Sq hi
    (1, 8, 4224, 2048, 1, 32),  # piece 6: Skv hi
    (1, 1, 4096, 4096, 4, 32),  # piece 7: B * H lo, Sq lo, Sq hi, Skv lo
    (1, 2, 4096, 4352, 1, 32),  # piece 7: B * H hi
    (1, 1, 4096, 8192, 2, 32),  # piece 7: Skv hi
    (1, 8, 4096, 2304, 1, 32),  # piece 8: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo
    (1, 8, 4096, 2048, 1, 32),  # piece 8: Skv - 256
    (1, 8, 4096, 4096, 1, 32),  # piece 8: Skv hi
    (1, 3, 4096, 4096, 1, 32),  # piece 9: B * H lo, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 2, 4096, 4096, 2, 32),  # piece 9: B * H - 1
    (1, 4, 4096, 4096, 1, 32),  # piece 9: B * H hi
    (1, 1, 128, 4096, 1, 16),  # piece 10: B * H lo, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 2, 128, 4096, 1, 16),  # piece 10: B * H hi
    (1, 4, 4096, 8192, 1, 32),  # piece 11: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 5, 4096, 3840, 1, 32),  # piece 12: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 6, 4096, 4096, 1, 32),  # piece 13: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 8, 8192, 3072, 1, 32),  # piece 14: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
)
SM107A_PLANES_EDGES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 5, 128, 10240, 1, 16),  # piece 1: B * H lo
    (1, 16, 128, 4096, 1, 16),  # piece 1: B * H hi
    (1, 5, 128, 4096, 1, 16),  # piece 1: Sq lo, Skv lo; piece 10: B * H + 1
    (1, 5, 512, 4096, 1, 32),  # piece 1: Sq hi
    (1, 5, 128, 16384, 1, 16),  # piece 1: Skv hi
    (1, 1, 8192, 1792, 8, 32),  # piece 2: B * H lo, Sq lo, Skv lo
    (1, 8, 8192, 1792, 1, 32),  # piece 2: B * H hi
    (1, 1, 16384, 1792, 8, 32),  # piece 2: Sq hi
    (1, 1, 8192, 16384, 1, 32),  # piece 2: Skv hi
    (1, 1, 128, 4096, 1, 16),  # piece 3: B * H lo, Sq lo, Skv lo
    (1, 3, 128, 10240, 1, 16),  # piece 3: B * H hi
    (1, 1, 512, 4096, 1, 32),  # piece 3: Sq hi
    (1, 1, 128, 16384, 1, 16),  # piece 3: Skv hi
    (1, 1, 2048, 1792, 4, 32),  # piece 4: B * H lo, Sq lo, Skv lo
    (1, 2, 2048, 1792, 4, 32),  # piece 4: B * H hi
    (1, 1, 4096, 1792, 8, 32),  # piece 4: Sq hi
    (1, 1, 2048, 8192, 2, 32),  # piece 4: Skv hi
    (1, 8, 2048, 1792, 1, 32),  # piece 5: B * H lo, Sq lo, Skv lo
    (1, 9, 2048, 1792, 1, 32),  # piece 5: B * H hi
    (1, 8, 4096, 1792, 1, 32),  # piece 5: Sq hi
    (1, 8, 2176, 2304, 1, 32),  # piece 5: Skv hi
    (1, 4, 256, 4096, 1, 32),  # piece 6: B * H lo, B * H hi, Skv lo; piece 10: Sq + 128
    (1, 3, 256, 4096, 1, 32),  # piece 6: B * H - 1
    (1, 5, 256, 4096, 1, 32),  # piece 6: B * H + 1
    (1, 4, 256, 10240, 1, 32),  # piece 6: Sq lo
    (1, 4, 512, 4096, 1, 32),  # piece 6: Sq hi
    (1, 4, 256, 16384, 1, 32),  # piece 6: Skv hi
    (1, 4, 4096, 3072, 1, 32),  # piece 7: B * H lo, Sq lo, Sq hi, Skv lo
    (1, 6, 4096, 3072, 1, 32),  # piece 7: B * H hi
    (1, 4, 4096, 8192, 1, 32),  # piece 7: Skv hi; piece 13: B * H + 1
    (1, 3, 4096, 1792, 4, 32),  # piece 8: B * H lo, Sq lo, Sq hi, Skv lo
    (1, 2, 4096, 1792, 4, 32),  # piece 8: B * H - 1
    (1, 5, 4096, 2048, 2, 32),  # piece 8: B * H hi
    (1, 4, 4096, 2048, 2, 32),  # piece 8: Skv hi
    (1, 7, 2048, 2048, 1, 32),  # piece 9: B * H lo, Sq lo, Sq hi, Skv lo
    (1, 8, 2048, 2560, 1, 32),  # piece 9: B * H hi
    (1, 7, 2048, 3072, 1, 32),  # piece 9: Skv hi
    (1, 4, 128, 4096, 1, 16),  # piece 10: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo
    (1, 3, 128, 4096, 1, 16),  # piece 10: B * H - 1
    (1, 4, 128, 9728, 1, 16),  # piece 10: Skv hi
    (1, 4, 128, 14592, 1, 16),  # piece 11: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo
    (1, 3, 128, 14592, 1, 16),  # piece 11: B * H - 1
    (1, 5, 128, 14592, 1, 16),  # piece 11: B * H + 1
    (1, 4, 256, 14592, 1, 32),  # piece 11: Sq + 128
    (1, 4, 128, 16384, 1, 16),  # piece 11: Skv hi
    (1, 3, 4096, 2304, 2, 32),  # piece 12: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 2, 4096, 2304, 4, 32),  # piece 12: B * H - 1
    (1, 3, 4096, 2048, 4, 32),  # piece 12: Skv - 256
    (1, 3, 4096, 8192, 1, 32),  # piece 13: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 2, 4096, 8192, 1, 32),  # piece 13: B * H - 1
    (1, 6, 4096, 1792, 2, 32),  # piece 14: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 5, 4096, 1792, 2, 32),  # piece 14: B * H - 1
    (1, 8, 4096, 3072, 1, 32),  # piece 15: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
    (1, 8, 4096, 8192, 1, 32),  # piece 16: B * H lo, B * H hi, Sq lo, Sq hi, Skv lo, Skv hi
)
# Calls on sm_100a that take no planes route: the measured calls where the planes route is not faster in every
# paired round or has no reading, then the calls on the outer side of the bounds of the pieces: (B, H, Sq, Skv, D,
# causal).
SM100A_NOT_PLANES: tuple[tuple[int, int, int, int, int, bool], ...] = (
    (1, 3, 4096, 8192, 128, False),  # measured: not faster in every round; piece 11: B * H - 1
    (1, 4, 128, 4096, 128, False),  # measured: no reading (A/A band above 1.03 twice); piece 3: B * H - 1
    (1, 5, 4096, 4096, 128, False),  # measured: not faster in every round; piece 9: B * H + 1; piece 12: Skv + 256;
    #   piece 13: B * H - 1
    (1, 6, 4096, 3840, 128, False),  # measured: not faster in every round; piece 12: B * H + 1; piece 13: Skv - 256
    (1, 7, 8192, 3072, 128, False),  # measured: not faster in every round; piece 14: B * H - 1
    (1, 8, 4096, 8192, 128, False),  # measured: not faster in every round
    (1, 8, 8192, 2304, 128, False),  # measured: not faster in every round
    (1, 160, 256, 256, 128, False),  # measured: not faster in every round
    (1, 17, 128, 8192, 128, False),  # piece 1: B * H + 1
    (1, 1, 640, 8192, 128, False),  # piece 1: Sq + 128
    (1, 1, 128, 7936, 128, False),  # piece 1: Skv - 256
    (1, 1, 128, 16640, 128, False),  # piece 1: Skv + 256
    (1, 7, 4096, 1792, 128, False),  # piece 2: B * H + 1; piece 6: B * H - 1
    (1, 1, 3968, 1792, 128, False),  # piece 2: Sq - 128
    (1, 1, 16512, 1792, 128, False),  # piece 2: Sq + 128
    (1, 1, 4096, 1536, 128, False),  # piece 2: Skv - 256
    (1, 1, 4096, 3328, 128, False),  # piece 2: Skv + 256
    (1, 17, 128, 4096, 128, False),  # piece 3: B * H + 1
    (1, 5, 640, 4096, 128, False),  # piece 3: Sq + 128
    (1, 5, 128, 3840, 128, False),  # piece 3: Skv - 256
    (1, 5, 128, 4352, 128, False),  # piece 3: Skv + 256
    (1, 9, 8192, 3840, 128, False),  # piece 4: B * H + 1
    (1, 1, 8064, 3840, 128, False),  # piece 4: Sq - 128
    (1, 1, 16512, 3840, 128, False),  # piece 4: Sq + 128
    (1, 1, 8192, 3584, 128, False),  # piece 4: Skv - 256
    (1, 1, 8192, 16640, 128, False),  # piece 4: Skv + 256
    (1, 3, 128, 4096, 128, False),  # piece 5: Sq - 128; piece 10: B * H + 1
    (1, 1, 640, 4096, 128, False),  # piece 5: Sq + 128
    (1, 1, 256, 3840, 128, False),  # piece 5: Skv - 256
    (1, 1, 256, 4352, 128, False),  # piece 5: Skv + 256
    (1, 9, 4096, 1792, 128, False),  # piece 6: B * H + 1
    (1, 8, 3968, 1792, 128, False),  # piece 6: Sq - 128
    (1, 8, 16512, 1792, 128, False),  # piece 6: Sq + 128
    (1, 8, 4096, 1536, 128, False),  # piece 6: Skv - 256
    (1, 8, 4224, 2304, 128, False),  # piece 6: Skv + 256; piece 8: Sq + 128
    (1, 3, 4096, 4352, 128, False),  # piece 7: B * H + 1; piece 9: Skv + 256
    (1, 1, 3968, 4096, 128, False),  # piece 7: Sq - 128
    (1, 1, 4224, 4096, 128, False),  # piece 7: Sq + 128
    (1, 1, 4096, 3840, 128, False),  # piece 7: Skv - 256
    (1, 1, 4096, 8448, 128, False),  # piece 7: Skv + 256
    (1, 7, 4096, 2304, 128, False),  # piece 8: B * H - 1
    (1, 9, 4096, 2304, 128, False),  # piece 8: B * H + 1
    (1, 8, 3968, 2304, 128, False),  # piece 8: Sq - 128
    (1, 8, 4096, 4352, 128, False),  # piece 8: Skv + 256
    (1, 3, 3968, 4096, 128, False),  # piece 9: Sq - 128
    (1, 3, 4224, 4096, 128, False),  # piece 9: Sq + 128
    (1, 3, 4096, 3840, 128, False),  # piece 9: Skv - 256
    (1, 1, 128, 3840, 128, False),  # piece 10: Skv - 256
    (1, 1, 128, 4352, 128, False),  # piece 10: Skv + 256
    (1, 5, 4096, 8192, 128, False),  # piece 11: B * H + 1
    (1, 4, 3968, 8192, 128, False),  # piece 11: Sq - 128
    (1, 4, 4224, 8192, 128, False),  # piece 11: Sq + 128
    (1, 4, 4096, 7936, 128, False),  # piece 11: Skv - 256
    (1, 4, 4096, 8448, 128, False),  # piece 11: Skv + 256
    (1, 4, 4096, 3840, 128, False),  # piece 12: B * H - 1
    (1, 5, 3968, 3840, 128, False),  # piece 12: Sq - 128
    (1, 5, 4224, 3840, 128, False),  # piece 12: Sq + 128
    (1, 5, 4096, 3584, 128, False),  # piece 12: Skv - 256
    (1, 7, 4096, 4096, 128, False),  # piece 13: B * H + 1
    (1, 6, 3968, 4096, 128, False),  # piece 13: Sq - 128
    (1, 6, 4224, 4096, 128, False),  # piece 13: Sq + 128
    (1, 6, 4096, 4352, 128, False),  # piece 13: Skv + 256
    (1, 9, 8192, 3072, 128, False),  # piece 14: B * H + 1
    (1, 8, 8064, 3072, 128, False),  # piece 14: Sq - 128
    (1, 8, 8320, 3072, 128, False),  # piece 14: Sq + 128
    (1, 8, 8192, 2816, 128, False),  # piece 14: Skv - 256
    (1, 8, 8192, 3328, 128, False),  # piece 14: Skv + 256
)
# Calls on sm_107a that take no planes route, as ``SM100A_NOT_PLANES``.
SM107A_NOT_PLANES: tuple[tuple[int, int, int, int, int, bool], ...] = (
    (1, 3, 4096, 3072, 128, False),  # measured: faster with CUDA graphs only; piece 7: B * H - 1
    (1, 3, 4096, 4096, 128, False),  # measured: not faster in every round
    (1, 4, 128, 13568, 128, False),  # measured: no reading (A/A band above 1.03 twice)
    (1, 4, 4096, 2304, 128, False),  # measured: faster with CUDA graphs only; piece 8: Skv + 256; piece 12: B * H + 1
    (1, 5, 2048, 1792, 128, False),  # measured: not faster in every round
    (1, 5, 2048, 2048, 128, False),  # measured: not faster in every round
    (1, 6, 2048, 1792, 128, False),  # measured: not faster in every round
    (1, 6, 2048, 2048, 128, False),  # measured: not faster in every round; piece 9: B * H - 1
    (1, 6, 4096, 2048, 128, False),  # measured: not faster in every round; piece 8: B * H + 1; piece 14: Skv + 256
    (1, 7, 2048, 1792, 128, False),  # measured: not faster in every round; piece 5: B * H - 1; piece 9: Skv - 256
    (1, 7, 4096, 1792, 128, False),  # measured: not faster in every round; piece 14: B * H + 1
    (1, 7, 4096, 2048, 128, False),  # measured: not faster in every round
    (1, 7, 4096, 8192, 128, False),  # measured: not faster in every round; piece 16: B * H - 1
    (1, 8, 4096, 4096, 128, False),  # measured: not faster in every round
    (1, 9, 2048, 3072, 128, False),  # measured: not faster in every round
    (1, 9, 4096, 3072, 128, False),  # measured: not faster in every round; piece 15: B * H + 1
    (1, 4, 128, 10240, 128, False),  # piece 1: B * H - 1; piece 3: B * H + 1; piece 6: Sq - 128
    (1, 17, 128, 4096, 128, False),  # piece 1: B * H + 1
    (1, 5, 640, 4096, 128, False),  # piece 1: Sq + 128
    (1, 5, 128, 3840, 128, False),  # piece 1: Skv - 256
    (1, 5, 128, 16640, 128, False),  # piece 1: Skv + 256
    (1, 9, 8192, 1792, 128, False),  # piece 2: B * H + 1
    (1, 1, 8064, 1792, 128, False),  # piece 2: Sq - 128
    (1, 1, 16512, 1792, 128, False),  # piece 2: Sq + 128
    (1, 1, 8192, 1536, 128, False),  # piece 2: Skv - 256
    (1, 1, 8192, 16640, 128, False),  # piece 2: Skv + 256
    (1, 1, 640, 4096, 128, False),  # piece 3: Sq + 128
    (1, 1, 128, 3840, 128, False),  # piece 3: Skv - 256
    (1, 1, 128, 16640, 128, False),  # piece 3: Skv + 256
    (1, 3, 2048, 1792, 128, False),  # piece 4: B * H + 1
    (1, 1, 1920, 1792, 128, False),  # piece 4: Sq - 128
    (1, 1, 4224, 1792, 128, False),  # piece 4: Sq + 128
    (1, 1, 2048, 1536, 128, False),  # piece 4: Skv - 256
    (1, 1, 2048, 8448, 128, False),  # piece 4: Skv + 256
    (1, 10, 2048, 1792, 128, False),  # piece 5: B * H + 1
    (1, 8, 1920, 1792, 128, False),  # piece 5: Sq - 128
    (1, 8, 4224, 1792, 128, False),  # piece 5: Sq + 128
    (1, 8, 2048, 1536, 128, False),  # piece 5: Skv - 256
    (1, 8, 2176, 2560, 128, False),  # piece 5: Skv + 256
    (1, 4, 640, 4096, 128, False),  # piece 6: Sq + 128
    (1, 4, 256, 3840, 128, False),  # piece 6: Skv - 256
    (1, 4, 256, 16640, 128, False),  # piece 6: Skv + 256
    (1, 7, 4096, 3072, 128, False),  # piece 7: B * H + 1; piece 15: B * H - 1
    (1, 4, 3968, 3072, 128, False),  # piece 7: Sq - 128
    (1, 4, 4224, 3072, 128, False),  # piece 7: Sq + 128
    (1, 4, 4096, 2816, 128, False),  # piece 7: Skv - 256
    (1, 4, 4096, 8448, 128, False),  # piece 7: Skv + 256
    (1, 3, 3968, 1792, 128, False),  # piece 8: Sq - 128
    (1, 3, 4224, 1792, 128, False),  # piece 8: Sq + 128
    (1, 3, 4096, 1536, 128, False),  # piece 8: Skv - 256
    (1, 9, 2048, 2560, 128, False),  # piece 9: B * H + 1
    (1, 7, 1920, 2048, 128, False),  # piece 9: Sq - 128
    (1, 7, 2176, 2048, 128, False),  # piece 9: Sq + 128
    (1, 7, 2048, 3328, 128, False),  # piece 9: Skv + 256
    (1, 4, 128, 3840, 128, False),  # piece 10: Skv - 256
    (1, 4, 128, 9984, 128, False),  # piece 10: Skv + 256
    (1, 4, 128, 14336, 128, False),  # piece 11: Skv - 256
    (1, 4, 128, 16640, 128, False),  # piece 11: Skv + 256
    (1, 3, 3968, 2304, 128, False),  # piece 12: Sq - 128
    (1, 3, 4224, 2304, 128, False),  # piece 12: Sq + 128
    (1, 3, 4096, 2560, 128, False),  # piece 12: Skv + 256
    (1, 3, 3968, 8192, 128, False),  # piece 13: Sq - 128
    (1, 3, 4224, 8192, 128, False),  # piece 13: Sq + 128
    (1, 3, 4096, 7936, 128, False),  # piece 13: Skv - 256
    (1, 3, 4096, 8448, 128, False),  # piece 13: Skv + 256
    (1, 6, 3968, 1792, 128, False),  # piece 14: Sq - 128
    (1, 6, 4224, 1792, 128, False),  # piece 14: Sq + 128
    (1, 6, 4096, 1536, 128, False),  # piece 14: Skv - 256
    (1, 8, 3968, 3072, 128, False),  # piece 15: Sq - 128
    (1, 8, 4224, 3072, 128, False),  # piece 15: Sq + 128
    (1, 8, 4096, 2816, 128, False),  # piece 15: Skv - 256
    (1, 8, 4096, 3328, 128, False),  # piece 15: Skv + 256
    (1, 9, 4096, 8192, 128, False),  # piece 16: B * H + 1
    (1, 8, 3968, 8192, 128, False),  # piece 16: Sq - 128
    (1, 8, 4224, 8192, 128, False),  # piece 16: Sq + 128
    (1, 8, 4096, 7936, 128, False),  # piece 16: Skv - 256
    (1, 8, 4096, 8448, 128, False),  # piece 16: Skv + 256
)
# Per architecture: the measured calls that take the planes route, the calls on the inner side of bounds of its region
# and the calls that take no planes route.
PLANES_CALLS = {
    "sm_100a": (SM100A_PLANES, SM100A_PLANES_EDGES, SM100A_NOT_PLANES),
    "sm_103a": (SM103A_PLANES, SM103A_PLANES_EDGES, SM103A_NOT_PLANES),
    "sm_107a": (SM107A_PLANES, SM107A_PLANES_EDGES, SM107A_NOT_PLANES),
}
# Calls at the CTA caps of ``DD_CTAS`` (the first cap for at most ``DD_SMALL`` bytes of dq_part, the second for more),
# one key pair beyond them, and on both sides of ``DD_SMALL``, with the q_split S ``planes_split`` gives each: (arch,
# B, H, Sq, Skv, S).  The main grid of a split call has ``2 * (Skv / 256) * B * H * S`` CTAs.  On sm_100a no call of
# at most 16384 queries is above ``DD_SMALL`` at S 8: 128 main CTAs at S 8 leave at most eight key pairs for all its
# heads and batches, 64 MiB of dq_part at 16384 queries.
PLANES_SPLIT_EDGES: tuple[tuple[str, int, int, int, int, int], ...] = (
    ("sm_100a", 1, 1, 4096, 2048, 8),  # cap 136 (dq_part 16 MiB): 128 main CTAs at S 8
    ("sm_100a", 1, 1, 4096, 2304, 4),  # one key pair more: 144 main CTAs at S 8 > 136
    ("sm_100a", 1, 1, 4096, 4352, 4),  # cap 136 (dq_part 34 MiB): 136 main CTAs at S 4, 272 at S 8
    ("sm_100a", 1, 1, 4096, 4608, 2),  # one key pair more: 144 main CTAs at S 4 > 136
    ("sm_100a", 1, 2, 2048, 4352, 2),  # cap 136 (dq_part 34 MiB): 136 main CTAs at S 2, 272 at S 4
    ("sm_100a", 1, 2, 2048, 4608, 1),  # one key pair more: 144 main CTAs at S 2 > 136
    ("sm_100a", 1, 1, 8320, 4096, 4),  # cap 128 (dq_part 65 MiB): 128 main CTAs at S 4, 256 at S 8
    ("sm_100a", 1, 1, 8320, 4352, 2),  # one key pair more: 136 main CTAs at S 4 > 128
    ("sm_100a", 1, 1, 4224, 8192, 2),  # cap 128 (dq_part 66 MiB): 128 main CTAs at S 2, 256 at S 4
    ("sm_100a", 1, 1, 4224, 8448, 1),  # one key pair more: 132 main CTAs at S 2 > 128
    ("sm_100a", 1, 1, 7680, 4352, 4),  # dq_part 63.75 MiB <= DD_SMALL: cap 136, 136 main CTAs at S 4
    ("sm_100a", 1, 1, 7808, 4352, 2),  # dq_part 64.8125 MiB > DD_SMALL: cap 128, 136 main CTAs at S 4 > 128
    ("sm_107a", 1, 1, 4096, 3072, 8),  # cap 192 (dq_part 24 MiB): 192 main CTAs at S 8
    ("sm_107a", 1, 1, 4096, 3328, 4),  # one key pair more: 208 main CTAs at S 8 > 192
    ("sm_107a", 1, 2, 4096, 3072, 4),  # cap 192 (dq_part 48 MiB): 192 main CTAs at S 4, 384 at S 8
    ("sm_107a", 1, 2, 4096, 3328, 2),  # one key pair more: 208 main CTAs at S 4 > 192
    ("sm_107a", 1, 2, 2048, 6144, 2),  # cap 192 (dq_part 48 MiB): 192 main CTAs at S 2, 384 at S 4
    ("sm_107a", 1, 2, 2048, 6400, 1),  # one key pair more: 200 main CTAs at S 2 > 192
    ("sm_107a", 1, 1, 12160, 2816, 8),  # cap 176 (dq_part 65.3125 MiB): 176 main CTAs at S 8
    ("sm_107a", 1, 1, 12160, 3072, 4),  # one key pair more: 192 main CTAs at S 8 > 176
    ("sm_107a", 1, 1, 8192, 5632, 4),  # cap 176 (dq_part 88 MiB): 176 main CTAs at S 4, 352 at S 8
    ("sm_107a", 1, 1, 8192, 5888, 2),  # one key pair more: 184 main CTAs at S 4 > 176
    ("sm_107a", 1, 2, 4096, 5632, 2),  # cap 176 (dq_part 88 MiB): 176 main CTAs at S 2, 352 at S 4
    ("sm_107a", 1, 2, 4096, 5888, 1),  # one key pair more: 184 main CTAs at S 2 > 176
    ("sm_107a", 1, 1, 10880, 3072, 8),  # dq_part 63.75 MiB <= DD_SMALL: cap 192, 192 main CTAs at S 8
    ("sm_107a", 1, 1, 11008, 3072, 4),  # dq_part 64.5 MiB > DD_SMALL: cap 176, 192 main CTAs at S 8 > 176
    ("sm_103a", 1, 1, 4096, 2304, 8),  # cap 144 (dq_part 18 MiB): 144 main CTAs at S 8
    ("sm_103a", 1, 1, 4096, 2560, 4),  # one key pair more: 160 main CTAs at S 8 > 144
    ("sm_103a", 1, 1, 8192, 4352, 4),  # cap 136 (dq_part 68 MiB): 136 main CTAs at S 4, 272 at S 8
    ("sm_103a", 1, 1, 8192, 4608, 2),  # one key pair more: 144 main CTAs at S 4 > 136
    ("sm_103a", 1, 2, 8192, 4352, 2),  # cap 136 (dq_part 136 MiB): 136 main CTAs at S 2, 272 at S 4
    ("sm_103a", 1, 2, 8192, 4608, 1),  # one key pair more: 144 main CTAs at S 2 > 136
    ("sm_103a", 1, 1, 8192, 8704, 2),  # cap 136 (dq_part 136 MiB): 136 main CTAs at S 2, 272 at S 4
    ("sm_103a", 1, 1, 8192, 8960, 1),  # one key pair more: 140 main CTAs at S 2 > 136
    ("sm_103a", 1, 1, 7168, 4608, 4),  # dq_part 63 MiB <= DD_SMALL: cap 144, 144 main CTAs at S 4
    ("sm_103a", 1, 1, 7296, 4608, 2),  # dq_part 64.125 MiB > DD_SMALL: cap 136, 144 main CTAs at S 4 > 136
)


def _planes_rule(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool) -> tuple | None:
    """The planes variant of a call by the route's rule, spelled here on its own over the shipped tables, or None: the
    S of a size of ``DD_WIDE`` whatever its dq_part, else up to 512 MiB of dq_part the S of the box that holds the
    call (two boxes that hold it have the same S), else inside a piece, for a call not excluded, the S of the CTA
    caps."""
    planes = 2 * B * H * Sq * Skv  # the bytes of dq_part
    pieces = SHIPPED_DD_REGION[arch]
    if D != 128 or causal or Sq % 128 or Skv % 256:
        return None
    width = 16 if Sq == 128 else 32
    if (B * H, Sq, Skv) in (SHIPPED_DD_WIDE[arch] or {}):
        return (128, False, True, "planes", SHIPPED_DD_WIDE[arch][(B * H, Sq, Skv)], width)
    if planes > 512 * 2**20:
        return None
    boxes = {
        s for s, a, b, c, d, e, f in SHIPPED_DD_S_REGION[arch] if a <= B * H <= b and c <= Sq <= d and e <= Skv <= f
    }
    assert len(boxes) <= 1, (arch, B, H, Sq, Skv, boxes)
    if boxes:
        return (128, False, True, "planes", boxes.pop(), width)
    if (B * H, Sq, Skv) in (SHIPPED_DD_EXCLUDED[arch] or ()):
        return None
    if pieces is None or not any(a <= B * H <= b and c <= Sq <= d and e <= Skv <= f for a, b, c, d, e, f in pieces):
        return None
    cap = SHIPPED_DD_CTAS[arch][0 if planes <= 64 * 2**20 else 1]
    splits = [s for s in (2, 4, 8) if s <= Sq / 128 / 4 and 2 * (Skv // 256) * B * H * s <= cap]
    return (128, False, True, "planes", max(splits, default=1), width)


@pytest.mark.cpu_only
def test_the_planes_rule() -> None:
    """``DD_WIDE``, ``DD_S_REGION``, ``DD_EXCLUDED``, ``DD_REGION`` and ``DD_CTAS`` are the shipped tables,
    ``DD_WORKSPACE_CAP`` is 512 MiB and ``DD_SMALL`` 64 MiB, and ``planes_variant`` follows the route's rule
    (``_planes_rule``) on a grid of calls on both sides of every bound, on each architecture, at both head dimensions
    and masks, and on every call of the planes lists of each architecture.  Each variant it gives is a key of
    ``RECORD_OF``; each architecture routes calls, and the grid takes all five variants on each."""
    assert cake_jit.DD_WIDE == SHIPPED_DD_WIDE
    assert cake_jit.DD_S_REGION == SHIPPED_DD_S_REGION and cake_jit.DD_EXCLUDED == SHIPPED_DD_EXCLUDED
    assert cake_jit.DD_REGION == SHIPPED_DD_REGION and cake_jit.DD_CTAS == SHIPPED_DD_CTAS
    assert cake_jit.DD_WORKSPACE_CAP == 2**29 and cake_jit.DD_SMALL == 64 * 2**20
    heads = (
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (1, 6),
        (1, 7),
        (2, 2),
        (2, 3),
        (4, 1),
        (1, 8),
        (3, 3),
        (1, 9),
        (2, 5),
        (2, 8),
        (1, 16),
        (1, 17),
    )
    queries = (128, 256, 512, 640, 1920, 2048, 3968, 4096, 4224, 8064, 8192, 8448, 16384, 16512)
    keys = (256, 1536, 1792, 1920, 2048, 2304, 2560, 2816, 3072, 3328, 3840, 4096, 4352, 7936, 8192, 8448)
    keys += (9728, 9984, 13312, 13568, 13824, 14336, 14592, 14848, 16384, 16640)
    calls = [
        (B, H, Sq, Skv, D, causal)
        for B, H in heads
        for Sq in queries
        for Skv in keys
        for D in HEAD_DIMS
        for causal in (False, True)
    ]
    routed = set()
    for arch in ARCHES:
        for call in calls:
            got = cake_jit.planes_variant(arch, *call)
            assert got == _planes_rule(arch, *call), (arch, call, got)
            if got is not None:
                assert got in cake_jit.RECORD_OF, got
                routed.add((arch, got))
    for arch in ARCHES:
        assert {key for routed_arch, key in routed if routed_arch == arch} == set(PLANES_VARIANTS), arch
    for arch in ARCHES:
        planes, edges, not_planes = PLANES_CALLS[arch]
        listed = [(B, H, Sq, Skv, 128, False) for B, H, Sq, Skv, *_ in planes + edges]
        listed += [(B, H, Sq, Skv, 128, False) for B, H, Sq, Skv, *_ in S_FASTER[arch] + S_KEEP_PLANES[arch]]
        listed += [(B, H, Sq, Skv, 128, False) for B, H, Sq, Skv, _ in S_KEEP_OTHER[arch]]
        listed += [(B, H, Sq, Skv, 128, False) for B, H, Sq, Skv, *_ in S_INSIDE_BOXES[arch] + S_OUTSIDE_BOXES[arch]]
        listed += [(B, H, Sq, Skv, 128, False) for B, H, Sq, Skv, *_ in S_POINT_BOXES[arch]]
        listed += [(B, H, Sq, Skv, 128, False) for a, B, H, Sq, Skv, *_ in S_SLOWER_IN_RELEASE if a == arch]
        for call in listed + list(not_planes):
            assert cake_jit.planes_variant(arch, *call) == _planes_rule(arch, *call), (arch, call)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_the_planes_route_of_a_measured_call(arch, monkeypatch) -> None:
    """Without the boxes of ``DD_S_REGION`` and the sizes of ``DD_EXCLUDED`` (the pieces of ``DD_REGION`` alone), on
    each architecture ``planes_variant`` gives each call of its measured list (``SM100A_PLANES`` measured on GB200,
    ``SM103A_PLANES`` on GB300, ``SM107A_PLANES`` on VR200) and of its edge list (the inner side of bounds of its
    region) the planes variant of its ``q_split`` S and fold slice width W, ``planes_split`` gives its S, and no call
    of its not-planes list (measured calls where the planes route is not faster, and calls next to the bounds of its
    region) takes the route.  The measured calls take all five variants on each architecture.  With the shipped
    tables, a box or ``DD_EXCLUDED`` may hold such a call (a later measurement): ``test_the_planes_rule`` checks the
    route of every listed call with them."""
    monkeypatch.setitem(cake_jit.DD_S_REGION, arch, None)
    monkeypatch.setitem(cake_jit.DD_EXCLUDED, arch, None)
    planes, edges, not_planes = PLANES_CALLS[arch]
    for B, H, Sq, Skv, split, width in planes + edges:
        got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
        assert got == (128, False, True, "planes", split, width), (arch, B, H, Sq, Skv, got)
        assert cake_jit.planes_split(arch, B, H, Sq, Skv) == split, (arch, B, H, Sq, Skv)
    for B, H, Sq, Skv, D, causal in not_planes:
        assert cake_jit.planes_variant(arch, B, H, Sq, Skv, D, causal) is None, (arch, B, H, Sq, Skv, D, causal)
    assert {(128, False, True, "planes", split, width) for *_, split, width in planes} == set(PLANES_VARIANTS)


@pytest.mark.cpu_only
def test_the_planes_split_at_the_cta_caps() -> None:
    """``planes_split`` gives each call of ``PLANES_SPLIT_EDGES`` its ``q_split`` S: the largest S whose main grid stays
    within the CTA cap of ``DD_CTAS`` (the first cap up to ``DD_SMALL`` bytes of dq_part, the second above), at the
    caps, one key pair beyond them and on both sides of ``DD_SMALL``."""
    assert cake_jit.DD_CTAS == {"sm_100a": (136, 128), "sm_103a": (144, 136), "sm_107a": (192, 176)}
    for arch, B, H, Sq, Skv, split in PLANES_SPLIT_EDGES:
        assert cake_jit.planes_split(arch, B, H, Sq, Skv) == split, (arch, B, H, Sq, Skv)
        cap = cake_jit.DD_CTAS[arch][0 if 2 * B * H * Sq * Skv <= cake_jit.DD_SMALL else 1]
        assert 2 * (Skv // 256) * B * H * split <= cap, (arch, B, H, Sq, Skv)
    assert {arch for arch, *_ in PLANES_SPLIT_EDGES} == set(ARCHES)
    assert {split for *_, split in PLANES_SPLIT_EDGES} == {1, 2, 4, 8}


# Calls on ``sm_103a`` and their q_split S with the CTA caps ``(144, 128)`` of 0.2.0 and the shipped ``(144, 136)``
# (the second cap bounds the main grid of a call with more than ``DD_SMALL`` bytes of planes): the measured calls
# whose S changes (each faster at its new S than at its former S in every paired round, with CUDA graphs and eager)
# and their neighbours (one key pair, one head or one query tile more or less) inside the planes region, whose S
# changes or stays: (B, H, Sq, Skv, S with (144, 128), S with (144, 136)).
SM103A_SPLIT_CHANGES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 1, 16384, 4352, 2, 4),  # measured: S 2 -> 4, faster
    (1, 1, 16384, 8448, 1, 2),  # measured: S 1 -> 2, faster
    (1, 1, 16384, 8704, 1, 2),  # measured: S 1 -> 2, faster
    (1, 1, 4096, 8448, 1, 2),  # measured: S 1 -> 2, faster
    (1, 1, 4096, 8704, 1, 2),  # measured: S 1 -> 2, faster
    (1, 1, 8192, 4352, 2, 4),  # measured: S 2 -> 4, faster
    (1, 1, 8192, 8448, 1, 2),  # measured: S 1 -> 2, faster
    (1, 1, 8192, 8704, 1, 2),  # measured: S 1 -> 2, faster
    (1, 2, 16384, 4352, 1, 2),  # measured: S 1 -> 2, faster
    (1, 2, 4096, 4352, 1, 2),  # measured: S 1 -> 2, faster
    (1, 2, 8192, 4352, 1, 2),  # measured: S 1 -> 2, faster
    (1, 1, 16384, 4608, 2, 2),  # next to 1,1,16384,4352: Skv + 256; S unchanged
    (1, 1, 16384, 4096, 4, 4),  # next to 1,1,16384,4352: Skv - 256; S unchanged
    (1, 1, 16256, 4352, 2, 4),  # next to 1,1,16384,4352: Sq - 128
    (1, 1, 16384, 8192, 2, 2),  # next to 1,1,16384,8448: Skv - 256; S unchanged
    (1, 1, 16256, 8448, 1, 2),  # next to 1,1,16384,8448: Sq - 128
    (1, 1, 16384, 8960, 1, 1),  # next to 1,1,16384,8704: Skv + 256; S unchanged
    (1, 1, 16256, 8704, 1, 2),  # next to 1,1,16384,8704: Sq - 128
    (1, 1, 4096, 8192, 2, 2),  # next to 1,1,4096,8448: Skv - 256; S unchanged
    (1, 2, 4096, 8448, 1, 1),  # next to 1,1,4096,8448: H + 1; S unchanged
    (1, 1, 4224, 8448, 1, 2),  # next to 1,1,4096,8448: Sq + 128
    (1, 1, 4096, 8960, 1, 1),  # next to 1,1,4096,8704: Skv + 256; S unchanged
    (1, 2, 4096, 8704, 1, 1),  # next to 1,1,4096,8704: H + 1; S unchanged
    (1, 1, 4224, 8704, 1, 2),  # next to 1,1,4096,8704: Sq + 128
    (1, 1, 8192, 4608, 2, 2),  # next to 1,1,8192,4352: Skv + 256; S unchanged
    (1, 1, 8192, 4096, 4, 4),  # next to 1,1,8192,4352: Skv - 256; S unchanged
    (1, 1, 8320, 4352, 2, 4),  # next to 1,1,8192,4352: Sq + 128
    (1, 1, 8064, 4352, 2, 4),  # next to 1,1,8192,4352: Sq - 128
    (1, 1, 8192, 8192, 2, 2),  # next to 1,1,8192,8448: Skv - 256; S unchanged
    (1, 2, 8192, 8448, 1, 1),  # next to 1,1,8192,8448: H + 1; S unchanged
    (1, 1, 8320, 8448, 1, 2),  # next to 1,1,8192,8448: Sq + 128
    (1, 1, 8064, 8448, 1, 2),  # next to 1,1,8192,8448: Sq - 128
    (1, 1, 8192, 8960, 1, 1),  # next to 1,1,8192,8704: Skv + 256; S unchanged
    (1, 2, 8192, 8704, 1, 1),  # next to 1,1,8192,8704: H + 1; S unchanged
    (1, 1, 8320, 8704, 1, 2),  # next to 1,1,8192,8704: Sq + 128
    (1, 1, 8064, 8704, 1, 2),  # next to 1,1,8192,8704: Sq - 128
    (1, 2, 16384, 4608, 1, 1),  # next to 1,2,16384,4352: Skv + 256; S unchanged
    (1, 2, 16384, 4096, 2, 2),  # next to 1,2,16384,4352: Skv - 256; S unchanged
    (1, 2, 16256, 4352, 1, 2),  # next to 1,2,16384,4352: Sq - 128
    (1, 2, 4096, 4608, 1, 1),  # next to 1,2,4096,4352: Skv + 256; S unchanged
    (1, 2, 4096, 4096, 2, 2),  # next to 1,2,4096,4352: Skv - 256; S unchanged
    (1, 1, 4096, 4352, 4, 4),  # next to 1,2,4096,4352: H - 1; S unchanged
    (1, 2, 4224, 4352, 1, 2),  # next to 1,2,4096,4352: Sq + 128
    (1, 2, 8192, 4608, 1, 1),  # next to 1,2,8192,4352: Skv + 256; S unchanged
    (1, 2, 8192, 4096, 2, 2),  # next to 1,2,8192,4352: Skv - 256; S unchanged
    (1, 2, 8320, 4352, 1, 2),  # next to 1,2,8192,4352: Sq + 128
    (1, 2, 8064, 4352, 1, 2),  # next to 1,2,8192,4352: Sq - 128
)


@pytest.mark.cpu_only
def test_the_sm_103a_split_with_the_second_cap_at_136(monkeypatch) -> None:
    """On ``sm_103a`` ``planes_variant`` gives each call of ``SM103A_SPLIT_CHANGES`` the planes variant of its S with
    the shipped caps ``(144, 136)``, and ``planes_split`` gives it its former S with the caps ``(144, 128)``: the
    measured calls and some neighbours change S, the other neighbours keep it."""
    assert cake_jit.DD_CTAS["sm_103a"] == (144, 136)
    for B, H, Sq, Skv, _, split in SM103A_SPLIT_CHANGES:
        key = cake_jit.planes_variant("sm_103a", B, H, Sq, Skv, 128, False)
        assert key == (128, False, True, "planes", split, 32), (B, H, Sq, Skv, key)
    monkeypatch.setitem(cake_jit.DD_CTAS, "sm_103a", (144, 128))
    for B, H, Sq, Skv, before, _ in SM103A_SPLIT_CHANGES:
        assert cake_jit.planes_split("sm_103a", B, H, Sq, Skv) == before, (B, H, Sq, Skv)
    assert {before != after for *_, before, after in SM103A_SPLIT_CHANGES} == {False, True}


# Calls of the q_split measurement on GB200 (``sm_100a``), GB300 (``sm_103a``) and VR200 (``sm_107a``): the planes route
# forced at each q_split S the call allows, timed against the route the call takes in 0.2.1.  The calls where an S was
# faster in every paired round, with CUDA graphs and eager, but the calls of ``S_SLOWER_IN_RELEASE``: each takes the
# planes variant of the fastest such S, from a box of ``DD_S_REGION``, and its route of 0.2.1 is noted:
# (B, H, Sq, Skv, S, W).
S_FASTER: dict[str, tuple[tuple[int, int, int, int, int, int], ...]] = {
    "sm_100a": (
        (1, 6, 4096, 4096, 2, 32),  # 0.2.1: planes S1
        (1, 3, 4096, 8192, 2, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 1792, 2, 32),  # 0.2.1: planes S1
        (1, 5, 16384, 1792, 2, 32),  # 0.2.1: planes S1
        (1, 1, 8192, 2304, 8, 32),  # 0.2.1: planes S4
        (1, 2, 4096, 2304, 4, 32),  # 0.2.1: planes S2
        (1, 5, 4096, 1792, 2, 32),  # 0.2.1: planes S1
        (1, 1, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 4, 8192, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 8, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 4096, 2, 32),  # 0.2.1: planes S1
        (1, 6, 4096, 3840, 2, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 8192, 2, 32),  # 0.2.1: planes S1
        (1, 3, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 5, 16384, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 2, 8192, 2304, 4, 32),  # 0.2.1: planes S2
        (1, 1, 4096, 2304, 8, 32),  # 0.2.1: planes S4
        (1, 1, 16384, 2304, 8, 32),  # 0.2.1: planes S4
        (1, 2, 2048, 2304, 4, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 8192, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 2048, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 4096, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 8192, 2, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 1, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 1, 8192, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 2048, 4, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 2, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 2, 4096, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 2, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 2, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 2, 8192, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 2, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 2, 16384, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 3, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 3, 16384, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 4, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 4, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 4, 16384, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 5, 16384, 512, 4, 32),  # 0.2.1: no planes route
        (1, 5, 16384, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 6, 16384, 512, 4, 32),  # 0.2.1: no planes route
        (1, 6, 16384, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 8, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 8, 16384, 512, 4, 32),  # 0.2.1: no planes route
        (1, 8, 16384, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 4, 8192, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 9, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 4096, 4, 32),  # 0.2.1: planes S1
        (1, 7, 4096, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 16384, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 2304, 4, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 3072, 2, 32),  # 0.2.1: no planes route
        (1, 1, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 6144, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 1792, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 3840, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 6144, 2, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 1, 8192, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 2, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 1792, 4, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 3840, 2, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 2, 4096, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 2, 8192, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 2, 16384, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 3, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 3, 16384, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 4, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 2304, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 2304, 1, 32),  # 0.2.1: no planes route
        (1, 7, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 9, 1024, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 9, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 9, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 9, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 9, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 9, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 9, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 9, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 9, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 9, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 9, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 9, 16384, 512, 2, 32),  # 0.2.1: no planes route
        (1, 9, 16384, 1024, 2, 32),  # 0.2.1: no planes route
    ),
    "sm_103a": (
        (1, 6, 8192, 4096, 2, 32),  # 0.2.1: planes S1
        (1, 3, 4096, 8192, 2, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 4096, 4, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 4096, 2, 32),  # 0.2.1: planes S1
        (1, 6, 8192, 3840, 2, 32),  # 0.2.1: planes S1
        (1, 4, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 6144, 2, 32),  # 0.2.1: planes S1
        (1, 2, 8192, 12288, 2, 32),  # 0.2.1: planes S1
        (1, 9, 4096, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 8192, 2, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 12288, 1, 32),  # 0.2.1: no planes route
        (2, 2, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (2, 2, 4096, 6144, 2, 32),  # 0.2.1: planes S1
        (1, 5, 8192, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 8192, 6144, 2, 32),  # 0.2.1: planes S1
        (1, 2, 4096, 12288, 2, 32),  # 0.2.1: planes S1
        (1, 10, 4096, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 9, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 9, 4096, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 9, 4096, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 2304, 1, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 6, 5760, 3840, 2, 32),  # 0.3.7: planes S=1
        (1, 6, 6784, 4096, 2, 32),  # 0.3.7: planes S=1
    ),
    "sm_107a": (
        (1, 8, 8192, 4096, 2, 32),  # 0.2.1: planes S1
        (1, 4, 4096, 8192, 2, 32),  # 0.2.1: planes S1
        (1, 8, 16384, 2048, 4, 32),  # 0.2.1: planes S1
        (1, 4, 8192, 8192, 2, 32),  # 0.2.1: planes S1
        (1, 1, 16384, 16384, 4, 32),  # 0.2.1: planes S1
        (1, 2, 8192, 16384, 2, 32),  # 0.2.1: planes S1
        (1, 2, 16384, 8192, 4, 32),  # 0.2.1: planes S1
        (1, 2, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 2, 16384, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 4096, 4, 32),  # 0.2.1: planes S1
        (1, 8, 4096, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 3840, 2, 32),  # 0.2.1: planes S1
        (1, 4, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 2048, 8, 32),  # 0.2.1: planes S1
        (1, 8, 16384, 1792, 4, 32),  # 0.2.1: planes S1
        (1, 7, 8192, 2048, 4, 32),  # 0.2.1: planes S1
        (1, 9, 8192, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 1792, 4, 32),  # 0.2.1: planes S1
        (1, 5, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 6144, 2, 32),  # 0.2.1: planes S1
        (1, 5, 4096, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 10, 4096, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 8, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 3072, 2, 32),  # 0.2.1: planes S1
        (1, 5, 4096, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 3072, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 3072, 1, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 2304, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 12288, 2, 32),  # 0.2.1: planes S1
        (1, 2, 4096, 16384, 2, 32),  # 0.2.1: no planes route
        (1, 2, 16384, 6144, 2, 32),  # 0.2.1: planes S1
        (1, 1, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 8192, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 1, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 1, 8192, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 2, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 2, 4096, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 2, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 2, 8192, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 2, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 4096, 2, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 3, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 3, 16384, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 4, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 4, 8192, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 4, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 4, 16384, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 5, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 5, 16384, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 512, 8, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 2048, 2, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 512, 8, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 6, 16384, 512, 8, 32),  # 0.2.1: no planes route
        (1, 6, 16384, 1024, 4, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 512, 4, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 512, 4, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 8, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 8, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 8, 16384, 512, 4, 32),  # 0.2.1: no planes route
        (1, 8, 16384, 1024, 8, 32),  # 0.2.1: no planes route
        (1, 2, 16384, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 6, 16384, 2048, 2, 32),  # 0.2.1: planes S1
        (1, 7, 16384, 1792, 2, 32),  # 0.2.1: planes S1
        (1, 7, 16384, 2304, 4, 32),  # 0.2.1: planes S1
        (1, 9, 16384, 1792, 4, 32),  # 0.2.1: no planes route
        (1, 8, 16384, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 2048, 2, 32),  # 0.2.1: planes S1
        (1, 7, 8192, 1792, 2, 32),  # 0.2.1: planes S1
        (1, 10, 8192, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 9, 8192, 1792, 4, 32),  # 0.2.1: no planes route
        (1, 9, 8192, 2304, 1, 32),  # 0.2.1: no planes route
        (1, 8, 8192, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 6144, 2, 32),  # 0.2.1: planes S1
        (1, 5, 2048, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 11, 4096, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 10, 2048, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 10, 4096, 1792, 1, 32),  # 0.2.1: no planes route
        (1, 10, 4096, 2304, 1, 32),  # 0.2.1: no planes route
        (1, 9, 2048, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 8, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 9, 4096, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 3072, 2, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 2304, 2, 32),  # 0.2.1: planes S1
        (1, 7, 4096, 2304, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 3072, 1, 32),  # 0.2.1: no planes route
        (1, 6, 2048, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 2304, 4, 32),  # 0.2.1: planes S1
        (1, 1, 8192, 12288, 2, 32),  # 0.2.1: planes S1
        (1, 2, 4096, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 6144, 4, 32),  # 0.2.1: planes S2
        (1, 2, 8192, 6144, 2, 32),  # 0.2.1: planes S1
        (1, 1, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 1792, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 6144, 2, 32),  # 0.2.1: no planes route
        (1, 1, 1024, 12288, 1, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 1, 2048, 12288, 2, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 1, 4096, 12288, 2, 32),  # 0.2.1: no planes route
        (1, 1, 8192, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 1, 16384, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 2, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 1792, 2, 32),  # 0.2.1: no planes route
        (1, 2, 1024, 6144, 2, 32),  # 0.2.1: no planes route
        (1, 2, 2048, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 2, 4096, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 2, 8192, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 3, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 3840, 2, 32),  # 0.2.1: no planes route
        (1, 3, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 3840, 2, 32),  # 0.2.1: no planes route
        (1, 3, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 3, 4096, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 3, 8192, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 3, 16384, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 4, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 2304, 2, 32),  # 0.2.1: no planes route
        (1, 4, 1024, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 4, 2048, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 4, 4096, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 4, 8192, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 4, 16384, 1536, 4, 32),  # 0.2.1: no planes route
        (1, 5, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 5, 1024, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 5, 2048, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 5, 4096, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 5, 8192, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 5, 16384, 1536, 8, 32),  # 0.2.1: no planes route
        (1, 6, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 6, 1024, 3840, 1, 32),  # 0.2.1: no planes route
        (1, 6, 4096, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 6, 8192, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 6, 16384, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 7, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 7, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 7, 2048, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 7, 4096, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 7, 8192, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 7, 16384, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 8, 512, 2048, 1, 32),  # 0.2.1: no planes route
        (1, 9, 1024, 4096, 1, 32),  # 0.2.1: no planes route
        (1, 8, 1024, 6144, 1, 32),  # 0.2.1: no planes route
        (1, 9, 1024, 8192, 1, 32),  # 0.2.1: no planes route
        (1, 9, 1024, 16384, 1, 32),  # 0.2.1: no planes route
        (1, 9, 4096, 512, 4, 32),  # 0.2.1: no planes route
        (1, 9, 4096, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 8, 4096, 1536, 2, 32),  # 0.2.1: no planes route
        (1, 9, 8192, 512, 4, 32),  # 0.2.1: no planes route
        (1, 9, 8192, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 9, 16384, 512, 4, 32),  # 0.2.1: no planes route
        (1, 9, 16384, 1024, 2, 32),  # 0.2.1: no planes route
        (1, 6, 13824, 2304, 4, 32),  # 0.3.7: planes S=1
        (1, 7, 11392, 2304, 4, 32),  # 0.3.7: planes S=1
    ),
}
# The other calls of that measurement (no S faster in every round, or no reading) keep their route of 0.2.1: no box
# holds them.  The calls on the planes route, with the S and W of 0.2.1: (B, H, Sq, Skv, S, W).
S_KEEP_PLANES: dict[str, tuple[tuple[int, int, int, int, int, int], ...]] = {
    "sm_100a": (
        (1, 2, 4096, 8192, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 4, 4096, 8192, 1, 32),  # measured: no S faster
        (1, 4, 8192, 1792, 2, 32),  # measured: no S faster
        (1, 6, 8192, 1792, 1, 32),  # measured: no S faster
        (1, 5, 8192, 2048, 1, 32),  # measured: no S faster
        (1, 4, 16384, 1792, 2, 32),  # measured: no S faster
        (1, 6, 16384, 1792, 1, 32),  # measured: no S faster
        (1, 5, 16384, 2048, 1, 32),  # measured: no S faster
        (1, 1, 8192, 2048, 8, 32),  # measured: no S faster
        (1, 1, 8192, 3072, 4, 32),  # measured: no S faster
        (1, 3, 4096, 2304, 2, 32),  # measured: no S faster
        (1, 2, 4096, 2048, 4, 32),  # measured: no S faster
        (1, 2, 4096, 3072, 2, 32),  # measured: no S faster
        (1, 4, 4096, 1792, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 6, 4096, 1792, 1, 32),  # measured: no S faster
        (1, 5, 4096, 2048, 1, 32),  # measured: no S faster
        (1, 4, 4096, 2048, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 8192, 2048, 4, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 8192, 4096, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 1, 16384, 8192, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 1, 16384, 4096, 4, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 16384, 2048, 4, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 16384, 2304, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 16384, 3072, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 8192, 3072, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 4, 512, 8192, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 8, 256, 4096, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 8, 512, 4096, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 1, 8192, 16384, 1, 32),  # measured: no S faster
        (1, 7, 8192, 4096, 1, 32),  # measured: no S faster
        (1, 5, 4096, 3840, 1, 32),  # measured: no S faster
        (1, 6, 4096, 3072, 1, 32),  # measured: no S faster
        (1, 2, 8192, 8192, 1, 32),  # measured: no S faster
        (1, 4, 8192, 8192, 1, 32),  # measured: no S faster
        (1, 3, 8192, 6144, 1, 32),  # measured: no S faster
        (1, 2, 4096, 6144, 1, 32),  # measured: no S faster
        (1, 3, 8192, 2304, 2, 32),  # measured: no S faster
        (1, 1, 4096, 2048, 8, 32),  # measured: no S faster
        (1, 1, 4096, 3072, 4, 32),  # measured: no S faster
        (1, 1, 16384, 2048, 8, 32),  # measured: no S faster
        (1, 1, 16384, 3072, 4, 32),  # measured: no S faster
        (1, 1, 512, 4096, 1, 32),  # measured: no S faster
        (1, 1, 512, 8192, 1, 32),  # measured: no S faster
        (1, 1, 512, 16384, 1, 32),  # measured: no S faster
        (1, 1, 4096, 4096, 4, 32),  # measured: no S faster
        (1, 1, 4096, 8192, 2, 32),  # measured: no S faster
        (1, 2, 512, 4096, 1, 32),  # measured: no S faster
        (1, 2, 512, 8192, 1, 32),  # measured: no S faster
        (1, 2, 512, 16384, 1, 32),  # measured: no S faster
        (1, 2, 4096, 4096, 2, 32),  # measured: no S faster
        (1, 2, 8192, 16384, 1, 32),  # measured: no S faster
        (1, 3, 512, 4096, 1, 32),  # no reading
        (1, 3, 512, 8192, 1, 32),  # measured: no S faster
        (1, 3, 512, 16384, 1, 32),  # measured: no S faster
        (1, 4, 512, 4096, 1, 32),  # measured: no S faster
        (1, 4, 512, 16384, 1, 32),  # measured: no S faster
        (1, 5, 512, 4096, 1, 32),  # measured: no S faster
        (1, 5, 512, 8192, 1, 32),  # measured: no S faster
        (1, 5, 512, 16384, 1, 32),  # measured: no S faster
        (1, 6, 512, 4096, 1, 32),  # measured: no S faster
        (1, 6, 512, 8192, 1, 32),  # measured: no S faster
        (1, 6, 512, 16384, 1, 32),  # measured: no S faster
        (1, 6, 4096, 2048, 1, 32),  # measured: no S faster
        (1, 7, 512, 4096, 1, 32),  # measured: no S faster
        (1, 7, 512, 8192, 1, 32),  # measured: no S faster
        (1, 7, 512, 16384, 1, 32),  # measured: no S faster
        (1, 6, 8192, 2048, 1, 32),  # measured: no S faster
        (1, 6, 16384, 2048, 1, 32),  # measured: no S faster
        (1, 8, 512, 8192, 1, 32),  # measured: no S faster
        (1, 8, 512, 16384, 1, 32),  # measured: no S faster
    ),
    "sm_103a": (
        (1, 4, 4096, 8192, 1, 32),  # measured: no S faster
        (1, 2, 8192, 16384, 1, 32),  # measured: no S faster
        (1, 8, 4096, 2048, 1, 32),  # measured: no S faster
        (2, 2, 4096, 8192, 1, 32),  # measured: no S faster
        (1, 4, 8192, 8192, 1, 32),  # measured: no S faster
        (1, 4, 4096, 12288, 1, 32),  # measured: no S faster
        (1, 1, 8192, 16384, 1, 32),  # measured: no S faster
        (1, 2, 4096, 16384, 1, 32),  # measured: no S faster
        (1, 7, 4096, 2048, 1, 32),  # measured: no S faster
        (1, 8, 8192, 2048, 1, 32),  # measured: no S faster
        (1, 8, 4096, 1792, 1, 32),  # measured: no S faster
        (1, 8, 4096, 2304, 1, 32),  # measured: no S faster
        (1, 2, 4096, 8192, 1, 32),  # measured: no S faster
        (2, 2, 8192, 8192, 1, 32),  # measured: no S faster
        (2, 2, 4096, 12288, 1, 32),  # measured: no S faster
        (1, 4, 8192, 4096, 1, 32),  # measured: no S faster
        (1, 6, 4096, 6144, 1, 32),  # measured: no S faster
        (1, 6, 8192, 3072, 1, 32),  # measured: no S faster
        (1, 4, 4096, 4096, 1, 32),  # measured: no S faster
        (1, 1, 8192, 12288, 1, 32),  # measured: no S faster
        (1, 2, 8192, 8192, 1, 32),  # measured: no S faster
        (1, 2, 4096, 6144, 1, 32),  # measured: no S faster
    ),
    "sm_107a": (
        (1, 8, 8192, 2048, 1, 32),  # measured: no S faster
        (1, 5, 4096, 8192, 1, 32),  # measured: no S faster
        (1, 6, 4096, 8192, 1, 32),  # measured: no S faster
        (1, 9, 4096, 2048, 1, 32),  # measured: no S faster
        (1, 8, 4096, 8192, 1, 32),  # measured: no S faster
        (1, 5, 4096, 3072, 1, 32),  # measured: no S faster
        (1, 6, 4096, 3072, 1, 32),  # measured: no S faster
        (1, 6, 4096, 4096, 1, 32),  # measured: no S faster
        (1, 3, 4096, 8192, 1, 32),  # measured: no S faster
        (1, 4, 4096, 6144, 1, 32),  # measured: no S faster
        (1, 8, 4096, 2048, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 8, 8192, 2304, 1, 32),  # measured: no S faster
        (1, 6, 4096, 6144, 1, 32),  # measured: no S faster
        (1, 9, 2048, 2048, 1, 32),  # measured: no S faster
        (1, 9, 4096, 1792, 1, 32),  # measured: no S faster
        (1, 9, 4096, 2304, 1, 32),  # measured: no S faster
        (1, 3, 8192, 8192, 1, 32),  # measured: no S faster
        (1, 4, 8192, 6144, 1, 32),  # measured: no S faster
        (1, 5, 8192, 3072, 1, 32),  # measured: no S faster
        (1, 5, 4096, 3840, 1, 32),  # measured: no S faster
        (1, 6, 8192, 3072, 1, 32),  # measured: no S faster
        (1, 6, 4096, 3840, 1, 32),  # measured: no S faster
        (1, 5, 4096, 4096, 1, 32),  # measured: no S faster
        (1, 6, 8192, 4096, 1, 32),  # measured: no S faster
        (1, 1, 8192, 16384, 1, 32),  # measured: no S faster
        (1, 2, 8192, 12288, 1, 32),  # measured: no S faster
        (1, 1, 16384, 8192, 2, 32),  # measured: no S faster
        (1, 2, 8192, 8192, 1, 32),  # measured: no S faster
        (2, 4, 4096, 2048, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (8, 1, 4096, 2048, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 4, 8192, 4096, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 16384, 2048, 4, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 16384, 2304, 4, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 16384, 3072, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 2, 16384, 4096, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 4, 8192, 1792, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 4, 8192, 2048, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 4, 8192, 2304, 2, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 8, 512, 4096, 1, 32),  # measured: no S faster; planes faster than the longest-walk-first record
        (1, 4, 512, 8192, 1, 32),  # measured: no S faster
        (1, 7, 8192, 3840, 1, 32),  # measured: no S faster
        (1, 8, 8192, 3072, 1, 32),  # measured: no S faster
        (1, 4, 4096, 3840, 1, 32),  # measured: no S faster
        (1, 5, 4096, 2048, 2, 32),  # measured: no S faster
        (1, 8, 4096, 3072, 1, 32),  # measured: no S faster
        (1, 7, 2048, 3072, 1, 32),  # measured: no S faster
        (1, 7, 8192, 3072, 1, 32),  # measured: no S faster
        (1, 1, 2048, 2048, 4, 32),  # measured: no S faster
        (1, 1, 512, 4096, 1, 32),  # measured: no S faster
        (1, 1, 2048, 4096, 4, 32),  # measured: no S faster
        (1, 1, 512, 8192, 1, 32),  # measured: no S faster
        (1, 1, 2048, 8192, 2, 32),  # measured: no S faster
        (1, 1, 512, 16384, 1, 32),  # measured: no S faster
        (1, 2, 2048, 2048, 4, 32),  # measured: no S faster
        (1, 2, 512, 4096, 1, 32),  # measured: no S faster
        (1, 2, 2048, 4096, 2, 32),  # measured: no S faster
        (1, 2, 512, 8192, 1, 32),  # measured: no S faster
        (1, 2, 512, 16384, 1, 32),  # measured: no S faster
        (1, 3, 512, 4096, 1, 32),  # measured: no S faster
        (1, 3, 512, 8192, 1, 32),  # measured: no S faster
        (1, 3, 512, 16384, 1, 32),  # measured: no S faster
        (1, 4, 512, 4096, 1, 32),  # measured: no S faster
        (1, 4, 512, 16384, 1, 32),  # measured: no S faster
        (1, 4, 4096, 4096, 1, 32),  # measured: no S faster
        (1, 5, 512, 4096, 1, 32),  # measured: no S faster
        (1, 5, 512, 8192, 1, 32),  # measured: no S faster
        (1, 5, 512, 16384, 1, 32),  # measured: no S faster
        (1, 6, 512, 4096, 1, 32),  # measured: no S faster
        (1, 6, 512, 8192, 1, 32),  # measured: no S faster
        (1, 6, 512, 16384, 1, 32),  # measured: no S faster
        (1, 6, 4096, 1792, 2, 32),  # measured: no S faster
        (1, 7, 2048, 2048, 1, 32),  # measured: no S faster
        (1, 7, 512, 4096, 1, 32),  # measured: no S faster
        (1, 7, 512, 8192, 1, 32),  # measured: no S faster
        (1, 7, 512, 16384, 1, 32),  # measured: no S faster
        (1, 8, 2048, 2048, 1, 32),  # measured: no S faster
        (1, 8, 512, 8192, 1, 32),  # measured: no S faster
        (1, 8, 512, 16384, 1, 32),  # measured: no S faster
    ),
}
# The calls on another route, each with its route of 0.2.1: the one-launch record ``fused_record`` gives it, or None
# (the route of ``variant``): (B, H, Sq, Skv, record).  Two calls of that measurement on ``sm_107a``,
# (1, 4, 16384, 8192) and (1, 2, 16384, 16384), take the planes route of ``DD_WIDE`` since 0.2.4 (``WIDE_CALLS``).
S_KEEP_OTHER: dict[str, tuple[tuple[int, int, int, int, str | None], ...]] = {
    "sm_100a": (
        (1, 5, 4096, 4096, None),  # measured: no S faster
        (1, 5, 2048, 1792, "bwd_fused"),  # measured: no S faster
        (1, 1, 1024, 512, "bwd_fused"),  # no reading
        (1, 1, 1024, 1024, "bwd_fused"),  # no reading
        (1, 2, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 2, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 3, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 3, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 3, 2048, 2048, "bwd_fused"),  # measured: no S faster
        (1, 4, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 4, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 4, 2048, 2048, "bwd_fused"),  # measured: no S faster
        (1, 5, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 5, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 5, 1024, 2048, "bwd_fused"),  # measured: no S faster
        (1, 5, 2048, 1024, "bwd_fused"),  # measured: no S faster
        (1, 5, 2048, 4096, "bwd_fused"),  # measured: no S faster
        (1, 6, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 6, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 6, 1024, 2048, "bwd_fused"),  # measured: no S faster
        (1, 6, 2048, 1024, "bwd_fused"),  # measured: no S faster
        (1, 7, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 7, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 7, 2048, 1024, "bwd_fused_lpt"),  # measured: no S faster
        (1, 7, 4096, 8192, None),  # measured: no S faster
        (1, 8, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 8, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 8, 2048, 1024, "bwd_fused_lpt"),  # measured: no S faster
        (1, 8, 4096, 8192, None),  # measured: no S faster
        (1, 3, 2048, 2304, "bwd_fused"),  # measured: no S faster
        (1, 5, 2048, 1536, "bwd_fused"),  # measured: no S faster
        (1, 1, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 3, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 4, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 4, 2048, 1536, "bwd_fused"),  # measured: no S faster
    ),
    "sm_103a": (
        (1, 6, 16384, 4096, None),  # measured: no S faster
        (1, 6, 8192, 6144, None),  # measured: no S faster
        (1, 5, 4096, 8192, None),  # measured: no S faster
        (1, 3, 8192, 16384, None),  # measured: no S faster
        (1, 5, 4096, 4096, None),  # measured: no S faster
        (1, 9, 8192, 2048, None),  # measured: no S faster
    ),
    "sm_107a": (
        (1, 9, 8192, 4096, None),  # measured: no S faster
        (1, 8, 16384, 4096, None),  # measured: no S faster
        (1, 8, 8192, 6144, None),  # measured: no S faster
        (1, 9, 16384, 2048, None),  # measured: no S faster
        (1, 8, 16384, 2304, None),  # measured: no S faster
        (1, 5, 8192, 8192, None),  # measured: no S faster
        (1, 7, 4096, 8192, None),  # measured: no S faster
        (1, 6, 8192, 8192, None),  # measured: no S faster
        (1, 6, 4096, 12288, None),  # measured: no S faster
        (1, 4, 8192, 12288, None),  # measured: no S faster
        (1, 9, 4096, 8192, None),  # measured: no S faster
        (1, 8, 8192, 8192, None),  # measured: no S faster
        (1, 8, 4096, 12288, None),  # measured: no S faster
        (1, 5, 2048, 3072, "bwd_fused"),  # measured: no S faster
        (1, 3, 8192, 16384, None),  # measured: no S faster
        (1, 3, 16384, 8192, None),  # measured: no S faster
        (1, 2, 16384, 12288, "bwd_fused"),  # measured: no S faster
        (1, 1, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 1, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 2, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 2, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 3, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 3, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 3, 2048, 2048, "bwd_fused"),  # measured: no S faster
        (1, 3, 4096, 4096, "bwd_fused"),  # measured: no S faster
        (1, 4, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 4, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 4, 2048, 2048, "bwd_fused"),  # measured: no S faster
        (1, 5, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 5, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 5, 2048, 2048, "bwd_fused"),  # measured: no S faster
        (1, 6, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 6, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 6, 2048, 1024, "bwd_fused"),  # measured: no S faster
        (1, 6, 2048, 2048, "bwd_fused"),  # measured: no S faster
        (1, 7, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 7, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 7, 2048, 1024, "bwd_fused"),  # measured: no S faster
        (1, 7, 2048, 4096, "bwd_fused"),  # measured: no S faster
        (1, 7, 4096, 2048, "bwd_fused_lpt"),  # measured: no S faster
        (1, 8, 1024, 512, "bwd_fused"),  # measured: no S faster
        (1, 8, 1024, 1024, "bwd_fused"),  # measured: no S faster
        (1, 8, 2048, 1024, "bwd_fused"),  # measured: no S faster
        (1, 8, 2048, 4096, "bwd_fused_lpt"),  # measured: no S faster
        (1, 9, 4096, 4096, "bwd_fused"),  # measured: no S faster
        (1, 3, 4096, 3072, "bwd_fused"),  # measured: no S faster
        (1, 5, 2048, 2304, "bwd_fused"),  # measured: no S faster
        (1, 6, 2048, 2304, "bwd_fused"),  # measured: no S faster
        (1, 3, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 3, 2048, 1536, "bwd_fused"),  # measured: no S faster
        (1, 4, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 4, 2048, 1536, "bwd_fused"),  # measured: no S faster
        (1, 5, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 5, 2048, 1536, "bwd_fused"),  # measured: no S faster
        (1, 6, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 7, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 9, 1024, 2048, "bwd_fused"),  # measured: no S faster
        (1, 8, 1024, 1792, "bwd_fused"),  # measured: no S faster
        (1, 9, 2048, 512, "bwd_fused"),  # measured: no S faster
    ),
}
# Calls of that measurement on the planes route that the one-launch region holds too, where the planes route was
# faster than the longest-walk-first record in every paired round, with CUDA graphs and eager: they keep the planes
# route, read first: (B, H, Sq, Skv).
PLANES_OVER_LPT: dict[str, tuple[tuple[int, int, int, int], ...]] = {
    "sm_100a": (
        (1, 2, 4096, 8192),
        (1, 2, 8192, 2304),
        (1, 4, 4096, 1792),
        (1, 4, 4096, 2048),
        (1, 2, 8192, 2048),
        (1, 2, 8192, 4096),
        (1, 1, 16384, 8192),
        (1, 1, 16384, 4096),
        (1, 2, 16384, 2048),
        (1, 2, 16384, 2304),
        (1, 2, 16384, 3072),
        (1, 2, 8192, 3072),
        (1, 4, 512, 8192),
        (1, 8, 256, 4096),
        (1, 8, 512, 4096),
    ),
    "sm_103a": (),
    "sm_107a": (
        (1, 4, 4096, 8192),
        (1, 2, 8192, 16384),
        (1, 2, 16384, 8192),
        (1, 8, 4096, 2048),
        (2, 4, 4096, 2048),
        (8, 1, 4096, 2048),
        (1, 4, 8192, 4096),
        (1, 2, 16384, 2048),
        (1, 2, 16384, 2304),
        (1, 2, 16384, 3072),
        (1, 2, 16384, 4096),
        (1, 4, 8192, 1792),
        (1, 4, 8192, 2048),
        (1, 4, 8192, 2304),
        (1, 8, 512, 4096),
    ),
}


def _boxes_holding(arch: str, B: int, H: int, Sq: int, Skv: int) -> list:
    """The boxes of ``DD_S_REGION[arch]`` whose bounds hold ``(B * H, Sq, Skv)``."""
    return [
        box
        for box in cake_jit.DD_S_REGION[arch] or ()
        if box[1] <= B * H <= box[2] and box[3] <= Sq <= box[4] and box[5] <= Skv <= box[6]
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_the_planes_box_of_a_measured_call(arch) -> None:
    """On each architecture ``planes_variant`` gives each call of ``S_FASTER[arch]`` the planes variant of its measured
    S, the S of every box of ``DD_S_REGION[arch]`` that holds it; each call of ``S_KEEP_PLANES[arch]`` keeps its
    planes variant of 0.2.1 (no box holds it, and ``planes_split`` gives its S); each call of ``S_KEEP_OTHER[arch]``
    keeps its route of 0.2.1 (no box holds it, no planes route, and ``fused_record`` gives its record of 0.2.1 or
    None); each call of ``PLANES_OVER_LPT[arch]`` takes the planes route although ``fused_record`` gives it a
    one-launch record.  Every box holds a call of ``S_FASTER[arch]`` or of ``S_POINT_BOXES[arch]`` of its S."""
    for B, H, Sq, Skv, split, width in S_FASTER[arch]:
        assert {box[0] for box in _boxes_holding(arch, B, H, Sq, Skv)} == {split}, (arch, B, H, Sq, Skv)
        got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
        assert got == (128, False, True, "planes", split, width), (arch, B, H, Sq, Skv, got)
    for B, H, Sq, Skv, split, width in S_KEEP_PLANES[arch]:
        assert not _boxes_holding(arch, B, H, Sq, Skv), (arch, B, H, Sq, Skv)
        got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
        assert got == (128, False, True, "planes", split, width), (arch, B, H, Sq, Skv, got)
        assert cake_jit.planes_split(arch, B, H, Sq, Skv) == split, (arch, B, H, Sq, Skv)
    for B, H, Sq, Skv, record in S_KEEP_OTHER[arch]:
        assert not _boxes_holding(arch, B, H, Sq, Skv), (arch, B, H, Sq, Skv)
        assert cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False) is None, (arch, B, H, Sq, Skv)
        assert cake_jit.fused_record(arch, B, H, Sq, Skv, 128, False) == record, (arch, B, H, Sq, Skv)
    for B, H, Sq, Skv in PLANES_OVER_LPT[arch]:
        assert cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False) is not None, (arch, B, H, Sq, Skv)
        assert cake_jit.fused_record(arch, B, H, Sq, Skv, 128, False) is not None, (arch, B, H, Sq, Skv)
    held = {box for B, H, Sq, Skv, *_ in S_FASTER[arch] for box in _boxes_holding(arch, B, H, Sq, Skv)}
    held |= {box for B, H, Sq, Skv, *_ in S_POINT_BOXES[arch] for box in _boxes_holding(arch, B, H, Sq, Skv)}
    assert held == set(cake_jit.DD_S_REGION[arch] or ()), arch


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_the_planes_boxes_at_their_bounds(arch) -> None:
    """On each architecture, for each box of ``DD_S_REGION[arch]`` and each of its six bounds: the call at the bound
    (the other two sizes at their lower bounds), as one batch of ``B * H`` heads and as ``B * H`` batches of one head,
    takes the planes variant of the box's S; the call one head, one query tile or one key pair outside the bound is
    outside the box and takes the variant of the rule (``_planes_rule``: another box, a piece of ``DD_REGION`` or no
    planes route)."""
    count = 0
    for box in cake_jit.DD_S_REGION[arch] or ():
        split, bh_lo, bh_hi, sq_lo, sq_hi, skv_lo, skv_hi = box
        for axis, bound, step in (
            (0, bh_lo, -1),
            (0, bh_hi, 1),
            (1, sq_lo, -128),
            (1, sq_hi, 128),
            (2, skv_lo, -256),
            (2, skv_hi, 256),
        ):
            inner = [bh_lo, sq_lo, skv_lo]
            inner[axis] = bound
            count_bh, Sq, Skv = inner
            for B, H in ((1, count_bh), (count_bh, 1)):
                got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
                assert got == (128, False, True, "planes", split, 32), (arch, box, B, H, Sq, Skv, got)
            outer = list(inner)
            outer[axis] = bound + step
            count_bh, Sq, Skv = outer
            if count_bh < 1:
                continue
            assert not (bh_lo <= count_bh <= bh_hi and sq_lo <= Sq <= sq_hi and skv_lo <= Skv <= skv_hi), (arch, box)
            got = cake_jit.planes_variant(arch, 1, count_bh, Sq, Skv, 128, False)
            assert got == _planes_rule(arch, 1, count_bh, Sq, Skv, 128, False), (arch, box, count_bh, Sq, Skv, got)
            count += 1
    assert count > 0


# Calls of the planes route's shape re-timed on 0.3.3 with the planes route forced at an S, on GB200 (``sm_100a``),
# GB300 (``sm_103a``) and VR200 (``sm_107a``): each was faster at that S than on its route of 0.3.3 in every paired
# round, with CUDA graphs and eager, in four runs, and in no round faster than the non-deterministic backward beyond the
# timing noise.  Each takes the planes variant of its S from a point box of ``DD_S_REGION``, which holds its
# ``(B * H, Sq, Skv)`` only, and its route of 0.3.3 is noted: (B, H, Sq, Skv, S, record) with record the one-launch
# record ``fused_record`` gives it or None (the route of ``variant``).
S_POINT_BOXES: dict[str, tuple[tuple[int, int, int, int, int, str | None], ...]] = {
    "sm_100a": (
        (1, 6, 1024, 11520, 1, None),  # 0.3.3: variant
        (1, 9, 1024, 11520, 1, None),  # 0.3.3: variant
        (1, 8, 1408, 11520, 1, None),  # 0.3.3: variant
        (1, 6, 1920, 11520, 1, None),  # 0.3.3: variant
        (1, 5, 1408, 11520, 1, None),  # 0.3.3: variant
        (1, 4, 1920, 11520, 1, None),  # 0.3.3: variant
        (1, 5, 3072, 16384, 1, None),  # 0.3.3: variant
        (1, 4, 2816, 12288, 1, None),  # 0.3.3: variant
        (1, 9, 2048, 11776, 1, None),  # 0.3.3: variant
        (1, 9, 1408, 5120, 1, None),  # 0.3.3: variant
        (1, 1, 1408, 14080, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 3, 1536, 11264, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 2, 1024, 11264, 1, "bwd_fused_lpt"),  # 0.3.3: bwd_fused_lpt
        (1, 5, 2048, 3072, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 5, 4096, 6656, 1, None),  # 0.3.3: variant
        (1, 1, 3072, 12288, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 7, 2816, 3584, 1, None),  # 0.3.3: variant
        (1, 9, 5760, 1536, 2, None),  # 0.3.3: variant
        (1, 3, 2944, 4864, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 2, 1408, 11520, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 9, 3072, 5120, 1, None),  # 0.3.3: variant
        (1, 6, 10752, 1280, 2, None),  # 0.3.7: variant
        (1, 6, 5760, 3840, 2, None),  # 0.3.7: variant
        (1, 7, 6528, 1280, 2, None),  # 0.3.7: variant
        (1, 8, 2944, 1792, 2, "bwd_fused"),  # 0.3.7: bwd_fused
    ),
    "sm_103a": (
        (1, 3, 1152, 12288, 1, None),  # 0.3.3: variant
        (1, 7, 1408, 12288, 1, None),  # 0.3.3: variant
        (1, 9, 1152, 12288, 1, None),  # 0.3.3: variant
        (1, 6, 1920, 11776, 1, None),  # 0.3.3: variant
        (1, 5, 1280, 11520, 1, None),  # 0.3.3: variant
        (1, 9, 1280, 7680, 1, None),  # 0.3.3: variant
        (1, 9, 1536, 10240, 1, None),  # 0.3.3: variant
        (1, 7, 1024, 8192, 1, None),  # 0.3.3: variant
        (1, 6, 1792, 5888, 1, None),  # 0.3.3: variant
        (1, 5, 1408, 7936, 1, None),  # 0.3.3: variant
        (1, 7, 1408, 4864, 1, None),  # 0.3.3: variant
        (1, 9, 2048, 8448, 1, None),  # 0.3.3: variant
        (1, 7, 1536, 8192, 1, None),  # 0.3.3: variant
        (1, 9, 1024, 5888, 1, None),  # 0.3.3: variant
        (1, 9, 2048, 12288, 1, None),  # 0.3.3: variant
        (1, 3, 6272, 6144, 1, None),  # 0.3.3: variant
        (1, 9, 1536, 3840, 1, None),  # 0.3.3: variant
        (1, 9, 1152, 3072, 1, None),  # 0.3.3: variant
        (1, 9, 1664, 6400, 1, None),  # 0.3.3: variant
        (1, 7, 2048, 7168, 1, None),  # 0.3.3: variant
        (1, 2, 1280, 12288, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 5, 1280, 5632, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 7, 1024, 4096, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 3, 1024, 4864, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 8, 5760, 3840, 1, None),  # 0.3.3: variant
        (1, 2, 1280, 5120, 2, "bwd_fused"),  # 0.3.7: bwd_fused
        (1, 2, 1280, 7936, 2, "bwd_fused"),  # 0.3.7: bwd_fused
        (1, 6, 1408, 2816, 2, "bwd_fused"),  # 0.3.7: bwd_fused
    ),
    "sm_107a": (
        (1, 4, 1408, 14080, 1, None),  # 0.3.3: variant
        (1, 6, 1024, 11520, 1, None),  # 0.3.3: variant
        (1, 6, 1408, 14080, 1, None),  # 0.3.3: variant
        (1, 9, 1024, 11520, 1, None),  # 0.3.3: variant
        (1, 7, 1408, 8448, 1, None),  # 0.3.3: variant
        (1, 8, 1408, 11520, 1, None),  # 0.3.3: variant
        (1, 9, 1408, 15616, 1, None),  # 0.3.3: variant
        (1, 9, 1408, 6912, 1, None),  # 0.3.3: variant
        (1, 9, 2048, 11776, 1, None),  # 0.3.3: variant
        (1, 11, 5888, 1792, 1, None),  # 0.3.3: variant
        (1, 2, 1280, 11520, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 5, 1408, 10496, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 2, 1920, 12288, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 3, 1408, 11520, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 3, 1024, 11264, 1, "bwd_fused_lpt"),  # 0.3.3: bwd_fused_lpt
        (1, 10, 5504, 2304, 1, None),  # 0.3.3: variant
        (1, 2, 2816, 12288, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 11, 2816, 1792, 1, "bwd_fused"),  # 0.3.3: bwd_fused
        (1, 2, 1664, 8192, 2, "bwd_fused"),  # 0.3.7: bwd_fused
        (1, 2, 2816, 8448, 2, "bwd_fused"),  # 0.3.7: bwd_fused
        (1, 8, 6784, 4096, 2, None),  # 0.3.7: variant
        (1, 9, 5760, 1280, 2, "bwd_fused"),  # 0.3.7: bwd_fused
        (1, 8, 5760, 3840, 2, None),  # 0.3.7: variant
    ),
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_the_point_box_of_a_retimed_call(arch, monkeypatch) -> None:
    """On each architecture each call of ``S_POINT_BOXES[arch]``, as listed, as one batch of ``B * H`` heads and as
    ``B * H`` batches of one head, takes the planes variant of its S from its point box, the one box of
    ``DD_S_REGION[arch]`` that holds it.  Its six neighbours (one head, one query tile or one key pair more or less, as
    one batch and as batches of one head) are outside every point box.  Without the point boxes each call takes its
    route of 0.3.3 (no planes route, and the record ``fused_record`` gives it), and no neighbour changes its route."""
    points = {(S, B * H, B * H, Sq, Sq, Skv, Skv) for B, H, Sq, Skv, S, _ in S_POINT_BOXES[arch]}
    sizes = {(B * H, Sq, Skv) for B, H, Sq, Skv, *_ in S_POINT_BOXES[arch]}
    assert len(points) == len(sizes) == len(S_POINT_BOXES[arch]), arch
    assert points <= set(cake_jit.DD_S_REGION[arch] or ()), arch
    boxed, calls = set(), set()
    for B, H, Sq, Skv, split, _ in S_POINT_BOXES[arch]:
        count = B * H
        assert _boxes_holding(arch, B, H, Sq, Skv) == [(split, count, count, Sq, Sq, Skv, Skv)], (arch, B, H, Sq, Skv)
        for b, h in {(B, H), (1, count), (count, 1)}:
            got = cake_jit.planes_variant(arch, b, h, Sq, Skv, 128, False)
            assert got == (128, False, True, "planes", split, 32), (arch, b, h, Sq, Skv, got)
            boxed.add((b, h, Sq, Skv))
        for dh, dq, dk in ((-1, 0, 0), (1, 0, 0), (0, -128, 0), (0, 128, 0), (0, 0, -256), (0, 0, 256)):
            near, near_sq, near_skv = count + dh, Sq + dq, Skv + dk
            if near < 1 or (near, near_sq, near_skv) in sizes:
                continue
            assert not set(_boxes_holding(arch, 1, near, near_sq, near_skv)) & points, (arch, near, near_sq, near_skv)
            calls |= {(1, near, near_sq, near_skv), (near, 1, near_sq, near_skv)}
    calls |= boxed
    shipped = {call: cake_jit.planes_variant(arch, *call, 128, False) for call in calls}
    cut = tuple(box for box in cake_jit.DD_S_REGION[arch] or () if box not in points)
    monkeypatch.setitem(cake_jit.DD_S_REGION, arch, cut)
    changed = {call for call, got in shipped.items() if cake_jit.planes_variant(arch, *call, 128, False) != got}
    assert changed == boxed, (arch, changed ^ boxed)
    for B, H, Sq, Skv, _, record in S_POINT_BOXES[arch]:
        assert cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False) is None, (arch, B, H, Sq, Skv)
        assert cake_jit.fused_record(arch, B, H, Sq, Skv, 128, False) == record, (arch, B, H, Sq, Skv)


# Calls of the planes route's shape between measured calls, not measured themselves, that a box holds (every lattice
# point of a box is a measured call faster at the box's S): each takes the planes variant of the box's S, and its
# route of 0.2.1 is noted: (B, H, Sq, Skv, S).
S_INSIDE_BOXES: dict[str, tuple[tuple[int, int, int, int, int], ...]] = {
    "sm_100a": (
        (1, 6, 1536, 4096, 1),  # 0.2.1: bwd_fused
        (1, 7, 6144, 1792, 1),  # 0.2.1: variant
        (1, 7, 6144, 2048, 1),  # 0.2.1: variant
    ),
    "sm_103a": (),
    "sm_107a": (
        (1, 4, 1024, 4352, 1),  # 0.2.1: bwd_fused
        (1, 4, 1024, 4608, 1),  # 0.2.1: bwd_fused
        (1, 4, 1024, 4864, 1),  # 0.2.1: bwd_fused
        (1, 4, 1024, 5120, 1),  # 0.2.1: bwd_fused
        (1, 4, 1024, 5376, 1),  # 0.2.1: bwd_fused
        (1, 4, 1024, 5632, 1),  # 0.2.1: bwd_fused
        (1, 4, 1024, 5888, 1),  # 0.2.1: bwd_fused
        (1, 4, 1536, 4352, 1),  # 0.2.1: bwd_fused
        (1, 4, 1536, 4608, 1),  # 0.2.1: bwd_fused
        (1, 4, 1536, 4864, 1),  # 0.2.1: bwd_fused
        (1, 4, 1536, 5120, 1),  # 0.2.1: bwd_fused
        (1, 4, 1536, 5376, 1),  # 0.2.1: bwd_fused
        (1, 4, 1536, 5632, 1),  # 0.2.1: bwd_fused
        (1, 4, 1536, 5888, 1),  # 0.2.1: bwd_fused
        (1, 4, 2048, 4352, 1),  # 0.2.1: bwd_fused
        (1, 4, 2048, 4608, 1),  # 0.2.1: bwd_fused
        (1, 4, 2048, 4864, 1),  # 0.2.1: bwd_fused
        (1, 4, 2048, 5120, 1),  # 0.2.1: bwd_fused
        (1, 4, 2048, 5376, 1),  # 0.2.1: bwd_fused
        (1, 4, 2048, 5632, 1),  # 0.2.1: bwd_fused
        (1, 4, 2048, 5888, 1),  # 0.2.1: bwd_fused
        (1, 4, 3072, 12288, 1),  # 0.2.1: bwd_fused
        (1, 5, 1024, 4352, 1),  # 0.2.1: bwd_fused
        (1, 5, 1024, 4608, 1),  # 0.2.1: bwd_fused
        (1, 5, 1024, 4864, 1),  # 0.2.1: bwd_fused
        (1, 5, 1024, 5120, 1),  # 0.2.1: bwd_fused
        (1, 5, 1024, 5376, 1),  # 0.2.1: bwd_fused
        (1, 5, 1024, 5632, 1),  # 0.2.1: bwd_fused
        (1, 5, 1024, 5888, 1),  # 0.2.1: bwd_fused
        (1, 5, 1536, 4352, 1),  # 0.2.1: bwd_fused
        (1, 5, 1536, 4608, 1),  # 0.2.1: bwd_fused
        (1, 5, 1536, 4864, 1),  # 0.2.1: bwd_fused
        (1, 5, 1536, 5120, 1),  # 0.2.1: bwd_fused
        (1, 5, 1536, 5376, 1),  # 0.2.1: bwd_fused
        (1, 5, 1536, 5632, 1),  # 0.2.1: bwd_fused
        (1, 5, 1536, 5888, 1),  # 0.2.1: bwd_fused
        (1, 5, 2048, 4352, 1),  # 0.2.1: bwd_fused
        (1, 5, 2048, 4608, 1),  # 0.2.1: bwd_fused
        (1, 5, 2048, 4864, 1),  # 0.2.1: bwd_fused
        (1, 5, 2048, 5120, 1),  # 0.2.1: bwd_fused
        (1, 5, 2048, 5376, 1),  # 0.2.1: bwd_fused
        (1, 5, 2048, 5632, 1),  # 0.2.1: bwd_fused
        (1, 5, 2048, 5888, 1),  # 0.2.1: bwd_fused
        (1, 5, 3072, 12288, 1),  # 0.2.1: variant
        (1, 6, 1024, 4352, 1),  # 0.2.1: bwd_fused
        (1, 6, 1024, 4608, 1),  # 0.2.1: bwd_fused
        (1, 6, 1024, 4864, 1),  # 0.2.1: bwd_fused
        (1, 6, 1024, 5120, 1),  # 0.2.1: bwd_fused
        (1, 6, 1024, 5376, 1),  # 0.2.1: bwd_fused
        (1, 6, 1024, 5632, 1),  # 0.2.1: bwd_fused
        (1, 6, 1024, 5888, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 3072, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 4352, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 4608, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 4864, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 5120, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 5376, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 5632, 1),  # 0.2.1: bwd_fused
        (1, 6, 1536, 5888, 1),  # 0.2.1: bwd_fused
        (1, 6, 2048, 4352, 1),  # 0.2.1: bwd_fused
        (1, 6, 2048, 4608, 1),  # 0.2.1: bwd_fused
        (1, 6, 2048, 4864, 1),  # 0.2.1: bwd_fused
        (1, 6, 2048, 5120, 1),  # 0.2.1: bwd_fused
        (1, 6, 2048, 5376, 1),  # 0.2.1: bwd_fused
        (1, 6, 2048, 5632, 1),  # 0.2.1: bwd_fused
        (1, 6, 2048, 5888, 1),  # 0.2.1: bwd_fused
        (1, 8, 12288, 1536, 2),  # 0.2.1: variant
    ),
}


# Calls of the planes route's shape next to the boxes, between and beyond the measured calls, that no box holds (GB300
# ``sm_103a`` 1 x 4 heads at 2048 x 2048 among them): each takes its route of 0.2.1, (B, H, Sq, Skv, S, record) with S
# the planes S that ``planes_split`` gives it (W 32) or None, and record the one-launch record ``fused_record`` gives
# it or None (the route of ``variant``).
S_OUTSIDE_BOXES: dict[str, tuple[tuple[int, int, int, int, int | None, str | None], ...]] = {
    "sm_100a": (
        (1, 1, 1024, 2304, None, "bwd_fused"),
        (1, 1, 1024, 12544, None, "bwd_fused"),
        (1, 2, 1024, 3072, None, "bwd_fused"),
        (1, 2, 1024, 8448, None, "bwd_fused"),
        (1, 2, 4096, 15616, None, None),
        (1, 3, 1024, 4352, None, "bwd_fused"),
        (1, 3, 1024, 12288, None, None),
        (1, 4, 1024, 5120, None, "bwd_fused_lpt"),
        (1, 4, 4096, 5888, None, None),
        (1, 5, 2048, 2560, None, "bwd_fused"),
        (1, 5, 4096, 1280, None, "bwd_fused"),
        (1, 5, 4096, 6144, None, None),
        (1, 5, 6144, 1280, None, "bwd_fused_lpt"),
        (1, 5, 8192, 1280, None, None),
        (1, 6, 6144, 3840, None, None),
        (1, 6, 8192, 3840, 1, None),
        (1, 7, 1024, 2304, None, "bwd_fused"),
        (1, 7, 1024, 4608, None, None),
    ),
    "sm_103a": (
        (1, 2, 1024, 1792, None, "bwd_fused"),
        (1, 2, 1024, 2048, None, "bwd_fused_lpt"),
        (1, 3, 1024, 11520, None, None),
        (1, 3, 6144, 4096, None, "bwd_fused"),
        (1, 3, 8192, 4096, None, "bwd_fused_lpt"),
        (1, 3, 8192, 4352, None, None),
        (1, 4, 2048, 2048, None, "bwd_fused"),
        (1, 6, 4096, 3840, 1, None),
        (1, 7, 4096, 3840, None, None),
    ),
    "sm_107a": (
        (1, 1, 1024, 2304, None, "bwd_fused"),
        (1, 2, 1024, 8448, None, "bwd_fused"),
        (1, 3, 1024, 8448, None, "bwd_fused"),
        (1, 3, 4096, 12288, None, "bwd_fused_lpt"),
        (1, 3, 4096, 12544, None, "bwd_fused"),
        (1, 4, 1024, 14592, None, None),
        (1, 4, 2048, 2304, None, "bwd_fused"),
        (1, 4, 3072, 3072, None, "bwd_fused"),
        (1, 4, 4096, 12544, None, None),
        (1, 5, 1024, 2304, None, "bwd_fused"),
        (1, 5, 6144, 2304, None, "bwd_fused_lpt"),
        (1, 6, 12288, 2304, 1, None),
        (1, 7, 4096, 1280, None, "bwd_fused_lpt"),
        (1, 7, 6144, 1280, None, "bwd_fused"),
        (1, 7, 8192, 1280, None, None),
        (1, 8, 4096, 3840, None, "bwd_fused"),
        (1, 8, 6144, 3840, None, None),
        (1, 10, 2048, 1792, None, "bwd_fused"),
        (1, 10, 6144, 1792, None, None),
    ),
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_the_calls_between_and_next_to_the_boxes(arch) -> None:
    """On each architecture each call of ``S_INSIDE_BOXES[arch]`` takes the planes variant of its S, the S of every
    box of ``DD_S_REGION[arch]`` that holds it.  No box holds a call of ``S_OUTSIDE_BOXES[arch]``, and each takes its
    route of 0.2.1: the planes variant of its S (``planes_split`` gives it), or no planes route and the record
    ``fused_record`` gives it."""
    for B, H, Sq, Skv, split in S_INSIDE_BOXES[arch]:
        assert {box[0] for box in _boxes_holding(arch, B, H, Sq, Skv)} == {split}, (arch, B, H, Sq, Skv)
        got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
        assert got == (128, False, True, "planes", split, 32), (arch, B, H, Sq, Skv, got)
    for B, H, Sq, Skv, split, record in S_OUTSIDE_BOXES[arch]:
        assert not _boxes_holding(arch, B, H, Sq, Skv), (arch, B, H, Sq, Skv)
        got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
        if split is None:
            assert got is None, (arch, B, H, Sq, Skv, got)
            assert cake_jit.fused_record(arch, B, H, Sq, Skv, 128, False) == record, (arch, B, H, Sq, Skv)
        else:
            assert got == (128, False, True, "planes", split, 32) and record is None, (arch, B, H, Sq, Skv, got)
            assert cake_jit.planes_split(arch, B, H, Sq, Skv) == split, (arch, B, H, Sq, Skv)
    assert S_OUTSIDE_BOXES[arch], arch


# Calls that a box held until the release A/B measured them slower than on their route of 0.2.1 in every paired round
# of at least one cell (GB200, ``sm_100a``, and VR200, ``sm_107a``; the first two are calls of the q_split measurement,
# faster there at S 2 and S 1): the boxes leave them out, and each takes its route of 0.2.1, (arch, B, H, Sq, Skv, S,
# record) with S and record as in ``S_OUTSIDE_BOXES``.
S_SLOWER_IN_RELEASE: tuple[tuple[str, int, int, int, int, int | None, str | None], ...] = (
    ("sm_100a", 1, 2, 1024, 1792, None, "bwd_fused"),
    ("sm_107a", 1, 5, 1024, 2048, None, "bwd_fused"),
    ("sm_107a", 1, 4, 2944, 3072, None, "bwd_fused"),
)


@pytest.mark.cpu_only
def test_the_calls_slower_in_the_release_take_their_route_of_0_2_1() -> None:
    """No box of ``DD_S_REGION`` holds a call of ``S_SLOWER_IN_RELEASE``, and each takes its route of 0.2.1: the
    planes variant of its S (``planes_split`` gives it), or no planes route and the record ``fused_record`` gives it."""
    for arch, B, H, Sq, Skv, split, record in S_SLOWER_IN_RELEASE:
        assert not _boxes_holding(arch, B, H, Sq, Skv), (arch, B, H, Sq, Skv)
        got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
        if split is None:
            assert got is None, (arch, B, H, Sq, Skv, got)
            assert cake_jit.fused_record(arch, B, H, Sq, Skv, 128, False) == record, (arch, B, H, Sq, Skv)
        else:
            assert got == (128, False, True, "planes", split, 32) and record is None, (arch, B, H, Sq, Skv, got)
            assert cake_jit.planes_split(arch, B, H, Sq, Skv) == split, (arch, B, H, Sq, Skv)
    assert {arch for arch, *_ in S_SLOWER_IN_RELEASE} == {"sm_100a", "sm_107a"}


# Calls of the q_split measurement on the planes route that a longest-walk-first piece holds too, where the
# longest-walk-first record was faster than the planes route in every paired round, with CUDA graphs and eager: the
# sizes of ``DD_EXCLUDED``, measured as one batch of ``B * H`` heads, each on its longest-walk-first record: (arch, B,
# H, Sq, Skv).
LPT_OVER_PLANES: tuple[tuple[str, int, int, int, int], ...] = (
    ("sm_107a", 1, 3, 8192, 4096),
    ("sm_107a", 1, 4, 8192, 3072),
    ("sm_107a", 1, 8, 4096, 1792),
)


@pytest.mark.cpu_only
def test_the_excluded_calls_take_their_longest_walk_first_record(monkeypatch) -> None:
    """``DD_EXCLUDED`` holds exactly the sizes ``(B * H, Sq, Skv)`` of ``LPT_OVER_PLANES``.  Each call of such a size,
    as one batch of ``B * H`` heads, as ``B * H`` batches of one head and in every other batch split of its heads,
    takes no planes route, and ``fused_record`` gives it ``bwd_fused_lpt``.  With ``DD_EXCLUDED`` None each takes the
    planes variant of ``planes_split`` (its route of 0.2.1), and no other call of the planes lists, of the q_split
    measurement or next to these calls (one head, one query tile or one key pair more or less, as one batch and as
    batches of one head) changes its planes route."""
    assert {(arch, *size) for arch, sizes in cake_jit.DD_EXCLUDED.items() for size in sizes or ()} == {
        (arch, B * H, Sq, Skv) for arch, B, H, Sq, Skv in LPT_OVER_PLANES
    }
    excluded, calls = set(), set()
    for arch, B, H, Sq, Skv in LPT_OVER_PLANES:
        count = B * H
        forms = [(b, count // b) for b in range(1, count + 1) if count % b == 0]
        assert (1, count) in forms and (count, 1) in forms, forms
        for b, h in forms:
            assert cake_jit.planes_variant(arch, b, h, Sq, Skv, 128, False) is None, (arch, b, h, Sq, Skv)
            assert cake_jit.fused_record(arch, b, h, Sq, Skv, 128, False) == "bwd_fused_lpt", (arch, b, h, Sq, Skv)
            excluded.add((arch, b, h, Sq, Skv))
        for dh, dq, dk in ((0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -128, 0), (0, 128, 0), (0, 0, -256), (0, 0, 256)):
            calls.add((arch, 1, count + dh, Sq + dq, Skv + dk))
            calls.add((arch, count + dh, 1, Sq + dq, Skv + dk))
    calls |= excluded
    for arch in ARCHES:
        planes, edges, not_planes = PLANES_CALLS[arch]
        calls |= {(arch, B, H, Sq, Skv) for B, H, Sq, Skv, *_ in planes + edges + S_FASTER[arch] + S_KEEP_PLANES[arch]}
        calls |= {(arch, B, H, Sq, Skv) for B, H, Sq, Skv, *_ in not_planes + S_KEEP_OTHER[arch]}
    shipped = {call: cake_jit.planes_variant(*call, 128, False) for call in calls}
    for arch in ARCHES:
        monkeypatch.setitem(cake_jit.DD_EXCLUDED, arch, None)
    changed = {call for call, got in shipped.items() if cake_jit.planes_variant(*call, 128, False) != got}
    assert changed == excluded, changed
    for arch, B, H, Sq, Skv in excluded:
        split = cake_jit.planes_split(arch, B, H, Sq, Skv)
        got = cake_jit.planes_variant(arch, B, H, Sq, Skv, 128, False)
        assert got == (128, False, True, "planes", split, 32), (arch, B, H, Sq, Skv, got)


def _meta_backward(monkeypatch, arch: str, B: int, H: int, Sq: int, Skv: int) -> tuple:
    """The backward of a head-dimension 128 call without the mask of these sizes on ``arch``, with meta tensors for the
    operands (no device): the operand checks give the sizes and the scale ``128 ** -0.5``, ``device_arch`` gives
    ``arch`` and ``_uninitialized`` makes meta tensors.  The caller patches what the call launches."""
    monkeypatch.setattr(cake_backend, "_accepted", lambda *args: (B, H, Sq, Skv, 128, 128**-0.5))
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: arch)
    monkeypatch.setattr(
        cake_backend, "_uninitialized", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device="meta")
    )
    q = torch.empty(B, Sq, H, 128, dtype=torch.bfloat16, device="meta")
    k = torch.empty(B, Skv, H, 128, dtype=torch.bfloat16, device="meta")
    lse = torch.empty(B, H, Sq, dtype=torch.float32, device="meta")
    return cake_backend.cake_fmha_det_train_backward(q, k, k, q, lse, q)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_the_backward_takes_the_planes_route_first(arch, monkeypatch) -> None:
    """On each architecture the backward gives each measured call of its planes list (``SM100A_PLANES``,
    ``SM103A_PLANES``, ``SM107A_PLANES``; without the boxes of ``DD_S_REGION`` and the sizes of ``DD_EXCLUDED``) and
    of ``S_FASTER[arch]`` (with them) to ``run`` of the host sequence of its planes variant, with the nine tensors, the
    scale and the FP32 ``scale * log2(e)``, before it reads the one-launch route: also the calls that ``fused_record``
    gives a one-launch record (``bwd_fused`` and ``bwd_fused_lpt`` among them).  It neither reads ``fused_record`` nor
    launches a one-launch kernel, and it never reads the SM count: with ``device_sms`` reading 148, 152 and 212 the
    plan is the same.  Meta tensors stand for the operands."""
    planes = [(call, None, None) for call in PLANES_CALLS[arch][0]]
    planes += [(call, cake_jit.DD_S_REGION[arch], cake_jit.DD_EXCLUDED[arch]) for call in S_FASTER[arch]]
    fused = {cake_jit.fused_record(arch, B, H, Sq, Skv, 128, False) for (B, H, Sq, Skv, _, _), *_ in planes}
    assert {"bwd_fused", "bwd_fused_lpt"} <= fused, (arch, fused)
    read, looked, runs = [], [], []
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: read.append(("fused_record", args)))
    monkeypatch.setattr(
        cake_backend, "launch_bwd_fused", lambda *args, **kwargs: read.append(("launch_bwd_fused", args))
    )

    def sequence(variant, target):
        looked.append((variant, target))
        return None, lambda *args: runs.append(args) or True, lambda *args: read.append(("run_with_workspace", args))

    monkeypatch.setattr(cake_backend, "_sequence", sequence)
    scale = 128**-0.5
    scalars = (scale, cake_backend._fp32(scale * cake_backend.LOG2_E))
    for (B, H, Sq, Skv, split, width), boxes, excluded in planes:
        monkeypatch.setitem(cake_jit.DD_S_REGION, arch, boxes)
        monkeypatch.setitem(cake_jit.DD_EXCLUDED, arch, excluded)
        plans = []
        for sms in SM_COUNTS:
            monkeypatch.setattr(cake_backend, "device_sms", lambda index, sms=sms: read.append(("device_sms", sms)))
            looked.clear()
            runs.clear()
            dq, dk, dv = _meta_backward(monkeypatch, arch, B, H, Sq, Skv)
            assert len(runs) == 1 and len(runs[0]) == 11, (arch, B, H, Sq, Skv, len(runs))
            assert runs[0][6] is dq and runs[0][7] is dk and runs[0][8] is dv and runs[0][9:] == scalars
            plans.append(tuple(looked))
        want = (((128, False, True, "planes", split, width), arch),)
        assert plans == [want] * len(SM_COUNTS), (arch, B, H, Sq, Skv, plans)
    assert read == [], read


@pytest.mark.cpu_only
@pytest.mark.parametrize("variant", PLANES_VARIANTS, ids=[f"S{key[4]}-W{key[5]}" for key in PLANES_VARIANTS])
def test_the_planes_workspace_the_backward_allocates(variant, monkeypatch) -> None:
    """When ``run`` returns False (no environment allocator) or raises ``MemoryError``, the backward calls
    ``run_with_workspace`` once, with the planes workspace between the nine tensors and the two scalars: ``lse_log2``
    and ``dpsum`` FP32 ``[B*H, Sq]``, ``dq_part`` FP32 ``[Skv / 256, B*H*Sq*D]`` (``2 * B * H * Sq * Skv`` bytes),
    ``dq_arrive`` int32 ``[16 * B * H * Sq / 128]`` and, with ``q_split`` S above 1, ``dk_part`` and ``dv_part`` FP32
    ``[B * S, Skv, H, D]``.  A planes variant without a host sequence is a ``RuntimeError``: its records have no
    stage-launcher path."""
    split = variant[4]
    B, H, Sq, Skv = (2, 3, 128, 512) if variant[5] == 16 else (2, 3, 1024, 512)
    monkeypatch.setattr(cake_jit, "planes_variant", lambda *args: variant)
    want = [
        ((B * H, Sq), torch.float32),
        ((B * H, Sq), torch.float32),
        ((Skv // 256, B * H * Sq * 128), torch.float32),
        ((16 * B * H * (Sq // 128),), torch.int32),
    ]
    if split > 1:
        want += [((B * split, Skv, H, 128), torch.float32)] * 2
    scale = 128**-0.5
    scalars = (scale, cake_backend._fp32(scale * cake_backend.LOG2_E))

    def out_of_memory(*args):
        raise MemoryError

    for run in (lambda *args: False, out_of_memory):
        calls = []
        monkeypatch.setattr(
            cake_backend, "_sequence", lambda key, arch, run=run: (None, run, lambda *args: calls.append(args))
        )
        dq, dk, dv = _meta_backward(monkeypatch, "sm_103a", B, H, Sq, Skv)
        assert len(calls) == 1, len(calls)
        args = calls[0]
        assert args[6] is dq and args[7] is dk and args[8] is dv and args[-2:] == scalars
        workspace = args[9:-2]
        assert [(tuple(t.shape), t.dtype) for t in workspace] == want, workspace
        assert workspace[2].numel() * 4 == 2 * B * H * Sq * Skv
    monkeypatch.setattr(cake_backend, "_sequence", lambda key, arch: None)
    with pytest.raises(RuntimeError, match="host sequence"):
        _meta_backward(monkeypatch, "sm_103a", B, H, Sq, Skv)


# The sizes of ``DD_WIDE``, measured on VR200 (``sm_107a``) as one batch of ``B * H`` heads: each was faster at its S
# than on its route of 0.2.2 (the pair route) in every paired round, with CUDA graphs and eager, and not slower than
# the fastest cuDNN plan in any round, and takes the planes variant of that S although its dq_part, 1 GiB, is above
# ``DD_WORKSPACE_CAP``: (B, H, Sq, Skv, S, W).
WIDE_CALLS: tuple[tuple[str, int, int, int, int, int, int], ...] = (
    ("sm_100a", 1, 4, 16384, 8192, 1, 32),
    ("sm_100a", 1, 2, 16384, 16384, 1, 32),
    ("sm_103a", 1, 4, 16384, 8192, 1, 32),
    ("sm_103a", 1, 2, 16384, 16384, 1, 32),
    ("sm_107a", 1, 8, 32768, 2048, 4, 32),
    ("sm_107a", 1, 4, 16384, 8192, 2, 32),
    ("sm_107a", 1, 2, 16384, 16384, 2, 32),
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
def test_the_wide_calls_take_the_planes_route_above_the_cap(arch, monkeypatch) -> None:
    """``DD_WIDE`` holds exactly the sizes ``(B * H, Sq, Skv)`` of ``WIDE_CALLS`` per architecture."""
    assert cake_jit.DD_WIDE == SHIPPED_DD_WIDE
    listed = {(each, *size): split for each, sizes in cake_jit.DD_WIDE.items() for size, split in (sizes or {}).items()}
    assert listed == {(each, B * H, Sq, Skv): split for each, B, H, Sq, Skv, split, _ in WIDE_CALLS}, listed
    arch_wide = {(B * H, Sq, Skv): (split, width) for each, B, H, Sq, Skv, split, width in WIDE_CALLS if each == arch}
    wide, calls = {}, set()
    for _, B, H, Sq, Skv, _, _ in WIDE_CALLS:
        count = B * H
        assert 2 * count * Sq * Skv == 2**30 > cake_jit.DD_WORKSPACE_CAP, (count, Sq, Skv)
        forms = [(b, count // b) for b in range(1, count + 1) if count % b == 0]
        assert (1, count) in forms and (count, 1) in forms, forms
        for b, h in forms:
            got = cake_jit.planes_variant(arch, b, h, Sq, Skv, 128, False)
            want = (128, False, True, "planes", *arch_wide[(count, Sq, Skv)]) if (count, Sq, Skv) in arch_wide else None
            assert got == want, (arch, b, h, Sq, Skv, got)
            assert cake_jit.planes_variant(arch, b, h, Sq, Skv, 64, False) is None, (arch, b, h, Sq, Skv)
            assert cake_jit.planes_variant(arch, b, h, Sq, Skv, 128, True) is None, (arch, b, h, Sq, Skv)
            if want is not None:
                wide[(arch, b, h, Sq, Skv)] = want
            calls.add((arch, b, h, Sq, Skv))
        for dh, dq, dk in ((-1, 0, 0), (1, 0, 0), (0, -128, 0), (0, 128, 0), (0, 0, -256), (0, 0, 256)):
            calls.add((arch, 1, count + dh, Sq + dq, Skv + dk))
            calls.add((arch, count + dh, 1, Sq + dq, Skv + dk))
    planes, edges, not_planes = PLANES_CALLS[arch]
    calls |= {(arch, B, H, Sq, Skv) for B, H, Sq, Skv, *_ in planes + edges + S_FASTER[arch] + S_KEEP_PLANES[arch]}
    calls |= {(arch, B, H, Sq, Skv) for B, H, Sq, Skv, *_ in not_planes + S_KEEP_OTHER[arch]}
    shipped = {call: cake_jit.planes_variant(*call, 128, False) for call in calls}
    for each in ARCHES:
        monkeypatch.setitem(cake_jit.DD_WIDE, each, None)
    changed = {call: got for call, got in shipped.items() if cake_jit.planes_variant(*call, 128, False) != got}
    assert changed == wide, changed
    for call in wide:
        assert cake_jit.planes_variant(*call, 128, False) is None, call


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "B", "H", "Sq", "Skv", "split", "width"), WIDE_CALLS)
def test_the_wide_calls_take_no_other_route_when_an_allocation_fails(
    arch, B, H, Sq, Skv, split, width, monkeypatch
) -> None:
    """The backward of each call of ``WIDE_CALLS`` looks up the host sequence of its planes variant only
    and, when ``run`` returns False (no environment allocator) or raises ``MemoryError``, calls ``run_with_workspace``
    once with the planes workspace of its S: 1 GiB of ``dq_part`` and the dK and dV partials ``[B * S, Skv, H, D]``.
    It never reads ``fused_record``, the SM count or another route: the route does not depend on free memory."""
    key = (128, False, True, "planes", split, width)
    read = []
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: read.append(("fused_record", args)))
    monkeypatch.setattr(cake_jit, "variant", lambda *args, **kwargs: read.append(("variant", args)))
    monkeypatch.setattr(cake_backend, "device_sms", lambda index: read.append(("device_sms", index)))

    def out_of_memory(*args):
        raise MemoryError

    for run in (lambda *args: False, out_of_memory):
        looked, calls = [], []

        def sequence(variant, target, run=run, looked=looked, calls=calls):
            looked.append((variant, target))
            return None, run, lambda *args: calls.append(args)

        monkeypatch.setattr(cake_backend, "_sequence", sequence)
        dq, dk, dv = _meta_backward(monkeypatch, arch, B, H, Sq, Skv)
        assert looked == [(key, arch)] and len(calls) == 1, (looked, len(calls))
        workspace = calls[0][9:-2]
        assert calls[0][6] is dq and calls[0][7] is dk and calls[0][8] is dv
        assert [(tuple(t.shape), t.dtype) for t in workspace[2:]] == [
            ((Skv // 256, B * H * Sq * 128), torch.float32),
            ((16 * B * H * (Sq // 128),), torch.int32),
            *[((B * split, Skv, H, 128), torch.float32)] * (2 if split > 1 else 0),
        ], workspace
        assert workspace[2].numel() * 4 == 2**30
    assert read == [], read


# The causal calls of the ``dkv_fp32`` route tests (``Sq == Skv == S``): one head pair of 256 queries and keys; 40,
# 64, 256 and 1024 (head, batch) pairs of 1024; 16 pairs of 4096.  The test checks which routes and release forms they
# reach on each architecture at the SM count of its measuring device.
DKV_F32_CASES = (
    Case(1, 2, 256),
    Case(1, 40, 1024),
    Case(1, 64, 1024),
    Case(8, 32, 1024),
    Case(8, 128, 1024),
    Case(2, 8, 4096),
)
MEASURED_SMS = {"sm_100a": GB200_SMS, "sm_103a": GB300_SMS, "sm_107a": VR200_SMS}


def _dkv_fp32_meta_backward(monkeypatch, arch: str, D: int, case: Case) -> tuple:
    """The ``dkv_fp32=True`` causal backward of ``case`` (``Sq == Skv == case.S``) at head dimension ``D`` on ``arch``,
    with meta tensors for the operands (no device): the operand checks give the sizes and the scale ``D ** -0.5``,
    ``device_arch`` gives ``arch`` and ``device_sms`` the SM count of its measuring device; the outputs and the
    workspace come from ``torch.empty`` on the operands' meta device.  The caller patches what the call launches."""
    B, H, S = case.B, case.H, case.S
    monkeypatch.setattr(cake_backend, "_accepted", lambda *args: (B, H, S, S, D, D**-0.5))
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: arch)
    monkeypatch.setattr(cake_backend, "device_sms", lambda index: MEASURED_SMS[arch])
    q = torch.empty(B, S, H, D, dtype=torch.bfloat16, device="meta")
    lse = torch.empty(B, H, S, dtype=torch.float32, device="meta")
    return cake_backend.cake_fmha_det_train_backward(q, q, q, q, lse, q, causal=True, dkv_fp32=True)


def _recorded_stages(monkeypatch) -> list:
    """Patch the stage launchers, ``launch_bwd_fused``, ``_sequence``, ``fused_record`` and ``planes_variant``: each
    call of one appends ``(function, record or arguments, keywords)`` to the returned list and launches nothing."""
    calls = []
    for name in ("launch_bwd_pre", "launch_bwd_main", "launch_bwd_post", "launch_bwd_fused"):
        monkeypatch.setattr(cake_backend, name, lambda record, name=name, **kw: calls.append((name, record, kw)))
    monkeypatch.setattr(cake_backend, "_sequence", lambda *key: calls.append(("_sequence", key, {})))
    for name in ("fused_record", "planes_variant"):
        monkeypatch.setattr(cake_jit, name, lambda *args, name=name: calls.append((name, args, {})))
    return calls


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("D", HEAD_DIMS, ids=[f"d{D}" for D in HEAD_DIMS])
def test_dkv_fp32_launches_the_fp32_main_build_of_its_variant(D, arch, monkeypatch) -> None:
    """A causal ``dkv_fp32=True`` call (meta operands, no device) launches through the stage launchers, in order, the
    preprocess, the FP32 dK / dV build ``DKV_F32_OF[main]`` and the postprocess of the variant ``variant`` gives it at
    the device's SM count, and nothing else: it reads no ``planes_variant`` and no ``fused_record`` (also for a call
    inside the one-launch region), launches no one-launch record and looks up no host sequence.  The main stage writes
    the returned FP32 ``dk`` and ``dv`` (``[B, S, H, D]``) and the postprocess the returned BF16 ``dq``, over the
    buffers of the stage-launcher workspace, from ``torch.empty`` (``_dkv_fp32_workspace``).  On each architecture
    and head dimension the calls of ``DKV_F32_CASES`` include one inside the one-launch region, one on the 1-CTA
    route's immediate form, one on its delayed form where the release band is finite, and, at head dimension 128, one
    on the pair route."""
    fused_record = cake_jit.fused_record
    calls = _recorded_stages(monkeypatch)
    fp32, int32 = torch.float32, torch.int32
    reached = set()
    for case in DKV_F32_CASES:
        B, H, S = case.B, case.H, case.S
        sms = MEASURED_SMS[arch]
        variant = cake_jit.variant(D, True, batch=B, heads=H, seqlen_q=S, seqlen_kv=S, arch=arch, sms=sms)
        if fused_record(arch, B, H, S, S, D, True) is not None:
            reached.add("one-launch region")
        reached.add("pair" if variant[2] else "delayed" if "delayed" in variant else "one_cta")
        pre, main, post = cake_jit.RECORD_OF[variant]
        calls.clear()
        dq, dk, dv = _dkv_fp32_meta_backward(monkeypatch, arch, D, case)
        launched = [(name, record) for name, record, _ in calls]
        want = [("launch_bwd_pre", pre), ("launch_bwd_main", DKV_F32_OF[main]), ("launch_bwd_post", post)]
        assert launched == want, (case, variant, launched)
        (_, _, pre_kw), (_, _, main_kw), (_, _, post_kw) = calls
        assert (dq.dtype, tuple(dq.shape), dq.is_contiguous()) == (torch.bfloat16, (B, S, H, D), True), case
        for t in (dk, dv):
            assert (t.dtype, tuple(t.shape), t.is_contiguous()) == (fp32, (B, S, H, D), True), case
        assert main_kw["dk"] is dk and main_kw["dv"] is dv and post_kw["dq"] is dq, case
        assert main_kw["softmax_scale"] == post_kw["softmax_scale"] == D**-0.5, case
        names = ("lse_log2", "dpsum", "dq_accum", "dq_turn", "dq_ticket")
        buffers = [(tuple(pre_kw[n].shape), pre_kw[n].dtype) for n in names]
        turn, ticket = (cake_backend.turn_words(B, H, S),), (cake_jit.TICKET_WORDS,)
        sizes = [(B * H, S), (B * H, S), (B * H * S * D,), turn, ticket]
        assert buffers == list(zip(sizes, (fp32, fp32, fp32, int32, int32))), case
        assert all(main_kw[n] is pre_kw[n] for n in names), case
        assert post_kw["dq_accum"] is pre_kw["dq_accum"], case
    want = {"one-launch region", "one_cta"} | ({"pair"} if D == 128 and cake_jit.PAIR_REGIONS[arch][True] else set())
    if not math.isinf(cake_jit.release_band(arch, D, True)[0]):
        want.add("delayed")
    assert reached == want, reached


@pytest.mark.cpu_only
def test_dkv_fp32_with_an_empty_batch_launches_nothing(monkeypatch) -> None:
    """``B == 0`` with ``dkv_fp32=True``: an empty BF16 ``dq`` and empty FP32 ``dk`` and ``dv`` of the operands'
    shapes, and no launch and no lookup (meta operands, no device)."""
    calls = _recorded_stages(monkeypatch)
    dq, dk, dv = _dkv_fp32_meta_backward(monkeypatch, "sm_103a", 128, Case(0, 2, 256))
    assert calls == [], calls
    assert (dq.dtype, tuple(dq.shape)) == (torch.bfloat16, (0, 256, 2, 128))
    assert [(t.dtype, tuple(t.shape)) for t in (dk, dv)] == [(torch.float32, (0, 256, 2, 128))] * 2


@pytest.mark.cpu_only
def test_dkv_fp32_without_an_fp32_build_is_a_runtime_error(monkeypatch) -> None:
    """A causal variant whose main record has no ``DKV_F32_OF`` entry is a ``RuntimeError`` naming the variant and the
    record, before any launch: no BF16 fallback (meta operands, no device)."""
    calls = _recorded_stages(monkeypatch)
    monkeypatch.setattr(cake_jit, "DKV_F32_OF", {})
    variant = cake_jit.variant(
        128, True, batch=8, heads=32, seqlen_q=1024, seqlen_kv=1024, arch="sm_103a", sms=MEASURED_SMS["sm_103a"]
    )
    with pytest.raises(RuntimeError) as info:
        _dkv_fp32_meta_backward(monkeypatch, "sm_103a", 128, Case(8, 32, 1024))
    assert str(variant) in str(info.value) and cake_jit.RECORD_OF[variant][1] in str(info.value), info.value
    assert calls == [], calls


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
    monkeypatch.setattr(cake_jit, "SCOUT_ARCHES", ())  # the turn scout aside (test_the_turn_scout_rule)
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


def _scout_calls():
    """Calls on both sides of ``SCOUT_LEAST_KV`` (2048 keys) and of the release bands and pair regions of each
    architecture: (B, H, S), ``Sq == Skv == S``."""
    for B, H in ((1, 1), (1, 2), (2, 3), (1, 32), (8, 32), (4, 128)):
        for S in (1792, 1920, 2048, 2176, 3840, 4096, 8192, 16384):
            yield B, H, S


@pytest.mark.cpu_only
def test_the_turn_scout_rule(monkeypatch) -> None:
    """On ``SCOUT_ARCHES`` (``sm_100a``, ``sm_103a`` and ``sm_107a``) a causal call on the 1-CTA route with at
    least ``SCOUT_LEAST_KV`` keys (16 key blocks) takes the turn-scout form of its variant: its key gains ``"scout"``
    and keeps its head dimension and release form.  A call with fewer keys, a call without the mask and a call on the
    pair route keep the key they take without the scout.  The calls lie on both sides of ``SCOUT_LEAST_KV`` and of
    the release bands and pair regions of each architecture, at the SM counts of GB200, GB300 and VR200.  The rule
    reads the SM count only through the release form; both head dimensions reach the scout form on each
    architecture, in both release forms where the architecture has a release band (``sm_107a`` at head dimension 128
    has none: the immediate form only)."""
    assert cake_jit.SCOUT_ARCHES == ARCHES == ("sm_100a", "sm_103a", "sm_107a")
    assert cake_jit.SCOUT_LEAST_KV == 16 * cake_jit.BLOCK == 2048
    calls = [
        (arch, sms, D, causal, B, H, S)
        for arch in ARCHES
        for sms in (148, GB300_SMS, VR200_SMS)
        for D in HEAD_DIMS
        for causal in (False, True)
        for B, H, S in _scout_calls()
    ]

    def keys() -> list:
        return [
            cake_jit.variant(D, causal, batch=B, heads=H, seqlen_q=S, seqlen_kv=S, arch=arch, sms=sms)
            for arch, sms, D, causal, B, H, S in calls
        ]

    shipped = keys()
    monkeypatch.setattr(cake_jit, "SCOUT_ARCHES", ())
    without = keys()
    reached = set()
    for call, got, twin in zip(calls, shipped, without, strict=True):
        arch, _, D, causal, _, _, S = call
        assert "scout" not in twin and twin in cake_jit.RECORD_OF, (call, twin)
        scout = causal and not twin[2] and S >= 2048
        assert got == ((*twin, "scout") if scout else twin), (call, got, twin)
        assert got in cake_jit.RECORD_OF, (call, got)
        if scout:
            reached.add((arch, D, "delayed" in got))
    want = {
        (arch, D, delayed)
        for arch in ARCHES
        for D in HEAD_DIMS
        for delayed in (False, True)
        if not delayed or math.isfinite(cake_jit.release_band(arch, D, True)[0])
    }
    assert ("sm_107a", 128, True) not in want  # no release band there: the immediate form only
    assert reached == want


# (architecture, head dim, causal, least, most, SM count of the measuring device, main-grid CTA counts that take the
# delayed form, counts that take the immediate form): one CTA on each side of ``least`` and of ``most`` waves.
RELEASE_PINS: tuple[tuple[str, int, bool, float, float | None, int, tuple[int, ...], tuple[int, ...]], ...] = (
    ("sm_100a", 128, False, 3, 855.579, GB200_SMS, (457, 130048), (456, 130049)),
    ("sm_100a", 128, True, 8, 855.579, GB200_SMS, (1217, 130048), (1216, 130049)),
    ("sm_100a", 64, False, 4, 862.316, GB200_SMS, (609, 131072), (608, 131073)),
    ("sm_100a", 64, True, 8, 862.316, GB200_SMS, (1217, 131072), (1216, 131073)),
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
    CTA on each side of its ``least`` and ``most`` waves on the SM count of the measuring device: the measured
    ``sm_100a`` (GB200, 152 SMs), ``sm_103a`` (GB300, 152 SMs) and ``sm_107a`` (VR200, 212 SMs) bands end at the
    largest measured grid, 131072 CTAs or fewer; ``sm_107a`` head dim 128 has no band (the immediate form only)."""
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
        # the immediate form; the causal call takes its turn scout (6784 keys, at least SCOUT_LEAST_KV)
        assert key == ((128, True, False, "scout") if causal else (128, False, False)), (causal, key)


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
    # causal 1-CTA calls of 16 and 18 key blocks: the turn scout's route on SCOUT_ARCHES
    pytest.param(128, True, False, Case(1, 2, 2048), id="d128_causal-S2048"),
    pytest.param(64, True, False, Case(2, 3, 2304), id="d64_causal-S2304"),
]


def _route(monkeypatch, pair: bool | None) -> None:
    """Pin the route of a bit test, the planes route turned off: the one-launch route (``pair`` None: every call fused
    where ``FUSED_OF`` has a record), else no one-launch or one-key-block route and the pair or 1-CTA route."""
    monkeypatch.setattr(cake_jit, "planes_variant", lambda *args: None)
    if pair is None:
        monkeypatch.setattr(
            cake_jit, "fused_record", lambda arch, B, H, Sq, Skv, D, causal: cake_jit.FUSED_OF[(D, causal)]
        )
        return
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: None)
    monkeypatch.setattr(cake_jit, "direct_record", lambda *args: None)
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


# The fresh interpreter of the second-process and wide-call tests: it pins the route as ``_route`` does (no planes or
# one-launch or one-key-block route; every call in a pair region, or none), makes the inputs of CASE at head dimension D
# with SEED, runs the backward RUNS times and prints the digests of each run's ``dq``, ``dk`` and ``dv`` as JSON.
_FRESH = """\
import hashlib, json, torch
from tests.cake.test_helpers.cake_package import cake_package
from tests.cake.test_helpers.cake_fmha_naive import Case, make_inputs
jit = cake_package("cake.cake_fmha_det_train", "cake_jit")
be = cake_package("cake.cake_fmha_det_train", "cake_backend")
jit.planes_variant = lambda *args: None
jit.fused_record = lambda *args: None
jit.direct_record = lambda *args: None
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
    call on that variant's route with the planes, one-launch and one-key-block routes turned off."""
    _pin_route(monkeypatch, pair)
    monkeypatch.setattr(cake_jit, "planes_variant", lambda *args: None)
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: None)
    monkeypatch.setattr(cake_jit, "direct_record", lambda *args: None)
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


# Calls on the shipped route (``fused_record`` and ``variant`` unpatched) and the record each takes on the architecture
# of its measurement: on ``sm_103a`` three head-dimension 64 calls without the mask outside the one-launch region,
# inside the ``FUSED_LPT_BEYOND`` piece (616 CTAs, and the measured calls of the piece with the most CTAs and with the
# longest keys), and one call inside a ``FUSED_LPT_REGION`` piece per record; on ``sm_100a`` and ``sm_107a``, per
# record, the smallest measured call that a piece holds.  On the other architectures each call takes the route of
# their tables.  (D, causal, case, record, architecture of the measurement).
SHIPPED_PARAMS = [
    pytest.param(64, False, Case(1, 8, 128, 9728), "bwd_fused_hd64_k3v2_lpt", "sm_103a", id="d64-outside-616ctas"),
    pytest.param(64, False, Case(1, 32, 128, 4096), "bwd_fused_hd64_k3v2_lpt", "sm_103a", id="d64-outside-1056ctas"),
    pytest.param(64, False, Case(1, 8, 128, 16384), "bwd_fused_hd64_k3v2_lpt", "sm_103a", id="d64-outside-Skv16384"),
    pytest.param(128, False, Case(1, 43, 768, 128), "bwd_fused_lpt", "sm_103a", id="d128-lpt-301ctas"),
    pytest.param(64, False, Case(1, 19, 256, 768), "bwd_fused_hd64_k3v2_lpt", "sm_103a", id="d64-lpt-152ctas"),
    pytest.param(128, True, Case(1, 16, 1024), "bwd_fused_causal_lpt", "sm_103a", id="d128_causal-lpt-256ctas"),
    pytest.param(64, True, Case(1, 24, 1024), "bwd_fused_hd64_causal_lpt", "sm_103a", id="d64_causal-lpt-384ctas"),
    pytest.param(64, False, Case(1, 4, 128, 8192), "bwd_fused_hd64_k3v2_lpt", "sm_100a", id="gb200-d64-out-260ctas"),
    pytest.param(128, False, Case(1, 16, 1024, 256), "bwd_fused_lpt", "sm_100a", id="gb200-d128-160ctas"),
    pytest.param(128, True, Case(1, 32, 512), "bwd_fused_causal_lpt", "sm_100a", id="gb200-d128_causal-256ctas"),
    pytest.param(64, True, Case(1, 8, 2048), "bwd_fused_hd64_causal_lpt", "sm_100a", id="gb200-d64_causal-256ctas"),
    pytest.param(64, False, Case(1, 8, 128, 13568), "bwd_fused_hd64_k3v2_lpt", "sm_107a", id="vr200-d64-out-856ctas"),
    pytest.param(128, False, Case(1, 16, 256, 2048), "bwd_fused_lpt", "sm_107a", id="vr200-d128-288ctas"),
    pytest.param(128, True, Case(1, 6, 3072), "bwd_fused_causal_lpt", "sm_107a", id="vr200-d128_causal-288ctas"),
    pytest.param(64, True, Case(1, 3, 4096), "bwd_fused_hd64_causal_lpt", "sm_107a", id="vr200-d64_causal-192ctas"),
]
# For the SM-count test: a call outside the one-launch region inside a ``FUSED_LPT_BEYOND`` piece of each
# architecture and a call inside a ``FUSED_LPT_REGION`` piece.
SM_COUNT_IDS = ("d64-outside-616ctas", "d128-lpt-301ctas", "gb200-d64-out-260ctas", "vr200-d64-out-856ctas")
SM_COUNT_PARAMS = [param for param in SHIPPED_PARAMS if param.id in SM_COUNT_IDS]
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


@pytest.mark.parametrize(("D", "causal", "case", "record", "measured"), SHIPPED_PARAMS)
def test_the_shipped_route_matches_the_reference(
    D, causal, case, record, measured, device, monkeypatch, record_property
) -> None:
    """On the shipped route ``dq``, ``dk`` and ``dv`` hold the contract and meet the naive BF16 tier, and the call
    takes the one-launch record ``fused_record`` gives it on the device's architecture (``record`` on ``measured``, the
    architecture of its measurement), or none."""
    assert cake_jit.fused_record(measured, case.B, case.H, case.S, case.kv, D, causal) == record
    arch = cake_backend.device_arch(device.index)
    want = cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, D, causal)
    launches = _recorded_launches(monkeypatch)

    def draw(seed: int):
        x = make_inputs(case, D, causal=causal, seed=seed, device=device)
        dq, dk, dv = _call(x, causal)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)
    assert set(launches) == ({want} if want is not None else set()), (arch, want, launches)


@pytest.mark.parametrize(("D", "causal", "case", "record", "measured"), SHIPPED_PARAMS)
def test_the_bits_of_the_shipped_route_repeat_run_to_run(D, causal, case, record, measured, device) -> None:
    """Twenty calls on the shipped route give the same bits of ``dq``, ``dk`` and ``dv``, every element finite."""
    assert cake_jit.fused_record(measured, case.B, case.H, case.S, case.kv, D, causal) == record
    x = make_inputs(case, D, causal=causal, seed=11, device=device)
    first = _call(x, causal)
    assert_backward_contract("first", x, dict(zip(("dq", "dk", "dv"), first, strict=True)))
    first = _bits(first)
    for i in range(REPEATS):
        _same_bits(first, _bits(_call(x, causal)), f"call {i + 2}")


@pytest.mark.parametrize(("D", "causal", "case", "record", "measured"), SM_COUNT_PARAMS)
def test_the_plan_and_bits_do_not_depend_on_the_sm_count(
    D, causal, case, record, measured, device, monkeypatch
) -> None:
    """With ``device_sms`` reading each of ``SM_COUNTS``, a call outside the one-launch region inside the
    ``FUSED_LPT_BEYOND`` piece of each architecture and a call inside a ``FUSED_LPT_REGION`` piece launch the same
    one-launch records.  A call that takes a one-launch record on the device's architecture (on ``measured``, the
    architecture of its measurement, the one launch of ``record``) takes the same plan (the records launched and
    the ``variant`` keys read) and gives the same bits at every SM count.  On the 1-CTA route the release form
    follows the waves of the SM count by design: each key read is the ``delayed_release`` decision at that SM
    count.  The bits are the same at every SM count: the delayed and the immediate forms add in the same order."""
    arch = cake_backend.device_arch(device.index)
    one_launch = cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, D, causal) is not None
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
    assert all(launched == plans[0][0] for launched, _ in plans), (arch, plans)
    if one_launch:
        assert all(plan == plans[0] for plan in plans), (arch, plans)
    else:
        for sms, (_, got) in zip(SM_COUNTS, plans, strict=True):
            delayed = (D, causal) in cake_jit.DELAYED and cake_jit.delayed_release(
                arch, D, causal, case.B, case.H, case.kv, sms
            )
            want = (D, causal, False, "delayed") if delayed else (D, causal, False)
            assert got and all(key == want for key in got), (arch, sms, got, want)
    if arch == measured:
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
    # 8192 main CTAs: the causal head-dim-64 delayed form on every architecture (above 8 x 148 or 8 x 152, 8 x 152
    # and 32 x 212 CTAs)
    pytest.param(64, True, False, Case(8, 128, 1024), id="d64_causal-BH1024"),
]


@pytest.mark.parametrize(("D", "causal", "pair", "case"), DEADLOCK_PARAMS)
def test_calls_wider_than_the_gpu_finish(D, causal, pair, case, device) -> None:
    """A call whose grid holds more CTAs than the GPU keeps resident finishes, twice with the same bits, in a fresh
    interpreter bounded by a timeout (a turn wait that never ends fails the item, not the session)."""
    first, second = _fresh(D, causal, pair, case, seed=41, runs=2, timeout=900)
    assert first == second


# ----------------------------------------------------------------------------------------------------------------
# The planes route on a device

# Calls forced onto each planes variant (``planes_variant`` patched to give it): (q_split S, fold slice width W, case).
# In the first call of each variant the keys form one pair (Skv / 256 = 1) and, with S above 1, the query tiles do not
# divide evenly into the S ranges; the second call has two batches of three heads.  The 16-column slices fold one
# query tile.
PLANES_CASES = (
    (1, 32, Case(1, 1, 256, 256)),
    (1, 32, Case(2, 3, 512, 1024)),
    (1, 16, Case(1, 4, 128, 256)),
    (1, 16, Case(2, 3, 128, 1024)),
    (2, 32, Case(1, 1, 384, 256)),
    (2, 32, Case(2, 3, 512, 512)),
    (4, 32, Case(1, 1, 768, 256)),
    (4, 32, Case(2, 3, 1024, 512)),
    (8, 32, Case(1, 1, 1152, 256)),
    (8, 32, Case(2, 3, 1024, 512)),
)
# Calls on the shipped planes route (``planes_variant`` unpatched), measured on GB200 (``sm_100a``), GB300 (``sm_103a``)
# and VR200 (``sm_107a``), small enough for the suite, and the q_split S and fold slice width W the route gives each
# on the architecture of its measurement: (arch, case, S, W).  Per architecture they include the smallest call of the
# q_split measurement that takes each S of its boxes of ``DD_S_REGION``, and on ``sm_107a`` the size of ``DD_WIDE``
# with the smallest operands (1 GiB of dq_part, above ``DD_WORKSPACE_CAP``).  On another architecture a call takes the
# planes variant of that architecture's tables, or its test skips.
SHIPPED_PLANES = (
    ("sm_100a", Case(1, 1, 128, 4096), 1, 16),
    ("sm_100a", Case(1, 2, 4096, 2304), 4, 32),  # a box of DD_S_REGION (S 2 in 0.2.1)
    ("sm_100a", Case(1, 1, 4096, 1792), 8, 32),
    ("sm_100a", Case(1, 1, 512, 2048), 1, 32),  # a box of DD_S_REGION
    ("sm_100a", Case(1, 1, 1024, 2048), 2, 32),  # a box of DD_S_REGION
    ("sm_100a", Case(1, 1, 2048, 512), 4, 32),  # a box of DD_S_REGION
    ("sm_100a", Case(1, 1, 4096, 512), 8, 32),  # a box of DD_S_REGION
    ("sm_103a", Case(1, 4, 128, 4096), 1, 16),
    ("sm_103a", Case(1, 1, 8192, 2048), 8, 32),
    ("sm_103a", Case(1, 8, 1024, 2048), 1, 32),  # a box of DD_S_REGION
    ("sm_103a", Case(1, 10, 4096, 2048), 2, 32),  # a box of DD_S_REGION
    ("sm_103a", Case(1, 5, 8192, 4096), 4, 32),  # a box of DD_S_REGION
    ("sm_107a", Case(1, 2, 128, 4096), 1, 16),
    ("sm_107a", Case(1, 2, 4096, 1792), 4, 32),
    ("sm_107a", Case(2, 4, 4096, 2048), 1, 32),
    ("sm_107a", Case(1, 1, 512, 2048), 1, 32),  # a box of DD_S_REGION
    ("sm_107a", Case(1, 1, 1024, 1792), 2, 32),  # a box of DD_S_REGION
    ("sm_107a", Case(1, 1, 2048, 512), 4, 32),  # a box of DD_S_REGION
    ("sm_107a", Case(1, 1, 4096, 512), 8, 32),  # a box of DD_S_REGION
    ("sm_107a", Case(1, 2, 16384, 16384), 2, 32),  # a size of DD_WIDE
)
PLANES_PARAMS = [
    pytest.param(split, width, case, None, id=f"planes-S{split}-W{width}-{case.id}")
    for split, width, case in PLANES_CASES
]
PLANES_PARAMS += [
    pytest.param(split, width, case, arch, id=f"shipped-{arch}-S{split}-W{width}-{case.id}")
    for arch, case, split, width in SHIPPED_PLANES
]
# For the stream, graph, workspace and deterministic-mode checks: one forced call per planes variant (two batches of
# three heads) and every shipped call.
PLANES_ONE = [param for param in PLANES_PARAMS if param.values[2].B > 1 or param.values[3] is not None]


def _planes_key(monkeypatch, split: int, width: int, case: Case, shipped: str | None, device: torch.device) -> tuple:
    """The planes variant that a call of ``case`` takes on the device.  ``shipped`` None: every call takes the planes
    variant of ``q_split`` ``split`` and fold slices of ``width`` columns (``planes_variant`` patched to give it).
    Else the shipped route: on ``shipped``, the architecture of its measurement, ``planes_variant`` gives the call that
    variant, and on the device's architecture the call takes the planes variant of that architecture's tables; the
    test skips where it takes none."""
    key = (128, False, True, "planes", split, width)
    assert key in cake_jit.RECORD_OF, key
    if shipped is None:
        monkeypatch.setattr(cake_jit, "planes_variant", lambda *args: key)
        return key
    shape = (case.B, case.H, case.S, case.kv)
    assert cake_jit.planes_variant(shipped, *shape, 128, False) == key, (shipped, shape)
    arch = cake_backend.device_arch(device.index)
    here = cake_jit.planes_variant(arch, *shape, 128, False)
    if here is None:
        pytest.skip(f"on {arch} this call takes no planes route")
    return here


@pytest.mark.parametrize(("split", "width", "case", "shipped"), PLANES_PARAMS)
def test_the_planes_route_matches_the_reference(
    split, width, case, shipped, device, monkeypatch, record_property
) -> None:
    """On the planes route of each variant, forced or shipped, ``dq``, ``dk`` and ``dv`` hold the contract and meet the
    naive BF16 tier against the FP64 oracle; the call looks up the host sequence of its variant and launches no
    one-launch kernel."""
    key = _planes_key(monkeypatch, split, width, case, shipped, device)
    arch = cake_backend.device_arch(device.index)
    launches = _recorded_launches(monkeypatch)
    looked = []
    sequence = cake_backend._sequence
    monkeypatch.setattr(cake_backend, "_sequence", lambda *args: looked.append(args) or sequence(*args))

    def draw(seed: int):
        x = make_inputs(case, 128, causal=False, seed=seed, device=device)
        dq, dk, dv = _call(x, False)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)
    assert set(looked) == {(key, arch)} and launches == [], (looked, launches)


@pytest.mark.parametrize(("split", "width", "case", "shipped"), PLANES_PARAMS)
def test_the_planes_bits_repeat_run_to_run(split, width, case, shipped, device, monkeypatch) -> None:
    """Twenty calls on the planes route of each variant, forced or shipped, give the same bits of ``dq``, ``dk`` and
    ``dv``, every element finite."""
    _planes_key(monkeypatch, split, width, case, shipped, device)
    x = make_inputs(case, 128, causal=False, seed=11, device=device)
    first = _call(x, False)
    assert_backward_contract("first", x, dict(zip(("dq", "dk", "dv"), first, strict=True)))
    first = _bits(first)
    for i in range(REPEATS):
        _same_bits(first, _bits(_call(x, False)), f"call {i + 2}")


@pytest.mark.parametrize(("split", "width", "case", "shipped"), PLANES_ONE)
def test_the_planes_bits_on_a_side_stream_and_in_a_graph_replay(
    split, width, case, shipped, device, monkeypatch
) -> None:
    """On the planes route a call on a side stream and the replays of a CUDA graph captured on a side stream (the
    postprocess a programmatic dependent launch inside the graph) give the bits of a call on the default stream."""
    _planes_key(monkeypatch, split, width, case, shipped, device)
    x = make_inputs(case, 128, causal=False, seed=23, device=device)
    want = _bits(_call(x, False))
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        got = _call(x, False)
    torch.cuda.synchronize(device)
    _same_bits(want, _bits(got), "side stream")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        captured = _call(x, False)
    for i in range(3):
        graph.replay()
        torch.cuda.synchronize(device)
        _same_bits(want, _bits(captured), f"graph replay {i + 1}")


@pytest.mark.parametrize(("split", "width", "case", "shipped"), PLANES_ONE)
def test_the_planes_bits_under_torch_deterministic_mode(split, width, case, shipped, device, monkeypatch) -> None:
    """Under ``torch.use_deterministic_algorithms(True)`` a call on the planes route neither raises nor warns and gives
    the bits it gives outside the mode."""
    import warnings

    _planes_key(monkeypatch, split, width, case, shipped, device)
    x = make_inputs(case, 128, causal=False, seed=19, device=device)
    outside = _bits(_call(x, False))
    was, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            inside = _bits(_call(x, False))
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn_only)
    _same_bits(outside, inside, "deterministic mode")


@pytest.mark.parametrize(("split", "width", "case", "shipped"), PLANES_ONE)
def test_the_planes_bits_with_a_poisoned_workspace(split, width, case, shipped, device, monkeypatch) -> None:
    """``run_with_workspace`` on one caller-owned workspace (``_planes_workspace``) poisoned before each of three calls
    (every FP32 buffer NaN, every arrival word -1) gives the bits of ``run``, and every arrival word reads the pair
    count ``Skv / 256`` after each call; the backward's own workspace, when ``run`` returns False or raises
    ``MemoryError``, gives them too."""
    key = _planes_key(monkeypatch, split, width, case, shipped, device)
    x = make_inputs(case, 128, causal=False, seed=29, device=device)
    want = _bits(_call(x, False))
    found = cake_backend._sequence(key, cake_backend.device_arch(device.index))
    assert found is not None, key
    library, _, run_with_workspace = found
    B, Sq, H, D = (int(n) for n in x.q.shape)
    Skv = int(x.k.shape[1])
    workspace = cake_backend._planes_workspace(B, H, Sq, Skv, D, key[4], device)
    scale_log2 = cake_backend._fp32(x.softmax_scale * cake_backend.LOG2_E)
    for i in range(3):
        for buffer in workspace:
            buffer.fill_(-1 if buffer.dtype == torch.int32 else float("nan"))
        dq, dk, dv = (torch.empty_like(t) for t in (x.q, x.k, x.v))
        run_with_workspace(x.q, x.k, x.v, x.out, x.lse, x.dout, dq, dk, dv, *workspace, x.softmax_scale, scale_log2)
        torch.cuda.synchronize(device)
        assert bool(torch.all(workspace[3] == Skv // 256)), f"call {i + 1}: arrival words not at the pair count"
        _same_bits(want, _bits((dq, dk, dv)), f"poisoned workspace, call {i + 1}")

    def out_of_memory(*args):
        raise MemoryError

    for label, run in (("run returns False", lambda *args: False), ("run raises MemoryError", out_of_memory)):
        monkeypatch.setattr(cake_backend, "_sequence", lambda *args, run=run: (library, run, run_with_workspace))
        _same_bits(want, _bits(_call(x, False)), label)


# ----------------------------------------------------------------------------------------------------------------
# The turn scout on a device

# Causal 1-CTA calls of the turn scout's domain (2048 keys or more): (head dimension, release form, case), the
# one-launch, planes and pair routes off and the release form pinned with ``delayed_release``.
SCOUT_PARAMS = [
    pytest.param(D, form, case, id=f"d{D}_causal-{form}-{case.id}")
    for D in HEAD_DIMS
    for form in ("immediate", "delayed")
    for case in (Case(1, 2, 2048), Case(2, 3, 2304))
]


def _scout_variants(D: int, form: str, case: Case, device: torch.device, monkeypatch) -> tuple[tuple, tuple]:
    """The ``RECORD_OF`` variant a causal call of ``case`` takes on ``device`` with the one-launch, planes and pair
    routes off and the release form pinned to ``form``, and its scout variant: on ``SCOUT_ARCHES`` (every
    architecture of ``ARCHES``) the call takes the scout variant."""
    _route(monkeypatch, False)
    monkeypatch.setattr(cake_jit, "delayed_release", lambda *args: form == "delayed")
    arch = cake_backend.device_arch(device.index)
    sms = cake_backend.device_sms(device.index)
    twin = (D, True, False, "delayed") if form == "delayed" else (D, True, False)
    got = cake_jit.variant(D, True, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.S, arch=arch, sms=sms)
    assert got == ((*twin, "scout") if arch in cake_jit.SCOUT_ARCHES else twin), (arch, got)
    return twin, (*twin, "scout")


@pytest.mark.parametrize(("D", "form", "case"), SCOUT_PARAMS)
def test_the_turn_scout_keeps_the_bits_of_its_variant(D, form, case, device, monkeypatch) -> None:
    """The records of a scout variant, through the stage launchers, write the bytes of ``dq``, ``dk`` and ``dv`` that
    the records of the variant without the scout write on the same inputs (on every architecture: the scout records
    ship on all three); the backward of the call, on its route (the scout variant's host sequence on
    ``SCOUT_ARCHES``), gives the same bytes over twenty calls and in the replays of a CUDA graph."""
    twin, scout = _scout_variants(D, form, case, device, monkeypatch)
    x = make_inputs(case, D, causal=True, seed=59, device=device)
    want = _bits(_bf16_records(x, twin))
    for i in range(3):
        _same_bits(want, _bits(_bf16_records(x, scout)), f"scout records, launch {i + 1}")
    for i in range(REPEATS):
        _same_bits(want, _bits(_call(x, True)), f"backward call {i + 1}")
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        captured = _call(x, True)
    for i in range(3):
        graph.replay()
        torch.cuda.synchronize(device)
        _same_bits(want, _bits(captured), f"graph replay {i + 1}")


@pytest.mark.parametrize(("D", "form", "case"), SCOUT_PARAMS)
def test_the_turn_scout_route_matches_the_reference(D, form, case, device, monkeypatch, record_property) -> None:
    """On the turn scout's route (``SCOUT_ARCHES``) ``dq``, ``dk`` and ``dv`` hold the contract and meet the naive
    BF16 tier."""
    _scout_variants(D, form, case, device, monkeypatch)

    def draw(seed: int):
        x = make_inputs(case, D, causal=True, seed=seed, device=device)
        dq, dk, dv = _call(x, True)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


# ----------------------------------------------------------------------------------------------------------------
# The backward with FP32 dk and dv on a device (``dkv_fp32=True``, causal)

# The causal ``dkv_fp32`` calls on a device: (head dimension, route, case), the route pinned with ``_pin_route`` and
# the release form with ``delayed_release``: ``one_cta`` (no pair region, the immediate form), ``delayed`` (no pair
# region, the delayed form) and, at head dimension 128, ``pair`` (every call in a pair region); each on two batches of
# three heads with 512 queries and keys, and on five heads with 384 (1-CTA) or 768 (pair).
DKV_F32_PARAMS = [
    pytest.param(D, route, case, id=f"d{D}_causal-{route}-{case.id}")
    for D, route, cases in (
        (128, "one_cta", (Case(2, 3, 512), Case(1, 5, 384))),
        (128, "delayed", (Case(2, 3, 512), Case(1, 5, 384))),
        (128, "pair", (Case(2, 3, 512), Case(1, 5, 768))),
        (64, "one_cta", (Case(2, 3, 512), Case(1, 5, 384))),
        (64, "delayed", (Case(2, 3, 512), Case(1, 5, 384))),
    )
    for case in cases
]


def _dkv_fp32_variant(D: int, route: str, case: Case, device: torch.device, monkeypatch) -> tuple:
    """The ``RECORD_OF`` variant of a causal call of ``case`` at head dimension ``D`` on ``device``, its route pinned
    to ``route``: ``one_cta`` and ``delayed`` with no pair region (``_pin_route``) and ``delayed_release`` giving False
    or True, ``pair`` with every call in a pair region.  Skips a route the shipped tables of the device's architecture
    never take: the pair route without a causal pair region, the delayed form without a release band."""
    arch = cake_backend.device_arch(device.index)
    if route == "pair" and not cake_jit.PAIR_REGIONS[arch][True]:
        pytest.skip(f"{arch} has no causal pair region: no call takes the causal pair route there")
    if route == "delayed" and math.isinf(cake_jit.release_band(arch, D, True)[0]):
        pytest.skip(f"{arch} has no release band at head dimension {D} with the mask: no call takes the delayed form")
    _pin_route(monkeypatch, route == "pair")
    monkeypatch.setattr(cake_jit, "delayed_release", lambda *args: route == "delayed")
    sms = cake_backend.device_sms(device.index)
    variant = cake_jit.variant(
        D, True, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.S, arch=arch, sms=sms
    )
    want = {"one_cta": (D, True, False), "delayed": (D, True, False, "delayed"), "pair": (D, True, True)}[route]
    assert variant == want, (arch, variant)
    return variant


def _dkv_fp32_call(x) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return cake_backend.cake_fmha_det_train_backward(
        x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=True, dkv_fp32=True
    )


def _bf16_records(x, variant: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dq, dk, dv)`` that the BF16 records of ``variant`` write on the operands ``x`` through the stage launchers:
    its preprocess, main and postprocess records, over the workspace of the stage-launcher path (``_workspace``)."""
    pre, main, post = cake_jit.RECORD_OF[variant]
    B, Sq, H, D = (int(n) for n in x.q.shape)
    lse_log2, dpsum, dq_accum, dq_turn, dq_ticket = cake_backend._workspace(B, H, Sq, D, x.q.device)
    dq, dk, dv = torch.empty_like(x.q), torch.empty_like(x.k), torch.empty_like(x.v)
    cake_backend.launch_bwd_pre(
        pre,
        out=x.out,
        dout=x.dout,
        lse=x.lse,
        lse_log2=lse_log2,
        dpsum=dpsum,
        dq_accum=dq_accum,
        dq_turn=dq_turn,
        dq_ticket=dq_ticket,
    )
    cake_backend.launch_bwd_main(
        main,
        q=x.q,
        k=x.k,
        v=x.v,
        dout=x.dout,
        lse_log2=lse_log2,
        dpsum=dpsum,
        dq_accum=dq_accum,
        dq_turn=dq_turn,
        dq_ticket=dq_ticket,
        dk=dk,
        dv=dv,
        softmax_scale=x.softmax_scale,
    )
    cake_backend.launch_bwd_post(post, dq_accum=dq_accum, dq=dq, softmax_scale=x.softmax_scale)
    return dq, dk, dv


def _same_rounded(value: torch.Tensor, want: torch.Tensor, label: str) -> None:
    """``value`` (FP32) rounded to nearest BF16 holds the bytes of ``want`` (BF16), a zero of either sign matching a
    zero of either sign."""
    rounded = value.to(torch.bfloat16)
    same = (rounded.view(torch.int16) == want.view(torch.int16)) | ((rounded == 0) & (want == 0))
    assert bool(same.all()), f"{label}: {int((~same).sum())} of {same.numel()} elements differ"


@pytest.mark.parametrize(("D", "route", "case"), DKV_F32_PARAMS)
def test_dkv_fp32_matches_the_reference(D, route, case, device, monkeypatch, record_property) -> None:
    """A causal ``dkv_fp32=True`` call on its pinned route launches the FP32 dK / dV build of its variant's main record
    through the stage launchers and no one-launch record; its BF16 ``dq`` and FP32 ``dk`` and ``dv`` hold the contract
    and meet the naive BF16 tier of the backward formula on the same inputs, ``dk`` and ``dv`` judged at FP32."""
    variant = _dkv_fp32_variant(D, route, case, device, monkeypatch)
    launches = _recorded_launches(monkeypatch)
    mains = []
    launch_main = cake_backend.launch_bwd_main

    def counted_main(name, **kwargs):
        mains.append(name)
        launch_main(name, **kwargs)

    monkeypatch.setattr(cake_backend, "launch_bwd_main", counted_main)

    def draw(seed: int):
        x = make_inputs(case, D, causal=True, seed=seed, device=device)
        launches.clear()
        mains.clear()
        dq, dk, dv = _dkv_fp32_call(x)
        assert launches == [] and mains == [DKV_F32_OF[cake_jit.RECORD_OF[variant][1]]], (launches, mains)
        return judged_backward(x, {"dkv_fp32": {"dq": dq, "dk": dk, "dv": dv}}, dkv_dtype=torch.float32)

    judge_draws(record_property, draw)


@pytest.mark.parametrize(("D", "route", "case"), DKV_F32_PARAMS)
def test_dkv_fp32_bits_repeat_run_to_run(D, route, case, device, monkeypatch) -> None:
    """A second causal ``dkv_fp32=True`` call on the same inputs gives the same bytes of ``dq``, ``dk`` and ``dv``."""
    _dkv_fp32_variant(D, route, case, device, monkeypatch)
    x = make_inputs(case, D, causal=True, seed=47, device=device)
    first = [t.view(torch.uint8).clone() for t in _dkv_fp32_call(x)]
    second = [t.view(torch.uint8) for t in _dkv_fp32_call(x)]
    for name, a, b in zip(("dq", "dk", "dv"), first, second, strict=True):
        assert torch.equal(a, b), f"{name} bytes differ ({int((a != b).sum())} bytes)"


@pytest.mark.parametrize(("D", "route", "case"), DKV_F32_PARAMS)
def test_dkv_fp32_bits_under_torch_deterministic_mode(D, route, case, device, monkeypatch) -> None:
    """Under ``torch.use_deterministic_algorithms(True)``, which may fill the scratch buffers of a causal
    ``dkv_fp32=True`` call, the call neither raises nor warns and gives the bytes of ``dq``, ``dk`` and ``dv`` it gives
    outside the mode."""
    import warnings

    _dkv_fp32_variant(D, route, case, device, monkeypatch)
    x = make_inputs(case, D, causal=True, seed=53, device=device)
    outside = [t.view(torch.uint8).clone() for t in _dkv_fp32_call(x)]
    was, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            inside = [t.view(torch.uint8) for t in _dkv_fp32_call(x)]
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn_only)
    for name, a, b in zip(("dq", "dk", "dv"), outside, inside, strict=True):
        assert torch.equal(a, b), f"{name} bytes differ under the mode ({int((a != b).sum())} bytes)"


@pytest.mark.parametrize(("D", "route", "case"), DKV_F32_PARAMS)
def test_dkv_fp32_rounds_to_the_bf16_records(D, route, case, device, monkeypatch) -> None:
    """Rounded to nearest BF16, the FP32 ``dk`` and ``dv`` of a causal ``dkv_fp32=True`` call hold the bytes of the
    ``dk`` and ``dv`` that the BF16 records of the same variant write through the stage launchers on the same inputs
    (a zero of either sign matching a zero of either sign), its ``dq`` holds the bytes of their ``dq``, and some FP32
    ``dk`` element and some FP32 ``dv`` element are not BF16 values."""
    variant = _dkv_fp32_variant(D, route, case, device, monkeypatch)
    x = make_inputs(case, D, causal=True, seed=43, device=device)
    dq, dk, dv = _dkv_fp32_call(x)
    dq16, dk16, dv16 = _bf16_records(x, variant)
    torch.cuda.synchronize(device)
    assert_backward_contract("dkv_fp32", x, {"dq": dq, "dk": dk, "dv": dv}, dkv_dtype=torch.float32)
    assert_backward_contract("BF16 records", x, {"dq": dq16, "dk": dk16, "dv": dv16})
    assert torch.equal(dq.view(torch.int16), dq16.view(torch.int16)), "dq bytes differ from the BF16 records'"
    _same_rounded(dk, dk16, "dk")
    _same_rounded(dv, dv16, "dv")
    assert bool((dk != dk.to(torch.bfloat16).float()).any()), "every FP32 dk element is a BF16 value"
    assert bool((dv != dv.to(torch.bfloat16).float()).any()), "every FP32 dv element is a BF16 value"


# Cases of the one-key-block route (head dimension 64, 128 keys, no mask), its record launched on every architecture
# (``sm_107a`` ships it without a route): one query block, uneven head counts, two waves of heads and long queries.
DIRECT_CASES = (
    Case(1, 1, 128),
    Case(2, 4, 256, 128),
    Case(2, 5, 384, 128),
    Case(3, 4, 1024, 128),
    Case(1, 152, 512, 128),
    Case(1, 2, 8192, 128),
)
DIRECT_PARAMS = [pytest.param(case, id=case.id) for case in DIRECT_CASES]


def _direct_route(monkeypatch) -> list:
    """Pin the one-key-block route (no planes or one-launch route; ``direct_record`` gives ``bwd_main_hd64_direct`` on
    every architecture) and return the list each ``launch_bwd_main_direct`` call appends its record name to."""
    monkeypatch.setattr(cake_jit, "planes_variant", lambda *args: None)
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: None)
    monkeypatch.setattr(cake_jit, "direct_record", lambda *args: cake_jit.DIRECT_RECORD)
    launches = []
    launch = cake_backend.launch_bwd_main_direct

    def recorded(name, **kwargs):
        launches.append(name)
        return launch(name, **kwargs)

    monkeypatch.setattr(cake_backend, "launch_bwd_main_direct", recorded)
    return launches


@pytest.mark.parametrize("case", DIRECT_PARAMS)
def test_the_one_key_block_backward_matches_the_reference(case, device, monkeypatch, record_property) -> None:
    """On the one-key-block route ``dq``, ``dk`` and ``dv`` hold the contract and meet the naive BF16 tier, each call
    one launch of ``bwd_main_hd64_direct``."""
    launches = _direct_route(monkeypatch)

    def draw(seed: int):
        x = make_inputs(case, 64, causal=False, seed=seed, device=device)
        launches.clear()
        dq, dk, dv = _call(x, False)
        assert launches == [cake_jit.DIRECT_RECORD], launches
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


@pytest.mark.parametrize("case", DIRECT_PARAMS)
def test_the_bits_of_the_one_key_block_route_repeat(case, device, monkeypatch) -> None:
    """Twenty calls on the one-key-block route give the same bits of ``dq``, ``dk`` and ``dv``, every element finite;
    so do calls on two other streams and three replays of a CUDA graph captured on a side stream, with every free
    block of the caching allocator filled with 0xFF before each of three more calls."""
    _direct_route(monkeypatch)
    x = make_inputs(case, 64, causal=False, seed=11, device=device)
    first = _call(x, False)
    assert_backward_contract("first", x, dict(zip(("dq", "dk", "dv"), first, strict=True)))
    want = _bits(first)
    for i in range(REPEATS):
        _same_bits(want, _bits(_call(x, False)), f"call {i + 2}")
    side, other = torch.cuda.Stream(device), torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    other.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        a = _call(x, False)
    with torch.cuda.stream(other):
        b = _call(x, False)
    torch.cuda.synchronize(device)
    _same_bits(want, _bits(a), "side stream")
    _same_bits(want, _bits(b), "second stream")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        captured = _call(x, False)
    for i in range(3):
        graph.replay()
        torch.cuda.synchronize(device)
        _same_bits(want, _bits(captured), f"graph replay {i + 1}")
    for i in range(3):
        free = torch.cuda.mem_get_info(device)[0]
        poison = torch.empty(min(free // 2, 1 << 30), dtype=torch.uint8, device=device)
        poison.fill_(0xFF)
        del poison
        _same_bits(want, _bits(_call(x, False)), f"poisoned call {i + 1}")


def test_the_shipped_one_key_block_route_on_the_device(device, monkeypatch, record_property) -> None:
    """Unpatched, the call of 608 CTAs with 128 queries and keys (``SM103A_ROUTES`` and ``SM100A_ROUTES``) takes the
    route the device's architecture and SM count give it: ``bwd_main_hd64_direct`` once where ``direct_record`` gives
    it (B200, GB200 and GB300), else the one-launch route or the route of ``variant``; ``dq``, ``dk`` and ``dv`` meet
    the naive BF16 tier."""
    case = Case(8, 76, 128, 128)
    arch = cake_backend.device_arch(device.index)
    sms = cake_backend.device_sms(device.index)
    assert cake_jit.planes_variant(arch, 8, 76, 128, 128, 64, False) is None
    if arch != "sm_107a":
        assert cake_jit.fused_record(arch, 8, 76, 128, 128, 64, False) is None
    fused = cake_jit.fused_record(arch, 8, 76, 128, 128, 64, False)
    want = None if fused is not None else cake_jit.direct_record(arch, 8, 76, 128, 128, 64, False, sms)
    launches = []
    launch = cake_backend.launch_bwd_main_direct

    def recorded(name, **kwargs):
        launches.append(name)
        return launch(name, **kwargs)

    monkeypatch.setattr(cake_backend, "launch_bwd_main_direct", recorded)

    def draw(seed: int):
        x = make_inputs(case, 64, causal=False, seed=seed, device=device)
        launches.clear()
        dq, dk, dv = _call(x, False)
        assert launches == ([want] if want is not None else []), (arch, sms, want, launches)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)
