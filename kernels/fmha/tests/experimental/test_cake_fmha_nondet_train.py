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

Backend suite of the Cake non-deterministic (``nondet``) dense multi-head attention backward package
(``cake_pplx._backends.cake_fmha_nondet_train``, the backend of ``cake_pplx.cake_fmha_nondet_train``): head dimension
64 or 128, any head count, query and key lengths multiples of 128, causal (top-left, ``Sq == Skv``) or not, on SM100,
SM103 and SM107.  The package promises no bits: on the three-kernel routes the main stage adds the FP32 dQ tiles of
every key block of a head in arrival order, so no test of those routes compares two runs bit for bit.  The one-launch
stage writes dq, dk and dv in one fixed order, and its own test compares three runs bit for bit.

Without a device: the registry (the three stages of the three-kernel routes in launch order, then the one-launch
stage, one program per record, every record delivered for the three architectures and for no other, the launch facts:
a cluster of two CTAs for the 2-CTA main kernels), the routing table ``RECORD_OF`` (the preprocess, main-stage and
postprocess record of each head dimension, causal flag and route, a 2-CTA main stage with the pair-row postprocess and
no other), the one-launch records of each head dimension, without the mask and causal (``FUSED_OF``: every record
serves a variant or ``FUSED_OF``, and no variant or host sequence names a one-launch record) and the host sequence of
each variant (``SEQUENCES``: its three records), the route of a call (``variant``: the pair route for head dimension
128, a key length that is a multiple of 256, at least as many queries as keys and ``B * H`` and ``Skv`` in a region of
``PAIR_REGIONS``; every measured crossover call on its decided route, ``DECIDED_LEAST``, and the regions bounded by
later timings, ``BOUNDED_PAIR_REGIONS``; the long-sequence causal regions of ``sm_103a`` on both sides of each bound,
``CAUSAL_PAIR_CALLS``, and the region ``(8, 8, 2048)`` of ``sm_107a``, ``BOUNDED_PAIR_CALLS``; the pair route without
the mask for fewer queries than keys within the bounds ``PAIR_FEWER_QUERIES`` of the architecture, the shipped bounds
``SHIPPED_PAIR_FEWER_QUERIES``, on both sides of each bound and refused with the mask, and every measured call with
fewer queries than keys on its decided route, ``DECIDED_FEWER_QUERIES``; ``fused_record``: the one-launch route inside
any piece of the region of ``FUSED_REGION``, on both sides of each bound of a region of one piece and of two pieces;
the shipped region of each architecture and head dimension, ``SHIPPED_FUSED_REGION``, on both sides of each bound of
each of its pieces and, for each piece, a call that no other piece of its region holds, every measured long call on
its decided route, ``DECIDED_LONG_CALLS``, and the long calls of the benchmark's ``T1`` to ``T4`` rows on the
three-kernel routes on every architecture; for a causal call, the one-launch route inside any piece of the causal
region of ``FUSED_CAUSAL_REGION`` and only with ``Sq == Skv``, on both sides of each bound of a causal region of one
piece and of two pieces; the shipped causal region of each architecture and head dimension,
``SHIPPED_FUSED_CAUSAL_REGION``, on both sides of each bound of each of its pieces and, for each piece, a call that no
other piece of its region holds, and every measured causal call on its decided route, ``DECIDED_CAUSAL_FUSED`` and
``DECIDED_CAUSAL_CALLS``; the split route, the pair route split along the queries: ``qsplit_piece`` against the
suite's own rule on a grid of calls, ``variant`` giving the split variant inside a piece and otherwise the route the
call has without the split, ``fused_record`` giving no record inside a piece read before ``FUSED_REGION`` and otherwise
what it gives without the split; the shipped split region of each architecture, ``SHIPPED_QSPLIT_REGION``, and its
pieces that also hold key lengths from a quarter of the queries, ``SHIPPED_QSPLIT_QUARTER``, on both sides of each
bound of each of its pieces and refused outside the candidates (``B`` 2, head dimension 64, the mask, a key length
that is not a multiple of 256, outside ``[Sq / 2, Sq]`` outside those pieces or outside ``[Sq / 4, Sq]`` inside them),
and every measured call on its decided route,
``DECIDED_QSPLIT``, with the route it has without the split; on ``sm_107a`` the calls inside the split piece of 4096
queries, which is read after ``FUSED_REGION``, on their routes, ``QSPLIT_AFTER_FUSED_CALLS`` (the one-launch route
where ``FUSED_REGION`` holds them, else the split); ``QSPLIT_LEAST_Q``, the least queries of all pieces,
derived from ``QSPLIT_REGION``, below which ``variant`` and ``fused_record`` do not look for a piece; the calls of
``QSPLIT_WIDE``, ``SHIPPED_QSPLIT_WIDE``, on the split variant of their listed ``q_split`` in every batch split of
their heads, and the calls next to them on their routes), the launch grids,
the stage launchers' keywords, their positional launch of
every routed record (the FFI arguments and grid of the registry-ordered launch), the two layouts of the dQ accumulator
in the judge's helper, the build manifest (every record's and host sequence's library, the recorded source digests), the
standalone loader, the prebuilt libraries served first, and no environment read outside the JIT shim.  The
one-key-block route without a device: ``direct_record`` on both sides of each bound for 148, 152 and 212 SMs, in every
split of ``B * H`` and next to its domain; its record; the backward with meta operands (one launch of the record with
the outputs it returns, the deterministic-algorithms alert before it, read after the one-launch route and with the SM
count), and the positional launch of the record.  The longest-first main route without a device: ``main_lpt_variant``
at each piece's corners and centre of ``MAIN_LPT_REGION`` and one step outside each edge, in every batch split, with
``Sq != Skv``, the other keys and SM counts without pieces; the probe's faster calls inside the shipped pieces and its
other calls outside; the backward with meta operands (the longest-first key's host sequence and its main record, the
1-CTA route on 148 SMs, the FP32 dK / dV build of ``bwd_main_causal`` with ``dkv_fp32=True``).

On SM100 / SM103 / SM107, each stage judged on its own against the naive BF16 tier (``tests/cake_naive.py``: the error
against an FP64 oracle of the same inputs over 32 independent draws, in the L2 and the max norm, median and largest,
beside the error of the same math in BF16), every output buffer filled with NaN before the launch so every element
must be written: the preprocess (``dPsum``, ``LSE_log2``, the cleared ``dQ_accum``) at both head dimensions; the main
stage on its own inputs (the FP32 ``LSE_log2`` and ``dPsum``, a zeroed ``dQ_accum``) for every variant and for the
longest-first key (``bwd_main_causal_lpt`` on the causal 1-CTA cases), judged on ``dQ_accum`` (in the pair-row layout
for the 2-CTA main kernels), ``dK`` and ``dV``; the postprocess (``dq`` in the input layout) at both head dimensions
and in the pair-row build; the one-launch stage (``dq``, ``dk`` and ``dv`` from
the forward's ``out`` and ``lse``) at both head dimensions on the kernel's own cases, and run to run bit for bit.  The
public backward judged on the cases of every variant at four heads (the source tests' cases), one head and five
heads, with the one-launch route turned off (``fused_record`` patched to give None), and unpatched on the one-launch
stage's cases; a call launches the kernels of the route ``fused_record``, ``variant`` and then ``main_lpt_variant``
(with the device's SM count) give it, in order and no other: the one-launch record alone, without a host sequence, or
the three records ``RECORD_OF`` names for its key (observed on the device, on both routes of head dimension 128), its
inputs left unchanged; the same records, and
``dq``, ``dk`` and ``dv`` within the tier, when the host sequence's ``run`` returns ``False`` (the workspace from
Python) and without a host sequence (the stage launchers).  Where ``torch.profiler`` records no kernel of a plain torch
operation on the device (a CUPTI that does not support it), the tests that observe kernels run every other check, then
skip the observation.  The public backward is also judged on the shipped tables on the least call with fewer queries
than keys within the bounds of the pair route and on such a call of ``B * H`` 8 (the pair route on SM103 and SM107,
the 1-CTA route on SM100), and on the least causal call of the long-sequence causal region of SM103 (``B * H`` 32,
8192 queries and keys: the pair route on SM103 and SM107, the 1-CTA route on SM100), and on the causal call of one
batch of 16 heads with 2048 queries and keys (the host sequence of the longest-first key on GB200, GB300 and VR200,
of the causal 1-CTA key on any other device, by the device's architecture and SM count), and on a causal call inside the
causal one-launch region of every architecture at each head dimension (``B * H`` 8, 1024 queries and keys: the causal
one-launch record alone), and on calls of each ``q_split`` inside a split piece of every architecture read before
``FUSED_REGION`` (one head: 8192 queries against 4096 keys and 4096 queries and keys with ``q_split`` 4, 8192 queries
and keys with ``q_split`` 2), through the host sequence's ``run`` and its ``run_with_workspace``, launching the three
records of its split variant.  On SM107 also on a call of ``QSPLIT_WIDE`` of two batches (one head each, 16384
queries and keys) on its split variant, in an eager call over free blocks of the caching allocator filled with 0xFF
and in a CUDA-graph replay over outputs filled with NaN.  The one-key-block record, forced on six calls of 128 keys:
the naive BF16 tier and the same bits over twenty calls, on two other streams and in a CUDA-graph replay; the call of
608 CTAs on the route of the device's architecture and SM count.

The causal backward with FP32 ``dk`` and ``dv`` (``dkv_fp32=True``): without a device, the FP32 dK / dV build of
each causal main record (``DKV_F32_OF``) and, with meta operands, the call's launches (the variant's preprocess, FP32
main build and postprocess through the stage launchers; never the one-launch route or a host sequence), an empty
batch, the alert and a variant without an FP32 build.  On SM100 / SM103 / SM107, on the 1-CTA route and, where the
architecture has a causal pair region, the pair route: ``dq``, ``dk`` and ``dv`` meet the tier (``dk`` and ``dv`` at
FP32), and rounded to BF16 ``dk`` and ``dv`` are the bytes of the BF16 records' ``dk`` and ``dv``.

The suite names its package once, through the shared alias helper, and imports nothing else from ``cake_pplx``.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.cake.test_helpers.cake_fmha_naive import (
    Case,
    accumulator,
    assert_backward_contract,
    from_accumulator,
    fused_outputs,
    judge_draws,
    judged_backward,
    judged_stage,
    main_buffers,
    main_outputs,
    make_inputs,
    post_inputs,
    post_outputs,
    pre_inputs,
    pre_outputs,
)
from tests.cake.test_helpers.cake_package import cake_package

pkg = cake_package("cake.cake_fmha_nondet_train")
cake_backend = cake_package("cake.cake_fmha_nondet_train", "cake_backend")
cake_build = cake_package("cake.cake_fmha_nondet_train", "cake_build")
cake_jit = cake_package("cake.cake_fmha_nondet_train", "cake_jit")

PACKAGE_DIR = Path(cake_jit.__file__).resolve().parent
PACKAGE_IMPORT = cake_jit.PACKAGE
ARCHES = ("sm_100a", "sm_103a", "sm_107a")
STAGES = ("bwd_pre", "bwd_main", "bwd_post", "bwd_fused")
# The stages of the three-kernel routes, in launch order.
CLOSURE_STAGES = ("bwd_pre", "bwd_main", "bwd_post")
HEAD_DIMS = (128, 64)
# (head dimension, causal, pair) of every variant; each is delivered for the three architectures.  ``pair``: the
# pair route of head dimension 128 (the 2-CTA main kernel and the pair-row postprocess).
VARIANTS = (
    (128, False, False),
    (128, True, False),
    (64, False, False),
    (64, True, False),
    (128, False, True),
    (128, True, True),
)
VARIANT_IDS = ["d128", "d128_causal", "d64", "d64_causal", "d128_pair", "d128_pair_causal"]
# The 2-CTA main-stage records (a cluster of two CTAs along x) and the postprocess that reads their pair-row order.
PAIR_MAINS = ("bwd_main_2cta", "bwd_main_2cta_causal")
PAIR_POST = "bwd_post_pair"
# (head dimension, causal, pair, q_split) of every variant of the split route (the pair route split along the queries,
# head dimension 128 without the mask); each is delivered for the three architectures.  Then, by ``q_split``, its
# 2-CTA main-stage record (clusters of two CTAs along x; FP32 dK / dV partials in place of dK and dV) and its
# postprocess record (the pair-row dQ and the fold of the partials).
SPLIT_VARIANTS = ((128, False, True, 2), (128, False, True, 4))
SPLIT_MAINS = {2: "bwd_main_2cta_qsplit2", 4: "bwd_main_2cta_qsplit4"}
SPLIT_POSTS = {2: "bwd_post_pair_qsplit2", 4: "bwd_post_pair_qsplit4"}
# The longest-first key of the causal 1-CTA route of head dimension 128 (``main_lpt_variant``), and the variant each
# stands for: the 1-CTA route's preprocess and postprocess, and the main build ``bwd_main_causal_lpt`` (the same CTAs
# launched longest walk first); delivered for the three architectures.
MAIN_LPT_OF = {(128, True, False): (128, True, False, "lpt")}
LPT_VARIANTS = tuple(MAIN_LPT_OF.values())
MAIN_LPT_RECORD = "bwd_main_causal_lpt"
# The one-launch record of each (head dimension, causal): the build without the mask and the causal build.
FUSED_OF = {
    (128, False): "bwd_fused",
    (64, False): "bwd_fused_hd64",
    (128, True): "bwd_fused_causal",
    (64, True): "bwd_fused_hd64_causal",
}
# The one-launch records that start the longest walks first, and the ``FUSED_OF`` record each stands for (the same
# CTAs in another launch order: the same bits).
FUSED_LPT_OF = {
    (128, False): "bwd_fused_lpt",
    (64, False): "bwd_fused_hd64_k3v2_lpt",
    (128, True): "bwd_fused_causal_lpt",
    (64, True): "bwd_fused_hd64_causal_lpt",
}
LPT_STANDS_FOR = {FUSED_LPT_OF[key]: FUSED_OF[key] for key in FUSED_OF}
# The causal variants, and the FP32 dK / dV build of each one's main record (``DKV_F32_OF``): the same kernel, storing
# ``dK`` (times the softmax scale) and ``dV`` as FP32 ``[B, Skv, H, D]``, unrounded.  A ``dkv_fp32=True`` call runs it
# in place of its variant's main record.
DKV_F32_VARIANTS = ((128, True, False), (64, True, False), (128, True, True))
DKV_F32_OF = {
    "bwd_main_causal": "bwd_main_causal_dkvf32",
    "bwd_main_hd64_causal": "bwd_main_hd64_causal_dkvf32",
    "bwd_main_2cta_causal": "bwd_main_2cta_causal_dkvf32",
}
# Threads per CTA of each stage's kernel (8, 16, 4 and 16 warps).
BLOCK_THREADS = {"bwd_pre": 256, "bwd_main": 512, "bwd_post": 128, "bwd_fused": 512}
ENTRY = "cake_fmha_nondet_train_backward"
# The keywords of each stage launcher, after the record name.
LAUNCHER_KEYWORDS = {
    "launch_bwd_pre": ("out", "dout", "lse", "lse_log2", "dpsum", "dq_accum"),
    "launch_bwd_main": ("q", "k", "v", "dout", "lse_log2", "dpsum", "dq_accum", "dk", "dv", "softmax_scale"),
    "launch_bwd_post": ("dq_accum", "dq", "softmax_scale"),
    "launch_bwd_fused": ("q", "k", "v", "out", "lse", "dout", "dq", "dk", "dv", "softmax_scale"),
}
# The decided route of every measured crossover call (head dimension 128, ``Sq == Skv``), by architecture and mask: for
# each measured ``B * H``, the least length on the pair route (every longer measured length on it too), or None (no
# length on it).  This is the decision taken from the crossover run, not a measurement: a call is on the pair route
# where it was FASTER than 0.1.4 in every counted round, beyond the identical-kernel controls' single-round noise, and
# so was every longer call of its ``B * H``.  On ``sm_107a`` one-head causal calls (``B * H`` 1) with 1024 keys stay on
# the 1-CTA route, because the final measurement found the pair route slower there than 0.1.4.  On ``sm_107a`` four-head
# non-causal calls (``B * H`` 4) under 2048 keys stay on the 1-CTA route, because the final measurement found the pair
# route slower than 0.1.4 there in eager calls.  On ``sm_103a`` the causal calls of ``B * H`` 32 and 128 take the pair
# route from 8192 keys since a later measurement against the 1-CTA route: every measured causal call of ``B * H`` 32,
# 64, 128 and 256 with 8192 and 16384 keys was faster in every counted round of both replicate runs, eager and in
# CUDA-graph replays; ``B * H`` 16 stays on the 1-CTA route (its eager calls with 8192 keys were not faster beyond the
# identical-kernel controls' noise), and so do the calls of ``B * H`` 16 or more with 4096 keys.  ``PAIR_REGIONS``
# must reproduce it.
MEASURED_COUNTS = (1, 4, 16, 32, 128)
MEASURED_LENGTHS = (256, 512, 1024, 2048, 4096, 8192)
DECIDED_LEAST = {
    "sm_100a": {
        False: {1: 4096, 4: 8192, 16: None, 32: None, 128: 8192},
        True: {1: None, 4: None, 16: None, 32: None, 128: None},
    },
    "sm_103a": {
        False: {1: 2048, 4: 2048, 16: 8192, 32: 8192, 128: 8192},
        True: {1: 2048, 4: 2048, 16: None, 32: 8192, 128: 8192},
    },
    "sm_107a": {
        False: {1: 2048, 4: 2048, 16: 4096, 32: 4096, 128: 4096},
        True: {1: 2048, 4: 2048, 16: 4096, 32: 8192, 128: 8192},
    },
}
# The regions of the pair route whose bounds are measured calls of a later timing rather than values of the crossover
# run (``MEASURED_COUNTS``, ``MEASURED_LENGTHS``), per (architecture, mask): ``(least B * H, most B * H, least Skv)``.
# Each is a region of ``PAIR_REGIONS``; a call inside one is on the pair route whatever its measured neighbours are.
BOUNDED_PAIR_REGIONS = {("sm_103a", True): ((32, 64, 7936),), ("sm_107a", False): ((8, 8, 2048),)}
# Causal calls (``Sq == Skv``) on both sides of each bound of the long-sequence causal regions of ``sm_103a`` (``B * H``
# 32 or more, 8192 keys or more; ``B * H`` 32 to 64, 7936 keys or more), as ((B * H, S), routed on ``sm_103a``): the
# least call inside; ``B * H`` 31, and 16 (the measured neighbour); 7936 keys at ``B * H`` 32 and 64 inside, and at 31
# and 65 outside; 7680 keys; 8320 keys (not a multiple of 256) and 8448 keys there; then more heads and more keys
# inside, 4096 keys outside, and both sides of the region of four heads or fewer beside it.
CAUSAL_PAIR_CALLS = (
    ((32, 8192), True),
    ((31, 8192), False),
    ((16, 8192), False),
    ((32, 7936), True),
    ((64, 7936), True),
    ((31, 7936), False),
    ((65, 7936), False),
    ((32, 7680), False),
    ((32, 8320), False),
    ((32, 8448), True),
    ((256, 8192), True),
    ((4096, 16384), True),
    ((128, 4096), False),
    ((16, 16384), False),
    ((4, 2048), True),
    ((5, 2048), False),
)
# Calls without the mask on both sides of each bound of the region ``(8, 8, 2048)`` of ``sm_107a``, as ((B * H, Sq,
# Skv), routed on ``sm_107a``): ``B * H`` 8 with 2048 keys against 2048, 4096 and 16384 queries and with 3072 keys
# inside; ``B * H`` 7 and 9, and 1792 keys, outside; then the region of all ``B * H`` from 4096 keys beside it.
BOUNDED_PAIR_CALLS = (
    ((8, 4096, 2048), True),
    ((8, 2048, 2048), True),
    ((8, 16384, 2048), True),
    ((8, 4096, 3072), True),
    ((7, 4096, 2048), False),
    ((9, 4096, 2048), False),
    ((8, 4096, 1792), False),
    ((9, 4096, 4096), True),
)
# The shipped bounds of the pair route for a call without the mask with fewer queries than keys, per architecture:
# ``(least B * H, least Sq, least Skv, most Skv / Sq)``, or None (no such call on the pair route).
# ``PAIR_FEWER_QUERIES`` must be this table.
SHIPPED_PAIR_FEWER_QUERIES = {"sm_100a": None, "sm_103a": (2, 4096, 8192, 2), "sm_107a": (2, 4096, 8192, 2)}
# Calls with fewer queries than keys on both sides of each shipped bound, as ((B * H, Sq, Skv), routed where the
# architecture has the bounds (2, 4096, 8192, 2)): the least call inside; B * H at 1; the least call of the earlier
# bounds (B * H 8) and B * H at 7, both inside; 3968 queries (then 8192 keys are also more than twice the queries); 7936
# keys; keys at twice the queries and 256 past it (4096 and 6144 queries); 8320 keys, not a multiple of 256 (against
# 4224 queries), and 8448 keys there; then more heads, more keys and fewer keys per query inside, four heads inside and
# fewer queries outside.
FEWER_QUERIES_CALLS = (
    ((2, 4096, 8192), True),
    ((1, 4096, 8192), False),
    ((8, 4096, 8192), True),
    ((7, 4096, 8192), True),
    ((8, 3968, 8192), False),
    ((8, 4096, 7936), False),
    ((8, 4096, 8448), False),
    ((8, 6144, 12288), True),
    ((8, 6144, 12544), False),
    ((8, 4224, 8320), False),
    ((8, 4224, 8448), True),
    ((256, 4096, 8192), True),
    ((8, 8192, 16384), True),
    ((16, 6144, 8192), True),
    ((4, 4096, 8192), True),
    ((32, 2048, 8192), False),
)
# The decided route of the measured calls with fewer queries than keys (head dimension 128, no mask), as ((B, H, Sq,
# Skv), routed where the architecture has the bounds: ``sm_103a`` and ``sm_107a``).  This is the decision taken from the
# measurements, not a measurement: the routed calls of ``B * H`` 32 or more were faster than 0.1.8 (the 1-CTA route) in
# both replicate runs on SM103 and SM107, and the routed calls of ``B * H`` 2 to 7, measured later, were faster than the
# 1-CTA route there in both replicate runs of the CUDA-graph timing (the comment of ``PAIR_FEWER_QUERIES`` gives their
# eager readings); 32 heads of 1024 queries against 4096 keys and four heads of 2048 queries against 8192 keys were
# not, and stay on the 1-CTA route.  ``PAIR_FEWER_QUERIES`` must reproduce it.
DECIDED_FEWER_QUERIES = (
    ((1, 32, 4096, 8192), True),
    ((2, 32, 4096, 8192), True),
    ((4, 32, 4096, 8192), True),
    ((1, 2, 4096, 8192), True),
    ((2, 2, 4096, 8192), True),
    ((1, 4, 4096, 8192), True),
    ((1, 3, 4096, 8192), True),
    ((1, 5, 4096, 8192), True),
    ((1, 6, 4096, 8192), True),
    ((1, 7, 4096, 8192), True),
    ((1, 2, 8192, 16384), True),
    ((1, 4, 8192, 16384), True),
    ((1, 7, 8192, 16384), True),
    ((1, 32, 1024, 4096), False),
    ((1, 4, 2048, 8192), False),
)


def _inside_fewer_queries(bounds: tuple[int, int, int, int] | None, count: int, Sq: int, Skv: int) -> bool:
    """A call with fewer queries than keys inside the bounds ``(least B * H, least Sq, least Skv, most Skv / Sq)`` of
    the pair route (None: no call), at ``B * H`` ``count``; the key length a multiple of 256 is checked apart."""
    if bounds is None:
        return False
    least_count, least_q, least_kv, most_per_q = bounds
    return count >= least_count and Sq >= least_q and least_kv <= Skv <= most_per_q * Sq


def _inside_bounded_pair(arch: str, causal: bool, count: int, Skv: int) -> bool:
    """A call with at least as many queries as keys inside a region of ``BOUNDED_PAIR_REGIONS`` of its architecture and
    mask, at ``B * H`` ``count`` with ``Skv`` keys; the key length a multiple of 256 is checked apart."""
    regions = BOUNDED_PAIR_REGIONS.get((arch, causal), ())
    return any(least <= count <= most and Skv >= length for least, most, length in regions)


def _pin_route(monkeypatch, pin: bool | None) -> None:
    """The pair regions a test runs under: ``pin`` True, one region holding every call on every architecture and mask
    (the pair route wherever the head dimension, the key length and ``Sq >= Skv`` allow it); False, no region (the
    1-CTA route); None, the shipped ``PAIR_REGIONS``.  ``PAIR_LEAST`` is pinned with them, and with True or False
    ``PAIR_FEWER_QUERIES`` holds no bounds (no call with fewer queries than keys on the pair route) and
    ``QSPLIT_REGION`` no piece (no call on the split route)."""
    if pin is None:
        return
    regions = ((1, None, 2 * cake_jit.BLOCK),) if pin else ()
    least = 2 * cake_jit.BLOCK if pin else None
    for arch in ARCHES:
        monkeypatch.setitem(cake_jit.PAIR_REGIONS, arch, {False: regions, True: regions})
        monkeypatch.setitem(cake_jit.PAIR_LEAST, arch, {False: least, True: least})
        monkeypatch.setitem(cake_jit.PAIR_FEWER_QUERIES, arch, None)
    monkeypatch.setattr(cake_jit, "QSPLIT_REGION", {})


def main_cases(causal: bool, pair: bool = False) -> list[Case]:
    """The main stage's and the backward's cases of one causal flag and route.  The 1-CTA route: the source tests'
    four cases at four heads (the uneven one has more keys than queries without the causal mask, a longer sequence
    with it), then one head and an odd head count.  The pair route (key lengths that are multiples of 256): the 2-CTA
    source tests' cases, at four heads (without the mask also one query tile, more queries than keys and fewer), then
    one head and an odd head count."""
    if pair:
        if causal:
            return [
                Case(1, 4, 256),
                Case(2, 4, 512),
                Case(1, 4, 768),
                Case(3, 4, 1024),
                Case(2, 1, 512),
                Case(2, 5, 512),
            ]
        return [
            Case(1, 4, 256),
            Case(2, 4, 128, 256),
            Case(2, 4, 512),
            Case(1, 4, 384, 512),
            Case(2, 4, 768, 256),
            Case(3, 4, 1024),
            Case(2, 1, 512),
            Case(2, 5, 512),
        ]
    uneven = Case(1, 4, 640) if causal else Case(1, 4, 384, 640)
    odd = Case(2, 5, 640) if causal else Case(2, 5, 384, 640)
    return [Case(1, 4, 128), Case(2, 4, 256), uneven, Case(3, 4, 1024), Case(3, 1, 256), odd]


# The main stage's keys (``RECORD_OF`` keys) and their ids: every variant, then the longest-first key on the cases of
# the causal 1-CTA variant it stands for.
MAIN_KEYS = [*zip(VARIANTS, VARIANT_IDS, strict=True), *((lpt, "d128_causal_lpt") for lpt in LPT_VARIANTS)]
MAIN_PARAMS = [
    pytest.param(key, case, id=f"{key_id}-{case.id}") for key, key_id in MAIN_KEYS for case in main_cases(*key[1:3])
]
# The one-launch kernel's own test cases (one and four heads; more keys than queries, fewer; a long sequence), at each
# head dimension.
FUSED_CASES = (
    Case(1, 1, 128),
    Case(1, 1, 256),
    Case(1, 4, 128),
    Case(2, 4, 256),
    Case(1, 4, 384, 640),
    Case(2, 5, 384, 256),
    Case(3, 4, 1024),
)
FUSED_PARAMS = [pytest.param(D, case, id=f"d{D}-{case.id}") for D in HEAD_DIMS for case in FUSED_CASES]
# The backward's cases: the main stage's, each call on its variant's route (``_pin_route``), with the one-launch route
# turned off (``fused`` False: ``fused_record`` patched to give None).  A pair case with more keys than queries takes
# the 1-CTA route through the backward (under ``_pin_route`` no such call takes the pair route), so its id names the
# variant it runs (``d128``).  Then the one-launch stage's cases at each head dimension without the mask, unpatched
# (``fused`` True: the route ``fused_record`` gives).
BACKWARD_PARAMS = [
    pytest.param(
        D,
        causal,
        pair,
        case,
        False,
        id=f"{VARIANT_IDS[VARIANTS.index((D, causal, pair and case.S >= case.kv))]}-{case.id}",
    )
    for D, causal, pair in VARIANTS
    for case in main_cases(causal, pair)
] + [pytest.param(D, False, False, case, True, id=f"d{D}-fused-{case.id}") for D in HEAD_DIMS for case in FUSED_CASES]
# The postprocess records, by (head dimension, pair).
POST_VARIANTS = ((128, False), (64, False), (128, True))
POST_IDS = ["d128", "d64", "d128_pair"]
# The calls whose launched kernels are observed, each with the regions it runs under (``_pin_route``) and with the
# one-launch route turned off (``fused`` False: ``fused_record`` patched to give None): two (head, batch) pairs of three
# heads and 256 queries and keys for every head dimension and mask, at head dimension 128 both with every call in a pair
# region (the pair route) and with none (the 1-CTA route); 384 keys (an odd key-block count: the 1-CTA route in any
# region) at head dimension 128.  Then one call of two heads and 256 queries and keys per head dimension without the
# mask and with it, unpatched (``fused`` True: the route ``fused_record`` gives), with no pair region (``pin`` False:
# the 1-CTA route when ``fused_record`` gives None).
ROUTE_PARAMS = [
    pytest.param(128, False, Case(2, 3, 256), True, False, id="d128"),
    pytest.param(128, True, Case(2, 3, 256), True, False, id="d128_causal"),
    pytest.param(128, False, Case(2, 3, 256), False, False, id="d128-1cta"),
    pytest.param(128, True, Case(2, 3, 256), False, False, id="d128_causal-1cta"),
    pytest.param(64, False, Case(2, 3, 256), True, False, id="d64"),
    pytest.param(64, True, Case(2, 3, 256), True, False, id="d64_causal"),
    pytest.param(128, False, Case(2, 3, 384), True, False, id="d128-S384"),
    pytest.param(128, True, Case(2, 3, 384), True, False, id="d128_causal-S384"),
    pytest.param(128, False, Case(1, 2, 256), False, True, id="d128-fused"),
    pytest.param(64, False, Case(1, 2, 256), False, True, id="d64-fused"),
    pytest.param(128, True, Case(1, 2, 256), False, True, id="d128_causal-fused"),
    pytest.param(64, True, Case(1, 2, 256), False, True, id="d64_causal-fused"),
]
# The shipped regions on the device (``pin`` None), with the one-launch route turned off (``fused`` False): 8192
# queries and keys at four (head, batch) pairs, on the route ``DECIDED_LEAST`` names for the architecture (the pair
# route without the mask everywhere, with it on sm_103a and sm_107a); 1024 queries and keys at sixteen (head, batch)
# pairs, on the 1-CTA route on every architecture; with the mask at 32 (head, batch) pairs, 8192 queries and keys and
# 7936 (both sides of the length bound 8192 of the long-sequence causal regions), on the route ``DECIDED_LEAST`` names
# for the architecture, except 7936 on sm_103a: the pair route of its region ``(32, 64, 7936)``
# (``BOUNDED_PAIR_REGIONS``).  The key of a call is ``variant(...)`` and then ``main_lpt_variant(...)`` with the
# device's SM count: the longest-first key where the call is on the causal 1-CTA route inside a piece of
# ``MAIN_LPT_REGION`` for the device's (architecture, SM count).  Of these calls only 7936 with the mask on sm_107a with
# 212 SMs (VR200) is: its pieces ``(6, 32, 6272, 12416)`` and ``(8, 32, 4224, 12416)`` hold it.
SHIPPED_ROUTE_PARAMS = [
    pytest.param(128, False, Case(1, 4, 8192), None, False, id="d128-S8192"),
    pytest.param(128, True, Case(1, 4, 8192), None, False, id="d128_causal-S8192"),
    pytest.param(128, False, Case(1, 16, 1024), None, False, id="d128-S1024"),
    pytest.param(128, True, Case(1, 16, 1024), None, False, id="d128_causal-S1024"),
    pytest.param(128, True, Case(1, 32, 8192), None, False, id="d128_causal-H32-S8192"),
    pytest.param(128, True, Case(1, 32, 7936), None, False, id="d128_causal-H32-S7936"),
]
# The source tests' preprocess cases at four heads, then one head and an odd head count.
PRE_CASES = (Case(1, 4, 128), Case(3, 4, 384), Case(2, 4, 1024), Case(2, 1, 256), Case(3, 5, 384))
# The source tests' postprocess cases (one, five and four heads).
POST_CASES = (Case(1, 1, 128), Case(3, 5, 256), Case(2, 4, 1024))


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


# ----------------------------------------------------------------------------------------------------------------
# Without a device


def test_registry_records_are_well_formed() -> None:
    assert tuple(cake_jit.STAGES) == STAGES
    assert tuple(cake_jit.ARCHES) == ARCHES
    assert sorted(cake_jit.HEAD_DIMS) == sorted(HEAD_DIMS)
    assert cake_jit.BLOCK == 128
    assert cake_jit.LIBRARY_PREFIX == "cake_fmha_train"
    prefix = cake_jit.LIBRARY_PREFIX + "_"
    libraries = set()
    for name, rec in cake_jit.MODULES.items():
        assert rec["stage"] in STAGES, name
        assert name == rec["stage"] or name.startswith(rec["stage"] + "_"), name
        # Every variant is delivered for the three architectures.
        assert tuple(rec["arches"]) == ARCHES, (name, rec["arches"])
        assert rec["ffi_entry"] == "run", name
        assert re.fullmatch(re.escape(prefix) + "[0-9a-f]{20}", rec["library"]), (name, rec["library"])
        assert rec["kernel_symbol"] == "kernel_" + rec["library"], name
        launch = rec["launch"]
        assert launch["cooperative"] is False and launch["use_pdl"] is False, name
        # The 2-CTA main kernels (the split builds and the causal FP32 dK / dV build too) run in clusters of two CTAs
        # along x; every other kernel in single-CTA clusters.
        two_cta = name in (*PAIR_MAINS, *SPLIT_MAINS.values(), DKV_F32_OF["bwd_main_2cta_causal"])
        assert tuple(launch["cluster"]) == ((2, 1, 1) if two_cta else (1, 1, 1)), name
        assert tuple(launch["block"]) == (BLOCK_THREADS[rec["stage"]], 1, 1), name
        libraries.add(rec["library"])
    assert len(libraries) == len(cake_jit.MODULES)
    assert set(PAIR_MAINS) | {PAIR_POST} <= set(cake_jit.MODULES)
    # The split records: the main stage writes the FP32 partials in place of dK and dV; the postprocess reads them and
    # writes dQ, dK and dV.
    assert set(SPLIT_MAINS.values()) | set(SPLIT_POSTS.values()) <= set(cake_jit.MODULES)
    for q_split in (2, 4):
        main = {key for kind, key in cake_jit.MODULES[SPLIT_MAINS[q_split]]["arg_plan"] if kind == "buffer"}
        post = {key for kind, key in cake_jit.MODULES[SPLIT_POSTS[q_split]]["arg_plan"] if kind == "buffer"}
        assert {"dK_part", "dV_part"} <= main and not {"dK", "dV"} & main, (q_split, sorted(main))
        assert {"dK_part", "dV_part", "dQ", "dK", "dV"} <= post, (q_split, sorted(post))
    # The one-launch records serve the bwd_fused stage, and no other record does.
    assert dict(cake_jit.FUSED_OF) == FUSED_OF and dict(cake_jit.FUSED_LPT_OF) == FUSED_LPT_OF
    fused = {name for name, rec in cake_jit.MODULES.items() if rec["stage"] == "bwd_fused"}
    assert fused == set(FUSED_OF.values()) | set(FUSED_LPT_OF.values())


def test_routing_table_names_three_records_per_variant() -> None:
    """``RECORD_OF[(head_dim, causal, pair)]`` is the preprocess, main-stage and postprocess record of each variant:
    the preprocess depends on the head dimension only, the postprocess on the head dimension and the route, each
    variant has its own main stage, a 2-CTA main stage goes with the pair-row postprocess and no other (the pair
    route, head dimension 128 only), and every record of the registry serves some variant, is the one-launch record
    of ``FUSED_OF`` or the one-key-block main record, which no variant and no host sequence names, or is an FP32
    dK / dV build of ``DKV_F32_OF``.  A split variant ``(128, False, True, q_split)`` runs the preprocess of head
    dimension 128, the split main stage and the folding postprocess of its ``q_split``.  The longest-first key
    ``(128, True, False, "lpt")`` runs the preprocess and postprocess of the causal 1-CTA variant and the main build
    ``bwd_main_causal_lpt``."""
    table = cake_jit.RECORD_OF
    assert set(table) == set(VARIANTS) | set(SPLIT_VARIANTS) | set(LPT_VARIANTS)
    for variant in SPLIT_VARIANTS:
        q_split = variant[3]
        want = (table[(128, False, False)][0], SPLIT_MAINS[q_split], SPLIT_POSTS[q_split])
        assert table[variant] == want, (variant, table[variant])
    for natural, lpt in MAIN_LPT_OF.items():
        pre, _, post = table[natural]
        assert table[lpt] == (pre, MAIN_LPT_RECORD, post), (lpt, table[lpt])
    assert len({names[1] for names in table.values()}) == len(table)
    used = set()
    for variant, names in table.items():
        assert tuple(cake_jit.MODULES[name]["stage"] for name in names) == CLOSURE_STAGES, (variant, names)
        used.update(names)
    for D, causal, pair in VARIANTS:
        assert table[(D, causal, pair)][0] == table[(D, False, False)][0], (D, causal, pair)
        assert table[(D, causal, pair)][2] == table[(D, False, pair)][2], (D, causal, pair)
        _, main, post = table[(D, causal, pair)]
        assert (main in PAIR_MAINS) == (post == PAIR_POST) == pair, (D, causal, pair)
        assert D == 128 or not pair, (D, causal, pair)
    assert table[(64, False, False)][0] != table[(128, False, False)][0]
    assert len({table[variant][2] for variant in VARIANTS}) == 3
    assert len({table[variant][1] for variant in VARIANTS}) == len(VARIANTS)
    one_launch = set(cake_jit.FUSED_OF.values()) | set(cake_jit.FUSED_LPT_OF.values())
    assert used.isdisjoint(one_launch)
    assert cake_jit.DIRECT_RECORD not in used | one_launch
    assert used | one_launch | set(cake_jit.DKV_F32_OF.values()) | {cake_jit.DIRECT_RECORD} == set(cake_jit.MODULES)
    # The host sequence of each variant runs its three records, in order, on the three architectures.
    assert set(cake_jit.SEQUENCES) == set(table)
    for variant, sequence in cake_jit.SEQUENCES.items():
        assert tuple(sequence["records"]) == tuple(table[variant]), variant
        assert tuple(sequence["arches"]) == ARCHES, variant
        assert set(sequence["records"]).isdisjoint(one_launch), variant
    assert len({sequence["library"] for sequence in cake_jit.SEQUENCES.values()}) == len(table)


def test_the_fp32_dkv_builds_of_the_causal_main_records() -> None:
    """``DKV_F32_OF`` maps exactly the main records of the causal ``RECORD_OF`` variants (``DKV_F32_VARIANTS``) to
    their FP32 dK / dV builds, each named ``<main>_dkvf32``: a ``MODULES`` record of stage ``bwd_main`` on the main
    record's architectures with its kernel parameters, which its stage launcher passes positionally.  No ``RECORD_OF``
    variant and no host sequence names one.  The longest-first key has none: a ``dkv_fp32=True`` call takes the key
    of ``variant``."""
    assert {variant for variant in cake_jit.RECORD_OF if variant[1]} == set(DKV_F32_VARIANTS) | set(LPT_VARIANTS)
    assert all(cake_jit.RECORD_OF[lpt][1] not in DKV_F32_OF for lpt in LPT_VARIANTS)
    assert dict(cake_jit.DKV_F32_OF) == DKV_F32_OF
    assert set(DKV_F32_OF) == {cake_jit.RECORD_OF[variant][1] for variant in DKV_F32_VARIANTS}
    named = {name for names in cake_jit.RECORD_OF.values() for name in names}
    named |= {name for sequence in cake_jit.SEQUENCES.values() for name in sequence["records"]}
    for main, f32 in DKV_F32_OF.items():
        assert f32 == main + "_dkvf32" and f32 not in named, (main, f32)
        assert f32 in cake_jit.MODULES, f"{f32} is not a record of MODULES"
        assert cake_jit.MODULES[f32]["stage"] == "bwd_main", f32
        assert cake_jit.MODULES[f32]["arches"] == cake_jit.MODULES[main]["arches"], f32
        assert cake_backend.parameters(f32) == cake_backend.parameters(main), f32
        assert cake_backend._positional(f32, "bwd_main"), f32


def test_no_record_is_delivered_outside_the_architectures() -> None:
    for name, rec in cake_jit.MODULES.items():
        for arch in ARCHES:
            assert cake_backend.library_name(name, arch) == f"{rec['library']}_{arch}"
        for arch in ("sm_110a", "sm_90a", "sm_120a"):
            with pytest.raises(RuntimeError):
                cake_backend.library_name(name, arch)


def test_the_route_of_a_call() -> None:
    """``variant(D, causal, *, batch, heads, seqlen_q, seqlen_kv, arch)`` is the ``RECORD_OF`` key of a call: ``(D,
    causal, pair)`` with ``pair`` True for head dimension 128, a key length that is a multiple of 256 (an even key-block
    count: the 2-CTA kernel's CTA pairs), and either at least as many queries as keys and ``B * H`` and ``Skv`` in a
    region of ``PAIR_REGIONS[arch][causal]`` (each call of ``CAUSAL_PAIR_CALLS`` on its side of each bound of the
    long-sequence causal regions of ``sm_103a``, and of ``BOUNDED_PAIR_CALLS`` of the region ``(8, 8, 2048)`` of
    ``sm_107a``), or no mask and fewer queries than keys within the bounds
    ``PAIR_FEWER_QUERIES[arch]`` (the shipped table ``SHIPPED_PAIR_FEWER_QUERIES``; each call of
    ``FEWER_QUERIES_CALLS`` on its side of each bound), False otherwise (every head-dimension 64 call, every odd
    key-block count, every other call with more keys than queries).  Every bound is a measured value (outside the
    regions of ``BOUNDED_PAIR_REGIONS``, a value of the crossover run) and ``PAIR_LEAST`` the least length of each
    table; every measured crossover call is on its decided route (``DECIDED_LEAST``), and so is every measured call
    with fewer queries than keys (``DECIDED_FEWER_QUERIES``); a longer call stays on the pair route; an unmeasured
    ``B * H`` or length is on it exactly where its measured neighbours are or a region of ``BOUNDED_PAIR_REGIONS``
    holds it; a call with at least as many queries as keys takes the route of ``PAIR_REGIONS`` alone.  All on the
    shipped tables: a call that a piece of the shipped split region holds (``qsplit_piece``, which follows the suite's
    rule on ``SHIPPED_QSPLIT_REGION``) takes the split variant ``(128, False, True, q_split)`` of that piece instead
    (``test_the_split_route_of_a_call`` checks the split rule).  Such a call has one batch, so its key above is read on
    the call with ``B * H`` batches and one head, which no piece holds unless ``B * H`` is 1 (then the split variant,
    whose ``pair`` is True).  A call whose ``(B * H, Sq, Skv)`` is a size of the shipped table of split calls
    ``SHIPPED_QSPLIT_WIDE`` (head dimension 128, no mask) takes the split variant of its listed ``q_split`` as one batch
    and as ``B * H`` batches of one head (``test_the_wide_split_calls`` checks that table)."""
    assert set(cake_jit.PAIR_REGIONS) == set(ARCHES) and set(cake_jit.PAIR_LEAST) == set(ARCHES)
    assert dict(cake_jit.PAIR_FEWER_QUERIES) == SHIPPED_PAIR_FEWER_QUERIES
    for (arch, causal), bounded in BOUNDED_PAIR_REGIONS.items():
        assert set(bounded) <= set(cake_jit.PAIR_REGIONS[arch][causal]), (arch, causal, bounded)
    for arch, regions in cake_jit.PAIR_REGIONS.items():
        assert set(regions) == {False, True}, arch
        for causal, boxes in regions.items():
            assert type(boxes) is tuple, (arch, causal)
            for least, most, length in boxes:
                assert most is None or most >= least, (arch, causal, least, most)
                if (least, most, length) in BOUNDED_PAIR_REGIONS.get((arch, causal), ()):
                    continue
                assert least in MEASURED_COUNTS and (most is None or most in MEASURED_COUNTS), (arch, causal)
                assert length in MEASURED_LENGTHS, (arch, causal, length)
            assert cake_jit.PAIR_LEAST[arch][causal] == min((box[2] for box in boxes), default=None), (arch, causal)
    with pytest.raises(TypeError):  # every argument after ``causal`` is keyword-only
        cake_jit.variant(128, False, 1, 1, 256, 256, ARCHES[0])

    def held(
        arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool
    ) -> tuple[int, int, int, int, int, bool] | None:
        """The piece of the shipped split region that holds a call (``qsplit_piece``), or None."""
        piece = cake_jit.qsplit_piece(arch, B, H, Sq, Skv, D, causal)
        assert piece == _qsplit_piece(SHIPPED_QSPLIT_REGION[arch], B, H, Sq, Skv, D, causal), (arch, B, H, Sq, Skv, D)
        return piece

    def pair(arch: str, causal: bool, count: int, Sq: int, Skv: int) -> bool:
        found = cake_jit.variant(128, causal, batch=1, heads=count, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
        swapped = cake_jit.variant(128, causal, batch=count, heads=1, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
        piece = held(arch, 1, count, Sq, Skv, 128, causal)
        if piece is None:
            assert found == swapped, (arch, causal, count, Sq, Skv)
        else:
            # The one-batch call takes the split variant of its piece; the call of ``count`` batches and one head
            # (which no piece holds when ``count`` is more than 1) keeps the key of its ``B * H``.
            assert found == (128, False, True, piece[0]), (arch, causal, count, Sq, Skv, found)
            assert count == 1 or held(arch, count, 1, Sq, Skv, 128, causal) is None, (arch, count, Sq, Skv)
        return swapped[2]

    step = 2 * cake_jit.BLOCK
    # The causal calls on both sides of each bound of the long-sequence causal region of sm_103a, each on its side, and
    # the same calls at head dimension 64 on the 1-CTA route.
    for (count, S), routed in CAUSAL_PAIR_CALLS:
        assert pair("sm_103a", True, count, S, S) == routed, (count, S)
        found = cake_jit.variant(64, True, batch=1, heads=count, seqlen_q=S, seqlen_kv=S, arch="sm_103a")
        assert found == (64, True, False), (count, S, found)
    # The calls without the mask on both sides of each bound of the region (8, 8, 2048) of sm_107a, each on its side,
    # and the same calls at head dimension 64 on the 1-CTA route.
    for (count, Sq, Skv), routed in BOUNDED_PAIR_CALLS:
        assert pair("sm_107a", False, count, Sq, Skv) == routed, (count, Sq, Skv)
        found = cake_jit.variant(64, False, batch=1, heads=count, seqlen_q=Sq, seqlen_kv=Skv, arch="sm_107a")
        assert found == (64, False, False), (count, Sq, Skv, found)
    for arch in ARCHES:
        bounds = SHIPPED_PAIR_FEWER_QUERIES[arch]
        # Fewer queries than keys: each call on its side of each bound where the architecture has the bounds, and no
        # call on the pair route with the mask, at head dimension 64 or where the architecture has no bounds.
        for (count, Sq, Skv), routed in FEWER_QUERIES_CALLS:
            inside = Skv % step == 0 and _inside_fewer_queries((2, 4096, 8192, 2), count, Sq, Skv)
            assert Sq < Skv and routed == inside, (count, Sq, Skv)
            assert pair(arch, False, count, Sq, Skv) == (bounds is not None and routed), (arch, count, Sq, Skv)
            assert not pair(arch, True, count, Sq, Skv), (arch, count, Sq, Skv)
            found = cake_jit.variant(64, False, batch=1, heads=count, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
            assert found == (64, False, False), (arch, count, Sq, Skv, found)
        # Every measured call with fewer queries than keys on its decided route.
        for (B, H, Sq, Skv), routed in DECIDED_FEWER_QUERIES:
            found = cake_jit.variant(128, False, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
            assert Sq < Skv and found == (128, False, bounds is not None and routed), (arch, B, H, Sq, Skv, found)
        for causal in (False, True):
            for count, least in DECIDED_LEAST[arch][causal].items():
                for S in MEASURED_LENGTHS:
                    expected = least is not None and S >= least
                    assert pair(arch, causal, count, S, S) == expected, (arch, causal, count, S)
            for count in (1, 32, 128):
                assert not pair(arch, False, count, 128, 8192), (arch, count)
                assert not pair(arch, False, count, 8192, 256), (arch, count)
            # Every call: the head dimension, the key-block count, Sq >= Skv and the regions decide the route, and with
            # fewer queries than keys the mask and the bounds; a call that the shipped split region holds takes the
            # split variant of its piece, and the call of as many batches and one head the key of the regions.
            for D in HEAD_DIMS:
                for count in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 256):
                    for blocks in range(1, 70):
                        Skv = blocks * cake_jit.BLOCK
                        for Sq in (Skv,) if causal else (Skv, 128, 2048, 3968, 4096, 6144, 8192, 16384):
                            found = cake_jit.variant(
                                D, causal, batch=1, heads=count, seqlen_q=Sq, seqlen_kv=Skv, arch=arch
                            )
                            if Sq >= Skv:
                                inside = any(
                                    least <= count and (most is None or count <= most) and Skv >= length
                                    for least, most, length in cake_jit.PAIR_REGIONS[arch][causal]
                                )
                            else:
                                inside = not causal and _inside_fewer_queries(bounds, count, Sq, Skv)
                            expected = (D, causal, D == 128 and blocks % 2 == 0 and inside)
                            piece = held(arch, 1, count, Sq, Skv, D, causal)
                            if piece is not None:
                                assert found == (128, False, True, piece[0]), (D, causal, count, Sq, Skv, arch, found)
                                assert found in cake_jit.RECORD_OF, found
                                if count == 1:
                                    continue
                                found = cake_jit.variant(
                                    D, causal, batch=count, heads=1, seqlen_q=Sq, seqlen_kv=Skv, arch=arch
                                )
                            wide = (SHIPPED_QSPLIT_WIDE[arch] or {}).get((count, Sq, Skv))
                            if D == 128 and not causal and wide is not None:
                                # A size of the shipped table of split calls: its split in every batch split.
                                assert found == (128, False, True, wide), (count, Sq, Skv, arch, found)
                                continue
                            assert found == expected, (D, causal, count, Sq, Skv, arch, found)
                            assert type(found[1]) is bool and type(found[2]) is bool, found
                            assert found in cake_jit.RECORD_OF, found
            # A longer call stays on the pair route; a call with more queries than keys takes the route of its key
            # length (or, with one head inside a split piece, the split variant, whose ``pair`` is True) and one with
            # twice as many keys as queries the pair route exactly within the bounds; an unmeasured B * H or length is
            # on the pair route exactly where its measured neighbours are (the largest measured value stands for every
            # larger one) or a region of ``BOUNDED_PAIR_REGIONS`` holds it.
            for count in range(1, 300):
                below = max(c for c in MEASURED_COUNTS if c <= count)
                above = min((c for c in MEASURED_COUNTS if c >= count), default=below)
                for S in range(step, 16385, step):
                    on = pair(arch, causal, count, S, S)
                    shorter = max(s for s in MEASURED_LENGTHS if s <= S)
                    longer = min((s for s in MEASURED_LENGTHS if s >= S), default=shorter)
                    around = all(pair(arch, causal, c, s, s) for c in (below, above) for s in (shorter, longer))
                    assert on == (around or _inside_bounded_pair(arch, causal, count, S)), (arch, causal, count, S)
                    if on:
                        assert pair(arch, causal, count, S + step, S + step), (arch, causal, count, S)
                    if not causal:
                        split = count == 1 and held(arch, 1, 1, 2 * S, S, 128, False) is not None
                        assert pair(arch, causal, count, 2 * S, S) == on or split, (arch, count, S)
                        fewer = _inside_fewer_queries(bounds, count, S, 2 * S)
                        assert pair(arch, causal, count, S, 2 * S) == fewer, (arch, count, S)


# Calls on both sides of each bound of the region of one piece (max_ctas, s_max, skv_any, skv_per_sq) =
# (64, 1024, 512, 2), as ((B, H, Sq, Skv), routed): the CTAs of the one-launch grid B * H * (Sq / 128 + Skv / 128) at
# 63, 64 and 66; the longer sequence at 1024 and 1152; the key length at 512 and 640 against 128 queries; the key length
# at twice and past twice 384 queries.
FUSED_REGION_PROBE = ((64, 1024, 512, 2),)
FUSED_REGION_CALLS = (
    ((21, 1, 128, 256), True),
    ((22, 1, 128, 256), False),
    ((32, 1, 128, 128), True),
    ((33, 1, 128, 128), False),
    ((1, 32, 128, 128), True),
    ((1, 33, 128, 128), False),
    ((1, 1, 1024, 128), True),
    ((1, 1, 1152, 128), False),
    ((1, 1, 512, 1024), True),
    ((1, 1, 640, 1152), False),
    ((1, 1, 128, 512), True),
    ((1, 1, 128, 640), False),
    ((1, 1, 384, 768), True),
    ((1, 1, 384, 896), False),
)
# A region of two pieces: the piece above and (192, 512, 128, 0).  Calls as ((B, H, Sq, Skv), routed): inside both
# pieces; inside the first piece only; inside the second piece only, outside the first one by its CTAs, on the inner
# side of each bound of the second piece (the CTAs at 192 with 256 queries and 128 keys and with 128 queries and keys,
# the longer sequence at 512, the key length at 128); outside both pieces, one step past each bound of the second piece
# (the CTAs at 195 and 194, the longer sequence at 640, 256 keys against 128 queries and against 512 queries).
FUSED_REGION_PROBE_TWO = ((64, 1024, 512, 2), (192, 512, 128, 0))
FUSED_REGION_TWO_CALLS = (
    ((1, 1, 128, 128), True),
    ((1, 1, 128, 512), True),
    ((1, 33, 128, 128), True),
    ((1, 64, 256, 128), True),
    ((1, 65, 256, 128), False),
    ((2, 48, 128, 128), True),
    ((97, 1, 128, 128), False),
    ((1, 32, 512, 128), True),
    ((1, 32, 640, 128), False),
    ((1, 40, 256, 128), True),
    ((1, 40, 128, 256), False),
    ((1, 16, 512, 256), False),
)


def _region_record(*args):
    """``fused_record`` read as the one-launch region: a ``FUSED_LPT_OF`` record stands for its ``FUSED_OF`` record."""
    found = cake_jit.fused_record(*args)
    return LPT_STANDS_FOR.get(found, found)


def test_the_one_launch_route_of_a_call(monkeypatch) -> None:
    """``fused_record(arch, B, H, Sq, Skv, D, causal)`` is ``FUSED_OF[(D, causal)]`` for a call without the mask
    inside the region ``FUSED_REGION[(arch, D)]``, a tuple of one or more pieces ``(max_ctas, s_max, skv_any,
    skv_per_sq)``: inside a piece when ``B * H * (Sq / 128 + Skv / 128) <= max_ctas``, ``max(Sq, Skv) <= s_max`` and
    ``Skv <= skv_any`` or ``Skv <= skv_per_sq * Sq``, and inside the region when inside any of its pieces; None
    otherwise and wherever the region is None.  ``FUSED_REGION`` routes no causal call: with no causal region
    (``FUSED_CAUSAL_REGION`` None everywhere) every causal call is None, and with the shipped causal regions a causal
    call takes the route of its causal region whatever ``FUSED_REGION`` holds.  Checked on region tables with one entry
    set to one piece of distinct bounds, every call on both sides of each bound, and to two pieces, a call inside only
    the second piece routed and a call outside both not; and on the shipped table."""
    assert dict(cake_jit.FUSED_OF) == FUSED_OF
    shipped = dict(cake_jit.FUSED_REGION)
    shipped_causal = dict(cake_jit.FUSED_CAUSAL_REGION)
    assert set(shipped) == {(arch, D) for arch in ARCHES for D in HEAD_DIMS}
    calls = [shape for shape, _ in FUSED_REGION_CALLS]

    def causal_routed(arch: str, D: int, B: int, H: int, Sq: int, Skv: int) -> str | None:
        """The record the shipped causal regions give a causal call."""
        region = shipped_causal[(arch, D)] or ()
        inside = Sq == Skv and any(_inside_causal_piece(piece, B, H, Sq, Skv) for piece in region)
        return FUSED_OF[(D, True)] if inside else None

    for (arch, D), region in shipped.items():
        assert region is None or (type(region) is tuple and len(region) >= 1), (arch, D)
        for piece in region or ():
            assert type(piece) is tuple and len(piece) == 4, (arch, D, piece)
            assert all(type(n) is int and n >= 0 for n in piece), (arch, D, piece)
        for B, H, Sq, Skv in calls:
            found = _region_record(arch, B, H, Sq, Skv, D, True)
            assert found == causal_routed(arch, D, B, H, Sq, Skv), (arch, D, B, H, Sq, Skv, found)
            if region is None:
                assert _region_record(arch, B, H, Sq, Skv, D, False) is None, (arch, D, B, H, Sq, Skv)
    probes = ((FUSED_REGION_PROBE, FUSED_REGION_CALLS), (FUSED_REGION_PROBE_TWO, FUSED_REGION_TWO_CALLS))
    for no_causal in (False, True):
        causal_table = dict.fromkeys(shipped_causal) if no_causal else shipped_causal
        monkeypatch.setattr(cake_jit, "FUSED_CAUSAL_REGION", causal_table)
        for probe, probe_calls in probes:
            for arch in ARCHES:
                for D in HEAD_DIMS:
                    table = dict.fromkeys(shipped)
                    table[(arch, D)] = probe
                    monkeypatch.setattr(cake_jit, "FUSED_REGION", table)
                    for (B, H, Sq, Skv), routed in probe_calls:
                        found = _region_record(arch, B, H, Sq, Skv, D, False)
                        want = FUSED_OF[(D, False)] if routed else None
                        assert found == want, (probe, arch, D, B, H, Sq, Skv, found)
                        found = _region_record(arch, B, H, Sq, Skv, D, True)
                        want = None if no_causal else causal_routed(arch, D, B, H, Sq, Skv)
                        assert found == want, (no_causal, arch, D, B, H, Sq, Skv, found)
                        for other in table:
                            if other != (arch, D):
                                assert _region_record(other[0], B, H, Sq, Skv, other[1], False) is None, other


# The shipped regions of the one-launch route, per (architecture, head dimension): the pieces ``(max_ctas, s_max,
# skv_any, skv_per_sq)`` of each region.  ``FUSED_REGION`` must be this table.
SHIPPED_FUSED_REGION = {
    ("sm_100a", 128): (
        (152, 2048, 512, 1),
        (190, 1024, 256, 0),
        (152, 1024, 0, 3),
        (640, 512, 256, 0),
        (301, 1024, 128, 0),
        (128, 8192, 0, 1),
    ),
    ("sm_100a", 64): (
        (152, 2048, 512, 2),
        (190, 1024, 256, 0),
        (152, 1024, 0, 6),
        (606, 256, 128, 0),
        (212, 256, 0, 1),
    ),
    ("sm_103a", 128): (
        (152, 2048, 512, 1),
        (190, 1024, 256, 0),
        (152, 1024, 0, 3),
        (303, 512, 256, 0),
        (301, 1024, 128, 0),
        (128, 8192, 0, 1),
    ),
    ("sm_103a", 64): (
        (204, 2048, 256, 0),
        (156, 512, 0, 2),
        (256, 1024, 128, 0),
        (152, 1024, 512, 3),
        (152, 2048, 0, 1),
    ),
    ("sm_107a", 128): (
        (256, 2048, 512, 0),
        (320, 1024, 256, 0),
        (423, 512, 256, 0),
        (210, 2048, 768, 2),
        (423, 1024, 128, 0),
        (128, 8192, 0, 1),
    ),
    ("sm_107a", 64): (
        (212, 2048, 512, 2),
        (210, 1024, 0, 6),
        (423, 512, 256, 0),
        (320, 1024, 256, 0),
        (423, 1024, 128, 0),
    ),
}
# Calls on both sides of each bound of each shipped piece, as ((B, H, Sq, Skv), inside the piece), every other bound of
# the piece held: the CTAs of the one-launch grid at the most CTAs within max_ctas and one step past it, at 128 and at
# 256 queries and keys (256 queries and 128 keys where the piece holds no 256 keys); the longer sequence at s_max and
# 128 past it (the queries, and with skv_per_sq > 0 the keys too); with skv_any > 0 the key length at skv_any and 128
# past it against 128 queries; the key length at skv_per_sq times the queries and 128 past it, above skv_any, or with
# skv_per_sq 0 at skv_any and 128 past it against s_max queries (a call listed once per piece).  A call outside one
# piece may lie inside another piece of the same region; the call is routed when it is inside any piece of the region.
SHIPPED_FUSED_CALLS = {
    (152, 2048, 512, 1): (
        ((1, 76, 128, 128), True),
        ((77, 1, 128, 128), False),
        ((2, 19, 256, 256), True),
        ((3, 13, 256, 256), False),
        ((1, 1, 2048, 128), True),
        ((1, 1, 2176, 128), False),
        ((1, 1, 2048, 2048), True),
        ((1, 1, 2176, 2176), False),
        ((1, 1, 128, 512), True),
        ((1, 1, 128, 640), False),
        ((1, 1, 640, 640), True),
        ((1, 1, 640, 768), False),
    ),
    (152, 2048, 512, 2): (
        ((1, 76, 128, 128), True),
        ((77, 1, 128, 128), False),
        ((2, 19, 256, 256), True),
        ((3, 13, 256, 256), False),
        ((1, 1, 2048, 128), True),
        ((1, 1, 2176, 128), False),
        ((1, 1, 2048, 2048), True),
        ((1, 1, 2176, 2176), False),
        ((1, 1, 128, 512), True),
        ((1, 1, 128, 640), False),
        ((1, 1, 384, 768), True),
        ((1, 1, 384, 896), False),
    ),
    (204, 2048, 256, 0): (
        ((1, 102, 128, 128), True),
        ((103, 1, 128, 128), False),
        ((3, 17, 256, 256), True),
        ((4, 13, 256, 256), False),
        ((1, 1, 2048, 128), True),
        ((1, 1, 2176, 128), False),
        ((1, 1, 128, 256), True),
        ((1, 1, 128, 384), False),
        ((1, 1, 2048, 256), True),
        ((1, 1, 2048, 384), False),
    ),
    (256, 2048, 512, 0): (
        ((1, 128, 128, 128), True),
        ((129, 1, 128, 128), False),
        ((4, 16, 256, 256), True),
        ((5, 13, 256, 256), False),
        ((1, 1, 2048, 128), True),
        ((1, 1, 2176, 128), False),
        ((1, 1, 128, 512), True),
        ((1, 1, 128, 640), False),
        ((1, 1, 2048, 512), True),
        ((1, 1, 2048, 640), False),
    ),
    (212, 2048, 512, 2): (
        ((1, 106, 128, 128), True),
        ((107, 1, 128, 128), False),
        ((1, 53, 256, 256), True),
        ((2, 27, 256, 256), False),
        ((1, 1, 2048, 128), True),
        ((1, 1, 2176, 128), False),
        ((1, 1, 2048, 2048), True),
        ((1, 1, 2176, 2176), False),
        ((1, 1, 128, 512), True),
        ((1, 1, 128, 640), False),
        ((1, 1, 384, 768), True),
        ((1, 1, 384, 896), False),
    ),
    (190, 1024, 256, 0): (
        ((1, 95, 128, 128), True),
        ((96, 1, 128, 128), False),
        ((1, 47, 256, 256), True),
        ((2, 24, 256, 256), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 128, 256), True),
        ((1, 1, 128, 384), False),
        ((1, 1, 1024, 256), True),
        ((1, 1, 1024, 384), False),
    ),
    (152, 1024, 0, 6): (
        ((1, 76, 128, 128), True),
        ((77, 1, 128, 128), False),
        ((2, 19, 256, 256), True),
        ((3, 13, 256, 256), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 1024, 1024), True),
        ((1, 1, 1152, 1152), False),
        ((1, 1, 128, 768), True),
        ((1, 1, 128, 896), False),
    ),
    (152, 1024, 0, 3): (
        ((1, 76, 128, 128), True),
        ((77, 1, 128, 128), False),
        ((2, 19, 256, 256), True),
        ((3, 13, 256, 256), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 1024, 1024), True),
        ((1, 1, 1152, 1152), False),
        ((1, 1, 128, 384), True),
        ((1, 1, 128, 512), False),
    ),
    (156, 512, 0, 2): (
        ((1, 78, 128, 128), True),
        ((79, 1, 128, 128), False),
        ((3, 13, 256, 256), True),
        ((2, 20, 256, 256), False),
        ((1, 1, 512, 128), True),
        ((1, 1, 640, 128), False),
        ((1, 1, 512, 512), True),
        ((1, 1, 640, 640), False),
        ((1, 1, 128, 256), True),
        ((1, 1, 128, 384), False),
    ),
    (256, 1024, 128, 0): (
        ((1, 128, 128, 128), True),
        ((129, 1, 128, 128), False),
        ((1, 85, 256, 128), True),
        ((2, 43, 256, 128), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 128, 128), True),
        ((1, 1, 128, 256), False),
        ((1, 1, 1024, 256), False),
    ),
    (320, 1024, 256, 0): (
        ((1, 160, 128, 128), True),
        ((161, 1, 128, 128), False),
        ((4, 20, 256, 256), True),
        ((3, 27, 256, 256), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 128, 256), True),
        ((1, 1, 128, 384), False),
        ((1, 1, 1024, 256), True),
        ((1, 1, 1024, 384), False),
    ),
    (423, 512, 256, 0): (
        ((1, 211, 128, 128), True),
        ((212, 1, 128, 128), False),
        ((3, 35, 256, 256), True),
        ((2, 53, 256, 256), False),
        ((1, 1, 512, 128), True),
        ((1, 1, 640, 128), False),
        ((1, 1, 128, 256), True),
        ((1, 1, 128, 384), False),
        ((1, 1, 512, 256), True),
        ((1, 1, 512, 384), False),
    ),
    (210, 1024, 0, 6): (
        ((1, 105, 128, 128), True),
        ((106, 1, 128, 128), False),
        ((4, 13, 256, 256), True),
        ((1, 53, 256, 256), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 1024, 1024), True),
        ((1, 1, 1152, 1152), False),
        ((1, 1, 128, 768), True),
        ((1, 1, 128, 896), False),
    ),
    (640, 512, 256, 0): (
        ((1, 320, 128, 128), True),
        ((321, 1, 128, 128), False),
        ((1, 160, 256, 256), True),
        ((161, 1, 256, 256), False),
        ((1, 1, 512, 128), True),
        ((1, 1, 640, 128), False),
        ((1, 1, 128, 256), True),
        ((1, 1, 128, 384), False),
        ((1, 1, 512, 256), True),
        ((1, 1, 512, 384), False),
    ),
    (301, 1024, 128, 0): (
        ((1, 150, 128, 128), True),
        ((151, 1, 128, 128), False),
        ((1, 100, 256, 128), True),
        ((101, 1, 256, 128), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 128, 128), True),
        ((1, 1, 128, 256), False),
        ((1, 1, 1024, 256), False),
    ),
    (606, 256, 128, 0): (
        ((1, 303, 128, 128), True),
        ((304, 1, 128, 128), False),
        ((1, 202, 256, 128), True),
        ((203, 1, 256, 128), False),
        ((1, 1, 256, 128), True),
        ((1, 1, 384, 128), False),
        ((1, 1, 128, 128), True),
        ((1, 1, 128, 256), False),
        ((1, 1, 256, 256), False),
    ),
    (212, 256, 0, 1): (
        ((1, 106, 128, 128), True),
        ((107, 1, 128, 128), False),
        ((1, 53, 256, 256), True),
        ((2, 27, 256, 256), False),
        ((1, 1, 256, 128), True),
        ((1, 1, 384, 128), False),
        ((1, 1, 256, 256), True),
        ((1, 1, 384, 384), False),
        ((1, 1, 128, 128), True),
        ((1, 1, 128, 256), False),
    ),
    (303, 512, 256, 0): (
        ((1, 151, 128, 128), True),
        ((152, 1, 128, 128), False),
        ((1, 75, 256, 256), True),
        ((76, 1, 256, 256), False),
        ((1, 1, 512, 128), True),
        ((1, 1, 640, 128), False),
        ((1, 1, 128, 256), True),
        ((1, 1, 128, 384), False),
        ((1, 1, 512, 256), True),
        ((1, 1, 512, 384), False),
    ),
    (152, 1024, 512, 3): (
        ((1, 76, 128, 128), True),
        ((77, 1, 128, 128), False),
        ((2, 19, 256, 256), True),
        ((3, 13, 256, 256), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 1024, 1024), True),
        ((1, 1, 1152, 1152), False),
        ((1, 1, 128, 512), True),
        ((1, 1, 128, 640), False),
        ((1, 1, 256, 768), True),
        ((1, 1, 256, 896), False),
    ),
    (152, 2048, 0, 1): (
        ((1, 76, 128, 128), True),
        ((77, 1, 128, 128), False),
        ((2, 19, 256, 256), True),
        ((3, 13, 256, 256), False),
        ((1, 1, 2048, 128), True),
        ((1, 1, 2176, 128), False),
        ((1, 1, 2048, 2048), True),
        ((1, 1, 2176, 2176), False),
        ((1, 1, 128, 128), True),
        ((1, 1, 128, 256), False),
    ),
    (210, 2048, 768, 2): (
        ((1, 105, 128, 128), True),
        ((106, 1, 128, 128), False),
        ((4, 13, 256, 256), True),
        ((1, 53, 256, 256), False),
        ((1, 1, 2048, 128), True),
        ((1, 1, 2176, 128), False),
        ((1, 1, 2048, 2048), True),
        ((1, 1, 2176, 2176), False),
        ((1, 1, 128, 768), True),
        ((1, 1, 128, 896), False),
        ((1, 1, 512, 1024), True),
        ((1, 1, 512, 1152), False),
    ),
    (423, 1024, 128, 0): (
        ((1, 211, 128, 128), True),
        ((212, 1, 128, 128), False),
        ((1, 141, 256, 128), True),
        ((142, 1, 256, 128), False),
        ((1, 1, 1024, 128), True),
        ((1, 1, 1152, 128), False),
        ((1, 1, 128, 128), True),
        ((1, 1, 128, 256), False),
        ((1, 1, 1024, 256), False),
    ),
    (128, 8192, 0, 1): (
        ((1, 64, 128, 128), True),
        ((65, 1, 128, 128), False),
        ((1, 32, 256, 256), True),
        ((33, 1, 256, 256), False),
        ((1, 1, 8192, 128), True),
        ((1, 1, 8320, 128), False),
        ((1, 1, 8192, 8192), True),
        ((1, 1, 8320, 8320), False),
        ((1, 1, 128, 128), True),
        ((1, 1, 128, 256), False),
    ),
}
# The benchmark's long rows ``T1`` to ``T4``, 8192 queries and keys, as (B, H, D, causal).
LONG_ROWS = ((4, 32, 128, False), (4, 32, 128, True), (8, 32, 64, False), (8, 32, 64, True))
# The decided route of the measured long calls (head dimension 128, no mask, 4096 or 8192 queries and keys, up to four
# heads), as ((B, H, Sq, Skv), routed) on every architecture.  This is the decision taken from the measurement, not a
# measurement: the routed calls (128 CTAs or fewer) were faster on the one-launch route than 0.1.8 (the three-kernel
# routes) in both replicate runs on SM100, SM103 and SM107; the calls on 256 CTAs or more were slower there and stay on
# the three-kernel routes.  ``FUSED_REGION`` must reproduce it.
DECIDED_LONG_CALLS = (
    ((1, 1, 4096, 4096), True),
    ((1, 1, 8192, 4096), True),
    ((1, 2, 4096, 4096), True),
    ((1, 2, 8192, 8192), False),
    ((1, 4, 8192, 4096), False),
    ((1, 4, 8192, 8192), False),
)


def _inside_piece(piece: tuple[int, int, int, int], B: int, H: int, Sq: int, Skv: int) -> bool:
    """A call without the mask inside one piece ``(max_ctas, s_max, skv_any, skv_per_sq)`` of a region."""
    max_ctas, s_max, skv_any, skv_per_sq = piece
    fits = B * H * (Sq // 128 + Skv // 128) <= max_ctas and max(Sq, Skv) <= s_max
    return fits and (Skv <= skv_any or Skv <= skv_per_sq * Sq)


def _inside_causal_piece(piece: tuple[int, int, int, int], B: int, H: int, Sq: int, Skv: int) -> bool:
    """A causal call inside one piece ``(least_ctas, most_ctas, least_s, most_s)`` of a causal region: ``Sq == Skv``,
    the CTAs of the one-launch grid within ``[least_ctas, most_ctas]`` and the length within ``[least_s, most_s]``."""
    least_ctas, most_ctas, least_s, most_s = piece
    ctas = B * H * (Sq // 128 + Skv // 128)
    return Sq == Skv and least_ctas <= ctas <= most_ctas and least_s <= Sq <= most_s


def _qsplit_piece(
    region: tuple[tuple[int, int, int, int, int, bool], ...], B: int, H: int, Sq: int, Skv: int, D: int, causal: bool
) -> tuple[int, int, int, int, int, bool] | None:
    """The piece ``(q_split, least_kv, most_kv, least_q, most_q, before_fused)`` of a split region that holds a call,
    or None: a candidate (no mask, head dimension 128, one batch, a key length that is a multiple of 256 and
    ``Sq / 2 <= Skv <= Sq``, or ``Sq / 4 <= Skv <= Sq`` for a piece of ``SHIPPED_QSPLIT_QUARTER``) with
    ``kv = B * H * Skv / 128`` and ``Sq`` within the bounds of the piece."""
    if causal or D != 128 or B != 1 or Skv % 256 or not Sq <= 4 * Skv or not Skv <= Sq:
        return None
    kv = B * H * Skv // 128
    inside = [piece for piece in region if piece[1] <= kv <= piece[2] and piece[3] <= Sq <= piece[4]]
    assert len(inside) <= 1, (region, B, H, Sq, Skv)
    quarter = {piece for pieces in SHIPPED_QSPLIT_QUARTER.values() for piece in pieces}
    if not inside or not (Sq <= 2 * Skv or inside[0] in quarter):
        return None
    return inside[0]


def _route_name(arch: str, B: int, H: int, Sq: int, Skv: int) -> str:
    """The route of a head-dimension 128 call without the mask on the current tables: ``fused`` (the one-launch route,
    ``fused_record``), else by ``variant``: ``split2`` / ``split4`` (the split route of that ``q_split``), ``pair`` or
    ``1cta``."""
    if _region_record(arch, B, H, Sq, Skv, 128, False) is not None:
        return "fused"
    found = cake_jit.variant(128, False, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
    if len(found) == 4:
        return f"split{found[3]}"
    return "pair" if found[2] else "1cta"


# The query and key lengths searched for a call that only one piece of a region holds (up to the longest ``s_max`` of
# a shipped piece).
PIECE_ONLY_LENGTHS = (128, 256, 512, 768, 1024, 2048, 4096, 8192)


def _piece_only_call(region: tuple[tuple[int, int, int, int], ...], index: int) -> tuple[int, int, int, int] | None:
    """A call ``(1, H, Sq, Skv)`` inside the piece ``region[index]`` and inside no other piece of ``region``, with
    ``Sq`` and ``Skv`` in ``PIECE_ONLY_LENGTHS`` (the first such lengths, the most heads), or None."""
    piece = region[index]
    others = [other for at, other in enumerate(region) if at != index]
    for Sq in PIECE_ONLY_LENGTHS:
        for Skv in PIECE_ONLY_LENGTHS:
            for H in range(piece[0] // (Sq // 128 + Skv // 128), 0, -1):
                if _inside_piece(piece, 1, H, Sq, Skv) and not any(_inside_piece(o, 1, H, Sq, Skv) for o in others):
                    return 1, H, Sq, Skv
    return None


def test_the_shipped_one_launch_regions() -> None:
    """``FUSED_REGION`` is the shipped table ``SHIPPED_FUSED_REGION``, and ``fused_record`` keeps each region on both
    sides of each bound of each of its pieces: the one-launch record for a call inside any piece of the region (a call
    one step past a bound of one piece may lie inside another piece) that no piece of the shipped split region read
    before ``FUSED_REGION`` holds (``SHIPPED_QSPLIT_REGION``), None for a call inside no piece; the same call
    with the mask takes the route of the shipped causal region (``SHIPPED_FUSED_CAUSAL_REGION``), not of
    ``FUSED_REGION``.  Every piece of a region routes a call that no other piece of the region holds.  The benchmark's
    long rows take the three-kernel routes on every architecture, and every measured long call its decided route
    (``DECIDED_LONG_CALLS``: inside ``FUSED_REGION`` exactly when decided so, and on the one-launch route unless a split
    piece read before ``FUSED_REGION`` holds it, ``DECIDED_QSPLIT``)."""
    assert dict(cake_jit.FUSED_REGION) == SHIPPED_FUSED_REGION
    pieces = {piece for region in SHIPPED_FUSED_REGION.values() for piece in region}
    assert set(SHIPPED_FUSED_CALLS) == pieces, sorted(set(SHIPPED_FUSED_CALLS) ^ pieces)
    for (arch, D), region in SHIPPED_FUSED_REGION.items():
        causal_region = SHIPPED_FUSED_CAUSAL_REGION[(arch, D)] or ()
        for piece in region:
            for (B, H, Sq, Skv), inside in SHIPPED_FUSED_CALLS[piece]:
                assert _inside_piece(piece, B, H, Sq, Skv) == inside, (piece, B, H, Sq, Skv)
                routed = any(_inside_piece(other, B, H, Sq, Skv) for other in region)
                ahead = _qsplit_piece(SHIPPED_QSPLIT_REGION[arch], B, H, Sq, Skv, D, False)
                routed = routed and (ahead is None or not ahead[5])
                found = _region_record(arch, B, H, Sq, Skv, D, False)
                assert found == (FUSED_OF[(D, False)] if routed else None), (arch, D, piece, B, H, Sq, Skv, found)
                causal = Sq == Skv and any(_inside_causal_piece(other, B, H, Sq, Skv) for other in causal_region)
                found = _region_record(arch, B, H, Sq, Skv, D, True)
                assert found == (FUSED_OF[(D, True)] if causal else None), (arch, D, B, H, Sq, Skv, found)
        for index, piece in enumerate(region):
            call = _piece_only_call(region, index)
            assert call is not None, (arch, D, piece)
            B, H, Sq, Skv = call
            found = _region_record(arch, B, H, Sq, Skv, D, False)
            assert found == FUSED_OF[(D, False)], (arch, D, piece, call, found)
    for arch in ARCHES:
        for B, H, D, causal in LONG_ROWS:
            assert _region_record(arch, B, H, 8192, 8192, D, causal) is None, (arch, B, H, D, causal)
        for (B, H, Sq, Skv), routed in DECIDED_LONG_CALLS:
            inside = any(_inside_piece(piece, B, H, Sq, Skv) for piece in SHIPPED_FUSED_REGION[(arch, 128)])
            assert inside == routed, (arch, B, H, Sq, Skv)
            split = DECIDED_QSPLIT[arch][(B, H, Sq, Skv)][1] in ("split2", "split4")
            found = _region_record(arch, B, H, Sq, Skv, 128, False)
            assert found == (FUSED_OF[(128, False)] if routed and not split else None), (arch, B, H, Sq, Skv, found)


# Causal calls on both sides of each bound of the causal region of one piece (least_ctas, most_ctas, least_s, most_s) =
# (64, 192, 256, 1024), as ((B, H, Sq, Skv), routed); the CTAs of a causal call, B * H * 2 * S / 128, are a multiple of
# 2 * S / 128, so a bound is probed at the nearest CTA count reachable at that length: 60 and 64 CTAs at 256 queries
# and keys (also as 16 batches of one head); 192 and 196 there; the length at 256 and at 128 (64 CTAs); the length at
# 1024 (64 CTAs) and at 1152 (72 CTAs); then 256 queries with fewer keys (96 CTAs) and with more keys (80 CTAs).
FUSED_CAUSAL_PROBE = ((64, 192, 256, 1024),)
FUSED_CAUSAL_CALLS = (
    ((1, 15, 256, 256), False),
    ((1, 16, 256, 256), True),
    ((16, 1, 256, 256), True),
    ((1, 48, 256, 256), True),
    ((1, 49, 256, 256), False),
    ((1, 32, 128, 128), False),
    ((1, 4, 1024, 1024), True),
    ((1, 4, 1152, 1152), False),
    ((1, 32, 256, 128), False),
    ((1, 16, 256, 384), False),
)
# A causal region of two pieces: the piece above and (0, 32, 0, 128).  Calls as ((B, H, Sq, Skv), routed): inside the
# second piece only (2 and 32 CTAs at 128 queries and keys); one step past its CTA bound (34 CTAs); 64 CTAs at 128
# queries and keys, outside both pieces (the first one by its length); inside the first piece only; 72 CTAs past the
# first piece's longest length.
FUSED_CAUSAL_PROBE_TWO = ((64, 192, 256, 1024), (0, 32, 0, 128))
FUSED_CAUSAL_TWO_CALLS = (
    ((1, 1, 128, 128), True),
    ((1, 16, 128, 128), True),
    ((1, 17, 128, 128), False),
    ((1, 32, 128, 128), False),
    ((1, 16, 256, 256), True),
    ((1, 4, 1152, 1152), False),
)


def test_the_causal_one_launch_route_of_a_call(monkeypatch) -> None:
    """``fused_record(arch, B, H, Sq, Skv, D, True)`` is ``FUSED_OF[(D, True)]`` (the causal build) for a causal call
    with ``Sq == Skv`` inside the causal region ``FUSED_CAUSAL_REGION[(arch, D)]``, a tuple of one or more pieces
    ``(least_ctas, most_ctas, least_s, most_s)``: inside a piece when ``least_ctas <= B * H * (Sq / 128 + Skv / 128) <=
    most_ctas`` and ``least_s <= Sq <= most_s``, and inside the region when inside any of its pieces; None otherwise,
    for every causal call with ``Sq != Skv`` and wherever the causal region is None.  A causal region routes no call
    without the mask.  Checked on causal tables with one entry set to one piece of distinct bounds, every call on both
    sides of each bound, and to two pieces, a call inside only the second piece routed and a call outside both not."""
    shipped = dict(cake_jit.FUSED_CAUSAL_REGION)
    assert set(shipped) == {(arch, D) for arch in ARCHES for D in HEAD_DIMS}
    for (arch, D), region in shipped.items():
        assert region is None or (type(region) is tuple and len(region) >= 1), (arch, D)
        for piece in region or ():
            assert type(piece) is tuple and len(piece) == 4, (arch, D, piece)
            assert all(type(n) is int and n >= 0 for n in piece), (arch, D, piece)
            assert piece[0] <= piece[1] and piece[2] <= piece[3], (arch, D, piece)
    probes = ((FUSED_CAUSAL_PROBE, FUSED_CAUSAL_CALLS), (FUSED_CAUSAL_PROBE_TWO, FUSED_CAUSAL_TWO_CALLS))
    for probe, probe_calls in probes:
        for arch in ARCHES:
            for D in HEAD_DIMS:
                table = dict.fromkeys(shipped)
                table[(arch, D)] = probe
                monkeypatch.setattr(cake_jit, "FUSED_CAUSAL_REGION", table)
                for (B, H, Sq, Skv), routed in probe_calls:
                    inside = any(_inside_causal_piece(piece, B, H, Sq, Skv) for piece in probe)
                    assert inside == routed, (probe, B, H, Sq, Skv)
                    found = _region_record(arch, B, H, Sq, Skv, D, True)
                    assert found == (FUSED_OF[(D, True)] if routed else None), (probe, arch, D, B, H, Sq, Skv, found)
                    without = any(_inside_piece(piece, B, H, Sq, Skv) for piece in SHIPPED_FUSED_REGION[(arch, D)])
                    found = _region_record(arch, B, H, Sq, Skv, D, False)
                    assert found == (FUSED_OF[(D, False)] if without else None), (arch, D, B, H, Sq, Skv, found)
                    for other in table:
                        if other != (arch, D):
                            assert _region_record(other[0], B, H, Sq, Skv, other[1], True) is None, other


# The shipped causal regions of the one-launch route, per (architecture, head dimension): the pieces ``(least_ctas,
# most_ctas, least_s, most_s)`` of each region.  ``FUSED_CAUSAL_REGION`` must be this table.
SHIPPED_FUSED_CAUSAL_REGION = {
    ("sm_100a", 128): ((0, 128, 0, 4096), (0, 512, 0, 256)),
    ("sm_100a", 64): ((0, 128, 0, 4096),),
    ("sm_103a", 128): (
        (0, 128, 0, 4096),
        (256, 256, 128, 256),
        (192, 512, 1024, 1024),
        (256, 256, 512, 512),
        (192, 192, 2048, 2048),
    ),
    ("sm_103a", 64): ((0, 128, 0, 4096), (0, 256, 0, 256)),
    ("sm_107a", 128): ((0, 128, 0, 4096), (512, 1024, 256, 512), (256, 256, 4096, 4096), (256, 512, 128, 128)),
    ("sm_107a", 64): ((0, 128, 0, 4096), (512, 512, 256, 256)),
}
# Causal calls on both sides of each bound of each shipped causal piece, as ((B, H, S), inside the piece), every other
# bound of the piece held where a call can hold it: the CTAs of the one-launch grid (B * H * 2 * S / 128, a multiple of
# 2 * S / 128) at the bound and at the nearest count past it that the length reaches, at the least length of the piece
# and at a longer one; the length at its bound and 128 past it; a lower bound of 0 holds every call (two CTAs at 128
# queries and keys, the least causal call, is inside).  Where no call of the piece's CTA counts has the length one
# step past a length bound (256 CTAs at 384 queries and keys; 256 CTAs at 3968 or 4224), the calls of the same B * H
# there stand beside it.  A call outside one piece may lie inside another piece of the same region; the call is routed
# when it is inside any piece of the region.
SHIPPED_FUSED_CAUSAL_CALLS = {
    (0, 128, 0, 4096): (
        ((1, 1, 128), True),
        ((1, 64, 128), True),
        ((1, 65, 128), False),
        ((64, 1, 128), True),
        ((65, 1, 128), False),
        ((1, 32, 256), True),
        ((1, 33, 256), False),
        ((1, 2, 4096), True),
        ((1, 3, 4096), False),
        ((1, 1, 4096), True),
        ((1, 1, 4224), False),
    ),
    (0, 512, 0, 256): (
        ((1, 1, 128), True),
        ((1, 256, 128), True),
        ((1, 257, 128), False),
        ((1, 128, 256), True),
        ((1, 129, 256), False),
        ((128, 1, 256), True),
        ((1, 1, 256), True),
        ((1, 1, 384), False),
    ),
    (256, 256, 128, 256): (
        ((1, 127, 128), False),
        ((1, 128, 128), True),
        ((1, 129, 128), False),
        ((128, 1, 128), True),
        ((1, 63, 256), False),
        ((1, 64, 256), True),
        ((1, 65, 256), False),
        ((4, 16, 256), True),
        ((1, 64, 384), False),
    ),
    (0, 256, 0, 256): (
        ((1, 1, 128), True),
        ((1, 128, 128), True),
        ((1, 129, 128), False),
        ((1, 64, 256), True),
        ((1, 65, 256), False),
        ((1, 1, 256), True),
        ((1, 1, 384), False),
    ),
    (512, 1024, 256, 512): (
        ((1, 127, 256), False),
        ((1, 128, 256), True),
        ((1, 256, 256), True),
        ((1, 257, 256), False),
        ((2, 128, 256), True),
        ((1, 63, 512), False),
        ((1, 64, 512), True),
        ((1, 96, 512), True),
        ((1, 128, 512), True),
        ((1, 129, 512), False),
        ((1, 256, 128), False),
        ((1, 52, 640), False),
    ),
    (256, 256, 4096, 4096): (
        ((1, 3, 4096), False),
        ((1, 4, 4096), True),
        ((4, 1, 4096), True),
        ((1, 5, 4096), False),
        ((1, 4, 3968), False),
        ((1, 4, 4224), False),
    ),
    (512, 512, 256, 256): (
        ((1, 127, 256), False),
        ((1, 128, 256), True),
        ((128, 1, 256), True),
        ((1, 129, 256), False),
        ((1, 256, 128), False),
        ((1, 128, 384), False),
    ),
    (192, 512, 1024, 1024): (
        ((1, 11, 1024), False),
        ((1, 12, 1024), True),
        ((1, 16, 1024), True),
        ((1, 32, 1024), True),
        ((32, 1, 1024), True),
        ((1, 33, 1024), False),
        ((1, 16, 896), False),
        ((1, 16, 1152), False),
    ),
    (256, 256, 512, 512): (
        ((1, 31, 512), False),
        ((1, 32, 512), True),
        ((32, 1, 512), True),
        ((1, 33, 512), False),
        ((1, 32, 384), False),
        ((1, 32, 640), False),
    ),
    (192, 192, 2048, 2048): (
        ((1, 5, 2048), False),
        ((1, 6, 2048), True),
        ((6, 1, 2048), True),
        ((1, 7, 2048), False),
        ((1, 6, 1920), False),
        ((1, 6, 2176), False),
    ),
    (256, 512, 128, 128): (
        ((1, 127, 128), False),
        ((1, 128, 128), True),
        ((1, 256, 128), True),
        ((256, 1, 128), True),
        ((1, 257, 128), False),
        ((1, 128, 256), False),
    ),
}
# The measured causal calls (``Sq == Skv``): every (B, H) of ``MEASURED_CAUSAL_HEADS`` at every length of
# ``MEASURED_CAUSAL_LENGTHS`` on each architecture and head dimension, and the calls of ``DECIDED_CAUSAL_CALLS``.
MEASURED_CAUSAL_LENGTHS = (128, 256, 512, 1024, 2048, 4096)
MEASURED_CAUSAL_HEADS = ((1, 1), (1, 2), (1, 4), (1, 8), (1, 16), (1, 32), (1, 64), (1, 128), (2, 16), (4, 16))
# The decided route of every measured causal call, per (architecture, head dimension) and measured (B, H): the measured
# lengths on the one-launch route (every other measured length is off it).  This is the decision taken from the
# measurement, not a measurement: the routed calls were faster on the one-launch route than on the route of
# ``variant`` in both replicate runs (those inside a piece with a lower CTA bound also faster than cuDNN's fastest
# measured plan in every counted round, eager and in CUDA-graph replays); every call that was not is off it (a call
# measured in both runs by the later one), and so are some calls that were (no piece holds a call that was not).
# ``FUSED_CAUSAL_REGION`` must reproduce it.
DECIDED_CAUSAL_FUSED = {
    ("sm_100a", 128): {
        (1, 1): (128, 256, 512, 1024, 2048, 4096),
        (1, 2): (128, 256, 512, 1024, 2048, 4096),
        (1, 4): (128, 256, 512, 1024, 2048),
        (1, 8): (128, 256, 512, 1024),
        (1, 16): (128, 256, 512),
        (1, 32): (128, 256),
        (1, 64): (128, 256),
        (1, 128): (128, 256),
        (2, 16): (128, 256),
        (4, 16): (128, 256),
    },
    ("sm_100a", 64): {
        (1, 1): (128, 256, 512, 1024, 2048, 4096),
        (1, 2): (128, 256, 512, 1024, 2048, 4096),
        (1, 4): (128, 256, 512, 1024, 2048),
        (1, 8): (128, 256, 512, 1024),
        (1, 16): (128, 256, 512),
        (1, 32): (128, 256),
        (1, 64): (128,),
        (1, 128): (),
        (2, 16): (128, 256),
        (4, 16): (128,),
    },
    ("sm_103a", 128): {
        (1, 1): (128, 256, 512, 1024, 2048, 4096),
        (1, 2): (128, 256, 512, 1024, 2048, 4096),
        (1, 4): (128, 256, 512, 1024, 2048),
        (1, 8): (128, 256, 512, 1024),
        (1, 16): (128, 256, 512, 1024),
        (1, 32): (128, 256, 512, 1024),
        (1, 64): (128, 256),
        (1, 128): (128,),
        (2, 16): (128, 256, 512, 1024),
        (4, 16): (128, 256),
    },
    ("sm_103a", 64): {
        (1, 1): (128, 256, 512, 1024, 2048, 4096),
        (1, 2): (128, 256, 512, 1024, 2048, 4096),
        (1, 4): (128, 256, 512, 1024, 2048),
        (1, 8): (128, 256, 512, 1024),
        (1, 16): (128, 256, 512),
        (1, 32): (128, 256),
        (1, 64): (128, 256),
        (1, 128): (128,),
        (2, 16): (128, 256),
        (4, 16): (128, 256),
    },
    ("sm_107a", 128): {
        (1, 1): (128, 256, 512, 1024, 2048, 4096),
        (1, 2): (128, 256, 512, 1024, 2048, 4096),
        (1, 4): (128, 256, 512, 1024, 2048, 4096),
        (1, 8): (128, 256, 512, 1024),
        (1, 16): (128, 256, 512),
        (1, 32): (128, 256),
        (1, 64): (128, 512),
        (1, 128): (128, 256, 512),
        (2, 16): (128, 256),
        (4, 16): (128, 512),
    },
    ("sm_107a", 64): {
        (1, 1): (128, 256, 512, 1024, 2048, 4096),
        (1, 2): (128, 256, 512, 1024, 2048, 4096),
        (1, 4): (128, 256, 512, 1024, 2048),
        (1, 8): (128, 256, 512, 1024),
        (1, 16): (128, 256, 512),
        (1, 32): (128, 256),
        (1, 64): (128,),
        (1, 128): (256,),
        (2, 16): (128, 256),
        (4, 16): (128,),
    },
}
# The decided route of the measured causal calls off that grid, per (architecture, head dimension), as ((B, H, S),
# routed): on ``sm_107a`` at head dimension 128, 96 heads of 512 queries and keys (768 CTAs) and two batches of 128
# heads of 256 (1024 CTAs) were faster than the route of ``variant`` and than cuDNN's fastest measured plan in every
# counted round of both replicate runs, eager and in CUDA-graph replays.  ``FUSED_CAUSAL_REGION`` must reproduce it.
DECIDED_CAUSAL_CALLS = {("sm_107a", 128): (((1, 96, 512), True), ((2, 128, 256), True))}


def _causal_piece_only_call(region: tuple[tuple[int, int, int, int], ...], index: int) -> tuple[int, int, int] | None:
    """A causal call ``(1, H, S)`` inside the piece ``region[index]`` and inside no other piece of ``region``, with
    ``S`` in ``PIECE_ONLY_LENGTHS`` (the first such length, the most heads), or None."""
    piece = region[index]
    others = [other for at, other in enumerate(region) if at != index]
    for S in PIECE_ONLY_LENGTHS:
        for H in range(piece[1] // (2 * S // 128), 0, -1):
            if _inside_causal_piece(piece, 1, H, S, S) and not any(_inside_causal_piece(o, 1, H, S, S) for o in others):
                return 1, H, S
    return None


def test_the_shipped_causal_one_launch_regions() -> None:
    """``FUSED_CAUSAL_REGION`` is the shipped table ``SHIPPED_FUSED_CAUSAL_REGION``, and ``fused_record`` keeps each
    causal region on both sides of each bound of each of its pieces: the causal one-launch record for a causal call
    inside any piece of the region (a call one step past a bound of one piece may lie inside another piece), None for a
    causal call inside no piece and for a causal call with fewer or more keys than queries; the same calls without the
    mask take the route of ``FUSED_REGION`` alone, unless a split piece read before ``FUSED_REGION`` holds them
    (``SHIPPED_QSPLIT_REGION``).  Every piece of a causal region routes a call that no other piece of
    the region holds.  Every measured causal call is on its decided route (``DECIDED_CAUSAL_FUSED`` and
    ``DECIDED_CAUSAL_CALLS``), and the benchmark's long causal rows take the three-kernel routes."""
    assert dict(cake_jit.FUSED_CAUSAL_REGION) == SHIPPED_FUSED_CAUSAL_REGION
    pieces = {piece for region in SHIPPED_FUSED_CAUSAL_REGION.values() for piece in region}
    assert set(SHIPPED_FUSED_CAUSAL_CALLS) == pieces, sorted(set(SHIPPED_FUSED_CAUSAL_CALLS) ^ pieces)
    for (arch, D), region in SHIPPED_FUSED_CAUSAL_REGION.items():
        record = FUSED_OF[(D, True)]
        for piece in region:
            for (B, H, S), inside in SHIPPED_FUSED_CAUSAL_CALLS[piece]:
                assert _inside_causal_piece(piece, B, H, S, S) == inside, (piece, B, H, S)
                routed = any(_inside_causal_piece(other, B, H, S, S) for other in region)
                found = _region_record(arch, B, H, S, S, D, True)
                assert found == (record if routed else None), (arch, D, piece, B, H, S, found)
                without = any(_inside_piece(other, B, H, S, S) for other in SHIPPED_FUSED_REGION[(arch, D)])
                ahead = _qsplit_piece(SHIPPED_QSPLIT_REGION[arch], B, H, S, S, D, False)
                without = without and (ahead is None or not ahead[5])
                found = _region_record(arch, B, H, S, S, D, False)
                assert found == (FUSED_OF[(D, False)] if without else None), (arch, D, B, H, S, found)
                # The mask needs Sq == Skv: one key block fewer or more is never on the causal one-launch route.
                for Skv in (S - cake_jit.BLOCK, S + cake_jit.BLOCK):
                    if Skv > 0:
                        assert _region_record(arch, B, H, S, Skv, D, True) is None, (arch, D, B, H, S, Skv)
        for index, piece in enumerate(region):
            call = _causal_piece_only_call(region, index)
            assert call is not None, (arch, D, piece)
            B, H, S = call
            assert _region_record(arch, B, H, S, S, D, True) == record, (arch, D, piece, call)
        decided = DECIDED_CAUSAL_FUSED[(arch, D)]
        assert tuple(decided) == MEASURED_CAUSAL_HEADS, (arch, D)
        for (B, H), lengths in decided.items():
            assert set(lengths) <= set(MEASURED_CAUSAL_LENGTHS), (arch, D, B, H)
            for S in MEASURED_CAUSAL_LENGTHS:
                found = _region_record(arch, B, H, S, S, D, True)
                assert found == (record if S in lengths else None), (arch, D, B, H, S, found)
        for (B, H, S), routed in DECIDED_CAUSAL_CALLS.get((arch, D), ()):
            assert (B, H) not in decided or S not in MEASURED_CAUSAL_LENGTHS, (arch, D, B, H, S)
            found = _region_record(arch, B, H, S, S, D, True)
            assert found == (record if routed else None), (arch, D, B, H, S, found)
    for arch in ARCHES:
        for B, H, D, causal in LONG_ROWS:
            if causal:
                assert _region_record(arch, B, H, 8192, 8192, D, True) is None, (arch, B, H, D)


# The shipped split region of each architecture: its pieces ``(q_split, least_kv, most_kv, least_q, most_q,
# before_fused)``.  ``QSPLIT_REGION`` must be this table.
SHIPPED_QSPLIT_REGION = {
    "sm_100a": (
        (4, 1, 32, 8192, 8192, True),
        (2, 33, 64, 8192, 16384, True),
        (2, 33, 64, 4096, 4096, False),
        (4, 1, 32, 4096, 4096, True),
    ),
    "sm_103a": (
        (4, 1, 32, 8192, 8192, True),
        (2, 33, 64, 8192, 16384, True),
        (2, 33, 64, 4096, 4096, False),
        (4, 1, 32, 4096, 4096, True),
    ),
    "sm_107a": (
        (4, 1, 32, 4096, 8192, True),
        (2, 33, 64, 4096, 4096, False),
        (2, 33, 64, 4097, 16384, True),
        (4, 65, 256, 16384, 16384, True),
        (2, 512, 512, 16384, 16384, True),
    ),
}
# The shipped pieces of each architecture that also hold calls with ``Sq / 4 <= Skv < Sq / 2`` (pieces of
# ``SHIPPED_QSPLIT_REGION``; every other piece holds only calls with ``Sq / 2 <= Skv``).  ``QSPLIT_QUARTER`` must be
# this table.
SHIPPED_QSPLIT_QUARTER = {"sm_100a": ((4, 1, 32, 8192, 8192, True),), "sm_103a": ((4, 1, 32, 8192, 8192, True),)}
# The shipped calls of the split route that no piece needs to hold, ``(B * H, Sq, Skv): q_split`` per architecture
# (None: no call), head dimension 128 without the mask, in any batch split of their heads.  ``QSPLIT_WIDE`` must be
# this table.  Its sizes are those of the deterministic package's planes calls above its workspace cap on the same
# architecture; on VR200 each was faster with the split than on the pair route and than the deterministic planes route
# of the same call in every paired round, with CUDA graphs and eager.
SHIPPED_QSPLIT_WIDE = {
    "sm_100a": {
        (5, 5760, 1280): 2,
        (6, 10752, 1280): 2,
        (6, 5760, 3840): 4,
        (7, 6528, 1280): 2,
    },
    "sm_103a": {
        (6, 5760, 3840): 2,
        (6, 6784, 4096): 2,
    },
    "sm_107a": {
        (8, 32768, 2048): 4,
        (4, 16384, 8192): 4,
        (2, 16384, 16384): 4,
        (6, 13824, 2304): 4,
        (7, 11392, 2304): 4,
        (8, 5760, 3840): 2,
        (8, 6784, 4096): 2,
        (9, 5760, 1280): 2,
    },
}
# Calls of one batch at head dimension 128 without the mask on both sides of each bound of each shipped split piece,
# as ((B, H, Sq, Skv), the q_split of the piece that holds the call, or 0 for none).  ``kv = H * Skv / 128`` is even
# (the key length is a multiple of 256), so a bound at an odd ``kv`` is probed at the nearest even one a candidate
# reaches (beside the 512 key blocks of the last ``sm_107a`` piece: 510 and 516, as no candidate of 16384 queries has
# 514); a call inside a piece with ``Sq >= 4096`` has ``kv >= 16`` (the keys are at least half the queries, or at
# least a quarter of the 8192 queries of a piece of ``SHIPPED_QSPLIT_QUARTER``); a query bound is probed 128 queries
# past it, and the least queries of the second ``sm_107a`` piece, 4097 (one past the 4096 queries
# of the piece before it), also at 4097 queries.  On every architecture the piece of 4096 queries and 33 to 64 key
# blocks is read after ``FUSED_REGION``, which holds 36 and 64 key blocks at two heads first; on ``sm_107a`` the piece
# after it is read before ``FUSED_REGION``, which holds 36 key blocks at two heads with 4097 and 4224 queries too.  On
# ``sm_100a`` and ``sm_103a`` the piece of 4096 queries and at most 32 key blocks is read before ``FUSED_REGION``, which
# holds its calls of one head with 2048 and 4096 keys and of two heads with 2048 keys too; it is probed 128 queries
# below and past 4096 at one head.  On ``sm_100a`` and ``sm_103a`` the piece of 8192 queries and at most 32 key blocks,
# a piece of ``SHIPPED_QSPLIT_QUARTER``, is probed at a quarter of the queries (2048 keys) at one and two heads, 256
# keys below it, past its 32 key blocks at three heads, and the piece of 8192 to 16384 queries, which is not, 256 keys
# below half of its 16384 queries; on ``sm_107a`` its piece of 4096 to 8192 queries, which is not either, is probed
# 256 keys below half of 8192 queries.  On ``sm_107a`` also the measured call of 384 key blocks that the last piece
# leaves out (three heads, 16384 queries and keys).
_SM100_QSPLIT_CALLS = (
    ((1, 1, 8192, 4096), 4),
    ((1, 1, 8192, 2048), 4),
    ((1, 1, 8192, 1792), 0),
    ((1, 2, 8192, 2048), 4),
    ((1, 3, 8192, 2048), 0),
    ((1, 1, 16384, 7936), 0),
    ((1, 1, 8064, 4096), 0),
    ((1, 1, 8192, 4352), 2),
    ((1, 1, 8320, 4352), 2),
    ((1, 1, 8192, 8192), 2),
    ((1, 2, 8192, 4096), 2),
    ((1, 1, 16384, 8192), 2),
    ((1, 1, 8448, 8448), 0),
    ((1, 1, 16384, 8448), 0),
    ((1, 2, 8064, 4096), 0),
    ((1, 1, 16512, 8448), 0),
    ((1, 1, 4096, 4096), 4),
    ((1, 2, 4096, 2048), 4),
    ((1, 1, 4096, 2048), 4),
    ((1, 1, 3968, 2048), 0),
    ((1, 1, 4224, 2304), 0),
    ((1, 2, 4096, 2304), 2),
    ((1, 3, 4096, 2048), 2),
    ((1, 4, 4096, 2048), 2),
    ((1, 2, 4096, 4096), 2),
    ((1, 3, 4096, 2816), 0),
    ((1, 3, 3968, 2048), 0),
    ((1, 3, 4224, 2304), 0),
)
SHIPPED_QSPLIT_CALLS = {
    "sm_100a": _SM100_QSPLIT_CALLS,
    "sm_103a": _SM100_QSPLIT_CALLS,
    "sm_107a": (
        ((1, 1, 4096, 2048), 4),
        ((1, 1, 3968, 2048), 0),
        ((1, 1, 4096, 4096), 4),
        ((1, 2, 4096, 2048), 4),
        ((1, 1, 8192, 4096), 4),
        ((1, 1, 8192, 3840), 0),
        ((1, 1, 8064, 4096), 4),
        ((1, 2, 4096, 2304), 2),
        ((1, 2, 4097, 2304), 2),
        ((1, 2, 4224, 2304), 2),
        ((1, 1, 8192, 4352), 2),
        ((1, 1, 8320, 4352), 2),
        ((1, 3, 4096, 2048), 2),
        ((1, 1, 8192, 8192), 2),
        ((1, 2, 4096, 4096), 2),
        ((1, 4, 4096, 2048), 2),
        ((1, 1, 16384, 8192), 2),
        ((1, 3, 3968, 2048), 0),
        ((1, 3, 4096, 2816), 0),
        ((1, 1, 8448, 8448), 0),
        ((1, 1, 16512, 8448), 0),
        ((1, 1, 16384, 8448), 4),
        ((1, 1, 16384, 16384), 4),
        ((1, 2, 16384, 16384), 4),
        ((1, 4, 16384, 8192), 4),
        ((1, 2, 16256, 16128), 0),
        ((1, 2, 16512, 16384), 0),
        ((1, 3, 16384, 11008), 0),
        ((1, 3, 16384, 16384), 0),
        ((1, 5, 16384, 13056), 0),
        ((1, 4, 16384, 16384), 2),
        ((1, 8, 16384, 8192), 2),
        ((1, 6, 16384, 11008), 0),
        ((1, 4, 16256, 16128), 0),
        ((1, 8, 16256, 8192), 0),
        ((1, 4, 16512, 16384), 0),
    ),
}
# Calls that no split piece holds on any architecture, as (B, H, Sq, Skv, D, causal), each one condition away from a
# call inside a piece: two batches, head dimension 64, the mask, a key length that is not a multiple of 256, 256 keys
# below a quarter of the queries (``SHIPPED_QSPLIT_QUARTER``) or below half of them (the other pieces) and 256 keys
# above the queries.
REFUSED_QSPLIT_CALLS = (
    (2, 1, 8192, 4096, 128, False),
    (2, 1, 4096, 4096, 128, False),
    (2, 2, 16384, 16384, 128, False),
    (1, 1, 8192, 4096, 64, False),
    (1, 2, 4096, 4096, 64, False),
    (1, 1, 8192, 8192, 128, True),
    (1, 2, 16384, 16384, 128, True),
    (1, 1, 8192, 4224, 128, False),
    (1, 1, 8192, 1792, 128, False),
    (1, 4, 4096, 1792, 128, False),
    (1, 8, 16384, 7936, 128, False),
    (1, 1, 8192, 8448, 128, False),
    (1, 4, 16384, 16640, 128, False),
)
# The decided route of every measured call of the split's measurement (one batch, head dimension 128, no mask; one,
# two, four and eight heads; 4096, 8192 and 16384 queries against as many keys and against half as many), as (B, H,
# Sq, Skv) -> (its route without the split, the route of 0.1.11; its decided route), each ``fused``, ``pair``,
# ``1cta``, ``split2`` or ``split4``.  This is the decision taken from the measurement, not a measurement: a call takes
# the split where the split was faster than its route without it in every counted round of both replicate runs of the
# CUDA-graph timing, per call and per kernel, beyond the identical-kernel controls' noise, and not slower beyond that
# noise in eager calls (a call measured twice counts by the later measurement).  On ``sm_100a`` and ``sm_103a`` the
# one-launch call of two heads with 4096 queries and keys was slower with the split in eager calls and keeps the
# one-launch route; so does the ``sm_107a`` call of two heads with 4096 queries and keys, measured by a later timing:
# slower with the split than on the one-launch route in eager calls on one node in every counted round, while faster
# in CUDA-graph replays.  On ``sm_100a`` and ``sm_103a`` the one-launch calls of one head with 4096 queries and 2048
# and 4096 keys and of two heads with 4096 queries and 2048 keys were slower with the split in eager calls in the
# split's measurement too; a later measurement on the shipped call path read them faster with it in every counted
# round of both replicate runs, in eager calls and in CUDA-graph replays, beyond the identical-kernel controls' noise,
# and they take the split.  On ``sm_100a`` and ``sm_103a`` also the calls of one head with 8192 queries and 2048, 3072
# and 3840 keys (on ``sm_103a`` also 2304 keys) and of two heads with 8192 queries and 2048 keys, measured by later
# timings: faster with the split in every counted round of both replicate runs, in eager calls and in CUDA-graph
# replays, beyond the identical-kernel controls' noise; they take the split (``QSPLIT_QUARTER``).  On ``sm_107a`` also
# the call of three heads with 16384 queries and keys, measured by a later timing: slower with the split than without
# it in every counted round, in eager calls and in CUDA-graph replays; it keeps the pair route.  One call's route
# without the split is not its route of 0.1.11: on ``sm_107a`` the call of eight heads with 4096 queries and 2048 keys,
# on the 1-CTA route in 0.1.11, takes the pair route of the later region ``(8, 8, 2048)`` (``BOUNDED_PAIR_REGIONS``)
# with and without the split.  ``QSPLIT_REGION`` and ``QSPLIT_QUARTER`` must reproduce it.
_SM100_GRID = {
    (1, 1, 4096, 4096): ("fused", "split4"),
    (1, 1, 4096, 2048): ("fused", "split4"),
    (1, 1, 8192, 8192): ("fused", "split2"),
    (1, 1, 8192, 4096): ("fused", "split4"),
    (1, 1, 8192, 3840): ("fused", "split4"),
    (1, 1, 8192, 3072): ("fused", "split4"),
    (1, 1, 8192, 2048): ("fused", "split4"),
    (1, 1, 16384, 16384): ("pair", "pair"),
    (1, 1, 16384, 8192): ("pair", "split2"),
    (1, 2, 4096, 4096): ("fused", "fused"),
    (1, 2, 4096, 2048): ("fused", "split4"),
    (1, 2, 16384, 16384): ("pair", "pair"),
    (1, 2, 16384, 8192): ("pair", "pair"),
    (1, 4, 8192, 8192): ("pair", "pair"),
    (1, 4, 16384, 16384): ("pair", "pair"),
    (1, 4, 16384, 8192): ("pair", "pair"),
    (1, 8, 4096, 4096): ("1cta", "1cta"),
    (1, 8, 4096, 2048): ("1cta", "1cta"),
    (1, 8, 8192, 4096): ("1cta", "1cta"),
}
DECIDED_QSPLIT = {
    "sm_100a": {
        **_SM100_GRID,
        (1, 2, 8192, 8192): ("pair", "pair"),
        (1, 2, 8192, 4096): ("1cta", "split2"),
        (1, 2, 8192, 2048): ("1cta", "split4"),
        (1, 4, 4096, 4096): ("1cta", "1cta"),
        (1, 4, 4096, 2048): ("1cta", "split2"),
        (1, 4, 8192, 4096): ("1cta", "1cta"),
        (1, 8, 8192, 8192): ("1cta", "1cta"),
        (1, 8, 16384, 16384): ("1cta", "1cta"),
        (1, 8, 16384, 8192): ("1cta", "1cta"),
    },
    "sm_103a": {
        **_SM100_GRID,
        (1, 2, 8192, 8192): ("pair", "pair"),
        (1, 2, 8192, 4096): ("pair", "split2"),
        (1, 2, 8192, 2048): ("pair", "split4"),
        (1, 1, 8192, 2304): ("fused", "split4"),
        (1, 4, 4096, 4096): ("pair", "pair"),
        (1, 4, 4096, 2048): ("pair", "split2"),
        (1, 4, 8192, 4096): ("pair", "pair"),
        (1, 8, 8192, 8192): ("pair", "pair"),
        (1, 8, 16384, 16384): ("pair", "pair"),
        (1, 8, 16384, 8192): ("pair", "pair"),
    },
    "sm_107a": {
        (1, 1, 4096, 4096): ("fused", "split4"),
        (1, 1, 4096, 2048): ("fused", "split4"),
        (1, 1, 8192, 8192): ("fused", "split2"),
        (1, 1, 8192, 4096): ("fused", "split4"),
        (1, 1, 16384, 16384): ("pair", "split4"),
        (1, 1, 16384, 8192): ("pair", "split2"),
        (1, 2, 4096, 4096): ("fused", "fused"),
        (1, 2, 4096, 2048): ("fused", "split4"),
        (1, 2, 8192, 8192): ("pair", "pair"),
        (1, 2, 8192, 4096): ("pair", "split2"),
        (1, 2, 16384, 16384): ("pair", "split4"),
        (1, 2, 16384, 8192): ("pair", "split4"),
        (1, 4, 4096, 4096): ("pair", "pair"),
        (1, 4, 4096, 2048): ("pair", "split2"),
        (1, 4, 8192, 8192): ("pair", "pair"),
        (1, 4, 8192, 4096): ("pair", "pair"),
        (1, 4, 16384, 16384): ("pair", "split2"),
        (1, 4, 16384, 8192): ("pair", "split4"),
        (1, 8, 4096, 4096): ("pair", "pair"),
        (1, 8, 4096, 2048): ("pair", "pair"),
        (1, 8, 8192, 8192): ("pair", "pair"),
        (1, 8, 8192, 4096): ("pair", "pair"),
        (1, 8, 16384, 16384): ("pair", "pair"),
        (1, 8, 16384, 8192): ("pair", "split2"),
        (1, 3, 16384, 16384): ("pair", "pair"),
    },
}
# Calls of one batch at head dimension 128 without the mask inside the ``sm_107a`` split piece of 4096 queries, which
# is read after ``FUSED_REGION``, as ((B, H, Sq, Skv), route): the calls of two heads with 2304 to 4096 keys, which
# ``FUSED_REGION`` holds, take the one-launch route (their route of 0.1.11), and the call of four heads with 2048
# keys, which it does not hold, takes the split.
QSPLIT_AFTER_FUSED_CALLS = (
    ((1, 2, 4096, 2304), "fused"),
    ((1, 2, 4096, 2560), "fused"),
    ((1, 2, 4096, 2816), "fused"),
    ((1, 2, 4096, 3072), "fused"),
    ((1, 2, 4096, 3328), "fused"),
    ((1, 2, 4096, 3584), "fused"),
    ((1, 2, 4096, 3840), "fused"),
    ((1, 2, 4096, 4096), "fused"),
    ((1, 4, 4096, 2048), "split2"),
)


def test_the_split_route_of_a_call(monkeypatch) -> None:
    """``qsplit_piece(arch, B, H, Sq, Skv, D, causal)`` is the piece of ``QSPLIT_REGION[arch]`` that holds a call by
    the suite's own rule (``_qsplit_piece``), or None.  ``variant`` gives a call inside a piece the split variant
    ``(128, False, True, q_split)`` of the piece and every other call the key it has without the split
    (``QSPLIT_REGION`` emptied); ``fused_record`` gives a call inside a piece read before ``FUSED_REGION`` no record
    and every other call the record it has without the split.  Checked on the shipped region of every architecture
    over a grid of calls (3968 to 16896 queries against 256 keys below half of them up to 256 keys above them; one to
    eight heads; two batches, head dimension 64 and the mask beside them).  An architecture outside ``QSPLIT_REGION``
    keeps every route of the tables without the split; ``qsplit_piece`` holds no call there.  ``QSPLIT_WIDE`` stays as
    shipped here, so a call of its sizes keeps its split in both readings (``test_the_wide_split_calls`` checks it)."""
    shipped = dict(cake_jit.QSPLIT_REGION)
    calls = []
    for Sq in range(3968, 16897, 128):
        for Skv in range((Sq // 256 - 2) * 128, Sq + 257, 128):
            for H in (1, 2, 3, 4, 6, 8):
                calls.append((1, H, Sq, Skv, 128, False))
                if H <= 2:
                    calls += [(2, H, Sq, Skv, 128, False), (1, H, Sq, Skv, 64, False)]
                if Sq == Skv:
                    calls.append((1, H, Sq, Skv, 128, True))

    def routes(arch: str) -> dict:
        """Each call -> (its ``variant`` key, its ``fused_record``) on ``arch`` with the current tables."""
        return {
            (B, H, Sq, Skv, D, causal): (
                cake_jit.variant(D, causal, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch),
                _region_record(arch, B, H, Sq, Skv, D, causal),
            )
            for B, H, Sq, Skv, D, causal in calls
        }

    monkeypatch.setattr(cake_jit, "QSPLIT_REGION", {})
    without = {arch: routes(arch) for arch in ARCHES}
    monkeypatch.setattr(cake_jit, "QSPLIT_REGION", shipped)
    for arch in ARCHES:
        held = 0
        for call, (found, record) in routes(arch).items():
            piece = _qsplit_piece(shipped[arch], *call)
            assert cake_jit.qsplit_piece(arch, *call) == piece, (arch, call)
            want_found, want_record = without[arch][call]
            if piece is None:
                assert (found, record) == (want_found, want_record), (arch, call, found, record)
                continue
            held += 1
            assert found == (128, False, True, piece[0]) and found in cake_jit.RECORD_OF, (arch, call, found)
            assert [type(n) for n in found] == [int, bool, bool, int], found
            assert record == (None if piece[5] else want_record), (arch, call, record)
        assert held > 0, arch
    monkeypatch.setattr(cake_jit, "QSPLIT_REGION", {arch: p for arch, p in shipped.items() if arch != "sm_107a"})
    assert routes("sm_107a") == without["sm_107a"]
    assert cake_jit.qsplit_piece("sm_90a", 1, 1, 8192, 4096, 128, False) is None
    assert _region_record("sm_90a", 1, 1, 8192, 4096, 128, False) is None
    with pytest.raises(KeyError):
        cake_jit.variant(128, False, batch=1, heads=1, seqlen_q=8192, seqlen_kv=4096, arch="sm_90a")


def test_the_shipped_split_regions(monkeypatch) -> None:
    """``QSPLIT_REGION`` is the shipped table ``SHIPPED_QSPLIT_REGION``: on each architecture pieces of a shipped
    ``q_split`` that do not overlap, each holding calls whose FP32 partials have fewer than 2^31 elements (the split
    main grid's z extent ``B * q_split`` is at most 4).  ``QSPLIT_QUARTER`` is the shipped table
    ``SHIPPED_QSPLIT_QUARTER``, pieces of ``SHIPPED_QSPLIT_REGION``.  Each call of ``SHIPPED_QSPLIT_CALLS`` (both sides
    of each bound of each piece) is inside the piece of its ``q_split`` or inside none, and takes the route that
    follows: the split variant of the piece, no one-launch record inside a piece read before ``FUSED_REGION`` and
    otherwise the record of ``FUSED_REGION``.  No call of ``REFUSED_QSPLIT_CALLS`` takes the split.  Every measured
    call of ``DECIDED_QSPLIT`` takes its decided route, and with ``QSPLIT_REGION`` and ``QSPLIT_WIDE`` emptied its route
    of 0.1.11; a call whose decided route is not a split keeps that route."""
    assert dict(cake_jit.QSPLIT_REGION) == SHIPPED_QSPLIT_REGION
    assert dict(cake_jit.QSPLIT_QUARTER) == SHIPPED_QSPLIT_QUARTER
    for arch, pieces in SHIPPED_QSPLIT_QUARTER.items():
        assert pieces and set(pieces) <= set(SHIPPED_QSPLIT_REGION[arch]), (arch, pieces)
    assert set(SHIPPED_QSPLIT_CALLS) == set(DECIDED_QSPLIT) == set(ARCHES)
    for arch, region in SHIPPED_QSPLIT_REGION.items():
        for at, piece in enumerate(region):
            q_split, least_kv, most_kv, least_q, most_q, before = piece
            assert (128, False, True, q_split) in SPLIT_VARIANTS and type(before) is bool, (arch, piece)
            assert 1 <= least_kv <= most_kv and least_q <= most_q, (arch, piece)
            # The largest call of the piece: one batch, most_kv key blocks of all heads; each partial holds q_split
            # times the elements of k.
            assert q_split * most_kv * 128 * 128 < 2**31, (arch, piece)
            for other in region[at + 1 :]:
                apart = most_kv < other[1] or other[2] < least_kv or most_q < other[3] or other[4] < least_q
                assert apart, (arch, piece, other)
        fused_region = SHIPPED_FUSED_REGION[(arch, 128)]
        for (B, H, Sq, Skv), q_split in SHIPPED_QSPLIT_CALLS[arch]:
            piece = _qsplit_piece(region, B, H, Sq, Skv, 128, False)
            assert (piece[0] if piece else 0) == q_split, (arch, B, H, Sq, Skv, piece)
            assert cake_jit.qsplit_piece(arch, B, H, Sq, Skv, 128, False) == piece, (arch, B, H, Sq, Skv)
            found = cake_jit.variant(128, False, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
            assert (found[3] if len(found) == 4 else 0) == q_split, (arch, B, H, Sq, Skv, found)
            routed = any(_inside_piece(p, B, H, Sq, Skv) for p in fused_region) and not (piece and piece[5])
            found = _region_record(arch, B, H, Sq, Skv, 128, False)
            assert found == (FUSED_OF[(128, False)] if routed else None), (arch, B, H, Sq, Skv, found)
        for B, H, Sq, Skv, D, causal in REFUSED_QSPLIT_CALLS:
            assert _qsplit_piece(region, B, H, Sq, Skv, D, causal) is None, (arch, B, H, Sq, Skv, D, causal)
            assert cake_jit.qsplit_piece(arch, B, H, Sq, Skv, D, causal) is None, (arch, B, H, Sq, Skv, D, causal)
            found = cake_jit.variant(D, causal, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
            assert len(found) == 3, (arch, B, H, Sq, Skv, D, causal, found)
        for call, (_, now) in DECIDED_QSPLIT[arch].items():
            assert _route_name(arch, *call) == now, (arch, call)
    monkeypatch.setattr(cake_jit, "QSPLIT_REGION", {})
    monkeypatch.setattr(cake_jit, "QSPLIT_WIDE", {})
    for arch in ARCHES:
        for call, (before, now) in DECIDED_QSPLIT[arch].items():
            assert _route_name(arch, *call) == before, (arch, call)
            assert now == before or now in ("split2", "split4"), (arch, call)


def test_the_split_least_queries_follow_the_region() -> None:
    """``QSPLIT_LEAST_Q`` is derived from ``QSPLIT_REGION``: the least ``least_q`` of all its pieces, on the module's
    table and on the shipped table ``SHIPPED_QSPLIT_REGION``.  ``variant`` and ``fused_record`` do not look for the
    piece of a call with fewer queries: every candidate of 256 to ``QSPLIT_LEAST_Q - 128`` queries (key lengths from a
    quarter of the queries to the queries) is inside no piece of any architecture.  ``SHIPPED_QSPLIT_CALLS`` holds
    both sides of this bound (``sm_107a``, 3968 and 4096 queries)."""
    least_q = cake_jit.QSPLIT_LEAST_Q
    assert type(least_q) is int
    for region in (cake_jit.QSPLIT_REGION, SHIPPED_QSPLIT_REGION):
        assert least_q == min(piece[3] for pieces in region.values() for piece in pieces)
    checked = 0
    for arch, region in SHIPPED_QSPLIT_REGION.items():
        for Sq in range(256, least_q, 128):
            for Skv in range(-(-Sq // 1024) * 256, Sq + 1, 256):
                for H in (1, 2, 3, 4, 6, 8, 16, 64):
                    assert _qsplit_piece(region, 1, H, Sq, Skv, 128, False) is None, (arch, H, Sq, Skv)
                    assert cake_jit.qsplit_piece(arch, 1, H, Sq, Skv, 128, False) is None, (arch, H, Sq, Skv)
                    checked += 1
    assert checked > 0


def test_the_split_of_4096_queries_follows_the_one_launch_region() -> None:
    """On ``sm_107a`` the split piece of 4096 queries is read after ``FUSED_REGION``, on the shipped tables: each call
    of ``QSPLIT_AFTER_FUSED_CALLS`` is inside that piece, ``variant`` gives it the split variant of the piece, and it
    takes its listed route; a call that ``FUSED_REGION`` holds takes the one-launch record (the route it has without
    the split, as in 0.1.11), and a call that ``FUSED_REGION`` does not hold takes the split."""
    piece = (2, 33, 64, 4096, 4096, False)
    assert piece in SHIPPED_QSPLIT_REGION["sm_107a"]
    fused_region = SHIPPED_FUSED_REGION[("sm_107a", 128)]
    for (B, H, Sq, Skv), route in QSPLIT_AFTER_FUSED_CALLS:
        assert cake_jit.qsplit_piece("sm_107a", B, H, Sq, Skv, 128, False) == piece, (B, H, Sq, Skv)
        found = cake_jit.variant(128, False, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch="sm_107a")
        assert found == (128, False, True, piece[0]), (B, H, Sq, Skv, found)
        inside = any(_inside_piece(other, B, H, Sq, Skv) for other in fused_region)
        assert inside == (route == "fused"), (B, H, Sq, Skv)
        found = _region_record("sm_107a", B, H, Sq, Skv, 128, False)
        assert found == (FUSED_OF[(128, False)] if route == "fused" else None), (B, H, Sq, Skv, found)
        assert _route_name("sm_107a", B, H, Sq, Skv) == route, (B, H, Sq, Skv)


@pytest.mark.parametrize("arch", ARCHES)
def test_the_wide_split_calls(arch, monkeypatch) -> None:
    """``QSPLIT_WIDE`` is the shipped table ``SHIPPED_QSPLIT_WIDE``.  On ``sm_107a`` each call of one of its sizes
    ``(B * H, Sq, Skv)``, head dimension 128 without the mask, takes the split variant ``(128, False, True, q_split)``
    of its listed ``q_split`` in every batch split of its heads (one batch of ``B * H`` heads, ``B * H`` batches of one
    head and every other split) and no one-launch record; ``qsplit_piece`` holds only its one-batch calls that a piece
    holds, at the same ``q_split``; its FP32 partials have fewer than 2^31 elements.  At head dimension 64 or with the
    mask these calls keep their route, and so do the calls next to them (one head, 128 queries or 256 keys more or
    less, in every batch split of their heads).  With ``QSPLIT_WIDE`` None on every architecture, exactly the calls of
    its sizes that no piece holds change their route, each to the pair route (its route of 0.3.0); on ``sm_100a`` and
    ``sm_103a`` no call changes its route."""
    assert cake_jit.QSPLIT_WIDE == SHIPPED_QSPLIT_WIDE
    wide = SHIPPED_QSPLIT_WIDE[arch] or {}

    def splits(count: int) -> list[tuple[int, int]]:
        return [(b, count // b) for b in range(1, count + 1) if count % b == 0]

    def route(B: int, H: int, Sq: int, Skv: int, D: int, causal: bool) -> tuple:
        found = cake_jit.variant(D, causal, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)
        return found, _region_record(arch, B, H, Sq, Skv, D, causal)

    calls, listed = set(), {}
    for sizes in SHIPPED_QSPLIT_WIDE.values():
        for (count, Sq, Skv), q_split in (sizes or {}).items():
            assert q_split * count * Skv * 128 < 2**31, (count, Sq, Skv, q_split)
            forms = splits(count)
            assert (1, count) in forms and (count, 1) in forms, forms
            for B, H in forms:
                calls |= {(B, H, Sq, Skv, 128, False), (B, H, Sq, Skv, 64, False), (B, H, Sq, Skv, 128, True)}
                if (count, Sq, Skv) in wide:
                    listed[(B, H, Sq, Skv)] = wide[(count, Sq, Skv)]
            for dh, dq, dk in ((-1, 0, 0), (1, 0, 0), (0, -128, 0), (0, 128, 0), (0, 0, -256), (0, 0, 256)):
                calls |= {(B, H, Sq + dq, Skv + dk, 128, False) for B, H in splits(count + dh)}
    assert len(listed) == sum(len(splits(count)) for count, _, _ in wide), listed
    shipped = {call: route(*call) for call in calls}
    for call, (found, record) in shipped.items():
        B, H, Sq, Skv, D, causal = call
        q_split = listed.get((B, H, Sq, Skv)) if D == 128 and not causal else None
        if q_split is None:
            assert len(found) == 3 or B == 1, (arch, call, found)
            continue
        assert found == (128, False, True, q_split) and found in cake_jit.RECORD_OF, (arch, call, found)
        assert record is None, (arch, call, record)
        piece = cake_jit.qsplit_piece(arch, *call)
        assert piece is None or (B == 1 and piece[0] == q_split), (arch, call, piece)
    for each in ARCHES:
        monkeypatch.setitem(cake_jit.QSPLIT_WIDE, each, None)
    changed = {call: route(*call) for call, got in shipped.items() if route(*call) != got}
    moved = {
        (B, H, Sq, Skv, 128, False)
        for B, H, Sq, Skv in listed
        if cake_jit.qsplit_piece(arch, B, H, Sq, Skv, 128, False) is None
    }
    assert set(changed) == moved, sorted(changed)
    assert all(len(got[0]) == 3 and got[1] is None for got in changed.values()), changed
    assert moved, (arch, moved)


# The longest-first main route of the causal 1-CTA calls of head dimension 128: the (architecture, SM count) keys of
# ``MAIN_LPT_REGION`` (GB200 and GB300 with 152 SMs, VR200 with 212) and SM counts that have no pieces on any
# architecture (B200 and B300 with 148 SMs, and one other).
MAIN_LPT_KEYS = (("sm_100a", 152), ("sm_103a", 152), ("sm_107a", 212))
MAIN_LPT_NO_PIECES_SMS = (148, 132)
# The probe calls of the route (``B``, ``H``, ``S``; head dimension 128, the mask, ``Sq == Skv == S``) by key:
# ``MAIN_LPT_FASTER_CALLS`` were faster with ``bwd_main_causal_lpt`` than with ``bwd_main_causal`` beyond the
# identical-kernel controls' band in every counted round (per call and per kernel, two environments, two replicate runs
# on two nodes); ``MAIN_LPT_OTHER_CALLS`` were not (or were not measured).  Generated from the probe's verdict table.
MAIN_LPT_FASTER_CALLS: dict[tuple[str, int], tuple[tuple[int, int, int], ...]] = {
    ("sm_100a", 152): (  # GB200, 42 calls
        (1, 6, 4224), (1, 6, 6272), (1, 6, 6784), (1, 6, 8192), (1, 6, 8320), (1, 6, 12416), (1, 8, 2944), (1, 8, 3200),
        (1, 8, 4224), (1, 8, 6272), (1, 8, 6784), (1, 8, 8320), (1, 8, 12416), (1, 12, 2048), (1, 12, 2176),
        (1, 12, 2944), (1, 12, 3200), (1, 12, 4224), (1, 12, 6272), (1, 12, 6784), (1, 12, 8320), (1, 12, 12416),
        (1, 16, 2048), (1, 16, 2176), (1, 16, 2944), (1, 16, 3200), (1, 16, 4224), (1, 16, 6272), (1, 16, 6784),
        (1, 24, 2048), (1, 24, 2176), (1, 24, 2944), (1, 24, 3200), (1, 24, 4224), (1, 32, 2048), (1, 32, 2176),
        (2, 16, 2176), (1, 32, 2944), (1, 32, 3200), (1, 32, 4224), (1, 48, 2048), (1, 48, 2176),
    ),
    ("sm_103a", 152): (  # GB300, 54 calls
        (1, 6, 4224), (1, 6, 6272), (1, 6, 6784), (1, 6, 7680), (1, 6, 8320), (1, 6, 12416), (1, 8, 2944), (1, 8, 3200),
        (1, 8, 4224), (1, 8, 6272), (1, 8, 6784), (1, 8, 8320), (1, 8, 12416), (1, 12, 2048), (1, 12, 2176),
        (1, 12, 2944), (1, 12, 3200), (1, 12, 4224), (1, 12, 6272), (1, 12, 6784), (1, 12, 8320), (1, 12, 12416),
        (1, 16, 2048), (1, 16, 2176), (1, 16, 2944), (1, 16, 3200), (1, 16, 4224), (1, 16, 6272), (1, 16, 6784),
        (1, 16, 8320), (1, 16, 12416), (1, 24, 2048), (1, 24, 2176), (1, 24, 2944), (1, 24, 3200), (1, 24, 4224),
        (1, 24, 6272), (1, 24, 6784), (1, 24, 7680), (1, 24, 8320), (1, 32, 2048), (1, 32, 2176), (2, 16, 2176),
        (1, 32, 2944), (1, 32, 3200), (1, 32, 4224), (1, 32, 6272), (1, 32, 6784), (1, 32, 7680), (1, 48, 2048),
        (1, 48, 2176), (1, 48, 2944), (1, 48, 3200), (1, 64, 2048),
    ),
    ("sm_107a", 212): (  # VR200, 56 calls
        (1, 6, 6272), (1, 6, 6784), (1, 6, 8320), (1, 6, 12416), (1, 8, 4224), (1, 8, 6272), (1, 8, 6784), (1, 8, 8320),
        (1, 8, 12416), (1, 12, 2944), (1, 12, 3200), (1, 12, 4224), (1, 12, 6272), (1, 12, 6784), (1, 12, 8320),
        (1, 12, 12416), (1, 16, 2048), (1, 16, 2176), (1, 16, 2944), (1, 16, 3200), (1, 16, 4224), (1, 16, 6272),
        (1, 16, 6784), (1, 16, 8320), (1, 16, 12416), (1, 24, 2048), (1, 24, 2176), (1, 24, 2944), (1, 24, 3200),
        (1, 24, 4096), (1, 24, 4224), (1, 24, 6272), (1, 24, 6784), (1, 24, 8320), (1, 24, 12416), (1, 32, 2048),
        (1, 32, 2176), (2, 16, 2176), (1, 32, 2944), (1, 32, 3200), (1, 32, 4224), (1, 32, 6272), (1, 32, 6784),
        (1, 32, 8320), (1, 32, 12416), (1, 48, 2048), (1, 48, 2176), (1, 48, 2944), (1, 48, 3200), (1, 48, 4224),
        (1, 64, 2048), (1, 64, 2176), (1, 64, 2944), (8, 8, 2944), (1, 64, 3200), (4, 16, 3200),
    ),
}
MAIN_LPT_OTHER_CALLS: dict[tuple[str, int], tuple[tuple[int, int, int], ...]] = {
    ("sm_100a", 152): (  # GB200, 44 calls
        (1, 6, 2048), (1, 6, 2176), (1, 6, 2944), (1, 6, 3200), (1, 8, 2048), (1, 8, 2176), (1, 16, 8320),
        (1, 16, 12416), (1, 24, 6272), (1, 24, 6784), (1, 24, 8320), (1, 24, 12416), (1, 32, 6272), (1, 32, 6784),
        (1, 32, 8192), (1, 32, 8320), (1, 32, 12416), (1, 48, 2944), (1, 48, 3200), (1, 48, 4224), (1, 48, 6272),
        (1, 48, 6784), (1, 48, 8320), (1, 48, 12416), (1, 64, 2048), (1, 64, 2176), (1, 64, 2944), (8, 8, 2944),
        (1, 64, 3200), (4, 16, 3200), (1, 64, 4224), (1, 64, 6272), (1, 64, 6784), (1, 64, 8192), (1, 64, 8320),
        (2, 32, 8320), (1, 64, 12416), (1, 128, 2944), (1, 128, 3200), (4, 32, 4224), (1, 128, 6272), (1, 128, 6784),
        (4, 32, 8192), (1, 128, 8320),
    ),
    ("sm_103a", 152): (  # GB300, 33 calls
        (1, 6, 2048), (1, 6, 2176), (1, 6, 2944), (1, 6, 3200), (1, 8, 2048), (1, 8, 2176), (1, 24, 12416),
        (1, 32, 8320), (1, 32, 12416), (1, 48, 4224), (1, 48, 6272), (1, 48, 6784), (1, 48, 7680), (1, 48, 8320),
        (1, 48, 12416), (1, 64, 2176), (1, 64, 2944), (8, 8, 2944), (1, 64, 3200), (4, 16, 3200), (1, 64, 4224),
        (1, 64, 6272), (1, 64, 6784), (1, 64, 7680), (1, 64, 8320), (2, 32, 8320), (1, 64, 12416), (1, 128, 2944),
        (1, 128, 3200), (4, 32, 4224), (1, 128, 6272), (1, 128, 6784), (1, 128, 8320),
    ),
    ("sm_107a", 212): (  # VR200, 29 calls
        (1, 6, 2048), (1, 6, 2176), (1, 6, 2944), (1, 6, 3200), (1, 6, 4224), (1, 8, 2048), (1, 8, 2176), (1, 8, 2944),
        (1, 8, 3200), (1, 12, 2048), (1, 12, 2176), (1, 48, 6272), (1, 48, 6784), (1, 48, 8320), (1, 48, 12416),
        (1, 64, 4096), (1, 64, 4224), (1, 64, 6272), (1, 64, 6784), (1, 64, 8320), (2, 32, 8320), (1, 64, 12416),
        (1, 128, 2944), (1, 128, 3200), (1, 128, 4096), (4, 32, 4224), (1, 128, 6272), (1, 128, 6784), (1, 128, 8320),
    ),
}


def _main_lpt_inside(key: tuple[str, int], count: int, S: int) -> bool:
    """Whether a piece of ``MAIN_LPT_REGION[key]`` holds ``B * H == count`` and ``Sq == Skv == S``."""
    return any(lo <= count <= hi and s_lo <= S <= s_hi for lo, hi, s_lo, s_hi in cake_jit.MAIN_LPT_REGION[key])


def _batch_splits(count: int) -> list[tuple[int, int]]:
    """``(B, H)`` splits of ``count``: one batch of ``count`` heads, ``count`` batches of one head and, for an even
    ``count``, two batches."""
    splits = {(1, count), (count, 1)}
    if count % 2 == 0:
        splits.add((2, count // 2))
    return sorted(splits)


def test_the_longest_first_main_route_of_a_call() -> None:
    """``main_lpt_variant(variant, arch, B, H, Sq, Skv, sms)`` gives ``(128, True, False, "lpt")`` to a call whose
    ``variant`` is the causal 1-CTA key ``(128, True, False)``, with ``Sq == Skv`` and ``(B * H, Sq)`` in a piece of
    ``MAIN_LPT_REGION[(arch, sms)]``: each piece's four corners and centre, in every batch split.  One step outside
    each edge (``B * H`` or ``S`` one less or one more, at both ends and the middle of the edge), where no other piece
    holds the call, keeps ``(128, True, False)``.  Inside a piece every other key keeps its key, and so does a call
    with ``Sq != Skv`` and a call on an SM count with no pieces on its architecture (148 SMs of B200 and B300, the
    other keys' counts)."""
    assert set(cake_jit.MAIN_LPT_REGION) == set(MAIN_LPT_KEYS)
    assert dict(cake_jit.MAIN_LPT_OF) == MAIN_LPT_OF
    natural = (128, True, False)
    lpt = MAIN_LPT_OF[natural]
    others = [key for key in cake_jit.RECORD_OF if key not in MAIN_LPT_OF and key not in LPT_VARIANTS]
    assert len(others) == len(VARIANTS) + len(SPLIT_VARIANTS) - 1
    for arch, sms in MAIN_LPT_KEYS:
        pieces = cake_jit.MAIN_LPT_REGION[(arch, sms)]
        assert pieces, (arch, sms)
        no_pieces = sorted(set(MAIN_LPT_NO_PIECES_SMS) | {count for _, count in MAIN_LPT_KEYS} - {sms})
        for piece in pieces:
            lo, hi, s_lo, s_hi = piece
            assert 1 <= lo <= hi and 1 <= s_lo <= s_hi, (arch, sms, piece)
            mid, s_mid = (lo + hi) // 2, (s_lo + s_hi) // 2
            for count, S in [(c, s) for c in (lo, hi) for s in (s_lo, s_hi)] + [(mid, s_mid)]:
                for B, H in _batch_splits(count):
                    got = cake_jit.main_lpt_variant(natural, arch, B, H, S, S, sms)
                    assert got == lpt, (arch, sms, piece, B, H, S, got)
                    for key in others:
                        assert cake_jit.main_lpt_variant(key, arch, B, H, S, S, sms) == key, (arch, piece, key)
                    for Skv in (S - 1, S + 1, S - 128, S + 128):
                        got = cake_jit.main_lpt_variant(natural, arch, B, H, S, Skv, sms)
                        assert got == natural, (arch, sms, piece, B, H, S, Skv, got)
                    for count_sms in no_pieces:
                        if (arch, count_sms) in cake_jit.MAIN_LPT_REGION:
                            continue
                        got = cake_jit.main_lpt_variant(natural, arch, B, H, S, S, count_sms)
                        assert got == natural, (arch, count_sms, piece, B, H, S, got)
            outside = [(lo - 1, s) for s in (s_lo, s_mid, s_hi)] + [(hi + 1, s) for s in (s_lo, s_mid, s_hi)]
            outside += [(c, s_lo - 1) for c in (lo, mid, hi)] + [(c, s_hi + 1) for c in (lo, mid, hi)]
            for count, S in outside:
                if count < 1 or S < 1 or _main_lpt_inside((arch, sms), count, S):
                    continue
                for B, H in _batch_splits(count):
                    got = cake_jit.main_lpt_variant(natural, arch, B, H, S, S, sms)
                    assert got == natural, (arch, sms, piece, B, H, S, got)


def test_the_shipped_longest_first_region() -> None:
    """The pieces of ``MAIN_LPT_REGION`` hold every probe call of ``MAIN_LPT_FASTER_CALLS`` and none of
    ``MAIN_LPT_OTHER_CALLS`` of their architecture and SM count.  Each faster call reaches the longest-first key in the
    backward's order of routes: ``fused_record`` and ``direct_record`` give it no record, ``variant`` gives the causal
    1-CTA key and ``main_lpt_variant`` the longest-first key; each other call keeps the key ``variant`` gives it."""
    assert set(MAIN_LPT_FASTER_CALLS) == set(MAIN_LPT_OTHER_CALLS) == set(MAIN_LPT_KEYS)
    natural = (128, True, False)
    for (arch, sms), calls in MAIN_LPT_FASTER_CALLS.items():
        assert calls, (arch, sms)
        for B, H, S in calls:
            assert _main_lpt_inside((arch, sms), B * H, S), (arch, B, H, S)
            assert cake_jit.fused_record(arch, B, H, S, S, 128, True) is None, (arch, B, H, S)
            assert cake_jit.direct_record(arch, B, H, S, S, 128, True, sms) is None, (arch, B, H, S)
            variant = cake_jit.variant(128, True, batch=B, heads=H, seqlen_q=S, seqlen_kv=S, arch=arch)
            assert variant == natural, (arch, B, H, S, variant)
            got = cake_jit.main_lpt_variant(variant, arch, B, H, S, S, sms)
            assert got == MAIN_LPT_OF[natural], (arch, B, H, S, got)
    for (arch, sms), calls in MAIN_LPT_OTHER_CALLS.items():
        assert calls, (arch, sms)
        for B, H, S in calls:
            assert not _main_lpt_inside((arch, sms), B * H, S), (arch, B, H, S)
            variant = cake_jit.variant(128, True, batch=B, heads=H, seqlen_q=S, seqlen_kv=S, arch=arch)
            assert cake_jit.main_lpt_variant(variant, arch, B, H, S, S, sms) == variant, (arch, B, H, S)


@pytest.mark.parametrize("key", MAIN_LPT_KEYS, ids=[f"{arch}-{sms}" for arch, sms in MAIN_LPT_KEYS])
def test_the_backward_takes_the_longest_first_main_route(key, monkeypatch) -> None:
    """A causal call of head dimension 128 inside a piece of ``MAIN_LPT_REGION[(arch, sms)]`` (the first faster probe
    call of the key) looks up the host sequence of ``(128, True, False, "lpt")`` and, without one, launches through the
    stage launchers the 1-CTA route's preprocess, ``bwd_main_causal_lpt`` and the 1-CTA route's postprocess, and
    nothing else.  The same call on 148 SMs takes ``(128, True, False)`` and ``bwd_main_causal``.  With
    ``dkv_fp32=True`` it launches the FP32 dK / dV build of ``bwd_main_causal``.  Meta tensors stand for the
    operands."""
    arch, sms = key
    B, H, S = MAIN_LPT_FASTER_CALLS[key][0]
    natural = (128, True, False)
    pre, main, post = cake_jit.RECORD_OF[natural]
    calls = _recorded_routes(monkeypatch)
    for count, variant, record in ((sms, MAIN_LPT_OF[natural], MAIN_LPT_RECORD), (148, natural, main)):
        calls.clear()
        q, k, lse = _meta_operands(monkeypatch, arch, count, B, H, S, S, D=128)
        dq, dk, dv = cake_backend.cake_fmha_nondet_train_backward(q, k, k, q, lse, q, causal=True)
        launched = [(what, name) for what, name, _ in calls]
        want = [("sequence", variant), ("launch_bwd_pre", pre), ("launch_bwd_main", record), ("launch_bwd_post", post)]
        assert launched == want, (arch, count, launched)
        assert tuple(dq.shape) == (B, S, H, 128) and tuple(dk.shape) == tuple(dv.shape) == (B, S, H, 128)
        assert dq.dtype == dk.dtype == dv.dtype == torch.bfloat16
    stages = _recorded_stages(monkeypatch)
    monkeypatch.setattr(cake_backend, "device_sms", lambda index: sms)
    _dkv_fp32_meta_backward(monkeypatch, arch, 128, Case(B, H, S))
    launched = [(name, record) for name, record, _ in stages]
    want = [("launch_bwd_pre", pre), ("launch_bwd_main", DKV_F32_OF[main]), ("launch_bwd_post", post)]
    assert launched == want, (arch, launched)


def test_the_accumulator_layouts() -> None:
    """The judge's helper writes and reads the FP32 dQ accumulator in the layout of each main kernel: per 128-row tile
    of a head, element ``(r, d)`` at ``(d // 4) * 512 + r * 4 + d % 4`` (the 1-CTA kernels) or at ``(r // 64) * 8192 +
    (d // 4) * 256 + (r % 64) * 4 + d % 4`` (the 2-CTA kernel, head dimension 128); each layout reads back."""
    B, H, S, D = 2, 3, 384, 128
    values = torch.arange(B * H * S * D, dtype=torch.float64).view(B * H, S, D)
    for pair in (False, True):
        acc = accumulator(values, pair=pair)
        assert acc.shape == (B * H * S * D,)
        for bh, row, d in ((0, 0, 0), (1, 5, 7), (2, 63, 127), (3, 64, 1), (4, 130, 66), (5, 383, 125)):
            tile, r = divmod(row, 128)
            if pair:
                at = (r // 64) * 8192 + (d // 4) * 256 + (r % 64) * 4 + d % 4
            else:
                at = (d // 4) * 512 + r * 4 + d % 4
            assert acc[(bh * (S // 128) + tile) * 128 * D + at] == values[bh, row, d], (pair, bh, row, d)
        back = from_accumulator(acc, B, H, S, D, pair=pair)
        assert torch.equal(back, values.view(B, H, S, D)), pair
    assert not torch.equal(accumulator(values, pair=True), accumulator(values, pair=False))


def test_grids_cover_every_tile() -> None:
    """A CTA per 128-row query tile of each (head, batch) for the preprocess and the postprocess, per 128-key block of
    each (head, batch) for the main stage, and for the one-launch stage one per query tile (the Q-owners) then one per
    key block (the KV-owners): the grid is ``(tiles, H, B)`` (the kernels read the head from ``blockIdx.y`` and the
    batch from ``blockIdx.z``).  A call on the pair route has an even key-block count, so the 2-CTA main kernel's
    clusters of two CTAs along x tile its grid."""
    rng = random.Random(7091)
    for _ in range(200):
        B, H = rng.randint(1, 64), rng.randint(1, 64)
        Sq, Skv = 128 * rng.randint(1, 96), 128 * rng.randint(1, 96)
        dims = dict(batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv)
        assert tuple(cake_jit.grid("bwd_pre", **dims)) == (Sq // 128, H, B), dims
        assert tuple(cake_jit.grid("bwd_main", **dims)) == (Skv // 128, H, B), dims
        assert tuple(cake_jit.grid("bwd_post", **dims)) == (Sq // 128, H, B), dims
        assert tuple(cake_jit.grid("bwd_fused", **dims)) == (Sq // 128 + Skv // 128, H, B), dims
        for arch in ARCHES:
            if cake_jit.variant(128, False, batch=B, heads=H, seqlen_q=Sq, seqlen_kv=Skv, arch=arch)[2]:
                assert cake_jit.grid("bwd_main", **dims)[0] % 2 == 0, (dims, arch)


def test_stage_launchers_take_named_buffers() -> None:
    """Each stage launcher takes the record name, then its buffers and scalars by keyword only."""
    for launcher, keywords in LAUNCHER_KEYWORDS.items():
        params = list(inspect.signature(getattr(cake_backend, launcher)).parameters.values())
        assert params[0].kind in (params[0].POSITIONAL_ONLY, params[0].POSITIONAL_OR_KEYWORD), launcher
        rest = params[1:]
        assert all(p.kind is p.KEYWORD_ONLY for p in rest), launcher
        assert sorted(p.name for p in rest) == sorted(keywords), launcher


@pytest.mark.parametrize("key", [pytest.param(key, id=key_id) for key, key_id in MAIN_KEYS])
def test_stage_launchers_pass_the_registry_arguments_positionally(key, monkeypatch) -> None:
    """The records ``RECORD_OF`` names for every variant of ``VARIANTS`` and for the longest-first key (with
    ``bwd_main_causal_lpt``) are launched positionally by their stage launchers (a split variant's records launch only
    through its host sequence), and each FFI entry gets the same arguments and grid, of the same types, as through the
    registry-ordered launch of ``_launch`` (no device: the FFI entry is a recorder)."""
    D, pair = key[0], key[2]
    calls = []
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: ARCHES[0])
    monkeypatch.setattr(cake_backend, "_entry", lambda name, arch: lambda *args: calls.append((name, args)))
    # Sizes and tile counts all distinct, so a swapped integer argument or grid axis changes the recorded call (an even
    # key-block count on the pair route).
    B, H, Sq, Skv = 2, 3, 5 * cake_jit.BLOCK, (8 if pair else 7) * cake_jit.BLOCK
    assert len({B, H, Sq, Skv, Sq // cake_jit.BLOCK, Skv // cake_jit.BLOCK}) == 6
    bf16, fp32 = {"dtype": torch.bfloat16}, {"dtype": torch.float32}
    q, out, dout, dq = (torch.empty(B, Sq, H, D, **bf16) for _ in range(4))
    k, v, dk, dv = (torch.empty(B, Skv, H, D, **bf16) for _ in range(4))
    lse = torch.empty(B, H, Sq, **fp32)
    lse_log2, dpsum = torch.empty(B * H, Sq, **fp32), torch.empty(B * H, Sq, **fp32)
    dq_accum = torch.empty(B * H * Sq * D, **fp32)
    pre, main, post = cake_jit.RECORD_OF[key]

    def launch_all() -> list:
        calls.clear()
        cake_backend.launch_bwd_pre(pre, out=out, dout=dout, lse=lse, lse_log2=lse_log2, dpsum=dpsum, dq_accum=dq_accum)
        cake_backend.launch_bwd_main(
            main,
            q=q,
            k=k,
            v=v,
            dout=dout,
            lse_log2=lse_log2,
            dpsum=dpsum,
            dq_accum=dq_accum,
            dk=dk,
            dv=dv,
            softmax_scale=0.0883883,
        )
        cake_backend.launch_bwd_post(post, dq_accum=dq_accum, dq=dq, softmax_scale=0.0883883)
        return list(calls)

    for stage, name in zip(CLOSURE_STAGES, (pre, main, post), strict=True):
        assert cake_backend._positional(name, stage), (stage, name)
    positional = launch_all()
    monkeypatch.setattr(cake_backend, "_positional", lambda name, stage: False)
    registry = launch_all()
    assert [name for name, _ in positional] == [name for name, _ in registry] == [pre, main, post]
    for (name, got), (_, want) in zip(positional, registry, strict=True):
        assert len(got) == len(want), name
        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            assert type(a) is type(b), (name, i, type(a), type(b))
            assert a is b if isinstance(a, torch.Tensor) else a == b, (name, i, a, b)


@pytest.mark.parametrize("D", HEAD_DIMS, ids=[f"d{D}" for D in HEAD_DIMS])
def test_the_fused_launcher_passes_the_registry_arguments_positionally(D, monkeypatch) -> None:
    """Every ``FUSED_OF`` record is launched positionally by ``launch_bwd_fused``, and its FFI entry gets the same
    arguments and grid, of the same types, as through the registry-ordered launch of ``_launch`` (no device: the FFI
    entry is a recorder): the build without the mask and the causal build of the head dimension."""
    calls = []
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: ARCHES[0])
    monkeypatch.setattr(cake_backend, "_entry", lambda name, arch: lambda *args: calls.append((name, args)))
    # Sizes and tile counts all distinct, so a swapped integer argument or grid axis changes the recorded call.
    B, H, Sq, Skv = 2, 3, 5 * cake_jit.BLOCK, 7 * cake_jit.BLOCK
    tiles = (Sq // cake_jit.BLOCK, Skv // cake_jit.BLOCK, (Sq + Skv) // cake_jit.BLOCK)
    assert len({B, H, Sq, Skv, *tiles}) == 7
    bf16 = {"dtype": torch.bfloat16}
    q, out, dout, dq = (torch.empty(B, Sq, H, D, **bf16) for _ in range(4))
    k, v, dk, dv = (torch.empty(B, Skv, H, D, **bf16) for _ in range(4))
    lse = torch.empty(B, H, Sq, dtype=torch.float32)
    positional_of = cake_backend._positional

    def launch(name: str) -> list:
        calls.clear()
        cake_backend.launch_bwd_fused(
            name, q=q, k=k, v=v, out=out, lse=lse, dout=dout, dq=dq, dk=dk, dv=dv, softmax_scale=0.0883883
        )
        return list(calls)

    for causal in (False, True):
        name = cake_jit.FUSED_OF[(D, causal)]
        monkeypatch.setattr(cake_backend, "_positional", positional_of)
        assert cake_backend._positional(name, "bwd_fused"), name
        positional = launch(name)
        monkeypatch.setattr(cake_backend, "_positional", lambda name, stage: False)
        registry = launch(name)
        assert [found for found, _ in positional] == [found for found, _ in registry] == [name]
        (_, got), (_, want) = positional[0], registry[0]
        assert len(got) == len(want), name
        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            assert type(a) is type(b), (name, i, type(a), type(b))
            assert a is b if isinstance(a, torch.Tensor) else a == b, (name, i, a, b)
        assert tuple(got[-3:]) == (tiles[2], H, B), (name, got[-3:])


# The causal calls of the ``dkv_fp32`` route tests (``Sq == Skv == S``): one head pair of 256 queries and keys, 16
# (head, batch) pairs of 1024 and three heads of 4096.  The test checks which routes they reach on each architecture.
DKV_F32_CASES = (Case(1, 2, 256), Case(2, 8, 1024), Case(1, 3, 4096))


def _dkv_fp32_meta_backward(monkeypatch, arch: str, D: int, case: Case) -> tuple:
    """The ``dkv_fp32=True`` causal backward of ``case`` (``Sq == Skv == case.S``) at head dimension ``D`` on ``arch``,
    with meta tensors for the operands (no device): the operand checks give the sizes and the scale ``D ** -0.5``, and
    ``device_arch`` gives ``arch``.  The caller patches what the call launches."""
    B, H, S = case.B, case.H, case.S
    monkeypatch.setattr(cake_backend, "_accepted", lambda *args: (B, H, S, S, D, D**-0.5))
    monkeypatch.setattr(cake_backend, "device_arch", lambda index: arch)
    q = torch.empty(B, S, H, D, dtype=torch.bfloat16, device="meta")
    lse = torch.empty(B, H, S, dtype=torch.float32, device="meta")
    return cake_backend.cake_fmha_nondet_train_backward(q, q, q, q, lse, q, causal=True, dkv_fp32=True)


def _recorded_stages(monkeypatch) -> list:
    """Patch the stage launchers, ``launch_bwd_fused``, ``_sequence`` and ``fused_record``: each call of one appends
    ``(function, record or arguments, keywords)`` to the returned list and launches nothing."""
    calls = []
    for name in ("launch_bwd_pre", "launch_bwd_main", "launch_bwd_post", "launch_bwd_fused"):
        monkeypatch.setattr(cake_backend, name, lambda record, name=name, **kw: calls.append((name, record, kw)))
    monkeypatch.setattr(cake_backend, "_sequence", lambda *key: calls.append(("_sequence", key, {})))
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: calls.append(("fused_record", args, {})))
    return calls


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("D", HEAD_DIMS, ids=[f"d{D}" for D in HEAD_DIMS])
def test_dkv_fp32_launches_the_fp32_main_build_of_its_variant(D, arch, monkeypatch) -> None:
    """A causal ``dkv_fp32=True`` call (meta operands, no device) launches through the stage launchers, in order, the
    preprocess, the FP32 dK / dV build ``DKV_F32_OF[main]`` and the postprocess of the variant ``variant`` gives it,
    and nothing else: it reads no ``fused_record`` (also for a call inside the one-launch region), launches no
    one-launch record and looks up no host sequence.  The main stage writes the returned FP32 ``dk`` and ``dv``
    (``[B, S, H, D]``) and the postprocess the returned BF16 ``dq``, over the workspace of the stage-launcher path.  On
    each architecture and head dimension the calls of ``DKV_F32_CASES`` include one inside the one-launch region, one on
    the 1-CTA route and, at head dimension 128 where the architecture has a causal pair region, one on the pair
    route."""
    fused_record = cake_jit.fused_record
    calls = _recorded_stages(monkeypatch)
    fp32 = torch.float32
    reached = set()
    for case in DKV_F32_CASES:
        B, H, S = case.B, case.H, case.S
        variant = cake_jit.variant(D, True, batch=B, heads=H, seqlen_q=S, seqlen_kv=S, arch=arch)
        if fused_record(arch, B, H, S, S, D, True) is not None:
            reached.add("one-launch region")
        reached.add("pair" if variant[2] else "one_cta")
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
        buffers = [(tuple(pre_kw[n].shape), pre_kw[n].dtype) for n in ("lse_log2", "dpsum", "dq_accum")]
        assert buffers == [((B * H, S), fp32), ((B * H, S), fp32), ((B * H * S * D,), fp32)], case
        assert all(main_kw[n] is pre_kw[n] for n in ("lse_log2", "dpsum", "dq_accum")), case
        assert post_kw["dq_accum"] is pre_kw["dq_accum"], case
    pair = D == 128 and bool(cake_jit.PAIR_REGIONS[arch][True])
    assert reached == {"one-launch region", "one_cta"} | ({"pair"} if pair else set()), reached


def test_dkv_fp32_with_an_empty_batch_launches_nothing(monkeypatch) -> None:
    """``B == 0`` with ``dkv_fp32=True``: an empty BF16 ``dq`` and empty FP32 ``dk`` and ``dv`` of the operands'
    shapes, no launch and no lookup, and no alert under ``torch.use_deterministic_algorithms(True)`` (meta operands, no
    device)."""
    calls = _recorded_stages(monkeypatch)
    was, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        dq, dk, dv = _dkv_fp32_meta_backward(monkeypatch, "sm_103a", 128, Case(0, 2, 256))
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn_only)
    assert calls == [], calls
    assert (dq.dtype, tuple(dq.shape)) == (torch.bfloat16, (0, 256, 2, 128))
    assert [(t.dtype, tuple(t.shape)) for t in (dk, dv)] == [(torch.float32, (0, 256, 2, 128))] * 2


def test_dkv_fp32_raises_the_alert_before_it_launches(monkeypatch) -> None:
    """Under ``torch.use_deterministic_algorithms(True)`` a causal ``dkv_fp32=True`` call raises PyTorch's alert,
    naming the entry, before any launch (meta operands, no device)."""
    calls = _recorded_stages(monkeypatch)
    was, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(RuntimeError, match=f"{ENTRY} does not have a deterministic implementation"):
            _dkv_fp32_meta_backward(monkeypatch, "sm_103a", 128, Case(2, 8, 1024))
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn_only)
    assert calls == [], calls


def test_dkv_fp32_without_an_fp32_build_is_a_runtime_error(monkeypatch) -> None:
    """A causal variant whose main record has no ``DKV_F32_OF`` entry is a ``RuntimeError`` naming the variant and the
    record, before any launch: no BF16 fallback (meta operands, no device)."""
    calls = _recorded_stages(monkeypatch)
    monkeypatch.setattr(cake_jit, "DKV_F32_OF", {})
    variant = cake_jit.variant(128, True, batch=2, heads=8, seqlen_q=1024, seqlen_kv=1024, arch="sm_103a")
    with pytest.raises(RuntimeError) as info:
        _dkv_fp32_meta_backward(monkeypatch, "sm_103a", 128, Case(2, 8, 1024))
    assert str(variant) in str(info.value) and cake_jit.RECORD_OF[variant][1] in str(info.value), info.value
    assert calls == [], calls


# The one-key-block route at both sides of each bound of ``direct_record``: one wave (``B * H`` one below and at the SM
# count) and a mean fill of three quarters over two and three waves (``4 * B * H`` just below and at ``3 * sms * W``,
# ``W = ceil(B * H / sms)``), and calls past whole waves, for the SM counts of B200 (148), GB200 and GB300 (152) and
# VR200 (212): (sms, B * H, the route on ``sm_100a`` and ``sm_103a``).  The deterministic package has the same rule.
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
# The SM count of GB200 and GB300.
DIRECT_SMS = 152


def test_the_one_key_block_route_of_a_call() -> None:
    """``direct_record`` gives ``bwd_main_hd64_direct`` to a head-dimension 64 call without the mask and with 128 keys,
    on ``sm_100a`` and ``sm_103a``, exactly when its ``B * H`` CTAs make at least one wave of the device's SMs and fill
    the ``W = ceil(B * H / sms)`` waves at least three quarters on average: each call of ``DIRECT_EDGES``, on both
    sides of each bound, in every split of ``B * H`` into batches and heads and at any query length.  It never gives
    it on ``sm_107a`` or to a call of ``DIRECT_NEIGHBOURS`` (the causal mask, head dimension 128, another key
    length)."""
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
                    for Skv, D, causal in DIRECT_NEIGHBOURS:
                        found = cake_jit.direct_record(arch, B, H, Sq, Skv, D, causal, sms)
                        assert found is None, (arch, sms, B, H, Sq, Skv, D, causal, found)


def test_the_one_key_block_record_is_a_main_record_of_its_own() -> None:
    """``bwd_main_hd64_direct`` is a main-stage record built for the three architectures (``sm_107a`` ships it without
    a route); no ``RECORD_OF`` variant, one-launch table or host sequence names it, so only ``direct_record`` routes to
    it."""
    rec = cake_jit.MODULES[cake_jit.DIRECT_RECORD]
    assert rec["stage"] == "bwd_main" and tuple(rec["arches"]) == ARCHES
    assert rec["library"] == "cake_fmha_train_d85997650e64a04a97d0"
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


@pytest.mark.parametrize("arch", ("sm_100a", "sm_103a"))
def test_the_backward_takes_the_one_key_block_route(arch, monkeypatch) -> None:
    """A call that ``direct_record`` places on the one-key-block route (``B * H`` 608 with 128 queries and keys, four
    whole waves of 152 SMs, outside the one-launch region) launches ``bwd_main_hd64_direct`` once through
    ``launch_bwd_main_direct``, with the six operands, the three outputs it returns and the scale, and nothing else:
    no one-launch record, host sequence, stage launcher or workspace.  Under
    ``torch.use_deterministic_algorithms(True)`` it raises PyTorch's alert, naming the det module, before it launches.
    The route reads the SM count: with 1024 SMs (less than one wave) the same call takes the route of ``variant``.
    Meta tensors stand for the operands."""
    B, H, Sq, Skv = 8, 76, 128, 128
    assert cake_jit.fused_record(arch, B, H, Sq, Skv, 64, False) is None
    calls = _recorded_routes(monkeypatch)
    q, k, lse = _meta_operands(monkeypatch, arch, DIRECT_SMS, B, H, Sq, Skv)
    dq, dk, dv = cake_backend.cake_fmha_nondet_train_backward(q, k, k, q, lse, q)
    assert [(what, name) for what, name, _ in calls] == [("direct", cake_jit.DIRECT_RECORD)], calls
    kw = calls[0][2]
    assert kw["q"] is q and kw["k"] is k and kw["v"] is k and kw["out"] is q and kw["dout"] is q and kw["lse"] is lse
    assert kw["dq"] is dq and kw["dk"] is dk and kw["dv"] is dv and kw["softmax_scale"] == 64**-0.5
    assert tuple(dq.shape) == (B, Sq, H, 64) and tuple(dk.shape) == tuple(dv.shape) == (B, Skv, H, 64)
    assert dq.dtype == dk.dtype == dv.dtype == torch.bfloat16
    calls.clear()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(RuntimeError, match="cake_fmha_det_train"):
            cake_backend.cake_fmha_nondet_train_backward(q, k, k, q, lse, q)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    assert calls == [], calls
    q, k, lse = _meta_operands(monkeypatch, arch, 1024, B, H, Sq, Skv)
    cake_backend.cake_fmha_nondet_train_backward(q, k, k, q, lse, q)
    assert calls and all(what != "direct" for what, *_ in calls), calls


def test_the_backward_reads_the_one_launch_route_before_the_one_key_block_route(monkeypatch) -> None:
    """A call that ``fused_record`` gives a one-launch record takes it and never reads ``direct_record``: the call of
    608 CTAs with 128 queries and keys on 152 SMs, with ``fused_record`` patched to give ``FUSED_OF[(64, False)]``."""
    read = []
    calls = _recorded_routes(monkeypatch)
    monkeypatch.setattr(cake_jit, "direct_record", lambda *args: read.append(args))
    monkeypatch.setattr(cake_jit, "fused_record", lambda *args: cake_jit.FUSED_OF[(64, False)])
    for arch in ARCHES:
        calls.clear()
        q, k, lse = _meta_operands(monkeypatch, arch, DIRECT_SMS, 8, 76, 128, 128)
        cake_backend.cake_fmha_nondet_train_backward(q, k, k, q, lse, q)
        assert [(what, name) for what, name, _ in calls] == [("fused", cake_jit.FUSED_OF[(64, False)])], calls
    assert read == [], read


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


def test_the_package_exports_the_backend_entry() -> None:
    assert pkg.cake_fmha_nondet_train_backward is cake_backend.cake_fmha_nondet_train_backward
    assert ENTRY in pkg.__all__ and ENTRY in cake_backend.__all__


def test_manifest_covers_every_record_and_its_sources() -> None:
    manifest = _manifest_or_skip()
    assert manifest["schema"] == "cake-build/1"
    assert manifest["package"] == PACKAGE_IMPORT
    entries = {entry["name"]: entry for entry in manifest["libraries"]}
    libraries = (*cake_jit.MODULES.values(), *cake_jit.SEQUENCES.values())
    wanted = {f"{rec['library']}_{arch}" for rec in libraries for arch in rec["arches"]}
    assert set(entries) == wanted
    assert len(entries) == len(libraries) * len(ARCHES)
    for name, entry in entries.items():
        assert entry["arch"] in ARCHES, name
        assert name.endswith("_" + entry["arch"]), name
        assert entry["path"] == f"aot/{name}.so", name
        assert entry["entry"] == "run", name
        for rel, digest in entry["sha256"].items():
            assert hashlib.sha256((PACKAGE_DIR / rel).read_bytes()).hexdigest() == digest, (name, rel)
    assert (PACKAGE_DIR / "csrc" / "cake_ffi_checks.h").is_file()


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
    records = sum(len(rec["arches"]) for rec in (*cake_jit.MODULES.values(), *cake_jit.SEQUENCES.values()))
    assert result.stdout.strip() == f"ok {PACKAGE_IMPORT} {records}"


def test_the_prebuilt_library_is_preferred() -> None:
    """A builder's ``aot/<name>.so`` is served before the JIT path; without one the JIT spec names the entry."""
    _manifest_or_skip()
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
    ``os.environ[...]``, ``... in os.environ`` or ``os.getenv(...)`` -- a string literal, or a loop variable over a
    tuple / list of string literals -- and the lines of every other ``environ`` / ``getenv`` use."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def keys(expr: ast.AST, at: ast.AST) -> set[str] | None:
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
    """No module of the package reads an environment variable, except the JIT shim (``_cake_pplx_jit.py``), which
    reads exactly :data:`JIT_SHIM_ENVIRONMENT_VARIABLES`, each by a literal name."""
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
    assert shim == JIT_SHIM_ENVIRONMENT_VARIABLES, (
        sorted(shim - JIT_SHIM_ENVIRONMENT_VARIABLES) if shim is not None else "no _cake_pplx_jit.py",
        sorted(JIT_SHIM_ENVIRONMENT_VARIABLES - shim) if shim is not None else None,
    )


# ----------------------------------------------------------------------------------------------------------------
# On SM100 / SM103 / SM107: every record loads


def test_the_records_of_every_variant_load(device) -> None:
    arch = cake_backend.device_arch(device.index)
    assert arch in ARCHES
    for variant, names in cake_jit.RECORD_OF.items():
        for name in names:
            assert callable(getattr(cake_backend.load(name, arch), cake_jit.MODULES[name]["ffi_entry"])), (
                variant,
                name,
            )
    for key, name in cake_jit.FUSED_OF.items():
        assert callable(getattr(cake_backend.load(name, arch), cake_jit.MODULES[name]["ffi_entry"])), (key, name)


# ----------------------------------------------------------------------------------------------------------------
# Each stage on its own, judged against the naive BF16 tier


@pytest.mark.parametrize("case", PRE_CASES, ids=[case.id for case in PRE_CASES])
@pytest.mark.parametrize("D", HEAD_DIMS, ids=[f"d{D}" for D in HEAD_DIMS])
def test_the_preprocess_matches_the_reference(D, case, device, record_property) -> None:
    """``dPsum`` and ``LSE_log2`` (0 on the rows whose ``lse`` is ``-inf``) meet the tier, and ``dQ_accum`` is
    cleared to exactly 0 (the tier's error there is 0)."""
    name = cake_jit.RECORD_OF[(D, False, False)][0]

    def draw(seed: int):
        t = pre_inputs(case, D, seed=seed, device=device)
        cake_backend.launch_bwd_pre(
            name, out=t.out, dout=t.dout, lse=t.lse, lse_log2=t.lse_log2, dpsum=t.dpsum, dq_accum=t.dq_accum
        )
        return judged_stage(pre_outputs, t, {"dPsum": t.dpsum, "LSE_log2": t.lse_log2, "dQ_accum": t.dq_accum})

    judge_draws(record_property, draw)


@pytest.mark.parametrize(("key", "case"), MAIN_PARAMS)
def test_the_main_stage_matches_the_reference(key, case, device, record_property) -> None:
    """The main stage alone on its own inputs (the FP32 ``LSE_log2`` and ``dPsum`` as stored, ``dQ_accum`` zeroed,
    ``dK`` and ``dV`` filled with NaN), the main record of every variant and of the longest-first key
    (``bwd_main_causal_lpt``, in the 1-CTA layout): ``dQ_accum`` (the unscaled ``dS K`` in the reduction layout, or in
    the pair-row layout for a 2-CTA main kernel), ``dK`` and ``dV`` meet the tier of the same formula on the same
    inputs."""
    D, causal, pair = key[:3]
    name = cake_jit.RECORD_OF[key][1]

    def draw(seed: int):
        x = make_inputs(case, D, causal=causal, seed=seed, device=device)
        m = main_buffers(x)
        cake_backend.launch_bwd_main(
            name,
            q=x.q,
            k=x.k,
            v=x.v,
            dout=x.dout,
            lse_log2=m.lse_log2,
            dpsum=m.dpsum,
            dq_accum=m.dq_accum,
            dk=m.dk,
            dv=m.dv,
            softmax_scale=x.softmax_scale,
        )
        return judged_stage(
            lambda _, dtype: main_outputs(x, m, dtype, pair=pair),
            x,
            {"dQ_accum": m.dq_accum, "dK": m.dk, "dV": m.dv},
        )

    judge_draws(record_property, draw)


@pytest.mark.parametrize("case", POST_CASES, ids=[case.id for case in POST_CASES])
@pytest.mark.parametrize(("D", "pair"), POST_VARIANTS, ids=POST_IDS)
def test_the_postprocess_matches_the_reference(D, pair, case, device, record_property) -> None:
    """``dq = bf16(dQ_accum * softmax_scale)``, written in the input layout ``[B, Sq, H, D]`` over a NaN-filled
    buffer, meets the tier; the pair-row build reads ``dQ_accum`` in the 2-CTA main kernel's layout."""
    name = cake_jit.RECORD_OF[(D, False, pair)][2]

    def draw(seed: int):
        t = post_inputs(case, D, seed=seed, device=device)
        cake_backend.launch_bwd_post(name, dq_accum=t.dq_accum, dq=t.dq, softmax_scale=t.softmax_scale)
        return judged_stage(lambda u, dtype: post_outputs(u, dtype, pair=pair), t, {"dq": t.dq})

    judge_draws(record_property, draw)


def _launch_fused(name: str, x) -> dict[str, torch.Tensor]:
    """``launch_bwd_fused`` of the record ``name`` on the operands ``x``, over ``dq`` ``[B, Sq, H, D]``, ``dk`` and
    ``dv`` ``[B, Skv, H, D]`` (BF16 on the operands' device) filled with NaN, which it returns by name."""
    nan = {"device": x.q.device, "dtype": torch.bfloat16}
    dq = torch.full(tuple(x.q.shape), math.nan, **nan)
    dk = torch.full(tuple(x.k.shape), math.nan, **nan)
    dv = torch.full(tuple(x.k.shape), math.nan, **nan)
    cake_backend.launch_bwd_fused(
        name, q=x.q, k=x.k, v=x.v, out=x.out, lse=x.lse, dout=x.dout, dq=dq, dk=dk, dv=dv, softmax_scale=x.softmax_scale
    )
    return {"dq": dq, "dk": dk, "dv": dv}


@pytest.mark.parametrize(("D", "case"), FUSED_PARAMS)
def test_the_fused_stage_matches_the_reference(D, case, device, record_property) -> None:
    """The one-launch stage alone (``launch_bwd_fused`` on the record ``FUSED_OF`` names for the head dimension, no
    mask), from the forward's ``out`` and ``lse``, ``dq``, ``dk`` and ``dv`` filled with NaN: ``dq``, ``dk`` and ``dv``
    meet the tier of the same formula on the same inputs with the row statistics the kernel makes itself
    (``fused_outputs``), on the kernel's own cases."""
    name = cake_jit.FUSED_OF[(D, False)]

    def draw(seed: int):
        x = make_inputs(case, D, causal=False, seed=seed, device=device)
        return judged_stage(lambda _, dtype: fused_outputs(x, dtype), x, _launch_fused(name, x))

    judge_draws(record_property, draw)


@pytest.mark.parametrize(("D", "case"), FUSED_PARAMS)
def test_the_fused_stage_is_run_to_run_bitwise(D, case, device) -> None:
    """The one-launch stage writes ``dq``, ``dk`` and ``dv`` each in one fixed order: three launches on the same
    inputs, each over NaN-filled outputs, give the same bits, every element finite."""
    name = cake_jit.FUSED_OF[(D, False)]
    x = make_inputs(case, D, causal=False, seed=5, device=device)
    runs = [_launch_fused(name, x) for _ in range(3)]
    torch.cuda.synchronize(device)
    assert_backward_contract("fused", x, runs[0])
    for i, run in enumerate(runs[1:], start=2):
        for label, value in run.items():
            assert torch.equal(value.view(torch.int16), runs[0][label].view(torch.int16)), f"run {i}: {label} bits"


# ----------------------------------------------------------------------------------------------------------------
# The backward: one launch, or the three stages composed


def _count_fused_launches(monkeypatch) -> list:
    """Wrap ``launch_bwd_fused`` so that every call appends its record name to the returned list, then launches."""
    launches = []
    launch = cake_backend.launch_bwd_fused

    def counted(name, **kwargs):
        launches.append(name)
        launch(name, **kwargs)

    monkeypatch.setattr(cake_backend, "launch_bwd_fused", counted)
    return launches


@pytest.mark.parametrize(("D", "causal", "pair", "case", "fused"), BACKWARD_PARAMS)
def test_the_backward_matches_the_reference(D, causal, pair, case, fused, device, monkeypatch, record_property) -> None:
    """``dq``, ``dk`` and ``dv`` of the backward hold the contract (BF16, contiguous, the inputs' layouts, finite) and
    meet the tier of the backward formula on the same inputs (``dPsum`` from ``out`` and ``dout``), on the cases of
    each variant (``pair``: the pair route's cases, whose key lengths are multiples of 256), each call on that
    variant's route (``_pin_route``: the pair route's cases with every call in a pair region, the 1-CTA cases with
    none) with the one-launch route turned off, and on the one-launch stage's cases unpatched; a pair case with more
    keys than queries takes the 1-CTA route.  The call takes the route ``fused_record`` and ``variant`` pick for it: it
    launches the one-launch record once exactly when ``fused_record`` gives it."""
    _pin_route(monkeypatch, pair)
    arch = cake_backend.device_arch(device.index)
    found = cake_jit.variant(D, causal, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.kv, arch=arch)
    assert found == (D, causal, pair and case.S >= case.kv), (arch, found)
    if not fused:
        monkeypatch.setattr(cake_jit, "fused_record", lambda *args: None)
    record = cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, D, causal)
    launches = _count_fused_launches(monkeypatch)

    def draw(seed: int):
        x = make_inputs(case, D, causal=causal, seed=seed, device=device)
        launches.clear()
        dq, dk, dv = cake_backend.cake_fmha_nondet_train_backward(
            x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=causal
        )
        assert launches == ([] if record is None else [record]), (record, launches)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


# The backward's calls with fewer queries than keys on the shipped tables (no pin): the least call within the bounds of
# ``PAIR_FEWER_QUERIES`` (``B * H`` 2, 4096 queries, 8192 keys) and the call of ``B * H`` 8 there, on the pair route
# where the architecture has the bounds and on the 1-CTA route where it has none; outside every one-launch piece.
FEWER_QUERIES_CASES = (Case(1, 2, 4096, 8192), Case(1, 8, 4096, 8192))


@pytest.mark.parametrize("case", FEWER_QUERIES_CASES, ids=[f"d128-{case.id}" for case in FEWER_QUERIES_CASES])
def test_the_backward_with_fewer_queries_matches_the_reference(case, device, monkeypatch, record_property) -> None:
    """A head-dimension 128 call without the mask with fewer queries than keys, on the shipped tables: ``variant``
    gives it the pair route exactly when the call is within the bounds ``SHIPPED_PAIR_FEWER_QUERIES`` of the device's
    architecture, ``fused_record`` gives it no one-launch record, and ``dq``, ``dk`` and ``dv`` of the backward hold the
    contract and meet the tier of the backward formula on the same inputs."""
    arch = cake_backend.device_arch(device.index)
    bounds = SHIPPED_PAIR_FEWER_QUERIES[arch]
    on = case.kv % (2 * cake_jit.BLOCK) == 0 and _inside_fewer_queries(bounds, case.B * case.H, case.S, case.kv)
    assert case.S < case.kv and on == (bounds is not None), (arch, case)
    found = cake_jit.variant(128, False, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.kv, arch=arch)
    assert found == (128, False, on), (arch, found)
    assert cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, 128, False) is None, arch
    launches = _count_fused_launches(monkeypatch)

    def draw(seed: int):
        x = make_inputs(case, 128, causal=False, seed=seed, device=device)
        launches.clear()
        dq, dk, dv = cake_backend.cake_fmha_nondet_train_backward(
            x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=False
        )
        assert launches == [], launches
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


# The backward's causal calls on the shipped tables (no pin): the least call of the long-sequence causal region of
# ``sm_103a`` (``B * H`` 32, 8192 queries and keys), on the route ``DECIDED_LEAST`` names for the architecture (the pair
# route on SM103 and SM107, the 1-CTA route on SM100); outside every one-launch piece.
LONG_CAUSAL_CASES = (Case(1, 32, 8192),)


@pytest.mark.parametrize("case", LONG_CAUSAL_CASES, ids=[f"d128_causal-{case.id}" for case in LONG_CAUSAL_CASES])
def test_the_long_causal_backward_matches_the_reference(case, device, monkeypatch, record_property) -> None:
    """A head-dimension 128 call with the mask on the shipped tables: ``variant`` gives it the route ``DECIDED_LEAST``
    names for the device's architecture, ``fused_record`` gives it no one-launch record, and ``dq``, ``dk`` and ``dv``
    of the backward hold the contract and meet the tier of the backward formula on the same inputs."""
    arch = cake_backend.device_arch(device.index)
    least = DECIDED_LEAST[arch][True][case.B * case.H]
    on = least is not None and case.kv >= least
    assert case.S == case.kv and on == (arch != "sm_100a"), (arch, case)
    found = cake_jit.variant(128, True, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.kv, arch=arch)
    assert found == (128, True, on), (arch, found)
    assert cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, 128, True) is None, arch
    launches = _count_fused_launches(monkeypatch)

    def draw(seed: int):
        x = make_inputs(case, 128, causal=True, seed=seed, device=device)
        launches.clear()
        dq, dk, dv = cake_backend.cake_fmha_nondet_train_backward(
            x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=True
        )
        assert launches == [], launches
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


# The backward's causal call of one batch of 16 heads with 2048 queries and keys on the shipped tables (no pin): outside
# every one-launch piece and on the causal 1-CTA route of ``variant`` on every architecture, inside a piece of
# ``MAIN_LPT_REGION`` for each of its keys.  ``LPT_DEVICE_ROUTES``: the key it takes and that key's main record on GB200
# and GB300 (152 SMs) and VR200 (212 SMs); ``LPT_DEVICE_OTHER_ROUTE``: on any other device (B200, 148 SMs).
LPT_DEVICE_CASE = Case(1, 16, 2048)
LPT_DEVICE_ROUTES = {
    ("sm_100a", 152): ((128, True, False, "lpt"), "bwd_main_causal_lpt"),
    ("sm_103a", 152): ((128, True, False, "lpt"), "bwd_main_causal_lpt"),
    ("sm_107a", 212): ((128, True, False, "lpt"), "bwd_main_causal_lpt"),
}
LPT_DEVICE_OTHER_ROUTE = ((128, True, False), "bwd_main_causal")


def test_the_longest_first_backward_matches_the_reference(device, monkeypatch, record_property) -> None:
    """A head-dimension 128 call with the mask of one batch of 16 heads with 2048 queries and keys, on the shipped
    tables: the backward looks up the host sequence of the key ``LPT_DEVICE_ROUTES`` names for the device's
    architecture and SM count (``(128, True, False, "lpt")``, main record ``bwd_main_causal_lpt``), or else of
    ``(128, True, False)`` (``bwd_main_causal``), once per call, and launches no one-launch record; its ``dq``, ``dk``
    and ``dv`` hold the contract and meet the tier of the backward formula on the same inputs."""
    case = LPT_DEVICE_CASE
    arch = cake_backend.device_arch(device.index)
    sms = cake_backend.device_sms(device.index)
    want, main = LPT_DEVICE_ROUTES.get((arch, sms), LPT_DEVICE_OTHER_ROUTE)
    assert cake_jit.RECORD_OF[want][1] == main, (arch, sms, want)
    launches = _count_fused_launches(monkeypatch)
    sequences = []
    sequence = cake_backend._sequence
    monkeypatch.setattr(cake_backend, "_sequence", lambda *key: sequences.append(key) or sequence(*key))

    def draw(seed: int):
        x = make_inputs(case, 128, causal=True, seed=seed, device=device)
        launches.clear()
        sequences.clear()
        dq, dk, dv = cake_backend.cake_fmha_nondet_train_backward(
            x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=True
        )
        assert launches == [] and sequences == [(want, arch)], (arch, sms, launches, sequences)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


# The backward's causal calls on the causal one-launch route on the shipped tables (no pin): two batches of four heads
# of 1024 queries and keys (128 CTAs), inside the causal region of every architecture at both head dimensions.
CAUSAL_FUSED_CASES = (Case(2, 4, 1024),)
CAUSAL_FUSED_PARAMS = [
    pytest.param(D, case, id=f"d{D}_causal-fused-{case.id}") for D in HEAD_DIMS for case in CAUSAL_FUSED_CASES
]


@pytest.mark.parametrize(("D", "case"), CAUSAL_FUSED_PARAMS)
def test_the_causal_one_launch_backward_matches_the_reference(D, case, device, monkeypatch, record_property) -> None:
    """A call with the mask inside the causal region of the device's architecture, on the shipped tables:
    ``fused_record`` gives it the causal one-launch record ``FUSED_OF[(D, True)]``, the backward launches that record
    once and no host sequence, and ``dq``, ``dk`` and ``dv`` of the backward hold the contract and meet the tier of the
    backward formula on the same inputs."""
    arch = cake_backend.device_arch(device.index)
    assert case.S == case.kv, case
    region = SHIPPED_FUSED_CAUSAL_REGION[(arch, D)]
    assert any(_inside_causal_piece(piece, case.B, case.H, case.S, case.kv) for piece in region), (arch, D, case)
    record = cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, D, True)
    assert LPT_STANDS_FOR.get(record, record) == FUSED_OF[(D, True)], (arch, D, record)
    launches = _count_fused_launches(monkeypatch)
    sequences = []
    sequence = cake_backend._sequence
    monkeypatch.setattr(cake_backend, "_sequence", lambda *key: sequences.append(key) or sequence(*key))

    def draw(seed: int):
        x = make_inputs(case, D, causal=True, seed=seed, device=device)
        launches.clear()
        dq, dk, dv = cake_backend.cake_fmha_nondet_train_backward(
            x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=True
        )
        assert launches == [record], launches
        assert sequences == [], "the one-launch route looked up a host sequence"
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


# The backward's calls on the split route on the shipped tables (no pin): one head of 8192 queries against 4096 keys
# (``q_split`` 4 on every architecture) and against 8192 keys (``q_split`` 2 on every architecture), and one head of
# 4096 queries and keys (``q_split`` 4 on every architecture), each inside a piece read
# before ``FUSED_REGION``; each through the host sequence's ``run`` and through its ``run_with_workspace`` (``run``
# returning False: the workspace and the FP32 partials from Python).
QSPLIT_CASES = ((Case(1, 1, 8192, 4096), 4), (Case(1, 1, 8192, 8192), 2), (Case(1, 1, 4096, 4096), 4))
QSPLIT_PARAMS = [
    pytest.param(case, q_split, path, id=f"d128_split{q_split}-{case.id}-{path}")
    for case, q_split in QSPLIT_CASES
    for path in ("run", "run_with_workspace")
]


@pytest.mark.parametrize(("case", "q_split", "path"), QSPLIT_PARAMS)
def test_the_split_backward_matches_the_reference(
    case, q_split, path, device, monkeypatch, tmp_path, record_property
) -> None:
    """A head-dimension 128 call without the mask inside a split piece of the device's architecture, on the shipped
    tables: ``variant`` gives it the split variant ``(128, False, True, q_split)`` and ``fused_record`` no one-launch
    record; the backward makes one host sequence call, ``run`` or (when ``run`` returns False) ``run_with_workspace``
    with the partials it allocates, launches the three records of that variant in order and no other kernel (observed
    on the device), writes none of its inputs, and its ``dq``, ``dk`` and ``dv`` hold the contract and meet the tier
    of the backward formula on the same inputs."""
    arch = cake_backend.device_arch(device.index)
    piece = _qsplit_piece(SHIPPED_QSPLIT_REGION[arch], case.B, case.H, case.S, case.kv, 128, False)
    assert piece is not None and piece[0] == q_split and piece[5], (arch, piece)
    variant = cake_jit.variant(128, False, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.kv, arch=arch)
    assert variant == (128, False, True, q_split), (arch, variant)
    assert cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, 128, False) is None, arch
    found = cake_backend._sequence(variant, arch)
    assert found is not None, "every split variant ships a host sequence"
    library, run, run_with_workspace = found
    calls = []

    def without_allocator(*args):
        calls.append(len(args))
        return False

    replacement = (library, run if path == "run" else without_allocator, run_with_workspace)
    sequences = []
    monkeypatch.setattr(cake_backend, "_sequence", lambda *key: sequences.append(key) or replacement)
    launches = _count_fused_launches(monkeypatch)
    x = make_inputs(case, 128, causal=False, seed=11, device=device)
    inputs = (x.q, x.k, x.v, x.out, x.lse, x.dout)
    before = [t.clone() for t in inputs]

    def call():
        return cake_backend.cake_fmha_nondet_train_backward(*inputs, softmax_scale=x.softmax_scale, causal=False)

    (dq, dk, dv), launched = _launched(call, device, tmp_path / "trace.json")
    assert sequences == [(variant, arch)], sequences
    assert launches == [] and calls == ([] if path == "run" else [11]), (launches, calls)
    assert_backward_contract(path, x, {"dq": dq, "dk": dk, "dv": dv})
    for name, old, new in zip(("q", "k", "v", "out", "lse", "dout"), before, inputs, strict=True):
        assert torch.equal(old, new), f"the backward wrote its input {name}"

    def draw(seed: int):
        y = make_inputs(case, 128, causal=False, seed=seed, device=device)
        got = cake_backend.cake_fmha_nondet_train_backward(
            y.q, y.k, y.v, y.out, y.lse, y.dout, softmax_scale=y.softmax_scale, causal=False
        )
        return judged_backward(y, {path: dict(zip(("dq", "dk", "dv"), got, strict=True))})

    judge_draws(record_property, draw)
    _assert_launched(launched, variant)


# A call of more than one batch of a size of ``SHIPPED_QSPLIT_WIDE``: two batches of one head with 16384 queries and
# keys (the size (2, 16384, 16384), ``q_split`` 4 on ``sm_107a``).
WIDE_SPLIT_CASES = (Case(2, 1, 16384),)


@pytest.mark.parametrize("case", WIDE_SPLIT_CASES, ids=[f"d128-{case.id}" for case in WIDE_SPLIT_CASES])
def test_the_wide_split_backward_matches_the_reference(case, device, monkeypatch, record_property) -> None:
    """A head-dimension 128 call without the mask of more than one batch whose ``(B * H, Sq, Skv)`` is a size of
    ``QSPLIT_WIDE`` for the device's architecture, on the shipped tables: ``variant`` gives it the split variant of the
    listed ``q_split`` (no piece holds it) and ``fused_record`` no record; the backward looks up the host sequence of
    that variant only, and its ``dq``, ``dk`` and ``dv`` hold the contract and meet the tier of the backward formula
    on the same inputs, in an eager call made after every free block of the caching allocator is filled with 0xFF
    (NaN in BF16 and FP32) and in the replay of a CUDA graph captured on a side stream, its outputs filled with NaN
    before each replay.  An architecture that lists no such size skips."""
    arch = cake_backend.device_arch(device.index)
    q_split = (cake_jit.QSPLIT_WIDE.get(arch) or {}).get((case.B * case.H, case.S, case.kv))
    if q_split is None:
        pytest.skip(f"{arch} lists no call of this size in QSPLIT_WIDE: it takes no split route with {case.B} batches")
    variant = cake_jit.variant(128, False, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.kv, arch=arch)
    assert case.B > 1 and variant == (128, False, True, q_split), (arch, variant)
    assert cake_jit.qsplit_piece(arch, case.B, case.H, case.S, case.kv, 128, False) is None, arch
    assert cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, 128, False) is None, arch
    sequence = cake_backend._sequence
    sequences = []
    monkeypatch.setattr(cake_backend, "_sequence", lambda *key: sequences.append(key) or sequence(*key))
    names = ("dq", "dk", "dv")

    def backward(y):
        return cake_backend.cake_fmha_nondet_train_backward(
            y.q, y.k, y.v, y.out, y.lse, y.dout, softmax_scale=y.softmax_scale, causal=False
        )

    static = make_inputs(case, 128, causal=False, seed=11, device=device)
    backward(static)  # warm the library before the capture
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        captured = backward(static)
    torch.cuda.synchronize(device)

    def draw(seed: int):
        y = make_inputs(case, 128, causal=False, seed=seed, device=device)
        free = torch.cuda.mem_get_info(device)[0]
        poison = torch.empty(min(free // 2, 1 << 30), dtype=torch.uint8, device=device)
        poison.fill_(0xFF)
        del poison
        eager = backward(y)
        for name in ("q", "k", "v", "out", "lse", "dout"):
            getattr(static, name).copy_(getattr(y, name))
        for t in captured:
            t.fill_(math.nan)
        graph.replay()
        torch.cuda.synchronize(device)
        replayed = [t.clone() for t in captured]
        runs = {"eager": dict(zip(names, eager, strict=True)), "graph": dict(zip(names, replayed, strict=True))}
        return judged_backward(y, runs)

    judge_draws(record_property, draw)
    assert sequences and set(sequences) == {(variant, arch)}, sequences


def _kernels(call, trace: Path) -> tuple[object, list[str]]:
    """``(result, names)``: ``call()``'s result and the names of the CUDA kernels it ran, in launch order, observed on
    the device (``torch.profiler``; the trace is written to ``trace``)."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=activities) as prof:
        result = call()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    kernels = sorted((event for event in events if event.get("cat") == "kernel"), key=lambda event: event["ts"])
    return result, [event["name"] for event in kernels]


def _launched(call, device: torch.device, trace: Path) -> tuple[object, list[tuple[str, str]] | None]:
    """``(result, launched)``: ``call()``'s result and the CUDA kernels it ran, in launch order, observed on the device
    (``torch.profiler``; the trace is written to ``trace``), each as ``(stage, record)`` of the registry record whose
    kernel it is, or ``("no record", name)``.

    Positive control first: a plain torch operation on ``device``, profiled the same way.  When the profiler records
    no kernel of it (a CUPTI that does not support the device), ``call()`` runs without the profiler and ``launched``
    is ``None``: the test runs its other checks, then :func:`_assert_launched` skips the observation."""
    _, control = _kernels(lambda: torch.ones(1024, device=device).mul_(2), trace.with_name("control-" + trace.name))
    if not control:
        return call(), None
    record_of = {rec["kernel_symbol"]: (rec["stage"], name) for name, rec in cake_jit.MODULES.items()}
    result, names = _kernels(call, trace)
    return result, [record_of.get(name, ("no record", name)) for name in names]


def _assert_launched(
    launched: list[tuple[str, str]] | None, variant: tuple[int, ...], record: str | None = None
) -> None:
    """The kernels observed are those of the route of the call, in order, and no other: the one-launch ``record``
    alone when ``fused_record`` gave one, else the three records of ``variant`` (a ``RECORD_OF`` key).  Called after
    every other check of the test: when the profiler observed nothing (``None``), only this observation skips."""
    if launched is None:
        pytest.skip("torch.profiler records no CUDA kernel on this device (CUPTI); install a CUPTI that supports it")
    if record is not None:
        assert launched == [("bwd_fused", record)]
        return
    assert launched == list(zip(CLOSURE_STAGES, cake_jit.RECORD_OF[variant], strict=True))


def _route(D: int, causal: bool, case: Case, fused: bool, device: torch.device, monkeypatch):
    """``(variant, record)`` of a call: its ``RECORD_OF`` key (``variant``, then ``main_lpt_variant`` with the device's
    SM count) and the one-launch record ``fused_record`` gives it.  With ``fused`` False the one-launch route is turned
    off first (``fused_record`` patched to give None)."""
    if not fused:
        monkeypatch.setattr(cake_jit, "fused_record", lambda *args: None)
    arch = cake_backend.device_arch(device.index)
    record = cake_jit.fused_record(arch, case.B, case.H, case.S, case.kv, D, causal)
    variant = cake_jit.variant(D, causal, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.kv, arch=arch)
    sms = cake_backend.device_sms(device.index)
    variant = cake_jit.main_lpt_variant(variant, arch, case.B, case.H, case.S, case.kv, sms)
    return variant, record


@pytest.mark.parametrize(("D", "causal", "case", "pin", "fused"), ROUTE_PARAMS + SHIPPED_ROUTE_PARAMS)
def test_the_backward_launches_the_records_of_its_variant(
    D, causal, case, pin, fused, device, monkeypatch, tmp_path
) -> None:
    """A backward call launches the records of its route and no other kernel: the one-launch record ``fused_record``
    gives it, alone and without a host sequence, or else, in order, the preprocess, main-stage and postprocess records
    that ``RECORD_OF`` names for its key (``variant(D, causal, *, batch, heads, seqlen_q, seqlen_kv, arch)``: at head
    dimension 128 the pair route for 256 keys in a pinned region and the 1-CTA route without one, the 1-CTA route for
    384 keys, the shipped regions' route for 8192 queries and keys at ``B * H`` 4 and, with the mask, for 8192 and 7936
    queries and keys at ``B * H`` 32 (``DECIDED_LEAST``, and for 7936 on ``sm_103a`` the region ``(32, 64, 7936)`` of
    ``BOUNDED_PAIR_REGIONS``), and the 1-CTA route for 1024 queries and keys at ``B * H`` 16 on every architecture;
    then ``main_lpt_variant(variant, arch, B, H, Sq, Skv, sms)`` with the device's SM count: the longest-first key
    ``(128, True, False, "lpt")`` for a call on the causal 1-CTA route inside a piece of ``MAIN_LPT_REGION`` for the
    device's (architecture, SM count), here 7936 with the mask on ``sm_107a`` with 212 SMs); the kernels one call runs,
    observed on the device, are those records' kernels; it writes none of its inputs."""
    _pin_route(monkeypatch, pin)
    variant, record = _route(D, causal, case, fused, device, monkeypatch)
    arch = cake_backend.device_arch(device.index)
    if pin is None:
        least = DECIDED_LEAST[arch][causal][case.B * case.H]
        bounded = _inside_bounded_pair(arch, causal, case.B * case.H, case.kv)
        assert variant[2] == ((least is not None and case.kv >= least) or bounded), (arch, variant)
        if case.kv == 1024 and case.B * case.H == 16:  # d128-S1024: the 1-CTA route on every architecture
            assert not variant[2], (arch, variant)
    else:
        on = pin and D == 128 and case.kv % (2 * cake_jit.BLOCK) == 0 and case.S >= case.kv
        assert variant[2] == on, (arch, variant)
    sequences = []
    if fused:
        sequence = cake_backend._sequence
        monkeypatch.setattr(cake_backend, "_sequence", lambda *key: sequences.append(key) or sequence(*key))
    x = make_inputs(case, D, causal=causal, seed=11, device=device)
    inputs = (x.q, x.k, x.v, x.out, x.lse, x.dout)
    before = [t.clone() for t in inputs]

    def call():
        return cake_backend.cake_fmha_nondet_train_backward(*inputs, softmax_scale=x.softmax_scale, causal=causal)

    (dq, dk, dv), launched = _launched(call, device, tmp_path / "trace.json")
    assert_backward_contract("routed", x, {"dq": dq, "dk": dk, "dv": dv})
    for name, old, new in zip(("q", "k", "v", "out", "lse", "dout"), before, inputs, strict=True):
        assert torch.equal(old, new), f"the backward wrote its input {name}"
    if record is not None:
        assert sequences == [], "the one-launch route looked up a host sequence"
    _assert_launched(launched, variant, record)


# The backward's paths besides the host sequence's ``run``: ``run`` returns False (no tvm-ffi environment allocator, or
# a failed allocation: the workspace from Python, then ``run_with_workspace``), and no host sequence for the variant
# (the stage launchers).
FALLBACKS = ("run_with_workspace", "stage_launchers")


@pytest.mark.parametrize("path", FALLBACKS)
@pytest.mark.parametrize(("D", "causal", "case", "pin", "fused"), ROUTE_PARAMS)
def test_the_backward_without_run_launches_the_same_records(
    D, causal, case, pin, fused, path, device, monkeypatch, tmp_path, record_property
) -> None:
    """When ``run`` returns ``False`` and when the variant has no host sequence, the backward launches the records of
    its route in order, and its ``dq``, ``dk`` and ``dv`` meet the tier (on both routes of head dimension 128): the
    variant's three records, or the one-launch record ``fused_record`` gives, which looks up no host sequence."""
    _pin_route(monkeypatch, pin)
    variant, record = _route(D, causal, case, fused, device, monkeypatch)
    arch = cake_backend.device_arch(device.index)
    on = pin and D == 128 and case.kv % (2 * cake_jit.BLOCK) == 0 and case.S >= case.kv
    assert variant[2] == on, (arch, variant)
    found = cake_backend._sequence(variant, arch)
    assert found is not None, "every variant ships a host sequence"
    library, run, run_with_workspace = found
    x = make_inputs(case, D, causal=causal, seed=11, device=device)
    inputs = (x.q, x.k, x.v, x.out, x.lse, x.dout)
    calls = []
    sequences = []

    def without_allocator(*args):
        calls.append(len(args))
        return False

    replacement = None if path == "stage_launchers" else (library, without_allocator, run_with_workspace)
    monkeypatch.setattr(cake_backend, "_sequence", lambda *key: sequences.append(key) or replacement)

    def call():
        return cake_backend.cake_fmha_nondet_train_backward(*inputs, softmax_scale=x.softmax_scale, causal=causal)

    (dq_path, dk_path, dv_path), launched = _launched(call, device, tmp_path / "trace.json")
    if record is None:
        assert calls == ([] if replacement is None else [11])
    else:
        assert calls == [] and sequences == [], "the one-launch route looked up a host sequence"
    assert_backward_contract(path, x, {"dq": dq_path, "dk": dk_path, "dv": dv_path})

    def draw(seed: int):
        y = make_inputs(case, D, causal=causal, seed=seed, device=device)
        got = cake_backend.cake_fmha_nondet_train_backward(
            y.q, y.k, y.v, y.out, y.lse, y.dout, softmax_scale=y.softmax_scale, causal=causal
        )
        return judged_backward(y, {path: dict(zip(("dq", "dk", "dv"), got, strict=True))})

    judge_draws(record_property, draw)
    _assert_launched(launched, variant, record)


# ----------------------------------------------------------------------------------------------------------------
# The backward with FP32 dk and dv (``dkv_fp32=True``, causal)

# The causal ``dkv_fp32`` calls on a device: (head dimension, route, case), the route pinned with ``_pin_route``:
# ``one_cta`` (no pair region) and, at head dimension 128, ``pair`` (every call in a pair region); each on two
# batches of three heads with 512 queries and keys, and on five heads with 384 (1-CTA) or 768 (pair).
DKV_F32_PARAMS = [
    pytest.param(D, route, case, id=f"d{D}_causal-{route}-{case.id}")
    for D, route, cases in (
        (128, "one_cta", (Case(2, 3, 512), Case(1, 5, 384))),
        (128, "pair", (Case(2, 3, 512), Case(1, 5, 768))),
        (64, "one_cta", (Case(2, 3, 512), Case(1, 5, 384))),
    )
    for case in cases
]


def _dkv_fp32_variant(D: int, route: str, case: Case, device: torch.device, monkeypatch) -> tuple:
    """The ``RECORD_OF`` variant of a causal call of ``case`` at head dimension ``D`` on ``device``, its route pinned
    to ``route`` (``_pin_route``: ``one_cta`` no pair region, ``pair`` every call in one).  Skips the pair route on an
    architecture whose shipped tables have no causal pair region."""
    arch = cake_backend.device_arch(device.index)
    if route == "pair" and not cake_jit.PAIR_REGIONS[arch][True]:
        pytest.skip(f"{arch} has no causal pair region: no call takes the causal pair route there")
    _pin_route(monkeypatch, route == "pair")
    variant = cake_jit.variant(D, True, batch=case.B, heads=case.H, seqlen_q=case.S, seqlen_kv=case.S, arch=arch)
    assert variant == (D, True, route == "pair"), (arch, variant)
    return variant


def _dkv_fp32_call(x) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return cake_backend.cake_fmha_nondet_train_backward(
        x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=True, dkv_fp32=True
    )


def _bf16_records(x, variant: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dq, dk, dv)`` that the BF16 records of ``variant`` write on the operands ``x`` through the stage launchers:
    its preprocess, main and postprocess records, over the workspace of the stage-launcher path."""
    pre, main, post = cake_jit.RECORD_OF[variant]
    B, Sq, H, D = x.q.shape
    fp32 = {"device": x.q.device, "dtype": torch.float32}
    lse_log2, dpsum = torch.empty(B * H, Sq, **fp32), torch.empty(B * H, Sq, **fp32)
    dq_accum = torch.empty(B * H * Sq * D, **fp32)
    dq, dk, dv = torch.empty_like(x.q), torch.empty_like(x.k), torch.empty_like(x.v)
    cake_backend.launch_bwd_pre(
        pre, out=x.out, dout=x.dout, lse=x.lse, lse_log2=lse_log2, dpsum=dpsum, dq_accum=dq_accum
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
    launches = _count_fused_launches(monkeypatch)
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
def test_dkv_fp32_rounds_to_the_bf16_records(D, route, case, device, monkeypatch) -> None:
    """Rounded to nearest BF16, the FP32 ``dk`` and ``dv`` of a causal ``dkv_fp32=True`` call hold the bytes of the
    ``dk`` and ``dv`` that the BF16 records of the same variant write through the stage launchers on the same inputs
    (a zero of either sign matching a zero of either sign), and some FP32 ``dk`` element and some FP32 ``dv`` element
    are not BF16 values."""
    variant = _dkv_fp32_variant(D, route, case, device, monkeypatch)
    x = make_inputs(case, D, causal=True, seed=43, device=device)
    dq, dk, dv = _dkv_fp32_call(x)
    dq16, dk16, dv16 = _bf16_records(x, variant)
    torch.cuda.synchronize(device)
    assert_backward_contract("dkv_fp32", x, {"dq": dq, "dk": dk, "dv": dv}, dkv_dtype=torch.float32)
    assert_backward_contract("BF16 records", x, {"dq": dq16, "dk": dk16, "dv": dv16})
    _same_rounded(dk, dk16, "dk")
    _same_rounded(dv, dv16, "dv")
    assert bool((dk != dk.to(torch.bfloat16).float()).any()), "every FP32 dk element is a BF16 value"
    assert bool((dv != dv.to(torch.bfloat16).float()).any()), "every FP32 dv element is a BF16 value"


# ----------------------------------------------------------------------------------------------------------------
# The one-key-block route: one launch of the direct main build, each output written in one fixed order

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
# Calls compared bit for bit on the one-key-block route.
DIRECT_REPEATS = 20


def _direct_call(x) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return cake_backend.cake_fmha_nondet_train_backward(
        x.q, x.k, x.v, x.out, x.lse, x.dout, softmax_scale=x.softmax_scale, causal=False
    )


def _direct_bits(grads) -> tuple[torch.Tensor, ...]:
    return tuple(g.view(torch.int16).clone() for g in grads)


def _same_direct_bits(first, second, label: str) -> None:
    for name, a, b in zip(("dq", "dk", "dv"), first, second, strict=True):
        assert torch.equal(a, b), f"{label}: {name} bits differ ({int((a != b).sum())} elements)"


def _direct_route(monkeypatch) -> list:
    """Pin the one-key-block route (no one-launch route; ``direct_record`` gives ``bwd_main_hd64_direct`` on every
    architecture) and return the list each ``launch_bwd_main_direct`` call appends its record name to."""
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
        dq, dk, dv = _direct_call(x)
        assert launches == [cake_jit.DIRECT_RECORD], launches
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)


@pytest.mark.parametrize("case", DIRECT_PARAMS)
def test_the_one_key_block_route_is_run_to_run_bitwise(case, device, monkeypatch) -> None:
    """The one-key-block route writes ``dq``, ``dk`` and ``dv`` each in one fixed order: twenty calls give the same
    bits, every element finite; so do calls on two other streams and three replays of a CUDA graph captured on a side
    stream."""
    _direct_route(monkeypatch)
    x = make_inputs(case, 64, causal=False, seed=11, device=device)
    first = _direct_call(x)
    assert_backward_contract("first", x, dict(zip(("dq", "dk", "dv"), first, strict=True)))
    want = _direct_bits(first)
    for i in range(DIRECT_REPEATS):
        _same_direct_bits(want, _direct_bits(_direct_call(x)), f"call {i + 2}")
    side, other = torch.cuda.Stream(device), torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    other.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        a = _direct_call(x)
    with torch.cuda.stream(other):
        b = _direct_call(x)
    torch.cuda.synchronize(device)
    _same_direct_bits(want, _direct_bits(a), "side stream")
    _same_direct_bits(want, _direct_bits(b), "second stream")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        captured = _direct_call(x)
    for i in range(3):
        graph.replay()
        torch.cuda.synchronize(device)
        _same_direct_bits(want, _direct_bits(captured), f"graph replay {i + 1}")


def test_the_shipped_one_key_block_route_on_the_device(device, monkeypatch, record_property) -> None:
    """Unpatched, the call of 608 CTAs with 128 queries and keys takes the route the device's architecture and SM count
    give it: ``bwd_main_hd64_direct`` once where ``direct_record`` gives it (B200, GB200 and GB300), else the
    one-launch route or the route of ``variant``; ``dq``, ``dk`` and ``dv`` meet the naive BF16 tier."""
    case = Case(8, 76, 128, 128)
    arch = cake_backend.device_arch(device.index)
    sms = cake_backend.device_sms(device.index)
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
        dq, dk, dv = _direct_call(x)
        assert launches == ([want] if want is not None else []), (arch, sms, want, launches)
        return judged_backward(x, {"backward": {"dq": dq, "dk": dk, "dv": dv}})

    judge_draws(record_property, draw)
