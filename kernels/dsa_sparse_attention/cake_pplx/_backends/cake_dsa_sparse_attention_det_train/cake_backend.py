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
"""


# Host backend of the Cake DSA sparse-attention training program whose every
# output repeats bit for bit (SM100 / SM103 / SM107): input validation, the
# storage plan of the backward, varlen index offsetting, the prepared runner,
# the eager entry points and the autograd Functions.
#
# * Forward writes ``out [T, 64, 512]`` BF16, ``lse [T, 64]`` FP32 (natural
#   log over the valid keys; ``-inf`` for a fully masked row, whose ``out`` is
#   zero) and the BF16 output residual ``o_lo = bf16(fp32(O) - bf16(O))``, in a
#   fixed order.
# * Backward returns ``dq_latent [T, 64, 512]``, ``dq_rope [T, 64, 64]`` BF16
#   (summed in a fixed tile order, written once per row) and ``dkv_latent
#   [S, 512]``, ``dk_rope [S, 64]`` (BF16, or FP32 with ``dkv_fp32=True``) -- or,
#   with a caller-owned ``dkv_acc``, adds them into that packed FP32 buffer
#   (optional destination-row map ``dkv_dst_map``) and returns ``None`` for
#   both.  dK / dV accumulate as integers (see "Deterministic dK / dV" below).
# * Query heads: the RoPE entries take ``H = q_latent.shape[1]`` heads, ``H`` in
#   ``SUPPORTED_HEADS`` (64, 96, 128); every ``64`` in a head shape of the RoPE
#   entries stands for ``H``.  96 and 128 heads run on ``sm_100a``, ``sm_103a``
#   and ``sm_107a`` (``HEAD_COUNT_ARCHES``), where the record ships the head-count
#   builds; another architecture raises ``NotImplementedError`` for an ``H`` other
#   than 64, and the NoPE program serves 64 heads (see "Query heads" below).
# * Strided inputs are consumed in place: the query operands and ``dout``
#   reach the kernels through TMA descriptors encoded from the tensor's own
#   head and token strides (the delta stage takes the same strides as
#   scalars), the key operands by row stride (see ``_check_head_tensor`` /
#   ``_check_key_tensor``).
# * Without ``topk_length`` the forward kernel derives each row's length (last
#   valid slot + 1) itself while it runs and skips the trailing invalid key
#   blocks; ``derive_topk_length=True`` makes it write the lengths into the
#   caller's ``[T]`` tensor so a training step can hand them to its backward
#   (the autograd entry does so; no separate derivation launch).
# * Every launch goes through ``cake_launch`` (generated next to the registry:
#   one positional launcher per stage over the kernel's own argument names)
#   with a grid computed in Python; the bindings encode the tensor maps by
#   value, so no launch allocates, synchronizes or touches a descriptor
#   workspace.
# * The native zero-RoPE (NoPE) program (``cake_jit.NOPE_PROGRAM``) serves the
#   same contract without rope operands: ``forward_nope`` / ``backward_nope``,
#   ``prepare_dsa_nope_train`` and ``CakeDSASparseAttentionDetNopeFunction`` take
#   ``q [T, 64, 512]`` and the shared latent ``kv [S, 512]`` (K = V), default
#   softmax scale 1/16, and return one combined natural-layout FP32 ``dkv = dK
#   + dV [S, 512]`` -- fresh (a new buffer per call) or added into the caller's
#   ``dkv_acc``.
# * The NoPE entries, flat and packed, take an optional trainable per-head sink,
#   FP32 ``sink [64]``: it adds ``exp(sink[h])`` (unscaled) to the softmax
#   denominator of every row of head ``h`` and contributes no value.  The
#   forward's sink build writes the sink-aware ``out`` / ``o_lo`` / ``lse``
#   (``lse`` includes the sink; a row without a valid slot gives ``out = 0`` and
#   ``lse = sink``), the backward stages read that ``lse`` unchanged, and the
#   sink-gradient stage ``nope_bwd_dsink`` -- right after the delta stage, once
#   over all rows, outside the key passes -- writes ``dsink [64] = -sum_t
#   exp(sink - lse) * delta`` in a fixed chunk partition and order, so it repeats
#   bit for bit too.  Both are the non-deterministic package's sink kernels.
# * This is the deterministic package (``cake_pplx.cake_dsa_sparse_attention_det_train``): the module name chooses
#   it and no entry point takes a mode keyword.  Every output repeats bit for bit for the same inputs, device
#   architecture and package version, whatever the SM count, the other work on the device, graph or eager
#   execution, checkpoint recompute or the saved set, duplicate destination rows and the token order.  Nothing
#   raises or warns under ``torch.use_deterministic_algorithms(True)``.
#
# Deterministic dK / dV.  The backward launches the registered stages of
# ``cake_jit.BACKWARD_STAGES_OF[program]`` in that order, every one of them on
# every call (no stage is chosen by a tensor value; a backward of P > 1
# key-range passes runs ``bwd_compact`` + ``bwd_main_pass`` P times in place of
# ``bwd_main`` -- the NoPE program ``nope_bwd_compact`` + ``nope_bwd_main_pass``
# in place of ``nope_bwd_main`` --, see :func:`plan_key_passes`):
#
# * ``bwd_delta``: ``delta = rowsum(dout * (out + o_lo))`` ``[T, 64]`` FP32 and
#   the per-query bound terms ``qstat [T, 4]`` FP32 (from the largest
#   magnitudes and the norms of ``dout``,
#   ``delta`` and the query parts, each summed over the heads in a fixed
#   order); it also zeroes the global words the later stages reduce into.
# * ``bwd_norm``: the key norms ``||kv_latent[k]||`` ``[S]`` FP32 and their
#   maximum (an order-free integer maximum); it zeroes the row-bound words.
# * ``bwd_bound``: per destination row ``r``, the fixed-point sum (u64, rounded
#   up, at a power-of-two scale set by the maxima) of ``a_q + b_q *
#   ||kv_latent[k]||`` over every valid pair ``(q, k)`` whose key maps to
#   ``r`` -- a bound on the row's ``sum |dK|``, ``sum |dV|`` (latent and rope
#   parts separately) -- and the row's pair count ``N``.  While ``T * topk <
#   2 ** 26`` one reduction per pair packs the count with a 12-bit term (a pair
#   with a small term adds its full-resolution term to the count word instead),
#   and :data:`PACK_WORD` tells ``bwd_grid`` how to read the words.  A backward
#   of ``2 ** 26 <= T * topk < 2 ** 27`` runs the pack27 builds instead (a
#   27-bit count with 10-bit terms, :func:`_pack27_order`), chosen from the
#   shapes.  On sm_100a and sm_103a the NoPE program's row bound runs its
#   pipelined build (two 128-slot blocks in flight, the same words,
#   :func:`_nope_pipe_order`), chosen from the device's architecture.  Above 64
#   heads, while ``T * topk < 2 ** 26``, the RoPE program runs the shared-grid
#   build in place of the pack build: one bound for both parts, a pair's term
#   the larger of its latent and rope terms (:func:`_shared_order`, see "Query
#   heads" below).
# * ``bwd_grid``: per destination row the grid exponents ``e = ceil(log2 B_row)
#   - 30 - L`` (``L`` = :data:`GRID_SHIFT`), latent and rope, and the counter
#   skip threshold ``2 ** t`` with ``t = 30 - ceil(log2 N)`` (packed into the
#   latent grid word); it zeroes the accumulator rows and counters of every
#   touched row (a row no pair touches is never read).  Its shared-grid build
#   gives the latent and rope words the exponent of the one shared bound.
# * ``bwd_main``: dQ, and every pair's dK / dV contribution ``x`` added as
#   ``n = rni(x * 2 ** -e)`` with ``red.add.s32`` into the int32 accumulator of
#   its destination row, plus per row overflow counters that certify that no
#   element's sum leaves the int32 range in any order of the additions.
# * ``bwd_redo_prep`` / ``bwd_redo``: rows whose counters do not certify the
#   range move to a coarser grid (at least ``L + 1`` bits, :data:`MIN_BUMP`),
#   are zeroed and recomputed by the main kernel's redo build, which visits
#   every token and adds only the pairs of the flagged rows (no dQ).  Both
#   launch on every call; the redo runs one persistent CTA per SM
#   (:func:`redo_launch_grid`) and returns at once when no row is flagged (no
#   host synchronization).  A flagged row costs a full pass of the main
#   kernel over the pairs (the redo does not compact them).
# * ``bwd_fold``: ``v = float(n) * 2 ** e`` (one rounding) into the fresh BF16
#   / FP32 outputs (every row: an untouched row is zero), or ``dkv_acc[r] =
#   prev + v`` (one FP32 addition; an element whose integer is zero and a row no
#   pair touched keep their bits).  A row whose counters still flag after the
#   redo (only a non-finite contribution can) is written as NaN.
#
# Integer addition is associative, so the accumulator -- and every output -- is
# the same bits for any launch grid, SM count, interleaving with other work and
# duplicate destination rows.  The order of the two roundings (``rni`` per
# contribution, the fold) is fixed per element.
#
# Query heads.  Every kernel of the program computes 64 query heads (``NUM_HEADS``) of a token per work item.  A
# RoPE call over ``H`` = 96 or 128 heads runs the head-count builds of ``cake_jit.HEAD_COUNT_STAGES`` in place of
# five stages and, while ``T * topk < 2 ** 26``, the shared-grid builds of ``cake_jit.SHARED_STAGES`` in place of
# two more; a 64-head call launches what it launched before (the same stages, grids and arguments):
#
# * ``fwd_h128`` in place of ``fwd``: the non-deterministic package's single-pass forward, every head of a token in
#   one ``(2, 1, 1)`` cluster, ``out`` / ``lse`` / ``o_lo`` written at ``t * H + h`` (``num_queries = T`` tokens,
#   ``num_heads = H``), on the persistent grid of :func:`single_pass_grid`.  It adds nothing with atomics, so its
#   outputs repeat bit for bit; they are not the 64-head forward's bits (another kernel).
# * ``bwd_delta_heads`` in place of ``bwd_delta``: ``delta [T, H]`` (row ``t * H + h``, each row the 64-head
#   build's bits for that row) and the bound terms ``qstat [T, 4]`` over the token's ``H`` heads, one CTA of 16
#   warps per token.
# * ``bwd_main_hw`` / ``bwd_redo_hw`` / ``bwd_main_pass_hw`` in place of ``bwd_main`` / ``bwd_redo`` /
#   ``bwd_main_pass``: the main kernel's head-window builds run both 64-head windows ``W0 = [0, 64)`` and
#   ``W1 = [64, 128)`` of every token in one launch over ``2 T`` work items (item ``i`` is window ``i & 1`` of token
#   ``i >> 1``; window selector ``wsel = -1``, ``HEAD_WINDOW_BOTH``).  The rows past ``H`` load zeros, store
#   nothing and read ``lse = +inf``, ``delta = 0``, so they add exactly 0; ``lse`` / ``delta`` are read at
#   ``t * H + h``.  ``token_base`` / ``token_step`` count items (descending from ``2 T - 1`` where
#   :func:`token_order` descends).  The main and pass launches take one CTA per item (the generated grid over
#   ``2 T``), the redo the persistent :func:`redo_launch_grid` over the ``2 T`` items.  A (token, key) pair adds one
#   contribution per window and the builds skip the counter below half the 64-head threshold, so the overflow
#   counters certify the int32 range as at 64 heads.  A key-range-pass backward compacts every token's keys per
#   pass as at 64 heads (token space) and keeps one dQ partial block (36,864 FP32) per item, ``2 T`` blocks; the
#   policy plans one pass above 64 heads, so only ``key_passes`` runs it (:func:`plan_key_passes`).
# * ``bwd_main_hw_fused_sdp`` in place of ``bwd_main_hw`` on ``FUSED_SDP_ARCHES`` (``sm_107a``) from
#   ``FUSED_SDP_MIN_QUERIES`` query tokens up (:func:`fused_sdp_stage`): the head-window main build with S and dP fused
#   into one M128 product, the form ``bwd_main_hw`` takes on ``sm_100a`` / ``sm_103a`` (on ``sm_107a`` it keeps the two
#   M64 products).  Same arguments, grid and outputs, bit for bit.
# * ``bwd_pair_main`` then ``bwd_pair_dq`` in place of ``bwd_main_hw`` (:func:`plans_pair`: one key pass, no
#   destination-row map, ``topk`` a multiple of ``PAIR_TOPK_MULTIPLE``, on ``cake_jit.PAIR_ARCHES`` where the record
#   registers both).  The pair's main kernel runs one ``(2, 1, 1)`` cluster per token over every head (``2 T`` CTAs,
#   the generated rule counted in clusters): it adds the latent dK / dV integers and their overflow counters into the
#   accumulator and stores ``dS`` (BF16, ``sm_scale`` included) into the workspace's ``ds`` region; the dQ kernel runs
#   two CTAs per token (the generated rule over ``2 T`` items) and reads that ``dS`` for dQ and the rope dK integers
#   and their counters.  Both use the head-window build's grids and counters, so the redo preparation, the
#   head-window redo and the fold serve them unchanged.  A (token, key) pair adds one latent contribution over all
#   ``H`` heads (not one per window), so the pair's dK / dV are not the head-window build's bits; a backward of more
#   key passes, a destination-row map or ``sm_107a`` runs the head-window builds.  The pair runs over token chunks
#   (:func:`pair_token_chunks`): while the dS of all ``T`` tokens (``2 H topk`` B per token) fits
#   ``PAIR_DS_CAP_BYTES`` one chunk of ``T`` tokens (one main and one dQ launch), else the fewest chunks of equal size
#   (the last one shorter) whose dS fits it, in token order, each chunk's main kernel then its dQ kernel over the
#   chunk's tokens and one ``ds [Tc, H, topk]`` region of the largest chunk's ``Tc`` tokens.  The chunks add into the
#   same integer accumulator and counters, so dK / dV, dQ and the flags are those of one chunk bit for bit.
# * ``bwd_bound_shared`` / ``bwd_grid_shared`` in place of ``bwd_bound`` / ``bwd_grid`` while ``T * topk < 2 ** 26``
#   (:func:`_shared_order`): the row bound and its grid with one shared grid, a pair's bound term the larger of its
#   latent and rope terms in one packed reduction (the pack build issues two), the latent and rope grid words one
#   exponent.  The same arguments, grids and words as the pack builds.  At ``2 ** 26 <= T * topk < 2 ** 27`` the pack27
#   builds run as at 64 heads.
# * The key norms, the row bound and its grid (over ``T * topk`` pair slots: the pack27 and shared rules read ``T``),
#   the redo preparation, the fold and the compaction run over the ``T`` tokens.
#
# The accumulator is an integer sum whatever the grid and the window order, so dK / dV repeat bit for bit as at 64
# heads.  The storage plan below scales with ``H``: ``o_lo`` and dQ hold ``H`` KiB per token, ``delta`` ``4 H`` B; a
# backward that runs the pair adds the ``ds`` region, ``2 H topk`` B per token of its largest token chunk (at most
# ``PAIR_DS_CAP_BYTES`` but for a single token above it).
#
# Storage.  The accumulator region of one backward -- per destination row the
# int32 accumulator (576 columns; 512 for NoPE, whose row-bound words live in the
# row until the grid stage reads them), the RoPE row-bound words (32 B, or 96 B
# where the pair slots per row reach DENSE_BOUND_PAIRS: :func:`bound_pitch`),
# 32 B of overflow counters, the grid
# words (8 B; 4 B for NoPE) and the pair count, plus the redo mark and the redo
# list slot (4 B each) and 4 B of key norm per key row where no dead output
# storage holds them -- is carved from the storage of ``o_lo`` when the call
# consumes it (``o_lo_scratch``) and the region fits its ``T * 64 KiB``
# (:func:`carve_fits`): ``bwd_delta`` is the only stage that reads ``o_lo`` (no
# later kernel reads ``out`` or ``o_lo``).  ``delta``, ``qstat`` and the global
# words are never carved from ``o_lo`` (``bwd_delta`` writes them).  ``qstat``
# and the key norms live at the front of dQ when they fit (the main stage
# writes every dQ element after their last reader, :func:`dq_scratch_layout`),
# the redo lists, and ``delta`` when it fits too, at the front of a fresh RoPE
# dK/dV output (the fold writes it after the redo, their last reader;
# :func:`output_scratch_layout`).  Otherwise the
# region is a workspace region (prepared runner) or one allocation per call
# (eager entries).  A fresh NoPE ``dkv`` is its own integer accumulator: the
# fold turns it into FP32 in place.  The autograd entries always consume their
# saved ``o_lo``; a second backward of the same graph (``retain_graph=True``)
# first runs the forward again into the saved ``out`` / ``lse`` / ``o_lo``
# (same kernel, same operands: the same bits).  The eager entries and the
# prepared runner consume it only with ``o_lo_scratch=True``.

from __future__ import annotations

import functools
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar, Union, overload

import torch
import tvm_ffi

from . import cake_jit, cake_launch
from .cake_jit import FORWARD_STAGES

NUM_HEADS = 64
# Query heads of the RoPE program (see "Query heads" above): 64, and 96 / 128 on ``HEAD_COUNT_ARCHES`` where the
# record ships the head-count builds (``cake_jit.HEAD_COUNT_STAGES``).  The NoPE program serves 64.
SUPPORTED_HEADS = (64, 96, 128)
HEAD_COUNT_ARCHES = ("sm_100a", "sm_103a", "sm_107a")
# The work items per token of a head-window launch (both 64-head windows) and its window selector (-1: both).
HEAD_WINDOW_ITEMS = 2
HEAD_WINDOW_BOTH = -1
# CTAs per token cluster of the single-pass forward (``fwd_h128``).
SINGLE_PASS_CLUSTER = 2
D_LATENT = 512
D_ROPE = 64
D_QK = D_LATENT + D_ROPE
# The NoPE program scores ``q . kv`` over the 512 shared latent dimensions with
# an explicit scale; the model this program serves fixes it at 1/16 (exact in
# every floating-point format), not ``1 / sqrt(512)``.
NOPE_SOFTMAX_SCALE = 1.0 / 16.0
LOG2E = 1.4426950408889634
# The sink-gradient stage of the NoPE program partitions the T query rows into fixed chunks of this many tokens: one
# FP32 partial per (chunk, head) in the workspace, then one fixed-order sum over the chunks, so ``dsink`` depends on T
# only (not on the SM count or the grid).  The value is the kernel's chunk; the host sizes the partials with it.
NOPE_DSINK_CHUNK_TOKENS = 64
WORKSPACE_ALIGN = 256
SUPPORTED_COMPUTE_CAPABILITIES = {
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (10, 7): "sm_107a",
}
# Raw-pointer operands are read in vectors where their layout allows it.  ``indices`` rows (int32 slots) are read
# in 32-byte loads (eight slots) when the row stride and the element offset are multiples of eight (the index tiles
# and row scans) and in 16-byte loads (four slots) by the forward's producers (multiples of eight; of four in the
# single-pass forward), the backward's last-valid index scan and bound stages (multiples of four) and the index
# preparation (multiples of four, top-k included); every other index load is scalar.  ``indices`` may start anywhere:
# the kernels add the element offset to a base aligned to POINTER_GRANULE elements.  ``k_rope`` rows are read in
# 16-byte vectors (eight BF16 elements), so its rows and their start must be vector aligned.
POINTER_GRANULE = 8
# The head-dimension operands (q_latent, q_rope, dout, dq_*) reach the kernels
# through 4-D TMA descriptors whose global strides are the tensor's own head and
# token strides; the key operands are 2-D TMA gather maps over the row stride
# (kv_latent, and k_rope in the backward) or 16-byte row loads (k_rope in the
# forward).  ``cuTensorMapEncodeTiled`` requires every global stride to be a
# positive multiple of 16 bytes and a 16-byte-aligned global address: for BF16
# a multiple of 8 elements.  Nothing else is assumed about the layout: a head
# stride of 576 (a packed [T, 64, 576] query), 256 (the 192:256 rope channels of
# the [T, 64, 256] pre-absorption query) and key row strides of 576 or 704 (a
# frozen 128-channel indexer key stored alongside) are consumed in place.
TMA_STRIDE_ELEMENTS = 8  # 16 bytes of BF16: the descriptor stride granule
TMA_ADDRESS_ALIGN = 16  # bytes: the descriptor's global address

# The grid shift ``L`` of ``bwd_grid``: a row's grid is ``2 ** (ceil(log2 B_row) - 30 - L)``, ``L`` bits finer than the
# grid on which the row bound itself would fit an int32.  12 keeps the accumulation error of every measured input at
# or below the FP32-order sum's (the bound is loose by orders of magnitude on real rows); a row whose sums would leave
# the int32 range on this grid is caught by its overflow counter and recomputed (``bwd_redo``).
GRID_SHIFT = 12
# Low-degree sparse shapes (average pair slots per destination row at most SPARSE_GRID_AVG_PAIRS, where single-pair
# rows N = 1 occur) take SPARSE_GRID_SHIFT = 10 so single-pair rows do not trip the t = 30 slack = 2^30 redo flag
# while keeping > 27 bits of mantissa precision (dense shapes keep GRID_SHIFT = 12 bit for bit).
SPARSE_GRID_SHIFT = 10
SPARSE_GRID_AVG_PAIRS = 16
# The redo preparation moves a flagged row's grids up by ``max(bits(N) - 30 + BUMP_MARGIN, MIN_BUMP)`` bits: ``L + 1``
# bits always suffice for one redo while the main kernel's counters saturate a pair at ``2 ** 31``.
MIN_BUMP = GRID_SHIFT + 1
BUMP_MARGIN = 1


def grid_shift(num_queries: int, topk: int, num_dst: int) -> int:
    """The fixed-point grid shift ``L`` passed to ``bwd_grid``: ``SPARSE_GRID_SHIFT`` on low-degree sparse shapes
    (``num_queries * topk <= SPARSE_GRID_AVG_PAIRS * num_dst``) under the default ``GRID_SHIFT = 12``, else
    ``GRID_SHIFT`` (preserving denser shapes bit for bit and any caller / test override of ``GRID_SHIFT``)."""
    if (
        GRID_SHIFT == 12
        and int(num_dst) > 0
        and int(num_queries) * int(topk) <= SPARSE_GRID_AVG_PAIRS * int(num_dst)
    ):
        return SPARSE_GRID_SHIFT
    return GRID_SHIFT
# The overflow counters of a destination row (4 x u64, one per reduce warp of the main kernel).
COUNTER_BYTES_PER_ROW = 32
QSTAT_WORDS = 4  # FP32 per-query bound terms of bwd_delta (a_lat, b_lat, a_rope, b_rope; NoPE uses the first two)
# The stages whose ``sm_scale`` only scales those bound terms: they take its magnitude, so a negative softmax_scale
# cannot cancel them into a bound below the gradient (the gradient stages keep the signed scale).
BOUND_SCALE_STAGES = frozenset({"bwd_delta", "bwd_delta_heads", "nope_bwd_delta"})
GLOBAL_WORDS = 16  # u32 words of the backward's global state (maxima, the flagged-row count); bwd_delta zeroes them
REDO_WORD = 8  # the global word that counts the rows the redo preparation flags (the redo's ``redo_count``)
# the global word that counts the rows with a non-finite contribution
NONFINITE_WORD = 9
# the global word bwd_bound sets to 1 when its launch packs the pair count into the term word (bwd_grid reads it)
PACK_WORD = 10
O_LO_BYTES_PER_TOKEN = NUM_HEADS * D_LATENT * 2  # BF16 o_lo: 64 KiB per query token


def _check_key_passes(key_passes: Optional[int], num_kv: int) -> None:
    """``key_passes`` is validated as in the non-deterministic package (``None`` or a positive integer no larger than
    ``num_kv``).  The backward of either program runs that many key-range passes (:func:`plan_key_passes`; the dK/dV
    bits do not depend on it)."""
    if key_passes is None:
        return
    if isinstance(key_passes, bool) or int(key_passes) != key_passes:
        raise ValueError("key_passes must be a positive integer or None")
    if int(key_passes) < 1:
        raise ValueError("key_passes must be >= 1")
    if int(key_passes) > int(num_kv):
        raise ValueError(
            f"key_passes ({int(key_passes)}) must not exceed the number of keys ({int(num_kv)})"
        )


# Key-range passes of the backward.  A backward whose key row is far larger than the L2 can split every token's keys
# into P ranges [pass_lo, pass_hi) (:func:`key_pass_ranges`) and run, per range and in place of the main stage, the
# non-deterministic package's compaction of the token's keys inside the range (``bwd_compact``: ``key_scratch``
# [T, topk] int32 and ``pass_counts`` [T]; one library serving both programs, the NoPE program's ``nope_bwd_compact``)
# and the pass build of the main stage (``bwd_main_pass`` / ``nope_bwd_main_pass``, which reads the compacted keys
# ``key_scratch`` and their counts ``pass_counts``).  Its dQ goes through the FP32 partial ``dq_partial`` [T, 64 * 576]
# (NoPE: [T, 64 * 512]) between passes: ``dq_mode`` 1 stores it, 2 adds and stores, 3 adds and writes the BF16 dQ (0:
# one launch, :func:`key_pass_dq_mode`).  dK/dV and the overflow counters are integer sums, so they keep the bits of one
# launch; dQ, summed through the FP32 partial, can differ from the dQ of one launch in the last FP32 places.  The
# redo stays one launch over all keys.
# The pass count is the non-deterministic package's policy (the record's ``key_pass_policy``, :class:`KeyPassPolicy`;
# the NoPE record's never plans a second pass), with one difference: every pass runs all T tokens in one launch
# (``token_base = 0``), so a row the policy would run in several token chunks (T above
# :meth:`KeyPassPolicy.token_chunk`) takes one pass.  ``key_passes`` overrides it.  A backward over more than 64
# heads plans one pass, as the non-deterministic package's head-window backward; ``key_passes`` still selects the
# pass build ``bwd_main_pass_hw`` there, which keeps one dQ partial block per (token, window) item,
# ``HEAD_WINDOW_ITEMS`` per token.  Before 0.13.1 the record's rule (measured on the 64-head program) planned two to
# four passes there on the rows of one token chunk of two dQ partial blocks per token (T <= 2176 at top-k 2048): on
# sm_100a and sm_103a the formula's two to four passes from 45,512 to 182,044 keys (two / three / four at 65,536 /
# 131,072 / 163,840 keys), on sm_107a two from 131,072 keys.  One pass was faster on every such row timed (96 and 128
# heads; backward, training step and checkpointed recompute; medians of same-round ratios): B200 (T = 2,048,
# S = 131,072; three passes) 6-12 %, GB300 (T = 2,048 with S = 65,536 / 131,072 and T = 1,024 with S = 163,840; two /
# three / four passes) 5-19 %, VR200 (T = 1,024 to 2,176 with S = 131,072 to 1,048,320; two passes) 5-10 %.  One pass
# also needs no pass scratch.
# A short 64-head backward plans one pass too: on sm_100a and sm_103a (:data:`ONE_PASS_ARCHES`) a row of at most
# :func:`one_pass_pair_slots` pair slots (``T * topk``) takes one pass where the record's rule plans two to four:
# :data:`ONE_PASS_WIDE_PAIR_SLOTS` at top-k up to :data:`ONE_PASS_WIDE_TOPK` (2,048 tokens at top-k 1024, 4,096
# at top-k 512, every row of one token chunk at top-k 256 and below), else :data:`ONE_PASS_PAIR_SLOTS` (256 tokens
# at top-k 2048).  On such a row the passes' compaction and per-pass launches cost more than the L2 locality of the
# int32 accumulator rows gains.  Forced one pass against the rule's passes on B200 and GB300 (backward and training
# step, acc and fresh; medians of same-round ratios) was faster or within the noise on every row timed up to 2 ** 19
# pair slots (0.14.1): 4-13 % faster at top-k 2048 (T = 128 / 256, S = 49,152 to 180,224) and 6-111 % at top-k 1024
# to 64 (T = 512 to 4,480, S = 65,536 to 163,840); the cells within the noise are short rows (B200 noise up to 58 %).
# Above 2 ** 19 and up to 2 ** 21 pair slots at top-k 1024 to 128 (0.14.2), forced one pass was faster on every one of
# 30 rows timed (T = 768 to 4,480, S = 65,536 to 180,224): GB300 6-109 %, B200 4-109 % (three B200 cells within a span
# noise of 17-64 % were faster beyond the noise by the summed GPU time of the kernels).  0.14.2 against 0.14.1
# (backward, training step and recompute, acc and fresh) was faster or within the noise in every cell of 15 rows from
# 537,600 to 2 ** 21 pair slots (top-k 1024 to 120, T = 576 to 4,480, S = 45,512 to 182,044).  No row was timed at
# top-k 118 to 127 (but 120) or at S = 45,512 to 65,535 at top-k 128 to 768.  At top-k 2048 and T = 512 the rule's
# passes were as fast or faster at S = 131,072 (one pass won at most 1.8 % at S = 65,536), and from T = 1,024 up to
# 13 % faster.  sm_107a keeps the record's rule.
# one FP32 dQ / dQ_rope partial row (147,456 B)
DQ_PARTIAL_BYTES_PER_TOKEN = NUM_HEADS * D_QK * 4
# The NoPE program carries no rope part: one FP32 dQ partial row is 64 x 512 x 4 B (131,072 B); its record states the
# value (``key_pass_policy.dq_partial_bytes_per_token``).
NOPE_DQ_PARTIAL_BYTES_PER_TOKEN = NUM_HEADS * D_LATENT * 4
KEY_PASS_POLICY_FIELDS = (
    "l2_budget_bytes",
    "key_bytes",
    "workspace_budget_bytes",
    "token_chunk_multiple",
    "max_passes",
)
# The per-target rule fields of ``key_pass_policy["rules"][arch]`` (an architecture without a rule: the R1 rule).
KEY_PASS_RULE_FIELDS = (
    "tail_rows",
    "fixed_passes",
    "min_kv",
    "tail_min_kv",
    "tail_cap",
)
_R1_RULE: dict[str, int] = dict.fromkeys(KEY_PASS_RULE_FIELDS, 0)
# The short-row rule of the RoPE program's 64-head backward (see the comment above): one pass for at most this many
# pair slots (T * topk), on these architectures; at top-k up to ONE_PASS_WIDE_TOPK the limit is
# ONE_PASS_WIDE_PAIR_SLOTS (:func:`one_pass_pair_slots`).
ONE_PASS_PAIR_SLOTS = 1 << 19
ONE_PASS_WIDE_PAIR_SLOTS = 1 << 21
ONE_PASS_WIDE_TOPK = 1024
ONE_PASS_ARCHES = ("sm_100a", "sm_103a")


def one_pass_pair_slots(topk: int) -> int:
    """The short-row rule's limit on ``T * topk`` at ``topk``: :data:`ONE_PASS_WIDE_PAIR_SLOTS` at top-k up to
    :data:`ONE_PASS_WIDE_TOPK`, else :data:`ONE_PASS_PAIR_SLOTS` (see the comment above
    :class:`KeyPassPolicy`)."""
    if int(topk) <= ONE_PASS_WIDE_TOPK:
        return ONE_PASS_WIDE_PAIR_SLOTS
    return ONE_PASS_PAIR_SLOTS


@dataclass(frozen=True)
class KeyPassPolicy:
    """The record's key-range-pass policy: the non-deterministic package's (see the comment above)."""

    # FP32 accumulator bytes one pass may touch (100 MiB)
    l2_budget_bytes: int
    # FP32 accumulator bytes per key row (576 * 4 = 2304)
    key_bytes: int
    # pass scratch one token chunk may need at most (640 MiB)
    workspace_budget_bytes: int
    # the token chunk is a multiple of this and at least this (128)
    token_chunk_multiple: int
    # the formula's count is taken only up to this many passes, else one pass (4)
    max_passes: int
    # FP32 dQ partial bytes per token of the pass scratch (147,456 with the rope part; the NoPE record states
    # 131,072)
    dq_partial_bytes_per_token: int = DQ_PARTIAL_BYTES_PER_TOKEN
    # the per-target rules: ((arch, (tail_rows, fixed_passes, min_kv, tail_min_kv, tail_cap)), ...)
    rules: tuple[tuple[str, tuple[int, ...]], ...] = ()

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> Optional["KeyPassPolicy"]:
        raw = record.get("key_pass_policy")
        if raw is None:
            return None
        missing = [name for name in KEY_PASS_POLICY_FIELDS if name not in raw]
        if missing:
            raise ValueError(f"registry record: key_pass_policy lacks {missing}")
        values = {name: int(raw[name]) for name in KEY_PASS_POLICY_FIELDS}
        if "dq_partial_bytes_per_token" in raw:
            values["dq_partial_bytes_per_token"] = int(
                raw["dq_partial_bytes_per_token"]
            )
        if any(v <= 0 for v in values.values()):
            raise ValueError(
                f"registry record: key_pass_policy needs positive values, got {raw}"
            )
        rules = []
        for arch, rule in (raw.get("rules") or {}).items():
            if not isinstance(rule, dict) or set(rule) != set(KEY_PASS_RULE_FIELDS):
                raise ValueError(
                    f"registry record: key_pass_policy.rules[{arch!r}] must map exactly "
                    f"{KEY_PASS_RULE_FIELDS}, got {rule!r}"
                )
            for name in KEY_PASS_RULE_FIELDS:
                value = rule[name]
                if isinstance(value, bool) or int(value) != value or int(value) < 0:
                    raise ValueError(
                        f"registry record: key_pass_policy.rules[{arch!r}].{name} must be "
                        f"a non-negative integer, got {value!r}"
                    )
            rules.append(
                (str(arch), tuple(int(rule[name]) for name in KEY_PASS_RULE_FIELDS))
            )
        return cls(**values, rules=tuple(rules))

    def rule_for(self, arch: Optional[str]) -> dict[str, int]:
        """The rule of ``arch`` (an architecture without one, or ``None``: the R1 rule)."""
        for name, fields in self.rules:
            if name == arch:
                return dict(zip(KEY_PASS_RULE_FIELDS, fields, strict=True))
        return dict(_R1_RULE)

    def formula_passes(self, num_kv: int) -> int:
        return max(1, -(-int(num_kv) * self.key_bytes // self.l2_budget_bytes))

    def token_chunk(self, topk: int, items_per_token: int = 1) -> int:
        """Tokens whose pass scratch (dQ partial, key scratch, pass count) fits the workspace budget.
        ``items_per_token`` counts the dQ partial blocks per token (the key scratch and the count stay one per
        token).  This package reads the chunk with 1 only: a backward above 64 heads plans one pass
        (:func:`plan_key_passes`) and a forced pass runs all tokens in one launch.  The parameter keeps the
        non-deterministic package's signature."""
        per_token = (
            int(items_per_token) * self.dq_partial_bytes_per_token + 4 * int(topk) + 4
        )
        m = self.token_chunk_multiple
        return max(m, (self.workspace_budget_bytes // per_token) // m * m)

    def passes(
        self,
        num_queries: int,
        num_kv: int,
        topk: int,
        *,
        num_segments: int = 1,
        arch: Optional[str] = None,
    ) -> int:
        """The non-deterministic package's pass count under the rule of ``arch``: 1 for a multi-segment key row, a
        formula of 1, a row that is neither one token chunk nor (with ``tail_rows``) ``2 T <= S``, or fewer keys
        than the row's floor (``min_kv`` for a one-chunk row, ``tail_min_kv`` for a tail row of more than one
        chunk); else ``fixed_passes`` or the formula, capped at ``tail_cap`` for a tail row of more than one chunk;
        a count above ``max_passes`` is one pass."""
        if int(num_segments) < 1:
            raise ValueError(f"num_segments must be >= 1, got {num_segments}")
        if int(num_segments) > 1:
            return 1
        T, S = int(num_queries), int(num_kv)
        formula = self.formula_passes(S)
        if formula == 1:
            return 1
        rule = self.rule_for(arch)
        one_chunk = self.token_chunk(topk) >= T
        tail = bool(rule["tail_rows"]) and 2 * T <= S
        if not (one_chunk or tail):
            return 1
        if (rule["min_kv"] if one_chunk else rule["tail_min_kv"]) > S:
            return 1
        passes = rule["fixed_passes"] or formula
        if tail and not one_chunk and rule["tail_cap"]:
            passes = min(passes, rule["tail_cap"])
        return passes if passes <= self.max_passes else 1


def plan_key_passes(
    record: dict[str, Any],
    stages: tuple[str, ...],
    num_queries: int,
    num_kv: int,
    topk: int,
    key_passes: Optional[int] = None,
    *,
    num_segments: int = 1,
    arch: Optional[str] = None,
    program: str = cake_jit.PROGRAM,
    items_per_token: int = 1,
) -> int:
    """Key-range passes of one backward of ``program``.  ``key_passes`` (validated by :func:`_check_key_passes`)
    overrides the policy; a program without the pass stages (``cake_jit.KEY_PASS_STAGES_OF[program]`` in ``stages``)
    serves one pass only.  Otherwise a backward of more than one dQ partial block per token (``items_per_token``:
    ``HEAD_WINDOW_ITEMS`` above 64 heads) takes one pass (see the comment above :class:`KeyPassPolicy`), and
    the record's policy (:meth:`KeyPassPolicy.passes`) decides for a row whose pass scratch fits one token chunk
    (``T`` within :meth:`KeyPassPolicy.token_chunk`); a longer row, or a record without a policy, takes one pass.  On
    :data:`ONE_PASS_ARCHES` a RoPE-program row of at most :func:`one_pass_pair_slots` pair slots
    (``T * topk``: 2 ** 21 at top-k up to 1,024, else 2 ** 19) takes one pass where the policy plans more (the
    short-row rule, see the comment above :class:`KeyPassPolicy`)."""
    pass_stages = cake_jit.KEY_PASS_STAGES_OF[program]
    multi_pass = all(stage in stages for stage in pass_stages)
    if key_passes is not None:
        _check_key_passes(key_passes, num_kv)
        if int(key_passes) > 1 and not multi_pass:
            raise NotImplementedError(
                "the registered DSA training program has no key-range-pass stages "
                f"({pass_stages}); key_passes > 1 is unavailable"
            )
        return int(key_passes)
    if int(num_segments) < 1:
        raise ValueError(f"num_segments must be >= 1, got {num_segments}")
    if not multi_pass or int(items_per_token) > 1:
        return 1
    policy = KeyPassPolicy.from_record(record)
    if policy is None or int(num_queries) > policy.token_chunk(topk):
        return 1
    passes = policy.passes(
        num_queries, num_kv, topk, num_segments=num_segments, arch=arch
    )
    if (
        passes > 1
        and program == cake_jit.PROGRAM
        and arch in ONE_PASS_ARCHES
        and int(num_queries) * int(topk) <= one_pass_pair_slots(topk)
    ):
        return 1
    return passes


def key_pass_ranges(num_kv: int, passes: int) -> tuple[tuple[int, int], ...]:
    """``[pass_lo, pass_hi)`` of every pass: ``R = ceil(S / P)`` keys, the last one clipped to ``S``."""
    S, P = int(num_kv), int(passes)
    R = -(-S // P)
    return tuple((p * R, min(S, (p + 1) * R)) for p in range(P))


def key_pass_dq_mode(index: int, passes: int) -> int:
    """``dq_mode`` of pass ``index``: 1 first (store the FP32 partial), 2 middle, 3 last (BF16 output); 0 for one
    launch."""
    if passes == 1:
        return 0
    return 1 if index == 0 else (2 if index < passes - 1 else 3)


def _check_dkv_direct(dkv_direct: Optional[bool]) -> None:
    """``dkv_direct`` is accepted for parity with the non-deterministic package (``None``, ``True`` or ``False``) and
    has no effect: the accumulation into ``dkv_acc`` has one form here."""
    if dkv_direct is not None and not isinstance(dkv_direct, bool):
        raise ValueError(f"dkv_direct must be None, True or False, got {dkv_direct!r}")


# ---------------------------------------------------------------------------
# Device / registry queries
# ---------------------------------------------------------------------------


@functools.cache
def _arch_of(device_index: int) -> Optional[str]:
    return SUPPORTED_COMPUTE_CAPABILITIES.get(
        torch.cuda.get_device_capability(device_index)
    )


def _device_index(device: Optional[torch.device]) -> int:
    if device is None or device.index is None:
        return torch.cuda.current_device()
    return int(device.index)


def arch_for(device: Optional[torch.device] = None) -> Optional[str]:
    """Architecture tag of ``device`` (``None`` when unsupported or without CUDA)."""
    if not torch.cuda.is_available():
        return None
    return _arch_of(_device_index(device))


def default_softmax_scale() -> float:
    return D_QK**-0.5


def record_for(
    device: Optional[torch.device] = None, program: str = cake_jit.PROGRAM
) -> tuple[str, dict[str, Any]]:
    """``(program name, registry record)`` of ``program`` (the RoPE program by default) serving ``device``."""
    arch = arch_for(device)
    if arch is None:
        raise NotImplementedError(
            "DSA sparse-attention training needs a compute capability 10.0 / 10.3 / 10.7 device"
        )
    record = cake_jit.record(program)
    if arch not in record["arches"]:
        raise NotImplementedError(
            f"the generated DSA training program {program!r} is registered for {record['arches']}, not {arch}"
        )
    return program, record


def generated_program_available(
    device: Optional[torch.device] = None,
    *,
    backward: bool = False,
    program: str = cake_jit.PROGRAM,
) -> bool:
    """Whether ``device`` is served by ``program`` (with the backward stages when ``backward``): its record is
    registered for the device's architecture and carries the forward stage (and every stage of
    ``cake_jit.BACKWARD_STAGES_OF[program]`` for the backward)."""
    try:
        record_for(device, program)
    except NotImplementedError:
        return False
    stages = cake_jit.registered_stages(program)
    needed: tuple[str, ...] = (cake_jit.STAGES_OF[program][0],)
    if backward:
        needed += cake_jit.BACKWARD_STAGES_OF[program]
    return all(stage in stages for stage in needed)


def _pack27_order(order: tuple, program: str, num_queries: int, topk: int) -> tuple:
    """``order`` with the pack27 builds of the row bound and its grid (``cake_jit.PACK27_STAGES``) in place of the
    pack builds when the backward has ``2 ** 26 <= num_queries * topk < 2 ** 27`` pair slots (where the pack builds
    fall back to three reductions per pair) and ``program``'s record registers them: the shapes alone choose, so a
    binding stays capturable and the bits stay those of its shapes."""
    if not (1 << 26) <= int(num_queries) * int(topk) < (1 << 27):
        return order
    swap = {
        cake_jit.stage_name(stage, program): cake_jit.stage_name(pack27, program)
        for stage, pack27 in cake_jit.PACK27_STAGES.items()
    }
    if not all(stage in cake_jit.registered_stages(program) for stage in swap.values()):
        return order
    return tuple(swap.get(key, key) if isinstance(key, str) else key for key in order)


def _shared_order(
    order: tuple, program: str, num_queries: int, topk: int, arch: str | None
) -> tuple:
    """``order`` with the shared-grid builds of the row bound and its grid (``cake_jit.SHARED_STAGES``) in place of
    the pack builds when the backward has ``num_queries * topk < 2 ** 26`` pair slots (where the pack builds pack the
    count) and ``program``'s record registers them for ``arch``: the shapes alone choose.  The planner applies it above
    64 query heads only, so a 64-head backward launches the stages it launched before."""
    if program != cake_jit.PROGRAM or int(num_queries) * int(topk) >= (1 << 26):
        return order
    shared = cake_jit.SHARED_STAGES
    registered = cake_jit.registered_stages(program)
    if not all(
        stage in registered and arch in cake_jit.stage_arches(stage, program)
        for stage in shared.values()
    ):
        return order
    return tuple(shared.get(key, key) if isinstance(key, str) else key for key in order)


def _nope_pipe_order(order: tuple, program: str, arch: Optional[str]) -> tuple:
    """``order`` with the pipelined NoPE row-bound builds (``cake_jit.NOPE_PIPE_STAGES``) in place of the row bound
    they replace on the architectures that run them (``cake_jit.NOPE_PIPE_ARCHES``), each where ``program``'s record
    registers it for ``arch``: the device's architecture alone chooses, and the words are the replaced stage's bit for
    bit."""
    if program != cake_jit.NOPE_PROGRAM or arch not in cake_jit.NOPE_PIPE_ARCHES:
        return order
    registered = cake_jit.registered_stages(program)
    swap = {
        stage: pipe
        for stage, pipe in cake_jit.NOPE_PIPE_STAGES.items()
        if pipe in registered and arch in cake_jit.stage_arches(pipe, program)
    }
    return tuple(swap.get(key, key) if isinstance(key, str) else key for key in order)


def _program_stages(names: tuple[str, ...], program: str) -> tuple[str, ...]:
    """The RoPE program's stage ``names`` spelled for ``program`` (``nope_`` prefix on the NoPE program)."""
    return tuple(cake_jit.stage_name(name, program) for name in names)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _check_head_tensor(
    t: torch.Tensor,
    name: str,
    last: int,
    heads: Union[int, tuple[int, ...]] = NUM_HEADS,
) -> None:
    """``[T, H, last]`` BF16 with a unit channel stride, TMA-admissible head and token strides and base address;
    ``H`` is ``heads`` (an int) or one of ``heads`` (a tuple: the RoPE program's ``SUPPORTED_HEADS``)."""
    allowed = (int(heads),) if isinstance(heads, int) else tuple(heads)
    if t.ndim != 3 or int(t.shape[1]) not in allowed or t.shape[2] != last:
        if len(allowed) == 1:
            raise ValueError(f"{name} must be a BF16 [T, {allowed[0]}, {last}] tensor")
        shapes = ", ".join(f"[T, {h}, {last}]" for h in allowed)
        raise ValueError(
            f"{name} must be a BF16 [T, H, {last}] tensor with H in {allowed} query heads ({shapes}), "
            f"got shape {tuple(t.shape)}"
        )
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be bfloat16")
    if t.stride(2) != 1:
        raise ValueError(
            f"{name} must be contiguous along its last dimension, got strides {tuple(t.stride())}"
        )
    head, token = int(t.stride(1)), int(t.stride(0))
    if head < last or head % TMA_STRIDE_ELEMENTS:
        raise ValueError(
            f"{name} head stride must be >= {last} elements and a multiple of {TMA_STRIDE_ELEMENTS} elements "
            f"(16 bytes: TMA descriptor stride), got {head}; slices of a packed [T, {int(t.shape[1])}, {D_QK}] "
            f"query or of the [T, {int(t.shape[1])}, 256] pre-absorption query are admitted"
        )
    if token <= 0 or token % TMA_STRIDE_ELEMENTS:
        raise ValueError(
            f"{name} token stride must be a positive multiple of {TMA_STRIDE_ELEMENTS} elements "
            f"(16 bytes: TMA descriptor stride), got {token}"
        )
    if t.data_ptr() % TMA_ADDRESS_ALIGN:
        raise ValueError(
            f"{name} base address must be {TMA_ADDRESS_ALIGN}-byte aligned (TMA global address), "
            f"got {t.data_ptr() % TMA_ADDRESS_ALIGN} bytes past an aligned address"
        )


def _check_key_tensor(t: torch.Tensor, name: str, last: int) -> None:
    """``[S, last]`` BF16 with a unit column stride, a TMA-admissible row stride and base address."""
    if t.ndim != 2 or t.shape[1] != last:
        raise ValueError(f"{name} must be a BF16 [S, {last}] tensor")
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be bfloat16")
    if t.stride(1) != 1:
        raise ValueError(
            f"{name} rows must be contiguous (a view of a packed [S, {D_QK}] tensor is allowed)"
        )
    row = int(t.stride(0))
    if row < last or row % TMA_STRIDE_ELEMENTS:
        raise ValueError(
            f"{name} row stride must be >= {last} elements and a multiple of {TMA_STRIDE_ELEMENTS} elements "
            f"(16 bytes: TMA gather descriptor stride / 16-byte rope loads), got {row}; column slices of a "
            f"packed [S, {D_QK}] or [S, 704] row are admitted"
        )
    if t.data_ptr() % TMA_ADDRESS_ALIGN:
        raise ValueError(
            f"{name} base address must be {TMA_ADDRESS_ALIGN}-byte aligned (TMA global address), "
            f"got {t.data_ptr() % TMA_ADDRESS_ALIGN} bytes past an aligned address"
        )


def _dout_admissible(dout: torch.Tensor) -> bool:
    """Whether the backward kernels can read ``dout`` in place (:func:`_check_head_tensor` as a predicate, at any of
    the ``SUPPORTED_HEADS``; the head count itself is checked against ``q_latent`` by the validation)."""
    try:
        _check_head_tensor(dout, "dout", D_LATENT, SUPPORTED_HEADS)
    except ValueError:
        return False
    return True


def _dout_stride_constants(dout: Optional[torch.Tensor]) -> dict[str, int]:
    """The delta stage's ``dout`` operands: its token / head strides in elements and the element offset of the
    pointer the launcher passes (the validated view itself, 16-byte aligned: offset 0).  Both strides are multiples
    of 8 (validated) and must fit the kernel's int32 arguments (a head-major view's head stride is ``T * 512``)."""
    if dout is None:
        return {}
    return dict(
        dout_token_stride=_check_int32("the dout token stride", dout.stride(0)),
        dout_head_stride=_check_int32("the dout head stride", dout.stride(1)),
        dout_offset=0,
    )


def validate_dsa_train_inputs(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor] = None,
    *,
    dout: Optional[torch.Tensor] = None,
    allow_empty_queries: bool = False,
) -> tuple[int, int, int]:
    """Shape / dtype / layout validation shared by the entry points.

    Returns ``(T, S, topk)``.  Device placement is checked separately so this
    runs on host tensors.  Layouts: see :func:`_check_head_tensor` and
    :func:`_check_key_tensor` (strided query slices and packed key rows are
    consumed in place); ``indices`` rows must be contiguous (any row stride;
    a column slice of a wider index buffer is accepted).  Zero key rows
    (``S == 0``) are rejected: the kernels index at least one key row and the
    FP32 dK/dV accumulators would be empty.  Zero query rows (``T == 0``) are
    rejected unless ``allow_empty_queries``: the launch grids clamp to one CTA
    that would read a query row that does not exist, so only the eager entry
    points, which return empty outputs for ``T == 0`` without launching,
    accept it.  ``dout`` follows the layout rules of ``q_latent``
    (:func:`_check_head_tensor`: unit channel stride, token and head strides
    positive multiples of 8 elements, head stride >= 512, 16-byte base): a
    dense array or a strided view such as the head-major ``[512, T * 512, 1]``
    layout is consumed in place (the main stage reads it through a
    stride-carrying tensor map, the delta stage through the strides it
    receives).  The head count ``H = q_latent.shape[1]`` is one of
    ``SUPPORTED_HEADS`` (64, 96, 128); ``q_rope`` and ``dout`` have the same
    ``H`` (:func:`num_query_heads` reads it).  The architecture rule of
    ``H > 64`` is checked where the device is known (:func:`_check_head_arch`).
    """
    _check_head_tensor(q_latent, "q_latent", D_LATENT, SUPPORTED_HEADS)
    heads = int(q_latent.shape[1])
    _check_head_tensor(q_rope, "q_rope", D_ROPE, heads)
    _check_key_tensor(kv_latent, "kv_latent", D_LATENT)
    _check_key_tensor(k_rope, "k_rope", D_ROPE)
    num_queries = int(q_latent.shape[0])
    num_kv = int(kv_latent.shape[0])
    if int(q_rope.shape[0]) != num_queries:
        raise ValueError("q_latent and q_rope must have the same number of rows")
    if int(k_rope.shape[0]) != num_kv:
        raise ValueError("kv_latent and k_rope must have the same number of rows")
    if num_kv == 0:
        raise ValueError("kv_latent and k_rope must hold at least one key row (S > 0)")
    if num_queries == 0 and not allow_empty_queries:
        raise ValueError(
            "q_latent holds no query rows (T == 0): a prepared runner needs at least one "
            "query row; the eager entry points return empty outputs for T == 0"
        )
    if (
        indices.ndim != 2
        or indices.dtype != torch.int32
        or int(indices.shape[0]) != num_queries
    ):
        raise ValueError("indices must be an int32 [T, topk] tensor")
    topk = int(indices.shape[1])
    if topk <= 0:
        raise ValueError("topk must be positive")
    if indices.stride(1) != 1 or (num_queries > 1 and indices.stride(0) < topk):
        raise ValueError("indices rows must be contiguous (any row stride)")
    if topk_length is not None and (
        topk_length.shape != (num_queries,)
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        raise ValueError("topk_length must be a contiguous int32 [T] tensor")
    if dout is not None:
        _check_head_tensor(dout, "dout", D_LATENT, heads)
        if int(dout.shape[0]) != num_queries:
            raise ValueError("dout must have T rows")
    return num_queries, num_kv, topk


def num_query_heads(q_latent: torch.Tensor) -> int:
    """The query head count ``H`` of a validated RoPE call (``q_latent.shape[1]``)."""
    return int(q_latent.shape[1])


def _check_head_arch(num_heads: int, arch: Optional[str]) -> None:
    """``NotImplementedError`` for ``H > 64`` on an architecture outside ``HEAD_COUNT_ARCHES`` (or without a supported
    device, ``arch`` ``None``)."""
    if int(num_heads) != NUM_HEADS and arch not in HEAD_COUNT_ARCHES:
        raise NotImplementedError(
            f"{int(num_heads)} query heads are served on {list(HEAD_COUNT_ARCHES)}; "
            f"{arch if arch is not None else 'this device'} serves {NUM_HEADS} query heads only"
        )


def head_count_stage(stage: str, arch: Optional[str]) -> Optional[str]:
    """The head-count build (``cake_jit.HEAD_COUNT_STAGES``) that runs the RoPE program's ``stage`` over more than 64
    query heads on ``arch``, or ``None`` when there is none: ``stage`` has no such build, ``arch`` is outside
    ``HEAD_COUNT_ARCHES``, or the registry does not register the build (a record entry among the record's stages,
    shipping for ``arch``) with its generated launcher and grid (``cake_launch``)."""
    build = cake_jit.HEAD_COUNT_STAGES.get(stage)
    if build is None or arch not in HEAD_COUNT_ARCHES:
        return None
    if build not in cake_jit.record() or build not in cake_jit.registered_stages():
        return None
    if arch not in cake_jit.stage_arches(build):
        return None
    if build not in cake_launch.LAUNCH or build not in cake_launch.GRID:
        return None
    return build


def head_count_stages(
    num_heads: int, arch: Optional[str], *, backward: bool
) -> dict[str, str]:
    """``stage -> build``: the head-count builds a call over ``num_heads`` query heads runs on ``arch`` in place of
    the 64-head stages (see "Query heads" above).  Empty at 64 heads.  Above 64: the forward's and, with
    ``backward``, the delta, main and redo stages' builds, plus the key-range pass's where it ships (without it the
    backward takes one pass); ``NotImplementedError`` on an architecture outside ``HEAD_COUNT_ARCHES``
    (:func:`_check_head_arch`) or when the registry lacks one of the needed builds."""
    if int(num_heads) == NUM_HEADS:
        return {}
    _check_head_arch(num_heads, arch)
    needed = ("fwd",) + (("bwd_delta", "bwd_main", "bwd_redo") if backward else ())
    swap: dict[str, str] = {}
    for stage in needed:
        build = head_count_stage(stage, arch)
        if build is None:
            raise NotImplementedError(
                f"{int(num_heads)} query heads need the build {cake_jit.HEAD_COUNT_STAGES[stage]!r} of the "
                f"registered DSA training program for {arch}, which this checkout does not register"
            )
        swap[stage] = build
    if backward:
        build = head_count_stage("bwd_main_pass", arch)
        if build is not None:
            swap["bwd_main_pass"] = build
    return swap


# The head-window main build with S and dP fused (``cake_jit.FUSED_SDP_STAGES``): on ``FUSED_SDP_ARCHES`` a backward
# over more than 64 query heads of at least ``FUSED_SDP_MIN_QUERIES`` query tokens runs it in place of
# ``bwd_main_hw`` (one key pass; a key-range-pass backward runs its pass build).  ``bwd_main_hw`` keeps the two M64
# products there.  Same arguments, grid and outputs (bit for bit).  On VR200 over 96 and 128 heads the fused form
# measured faster at 16,380 query tokens (16,380 to 1,048,320 keys), at parity or faster at 16,384, and slower on
# some rows of 65,536 and 131,072 keys from 256 to 12,288 tokens.
FUSED_SDP_ARCHES = ("sm_107a",)
FUSED_SDP_MIN_QUERIES = 16380


def fused_sdp_stage(main: str | None, arch: str | None, num_queries: int) -> str | None:
    """The fused S / dP build (``cake_jit.FUSED_SDP_STAGES``) that runs the head-window main stage ``main`` of a
    backward over ``num_queries`` query tokens on ``arch``, or ``None`` when there is none: ``main`` is not
    ``bwd_main_hw``, ``arch`` is outside ``FUSED_SDP_ARCHES``, ``num_queries`` is below ``FUSED_SDP_MIN_QUERIES``, or
    the registry does not register the build (a record entry among the record's stages, shipping for ``arch``) with
    its generated launcher and grid (``cake_launch``).  ``None`` keeps ``main``."""
    stage = cake_jit.FUSED_SDP_STAGES.get(main) if main is not None else None
    if (
        stage is None
        or arch not in FUSED_SDP_ARCHES
        or int(num_queries) < FUSED_SDP_MIN_QUERIES
    ):
        return None
    if stage not in cake_jit.record() or stage not in cake_jit.registered_stages():
        return None
    if arch not in cake_jit.stage_arches(stage):
        return None
    if stage not in cake_launch.LAUNCH or stage not in cake_launch.GRID:
        return None
    return stage


def _pass_stages(stages: tuple[str, ...], swap: dict[str, str]) -> tuple[str, ...]:
    """The registered ``stages`` a backward plans its key-range passes from (:func:`plan_key_passes`): all of them at
    64 heads; above 64 heads (a non-empty head-count ``swap``) without the pass build of the main stage when its
    head-count build does not ship (one pass)."""
    if not swap or "bwd_main_pass" in swap:
        return stages
    return tuple(stage for stage in stages if stage != "bwd_main_pass")


# The top-k granule of the backward pair (``cake_jit.PAIR_STAGES``): its dQ kernel reads ``dS`` in tiles of 64 keys.
PAIR_TOPK_MULTIPLE = 64


def pair_stages(arch: str | None) -> bool:
    """Whether the record registers the 96 / 128-head backward pair (``cake_jit.PAIR_STAGES``) for ``arch``: both
    stages among the record's stages, shipping for ``arch``, with their generated launchers and grids."""
    if arch not in cake_jit.PAIR_ARCHES:
        return False
    record, stages = cake_jit.record(), cake_jit.registered_stages()
    for stage in cake_jit.PAIR_STAGES:
        if stage not in record or stage not in stages:
            return False
        if arch not in cake_jit.stage_arches(stage):
            return False
        if stage not in cake_launch.LAUNCH or stage not in cake_launch.GRID:
            return False
    return True


def plans_pair(
    swap: dict[str, str],
    arch: str | None,
    passes: int,
    topk: int,
    *,
    has_map: bool,
) -> bool:
    """Whether a RoPE backward runs the backward pair in place of ``bwd_main_hw`` (see "Query heads" above): above
    64 heads (a head-count ``swap`` with its main build), one key pass, no destination-row map, ``topk`` a multiple
    of :data:`PAIR_TOPK_MULTIPLE` and the pair registered for ``arch`` (:func:`pair_stages`)."""
    return (
        "bwd_main" in swap
        and int(passes) == 1
        and not has_map
        and int(topk) % PAIR_TOPK_MULTIPLE == 0
        and pair_stages(arch)
    )


# The byte cap of the backward pair's ``ds`` region (BF16 ``dS``, ``2 H topk`` B per token): a backward whose dS of
# all ``T`` tokens exceeds it runs the pair over token chunks (:func:`pair_token_chunks`).
PAIR_DS_CAP_BYTES = 1 << 30


def pair_token_chunks(
    num_queries: int, num_heads: int, topk: int
) -> tuple[tuple[int, int], ...]:
    """The token chunks ``(lo, hi)`` the backward pair runs over (see "Query heads" above), in token order: one chunk
    ``(0, T)`` while the dS of the ``T`` tokens (``2 num_heads topk`` B per token) fits :data:`PAIR_DS_CAP_BYTES`,
    else the fewest chunks whose dS fits it (at least one token per chunk), each ``ceil(T / chunks)`` tokens but the
    last.  The shapes alone choose, so a binding stays capturable and its bits do not depend on the chunks."""
    T = int(num_queries)
    most = max(1, PAIR_DS_CAP_BYTES // (2 * int(num_heads) * int(topk)))
    if T <= most:
        return ((0, T),)
    size = -(-T // -(-T // most))
    return tuple((lo, min(T, lo + size)) for lo in range(0, T, size))


def pair_ds_tokens(num_queries: int, num_heads: int, topk: int) -> int:
    """The tokens of the backward pair's ``ds [Tc, H, topk]`` region: those of its largest token chunk
    (:func:`pair_token_chunks`)."""
    return max(hi - lo for lo, hi in pair_token_chunks(num_queries, num_heads, topk))


def _check_nope_heads(q_latent: Any) -> None:
    """The NoPE program serves 64 query heads: a 96- or 128-head ``q_latent`` gets an error naming the RoPE form."""
    if (
        isinstance(q_latent, torch.Tensor)
        and q_latent.ndim == 3
        and int(q_latent.shape[1]) != NUM_HEADS
        and int(q_latent.shape[1]) in SUPPORTED_HEADS
    ):
        raise ValueError(
            f"q_latent must be a BF16 [T, {NUM_HEADS}, {D_LATENT}] tensor: the NoPE program serves "
            f"{NUM_HEADS} query heads only, got {int(q_latent.shape[1])} ({SUPPORTED_HEADS[1:]} heads are served by "
            "the RoPE form)"
        )


def validate_dsa_nope_inputs(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor] = None,
    *,
    dout: Optional[torch.Tensor] = None,
    allow_empty_queries: bool = False,
) -> tuple[int, int, int]:
    """Shape / dtype / layout validation of the NoPE entry points.  Returns ``(T, S, K_slots)``.

    ``q_latent``: BF16 ``[T, 64, 512]`` (:func:`_check_head_tensor`: strided token / head views are consumed in
    place); ``kv_latent``: BF16 ``[S, 512]`` (:func:`_check_key_tensor`: contiguous rows, any admissible row
    stride); ``indices``: int32 ``[T, K_slots]`` global key rows with contiguous rows (any row stride; ``-1`` or
    ``>= S`` invalid), any ``K_slots >= 1`` -- no width alignment is required (the kernels read a row in 16- or
    32-byte vectors where its stride and start allow it and in scalar loads otherwise, see :data:`POINTER_GRANULE`);
    ``topk_length``: contiguous int32 ``[T]`` or ``None`` (the kernel-level entries read the rows as given; without
    it the public autograd entries compact rows with ``-1`` holes through the index-preparation stage first at or
    above :data:`NOPE_CONVERT_SLOT_LIMIT` slots and read them as given below it; with it the varlen entry runs the
    stage at every size and the flat entry reads rows and lengths as given, see :func:`nope_compact_indices`);
    ``dout``: BF16 ``[T, 64, 512]`` with ``T`` rows, under
    the same layout rules as ``q_latent`` (:func:`_check_head_tensor`: unit channel stride, token and head strides
    positive multiples of 8 elements, head stride >= 512, 16-byte base) -- a dense array or a strided view such as
    the head-major ``[512, T * 512, 1]`` layout is consumed in place (the main stage reads it through a
    stride-carrying tensor map, the delta stage through the strides it receives).  ``S == 0`` is rejected;
    ``T == 0`` only without ``allow_empty_queries`` (the eager entries return empty results for it).  Device
    placement is checked by the callers, so this runs on host tensors.  96 and
    128 heads are refused (:func:`_check_nope_heads`; the RoPE form serves them).
    """
    _check_nope_heads(q_latent)
    _check_head_tensor(q_latent, "q_latent", D_LATENT)
    _check_key_tensor(kv_latent, "kv_latent", D_LATENT)
    num_queries = int(q_latent.shape[0])
    num_kv = int(kv_latent.shape[0])
    if num_kv == 0:
        raise ValueError("kv_latent must hold at least one key row (S > 0)")
    if num_queries == 0 and not allow_empty_queries:
        raise ValueError(
            "q_latent holds no query rows (T == 0): a prepared runner needs at least one "
            "query row; the eager entry points return empty outputs for T == 0"
        )
    if (
        indices.ndim != 2
        or indices.dtype != torch.int32
        or int(indices.shape[0]) != num_queries
    ):
        raise ValueError("indices must be an int32 [T, K_slots] tensor")
    topk = int(indices.shape[1])
    if topk <= 0:
        raise ValueError("indices must have at least one slot per row (K_slots >= 1)")
    if indices.stride(1) != 1 or (num_queries > 1 and indices.stride(0) < topk):
        raise ValueError("indices rows must be contiguous (any row stride)")
    if topk_length is not None and (
        topk_length.shape != (num_queries,)
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        raise ValueError("topk_length must be a contiguous int32 [T] tensor")
    if dout is not None:
        _check_head_tensor(dout, "dout", D_LATENT)
        if int(dout.shape[0]) != num_queries:
            raise ValueError("dout must have T rows")
    return num_queries, num_kv, topk


def _starts_aligned(t: Optional[torch.Tensor]) -> bool:
    """Whether an optional output may hold carved scratch: absent (the binding allocates it) or 16-byte aligned."""
    return t is None or t.data_ptr() % 16 == 0


def _check_output(t: Optional[torch.Tensor], name: str, shape: tuple, dtype) -> None:
    if t is None:
        return
    if tuple(t.shape) != tuple(shape) or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"{name} must be a contiguous {dtype} tensor of shape {tuple(shape)}"
        )


def _check_sink(sink: Any) -> None:
    """The metadata of a NoPE call's trainable per-head sink: a contiguous FP32 ``[64]`` tensor (one value per query
    head).  Its device is checked with the call's other tensors (one CUDA device).  Values are not checked (that
    would synchronize with the device): any finite value and ``-inf`` (the head runs without a sink) are supported;
    ``+inf`` and NaN are not."""
    if not isinstance(sink, torch.Tensor):
        raise TypeError("sink must be a float32 [64] tensor or None")
    if sink.dtype != torch.float32 or tuple(sink.shape) != (NUM_HEADS,):
        raise ValueError(
            f"sink must be a float32 [{NUM_HEADS}] tensor (one value per query head), "
            f"got {sink.dtype} {tuple(sink.shape)}"
        )
    if sink.stride(0) != 1:
        raise ValueError(f"sink must be contiguous, got stride {tuple(sink.stride())}")


def _check_fold_output(t: Optional[torch.Tensor], name: str) -> None:
    """A caller's dK / dV output: the fold stores it in 16-byte (FP32) or 8-byte (BF16) vectors, and a fresh NoPE
    ``dkv`` is also the integer accumulator it reads in 16-byte vectors, so a view that starts inside a vector is
    refused here instead of faulting in the kernel."""
    if t is None:
        return
    vector = 16 if t.dtype == torch.float32 else 8
    if t.data_ptr() % vector:
        raise ValueError(
            f"{name} must start {vector}-byte aligned (the fold stores it in {vector}-byte vectors)"
        )


def _check_dkv_acc(
    dkv_acc: torch.Tensor,
    dkv_dst_map: Optional[torch.Tensor],
    num_kv: int,
    *,
    check_dst_map: bool = False,
    min_cols: int = D_QK,
) -> tuple[torch.Tensor, int]:
    """Validate the caller's packed FP32 dK/dV accumulator and its optional destination-row map.

    ``dkv_acc``: FP32, 2-D ``[S_dst, >= min_cols]`` (``min_cols`` 576 for the RoPE program: the latent gradient is
    added into columns ``0:512``, the rope gradient into ``512:576``; 512 for the NoPE program: the combined dK + dV
    into columns ``0:512``; further columns are never touched), ``stride(1) == 1``, row stride >= ``min_cols``
    elements and a multiple of 4 (16-byte vectors), 16-byte-aligned base; without a map at least ``num_kv`` rows.
    ``dkv_dst_map``: ``None`` (identity) or a contiguous int32 ``[num_kv]`` tensor on the device of ``dkv_acc`` --
    the destination row of every source key row, values in ``[0, S_dst)``, duplicates allowed.  The kernel does not
    range-check the map (a value outside ``[0, S_dst)`` would add into memory outside ``dkv_acc``); the caller owns
    that invariant.  ``check_dst_map=True`` (default ``False``) validates the values here (a device synchronization)
    and raises ``ValueError`` on a violation; during CUDA graph capture the value check is skipped (it would read the
    map back to the host).  A value outside ``[0, S_dst)`` would also corrupt this package's integer accumulator
    region (which may share storage with ``o_lo``).  Returns ``(operand, row_stride)``: the raw-pointer operand of the
    accumulating stage (``dkv_acc`` itself when contiguous, else a flat stride-1 alias from its first element over
    ``(S_dst - 1) * row_stride + cols`` elements -- the FFI boundary takes contiguous tensors only, and the kernel
    addresses ``row * row_stride + col``) and the row stride.  Device placement is checked by the callers, so this
    runs on host tensors.
    """
    if not isinstance(dkv_acc, torch.Tensor) or dkv_acc.dtype != torch.float32:
        raise ValueError("dkv_acc must be a float32 tensor")
    columns = (
        f"latent columns 0:{D_LATENT}, rope columns {D_LATENT}:{D_QK}"
        if min_cols == D_QK
        else f"combined dK + dV columns 0:{min_cols}"
    )
    if dkv_acc.ndim != 2 or int(dkv_acc.shape[1]) < min_cols:
        raise ValueError(
            f"dkv_acc must be a 2-D [S_dst, >= {min_cols}] tensor ({columns}), got shape {tuple(dkv_acc.shape)}"
        )
    if dkv_acc.stride(1) != 1:
        raise ValueError(
            f"dkv_acc rows must be contiguous (stride(1) == 1), got strides {tuple(dkv_acc.stride())}"
        )
    row_stride = int(dkv_acc.stride(0))
    if row_stride < min_cols or row_stride % 4:
        raise ValueError(
            f"dkv_acc row stride must be >= {min_cols} elements and a multiple of 4 (16-byte vectors), got {row_stride}"
        )
    if dkv_acc.data_ptr() % 16:
        raise ValueError("dkv_acc must start at a 16-byte-aligned address")
    if dkv_dst_map is None:
        if int(dkv_acc.shape[0]) < int(num_kv):
            raise ValueError(
                f"dkv_acc needs at least S = {num_kv} rows without a destination map, got {dkv_acc.shape[0]}"
            )
    elif (
        not isinstance(dkv_dst_map, torch.Tensor)
        or dkv_dst_map.dtype != torch.int32
        or tuple(dkv_dst_map.shape) != (int(num_kv),)
        or not dkv_dst_map.is_contiguous()
        or dkv_dst_map.device != dkv_acc.device
    ):
        raise ValueError(
            f"dkv_dst_map must be a contiguous int32 [S] tensor (S = {num_kv}) on the device of dkv_acc"
        )
    elif check_dst_map and not torch.cuda.is_current_stream_capturing():
        num_rows = int(dkv_acc.shape[0])
        if bool(((dkv_dst_map < 0) | (dkv_dst_map >= num_rows)).any().item()):
            raise ValueError(
                f"dkv_dst_map values must lie in [0, {num_rows}) (the rows of dkv_acc); "
                f"got min {int(dkv_dst_map.min())}, max {int(dkv_dst_map.max())}"
            )
    return _dkv_acc_operand(dkv_acc), row_stride


def _dkv_acc_operand(dkv_acc: torch.Tensor) -> torch.Tensor:
    """The raw-pointer operand of a validated accumulator (:func:`_check_dkv_acc`): the tensor itself when
    contiguous, else the flat stride-1 alias over the rows it spans."""
    if dkv_acc.is_contiguous():
        return dkv_acc
    row_stride = int(dkv_acc.stride(0))
    span = (int(dkv_acc.shape[0]) - 1) * row_stride + int(dkv_acc.shape[1])
    return dkv_acc.as_strided((span,), (1,), dkv_acc.storage_offset())


# The autograd entries take ``dkv_acc`` as a tensor or as a zero-argument callable that produces it at backward
# time (``DkvAccSource``): under activation checkpointing a tensor passed at forward time exists for every layer
# at once, a deferred accumulator only while its backward runs.
DkvAccSource = Union[
    torch.Tensor,
    Callable[[], Union[torch.Tensor, tuple[torch.Tensor, Optional[torch.Tensor]]]],
]


def _resolve_dkv_acc(
    dkv_acc: Optional[DkvAccSource], dkv_dst_map: Optional[torch.Tensor]
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """``(dkv_acc, dkv_dst_map)`` as tensors: a tensor ``dkv_acc`` passes through; a callable is called now (at
    backward time) and returns the accumulator or an ``(accumulator, dkv_dst_map)`` pair -- a pair's map must not be
    given twice.  Validation (:func:`_check_dkv_acc`) is the caller's."""
    if dkv_acc is None or isinstance(dkv_acc, torch.Tensor):
        return dkv_acc, dkv_dst_map
    if not callable(dkv_acc):
        raise TypeError(
            "dkv_acc must be a float32 tensor or a zero-argument callable returning it"
        )
    produced = dkv_acc()
    if isinstance(produced, tuple):
        if len(produced) != 2:
            raise ValueError(
                "a dkv_acc callable returns the accumulator or an (accumulator, dkv_dst_map) pair"
            )
        produced, companion = produced
        if companion is not None:
            if dkv_dst_map is not None:
                raise ValueError(
                    "dkv_dst_map was given both as an argument and by the dkv_acc callable"
                )
            dkv_dst_map = companion
    if not isinstance(produced, torch.Tensor):
        raise ValueError("the dkv_acc callable must return a float32 tensor")
    return produced, dkv_dst_map


def _saved_optional(t: Optional[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    """``t`` for ``ctx.save_for_backward``, or a zero-size placeholder on ``like``'s device when absent: the saved
    list keeps one fixed length and order (non-reentrant checkpointing matches recomputed saved tensors by
    position), and the presence flags travel separately."""
    return t if t is not None else like.new_empty(0)


# ---------------------------------------------------------------------------
# Workspace and the accumulator region
# ---------------------------------------------------------------------------


def _align(nbytes: int) -> int:
    return -(-int(nbytes) // WORKSPACE_ALIGN) * WORKSPACE_ALIGN


def _layout_of(sizes: list[tuple[str, int]]) -> dict:
    """``name -> (offset, size)`` of the regions ``sizes`` in order, each at a ``WORKSPACE_ALIGN`` offset, plus ``"total"``."""
    layout: dict = {}
    offset = 0
    for name, nbytes in sizes:
        layout[name] = (offset, nbytes)
        offset += _align(nbytes)
    layout["total"] = offset
    return layout


# u64 words between the row-bound words of one NoPE accumulator row (the latent word and the pair count; a packed
# launch keeps the count in the latent word and the small terms in the count word): words in different 128-byte lines
# spread the row-bound stage's reductions over more of L2 (no measured effect).  The RoPE program keeps its words in
# a dense region of its own (:func:`bound_pitch`).
BOUND_PART_STRIDE = {cake_jit.NOPE_PROGRAM: 128}
# The RoPE program's row-bound words (latent, rope and the pair count) live in a dense region of their own, ``[num_dst,
# bound_stride]`` u64 in the accumulator region (the ``bound`` part, apart from the accumulator; the row grids'
# ``dense`` builds read row ``r``'s words at ``r * bound_stride``).  The pitch ``(bound_stride, part_stride)`` follows
# the pair slots per destination row, ``num_queries * topk / num_dst``: below ``DENSE_BOUND_PAIRS`` a row's three
# words share one 32-byte sector (4, 1); from it on each word takes a sector of its own (12, 4), where the bound
# reductions of many pairs on one row would contend in one sector.  Every pitch gives the same words and outputs.
BOUND_PITCH_SPARSE = (4, 1)
BOUND_PITCH_DENSE = (12, 4)
DENSE_BOUND_PAIRS = 256
# The RoPE row bound's slot split: ``slots`` = Y warps walk one token's 128-slot blocks (warp item ``i`` takes token
# ``i / Y`` and the blocks ``b`` with ``b mod Y = i mod Y``), on ``ceil(T Y / 8)`` CTAs of 8 warps.  Y = clamp(ceil(
# SLOT_SPLIT_CTAS / ceil(T / 8)), 1, ceil(topk / 128)): a short backward launches about that many CTAs, a long
# one keeps Y = 1.  The words are integer sums, the same bits for every Y.
SLOT_SPLIT_CTAS = 2048
SLOT_SPLIT_STAGES = frozenset({"bwd_bound", "bwd_bound_pack27", "bwd_bound_shared"})


def bound_pitch(num_queries: int, topk: int, num_dst: int) -> tuple[int, int]:
    """``(bound_stride, part_stride)`` (u64 words) of the RoPE program's dense row-bound region for ``num_queries``
    tokens of ``topk`` slots over ``num_dst`` destination rows: :data:`BOUND_PITCH_DENSE` when the pair slots per row
    reach :data:`DENSE_BOUND_PAIRS`, else :data:`BOUND_PITCH_SPARSE`."""
    if int(num_queries) * int(topk) >= DENSE_BOUND_PAIRS * max(1, int(num_dst)):
        return BOUND_PITCH_DENSE
    return BOUND_PITCH_SPARSE


def bound_slots(num_queries: int, topk: int) -> int:
    """The RoPE row bound's ``slots`` (warps per token) for ``num_queries`` tokens of ``topk`` slots."""
    ctas = max(1, -(-int(num_queries) // 8))
    return max(1, min(-(-SLOT_SPLIT_CTAS // ctas), -(-int(topk) // 128)))


def bound_grid(num_queries: int, topk: int) -> int:
    """CTAs (x) of a RoPE row-bound launch: ``ceil(num_queries * bound_slots / 8)``, at least one."""
    return max(1, -(-int(num_queries) * bound_slots(num_queries, topk) // 8))


def accumulator_columns(program: str = cake_jit.PROGRAM) -> int:
    """int32 columns of one accumulator row: 576 (latent 0:512, rope 512:576) for the RoPE program, 512 for NoPE."""
    return D_QK if program == cake_jit.PROGRAM else D_LATENT


def accumulator_region_layout(
    num_kv: int,
    num_dst: int,
    *,
    program: str = cake_jit.PROGRAM,
    accumulator: bool = True,
    knorm: bool = True,
    redo: bool = True,
    bound_stride: int | None = None,
) -> dict:
    """Byte ``(offset, size)`` of every part of the accumulator region of one backward over ``num_kv`` key rows and
    ``num_dst`` destination rows, plus ``"total"``.

    In order: the int32 accumulator ``acc [num_dst, 576 | 512]`` (absent with ``accumulator=False``: a fresh NoPE
    ``dkv`` is its own accumulator; the NoPE row-bound words live in its rows), the RoPE program's row-bound words
    ``bound [num_dst, bound_stride]`` u64 (:func:`bound_pitch`; ``bound_stride=None``: the dense pitch, the larger),
    the overflow counters ``[num_dst, 4]`` u64, the grid words ``[parts, num_dst]`` int32 (``parts``: 2 for RoPE,
    latent and rope; 1 for NoPE), the pair counts, the redo marks and the redo list ``[num_dst]`` (4 bytes each;
    absent with ``redo=False``: they live in the fresh dK/dV output, :func:`redo_lists_fit`) and the key norms
    ``[num_kv]`` FP32 (absent with ``knorm=False``: they live in dQ, :func:`dq_scratch_layout`).  Nothing is
    zero-filled: the key-norm stage zeroes the bound words and the grid stage the accumulator rows and counters of
    the rows the later stages read."""
    parts = 2 if program == cake_jit.PROGRAM else 1
    R, S = int(num_dst), int(num_kv)
    sizes: list[tuple[str, int]] = []
    if accumulator:
        sizes.append(("acc", R * accumulator_columns(program) * 4))
    if program == cake_jit.PROGRAM:
        words = BOUND_PITCH_DENSE[0] if bound_stride is None else int(bound_stride)
        sizes.append(("bound", R * words * 8))
    sizes += [
        ("counters", R * COUNTER_BYTES_PER_ROW),
        ("grids", R * 4 * parts),
        ("row_pairs", R * 4),
    ]
    if redo:
        sizes += [("redo_mark", R * 4), ("redo_rows", R * 4)]
    if knorm:
        sizes.append(("knorm", S * 4))
    return _layout_of(sizes)


def dq_scratch_layout(
    num_queries: int, num_kv: int, num_heads: int = NUM_HEADS
) -> Optional[dict]:
    """Byte ``(offset, size)`` of the per-query bound terms ``qstat`` (``[T, 4]`` FP32) and the key norms ``knorm``
    (``[S]`` FP32) in the storage of ``dq_latent`` (the NoPE ``dq``; BF16, ``num_heads`` KiB per query token: 64
    KiB at 64 heads), plus ``"total"``; ``None`` when they do not fit it (``S`` above about ``16380 T`` at 64
    heads).  ``bwd_delta`` writes ``qstat``, ``bwd_norm`` ``knorm``; ``bwd_norm`` and ``bwd_bound`` read them; the
    main stage then writes every element of dQ (each work item's CTA stores its dQ rows, every head of the call), so
    neither needs storage of its own."""
    layout = _layout_of(
        [("qstat", int(num_queries) * QSTAT_WORDS * 4), ("knorm", int(num_kv) * 4)]
    )
    capacity = int(num_queries) * int(num_heads) * D_LATENT * 2
    return layout if layout["total"] <= capacity else None


def redo_lists_fit(num_kv: int, num_dst: int, *, dkv_fp32: bool = False) -> bool:
    """Whether the redo marks and the redo list (``[num_dst]`` int32 each) fit the front of a fresh RoPE dK/dV
    output (``dkv_latent``: ``[num_kv, 512]``, BF16 or FP32): the redo preparation writes them and the redo reads
    them; the fold, the one stage that writes the output, runs after both."""
    row_bytes = D_LATENT * (4 if dkv_fp32 else 2)
    return _align(int(num_dst) * 4) * 2 <= int(num_kv) * row_bytes


def output_scratch_layout(
    num_queries: int, num_dst: int, *, delta: bool = True, num_heads: int = NUM_HEADS
) -> dict:
    """Byte ``(offset, size)`` of the backward scratch at the front of a fresh RoPE dK/dV output (``dkv_latent`` or
    ``dkv_latent_fp32``), plus ``"total"``: the redo marks and the redo list (``[num_dst]`` int32 each) and, with
    ``delta``, ``delta`` (``[T, H]`` FP32, ``H = num_heads``).  ``bwd_delta`` writes ``delta`` (it reads neither output), the redo is
    the last reader of all three, and the fold, the one stage that writes the output, runs after it.  The global
    words stay in the workspace: they are read after the backward (the flagged-row and non-finite counts)."""
    R = int(num_dst)
    sizes = [("redo_mark", R * 4), ("redo_rows", R * 4)]
    if delta:
        sizes.append(("delta", int(num_queries) * int(num_heads) * 4))
    return _layout_of(sizes)


def delta_fits_output(
    num_queries: int,
    num_kv: int,
    num_dst: int,
    *,
    dkv_fp32: bool = False,
    num_heads: int = NUM_HEADS,
) -> bool:
    """Whether the redo lists and ``delta`` (:func:`output_scratch_layout`) fit the front of a fresh RoPE dK/dV
    output (``[num_kv, 512]``, BF16 or FP32): ``2 * align(R * 4) + align(T * 4 H) <= num_kv * 1024`` (BF16), so the
    workspace or the per-call allocation does not hold ``delta``."""
    row_bytes = D_LATENT * (4 if dkv_fp32 else 2)
    layout = output_scratch_layout(num_queries, num_dst, num_heads=num_heads)
    return layout["total"] <= int(num_kv) * row_bytes


def carve_fits(
    num_queries: int,
    num_kv: int,
    num_dst: int,
    *,
    program: str = cake_jit.PROGRAM,
    accumulator: bool = True,
    knorm: bool = True,
    redo: bool = True,
    num_heads: int = NUM_HEADS,
    topk: int | None = None,
) -> bool:
    """Whether the accumulator region (:func:`accumulator_region_layout` with the same ``accumulator`` / ``knorm`` /
    ``redo``) fits the storage of ``o_lo`` (``num_queries * num_heads`` KiB: ``T * 64 KiB`` at 64 heads; the
    inequalities below are those of 64 heads).  The RoPE row-bound region takes the pitch of ``topk`` slots per
    token (:func:`bound_pitch`; ``topk=None``: the dense pitch, the larger, so a fit holds at either).  With every
    part: ``align(R * 2304) + align(R * 8 P) + align(R * 32) + align(R * 8) + 3 * align(R * 4) + align(S * 4) <=
    65536 * T`` for RoPE (``P`` 4 or 12 words, with 256-byte alignment), ``align(R * 2048) + align(R * 32) + 4 *
    align(R * 4) + align(S * 4) <= 65536 * T`` for NoPE; without the accumulator (a fresh NoPE ``dkv``) only the
    per-row words and the key norms count, and the key norms (``knorm=False``) and the redo lists (``redo=False``)
    drop out when they live elsewhere.  At ``S = R`` that is ``R <= ~27.4 T`` (RoPE, ``P`` 4), ``R <= ~26.7 T``
    (RoPE, ``P`` 12) and ``R <= ~31.2 T`` (NoPE)."""
    pitch = None if topk is None else bound_pitch(num_queries, topk, num_dst)[0]
    region = accumulator_region_layout(
        num_kv,
        num_dst,
        program=program,
        accumulator=accumulator,
        knorm=knorm,
        redo=redo,
        bound_stride=pitch,
    )
    return region["total"] <= int(num_queries) * int(num_heads) * D_LATENT * 2


def workspace_layout(
    num_queries: int,
    num_kv: int,
    topk: int,
    *,
    backward: bool = True,
    num_dst: Optional[int] = None,
    region: bool = True,
    program: str = cake_jit.PROGRAM,
    accumulator: bool = True,
    dq_scratch: bool = False,
    redo_in_output: bool = False,
    delta_in_output: bool = False,
    key_passes: int = 1,
    per_call: bool = False,
    sink: bool = False,
    num_heads: int = NUM_HEADS,
    pair: bool = False,
) -> dict:
    """Byte ``(offset, size)`` of every workspace region of a prepared runner plus ``"total"``.

    The ``topk_length`` region backs a full-length vector when the caller passes none (absent with ``per_call``:
    the per-call allocation of an eager or autograd backward, whose lengths are the caller's or the binding's
    own); ``delta`` (``[T, 64]`` FP32), ``qstat`` (``[T, 4]`` FP32; absent with ``dq_scratch``: it lives in dQ,
    :func:`dq_scratch_layout`) and the global words exist for the backward (``delta`` absent with
    ``delta_in_output``: it lives in the fresh dK/dV output, :func:`output_scratch_layout`), the scratch of a
    backward of ``key_passes > 1`` key-range passes (``dq_partial``, 147,456 B per token, NoPE 131,072 B; ``key_scratch``,
    ``topk`` int32 per token; ``pass_counts``) and the accumulator region (:func:`accumulator_region_layout` over
    ``num_dst`` destination rows, ``num_kv`` by default; without the key norms with ``dq_scratch``, without the
    redo lists with ``redo_in_output``) unless the runner carves it from ``o_lo`` (``region=False``).  A NoPE
    backward with a sink (``sink``) adds the sink-gradient stage's scratch: ``dsink_partial``, one FP32 partial per
    (token chunk, head) (:func:`nope_dsink_partial_rows` rows of 256 B), and ``dsink_ticket``, its 32-bit completion
    counter (zero-filled by the host before every backward).  ``num_heads`` is the binding's query head count ``H``:
    ``delta`` is ``[T, H]``, and above 64 heads the key-range-pass scratch holds ``HEAD_WINDOW_ITEMS`` dQ partial
    blocks per token (one per (token, window) item).  A backward that runs the backward pair (``pair``,
    :func:`plans_pair`) adds ``ds``, the BF16 ``dS [Tc, H, topk]`` its main kernel stores and its dQ kernel reads, over
    the ``Tc`` tokens of its largest token chunk (:func:`pair_ds_tokens`)."""
    sizes = [] if per_call else [("topk_length", int(num_queries) * 4)]
    if backward:
        if not delta_in_output:
            sizes.append(("delta", int(num_queries) * int(num_heads) * 4))
        if not dq_scratch:
            sizes.append(("qstat", int(num_queries) * QSTAT_WORDS * 4))
        sizes.append(("globals", GLOBAL_WORDS * 4))
        if sink:
            sizes += [
                ("dsink_partial", nope_dsink_partial_rows(num_queries) * NUM_HEADS * 4),
                ("dsink_ticket", 4),
            ]
        if int(key_passes) > 1:
            T = int(num_queries)
            items = HEAD_WINDOW_ITEMS if int(num_heads) != NUM_HEADS else 1
            sizes += [
                ("dq_partial", items * T * dq_partial_bytes(program)),
                ("key_scratch", T * int(topk) * 4),
                ("pass_counts", T * 4),
            ]
        if pair:
            Tc = pair_ds_tokens(num_queries, num_heads, topk)
            sizes.append(("ds", Tc * int(num_heads) * int(topk) * 2))
        if region:
            R = int(num_kv) if num_dst is None else int(num_dst)
            sizes.append(
                (
                    "region",
                    accumulator_region_layout(
                        num_kv,
                        R,
                        program=program,
                        accumulator=accumulator,
                        knorm=not dq_scratch,
                        redo=not redo_in_output,
                        bound_stride=bound_pitch(num_queries, topk, R)[0],
                    )["total"],
                )
            )
    return _layout_of(sizes)


def nope_dsink_partial_rows(num_queries: int) -> int:
    """Rows of the sink-gradient stage's FP32 partials over ``num_queries`` tokens: one per chunk of
    :data:`NOPE_DSINK_CHUNK_TOKENS` tokens (``ceil(T / 64)``)."""
    return -(-int(num_queries) // NOPE_DSINK_CHUNK_TOKENS)


def dq_partial_bytes(program: str) -> int:
    """FP32 dQ partial bytes per token of a key-range-pass backward of ``program``: :data:`DQ_PARTIAL_BYTES_PER_TOKEN`
    with the rope part, :data:`NOPE_DQ_PARTIAL_BYTES_PER_TOKEN` for the NoPE program."""
    if program == cake_jit.NOPE_PROGRAM:
        return NOPE_DQ_PARTIAL_BYTES_PER_TOKEN
    return DQ_PARTIAL_BYTES_PER_TOKEN


def workspace_layout_nope(
    num_queries: int,
    num_kv: int,
    topk: int,
    *,
    backward: bool = True,
    num_dst: Optional[int] = None,
    region: bool = True,
    accumulator: bool = True,
    dq_scratch: bool = False,
    key_passes: int = 1,
    per_call: bool = False,
    sink: bool = False,
) -> dict:
    """:func:`workspace_layout` of a NoPE runner (``accumulator=False`` for a fresh ``dkv``, its own accumulator;
    the redo lists always in the region: a fresh NoPE ``dkv`` holds the integer accumulator; the key-range-pass
    scratch with :data:`NOPE_DQ_PARTIAL_BYTES_PER_TOKEN` of dQ partial per token; the sink-gradient scratch with
    ``sink``)."""
    return workspace_layout(
        num_queries,
        num_kv,
        topk,
        backward=backward,
        num_dst=num_dst,
        region=region,
        program=cake_jit.NOPE_PROGRAM,
        accumulator=accumulator,
        dq_scratch=dq_scratch,
        key_passes=key_passes,
        per_call=per_call,
        sink=sink,
    )


def _storage(
    num_queries: int,
    num_kv: int,
    num_dst: int,
    *,
    program: str,
    accumulator: bool,
    o_lo_scratch: bool,
    dq_scratch: bool = False,
    redo_in_output: bool = False,
    num_heads: int = NUM_HEADS,
    topk: int | None = None,
) -> str:
    """Where the accumulator region of a backward lives: ``"o_lo"`` when the call consumes ``o_lo`` and the region
    fits it (:func:`carve_fits`, at the row-bound pitch of ``topk``), else ``"workspace"`` (a workspace region of a
    prepared runner, one allocation per eager call)."""
    if o_lo_scratch and carve_fits(
        num_queries,
        num_kv,
        num_dst,
        program=program,
        accumulator=accumulator,
        knorm=not dq_scratch,
        redo=not redo_in_output,
        num_heads=num_heads,
        topk=topk,
    ):
        return "o_lo"
    return "workspace"


def dsa_train_workspace_size(
    num_queries: int,
    num_kv: int,
    topk: int,
    device: Optional[torch.device] = None,
    *,
    backward: bool = True,
    key_passes: Optional[int] = None,
    num_segments: int = 1,
    dkv_acc: bool = False,
    dkv_direct: Optional[bool] = None,
    num_dst: Optional[int] = None,
    o_lo_scratch: bool = False,
    num_heads: int = NUM_HEADS,
) -> int:
    """Workspace bytes :func:`prepare_dsa_train` needs for ``(T, S, topk)`` on ``device``.

    ``num_dst`` is the number of destination rows of the accumulator (the rows of ``dkv_acc`` when the binding adds
    through a ``dkv_dst_map``; ``num_kv`` by default); ``o_lo_scratch=True`` (see :func:`prepare_dsa_train`) leaves
    the accumulator region out when it fits ``o_lo``; ``dkv_acc=False`` (fresh dK/dV outputs) puts the redo lists
    in the output (:func:`redo_lists_fit`), and ``delta`` with them when it fits (:func:`delta_fits_output`).  The
    size assumes ``dq_latent`` and ``dkv_latent`` start 16-byte aligned (any the runner allocates); a caller's output
    that does not needs the larger layout of :func:`prepare_dsa_train`'s plan.  ``key_passes`` and ``num_segments``
    select the key-range passes as there (:func:`plan_key_passes`; their scratch is part of the workspace);
    ``dkv_direct`` is accepted for parity with the non-deterministic package.  ``num_heads`` is the binding's query
    head count ``H`` (64, 96 or 128; above 64 on ``HEAD_COUNT_ARCHES`` only, :func:`head_count_stages`).  Where a
    one-pass backward runs the backward pair (:func:`plans_pair`) the size includes its ``ds`` region (the tokens of
    its largest token chunk, :func:`pair_ds_tokens`); a binding that then passes a destination-row map runs the
    head-window main build and leaves that region unused."""
    _module_name, record = record_for(device)
    _check_key_passes(key_passes, num_kv)
    _check_dkv_direct(dkv_direct)
    H = int(num_heads)
    if H not in SUPPORTED_HEADS:
        raise ValueError(f"num_heads must be one of {SUPPORTED_HEADS}, got {num_heads}")
    arch = arch_for(device)
    swap = head_count_stages(H, arch, backward=backward)
    passes = (
        plan_key_passes(
            record,
            _pass_stages(cake_jit.registered_stages(), swap),
            num_queries,
            num_kv,
            topk,
            key_passes,
            num_segments=num_segments,
            arch=arch,
            items_per_token=HEAD_WINDOW_ITEMS if swap else 1,
        )
        if backward
        else 1
    )
    R = int(num_kv) if num_dst is None else int(num_dst)
    dq_scratch = dq_scratch_layout(num_queries, num_kv, H) is not None
    redo_in_output = not dkv_acc and redo_lists_fit(num_kv, R)
    delta_in_output = redo_in_output and delta_fits_output(
        num_queries, num_kv, R, num_heads=H
    )
    storage = _storage(
        num_queries,
        num_kv,
        R,
        program=cake_jit.PROGRAM,
        accumulator=True,
        o_lo_scratch=o_lo_scratch,
        dq_scratch=dq_scratch,
        redo_in_output=redo_in_output,
        num_heads=H,
        topk=topk,
    )
    return int(
        workspace_layout(
            num_queries,
            num_kv,
            topk,
            backward=backward,
            num_dst=R,
            region=storage == "workspace",
            dq_scratch=dq_scratch,
            redo_in_output=redo_in_output,
            delta_in_output=delta_in_output,
            key_passes=passes,
            num_heads=H,
            pair=backward and plans_pair(swap, arch, passes, topk, has_map=False),
        )["total"]
    )


def dsa_nope_train_workspace_size(
    num_queries: int,
    num_kv: int,
    topk: int,
    device: Optional[torch.device] = None,
    *,
    backward: bool = True,
    key_passes: Optional[int] = None,
    num_segments: int = 1,
    dkv_direct: Optional[bool] = None,
    dkv_acc: bool = False,
    num_dst: Optional[int] = None,
    o_lo_scratch: bool = False,
    sink: bool = False,
) -> int:
    """Workspace bytes :func:`prepare_dsa_nope_train` needs for ``(T, S, K_slots)`` on ``device``: as
    :func:`dsa_train_workspace_size` (``key_passes`` and ``num_segments`` select the key-range passes, whose scratch
    is part of the workspace); without ``dkv_acc`` the fresh ``dkv`` is its own accumulator, so the region holds the
    per-row words only (the key norms in dQ when they fit it).  ``sink=True`` (a binding with a sink) adds the
    backward's sink-gradient scratch, ``ceil(T / 64) * 256 + 4`` bytes before alignment (see
    :func:`workspace_layout`); the state a sink call retains for its backward grows by the reference to the
    caller's ``sink`` alone."""
    _module_name, record = record_for(device, cake_jit.NOPE_PROGRAM)
    _check_key_passes(key_passes, num_kv)
    _check_dkv_direct(dkv_direct)
    passes = (
        plan_key_passes(
            record,
            cake_jit.registered_stages(cake_jit.NOPE_PROGRAM),
            num_queries,
            num_kv,
            topk,
            key_passes,
            num_segments=num_segments,
            arch=arch_for(device),
            program=cake_jit.NOPE_PROGRAM,
        )
        if backward
        else 1
    )
    R = int(num_kv) if num_dst is None else int(num_dst)
    accumulator = bool(dkv_acc)
    dq_scratch = dq_scratch_layout(num_queries, num_kv) is not None
    storage = _storage(
        num_queries,
        num_kv,
        R,
        program=cake_jit.NOPE_PROGRAM,
        accumulator=accumulator,
        o_lo_scratch=o_lo_scratch,
        dq_scratch=dq_scratch,
    )
    return int(
        workspace_layout_nope(
            num_queries,
            num_kv,
            topk,
            backward=backward,
            num_dst=R,
            region=storage == "workspace",
            accumulator=accumulator,
            dq_scratch=dq_scratch,
            key_passes=passes,
            sink=bool(sink),
        )["total"]
    )


def _alloc(shape, dtype, device, *, zero: bool = False) -> torch.Tensor:
    """The backend's allocation site: outputs of the functional entry points, the
    per-call backward scratch of the eager path and the workspace of a prepared
    runner come from the caching allocator through it (``zero``: filled on the
    stream in the same op)."""
    if zero:
        return torch.zeros(shape, dtype=dtype, device=device)
    return torch.empty(shape, dtype=dtype, device=device)


def _carve(flat: torch.Tensor, layout: dict, name: str, dtype, shape) -> torch.Tensor:
    offset, nbytes = layout[name]
    needed = math.prod(shape) * dtype.itemsize
    if needed > nbytes:
        raise ValueError(
            f"workspace region {name!r} holds {nbytes} bytes, {needed} needed"
        )
    return flat[offset : offset + needed].view(dtype).view(shape)


class _Carver:
    """The carves of one flat byte region (:func:`_carve`), each one view: the region is viewed once per dtype and a
    carve is a row-major ``as_strided`` window of that view -- the tensor :func:`_carve` returns (same storage,
    offset, shape and strides) for a few host operations less per call.  A dtype the region cannot be viewed as
    (its length or start not a multiple of the item size) carves through :func:`_carve`."""

    __slots__ = ("flat", "typed")

    def __init__(self, flat: torch.Tensor):
        self.flat = flat
        self.typed: dict = {}

    def __call__(self, layout: dict, name: str, dtype, shape) -> torch.Tensor:
        offset, nbytes = layout[name]
        size = dtype.itemsize
        typed = self.typed.get(dtype)
        if typed is None:
            flat = self.flat
            typed = (
                flat.view(dtype)
                if flat.numel() % size == 0 and flat.storage_offset() % size == 0
                else False
            )
            self.typed[dtype] = typed
        if typed is False or offset % size:
            return _carve(self.flat, layout, name, dtype, shape)
        needed = math.prod(shape) * size
        if needed > nbytes:
            raise ValueError(
                f"workspace region {name!r} holds {nbytes} bytes, {needed} needed"
            )
        stride, step = [], 1
        for extent in reversed(shape):
            stride.append(step)
            step *= int(extent)
        return typed.as_strided(
            shape, stride[::-1], typed.storage_offset() + offset // size
        )


def _o_lo_bytes(o_lo: torch.Tensor) -> torch.Tensor:
    """The storage of a validated (contiguous) ``o_lo`` as a flat uint8 view: the bytes a backward that consumes it
    carves its accumulator region from.  A view, so ``o_lo``'s autograd version counter is untouched."""
    return o_lo.view(-1).view(torch.uint8)


# ---------------------------------------------------------------------------
# Varlen index offsetting (host glue of the varlen entry point)
# ---------------------------------------------------------------------------


def offset_gather_kv_indices(
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    return_topk_length: bool = False,
    compact: bool = False,
    topk_length: Optional[torch.Tensor] = None,
):
    """Turn per-document key indices into global key rows (the torch twin of the index-preparation stage).

    ``gather_kv_indices [T, topk]`` holds, for query row ``t`` of document
    ``d``, key positions relative to the document's first key
    (``cu_seqlens_k[d]``); ``-1`` or a position ``>= seqlen_k[d]`` is invalid.
    Query and key lengths of a document may differ: the query segment is the
    tail of its key prefix, query ``local_q = t - cu_seqlens_q[d]`` sitting at
    key position ``(seqlen_k[d] - seqlen_q[d]) + local_q``.  With
    ``causal=True`` a slot is also invalid when it selects a key after that
    position (``idx <= (seqlen_k[d] - seqlen_q[d]) + local_q`` is required);
    the default ``causal=False`` is the plain offsetting of the first release:
    the index row is taken as is and only ``-1`` / out-of-range slots are
    dropped.  The result addresses the packed ``kv_*`` tensors; invalid slots
    become ``-1``.  A zero-length query segment contributes no rows.

    This is the reference formulation the tests hold the index-preparation
    stage to, and the fallback of the rope varlen entry where the stage is not
    available (host tensors, a device the NoPE record does not serve); the
    varlen entries themselves launch the stage.  It is launch-bound (a
    ``[T, topk]`` pass is 5-10 us of GPU time against ~10 us of dispatch), so
    it runs with as few launches as the rule allows: a handful of ``[T]``
    int32 ops for the per-row document data, then two compares into one bool
    mask (``0 <= idx`` and ``idx <= bound`` -- the bound is the row's own key
    position with ``causal``, itself ``< seqlen_k``, and ``seqlen_k - 1``
    otherwise) and one ``where`` over ``idx + key_base``.  With
    ``return_topk_length=True`` the per-row ``topk_length`` (last valid slot
    + 1 of the result row under the rule ``0 <= idx < num_kv``, 0 if none) is
    derived from the same mask with one ``where`` and one ``amax`` and the
    function returns ``(indices, topk_length)``.  Runs on device without a
    host synchronization, in int32 throughout.

    ``compact=True`` (the stage's ``compact = 1`` mode) is the stable compaction
    of the same rows: every row holds its valid globalized keys first, in
    ascending slot order, then ``-1``, and the returned ``topk_length`` is the
    valid count (a stable ``argsort`` of the validity mask over the default
    result).  Rows whose valid slots already come first are byte-identical to
    the default form, and the count equals their last valid slot + 1.  A
    caller ``topk_length`` (int32 ``[T]``; the stage's ``length_in``) is a
    position cut applied before compaction: slots at positions ``>=
    topk_length[t]`` are invalid regardless of content.

    Caller-owned invariants of the prefix sums (checked by
    :func:`validate_cu_seqlens`, which the NoPE varlen entries run by default;
    this function checks structure only): both int32 ``[num_docs + 1]``, start
    at 0, non-decreasing, ``cu_seqlens_q[-1] == T``, ``cu_seqlens_k[-1] == S``
    and ``seqlen_q <= seqlen_k`` per document.  A violation that passes here
    is not detected on device: a document with ``seqlen_k < seqlen_q`` gives
    negative own positions and all-invalid rows under ``causal``, a
    non-monotonic ``cu_seqlens_q`` an asynchronous device-side index error.
    """
    if gather_kv_indices.ndim != 2 or gather_kv_indices.dtype != torch.int32:
        raise ValueError("gather_kv_indices must be an int32 [T, topk] tensor")
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if cu.ndim != 1 or cu.dtype != torch.int32 or cu.numel() < 2:
            raise ValueError(f"{name} must be an int32 [num_docs + 1] tensor")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError(
            "cu_seqlens_q and cu_seqlens_k must describe the same documents"
        )
    total_q, topk = (int(d) for d in gather_kv_indices.shape)
    device = gather_kv_indices.device
    # per-row document data: [T]-sized, int32 like cu_seqlens (key rows and positions fit int32)
    rows = torch.arange(total_q, dtype=torch.int32, device=device)
    doc_of_row = torch.bucketize(rows, cu_seqlens_q[1:], right=True)
    key_base = cu_seqlens_k[:-1][doc_of_row]
    if causal:
        # Own key position of row t: (seqlen_k[d] - seqlen_q[d]) + (t - cu_seqlens_q[d])
        # == (cu_seqlens_k[d + 1] - cu_seqlens_q[d + 1]) + t - key_base.
        bound = (cu_seqlens_k[1:] - cu_seqlens_q[1:])[doc_of_row] + rows - key_base
    else:
        bound = (cu_seqlens_k[1:] - cu_seqlens_k[:-1])[doc_of_row] - 1
    local = gather_kv_indices
    # [T, topk] passes: two int32 compares into one bool mask, one add, one where
    valid = local >= 0
    valid &= local <= bound[:, None]
    if topk_length is not None:
        if topk_length.shape != (total_q,) or topk_length.dtype != torch.int32:
            raise ValueError("topk_length must be an int32 [T] tensor")
        valid &= _slot_positions(topk, device) <= topk_length[:, None]
    if compact:
        # valid slots first in ascending slot order (a stable sort of the validity mask), -1 after
        order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
        globalized = torch.where(valid, local + key_base[:, None], -1)
        result = (
            globalized.gather(-1, order)
            if out is None
            else torch.gather(globalized, -1, order, out=out)
        )
        if not return_topk_length:
            return result
        return result, valid.sum(dim=-1, dtype=torch.int32)
    if out is None:
        result = torch.where(valid, local + key_base[:, None], -1)
    else:
        # the out= overload takes tensors only
        result = torch.where(
            valid, local + key_base[:, None], local.new_full((), -1), out=out
        )
    if not return_topk_length:
        return result
    topk_length = torch.where(valid, _slot_positions(topk, device), 0).amax(dim=-1)
    return result, topk_length


def validate_cu_seqlens(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    num_queries: int,
    num_kv: int,
    *,
    values: bool = True,
) -> None:
    """Check the packed-batch invariants of a varlen call; raises ``ValueError`` naming the argument.

    Structure (host side, always): both contiguous int32 1-D ``[num_docs + 1]`` tensors of one length (at least two
    entries) on one device.  Values (one blocking device-to-host copy; ``values=False`` skips them, and they are
    skipped during CUDA-graph capture, where a synchronization is not possible -- a capture replays the geometry of
    the eager call that was validated before it): both start at 0 and are non-decreasing, ``cu_seqlens_q[-1] == num_queries``
    (the packed query rows ``T``) and ``cu_seqlens_k[-1] == num_kv`` (the packed key rows ``S``; a shorter or longer
    key window is not accepted), and every document has ``seqlen_q <= seqlen_k`` (the query segment is the tail of
    its key prefix).
    """
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if (
            not isinstance(cu, torch.Tensor)
            or cu.ndim != 1
            or cu.dtype != torch.int32
            or cu.numel() < 2
        ):
            raise ValueError(f"{name} must be an int32 [num_docs + 1] tensor")
        if not cu.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError(
            "cu_seqlens_q and cu_seqlens_k must describe the same documents"
        )
    if cu_seqlens_q.device != cu_seqlens_k.device:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be on one device")
    if not values or (
        cu_seqlens_q.is_cuda and torch.cuda.is_current_stream_capturing()
    ):
        return
    q, k = torch.stack([cu_seqlens_q, cu_seqlens_k]).tolist()  # one copy to the host
    for name, cu in (("cu_seqlens_q", q), ("cu_seqlens_k", k)):
        if cu[0] != 0:
            raise ValueError(f"{name} must start at 0, got {cu[0]}")
        if any(b < a for a, b in zip(cu, cu[1:], strict=False)):
            raise ValueError(f"{name} must be non-decreasing")
    if q[-1] != int(num_queries):
        raise ValueError(
            f"cu_seqlens_q[-1] ({q[-1]}) must equal the packed query rows T ({int(num_queries)})"
        )
    if k[-1] != int(num_kv):
        raise ValueError(
            f"cu_seqlens_k[-1] ({k[-1]}) must equal the packed key rows S ({int(num_kv)}); "
            "a key window shorter or longer than the packed keys is not accepted"
        )
    for d, (q0, q1, k0, k1) in enumerate(zip(q, q[1:], k, k[1:], strict=False)):
        if q1 - q0 > k1 - k0:
            raise ValueError(
                f"document {d} has seqlen_q ({q1 - q0}) > seqlen_k ({k1 - k0}): the query segment "
                "must be the tail of its key prefix"
            )


_SLOT_POSITIONS: dict[tuple, torch.Tensor] = {}


def _slot_positions(topk: int, device: torch.device) -> torch.Tensor:
    """Cached ``[1 .. topk]`` int32 on ``device`` (constant per problem).  A tensor first needed during CUDA graph
    capture is made for that capture only (it would live in the graph's memory pool) and not cached."""
    key = (int(topk), str(device))
    pos = _SLOT_POSITIONS.get(key)
    if pos is None:
        pos = torch.arange(1, int(topk) + 1, device=device, dtype=torch.int32)
        if not torch.cuda.is_current_stream_capturing():
            _SLOT_POSITIONS[key] = pos
    return pos


# ---------------------------------------------------------------------------
# Launches
# ---------------------------------------------------------------------------


def _pointer_operand(
    tensor: torch.Tensor, granule: int = POINTER_GRANULE
) -> tuple[torch.Tensor, int]:
    """``(view, element offset)`` of a raw-pointer operand.

    The kernels' vector loads are gated on the row stride and the element
    offset they receive (both multiples of eight, or of four for some 16-byte
    loads; see the comment above :data:`POINTER_GRANULE`) and assume a vector
    aligned pointer.  A tensor that starts inside its storage is therefore
    passed as the zero-copy view that starts at the nearest aligned element
    below it, plus the offset the kernel adds; a tensor whose start is aligned
    is passed as is.
    """
    offset = tensor.storage_offset() % granule
    if offset == 0:
        return tensor, 0
    view = tensor.as_strided(
        tensor.shape, tensor.stride(), tensor.storage_offset() - offset
    )
    return view, offset


_FFI_DEVICES: dict[int, Any] = {}


def _ffi_stream_context(index: int):
    """tvm-ffi environment-stream context for torch's current stream on device ``index``."""
    device = _FFI_DEVICES.get(index)
    if device is None:
        device = _FFI_DEVICES[index] = tvm_ffi.device(f"cuda:{index}")
    getter = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    raw = (
        getter(index)
        if getter is not None
        else torch.cuda.current_stream(index).cuda_stream
    )
    return tvm_ffi.use_raw_stream(device, raw)


def _ffi_tensor(tensor: torch.Tensor) -> Any:
    """The tvm-ffi view of ``tensor`` (zero-copy: the same pointer, shape, strides and dtype the binding reads when
    it converts a torch tensor itself).  Module attribute so tests can stand it in."""
    return tvm_ffi.from_dlpack(tensor.detach() if tensor.requires_grad else tensor)


def _ffi_values(values: dict[str, Any]) -> dict[str, Any]:
    """``values`` with every tensor converted to its tvm-ffi view now: a launch issued later over the result costs
    its binding call alone (no per-operand conversion), which is how the packed entry issues the forward right
    after the index-preparation launch."""
    return {
        name: _ffi_tensor(value) if isinstance(value, torch.Tensor) else value
        for name, value in values.items()
    }


@dataclass(frozen=True)
class _StageEntry:
    """The loaded entry of one stage for one architecture: generated launcher, binding entry, grid."""

    stage: str
    launcher: Callable[..., None] = field(repr=False)
    run: Callable[..., Any] = field(repr=False)
    grid: tuple[int, int, int]


@dataclass(frozen=True)
class _Launch:
    """One stage launch: the generated positional launcher over bound host values."""

    stage: str
    launcher: Callable[..., None] = field(repr=False)
    run: Callable[..., Any] = field(repr=False)
    values: dict[str, Any] = field(repr=False)
    grid: tuple[int, int, int]

    def __call__(self) -> None:
        self.launcher(self.run, self.values, self.grid)


def redo_launch_grid(num_queries: int, sm_count: int) -> int:
    """Grid (x) of the redo launch (``bwd_redo`` / ``nope_bwd_redo``) over ``num_queries`` tokens -- the kernels'
    ``redo_launch_grid``, mirrored: one persistent CTA per SM (``min(num_queries, sm_count)``, at least one) whatever
    the key count.  A CTA takes the tokens ``blockIdx.x + k * gridDim.x`` in turn, so every grid gives the same bits;
    a redo with no flagged row costs one wave instead of a CTA per token."""
    return max(1, min(int(num_queries), int(sm_count)))


def single_pass_grid(num_queries: int, sm_count: int) -> tuple[int, int, int]:
    """Grid of a single-pass forward launch (``fwd_h128``) over ``num_queries`` tokens on a device of ``sm_count``
    SMs, the non-deterministic package's: one resident ``(2, 1, 1)`` cluster per SM pair, at most one per token and
    at least one (``2 * max(1, min(T, sm_count // 2))`` CTAs); cluster ``c`` of ``C`` runs the tokens ``c, c + C,
    ...`` in a fixed per-token order, so every grid gives the same bits."""
    pairs = int(sm_count) // SINGLE_PASS_CLUSTER
    return (SINGLE_PASS_CLUSTER * max(1, min(int(num_queries), pairs)), 1, 1)


# The RoPE backward stages launched with a persistent grid instead of the generated rule (one CTA per token), and
# their grid ``rule(num_queries, num_kv, sm_count)``.  The head-window redo walks ``HEAD_WINDOW_ITEMS`` items per
# token.
PERSISTENT_GRIDS: dict[str, Callable[[int, int, int], int]] = {
    "bwd_redo": lambda num_queries, num_kv, sm_count: redo_launch_grid(
        num_queries, sm_count
    ),
    "bwd_redo_hw": lambda num_queries, num_kv, sm_count: redo_launch_grid(
        HEAD_WINDOW_ITEMS * num_queries, sm_count
    ),
    # the listed fold (accumulate mode): one CTA per SM walks the redo list (any grid gives the same bits)
    "bwd_fold_list": lambda num_queries, num_kv, sm_count: max(1, int(sm_count)),
}


# The head-window stages whose generated grid rule runs over the ``2 T`` work items (one CTA per item), and the
# backward pair's dQ kernel (two CTAs per token).  The pair's main kernel keeps the rule over the ``T`` tokens,
# counted in ``(2, 1, 1)`` clusters.
ITEM_GRID_STAGES = frozenset(
    {"bwd_main_hw", "bwd_main_pass_hw", "bwd_main_hw_fused_sdp", "bwd_pair_dq"}
)


def accumulate_stages(stages, program: str, accumulate: bool) -> list:
    """``stages`` with the accumulate-mode builds in place of the redo preparation and the fold when the backward
    adds into the caller's ``dkv_acc`` and ``program`` registers them (``cake_jit.ACCUMULATE_STAGES_OF``)."""
    alt = cake_jit.ACCUMULATE_STAGES_OF[program]
    record = cake_jit.record(program)
    if not accumulate or not all(stage in record for stage in alt.values()):
        return list(stages)
    return [
        alt.get(stage, stage) if isinstance(stage, str) else stage for stage in stages
    ]


# Per-architecture grids of the stages whose CTA covers a per-architecture count of rows: the row grids
# (``ROWS[arch]`` rows per CTA, the pack27 and shared builds too) and the key norms (``UNITS[arch]`` units per CTA)
# of the sm_107a builds.  sm_100a and sm_103a build the warp-per-row row grid and the shipped two-unit key norm and
# keep the generated rules (``ceil(num_dst / 8)``, ``ceil(max(num_kv, num_queries, num_dst) / 16)``), as does every
# other (stage, arch).
_ROWS_PER_CTA = {"sm_107a": 64}
_UNITS_PER_CTA = {"sm_107a": 32}


def _arch_grid(stage: str, arch: str, scalars: dict) -> Optional[tuple[int, int, int]]:
    base = stage.removeprefix("nope_")
    num_dst = scalars.get("num_dst", scalars["num_kv"])
    if (
        base in ("bwd_grid", "bwd_grid_pack27", "bwd_grid_shared")
        and arch in _ROWS_PER_CTA
    ):
        return (max(1, -(-int(num_dst) // _ROWS_PER_CTA[arch])), 1, 1)
    if base == "bwd_norm" and arch in _UNITS_PER_CTA:
        units = max(int(scalars["num_kv"]), int(scalars["num_queries"]), int(num_dst))
        return (max(1, -(-units // _UNITS_PER_CTA[arch])), 1, 1)
    return None


def _stage_entry(
    stage: str,
    arch: str,
    scalars: dict,
    program: str = cake_jit.PROGRAM,
    grid: Optional[tuple[int, int, int]] = None,
) -> _StageEntry:
    """Resolve ``stage`` of ``program`` for ``arch``: the generated launcher, its grid (the generated rule over the
    plan's ``num_queries``, ``num_kv``, ``topk`` and ``num_dst`` -- the destination rows of the dK/dV accumulator --
    unless ``grid`` replaces it) and the entry of the loaded module."""
    if grid is None:
        grid = _arch_grid(stage, arch, scalars)
    if grid is None:
        grid = cake_launch.GRID[stage](
            scalars["num_queries"],
            scalars["num_kv"],
            scalars["topk"],
            scalars.get("num_dst", scalars["num_kv"]),
        )
    record = cake_jit.record(program)
    cluster = record[stage]["launch"]["cluster"]
    if any(g % c for g, c in zip(grid, cluster, strict=True)):
        raise ValueError(
            f"stage {stage!r}: grid {grid} is not a multiple of the cluster shape "
            f"{tuple(cluster)} baked into the module"
        )
    module = cake_jit.load_cake_dsa_train_module(stage, arch, program)
    entry = getattr(module, record[stage]["ffi_entry"])
    return _StageEntry(stage, cake_launch.LAUNCH[stage], entry, grid)


# ---------------------------------------------------------------------------
# Plans: the tensor-free part of a binding
# ---------------------------------------------------------------------------

# ``fold_mode`` of ``bwd_fold``: how the integers of the accumulator become the dK / dV results.
FOLD_BF16 = 0  # fresh BF16 ``dkv_latent`` / ``dk_rope`` (every row written; an untouched row is zero)
FOLD_FP32 = (
    1  # fresh natural-layout FP32 ``dkv_latent`` / ``dk_rope`` (``dkv_fp32=True``)
)
FOLD_ACCUMULATE = (
    2  # ``dkv_acc[r] = prev + v`` (an element whose integer is zero keeps its bits)
)
FOLD_IN_PLACE = 3  # NoPE: the fresh FP32 ``dkv`` that held the integers is rewritten as FP32 in place


@dataclass(frozen=True)
class _Plan:
    """Everything a binding of one input geometry needs that does not depend on
    which storage the tensors live in: the validated sizes, the storage plan of
    the backward, the workspace layout, the launch constants and the resolved
    stage entries.  :func:`prepare_dsa_train` binds a plan to the caller's
    tensors; the eager entry points keep plans in :data:`BINDING_CACHE` and bind
    them to the tensors of every call.
    """

    module_name: str
    arch: str
    stages: tuple[str, ...]
    num_queries: int
    num_kv: int
    topk: int
    softmax_scale: float
    backward: bool
    dkv_fp32: bool
    has_topk_length: bool
    # The backward adds the dK/dV gradients into the caller's packed FP32 ``dkv_acc``.
    accumulate_dkv: bool
    # The forward kernel derives the row lengths into the ``topk_length`` vector it receives.
    derive_length: bool
    device_index: int
    layout: dict = field(repr=False)
    scalars: dict = field(repr=False)
    # Launch values that follow from the geometry alone (every stage selects from them).
    constants: dict[str, Any] = field(repr=False)
    # stage name -> entry
    entries: dict[str, _StageEntry] = field(repr=False)
    backward_order: tuple
    # Destination rows of the integer accumulator (``num_kv``, or the rows of ``dkv_acc`` addressed through a map).
    num_dst: int = 0
    # Where the accumulator region lives: ``"o_lo"`` (carved from the storage of the consumed ``o_lo``) or
    # ``"workspace"`` (a workspace region of a prepared runner; one allocation per eager call).
    storage: str = "workspace"
    # The byte layout of the accumulator region (:func:`accumulator_region_layout`).
    region: dict = field(default_factory=dict, repr=False)
    # ``qstat`` and ``knorm`` live in the storage of dQ (:func:`dq_scratch_layout`), not in the workspace / region.
    dq_scratch: bool = False
    # The redo marks and list live in the fresh dK/dV output (:func:`redo_lists_fit`), not in the region.
    redo_in_output: bool = False
    # ``delta`` lives there too (:func:`delta_fits_output`), not in the workspace.
    delta_in_output: bool = False
    # Key-range passes of the backward (:func:`plan_key_passes`) and the ``(pass_lo, pass_hi, dq_mode)`` of every
    # pass; ``backward_order`` keys the pass launches ``(stage, pass index)``.
    key_passes: int = 1
    pass_overrides: tuple[dict[str, int], ...] = ()
    # The layout of the per-call workspace of an eager or autograd backward (no ``topk_length`` region).
    call_layout: dict = field(default_factory=dict, repr=False)
    fold_mode: int = FOLD_BF16
    # The program's forward stage(s) (``module_name`` is the program); the NoPE plans set them.
    forward_stages: tuple[str, ...] = FORWARD_STAGES
    program: str = cake_jit.PROGRAM
    # NoPE: the backward returns a fresh natural FP32 ``dkv`` (no caller ``dkv_acc``) that is its own accumulator.
    fresh_dkv: bool = False
    # NoPE: the call has a trainable per-head sink (the forward's sink build; the backward's sink-gradient stage).
    sink: bool = False
    # The binding's query head count ``H`` (``SUPPORTED_HEADS``; the NoPE program: 64).
    num_heads: int = NUM_HEADS
    # The backward runs the backward pair in place of ``bwd_main_hw`` (:func:`plans_pair`; its ``dS`` in ``ds``).
    pair: bool = False
    # The pair's token chunks ``(lo, hi)`` (:func:`pair_token_chunks`); above one chunk ``backward_order`` keys the
    # pair's launches ``(stage, chunk index)``.
    pair_chunks: tuple[tuple[int, int], ...] = ()

    def launch_keys(self) -> tuple:
        return tuple(self.forward_stages) + self.backward_order


def _geometry(t: Optional[torch.Tensor]) -> Optional[tuple]:
    """What validation and the launch constants read from a tensor: shape, strides,
    dtype, device and the vector alignment of its start (``None`` for an absent one)."""
    if t is None:
        return None
    return (
        t.shape,
        t.stride(),
        t.dtype,
        t.get_device(),
        t.storage_offset() % POINTER_GRANULE,
    )


def _check_accumulator_span(num_dst: int, columns: int, dkv_row_stride: int) -> None:
    """The integer accumulator ``[num_dst, columns]`` and the rows of ``dkv_acc`` the fold addresses must fit the
    kernels' int32 element offsets."""
    _check_int32("the integer accumulator's element count", int(num_dst) * columns)
    if dkv_row_stride:
        _check_int32("the dkv_acc element span", int(num_dst) * int(dkv_row_stride))


def _det_constants(
    num_queries: int,
    num_kv: int,
    num_dst: int,
    *,
    program: str,
    has_map: bool,
    fold_mode: int,
    dst_row_stride: int,
    q_latent: Optional[torch.Tensor],
    q_rope: Optional[torch.Tensor],
    kv_latent: torch.Tensor,
    topk: int = 0,
) -> dict[str, Any]:
    """The launch constants the deterministic backward stages read besides the forward's: the query strides of the
    bound terms, the accumulator geometry (one natural ``[num_dst, 576 | 512]`` int32 row per destination row; the
    rope columns of a RoPE row start at 512), the row-bound words at u64 ``row * bound_stride + part * part_stride``
    (RoPE: of the dense region at the pitch of ``topk`` slots per token, :func:`bound_pitch`, and the row bound's
    ``slots``, :func:`bound_slots`; NoPE: of the accumulator rows), the grid shift and redo bump, and the fold's
    output form."""
    columns = accumulator_columns(program)
    R = int(num_dst)
    rope = program == cake_jit.PROGRAM
    if rope:
        bound_stride, part_stride = bound_pitch(num_queries, topk, R)
    else:
        bound_stride, part_stride = columns // 2, BOUND_PART_STRIDE[program]
    constants: dict[str, Any] = dict(
        num_tokens=int(num_queries),
        num_dst=R,
        num_rows=R,
        zero_rows=R,
        capacity=R,
        qstat_stride=QSTAT_WORDS,
        shift=grid_shift(num_queries, topk, R),
        min_bump=MIN_BUMP,
        bump_margin=BUMP_MARGIN,
        zero_acc=1,  # the grid stage zeroes every touched row's accumulator and counters
        dkv_stride=columns,
        dkr_stride=columns,
        dkr_col0=D_LATENT if rope else 0,
        bound_stride=bound_stride,
        part_stride=part_stride,
        dkv_has_map=int(bool(has_map)),
        kv_stride=int(kv_latent.stride(0)),
        dst_lat_stride=D_LATENT,
        dst_rope_stride=D_ROPE,
        dst_row_stride=int(dst_row_stride) or columns,
        out_f32=int(fold_mode in (FOLD_FP32, FOLD_IN_PLACE)),
        accumulate=int(fold_mode == FOLD_ACCUMULATE),
    )
    if rope:
        constants["slots"] = bound_slots(num_queries, topk)
    if q_latent is not None:
        constants.update(
            q_token_stride=_check_int32(
                "the q_latent token stride", q_latent.stride(0)
            ),
            q_head_stride=_check_int32("the q_latent head stride", q_latent.stride(1)),
            q_offset=0,  # validated 16-byte aligned: the launcher passes the view itself
        )
    if q_rope is not None:
        constants.update(
            qr_token_stride=_check_int32("the q_rope token stride", q_rope.stride(0)),
            qr_head_stride=_check_int32("the q_rope head stride", q_rope.stride(1)),
            qr_offset=0,
        )
    return constants


def _num_dst(
    num_kv: int, dkv_acc: Optional[torch.Tensor], dkv_dst_map: Optional[torch.Tensor]
) -> int:
    """Destination rows of the integer accumulator: the rows of ``dkv_acc`` when a map addresses them, else
    ``num_kv`` (identity: rows of ``dkv_acc`` past ``num_kv`` are never touched)."""
    if dkv_acc is not None and dkv_dst_map is not None:
        return int(dkv_acc.shape[0])
    return int(num_kv)


#: The (plan, architecture) pairs whose main launches walk the tokens in descending order (``token_base = T - 1``,
#: ``token_step = -1``) when the backward runs a single key pass: those where no measured row of the plan is slower
#: with it.  Every other pair and every multi-pass backward keep ascending order.
#: The order changes no bits: every sum is an integer sum.
DESCENDING_TOKEN_PLANS = frozenset(
    {
        ("rope", "sm_103a"),
        ("rope", "sm_107a"),
        ("nope", "sm_103a"),
        ("nope", "sm_107a"),
    }
)


def token_order(
    num_queries: int, arch: str, single_pass: bool, plan: str
) -> dict[str, int]:
    """``token_base`` / ``token_step`` of the main launches of ``plan`` (``"rope"`` or ``"nope"``; ``token =
    token_base + token_step * (blockIdx.x + k * gridDim.x)``): descending for a single key pass where
    :data:`DESCENDING_TOKEN_PLANS` names (plan, arch), ascending otherwise."""
    if single_pass and (plan, arch) in DESCENDING_TOKEN_PLANS:
        return dict(token_base=int(num_queries) - 1, token_step=-1)
    return dict(token_base=0, token_step=1)


def _plan(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor],
    dout: Optional[torch.Tensor],
    softmax_scale: Optional[float],
    outputs: dict[str, Optional[torch.Tensor]],
    dkv_fp32: bool,
    backward: bool,
    key_passes: Optional[int],
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    derive_topk_length: bool = False,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    o_lo_scratch: bool = False,
) -> _Plan:
    """Validate one geometry and resolve its plan (no allocation, no launch).  ``key_passes`` and ``num_segments``
    select the key-range passes (:func:`plan_key_passes`); ``dkv_direct`` is validated and otherwise unused;
    ``check_dst_map`` / ``o_lo_scratch`` as in :func:`prepare_dsa_train`."""
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    num_queries, num_kv, topk = validate_dsa_train_inputs(
        q_latent, q_rope, kv_latent, k_rope, indices, topk_length, dout=dout
    )
    _check_key_passes(key_passes, num_kv)
    _check_dkv_direct(dkv_direct)
    if backward and dout is None:
        raise ValueError("a backward binding needs dout")
    accumulate = dkv_acc is not None
    dst_row_stride = 0
    if accumulate:
        if not backward:
            raise ValueError(
                "dkv_acc belongs to the backward: prepare the binding with dout (backward=True)"
            )
        if dkv_fp32:
            raise ValueError(
                "dkv_acc accumulates the dK/dV gradients in place; dkv_fp32 outputs are not produced with it"
            )
        if outputs.get("dkv_latent") is not None or outputs.get("dk_rope") is not None:
            raise ValueError(
                "dkv_acc accumulates in place: no dkv_latent / dk_rope output tensors are written with it"
            )
        _, dst_row_stride = _check_dkv_acc(
            dkv_acc, dkv_dst_map, num_kv, check_dst_map=check_dst_map
        )
    elif dkv_dst_map is not None:
        raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
    device = q_latent.device
    tensors = [q_latent, q_rope, kv_latent, k_rope, indices, topk_length, dout]
    tensors += [dkv_acc, dkv_dst_map]
    tensors += list(outputs.values())
    if not all(t.is_cuda and t.device == device for t in tensors if t is not None):
        raise ValueError("Expected all tensors on one CUDA device")
    module_name, record = record_for(device)
    arch = arch_for(device)
    stages = cake_jit.registered_stages()
    H = num_query_heads(q_latent)
    # above 64 heads: the head-count builds of this architecture (NotImplementedError outside HEAD_COUNT_ARCHES or
    # without them)
    swap = head_count_stages(H, arch, backward=backward)
    # from FUSED_SDP_MIN_QUERIES tokens up on FUSED_SDP_ARCHES: the fused S / dP head-window main build in place of
    # bwd_main_hw (a key-range-pass backward replaces bwd_main by its pass stages and keeps them)
    fused = fused_sdp_stage(swap.get("bwd_main"), arch, num_queries)
    if fused is not None:
        swap["bwd_main"] = fused
    if backward and not generated_program_available(device, backward=True):
        raise NotImplementedError(
            f"the registered DSA training program {module_name!r} does not register every backward stage "
            f"{cake_jit.BACKWARD_STAGES} (registered: {stages}); forward-only use is available"
        )
    if softmax_scale is None:
        softmax_scale = default_softmax_scale()
    _check_output(outputs.get("out"), "out", (num_queries, H, D_LATENT), torch.bfloat16)
    _check_output(outputs.get("lse"), "lse", (num_queries, H), torch.float32)
    _check_output(
        outputs.get("o_lo"), "o_lo", (num_queries, H, D_LATENT), torch.bfloat16
    )
    _check_output(
        outputs.get("dq_latent"),
        "dq_latent",
        (num_queries, H, D_LATENT),
        torch.bfloat16,
    )
    _check_output(
        outputs.get("dq_rope"),
        "dq_rope",
        (num_queries, H, D_ROPE),
        torch.bfloat16,
    )
    dkv_dtype = torch.float32 if dkv_fp32 else torch.bfloat16
    _check_output(
        outputs.get("dkv_latent"), "dkv_latent", (num_kv, D_LATENT), dkv_dtype
    )
    _check_output(outputs.get("dk_rope"), "dk_rope", (num_kv, D_ROPE), dkv_dtype)
    _check_fold_output(outputs.get("dkv_latent"), "dkv_latent")
    _check_fold_output(outputs.get("dk_rope"), "dk_rope")
    num_dst = _num_dst(num_kv, dkv_acc, dkv_dst_map) if backward else 0
    # the bound terms and key norms in dQ, the redo lists in the fresh dK/dV output (both dead storage there)
    dq_scratch = (
        backward
        and dq_scratch_layout(num_queries, num_kv, H) is not None
        and _starts_aligned(outputs.get("dq_latent"))
    )
    redo_in_output = (
        backward
        and not accumulate
        and redo_lists_fit(num_kv, num_dst, dkv_fp32=dkv_fp32)
        and _starts_aligned(outputs.get("dkv_latent"))
    )
    delta_in_output = redo_in_output and delta_fits_output(
        num_queries, num_kv, num_dst, dkv_fp32=dkv_fp32, num_heads=H
    )
    storage = (
        _storage(
            num_queries,
            num_kv,
            num_dst,
            program=cake_jit.PROGRAM,
            accumulator=True,
            o_lo_scratch=o_lo_scratch,
            dq_scratch=dq_scratch,
            redo_in_output=redo_in_output,
            num_heads=H,
            topk=topk,
        )
        if backward
        else "workspace"
    )
    region = (
        accumulator_region_layout(
            num_kv,
            num_dst,
            knorm=not dq_scratch,
            redo=not redo_in_output,
            bound_stride=bound_pitch(num_queries, topk, num_dst)[0],
        )
        if backward
        else {"total": 0}
    )
    if backward:
        _check_accumulator_span(num_dst, D_QK, dst_row_stride)
    passes = (
        plan_key_passes(
            record,
            _pass_stages(stages, swap),
            num_queries,
            num_kv,
            topk,
            key_passes,
            num_segments=num_segments,
            arch=arch,
            items_per_token=HEAD_WINDOW_ITEMS if swap else 1,
        )
        if backward
        else 1
    )
    # above 64 heads with one key pass and no destination-row map: the backward pair in place of bwd_main_hw
    pair = backward and plans_pair(
        swap, arch, passes, topk, has_map=dkv_dst_map is not None
    )
    layout, call_layout = (
        workspace_layout(
            num_queries,
            num_kv,
            topk,
            backward=backward,
            num_dst=num_dst if backward else None,
            region=storage == "workspace",
            dq_scratch=dq_scratch,
            redo_in_output=redo_in_output,
            delta_in_output=delta_in_output,
            key_passes=passes,
            per_call=per_call,
            num_heads=H,
            pair=pair,
        )
        for per_call in (False, True)
    )
    fold_mode = FOLD_ACCUMULATE if accumulate else FOLD_FP32 if dkv_fp32 else FOLD_BF16
    has_topk_length = topk_length is not None
    # the forward derives the row lengths into the vector when the caller gives none (or asks for it); the backward
    # stages of a binding without caller lengths keep the full-row semantics (has_topk_length = 0)
    derive_length = topk_length is None or bool(derive_topk_length)
    scalars = dict(
        num_queries=num_queries,
        num_kv=num_kv,
        topk=topk,
        num_dst=num_dst if backward else num_kv,
        softmax_scale=float(softmax_scale),
        has_topk_length=int(has_topk_length),
    )
    scale = float(softmax_scale)
    T, S = num_queries, num_kv
    constants: dict[str, Any] = dict(
        indices_offset=indices.storage_offset() % POINTER_GRANULE,
        # one row (T == 1) is read at its top-k width whatever its stride (the rule of _index_storage_alias):
        # its stride addresses no other row, and a multiple of four (0 for one row of an ``expand`` view) would
        # select the 16-byte index scan, whose last quad reaches past a top-k that is not a multiple of four
        idx_stride=int(indices.stride(0)) if T > 1 else topk,
        k_rope_stride=int(k_rope.stride(0)),
        k_rope_offset=0,  # k_rope starts vector aligned (validated)
        num_queries=T,
        num_kv=S,
        topk=topk,
        has_topk_length=int(has_topk_length),
        sm_scale=scale,
        scale_log2=scale * LOG2E,
        derive_length=int(derive_length),
        # the main launches' token order: in work items (two per token, both windows) above 64 heads
        **token_order(HEAD_WINDOW_ITEMS * T if swap else T, arch, passes == 1, "rope"),
    )
    if swap:
        # the head-count builds: the call's head count, both windows of every token (the forward takes no wsel)
        constants.update(num_heads=H, wsel=HEAD_WINDOW_BOTH)
    if backward:
        # main / redo of one launch: dq_mode 0, the dQ partial unread (a placeholder of its dtype at bind time);
        # bwd_compact runs every token of the row in each pass
        constants.update(dq_mode=0, num_tokens=T)
        # bwd_delta: dout's token / head strides and the pointer's element offset (the strided delta kernel reads
        # a head-major or any other admissible view in place)
        constants.update(_dout_stride_constants(dout))
        constants.update(
            _det_constants(
                T,
                S,
                num_dst,
                program=cake_jit.PROGRAM,
                has_map=dkv_dst_map is not None,
                fold_mode=fold_mode,
                dst_row_stride=dst_row_stride,
                q_latent=q_latent,
                q_rope=q_rope,
                kv_latent=kv_latent,
                topk=topk,
            )
        )
    sm_count = _sm_count(_device_index(device)) if swap or backward else 0
    forward_stages = (swap["fwd"],) if swap else FORWARD_STAGES
    entries: dict[str, _StageEntry] = {
        stage: _stage_entry(
            stage,
            arch,
            scalars,
            grid=single_pass_grid(T, sm_count) if swap else None,
        )
        for stage in forward_stages
    }
    backward_order: tuple = ()
    pass_overrides: tuple[dict[str, int], ...] = ()
    pair_chunks: tuple[tuple[int, int], ...] = ()
    if backward:
        # every registered backward stage, in the record's order, on every call; a multi-pass backward runs the
        # compaction and the pass build of the main stage per key range in place of bwd_main
        stage_list: list = accumulate_stages(
            cake_jit.BACKWARD_STAGES, cake_jit.PROGRAM, fold_mode == FOLD_ACCUMULATE
        )
        if passes > 1:
            pass_overrides = tuple(
                dict(pass_lo=lo, pass_hi=hi, dq_mode=key_pass_dq_mode(index, passes))
                for index, (lo, hi) in enumerate(key_pass_ranges(S, passes))
            )
            main = stage_list.index("bwd_main")
            stage_list[main : main + 1] = [
                (stage, index)
                for index in range(passes)
                for stage in cake_jit.KEY_PASS_STAGES
            ]
        if swap:
            # above 64 heads: the head-count builds in place of the delta, main, redo and pass stages
            stage_list = [
                (swap.get(key[0], key[0]), key[1])
                if isinstance(key, tuple)
                else swap.get(key, key)
                for key in stage_list
            ]
        if pair:
            # the backward pair: its main kernel, then its dQ kernel, in place of the head-window main build; over more
            # than one token chunk both per chunk, in token order
            pair_chunks = pair_token_chunks(T, H, topk)
            main = stage_list.index(swap["bwd_main"])
            stage_list[main : main + 1] = (
                list(cake_jit.PAIR_STAGES)
                if len(pair_chunks) == 1
                else [
                    (stage, index)
                    for index in range(len(pair_chunks))
                    for stage in cake_jit.PAIR_STAGES
                ]
            )
        backward_order = _pack27_order(tuple(stage_list), cake_jit.PROGRAM, T, topk)
        if swap:
            # above 64 heads: the shared-grid row bound and grid where the pack builds pack
            backward_order = _shared_order(
                backward_order, cake_jit.PROGRAM, T, topk, arch
            )
        for key in backward_order:
            stage = key[0] if isinstance(key, tuple) else key
            if stage in entries:
                continue
            rule = PERSISTENT_GRIDS.get(stage)
            grid = (rule(T, S, sm_count), 1, 1) if rule is not None else None
            if stage in SLOT_SPLIT_STAGES:
                # the slot-split row bound: ceil(T * slots / 8) CTAs (bound_grid)
                grid = (bound_grid(T, topk), 1, 1)
            # the head-window main and pass builds: one CTA per work item, the generated rule over 2 T items
            stage_scalars = (
                dict(scalars, num_queries=HEAD_WINDOW_ITEMS * T)
                if stage in ITEM_GRID_STAGES
                else scalars
            )
            entries[stage] = _stage_entry(stage, arch, stage_scalars, grid=grid)
    return _Plan(
        module_name=module_name,
        arch=arch,
        stages=stages,
        num_queries=num_queries,
        num_kv=num_kv,
        topk=topk,
        softmax_scale=scale,
        backward=bool(backward),
        dkv_fp32=bool(dkv_fp32),
        has_topk_length=has_topk_length,
        accumulate_dkv=bool(accumulate),
        derive_length=bool(derive_length),
        device_index=_device_index(device),
        layout=layout,
        scalars=scalars,
        constants=constants,
        entries=entries,
        backward_order=backward_order,
        num_dst=num_dst,
        storage=storage,
        region=region,
        dq_scratch=dq_scratch,
        redo_in_output=redo_in_output,
        delta_in_output=delta_in_output,
        key_passes=passes,
        pass_overrides=pass_overrides,
        call_layout=call_layout,
        fold_mode=fold_mode,
        forward_stages=forward_stages,
        num_heads=H,
        pair=bool(pair),
        pair_chunks=pair_chunks,
    )


_INERT_OPERANDS: dict[str, dict[torch.dtype, torch.Tensor]] = {}


def _inert_operand(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """A cached zero-size tensor of ``dtype`` on ``device``: the pointer operand a stage receives for a tensor its
    scalars tell it not to touch (for example the BF16 outputs of an accumulating fold).  One made during CUDA
    graph capture is not cached (it would live in the graph's memory pool)."""
    per_device = _INERT_OPERANDS.setdefault(str(device), {})
    t = per_device.get(dtype)
    if t is None:
        t = torch.empty(0, dtype=dtype, device=device)
        if not torch.cuda.is_current_stream_capturing():
            per_device[dtype] = t
    return t


def _carve_region(plan: _Plan, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    """The tensors of the accumulator region of ``plan`` over the bytes ``flat`` (the front of ``o_lo``'s storage or
    a workspace region): ``acc`` (int32 ``[R, 576 | 512]``, absent for a fresh NoPE ``dkv``), the RoPE row-bound
    words ``bound`` (u64 ``[R, bound_stride]``, the plan's pitch), the overflow counters ``cnt64`` (u64 ``[R, 4]``)
    with their u32 view ``cnt``, the grid words ``e_lat`` / ``e_rope`` (int32 ``[R]``; NoPE ``e_lat`` only,
    ``e_rope`` aliases it), the pair counts ``row_pairs`` (u32), the redo marks and list ``redo_mark`` /
    ``redo_rows`` (int32 ``[R]``) and the key norms ``knorm`` (FP32 ``[S]``) -- the last three when the region holds
    them (else :func:`_carve_moved` places them)."""
    R, S, region = plan.num_dst, plan.num_kv, plan.region
    parts = 2 if plan.program == cake_jit.PROGRAM else 1
    carve = _Carver(flat)
    t: dict[str, torch.Tensor] = {}
    if "acc" in region:
        t["acc"] = carve(
            region, "acc", torch.int32, (R, accumulator_columns(plan.program))
        )
    if "bound" in region:
        words = plan.constants["bound_stride"]
        t["bound"] = carve(region, "bound", torch.uint64, (R, words))
    t["cnt64"] = carve(
        region, "counters", torch.uint64, (R, COUNTER_BYTES_PER_ROW // 8)
    )
    t["cnt"] = carve(region, "counters", torch.uint32, (R, COUNTER_BYTES_PER_ROW // 4))
    grids = carve(region, "grids", torch.int32, (parts, R))
    t["e_lat"] = grids[0]
    t["e_rope"] = grids[parts - 1]
    t["row_pairs"] = carve(region, "row_pairs", torch.uint32, (R,))
    if "redo_mark" in region:
        t["redo_mark"] = carve(region, "redo_mark", torch.int32, (R,))
        t["redo_rows"] = carve(region, "redo_rows", torch.int32, (R,))
    if "knorm" in region:
        t["knorm"] = carve(region, "knorm", torch.float32, (S,))
    return t


def _carve_moved(plan: _Plan, t: dict[str, torch.Tensor]) -> None:
    """Place the scratch the plan keeps in dead output storage: ``qstat`` and ``knorm`` at the front of dQ
    (``dq_latent``; :func:`dq_scratch_layout`) and the redo marks and list -- with ``delta`` when the plan keeps it
    there -- at the front of the fresh dK/dV output (``dkv_latent`` or ``dkv_latent_fp32``;
    :func:`output_scratch_layout`).  Called once the outputs are bound."""
    if not plan.backward:
        return
    if plan.dq_scratch:
        dq = t["dq_latent"].view(-1).view(torch.uint8)
        layout = dq_scratch_layout(plan.num_queries, plan.num_kv, plan.num_heads)
        assert layout is not None and dq.data_ptr() % 16 == 0
        carve = _Carver(dq)
        t["qstat"] = carve(
            layout, "qstat", torch.float32, (plan.num_queries, QSTAT_WORDS)
        )
        t["knorm"] = carve(layout, "knorm", torch.float32, (plan.num_kv,))
    if plan.redo_in_output:
        out = t["dkv_latent_fp32"] if plan.dkv_fp32 else t["dkv_latent"]
        flat = out.view(-1).view(torch.uint8)
        assert flat.data_ptr() % 16 == 0
        R = plan.num_dst
        layout = output_scratch_layout(
            plan.num_queries, R, delta=plan.delta_in_output, num_heads=plan.num_heads
        )
        carve = _Carver(flat)
        t["redo_mark"] = carve(layout, "redo_mark", torch.int32, (R,))
        t["redo_rows"] = carve(layout, "redo_rows", torch.int32, (R,))
        if plan.delta_in_output:
            t["delta"] = carve(
                layout, "delta", torch.float32, (plan.num_queries, plan.num_heads)
            )


def _region_bytes(
    plan: _Plan,
    o_lo: Optional[torch.Tensor],
    workspace: torch.Tensor,
    layout: dict,
    device: torch.device,
) -> torch.Tensor:
    """The bytes of the accumulator region of one backward: the front of ``o_lo``'s storage when the plan carves it
    and ``o_lo`` starts 16-byte aligned, else the workspace's ``region`` (a prepared runner), else one allocation
    (an eager call).  Never zeroed here: the stages after ``bwd_delta`` (the only reader of ``o_lo``) zero what
    they read."""
    if plan.storage == "o_lo" and o_lo is not None and o_lo.data_ptr() % 16 == 0:
        return _o_lo_bytes(o_lo)[: plan.region["total"]]
    if "region" in layout:
        offset, nbytes = layout["region"]
        return workspace[offset : offset + nbytes]
    return _alloc((plan.region["total"],), torch.uint8, device)


def _scratch(
    plan: _Plan,
    flat: torch.Tensor,
    o_lo: Optional[torch.Tensor],
    *,
    layout: Optional[dict] = None,
) -> dict[str, torch.Tensor]:
    """The backward scratch of ``plan``: ``det_globals``, ``delta`` (unless it lives in the fresh dK/dV output),
    ``qstat`` (unless it lives in dQ) and the key-range-pass scratch of a multi-pass plan from the workspace ``flat`` (laid out as ``layout``, ``plan.layout`` by
    default) and the accumulator region (:func:`_region_bytes`: the workspace's ``region`` when ``layout`` holds
    one and ``o_lo`` is not carved, else one allocation).  :func:`_carve_moved` places the rest once the outputs
    are bound."""
    T = plan.num_queries
    layout = plan.layout if layout is None else layout
    carve = _Carver(flat)
    t: dict[str, torch.Tensor] = dict(
        det_globals=carve(layout, "globals", torch.uint32, (GLOBAL_WORDS,)),
    )
    if "delta" in layout:
        t["delta"] = carve(layout, "delta", torch.float32, (T, plan.num_heads))
    if "qstat" in layout:
        t["qstat"] = carve(layout, "qstat", torch.float32, (T, QSTAT_WORDS))
    if "dsink_partial" in layout:
        t["dsink_partial"] = carve(
            layout,
            "dsink_partial",
            torch.float32,
            (nope_dsink_partial_rows(T), NUM_HEADS),
        )
        t["dsink_ticket"] = carve(layout, "dsink_ticket", torch.int32, (1,))
    if "dq_partial" in layout:
        # one block per work item: two per token (both windows) above 64 heads
        items = HEAD_WINDOW_ITEMS if plan.num_heads != NUM_HEADS else 1
        t["dq_partial"] = carve(
            layout,
            "dq_partial",
            torch.float32,
            (items * T, dq_partial_bytes(plan.program) // 4),
        )
        t["key_scratch"] = carve(layout, "key_scratch", torch.int32, (T, plan.topk))
        t["pass_counts"] = carve(layout, "pass_counts", torch.int32, (T,))
    if "ds" in layout:
        # the backward pair's dS over the tokens of its largest chunk: each chunk's main kernel writes every slot of
        # the tiles that chunk's dQ kernel reads
        Tc = max(hi - lo for lo, hi in plan.pair_chunks)
        t["ds"] = carve(layout, "ds", torch.bfloat16, (Tc, plan.num_heads, plan.topk))
    region = _region_bytes(plan, o_lo, flat, layout, flat.device)
    t.update(_carve_region(plan, region))
    return t


def _bound_values(plan: _Plan, t: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Launch values of ``plan`` over the tensors ``t`` (the kernels' own argument names).

    The integer accumulator reaches the stages as ``dkv_acc`` / ``dkr_acc`` (the same natural rows, rope columns
    from ``dkr_col0``); the row bounds ``bound`` are the RoPE region's dense words (NoPE: the accumulator's rows as
    u64 words); the caller's FP32 ``dkv_acc`` reaches the fold as ``dst_packed``; the redo reads its flagged-row
    count from the global words (``redo_count``).  Every pointer a stage's scalars tell it not to touch is a
    zero-size placeholder of its dtype."""
    indices, _ = _pointer_operand(t["indices"])
    # a forward launch binds no backward scratch
    backward = plan.backward and "det_globals" in t
    if backward:
        _carve_moved(plan, t)
    values: dict[str, Any] = dict(plan.constants)
    values.update(t, indices=indices)
    if not backward:
        return values
    device = t["indices"].device
    f32 = _inert_operand(device, torch.float32)
    bf16 = _inert_operand(device, torch.bfloat16)
    # the destination-row map of the bound, main and fold stages: the caller's map, else a never-dereferenced
    # int32 placeholder (dkv_has_map = has_dst_map = 0)
    dst_map = t["dkv_dst_map"] if t.get("dkv_dst_map") is not None else t["topk_length"]
    acc = t["acc"] if "acc" in t else t["dkv"].view(torch.int32)
    bound = t["bound"] if "bound" in t else acc.view(torch.int64).view(torch.uint64)
    values.update(
        dkv_dst_map=dst_map,
        dkv_acc=acc,
        dkr_acc=acc,
        bound=bound,
        redo_count=t["det_globals"].view(torch.int32)[REDO_WORD : REDO_WORD + 1],
        dst_packed=t["dkv_acc"] if plan.accumulate_dkv else f32,
        dst_latent=t.get("dkv_latent", bf16),
        dst_rope=t.get("dk_rope", bf16),
        dst_latent_f32=t.get("dkv_latent_fp32", f32),
        dst_rope_f32=t.get("dk_rope_fp32", f32),
        # the dQ partial of a multi-pass plan (the one-launch stages, dq_mode 0, never read it)
        dq_partial=t.get("dq_partial", f32),
    )
    if plan.pair:
        # the backward pair: its main kernel reads q_latent and dout through two tensor maps each and stores dS
        # into the scratch its dQ kernel reads
        values.update(
            q_k=t["q_latent"],
            q_mn=t["q_latent"],
            do_k=t["dout"],
            do_mn=t["dout"],
            ds_out=t["ds"],
            ds_in=t["ds"],
        )
    return values


def _pass_values(
    plan: _Plan, stage: str, index: int, values: dict[str, Any]
) -> dict[str, Any]:
    """The launch values of pass ``index`` of ``stage`` (``bwd_compact`` / ``bwd_main_pass``, the NoPE program's
    ``nope_`` forms): the key range of the pass for the compaction (over the caller's indices and lengths); the
    compacted keys for the main stage (``indices = key_scratch`` with row stride ``topk``, ``topk_length =
    pass_counts``) and the pass's ``dq_mode``."""
    override = plan.pass_overrides[index]
    if stage.removeprefix(cake_jit.STAGE_PREFIX[plan.program]) == "bwd_compact":
        return dict(values, pass_lo=override["pass_lo"], pass_hi=override["pass_hi"])
    return dict(
        values,
        indices=values["key_scratch"],
        idx_stride=plan.topk,
        indices_offset=0,
        topk_length=values["pass_counts"],
        has_topk_length=1,
        dq_mode=override["dq_mode"],
    )


def _pair_chunk_values(
    plan: _Plan, stage: str, index: int, values: dict[str, Any]
) -> dict[str, Any]:
    """The launch values of ``stage`` (``bwd_pair_main`` / ``bwd_pair_dq``) over token chunk ``index`` of the pair
    (:func:`pair_token_chunks`): ``num_queries`` the chunk's tokens; the rows of the chunk of every per-token operand
    (``q_latent`` and ``dout`` through the main kernel's tensor maps, ``q_rope``, ``lse``, ``delta``, the lengths,
    dQ, and the indices as the vector-aligned view of :func:`_pointer_operand` with their element offset); the
    chunk's first rows of ``ds``.  The keys, the accumulator, its grids and its counters are the backward's."""
    lo, hi = plan.pair_chunks[index]
    rows = slice(lo, hi)
    whole = values["indices"]
    indices, offset = _pointer_operand(
        whole.as_strided(
            whole.shape,
            whole.stride(),
            whole.storage_offset() + int(values["indices_offset"]),
        )[rows]
    )
    chunk = dict(
        values,
        num_queries=hi - lo,
        indices=indices,
        indices_offset=offset,
        q_rope=values["q_rope"][rows],
        topk_length=values["topk_length"][rows],
    )
    ds = values["ds_out"][: hi - lo]
    if stage == "bwd_pair_main":
        q, do = values["q_k"][rows], values["do_k"][rows]
        chunk.update(
            q_k=q,
            q_mn=q,
            do_k=do,
            do_mn=do,
            lse=values["lse"][rows],
            delta=values["delta"][rows],
            ds_out=ds,
        )
    else:
        chunk.update(
            ds_in=ds,
            dq_latent=values["dq_latent"][rows],
            dq_rope=values["dq_rope"][rows],
        )
    return chunk


def _stage_values(
    plan: _Plan, key: Any, values: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """``(stage, launch values)`` of the launch ``key`` of ``plan``: a stage name, ``(stage, pass index)``, or
    ``(stage, chunk index)`` for a pair stage over more than one token chunk."""
    if isinstance(key, tuple):
        stage, index = key
        if stage in cake_jit.PAIR_STAGES:
            return stage, _pair_chunk_values(plan, stage, index, values)
        return stage, _pass_values(plan, stage, index, values)
    if key in BOUND_SCALE_STAGES and values["sm_scale"] < 0:
        return key, {**values, "sm_scale": -values["sm_scale"]}
    return key, values


def _launch_grid(plan: _Plan, key: Any, stage: str) -> tuple[int, int, int]:
    """The grid of the launch ``key`` of ``stage``: the stage entry's, or for a pair stage over a token chunk the
    generated rule over the chunk's tokens (the dQ kernel: its ``2 Tc`` items)."""
    if isinstance(key, tuple) and stage in cake_jit.PAIR_STAGES:
        lo, hi = plan.pair_chunks[key[1]]
        items = (HEAD_WINDOW_ITEMS if stage in ITEM_GRID_STAGES else 1) * (hi - lo)
        return cake_launch.GRID[stage](items, plan.num_kv, plan.topk, plan.num_dst)
    return plan.entries[stage].grid


def _launches(plan: _Plan, values: dict[str, Any]) -> dict[Any, _Launch]:
    """The launches of ``plan`` over ``values``, keyed as ``plan.launch_keys()`` (a stage name, or
    ``(stage, pass index)`` for the launches of a key-range pass, ``(stage, chunk index)`` for the pair's)."""
    launches: dict[Any, _Launch] = {}
    for key in plan.launch_keys():
        stage, stage_values = _stage_values(plan, key, values)
        e = plan.entries[stage]
        grid = _launch_grid(plan, key, stage)
        launches[key] = _Launch(stage, e.launcher, e.run, stage_values, grid)
    return launches


def _dkv_outputs(
    plan: _Plan,
    dkv_latent: Optional[torch.Tensor],
    dk_rope: Optional[torch.Tensor],
    fresh: Callable[..., torch.Tensor],
) -> dict[str, torch.Tensor]:
    """The dK/dV output tensors of a backward binding: none when the fold adds into ``dkv_acc``; the fresh BF16 or
    FP32 rows otherwise (the fold writes every row, so they are not zero-filled)."""
    S = plan.num_kv
    if plan.accumulate_dkv:
        return {}
    if plan.dkv_fp32:
        return dict(
            dkv_latent_fp32=dkv_latent
            if dkv_latent is not None
            else fresh((S, D_LATENT), torch.float32),
            dk_rope_fp32=dk_rope
            if dk_rope is not None
            else fresh((S, D_ROPE), torch.float32),
        )
    return dict(
        dkv_latent=dkv_latent
        if dkv_latent is not None
        else fresh((S, D_LATENT), torch.bfloat16),
        dk_rope=dk_rope if dk_rope is not None else fresh((S, D_ROPE), torch.bfloat16),
    )


def _dkv_results(
    plan: _Plan, t: dict[str, torch.Tensor]
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if plan.accumulate_dkv:
        return None, None
    if plan.dkv_fp32:
        return t["dkv_latent_fp32"], t["dk_rope_fp32"]
    return t["dkv_latent"], t["dk_rope"]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class DSATrainRunner:
    """The prepared forward / backward launches of one tensor binding.

    ``forward()`` writes ``out``, ``lse`` and ``o_lo``; ``backward()`` writes
    ``dq_latent``, ``dq_rope`` and ``dkv_latent`` / ``dk_rope`` (BF16, or
    natural-layout FP32 when prepared with ``dkv_fp32=True``) -- or, prepared
    with ``dkv_acc``, adds the dK/dV gradients into that buffer and returns
    ``None`` for both (``accumulate_dkv``); ``step()`` runs both.  No launch
    allocates or synchronizes; capture into a CUDA graph belongs to the caller.
    Prepare a new runner when a shape, dtype or tensor binding changes; values
    may change freely.

    ``launches`` is keyed by stage name (``(stage, pass index)`` for the
    launches of a key-range pass, ``(stage, chunk index)`` for those of the
    backward pair over more than one token chunk) and ``backward_order`` lists
    the backward launches in order (every registered backward stage, see
    ``cake_jit.BACKWARD_STAGES``; with ``key_passes > 1`` the compaction and
    the pass build of the main stage per pass in place of ``bwd_main``).
    ``storage`` tells where the integer
    accumulator region lives: ``"o_lo"`` (prepared with ``o_lo_scratch=True``
    and the region fits: the backward consumes ``o_lo``, so every
    ``backward()`` must follow its own ``forward()``) or ``"workspace"``.
    """

    module_name: str
    num_queries: int
    num_kv: int
    topk: int
    softmax_scale: float
    tensors: dict[str, torch.Tensor] = field(repr=False)
    launches: dict[str, _Launch] = field(repr=False)
    stages: tuple[str, ...]
    dkv_fp32: bool
    has_topk_length: bool  # False: ``tensors["topk_length"]`` is the workspace vector filled with ``topk``
    device_index: int
    # The flat workspace the scratch regions of ``tensors`` are carved from, and their byte layout.
    workspace: torch.Tensor = field(repr=False)
    layout: dict = field(repr=False)
    # Key-range passes of the backward (:func:`plan_key_passes`; 1: the main stage runs once over all keys).
    key_passes: int = 1
    backward_order: tuple = ()
    # True when the dK/dV gradients are added into the caller's packed FP32 rows (``tensors["dkv_acc"]``).
    accumulate_dkv: bool = False
    # Accepted for parity with the non-deterministic package; the accumulation has one form here.
    dkv_direct: bool = False
    # The program's forward launch key(s) (``("fwd",)``; ``("nope_fwd",)`` on the NoPE runner).
    forward_stages: tuple[str, ...] = FORWARD_STAGES
    # Destination rows of the integer accumulator and where its region lives (``"o_lo"`` / ``"workspace"``).
    num_dst: int = 0
    storage: str = "workspace"
    # Host flag of an ``"o_lo"`` runner: ``o_lo`` holds the residual of the last ``forward()``.
    o_lo_fresh: bool = field(default=False, repr=False)
    # The binding's query head count ``H`` (``SUPPORTED_HEADS``); above 64 heads ``forward_stages`` is
    # ``("fwd_h128",)`` and the backward launches the head-count builds and, while ``T * topk < 2 ** 26``, the
    # shared-grid row bound and grid (see "Query heads" above).
    num_heads: int = NUM_HEADS

    @property
    def out(self) -> torch.Tensor:
        return self.tensors["out"]

    @property
    def lse(self) -> torch.Tensor:
        return self.tensors["lse"]

    @property
    def o_lo(self) -> torch.Tensor:
        return self.tensors["o_lo"]

    @property
    def has_backward(self) -> bool:
        return bool(self.backward_order)

    def _run(self, keys: tuple) -> None:
        launches = self.launches
        with _ffi_stream_context(self.device_index):
            for key in keys:
                launches[key]()

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._run(self.forward_stages)
        self.o_lo_fresh = True
        t = self.tensors
        return t["out"], t["lse"], t["o_lo"]

    def _consume_o_lo(self) -> None:
        if self.storage != "o_lo":
            return
        if not self.o_lo_fresh and not torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "this runner's backward uses the storage of o_lo as scratch: run forward() before every "
                "backward() (or prepare it with o_lo_scratch=False)"
            )
        self.o_lo_fresh = False

    def backward(self):
        if not self.has_backward:
            raise NotImplementedError(
                "this runner was prepared without the backward (pass dout / backward=True)"
            )
        self._consume_o_lo()
        t = self.tensors
        self._run(self.backward_order)
        if self.accumulate_dkv:
            # the gradients were added into the caller's dkv_acc rows: no dK/dV output tensors
            return t["dq_latent"], t["dq_rope"], None, None
        if self.dkv_fp32:
            return t["dq_latent"], t["dq_rope"], t["dkv_latent_fp32"], t["dk_rope_fp32"]
        return t["dq_latent"], t["dq_rope"], t["dkv_latent"], t["dk_rope"]

    def step(self):
        self.forward()
        return self.backward()

    __call__ = step


def _workspace_flat(
    plan: _Plan,
    workspace_buffer: Optional[torch.Tensor],
    o_lo: Optional[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    """The flat workspace of a prepared runner and its layout: ``plan.layout``, widened by the accumulator region
    when the plan carves ``o_lo`` but the bound ``o_lo`` does not start 16-byte aligned."""
    layout = plan.layout
    if (
        plan.backward
        and plan.storage == "o_lo"
        and (o_lo is None or o_lo.data_ptr() % 16)
    ):
        layout = dict(
            _layout_of(
                [(name, nbytes) for name, (_, nbytes) in _layout_items(layout)]
                + [("region", plan.region["total"])]
            )
        )
    if workspace_buffer is None:
        workspace_buffer = _alloc(layout["total"], torch.uint8, device)
    flat = workspace_buffer.view(-1).view(torch.uint8)
    if flat.data_ptr() % TMA_ADDRESS_ALIGN:
        # the regions sit at WORKSPACE_ALIGN offsets from this base and are read in 16-byte vectors / TMA tiles
        raise ValueError(
            f"workspace_buffer must start at a {TMA_ADDRESS_ALIGN}-byte-aligned address, "
            f"got {flat.data_ptr() % TMA_ADDRESS_ALIGN} bytes past an aligned address"
        )
    if flat.numel() < layout["total"]:
        raise ValueError(
            f"workspace_buffer needs {layout['total']} bytes, got {flat.numel()}"
        )
    return flat, layout


def _layout_items(layout: dict) -> list[tuple[str, tuple[int, int]]]:
    """The ``(name, (offset, size))`` regions of a layout in offset order (without ``"total"``)."""
    return sorted(
        ((k, v) for k, v in layout.items() if k != "total"), key=lambda kv: kv[1][0]
    )


def prepare_dsa_train(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    dout: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    o_lo: Optional[torch.Tensor] = None,
    dq_latent: Optional[torch.Tensor] = None,
    dq_rope: Optional[torch.Tensor] = None,
    dkv_latent: Optional[torch.Tensor] = None,
    dk_rope: Optional[torch.Tensor] = None,
    dkv_fp32: bool = False,
    backward: Optional[bool] = None,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    derive_topk_length: bool = False,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    o_lo_scratch: bool = False,
    backend: str = "cake",
) -> DSATrainRunner:
    """Validate one binding and prepare its launches.

    ``backward`` defaults to ``dout is not None``.  Missing outputs and the
    workspace are allocated here (the only allocations of a prepared runner).
    Pass ``workspace_buffer`` of :func:`dsa_train_workspace_size` bytes (with
    the same ``num_dst`` / ``o_lo_scratch``, 16-byte-aligned start) to reuse
    storage across steps; a given ``dkv_latent`` / ``dk_rope`` must start at a
    16-byte (FP32) or 8-byte (BF16) aligned address (the fold's store vectors).
    ``dkv_fp32=True`` makes ``backward()`` return natural-layout FP32 dK/dV
    gradients.  ``dkv_acc`` (FP32 ``[S_dst, >= 576]``, see
    :func:`_check_dkv_acc`) makes ``backward()`` ADD the dK/dV gradients into it
    -- latent columns ``0:512``, rope columns ``512:576`` of row
    ``dkv_dst_map[s]`` (optional int32 ``[S]``; identity by default; repeated
    rows combine exactly, as integers, before the one FP32 addition per
    element) -- and return ``None`` for ``dkv_latent`` / ``dk_rope``; the
    caller owns zeroing; elements that receive no contribution keep their bits.
    It excludes ``dkv_fp32``.  ``check_dst_map=True`` (default ``False``)
    validates the values of ``dkv_dst_map`` (every destination row in ``[0,
    S_dst)``) while the binding is prepared, at the cost of one device
    synchronization; the kernels do not range-check the map.

    ``o_lo_scratch=True`` lets the backward use the storage of ``o_lo`` for its
    integer accumulator region when the region fits (:func:`carve_fits`): the
    workspace then holds no region, and ``o_lo`` no longer holds the forward's
    residual after a backward, so every ``backward()`` must follow a
    ``forward()`` (a second ``backward()`` raises outside CUDA graph capture; a
    captured backward replayed without a forward replay in between is not
    supported).  The default ``False`` keeps the region in the workspace.

    ``key_passes`` and ``num_segments`` select the key-range passes of the
    backward (:func:`plan_key_passes`: the non-deterministic package's policy
    for a row of one token chunk, ``key_passes`` overriding it); the dK/dV bits
    do not depend on them, and dQ is summed through an FP32 partial between
    passes.  ``dkv_direct`` is accepted for parity with that package and
    validated as there; the accumulation has one form here.

    Row lengths: with ``topk_length`` the kernels use the caller's lengths.
    Without it the forward kernel derives them itself (last valid slot + 1 per
    row) into the binding's own ``[T]`` vector while it runs and skips the
    trailing invalid key blocks (they hold only invalid slots); the backward
    stages of such a binding treat every slot as potentially valid.
    ``derive_topk_length=True`` makes the forward derive the lengths into the
    caller's ``topk_length`` tensor instead (its contents are ignored on
    entry), so a training step can hand them to its backward.
    """
    if backend != "cake":
        raise ValueError("DSA sparse-attention training supports backend='cake'")
    if backward is None:
        backward = dout is not None
    outputs = dict(
        out=out,
        lse=lse,
        o_lo=o_lo,
        dq_latent=dq_latent,
        dq_rope=dq_rope,
        dkv_latent=dkv_latent,
        dk_rope=dk_rope,
    )
    plan = _plan(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length=topk_length,
        dout=dout,
        softmax_scale=softmax_scale,
        outputs=outputs,
        dkv_fp32=dkv_fp32,
        backward=backward,
        key_passes=key_passes,
        dkv_acc=dkv_acc,
        dkv_dst_map=dkv_dst_map,
        num_segments=num_segments,
        derive_topk_length=derive_topk_length,
        dkv_direct=dkv_direct,
        check_dst_map=check_dst_map,
        o_lo_scratch=o_lo_scratch,
    )
    device = q_latent.device
    num_queries, H = plan.num_queries, plan.num_heads

    def fresh(shape, dtype):
        return _alloc(shape, dtype, device)

    if o_lo is None:
        o_lo = fresh((num_queries, H, D_LATENT), torch.bfloat16)
    flat, layout = _workspace_flat(plan, workspace_buffer, o_lo, device)
    t: dict[str, torch.Tensor] = dict(
        q_latent=q_latent,
        q_rope=q_rope,
        kv_latent=kv_latent,
        k_rope=k_rope,
        indices=indices,
    )
    if topk_length is None:
        # the forward derives the row lengths into this vector while it runs; nothing reads them back (the
        # backward of a binding without caller lengths keeps the full-row semantics), the fill is the full row
        topk_length = _carve(flat, layout, "topk_length", torch.int32, (num_queries,))
        topk_length.fill_(plan.topk)
    t["topk_length"] = topk_length
    t["out"] = (
        out if out is not None else fresh((num_queries, H, D_LATENT), torch.bfloat16)
    )
    t["lse"] = lse if lse is not None else fresh((num_queries, H), torch.float32)
    t["o_lo"] = o_lo
    if backward:
        t["dout"] = dout
        t.update(_scratch(plan, flat, o_lo, layout=layout))
        t["dq_latent"] = (
            dq_latent
            if dq_latent is not None
            else fresh((num_queries, H, D_LATENT), torch.bfloat16)
        )
        t["dq_rope"] = (
            dq_rope
            if dq_rope is not None
            else fresh((num_queries, H, D_ROPE), torch.bfloat16)
        )
        if plan.accumulate_dkv:
            t["dkv_acc"], _row_stride = _check_dkv_acc(
                dkv_acc, dkv_dst_map, plan.num_kv
            )
            if dkv_dst_map is not None:
                t["dkv_dst_map"] = dkv_dst_map
        t.update(_dkv_outputs(plan, dkv_latent, dk_rope, fresh))
    values = _bound_values(plan, t)
    return DSATrainRunner(
        module_name=plan.module_name,
        num_queries=num_queries,
        num_kv=plan.num_kv,
        topk=plan.topk,
        softmax_scale=plan.softmax_scale,
        tensors=t,
        launches=_launches(plan, values),
        stages=plan.stages,
        dkv_fp32=plan.dkv_fp32,
        has_topk_length=plan.has_topk_length,
        device_index=plan.device_index,
        workspace=flat,
        layout=layout,
        key_passes=plan.key_passes,
        backward_order=plan.backward_order,
        accumulate_dkv=plan.accumulate_dkv,
        forward_stages=plan.forward_stages,
        num_dst=plan.num_dst,
        storage=_bound_storage(plan, o_lo),
        num_heads=H,
    )


def _bound_storage(plan: _Plan, o_lo: Optional[torch.Tensor]) -> str:
    """Where the region of a binding of ``plan`` over ``o_lo`` lives (:func:`_region_bytes`)."""
    if plan.storage == "o_lo" and o_lo is not None and o_lo.data_ptr() % 16 == 0:
        return "o_lo"
    return "workspace"


# ---------------------------------------------------------------------------
# Eager entry points: a bounded cache of plans, bound to the tensors of every call
# ---------------------------------------------------------------------------

# Plans the eager entry points remember, keyed by the input geometry (see
# :func:`_geometry`) and the call options.  A remembered plan owns no
# problem-sized storage: only the full-length ``topk_length`` vector it
# materializes when the caller passes none (4 bytes per query row).  Outputs
# and the backward scratch come from the caching allocator per call (or from
# the consumed ``o_lo``), so a call never shares storage with another call
# that is still in flight.  The cache keeps ``BINDING_CACHE_DEFAULT_CAPACITY``
# entries unless ``BINDING_CACHE.configure(capacity=...)`` resizes it.
BINDING_CACHE_DEFAULT_CAPACITY = 64


def _binding_cache_capacity(capacity: Optional[int]) -> int:
    """``capacity`` as a positive integer; ``None`` is :data:`BINDING_CACHE_DEFAULT_CAPACITY`."""
    if capacity is None:
        return BINDING_CACHE_DEFAULT_CAPACITY
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise ValueError(
            f"binding cache capacity must be a positive integer, got {capacity!r}"
        )
    return capacity


def forward_binding_key(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
    derive_topk_length: bool = False,
) -> tuple:
    """Cache key of a forward plan: the :func:`_geometry` of every input (``None`` for
    an absent ``topk_length``), the scale and whether the forward derives the lengths
    into the caller's tensor.  Data pointers are not part of it."""
    return (
        "fwd",
        _geometry(q_latent),
        _geometry(q_rope),
        _geometry(kv_latent),
        _geometry(k_rope),
        _geometry(indices),
        _geometry(topk_length),
        float(softmax_scale),
        bool(derive_topk_length),
    )


def backward_binding_key(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    o_lo: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
    dkv_fp32: bool,
    key_passes: Optional[int] = None,
    num_segments: int = 1,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    dkv_direct: Optional[bool] = None,
    o_lo_scratch: bool = False,
) -> tuple:
    """Cache key of a backward plan: the forward key's inputs plus the saved forward
    outputs, ``dout``, the ``dkv_fp32`` option, the geometry of the packed accumulator /
    destination map (``None`` when absent; their row count and stride are baked into
    the plan), whether the call consumes ``o_lo`` and what selects the key-range passes
    (``key_passes``; whether ``num_segments`` exceeds 1).  ``dkv_direct`` does not change
    the plan and is not part of the key."""
    del dkv_direct
    return (
        "bwd",
        _geometry(q_latent),
        _geometry(q_rope),
        _geometry(kv_latent),
        _geometry(k_rope),
        _geometry(indices),
        _geometry(out),
        _geometry(o_lo),
        _geometry(lse),
        _geometry(dout),
        _geometry(topk_length),
        float(softmax_scale),
        bool(dkv_fp32),
        _geometry(dkv_acc),
        _geometry(dkv_dst_map),
        bool(o_lo_scratch),
        None if key_passes is None else int(key_passes),
        int(num_segments) > 1,
    )


class _Binding:
    """A remembered plan plus the one value it owns (the materialized ``topk_length``)."""

    __slots__ = ("plan", "topk_length")

    def __init__(self, plan: _Plan, topk_length: Optional[torch.Tensor]):
        self.plan = plan
        self.topk_length = topk_length

    def _run(self, values: dict[str, Any], keys: tuple) -> None:
        plan = self.plan
        with _ffi_stream_context(plan.device_index):
            for key in keys:
                stage, stage_values = _stage_values(plan, key, values)
                e = plan.entries[stage]
                e.launcher(e.run, stage_values, _launch_grid(plan, key, stage))

    def forward(
        self,
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length,
        into: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ):
        """``(out, lse, o_lo)``: fresh tensors, or the ``into`` triple the forward writes again (the replay of a
        consumed ``o_lo``, see :class:`CakeDSASparseAttentionDetFunction`)."""
        T, H, device = self.plan.num_queries, self.plan.num_heads, q_latent.device
        if into is None:
            out = _alloc((T, H, D_LATENT), torch.bfloat16, device)
            lse = _alloc((T, H), torch.float32, device)
            o_lo = _alloc((T, H, D_LATENT), torch.bfloat16, device)
        else:
            out, lse, o_lo = into
        t = dict(
            q_latent=q_latent,
            q_rope=q_rope,
            kv_latent=kv_latent,
            k_rope=k_rope,
            indices=indices,
            topk_length=topk_length if topk_length is not None else self.topk_length,
            out=out,
            lse=lse,
            o_lo=o_lo,
        )
        self._run(_bound_values(self.plan, t), self.plan.forward_stages)
        return out, lse, o_lo

    def backward(
        self,
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        out,
        o_lo,
        lse,
        dout,
        topk_length,
        dkv_acc=None,
        dkv_dst_map=None,
        check_dst_map=False,
    ):
        plan = self.plan
        T, H, device = plan.num_queries, plan.num_heads, q_latent.device

        def fresh(shape, dtype):
            return _alloc(shape, dtype, device)

        t = dict(
            q_latent=q_latent,
            q_rope=q_rope,
            kv_latent=kv_latent,
            k_rope=k_rope,
            indices=indices,
            topk_length=topk_length if topk_length is not None else self.topk_length,
            out=out,
            lse=lse,
            o_lo=o_lo,
            dout=dout,
            dq_latent=fresh((T, H, D_LATENT), torch.bfloat16),
            dq_rope=fresh((T, H, D_ROPE), torch.bfloat16),
        )
        # One per-call allocation of the per-call layout (delta, the global words, qstat unless it lives in dQ and,
        # unless the plan carves o_lo, the accumulator region); nothing is filled here: the stages zero what they
        # read.
        flat = _alloc((plan.call_layout["total"],), torch.uint8, device)
        t.update(_scratch(plan, flat, o_lo, layout=plan.call_layout))
        if plan.accumulate_dkv:
            if dkv_acc is None:
                raise RuntimeError(
                    "this binding accumulates the dK/dV gradients into dkv_acc and the call provides none"
                )
            # the same key implies the validated shape / stride / dtype; the flat alias is rebuilt per call (and
            # the map's values are checked per call when the caller asks for it)
            t["dkv_acc"], _row_stride = _check_dkv_acc(
                dkv_acc, dkv_dst_map, plan.num_kv, check_dst_map=check_dst_map
            )
            if dkv_dst_map is not None:
                t["dkv_dst_map"] = dkv_dst_map
        t.update(_dkv_outputs(plan, None, None, fresh))
        self._run(_bound_values(plan, t), plan.backward_order)
        return (t["dq_latent"], t["dq_rope"]) + _dkv_results(plan, t)


class _BindingCache:
    """Bounded, lock-protected LRU of :class:`_Binding` by call key.

    ``capacity`` (``None`` = :data:`BINDING_CACHE_DEFAULT_CAPACITY`, 64) bounds the entries; :meth:`configure`
    changes it on a live cache.
    """

    def __init__(self, capacity: Optional[int] = None):
        self.capacity = _binding_cache_capacity(capacity)
        self._lock = threading.Lock()
        self._entries: "OrderedDict[tuple, _Binding]" = OrderedDict()

    def configure(self, *, capacity: Optional[int] = None) -> None:
        """Set the capacity (``None`` = :data:`BINDING_CACHE_DEFAULT_CAPACITY`); entries beyond it are evicted,
        least recently used first."""
        with self._lock:
            self.capacity = _binding_cache_capacity(capacity)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)

    def get(self, key: tuple) -> Optional[_Binding]:
        with self._lock:
            binding = self._entries.get(key)
            if binding is not None:
                self._entries.move_to_end(key)
            return binding

    def put(self, key: tuple, binding: _Binding) -> None:
        with self._lock:
            self._entries[key] = binding
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


BINDING_CACHE = _BindingCache()


_BindingT = TypeVar("_BindingT", bound="_Binding")


@overload
def _binding(key: tuple, make_plan: Callable[[], _Plan]) -> _Binding: ...


@overload
def _binding(
    key: tuple, make_plan: Callable[[], _Plan], binding_cls: type[_BindingT]
) -> _BindingT: ...


def _binding(key, make_plan, binding_cls=_Binding):
    """The cached binding of ``key``, planned on a miss (a ``binding_cls`` instance: :class:`_Binding`, or
    :class:`_NopeBinding` for the NoPE entries; the overloads give the call site that class).

    During CUDA-graph capture the plan is built privately and neither read from
    nor stored in the cache: its ``topk_length`` vector would live in the graph's
    memory pool, and a replay must not share storage with eager calls.
    """
    capturing = torch.cuda.is_current_stream_capturing()
    binding = None if capturing else BINDING_CACHE.get(key)
    if binding is None:
        plan = make_plan()
        topk_length = None
        if not plan.has_topk_length:
            # Everything a cached entry materializes is a function of the key and the
            # call options alone, never of tensor contents: this vector holds ``topk``
            # (a shape) in every row, so calls with other index / activation contents
            # of the same geometry share it.  The forward kernel overwrites it with
            # the lengths it derives (``derive_length``); nothing reads them back --
            # the backward of a binding without caller lengths keeps the full-row
            # semantics -- so concurrent calls may share the vector.
            topk_length = _alloc(
                (plan.num_queries,),
                torch.int32,
                torch.device("cuda", plan.device_index),
            )
            topk_length.fill_(plan.topk)
        binding = binding_cls(plan, topk_length)
        if not capturing:
            BINDING_CACHE.put(key, binding)
    return binding


def _no_query_rows(q_latent: torch.Tensor) -> bool:
    return q_latent.ndim >= 1 and int(q_latent.shape[0]) == 0


def _empty_forward(
    q_latent, q_rope, kv_latent, k_rope, indices, topk_length
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(out, lse, o_lo)`` of a call without query rows: validated, empty, neither bound nor launched (a CUDA call
    over more than 64 heads checks the architecture rule, :func:`_check_empty_heads`)."""
    validate_dsa_train_inputs(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length,
        allow_empty_queries=True,
    )
    H = _check_empty_heads(q_latent)
    device = q_latent.device
    out = _alloc((0, H, D_LATENT), torch.bfloat16, device)
    lse = _alloc((0, H), torch.float32, device)
    return out, lse, _alloc((0, H, D_LATENT), torch.bfloat16, device)


def _check_empty_heads(q_latent: torch.Tensor) -> int:
    """The head count of a validated call without query rows; a CUDA ``q_latent`` of more than 64 heads on an
    architecture outside ``HEAD_COUNT_ARCHES`` raises as a call with rows would (:func:`_check_head_arch`)."""
    H = num_query_heads(q_latent)
    if H != NUM_HEADS and q_latent.is_cuda:
        _check_head_arch(H, arch_for(q_latent.device))
    return H


def _empty_backward(
    q_latent,
    q_rope,
    kv_latent,
    k_rope,
    indices,
    out,
    o_lo,
    lse,
    dout,
    topk_length,
    dkv_fp32: bool,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    check_dst_map: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Gradients of a call without query rows: empty ``dq``, zero ``dkv`` in the requested dtype (``None`` with
    ``dkv_acc``: nothing to accumulate); nothing launched."""
    validate_dsa_train_inputs(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length,
        dout=dout,
        allow_empty_queries=True,
    )
    H = _check_empty_heads(q_latent)
    _check_output(out, "out", (0, H, D_LATENT), torch.bfloat16)
    _check_output(o_lo, "o_lo", (0, H, D_LATENT), torch.bfloat16)
    _check_output(lse, "lse", (0, H), torch.float32)
    device, num_kv = q_latent.device, int(kv_latent.shape[0])
    dq_latent = _alloc((0, H, D_LATENT), torch.bfloat16, device)
    dq_rope = _alloc((0, H, D_ROPE), torch.bfloat16, device)
    if dkv_acc is not None:
        # nothing to accumulate; the buffer and the map are validated all the same
        _check_dkv_acc(dkv_acc, dkv_dst_map, num_kv, check_dst_map=check_dst_map)
        return dq_latent, dq_rope, None, None
    dtype = torch.float32 if dkv_fp32 else torch.bfloat16
    return (
        dq_latent,
        dq_rope,
        _alloc((num_kv, D_LATENT), dtype, device, zero=True),
        _alloc((num_kv, D_ROPE), dtype, device, zero=True),
    )


def forward(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    derive_topk_length: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    o_lo: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward pass: ``(out, lse, o_lo)``.

    Allocates the outputs (or writes the given ``out`` / ``lse`` / ``o_lo``,
    all three or none) and launches over the remembered plan of the input
    geometry (validated and resolved on the first call of that geometry); a
    call without query rows returns empty outputs without launching.  Without
    ``topk_length`` the kernel derives the row lengths itself;
    ``derive_topk_length=True`` makes it write them into the given
    ``topk_length`` tensor (see :func:`prepare_dsa_train`).
    """
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    given = [t is not None for t in (out, lse, o_lo)]
    if any(given) and not all(given):
        raise ValueError("pass all of out, lse and o_lo, or none of them")
    if _no_query_rows(q_latent):
        return _empty_forward(q_latent, q_rope, kv_latent, k_rope, indices, topk_length)
    scale = default_softmax_scale() if softmax_scale is None else float(softmax_scale)
    key = forward_binding_key(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length,
        scale,
        derive_topk_length,
    )
    binding = _binding(
        key,
        lambda: _plan(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            topk_length=topk_length,
            dout=None,
            softmax_scale=scale,
            outputs={},
            dkv_fp32=False,
            backward=False,
            key_passes=None,
            derive_topk_length=derive_topk_length,
        ),
    )
    into = None
    if all(given):
        num_queries, H = binding.plan.num_queries, binding.plan.num_heads
        _check_output(out, "out", (num_queries, H, D_LATENT), torch.bfloat16)
        _check_output(lse, "lse", (num_queries, H), torch.float32)
        _check_output(o_lo, "o_lo", (num_queries, H, D_LATENT), torch.bfloat16)
        into = (out, lse, o_lo)
    return binding.forward(
        q_latent, q_rope, kv_latent, k_rope, indices, topk_length, into=into
    )


def backward(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    o_lo: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    dkv_fp32: bool = False,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    o_lo_scratch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Backward pass from the saved forward outputs: ``(dq_latent, dq_rope, dkv_latent, dk_rope)``.

    With ``dkv_fp32=True`` the dK/dV gradients are natural-layout FP32 tensors.
    ``dkv_acc`` (FP32 ``[S_dst, >= 576]``) receives the dK/dV gradients in place
    instead -- latent columns ``0:512``, rope ``512:576`` of row
    ``dkv_dst_map[s]`` (optional int32 ``[S]``, identity by default, repeated
    rows combine exactly before the one FP32 addition); the caller owns zeroing
    and the result is ``(dq_latent, dq_rope, None, None)`` (see
    :func:`prepare_dsa_train`).  ``check_dst_map`` (default ``False``; ``True``
    validates the values of ``dkv_dst_map`` on every call, one device
    synchronization, skipped during CUDA graph capture).  ``o_lo_scratch=True``
    lets the backward use the storage of ``o_lo`` for its integer accumulator
    region (when it fits, :func:`carve_fits`): ``o_lo`` no longer holds the
    forward's residual afterwards.  The default ``False`` allocates the region.
    ``key_passes`` and ``num_segments`` select the key-range passes as in
    :func:`prepare_dsa_train`; ``dkv_direct`` is accepted for parity with the
    non-deterministic package (validated, otherwise unused).  An
    admissible strided ``dout`` (the head-major ``[512, T * 512, 1]`` view an
    output projection hands back, or any view under the layout rules of
    ``q_latent``) is read in place; a view the TMA descriptor cannot address is
    copied once.  A call without query rows returns empty ``dq`` and zero
    ``dkv`` gradients without launching.
    """
    if dkv_acc is not None and dkv_fp32:
        raise ValueError(
            "dkv_acc accumulates the dK/dV gradients in place; dkv_fp32 outputs are not produced with it"
        )
    if dkv_dst_map is not None and dkv_acc is None:
        raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
    if not _dout_admissible(dout):
        dout = dout.contiguous()
    if _no_query_rows(q_latent):
        _check_key_passes(key_passes, int(kv_latent.shape[0]))
        _check_dkv_direct(dkv_direct)
        return _empty_backward(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            out,
            o_lo,
            lse,
            dout,
            topk_length,
            dkv_fp32,
            dkv_acc,
            dkv_dst_map,
            check_dst_map,
        )
    scale = default_softmax_scale() if softmax_scale is None else float(softmax_scale)
    _check_key_passes(key_passes, int(kv_latent.shape[0]))
    _check_dkv_direct(dkv_direct)
    key = backward_binding_key(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        out,
        o_lo,
        lse,
        dout,
        topk_length,
        scale,
        dkv_fp32,
        key_passes=key_passes,
        num_segments=num_segments,
        dkv_acc=dkv_acc,
        dkv_dst_map=dkv_dst_map,
        o_lo_scratch=o_lo_scratch,
    )
    binding = _binding(
        key,
        lambda: _plan(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            topk_length=topk_length,
            dout=dout,
            softmax_scale=scale,
            outputs=dict(out=out, lse=lse, o_lo=o_lo),
            dkv_fp32=dkv_fp32,
            backward=True,
            key_passes=key_passes,
            dkv_acc=dkv_acc,
            dkv_dst_map=dkv_dst_map,
            num_segments=num_segments,
            dkv_direct=dkv_direct,
            check_dst_map=check_dst_map,
            o_lo_scratch=o_lo_scratch,
        ),
    )
    return binding.backward(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        out,
        o_lo,
        lse,
        dout,
        topk_length,
        dkv_acc,
        dkv_dst_map,
        check_dst_map,
    )


class CakeDSASparseAttentionDetFunction(torch.autograd.Function):
    """Autograd wrapper: saves ``out``, ``o_lo``, ``lse`` and the inputs for the backward.

    Every tensor the forward produces or consumes for the backward goes through ``ctx.save_for_backward`` (nine
    tensors in a fixed order, a zero-size placeholder for an absent ``topk_length``): under non-reentrant
    activation checkpointing they are released after the forward and recomputed, and nothing else of size is kept
    on ``ctx``.  The backward uses the storage of the saved ``o_lo`` for its integer accumulator region
    (``o_lo_scratch``); a second backward through the same graph (``retain_graph=True``) first runs the forward
    again into the saved ``out`` / ``lse`` / ``o_lo`` (same kernel, same operands: the same bits; a derived
    ``topk_length`` is derived again into a temporary).  ``dkv_acc`` / ``dkv_dst_map`` (see :func:`backward`): the
    backward accumulates the dK/dV gradients into the caller's packed FP32 buffer and returns no gradient for
    ``kv_latent`` / ``k_rope``; ``dkv_acc`` is a tensor (caller-owned: validated here and kept on ``ctx``, free to be
    zeroed in place between the forward and the backward) or a zero-argument callable producing it (or an
    ``(accumulator, dkv_dst_map)`` pair) at backward time (:data:`DkvAccSource`; a callable's result is validated in
    the backward).  ``key_passes`` and ``num_segments`` are handed to :func:`backward` (the key-range passes);
    ``dkv_direct`` is validated and otherwise unused;
    ``check_dst_map`` (default ``False``; ``True`` validates the map's values in the backward) is handed to
    :func:`backward`.
    """

    @staticmethod
    def forward(
        ctx,
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length,
        softmax_scale,
        key_passes=None,
        dkv_acc=None,
        dkv_dst_map=None,
        num_segments=1,
        derive_topk_length=False,
        dkv_direct=None,
        check_dst_map=False,
    ):
        _check_key_passes(key_passes, int(kv_latent.shape[0]))
        _check_dkv_direct(dkv_direct)
        out, lse, o_lo = forward(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            topk_length=topk_length,
            softmax_scale=softmax_scale,
            derive_topk_length=derive_topk_length,
        )
        ctx.set_materialize_grads(
            False
        )  # no zero-filled grad for an unused lse; dout is None when out is unused
        ctx.softmax_scale = softmax_scale
        ctx.has_topk_length = topk_length is not None
        ctx.derive_topk_length = bool(derive_topk_length)
        ctx.check_dst_map = check_dst_map
        ctx.key_passes = key_passes
        ctx.num_segments = num_segments
        ctx.o_lo_spent = False
        if dkv_dst_map is not None and dkv_acc is None:
            raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
        acc_tensor = dkv_acc if isinstance(dkv_acc, torch.Tensor) else None
        if acc_tensor is not None:
            _check_dkv_acc(acc_tensor, dkv_dst_map, int(kv_latent.shape[0]))
        elif dkv_acc is not None and not callable(dkv_acc):
            raise TypeError(
                "dkv_acc must be a float32 tensor or a zero-argument callable returning it"
            )
        ctx.dkv_acc = acc_tensor
        ctx.dkv_dst_map = dkv_dst_map
        ctx.dkv_acc_source = None if acc_tensor is not None else dkv_acc
        ctx.save_for_backward(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            out,
            lse,
            o_lo,
            _saved_optional(topk_length, indices),
        )
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse=None):
        if dlse is not None:
            raise NotImplementedError(
                "gradients through lse are not supported; only out is differentiable"
            )
        if dout is None:  # out unused downstream
            return (None,) * 14
        (
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            out,
            lse,
            o_lo,
            topk_length,
        ) = ctx.saved_tensors
        topk_length = topk_length if ctx.has_topk_length else None
        if ctx.o_lo_spent and int(q_latent.shape[0]) > 0:
            # an earlier backward of this node used o_lo as scratch: restore the residual (and out / lse, the same
            # bits) by running the identical forward into the saved storage first
            replay_lengths = topk_length
            if ctx.derive_topk_length:
                replay_lengths = torch.empty_like(topk_length)
            forward(
                q_latent,
                q_rope,
                kv_latent,
                k_rope,
                indices,
                topk_length=replay_lengths,
                softmax_scale=ctx.softmax_scale,
                derive_topk_length=ctx.derive_topk_length,
                out=out,
                lse=lse,
                o_lo=o_lo,
            )
        dkv_acc, dkv_dst_map = _resolve_dkv_acc(
            ctx.dkv_acc if ctx.dkv_acc is not None else ctx.dkv_acc_source,
            ctx.dkv_dst_map,
        )
        ctx.o_lo_spent = True
        dq_latent, dq_rope, dkv_latent, dk_rope = backward(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            out,
            o_lo,
            lse,
            dout,
            topk_length=topk_length,
            softmax_scale=ctx.softmax_scale,
            key_passes=ctx.key_passes,
            num_segments=ctx.num_segments,
            dkv_acc=dkv_acc,
            dkv_dst_map=dkv_dst_map,
            check_dst_map=ctx.check_dst_map,
            o_lo_scratch=True,
        )
        # dkv_latent / dk_rope are None when the gradients went into dkv_acc; no gradient for the ten other inputs
        return (dq_latent, dq_rope, dkv_latent, dk_rope) + (None,) * 10


def cake_dsa_sparse_attention_det(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[DkvAccSource] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
):
    """Autograd entry of the flat form (see :mod:`cake_pplx.cake_dsa_sparse_attention_det_train`).

    Strided query slices and packed key rows are consumed in place (see
    :func:`_check_head_tensor` / :func:`_check_key_tensor`).  ``dkv_acc``
    (caller FP32 ``[S_dst, >= 576]`` accumulated in place: latent columns
    ``0:512``, rope ``512:576``) and ``dkv_dst_map`` (int32 ``[S]`` destination
    row per key row, default identity; repeated rows combine exactly) are
    handed to the backward; with ``dkv_acc`` the ``kv_latent`` / ``k_rope``
    gradients are ``None``.  ``dkv_acc`` may also be a zero-argument callable
    that the backward calls for the accumulator -- or for an ``(accumulator,
    dkv_dst_map)`` pair -- so that it need not exist at forward time
    (:data:`DkvAccSource`).  Every tensor this call produces for the backward is
    saved through ``ctx.save_for_backward``; a checkpointed forward retains
    nothing of this call.  ``check_dst_map`` (default ``False``; ``True``
    validates the values of ``dkv_dst_map`` in the backward, one device
    synchronization) is handed to the backward, as are ``key_passes`` and
    ``num_segments`` (the key-range passes, see :func:`prepare_dsa_train`);
    ``dkv_direct`` is accepted for parity with the non-deterministic package
    (validated, otherwise unused).  Without
    ``topk_length`` the per-row lengths (last valid slot + 1 under the rule ``0
    <= idx < num_kv``, 0 if none) are derived once per step by the forward
    kernel itself into a fresh ``[T]`` tensor that is saved for the backward.
    Every output repeats bit for bit for the same inputs, architecture and
    package version.
    """
    if softmax_scale is None:
        softmax_scale = default_softmax_scale()
    derive = False
    if topk_length is None and q_latent.shape[0] > 0:
        topk_length = torch.empty(
            (int(q_latent.shape[0]),), dtype=torch.int32, device=q_latent.device
        )
        derive = True
    out, lse = CakeDSASparseAttentionDetFunction.apply(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length,
        float(softmax_scale),
        key_passes,
        dkv_acc,
        dkv_dst_map,
        int(num_segments),
        derive,
        dkv_direct,
        check_dst_map,
    )
    return (out, lse) if return_lse else out


def cake_dsa_sparse_attention_det_varlen(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    *,
    causal: bool = False,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[DkvAccSource] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
):
    """Packed multi-document form: per-document key indices are turned into
    global key rows on device in one launch of the NoPE record's
    index-preparation stage (:func:`_rope_varlen_index_mode`; the torch twin
    ``offset_gather_kv_indices(..., compact=True)`` where the stage is not
    available: host tensors, a device the record does not serve, a
    non-contiguous prefix sum -- both routes agree bitwise), then the flat
    kernels run over the packed rows.  Each row is compacted: its valid keys
    come first in ascending slot order, then ``-1``, and the row's length is
    its valid count, so rows with ``-1`` holes cost their valid slots in the
    forward and the backward.  Query and key segment lengths may differ (the
    query segment is the tail of its key prefix); with ``causal=True`` the
    offsetting also drops selected keys after the query's own position
    ``(seqlen_k - seqlen_q) + local_q``; the default ``causal=False`` keeps the
    index rows as is (the behaviour of the first release).  A caller
    ``topk_length`` is a position cut applied before compaction (slots at
    positions ``>= topk_length[t]`` are invalid regardless of content); the
    kernels then read the compacted rows and their counts.  On the stage route
    a cut that is not a contiguous int32 ``[T]`` tensor on the rows' device
    raises ``ValueError`` before either launch.  ``max_seqlen_q/k``
    are accepted for signature parity and not used on the host.  ``dkv_acc`` /
    ``dkv_dst_map`` / ``key_passes`` / ``dkv_direct`` (default ``None``) /
    ``check_dst_map`` (default ``False``) as in
    :func:`cake_dsa_sparse_attention_det`.  The autograd function saves the
    compacted rows and counts for the backward."""
    del max_seqlen_q, max_seqlen_k
    num_queries = int(q_latent.shape[0])
    if (
        _rope_varlen_index_mode(
            gather_kv_indices, cu_seqlens_q, cu_seqlens_k, num_queries
        )
        == "index_prep"
    ):
        # the stage reads T lengths through the pointer: a caller cut is checked before anything is allocated
        _check_length_cut(topk_length, gather_kv_indices)
        arch = _nope_arch(gather_kv_indices)
        topk = int(gather_kv_indices.shape[1])
        device = gather_kv_indices.device
        indices = _alloc((num_queries, topk), torch.int32, device)
        lengths = _alloc((num_queries,), torch.int32, device)
        _launch_index_prep(
            arch,
            gather_kv_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            causal=causal,
            out=indices,
            topk_length=lengths,
            compact=True,
            length_in=topk_length,
        )
    else:
        indices, lengths = offset_gather_kv_indices(
            gather_kv_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            causal=causal,
            return_topk_length=True,
            compact=True,
            topk_length=topk_length,
        )
    return cake_dsa_sparse_attention_det(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length=lengths,
        softmax_scale=softmax_scale,
        return_lse=return_lse,
        key_passes=key_passes,
        dkv_acc=dkv_acc,
        dkv_dst_map=dkv_dst_map,
        num_segments=int(cu_seqlens_k.numel()) - 1,
        dkv_direct=dkv_direct,
        check_dst_map=check_dst_map,
    )


# ---------------------------------------------------------------------------
# NoPE program (``cake_jit.NOPE_PROGRAM``): plans, runner, eager entries, autograd
# ---------------------------------------------------------------------------
#
# The native zero-RoPE kernels score ``q . kv`` over the 512 shared latent
# dimensions (K = V = ``kv_latent``), take an explicit softmax scale (1/16 by
# default) and produce ONE combined gradient per key row: ``dkv = dK + dV``,
# natural layout, FP32, ``[S, 512]``, accumulated as integers like the RoPE
# program's (one grid exponent per destination row).  Two output forms:
#
# * fresh (no ``dkv_acc``): the backend allocates the ``[S, 512]`` buffer (not
#   zero-filled: the grid stage zeroes the rows the pairs touch), the main stage
#   adds the integers into it (its int32 view) and the fold rewrites every
#   element as FP32 in place (``v = float(n) * 2 ** e``; zero on an untouched
#   row);
# * accumulate (``dkv_acc`` FP32 ``[S_dst, >= 512]``, optional ``dkv_dst_map``):
#   the integers go to the accumulator region and the fold adds ``v`` into the
#   caller's rows (an element whose integer is zero keeps its bits); the call
#   returns ``None`` for ``dkv``.
#
# ``dout`` may arrive head-major (``[512, T * 512, 1]`` strides, the layout an
# output projection hands back) or in any other admissible strided layout: the
# main stage reads it through a stride-carrying tensor map and the delta stage
# through the token / head strides and element offset the launcher passes, so no
# host copy is made.
#
# Index rows with ``-1`` holes: the kernels work up to the last valid slot of a
# row (or its ``topk_length``), so the public autograd entries compact every
# row on device through the index-preparation stage before the forward (stable:
# valid keys first in ascending slot order, then ``-1``; the length becomes the
# valid count) -- the varlen entry in its document mode, the flat entry without
# caller lengths in the stage's flat mode.  The kernel-level entries and the
# prepared runner read rows as given; ``nope_compact_indices`` is their recipe.


# The NoPE main stages run a persistent token loop: CTA ``b`` takes tokens ``b, b + grid, ...`` of the launch's
# ``num_queries`` tokens (``token = token_base + token_step * (blockIdx.x + k * gridDim.x)``), so every grid
# <= ``num_queries`` is legal and gives the same bits (the dK + dV integers are order-free, dQ is summed per token in
# a fixed tile order).  The main stage: one persistent CTA per SM while the launch's int32 dkv window (``num_kv`` x
# 2048 B) is within 64 MiB, beyond it a CTA per token.  The redo: one persistent CTA per SM whatever the key count
# (its marked pairs are few, and with no marked row every CTA returns at once).
NOPE_PERSISTENT_DKV_BYTES = 64 << 20
NOPE_DKV_BYTES_PER_KEY = 2048


def nope_bwd_launch_grid(num_queries: int, num_kv_in_pass: int, sm_count: int) -> int:
    """Grid (x) of a NoPE main-stage launch over ``num_queries`` tokens whose keys number ``num_kv_in_pass`` -- the
    kernel's own rule, mirrored: one persistent CTA per SM (``min(num_queries, sm_count)``, at least one) while the
    int32 dkv window (``num_kv_in_pass`` x 2048 B) is within :data:`NOPE_PERSISTENT_DKV_BYTES`, else a CTA per token
    (``num_queries``).  The host never launches zero tokens (the empty paths return before planning)."""
    if int(num_kv_in_pass) * NOPE_DKV_BYTES_PER_KEY <= NOPE_PERSISTENT_DKV_BYTES:
        return max(1, min(int(num_queries), int(sm_count)))
    return int(num_queries)


# The NoPE backward stages launched with a persistent grid instead of the generated rule, and their grid (a key-range
# pass launch takes the main stage's grid over the row's ``num_kv``, as the non-deterministic package's NoPE passes).
NOPE_PERSISTENT_GRIDS: dict[str, Callable[[int, int, int], int]] = {
    "nope_bwd_main": nope_bwd_launch_grid,
    "nope_bwd_main_pass": nope_bwd_launch_grid,
    "nope_bwd_redo": lambda num_queries, num_kv, sm_count: redo_launch_grid(
        num_queries, sm_count
    ),
    "nope_bwd_fold_list": lambda num_queries, num_kv, sm_count: max(1, int(sm_count)),
}


_SM_COUNTS: dict[int, int] = {}


def _sm_count(device_index: int) -> int:
    """Streaming multiprocessors of CUDA device ``device_index``, read once per device."""
    count = _SM_COUNTS.get(device_index)
    if count is None:
        count = int(
            torch.cuda.get_device_properties(device_index).multi_processor_count
        )
        _SM_COUNTS[device_index] = count
    return count


def _kv_latent_rows(kv_latent: torch.Tensor) -> torch.Tensor:
    """``kv_latent`` as the 2-D ``[S, 512]`` operand: the one-head form ``[S, 1, 512]`` of the shared latent is
    squeezed (a view; autograd routes the gradient back through it), anything else is passed through to
    validation."""
    if kv_latent.ndim == 3 and int(kv_latent.shape[1]) == 1:
        return kv_latent.squeeze(1)
    return kv_latent


def _plan_nope(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor],
    dout: Optional[torch.Tensor],
    softmax_scale: Optional[float],
    outputs: dict[str, Optional[torch.Tensor]],
    backward: bool,
    key_passes: Optional[int],
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    derive_topk_length: bool = False,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    o_lo_scratch: bool = False,
    sink: Optional[torch.Tensor] = None,
) -> _Plan:
    """Validate one NoPE geometry and resolve its plan (no allocation, no launch).  ``check_dst_map`` /
    ``o_lo_scratch`` as in :func:`prepare_dsa_nope_train`; ``key_passes`` and ``num_segments`` select the key-range
    passes (:func:`plan_key_passes` over the NoPE record); ``dkv_direct`` is validated and otherwise unused.  With a
    ``sink`` (:func:`_check_sink`: metadata only) the forward stage is the sink build and the backward launches the
    sink-gradient stage right after the delta stage, once, outside the key passes
    (:func:`_require_nope_sink_stages`)."""
    program = cake_jit.NOPE_PROGRAM
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    num_queries, num_kv, topk = validate_dsa_nope_inputs(
        q_latent, kv_latent, indices, topk_length, dout=dout
    )
    _check_key_passes(key_passes, num_kv)
    _check_dkv_direct(dkv_direct)
    if backward and dout is None:
        raise ValueError("a backward binding needs dout")
    has_sink = sink is not None
    if has_sink:
        _check_sink(sink)
    accumulate = dkv_acc is not None
    dst_row_stride = 0
    if accumulate:
        if not backward:
            raise ValueError(
                "dkv_acc belongs to the backward: prepare the binding with dout (backward=True)"
            )
        if outputs.get("dkv") is not None:
            raise ValueError(
                "dkv_acc accumulates in place: no dkv output tensor is written with it"
            )
        _, dst_row_stride = _check_dkv_acc(
            dkv_acc,
            dkv_dst_map,
            num_kv,
            check_dst_map=check_dst_map,
            min_cols=D_LATENT,
        )
    elif dkv_dst_map is not None:
        raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
    device = q_latent.device
    tensors = [
        q_latent,
        kv_latent,
        indices,
        topk_length,
        dout,
        dkv_acc,
        dkv_dst_map,
        sink,
    ]
    tensors += list(outputs.values())
    if not all(t.is_cuda and t.device == device for t in tensors if t is not None):
        raise ValueError("Expected all tensors on one CUDA device")
    module_name, record = record_for(device, program)
    arch = arch_for(device)
    stages = cake_jit.registered_stages(program)
    if not generated_program_available(device, backward=backward, program=program):
        raise NotImplementedError(
            f"the registered NoPE DSA training program {module_name!r} does not register every "
            f"{'backward' if backward else 'forward'} stage for {arch} (registered: {stages})"
        )
    if has_sink:
        _require_nope_sink_stages(arch, backward=backward)
    scale = NOPE_SOFTMAX_SCALE if softmax_scale is None else float(softmax_scale)
    _check_output(
        outputs.get("out"), "out", (num_queries, NUM_HEADS, D_LATENT), torch.bfloat16
    )
    _check_output(outputs.get("lse"), "lse", (num_queries, NUM_HEADS), torch.float32)
    _check_output(
        outputs.get("o_lo"), "o_lo", (num_queries, NUM_HEADS, D_LATENT), torch.bfloat16
    )
    _check_output(
        outputs.get("dq_latent"),
        "dq",
        (num_queries, NUM_HEADS, D_LATENT),
        torch.bfloat16,
    )
    _check_output(outputs.get("dkv"), "dkv", (num_kv, D_LATENT), torch.float32)
    _check_fold_output(outputs.get("dkv"), "dkv")
    _check_output(outputs.get("dsink"), "dsink", (NUM_HEADS,), torch.float32)
    num_dst = _num_dst(num_kv, dkv_acc, dkv_dst_map) if backward else 0
    # a fresh dkv is its own integer accumulator: the region holds the per-row words only (the bound terms and
    # key norms in dQ, dead storage there; the redo lists stay in the region)
    own_accumulator = bool(accumulate)
    dq_scratch = (
        backward
        and dq_scratch_layout(num_queries, num_kv) is not None
        and _starts_aligned(outputs.get("dq_latent"))
    )
    redo_in_output = False
    storage = (
        _storage(
            num_queries,
            num_kv,
            num_dst,
            program=program,
            accumulator=own_accumulator,
            o_lo_scratch=o_lo_scratch,
            dq_scratch=dq_scratch,
        )
        if backward
        else "workspace"
    )
    region = (
        accumulator_region_layout(
            num_kv,
            num_dst,
            program=program,
            accumulator=own_accumulator,
            knorm=not dq_scratch,
        )
        if backward
        else {"total": 0}
    )
    if backward:
        _check_accumulator_span(num_dst, D_LATENT, dst_row_stride)
    passes = (
        plan_key_passes(
            record,
            stages,
            num_queries,
            num_kv,
            topk,
            key_passes,
            num_segments=num_segments,
            arch=arch,
            program=program,
        )
        if backward
        else 1
    )
    layout, call_layout = (
        workspace_layout_nope(
            num_queries,
            num_kv,
            topk,
            backward=backward,
            num_dst=num_dst if backward else None,
            region=storage == "workspace",
            accumulator=own_accumulator,
            dq_scratch=dq_scratch,
            key_passes=passes,
            per_call=per_call,
            sink=has_sink,
        )
        for per_call in (False, True)
    )
    fold_mode = FOLD_ACCUMULATE if accumulate else FOLD_IN_PLACE
    has_topk_length = topk_length is not None
    derive_length = topk_length is None or bool(derive_topk_length)
    scalars = dict(
        num_queries=num_queries,
        num_kv=num_kv,
        topk=topk,
        num_dst=num_dst if backward else num_kv,
        softmax_scale=scale,
        has_topk_length=int(has_topk_length),
    )
    T, S = num_queries, num_kv
    constants: dict[str, Any] = dict(
        indices_offset=indices.storage_offset() % POINTER_GRANULE,
        # one row (T == 1) is read at its top-k width whatever its stride (the rule of _index_storage_alias):
        # its stride addresses no other row, and a multiple of four (0 for one row of an ``expand`` view) would
        # select the 16-byte index scan, whose last quad reaches past a top-k that is not a multiple of four
        idx_stride=int(indices.stride(0)) if T > 1 else topk,
        num_queries=T,
        num_kv=S,
        topk=topk,
        has_topk_length=int(has_topk_length),
        sm_scale=scale,
        scale_log2=scale * LOG2E,
        derive_length=int(derive_length),
        # a forward program that converts per-document index rows itself (NOPE_FWD_CONVERT_ARGS) takes these
        # too; a plan over global rows passes ``convert = 0`` (the per-document operands are never read; the
        # launcher of a program without them ignores them)
        num_docs=1,
        search_iters=1,
        causal=0,
        convert=0,
        # the persistent loop's token order: descending only for a single key pass (a multi-pass backward's
        # compacted keys, partial dQ and pass counts are rows of the launch order, ascending)
        **token_order(T, arch, passes == 1, "nope"),
        # the single key pass of the main stage (its pass operands are never read); a multi-pass backward's
        # launches take their pass's values (:func:`_pass_values`)
        pass_lo=0,
        pass_hi=S,
        dq_mode=0,
    )
    if backward:
        constants.update(_dout_stride_constants(dout))
        constants.update(
            _det_constants(
                T,
                S,
                num_dst,
                program=program,
                has_map=dkv_dst_map is not None,
                fold_mode=fold_mode,
                dst_row_stride=dst_row_stride,
                q_latent=q_latent,
                q_rope=None,
                kv_latent=kv_latent,
            )
        )
    fwd = cake_jit.stage_name("fwd", program)
    if has_sink:
        # the forward's sink build serves the call in place of the forward (same arguments plus ``sink``)
        fwd = cake_jit.NOPE_SINK_FORWARD_STAGE
    entries: dict[str, _StageEntry] = {fwd: _stage_entry(fwd, arch, scalars, program)}
    backward_order: tuple = ()
    pass_overrides: tuple[dict[str, int], ...] = ()
    if backward:
        accumulated = accumulate_stages(
            cake_jit.NOPE_BACKWARD_STAGES, program, fold_mode == FOLD_ACCUMULATE
        )
        if passes > 1:
            # the compaction and the pass build of the main stage per key range, in place of nope_bwd_main
            pass_overrides = tuple(
                dict(pass_lo=lo, pass_hi=hi, dq_mode=key_pass_dq_mode(index, passes))
                for index, (lo, hi) in enumerate(key_pass_ranges(S, passes))
            )
            main = accumulated.index(cake_jit.stage_name("bwd_main", program))
            accumulated[main : main + 1] = [
                (stage, index)
                for index in range(passes)
                for stage in cake_jit.KEY_PASS_STAGES_OF[program]
            ]
        backward_order = _nope_pipe_order(
            _pack27_order(tuple(accumulated), program, T, topk), program, arch
        )
        if has_sink:
            # once over all T rows, right after the delta it reads (outside the key passes and the redo); it reads
            # ``lse``, ``delta`` and ``sink`` only, none of which a later stage uses as scratch
            delta = backward_order.index(cake_jit.stage_name("bwd_delta", program))
            backward_order = (
                backward_order[: delta + 1]
                + (cake_jit.NOPE_DSINK_STAGE,)
                + backward_order[delta + 1 :]
            )
        sm_count = _sm_count(_device_index(device))
        for key in backward_order:
            stage = key[0] if isinstance(key, tuple) else key
            if stage in entries:
                continue
            rule = NOPE_PERSISTENT_GRIDS.get(stage)
            grid = (rule(T, S, sm_count), 1, 1) if rule is not None else None
            entries[stage] = _stage_entry(stage, arch, scalars, program, grid)
    return _Plan(
        module_name=module_name,
        arch=arch,
        stages=stages,
        num_queries=num_queries,
        num_kv=num_kv,
        topk=topk,
        softmax_scale=scale,
        backward=bool(backward),
        dkv_fp32=False,
        has_topk_length=has_topk_length,
        accumulate_dkv=bool(accumulate),
        derive_length=bool(derive_length),
        device_index=_device_index(device),
        layout=layout,
        scalars=scalars,
        constants=constants,
        entries=entries,
        backward_order=backward_order,
        num_dst=num_dst,
        storage=storage,
        region=region,
        dq_scratch=dq_scratch,
        redo_in_output=redo_in_output,
        key_passes=passes,
        pass_overrides=pass_overrides,
        call_layout=call_layout,
        fold_mode=fold_mode,
        forward_stages=(fwd,),
        program=program,
        fresh_dkv=bool(backward and not accumulate),
        sink=has_sink,
    )


def _require_nope_sink_stages(arch: Optional[str], *, backward: bool) -> None:
    """``NotImplementedError`` unless the NoPE record ships the sink stages a call with a sink needs on ``arch``:
    the forward's sink build -- or, where it ships, its scanner-warp build (``cake_jit.stage_for``) -- and, for a
    backward, the sink-gradient stage (their entries' ``arches``)."""
    program = cake_jit.NOPE_PROGRAM
    record = cake_jit.record(program)
    needed = (cake_jit.NOPE_SINK_FORWARD_STAGE,)
    if backward:
        needed += (cake_jit.NOPE_DSINK_STAGE,)
    for stage in needed:
        if stage not in record:
            raise NotImplementedError(
                f"a trainable sink needs the NoPE stage {stage!r}, which this checkout does not register"
            )
        served = cake_jit.stage_for(stage, arch, program)
        arches = cake_jit.stage_arches(served, program)
        if arch not in arches:
            raise NotImplementedError(
                f"a trainable sink is not supported on {arch}: the NoPE stage {served!r} ships for "
                f"{list(arches)} only (no sink build for {arch} in this package)"
            )


_INERT_CU_SEQLENS: dict[str, torch.Tensor] = {}


def _inert_cu_seqlens(device: torch.device) -> torch.Tensor:
    """Cached int32 ``[2]`` constant on ``device``: the prefix-sum operands of a forward launch over global rows
    (``convert = 0``), where a converting program needs valid pointers it never reads.  One made during CUDA graph
    capture is not cached."""
    key = str(device)
    t = _INERT_CU_SEQLENS.get(key)
    if t is None:
        t = torch.zeros(2, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _INERT_CU_SEQLENS[key] = t
    return t


def _bound_values_nope(plan: _Plan, t: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Launch values of a NoPE ``plan`` over the tensors ``t`` (the kernels' own argument names): those of
    :func:`_bound_values` (the integer accumulator -- the region's ``acc``, or the int32 view of the fresh ``dkv`` --
    as ``dkv_acc``, its grid exponents as ``e_dkv``), the converting forward's inert operands and the pass operands
    of the main stage: the key-range-pass scratch of a multi-pass plan, else never-read placeholders."""
    values = _bound_values(plan, t)
    # the converting forward's pointer operands under ``convert = 0``: the index operand stands as ``indices_out``
    # -- as the contiguous span of its storage when the rows are a strided view (a column slice of a wider
    # buffer): the binding takes contiguous pointer operands and the kernel never reads it -- and a per-device
    # int32 constant as the prefix sums (valid pointers the kernel never reads)
    indices = values["indices"]
    inert_cu = _inert_cu_seqlens(t["indices"].device)
    indices_out = (
        indices if indices.is_contiguous() else _index_storage_alias(t["indices"])[0]
    )
    values.update(indices_out=indices_out, cu_seqlens_q=inert_cu, cu_seqlens_k=inert_cu)
    if plan.backward and "det_globals" in t:
        values.update(
            e_dkv=t["e_lat"],
            dst_latent_f32=t["dkv"] if plan.fresh_dkv else values["dst_latent_f32"],
        )
        if "dq_partial" not in t:
            # the single pass never reads its pass operands: contiguous tensors of the argument dtypes
            values.update(
                dq_partial=t["delta"],
                key_scratch=t["topk_length"],
                pass_counts=t["topk_length"],
            )
        if plan.sink:
            # the sink-gradient stage's scratch under its kernel's names: the per-chunk partials and the completion
            # counter, an unsigned 32-bit word (a view of the int32 region the host zero-fills); its token count is
            # the constants' ``num_tokens`` (all T rows)
            values.update(
                partials=t["dsink_partial"],
                counter=t["dsink_ticket"].view(torch.uint32),
            )
    return values


@dataclass
class DSANopeTrainRunner(DSATrainRunner):
    """The prepared forward / backward launches of one NoPE tensor binding.

    ``forward()`` writes ``out``, ``lse`` and ``o_lo``; ``backward()`` writes ``dq`` and returns ``(dq, dkv)`` --
    ``dkv`` the natural-layout FP32 ``[S, 512]`` combined dK + dV of this binding (``fresh_dkv``: accumulated as
    integers in its own storage and rewritten as FP32 in place, every row on every backward), or ``None`` when the binding adds into the
    caller's ``dkv_acc`` (``accumulate_dkv``) -- and, for a binding with a sink (``has_sink``), ``(dq, dkv, dsink)``
    with the FP32 ``dsink [64]`` the sink-gradient stage writes.  ``step()`` runs both.  No launch allocates or
    synchronizes; capture into a CUDA graph belongs to the caller.  ``storage`` as in :class:`DSATrainRunner`.
    """

    fresh_dkv: bool = False
    has_sink: bool = False

    # The NoPE runner returns ``(dq, dkv)`` (``(dq, dkv, dsink)`` with a sink) by contract (class docstring); the base
    # runner's ``(dq_latent, dq_rope, dkv_latent, dk_rope)`` tuple has no rope members here.
    def backward(self) -> tuple[Optional[torch.Tensor], ...]:  # type: ignore[override]
        if not self.has_backward:
            raise NotImplementedError(
                "this runner was prepared without the backward (pass dout / backward=True)"
            )
        self._consume_o_lo()
        t = self.tensors
        if self.has_sink:
            # the sink-gradient stage's completion counter starts every backward at zero
            t["dsink_ticket"].zero_()
        with _ffi_stream_context(self.device_index):
            # a fresh natural dkv is the integer accumulator the main stage adds into: the grid stage zeroes its
            # touched rows and the fold writes every row
            for key in self.backward_order:
                self.launches[key]()
        grads = (t["dq_latent"], (t["dkv"] if self.fresh_dkv else None))
        return grads + (t["dsink"],) if self.has_sink else grads


def prepare_dsa_nope_train(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    dout: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    o_lo: Optional[torch.Tensor] = None,
    dq: Optional[torch.Tensor] = None,
    dkv: Optional[torch.Tensor] = None,
    backward: Optional[bool] = None,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    derive_topk_length: bool = False,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    o_lo_scratch: bool = False,
    backend: str = "cake",
    sink: Optional[torch.Tensor] = None,
    dsink: Optional[torch.Tensor] = None,
) -> DSANopeTrainRunner:
    """Validate one NoPE binding and prepare its launches.

    ``q_latent`` BF16 ``[T, 64, 512]`` (strided token / head views in place), ``kv_latent`` BF16 ``[S, 512]`` (the
    shared latent, K = V), ``indices`` int32 ``[T, K_slots]`` global key rows (``K_slots >= 1``, any width).
    ``backward`` defaults to ``dout is not None``; ``dout`` is read in place in any layout
    :func:`validate_dsa_nope_inputs` admits (dense or strided, head-major included).  ``softmax_scale`` defaults to
    ``NOPE_SOFTMAX_SCALE`` (1/16).  Missing outputs and the workspace are allocated here (the only allocations of a
    prepared runner); pass ``workspace_buffer`` of :func:`dsa_nope_train_workspace_size` bytes (16-byte-aligned start)
    to reuse storage; a given ``dkv`` must start 16-byte aligned (it is also the fold's integer accumulator).
    ``backward()`` returns ``(dq, dkv)`` with ``dkv`` the natural-layout FP32 ``[S, 512]`` combined dK + dV (the
    ``dkv`` tensor when given, else a fresh one) -- or, with ``dkv_acc`` (FP32 ``[S_dst, >= 512]``, see
    :func:`_check_dkv_acc`), ADDS the gradient into columns ``0:512`` of row ``dkv_dst_map[s]`` (optional int32
    ``[S]``; identity by default; repeated rows combine exactly) and returns ``None`` for ``dkv``; the caller owns
    the zeroing of ``dkv_acc``.  ``o_lo_scratch``, ``check_dst_map``, ``derive_topk_length``, the row length
    semantics, ``key_passes`` / ``num_segments`` (the key-range passes over the NoPE record's policy, which never
    plans a second pass: ``key_passes > 1`` asks for them, with their scratch in the workspace) and the parity
    keyword ``dkv_direct`` as in :func:`prepare_dsa_train`.  With ``sink`` (FP32 ``[64]``, :func:`_check_sink`) the
    forward is the sink build and ``backward()`` returns ``(dq, dkv, dsink)``, ``dsink`` the FP32 ``[64]`` tensor
    given or a fresh one.
    """
    if backend != "cake":
        raise ValueError("DSA sparse-attention training supports backend='cake'")
    if backward is None:
        backward = dout is not None
    if dsink is not None and (sink is None or not backward):
        raise ValueError("dsink is the sink gradient of a backward binding with a sink")
    outputs = dict(out=out, lse=lse, o_lo=o_lo, dq_latent=dq, dkv=dkv, dsink=dsink)
    plan = _plan_nope(
        q_latent,
        kv_latent,
        indices,
        topk_length=topk_length,
        dout=dout,
        softmax_scale=softmax_scale,
        outputs=outputs,
        backward=backward,
        key_passes=key_passes,
        dkv_acc=dkv_acc,
        dkv_dst_map=dkv_dst_map,
        num_segments=num_segments,
        derive_topk_length=derive_topk_length,
        dkv_direct=dkv_direct,
        check_dst_map=check_dst_map,
        o_lo_scratch=o_lo_scratch,
        sink=sink,
    )
    device = q_latent.device
    num_queries, num_kv = plan.num_queries, plan.num_kv

    def fresh(shape, dtype):
        return _alloc(shape, dtype, device)

    if o_lo is None:
        o_lo = fresh((num_queries, NUM_HEADS, D_LATENT), torch.bfloat16)
    flat, layout = _workspace_flat(plan, workspace_buffer, o_lo, device)
    t: dict[str, torch.Tensor] = dict(
        q_latent=q_latent, kv_latent=kv_latent, indices=indices
    )
    if topk_length is None:
        topk_length = _carve(flat, layout, "topk_length", torch.int32, (num_queries,))
        topk_length.fill_(plan.topk)
    t["topk_length"] = topk_length
    t["out"] = (
        out
        if out is not None
        else fresh((num_queries, NUM_HEADS, D_LATENT), torch.bfloat16)
    )
    t["lse"] = (
        lse if lse is not None else fresh((num_queries, NUM_HEADS), torch.float32)
    )
    t["o_lo"] = o_lo
    if sink is not None:
        t["sink"] = sink
    if backward:
        t["dout"] = dout
        t.update(_scratch(plan, flat, o_lo, layout=layout))
        if sink is not None:
            t["dsink"] = (
                dsink if dsink is not None else fresh((NUM_HEADS,), torch.float32)
            )
        t["dq_latent"] = (
            dq
            if dq is not None
            else fresh((num_queries, NUM_HEADS, D_LATENT), torch.bfloat16)
        )
        if plan.accumulate_dkv:
            t["dkv_acc"], _row_stride = _check_dkv_acc(
                dkv_acc, dkv_dst_map, num_kv, min_cols=D_LATENT
            )
            if dkv_dst_map is not None:
                t["dkv_dst_map"] = dkv_dst_map
        else:
            # the natural FP32 combined dK + dV, written whole by every ``backward()``: the integer accumulator, then the
            # fold's FP32 result in place
            t["dkv"] = (
                dkv if dkv is not None else fresh((num_kv, D_LATENT), torch.float32)
            )
    values = _bound_values_nope(plan, t)
    return DSANopeTrainRunner(
        module_name=plan.module_name,
        num_queries=num_queries,
        num_kv=num_kv,
        topk=plan.topk,
        softmax_scale=plan.softmax_scale,
        tensors=t,
        launches=_launches(plan, values),
        stages=plan.stages,
        dkv_fp32=False,
        has_topk_length=plan.has_topk_length,
        device_index=plan.device_index,
        workspace=flat,
        layout=layout,
        backward_order=plan.backward_order,
        accumulate_dkv=plan.accumulate_dkv,
        forward_stages=plan.forward_stages,
        num_dst=plan.num_dst,
        storage=_bound_storage(plan, o_lo),
        key_passes=plan.key_passes,
        fresh_dkv=plan.fresh_dkv,
        has_sink=plan.sink,
    )


def forward_binding_key_nope(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
    derive_topk_length: bool = False,
    sink: Optional[torch.Tensor] = None,
) -> tuple:
    """Cache key of a NoPE forward plan (tag ``"nope_fwd"``: disjoint from the RoPE keys): the :func:`_geometry`
    of every input, the scale, the derive flag and, last, the geometry of the ``sink`` (``None`` without one: a sink
    call and a call without one never share a plan).  Data pointers are not part of it."""
    return (
        "nope_fwd",
        _geometry(q_latent),
        _geometry(kv_latent),
        _geometry(indices),
        _geometry(topk_length),
        float(softmax_scale),
        bool(derive_topk_length),
        _geometry(sink),
    )


def backward_binding_key_nope(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    o_lo: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
    key_passes: Optional[int] = None,
    num_segments: int = 1,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    dkv_direct: Optional[bool] = None,
    o_lo_scratch: bool = False,
    sink: Optional[torch.Tensor] = None,
) -> tuple:
    """Cache key of a NoPE backward plan (tag ``"nope_bwd"``): the forward key's inputs plus the saved outputs,
    ``dout``, the geometry of ``dkv_acc`` / ``dkv_dst_map`` (``None`` when absent), whether the call consumes
    ``o_lo``, what selects the key-range passes (``key_passes``; whether ``num_segments`` exceeds 1) and, last, the
    geometry of the ``sink`` (``None`` without one).  ``dkv_direct`` does not change the plan and is not part of the
    key."""
    del dkv_direct
    return (
        "nope_bwd",
        _geometry(q_latent),
        _geometry(kv_latent),
        _geometry(indices),
        _geometry(out),
        _geometry(o_lo),
        _geometry(lse),
        _geometry(dout),
        _geometry(topk_length),
        float(softmax_scale),
        _geometry(dkv_acc),
        _geometry(dkv_dst_map),
        bool(o_lo_scratch),
        None if key_passes is None else int(key_passes),
        int(num_segments) > 1,
        _geometry(sink),
    )


class _NopeBinding(_Binding):
    """A remembered NoPE plan plus the one value it owns (the materialized ``topk_length``)."""

    __slots__ = ()

    def prepared_forward(
        self,
        q_latent,
        kv_latent,
        indices,
        topk_length,
        extra=None,
        into=None,
        sink=None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], Callable[[], None]]:
        """``((out, lse, o_lo), launch)``: the forward's outputs allocated (or the ``into`` triple) and its launch
        values bound; ``launch()`` issues the forward stage.  The varlen entry binds first, launches its index
        preparation and then calls ``launch()``, so the forward kernel follows that launch with no host work in
        between.  ``extra``: further launch values (the operands of a forward program that converts per-document
        index rows itself); ``sink``: the sink operand of a plan with a sink."""
        (out, lse, o_lo), values = self._forward_values(
            q_latent, kv_latent, indices, topk_length, extra, into, sink
        )
        stages = self.plan.forward_stages

        def launch() -> None:
            self._run(values, stages)

        return (out, lse, o_lo), launch

    def _forward_values(
        self,
        q_latent,
        kv_latent,
        indices,
        topk_length,
        extra=None,
        into=None,
        sink=None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict[str, Any]]:
        """The forward's outputs (fresh, or the ``into`` triple) and its bound launch values."""
        T, device = self.plan.num_queries, q_latent.device
        if into is None:
            out = _alloc((T, NUM_HEADS, D_LATENT), torch.bfloat16, device)
            lse = _alloc((T, NUM_HEADS), torch.float32, device)
            o_lo = _alloc((T, NUM_HEADS, D_LATENT), torch.bfloat16, device)
        else:
            out, lse, o_lo = into
        t = dict(
            q_latent=q_latent,
            kv_latent=kv_latent,
            indices=indices,
            topk_length=topk_length if topk_length is not None else self.topk_length,
            out=out,
            lse=lse,
            o_lo=o_lo,
        )
        if sink is not None:
            t["sink"] = sink
        values = _bound_values_nope(self.plan, t)
        if extra:
            values.update(extra)
        return (out, lse, o_lo), values

    def prebound_forward(
        self, q_latent, kv_latent, indices, topk_length, extra=None, sink=None
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[_Launch, ...]]:
        """``((out, lse, o_lo), launches)``: as :meth:`prepared_forward`, with every tensor operand converted to its
        tvm-ffi view now and the forward's stage entries bound to those values.  Each launch, issued by the caller
        inside its own FFI stream context, costs one binding call and nothing else: the packed entry issues the
        forward this way right after the index-preparation launch."""
        (out, lse, o_lo), values = self._forward_values(
            q_latent, kv_latent, indices, topk_length, extra, sink=sink
        )
        plan, values = self.plan, _ffi_values(values)
        launches = []
        for key in plan.forward_stages:
            e = plan.entries[key]
            launches.append(_Launch(key, e.launcher, e.run, values, e.grid))
        return (out, lse, o_lo), tuple(launches)

    def forward(self, q_latent, kv_latent, indices, topk_length, into=None, sink=None):
        outputs, launch = self.prepared_forward(
            q_latent, kv_latent, indices, topk_length, into=into, sink=sink
        )
        launch()
        return outputs

    def backward_operands(
        self,
        q_latent,
        kv_latent,
        indices,
        out,
        o_lo,
        lse,
        topk_length,
        dkv_acc=None,
        dkv_dst_map=None,
        check_dst_map=False,
        sink=None,
    ) -> dict[str, torch.Tensor]:
        """The backward's launch operands that are settled before its call: the saved tensors, the lengths (the
        binding's own vector without caller lengths), the ``sink`` of a plan with one and the caller's accumulator
        validated once (:func:`_check_dkv_acc`; ``check_dst_map`` synchronizes here).  :meth:`launch_backward` adds
        ``dout`` and the per-call buffers."""
        plan = self.plan
        t = dict(
            q_latent=q_latent,
            kv_latent=kv_latent,
            indices=indices,
            topk_length=topk_length if topk_length is not None else self.topk_length,
            out=out,
            lse=lse,
            o_lo=o_lo,
        )
        if sink is not None:
            t["sink"] = sink
        if plan.accumulate_dkv:
            if dkv_acc is None:
                raise RuntimeError(
                    "this binding accumulates the dK + dV gradient into dkv_acc and the call provides none"
                )
            t["dkv_acc"], _row_stride = _check_dkv_acc(
                dkv_acc,
                dkv_dst_map,
                plan.num_kv,
                check_dst_map=check_dst_map,
                min_cols=D_LATENT,
            )
            if dkv_dst_map is not None:
                t["dkv_dst_map"] = dkv_dst_map
        return t

    def launch_backward(
        self, operands: dict[str, torch.Tensor], dout: torch.Tensor
    ) -> tuple[Optional[torch.Tensor], ...]:
        """``(dq, dkv)`` -- ``(dq, dkv, dsink)`` for a plan with a sink -- over the settled ``operands``: the per-call
        buffers are allocated (one workspace of the plan's layout, the accumulator region from ``o_lo`` or that
        workspace, a fresh ``dkv``, and with a sink the fresh ``dsink`` and the zero-filled completion counter of
        its stage) and the launch values bound before the first launch; then the stages follow back to back, with
        no host work between the launches."""
        plan = self.plan
        T, S, device = plan.num_queries, plan.num_kv, dout.device
        dq = _alloc((T, NUM_HEADS, D_LATENT), torch.bfloat16, device)
        flat = _alloc((plan.call_layout["total"],), torch.uint8, device)
        t = dict(operands, dout=dout, dq_latent=dq)
        dkv = None
        if not plan.accumulate_dkv:
            # the fresh natural dkv: the integer accumulator of the main stage, rewritten as FP32 by the fold
            t["dkv"] = dkv = _alloc((S, D_LATENT), torch.float32, device)
        t.update(_scratch(plan, flat, t["o_lo"], layout=plan.call_layout))
        if plan.sink:
            # the sink gradient (written whole by its stage) and the stage's completion counter, which starts at
            # zero (its partials are any contents)
            t["dsink"] = _alloc((NUM_HEADS,), torch.float32, device)
            t["dsink_ticket"].zero_()
        self._run(_bound_values_nope(plan, t), plan.backward_order)
        if plan.sink:
            return dq, dkv, t["dsink"]
        return dq, dkv

    def backward(
        self,
        q_latent,
        kv_latent,
        indices,
        out,
        o_lo,
        lse,
        dout,
        topk_length,
        dkv_acc=None,
        dkv_dst_map=None,
        check_dst_map=False,
        sink=None,
    ):
        operands = self.backward_operands(
            q_latent,
            kv_latent,
            indices,
            out,
            o_lo,
            lse,
            topk_length,
            dkv_acc,
            dkv_dst_map,
            check_dst_map,
            sink,
        )
        return self.launch_backward(operands, dout)


def _check_empty_call_sink(
    sink: Optional[torch.Tensor], q_latent: torch.Tensor
) -> None:
    """The sink of a NoPE call without query rows: :func:`_check_sink` and the device of ``q_latent`` (such a call
    reaches no kernel, so like its other tensors it may live on the host)."""
    if sink is None:
        return
    _check_sink(sink)
    if sink.device != q_latent.device:
        raise ValueError("Expected sink on the device of q")


def _empty_forward_nope(
    q_latent, kv_latent, indices, topk_length, sink=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(out, lse, o_lo)`` of a NoPE call without query rows: validated, empty, neither bound nor launched."""
    validate_dsa_nope_inputs(
        q_latent, kv_latent, indices, topk_length, allow_empty_queries=True
    )
    _check_empty_call_sink(sink, q_latent)
    device = q_latent.device
    out = _alloc((0, NUM_HEADS, D_LATENT), torch.bfloat16, device)
    lse = _alloc((0, NUM_HEADS), torch.float32, device)
    return out, lse, _alloc((0, NUM_HEADS, D_LATENT), torch.bfloat16, device)


def _empty_backward_nope(
    q_latent,
    kv_latent,
    indices,
    out,
    o_lo,
    lse,
    dout,
    topk_length,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    check_dst_map: bool = False,
    sink: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], ...]:
    """Gradients of a NoPE call without query rows: empty ``dq``, a zero FP32 ``dkv`` (``None`` with ``dkv_acc``:
    nothing to accumulate) and, with a ``sink``, a zero FP32 ``dsink [64]`` (no row to sum); nothing launched."""
    validate_dsa_nope_inputs(
        q_latent, kv_latent, indices, topk_length, dout=dout, allow_empty_queries=True
    )
    _check_empty_call_sink(sink, q_latent)
    _check_output(out, "out", (0, NUM_HEADS, D_LATENT), torch.bfloat16)
    _check_output(o_lo, "o_lo", (0, NUM_HEADS, D_LATENT), torch.bfloat16)
    _check_output(lse, "lse", (0, NUM_HEADS), torch.float32)
    device, num_kv = q_latent.device, int(kv_latent.shape[0])
    dq = _alloc((0, NUM_HEADS, D_LATENT), torch.bfloat16, device)
    dkv = None
    if dkv_acc is not None:
        _check_dkv_acc(
            dkv_acc,
            dkv_dst_map,
            num_kv,
            check_dst_map=check_dst_map,
            min_cols=D_LATENT,
        )
    else:
        dkv = _alloc((num_kv, D_LATENT), torch.float32, device, zero=True)
    if sink is not None:
        return dq, dkv, _alloc((NUM_HEADS,), torch.float32, device, zero=True)
    return dq, dkv


def forward_nope(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    derive_topk_length: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    o_lo: Optional[torch.Tensor] = None,
    sink: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NoPE forward pass: ``(out, lse, o_lo)``.

    ``q_latent`` BF16 ``[T, 64, 512]``, ``kv_latent`` BF16 ``[S, 512]`` or ``[S, 1, 512]`` (the shared latent,
    K = V), ``indices`` int32 ``[T, K_slots]`` global key rows (any ``K_slots >= 1``; ``-1`` / ``>= S`` invalid).
    ``softmax_scale`` defaults to 1/16.  A fully masked row gives ``out = 0`` and ``lse = -inf``.  Allocates the
    outputs (or writes the given ``out`` / ``lse`` / ``o_lo``, all three or none) and launches over the remembered
    plan of the input geometry; a call without query rows returns empty outputs without launching.
    ``topk_length`` / ``derive_topk_length`` as in :func:`forward`.  ``sink``: an optional trainable per-head sink,
    FP32 ``[64]`` on the device of ``q_latent`` (:func:`_check_sink`), added unscaled to every row's softmax
    denominator as ``exp(sink[h])`` with no value: ``lse`` includes it, ``out`` / ``o_lo`` come from the sink-aware
    FP32 sum, and a fully masked row gives ``out = 0`` and ``lse = sink[h]`` (``-inf`` for a ``-inf`` sink).  The
    sink build is one fixed-order kernel too: its outputs repeat bit for bit.
    """
    kv_latent = _kv_latent_rows(kv_latent)
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    given = [t is not None for t in (out, lse, o_lo)]
    if any(given) and not all(given):
        raise ValueError("pass all of out, lse and o_lo, or none of them")
    if _no_query_rows(q_latent):
        return _empty_forward_nope(q_latent, kv_latent, indices, topk_length, sink)
    scale = NOPE_SOFTMAX_SCALE if softmax_scale is None else float(softmax_scale)
    key = forward_binding_key_nope(
        q_latent, kv_latent, indices, topk_length, scale, derive_topk_length, sink
    )
    binding = _binding(
        key,
        lambda: _plan_nope(
            q_latent,
            kv_latent,
            indices,
            topk_length=topk_length,
            dout=None,
            softmax_scale=scale,
            outputs={},
            backward=False,
            key_passes=None,
            derive_topk_length=derive_topk_length,
            sink=sink,
        ),
        _NopeBinding,
    )
    into = None
    if all(given):
        num_queries = binding.plan.num_queries
        _check_output(out, "out", (num_queries, NUM_HEADS, D_LATENT), torch.bfloat16)
        _check_output(lse, "lse", (num_queries, NUM_HEADS), torch.float32)
        _check_output(o_lo, "o_lo", (num_queries, NUM_HEADS, D_LATENT), torch.bfloat16)
        into = (out, lse, o_lo)
    return binding.forward(
        q_latent, kv_latent, indices, topk_length, into=into, sink=sink
    )


def backward_nope(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    o_lo: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[torch.Tensor] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    o_lo_scratch: bool = False,
    sink: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], ...]:
    """NoPE backward pass from the saved forward outputs: ``(dq, dkv)``, or ``(dq, dkv, dsink)`` with a ``sink``.

    ``dq`` is BF16 ``[T, 64, 512]`` (summed in a fixed tile order, written once per row).  ``dkv`` is the combined
    gradient of the shared latent, ``dK + dV``, natural layout, FP32 ``[S, 512]``, accumulated as integers (see the
    module header):

    * fresh (default, ``dkv_acc=None``): a new buffer filled by this call;
    * accumulate (``dkv_acc`` FP32 ``[S_dst, >= 512]``, row stride a multiple of 4 and ``>= 512``, 16-byte base;
      optional int32 ``[S]`` ``dkv_dst_map`` with the destination row of every key row, identity by default,
      repeated rows combine exactly): one FP32 addition per element into columns ``0:512`` of the caller's rows,
      and ``dkv`` is ``None``.  The caller owns the zeroing.

    ``dout`` may be a head-major view (strides ``[512, T * 512, 1]``) or any strided ``[T, 64, 512]`` view the
    layout rules admit: it is read in place (no host copy; the delta stage takes its token / head strides).
    ``check_dst_map``, ``o_lo_scratch``, ``key_passes`` and ``num_segments`` as in :func:`backward` (the key-range
    passes over the NoPE record's policy, which never plans a second pass: ``key_passes > 1`` asks for them; dK/dV
    keep the bits of one pass); ``dkv_direct`` is accepted for parity with the non-deterministic package (validated,
    otherwise unused).  ``sink``: the FP32 ``[64]`` sink the forward (:func:`forward_nope`) ran with, whose ``lse``
    includes it; the stages read that ``lse`` unchanged, and the sink-gradient stage runs once over all ``T`` rows
    right after the delta stage and returns ``dsink [64] = -sum_t exp(sink - lse[t]) * delta[t]`` in FP32
    (``delta = <dout, out + o_lo>``): a fixed chunk partition of the rows and one fixed-order sum, so ``dsink``
    repeats bit for bit and does not depend on the SM count, the grid or the key passes.  A row without a valid
    slot and a ``-inf`` sink head contribute exactly 0.  A call without query rows returns an empty ``dq`` and a
    zero ``dkv`` (``None`` with ``dkv_acc``), plus a zero ``dsink`` with a ``sink``, without launching.
    """
    kv_latent = _kv_latent_rows(kv_latent)
    if dkv_dst_map is not None and dkv_acc is None:
        raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
    _check_key_passes(key_passes, int(kv_latent.shape[0]))
    _check_dkv_direct(dkv_direct)
    if _no_query_rows(q_latent):
        return _empty_backward_nope(
            q_latent,
            kv_latent,
            indices,
            out,
            o_lo,
            lse,
            dout,
            topk_length,
            dkv_acc,
            dkv_dst_map,
            check_dst_map,
            sink,
        )
    scale = NOPE_SOFTMAX_SCALE if softmax_scale is None else float(softmax_scale)
    key = backward_binding_key_nope(
        q_latent,
        kv_latent,
        indices,
        out,
        o_lo,
        lse,
        dout,
        topk_length,
        scale,
        key_passes=key_passes,
        num_segments=num_segments,
        dkv_acc=dkv_acc,
        dkv_dst_map=dkv_dst_map,
        o_lo_scratch=o_lo_scratch,
        sink=sink,
    )
    binding = _binding(
        key,
        lambda: _plan_nope(
            q_latent,
            kv_latent,
            indices,
            topk_length=topk_length,
            dout=dout,
            softmax_scale=scale,
            outputs=dict(out=out, lse=lse, o_lo=o_lo),
            backward=True,
            key_passes=key_passes,
            dkv_acc=dkv_acc,
            dkv_dst_map=dkv_dst_map,
            num_segments=num_segments,
            dkv_direct=dkv_direct,
            check_dst_map=check_dst_map,
            o_lo_scratch=o_lo_scratch,
            sink=sink,
        ),
        _NopeBinding,
    )
    return binding.backward(
        q_latent,
        kv_latent,
        indices,
        out,
        o_lo,
        lse,
        dout,
        topk_length,
        dkv_acc,
        dkv_dst_map,
        check_dst_map,
        sink,
    )


class CakeDSASparseAttentionDetNopeFunction(torch.autograd.Function):
    """Autograd wrapper of the NoPE program: saves every tensor the backward reads and settles the rest of it at
    forward time (:class:`_NopeBackwardPrep`).

    Thirteen forward inputs ``(q_latent, kv_latent, indices, topk_length, softmax_scale, key_passes, dkv_acc,
    dkv_dst_map, num_segments, derive_topk_length, dkv_direct, check_dst_map, sink)`` -- ``sink`` last and optional,
    so a twelve-argument ``apply`` stays valid; returns ``(out, lse)``.  With
    ``derive_topk_length`` (the public entry's call without caller lengths; ``topk_length`` is then ``None``) the
    route follows the table size (:func:`nope_flat_index_mode`): below :data:`NOPE_CONVERT_SLOT_LIMIT` slots one
    launch of the forward over the caller's rows as given, deriving each row's length (the last valid slot + 1)
    into a fresh ``[T]`` vector, and the backward reads the caller's ``indices`` tensor with that vector -- the
    rows are then a saved tensor, so autograd rejects an in-place edit of ``indices`` between the forward and the
    backward (the stage route saves a fresh buffer and does not); at or above the limit the forward compacts the
    rows through the index-preparation stage's flat mode (:func:`_flat_forward_nope`) and the backward reads the
    compacted rows and their counts.  Otherwise the caller's rows and lengths reach both kernels as given
    (:func:`forward_nope`).  The backward returns ``(dq, dkv)`` for ``q_latent`` / ``kv_latent`` (``dkv`` is
    ``None`` when it went into ``dkv_acc``), ``dsink`` for a ``sink`` (FP32 ``[64]``: the forward runs the sink build
    and the backward the sink-gradient stage, see :func:`backward_nope`) and no gradient for the other inputs.  The
    FP32 ``dkv`` of
    :func:`backward_nope` reaches a BF16 ``kv_latent`` leaf as BF16: the autograd engine casts a gradient to the
    leaf's dtype.  The FP32 contract therefore holds through ``dkv_acc`` -- a tensor (validated when the forward
    binds it; ``check_dst_map=True`` synchronizes there) or a zero-argument callable producing the accumulator, or
    an ``(accumulator, dkv_dst_map)`` pair, at backward time (:data:`DkvAccSource`; validated then) -- the eager
    :func:`backward_nope` and the prepared runner.  Seven tensors are saved in a fixed order (``q_latent, kv_latent,
    out, lse, o_lo, indices, topk_length`` -- a zero-size placeholder when the lengths are absent), and an eighth,
    the caller's ``sink``, for a call with a sink (a reference to the caller's 256-byte parameter: the only retained
    state a sink adds): under non-reentrant activation checkpointing they are released after the forward and
    recomputed, and the ``ctx`` keeps nothing else of size; a tensor ``dkv_acc`` / ``dkv_dst_map`` is caller-owned
    and stays on the node (the prep).  The backward uses the storage of the saved ``o_lo`` for its accumulator
    region; a second backward through the same graph first runs the forward again into the saved ``out`` / ``lse``
    / ``o_lo`` over the saved rows, with the saved ``sink`` (the same bits).
    """

    @staticmethod
    def forward(
        ctx,
        q_latent,
        kv_latent,
        indices,
        topk_length,
        softmax_scale,
        key_passes=None,
        dkv_acc=None,
        dkv_dst_map=None,
        num_segments=1,
        derive_topk_length=False,
        dkv_direct=None,
        check_dst_map=False,
        sink=None,
    ):
        _check_key_passes(key_passes, int(_kv_latent_rows(kv_latent).shape[0]))
        _check_dkv_direct(dkv_direct)
        num_rows = int(q_latent.shape[0])
        # the replay of a consumed o_lo derives the lengths again (into a temporary) only on the small-table route
        replay_derive = False
        if derive_topk_length and topk_length is None and num_rows > 0:
            small = (
                indices.dim() == 2
                and nope_flat_index_mode(num_rows, int(indices.shape[1])) == "mask"
            )
            if small:
                # the small-table route: one launch over the caller's rows as given; the forward derives each
                # row's length (last valid slot + 1) into the fresh vector the backward reads with those rows
                topk_length = _alloc((num_rows,), torch.int32, q_latent.device)
                out, lse, o_lo = forward_nope(
                    q_latent,
                    kv_latent,
                    indices,
                    topk_length=topk_length,
                    softmax_scale=softmax_scale,
                    derive_topk_length=True,
                    sink=sink,
                )
                replay_derive = True
            else:
                out, lse, o_lo, indices, topk_length = _flat_forward_nope(
                    q_latent, kv_latent, indices, softmax_scale, sink
                )
        else:
            out, lse, o_lo = forward_nope(
                q_latent,
                kv_latent,
                indices,
                topk_length=topk_length,
                softmax_scale=softmax_scale,
                derive_topk_length=derive_topk_length,
                sink=sink,
            )
            replay_derive = bool(derive_topk_length)
        ctx.set_materialize_grads(False)
        ctx.nope_prep = _NopeBackwardPrep(
            ctx,
            q_latent,
            kv_latent,
            indices,
            out,
            o_lo,
            lse,
            topk_length,
            softmax_scale,
            dkv_acc,
            dkv_dst_map,
            check_dst_map,
            replay_derive,
            key_passes=key_passes,
            num_segments=num_segments,
            sink=sink,
        )
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse=None):
        # one gradient per input ``apply`` received: twelve, or thirteen with the trailing ``sink`` argument
        inputs = len(ctx.needs_input_grad)
        if dlse is not None:
            raise NotImplementedError(
                "gradients through lse are not supported; only out is differentiable"
            )
        if dout is None:  # out unused downstream
            return (None,) * inputs
        grads = _nope_backward_from_ctx(ctx, dout)
        dsink = grads[2] if len(grads) > 2 else None
        return grads[:2] + (None,) * 10 + (dsink,) * (inputs - 12)


class _NopeBackwardPrep:
    """What the NoPE autograd wrappers settle at forward time for their backward: the options, the presence flag of
    the lengths and the replay recipe of a consumed ``o_lo``.  The backward keys its binding by the tensors it
    receives (:func:`backward_binding_key_nope` over the saved tensors, ``dout`` and the accumulator), not by the
    forward's: the plan bakes the strides and start offset of the index rows, ``q_latent`` and ``kv_latent``, and a
    saved-tensor hook (``torch.autograd.graph.save_on_cpu``, an activation offloader) may hand them back in another
    layout -- a column slice or an offset view comes back contiguous at offset 0 -- so an eager and an offloaded
    step of one geometry each plan and run over their own layout.  It holds no produced tensor: the saved outputs,
    the index rows, ``o_lo`` and the lengths go through ``ctx.save_for_backward`` in one fixed order (seven
    tensors), so that under activation checkpointing nothing of size outlives the forward.  The caller-owned
    accumulator stays here -- a tensor ``dkv_acc`` (validated here, :func:`_check_dkv_acc`; ``check_dst_map``
    synchronizes here) with its pointer operand and ``dkv_dst_map`` in ``operands`` -- or as the zero-argument
    callable a deferred accumulator comes from, resolved and validated in the backward (:data:`DkvAccSource`).  A
    call with a sink saves the caller's ``sink`` as the eighth tensor.

    The backward uses the storage of the saved ``o_lo`` as scratch (``o_lo_spent``); a later backward of the same
    node (``retain_graph=True``) first runs the forward again over the saved rows into the saved ``out`` / ``lse`` /
    ``o_lo``: with the saved lengths, or -- ``replay_derive``, the small-table route -- deriving them again into a
    temporary -- and with the saved ``sink`` (the sink build: a replay without it would write a sink-free
    ``lse``).  The forward is one fixed-order kernel, so the replay writes the same bits."""

    __slots__ = (
        "softmax_scale",
        "check_dst_map",
        "has_topk_length",
        "dkv_acc",
        "dkv_dst_map",
        "dkv_acc_source",
        "operands",
        "replay_derive",
        "o_lo_spent",
        "key_passes",
        "num_segments",
        "has_sink",
    )

    def __init__(
        self,
        ctx,
        q_latent,
        kv_latent,
        indices,
        out,
        o_lo,
        lse,
        topk_length,
        softmax_scale,
        dkv_acc,
        dkv_dst_map,
        check_dst_map,
        replay_derive=False,
        *,
        key_passes=None,
        num_segments=1,
        sink=None,
    ):
        if dkv_dst_map is not None and dkv_acc is None:
            raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
        self.softmax_scale = float(softmax_scale)
        # what selects the backward's key-range passes (:func:`plan_key_passes`), validated by the caller
        self.key_passes = None if key_passes is None else int(key_passes)
        self.num_segments = int(num_segments)
        self.check_dst_map = bool(check_dst_map)
        self.replay_derive = bool(replay_derive)
        self.o_lo_spent = False
        acc_tensor = dkv_acc if isinstance(dkv_acc, torch.Tensor) else None
        self.operands = {}
        if acc_tensor is not None:
            # caller-owned: validated (and its map's values checked) now, the pointer operand bound now
            self.operands["dkv_acc"], _row_stride = _check_dkv_acc(
                acc_tensor,
                dkv_dst_map,
                int(kv_latent.shape[0]),
                check_dst_map=check_dst_map,
                min_cols=D_LATENT,
            )
            if dkv_dst_map is not None:
                self.operands["dkv_dst_map"] = dkv_dst_map
        elif dkv_acc is not None and not callable(dkv_acc):
            raise TypeError(
                "dkv_acc must be a float32 tensor or a zero-argument callable returning it"
            )
        self.dkv_acc, self.dkv_dst_map = acc_tensor, dkv_dst_map
        self.dkv_acc_source = None if acc_tensor is not None else dkv_acc
        self.has_topk_length = topk_length is not None
        self.has_sink = sink is not None
        ctx.save_for_backward(
            q_latent,
            kv_latent,
            out,
            lse,
            o_lo,
            indices,
            _saved_optional(topk_length, indices),
            *((sink,) if sink is not None else ()),
        )

    def _replay_forward(
        self, q_latent, kv_latent, indices, out, lse, o_lo, topk_length, sink=None
    ):
        """The forward again into the saved ``out`` / ``lse`` / ``o_lo`` (see the class docstring)."""
        lengths = topk_length
        if self.replay_derive:
            lengths = torch.empty_like(topk_length)
        forward_nope(
            q_latent,
            kv_latent,
            indices,
            topk_length=lengths,
            softmax_scale=self.softmax_scale,
            derive_topk_length=self.replay_derive,
            out=out,
            lse=lse,
            o_lo=o_lo,
            sink=sink,
        )

    def backward(self, saved, dout) -> tuple[Optional[torch.Tensor], ...]:
        q_latent, kv_latent, out, lse, o_lo, indices, topk_length = saved[:7]
        sink = saved[7] if self.has_sink else None
        topk_length = topk_length if self.has_topk_length else None
        dkv_acc, dst_map = _resolve_dkv_acc(
            self.dkv_acc if self.dkv_acc is not None else self.dkv_acc_source,
            self.dkv_dst_map,
        )
        if _no_query_rows(q_latent):
            return backward_nope(
                q_latent,
                kv_latent,
                indices,
                out,
                o_lo,
                lse,
                dout,
                topk_length=topk_length,
                softmax_scale=self.softmax_scale,
                dkv_acc=dkv_acc,
                dkv_dst_map=dst_map,
                sink=sink,
            )
        if self.o_lo_spent:
            self._replay_forward(
                q_latent, kv_latent, indices, out, lse, o_lo, topk_length, sink
            )
        # keyed by the saved tensors, which a saved-tensor hook may have handed back in another layout than the
        # forward's (see the class docstring)
        key = backward_binding_key_nope(
            q_latent,
            kv_latent,
            indices,
            out,
            o_lo,
            lse,
            dout,
            topk_length,
            self.softmax_scale,
            key_passes=self.key_passes,
            num_segments=self.num_segments,
            dkv_acc=dkv_acc,
            dkv_dst_map=dst_map,
            o_lo_scratch=True,
            sink=sink,
        )
        binding = _binding(
            key,
            lambda: _plan_nope(
                q_latent,
                kv_latent,
                indices,
                topk_length=topk_length,
                dout=dout,
                softmax_scale=self.softmax_scale,
                outputs=dict(out=out, lse=lse, o_lo=o_lo),
                backward=True,
                key_passes=self.key_passes,
                dkv_acc=dkv_acc,
                dkv_dst_map=dst_map,
                num_segments=self.num_segments,
                o_lo_scratch=True,
                sink=sink,
            ),
            _NopeBinding,
        )
        operands = dict(
            q_latent=q_latent,
            kv_latent=kv_latent,
            indices=indices,
            out=out,
            lse=lse,
            o_lo=o_lo,
            topk_length=topk_length if topk_length is not None else binding.topk_length,
        )
        if sink is not None:
            operands["sink"] = sink
        if self.dkv_acc is not None:
            # the tensor accumulator: validated and bound at forward time
            operands.update(self.operands)
        elif dkv_acc is not None:
            # a callable's result is validated here, including the map's values when asked for
            operands["dkv_acc"], _row_stride = _check_dkv_acc(
                dkv_acc,
                dst_map,
                int(kv_latent.shape[0]),
                check_dst_map=self.check_dst_map,
                min_cols=D_LATENT,
            )
            if dst_map is not None:
                operands["dkv_dst_map"] = dst_map
        self.o_lo_spent = True
        return binding.launch_backward(operands, dout)


def _nope_backward_from_ctx(ctx, dout) -> tuple[Optional[torch.Tensor], ...]:
    """``(dq, dkv)`` -- ``(dq, dkv, dsink)`` for a call with a sink -- of the NoPE autograd wrappers: the backward the
    forward settled (:class:`_NopeBackwardPrep`) over the saved tensors."""
    return ctx.nope_prep.backward(ctx.saved_tensors, dout)


def cake_dsa_sparse_attention_det_nope(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[DkvAccSource] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    num_segments: int = 1,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    sink: Optional[torch.Tensor] = None,
):
    """Autograd entry of the flat NoPE form (see :mod:`cake_pplx.cake_dsa_sparse_attention_det_train`).

    ``kv_latent`` is ``[S, 512]`` or its one-head form ``[S, 1, 512]`` (squeezed here; the gradient reaches the
    leaf through the view).  ``softmax_scale`` defaults to 1/16.  Without ``dkv_acc`` the ``kv_latent`` gradient
    of the autograd call is the FP32 ``dkv`` of :func:`backward_nope` cast by the autograd engine to the leaf's
    dtype (BF16 for a BF16 leaf); with ``dkv_acc`` the FP32 ``dK + dV`` is accumulated into it and the
    ``kv_latent`` gradient is ``None``.  ``dkv_acc`` is a tensor or a zero-argument callable producing it (or an
    ``(accumulator, dkv_dst_map)`` pair) at backward time (:data:`DkvAccSource`), so the accumulator need not exist
    at forward time; every tensor this call produces for the backward is saved through ``ctx.save_for_backward``
    (a tensor ``dkv_acc`` stays caller-owned on the node) and a checkpointed forward retains nothing of this call.
    ``key_passes``, ``dkv_dst_map``, ``num_segments``, ``dkv_direct`` and ``check_dst_map`` as in
    :func:`cake_dsa_sparse_attention_det`.  Without ``topk_length`` the route follows the table size
    (:func:`nope_flat_index_mode`).  Below :data:`NOPE_CONVERT_SLOT_LIMIT` slots the forward kernel alone reads the
    index rows (any row stride) as given and derives each row's length -- the last valid slot + 1 -- while it runs,
    into a ``[T]`` vector the backward reads with the caller's rows: one launch, a ``-1`` anywhere stays a masked
    slot at its position, and the caller's ``indices`` tensor is a saved tensor until the backward (autograd
    rejects an in-place edit of it in between).  At or above the limit the rows are compacted on device in one
    launch of the index-preparation stage right before the forward kernel: each row's valid keys (``0 <= idx <
    S``) first in ascending slot order, then ``-1``, with the valid count as the row's length -- into a fresh ``[T,
    K_slots]`` buffer and a ``[T]`` vector that the backward reads, so rows with ``-1`` holes cost their valid
    slots in both kernels and the caller's tensor is left untouched.  Hole-free rows give the same bytes on either
    route.  With ``topk_length`` the rows and lengths reach the kernels as given (slots ``>= topk_length[t]``
    invalid; work up to the last valid slot): callers with holes and lengths compact first with
    :func:`nope_compact_indices`.  ``sink``: an optional trainable per-head sink, FP32 ``[64]`` (see
    :func:`forward_nope`): the forward runs the sink build on either route, ``lse`` includes the sink, and the
    backward returns ``dsink`` as the gradient of ``sink`` (summed over all rows of the call in a fixed order).
    Every output repeats bit for bit for the same inputs, architecture and package version.
    """
    kv_latent = _kv_latent_rows(kv_latent)
    if softmax_scale is None:
        softmax_scale = NOPE_SOFTMAX_SCALE
    # without caller lengths the Function derives them (derive_topk_length): in-kernel below the slot limit, as
    # the counts of the flat stage at or above it
    derive = topk_length is None and q_latent.shape[0] > 0
    out, lse = CakeDSASparseAttentionDetNopeFunction.apply(
        q_latent,
        kv_latent,
        indices,
        topk_length,
        float(softmax_scale),
        key_passes,
        dkv_acc,
        dkv_dst_map,
        int(num_segments),
        derive,
        dkv_direct,
        check_dst_map,
        *((sink,) if sink is not None else ()),
    )
    return (out, lse) if return_lse else out


# ---------------------------------------------------------------------------
# Packed form: on-device index preparation
# ---------------------------------------------------------------------------

# The NoPE record's index-preparation stage (``"index_prep"``, first in the record's stage list: it runs before
# ``nope_fwd``): one warp per index row, INDEX_PREP_ROWS_PER_CTA rows per 128-thread CTA.  Under ``compact = 1`` it
# writes every row stably compacted (valid globalized keys first in ascending slot order, then ``-1``) and the
# valid count as the row's length, after the position cut of an optional ``length_in`` vector; ``compact = 0`` is
# the position-preserving rewrite with last valid slot + 1.  Its torch formulation, ``offset_gather_kv_indices``
# (``compact=True`` for the compacting mode), is the reference the tests hold the stage to and the rope varlen
# entry's fallback where the stage is not available.  The rope varlen entry launches the stage at every size; the
# NoPE entries launch it at or above :data:`NOPE_CONVERT_SLOT_LIMIT` slots without caller lengths -- the varlen
# entry also with caller lengths at every size, the flat entry with caller lengths never (the forward alone over
# the rows and lengths as given) -- and take the one-launch position-preserving forward below it
# (:func:`nope_varlen_index_mode`, :func:`nope_flat_index_mode`).
NOPE_INDEX_PREP_STAGE = "index_prep"
INDEX_PREP_ROWS_PER_CTA = 4
# Launch arguments a forward program that converts the per-document rows itself appends to its argument list
# (``cake_launch.STAGE_ARGS["nope_fwd"]``), in this order: the prefix sums, the global-row output the backward
# consumes, the document count and its search depth, the causal flag, and ``convert`` -- 0: global rows in, the
# per-document operands never read; :data:`NOPE_CONVERT_COMPACT` (1): per-document rows in, written to
# ``indices_out`` stably compacted (valid global keys first, then ``-1``) with the valid count as the length;
# :data:`NOPE_CONVERT_MASK` (2): per-document rows in, written to ``indices_out`` position-preserving (the global
# key or ``-1`` at the slot it came from) with the last valid slot + 1 as the length.  Both non-zero values derive
# the lengths in-kernel; the packed entry then needs no index-preparation launch.
NOPE_FWD_CONVERT_ARGS = (
    "cu_seqlens_q",
    "cu_seqlens_k",
    "indices_out",
    "num_docs",
    "search_iters",
    "causal",
    "convert",
)
NOPE_CONVERT_COMPACT = 1
NOPE_CONVERT_MASK = 2
# Index tables (``T x K_slots``) with fewer slots than this take the one-launch position-preserving forward: the
# rows reach the kernel as given (a ``-1`` anywhere stays a masked slot at its position) and the forward derives
# each row's length -- the last valid slot + 1 -- itself, so no host gap separates a preparation launch from the
# forward.  At or above the limit the compacting preparation stage runs first (valid keys first, the count as the
# length) and the forward follows over its rows back to back; on the varlen entry a caller ``topk_length`` takes
# the stage at every size (the cut it applies before compacting), on the flat entry it skips the stage (rows and
# lengths as given).  The rule reads the table size alone -- the host cannot see holes
# without a device sync -- so a small table with holes pays the position-preserving cost of its holes (bounded by
# its size); hole-free rows give the same bytes on either route.  The value is a measured crossover: the largest
# measured table at which the one-launch forward stays within 0.95x of the stage route on the eager forward and
# within 1.02x on the GPU-busy step, plus one, rounded up to the next power of two when the next measured table
# also stays within 1.02x on the GPU-busy step.  Measured on GB200 and GB300 (CUDA 13.4): tables up to 1024 x 512
# qualify and the two one-million-slot tables (4096 x 256, 1024 x 1024) meet the step gate, so the limit is 1 << 20.
NOPE_CONVERT_SLOT_LIMIT = 1 << 20
_INT32_MAX = 2**31 - 1


def index_prep_grid(num_rows: int) -> tuple[int, int, int]:
    """Launch grid of the index-preparation stage over ``num_rows`` index rows: one CTA per four rows."""
    return (max(1, -(-int(num_rows) // INDEX_PREP_ROWS_PER_CTA)), 1, 1)


def index_prep_search_iters(num_docs: int) -> int:
    """Bisection steps of the index-preparation kernel that always converge on a row's document among
    ``num_docs``: ``ceil(log2(num_docs)) + 1`` (``1`` for one document)."""
    return (max(int(num_docs), 1) - 1).bit_length() + 1


def nope_index_prep_available(device: Optional[torch.device] = None) -> bool:
    """Whether the NoPE record serves ``device`` with the index-preparation stage."""
    try:
        _, record = record_for(device, cake_jit.NOPE_PROGRAM)
    except NotImplementedError:
        return False
    return NOPE_INDEX_PREP_STAGE in record


def _rope_varlen_index_mode(
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    num_queries: int,
) -> str:
    """The rope varlen entry's index route: ``"index_prep"`` -- one launch of the NoPE record's index-preparation
    stage -- when the rows are int32 CUDA ``[T, K_slots]`` with ``T >= 1`` on a device the record serves with the
    stage and the prefix sums are contiguous int32 ``[num_docs + 1]`` tensors of one length (the stage's binding
    takes contiguous pointer operands); ``"torch"`` otherwise -- the twin ``offset_gather_kv_indices(...,
    compact=True)``, which accepts host tensors, ``T == 0`` and strided prefix sums and agrees with the stage
    bitwise.  Not :func:`varlen_index_mode`: its ``"kernel"`` branch is the NoPE forward's own conversion, which the
    frozen rope forward does not have."""
    if not gather_kv_indices.is_cuda or int(num_queries) < 1:
        return "torch"
    try:
        _check_gather_kv_indices(
            gather_kv_indices, cu_seqlens_q, cu_seqlens_k, int(num_queries)
        )
    except ValueError:
        return "torch"
    if int(gather_kv_indices.shape[1]) < 1 or any(
        cu.device != gather_kv_indices.device for cu in (cu_seqlens_q, cu_seqlens_k)
    ):
        return "torch"
    if not nope_index_prep_available(gather_kv_indices.device):
        return "torch"
    return "index_prep"


def nope_fwd_converts_indices() -> bool:
    """Whether the registered NoPE forward program converts per-document index rows itself: its launch argument
    list carries :data:`NOPE_FWD_CONVERT_ARGS`."""
    args = cake_launch.STAGE_ARGS.get(cake_jit.NOPE_FORWARD_STAGES[0], ())
    return all(name in args for name in NOPE_FWD_CONVERT_ARGS)


def _nope_arch(tensor: torch.Tensor) -> str:
    """Architecture tag of the NoPE record serving ``tensor``'s device; ``NotImplementedError`` for a host tensor or a
    device the record does not serve."""
    if not tensor.is_cuda:
        raise NotImplementedError(
            "the NoPE DSA sparse-attention training entries need CUDA tensors on a compute capability "
            "10.0 / 10.3 / 10.7 device"
        )
    record_for(tensor.device, cake_jit.NOPE_PROGRAM)
    return arch_for(tensor.device)


def _small_index_table(num_queries: int, topk: int) -> bool:
    """Whether a ``[num_queries, topk]`` index table is below :data:`NOPE_CONVERT_SLOT_LIMIT` slots."""
    return int(num_queries) * int(topk) < NOPE_CONVERT_SLOT_LIMIT


def nope_varlen_index_mode(
    num_queries: int, topk: int, *, caller_lengths: bool = False
) -> str:
    """The packed entry's index route for a ``[num_queries, topk]`` per-document index table, from its size alone
    (no device or registry access): ``"mask"`` -- the forward alone, in one launch, globalizes the rows
    position-preserving (the global key or ``-1`` at the slot it came from) into the rows the backward reads and
    derives each row's length as the last valid slot + 1 -- below :data:`NOPE_CONVERT_SLOT_LIMIT` slots without a
    caller ``topk_length``; ``"index_prep"`` -- one launch of the index-preparation stage, which compacts the rows
    (valid keys first, the count as the length), then the forward over its rows -- at or above the limit and always
    with caller lengths (the cut the stage applies before compacting; the one-launch forward takes no cut).  The
    compacting one-launch mode ``"kernel"`` is never selected by size: callers name it explicitly."""
    if caller_lengths:
        return "index_prep"
    return "mask" if _small_index_table(num_queries, topk) else "index_prep"


def nope_flat_index_mode(num_queries: int, topk: int) -> str:
    """The flat autograd entry's index route without caller lengths for a ``[num_queries, topk]`` table of global
    rows, the same size rule as :func:`nope_varlen_index_mode`: ``"mask"`` -- one launch of the forward over the
    caller's rows as given, deriving each row's length (the last valid slot + 1) into a fresh vector the backward
    reads with those rows -- below :data:`NOPE_CONVERT_SLOT_LIMIT` slots; ``"index_prep"`` -- the stage's flat mode
    compacts the rows into a fresh buffer with the valid counts, then the forward follows over them -- at or above
    it.  With caller lengths the flat entry launches the forward alone over the rows and lengths as given."""
    return "mask" if _small_index_table(num_queries, topk) else "index_prep"


def varlen_index_mode(
    gather_kv_indices: torch.Tensor, *, caller_lengths: bool = False
) -> str:
    """The route :func:`nope_varlen_index_mode` selects for ``gather_kv_indices`` (``[T, K_slots]`` on a served
    device), restricted to what the registered program offers: a program without the converting forward
    (:func:`nope_fwd_converts_indices`) takes ``"index_prep"`` at every size, one without the index-preparation
    stage takes ``"mask"`` at every size (never with caller lengths: only the stage applies a caller cut).  Raises
    ``NotImplementedError`` for a host tensor, a device the NoPE record does not serve, or a program with neither.
    The torch formulation :func:`offset_gather_kv_indices` is the tests' reference and the rope entry's fallback,
    not a runtime mode of the NoPE entries."""
    _nope_arch(gather_kv_indices)
    if gather_kv_indices.dim() != 2:
        raise ValueError("gather_kv_indices must be [T, K_slots]")
    num_rows, topk = (int(d) for d in gather_kv_indices.shape)
    preferred = nope_varlen_index_mode(num_rows, topk, caller_lengths=caller_lengths)
    converts = nope_fwd_converts_indices()
    record = cake_jit.record(cake_jit.NOPE_PROGRAM)
    if preferred == "mask" and converts:
        return "mask"
    if NOPE_INDEX_PREP_STAGE in record:
        return "index_prep"
    if converts and not caller_lengths:
        return "mask"
    if converts:
        raise NotImplementedError(
            "a caller-given topk_length with the converting NoPE forward needs the index-preparation stage "
            f"{NOPE_INDEX_PREP_STAGE!r}, which the registered program {cake_jit.NOPE_PROGRAM!r} does not carry"
        )
    raise NotImplementedError(
        f"the registered NoPE DSA training program {cake_jit.NOPE_PROGRAM!r} has neither the index-preparation "
        f"stage {NOPE_INDEX_PREP_STAGE!r} nor a forward that converts per-document index rows "
        f"(registered stages: {tuple(record.get('stages', ()))})"
    )


def _index_storage_alias(indices: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """``(flat view, element offset, row stride)`` of an int32 ``[T, K_slots]`` index tensor for the
    index-preparation kernel, which addresses its index operand as flat storage (row ``t`` at
    ``indices_offset + t * idx_stride``): the stride-1 view of the storage span the rows occupy, from the
    vector-aligned element at or below the tensor's start (:data:`POINTER_GRANULE`), and the offset of row 0 within
    it.  Any row stride is read in place -- a column slice of a wider index buffer included -- and the view is
    contiguous by construction (the FFI boundary takes contiguous tensors); each row itself must be contiguous
    (``stride(1) == 1``: a strided slot view such as ``[:, ::2]`` raises ``ValueError``)."""
    num_rows, topk = (int(d) for d in indices.shape)
    if topk > 1 and indices.stride(1) != 1:
        raise ValueError("gather_kv_indices rows must be contiguous (any row stride)")
    stride = int(indices.stride(0)) if num_rows > 1 else topk
    offset = indices.storage_offset() % POINTER_GRANULE
    span = offset + (num_rows - 1) * stride + topk
    view = indices.as_strided((span,), (1,), indices.storage_offset() - offset)
    return view, offset, stride


def _check_int32(name: str, value: int) -> int:
    if not -_INT32_MAX - 1 <= int(value) <= _INT32_MAX:
        raise ValueError(f"{name} = {value} does not fit the kernel's int32 argument")
    return int(value)


def _check_gather_kv_indices(
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    num_rows: Optional[int] = None,
) -> None:
    """Structure of the packed entry's index operands: int32 ``[T, K_slots]`` rows (``T == num_rows`` when given),
    each row contiguous (any row stride), and contiguous int32 ``[num_docs + 1]`` prefix sums of one length."""
    if (
        gather_kv_indices.ndim != 2
        or gather_kv_indices.dtype != torch.int32
        or (num_rows is not None and int(gather_kv_indices.shape[0]) != num_rows)
    ):
        raise ValueError("gather_kv_indices must be an int32 [T, topk] tensor")
    if gather_kv_indices.shape[1] > 1 and gather_kv_indices.stride(1) != 1:
        # the index preparation reads row t at indices_offset + t * idx_stride, one element per slot
        raise ValueError("gather_kv_indices rows must be contiguous (any row stride)")
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if cu.ndim != 1 or cu.dtype != torch.int32 or cu.numel() < 2:
            raise ValueError(f"{name} must be an int32 [num_docs + 1] tensor")
        if not cu.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError(
            "cu_seqlens_q and cu_seqlens_k must describe the same documents"
        )


def _check_index_rows(
    indices: torch.Tensor, name: str, topk_length: Optional[torch.Tensor] = None
) -> tuple[int, int]:
    """Structure of a global index operand the flat stage reads: int32 ``[T, K_slots]`` with contiguous rows (any
    row stride), ``K_slots >= 1``; an optional contiguous int32 ``[T]`` cut.  Returns ``(T, K_slots)``."""
    if indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError(f"{name} must be an int32 [T, K_slots] tensor")
    num_rows, topk = (int(d) for d in indices.shape)
    if topk <= 0:
        raise ValueError(f"{name} must have at least one slot per row (K_slots >= 1)")
    if indices.stride(1) != 1 or (num_rows > 1 and indices.stride(0) < topk):
        raise ValueError(f"{name} rows must be contiguous (any row stride)")
    if topk_length is not None and (
        topk_length.shape != (num_rows,)
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        raise ValueError("topk_length must be a contiguous int32 [T] tensor")
    return num_rows, topk


def _check_length_cut(topk_length: Optional[torch.Tensor], rows: torch.Tensor) -> None:
    """A caller cut for the index-preparation stage over the ``[T, K_slots]`` index ``rows``: ``None`` or a
    contiguous int32 ``[T]`` tensor on the rows' device.  The stage reads ``T`` lengths through the pointer and its
    binding checks no shape, so a shorter cut would be read past its end."""
    if topk_length is not None and (
        topk_length.shape != rows.shape[:1]
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
        or topk_length.device != rows.device
    ):
        raise ValueError(
            "topk_length must be a contiguous int32 [T] tensor on the device of the index rows"
        )


def _index_prep_launch(
    arch: str,
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    *,
    causal: bool,
    out: torch.Tensor,
    topk_length: torch.Tensor,
    compact: bool = False,
    length_in: Optional[torch.Tensor] = None,
    flat: bool = False,
    num_kv: Optional[int] = None,
) -> _Launch:
    """The bound launch (not yet issued; the caller provides the FFI stream context) of one index-preparation
    stage call over the index rows ``gather_kv_indices`` (int32 ``[T, K_slots]``, ``T >= 1``, any row stride, on a
    device the stage serves): the global key rows (invalid slots ``-1``) go to the caller's contiguous int32
    ``out [T, K_slots]``, the row lengths to the caller's int32 ``topk_length [T]``.

    Modes.  Document mode (``flat=False``): row ``t`` belongs to the last document ``n`` with ``cu_seqlens_q[n] <=
    t``; a slot is valid iff ``0 <= idx <= bound`` with the query's own key position as the bound under ``causal``
    and ``seqlen_k - 1`` otherwise, and maps to ``idx + cu_seqlens_k[n]``.  Flat mode (``flat=True``, ``has_docs =
    0``): the rows are global already, a slot is valid iff ``0 <= idx <= num_kv - 1``, the prefix sums are never
    read (the per-device inert constant stands in for them; ``causal`` is ignored).  ``compact=False``: the
    position-preserving rewrite, ``topk_length`` = last valid slot + 1 (bitwise :func:`offset_gather_kv_indices`).
    ``compact=True``: stable compaction -- the valid globalized keys first in ascending slot order, then ``-1`` to
    the end of the row -- and ``topk_length`` = the valid count (bitwise ``offset_gather_kv_indices(...,
    compact=True)``); a valid-first row is a byte-identical fixed point.  ``length_in`` (contiguous int32 ``[T]``,
    with ``compact`` only) is a position cut applied before compaction: slots at positions ``>= length_in[t]`` are
    invalid; without it the kernel receives the ``topk_length`` output pointer as the placeholder it never reads
    (``has_length_in = 0``)."""
    num_rows, topk = (int(d) for d in gather_kv_indices.shape)
    alias, offset, stride = _index_storage_alias(gather_kv_indices)
    for name, value in (
        ("T", num_rows),
        ("K_slots", topk),
        ("the index row stride", stride),
    ):
        _check_int32(name, value)
    if length_in is not None and not compact:
        raise ValueError("length_in is a cut before compaction: it needs compact=True")
    if flat:
        if num_kv is None:
            raise ValueError("the flat index-preparation mode needs num_kv")
        inert = _inert_cu_seqlens(gather_kv_indices.device)
        cu_seqlens_q = cu_seqlens_k = inert
        num_docs, search_iters, causal_flag = 1, 1, 0
        has_docs, flat_bound = 0, _check_int32("S", int(num_kv)) - 1
    else:
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise ValueError(
                "the document index-preparation mode needs both prefix sums"
            )
        num_docs = int(cu_seqlens_q.numel()) - 1
        search_iters, causal_flag = index_prep_search_iters(num_docs), int(bool(causal))
        has_docs, flat_bound = 1, 0
    values = dict(
        indices=alias,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        out=out,
        topk_length=topk_length,
        num_rows=num_rows,
        topk=topk,
        idx_stride=stride,
        indices_offset=offset,
        num_docs=num_docs,
        search_iters=search_iters,
        causal=causal_flag,
        has_docs=has_docs,
        flat_bound=flat_bound,
        write_out=1,
        compact=int(bool(compact)),
        length_in=length_in if length_in is not None else topk_length,
        has_length_in=int(length_in is not None),
    )
    # the grid is the stage's own rule (one CTA per four rows), given explicitly
    entry = _stage_entry(
        NOPE_INDEX_PREP_STAGE,
        arch,
        dict(num_queries=num_rows, num_kv=0, topk=topk),
        cake_jit.NOPE_PROGRAM,
        index_prep_grid(num_rows),
    )
    return _Launch(NOPE_INDEX_PREP_STAGE, entry.launcher, entry.run, values, entry.grid)


def _launch_index_prep(
    arch: str,
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    *,
    causal: bool,
    out: torch.Tensor,
    topk_length: torch.Tensor,
    compact: bool = False,
    length_in: Optional[torch.Tensor] = None,
    flat: bool = False,
    num_kv: Optional[int] = None,
) -> None:
    """:func:`_index_prep_launch` issued inside the FFI stream context of the index rows' device."""
    launch = _index_prep_launch(
        arch,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        causal=causal,
        out=out,
        topk_length=topk_length,
        compact=compact,
        length_in=length_in,
        flat=flat,
        num_kv=num_kv,
    )
    with _ffi_stream_context(_device_index(gather_kv_indices.device)):
        launch()


def _require_index_prep_stage() -> None:
    if NOPE_INDEX_PREP_STAGE not in cake_jit.record(cake_jit.NOPE_PROGRAM):
        raise NotImplementedError(
            f"the registered NoPE DSA training program {cake_jit.NOPE_PROGRAM!r} has no "
            f"index-preparation stage {NOPE_INDEX_PREP_STAGE!r}"
        )


def nope_globalize_indices(
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    causal: bool = False,
    compact: bool = False,
    topk_length: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(indices, topk_length)`` of per-document index rows in one launch of the index-preparation stage: the
    global key rows of ``gather_kv_indices`` (int32 ``[T, K_slots]``, any row stride; invalid slots ``-1``) under
    the rule of :func:`offset_gather_kv_indices` -- the query segment is the tail of its key prefix, ``causal``
    drops keys after the query's own position -- and the per-row ``topk_length``.  Pure integer work.  By default
    (``compact=False``) the rows keep their slot positions and the length is the last valid slot + 1: bitwise what
    ``offset_gather_kv_indices(..., causal=causal, return_topk_length=True)`` returns.  ``compact=True`` compacts
    every row stably (valid keys first in ascending slot order, then ``-1``) and returns the valid counts, after the
    position cut of an optional caller ``topk_length`` (contiguous int32 ``[T]``; slots at positions ``>=
    topk_length[t]`` are invalid): bitwise ``offset_gather_kv_indices(..., causal=causal, compact=True,
    topk_length=topk_length, return_topk_length=True)``.  The public varlen entries take the compacting form.
    ``T == 0`` returns empty results without a launch; otherwise the device must be served by the NoPE record with
    the stage (``NotImplementedError``).  The prefix sums are checked for structure here (contiguous int32
    ``[num_docs + 1]``) and for their values by :func:`validate_cu_seqlens`; a violation that passes is not
    detected on device (a row past ``cu_seqlens_q[-1]`` is assigned to the last document).
    """
    _check_gather_kv_indices(gather_kv_indices, cu_seqlens_q, cu_seqlens_k)
    num_rows, topk = (int(d) for d in gather_kv_indices.shape)
    if topk_length is not None and not compact:
        raise ValueError(
            "topk_length is a cut before compaction: it needs compact=True"
        )
    if topk_length is not None and (
        topk_length.shape != (num_rows,)
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        raise ValueError("topk_length must be a contiguous int32 [T] tensor")
    device = gather_kv_indices.device
    if num_rows == 0:
        return _alloc((0, topk), torch.int32, device), _alloc((0,), torch.int32, device)
    arch = _nope_arch(gather_kv_indices)
    _require_index_prep_stage()
    out = _alloc((num_rows, topk), torch.int32, device)
    lengths = _alloc((num_rows,), torch.int32, device)
    _launch_index_prep(
        arch,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        causal=causal,
        out=out,
        topk_length=lengths,
        compact=compact,
        length_in=topk_length,
    )
    return out, lengths


def nope_compact_indices(
    indices: torch.Tensor,
    num_kv: int,
    *,
    topk_length: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rows, counts)``: global index rows stably compacted in one launch of the index-preparation stage's flat
    mode -- the recipe for the kernel-level entries (:func:`forward_nope` / :func:`backward_nope`,
    :func:`prepare_dsa_nope_train`) and the flat autograd entry with caller lengths, which consume rows as given.

    ``indices``: int32 ``[T, K_slots]`` global key rows (any row stride, read in place; ``-1`` or ``>= num_kv``
    invalid).  Row ``t`` of ``rows`` (contiguous int32 ``[T, K_slots]``) holds the valid keys of the input row in
    ascending slot order, then ``-1``; ``counts[t]`` (int32 ``[T]``) is their number, the ``topk_length`` to pass
    with the rows.  A caller ``topk_length`` (contiguous int32 ``[T]``) is a position cut applied first: slots at
    positions ``>= topk_length[t]`` are invalid.  Valid-first rows come back byte-identical with ``counts`` = last
    valid slot + 1.  ``out`` / ``counts`` receive the results in place when given (contiguous, the right shape and
    dtype); otherwise fresh tensors are allocated before the launch.  Nothing synchronizes with the device and the
    launch is a plain stage launch, so a capturing caller passes its own buffers.  ``T == 0`` returns (the) empty
    results without a launch; otherwise the device must be served by the NoPE record with the stage
    (``NotImplementedError``).  Bitwise ``offset_gather_kv_indices(indices, [0, T], [0, num_kv], compact=True,
    topk_length=topk_length, return_topk_length=True)``.
    """
    num_rows, topk = _check_index_rows(indices, "indices", topk_length)
    if int(num_kv) < 1:
        raise ValueError("num_kv must hold at least one key row (S > 0)")
    _check_output(out, "out", (num_rows, topk), torch.int32)
    _check_output(counts, "counts", (num_rows,), torch.int32)
    device = indices.device
    if out is None:
        out = _alloc((num_rows, topk), torch.int32, device)
    if counts is None:
        counts = _alloc((num_rows,), torch.int32, device)
    if num_rows == 0:
        return out, counts
    arch = _nope_arch(indices)
    _require_index_prep_stage()
    _launch_index_prep(
        arch,
        indices,
        None,
        None,
        causal=False,
        out=out,
        topk_length=counts,
        compact=True,
        length_in=topk_length,
        flat=True,
        num_kv=int(num_kv),
    )
    return out, counts


def _packed_forward_nope(
    q_latent,
    kv_latent,
    gather_kv_indices,
    cu_seqlens_q,
    cu_seqlens_k,
    causal,
    topk_length,
    softmax_scale,
    mode,
    sink=None,
):
    """The packed forward over per-document index rows, ``(out, lse, o_lo, indices, lengths)``: the plan, the
    outputs and the launch values are settled before the first launch.  ``mode == "index_prep"`` issues the
    preparation launch (``compact = 1``: every row stably compacted -- its valid globalized keys first in ascending
    slot order, then ``-1`` -- after the position cut of a caller ``topk_length`` passed as ``length_in``) into the
    fresh ``indices`` / ``lengths`` (the valid counts) and then the forward from pre-converted operands
    (:meth:`_NopeBinding.prebound_forward`) with nothing else in between; the forward reads the stage's rows and
    counts whether or not the caller gave lengths.  ``mode == "mask"`` lets the forward convert the rows itself in
    its single launch (``convert = NOPE_CONVERT_MASK``): its scan lanes write the position-preserving global rows
    to ``indices`` -- the global key or ``-1`` at the slot it came from, so a hole stays a masked slot -- and the
    last valid slot + 1 to ``lengths``; no caller cut.  ``mode == "kernel"`` is the compacting single launch
    (``convert = NOPE_CONVERT_COMPACT``): the scan lanes write the same stable compaction and valid counts as the
    stage (bitwise); no caller cut, never selected by size.  ``indices`` (global key rows in the order the forward
    processed them) and ``lengths`` are what the backward reads on every route.  ``sink``: the forward of every
    route is the sink build."""
    arch = _nope_arch(gather_kv_indices)
    num_rows, topk = int(q_latent.shape[0]), int(gather_kv_indices.shape[1])
    device = q_latent.device
    scale = float(softmax_scale)
    indices = _alloc(
        (num_rows, topk), torch.int32, device
    )  # the global key rows: the backward's operand
    derived = _alloc(
        (num_rows,), torch.int32, device
    )  # the row lengths the conversion writes (valid counts, or last valid + 1 in mask mode)
    if mode in ("mask", "kernel"):
        # the forward reads the per-document rows (any row stride) and writes the global rows and the row
        # lengths itself (a non-zero ``convert`` derives the lengths: the entry selects these modes without
        # caller lengths)
        if topk_length is not None:
            raise ValueError(
                "the converting NoPE forward derives the row lengths itself: no caller topk_length in "
                f"{mode} mode"
            )
        num_docs = int(cu_seqlens_q.numel()) - 1
        plan_indices, derive = gather_kv_indices, True
        extra = dict(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            indices_out=indices,
            num_docs=num_docs,
            search_iters=index_prep_search_iters(num_docs),
            causal=int(bool(causal)),
            convert=NOPE_CONVERT_MASK if mode == "mask" else NOPE_CONVERT_COMPACT,
        )
    elif mode == "index_prep":
        plan_indices, derive, extra = indices, False, None
        if topk_length is not None and (
            topk_length.shape != (num_rows,)
            or topk_length.dtype != torch.int32
            or not topk_length.is_contiguous()
        ):
            raise ValueError("topk_length must be a contiguous int32 [T] tensor")
    else:
        raise ValueError(
            f"unknown NoPE index mode {mode!r}: expected 'mask', 'index_prep' or 'kernel'"
        )
    lengths = derived
    key = forward_binding_key_nope(
        q_latent, kv_latent, plan_indices, lengths, scale, derive, sink
    )
    binding = _binding(
        key,
        lambda: _plan_nope(
            q_latent,
            kv_latent,
            plan_indices,
            topk_length=lengths,
            dout=None,
            softmax_scale=scale,
            outputs={},
            backward=False,
            key_passes=None,
            derive_topk_length=derive,
            sink=sink,
        ),
        _NopeBinding,
    )
    if extra is not None:  # the one-launch modes
        (out, lse, o_lo), launch = binding.prepared_forward(
            q_latent, kv_latent, plan_indices, lengths, extra, sink=sink
        )
        launch()
        return out, lse, o_lo, indices, lengths
    # the preparation route: every allocation, launch value and operand conversion of both launches first, then
    # -- inside one stream context -- the stage launch and the pre-bound forward launch with nothing in between
    # (the forward's binding call is all that separates them, so it hides behind the stage's kernel)
    (out, lse, o_lo), launches = binding.prebound_forward(
        q_latent, kv_latent, indices, lengths, sink=sink
    )
    prep = _index_prep_launch(
        arch,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        causal=causal,
        out=indices,
        topk_length=derived,
        compact=True,
        length_in=topk_length,
    )
    with _ffi_stream_context(_device_index(device)):
        prep()
        for launch in launches:
            launch()
    return out, lse, o_lo, indices, lengths


def _flat_forward_nope(q_latent, kv_latent, indices, softmax_scale, sink=None):
    """The flat autograd entry's forward without caller lengths, ``(out, lse, o_lo, indices_c, counts)``: the
    stage branch of :func:`_packed_forward_nope` in the stage's flat mode -- one launch compacts the caller's global
    rows (any row stride, read in place) stably into the fresh contiguous ``indices_c [T, K_slots]`` with the valid
    counts in ``counts [T]``, then the pre-bound forward follows over them with nothing in between; the backward
    reads the same two tensors.  Rows with ``-1`` holes therefore cost their valid slots in both kernels; valid-first
    rows are byte-identical to the input with ``counts`` = last valid slot + 1.  Both buffers are allocated before
    the first launch and nothing synchronizes with the device.  The forward plan is that of a kernel-level call over
    contiguous rows with lengths (``has_topk_length = 1, derive_length = 0``): the same geometry shares the binding,
    since neither the key nor the plan depends on tensor contents.  ``sink``: the forward is the sink build."""
    arch = _nope_arch(indices)
    _require_index_prep_stage()
    num_rows, topk = _check_index_rows(indices, "indices")
    if num_rows != int(q_latent.shape[0]):
        raise ValueError("indices must be an int32 [T, K_slots] tensor")
    device = q_latent.device
    scale = float(softmax_scale)
    indices_c = _alloc((num_rows, topk), torch.int32, device)
    counts = _alloc((num_rows,), torch.int32, device)
    key = forward_binding_key_nope(
        q_latent, kv_latent, indices_c, counts, scale, False, sink
    )
    binding = _binding(
        key,
        lambda: _plan_nope(
            q_latent,
            kv_latent,
            indices_c,
            topk_length=counts,
            dout=None,
            softmax_scale=scale,
            outputs={},
            backward=False,
            key_passes=None,
            derive_topk_length=False,
            sink=sink,
        ),
        _NopeBinding,
    )
    (out, lse, o_lo), launches = binding.prebound_forward(
        q_latent, kv_latent, indices_c, counts, sink=sink
    )
    prep = _index_prep_launch(
        arch,
        indices,
        None,
        None,
        causal=False,
        out=indices_c,
        topk_length=counts,
        compact=True,
        flat=True,
        num_kv=int(kv_latent.shape[0]),
    )
    with _ffi_stream_context(_device_index(device)):
        prep()
        for launch in launches:
            launch()
    return out, lse, o_lo, indices_c, counts


class CakeDSASparseAttentionDetNopeVarlenFunction(torch.autograd.Function):
    """Autograd wrapper of the packed NoPE form with on-device index preparation.

    Sixteen forward inputs ``(q_latent, kv_latent, gather_kv_indices, cu_seqlens_q, cu_seqlens_k, causal,
    topk_length, softmax_scale, key_passes, dkv_acc, dkv_dst_map, num_segments, dkv_direct, check_dst_map,
    mode, sink)`` -- ``sink`` last and optional, so a fifteen-argument ``apply`` stays valid; returns ``(out, lse)``.  The forward turns the per-document rows into global key rows on device --
    ``mode == "mask"`` (below :data:`NOPE_CONVERT_SLOT_LIMIT` slots without caller lengths): the forward kernel
    alone, in one launch, writes the position-preserving global rows (the global key or ``-1`` at the slot it
    came from) to a fresh ``indices [T, K_slots]`` and the last valid slot + 1 to the lengths; ``mode ==
    "index_prep"``: one launch of the index-preparation stage into the fresh ``indices`` and the row lengths,
    every row stably compacted (valid keys first, then ``-1``; the length is the valid count) after the position
    cut of a caller ``topk_length``, then the forward kernel with no host work in between; ``mode == "kernel"``
    (explicit only): the forward kernel writes the same compacted rows and counts as the stage itself.  On every
    route the plan lookup, the output allocation and the forward's launch values are prepared before the first
    launch, and nothing on the path synchronizes with the device.  The backward is that of
    :class:`CakeDSASparseAttentionDetNopeFunction` over the saved global rows and lengths -- the rows in the order the
    forward processed them, so forward and backward see the same slots (the stage's rows and counts on the
    ``"index_prep"`` route, also with caller lengths): every produced
    operand of the backward goes through ``ctx.save_for_backward`` and a tensor ``dkv_acc`` stays caller-owned on
    the node, so a checkpointed forward retains nothing; ``dkv_acc`` may be a callable resolved at backward time
    (:data:`DkvAccSource`).  With a ``sink`` (FP32 ``[64]``) the forward of every route is the sink build, the
    caller's ``sink`` is saved as the eighth tensor, and the backward returns ``dsink`` (summed over all packed rows
    of the call) as its gradient, as in :class:`CakeDSASparseAttentionDetNopeFunction`.
    """

    @staticmethod
    def forward(
        ctx,
        q_latent,
        kv_latent,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        causal,
        topk_length,
        softmax_scale,
        key_passes=None,
        dkv_acc=None,
        dkv_dst_map=None,
        num_segments=1,
        dkv_direct=None,
        check_dst_map=False,
        mode="index_prep",
        sink=None,
    ):
        _check_key_passes(key_passes, int(kv_latent.shape[0]))
        _check_dkv_direct(dkv_direct)
        out, lse, o_lo, indices, lengths = _packed_forward_nope(
            q_latent,
            kv_latent,
            gather_kv_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            causal,
            topk_length,
            softmax_scale,
            mode,
            sink,
        )
        scale = float(softmax_scale)
        ctx.set_materialize_grads(False)
        ctx.nope_prep = _NopeBackwardPrep(
            ctx,
            q_latent,
            kv_latent,
            indices,
            out,
            o_lo,
            lse,
            lengths,
            scale,
            dkv_acc,
            dkv_dst_map,
            check_dst_map,
            key_passes=key_passes,
            num_segments=num_segments,
            sink=sink,
        )
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse=None):
        # one gradient per input ``apply`` received: fifteen, or sixteen with the trailing ``sink`` argument
        inputs = len(ctx.needs_input_grad)
        if dlse is not None:
            raise NotImplementedError(
                "gradients through lse are not supported; only out is differentiable"
            )
        if dout is None:  # out unused downstream
            return (None,) * inputs
        grads = _nope_backward_from_ctx(ctx, dout)
        dsink = grads[2] if len(grads) > 2 else None
        return grads[:2] + (None,) * 13 + (dsink,) * (inputs - 15)


def cake_dsa_sparse_attention_det_nope_varlen(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    *,
    causal: bool = False,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    key_passes: Optional[int] = None,
    dkv_acc: Optional[DkvAccSource] = None,
    dkv_dst_map: Optional[torch.Tensor] = None,
    dkv_direct: Optional[bool] = None,
    check_dst_map: bool = False,
    check_cu_seqlens: bool = False,
    sink: Optional[torch.Tensor] = None,
):
    """Packed multi-document NoPE form: per-document key indices are turned into global key rows on device and
    the flat kernels run over the packed rows.  The route follows the table size (:func:`nope_varlen_index_mode`).
    Below :data:`NOPE_CONVERT_SLOT_LIMIT` slots, without caller lengths, the forward kernel alone converts the
    rows in its single launch, position-preserving: the global key or ``-1`` at the slot it came from -- bitwise
    ``offset_gather_kv_indices(...)`` -- and each row's length is its last valid slot + 1, so a ``-1`` before the
    last valid key stays a masked slot the kernels process (small tables pay that for their holes).  At or above
    the limit, and always with a caller ``topk_length``, one launch of the record's index-preparation stage runs
    right before the forward kernel and compacts each row stably: its valid keys come first in ascending slot
    order, then ``-1``, and the row's length is its valid count -- bitwise ``offset_gather_kv_indices(...,
    compact=True)`` -- so rows with ``-1`` holes cost their valid slots in the forward and the backward.  Rows whose
    valid slots already come first give the same bytes on both routes.  A caller ``topk_length`` is a position cut
    applied before compaction (slots at positions ``>= topk_length[t]`` are invalid regardless of content); the
    kernels then read the compacted rows and their counts.  Query and key
    segment lengths may differ (the query segment is the tail of its key prefix); ``causal=True`` also drops
    selected keys after the query's own position ``(seqlen_k - seqlen_q) + local_q``.  ``max_seqlen_q/k`` are
    accepted for signature parity and not used on the host.  Every call checks the structure of the prefix sums (contiguous int32
    ``[num_docs + 1]`` of one length) and nothing on the path synchronizes with the device; ``check_cu_seqlens=True``
    also checks their values (:func:`validate_cu_seqlens`: start at 0, non-decreasing, ``cu_seqlens_q[-1] == T``,
    ``cu_seqlens_k[-1] == S``, ``seqlen_q <= seqlen_k`` per document) at the cost of one blocking device-to-host
    copy before any launch (skipped during CUDA-graph capture); the default leaves those invariants to the caller,
    as a violation is otherwise not detected on device.  Other arguments as in
    :func:`cake_dsa_sparse_attention_det_nope`.  The backward replays the forward over the saved global rows and
    lengths when it runs a second time through the same graph (``retain_graph=True``; see
    :class:`CakeDSASparseAttentionDetNopeFunction`).  ``sink``: an optional trainable per-head sink, FP32 ``[64]``,
    as in :func:`cake_dsa_sparse_attention_det_nope`: the forward of every route runs the sink build over the
    packed rows (a row whose every slot is invalid gives ``out = 0`` and ``lse = sink[h]``; a zero-length query
    segment adds no row) and ``dsink`` is summed over all packed rows of the call.
    """
    del max_seqlen_q, max_seqlen_k
    kv_latent = _kv_latent_rows(kv_latent)
    num_queries = int(q_latent.shape[0])
    validate_cu_seqlens(
        cu_seqlens_q,
        cu_seqlens_k,
        num_queries,
        int(kv_latent.shape[0]),
        values=check_cu_seqlens,
    )
    _check_gather_kv_indices(gather_kv_indices, cu_seqlens_q, cu_seqlens_k, num_queries)
    num_segments = int(cu_seqlens_k.numel()) - 1
    if softmax_scale is None:
        softmax_scale = NOPE_SOFTMAX_SCALE
    if (
        num_queries == 0
    ):  # no rows: nothing to offset, nothing launched downstream either
        return cake_dsa_sparse_attention_det_nope(
            q_latent,
            kv_latent,
            gather_kv_indices,
            topk_length=topk_length,
            softmax_scale=softmax_scale,
            return_lse=return_lse,
            key_passes=key_passes,
            dkv_acc=dkv_acc,
            dkv_dst_map=dkv_dst_map,
            num_segments=num_segments,
            dkv_direct=dkv_direct,
            check_dst_map=check_dst_map,
            sink=sink,
        )
    mode = varlen_index_mode(gather_kv_indices, caller_lengths=topk_length is not None)
    out, lse = CakeDSASparseAttentionDetNopeVarlenFunction.apply(
        q_latent,
        kv_latent,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        bool(causal),
        topk_length,
        float(softmax_scale),
        key_passes,
        dkv_acc,
        dkv_dst_map,
        num_segments,
        dkv_direct,
        check_dst_map,
        mode,
        *((sink,) if sink is not None else ()),
    )
    return (out, lse) if return_lse else out


def forward_nope_varlen(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    topk_length: Optional[torch.Tensor] = None,
    check_cu_seqlens: bool = False,
    sink: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kernel-level packed NoPE forward without autograd: the validation and the index route of
    :func:`cake_dsa_sparse_attention_det_nope_varlen` (:func:`nope_varlen_index_mode`), returning
    ``(out, lse, o_lo, indices, topk_length)`` -- the forward outputs plus the global key rows and row lengths the
    forward read: below :data:`NOPE_CONVERT_SLOT_LIMIT` slots without caller lengths the position-preserving rows
    (the global key or ``-1`` at the slot it came from) and the last valid slot + 1 per row, written by the
    forward itself; on the stage route the stably compacted rows (valid keys first, then ``-1``) and their valid
    counts, after the cut of a caller ``topk_length``; the pair the kernel-level backward consumes::

        dq, _ = backward_nope(q_latent, kv_latent, indices, out, o_lo, lse, dout, topk_length=topk_length,
                              softmax_scale=softmax_scale, dkv_acc=dkv_acc)

    with ``dkv_acc`` an FP32 ``[S, 512]`` buffer the caller allocates and zero-fills (or ``dkv_acc=None`` for a fresh
    ``dkv``).  With a ``sink`` (FP32 ``[64]``) the forward of every route is the sink build; pass the same ``sink``
    to ``backward_nope``, which then also returns ``dsink``.  A call without query rows returns empty outputs and
    the (empty) rows without launching."""
    kv_latent = _kv_latent_rows(kv_latent)
    num_queries = int(q_latent.shape[0])
    validate_cu_seqlens(
        cu_seqlens_q,
        cu_seqlens_k,
        num_queries,
        int(kv_latent.shape[0]),
        values=check_cu_seqlens,
    )
    _check_gather_kv_indices(gather_kv_indices, cu_seqlens_q, cu_seqlens_k, num_queries)
    scale = NOPE_SOFTMAX_SCALE if softmax_scale is None else float(softmax_scale)
    if num_queries == 0:
        out, lse, o_lo = forward_nope(
            q_latent,
            kv_latent,
            gather_kv_indices,
            topk_length=topk_length,
            softmax_scale=scale,
            sink=sink,
        )
        lengths = (
            topk_length
            if topk_length is not None
            else gather_kv_indices.new_empty((0,))
        )
        return out, lse, o_lo, gather_kv_indices, lengths
    mode = varlen_index_mode(gather_kv_indices, caller_lengths=topk_length is not None)
    return _packed_forward_nope(
        q_latent,
        kv_latent,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        bool(causal),
        topk_length,
        scale,
        mode,
        sink,
    )
