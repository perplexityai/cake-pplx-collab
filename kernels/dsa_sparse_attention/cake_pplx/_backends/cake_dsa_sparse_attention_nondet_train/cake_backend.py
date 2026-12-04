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

# Host backend of the Cake DSA sparse-attention training program (SM100 /
# SM103 / SM107): input validation, workspace layout, varlen index offsetting,
# the prepared runner, the eager entry points and the autograd Functions.
#
# * The RoPE form takes ``H`` query heads, ``H = q_latent.shape[1]`` in
#   ``SUPPORTED_HEADS`` (64, 96, 128); below, ``64`` in a shape stands for ``H``.
#   The kernels are 64-head programs: ``H = 64`` runs them as they are, and a
#   larger ``H`` runs their head-window builds, both 64-head windows of every
#   token in one launch per stage (``HEAD_WINDOW_STAGES``), or -- where the
#   program does not ship those builds -- the 64-head kernels on two windows of
#   the heads, ``W1 = [H - 64, H)`` and then ``W0 = [0, 64)`` (see the comment
#   above ``SUPPORTED_HEADS``).  Its forward runs, where the program ships it,
#   the single-pass forward instead: every head of a token in one 2-CTA
#   cluster (``SINGLE_PASS_STAGES``).  The NoPE program serves 64 heads.
# * Forward writes ``out [T, 64, 512]`` BF16, ``lse [T, 64]`` FP32 (natural
#   log over the valid keys; ``-inf`` for a fully masked row, whose ``out`` is
#   zero) and, with ``with_o_lo=True`` (the default), the BF16 output residual
#   ``o_lo = bf16(fp32(O) - bf16(O))``, which the backward's delta stage reads:
#   ``delta = rowsum(dout * (out + o_lo))`` in FP32.  With ``with_o_lo=False``
#   the forward runs the build that neither computes nor stores ``o_lo`` and the
#   backward the delta stage that reads ``out`` alone, ``delta = rowsum(dout *
#   out)`` (``cake_jit.NO_OLO_STAGES``); the ``o_lo`` slot of the step forwards
#   is then ``None`` and the kernels receive a zero-size placeholder they never
#   touch.
# * Backward returns ``dq_latent [T, 64, 512]``, ``dq_rope [T, 64, 64]`` BF16
#   (stored, not accumulated: written once per row; on the two-window bridge
#   above 64 heads the overlap heads ``[H - 64, 64)`` are written by ``W1``
#   (zeros) and then by ``W0``) and ``dkv_latent [S, 512]``,
#   ``dk_rope [S, 64]`` (FP32 ``red.global`` accumulation in the kernels'
#   internal permuted layout, un-permuted by the cast stage into natural-layout
#   BF16 or, with ``dkv_fp32=True``, FP32 outputs) -- or, with a caller-owned
#   ``dkv_acc``, adds them into that packed FP32 buffer (``+=``, optional
#   destination-row map ``dkv_dst_map``) and returns ``None`` for both.
# * Strided inputs are consumed in place: the query operands and ``dout``
#   reach the kernels through TMA descriptors encoded from the tensor's own
#   head and token strides (the delta stage takes the same strides as
#   scalars), the key operands by row stride (see ``_check_head_tensor`` /
#   ``_check_key_tensor``).  Above 64 heads ``dout`` is read in place when its
#   token stride is ``H`` head strides and otherwise copied once into the
#   workspace (``_dout_rows_dense``).
# * Without ``topk_length`` the forward kernel derives each row's length (last
#   valid slot + 1) itself while it runs and skips the trailing invalid key
#   blocks; ``derive_topk_length=True`` makes it write the lengths into the
#   caller's ``[T]`` tensor so a training step can hand them to its backward
#   (the autograd entry does so; no separate derivation launch).
# * A program registering the natural-layout main stages (``bwd_main_natural``,
#   ``bwd_main_pass_natural``) adds the dK/dV gradients of a ``dkv_acc`` binding
#   straight into the caller's packed rows when the record's size rule of the
#   device's architecture selects it (``plan_dkv_direct``; on ``sm_107a`` the
#   rule also weighs the row's main-stage work, T x min(K_slots, ceil(S /
#   num_segments)), against its key count S, up to the NoPE record's key cap):
#   no FP32 accumulators, no zero fill, no cast launch.
# * Every launch goes through ``cake_launch`` (generated next to the registry:
#   one positional launcher per stage over the kernel's own argument names)
#   with a grid computed in Python; the bindings encode the tensor maps by
#   value, so no launch allocates, synchronizes or touches a descriptor
#   workspace.
# * The native zero-RoPE (NoPE) program (``cake_jit.NOPE_PROGRAM``) serves the
#   same contract without rope operands: ``forward_nope`` / ``backward_nope``,
#   ``prepare_dsa_nope_train`` and ``CakeDSASparseAttentionNondetNopeFunction`` take
#   ``q [T, 64, 512]`` and the shared latent ``kv [S, 512]`` (K = V), default
#   softmax scale 1/16, and return one combined natural-layout FP32 ``dkv = dK
#   + dV [S, 512]`` -- fresh (a new buffer per call) or accumulated (``+=``)
#   into the caller's ``dkv_acc``.  The RoPE entry points below are untouched;
#   the NoPE entries share every rope-independent helper (key-range passes,
#   direct accumulation, workspace carving, index offsetting, the plan cache).
# * The NoPE entries (flat and packed) take an optional trainable per-head
#   sink, FP32 ``sink [64]``: it adds ``exp(sink[h])`` (unscaled) to the
#   softmax denominator of every row of head ``h`` and contributes no value.
#   The forward's sink build (on ``sm_107a`` its scanner-warp build) writes the
#   sink-aware ``out`` / ``o_lo`` (with ``with_o_lo=True``) / ``lse`` (``lse`` includes the sink; a row
#   without a valid slot gives ``out = 0`` and ``lse = sink``), the main
#   backward stages read that ``lse`` unchanged, and the sink-gradient stage
#   writes ``dsink [64] = -sum_t exp(sink - lse) * delta`` over all rows of the
#   call.  ``sm_100a``, ``sm_103a`` and ``sm_107a``.
# * This is the non-deterministic package (``cake_pplx.cake_dsa_sparse_attention_nondet_train``): the module name
#   chooses it and no entry point takes a determinism keyword; ``with_o_lo`` chooses whether the forward writes
#   ``o_lo`` and how the backward forms ``delta``.  Under ``torch.use_deterministic_algorithms(True)`` every
#   backward launch sequence raises PyTorch's alert before it allocates its backward buffers and launches its first
#   backward kernel (``_alert_nondeterministic``; with ``warn_only=True`` a ``UserWarning``, then it runs); the
#   deterministic preparation before it (a ``dout`` copy, the plan of a new binding and its row-length vector, the
#   ``dkv_acc`` checks) may run first.  The forward never alerts and nothing falls back to another package.

from __future__ import annotations

import functools
import inspect
import math
import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar, Union, overload

import torch
import tvm_ffi

from . import cake_jit, cake_launch
from .cake_jit import FORWARD_STAGES

NUM_HEADS = 64
D_LATENT = 512
D_ROPE = 64
D_QK = D_LATENT + D_ROPE
# Query heads of the RoPE form.  Every kernel of the program computes ``NUM_HEADS`` (64) query heads of a token per
# work item (``HEAD_WINDOW``).  A call with ``H = q_latent.shape[1]`` heads in ``SUPPORTED_HEADS`` covers them with
# 64-head windows: ``H = 64`` is one window, today's plan unchanged.  ``H = 96`` and ``128`` take one of two plans per
# phase (forward, backward), and the forward the single-pass forward where it ships (third item below):
#
# * The head-window plan, where the program ships the head-window builds of the phase's stage for the device's
#   architecture (``HEAD_WINDOW_STAGES``, :func:`head_window_stage`): one launch of the stage over ``2 T`` work items,
#   item ``2 t + w`` the window ``w`` of token ``t`` -- ``W0 = [0, 64)`` and ``W1 = [64, 128)``, whose rows past
#   ``H`` (heads ``96..127`` at ``H = 96``) are zero-filled by the query loads and skipped by every store -- so the
#   two windows of a token run side by side and the second finds the token's gathered key rows in L2.  The kernels
#   receive the caller's whole ``[T, H, *]`` operands, the head count ``num_heads = H`` and the window selector
#   ``wsel = -1`` (both windows; ``HEAD_WINDOW_BOTH``), and read and write ``lse`` / ``o_lo`` / ``delta`` at
#   ``t * H + h`` directly (no window scratch, no device copy):
#
#   - forward: ``fwd_hw`` (``fwd_hw_no_olo`` under ``with_o_lo=False``) writes ``out``, ``lse`` and ``o_lo`` of every
#     head; its loop bound ``num_queries`` is ``2 T``, and with ``derive_length`` the token's ``W0`` item stores the
#     derived length.
#   - backward: the delta launch over the ``T * H`` rows (below; none before the fused-delta main build, last
#     sentence), then the main stage's head-window build over the ``2 T`` items (``token_base`` / ``token_step`` in
#     item space: ascending from item 0 or descending from item ``2 T - 1``, so both items of a token stay adjacent),
#     reading ``lse`` / ``delta`` at ``t * H + h`` with the rows past ``H`` at ``lse = +inf``, ``delta = 0``
#     (``P = dS = 0`` exactly) and storing ``dq`` once per head; a multi-pass backward runs per token chunk
#     ``bwd_compact`` over the chunk's tokens (token space) and the pass build over its ``2 x`` items (item
#     ``token_base`` = twice the chunk's first token, ascending: the two windows of a token read its one compaction
#     row), with one ``dq_partial`` row per item.  One cast at the end.  On ``FUSED_DELTA_ARCHES`` at
#     ``FUSED_DELTA_HEADS`` a one-pass backward with ``o_lo`` (not direct) runs the fused-delta main build
#     ``bwd_main_hw_fused_delta`` in place of ``bwd_main_hw``: it forms ``delta`` in its own launch, so the plan has
#     no delta launch (:func:`fused_delta_stage`).
#   - a call without query rows (``T = 0``) returns its empty outputs before any plan (no launch), as at 64 heads:
#     the head-window launches always cover at least one token.
#
# * The single-pass forward (0.9.0; ``sm_107a`` from 0.12.0), where the program ships it for the device's architecture
#   (``SINGLE_PASS_STAGES``, :func:`single_pass_stage`; ``SINGLE_PASS_ARCHES``), replaces the head-window forward
#   (and the bridge's): one launch of ``fwd_h128`` (``fwd_h128_no_olo`` under ``with_o_lo=False``) computes every query
#   head of a token in one ``(2, 1, 1)`` cluster -- 128 rows split over the pair's two CTAs, the rows past ``H``
#   zero-filled by the query loads and never stored -- and writes ``out``, ``lse`` and ``o_lo`` at ``t * H + h``
#   directly, like the head-window forward (no window scratch, no copy).  Its arguments are its own: ``num_queries = T``
#   tokens (not items), ``num_heads = H``, ``k_rope`` a tensor map (no window selector, no ``k_rope`` stride / offset
#   scalars).  Its grid is persistent, ``2 * max(1, min(T, SMs // 2))`` CTAs (:func:`single_pass_grid`): cluster ``c``
#   of ``C`` runs the tokens ``c, c + C, ...`` in a fixed per-token order, and with ``derive_length`` stores each
#   token's derived length.  Its ``out`` / ``lse`` / ``o_lo`` are not the 64-head windows' bits (another kernel); the
#   naive BF16 tier judges them.  The backward plans are unchanged.
#
# * The head-window plan is chosen per phase: its forward builds ship on ``WINDOW_ARCHES`` (``sm_100a`` / ``sm_103a``),
#   its main backward builds on ``BACKWARD_WINDOW_ARCHES`` (``sm_107a`` too, from 0.12.0).  On ``sm_107a`` a call over
#   96 or 128 heads therefore runs the single-pass forward and the head-window backward: the backward reads the
#   ``[T, H]`` ``out`` / ``lse`` / ``o_lo`` the single-pass forward writes, as on ``sm_100a`` / ``sm_103a``.
#
# * The two-window bridge (0.7.0), where the program lacks the phase's head-window build (on ``sm_107a`` before
#   0.12.0, both phases): the 64-head kernels on head windows (``head_windows``), ``W1 = [H - 64, H)`` first and then
#   ``W0 = [0, 64)`` (96: ``[32, 96)`` then ``[0, 64)``; 128: ``[64, 128)`` then ``[0, 64)``).  The window's query,
#   ``out``, ``dout`` and ``dq`` operands are head slices of the caller's tensors (the tensor maps carry the strides);
#   its ``lse`` / ``o_lo`` / stats operands are contiguous ``[T, 64]`` scratch:
#
#   - forward: each window writes ``out[:, window]`` in place and its ``lse`` / ``o_lo`` into one scratch, from which
#     a device copy moves the heads the window owns into the ``[T, H]`` outputs -- ``[64, H)`` for ``W1``, ``[0, 64)``
#     for ``W0``.  ``W0`` runs last, so every output of the overlapped heads ``[H - 64, 64)`` comes from ``W0``.
#   - backward: the delta launch, then per-window ``lse`` / ``delta`` stats: ``W1``'s local heads ``[0, 128 - H)``
#     (owned by ``W0``) get ``lse = +inf`` and ``delta = 0``, so the kernel's ``P = exp2(S * scale_log2 - lse)`` and
#     ``dS = P (dP - delta) sm_scale`` are exactly zero there: they add nothing to dK / dV, and their ``dq`` (zero) is
#     overwritten by ``W0``.  Both windows add into the same FP32 accumulators (or directly into ``dkv_acc``), and one
#     cast runs at the end.  A multi-pass backward runs, per token chunk, every pass of ``W1`` and then every pass of
#     ``W0`` (the ``dq_partial`` scratch, 64 heads per token, is reused by the window).
#
# Both plans run one delta launch over the ``T * H`` (token, head) rows (the delta kernel's ``row / 64``, ``row % 64``
# read through the virtual ``dout`` strides ``(64 * hs, hs)``, exact when ``dout``'s token stride is ``H`` head strides
# ``hs``; another layout is copied once into the workspace and every backward stage reads the copy), except a one-pass
# backward on the fused-delta main build, which forms ``delta`` in its own launch (no delta launch).  Per head, the
# numerics are those of the 64-head program on the bridge's windows: the head-window builds give every head the same
# 32-row rescale groups as the bridge, so ``out``, ``lse``, ``o_lo`` and ``dq`` keep the bridge's bits; ``dK`` / ``dV``
# add the same terms with FP32 atomics in another order.  The single-pass forward is another kernel: its ``out``,
# ``lse`` and ``o_lo`` (and so the backward's ``delta`` and ``dq``) are its own bits, run-to-run identical.  The
# NoPE program serves 64 heads only (the deterministic package's RoPE form serves 96 and 128 with its own builds).  On
# ``sm_107a`` (in ``HEAD_ARCHES``, ``SINGLE_PASS_ARCHES`` and ``BACKWARD_WINDOW_ARCHES``, not in ``WINDOW_ARCHES``) a
# call over 96 or 128 heads runs the single-pass forward and the head-window main backward where the registry ships
# them for ``sm_107a``; a phase whose build it does not ship there runs the two-window bridge on the 64-head stages
# that ship there (the forward's scanner-warp build ``fwd_scan``).  The head-window forward is never planned there.
SUPPORTED_HEADS = (64, 96, 128)
HEAD_WINDOW = NUM_HEADS
# The architectures that serve ``H > 64`` (:func:`_check_window_arch`), each with the head-window and single-pass
# builds where the program ships them for it and the two-window bridge elsewhere.
HEAD_ARCHES = ("sm_100a", "sm_103a", "sm_107a")
# The architectures whose head-window forward builds (``fwd_hw``, ``fwd_hw_no_olo``) serve ``H > 64``: the kernels have
# no head-window forward for ``sm_107a`` (its forward is the single-pass build), so a registry declaring one there does
# not plan it.
WINDOW_ARCHES = ("sm_100a", "sm_103a")
# The architectures whose head-window main backward builds (``bwd_main*_hw``) serve ``H > 64``.
BACKWARD_WINDOW_ARCHES = ("sm_100a", "sm_103a", "sm_107a")
# The architectures whose single-pass forward builds (``fwd_h128``, ``fwd_h128_no_olo``) serve ``H > 64``.
SINGLE_PASS_ARCHES = ("sm_100a", "sm_103a", "sm_107a")
# The head-window builds (see the comment above ``SUPPORTED_HEADS``): stage -> its head-window stage.  The forward
# builds (and their ``with_o_lo=False`` twins) and the four main backward forms (permuted / natural-layout
# accumulation, single pass / key-range passes) of the RoPE program; the delta, compaction and cast stages serve both
# plans unchanged.  Each takes the arguments of its 64-head stage plus ``num_heads`` and ``wsel``, and the grid of
# its 64-head stage over the ``2 T`` items.  A plan runs a head-window stage only where the registry carries it for
# the device's architecture with its generated launcher (:func:`head_window_stage`).
HEAD_WINDOW_STAGES = {
    "fwd": "fwd_hw",
    "fwd_no_olo": "fwd_hw_no_olo",
    "bwd_main": "bwd_main_hw",
    "bwd_main_natural": "bwd_main_natural_hw",
    "bwd_main_pass": "bwd_main_pass_hw",
    "bwd_main_pass_natural": "bwd_main_pass_natural_hw",
}
_HEAD_WINDOW_BUILDS = frozenset(HEAD_WINDOW_STAGES.values())
# The forward stages of ``HEAD_WINDOW_STAGES`` (gated by ``WINDOW_ARCHES``; the main backward stages by
# ``BACKWARD_WINDOW_ARCHES``).
_FORWARD_WINDOW_STAGES = frozenset(("fwd", "fwd_no_olo"))
# The work items per token of a head-window launch (both windows) and its ``wsel`` (-1: both windows of every token).
HEAD_WINDOW_ITEMS = 2
HEAD_WINDOW_BOTH = -1
# The single-pass forward builds (see the comment above ``SUPPORTED_HEADS``), keyed as the registry's
# ``cake_jit.SINGLE_PASS_STAGES``: the head-window forward -> the build that runs in its place.  They take their own
# arguments (``num_queries = T``, ``num_heads = H``, no ``wsel``) and the persistent grid of :func:`single_pass_grid`,
# a multiple of their ``(2, 1, 1)`` cluster.  A plan runs one only where the registry carries it for the device's
# architecture with its generated launcher (:func:`single_pass_stage`); else the head-window forward or the bridge.
SINGLE_PASS_STAGES = {
    "fwd_hw": "fwd_h128",
    "fwd_hw_no_olo": "fwd_h128_no_olo",
}
_SINGLE_PASS_BUILDS = frozenset(SINGLE_PASS_STAGES.values())
# CTAs per token cluster of a single-pass forward launch.
SINGLE_PASS_CLUSTER = 2


def head_windows(num_heads: int) -> tuple[int, ...]:
    """The first head of every 64-head window of an ``num_heads``-head call, in launch order: ``(0,)`` for 64 heads,
    ``(H - 64, 0)`` for 96 and 128 (``W1`` then ``W0``; see the comment above ``SUPPORTED_HEADS``)."""
    H = int(num_heads)
    if H not in SUPPORTED_HEADS:
        raise ValueError(f"the RoPE form serves {SUPPORTED_HEADS} query heads, got {H}")
    return (0,) if H == HEAD_WINDOW else (H - HEAD_WINDOW, 0)


def window_owned_heads(num_heads: int, head0: int) -> tuple[int, int]:
    """``[lo, hi)``: the heads whose outputs the window starting at ``head0`` delivers (``W0`` all of ``[0, 64)``,
    ``W1`` the heads above 64); its local heads below ``lo - head0`` are ``W0``'s (the pad heads of ``W1``)."""
    return (0, HEAD_WINDOW) if int(head0) == 0 else (HEAD_WINDOW, int(num_heads))


def head_window_stage(stage: str, arch: Optional[str]) -> Optional[str]:
    """The head-window build of the RoPE program's ``stage`` (``HEAD_WINDOW_STAGES``) that serves ``arch``, or
    ``None`` when there is none: ``stage`` has no head-window build, ``arch`` is outside the phase's architectures
    (``WINDOW_ARCHES`` for the forward stages, ``BACKWARD_WINDOW_ARCHES`` for the main backward stages), or the
    registry does not register the build (a record entry among the record's stages, shipping for ``arch``) with its
    generated launcher and grid (``cake_launch``).  ``None`` plans the two-window bridge for that phase (see the
    comment above ``SUPPORTED_HEADS``)."""
    hw = HEAD_WINDOW_STAGES.get(stage)
    arches = (
        WINDOW_ARCHES if stage in _FORWARD_WINDOW_STAGES else BACKWARD_WINDOW_ARCHES
    )
    if hw is None or arch not in arches:
        return None
    if hw not in cake_jit.record() or hw not in cake_jit.registered_stages():
        return None
    if arch not in cake_jit.stage_arches(hw):
        return None
    if hw not in cake_launch.LAUNCH or hw not in cake_launch.GRID:
        return None
    return hw


def single_pass_stage(stage: str, arch: Optional[str]) -> Optional[str]:
    """The single-pass forward build (``SINGLE_PASS_STAGES``) that runs the RoPE program's forward ``stage`` (``fwd``
    or ``fwd_no_olo``) over more than 64 query heads on ``arch``, or ``None`` when there is none: ``arch`` is outside
    ``SINGLE_PASS_ARCHES``, or the registry does not register the build (a record entry among the record's stages,
    shipping for ``arch``) with its generated launcher and grid (``cake_launch``).  It does not need the head-window
    forward it replaces to ship."""
    hw = HEAD_WINDOW_STAGES.get(stage)
    single = SINGLE_PASS_STAGES.get(hw) if hw is not None else None
    if single is None or arch not in SINGLE_PASS_ARCHES:
        return None
    if single not in cake_jit.record() or single not in cake_jit.registered_stages():
        return None
    if arch not in cake_jit.stage_arches(single):
        return None
    if single not in cake_launch.LAUNCH or single not in cake_launch.GRID:
        return None
    return single


def single_pass_grid(num_queries: int, sm_count: int) -> tuple[int, int, int]:
    """Grid of a single-pass forward launch over ``num_queries`` tokens on a device of ``sm_count`` SMs: one resident
    ``(2, 1, 1)`` cluster per SM pair, at most one per token and at least one (``2 * max(1, min(T, sm_count //
    2))`` CTAs); cluster ``c`` of ``C`` runs the tokens ``c, c + C, ...``.  The host never launches zero tokens."""
    pairs = int(sm_count) // SINGLE_PASS_CLUSTER
    return (SINGLE_PASS_CLUSTER * max(1, min(int(num_queries), pairs)), 1, 1)


# The fused-delta head-window main build (0.13.4; ``cake_jit.FUSED_DELTA_STAGES``): on ``FUSED_DELTA_ARCHES`` a
# one-pass head-window backward with ``o_lo`` over ``FUSED_DELTA_HEADS`` query heads into the private accumulators
# (``bwd_main_hw``; not a direct binding, not a key-pass plan) runs the ``fused_delta`` build
# ``bwd_main_hw_fused_delta`` in its place, which forms ``delta`` in its own launch with the delta stage's loads, FMA
# order and warp reduce, so ``delta`` and ``dq`` keep their bits and the plan launches no delta stage.  Same arguments
# (``delta`` unread), grid and outputs as ``bwd_main_hw``.  At 96 heads, without ``o_lo`` and on the other
# architectures the delta stage plus ``bwd_main_hw`` is as fast or faster (the fused build's per-CTA delta latency does
# not shrink with H as the delta stage does), so those calls keep that plan.  A plan runs the fused-delta build only
# where the registry carries it for the device's architecture with its generated launcher (:func:`fused_delta_stage`).
FUSED_DELTA_ARCHES = ("sm_103a",)
FUSED_DELTA_HEADS = (128,)


def fused_delta_stage(
    main: str | None,
    arch: str | None,
    num_heads: int,
    *,
    with_o_lo: bool = True,
) -> str | None:
    """The fused-delta build (``cake_jit.FUSED_DELTA_STAGES``) that runs the head-window main stage ``main`` of a
    one-pass backward over ``num_heads`` query heads on ``arch``, or ``None`` when there is none: ``main`` is not
    ``bwd_main_hw`` (a key-pass or direct plan), the call keeps no ``o_lo`` (``with_o_lo=False``), ``arch`` is outside
    ``FUSED_DELTA_ARCHES``, ``num_heads`` outside ``FUSED_DELTA_HEADS``, or the registry does not register the build
    (a record entry among the record's stages, shipping for ``arch``) with its generated launcher and grid
    (``cake_launch``).  ``None`` keeps the delta stage and ``main``."""
    stage = cake_jit.FUSED_DELTA_STAGES.get(main) if main is not None else None
    if (
        stage is None
        or not with_o_lo
        or arch not in FUSED_DELTA_ARCHES
        or int(num_heads) not in FUSED_DELTA_HEADS
    ):
        return None
    if stage not in cake_jit.record() or stage not in cake_jit.registered_stages():
        return None
    if arch not in cake_jit.stage_arches(stage):
        return None
    if stage not in cake_launch.LAUNCH or stage not in cake_launch.GRID:
        return None
    return stage


def head_window_plan(
    num_heads: int,
    arch: Optional[str],
    *,
    with_o_lo: bool = True,
    backward: bool = False,
    key_passes: int = 1,
    dkv_direct: bool = False,
) -> tuple[Optional[str], Optional[str]]:
    """``(forward, main)``: the stages a call over ``num_heads`` query heads runs on ``arch`` in place of the
    two-window bridge -- its forward stage (the single-pass forward ``fwd_h128`` where it ships, else the head-window
    forward ``fwd_hw``; without ``o_lo`` their twins ``fwd_h128_no_olo`` / ``fwd_hw_no_olo``) and, for a backward, its
    main stage (the head-window build of ``bwd_main``, ``bwd_main_natural``, ``bwd_main_pass`` or
    ``bwd_main_pass_natural`` by ``key_passes`` and ``dkv_direct``) -- each ``None`` where that phase runs the
    two-window bridge (and both ``None`` at 64 heads).  A one-pass backward with ``o_lo`` runs the fused-delta main
    build in place of the returned ``bwd_main_hw`` where :func:`fused_delta_stage` names one."""
    if int(num_heads) == NUM_HEADS:
        return None, None
    stage = "fwd" if with_o_lo else "fwd_no_olo"
    forward = single_pass_stage(stage, arch) or head_window_stage(stage, arch)
    if not backward:
        return forward, None
    main = "bwd_main_pass" if int(key_passes) > 1 else "bwd_main"
    if dkv_direct:
        main += "_natural"
    return forward, head_window_stage(main, arch)


def head_window_token_order(token_base: int, token_step: int) -> None:
    """``ValueError`` unless the item-space ``token_base`` / ``token_step`` of a head-window main launch keep both
    items of every token adjacent and start at a token boundary: ascending from an even item (``2 t``, the token's
    ``W0``) or descending from an odd one (``2 t + 1``, its ``W1``).  The key-pass builds read the compaction row
    ``blockIdx.x >> 1``, which is the launch's ``k``-th token only then."""
    base, step = int(token_base), int(token_step)
    if not ((step == 1 and base % 2 == 0) or (step == -1 and base % 2 == 1)):
        raise ValueError(
            f"a head-window main launch walks its items ascending from an even item or descending from an odd one, "
            f"got token_base {base}, token_step {step}"
        )


def head_window_key_passes_rule(
    num_heads: int, arch: Optional[str], dkv_direct: bool = False
) -> bool:
    """Whether a backward over ``num_heads`` query heads on ``arch`` plans its key passes with the head-window rule
    (one pass unless ``key_passes`` selects more; see the comment above :class:`KeyPassPolicy`): above 64 heads where
    the program ships the single-pass head-window main build of the binding's accumulation (``bwd_main_hw``, or
    ``bwd_main_natural_hw`` with ``dkv_direct``), the build a one-pass plan runs (or the fused-delta main build in
    ``bwd_main_hw``'s place, :func:`fused_delta_stage`); ``False`` at 64 heads and on the two-window bridge (the
    record's rule)."""
    if int(num_heads) == NUM_HEADS:
        return False
    stage = "bwd_main_natural" if dkv_direct else "bwd_main"
    return head_window_stage(stage, arch) is not None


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
# single-pass forward), the backward's last-valid index scan (multiples of four) and the index preparation
# (multiples of four, top-k included); every other index load is scalar.  ``indices`` may start anywhere: the
# kernels add the element offset to a base aligned to POINTER_GRANULE elements.  ``k_rope`` rows are read in 16-byte
# vectors (eight BF16 elements), so its rows and their start must be vector aligned.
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

# Key-range passes of the backward (the DRAM regime of the main stage).  A
# program with ``bwd_compact`` and ``bwd_main_pass`` can run the backward of
# every token in P passes over disjoint key ranges: per pass the compaction
# stage writes the token's keys inside the range (slot order; the validity
# rules of the main kernel) to ``key_scratch`` and their number to
# ``pass_counts``, and the pass variant of the main stage consumes them,
# carrying the FP32 dQ / dQ_rope partial of every token in ``dq_partial``
# between passes (dq_mode 1 store, 2 load-add-store, 3 load-add and BF16
# output) -- ``dq`` is still written once per row (on the two-window bridge
# above 64 heads the overlap heads ``[H - 64, 64)`` are written by ``W1``
# (zeros) and then by ``W0``); the dK/dV reductions are
# unchanged (a pass only selects which keys a tile carries).  The pass count
# follows the policy the record carries (``key_pass_policy``, evaluated by
# ``KeyPassPolicy``): the L2 formula P = ceil(S * key_bytes / l2_budget_bytes)
# (the FP32 accumulator slice one pass touches fits the L2), the token chunk =
# the largest multiple of ``token_chunk_multiple`` whose pass scratch (147,456
# + 4 * topk + 4 B per token) fits ``workspace_budget_bytes`` (4224 tokens at
# top-k 2048), and the rule of the device's architecture from the paired sweeps
# of the second optimisation round (``rules[arch]``: ``tail_rows``,
# ``fixed_passes``, ``min_kv``, ``tail_min_kv``, ``tail_cap``): passes apply to
# a one-segment key row when P > 1 and the row is one chunk (``T <= chunk``) or
# -- with ``tail_rows`` -- ``2 T <= S``; one-chunk rows below ``min_kv`` keys
# and the other tail rows below ``tail_min_kv`` keys stay single-pass; the
# count is ``fixed_passes`` when set, else P, capped at ``tail_cap`` for tail
# rows that are not one chunk.  The tokens of a multi-pass backward run in
# chunks of ``chunk`` tokens, every chunk through every pass in order (grid =
# the chunk's tokens, ``token_base`` = its first token), exactly as the Cake
# launcher, so the workspace grows by min(T, chunk) * (147,456 + 4 * topk + 4)
# bytes.  A head-window backward above 64 heads (see the comment above
# ``SUPPORTED_HEADS``) carries one dQ partial row per (token, window) work
# item, two per token: its chunk is the largest multiple of
# ``token_chunk_multiple`` whose 2 x 147,456 + 4 * topk + 4 B per token fit the
# same budget (2176 tokens at top-k 2048) and its workspace grows by min(T,
# chunk) * (2 x 147,456 + 4 * topk + 4) bytes when it runs passes; it plans one
# pass unless ``key_passes`` selects more (see the comment above
# ``KeyPassPolicy``).  The passes split the whole key row
# ``[0, S)`` into equal ranges,
# which matches an index row whose keys spread over the whole row (one
# document); in a packed multi-segment row every token's keys lie inside its
# own segment, so whole-row ranges leave most passes empty for most tokens
# while the per-pass fixed cost is still paid.  The policy therefore applies
# to one-segment rows only: ``num_segments > 1`` (the varlen entry passes
# ``len(cu_seqlens_k) - 1``, host metadata, no device sync) plans one pass
# unless ``key_passes`` overrides.  A record without ``rules`` (the first
# release) takes the R1 rule everywhere: one-chunk rows, the formula, no tail
# rows.  A count above ``max_passes`` (4) runs the single-pass stage: beyond it
# the per-pass FP32 dQ-partial round trip and pipeline fill outweigh the L2
# benefit (B200, 4k queries: five and six passes lose 7-15 % against one).
KEY_PASS_STAGES = ("bwd_compact", "bwd_main_pass")
DQ_PARTIAL_BYTES_PER_TOKEN = (
    NUM_HEADS * D_QK * 4
)  # one FP32 dQ / dQ_rope partial row (147,456 B)
# The NoPE program carries no rope part: one FP32 dQ partial row is 64 x 512 x 4 B
# (131,072 B); its record states the value (``key_pass_policy.dq_partial_bytes_per_token``).
NOPE_DQ_PARTIAL_BYTES_PER_TOKEN = NUM_HEADS * D_LATENT * 4
KEY_PASS_POLICY_FIELDS = (
    "l2_budget_bytes",
    "key_bytes",
    "workspace_budget_bytes",
    "token_chunk_multiple",
    "max_passes",
)
# The per-target rule fields of ``key_pass_policy["rules"][arch]`` (absent in
# first-release records: the R1 rule).
KEY_PASS_RULE_FIELDS = (
    "tail_rows",
    "fixed_passes",
    "min_kv",
    "tail_min_kv",
    "tail_cap",
)
_R1_RULE: dict[str, int] = dict.fromkeys(KEY_PASS_RULE_FIELDS, 0)
# A head-window backward above 64 heads (``head_windows``: :func:`head_window_key_passes_rule`) plans one key pass on
# every row and architecture; only ``key_passes`` selects the key-range-pass builds there (``bwd_main_pass_hw``,
# ``bwd_main_pass_natural_hw``).  The record's rules were measured on the 64-head program.  Applied to head windows
# they plan two to four passes on the one-chunk rows (one segment, top-k 2048, T up to 4,224; the rows above 2,176
# tokens ran their passes in two token chunks): on sm_100a and sm_103a the formula's two to four passes from 45,512 to
# 182,044 keys (two / three / four at 65,536 / 131,072 / 163,840 keys), on sm_107a two from 131,072 keys.  They also
# plan three (sm_103a) or two (sm_107a) passes on the tail rows, which earlier releases already ran in one pass.  One
# pass was faster than those plans on every multi-pass row timed (96 and 128 heads; medians of same-round ratios).
# One-chunk rows (both packages; backward, training step and checkpointed recompute): B200 (T = 2,048, S = 131,072;
# three passes) 6-17 %, GB300 (T = 2,048 with S = 65,536 / 131,072 and T = 1,024 with S = 163,840; two / three /
# four passes) 5-22 %, VR200 (T = 1,024 to 2,176 with S = 131,072 to 1,048,320; two passes) 5-11 %.  Tail rows (this
# package only): GB300 (T = 16,380 with S = 147,420 to 1,048,320, T = 8,448 and 4,352 with S = 131,072; three passes)
# 15-20 % on the backward, VR200 (T = 16,380, S = 524,160 / 1,048,320; two passes) 10-12 % on the main-stage kernels.
# The forward is unchanged.  [est] With head windows every pass repeats the compaction, the FP32 dQ-partial round
# trip of both windows and the pipeline fill, which costs more than the L2 locality of a pass's dK/dV accumulator
# slice gains.  One pass also needs no pass scratch.  The single-pass plan runs ``bwd_main_hw`` (or the fused-delta
# main build in its place, :func:`fused_delta_stage`) / ``bwd_main_natural_hw``, so ``dq`` takes the one-pass FP32
# summation order (the naive BF16 tier judges it).  The 64-head plans, the two-window bridge, the NoPE program and
# multi-segment rows keep the record's rule.


@dataclass(frozen=True)
class KeyPassPolicy:
    """The record's key-range-pass policy (see the comment above)."""

    l2_budget_bytes: int  # FP32 accumulator bytes one pass may touch (100 MiB)
    key_bytes: int  # FP32 accumulator bytes per key row (576 * 4 = 2304)
    workspace_budget_bytes: int  # pass scratch the whole row may need at most (640 MiB)
    token_chunk_multiple: (
        int  # the token chunk is a multiple of this and at least this (128)
    )
    max_passes: int  # the formula's count is taken only up to this many passes, else one pass (4)
    # FP32 dQ partial bytes per token of the pass scratch (147,456 with the rope part; a
    # record states another value, the NoPE program 131,072)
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
        ``items_per_token`` is the main stage's work items per token, each with its own dQ partial row: 1, or
        ``HEAD_WINDOW_ITEMS`` (2) on a head-window backward (one row per (token, window) item; the key scratch and
        the count stay one per token)."""
        per_token = (
            int(items_per_token) * self.dq_partial_bytes_per_token + 4 * int(topk) + 4
        )
        m = self.token_chunk_multiple
        return max(m, (self.workspace_budget_bytes // per_token) // m * m)

    def token_chunks(
        self, num_queries: int, topk: int, items_per_token: int = 1
    ) -> tuple[tuple[int, int], ...]:
        """``(token_base, num_tokens)`` of every token chunk of a multi-pass backward, in launch order
        (``items_per_token`` as in :meth:`token_chunk`)."""
        T, chunk = int(num_queries), self.token_chunk(topk, items_per_token)
        return tuple((base, min(chunk, T - base)) for base in range(0, T, chunk))

    def passes(
        self,
        num_queries: int,
        num_kv: int,
        topk: int,
        *,
        num_segments: int = 1,
        arch: Optional[str] = None,
        head_windows: bool = False,
    ) -> int:
        """Passes of a binding under the rule of ``arch`` (see the comment above
        ``KEY_PASS_STAGES``): 1 for a head-window backward above 64 heads
        (``head_windows``; see the comment above this class), a multi-segment
        key row, a formula of 1, a
        row that is neither one chunk nor (with ``tail_rows``) ``2 T <= S``, or
        fewer keys than the row's floor (``min_kv`` for a one-chunk row,
        ``tail_min_kv`` for a tail row of more than one chunk); else
        ``fixed_passes`` or the formula, capped at ``tail_cap`` for a tail row
        of more than one chunk; a count above ``max_passes`` (beyond it the
        per-pass dQ-partial round trip and pipeline fill outweigh the L2
        benefit) is one pass."""
        if int(num_segments) < 1:
            raise ValueError(f"num_segments must be >= 1, got {num_segments}")
        if head_windows or int(num_segments) > 1:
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


def _program_stages(names: tuple[str, ...], program: str) -> tuple[str, ...]:
    """The RoPE program's stage ``names`` spelled for ``program`` (``nope_`` prefix on the NoPE program)."""
    return tuple(cake_jit.stage_name(name, program) for name in names)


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
    head_windows: bool = False,
) -> int:
    """Number of key-range passes of one backward binding.

    ``key_passes`` overrides the record's policy (1 = the single-pass stage);
    a program without the pass stages serves one pass only, and a record
    without a ``key_pass_policy`` never takes the pass path by default.
    ``num_segments`` is the packed segment count of the key row (see the
    comment above ``KEY_PASS_STAGES``): the policy plans one pass for more
    than one segment.  ``arch`` selects the record's per-target rule (``None``:
    the R1 rule).  ``program`` names the pass stages (``KEY_PASS_STAGES`` of the
    RoPE program, their ``nope_`` forms of the NoPE program).  ``head_windows``:
    the backward runs the head-window builds above 64 heads
    (:func:`head_window_key_passes_rule`), whose policy plans one pass (see the
    comment above :class:`KeyPassPolicy`).
    """
    pass_stages = _program_stages(KEY_PASS_STAGES, program)
    multi_pass = all(stage in stages for stage in pass_stages)
    if key_passes is not None:
        if isinstance(key_passes, bool) or int(key_passes) != key_passes:
            raise ValueError("key_passes must be a positive integer or None")
        passes = int(key_passes)
        if passes < 1:
            raise ValueError("key_passes must be >= 1")
        if passes > int(num_kv):
            raise ValueError(
                f"key_passes ({passes}) must not exceed the number of keys ({int(num_kv)})"
            )
        if passes > 1 and not multi_pass:
            raise NotImplementedError(
                "the registered DSA training program has no key-range-pass stages "
                f"({pass_stages}); key_passes > 1 is unavailable"
            )
        return passes
    if not multi_pass:
        return 1
    policy = KeyPassPolicy.from_record(record)
    if policy is None:
        return 1
    return policy.passes(
        num_queries,
        num_kv,
        topk,
        num_segments=num_segments,
        arch=arch,
        head_windows=head_windows,
    )


def _record_token_chunk(
    record: dict[str, Any], topk: int, items_per_token: int = 1
) -> Optional[int]:
    """Tokens per launch chunk of a multi-pass backward under the record's policy (``None``: no policy, the whole row);
    ``items_per_token`` as in :meth:`KeyPassPolicy.token_chunk`."""
    policy = KeyPassPolicy.from_record(record)
    return None if policy is None else policy.token_chunk(topk, items_per_token)


def _pass_token_chunks(
    record: dict[str, Any], num_queries: int, topk: int, items_per_token: int = 1
) -> tuple[tuple[int, int], ...]:
    """``(token_base, num_tokens)`` of the token chunks a multi-pass backward runs (one whole-row chunk without a
    policy); ``items_per_token`` as in :meth:`KeyPassPolicy.token_chunk`."""
    policy = KeyPassPolicy.from_record(record)
    if policy is None:
        return ((0, int(num_queries)),)
    return policy.token_chunks(num_queries, topk, items_per_token)


def key_pass_ranges(num_kv: int, passes: int) -> tuple[tuple[int, int], ...]:
    """``[pass_lo, pass_hi)`` of every pass: ``R = ceil(S / P)`` keys, the last one clipped to ``S``."""
    S, P = int(num_kv), int(passes)
    R = -(-S // P)
    return tuple((p * R, min(S, (p + 1) * R)) for p in range(P))


def key_pass_dq_mode(index: int, passes: int) -> int:
    """``dq_mode`` of pass ``index``: 1 first (store the FP32 partial), 2 middle, 3 last (BF16 output)."""
    if passes == 1:
        return 0
    return 1 if index == 0 else (2 if index < passes - 1 else 3)


# Direct accumulation.  A record may register natural-layout variants of the
# backward main stage (``bwd_main_natural``; ``bwd_main_pass_natural`` next to
# the key-range-pass form) whose reduce warps add the dK/dV contributions
# straight into the caller's packed FP32 rows (``dkv_acc`` through
# ``dkv_dst_map``): no private accumulator, no zero fill and no ``bwd_cast``.
# The natural drain costs the reduce-bound rows a lane transpose that only rows
# with many keys per query token pay back (B200: S / T >= 16 -> 0.5..4 % faster
# backward, S = T -> 3.7 % slower), so the host takes it by the size rule the
# record carries (``dkv_direct``: ``min_keys_per_query``; direct iff
# S >= min_keys_per_query * T) whenever the caller passes ``dkv_acc``; the
# ``dkv_direct`` keyword of the entry points forces (``True``) or disables
# (``False``) it (``None``, the default, = the rule).  Like ``key_pass_policy``
# the rule may differ per architecture: ``dkv_direct.rules[arch]`` (exactly
# ``DKV_DIRECT_RULE_FIELDS``, and optionally ``DKV_DIRECT_RULE_OPTIONAL_FIELDS``)
# replaces the base on that target, and an
# architecture without a rule (or ``None``, no CUDA device) takes the base.  An
# architecture rule weighs what each path adds to the backward.  The cast path
# adds a zero fill and a cast over the S accumulator rows plus two launches, a
# cost proportional to S; the rule models the extra cost of the natural drain
# of an architecture with a rule (``sm_107a``, where it is slower than the
# permuted one) as proportional to the main stage's work (a fit to measured
# backward crossovers), its T x K_eff (query, selected slot)
# pairs, where K_eff = min(K_slots, ceil(S / num_segments)) bounds the keys a
# query can select by the mean key count of a packed segment (``num_segments``
# as the planners receive it for ``key_pass_policy``).  So the rule keeps the
# cast path where S < min_keys_per_query * T (the base test) or
# T * K_eff >= cast_slots_per_key * S + cast_min_slots, and takes the natural
# drain otherwise: small rows, small top-k and short-document packs have little
# main-stage work and keep the natural drain whatever their S / T.  A rule's
# optional key cap ``cast_max_keys`` limits the work test to S <= cast_max_keys
# (natural drain above it; no cap without the field): on long single-segment
# rows the cast path's advantage is smaller at the largest key counts and turns into a measured
# loss (see the README).  The cap reads the total S, not
# S / num_segments: the planners do not know the longest segment, and a packed
# row can hold one long segment next to short ones.  The registered records
# carry one rule, for ``sm_107a`` (their base ``min_keys_per_query``, 112 slots
# per key, a 2^20-slot floor, and on the NoPE record a 131,072-key cap; see the
# README).
# The planners pass the device's architecture (``arch_for``), the row's top-k
# width and its segment count.  Without the natural stages every ``dkv_acc``
# call takes the cast's accumulate path.  Both paths add the same FP32
# contributions into the same rows (another summation order).
DKV_DIRECT_POLICY_FIELDS = ("min_keys_per_query",)
DKV_DIRECT_RECORD_FIELDS = DKV_DIRECT_POLICY_FIELDS + ("rules",)
# The fields of ``dkv_direct["rules"][arch]``: the base test's count on that target and the two terms of the
# work test (``cast_min_slots`` may be 0), every rule has them; and the optional key cap of the work test
# (``cast_max_keys``: a positive integer when present, no cap when absent).
DKV_DIRECT_RULE_FIELDS = (
    "min_keys_per_query",
    "cast_slots_per_key",
    "cast_min_slots",
)
DKV_DIRECT_RULE_OPTIONAL_FIELDS = ("cast_max_keys",)


def _dkv_direct_count(value: Any, where: str, *, minimum: int = 1) -> int:
    """``value`` as an integer of at least ``minimum`` (1: a positive count, 0: a non-negative one; ``bool``,
    fractions, strings and ``None`` refused)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        kind = "a positive integer" if minimum >= 1 else "a non-negative integer"
        raise ValueError(f"registry record: {where} must be {kind}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class DkvDirectPolicy:
    """The record's direct-accumulation rule (see the comment above)."""

    # the base: direct iff num_kv >= min_keys_per_query * num_queries (4 RoPE, 1 NoPE)
    min_keys_per_query: int
    # the per-target rules: ((arch, (min_keys_per_query, cast_slots_per_key, cast_min_slots[, cast_max_keys])),
    # ...), the key cap last when the rule carries it (sm_107a: (4, 112, 2^20) RoPE, (1, 112, 2^20, 131072) NoPE)
    rules: tuple[tuple[str, tuple[int, ...]], ...] = ()

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> Optional["DkvDirectPolicy"]:
        raw = record.get("dkv_direct")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError(f"registry record: dkv_direct must be a dict, got {raw!r}")
        missing = [name for name in DKV_DIRECT_POLICY_FIELDS if name not in raw]
        if missing:
            raise ValueError(f"registry record: dkv_direct lacks {missing}")
        unknown = sorted(set(raw) - set(DKV_DIRECT_RECORD_FIELDS))
        if unknown:
            raise ValueError(
                f"registry record: dkv_direct has unknown fields {unknown} "
                f"(known: {DKV_DIRECT_RECORD_FIELDS})"
            )
        values = {
            name: _dkv_direct_count(raw[name], f"dkv_direct.{name}")
            for name in DKV_DIRECT_POLICY_FIELDS
        }
        raw_rules = raw.get("rules")
        if raw_rules is None:
            raw_rules = {}
        if not isinstance(raw_rules, dict):
            raise ValueError(
                f"registry record: dkv_direct.rules must map architectures to rules, got {raw_rules!r}"
            )
        known_arches = set(SUPPORTED_COMPUTE_CAPABILITIES.values())
        rules = []
        for arch, rule in raw_rules.items():
            if arch not in known_arches:
                raise ValueError(
                    f"registry record: dkv_direct.rules names {arch!r}, not one of {sorted(known_arches)}"
                )
            if not isinstance(rule, dict) or not (
                set(DKV_DIRECT_RULE_FIELDS)
                <= set(rule)
                <= set(DKV_DIRECT_RULE_FIELDS + DKV_DIRECT_RULE_OPTIONAL_FIELDS)
            ):
                raise ValueError(
                    f"registry record: dkv_direct.rules[{arch!r}] must map exactly "
                    f"{DKV_DIRECT_RULE_FIELDS} (and optionally {DKV_DIRECT_RULE_OPTIONAL_FIELDS}), "
                    f"got {rule!r}"
                )
            rules.append(
                (
                    arch,
                    tuple(
                        _dkv_direct_count(
                            rule[name],
                            f"dkv_direct.rules[{arch!r}].{name}",
                            minimum=0 if name == "cast_min_slots" else 1,
                        )
                        for name in DKV_DIRECT_RULE_FIELDS
                        + DKV_DIRECT_RULE_OPTIONAL_FIELDS
                        if name in rule
                    ),
                )
            )
        return cls(**values, rules=tuple(rules))

    def rule_for(self, arch: Optional[str]) -> Optional[dict[str, int]]:
        """The rule of ``arch`` (``DKV_DIRECT_RULE_FIELDS`` and ``cast_max_keys`` when the rule carries it),
        ``None`` for an architecture without one (or ``None``): the base alone."""
        names = DKV_DIRECT_RULE_FIELDS + DKV_DIRECT_RULE_OPTIONAL_FIELDS
        for name, fields in self.rules:
            if name == arch:
                return dict(zip(names[: len(fields)], fields, strict=True))
        return None

    def min_keys_for(self, arch: Optional[str]) -> int:
        """``min_keys_per_query`` of ``arch`` (an architecture without a rule, or ``None``: the base)."""
        rule = self.rule_for(arch)
        return self.min_keys_per_query if rule is None else rule["min_keys_per_query"]

    def wants(
        self,
        num_queries: int,
        num_kv: int,
        topk: int,
        *,
        num_segments: int = 1,
        arch: Optional[str] = None,
    ) -> bool:
        """Direct accumulation for ``num_queries`` (T) query tokens over ``num_kv`` (S) keys with ``topk`` (K_slots)
        index slots per query and ``num_segments`` packed segments on ``arch``: ``S >= min_keys_for(arch) * T``,
        and, under a rule of ``arch``, also ``T * K_eff < cast_slots_per_key * S + cast_min_slots`` with
        ``K_eff = min(K_slots, ceil(S / num_segments))`` (equality takes the cast path) or ``S > cast_max_keys``
        (only when the rule carries that key cap).  The base reads neither ``topk`` nor ``num_segments``; a rule
        refuses ``num_segments < 1`` (``ValueError``) on a row that passes its base test."""
        T, S = int(num_queries), int(num_kv)
        rule = self.rule_for(arch)
        if rule is None:
            return S >= self.min_keys_per_query * T
        if S < rule["min_keys_per_query"] * T:
            return False
        segments = int(num_segments)
        if segments < 1:
            raise ValueError(f"num_segments must be >= 1, got {num_segments}")
        cap = rule.get("cast_max_keys")
        if cap is not None and S > cap:
            # above the key cap the natural drain, whatever the work (the total S: see the comment above)
            return True
        k_eff = min(int(topk), -(-S // segments))
        return T * k_eff < rule["cast_slots_per_key"] * S + rule["cast_min_slots"]


def record_direct_stages(
    record: dict[str, Any], stages: tuple[str, ...], program: str = cake_jit.PROGRAM
) -> bool:
    """True when the record registers the natural-layout main stage (with its pass form next to the pass stages).

    ``program`` names the stages (``bwd_main_natural`` ... of the RoPE program, their ``nope_`` forms of the NoPE
    program)."""
    main, natural, pass_natural = _program_stages(
        ("bwd_main", "bwd_main_natural", "bwd_main_pass_natural"), program
    )
    pass_stages = _program_stages(KEY_PASS_STAGES, program)
    direct = natural in stages
    if direct:
        if main not in stages:
            raise ValueError(
                f"registry record: {natural} needs the {main} stage next to it"
            )
        if (pass_natural in stages) != all(s in stages for s in pass_stages):
            raise ValueError(
                f"registry record: {pass_natural} must accompany the key-range-pass stages"
            )
        if DkvDirectPolicy.from_record(record) is None:
            raise ValueError(
                "registry record: the natural-layout stages need a dkv_direct policy"
            )
    elif pass_natural in stages:
        raise ValueError(f"registry record: {pass_natural} without {natural}")
    return direct


def plan_dkv_direct(
    record: dict[str, Any],
    stages: tuple[str, ...],
    num_queries: int,
    num_kv: int,
    topk: int,
    *,
    accumulate: bool,
    dkv_direct: Optional[bool] = None,
    program: str = cake_jit.PROGRAM,
    arch: Optional[str] = None,
    num_segments: int = 1,
) -> bool:
    """Does this backward binding add ``dkv_acc`` directly from the main stage?  Only with ``dkv_acc``
    (``accumulate``) and a program registering the natural stages; then ``dkv_direct`` decides: ``None`` (the
    default) applies the record's rule of ``arch`` to the row's ``topk`` index slots and ``num_segments`` packed
    segments (:meth:`DkvDirectPolicy.wants`; ``arch`` ``None``, the default, = the base rule -- the planners pass
    the device's architecture), ``True`` takes the direct path, ``False`` the cast's accumulate path.  Any other
    value raises ``ValueError``.  ``program`` names the stages (see :func:`record_direct_stages`)."""
    if dkv_direct is not None and not isinstance(dkv_direct, bool):
        raise ValueError(f"dkv_direct must be None, True or False, got {dkv_direct!r}")
    if not accumulate or not record_direct_stages(record, stages, program):
        return False
    if dkv_direct is None:
        return DkvDirectPolicy.from_record(record).wants(
            num_queries, num_kv, topk, num_segments=num_segments, arch=arch
        )
    return dkv_direct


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


# The NoPE main stages run a persistent token loop: CTA ``b`` takes tokens ``b, b + grid, ...`` of the launch's
# ``num_queries`` tokens (``token = token_base + token_step * (blockIdx.x + k * gridDim.x)``), so every grid
# <= ``num_queries`` is legal.  One persistent CTA per SM overlaps each token's prologue / epilogue with its
# predecessor's tail and measured 0.5-19 % faster than a CTA per token while the launch's FP32 dkv window
# (``num_kv`` x 2048 B) is within 64 MiB; beyond its architecture's window the CTAs' token drift widens the set of
# keys live in L2 (3-9 % slower at 268-553 MB windows), so those launches keep a CTA per token.  SM100 / SM103 keep
# the persistent grid up to 128 MiB (65,536 keys: 0.8-2.6 % faster backward); on SM107 the 128 MiB window is
# 1.4-3.7 % slower, so it keeps 64 MiB, the window of an architecture without its own entry.
NOPE_PERSISTENT_DKV_BYTES = 64 << 20
NOPE_PERSISTENT_DKV_BYTES_BY_ARCH = {
    "sm_100a": 128 << 20,
    "sm_103a": 128 << 20,
    "sm_107a": 64 << 20,
}
NOPE_DKV_BYTES_PER_KEY = 2048


def nope_bwd_launch_grid(
    num_queries: int, num_kv_in_pass: int, sm_count: int, arch: Optional[str] = None
) -> int:
    """Grid (x) of a NoPE main-stage launch over ``num_queries`` tokens whose key pass covers ``num_kv_in_pass``
    keys -- the kernel's own rule, mirrored: one persistent CTA per SM (``min(num_queries, sm_count)``, at least one)
    while the pass's FP32 dkv window (``num_kv_in_pass`` x 2048 B) is within the window of ``arch``
    (:data:`NOPE_PERSISTENT_DKV_BYTES_BY_ARCH`, :data:`NOPE_PERSISTENT_DKV_BYTES` without an entry), else a CTA per
    token (``num_queries``).  The host never launches zero tokens (the empty paths return before planning).
    """
    window = NOPE_PERSISTENT_DKV_BYTES_BY_ARCH.get(arch, NOPE_PERSISTENT_DKV_BYTES)
    if int(num_kv_in_pass) * NOPE_DKV_BYTES_PER_KEY <= window:
        return max(1, min(int(num_queries), int(sm_count)))
    return int(num_queries)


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


def arch_for(device: Optional[torch.device] = None) -> Optional[str]:
    """Architecture tag of ``device`` (``None`` when unsupported or without CUDA)."""
    if not torch.cuda.is_available():
        return None
    return _arch_of(_device_index(device))


def default_softmax_scale() -> float:
    return D_QK**-0.5


# torch.use_deterministic_algorithms(True): this is the non-deterministic package (the backward adds the dK / dV
# contributions of every query row with unordered FP32 atomics), so every backward launch sequence raises PyTorch's
# alert first; the forward and the preparation never do.
ROPE_BACKWARD_ENTRY = "cake_dsa_sparse_attention_nondet backward"
NOPE_BACKWARD_ENTRY = "cake_dsa_sparse_attention_nondet_nope backward"

# This package's module prefix (the vendored name of a vendored copy).
_PACKAGE = __name__.rpartition(".")[0]


def _caller_stacklevel() -> int:
    """The ``stacklevel`` of the nearest frame outside this package and ``cake_pplx``, for a warning issued by the
    function that calls this one: the caller of the entry point, also through the facade and its decorators (an
    autograd backward reports the autograd frame that called it)."""
    frame = inspect.currentframe()
    level = 0
    while frame is not None:
        parent = frame.f_back
        level += 1
        if parent is not None:
            name = str(parent.f_globals.get("__name__", ""))
            if not (
                name == _PACKAGE
                or name.startswith(_PACKAGE + ".")
                or name == "cake_pplx"
                or name.startswith("cake_pplx.")
            ):
                return level
        frame = parent
    return 2


def _alert_nondeterministic(entry: str) -> None:
    """PyTorch's alert for an operation without a deterministic implementation, when torch's deterministic algorithms
    are enabled: a ``RuntimeError``, or a ``UserWarning`` under ``torch.use_deterministic_algorithms(True,
    warn_only=True)`` after which the backward runs; nothing otherwise.  Called by every backward launch sequence
    (the bound backward of the rope and NoPE programs and the prepared runners' ``backward``) before it allocates its
    backward buffers or launches a backward kernel; the deterministic preparation of the outer entries (a ``dout``
    copy, the plan of a new binding and its row-length vector, the ``dkv_acc`` checks) may run before it.  A backward without query rows launches
    nothing and does not alert.  There is no fallback: the
    deterministic package ``cake_pplx.cake_dsa_sparse_attention_det_train`` has the same entry points (``det`` in
    place of ``nondet``); its outputs repeat bit for bit run to run.  The alert is raised here because PyTorch
    exposes no public Python entry for it."""
    if not torch.are_deterministic_algorithms_enabled():
        return
    if torch.is_deterministic_algorithms_warn_only_enabled():
        warnings.warn(
            f"{entry} does not have a deterministic implementation, but you set "
            "'torch.use_deterministic_algorithms(True, warn_only=True)'",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
        return
    raise RuntimeError(
        f"{entry} does not have a deterministic implementation, but you set "
        "'torch.use_deterministic_algorithms(True)'; use the 'warn_only=True' option if that is acceptable for your "
        "application"
    )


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
    with_o_lo: bool = True,
) -> bool:
    """Whether ``device`` is served by ``program`` (with the backward stages when ``backward``): its record is
    registered for the device's architecture and carries the forward stage (and the delta, main and cast stages
    plus a key-range-pass policy for the backward).  With ``with_o_lo=False`` the forward and delta stages are
    their ``with_o_lo=False`` twins (``cake_jit.NO_OLO_STAGES``), each of which must also ship for the device's
    architecture (:func:`_require_no_olo_stages`, the check a ``with_o_lo=False`` plan makes)."""
    try:
        _, record = record_for(device, program)
    except NotImplementedError:
        return False
    stages = cake_jit.registered_stages(program)
    needed = _program_stages(
        ("fwd", "bwd_delta", "bwd_main", "bwd_cast") if backward else ("fwd",), program
    )
    if not with_o_lo:
        try:
            _require_no_olo_stages(
                program,
                arch_for(device),
                tuple(stage for stage in needed if stage in cake_jit.NO_OLO_STAGES),
            )
        except NotImplementedError:
            return False
        needed = tuple(cake_jit.NO_OLO_STAGES.get(stage, stage) for stage in needed)
    return all(stage in stages for stage in needed) and (
        not backward or "key_pass_policy" in record
    )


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
    ``H`` is ``heads`` (an int) or one of ``heads`` (a tuple: the RoPE form's ``SUPPORTED_HEADS``)."""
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
            f"(16 bytes: TMA descriptor stride), got {head}; slices of a packed [T, H, {D_QK}] query "
            f"or of the [T, H, 256] pre-absorption query are admitted"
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
    """Whether the backward kernels can read ``dout`` in place (:func:`_check_head_tensor` as a predicate; any head
    count of the RoPE form: the call's validation matches it against ``q_latent``)."""
    try:
        _check_head_tensor(dout, "dout", D_LATENT, SUPPORTED_HEADS)
    except ValueError:
        return False
    return True


def _dout_rows_dense(dout: torch.Tensor) -> bool:
    """Whether the delta stage of a multi-window plan reads ``dout [T, H, 512]`` in place: its token stride is ``H``
    head strides, so the (token, head) row ``t * H + h`` sits at ``(t * H + h) * hs`` and the kernel's 64-head row
    split with the virtual strides ``(64 * hs, hs)`` addresses it exactly (see the comment above
    ``SUPPORTED_HEADS``).  Every other admissible layout (a head-major view) is copied once per backward."""
    return int(dout.stride(0)) == int(dout.shape[1]) * int(dout.stride(1))


def _dout_stride_constants(
    dout: Optional[torch.Tensor], *, num_heads: int = NUM_HEADS, copied: bool = False
) -> dict[str, int]:
    """The delta stage's ``dout`` operands: its token / head strides in elements and the element offset of the
    pointer the launcher passes (the validated view itself, 16-byte aligned: offset 0).  Both strides are multiples
    of 8 (validated) and must fit the kernel's int32 arguments (a head-major view's head stride is ``T * 512``).
    Above 64 heads the delta runs over ``T * H`` rows of 64 virtual heads: token stride ``64 * hs`` and head stride
    ``hs`` of a row-dense ``dout`` (:func:`_dout_rows_dense`), or of its dense copy (``copied``: ``hs = 512``)."""
    if dout is None:
        return {}
    if int(num_heads) == NUM_HEADS:
        return dict(
            dout_token_stride=_check_int32("the dout token stride", dout.stride(0)),
            dout_head_stride=_check_int32("the dout head stride", dout.stride(1)),
            dout_offset=0,
        )
    head = D_LATENT if copied else int(dout.stride(1))
    return dict(
        dout_token_stride=_check_int32(
            "the dout virtual token stride", HEAD_WINDOW * head
        ),
        dout_head_stride=_check_int32("the dout head stride", head),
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
    ``H`` (:func:`num_query_heads` reads it).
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


def _check_window_arch(num_heads: int, arch: Optional[str]) -> None:
    """``NotImplementedError`` for ``H > 64`` on an architecture outside ``HEAD_ARCHES`` (:func:`head_window_plan`
    chooses the plan per phase)."""
    if int(num_heads) != NUM_HEADS and arch not in HEAD_ARCHES:
        raise NotImplementedError(
            f"{int(num_heads)} query heads are served on {list(HEAD_ARCHES)}; "
            f"{arch if arch is not None else 'this device'} serves {NUM_HEADS} query heads only"
        )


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
    placement is checked by the callers, so this runs on host tensors.  The NoPE program serves 64 query heads:
    a 96- or 128-head ``q_latent`` raises ``ValueError`` naming the RoPE form, which serves them.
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
        more = (
            f"; the sink form serves {NUM_HEADS} query heads only"
            if sink.ndim == 1 and int(sink.shape[0]) in SUPPORTED_HEADS[1:]
            else ""
        )
        raise ValueError(
            f"sink must be a float32 [{NUM_HEADS}] tensor (one value per query head), "
            f"got {sink.dtype} {tuple(sink.shape)}{more}"
        )
    if sink.stride(0) != 1:
        raise ValueError(f"sink must be contiguous, got stride {tuple(sink.stride())}")


def _check_with_o_lo(with_o_lo: Any) -> None:
    """``with_o_lo`` must be a Python ``bool``: ``True`` (default) -- the forward writes ``o_lo`` and the backward forms
    ``delta`` from ``out + o_lo`` -- or ``False`` -- no ``o_lo``, ``delta`` from ``out`` alone.  Anything else (``0``,
    ``1``, ``None``, a string, a tensor) raises ``ValueError``: the flag picks the gradient's accuracy class and is
    not read by truthiness."""
    if not isinstance(with_o_lo, bool):
        shown = (
            repr(with_o_lo)
            if with_o_lo is None or isinstance(with_o_lo, (int, float, str))
            else f"a {type(with_o_lo).__name__}"
        )
        raise ValueError(f"with_o_lo must be a Python bool, got {shown}")


def _check_o_lo_mode(
    q_latent: Any, o_lo: Optional[torch.Tensor], with_o_lo: bool
) -> None:
    """The pairing of a step backward's ``o_lo`` with its ``with_o_lo``, checked before anything else of the call (no
    plan, no allocation, no launch): ``o_lo`` is ``None`` exactly when ``with_o_lo`` is ``False``.  A
    ``with_o_lo=False`` call refuses a tensor (its forward returned none, and the delta of this mode reads ``out``
    alone); a default call refuses ``None`` when it has query rows (its delta reads ``o_lo``).  A default call
    without query rows launches nothing and accepts ``None``."""
    if not with_o_lo and o_lo is not None:
        raise ValueError("with_o_lo=False takes o_lo=None: its forward returns no o_lo")
    if with_o_lo and o_lo is None and not _no_query_rows(q_latent):
        raise ValueError("with_o_lo=True needs the o_lo its forward returned, got None")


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
    and raises ``ValueError`` on a violation.  Returns ``(operand, row_stride)``: the raw-pointer operand of the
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
    elif check_dst_map:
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
# Workspace
# ---------------------------------------------------------------------------


def _align(nbytes: int) -> int:
    return -(-int(nbytes) // WORKSPACE_ALIGN) * WORKSPACE_ALIGN


def workspace_layout(
    num_queries: int,
    num_kv: int,
    topk: int,
    *,
    backward: bool = True,
    key_passes: int = 1,
    dkv_direct: bool = False,
    token_chunk: Optional[int] = None,
    num_heads: int = NUM_HEADS,
    with_o_lo: bool = True,
    dout_copy: bool = False,
    fused_forward: bool = False,
    fused_backward: bool = False,
) -> dict:
    """Byte ``(offset, size)`` of every workspace region plus ``"total"``.

    The ``topk_length`` region backs a full-length vector when the caller
    passes none; ``delta`` (``num_heads`` FP32 per token) and the FP32 dK/dV
    accumulators exist for the
    backward (a direct binding, ``dkv_direct``, adds into the caller's
    ``dkv_acc`` and has no accumulators).  A backward with more than one
    key-range pass adds the FP32 dQ partials (147,456 B per token), the
    compacted keys of one pass (``topk`` int32 per token) and the per-token
    counts for the tokens of one launch chunk: ``min(num_queries,
    token_chunk)`` rows (the whole row without a ``token_chunk``).

    Above 64 heads (``num_heads`` 96 or 128, see the comment above
    ``SUPPORTED_HEADS``) a backward whose ``dout`` token stride is not ``H``
    head strides (``dout_copy``, :func:`_dout_rows_dense`) adds the dense
    ``dout`` copy ``[T, H, 512]`` BF16 on both plans.  The two-window bridge
    adds, for the forward, its window scratch ``fwd_lse`` (``[T, 64]`` FP32)
    and, with ``with_o_lo``, ``fwd_o_lo`` (``[T, 64, 512]`` BF16), and for the
    backward the per-window stats ``window_lse`` / ``window_delta`` (``[2, T,
    64]`` FP32 each); its dQ partials stay one row per token (the windows reuse
    them).  A head-window forward (``fused_forward``) writes the ``[T, H]``
    outputs directly and has no window scratch; a head-window backward
    (``fused_backward``) reads the ``[T, H]`` statistics directly and has no
    per-window stats, and its key-range passes hold one dQ partial row per
    (token, window) work item, ``2 x`` the chunk's tokens (the compacted keys
    and counts stay one row per token; ``token_chunk`` is then the head-window
    chunk, :meth:`KeyPassPolicy.token_chunk` with two items per token).  A
    64-head layout is the layout of 0.6.1, region for region.
    """
    windows = int(num_heads) != NUM_HEADS
    if windows:
        head_windows(num_heads)  # refuses an unsupported count
    elif fused_forward or fused_backward:
        raise ValueError("the head-window plans serve more than 64 query heads")
    sizes = [("topk_length", num_queries * 4)]
    if windows and not fused_forward:
        sizes.append(("fwd_lse", num_queries * HEAD_WINDOW * 4))
        if with_o_lo:
            sizes.append(("fwd_o_lo", num_queries * HEAD_WINDOW * D_LATENT * 2))
    if backward:
        sizes.append(("delta", num_queries * int(num_heads) * 4))
        if windows:
            if not fused_backward:
                stats = len(head_windows(num_heads)) * num_queries * HEAD_WINDOW * 4
                sizes += [("window_lse", stats), ("window_delta", stats)]
            if dout_copy:
                sizes.append(("dout_copy", num_queries * int(num_heads) * D_LATENT * 2))
        if not dkv_direct:
            sizes += [
                ("dkv_latent_acc", num_kv * D_LATENT * 4),
                ("dk_rope_acc", num_kv * D_ROPE * 4),
            ]
        if int(key_passes) > 1:
            rows = (
                int(num_queries)
                if token_chunk is None
                else min(int(num_queries), int(token_chunk))
            )
            items = rows * (HEAD_WINDOW_ITEMS if windows and fused_backward else 1)
            sizes += [
                ("dq_partial", items * DQ_PARTIAL_BYTES_PER_TOKEN),
                ("key_scratch", rows * int(topk) * 4),
                ("pass_counts", rows * 4),
            ]
    return _layout_of(sizes)


def _layout_of(sizes: list[tuple[str, int]]) -> dict:
    """``name -> (offset, size)`` of the regions ``sizes`` in order, each at a ``WORKSPACE_ALIGN`` offset, plus ``"total"``."""
    layout: dict = {}
    offset = 0
    for name, nbytes in sizes:
        layout[name] = (offset, nbytes)
        offset += _align(nbytes)
    layout["total"] = offset
    return layout


def workspace_layout_nope(
    num_queries: int,
    num_kv: int,
    topk: int,
    *,
    backward: bool = True,
    key_passes: int = 1,
    dkv_direct: bool = False,
    token_chunk: Optional[int] = None,
    sink: bool = False,
) -> dict:
    """Byte ``(offset, size)`` of every workspace region of a NoPE binding plus ``"total"``.

    As :func:`workspace_layout` without the rope accumulator: the ``topk_length`` vector, and for the backward
    ``delta`` and -- unless the natural-layout main stage adds straight into the natural FP32 ``dkv`` buffer
    (``dkv_direct``: the caller's ``dkv_acc`` or the fresh output) -- the kernels' permuted FP32 accumulator
    ``dkv_latent_acc`` (``S * 2048`` B), plus the pass scratch of a multi-pass backward (``dq_partial`` at 131,072 B
    per token, ``key_scratch``, ``pass_counts`` for the tokens of one launch chunk).  A backward with a sink
    (``sink``) adds the sink-gradient stage's scratch: ``dsink_partial``, one FP32 partial per (token chunk, head)
    (:func:`nope_dsink_partial_rows` rows of 256 B), and ``dsink_ticket``, its 32-bit completion counter (zero-filled
    by the host before every backward).  The workspace is scratch only: none of it is retained between the forward
    and the backward.
    """
    sizes = [("topk_length", num_queries * 4)]
    if backward:
        sizes.append(("delta", num_queries * NUM_HEADS * 4))
        if sink:
            sizes += [
                ("dsink_partial", nope_dsink_partial_rows(num_queries) * NUM_HEADS * 4),
                ("dsink_ticket", 4),
            ]
        if not dkv_direct:
            sizes.append(("dkv_latent_acc", num_kv * D_LATENT * 4))
        if int(key_passes) > 1:
            rows = (
                int(num_queries)
                if token_chunk is None
                else min(int(num_queries), int(token_chunk))
            )
            sizes += [
                ("dq_partial", rows * NOPE_DQ_PARTIAL_BYTES_PER_TOKEN),
                ("key_scratch", rows * int(topk) * 4),
                ("pass_counts", rows * 4),
            ]
    return _layout_of(sizes)


def nope_dsink_partial_rows(num_queries: int) -> int:
    """Rows of the sink-gradient stage's FP32 partials over ``num_queries`` tokens: one per chunk of
    :data:`NOPE_DSINK_CHUNK_TOKENS` tokens (``ceil(T / 64)``)."""
    return -(-int(num_queries) // NOPE_DSINK_CHUNK_TOKENS)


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
    num_heads: int = NUM_HEADS,
    with_o_lo: bool = True,
    dout_copy: Optional[bool] = None,
) -> int:
    """Workspace bytes :func:`prepare_dsa_train` needs for ``(T, S, topk)`` on ``device``.

    ``key_passes`` / ``num_segments`` as in :func:`prepare_dsa_train`
    (``None`` = the record's policy; the packed segment count of the key row,
    which the key-pass policy and the direct rule read);
    ``dkv_acc`` = the binding will accumulate into a caller-provided ``dkv_acc``
    (a direct binding needs no FP32 accumulators; see :func:`plan_dkv_direct`),
    with ``dkv_direct`` as in :func:`prepare_dsa_train` (``None``, the default,
    = the record's rule of the device's architecture for ``(T, S, topk,
    num_segments)``; ``True`` / ``False`` force / disable the direct path).
    ``num_heads`` is the binding's query head count ``H`` (64, 96 or 128) and
    ``with_o_lo`` its mode; see :func:`workspace_layout`.  ``dout_copy``
    sizes the dense ``dout`` copy of a backward over more than 64 heads, which
    a ``dout`` whose token stride is not ``H`` head strides needs
    (:func:`_dout_rows_dense`; the head-major view an output projection hands
    back is one): ``None`` (the default) includes it for every such backward,
    the upper bound that serves any ``dout`` layout; ``True`` / ``False`` give
    the exact size for a ``dout`` that needs it / does not (a dense ``[T, H,
    512]`` or a packed-slice ``dout``).  A 64-head binding never copies.  Above
    64 heads the size is that of the plan the device's architecture serves:
    the head-window plan of a phase where the program ships its head-window
    build (:func:`head_window_plan`), else the two-window bridge's.  The
    workspace is scratch: the state a training step retains between its
    forward and its backward is :func:`dsa_train_retained_size`.
    """
    _, record = record_for(device)
    arch = arch_for(device)
    _check_window_arch(num_heads, arch)
    stages = cake_jit.registered_stages()
    direct = bool(backward) and plan_dkv_direct(
        record,
        stages,
        num_queries,
        num_kv,
        topk,
        accumulate=bool(dkv_acc),
        dkv_direct=dkv_direct,
        arch=arch,
        num_segments=num_segments,
    )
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
            head_windows=head_window_key_passes_rule(num_heads, arch, direct),
        )
        if backward
        else 1
    )
    hw_forward, hw_main = head_window_plan(
        num_heads,
        arch,
        with_o_lo=with_o_lo,
        backward=bool(backward),
        key_passes=passes,
        dkv_direct=direct,
    )
    fused_backward = hw_main is not None
    return int(
        workspace_layout(
            num_queries,
            num_kv,
            topk,
            backward=backward,
            key_passes=passes,
            dkv_direct=direct,
            token_chunk=_record_token_chunk(
                record, topk, HEAD_WINDOW_ITEMS if fused_backward else 1
            ),
            num_heads=num_heads,
            with_o_lo=with_o_lo,
            dout_copy=int(num_heads) != NUM_HEADS
            and (dout_copy is None or bool(dout_copy)),
            fused_forward=hw_forward is not None,
            fused_backward=fused_backward,
        )["total"]
    )


def retained_layout(
    num_queries: int,
    *,
    num_heads: int = NUM_HEADS,
    with_o_lo: bool = True,
    derive_topk_length: bool = True,
    varlen_topk: Optional[int] = None,
) -> dict[str, int]:
    """Bytes of the state a RoPE training step retains from its forward to its backward, by tensor, plus
    ``"total"``: the tensors the autograd entries create in the forward and save for the backward.  Not counted:
    their inputs, a caller ``topk_length`` and the returned ``out`` (``[T, H, 512]`` BF16, ``H * 1024`` B per token,
    the call's output, which the autograd node saves too).

    * Both entries: ``lse`` (``[T, H]`` FP32) and, with ``with_o_lo``, ``o_lo`` (``[T, H, 512]`` BF16).
    * The flat entry (:func:`cake_dsa_sparse_attention_nondet`) called without lengths, ``derive_topk_length``: the
      forward-derived ``topk_length`` (``[T]`` int32).
    * The packed entry (:func:`cake_dsa_sparse_attention_nondet_varlen`), ``varlen_topk = K_slots`` (the slot count
      ``gather_kv_indices.shape[1]``): on both of its routes (the index-preparation stage and the
      ``offset_gather_kv_indices(..., compact=True)`` fallback) it builds fresh compacted rows ``indices`` (``[T,
      K_slots]`` int32) and their counts ``topk_length`` (``[T]`` int32, with or without a caller cut) and saves
      both; ``derive_topk_length`` is then not read.

    Under ``torch.utils.checkpoint(..., use_reentrant=False)`` none of it is kept: the forward is recomputed.  The
    per-call scratch of either pass is :func:`workspace_layout`, not retained."""
    T, H = int(num_queries), int(num_heads)
    head_windows(H)  # refuses an unsupported count
    sizes = {"lse": T * H * 4}
    if with_o_lo:
        sizes["o_lo"] = T * H * D_LATENT * 2
    if varlen_topk is not None:
        sizes["indices"] = T * int(varlen_topk) * 4
    if derive_topk_length or varlen_topk is not None:
        sizes["topk_length"] = T * 4
    sizes["total"] = sum(sizes.values())
    return sizes


def dsa_train_retained_size(
    num_queries: int,
    *,
    num_heads: int = NUM_HEADS,
    with_o_lo: bool = True,
    derive_topk_length: bool = True,
    varlen_topk: Optional[int] = None,
) -> int:
    """Retained bytes of one RoPE training step (:func:`retained_layout`'s ``"total"``)."""
    return retained_layout(
        num_queries,
        num_heads=num_heads,
        with_o_lo=with_o_lo,
        derive_topk_length=derive_topk_length,
        varlen_topk=varlen_topk,
    )["total"]


def _plan_nope_direct(
    record: dict[str, Any],
    stages: tuple[str, ...],
    num_queries: int,
    num_kv: int,
    topk: int,
    dkv_direct: Optional[bool],
    *,
    num_segments: int = 1,
    arch: Optional[str] = None,
) -> bool:
    """Does a NoPE backward add its dK + dV straight into the natural FP32 buffer from the main stage?

    Every NoPE backward accumulates into a natural-layout FP32 ``[S_dst, >= 512]`` buffer -- the caller's
    ``dkv_acc`` or the fresh ``dkv`` the backend allocates and zero-fills -- so the record's rule of ``arch``
    (and the ``dkv_direct`` keyword) applies to both forms: :func:`plan_dkv_direct` with ``accumulate=True``
    over the row's ``topk`` (K_slots) index slots and ``num_segments`` packed segments.  The NoPE record's base
    rule (``min_keys_per_query`` 1, ``sm_100a`` / ``sm_103a``) takes the natural stage whenever the row has at
    least one key per query (every packed causal problem; measured faster than the permuted accumulator plus cast
    on every row there).  Its ``sm_107a`` rule (see :class:`DkvDirectPolicy`) takes the permuted accumulator and
    the cast also where the main stage's work is large against the key count, ``T * K_eff >= 112 * S + 2^20``
    with ``K_eff = min(K_slots, ceil(S / num_segments))``, on rows of at most 131,072 keys (``cast_max_keys``):
    there the natural drain, slower on that target, costs more than the cast path's zero fill and cast; above
    the cap the natural drain serves every row with at least one key per query (on long single-segment rows the
    cast path's advantage is smaller at the largest key counts and turns into a loss: at ``T`` 32,768 it measured
    faster at 131,072 keys and slower at 163,840 (the backward median in both runs, beyond the spread only in the 0.984
    run); see the README).
    A row with fewer keys than query tokens, an ``sm_107a`` row of at most 131,072 keys on the cast side of the
    work test, or ``dkv_direct=False`` uses the permuted accumulator and the cast.
    Without the natural-layout stages the kernels' permuted accumulator and the cast serve both forms.
    """
    return plan_dkv_direct(
        record,
        stages,
        num_queries,
        num_kv,
        topk,
        accumulate=True,
        dkv_direct=dkv_direct,
        program=cake_jit.NOPE_PROGRAM,
        arch=arch,
        num_segments=num_segments,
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
    sink: bool = False,
) -> int:
    """Workspace bytes :func:`prepare_dsa_nope_train` needs for ``(T, S, K_slots)`` on ``device``.

    ``key_passes`` / ``num_segments`` as in :func:`prepare_dsa_nope_train` (``None`` = the NoPE record's policy;
    the packed segment count of the key row, which the key-pass policy and the direct rule read); ``dkv_direct`` as
    there (``None``, the default, = the record's rule of the device's architecture for ``(T, S, K_slots,
    num_segments)``; ``True`` / ``False`` force / disable the direct path).  Unlike :func:`dsa_train_workspace_size`
    the layout does not depend on whether the caller passes ``dkv_acc``: a fresh ``dkv`` is accumulated under the
    same rule (see :func:`_plan_nope_direct`).  ``sink=True`` (a binding with a sink) adds the backward's
    sink-gradient scratch, ``ceil(T / 64) * 256 + 4`` bytes before alignment (see :func:`workspace_layout_nope`);
    the state a sink call retains for its backward grows by the reference to the caller's ``sink`` alone.
    """
    program = cake_jit.NOPE_PROGRAM
    _, record = record_for(device, program)
    arch = arch_for(device)
    stages = cake_jit.registered_stages(program)
    direct = bool(backward) and _plan_nope_direct(
        record,
        stages,
        num_queries,
        num_kv,
        topk,
        dkv_direct,
        num_segments=num_segments,
        arch=arch,
    )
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
    return int(
        workspace_layout_nope(
            num_queries,
            num_kv,
            topk,
            backward=backward,
            key_passes=passes,
            dkv_direct=direct,
            token_chunk=_record_token_chunk(record, topk),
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
    """Cached ``[1 .. topk]`` int32 on ``device`` (constant per problem)."""
    key = (int(topk), str(device))
    pos = _SLOT_POSITIONS.get(key)
    if pos is None:
        pos = torch.arange(1, int(topk) + 1, device=device, dtype=torch.int32)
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
    """tvm-ffi environment-stream context for torch's current stream on device ``index``.

    A binding call that receives a torch tensor needs none: tvm-ffi binds the call to torch's current stream of
    that tensor's device (a side stream or a capture stream alike) and restores the environment stream after it,
    so the launches over torch tensors run without it.  A launch whose operands are all converted tvm-ffi views
    (:func:`_ffi_values`: the NoPE forward's pre-bound launches) has no tensor to take the stream from and runs
    inside this context, as do the prepared runner's launches."""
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


@dataclass(frozen=True)
class WindowLaunch:
    """A launch key of a plan over more than 64 heads: the 64-head plan's launch ``key`` (a stage name or a pass key
    ``(stage, chunk index, pass index)``) on the head window ``[head0, head0 + 64)`` of the ``phase`` (``"fwd"`` or
    ``"bwd"``): its query, ``out`` / ``dout`` / ``dq`` operands are head slices of the call's tensors, its ``lse`` /
    ``o_lo`` / ``delta`` operands the window's contiguous scratch (see the comment above ``SUPPORTED_HEADS``)."""

    phase: str
    head0: int
    key: Any


@dataclass(frozen=True)
class HeadStep:
    """A device-copy step of a plan over more than 64 heads (torch copies on the current stream, each through the
    widest element view its operands allow, :func:`_wide_copy`: no kernel of the program, no host synchronization,
    capturable): ``"fwd_copy"`` after the forward window ``head0`` (the heads it owns of its ``lse`` / ``o_lo``
    scratch into the ``[T, H]`` outputs), ``"dout_copy"`` (a ``dout`` the delta cannot read in place,
    :func:`_dout_rows_dense`, into its dense workspace copy) and ``"window_stats"`` (the per-window ``lse`` /
    ``delta`` of the backward, the pad heads of ``W1`` at ``+inf`` / ``0``)."""

    name: str
    head0: int = 0


def _window_values(
    plan: "_Plan",
    values: dict[str, Any],
    t: dict[str, torch.Tensor],
    phase: str,
    head0: int,
) -> dict[str, Any]:
    """``values`` of the window ``[head0, head0 + 64)`` of ``phase`` (:class:`WindowLaunch`)."""
    window = slice(int(head0), int(head0) + HEAD_WINDOW)
    v = dict(values)
    v["q_latent"] = t["q_latent"][:, window]
    v["q_rope"] = t["q_rope"][:, window]
    if phase == "fwd":
        v["out"] = t["out"][:, window]
        v["lse"] = t["fwd_lse"]
        if plan.with_o_lo:
            v["o_lo"] = t["fwd_o_lo"]
        return v
    index = plan.head_windows.index(int(head0))
    # the dout the delta read (the dense copy when the plan makes one): the main stage reads its window slice
    v["dout"] = values["dout"][:, window]
    v["dq_latent"] = t["dq_latent"][:, window]
    v["dq_rope"] = t["dq_rope"][:, window]
    v["lse"] = t["window_lse"][index]
    v["delta"] = t["window_delta"][index]
    return v


# The element types of a head step's copies (:func:`_wide_copy`), widest first.  A head slice of ``o_lo`` / ``lse`` is
# strided, so torch copies it element by element; as BF16 / FP32 elements that copy moves 2 / 4 bytes per element
# and reaches a fraction of the memory bandwidth, as 16-byte elements several times more.
_WIDE_COPY_DTYPES = (torch.complex128, torch.int64, torch.int32)


def _wide_view(x: torch.Tensor, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """``x``'s bytes as ``dtype`` elements (its last dimension shrunk), or ``None`` where that view does not exist:
    ``dtype`` is not wider than ``x``'s element, the last dimension is not contiguous or not a whole number of
    ``dtype`` elements, or another stride, the storage offset or the address is not a multiple of one."""
    size, width = x.element_size(), dtype.itemsize
    if width <= size or width % size or x.dim() == 0 or x.stride(-1) != 1:
        return None
    if (
        (x.shape[-1] * size) % width
        or (x.storage_offset() * size) % width
        or x.data_ptr() % width
    ):
        return None
    if any((stride * size) % width for stride in x.stride()[:-1]):
        return None
    return x.view(dtype)


def _wide_copy(dst: torch.Tensor, src: torch.Tensor) -> Optional[torch.dtype]:
    """``dst.copy_(src)`` for two tensors of one dtype and shape through the widest of ``_WIDE_COPY_DTYPES`` that
    views both (:func:`_wide_view`): the same bytes in fewer, wider elements, a byte copy and so bit for bit the
    copy ``copy_`` makes (no element is converted or computed).  Returns that element type, or ``None`` after a plain
    ``copy_`` (other dtypes or shapes, no common view, no elements)."""
    if dst.dtype == src.dtype and dst.shape == src.shape and dst.numel() > 0:
        for dtype in _WIDE_COPY_DTYPES:
            wide_dst, wide_src = _wide_view(dst, dtype), _wide_view(src, dtype)
            if wide_dst is not None and wide_src is not None:
                wide_dst.copy_(wide_src)
                return dtype
    dst.copy_(src)
    return None


def _head_step(plan: "_Plan", step: HeadStep, t: dict[str, torch.Tensor]) -> None:
    """Run the device-copy ``step`` of ``plan`` over the call's tensors ``t`` (:class:`HeadStep`)."""
    H = plan.num_heads
    if step.name == "fwd_copy":
        lo, hi = window_owned_heads(H, step.head0)
        a, b = lo - step.head0, hi - step.head0
        _wide_copy(t["lse"][:, lo:hi], t["fwd_lse"][:, a:b])
        if plan.with_o_lo:
            _wide_copy(t["o_lo"][:, lo:hi], t["fwd_o_lo"][:, a:b])
    elif step.name == "dout_copy":
        _wide_copy(t["dout_copy"], t["dout"])
    elif step.name == "window_stats":
        lse, delta = t["lse"], t["delta"]
        for index, head0 in enumerate(plan.head_windows):
            lo, hi = window_owned_heads(H, head0)
            a, b = lo - head0, hi - head0
            _wide_copy(t["window_lse"][index, :, a:b], lse[:, lo:hi])
            _wide_copy(t["window_delta"][index, :, a:b], delta[:, lo:hi])
            if a > 0:
                # the pad heads of W1 (W0's): P = 0 and dS = 0, so they add nothing and their dq is overwritten
                t["window_lse"][index, :, :a].fill_(math.inf)
                t["window_delta"][index, :, :a].zero_()
    else:
        raise ValueError(f"unknown head step {step.name!r}")


@dataclass(frozen=True)
class _HeadStepLaunch:
    """A prepared runner's :class:`HeadStep` over its bound tensors."""

    plan: "_Plan" = field(repr=False)
    step: HeadStep
    tensors: dict[str, torch.Tensor] = field(repr=False)

    def __call__(self) -> None:
        _head_step(self.plan, self.step, self.tensors)


def _run_keys(
    plan: "_Plan",
    values: dict[str, Any],
    keys: tuple,
    t: Optional[dict[str, torch.Tensor]] = None,
) -> None:
    """The launches of ``keys`` of ``plan`` over ``values`` (the eager bindings): a stage name, a pass key ``(stage,
    chunk index, pass index)`` with its overrides, and -- on a plan over more than 64 heads, with the call's tensors
    ``t`` -- a :class:`WindowLaunch` over its window's values and a :class:`HeadStep`."""
    window_values: dict[tuple[str, int], dict[str, Any]] = {}
    for key in keys:
        stage_values = values
        if isinstance(key, HeadStep):
            _head_step(plan, key, t)
            continue
        if isinstance(key, WindowLaunch):
            slot = (key.phase, key.head0)
            stage_values = window_values.get(slot)
            if stage_values is None:
                stage_values = window_values[slot] = _window_values(
                    plan, values, t, key.phase, key.head0
                )
            key = key.key
        if isinstance(key, tuple):
            stage, chunk, index = key
            e = plan.entries[(stage, chunk)]
            e.launcher(
                e.run, _key_values(plan, stage_values, stage, chunk, index), e.grid
            )
        else:
            e = plan.entries[key]
            e.launcher(e.run, _key_values(plan, stage_values, key), e.grid)


def _key_values(
    plan: "_Plan",
    values: dict[str, Any],
    stage: str,
    chunk: Optional[int] = None,
    index: Optional[int] = None,
) -> dict[str, Any]:
    """The launch values of ``stage`` of ``plan`` over the bound ``values`` -- of its pass ``index`` of token chunk
    ``chunk`` for a pass key: the plan's own values of a head-window stage (``plan.stage_values``: its item count,
    head count, window selector and item-space token order) over ``values``, then the pass overrides, whose first
    token and token count a head-window stage counts in work items (``HEAD_WINDOW_ITEMS`` per token).  ``values``
    itself (the same dict) for a 64-head plan's stage key."""
    stage_values = getattr(plan, "stage_values", None)
    own = stage_values.get(stage) if stage_values else None
    if own:
        values = dict(values, **own)
    if chunk is None:
        return values
    over = plan.pass_overrides[chunk][index]
    if stage in _HEAD_WINDOW_BUILDS:
        over = dict(
            over,
            token_base=HEAD_WINDOW_ITEMS * over["token_base"],
            num_tokens=HEAD_WINDOW_ITEMS * over["num_tokens"],
        )
    return dict(values, **over)


def _stage_entry(
    stage: str,
    arch: str,
    scalars: dict,
    program: str = cake_jit.PROGRAM,
    grid: Optional[tuple[int, int, int]] = None,
) -> _StageEntry:
    """Resolve ``stage`` of ``program`` for ``arch``: the generated launcher, its grid (``grid`` replaces the generated
    rule: the NoPE main stages' persistent grid, :func:`nope_bwd_launch_grid`) and the entry of the loaded module."""
    if grid is None:
        grid = cake_launch.GRID[stage](
            scalars["num_queries"], scalars["num_kv"], scalars["topk"]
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


@dataclass(frozen=True)
class _Plan:
    """Everything a binding of one input geometry needs that does not depend on
    which storage the tensors live in: the validated sizes, the key-range
    passes, the workspace layout, the launch constants, and the resolved stage
    entries.  :func:`prepare_dsa_train` binds a plan to the caller's tensors;
    the eager entry points keep plans in :data:`BINDING_CACHE` and bind them to
    the tensors of every call.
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
    key_passes: int
    # The backward adds the dK/dV gradients into the caller's packed FP32 ``dkv_acc``
    # (row stride and map presence baked into the accumulating launch's constants).
    accumulate_dkv: bool
    # ... from the natural-layout main stage itself (no accumulators, no cast launch).
    dkv_direct: bool
    # The forward kernel derives the row lengths into the ``topk_length`` vector it receives.
    derive_length: bool
    # The segment count the plan was resolved with.  The pass policy reads only whether it exceeds 1; the direct
    # rule of an architecture with a rule reads the mean segment length where it bounds the top-k width.  The
    # backward binding keys hold that class and, where the rule reads the count, the rule's decision
    # (:func:`_segment_key`): a cached plan serves every multi-segment count with the same drain.
    num_segments: int
    device_index: int
    layout: dict = field(repr=False)
    scalars: dict = field(repr=False)
    # Launch values that follow from the geometry alone (every stage selects from them).
    constants: dict[str, Any] = field(repr=False)
    # ``(pass_lo, pass_hi, dq_mode, token_base, num_tokens)`` overrides of every
    # (token chunk, key-range pass) of a multi-pass backward (empty for one pass).
    pass_overrides: tuple[tuple[dict[str, int], ...], ...]
    # stage name -> entry; the pass stages of a multi-pass backward are keyed ``(stage, chunk index)``
    entries: dict[Any, _StageEntry] = field(repr=False)
    backward_order: tuple
    # The program's forward stage(s) (``module_name`` is the program) and the FP32 dQ partial bytes per
    # token of its pass scratch; the NoPE plans set both.  Above 64 heads the forward's launch keys are
    # :class:`WindowLaunch` and :class:`HeadStep` objects, as are those of ``backward_order``.
    forward_stages: tuple = FORWARD_STAGES
    dq_partial_bytes_per_token: int = DQ_PARTIAL_BYTES_PER_TOKEN
    # NoPE: the backward returns a fresh natural FP32 ``dkv`` (no caller ``dkv_acc``).
    fresh_dkv: bool = False
    # NoPE: the call has a trainable per-head sink (the forward's sink build; the backward's sink-gradient stage).
    sink: bool = False
    # ``False``: the plan runs the ``with_o_lo=False`` twins of the forward and the delta stage
    # (``cake_jit.NO_OLO_STAGES``); the kernels' ``o_lo`` operand is the zero-size placeholder (:func:`_o_lo_operand`).
    with_o_lo: bool = True
    # The query head count H of the RoPE call and, above 64 heads, the first head of each 64-head window in launch
    # order (``head_windows``; empty on a 64-head plan, whose launches are 0.6.1's); ``dout_copy``: the
    # multi-window backward copies ``dout`` into its dense workspace copy first (:func:`_dout_rows_dense`).
    num_heads: int = NUM_HEADS
    head_windows: tuple[int, ...] = ()
    dout_copy: bool = False
    # Above 64 heads: the forward / the backward runs the head-window builds (``HEAD_WINDOW_STAGES``; one launch per
    # stage over the ``2 T`` items, the ``[T, H]`` tensors addressed directly) instead of the two-window bridge; the
    # forward's may be the single-pass forward (``SINGLE_PASS_STAGES``: one launch over the ``T`` tokens).
    fused_forward: bool = False
    fused_backward: bool = False
    # Head-window stage -> the launch values that replace the bound values for it: ``num_queries`` (the item count
    # ``2 T``), ``num_heads``, ``wsel`` and, for a main stage, the item-space ``token_base`` / ``token_step`` (the
    # pass overrides of a key-pass build count its first token and its tokens in items, :func:`_key_values`); a
    # single-pass forward's: ``num_queries = T`` and ``num_heads``.
    stage_values: dict = field(default_factory=dict, repr=False)

    def launch_keys(self) -> tuple:
        return tuple(self.forward_stages) + self.backward_order

    @property
    def pass_rows(self) -> int:
        """Rows of the dQ partial scratch (the work items of one launch chunk: its tokens, ``2 x`` on a head-window
        backward; 0 without passes)."""
        if "dq_partial" not in self.layout:
            return 0
        return self.layout["dq_partial"][1] // self.dq_partial_bytes_per_token

    @property
    def pass_tokens(self) -> int:
        """Token rows of the compacted-key scratch and the counts (one launch chunk's tokens; 0 without passes)."""
        if "pass_counts" not in self.layout:
            return 0
        return self.layout["pass_counts"][1] // 4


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


def _main_accumulator_constants(
    direct: bool, dst_row_stride: int, has_map: bool
) -> dict[str, int]:
    """The main stage's accumulator operands (every main-stage program declares them; the permuted program reads
    them inert): the private permuted accumulators -- 512 / 64 FP32 elements per row, rope column 0, no map -- or,
    for a direct binding, the caller's packed rows: their row stride for both, rope column 512, the map flag."""
    if direct:
        return dict(
            dkv_stride=int(dst_row_stride),
            dkr_stride=int(dst_row_stride),
            dkr_col0=D_LATENT,
            dkv_has_map=int(bool(has_map)),
        )
    return dict(dkv_stride=D_LATENT, dkr_stride=D_ROPE, dkr_col0=0, dkv_has_map=0)


#: The (plan, architecture) pairs whose main launches walk the tokens in descending order (``token_base = T - 1``,
#: ``token_step = -1``) when the backward runs a single key pass: those where no measured row of the plan is slower
#: with it.  Every other pair and every multi-pass backward keep ascending order.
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
    with_o_lo: bool,
) -> _Plan:
    """Validate one geometry and resolve its plan (no allocation, no launch).  ``dkv_direct`` / ``check_dst_map``
    as in :func:`prepare_dsa_train`.  ``with_o_lo=False`` plans the ``with_o_lo=False`` twins of the forward and the
    delta stage (:func:`_require_no_olo_stages`).  A call over ``H > 64`` query heads plans, per phase, the
    head-window builds where the program ships them for the device's architecture (:func:`head_window_plan`) and the
    two-window bridge otherwise (the comment above ``SUPPORTED_HEADS``, :func:`_window_order`); a 64-head plan is
    0.6.1's, launch for launch."""
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    num_queries, num_kv, topk = validate_dsa_train_inputs(
        q_latent, q_rope, kv_latent, k_rope, indices, topk_length, dout=dout
    )
    H = num_query_heads(q_latent)
    windows = H != NUM_HEADS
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
    _check_cuda_device(tensors, device)
    module_name, record = record_for(device)
    arch = arch_for(device)
    _check_window_arch(H, arch)
    stages = cake_jit.registered_stages()
    if not with_o_lo:
        _require_no_olo_stages(
            cake_jit.PROGRAM, arch, ("fwd", "bwd_delta") if backward else ("fwd",)
        )
    if backward and not generated_program_available(
        device, backward=True, with_o_lo=with_o_lo
    ):
        raise NotImplementedError(
            f"the registered DSA training program {module_name!r} has no backward stages "
            f"(registered: {stages}); forward-only use is available"
        )
    # direct accumulation: the natural-layout main stage adds into dkv_acc when the record registers it and its
    # rule (or the caller's ``dkv_direct``) selects it; otherwise the cast's accumulate path
    direct = bool(backward) and plan_dkv_direct(
        record,
        stages,
        num_queries,
        num_kv,
        topk,
        accumulate=accumulate,
        dkv_direct=dkv_direct,
        arch=arch,
        num_segments=num_segments,
    )
    if softmax_scale is None:
        softmax_scale = default_softmax_scale()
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
            head_windows=head_window_key_passes_rule(H, arch, direct),
        )
        if backward
        else 1
    )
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
    _check_output(
        outputs.get("dkv_latent"), "dkv_latent", (num_kv, D_LATENT), torch.bfloat16
    )
    _check_output(outputs.get("dk_rope"), "dk_rope", (num_kv, D_ROPE), torch.bfloat16)
    # a multi-window backward reads dout through the delta's virtual 64-head rows: a dout whose token stride is not
    # H head strides is copied once per backward into the workspace (the main windows read the same copy; the
    # fused-delta main build has no delta launch and still reads the copy)
    dout_copy = bool(backward) and windows and not _dout_rows_dense(dout)
    # above 64 heads: the head-window builds of the forward and of the backward's main stage where the program ships
    # them for this architecture (one launch over the 2 T (token, window) items each), else the two-window bridge
    hw_forward, hw_main = head_window_plan(
        H,
        arch,
        with_o_lo=with_o_lo,
        backward=bool(backward),
        key_passes=passes,
        dkv_direct=direct,
    )
    fused_forward, fused_backward = hw_forward is not None, hw_main is not None
    # a one-pass head-window backward with o_lo on FUSED_DELTA_ARCHES at FUSED_DELTA_HEADS: the fused-delta main
    # build, which forms delta in its launch (no delta stage)
    fused_delta = (
        fused_delta_stage(hw_main, arch, H, with_o_lo=with_o_lo)
        if fused_backward and passes == 1
        else None
    )
    items_per_token = HEAD_WINDOW_ITEMS if fused_backward else 1
    layout = workspace_layout(
        num_queries,
        num_kv,
        topk,
        backward=backward,
        key_passes=passes,
        dkv_direct=direct,
        token_chunk=_record_token_chunk(record, topk, items_per_token),
        num_heads=H,
        with_o_lo=with_o_lo,
        dout_copy=dout_copy,
        fused_forward=fused_forward,
        fused_backward=fused_backward,
    )
    has_topk_length = topk_length is not None
    # the forward derives the row lengths into the vector when the caller gives none (or asks for it); the backward
    # stages of a binding without caller lengths keep the full-row semantics (has_topk_length = 0)
    derive_length = topk_length is None or bool(derive_topk_length)
    scalars = dict(
        num_queries=num_queries,
        num_kv=num_kv,
        topk=topk,
        softmax_scale=float(softmax_scale),
        has_topk_length=int(has_topk_length),
        out_f32=int(bool(backward and dkv_fp32)),
        # bwd_cast packed-accumulate scalars (0 / 0 / 0 unless the binding adds into dkv_acc)
        dst_row_stride=int(dst_row_stride),
        has_dst_map=int(accumulate and dkv_dst_map is not None),
        accumulate=int(accumulate),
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
        num_rows=T * H,  # bwd_delta: (token, head) rows
        # bwd_delta: dout's token / head strides and the pointer's element offset (the strided delta kernel reads
        # a head-major or any other admissible view in place; above 64 heads the virtual 64-head rows of a
        # row-dense dout or of its dense copy)
        **_dout_stride_constants(dout, num_heads=H, copied=dout_copy),
        latent_groups=S * D_LATENT // 32,  # bwd_cast: permuted 32-element groups
        rope_groups=S * D_ROPE // 32,
        out_f32=scalars["out_f32"],
        dst_row_stride=scalars["dst_row_stride"],
        has_dst_map=scalars["has_dst_map"],
        accumulate=scalars["accumulate"],
        derive_length=int(derive_length),
        # main-stage accumulator geometry: the private permuted accumulators unless the binding accumulates
        # directly (the caller's packed row stride, rope column 512, the map flag)
        **_main_accumulator_constants(direct, dst_row_stride, dkv_dst_map is not None),
        **token_order(T, arch, passes == 1, "rope"),  # the main launches' token order
        num_tokens=T,  # bwd_compact: the whole row; a multi-pass backward overrides it per token chunk
    )
    # per (token chunk, key-range pass) overrides of a multi-pass backward: the key range, ``dq_mode``,
    # the chunk's first token and its token count
    pass_overrides: tuple[tuple[dict[str, int], ...], ...] = ()
    token_chunks: tuple[tuple[int, int], ...] = ()
    if backward and passes == 1:
        # The single-pass kernel never reads the pass operands; it receives, like its
        # production launcher, the whole key range and dq_mode 0.
        constants.update(pass_lo=0, pass_hi=S, dq_mode=0)
    elif backward:
        token_chunks = _pass_token_chunks(record, num_queries, topk, items_per_token)
        ranges = key_pass_ranges(num_kv, passes)
        pass_overrides = tuple(
            tuple(
                dict(
                    pass_lo=lo,
                    pass_hi=hi,
                    dq_mode=key_pass_dq_mode(index, passes),
                    token_base=int(base),
                    num_tokens=int(num_tokens),
                )
                for index, (lo, hi) in enumerate(ranges)
            )
            for base, num_tokens in token_chunks
        )
    # the forward and the delta stage of the mode: under with_o_lo=False their twins, which leave the o_lo operand
    # unwritten and read out alone (same arguments and grid)
    fwd, delta = "fwd", "bwd_delta"
    if not with_o_lo:
        fwd, delta = cake_jit.NO_OLO_STAGES[fwd], cake_jit.NO_OLO_STAGES[delta]
    # the head-window stages' own launch values (:func:`_key_values`): the 2 T items, the head count, both windows,
    # and for the main stage the item-space token order (the pass overrides set a key-pass build's first item); the
    # single-pass forward's: its T tokens and the head count, launched over its persistent grid
    items = HEAD_WINDOW_ITEMS * num_queries
    stage_values: dict[str, dict[str, int]] = {}
    item_scalars = dict(scalars, num_queries=items)
    if fused_forward and hw_forward in _SINGLE_PASS_BUILDS:
        fwd = hw_forward
        stage_values[fwd] = dict(num_queries=num_queries, num_heads=H)
        fwd_entry = _stage_entry(
            fwd,
            arch,
            scalars,
            grid=single_pass_grid(num_queries, _sm_count(_device_index(device))),
        )
    elif fused_forward:
        fwd = hw_forward
        stage_values[fwd] = dict(num_queries=items, num_heads=H, wsel=HEAD_WINDOW_BOTH)
        fwd_entry = _stage_entry(fwd, arch, item_scalars)
    else:
        fwd_entry = _stage_entry(fwd, arch, scalars)
    entries: dict[Any, _StageEntry] = {fwd: fwd_entry}
    backward_order: list = []
    if backward:
        # the natural-layout variants of the main stage replace the permuted ones on a direct binding
        main_stage = "bwd_main_natural" if direct else "bwd_main"
        pass_stages = (
            "bwd_compact",
            "bwd_main_pass_natural" if direct else "bwd_main_pass",
        )
        if fused_backward:
            # the head-window build of the main stage (single pass or key-range pass); the compaction runs per token
            order = token_order(items, arch, passes == 1, "rope")
            head_window_token_order(order["token_base"], order["token_step"])
            if passes == 1:
                main_stage = fused_delta or hw_main
            else:
                pass_stages = (pass_stages[0], hw_main)
            stage_values[main_stage if passes == 1 else hw_main] = dict(
                num_queries=items, num_heads=H, wsel=HEAD_WINDOW_BOTH, **order
            )
        # above 64 heads the delta runs once over the T * H (token, head) rows: its grid rule reads the 64-row
        # groups ceil(T * H / 64) as its token count (8 warps, one row each, per 8-row block); a plan on the
        # fused-delta main build has no delta stage
        delta_scalars = (
            scalars
            if not windows
            else dict(scalars, num_queries=-(-T * H // HEAD_WINDOW))
        )
        if fused_delta is None:
            entries[delta] = _stage_entry(delta, arch, delta_scalars)
            backward_order.append(delta)
        if passes == 1:
            entries[main_stage] = _stage_entry(
                main_stage, arch, item_scalars if fused_backward else scalars
            )
            backward_order.append(main_stage)
        else:
            # token chunks in order, every chunk through every pass (the Cake launcher's loop);
            # the grid rules (``num_queries`` / ``num_queries/W``) take the chunk's token count -- its work items
            # for a head-window main stage
            for chunk_index, (base, num_tokens) in enumerate(token_chunks):
                chunk_scalars = dict(scalars, num_queries=int(num_tokens))
                for stage in pass_stages:
                    if stage in _HEAD_WINDOW_BUILDS:
                        head_window_token_order(HEAD_WINDOW_ITEMS * int(base), 1)
                        stage_scalars = dict(
                            scalars, num_queries=HEAD_WINDOW_ITEMS * int(num_tokens)
                        )
                    else:
                        stage_scalars = chunk_scalars
                    entries[(stage, chunk_index)] = _stage_entry(
                        stage, arch, stage_scalars
                    )
                for index in range(passes):
                    backward_order += [
                        (stage, chunk_index, index) for stage in pass_stages
                    ]
        # a direct binding's gradients are complete after the main stage: no cast
        if not direct:
            entries["bwd_cast"] = _stage_entry("bwd_cast", arch, scalars)
            backward_order.append("bwd_cast")
    forward_order: tuple = (fwd,)
    if windows:
        forward_order, backward_order = _window_order(
            H,
            fwd,
            tuple(backward_order),
            passes=passes,
            num_chunks=len(token_chunks),
            dout_copy=dout_copy,
            fused_forward=fused_forward,
            fused_backward=fused_backward,
        )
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
        key_passes=int(passes),
        accumulate_dkv=bool(accumulate),
        dkv_direct=bool(direct),
        derive_length=bool(derive_length),
        num_segments=int(num_segments),
        device_index=_device_index(device),
        layout=layout,
        scalars=scalars,
        constants=constants,
        pass_overrides=pass_overrides,
        entries=entries,
        backward_order=tuple(backward_order),
        forward_stages=forward_order,
        with_o_lo=bool(with_o_lo),
        num_heads=H,
        head_windows=head_windows(H) if windows else (),
        dout_copy=dout_copy,
        fused_forward=fused_forward,
        fused_backward=fused_backward,
        stage_values=stage_values,
    )


def _window_order(
    num_heads: int,
    fwd: str,
    backward_order: tuple,
    *,
    passes: int,
    num_chunks: int,
    dout_copy: bool,
    fused_forward: bool = False,
    fused_backward: bool = False,
) -> tuple[tuple, tuple]:
    """``(forward keys, backward keys)`` of a plan over ``num_heads > 64`` heads from the plan's forward stage ``fwd``
    and its ``backward_order`` (see the comment above ``SUPPORTED_HEADS``):

    * forward: a head-window or single-pass forward (``fused_forward``: ``fwd`` is that stage) runs as it is, one
      launch;
      on the bridge, per window in launch order (``W1`` then ``W0``), the window launch and its ``"fwd_copy"``;
    * backward: the ``"dout_copy"`` (``dout_copy`` only), the delta stage once over the ``T * H`` rows, then on a
      head-window backward (``fused_backward``: its main stages are the head-window builds) the main launches as
      they are -- one launch, or per token chunk every pass; a fused-delta main build has no delta stage before it
      (``backward_order`` starts with it) --, and on the bridge the ``"window_stats"`` and the main
      stage per window -- with key passes, per token chunk every pass of ``W1`` (``bwd_compact``,
      ``bwd_main_pass*``) and then every pass of ``W0`` --; then the cast (absent on a direct binding) once.
    """
    windows = head_windows(num_heads)
    forward: list = []
    if fused_forward:
        forward.append(fwd)
    else:
        for head0 in windows:
            forward += [WindowLaunch("fwd", head0, fwd), HeadStep("fwd_copy", head0)]
    if not backward_order:
        return tuple(forward), ()
    delta, rest = backward_order[0], backward_order[1:]
    cast = ()
    if rest and rest[-1] == "bwd_cast":
        rest, cast = rest[:-1], (rest[-1],)
    backward: list = [HeadStep("dout_copy")] if dout_copy else []
    if fused_backward:
        return tuple(forward), tuple(backward + [delta, *rest]) + cast
    backward += [delta, HeadStep("window_stats")]
    if passes == 1:
        (main,) = rest
        backward += [WindowLaunch("bwd", head0, main) for head0 in windows]
    else:
        per_chunk = len(rest) // int(num_chunks)
        for chunk in range(int(num_chunks)):
            keys = rest[chunk * per_chunk : (chunk + 1) * per_chunk]
            for head0 in windows:
                backward += [WindowLaunch("bwd", head0, key) for key in keys]
    return tuple(forward), tuple(backward) + cast


def _check_cuda_device(tensors: list, device: torch.device) -> None:
    """Every tensor of ``tensors`` (``None`` skipped) on the one CUDA ``device``."""
    if not all(t.is_cuda and t.device == device for t in tensors if t is not None):
        raise ValueError("Expected all tensors on one CUDA device")


def _check_head_window_operands(plan: _Plan, t: dict[str, torch.Tensor]) -> None:
    """The host contract of the head-window builds (``ValueError`` when broken; host metadata only, no device sync).
    Their ``num_heads`` and ``num_queries`` are scalars the kernels trust: the query, ``out``, ``dout`` and ``dq``
    maps carry the head extent of their own tensors, and ``lse`` / ``o_lo`` / ``delta`` are raw pointers addressed
    at ``t * H + h``.  So every head operand a head-window launch receives holds exactly ``H = num_heads`` heads of
    the ``T`` tokens -- ``q_latent`` / ``q_rope`` / ``out`` / ``dout`` (or its dense copy) / ``dq_latent`` /
    ``dq_rope`` ``[T, H, *]``, and ``lse`` / ``delta`` ``[T, H]`` and (with ``o_lo``) ``o_lo [T, H, 512]``
    contiguous --, and each head-window stage receives ``num_queries = 2 T`` items over both windows (``wsel =
    -1``) of ``H`` heads; a single-pass forward (the same operands; its query maps likewise carry ``H`` heads)
    receives ``num_queries = T`` tokens of ``H`` heads.  Validation and the output checks establish all of it on every
    route; this states it where the launch values are bound."""
    T, H = int(plan.num_queries), int(plan.num_heads)

    def heads(name: str, last: int) -> None:
        x = t.get(name)
        if x is not None and (x.ndim != 3 or tuple(x.shape) != (T, H, last)):
            raise ValueError(
                f"a head-window launch of {H} heads over {T} tokens needs {name} [{T}, {H}, {last}], got "
                f"{tuple(x.shape)}"
            )

    def rows(name: str, shape: tuple) -> None:
        x = t.get(name)
        if x is not None and (tuple(x.shape) != shape or not x.is_contiguous()):
            raise ValueError(
                f"a head-window launch addresses {name} at token * {H} + head: it must be a contiguous "
                f"{list(shape)} tensor, got shape {tuple(x.shape)} strides {tuple(x.stride())}"
            )

    heads("q_latent", D_LATENT)
    heads("q_rope", D_ROPE)
    heads("out", D_LATENT)
    rows("lse", (T, H))
    if plan.with_o_lo:
        rows("o_lo", (T, H, D_LATENT))
    if plan.fused_backward:
        heads("dout", D_LATENT)
        heads("dout_copy", D_LATENT)
        heads("dq_latent", D_LATENT)
        heads("dq_rope", D_ROPE)
        rows("delta", (T, H))
    for stage, own in plan.stage_values.items():
        if stage in _SINGLE_PASS_BUILDS:
            if (own["num_queries"], own["num_heads"], own.get("wsel")) != (T, H, None):
                raise ValueError(
                    f"{stage}: a single-pass forward launch runs {T} tokens of {H} heads, got {own}"
                )
            continue
        if (own["num_queries"], own["num_heads"], own["wsel"]) != (
            HEAD_WINDOW_ITEMS * T,
            H,
            HEAD_WINDOW_BOTH,
        ):
            raise ValueError(
                f"{stage}: a head-window launch runs {HEAD_WINDOW_ITEMS * T} items of {H} heads with wsel "
                f"{HEAD_WINDOW_BOTH}, got {own}"
            )


def _bound_values(plan: _Plan, t: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Launch values of ``plan`` over the tensors ``t`` (the kernels' own argument names).  A plan with a head-window
    phase checks the host contract of those builds first (:func:`_check_head_window_operands`)."""
    if getattr(plan, "fused_forward", False) or getattr(plan, "fused_backward", False):
        _check_head_window_operands(plan, t)
    indices, _ = _pointer_operand(t["indices"])
    values: dict[str, Any] = dict(plan.constants)
    values.update(t, indices=indices)
    if plan.backward:
        # the destination-row map of the main stage (and the cast): the caller's map, else a
        # never-dereferenced int32 placeholder (dkv_has_map = has_dst_map = 0), as the
        # production launcher passes it
        dst_map = (
            t["dkv_dst_map"] if t.get("dkv_dst_map") is not None else t["topk_length"]
        )
        values["dkv_dst_map"] = dst_map
        if plan.dkv_direct:
            # the natural-layout main stage's accumulator operands are the caller's packed
            # rows (the flat alias of dkv_acc, addressed through dkv_stride / dkr_stride /
            # dkr_col0); no cast is launched, so its operands are not bound
            values.update(dkv_f32=t["dkv_acc"], dkr_f32=t["dkv_acc"])
        else:
            acc_latent, acc_rope = t["dkv_latent_acc"], t["dk_rope_acc"]
            values.update(
                dkv_f32=acc_latent,
                dkr_f32=acc_rope,
                src_latent=acc_latent,
                src_rope=acc_rope,
                dst_latent=t["dkv_latent"],
                dst_rope=t["dk_rope"],
                dst_latent_f32=t["dkv_latent_fp32"],
                dst_rope_f32=t["dk_rope_fp32"],
                # bwd_cast packed-accumulate operands: the caller's dkv_acc (its flat alias) and
                # destination map, or never-dereferenced placeholders of the right dtypes
                # (accumulate = 0 / has_dst_map = 0), as the production launcher passes them
                dst_packed=t["dkv_acc"] if plan.accumulate_dkv else acc_latent,
                dst_map=dst_map,
            )
        if plan.key_passes == 1:
            # never-dereferenced placeholders of the single-pass kernel: contiguous
            # tensors of the argument dtypes
            values.update(
                dq_partial=t["delta"],
                key_scratch=t["topk_length"],
                pass_counts=t["topk_length"],
            )
        if getattr(plan, "dout_copy", False):
            # a backward above 64 heads whose dout the delta cannot read in place: every stage reads the dense copy
            # the ``"dout_copy"`` step fills first (a 64-head plan never copies; duck-typed plans may omit the field)
            values["dout"] = t["dout_copy"]
    return values


def _launches(
    plan: _Plan,
    values: dict[str, Any],
    t: Optional[dict[str, torch.Tensor]] = None,
) -> dict[Any, Any]:
    """The launches of ``plan`` over ``values``, keyed as :class:`DSATrainRunner` documents (on a plan over more than
    64 heads also its :class:`WindowLaunch` keys over their window's values and its :class:`HeadStep` keys over the
    runner's tensors ``t``)."""
    launches: dict[Any, Any] = {}
    window_values: dict[tuple[str, int], dict[str, Any]] = {}
    for key in plan.launch_keys():
        if isinstance(key, HeadStep):
            launches[key] = _HeadStepLaunch(plan, key, t)
            continue
        base, inner = values, key
        if isinstance(key, WindowLaunch):
            slot = (key.phase, key.head0)
            base = window_values.get(slot)
            if base is None:
                base = window_values[slot] = _window_values(
                    plan, values, t, key.phase, key.head0
                )
            inner = key.key
        if isinstance(inner, tuple):
            stage, chunk, index = inner
            stage_values = _key_values(plan, base, stage, chunk, index)
            e = plan.entries[(stage, chunk)]
        else:
            stage = inner
            stage_values = _key_values(plan, base, stage)
            e = plan.entries[stage]
        launches[key] = _Launch(stage, e.launcher, e.run, stage_values, e.grid)
    return launches


def _scratch(plan: _Plan, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    """The backward scratch regions of ``plan`` carved from the workspace ``flat`` (above 64 heads also the dense
    ``dout`` copy of a ``dout_copy`` plan and, on the two-window bridge, the per-window stats)."""
    T, S, layout = plan.num_queries, plan.num_kv, plan.layout
    H = plan.num_heads
    t = dict(delta=_carve(flat, layout, "delta", torch.float32, (T, H)))
    if plan.head_windows:
        if not plan.fused_backward:
            stats = (len(plan.head_windows), T, HEAD_WINDOW)
            t["window_lse"] = _carve(flat, layout, "window_lse", torch.float32, stats)
            t["window_delta"] = _carve(
                flat, layout, "window_delta", torch.float32, stats
            )
        if plan.dout_copy:
            t["dout_copy"] = _carve(
                flat, layout, "dout_copy", torch.bfloat16, (T, H, D_LATENT)
            )
    # a direct binding adds into dkv_acc: no private accumulators
    if not plan.dkv_direct:
        t["dkv_latent_acc"] = _carve(
            flat, layout, "dkv_latent_acc", torch.float32, (S, D_LATENT)
        )
        t["dk_rope_acc"] = _carve(
            flat, layout, "dk_rope_acc", torch.float32, (S, D_ROPE)
        )
    if plan.key_passes > 1:
        t.update(_pass_scratch(plan, flat))
    return t


def _pass_scratch(plan: _Plan, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    """The key-range-pass scratch of ``plan`` (one launch chunk of tokens) carved from the workspace ``flat``: the dQ
    partials of the chunk's work items (:attr:`_Plan.pass_rows`), the compacted keys and counts of its tokens
    (:attr:`_Plan.pass_tokens`)."""
    rows, tokens, layout = plan.pass_rows, plan.pass_tokens, plan.layout
    return dict(
        dq_partial=_carve(
            flat,
            layout,
            "dq_partial",
            torch.float32,
            (rows, plan.dq_partial_bytes_per_token // 4),
        ),
        key_scratch=_carve(
            flat, layout, "key_scratch", torch.int32, (tokens, plan.topk)
        ),
        pass_counts=_carve(flat, layout, "pass_counts", torch.int32, (tokens,)),
    )


def _scratch_nope(plan: _Plan, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    """The backward scratch regions of a NoPE ``plan`` carved from the workspace ``flat`` (no rope accumulator)."""
    T, S, layout = plan.num_queries, plan.num_kv, plan.layout
    t = dict(delta=_carve(flat, layout, "delta", torch.float32, (T, NUM_HEADS)))
    if plan.sink:
        t["dsink_partial"] = _carve(
            flat,
            layout,
            "dsink_partial",
            torch.float32,
            (nope_dsink_partial_rows(T), NUM_HEADS),
        )
        t["dsink_ticket"] = _carve(flat, layout, "dsink_ticket", torch.int32, (1,))
    if not plan.dkv_direct:
        t["dkv_latent_acc"] = _carve(
            flat, layout, "dkv_latent_acc", torch.float32, (S, D_LATENT)
        )
    if plan.key_passes > 1:
        t.update(_pass_scratch(plan, flat))
    return t


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class DSATrainRunner:
    """The prepared forward / backward launches of one tensor binding.

    ``forward()`` writes ``out``, ``lse`` and ``o_lo`` (``o_lo`` only when
    prepared with ``with_o_lo=True``, the default: under ``with_o_lo=False``
    ``o_lo`` is ``None``); ``backward()`` writes
    ``dq_latent``, ``dq_rope`` and ``dkv_latent`` / ``dk_rope`` (BF16 casts of
    the FP32 accumulators, or natural-layout FP32 outputs when prepared with
    ``dkv_fp32=True``) -- or, prepared with ``dkv_acc``, adds the dK/dV
    gradients into that buffer and returns ``None`` for both (``accumulate_dkv``);
    ``step()`` runs both.  No launch allocates or
    synchronizes; capture into a CUDA graph belongs to the caller.  Prepare a
    new runner when a shape, dtype or tensor binding changes; values may change
    freely.

    ``launches`` is keyed by stage name; the launches of a multi-pass backward
    are keyed ``(stage, chunk index, pass index)`` and ``backward_order`` lists
    every backward launch key in launch order (``bwd_delta``, then per token
    chunk and per pass ``bwd_compact`` and ``bwd_main_pass`` -- or the single
    ``bwd_main`` --, then ``bwd_cast``; a direct binding, ``dkv_direct``,
    launches the natural-layout variants of the main stage and no cast).

    A binding over ``H > 64`` query heads (``num_heads``) runs, per phase,
    the head-window builds where the program ships them for the device's
    architecture (``HEAD_WINDOW_STAGES``: ``forward_stages`` is the one
    head-window forward, e.g. ``("fwd_hw",)``, or where the program ships it
    the single-pass forward, ``("fwd_h128",)`` (``SINGLE_PASS_STAGES``);
    ``backward_order`` the
    ``"dout_copy"`` :class:`HeadStep` when the binding's ``dout`` needs it, the
    delta over the ``T * H`` rows, the head-window main stage -- keyed like the
    64-head plan's, ``bwd_main_hw`` or per token chunk and pass
    ``bwd_compact`` / ``bwd_main_pass_hw`` -- and the cast; on the fused-delta
    main build, :func:`fused_delta_stage`, no delta and the key
    ``bwd_main_hw_fused_delta`` in place of ``bwd_main_hw``), and otherwise the
    two-window bridge, whose window launches are keyed :class:`WindowLaunch`
    and its device copies :class:`HeadStep` (``forward_stages``: per window the
    launch and its ``"fwd_copy"``; ``backward_order``: ``"dout_copy"`` when
    needed, the delta, ``"window_stats"``, the main stage per window -- per
    token chunk every pass of a window --, the cast); see the comment above
    ``SUPPORTED_HEADS``.  The bridge's window scratch and stats and the
    ``dout`` copy are workspace regions (:func:`workspace_layout`).
    """

    module_name: str
    num_queries: int
    num_kv: int
    topk: int
    softmax_scale: float
    tensors: dict[str, torch.Tensor] = field(repr=False)
    launches: dict[Any, _Launch] = field(repr=False)
    stages: tuple[str, ...]
    dkv_fp32: bool
    has_topk_length: bool  # False: ``tensors["topk_length"]`` is the workspace vector filled with ``topk``
    device_index: int
    # The flat workspace the scratch regions of ``tensors`` are carved from, and their byte layout.
    workspace: torch.Tensor = field(repr=False)
    layout: dict = field(repr=False)
    # Key-range passes of the backward main stage (1 = the single-pass stage) and the backward launch keys in order.
    key_passes: int = 1
    backward_order: tuple = ()
    # True when the dK/dV gradients are added into the caller's packed FP32 rows (``tensors["dkv_acc"]``).
    accumulate_dkv: bool = False
    # True when the natural-layout main stage adds into ``dkv_acc`` itself (no accumulators, no zero fill, no cast).
    dkv_direct: bool = False
    # The program's forward launch key(s) (``("fwd",)``; ``("nope_fwd",)`` on the NoPE runner; their
    # ``with_o_lo=False`` twins on a runner prepared with ``with_o_lo=False``; above 64 heads the head-window
    # forward stage, or on the two-window bridge the :class:`WindowLaunch` and :class:`HeadStep` keys of the windows).
    forward_stages: tuple = FORWARD_STAGES
    # ``False``: the forward writes no ``o_lo`` (``tensors["o_lo"]`` is the kernels' zero-size placeholder) and the
    # backward's delta reads ``out`` alone.
    with_o_lo: bool = True
    # The binding's query head count H (``SUPPORTED_HEADS``); above 64 heads ``launches`` holds the head-window
    # launches, or the bridge's window launches (:class:`WindowLaunch`), and the device copies (:class:`HeadStep`).
    num_heads: int = NUM_HEADS

    @property
    def out(self) -> torch.Tensor:
        return self.tensors["out"]

    @property
    def lse(self) -> torch.Tensor:
        return self.tensors["lse"]

    @property
    def o_lo(self) -> Optional[torch.Tensor]:
        """The ``o_lo`` the forward writes, or ``None`` on a runner prepared with ``with_o_lo=False``."""
        return self.tensors["o_lo"] if self.with_o_lo else None

    @property
    def has_backward(self) -> bool:
        return bool(self.backward_order)

    def _run(self, keys: tuple) -> None:
        launches = self.launches
        with _ffi_stream_context(self.device_index):
            for key in keys:
                launches[key]()

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        self._run(self.forward_stages)
        t = self.tensors
        return t["out"], t["lse"], self.o_lo

    def backward(
        self,
    ) -> tuple[
        torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]
    ]:
        if not self.has_backward:
            raise NotImplementedError(
                "this runner was prepared without the backward (pass dout / backward=True)"
            )
        _alert_nondeterministic("DSATrainRunner.backward")
        t = self.tensors
        if not self.dkv_direct:
            t["dkv_latent_acc"].zero_()
            t["dk_rope_acc"].zero_()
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
    backend: str = "cake",
    with_o_lo: bool = True,
) -> DSATrainRunner:
    """Validate one binding and prepare its launches.

    ``backward`` defaults to ``dout is not None``.  Missing outputs and the
    workspace are allocated here (the only allocations of a prepared runner).
    Pass ``workspace_buffer`` of :func:`dsa_train_workspace_size` bytes to
    reuse storage across steps.  ``dkv_fp32=True`` makes ``backward()`` return
    natural-layout FP32 dK/dV gradients.  ``key_passes`` overrides the record's
    key-range-pass policy for the backward (``None`` = policy, 1 = the
    single-pass stage; see :func:`plan_key_passes`); ``num_segments`` is the
    packed segment count of the key row the key-pass policy and the direct
    rule plan with.  ``dkv_acc``
    (FP32 ``[S_dst, >= 576]``, see :func:`_check_dkv_acc`) makes ``backward()``
    ADD the dK/dV gradients into it -- latent columns ``0:512``, rope columns
    ``512:576`` of row ``dkv_dst_map[s]`` (optional int32 ``[S]``; identity by
    default; repeated rows sum) -- and return ``None`` for ``dkv_latent`` /
    ``dk_rope``; the caller owns zeroing.  It excludes ``dkv_fp32``.  A program
    registering the natural-layout main stages accumulates directly from the
    main stage when the record's size rule of the device's architecture selects
    it (:func:`plan_dkv_direct`: no FP32 accumulators, no cast launch; at least
    4 keys per query token, and on ``sm_107a`` also a main-stage work below the
    rule's bound, see :class:`DkvDirectPolicy`); otherwise the cast adds the
    gradients.  ``dkv_direct`` overrides that rule: ``None`` (default) applies
    it, ``True`` takes the direct path whenever the program registers the
    natural stages, ``False`` always takes the cast's accumulate path.
    ``check_dst_map=True`` (default ``False``) validates the values of
    ``dkv_dst_map`` (every destination row in ``[0, S_dst)``) while the binding
    is prepared, at the cost of one device synchronization; the kernel does not
    range-check the map.

    Row lengths: with ``topk_length`` the kernels use the caller's lengths.
    Without it the forward kernel derives them itself (last valid slot + 1 per
    row) into the binding's own ``[T]`` vector while it runs and skips the
    trailing invalid key blocks (they hold only invalid slots); the backward
    stages of such a binding treat every slot as potentially valid.
    ``derive_topk_length=True`` makes the forward derive the lengths into the
    caller's ``topk_length`` tensor instead (its contents are ignored on
    entry), so a training step can hand them to its backward.

    ``with_o_lo`` (``bool``, default ``True``): with ``True`` the forward also
    writes ``o_lo`` (the ``o_lo`` tensor when given, else a fresh one) and the
    backward forms ``delta = rowsum(dout * (out + o_lo))`` in FP32.  With
    ``False`` the forward neither computes nor stores ``o_lo`` -- no buffer is
    allocated, ``runner.o_lo`` and the third element of ``forward()`` are
    ``None``, an ``o_lo=`` tensor raises ``ValueError`` -- and the backward
    forms ``delta = rowsum(dout * out)`` from the BF16 ``out``.  Any value
    other than a ``bool`` raises ``ValueError``.
    """
    _check_with_o_lo(with_o_lo)
    if not with_o_lo:
        _check_o_lo_mode(q_latent, o_lo, with_o_lo)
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
        with_o_lo=with_o_lo,
    )
    device = q_latent.device
    layout = plan.layout
    if workspace_buffer is None:
        workspace_buffer = _alloc(layout["total"], torch.uint8, device)
    flat = workspace_buffer.view(-1).view(torch.uint8)
    if flat.numel() < layout["total"]:
        raise ValueError(
            f"workspace_buffer needs {layout['total']} bytes, got {flat.numel()}"
        )
    num_queries, num_kv, H = plan.num_queries, plan.num_kv, plan.num_heads

    def fresh(shape, dtype):
        return _alloc(shape, dtype, device)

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
    if plan.with_o_lo and o_lo is None:
        o_lo = fresh((num_queries, H, D_LATENT), torch.bfloat16)
    # with_o_lo=False: no buffer, the zero-size placeholder the twins never touch
    t["o_lo"] = _o_lo_operand(plan, o_lo, device)
    # above 64 heads: the forward windows' lse / o_lo scratch, carved from the workspace
    t.update(_forward_window_scratch(plan, device, flat))
    if backward:
        t["dout"] = dout
        t.update(_scratch(plan, flat))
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
            t["dkv_acc"], _row_stride = _check_dkv_acc(dkv_acc, dkv_dst_map, num_kv)
            if dkv_dst_map is not None:
                t["dkv_dst_map"] = dkv_dst_map
        t.update(_dkv_outputs(plan, t, dkv_latent, dk_rope, fresh))
    values = _bound_values(plan, t)
    return DSATrainRunner(
        module_name=plan.module_name,
        num_queries=num_queries,
        num_kv=num_kv,
        topk=plan.topk,
        softmax_scale=plan.softmax_scale,
        tensors=t,
        launches=_launches(plan, values, t),
        stages=plan.stages,
        dkv_fp32=plan.dkv_fp32,
        has_topk_length=plan.has_topk_length,
        device_index=plan.device_index,
        workspace=flat,
        layout=layout,
        key_passes=plan.key_passes,
        backward_order=plan.backward_order,
        accumulate_dkv=plan.accumulate_dkv,
        dkv_direct=plan.dkv_direct,
        forward_stages=plan.forward_stages,
        with_o_lo=plan.with_o_lo,
        num_heads=plan.num_heads,
    )


def _dkv_outputs(
    plan: _Plan,
    t: dict[str, torch.Tensor],
    dkv_latent: Optional[torch.Tensor],
    dk_rope: Optional[torch.Tensor],
    fresh: Callable[..., torch.Tensor],
) -> dict[str, torch.Tensor]:
    """The dK/dV output tensors of a backward binding (BF16 casts, or natural-layout FP32)."""
    S = plan.num_kv
    if plan.dkv_direct:
        # the natural-layout main stage adds into the caller's rows; no cast runs, so there
        # are no dK/dV outputs at all
        return dict(
            dkv_latent=fresh((0,), torch.bfloat16),
            dk_rope=fresh((0,), torch.bfloat16),
        )
    if plan.accumulate_dkv:
        # the cast adds into the caller's rows (accumulate = 1): its BF16 / FP32 output
        # pointers are not dereferenced
        return dict(
            dkv_latent=fresh((0,), torch.bfloat16),
            dk_rope=fresh((0,), torch.bfloat16),
            dkv_latent_fp32=t["dkv_latent_acc"],
            dk_rope_fp32=t["dk_rope_acc"],
        )
    if plan.dkv_fp32:
        # natural-layout FP32 outputs written by bwd_cast (out_f32 = 1); its BF16 output
        # pointers are not dereferenced
        return dict(
            dkv_latent_fp32=fresh((S, D_LATENT), torch.float32),
            dk_rope_fp32=fresh((S, D_ROPE), torch.float32),
            dkv_latent=fresh((0,), torch.bfloat16),
            dk_rope=fresh((0,), torch.bfloat16),
        )
    # the cast's FP32 output pointers are not dereferenced when out_f32 = 0: alias the accumulators
    return dict(
        dkv_latent=dkv_latent
        if dkv_latent is not None
        else fresh((S, D_LATENT), torch.bfloat16),
        dk_rope=dk_rope if dk_rope is not None else fresh((S, D_ROPE), torch.bfloat16),
        dkv_latent_fp32=t["dkv_latent_acc"],
        dk_rope_fp32=t["dk_rope_acc"],
    )


# ---------------------------------------------------------------------------
# Eager entry points: a bounded cache of plans, bound to the tensors of every call
# ---------------------------------------------------------------------------

# Plans the eager entry points remember, keyed by the input geometry (see
# :func:`_geometry`) and the call options.  A remembered plan owns no
# problem-sized storage: only the full-length ``topk_length`` vector it
# materializes when the caller passes none (4 bytes per query row).  Outputs
# and the backward scratch come from the caching allocator per call, so a
# call never shares storage with another call that is still in flight.  The
# cache keeps ``BINDING_CACHE_DEFAULT_CAPACITY`` entries unless
# ``BINDING_CACHE.configure(capacity=...)`` resizes it.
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


def _segment_class(num_segments: int) -> int:
    """``num_segments`` as the backward binding keys hold it: the count itself up to 1 (a count below 1 keeps a key of
    its own, apart from every valid count, whether or not the plan refuses it -- the key-pass policy does when
    :func:`plan_key_passes` consults it, not under a ``key_passes`` override) and 2 for every multi-segment row.  The
    key-pass policy reads only whether the row has more than one segment (:meth:`KeyPassPolicy.passes`), so a
    training step with a new document count reuses the binding of the last one instead of planning anew (the
    direct rule's reading of the count is added by :func:`_segment_key`)."""
    n = int(num_segments)
    return n if n <= 1 else 2


# The ``dkv_direct`` rule the multi-segment backward keys read (:func:`_segment_key`), resolved once per program and
# device: ``(program, device index) -> (record, arch_for, policy, arch)``, where ``arch`` is the device's
# architecture and ``policy`` the parsed :class:`DkvDirectPolicy` of ``record`` when it has a rule for ``arch``,
# ``None`` otherwise.  An entry serves while ``record`` is the program's registered record and ``arch_for`` the
# module's architecture query: a record swapped into ``cake_jit.MODULES`` or a stand-in ``arch_for`` resolves anew
# (an in-place edit of the registered record is not seen, as for :class:`_RopeVarlenBinding`).
_SEGMENT_RULES: dict[
    tuple[str, int],
    tuple[dict[str, Any], Callable, Optional[DkvDirectPolicy], Optional[str]],
] = {}


def _segment_rule(
    program: str, q_latent: torch.Tensor
) -> tuple[Optional[DkvDirectPolicy], Optional[str]]:
    """``(policy, arch)`` of ``program`` on ``q_latent``'s device (see :data:`_SEGMENT_RULES`): the parsed policy
    only when it has a rule for the device's architecture.  Parsed and resolved on the first key of a program and
    device; every later key costs one lookup (no record parse, no device query)."""
    record = cake_jit.record(program)
    slot = (program, q_latent.get_device())
    entry = _SEGMENT_RULES.get(slot)
    if entry is None or entry[0] is not record or entry[1] is not arch_for:
        policy = DkvDirectPolicy.from_record(record)
        arch = arch_for(q_latent.device)
        if policy is not None and policy.rule_for(arch) is None:
            policy = None
        entry = _SEGMENT_RULES[slot] = (record, arch_for, policy, arch)
    return entry[2], entry[3]


def _segment_key(
    num_segments: int,
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    program: str = cake_jit.PROGRAM,
) -> Any:
    """``num_segments`` as the backward binding keys hold it: its class (:func:`_segment_class`), which is all the
    key-pass policy reads, paired for a multi-segment row on an architecture whose ``dkv_direct`` rule reads the
    count (a rule of ``program``'s record for the device's architecture) with that rule's decision.  The rule bounds
    the keys a query can select by the mean segment length (``K_eff = min(K_slots, ceil(S / num_segments))``,
    :meth:`DkvDirectPolicy.wants`), so two counts may resolve different drains while every other plan value is
    shared.  The key holds the decision, not the count: a training step with a new document count still reuses the
    binding of the last one while the drain stays the same (two multi-segment keys per geometry at most), and an
    architecture without a rule keeps the class alone.  A geometry the planner refuses keeps the class alone
    (planning it raises).  The rule of the program and device is resolved once (:func:`_segment_rule`): a
    multi-segment key on an architecture without a rule costs one lookup beyond the class."""
    segment_class = _segment_class(num_segments)
    if segment_class <= 1:
        return segment_class
    policy, arch = _segment_rule(program, q_latent)
    if (
        policy is None
        or q_latent.dim() < 1
        or kv_latent.dim() < 1
        or indices.dim() != 2
    ):
        return segment_class
    return (
        segment_class,
        policy.wants(
            int(q_latent.shape[0]),
            int(kv_latent.shape[0]),
            int(indices.shape[1]),
            num_segments=num_segments,
            arch=arch,
        ),
    )


def _key_tag(tag: str, with_o_lo: bool) -> str:
    """The first slot of a binding key: ``tag``, or ``tag + "_no_olo"`` for a ``with_o_lo=False`` plan.  Every other
    slot keeps its position, so a default key is the key it always was."""
    return tag if with_o_lo else f"{tag}_no_olo"


def forward_binding_key(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    softmax_scale: float,
    derive_topk_length: bool = False,
    *,
    with_o_lo: bool = True,
) -> tuple:
    """Cache key of a forward plan: the :func:`_geometry` of every input (``None`` for
    an absent ``topk_length``), the scale and whether the forward derives the lengths
    into the caller's tensor.  Data pointers are not part of it.  The tag is ``"fwd"``,
    ``"fwd_no_olo"`` under ``with_o_lo=False`` (:func:`_key_tag`)."""
    return (
        _key_tag("fwd", with_o_lo),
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
    *,
    with_o_lo: bool = True,
) -> tuple:
    """Cache key of a backward plan: the forward key's inputs plus the saved forward
    outputs, ``dout``, the ``dkv_fp32`` option, the ``key_passes`` override, the
    segment count as the plan reads it (:func:`_segment_key`), the
    geometry of the packed accumulator / destination map (``None`` when absent;
    their row stride and presence are baked into the accumulating launch) and,
    with ``dkv_acc``, the ``dkv_direct`` option
    (``None`` / ``True`` / ``False``; see :func:`plan_dkv_direct`).  The tag is
    ``"bwd"``, ``"bwd_no_olo"`` under ``with_o_lo=False`` (:func:`_key_tag`)."""
    return (
        _key_tag("bwd", with_o_lo),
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
        None if key_passes is None else int(key_passes),
        _segment_key(num_segments, q_latent, kv_latent, indices),
        _geometry(dkv_acc),
        _geometry(dkv_dst_map),
        None if dkv_acc is None else dkv_direct,
    )


def _forward_window_scratch(
    plan: _Plan,
    device: torch.device,
    flat: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """The forward window scratch of a two-window bridge plan over more than 64 heads (nothing on a 64-head plan or a
    head-window forward, which writes the ``[T, H]`` outputs itself): ``fwd_lse`` ``[T,
    64]`` FP32 and, with ``with_o_lo``, ``fwd_o_lo`` ``[T, 64, 512]`` BF16 -- the contiguous operands each window's
    forward writes before its ``"fwd_copy"`` -- carved from the workspace ``flat`` (a prepared runner) or allocated
    per call (the eager bindings)."""
    if not plan.head_windows or plan.fused_forward:
        return {}
    T = plan.num_queries
    shapes = {"fwd_lse": ((T, HEAD_WINDOW), torch.float32)}
    if plan.with_o_lo:
        shapes["fwd_o_lo"] = ((T, HEAD_WINDOW, D_LATENT), torch.bfloat16)
    if flat is None:
        return {
            name: _alloc(shape, dtype, device)
            for name, (shape, dtype) in shapes.items()
        }
    return {
        name: _carve(flat, plan.layout, name, dtype, shape)
        for name, (shape, dtype) in shapes.items()
    }


class _Binding:
    """A remembered plan plus the one value it owns (the materialized ``topk_length``)."""

    __slots__ = ("plan", "topk_length")

    def __init__(self, plan: _Plan, topk_length: Optional[torch.Tensor]):
        self.plan = plan
        self.topk_length = topk_length

    def _run(
        self,
        values: dict[str, Any],
        keys: tuple,
        t: Optional[dict[str, torch.Tensor]] = None,
    ) -> None:
        """The stage launches of ``keys`` over ``values``, whose tensors are torch tensors: each binding call runs on
        torch's current stream without an FFI stream context (:func:`_ffi_stream_context`).  The window launches
        and device copies of a plan over more than 64 heads read the call's tensors ``t`` (:func:`_run_keys`)."""
        _run_keys(self.plan, values, keys, t)

    def forward(self, q_latent, q_rope, kv_latent, k_rope, indices, topk_length):
        plan = self.plan
        T, H, device = plan.num_queries, plan.num_heads, q_latent.device
        out = _alloc((T, H, D_LATENT), torch.bfloat16, device)
        lse = _alloc((T, H), torch.float32, device)
        # with_o_lo=False: no o_lo buffer (the twin leaves the placeholder operand unwritten)
        o_lo = (
            _alloc((T, H, D_LATENT), torch.bfloat16, device) if plan.with_o_lo else None
        )
        t = dict(
            q_latent=q_latent,
            q_rope=q_rope,
            kv_latent=kv_latent,
            k_rope=k_rope,
            indices=indices,
            topk_length=topk_length if topk_length is not None else self.topk_length,
            out=out,
            lse=lse,
            o_lo=_o_lo_operand(plan, o_lo, device),
        )
        t.update(_forward_window_scratch(plan, device))
        self._run(_bound_values(plan, t), plan.forward_stages, t)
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
        _alert_nondeterministic(ROPE_BACKWARD_ENTRY)
        plan = self.plan
        T, S, H, device = plan.num_queries, plan.num_kv, plan.num_heads, q_latent.device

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
            o_lo=_o_lo_operand(plan, o_lo, device),
            dout=dout,
            dq_latent=fresh((T, H, D_LATENT), torch.bfloat16),
            dq_rope=fresh((T, H, D_ROPE), torch.bfloat16),
        )
        # The backward scratch is allocated per region (the prepared runner carves it
        # from one workspace): the FP32 dK/dV accumulators zero-filled, the rest plain.
        t["delta"] = fresh((T, H), torch.float32)
        if plan.head_windows:
            if not plan.fused_backward:
                stats = (len(plan.head_windows), T, HEAD_WINDOW)
                t["window_lse"] = fresh(stats, torch.float32)
                t["window_delta"] = fresh(stats, torch.float32)
            if plan.dout_copy:
                t["dout_copy"] = fresh((T, H, D_LATENT), torch.bfloat16)
        # a direct binding adds into the caller's dkv_acc: no accumulators, no fill
        if not plan.dkv_direct:
            t["dkv_latent_acc"] = _alloc(
                (S, D_LATENT), torch.float32, device, zero=True
            )
            t["dk_rope_acc"] = _alloc((S, D_ROPE), torch.float32, device, zero=True)
        if plan.key_passes > 1:
            # the work items (dQ partials) and the tokens (compacted keys, counts) of one launch chunk
            rows, tokens = plan.pass_rows, plan.pass_tokens
            t["dq_partial"] = fresh(
                (rows, plan.dq_partial_bytes_per_token // 4), torch.float32
            )
            t["key_scratch"] = fresh((tokens, plan.topk), torch.int32)
            t["pass_counts"] = fresh((tokens,), torch.int32)
        if plan.accumulate_dkv:
            if dkv_acc is None:
                raise RuntimeError(
                    "this binding accumulates the dK/dV gradients into dkv_acc and the call provides none"
                )
            # the same key implies the validated shape / stride / dtype; the flat alias is rebuilt per call (and
            # the map's values are checked per call when the caller asks for it)
            t["dkv_acc"], _row_stride = _check_dkv_acc(
                dkv_acc, dkv_dst_map, S, check_dst_map=check_dst_map
            )
            if dkv_dst_map is not None:
                t["dkv_dst_map"] = dkv_dst_map
        t.update(_dkv_outputs(plan, t, None, None, fresh))
        self._run(_bound_values(plan, t), plan.backward_order, t)
        if plan.accumulate_dkv:
            return t["dq_latent"], t["dq_rope"], None, None
        if plan.dkv_fp32:
            return t["dq_latent"], t["dq_rope"], t["dkv_latent_fp32"], t["dk_rope_fp32"]
        return t["dq_latent"], t["dq_rope"], t["dkv_latent"], t["dk_rope"]


class _BindingCache:
    """Bounded, lock-protected LRU of :class:`_Binding` by call key.  It also holds the NoPE autograd backward's
    predicted bindings (:meth:`predict`, :meth:`remember`) under their own tagged keys, so one capacity and one
    eviction order bound both, and :meth:`clear` / :meth:`configure` act on both.  :meth:`clear` also reaches a
    prediction a NoPE autograd forward has already read for its backward: ``generation`` counts the clears, and
    that backward runs the prediction only while the count is the one it was read under.

    ``capacity`` (``None`` = :data:`BINDING_CACHE_DEFAULT_CAPACITY`, 64) bounds the entries; :meth:`configure`
    changes it on a live cache.
    """

    def __init__(self, capacity: Optional[int] = None):
        self.capacity = _binding_cache_capacity(capacity)
        self._lock = threading.Lock()
        # a binding by its call key; a ``(dout geometry, binding)`` prediction by its tagged key
        self._entries: "OrderedDict[tuple, Any]" = OrderedDict()
        self.generation = 0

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

    def predict(self, key: tuple) -> Optional[tuple[tuple, Any]]:
        """The ``(dout geometry, binding)`` remembered under the prediction ``key`` (:meth:`remember`), or ``None``.
        No capture query: a remembered binding owns no storage (see :meth:`remember`)."""
        with self._lock:
            prediction = self._entries.get(key)
            if prediction is not None:
                self._entries.move_to_end(key)
            return prediction

    def remember(
        self,
        key: tuple,
        dout_geometry: Optional[tuple],
        binding_key: tuple,
        binding: _Binding,
    ) -> None:
        """Remember ``(dout_geometry, binding)`` under the prediction ``key`` when ``binding`` is the cached entry of
        ``binding_key``.  A binding planned during CUDA-graph capture is never stored (:func:`_binding`), so it is
        not remembered either, and the check makes no capture query; the callers pass only bindings that own no
        ``topk_length`` vector."""
        with self._lock:
            if self._entries.get(binding_key) is not binding:
                return
            self._entries[key] = (dout_geometry, binding)
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.generation += 1

    def __len__(self) -> int:
        return len(self._entries)


BINDING_CACHE = _BindingCache()


_BindingT = TypeVar("_BindingT", bound="_Binding")


@overload
def _binding(key: tuple, make_plan: Callable[[], _Plan]) -> _Binding: ...


@overload
def _binding(
    key: tuple,
    make_plan: Callable[[], _Plan],
    binding_cls: Callable[[_Plan, Optional[torch.Tensor]], _BindingT],
) -> _BindingT: ...


def _binding(key, make_plan, binding_cls=_Binding):
    """The cached binding of ``key``, planned on a miss: ``binding_cls(plan, topk_length)`` -- :class:`_Binding`,
    :class:`_NopeBinding` for the NoPE entries, or the rope varlen entry's factory of a :class:`_RopeVarlenBinding`
    (the overloads give the call site that type).

    During CUDA-graph capture a binding that owns a ``topk_length`` vector is
    neither read from nor stored in the cache: a vector planned during capture
    would live in the graph's memory pool, and a replay must not share storage
    with eager calls.  A binding without the vector (every call that passes its
    own lengths: the autograd entries always do) holds no storage, only its
    immutable plan, so a cache hit serves eager and captured calls alike and
    skips the capture query (a CUDA runtime call per lookup); a miss during
    capture is still planned privately and not stored.
    """
    binding = BINDING_CACHE.get(key)
    if binding is not None and binding.topk_length is None:
        return binding
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        binding = None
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


def _check_empty_window_arch(q_latent: torch.Tensor) -> None:
    """The architecture rule of :func:`_check_window_arch` for a call without query rows: a CUDA ``q_latent`` of more
    than 64 heads on an architecture outside ``HEAD_ARCHES`` raises ``NotImplementedError`` as a call with query
    rows does (a host-side query: no launch, no synchronization).  64 heads and host tensors are not checked: those
    calls keep the device-free empty path of 0.6.1."""
    H = num_query_heads(q_latent)
    if H != NUM_HEADS and q_latent.is_cuda:
        _check_window_arch(H, arch_for(q_latent.device))


def _empty_forward(
    q_latent, q_rope, kv_latent, k_rope, indices, topk_length, *, with_o_lo: bool
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``(out, lse, o_lo)`` of a call without query rows: validated, empty, neither bound nor launched (``o_lo``
    ``None`` under ``with_o_lo=False``).  A CUDA call over more than 64 heads checks the architecture as a call with
    query rows does (:func:`_check_empty_window_arch`)."""
    validate_dsa_train_inputs(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        topk_length,
        allow_empty_queries=True,
    )
    _check_empty_window_arch(q_latent)
    device, H = q_latent.device, num_query_heads(q_latent)
    out = _alloc((0, H, D_LATENT), torch.bfloat16, device)
    lse = _alloc((0, H), torch.float32, device)
    if not with_o_lo:
        return out, lse, None
    return out, lse, _alloc((0, H, D_LATENT), torch.bfloat16, device)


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
    ``dkv_acc``: nothing to accumulate); nothing launched.  A CUDA call over more than 64 heads checks the
    architecture as a call with query rows does (:func:`_check_empty_window_arch`)."""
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
    _check_empty_window_arch(q_latent)
    H = num_query_heads(q_latent)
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
        _alloc((num_kv, D_LATENT), dtype, device).zero_(),
        _alloc((num_kv, D_ROPE), dtype, device).zero_(),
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
    with_o_lo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Forward pass: ``(out, lse, o_lo)``; ``(out, lse, None)`` with ``with_o_lo=False``.

    Allocates the outputs and launches over the remembered plan of the input
    geometry (validated and resolved on the first call of that geometry); a
    call without query rows returns empty outputs without launching (a CUDA
    call over more than 64 heads checks the architecture first,
    :func:`_check_empty_window_arch`).  Without
    ``topk_length`` the kernel derives the row lengths itself;
    ``derive_topk_length=True`` makes it write them into the given
    ``topk_length`` tensor (see :func:`prepare_dsa_train`).

    ``with_o_lo`` (``bool``, default ``True``): with ``True`` the forward also writes ``o_lo``, the BF16 rounding
    residual of ``out``, and the backward forms ``delta = rowsum(dout * (out + o_lo))`` in FP32.  With ``False`` the
    forward neither computes nor stores ``o_lo`` (``H`` KiB less written and saved per query token, ``H`` the call's
    query head count; on the two-window bridge above 64 heads also no ``fwd_o_lo`` window scratch, 64 KiB per token
    of workspace, and no ``o_lo`` window copies) and returns ``None`` in its slot, and the backward forms ``delta = rowsum(dout * out)`` from
    the BF16 ``out``.  ``out`` and ``lse`` have the same accuracy in both modes.  Any value other than a ``bool``
    raises ``ValueError``.
    """
    _check_with_o_lo(with_o_lo)
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    if _no_query_rows(q_latent):
        return _empty_forward(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            topk_length,
            with_o_lo=with_o_lo,
        )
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
        with_o_lo=with_o_lo,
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
            with_o_lo=with_o_lo,
        ),
    )
    return binding.forward(q_latent, q_rope, kv_latent, k_rope, indices, topk_length)


def backward(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    o_lo: Optional[torch.Tensor],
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
    with_o_lo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Backward pass from the saved forward outputs: ``(dq_latent, dq_rope, dkv_latent, dk_rope)``.

    With ``dkv_fp32=True`` the dK/dV gradients are natural-layout FP32 tensors.
    ``key_passes`` overrides the key-range-pass policy of the main stage
    (``None`` = the registered policy; see :func:`plan_key_passes`);
    ``num_segments`` is the packed segment count of the key row the policy
    plans with (the varlen entry passes ``len(cu_seqlens_k) - 1``; more than
    one segment plans one pass).  ``dkv_acc`` (FP32 ``[S_dst, >= 576]``)
    receives the dK/dV gradients in place instead -- latent columns ``0:512``,
    rope ``512:576`` of row ``dkv_dst_map[s]`` (optional int32 ``[S]``, identity
    by default, repeated rows sum); the caller owns zeroing and the result is
    ``(dq_latent, dq_rope, None, None)`` (see :func:`prepare_dsa_train`).
    ``dkv_direct`` (default ``None`` = the record's size rule, ``True`` / ``False`` =
    force / disable the direct path of a ``dkv_acc`` binding) and
    ``check_dst_map`` (default ``False``; ``True`` validates the values of
    ``dkv_dst_map`` on every call, one device synchronization) as in
    :func:`prepare_dsa_train`.  An admissible strided ``dout`` (the head-major
    ``[512, T * 512, 1]`` view an output projection hands back, or any view
    under the layout rules of ``q_latent``) is read in place by the delta stage
    (token / head strides) and the main stage (stride-carrying tensor map) at
    64 heads; above 64 heads it is read in place when its token stride is ``H``
    head strides (a dense or packed-slice ``dout``) and otherwise -- the
    head-major view included -- copied once into the backward's workspace
    (:func:`_dout_rows_dense`).  A view the TMA descriptor cannot address (base
    not 16-byte aligned, strides not multiples of 8 elements, channel stride !=
    1) is copied once.  A call without query rows returns empty ``dq`` and zero
    ``dkv`` gradients without launching (a CUDA call over more than 64 heads
    checks the architecture first, :func:`_check_empty_window_arch`).

    ``with_o_lo`` is the forward's (see :func:`forward`): ``o_lo`` is the
    tensor that forward returned with ``True`` (default) and ``None`` with
    ``False``, whose delta stage reads ``out`` alone.  A mismatch -- a tensor
    with ``False``, ``None`` with ``True`` on a call with query rows -- raises
    ``ValueError`` before any other check, plan or launch.
    """
    _check_with_o_lo(with_o_lo)
    _check_o_lo_mode(q_latent, o_lo, with_o_lo)
    if dkv_acc is not None and dkv_fp32:
        raise ValueError(
            "dkv_acc accumulates the dK/dV gradients in place; dkv_fp32 outputs are not produced with it"
        )
    if dkv_dst_map is not None and dkv_acc is None:
        raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
    if not _dout_admissible(dout):
        dout = dout.contiguous()
    if _no_query_rows(q_latent):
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
        key_passes,
        num_segments,
        dkv_acc,
        dkv_dst_map,
        dkv_direct,
        with_o_lo=with_o_lo,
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
            with_o_lo=with_o_lo,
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


class CakeDSASparseAttentionNondetFunction(torch.autograd.Function):
    """Autograd wrapper: saves ``out``, ``o_lo``, ``lse`` and the inputs for the backward.

    Every tensor the forward produces or consumes for the backward goes through ``ctx.save_for_backward`` (nine
    tensors in a fixed order, a zero-size placeholder for an absent ``topk_length`` and, under ``with_o_lo=False``,
    for the ``o_lo`` that call does not produce): under non-reentrant
    activation checkpointing they are released after the forward and recomputed, and nothing else of size is kept
    on ``ctx``.  ``dkv_acc`` / ``dkv_dst_map`` (see :func:`backward`): the backward accumulates the dK/dV gradients
    into the caller's packed FP32 buffer and returns no gradient for ``kv_latent`` / ``k_rope``; ``dkv_acc`` is a
    tensor (caller-owned: validated here and kept on ``ctx`` as before, free to be zeroed in place between the
    forward and the backward) or a zero-argument callable producing it (or an ``(accumulator, dkv_dst_map)`` pair)
    at backward time, so the accumulator need not exist at forward time (:data:`DkvAccSource`; a callable's result
    is validated in the backward).  ``dkv_direct`` (default ``None``: the record's size rule; ``True`` /
    ``False`` force / disable the direct path) and ``check_dst_map`` (default ``False``; ``True`` validates the
    map's values in the backward) are handed to :func:`backward`.  ``launched`` (default ``None``: the forward
    launches over its inputs, :func:`forward`) is passed by :func:`cake_dsa_sparse_attention_nondet_varlen` on its
    index-preparation route, which has issued the stage and the forward before this function runs: their fresh
    ``(out, lse, o_lo)``, taken as they are (a non-tensor argument: no input edge, no view) and not kept on ``ctx``.
    Either way the ``dkv_acc`` / ``dkv_dst_map`` checks here run after the launches, which write only fresh buffers.
    ``with_o_lo`` (sixteenth input, default ``True``; see :func:`forward`) is kept on ``ctx`` and handed to
    :func:`backward`; the entries pass it only when it is ``False``, so a default ``apply`` keeps its fourteen or
    fifteen inputs.  The backward returns one gradient per input ``apply`` received.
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
        launched=None,
        with_o_lo=True,
    ):
        _check_with_o_lo(with_o_lo)
        if launched is None:
            out, lse, o_lo = forward(
                q_latent,
                q_rope,
                kv_latent,
                k_rope,
                indices,
                topk_length=topk_length,
                softmax_scale=softmax_scale,
                derive_topk_length=derive_topk_length,
                with_o_lo=with_o_lo,
            )
        else:
            out, lse, o_lo = launched
        ctx.set_materialize_grads(
            False
        )  # no zero-filled grad for an unused lse; dout is None when out is unused
        ctx.softmax_scale = softmax_scale
        ctx.key_passes = key_passes
        ctx.num_segments = int(num_segments)
        ctx.has_topk_length = topk_length is not None
        ctx.dkv_direct = dkv_direct
        ctx.check_dst_map = check_dst_map
        ctx.with_o_lo = with_o_lo
        if dkv_dst_map is not None and dkv_acc is None:
            raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
        # A tensor accumulator is validated now and kept on ``ctx`` as before (caller-owned, outside the saved list:
        # the checkpoint frame holds the Function's inputs anyway, and no version counter is involved).  A callable
        # (no tensor yet) is kept as the zero-size state it is and resolved in the backward; ``check_dst_map`` then
        # synchronizes there.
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
            _saved_optional(o_lo, out),
            _saved_optional(topk_length, indices),
        )
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse=None):
        # one gradient per input ``apply`` received: fourteen, fifteen with ``launched``, sixteen with ``with_o_lo``
        inputs = len(ctx.needs_input_grad)
        if dlse is not None:
            raise NotImplementedError(
                "gradients through lse are not supported; only out is differentiable"
            )
        if dout is None:  # out unused downstream
            return (None,) * inputs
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
        if not ctx.with_o_lo:
            o_lo = None  # the saved slot is the zero-size placeholder: the call's forward wrote no o_lo
        dkv_acc, dkv_dst_map = _resolve_dkv_acc(
            ctx.dkv_acc if ctx.dkv_acc is not None else ctx.dkv_acc_source,
            ctx.dkv_dst_map,
        )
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
            topk_length=topk_length if ctx.has_topk_length else None,
            softmax_scale=ctx.softmax_scale,
            key_passes=ctx.key_passes,
            dkv_acc=dkv_acc,
            dkv_dst_map=dkv_dst_map,
            num_segments=ctx.num_segments,
            dkv_direct=ctx.dkv_direct,
            check_dst_map=ctx.check_dst_map,
            with_o_lo=ctx.with_o_lo,
        )
        # dkv_latent / dk_rope are None when the gradients went into dkv_acc; no gradient for the other inputs
        return (dq_latent, dq_rope, dkv_latent, dk_rope) + (None,) * (inputs - 4)


def cake_dsa_sparse_attention_nondet(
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
    with_o_lo: bool = True,
):
    """Autograd entry of the flat form (see :mod:`cake_pplx.cake_dsa_sparse_attention_nondet_train`).

    Strided query slices and packed key rows are consumed in place (see
    :func:`_check_head_tensor` / :func:`_check_key_tensor`).  ``key_passes``
    overrides the backward's key-range-pass policy (``None`` = the registered
    policy, 1 = single pass; see :func:`plan_key_passes`).  ``dkv_acc`` (caller
    FP32 ``[S_dst, >= 576]`` accumulated in place: latent columns ``0:512``,
    rope ``512:576``) and ``dkv_dst_map`` (int32 ``[S]`` destination row per
    key row, default identity) are handed to the backward; with ``dkv_acc``
    the ``kv_latent`` / ``k_rope`` gradients are ``None``.  ``dkv_acc`` may
    also be a zero-argument callable that the backward calls for the
    accumulator -- or for an ``(accumulator, dkv_dst_map)`` pair -- so that it
    need not exist at forward time (:data:`DkvAccSource`; under activation
    checkpointing a tensor passed at forward time is alive for every layer at
    once, a deferred one only during its backward).  Every tensor this call
    produces for the backward is saved through ``ctx.save_for_backward``; a
    tensor ``dkv_acc`` stays caller-owned on the node: a checkpointed forward
    retains nothing of this call.  ``dkv_direct``
    (default ``None``: the record's size rule; ``True`` / ``False`` force /
    disable the direct accumulation of a ``dkv_acc`` binding) and
    ``check_dst_map`` (default ``False``; ``True`` validates the values of
    ``dkv_dst_map`` in the backward, one device synchronization) are handed to
    the backward as well (see :func:`backward`).  ``num_segments``
    is the packed segment count of the key row (``len(cu_seqlens_k) - 1`` for
    a packed batch; :func:`cake_dsa_sparse_attention_nondet_varlen` passes it): the
    backward's whole-row key-range passes apply to one-segment rows only.
    Without ``topk_length`` the per-row lengths (last valid slot + 1 under
    the rule ``0 <= idx < num_kv``, 0 if none) are derived once per step by the
    forward kernel itself while it runs -- no separate launch -- into a fresh
    ``[T]`` tensor that is saved for the backward, so both kernels skip the
    trailing invalid key blocks of short rows; the skipped blocks hold only
    invalid slots.  ``with_o_lo`` as in :func:`forward` (``False``: no ``o_lo``
    is computed, stored or saved, and the backward's ``delta`` reads ``out``
    alone).
    """
    _check_with_o_lo(with_o_lo)
    if softmax_scale is None:
        softmax_scale = default_softmax_scale()
    derive = False
    if topk_length is None and q_latent.shape[0] > 0:
        topk_length = torch.empty(
            (int(q_latent.shape[0]),), dtype=torch.int32, device=q_latent.device
        )
        derive = True
    out, lse = CakeDSASparseAttentionNondetFunction.apply(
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
        # ``launched`` and the flag only under with_o_lo=False: a default call keeps its fourteen inputs
        *(() if with_o_lo else (None, False)),
    )
    return (out, lse) if return_lse else out


def _rope_varlen_binding_key(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    gather_kv_indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    causal: bool,
    softmax_scale: float,
    *,
    with_o_lo: bool,
) -> tuple:
    """Cache key of the rope varlen entry's index-preparation route (tag ``"rope_varlen_fwd"``, ``"rope_varlen_fwd_no_olo"``
    under ``with_o_lo=False``: disjoint from the
    other keys): the :func:`_geometry` of the four activations, the per-document rows and a caller ``topk_length``
    (``None`` when absent; checked when its binding is planned, :func:`_check_length_cut`), ``causal`` and the
    scale.  The route admits only contiguous int32 prefix sums of one length on the rows' device, checked on every
    call (:func:`_rope_varlen_hit` on a hit, :func:`_rope_varlen_index_mode` otherwise), and their length -- the
    document count, which changes from step to step in training -- is a launch value of each call
    (:meth:`_IndexPrepStage.values`), so the prefix sums are not part of the key.  The rows and lengths the forward
    reads are fresh contiguous ``[T, K_slots]`` / ``[T]`` int32 buffers on the rows' device, so their geometry
    follows from the key.  Data pointers are not part of it."""
    return (
        _key_tag("rope_varlen_fwd", with_o_lo),
        _geometry(q_latent),
        _geometry(q_rope),
        _geometry(kv_latent),
        _geometry(k_rope),
        _geometry(gather_kv_indices),
        _geometry(topk_length),
        bool(causal),
        float(softmax_scale),
    )


class _RopeVarlenBinding(_Binding):
    """The cached forward binding of the rope varlen entry's index-preparation route: the forward plan over the
    stage's fresh rows and counts -- it owns no ``topk_length`` vector (the stage writes the lengths), so it holds
    no storage and :func:`_binding` serves captured calls from it too -- and the stage call less its tensors
    (:class:`_IndexPrepStage`: the resolved entry and the launch values that follow from the key).  ``record`` is the
    NoPE record the stage was resolved from: the lookup-first path serves a call only while that record is the
    registered one (:func:`_rope_varlen_hit`; an in-place edit of the record is not seen).  After a swap the entry
    decides the route on every call, and on the stage route :func:`_binding` still returns this binding -- the cache
    is keyed by geometry, not by record, as for every binding -- until :meth:`_BindingCache.clear` lets the next
    call plan against the registered record.  ``rows_in_place``:
    whether the rows have the strides ``(K_slots, 1)`` exactly (one row with another row stride has not) and start at
    a vector-aligned element, so the stage reads them as they are instead of through the flat alias; a function of
    the key.  The operands and the launch values of both launches are bound per call."""

    __slots__ = ("prep", "record", "rows_in_place")

    def __init__(
        self,
        plan: _Plan,
        topk_length: Optional[torch.Tensor],
        prep: _IndexPrepStage,
        record: dict[str, Any],
        rows_in_place: bool,
    ):
        super().__init__(plan, topk_length)
        self.prep = prep
        self.record = record
        self.rows_in_place = rows_in_place

    def launch(
        self,
        q_latent: torch.Tensor,
        q_rope: torch.Tensor,
        kv_latent: torch.Tensor,
        k_rope: torch.Tensor,
        gather_kv_indices: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        length_in: Optional[torch.Tensor],
        indices: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Issue both launches of one call: the index-preparation stage -- the compacted rows into ``indices``, the
        valid counts into ``lengths``, ``length_in`` as the caller's cut -- then the forward over them into fresh
        ``(out, lse, o_lo)`` (the allocations of :meth:`_Binding.forward`; ``o_lo`` ``None`` on a
        ``with_o_lo=False`` plan), which it returns for
        :class:`CakeDSASparseAttentionNondetFunction`.  Both pass torch tensors, so each runs on torch's current
        stream without an FFI stream context (:func:`_ffi_stream_context`)."""
        plan, prep = self.plan, self.prep
        T, device = plan.num_queries, q_latent.device
        entry = prep.entry
        values = prep.values(
            gather_kv_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            indices,
            lengths,
            length_in,
            in_place=self.rows_in_place,
        )
        entry.launcher(entry.run, values, entry.grid)
        H = plan.num_heads
        out = _alloc((T, H, D_LATENT), torch.bfloat16, device)
        lse = _alloc((T, H), torch.float32, device)
        o_lo = (
            _alloc((T, H, D_LATENT), torch.bfloat16, device) if plan.with_o_lo else None
        )
        t = dict(
            q_latent=q_latent,
            q_rope=q_rope,
            kv_latent=kv_latent,
            k_rope=k_rope,
            indices=indices,
            topk_length=lengths,
            out=out,
            lse=lse,
            o_lo=_o_lo_operand(plan, o_lo, device),
        )
        t.update(_forward_window_scratch(plan, device))
        # the forward has no key-range passes (above 64 heads: the head-window forward, or the bridge's windows and
        # their device copies)
        self._run(_bound_values(plan, t), plan.forward_stages, t)
        return out, lse, o_lo


def _rope_varlen_hit(
    key: tuple,
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
) -> Optional[_RopeVarlenBinding]:
    """The cached :class:`_RopeVarlenBinding` of ``key`` when it serves this call without the full route decision
    (:func:`_rope_varlen_index_mode`), else ``None``.  On a hit the key fixes the rows' dtype, shape and device and
    the query count, and the device fixes the architecture, so only what the key does not hold can change the
    route: the prefix sums, checked here as :func:`_check_gather_kv_indices` and the route's device comparison check
    them, and a swap of the NoPE record the binding was resolved from (which sends the call to the full route
    decision; see :class:`_RopeVarlenBinding`).  No capture query: the binding owns no storage (:func:`_binding`)."""
    binding = BINDING_CACHE.get(key)
    num_prefix = cu_seqlens_q.numel()
    device_index = gather_kv_indices.get_device()
    if (
        isinstance(binding, _RopeVarlenBinding)
        and binding.record is cake_jit.MODULES.get(cake_jit.NOPE_PROGRAM)
        and gather_kv_indices.is_cuda
        and num_prefix >= 2
        and cu_seqlens_k.numel() == num_prefix
        and cu_seqlens_q.ndim == 1
        and cu_seqlens_k.ndim == 1
        and cu_seqlens_q.dtype is torch.int32
        and cu_seqlens_k.dtype is torch.int32
        and cu_seqlens_q.is_contiguous()
        and cu_seqlens_k.is_contiguous()
        and cu_seqlens_q.is_cuda
        and cu_seqlens_k.is_cuda
        and cu_seqlens_q.get_device() == device_index
        and cu_seqlens_k.get_device() == device_index
    ):
        return binding
    return None


def cake_dsa_sparse_attention_nondet_varlen(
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
    with_o_lo: bool = True,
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
    ``dkv_dst_map`` / ``dkv_direct`` (default ``None``) / ``check_dst_map``
    (default ``False``) as in :func:`cake_dsa_sparse_attention_nondet`.  The segment count
    ``len(cu_seqlens_k) - 1`` (host metadata, no device sync) is passed on as
    ``num_segments``: with more than one segment the backward plans the
    single-pass stage unless ``key_passes`` overrides.  The autograd function
    (:class:`CakeDSASparseAttentionNondetFunction` on both routes) saves the
    compacted rows and counts for the backward.

    The route is decided on every call.  On the stage route the entry keeps one
    cached binding per call geometry (:func:`_rope_varlen_binding_key`,
    :class:`_RopeVarlenBinding`: the forward plan, the stage's resolved entry and
    its geometry-derived launch values; no tensor) and looks it up first: a hit
    checks only what the key does not fix -- the structure and device of the
    prefix sums, and that the NoPE record it was resolved from is still the
    registered one -- and any other call takes the full decision
    (:func:`_rope_varlen_index_mode`), planning the binding on a miss.  The entry
    allocates the rows and counts, the binding issues both launches (the stage,
    then the forward into fresh outputs) and the entry hands those outputs to the
    autograd function, which launches nothing itself.  ``with_o_lo`` as in
    :func:`cake_dsa_sparse_attention_nondet`, on both routes."""
    _check_with_o_lo(with_o_lo)
    del max_seqlen_q, max_seqlen_k
    num_queries = int(q_latent.shape[0])
    scale = default_softmax_scale() if softmax_scale is None else float(softmax_scale)
    key = _rope_varlen_binding_key(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        gather_kv_indices,
        topk_length,
        causal,
        scale,
        with_o_lo=with_o_lo,
    )
    binding = _rope_varlen_hit(key, gather_kv_indices, cu_seqlens_q, cu_seqlens_k)
    if (
        binding is None
        and _rope_varlen_index_mode(
            gather_kv_indices, cu_seqlens_q, cu_seqlens_k, num_queries
        )
        != "index_prep"
    ):
        indices, lengths = offset_gather_kv_indices(
            gather_kv_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            causal=causal,
            return_topk_length=True,
            compact=True,
            topk_length=topk_length,
        )
        return cake_dsa_sparse_attention_nondet(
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
            with_o_lo=with_o_lo,
        )
    device = gather_kv_indices.device
    indices = _alloc(
        (num_queries, int(gather_kv_indices.shape[1])), torch.int32, device
    )
    lengths = _alloc((num_queries,), torch.int32, device)
    if binding is None:

        def make_plan() -> _Plan:
            # the caller cut is checked on a miss alone: its geometry is part of the key, so a hit serves a checked one
            _check_length_cut(topk_length, gather_kv_indices)
            return _plan(
                q_latent,
                q_rope,
                kv_latent,
                k_rope,
                indices,
                topk_length=lengths,
                dout=None,
                softmax_scale=scale,
                outputs={},
                dkv_fp32=False,
                backward=False,
                key_passes=None,
                derive_topk_length=False,
                with_o_lo=with_o_lo,
            )

        def make_binding(
            plan: _Plan, owned: Optional[torch.Tensor]
        ) -> _RopeVarlenBinding:
            prep = _index_prep_stage(
                _nope_arch(gather_kv_indices),
                gather_kv_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                causal=causal,
                compact=True,
                has_length_in=topk_length is not None,
            )
            return _RopeVarlenBinding(
                plan,
                owned,
                prep,
                cake_jit.record(cake_jit.NOPE_PROGRAM),
                prep.offset == 0
                and gather_kv_indices.stride() == (prep.constants["topk"], 1),
            )

        binding = _binding(key, make_plan, make_binding)
    # Both launches are issued before the autograd function, which takes their outputs through its last argument --
    # never as tensor inputs (they would come back as views) and never kept on ``ctx``.
    launched = binding.launch(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        topk_length,
        indices,
        lengths,
    )
    out, lse = CakeDSASparseAttentionNondetFunction.apply(
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        lengths,
        scale,
        key_passes,
        dkv_acc,
        dkv_dst_map,
        int(cu_seqlens_k.numel()) - 1,
        False,
        dkv_direct,
        check_dst_map,
        launched,
        # the flag only under with_o_lo=False: a default call keeps its fifteen inputs
        *(() if with_o_lo else (False,)),
    )
    return (out, lse) if return_lse else out


# ---------------------------------------------------------------------------
# NoPE program (``cake_jit.NOPE_PROGRAM``): plans, runner, eager entries, autograd
# ---------------------------------------------------------------------------
#
# The native zero-RoPE kernels score ``q . kv`` over the 512 shared latent
# dimensions (K = V = ``kv_latent``), take an explicit softmax scale (1/16 by
# default) and produce ONE combined gradient per key row: ``dkv = dK + dV``,
# natural layout, FP32, ``[S, 512]``.  Two output forms, both FP32 and both
# accumulated in FP32 across the kernels' atomics (no per-call BF16 rounding):
#
# * fresh (no ``dkv_acc``): the backend allocates the ``[S, 512]`` buffer and
#   returns it filled -- through the natural-layout main stage adding into the
#   zero-filled buffer when the record's direct rule (``dkv_direct``) selects
#   it, else through the kernels' permuted accumulator and the cast stage
#   writing the buffer densely (``out_f32``);
# * accumulate (``dkv_acc`` FP32 ``[S_dst, >= 512]``, optional ``dkv_dst_map``):
#   ``+=`` into the caller's rows (the direct main stage or the accumulating
#   cast, by the same rule); the call returns ``None`` for ``dkv``.  Chunked
#   backward passes of one long row accumulate into one such buffer with no
#   intermediate rounding.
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


def _main_accumulator_constants_nope(
    direct: bool, dst_row_stride: int, has_map: bool
) -> dict[str, int]:
    """The NoPE main stage's accumulator operands: the natural FP32 rows it adds into on a direct binding (their
    row stride and the map flag), else the private permuted ``[S, 512]`` accumulator (stride 512, no map)."""
    if direct:
        return dict(dkv_stride=int(dst_row_stride), dkv_has_map=int(bool(has_map)))
    return dict(dkv_stride=D_LATENT, dkv_has_map=0)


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
    sink: Optional[torch.Tensor] = None,
    with_o_lo: bool,
) -> _Plan:
    """Validate one NoPE geometry and resolve its plan (no allocation, no launch).  ``dkv_direct`` /
    ``check_dst_map`` as in :func:`prepare_dsa_nope_train`.  With a ``sink`` (:func:`_check_sink`: metadata only)
    the forward stage is the sink build and the backward launches the sink-gradient stage right after the delta
    stage, outside the key passes and token chunks (:func:`_require_nope_sink_stages`).  ``with_o_lo=False`` plans
    the ``with_o_lo=False`` twins of the forward (of the sink build with a ``sink``) and of the delta stage, whose
    ``delta`` the sink-gradient stage reads (:func:`_require_no_olo_stages`)."""
    program = cake_jit.NOPE_PROGRAM
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    num_queries, num_kv, topk = validate_dsa_nope_inputs(
        q_latent, kv_latent, indices, topk_length, dout=dout
    )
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
    if not with_o_lo:
        _require_no_olo_stages(
            program,
            arch,
            (
                cake_jit.NOPE_SINK_FORWARD_STAGE
                if has_sink
                else cake_jit.NOPE_FORWARD_STAGES[0],
            )
            + ((cake_jit.stage_name("bwd_delta", program),) if backward else ()),
        )
    if not generated_program_available(
        device, backward=backward, program=program, with_o_lo=with_o_lo
    ):
        raise NotImplementedError(
            f"the registered NoPE DSA training program {module_name!r} has no "
            f"{'backward' if backward else 'forward'} stages for {arch} (registered: {stages})"
        )
    if has_sink:
        _require_nope_sink_stages(arch, backward=backward)
    # every NoPE backward accumulates into a natural FP32 buffer (the caller's dkv_acc or the fresh dkv):
    # the natural-layout main stage adds into it when the record's rule (or ``dkv_direct``) selects it,
    # otherwise the permuted accumulator and the cast serve it
    direct = bool(backward) and _plan_nope_direct(
        record,
        stages,
        num_queries,
        num_kv,
        topk,
        dkv_direct,
        num_segments=num_segments,
        arch=arch,
    )
    scale = NOPE_SOFTMAX_SCALE if softmax_scale is None else float(softmax_scale)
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
    _check_output(outputs.get("dsink"), "dsink", (NUM_HEADS,), torch.float32)
    layout = workspace_layout_nope(
        num_queries,
        num_kv,
        topk,
        backward=backward,
        key_passes=passes,
        dkv_direct=direct,
        token_chunk=_record_token_chunk(record, topk),
        sink=has_sink,
    )
    has_topk_length = topk_length is not None
    derive_length = topk_length is None or bool(derive_topk_length)
    cast = bool(backward) and not direct
    scalars = dict(
        num_queries=num_queries,
        num_kv=num_kv,
        topk=topk,
        softmax_scale=scale,
        has_topk_length=int(has_topk_length),
        # the cast writes the fresh natural FP32 dkv densely (out_f32) or adds into dkv_acc (accumulate);
        # a direct binding launches no cast and these are inert
        out_f32=int(cast and not accumulate),
        dst_row_stride=int(dst_row_stride),
        has_dst_map=int(accumulate and dkv_dst_map is not None),
        accumulate=int(cast and accumulate),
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
        num_rows=T * NUM_HEADS,  # delta: (token, head) rows
        # delta: dout's token / head strides in elements and the element offset of the pointer the launcher
        # passes (the validated view itself, 16-byte aligned: offset 0); both strides are multiples of 8
        **_dout_stride_constants(dout),
        latent_groups=S * D_LATENT // 32,  # cast: permuted 32-element groups
        rope_groups=0,  # cast: no rope part
        out_f32=scalars["out_f32"],
        dst_row_stride=scalars["dst_row_stride"],
        has_dst_map=scalars["has_dst_map"],
        accumulate=scalars["accumulate"],
        derive_length=int(derive_length),
        # a forward program that converts per-document index rows itself (NOPE_FWD_CONVERT_ARGS) takes these
        # too; a plan over global rows passes ``convert = 0`` (the per-document operands are never read; the
        # launcher of a program without them ignores them)
        num_docs=1,
        search_iters=1,
        causal=0,
        convert=0,
        # main-stage accumulator geometry: the caller's rows (their stride, the map flag) or the fresh
        # contiguous [S, 512] buffer on a direct binding, the private permuted accumulator otherwise
        **_main_accumulator_constants_nope(
            direct,
            dst_row_stride if accumulate else D_LATENT,
            dkv_dst_map is not None,
        ),
        **token_order(T, arch, passes == 1, "nope"),  # the persistent loop's order
        num_tokens=T,  # compaction: the whole row; a multi-pass backward overrides it per token chunk
    )
    pass_overrides: tuple[tuple[dict[str, int], ...], ...] = ()
    token_chunks: tuple[tuple[int, int], ...] = ()
    if backward and passes == 1:
        constants.update(pass_lo=0, pass_hi=S, dq_mode=0)
    elif backward:
        token_chunks = _pass_token_chunks(record, num_queries, topk)
        ranges = key_pass_ranges(num_kv, passes)
        # per chunk launch: the compaction reads ``num_tokens``; the main pass kernel's token count is
        # ``num_queries`` -- the launch's tokens (CTA b takes tokens b, b + grid, ... below it), so it is the
        # chunk's count, not the row's, and its scratch rows (dq_partial, key_scratch, pass_counts) are the
        # launch-relative token index into the one-chunk scratch
        pass_overrides = tuple(
            tuple(
                dict(
                    pass_lo=lo,
                    pass_hi=hi,
                    dq_mode=key_pass_dq_mode(index, passes),
                    token_base=int(base),
                    num_tokens=int(num_tokens),
                    num_queries=int(num_tokens),
                )
                for index, (lo, hi) in enumerate(ranges)
            )
            for base, num_tokens in token_chunks
        )
    fwd, delta, main, natural, compact, main_pass, pass_natural, cast_stage = (
        _program_stages(
            (
                "fwd",
                "bwd_delta",
                "bwd_main",
                "bwd_main_natural",
                "bwd_compact",
                "bwd_main_pass",
                "bwd_main_pass_natural",
                "bwd_cast",
            ),
            program,
        )
    )
    if has_sink:
        # the forward's sink build serves the call in place of the forward (same arguments plus ``sink``)
        fwd = cake_jit.NOPE_SINK_FORWARD_STAGE
    if not with_o_lo:
        # the with_o_lo=False twins: the forward build that leaves the o_lo operand unwritten and the delta that reads
        # out alone (same arguments and grid); the sink-gradient stage reads that delta
        fwd, delta = cake_jit.NO_OLO_STAGES[fwd], cake_jit.NO_OLO_STAGES[delta]
    entries: dict[Any, _StageEntry] = {fwd: _stage_entry(fwd, arch, scalars, program)}
    backward_order: list = []
    if backward:
        main_stage = natural if direct else main
        pass_stages = (compact, pass_natural if direct else main_pass)
        # the main stages' persistent grid (nope_bwd_launch_grid): the launch's token count is ``num_queries`` --
        # the whole row, or the chunk's tokens -- and its key window the launch's ``num_kv``
        sm_count = _sm_count(_device_index(device))
        entries[delta] = _stage_entry(delta, arch, scalars, program)
        backward_order.append(delta)
        if has_sink:
            # once over all T rows, right after the delta it reads (and outside the passes and token chunks)
            dsink = cake_jit.NOPE_DSINK_STAGE
            entries[dsink] = _stage_entry(dsink, arch, scalars, program)
            backward_order.append(dsink)
        if passes == 1:
            grid = (nope_bwd_launch_grid(T, S, sm_count, arch), 1, 1)
            entries[main_stage] = _stage_entry(main_stage, arch, scalars, program, grid)
            backward_order.append(main_stage)
        else:
            for chunk_index, (_base, num_tokens) in enumerate(token_chunks):
                chunk_scalars = dict(scalars, num_queries=int(num_tokens))
                grid = (nope_bwd_launch_grid(int(num_tokens), S, sm_count, arch), 1, 1)
                for stage in pass_stages:
                    entries[(stage, chunk_index)] = _stage_entry(
                        stage,
                        arch,
                        chunk_scalars,
                        program,
                        None if stage == compact else grid,
                    )
                for index in range(passes):
                    backward_order += [
                        (stage, chunk_index, index) for stage in pass_stages
                    ]
        if cast:
            entries[cast_stage] = _stage_entry(cast_stage, arch, scalars, program)
            backward_order.append(cast_stage)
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
        key_passes=int(passes),
        accumulate_dkv=bool(accumulate),
        dkv_direct=bool(direct),
        derive_length=bool(derive_length),
        num_segments=int(num_segments),
        device_index=_device_index(device),
        layout=layout,
        scalars=scalars,
        constants=constants,
        pass_overrides=pass_overrides,
        entries=entries,
        backward_order=tuple(backward_order),
        forward_stages=(fwd,),
        dq_partial_bytes_per_token=NOPE_DQ_PARTIAL_BYTES_PER_TOKEN,
        fresh_dkv=bool(backward and not accumulate),
        sink=has_sink,
        with_o_lo=bool(with_o_lo),
    )


def _require_nope_sink_stages(arch: Optional[str], *, backward: bool) -> None:
    """``NotImplementedError`` unless the NoPE record ships the sink stages a call with a sink needs on ``arch``:
    the forward's sink build -- or its scanner-warp build where that ships for ``arch`` (``cake_jit.stage_for``,
    ``sm_107a``), the stage that serves the sink forward there -- and, for a backward, the sink-gradient stage (their
    entries' ``arches``)."""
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


def _require_no_olo_stages(
    program: str, arch: Optional[str], stages: tuple[str, ...]
) -> None:
    """``NotImplementedError`` unless ``program``'s record ships, for ``arch``, the ``with_o_lo=False`` twin
    (``cake_jit.NO_OLO_STAGES``) of each of the default ``stages`` a call runs -- or the twin's scanner-warp build
    where that ships for ``arch`` (``cake_jit.stage_for``, ``sm_107a``), the stage that serves the twin there.  The
    error names the missing twin and the architecture."""
    record = cake_jit.record(program)
    for stage in stages:
        twin = cake_jit.NO_OLO_STAGES[stage]
        if twin not in record:
            raise NotImplementedError(
                f"with_o_lo=False needs the stage {twin!r} of the DSA training program {program!r} on {arch}, "
                "which this checkout does not register"
            )
        served = cake_jit.stage_for(twin, arch, program)
        arches = cake_jit.stage_arches(served, program)
        if arch not in arches:
            raise NotImplementedError(
                f"with_o_lo=False is not supported on {arch}: the stage {served!r} of the DSA training program "
                f"{program!r} ships for {list(arches)} only"
            )


# The per-device constants below are keyed by the ``torch.device`` itself (hashed in C): a lookup builds no string.
_INERT_CU_SEQLENS: dict[torch.device, torch.Tensor] = {}


def _inert_cu_seqlens(device: torch.device) -> torch.Tensor:
    """Cached int32 ``[2]`` constant on ``device``: the prefix-sum operands of a forward launch over global rows
    (``convert = 0``), where a converting program needs valid pointers it never reads."""
    t = _INERT_CU_SEQLENS.get(device)
    if t is None:
        t = _INERT_CU_SEQLENS[device] = torch.zeros(2, dtype=torch.int32, device=device)
    return t


_INERT_PLACEHOLDERS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _inert_placeholders(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached zero-size ``(FP32, BF16)`` placeholders on ``device``: the cast stage's rope operands
    (``rope_groups = 0``: never dereferenced), shared by every call instead of two allocations per backward."""
    pair = _INERT_PLACEHOLDERS.get(device)
    if pair is None:
        pair = _INERT_PLACEHOLDERS[device] = (
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.bfloat16, device=device),
        )
    return pair


def _o_lo_operand(
    plan: _Plan, o_lo: Optional[torch.Tensor], device: torch.device
) -> Optional[torch.Tensor]:
    """The kernels' ``o_lo`` operand, chosen by the plan's mode alone: ``o_lo`` itself on a default plan (whose
    forward writes it and whose delta reads it), the zero-size BF16 placeholder (:func:`_inert_placeholders`) on a
    ``with_o_lo=False`` plan, whose forward and delta stages never touch the operand.  A default plan never receives
    the placeholder; its shape check refuses a zero-size ``o_lo`` (:func:`_plan`, :func:`_plan_nope`)."""
    return o_lo if plan.with_o_lo else _inert_placeholders(device)[1]


def _bound_values_nope(plan: _Plan, t: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Launch values of a NoPE ``plan`` over the tensors ``t`` (the kernels' own argument names).

    A direct binding's main stage adds into ``t["dkv_acc"]`` (the caller's rows, flat alias) or the fresh
    ``t["dkv"]``; otherwise the permuted accumulator ``t["dkv_latent_acc"]`` feeds the cast, whose rope operands are
    the zero-size placeholders ``t["inert_f32"]`` / ``t["inert_bf16"]`` (``rope_groups = 0``: never dereferenced) and
    whose natural output is ``t["dkv"]`` (fresh, ``out_f32``) or the caller's rows (``dst_packed``, ``accumulate``).
    """
    indices, _ = _pointer_operand(t["indices"])
    values: dict[str, Any] = dict(plan.constants)
    values.update(t, indices=indices)
    # the converting forward's pointer operands under ``convert = 0``: the index operand stands as ``indices_out``
    # -- as the contiguous span of its storage when the rows are a strided view (a column slice of a wider
    # buffer): the binding takes contiguous pointer operands and the kernel never reads it -- and a per-device
    # int32 constant as the prefix sums (valid pointers the kernel never reads)
    inert_cu = _inert_cu_seqlens(t["indices"].device)
    indices_out = (
        indices if indices.is_contiguous() else _index_storage_alias(t["indices"])[0]
    )
    values.update(indices_out=indices_out, cu_seqlens_q=inert_cu, cu_seqlens_k=inert_cu)
    if plan.backward:
        dst_map = (
            t["dkv_dst_map"] if t.get("dkv_dst_map") is not None else t["topk_length"]
        )
        values["dkv_dst_map"] = dst_map
        if plan.dkv_direct:
            values["dkv_f32"] = t["dkv_acc"] if plan.accumulate_dkv else t["dkv"]
        else:
            acc = t["dkv_latent_acc"]
            values.update(
                dkv_f32=acc,
                src_latent=acc,
                src_rope=t["inert_f32"],
                dst_latent=t["inert_bf16"],
                dst_rope=t["inert_bf16"],
                dst_latent_f32=t["dkv"] if plan.fresh_dkv else acc,
                dst_rope_f32=t["inert_f32"],
                dst_packed=t["dkv_acc"] if plan.accumulate_dkv else acc,
                dst_map=dst_map,
            )
        if plan.key_passes == 1:
            values.update(
                dq_partial=t["delta"],
                key_scratch=t["topk_length"],
                pass_counts=t["topk_length"],
            )
        if plan.sink:
            # the sink-gradient stage's scratch under its kernel's names: the per-chunk partials and the completion
            # counter, an unsigned 32-bit word (a view of the int32 region the host zero-fills); its token count is
            # the constants' whole-row ``num_tokens``
            values.update(
                partials=t["dsink_partial"],
                counter=t["dsink_ticket"].view(torch.uint32),
            )
    return values


@dataclass
class DSANopeTrainRunner(DSATrainRunner):
    """The prepared forward / backward launches of one NoPE tensor binding.

    ``forward()`` writes ``out``, ``lse`` and ``o_lo`` (``None`` under ``with_o_lo=False``, see
    :func:`prepare_dsa_nope_train`); ``backward()`` writes ``dq`` and returns
    ``(dq, dkv)`` -- ``dkv`` the natural-layout FP32 ``[S, 512]`` combined dK + dV of this binding
    (``fresh_dkv``: zero-filled and accumulated by the main stage on a direct binding, written densely by the cast
    otherwise), or ``None`` when the binding adds into the caller's ``dkv_acc`` (``accumulate_dkv``) -- and, for a
    binding with a sink (``has_sink``), ``(dq, dkv, dsink)`` with the FP32 ``dsink [64]`` the sink-gradient stage
    writes.  ``step()`` runs both.  No launch allocates or synchronizes; capture into a CUDA graph belongs to the
    caller.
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
        _alert_nondeterministic("DSANopeTrainRunner.backward")
        t = self.tensors
        if self.dkv_direct:
            if self.fresh_dkv:
                # the fresh natural dkv is the buffer the main stage adds into
                t["dkv"].zero_()
        else:
            t["dkv_latent_acc"].zero_()
        if self.has_sink:
            # the sink-gradient stage's completion counter starts every backward at zero
            t["dsink_ticket"].zero_()
        self._run(self.backward_order)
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
    backend: str = "cake",
    sink: Optional[torch.Tensor] = None,
    dsink: Optional[torch.Tensor] = None,
    with_o_lo: bool = True,
) -> DSANopeTrainRunner:
    """Validate one NoPE binding and prepare its launches.

    ``q_latent`` BF16 ``[T, 64, 512]`` (strided token / head views in place), ``kv_latent`` BF16 ``[S, 512]`` (the
    shared latent, K = V), ``indices`` int32 ``[T, K_slots]`` global key rows (``K_slots >= 1``, any width).
    ``backward`` defaults to ``dout is not None``; ``dout`` is read in place in any layout
    :func:`validate_dsa_nope_inputs` admits (dense or strided, head-major included).  ``softmax_scale`` defaults to
    ``NOPE_SOFTMAX_SCALE`` (1/16).  Missing outputs and the workspace are allocated here (the only allocations of a
    prepared runner); pass ``workspace_buffer`` of :func:`dsa_nope_train_workspace_size` bytes to reuse storage.
    ``backward()`` returns ``(dq, dkv)`` with ``dkv`` the natural-layout FP32 ``[S, 512]`` combined dK + dV (the
    ``dkv`` tensor when given, else a fresh one) -- or, with ``dkv_acc`` (FP32 ``[S_dst, >= 512]``, see
    :func:`_check_dkv_acc`), ADDS the gradient into columns ``0:512`` of row ``dkv_dst_map[s]`` (optional int32
    ``[S]``; identity by default; repeated rows sum) and returns ``None`` for ``dkv``; the caller owns the zeroing
    of ``dkv_acc``.  With ``sink`` (FP32 ``[64]``, :func:`_check_sink`) the forward is the sink build and
    ``backward()`` returns ``(dq, dkv, dsink)``, ``dsink`` the FP32 ``[64]`` tensor given or a fresh one.  ``key_passes`` / ``num_segments`` as in :func:`prepare_dsa_train` (the NoPE record's policy:
    2048 B per key).  The natural-layout main stage adds straight into the FP32 buffer (``dkv_acc`` or the fresh
    ``dkv``, which the runner zero-fills per backward) when the record's size rule of the device's architecture
    selects it (see :func:`_plan_nope_direct`), otherwise the permuted accumulator and the cast serve the same
    rows; ``dkv_direct`` overrides the rule (``None`` = the rule,
    ``True`` / ``False`` = force / disable the direct path).  ``check_dst_map``, ``derive_topk_length``, the row
    length semantics and ``with_o_lo`` (``False``: no ``o_lo`` buffer, ``runner.o_lo`` and the third element of
    ``forward()`` ``None``, an ``o_lo=`` tensor refused, the delta from ``out`` alone; with a sink, ``dsink`` from
    that delta) as in :func:`prepare_dsa_train`.
    """
    _check_with_o_lo(with_o_lo)
    if not with_o_lo:
        _check_o_lo_mode(q_latent, o_lo, with_o_lo)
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
        sink=sink,
        with_o_lo=with_o_lo,
    )
    device = q_latent.device
    layout = plan.layout
    if workspace_buffer is None:
        workspace_buffer = _alloc(layout["total"], torch.uint8, device)
    flat = workspace_buffer.view(-1).view(torch.uint8)
    if flat.numel() < layout["total"]:
        raise ValueError(
            f"workspace_buffer needs {layout['total']} bytes, got {flat.numel()}"
        )
    num_queries, num_kv = plan.num_queries, plan.num_kv

    def fresh(shape, dtype):
        return _alloc(shape, dtype, device)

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
    if plan.with_o_lo and o_lo is None:
        o_lo = fresh((num_queries, NUM_HEADS, D_LATENT), torch.bfloat16)
    # with_o_lo=False: no buffer, the zero-size placeholder the twins never touch
    t["o_lo"] = _o_lo_operand(plan, o_lo, device)
    if sink is not None:
        t["sink"] = sink
    if backward:
        t["dout"] = dout
        t.update(_scratch_nope(plan, flat))
        if sink is not None:
            t["dsink"] = (
                dsink if dsink is not None else fresh((NUM_HEADS,), torch.float32)
            )
        t["dq_latent"] = (
            dq
            if dq is not None
            else fresh((num_queries, NUM_HEADS, D_LATENT), torch.bfloat16)
        )
        # the cast's rope operands: zero-size placeholders of the declared dtypes (rope_groups = 0)
        t["inert_f32"] = fresh((0,), torch.float32)
        t["inert_bf16"] = fresh((0,), torch.bfloat16)
        if plan.accumulate_dkv:
            t["dkv_acc"], _row_stride = _check_dkv_acc(
                dkv_acc, dkv_dst_map, num_kv, min_cols=D_LATENT
            )
            if dkv_dst_map is not None:
                t["dkv_dst_map"] = dkv_dst_map
        else:
            # the natural FP32 combined dK + dV: the accumulator of a direct binding (zero-filled by
            # ``backward()``), the cast's dense output otherwise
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
        key_passes=plan.key_passes,
        backward_order=plan.backward_order,
        accumulate_dkv=plan.accumulate_dkv,
        dkv_direct=plan.dkv_direct,
        forward_stages=plan.forward_stages,
        with_o_lo=plan.with_o_lo,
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
    *,
    with_o_lo: bool = True,
) -> tuple:
    """Cache key of a NoPE forward plan (tag ``"nope_fwd"``, ``"nope_fwd_no_olo"`` under ``with_o_lo=False``:
    disjoint from the RoPE keys): the :func:`_geometry`
    of every input, the scale, the derive flag and, last, the geometry of the ``sink`` (``None`` without one: a sink
    call and a call without one never share a plan).  Data pointers are not part of it."""
    return (
        _key_tag("nope_fwd", with_o_lo),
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
    sink: Optional[torch.Tensor] = None,
    *,
    with_o_lo: bool = True,
) -> tuple:
    """Cache key of a NoPE backward plan (tag ``"nope_bwd"``, ``"nope_bwd_no_olo"`` under ``with_o_lo=False``, so the
    tag travels in ``key[:7]`` and the prediction keys): the forward key's inputs plus the saved outputs,
    ``dout``, the ``key_passes`` override, the segment count as the plan reads it (:func:`_segment_key`), the
    geometry of ``dkv_acc`` / ``dkv_dst_map`` (``None`` when absent), the ``dkv_direct`` option -- part of the key
    with and without ``dkv_acc``, since a fresh ``dkv`` is accumulated under the same rule -- and, last, the
    geometry of the ``sink`` (``None`` without one), so ``key[:7]`` / ``key[8:12]`` keep their meaning."""
    return (
        _key_tag("nope_bwd", with_o_lo),
        _geometry(q_latent),
        _geometry(kv_latent),
        _geometry(indices),
        _geometry(out),
        _geometry(o_lo),
        _geometry(lse),
        _geometry(dout),
        _geometry(topk_length),
        float(softmax_scale),
        None if key_passes is None else int(key_passes),
        _segment_key(num_segments, q_latent, kv_latent, indices, cake_jit.NOPE_PROGRAM),
        _geometry(dkv_acc),
        _geometry(dkv_dst_map),
        dkv_direct,
        _geometry(sink),
    )


# Tag of the NoPE autograd backward's predictions in :data:`BINDING_CACHE`, keyed ``(tag, key_head, key_tail)`` --
# the backward key without ``dout``'s geometry (:class:`_NopeBackwardPrep`) -- and disjoint from every binding key.
_NOPE_BWD_PREDICTION = "nope_bwd_prediction"


class _NopeBinding(_Binding):
    """A remembered NoPE plan plus the one value it owns (the materialized ``topk_length``)."""

    __slots__ = ()

    def prepared_forward(
        self, q_latent, kv_latent, indices, topk_length, extra=None, sink=None
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], Callable[[], None]
    ]:
        """``((out, lse, o_lo), launch)``: the forward's outputs allocated and its launch values bound; ``launch()``
        issues the forward stage.  The varlen entry binds first, launches its index preparation and then calls
        ``launch()``, so the forward kernel follows that launch with no host work in between.  ``extra``: further
        launch values (the operands of a forward program that converts per-document index rows itself); ``sink``: the
        sink operand of a plan with a sink."""
        (out, lse, o_lo), values = self._forward_values(
            q_latent, kv_latent, indices, topk_length, extra, sink
        )
        stages = self.plan.forward_stages

        def launch() -> None:
            self._run(values, stages)

        return (out, lse, o_lo), launch

    def _forward_values(
        self, q_latent, kv_latent, indices, topk_length, extra=None, sink=None
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], dict[str, Any]
    ]:
        """The forward's fresh outputs and its bound launch values (no ``o_lo`` buffer on a ``with_o_lo=False``
        plan: ``None`` in its slot, the zero-size placeholder as the operand)."""
        plan = self.plan
        T, device = plan.num_queries, q_latent.device
        out = _alloc((T, NUM_HEADS, D_LATENT), torch.bfloat16, device)
        lse = _alloc((T, NUM_HEADS), torch.float32, device)
        o_lo = (
            _alloc((T, NUM_HEADS, D_LATENT), torch.bfloat16, device)
            if plan.with_o_lo
            else None
        )
        t = dict(
            q_latent=q_latent,
            kv_latent=kv_latent,
            indices=indices,
            topk_length=topk_length if topk_length is not None else self.topk_length,
            out=out,
            lse=lse,
            o_lo=_o_lo_operand(plan, o_lo, device),
        )
        if sink is not None:
            t["sink"] = sink
        values = _bound_values_nope(plan, t)
        if extra:
            values.update(extra)
        return (out, lse, o_lo), values

    def prebound_forward(
        self, q_latent, kv_latent, indices, topk_length, extra=None, sink=None
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], tuple[_Launch, ...]
    ]:
        """``((out, lse, o_lo), launches)``: as :meth:`prepared_forward`, with every tensor operand converted to its
        tvm-ffi view now and the forward's stage entries bound to those values.  Each launch, issued by the caller
        inside its own FFI stream context (no operand is a torch tensor to take the stream from), costs one binding
        call and nothing else: the packed entry issues the forward this way right after the index-preparation
        launch."""
        (out, lse, o_lo), values = self._forward_values(
            q_latent, kv_latent, indices, topk_length, extra, sink
        )
        plan, values = self.plan, _ffi_values(values)
        launches = []
        for key in plan.forward_stages:
            if isinstance(key, tuple):
                stage, chunk, index = key
                e = plan.entries[(stage, chunk)]
                bound = dict(values, **_ffi_values(plan.pass_overrides[chunk][index]))
                launches.append(_Launch(stage, e.launcher, e.run, bound, e.grid))
            else:
                e = plan.entries[key]
                launches.append(_Launch(key, e.launcher, e.run, values, e.grid))
        return (out, lse, o_lo), tuple(launches)

    def forward(self, q_latent, kv_latent, indices, topk_length, sink=None):
        outputs, launch = self.prepared_forward(
            q_latent, kv_latent, indices, topk_length, sink=sink
        )
        launch()
        return outputs

    def _launch_stages(self, values: dict[str, Any], keys: tuple) -> None:
        """The stage launches of ``keys`` over ``values`` (torch tensors: each binding call runs on torch's current
        stream, :meth:`_Binding._run`)."""
        plan = self.plan
        for key in keys:
            if isinstance(key, tuple):
                stage, chunk, index = key
                e = plan.entries[(stage, chunk)]
                e.launcher(
                    e.run, dict(values, **plan.pass_overrides[chunk][index]), e.grid
                )
            else:
                e = plan.entries[key]
                e.launcher(e.run, values, e.grid)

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
        binding's own vector without caller lengths), the ``sink`` of a plan with one, the cast's zero-size
        placeholders and the caller's accumulator validated once (:func:`_check_dkv_acc`; ``check_dst_map``
        synchronizes here).  :meth:`launch_backward` adds ``dout`` and the fresh buffers."""
        plan = self.plan
        inert_f32, inert_bf16 = _inert_placeholders(q_latent.device)
        t = dict(
            q_latent=q_latent,
            kv_latent=kv_latent,
            indices=indices,
            topk_length=topk_length if topk_length is not None else self.topk_length,
            out=out,
            lse=lse,
            o_lo=_o_lo_operand(plan, o_lo, q_latent.device),
            inert_f32=inert_f32,
            inert_bf16=inert_bf16,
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
        """``(dq, dkv)`` -- ``(dq, dkv, dsink)`` for a plan with a sink -- over the settled ``operands``, delta first.
        The delta stage, the first of every NoPE backward order, reads only ``dout``, ``out`` and ``o_lo``: its buffer
        is allocated and it is launched before any other host work, and the other fresh buffers (``torch.empty``),
        the remaining launch values and the zero fills of the buffers this call owns are prepared while it runs; the
        remaining stages then follow back to back (with a sink, the sink-gradient stage first: it reads ``lse``,
        ``delta`` and ``sink`` and writes every element of the fresh ``dsink``).  Every check precedes the delta
        launch (the alert here; the accumulator in :meth:`backward_operands` or the autograd prep), and the caller's
        ``dkv_acc`` is first written by the main stage, so an error after the delta launch (an allocation failure)
        leaves it unchanged."""
        _alert_nondeterministic(NOPE_BACKWARD_ENTRY)
        plan = self.plan
        T, S, device = plan.num_queries, plan.num_kv, dout.device
        order = plan.backward_order
        delta = _alloc((T, NUM_HEADS), torch.float32, device)
        self._launch_stages(
            dict(
                plan.constants,
                dout=dout,
                out=operands["out"],
                o_lo=operands["o_lo"],
                delta=delta,
            ),
            order[:1],
        )
        dq = _alloc((T, NUM_HEADS, D_LATENT), torch.bfloat16, device)
        t = dict(operands, dout=dout, dq_latent=dq, delta=delta)
        fills = []
        if not plan.dkv_direct:
            t["dkv_latent_acc"] = acc = _alloc((S, D_LATENT), torch.float32, device)
            fills.append(acc)
        if plan.key_passes > 1:
            rows = plan.pass_rows
            t["dq_partial"] = _alloc(
                (rows, plan.dq_partial_bytes_per_token // 4), torch.float32, device
            )
            t["key_scratch"] = _alloc((rows, plan.topk), torch.int32, device)
            t["pass_counts"] = _alloc((rows,), torch.int32, device)
        dkv = None
        if not plan.accumulate_dkv:
            # the fresh natural dkv: zero-filled when the main stage adds into it (direct), written densely by
            # the cast otherwise
            t["dkv"] = dkv = _alloc((S, D_LATENT), torch.float32, device)
            if plan.dkv_direct:
                fills.append(dkv)
        if plan.sink:
            # the sink gradient (written whole by the stage), its per-chunk partials and the completion counter,
            # which starts at zero
            t["dsink"] = _alloc((NUM_HEADS,), torch.float32, device)
            t["dsink_partial"] = _alloc(
                (nope_dsink_partial_rows(T), NUM_HEADS), torch.float32, device
            )
            t["dsink_ticket"] = ticket = _alloc((1,), torch.int32, device)
            fills.append(ticket)
        values = _bound_values_nope(plan, t)
        for buffer in fills:
            buffer.zero_()
        self._launch_stages(values, order[1:])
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
    q_latent, kv_latent, indices, topk_length, sink=None, *, with_o_lo: bool
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``(out, lse, o_lo)`` of a NoPE call without query rows: validated, empty, neither bound nor launched (``o_lo``
    ``None`` under ``with_o_lo=False``)."""
    validate_dsa_nope_inputs(
        q_latent, kv_latent, indices, topk_length, allow_empty_queries=True
    )
    _check_empty_call_sink(sink, q_latent)
    device = q_latent.device
    out = _alloc((0, NUM_HEADS, D_LATENT), torch.bfloat16, device)
    lse = _alloc((0, NUM_HEADS), torch.float32, device)
    if not with_o_lo:
        return out, lse, None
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
    sink: Optional[torch.Tensor] = None,
    with_o_lo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """NoPE forward pass: ``(out, lse, o_lo)``; ``(out, lse, None)`` with ``with_o_lo=False``.

    ``q_latent`` BF16 ``[T, 64, 512]``, ``kv_latent`` BF16 ``[S, 512]`` or ``[S, 1, 512]`` (the shared latent,
    K = V), ``indices`` int32 ``[T, K_slots]`` global key rows (any ``K_slots >= 1``; ``-1`` / ``>= S`` invalid).
    ``softmax_scale`` defaults to 1/16.  A fully masked row gives ``out = 0`` and ``lse = -inf``.  Allocates the
    outputs and launches over the remembered plan of the input geometry; a call without query rows returns empty
    outputs without launching.  ``topk_length`` / ``derive_topk_length`` as in :func:`forward`.  ``sink``: an
    optional trainable per-head sink, FP32 ``[64]`` on the device of ``q_latent`` (:func:`_check_sink`; on
    ``sm_107a`` the sink build's scanner-warp build serves the call), added unscaled to every row's softmax denominator as ``exp(sink[h])`` with no value: ``lse``
    includes it, ``out`` / ``o_lo`` come from the sink-aware FP32 sum, and a fully masked row gives ``out = 0`` and
    ``lse = sink[h]`` (``-inf`` for a ``-inf`` sink).

    ``with_o_lo`` (``bool``, default ``True``): with ``True`` the forward also writes ``o_lo``, the BF16 rounding
    residual of ``out``, and the backward forms ``delta = rowsum(dout * (out + o_lo))`` in FP32.  With ``False`` the
    forward neither computes nor stores ``o_lo`` (64 KiB less written and saved per query token) and returns
    ``None`` in its slot, and the backward forms ``delta = rowsum(dout * out)`` from the BF16 ``out``.  ``out`` and
    ``lse`` have the same accuracy in both modes.  Any value other than a ``bool`` raises ``ValueError``.
    """
    _check_with_o_lo(with_o_lo)
    outputs, launch = _prepare_forward_nope(
        q_latent,
        _kv_latent_rows(kv_latent),
        indices,
        topk_length,
        softmax_scale,
        derive_topk_length,
        sink,
        with_o_lo=with_o_lo,
    )
    launch()
    return outputs


def _no_launch() -> None:
    """The launch of a call without query rows: nothing."""


def _prepare_forward_nope(
    q_latent,
    kv_latent,
    indices,
    topk_length,
    softmax_scale,
    derive_topk_length,
    sink=None,
    *,
    with_o_lo: bool,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], Callable[[], None]
]:
    """:func:`forward_nope` before its launch: ``((out, lse, o_lo), launch)`` with the outputs allocated and the
    launch values bound (:meth:`_NopeBinding.prepared_forward`); ``launch()`` issues the forward stage (the sink
    build with a ``sink``; its ``with_o_lo=False`` twin under ``with_o_lo=False``, ``o_lo`` then ``None``)."""
    if derive_topk_length and topk_length is None:
        raise ValueError(
            "derive_topk_length=True needs a topk_length [T] int32 tensor for the forward to fill"
        )
    if _no_query_rows(q_latent):
        return (
            _empty_forward_nope(
                q_latent, kv_latent, indices, topk_length, sink, with_o_lo=with_o_lo
            ),
            _no_launch,
        )
    scale = NOPE_SOFTMAX_SCALE if softmax_scale is None else float(softmax_scale)
    key = forward_binding_key_nope(
        q_latent,
        kv_latent,
        indices,
        topk_length,
        scale,
        derive_topk_length,
        sink,
        with_o_lo=with_o_lo,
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
            with_o_lo=with_o_lo,
        ),
        _NopeBinding,
    )
    return binding.prepared_forward(
        q_latent, kv_latent, indices, topk_length, sink=sink
    )


def backward_nope(
    q_latent: torch.Tensor,
    kv_latent: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    o_lo: Optional[torch.Tensor],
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
    sink: Optional[torch.Tensor] = None,
    with_o_lo: bool = True,
) -> tuple[Optional[torch.Tensor], ...]:
    """NoPE backward pass from the saved forward outputs: ``(dq, dkv)``, or ``(dq, dkv, dsink)`` with a ``sink``.

    ``dq`` is BF16 ``[T, 64, 512]`` (written once per row).  ``dkv`` is
    the combined gradient of the shared latent, ``dK + dV``, natural layout, FP32 ``[S, 512]``, accumulated in
    FP32 by the kernels' atomics (the summation order is not fixed):

    * fresh (default, ``dkv_acc=None``): a new buffer filled by this call;
    * accumulate (``dkv_acc`` FP32 ``[S_dst, >= 512]``, row stride a multiple of 4 and ``>= 512``, 16-byte base;
      optional int32 ``[S]`` ``dkv_dst_map`` with the destination row of every key row, identity by default,
      repeated rows sum): ``+=`` into columns ``0:512`` of the caller's rows, in FP32, and ``dkv`` is ``None``.
      The caller owns the zeroing; chunked backward passes of one row add their FP32 contributions into one FP32
      buffer (no BF16 cast in between).

    ``dout`` may be a head-major view (strides ``[512, T * 512, 1]``) or any strided ``[T, 64, 512]`` view the
    layout rules admit: it is read in place (no host copy; the delta stage takes its token / head strides).
    ``key_passes`` / ``num_segments`` as in :func:`backward` (the NoPE record's policy plans one pass; an explicit
    ``key_passes`` forces the pass form); ``dkv_direct`` (default ``None`` = the record's rule of the device's
    architecture, the natural-layout main stage adding straight into the FP32 buffer -- fresh or ``dkv_acc`` alike
    -- whenever the row has at least one key per query and, on ``sm_107a``, a main-stage work below the rule's bound
    or more keys than its cap (see :func:`_plan_nope_direct`); ``True`` / ``False`` = force / disable it) and
    ``check_dst_map`` as in :func:`prepare_dsa_nope_train`.
    ``sink``: the FP32 ``[64]`` sink the forward (:func:`forward_nope`) ran with, whose ``lse`` includes it; the main
    stages read that ``lse`` unchanged, and the sink-gradient stage runs once over all ``T`` rows right after the
    delta stage and returns ``dsink [64] = -sum_t exp(sink - lse[t]) * delta[t]`` in FP32 (``delta = <dout, out +
    o_lo>``, ``<dout, out>`` under ``with_o_lo=False``): a fixed chunk partition of the rows and one fixed-order sum,
    so ``dsink`` does not depend on the SM count
    or the grid.  A row without a valid slot and a ``-inf`` sink head contribute exactly 0.
    A call without query rows returns an empty ``dq`` and a zero ``dkv`` (``None`` with ``dkv_acc``), plus a zero
    ``dsink`` with a ``sink``, without launching.

    ``with_o_lo`` is the forward's (see :func:`forward_nope`): ``o_lo`` is the tensor that forward returned with
    ``True`` (default) and ``None`` with ``False``, whose delta stage reads ``out`` alone.  A mismatch raises
    ``ValueError`` before any other check, plan or launch (as in :func:`backward`).
    """
    _check_with_o_lo(with_o_lo)
    _check_o_lo_mode(q_latent, o_lo, with_o_lo)
    kv_latent = _kv_latent_rows(kv_latent)
    if dkv_dst_map is not None and dkv_acc is None:
        raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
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
        key_passes,
        num_segments,
        dkv_acc,
        dkv_dst_map,
        dkv_direct,
        sink,
        with_o_lo=with_o_lo,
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
            sink=sink,
            with_o_lo=with_o_lo,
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


class CakeDSASparseAttentionNondetNopeFunction(torch.autograd.Function):
    """Autograd wrapper of the NoPE program: saves every tensor the backward reads and settles the rest of it at
    forward time (:class:`_NopeBackwardPrep`).

    Fourteen forward inputs ``(q_latent, kv_latent, indices, topk_length, softmax_scale, key_passes, dkv_acc,
    dkv_dst_map, num_segments, derive_topk_length, dkv_direct, check_dst_map, sink, with_o_lo)`` -- ``sink`` and
    ``with_o_lo`` (default ``True``, see :func:`forward_nope`) last and optional, so a twelve- or thirteen-argument
    ``apply`` stays valid; returns ``(out, lse)``.  With
    ``derive_topk_length`` (the public entry's call without caller lengths; ``topk_length`` is then ``None``) the
    route follows the table size (:func:`nope_flat_index_mode`): below :data:`NOPE_CONVERT_SLOT_LIMIT` slots one
    launch of the forward over the caller's rows as given, deriving each row's length (the last valid slot + 1)
    into a fresh ``[T]`` vector, and the backward reads the caller's ``indices`` tensor with that vector -- the
    rows are then a saved tensor, so autograd rejects an in-place edit of ``indices`` between the forward and the
    backward (the stage route saves a fresh buffer and does not); at or above the limit the forward compacts the
    rows through the index-preparation stage's flat mode (:func:`_flat_forward_nope`) and the backward reads the
    compacted rows and their counts.  Otherwise the caller's rows and lengths reach both kernels as given
    (:func:`forward_nope`).  The backward returns ``(dq, dkv)`` for ``q_latent`` / ``kv_latent``
    (``dkv`` is ``None`` when it went into ``dkv_acc``), ``dsink`` for a ``sink`` (FP32 ``[64]``: the forward runs
    the sink build and the backward the sink-gradient stage, see :func:`backward_nope`) and no gradient for the
    other inputs.  The FP32
    ``dkv`` of :func:`backward_nope` reaches a BF16 ``kv_latent`` leaf as BF16: the autograd engine casts a
    gradient to the leaf's dtype.  The FP32 contract
    therefore holds through ``dkv_acc`` -- a tensor (validated before the forward's launch; ``check_dst_map=True``
    synchronizes there) or a zero-argument callable producing the accumulator, or an ``(accumulator,
    dkv_dst_map)`` pair, at backward time (:data:`DkvAccSource`; validated then) -- the eager :func:`backward_nope`
    and the prepared runner.  Seven tensors are saved in a fixed order (``q_latent, kv_latent, out, lse, o_lo,
    indices, topk_length`` -- a zero-size placeholder when the lengths are absent, and in the ``o_lo`` slot under
    ``with_o_lo=False``), and an eighth, the caller's
    ``sink``, for a call with a sink (a reference to the caller's 256-byte parameter: the only retained state a sink
    adds): under non-reentrant activation checkpointing they are released after the forward and recomputed, and the
    ``ctx`` keeps nothing else of size; a tensor ``dkv_acc`` / ``dkv_dst_map`` is caller-owned and stays on the node
    (the prep).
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
        with_o_lo=True,
    ):
        _check_with_o_lo(with_o_lo)
        num_rows = int(q_latent.shape[0])
        # every route allocates and binds first, then validates the accumulator arguments and launches (``issue``),
        # so an invalid argument launches nothing; the backward's settlement follows the launch and overlaps the
        # forward kernel
        if derive_topk_length and topk_length is None and num_rows > 0:
            small = (
                indices.dim() == 2
                and nope_flat_index_mode(num_rows, int(indices.shape[1])) == "mask"
            )
            if small:
                # the small-table route: one launch over the caller's rows as given; the forward derives each
                # row's length (last valid slot + 1) into the fresh vector the backward reads with those rows
                topk_length = _alloc((num_rows,), torch.int32, q_latent.device)
                (out, lse, o_lo), issue = _prepare_forward_nope(
                    q_latent,
                    kv_latent,
                    indices,
                    topk_length,
                    softmax_scale,
                    True,
                    sink,
                    with_o_lo=with_o_lo,
                )
            else:
                (out, lse, o_lo, indices, topk_length), issue = (
                    _prepare_flat_forward_nope(
                        q_latent,
                        kv_latent,
                        indices,
                        softmax_scale,
                        sink,
                        with_o_lo=with_o_lo,
                    )
                )
        else:
            (out, lse, o_lo), issue = _prepare_forward_nope(
                q_latent,
                kv_latent,
                indices,
                topk_length,
                softmax_scale,
                derive_topk_length,
                sink,
                with_o_lo=with_o_lo,
            )
        prep = _NopeBackwardPrep(
            kv_latent,
            softmax_scale,
            key_passes,
            num_segments,
            dkv_acc,
            dkv_dst_map,
            dkv_direct,
            check_dst_map,
            with_o_lo=with_o_lo,
        )
        issue()
        ctx.set_materialize_grads(False)
        ctx.nope_prep = prep
        prep.settle(
            ctx, q_latent, kv_latent, indices, out, o_lo, lse, topk_length, sink
        )
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse=None):
        # one gradient per input ``apply`` received: twelve, thirteen with the trailing ``sink`` argument, fourteen
        # with ``with_o_lo`` after it (``dsink`` in the ``sink`` slot, ``None`` in the flag's)
        inputs = len(ctx.needs_input_grad)
        if dlse is not None:
            raise NotImplementedError(
                "gradients through lse are not supported; only out is differentiable"
            )
        if dout is None:  # out unused downstream
            return (None,) * inputs
        grads = _nope_backward_from_ctx(ctx, dout)
        dsink = grads[2] if len(grads) > 2 else None
        return (
            grads[:2]
            + (None,) * 10
            + ((dsink,) + (None,) * (inputs - 13) if inputs > 12 else ())
        )


class _NopeBackwardPrep:
    """What the NoPE autograd wrappers settle at forward time for their backward, in two steps around the forward's
    launch.  ``with_o_lo`` is the call's mode: it tags the backward's key and prediction (:func:`_key_tag`), plans the
    ``with_o_lo=False`` delta and, under ``False``, the saved ``o_lo`` slot is the zero-size placeholder the backward
    reads as ``None``.

    The constructor runs before the launch and validates the accumulator arguments, so an invalid one launches
    nothing: a tensor ``dkv_acc`` (:func:`_check_dkv_acc`; ``check_dst_map`` synchronizes here) is kept with its
    pointer operand and ``dkv_dst_map`` in ``operands`` -- caller-owned, outside the saved list -- and a
    zero-argument callable is kept as the source a deferred accumulator comes from, resolved and validated in the
    backward (:data:`DkvAccSource`).  It also makes the key's conversions of the options (``int(key_passes)``
    included), so a value they refuse launches nothing either.  :meth:`settle` runs after the launch, while the
    forward kernel runs, and cannot raise: it stores the backward's binding key without ``dout`` (``key_head``, then
    ``key_tail``: the rest of the key, the accumulator's geometry included, whenever the accumulator is known at
    forward time -- none, or a tensor; ``None`` for a callable, whose result is keyed in the backward), the presence
    flag of the lengths and whether the call has query rows, saves the tensors, and looks up the backward's predicted
    binding.

    The prediction (:meth:`_BindingCache.predict`) is the binding the last backward with the same key without
    ``dout`` ran, with that ``dout``'s geometry, the one part of the key the forward cannot know.  A backward whose
    ``dout`` has that geometry runs it with no key completion and no cache lookup: its full key is the one the
    binding is cached under, so it is the binding :func:`_binding` would return.  Any other backward completes the
    key, looks it up and remembers its binding for the next forward (:meth:`_BindingCache.remember`) and for a
    later backward through the same node.  A :meth:`_BindingCache.clear` after the prediction was read
    (``generation``) sends the backward to the lookup too, as if no prediction had been read.  Only calls with lengths
    and query rows and without a callable accumulator predict -- their bindings own no ``topk_length`` vector and
    their key without ``dout`` is complete at forward time -- and only when ``q_latent`` or ``kv_latent`` requires a
    gradient (``ctx.needs_input_grad``).

    The plan bakes the index rows' stride and start offset, so the backward keys by the saved tensors instead, and
    neither runs nor remembers a prediction, when the saved rows' geometry differs from the forward's (a saved-tensor
    hook such as ``save_on_cpu`` hands a column slice or an offset view back contiguous at offset 0).  The prep holds
    no produced tensor: the saved outputs, the index rows, ``o_lo`` and the lengths go through
    ``ctx.save_for_backward`` in one fixed order (seven tensors; PyTorch packs them once the forward returns), so
    that under activation checkpointing nothing of size outlives the forward, and a predicted binding holds its plan
    alone."""

    __slots__ = (
        "softmax_scale",
        "key_passes",
        "num_segments",
        "dkv_direct",
        "check_dst_map",
        "has_topk_length",
        "has_rows",
        "has_sink",
        "sink_key",
        "dkv_acc",
        "dkv_dst_map",
        "dkv_acc_source",
        "operands",
        "key_head",
        "key_mid",
        "key_tail",
        "prediction_key",
        "predicted",
        "generation",
        "with_o_lo",
    )

    def __init__(
        self,
        kv_latent,
        softmax_scale,
        key_passes,
        num_segments,
        dkv_acc,
        dkv_dst_map,
        dkv_direct,
        check_dst_map,
        *,
        with_o_lo: bool,
    ):
        if dkv_dst_map is not None and dkv_acc is None:
            raise ValueError("dkv_dst_map is only meaningful together with dkv_acc")
        self.with_o_lo = bool(with_o_lo)
        self.softmax_scale = float(softmax_scale)
        self.key_passes, self.num_segments = key_passes, int(num_segments)
        if key_passes is not None:
            # the backward key's conversion (:func:`backward_binding_key_nope`), made here so that a value it
            # refuses raises before the launch; ``key_passes`` itself is kept as given for the plan to check
            int(key_passes)
        self.dkv_direct, self.check_dst_map = dkv_direct, bool(check_dst_map)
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
        self.prediction_key: Optional[tuple] = None
        self.predicted: Optional[tuple[tuple, _NopeBinding]] = None

    def settle(
        self, ctx, q_latent, kv_latent, indices, out, o_lo, lse, topk_length, sink=None
    ):
        """The settlement after the forward's launch (see the class): the backward's key without ``dout``, the
        presence flags, the saved tensors (the caller's ``sink`` eighth, when given) and the predicted binding."""
        acc_tensor = self.dkv_acc
        self.has_topk_length = topk_length is not None
        self.has_rows = not _no_query_rows(q_latent)
        self.has_sink = sink is not None
        self.sink_key = _geometry(sink)
        # the backward key with dout's slot (index 7) left open, completed per backward call; the accumulator's
        # geometry (indices 12, 13) is part of ``key_tail`` unless a callable produces the accumulator
        key = backward_binding_key_nope(
            q_latent,
            kv_latent,
            indices,
            out,
            o_lo,
            lse,
            None,
            topk_length,
            self.softmax_scale,
            self.key_passes,
            self.num_segments,
            acc_tensor,
            self.dkv_dst_map if acc_tensor is not None else None,
            self.dkv_direct,
            sink,
            with_o_lo=self.with_o_lo,
        )
        self.key_head, self.key_mid = key[:7], key[8:12]
        self.key_tail = key[8:] if self.dkv_acc_source is None else None
        ctx.save_for_backward(
            q_latent,
            kv_latent,
            out,
            lse,
            _saved_optional(o_lo, out),
            indices,
            _saved_optional(topk_length, indices),
            *((sink,) if sink is not None else ()),
        )
        if self.key_tail is not None and self.has_topk_length and self.has_rows:
            self.prediction_key = (_NOPE_BWD_PREDICTION, self.key_head, self.key_tail)
            if any(ctx.needs_input_grad[:2]):
                # the cache's generation (:attr:`_BindingCache.generation`) before the read: a clear since then,
                # however it interleaves with the read, retires ``predicted``
                self.generation = BINDING_CACHE.generation
                self.predicted = BINDING_CACHE.predict(self.prediction_key)

    def backward(self, saved, dout) -> tuple[Optional[torch.Tensor], ...]:
        q_latent, kv_latent, out, lse, o_lo, indices, topk_length = saved[:7]
        if not self.with_o_lo:
            # the saved slot is the zero-size placeholder (the forward wrote no o_lo): no key, plan or bind below
            # may see it
            o_lo = None
        sink = saved[7] if self.has_sink else None
        if not self.has_topk_length:
            topk_length = None
        key_head, key_mid, key_tail = self.key_head, self.key_mid, self.key_tail
        prediction_key = self.prediction_key
        if _geometry(indices) != key_head[3]:
            # a saved-tensor hook (``save_on_cpu``, an activation offloader) gave the rows back in another layout --
            # a column slice or an offset view comes back contiguous at offset 0 -- and the plan bakes the rows'
            # stride and start offset: the key is that of the tensors this backward reads, and the prediction (keyed
            # by the forward's rows) is neither run nor remembered
            key = backward_binding_key_nope(
                q_latent,
                kv_latent,
                indices,
                out,
                o_lo,
                lse,
                None,
                topk_length,
                self.softmax_scale,
                self.key_passes,
                self.num_segments,
                with_o_lo=self.with_o_lo,
            )
            key_head, key_mid = key[:7], key[8:12]
            if key_tail is not None:
                key_tail = key_mid + key_tail[4:]
            prediction_key = None
        if key_tail is not None:
            # no accumulator, or the tensor one: validated, bound and keyed at forward time
            dkv_acc, dst_map = self.dkv_acc, self.dkv_dst_map
        else:
            dkv_acc, dst_map = _resolve_dkv_acc(self.dkv_acc_source, self.dkv_dst_map)
            key_tail = key_mid + (
                _geometry(dkv_acc),
                _geometry(dst_map),
                self.dkv_direct,
                self.sink_key,
            )
        if not self.has_rows:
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
                key_passes=self.key_passes,
                dkv_acc=dkv_acc,
                dkv_dst_map=dst_map,
                num_segments=self.num_segments,
                dkv_direct=self.dkv_direct,
                sink=sink,
                with_o_lo=self.with_o_lo,
            )
        dout_geometry = _geometry(dout)
        predicted = self.predicted if prediction_key is not None else None
        if (
            predicted is not None
            and predicted[0] == dout_geometry
            and self.generation == BINDING_CACHE.generation
        ):
            binding = predicted[1]
        else:
            generation = BINDING_CACHE.generation
            key = key_head + (dout_geometry,) + key_tail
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
                    dkv_direct=self.dkv_direct,
                    sink=sink,
                    with_o_lo=self.with_o_lo,
                ),
                _NopeBinding,
            )
            if prediction_key is not None:
                BINDING_CACHE.remember(prediction_key, dout_geometry, key, binding)
                self.predicted, self.generation = (dout_geometry, binding), generation
        inert_f32, inert_bf16 = _inert_placeholders(q_latent.device)
        operands = dict(
            q_latent=q_latent,
            kv_latent=kv_latent,
            indices=indices,
            out=out,
            lse=lse,
            o_lo=_o_lo_operand(binding.plan, o_lo, q_latent.device),
            topk_length=topk_length if topk_length is not None else binding.topk_length,
            inert_f32=inert_f32,
            inert_bf16=inert_bf16,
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
        return binding.launch_backward(operands, dout)


def _nope_backward_from_ctx(ctx, dout) -> tuple[Optional[torch.Tensor], ...]:
    """``(dq, dkv)`` -- ``(dq, dkv, dsink)`` for a call with a sink -- of the NoPE autograd wrappers: the backward the
    forward settled (:class:`_NopeBackwardPrep`) over the saved tensors."""
    return ctx.nope_prep.backward(ctx.saved_tensors, dout)


def cake_dsa_sparse_attention_nondet_nope(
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
    with_o_lo: bool = True,
):
    """Autograd entry of the flat NoPE form (see :mod:`cake_pplx.cake_dsa_sparse_attention_nondet_train`).

    ``kv_latent`` is ``[S, 512]`` or its one-head form ``[S, 1, 512]`` (squeezed here; the gradient reaches the
    leaf through the view).  ``softmax_scale`` defaults to 1/16.  Without ``dkv_acc`` the ``kv_latent`` gradient
    of the autograd call is the FP32 ``dkv`` of :func:`backward_nope` cast by the autograd engine to the leaf's
    dtype (BF16 for a BF16 leaf); with ``dkv_acc`` the FP32 ``dK + dV`` is accumulated into it and the
    ``kv_latent`` gradient is ``None``.  ``dkv_acc`` is a tensor or a zero-argument callable producing it (or an
    ``(accumulator, dkv_dst_map)`` pair) at backward time (:data:`DkvAccSource`), so the accumulator need not exist
    at forward time; every tensor this call produces for the backward is saved through ``ctx.save_for_backward``
    (a tensor ``dkv_acc`` stays caller-owned on the node) and a checkpointed forward retains nothing of this call.
    ``key_passes``, ``dkv_dst_map``, ``num_segments``, ``dkv_direct`` and
    ``check_dst_map`` as in :func:`cake_dsa_sparse_attention_nondet`.  Without ``topk_length`` the route follows the table
    size (:func:`nope_flat_index_mode`).  Below :data:`NOPE_CONVERT_SLOT_LIMIT` slots the forward kernel alone
    reads the index rows (any row stride) as given and derives each row's length -- the last valid slot + 1 --
    while it runs, into a ``[T]`` vector the backward reads with the caller's rows: one launch, a ``-1`` anywhere
    stays a masked slot at its position, and the caller's ``indices`` tensor is a saved tensor until the backward
    (autograd rejects an in-place edit of it in between).  At or above the limit the rows are compacted on device
    in one launch of the index-preparation stage right before the forward kernel: each row's valid keys (``0 <=
    idx < S``) first in ascending slot order, then ``-1``, with the valid count as the row's length -- into a fresh
    ``[T, K_slots]`` buffer and a ``[T]`` vector that the backward reads, so rows with ``-1`` holes cost their
    valid slots in both kernels and the caller's tensor is left untouched.  Hole-free rows give the same bytes on
    either route.  With ``topk_length`` the rows and lengths reach the kernels as given (slots ``>=
    topk_length[t]`` invalid; work up to the last valid slot): callers with holes and lengths compact first with
    :func:`nope_compact_indices`.  ``sink``: an optional trainable per-head sink, FP32 ``[64]`` (see
    :func:`forward_nope`): the forward runs the sink build on either route, ``lse`` includes the sink, and the
    backward returns ``dsink`` as the gradient of ``sink`` (summed over all rows of the call).  ``with_o_lo`` as in
    :func:`forward_nope` (``False``: no ``o_lo`` is computed, stored or saved; ``delta``, and ``dsink`` with it, from
    ``out`` alone).
    """
    _check_with_o_lo(with_o_lo)
    kv_latent = _kv_latent_rows(kv_latent)
    if softmax_scale is None:
        softmax_scale = NOPE_SOFTMAX_SCALE
    # without caller lengths the Function derives them (derive_topk_length): in-kernel below the slot limit, as
    # the counts of the flat stage at or above it
    derive = topk_length is None and q_latent.shape[0] > 0
    out, lse = CakeDSASparseAttentionNondetNopeFunction.apply(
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
        sink,
        # the flag only under with_o_lo=False: a default call keeps its thirteen inputs
        *(() if with_o_lo else (False,)),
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
    contiguous by construction (the FFI boundary takes contiguous tensors)."""
    span, offset, stride = _index_storage_span(indices)
    view = indices.as_strided((span,), (1,), indices.storage_offset() - offset)
    return view, offset, stride


def _index_storage_span(indices: torch.Tensor) -> tuple[int, int, int]:
    """``(span, element offset, row stride)`` of the flat view :func:`_index_storage_alias` builds: functions of the
    index tensor's :func:`_geometry` alone."""
    num_rows, topk = (int(d) for d in indices.shape)
    stride = int(indices.stride(0)) if num_rows > 1 else topk
    offset = indices.storage_offset() % POINTER_GRANULE
    return offset + (num_rows - 1) * stride + topk, offset, stride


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
    """Structure of the packed entry's index operands: int32 ``[T, K_slots]`` rows (``T == num_rows`` when given)
    and contiguous int32 ``[num_docs + 1]`` prefix sums of one length."""
    if (
        gather_kv_indices.ndim != 2
        or gather_kv_indices.dtype != torch.int32
        or (num_rows is not None and int(gather_kv_indices.shape[0]) != num_rows)
    ):
        raise ValueError("gather_kv_indices must be an int32 [T, topk] tensor")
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


@dataclass(frozen=True)
class _IndexPrepStage:
    """One index-preparation stage call less its tensors: the resolved stage entry, every launch value that follows
    from the index rows' geometry and the mode (:func:`_index_prep_stage`), and the span and element offset of the
    rows' flat alias (:func:`_index_storage_span`).  It holds no tensor; :meth:`values` binds the tensors of one
    call and, in document mode, the document count and its bisection steps, which follow from the prefix sums'
    length and so may change from call to call."""

    entry: _StageEntry
    constants: dict[str, int] = field(repr=False)
    span: int
    offset: int

    def values(
        self,
        gather_kv_indices: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        out: torch.Tensor,
        topk_length: torch.Tensor,
        length_in: Optional[torch.Tensor],
        *,
        in_place: bool = False,
    ) -> dict[str, Any]:
        """The launch values over one call's tensors: the flat alias of ``gather_kv_indices`` (of the geometry the
        stage was resolved for), the prefix sums, the outputs and the cut (``topk_length`` as the never-read
        placeholder without one); in document mode also ``num_docs`` and ``search_iters`` from the prefix sums'
        length.  ``in_place`` (rows of row stride ``K_slots`` at a vector-aligned start,
        :attr:`_RopeVarlenBinding.rows_in_place`): ``gather_kv_indices`` itself, at the alias's pointer with the
        same ``idx_stride`` and ``indices_offset`` (the stage's binding checks no shape)."""
        values: dict[str, Any] = dict(self.constants)
        if self.constants["has_docs"]:
            num_docs = int(cu_seqlens_q.numel()) - 1
            values.update(
                num_docs=num_docs, search_iters=index_prep_search_iters(num_docs)
            )
        values.update(
            indices=gather_kv_indices
            if in_place
            else gather_kv_indices.as_strided(
                (self.span,), (1,), gather_kv_indices.storage_offset() - self.offset
            ),
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            out=out,
            topk_length=topk_length,
            length_in=length_in if length_in is not None else topk_length,
        )
        return values


def _index_prep_stage(
    arch: str,
    gather_kv_indices: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    *,
    causal: bool,
    compact: bool,
    has_length_in: bool,
    flat: bool = False,
    num_kv: Optional[int] = None,
) -> _IndexPrepStage:
    """The :class:`_IndexPrepStage` of :func:`_index_prep_launch`'s call over rows of ``gather_kv_indices``'s
    geometry, in its mode (document mode checks that both prefix sums are given and leaves the document count to
    :meth:`_IndexPrepStage.values`; flat mode needs ``num_kv``)."""
    num_rows, topk = (int(d) for d in gather_kv_indices.shape)
    span, offset, stride = _index_storage_span(gather_kv_indices)
    for name, value in (
        ("T", num_rows),
        ("K_slots", topk),
        ("the index row stride", stride),
    ):
        _check_int32(name, value)
    if has_length_in and not compact:
        raise ValueError("length_in is a cut before compaction: it needs compact=True")
    if flat:
        if num_kv is None:
            raise ValueError("the flat index-preparation mode needs num_kv")
        # one document, one bisection step; document mode binds both per call
        docs, causal_flag = dict(num_docs=1, search_iters=1), 0
        has_docs, flat_bound = 0, _check_int32("S", int(num_kv)) - 1
    else:
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise ValueError(
                "the document index-preparation mode needs both prefix sums"
            )
        docs, causal_flag = {}, int(bool(causal))
        has_docs, flat_bound = 1, 0
    constants = dict(
        num_rows=num_rows,
        topk=topk,
        idx_stride=stride,
        indices_offset=offset,
        **docs,
        causal=causal_flag,
        has_docs=has_docs,
        flat_bound=flat_bound,
        write_out=1,
        compact=int(bool(compact)),
        has_length_in=int(bool(has_length_in)),
    )
    # the grid is the stage's own rule (one CTA per four rows), given explicitly
    entry = _stage_entry(
        NOPE_INDEX_PREP_STAGE,
        arch,
        dict(num_queries=num_rows, num_kv=0, topk=topk),
        cake_jit.NOPE_PROGRAM,
        index_prep_grid(num_rows),
    )
    return _IndexPrepStage(entry, constants, span, offset)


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
    """The bound launch (not yet issued; its operands are torch tensors, so it needs no FFI stream context) of one
    index-preparation stage call over the index rows ``gather_kv_indices`` (int32 ``[T, K_slots]``, ``T >= 1``,
    any row stride, on a device the stage serves): the global key rows (invalid slots ``-1``) go to the caller's
    contiguous int32 ``out [T, K_slots]``, the row lengths to the caller's int32 ``topk_length [T]``.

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
    stage = _index_prep_stage(
        arch,
        gather_kv_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        causal=causal,
        compact=compact,
        has_length_in=length_in is not None,
        flat=flat,
        num_kv=num_kv,
    )
    if flat:
        cu_seqlens_q = cu_seqlens_k = _inert_cu_seqlens(gather_kv_indices.device)
    entry = stage.entry
    values = stage.values(
        gather_kv_indices, cu_seqlens_q, cu_seqlens_k, out, topk_length, length_in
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
    """:func:`_index_prep_launch` issued now, on torch's current stream of the index rows' device."""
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
    *,
    with_o_lo: bool,
):
    """The packed forward over per-document index rows, ``(out, lse, o_lo, indices, lengths)`` (``o_lo`` ``None``
    under ``with_o_lo=False``, whose forward is the ``with_o_lo=False`` twin): the plan, the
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
    processed them) and ``lengths`` are what the backward reads on every route.  ``sink``: the forward of every route
    is the sink build (:func:`_plan_nope`), whose per-document conversion is the plain build's."""
    results, issue = _prepare_packed_forward_nope(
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
        with_o_lo=with_o_lo,
    )
    issue()
    return results


def _prepare_packed_forward_nope(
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
    *,
    with_o_lo: bool,
) -> tuple[tuple[Optional[torch.Tensor], ...], Callable[[], None]]:
    """:func:`_packed_forward_nope` before its first launch: ``((out, lse, o_lo, indices, lengths), issue)`` with
    every buffer allocated and every launch value bound; ``issue()`` issues the route's launches (the forward, or the
    index-preparation stage and the pre-bound forward back to back).  The autograd entry validates its accumulator
    arguments between the two calls and settles its backward after ``issue()``.  With a ``sink`` the binding key ends
    with its geometry and the forward of every route is the sink build."""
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
        q_latent,
        kv_latent,
        plan_indices,
        lengths,
        scale,
        derive,
        sink,
        with_o_lo=with_o_lo,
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
            with_o_lo=with_o_lo,
        ),
        _NopeBinding,
    )
    if extra is not None:  # the one-launch modes
        (out, lse, o_lo), launch = binding.prepared_forward(
            q_latent, kv_latent, plan_indices, lengths, extra, sink
        )
        return (out, lse, o_lo, indices, lengths), launch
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
    device_index = binding.plan.device_index

    def issue() -> None:
        with _ffi_stream_context(device_index):
            prep()
            for launch in launches:
                launch()

    return (out, lse, o_lo, indices, lengths), issue


def _flat_forward_nope(
    q_latent, kv_latent, indices, softmax_scale, sink=None, *, with_o_lo: bool
):
    """The flat autograd entry's forward without caller lengths, ``(out, lse, o_lo, indices_c, counts)``: the
    stage branch of :func:`_packed_forward_nope` in the stage's flat mode -- one launch compacts the caller's global
    rows (any row stride, read in place) stably into the fresh contiguous ``indices_c [T, K_slots]`` with the valid
    counts in ``counts [T]``, then the pre-bound forward follows over them with nothing in between; the backward
    reads the same two tensors.  Rows with ``-1`` holes therefore cost their valid slots in both kernels; valid-first
    rows are byte-identical to the input with ``counts`` = last valid slot + 1.  Both buffers are allocated before
    the first launch and nothing synchronizes with the device.  The forward plan is that of a kernel-level call over
    contiguous rows with lengths (``has_topk_length = 1, derive_length = 0``): the same geometry shares the binding,
    since neither the key nor the plan depends on tensor contents.  ``sink``: the forward is the sink build.
    ``with_o_lo=False``: the forward is the ``with_o_lo=False`` twin and ``o_lo`` is ``None``."""
    results, issue = _prepare_flat_forward_nope(
        q_latent, kv_latent, indices, softmax_scale, sink, with_o_lo=with_o_lo
    )
    issue()
    return results


def _prepare_flat_forward_nope(
    q_latent, kv_latent, indices, softmax_scale, sink=None, *, with_o_lo: bool
) -> tuple[tuple[Optional[torch.Tensor], ...], Callable[[], None]]:
    """:func:`_flat_forward_nope` before its first launch: ``((out, lse, o_lo, indices_c, counts), issue)``;
    ``issue()`` issues the stage launch and the pre-bound forward back to back."""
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
        q_latent, kv_latent, indices_c, counts, scale, False, sink, with_o_lo=with_o_lo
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
            with_o_lo=with_o_lo,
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
    device_index = binding.plan.device_index

    def issue() -> None:
        with _ffi_stream_context(device_index):
            prep()
            for launch in launches:
                launch()

    return (out, lse, o_lo, indices_c, counts), issue


class CakeDSASparseAttentionNondetNopeVarlenFunction(torch.autograd.Function):
    """Autograd wrapper of the packed NoPE form with on-device index preparation.

    Seventeen forward inputs ``(q_latent, kv_latent, gather_kv_indices, cu_seqlens_q, cu_seqlens_k, causal,
    topk_length, softmax_scale, key_passes, dkv_acc, dkv_dst_map, num_segments, dkv_direct, check_dst_map,
    mode, sink, with_o_lo)`` -- ``sink`` and ``with_o_lo`` (default ``True``, see :func:`forward_nope`) last and
    optional, so a fifteen- or sixteen-argument ``apply`` stays valid; returns ``(out, lse)``.
    The forward turns the per-document rows into global key rows on device --
    ``mode == "mask"`` (below :data:`NOPE_CONVERT_SLOT_LIMIT` slots without caller lengths): the forward kernel
    alone, in one launch, writes the position-preserving global rows (the global key or ``-1`` at the slot it
    came from) to a fresh ``indices [T, K_slots]`` and the last valid slot + 1 to the lengths; ``mode ==
    "index_prep"``: one launch of the index-preparation stage into the fresh ``indices`` and the row lengths,
    every row stably compacted (valid keys first, then ``-1``; the length is the valid count) after the position
    cut of a caller ``topk_length``, then the forward kernel with no host work in between; ``mode == "kernel"``
    (explicit only): the forward kernel writes the same compacted rows and counts as the stage itself.  On every
    route the plan lookup, the output allocation, the forward's launch values and the accumulator checks precede
    the first launch, the backward's settlement (:class:`_NopeBackwardPrep`) follows the last one, and nothing on
    the path synchronizes with the device.  The backward is that of
    :class:`CakeDSASparseAttentionNondetNopeFunction` over the saved global rows and lengths -- the rows in the order the
    forward processed them, so forward and backward see the same slots (the stage's rows and counts on the
    ``"index_prep"`` route, also with caller lengths): every produced
    operand of the backward goes through ``ctx.save_for_backward`` and a tensor ``dkv_acc`` stays caller-owned on
    the node, so a checkpointed forward retains nothing; ``dkv_acc`` may be a callable resolved at backward time
    (:data:`DkvAccSource`).  With a ``sink`` (FP32 ``[64]``) the forward of every route is the sink build, the
    caller's ``sink`` is saved as the eighth tensor, and the backward returns ``dsink`` (summed over all packed rows of
    the call) as its gradient, as in :class:`CakeDSASparseAttentionNondetNopeFunction`.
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
        with_o_lo=True,
    ):
        _check_with_o_lo(with_o_lo)
        # allocate and bind first, validate the accumulator arguments, launch (``issue``), then settle the
        # backward: an invalid argument launches nothing, and the settlement overlaps the forward kernel
        (out, lse, o_lo, indices, lengths), issue = _prepare_packed_forward_nope(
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
            with_o_lo=with_o_lo,
        )
        prep = _NopeBackwardPrep(
            kv_latent,
            softmax_scale,
            key_passes,
            num_segments,
            dkv_acc,
            dkv_dst_map,
            dkv_direct,
            check_dst_map,
            with_o_lo=with_o_lo,
        )
        issue()
        ctx.set_materialize_grads(False)
        ctx.nope_prep = prep
        prep.settle(ctx, q_latent, kv_latent, indices, out, o_lo, lse, lengths, sink)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse=None):
        # one gradient per input ``apply`` received: fifteen, sixteen with the trailing ``sink`` argument, seventeen
        # with ``with_o_lo`` after it (``dsink`` in the ``sink`` slot, ``None`` in the flag's)
        inputs = len(ctx.needs_input_grad)
        if dlse is not None:
            raise NotImplementedError(
                "gradients through lse are not supported; only out is differentiable"
            )
        if dout is None:  # out unused downstream
            return (None,) * inputs
        grads = _nope_backward_from_ctx(ctx, dout)
        dsink = grads[2] if len(grads) > 2 else None
        return (
            grads[:2]
            + (None,) * 13
            + ((dsink,) + (None,) * (inputs - 16) if inputs > 15 else ())
        )


def cake_dsa_sparse_attention_nondet_nope_varlen(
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
    with_o_lo: bool = True,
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
    accepted for signature parity and not used on the host.  The segment count ``len(cu_seqlens_k) - 1`` is passed
    on as ``num_segments``.  Every call checks the structure of the prefix sums (contiguous int32
    ``[num_docs + 1]`` of one length) and nothing on the path synchronizes with the device; ``check_cu_seqlens=True``
    also checks their values (:func:`validate_cu_seqlens`: start at 0, non-decreasing, ``cu_seqlens_q[-1] == T``,
    ``cu_seqlens_k[-1] == S``, ``seqlen_q <= seqlen_k`` per document) at the cost of one blocking device-to-host
    copy before any launch (skipped during CUDA-graph capture); the default leaves those invariants to the caller,
    as a violation is otherwise not detected on device.  ``sink``: an optional trainable per-head sink, FP32 ``[64]``,
    as in :func:`cake_dsa_sparse_attention_nondet_nope`: the forward of every route runs the sink build, a row whose
    every slot is invalid gives ``out = 0`` and ``lse = sink[h]``, and the backward returns ``dsink`` summed over all
    packed rows of the call.  Other arguments (``with_o_lo`` included, on every route) as in
    :func:`cake_dsa_sparse_attention_nondet_nope`.
    """
    _check_with_o_lo(with_o_lo)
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
        return cake_dsa_sparse_attention_nondet_nope(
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
            with_o_lo=with_o_lo,
        )
    mode = varlen_index_mode(gather_kv_indices, caller_lengths=topk_length is not None)
    # ``sink`` is the sixteenth input only when given or when the seventeenth, ``with_o_lo``, follows (under
    # with_o_lo=False only), so a default call without a sink keeps the fifteen-input signature
    out, lse = CakeDSASparseAttentionNondetNopeVarlenFunction.apply(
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
        *(((sink,) if sink is not None else ()) if with_o_lo else (sink, False)),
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
    with_o_lo: bool = True,
) -> tuple[
    torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor
]:
    """Kernel-level packed NoPE forward without autograd: the validation and the index route of
    :func:`cake_dsa_sparse_attention_nondet_nope_varlen` (:func:`nope_varlen_index_mode`), returning
    ``(out, lse, o_lo, indices, topk_length)`` -- the forward outputs plus the global key rows and row lengths the
    forward read: below :data:`NOPE_CONVERT_SLOT_LIMIT` slots without caller lengths the position-preserving rows
    (the global key or ``-1`` at the slot it came from) and the last valid slot + 1 per row, written by the
    forward itself; on the stage route the stably compacted rows (valid keys first, then ``-1``) and their valid
    counts, after the cut of a caller ``topk_length``; the pair the kernel-level backward consumes::

        dq, _ = backward_nope(q_latent, kv_latent, indices, out, o_lo, lse, dout, topk_length=topk_length,
                              softmax_scale=softmax_scale, dkv_acc=dkv_acc,
                              num_segments=cu_seqlens_k.numel() - 1, with_o_lo=with_o_lo)

    with ``dkv_acc`` an FP32 ``[S, 512]`` buffer the caller allocates and zero-fills (or ``dkv_acc=None`` for a fresh
    ``dkv``).  With a ``sink`` the forward of every route is the sink build; pass the same ``sink`` to
    :func:`backward_nope`, which then also returns ``dsink``.  ``with_o_lo`` as in :func:`forward_nope`: under
    ``with_o_lo=False`` the ``o_lo`` slot is ``None``; pass it and the same ``with_o_lo`` to :func:`backward_nope`.  A
    call without query rows returns empty outputs and the (empty) rows without launching."""
    _check_with_o_lo(with_o_lo)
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
            with_o_lo=with_o_lo,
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
        with_o_lo=with_o_lo,
    )
