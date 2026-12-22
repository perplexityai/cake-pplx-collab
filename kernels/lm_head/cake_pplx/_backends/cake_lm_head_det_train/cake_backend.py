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

Cake backend: chunked large-vocabulary LM-head projection + loss with a
memory-bounded backward for training on SM100 / SM103 / SM107.

Contract
--------
* ``X [T, H]`` BF16 hidden states (row-major; any leading stride ``ld_X >= H``
  whose byte pitch is a multiple of 16 -- otherwise a contiguous copy is made
  and reported), ``W [V, H]`` BF16 output weight (contiguous), ``labels [T]``
  int64 with ``-100`` = ignored.  ``V`` and ``H`` must be multiples of 256
  (the GEMM tiles; GLM-class geometry ``H = 6144``, ``V = 154880``).  ``T`` is
  arbitrary (irregular, not a multiple of the chunk); the token chunk ``C``
  (default 4096) bounds every vocabulary-sized intermediate.
* Precision boundary: BF16 GEMM output ``z = bf16(X @ W^T)``, promoted to FP32
  for max / log-sum-exp / loss arithmetic; ``dlogits`` BF16; ``dW`` accumulated
  in FP32 across chunks and cast ONCE at the output boundary (BF16 by default,
  FP32 on request); ``dX`` accumulated in FP32 and cast once to BF16.
* ``logp_t = z[t, y_t] - logsumexp_v z[t, v]`` for valid rows, 0 for ignored
  rows.  Cross-entropy: ``loss = -sum(logp[valid]) / loss_div`` with a
  caller-supplied positive ``loss_div`` (never a local token mean);
  ``d_t = -1 / loss_div`` on valid rows.  Policy: ``loss = -sum(w_t * min(
  exp(logp_t - infer_logp_t), 2))`` over valid rows (``w`` FP32 signed, already
  masked and normalized); ``d_t = -w_t * ratio_t`` when ``ratio_t <= 2`` and
  ``0`` when ``ratio_t > 2``.  ``dz[t, v] = d_t * (1[v = y_t] - softmax(z_t)_v)``;
  ignored rows: zero loss, zero gradient, ``logp = 0``.  ``dX = dz @ W``,
  ``dW = dz^T @ X`` chunk by chunk.  ``dX`` also folds each row's FP32 label
  residual ``r_t = s_t - f32(bf16(s_t))`` (``s_t`` the label column's FP32
  gradient, ``bf16(s_t)`` the value ``dz`` holds; 0 on ignored rows, labels at
  or beyond ``V`` and a non-finite ``bf16(s_t)``): the row-gradient producers
  store it into ``rlab`` and the slab sum, the last FP32 write of every chunk's
  dX rows, adds ``r_t * W[y_t]`` with one ``fma`` per element
  (:func:`_with_rlab_zero`, :func:`_dx_keys`).
* Entry (a) ``cake_lm_head_det_train_loss``: the forward produces ``dX_acc`` (FP32
  ``[T, H]``) and ``dW_acc`` (FP32 ``[V, H]``) directly per chunk (three GEMMs,
  no logits recomputation); the backward applies the incoming scalar
  gradient ``g`` and performs the single cast ``dX = bf16(g * dX_acc)``,
  ``dW = cast(g * dW_acc)`` -- never mutating the saved accumulators, so a
  retained graph may run the backward repeatedly.  With the gradient
  placement ``"auto"`` (the default, :func:`set_gradient_placement`) a call no
  backward can follow forms no accumulator, and inside a non-reentrant
  ``torch.utils.checkpoint`` the recomputation forms them instead of the
  checkpointed forward (the same bits).  Entry (b)
  ``cake_lm_head_det_train_logprob``: the forward saves the FP32 row statistic
  ``lse[T]`` and the valid-row index, so the backward plans its chunks without
  counting the rows again (no host synchronization); the backward recomputes
  each chunk's logits (four GEMMs) with the incoming ``dlogp`` as ``d_t``
  (masked to valid rows).
* Memory rule: no logits / dlogits / probability buffer spans more than ``C``
  tokens (a batch smaller than ``C`` is one chunk).  :func:`memory_report`
  states the peak temporary bytes separately from the model weights, the
  required outputs and the FP32 gradient accumulators.
* Valid-row compaction (``compact_rows``, default on): when some labels are
  ``-100`` the chunk loop runs over the valid rows only -- the row index
  ``idx = (labels >= 0).nonzero()`` is formed once per call (one device
  synchronization, ``nonzero``'s count, for the count and the index together:
  :func:`valid_rows`, which forms them on the host from the mask's readback
  for calls of at most :data:`HOST_COUNT_MAX_ROWS` rows; the log-probability
  backward reuses the forward's index), each chunk's rows of ``X`` are gathered into one reusable BF16 ``[C, H]`` buffer, the row operands
  are compacted to ``[T_v]``, the FP32 ``dX`` accumulator is ``[T_v, H]`` and
  ``logp`` / ``dX`` are scattered back to ``[T]`` with exact zeros on the
  ignored rows.  Ignored rows contribute exactly zero to the loss and both
  gradients, so the result is the same computation over fewer rows: per row
  ``logp`` / ``lse`` are bitwise those of the uncompacted path, ``dX`` rows too
  whenever the chunk's K-slice count agrees; the ``loss`` and ``dW``
  reductions run over different chunk boundaries, hence differ by FP32
  rounding.  All rows valid: the uncompacted path (no gather, no scatter).
  On this host-count path (calls the hidden valid-row count below does not
  serve) a remembered forward launches chunk 0's row gather and logits GEMM
  right behind the count and binds the rest of the call -- the compacted
  labels, the policy operands, the row vectors, the accumulators -- behind
  them (:func:`forward_early_keys`): the same kernels on the same operands in
  the same stream order per kernel, so every output is bitwise the in-order
  sequence's.
* Fused dX finalize (``dx_finalize``, default on): the K-slice slabs of a sliced dX GEMM are added into ``dX_acc`` by one
  fixed-order kernel (``slab_sum``) instead of the host's chain of in-place
  ``add_`` launches, and a compacted call's dX output boundary writes the
  ``[T, H]`` BF16 ``dX`` in one pass (``scale_cast_scatter_bf16``: ``bf16(g *
  dX_acc[compact row])`` on the valid rows, exact zeros elsewhere, addressed by
  the inclusive int32 scan of the valid-row mask) instead of the flat cast, the
  zero fill and the ``index_copy_``.  The same FP32 operations in the same
  order: ``dX`` is bitwise the previous path's (``dx_finalize=False`` restores
  that path).
* dW side stream (``dw_stream``: ``None`` / ``"auto"`` (default) = calls of
  three or more chunks, ``True`` = every multi-chunk call, ``False`` = never):
  each chunk's weight-gradient accumulate GEMM is launched on a
  per-device side stream forked after the chunk's ``row_grad`` (``dz`` ready)
  and joined before the next chunk reuses the chunk buffer and before the call
  returns, so its CTAs fill the tail wave of the chunk's dX GEMM instead of
  queueing behind it.  Kernels, buffers, launch order per kernel and numerics
  are unchanged (the dX GEMM writes the dX rows / slabs, the accumulate reads
  the same ``dz`` and read-modify-writes ``dW_acc``): ``loss`` / ``logp`` /
  ``dX`` / ``dW`` are bitwise the single-stream path's.  Two-chunk calls pay
  the join without an overlap gain and a one-chunk call defers its only
  accumulate to the backward, hence the ``auto`` rule (:func:`dw_side_stream`).
* Hidden valid-row count (``hidden_count``, default on; ``cake`` backend
  only): a compacted call forms its valid-row index on the device (``labels >= 0`` ->
  inclusive int32 ``cumsum`` -> ``searchsorted``), gathers chunk 0's rows of
  ``X`` with the ``gather_rows_bf16`` kernel and runs chunk 0's logits GEMM in
  its device-count form (``gemm_logits_mcnt`` / ``gemm_logits_nostats_mcnt``:
  launched at the buffer extent ``min(chunk_size, T)`` as ``M``, it runs the
  work items of the 256-row pairs below the count read from device memory
  alone, :data:`HIDDEN_COUNT_STAGE`) before the count reaches the host through a
  pinned cell and a CUDA event -- the host waits for the three compaction
  kernels and a 4-byte copy instead of a ``sum().item()`` and a ``nonzero``
  before the first launch (:func:`_hidden_count_begin`).  Every row valid: the
  uncompacted plan with chunk 0's GEMM already done (its ``X`` rows for the
  weight gradient stay the input view); every row ignored: zeros without a
  further launch; otherwise the compacted plan over the counted rows with
  chunk 0's gather and GEMM skipped.  The same kernels per row, so ``loss`` /
  ``logp`` / ``dX`` / ``dW`` are bitwise the shipped path's
  (``hidden_count=False`` restores it).  Calls the device-count GEMM cannot serve -- an ``X`` that needs a
  contiguous copy or whose base is not 16-byte aligned, a program without the
  kernels -- take the shipped path.
* Log-probability logits GEMM arms (``logprob_dz`` / ``logprob_lbl``, default
  on; ``cake`` backend, records that register them): the backward's
  recompute of each chunk is one ``gemm_logits_dz`` launch whose epilogue
  writes ``dz_c = bf16(d_t * (1[v = y_t] - exp(z - lse_t)))`` -- the
  per-element sequence of ``row_grad`` on the same BF16-rounded logits, zeros
  on ignored rows -- in place of the logits, so ``row_grad`` and the logits
  store disappear; the forward's logits GEMM ``gemm_logits_lbl`` writes the
  row statistics and the logit at the (clamped) label column alone, the one
  element ``row_finalize`` reads.  The same arithmetic per element, so
  ``lse`` / ``logp`` / ``dX`` / ``dW`` are bitwise the previous path's
  (``logprob_dz=False`` / ``logprob_lbl=False`` restore it).
* Zero-weight policy rows (:func:`gradient_rows`; ``objective="policy"``, compacted calls of
  :func:`forward_loss` and the loss autograd entry of at least :func:`zero_weight_min_rows` rows): a valid row whose
  ``loss_weights`` entry is exactly zero (``+0`` or ``-0``; known before the forward, like a ``-100`` label)
  contributes exactly zero loss and zero gradient, so the chunk loop runs over the gradient rows
  ``G = (labels >= 0) & (loss_weights != 0)`` only (a NaN weight stays in ``G``).  Both row counts come back in the
  call's one count readback (host path: one 8-byte copy; hidden valid-row count: the same pinned copy, 8 bytes).  The
  zero-weight rows ``Z = (labels >= 0) & (loss_weights == 0)`` get their ``logp`` from a logp-only pass of the
  log-probability forward kernels (``gemm_logits_lbl`` + ``row_finalize``, chunk-bounded buffers) when ``logp`` is
  returned, scattered into the same ``[T]`` output; their ``dX`` rows are exact ``+0``.  The loss
  (:func:`set_zero_weight_loss_mode`): ``"exact"`` (the default) keeps every chunk's per-row loss terms, places them
  at the rows' positions among the valid rows (a zero-weight row's slot holds its weight, the ``+0`` / ``-0`` term
  the plain path forms) and reduces them with the plain path's chunk boundaries and ``loss_reduce`` launches, so
  ``loss`` is bitwise the call without the split; ``"regroup"`` reduces the gradient rows' terms over the split's
  own chunks (the same FP32 sum over different chunk boundaries).  ``logp`` / ``lse`` of every row are bitwise the
  plain path's; ``dX`` rows of ``G`` too whenever their chunk runs the same dX form and K-slice count; ``dW`` groups
  its K reduction over the split's chunk rows (both are judged against the naive tier, see the package README, Tests;
  run to run bitwise).  A zero-weight row is
  treated like an ignored row for the gradients: a non-finite value in its ``X`` row, its logits or its
  ``infer_logp`` does not reach ``dX`` / ``dW`` (the plain path gives NaN there through ``0 * inf`` when the row's
  ``X`` or logits are not finite; its loss term is ``+-0`` either way).  Not applied (the plain path runs):
  ``compact_rows=False``, ``objective="ce"``, the log-probability entry, the prepared runner
  (:func:`prepare_lm_head_det_loss`) and a caller-given ``num_valid_rows`` (the opt-in module; its ``"budget"`` form
  splits the rows as here).
* Temperature (log-probability entry, ``temperature`` / ``check_temperature``;
  :func:`_resolve_temperature`): a positive scalar or a per-token FP32 ``[T]``
  ``tau``, not differentiable.  ``logp_t = z_y / tau_t - logsumexp_v(z_v /
  tau_t)``, ``dz = (dlogp_t / tau_t) * (1[v = y_t] - softmax(z_t / tau_t))``:
  the BF16 projection is unchanged, each BF16-rounded logit is divided once in
  FP32 (``q = RN(z / tau_t)``, IEEE division) and ``dlogp_t`` once per row; the
  kernels are the temperature forms of the arms and of ``row_finalize``
  (:data:`TEMPERATURE_STAGES`), indexed by the compact row like ``labels`` /
  ``lse``.  A scalar is a ``torch.full`` of its FP32 value (bitwise the same
  as that tensor); ``None`` / ``1.0`` run the path without a temperature
  (no new operation, no new kernel).  Every value must be positive and finite,
  ignored rows included (a device-side assertion on CUDA; ``check_temperature``
  reads it back).  ``|z / tau_t| < 3e38`` keeps every output defined.
* The mode: fixed sequential chunk order, no atomics -- bitwise reproducible
  ``loss``, ``logp``, ``dX`` and ``dW`` across runs.  The det name is the
  mode, so no function or autograd ``Function`` of this package takes a
  ``deterministic`` argument (passing one is a ``TypeError``), and torch's
  deterministic mode (``torch.use_deterministic_algorithms``) changes nothing.

Every allocation happens in :func:`prepare_lm_head_det_loss`; the returned runner
launches with no CUDA allocation and no host synchronization, so a runner (or
a CUDA graph capturing it) replays for new values written into the bound
tensors.  Kernels are reached through the argument plans of the registry
records in ``cake_jit.MODULES``; the ``abi`` field of a record names the
keyword set its kernels expect (see :data:`ABI_CONTRACT` and
:func:`stage_values`).  ``backend="reference"`` runs the same chunk loop with
PyTorch operators at the same rounding boundaries (a host-layer development
aid that needs no generated program and no CUDA device).

The eager entry points (:func:`forward_loss`, :func:`backward_loss`,
:func:`forward_logprob`, :func:`backward_logprob` and the autograd Functions
behind the public API) validate and bind once per *input binding* and remember
the result in :data:`BINDING_CACHE` (see :class:`BindingCache`): a later call
whose inputs have the same ``(data_ptr, shape, stride, dtype)`` and options
slots the current tensors, freshly allocated outputs and per-call scratch into
the remembered argument plans and launches.  A call without rows (``T == 0``)
returns loss 0, an empty ``logp`` and zero gradients without binding or
launching anything.

Every switch of this module (``compact_rows``, ``fuse_dw_cast``,
``dx_finalize``, ``dw_stream``, ``hidden_count``, ``gemm_tuning``,
``logprob_dz``, ``logprob_lbl``) is a keyword argument of the entry points
that it affects, ``None`` selecting the documented default (the
``*_default()`` functions); the binding cache is configured through
:meth:`BindingCache.configure`, the loss entry's gradient placement through
:func:`set_gradient_placement` and the log-probability backward's
zero-gradient row skip through :func:`set_zero_dlogp_min_rows` /
:func:`set_zero_dlogp_temperature_dz_counted` and the loss entry's zero-weight
split through :func:`set_zero_weight_min_rows` / :func:`set_zero_weight_loss_mode`.
This module reads no environment variable.
The public wrapper (``cake_pplx.cake_lm_head_det_train``) owns the A/B
environment variables of the first six and passes the resolved values down;
it leaves the log-probability arms at their defaults.
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import functools
import inspect
import math
import os
import re
import struct
import threading
import types
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, ClassVar, NamedTuple, Optional, Union, cast

import torch
import torch.utils.checkpoint as _torch_checkpoint
import torch.utils._python_dispatch as _torch_dispatch

from . import cake_policy
from .cake_jit import (
    BASE_STAGES,
    GEMM_STAGES,
    MODULES,
    STAGES,
    STAGES_WITH_TEMPERATURE,
    TEMPERATURE_GEMM_STAGES,
    load_cake_lm_head_det_loss_module,
    registered_stages,
    registered_stages_with_temperature,
    select_module,
    toolchain_runs_hidden_count,
)

IGNORE_INDEX = -100
DEFAULT_CHUNK_SIZE = 4096
RATIO_CLIP = 2.0
OBJECTIVES = ("ce", "policy")
ENTRIES = ("loss", "logprob")
BACKENDS = ("cake", "reference")
GRAD_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
# ``mode`` scalar of ``row_finalize`` / ``loss_reduce``: which per-row quantities the stage forms.
MODE_CE, MODE_POLICY, MODE_EXTERNAL, MODE_NONE = 0, 1, 2, 3
# The loss reduction's ``loss_acc``: FP32 [LOSS_ACC_WORDS], the binary counter of the chunks'
# loss sums (words 0 .. 30) and the chunk count (word 31). The kernel reads and writes up to
# word 31, so every buffer the host makes for it is checked to hold at least this many words
# (``_loss_acc``).
LOSS_ACC_WORDS = 32


def _loss_acc(acc: torch.Tensor) -> torch.Tensor:
    """``acc``, once checked to be FP32 with at least ``LOSS_ACC_WORDS`` words."""
    if acc.dtype != torch.float32 or acc.numel() < LOSS_ACC_WORDS:
        raise ValueError(
            f"loss_acc must be FP32 with at least {LOSS_ACC_WORDS} words, "
            f"got {acc.dtype} [{acc.numel()}]"
        )
    return acc
WORKSPACE_ALIGN = 256
SUPPORTED_COMPUTE_CAPABILITIES = {
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (10, 7): "sm_107a",
}

# Host binding profile: the keyword set of the generated kernels (see
# :func:`stage_values`: the host provides, per stage, the kernel's own argument
# names; a kernel's argument plan selects from them).  A record with another
# ``abi`` (a plumbing placeholder program) is not served by this backend.
ABI_CONTRACT = "lm_head_loss_v1"
# The hidden valid-row count serves calls of this many chunks or more (``ceil(T / chunk)``): its fixed host cost per call (the
# plan on the count after the readback, the launches it orders) is hidden behind chunk 0's logits GEMM only from there; one- and
# two-chunk calls measured 5-16 % slower with it than on the host-count path (same kernels, bitwise the same outputs).
HIDDEN_COUNT_MIN_CHUNKS = 3
# On the architectures of this table the loss entry's one-chunk calls of ``min <= T <= min(chunk, max)`` rows (the
# architecture's ``(min, max)``) take the hidden valid-row count too (:func:`hidden_count_chunks_admit`; not a call with
# the zero-weight split, not the log-probability entries): at these rows chunk 0's logits GEMM runs on ``T`` rows, the
# host plans behind the queued GEMM and the GPU no longer idles for the host count's readback and the host work after
# it.  Measured on GB300 against the host count (cross-entropy loss entry, chunk 4096, H 6144, V 154880, 5 % ignored
# rows; 18 fresh processes per side, each the median of 20 calls: CUPTI span with a cold L2, and the same call queued
# behind a 2 ms kernel; medians of the first 9, us): the queued forward at T = 32 / 1024 905.9 -> 662.2 / 2451.3 ->
# 2157.7, the queued backward 394.3 -> 389.5 / 1019.6 -> 1011.7, the queued T = 1024 forward + backward step 3482.8 ->
# 3182.4, and no slower call at T = 32 to 1024 (forward, backward, step, step with a cleared binding cache, checkpointed
# step; both timings).  Below 32 rows a step with a cleared binding cache measured slower (T = 8: 1980.0 -> 2087.9), so
# smaller calls keep the host count.  Such a call's dX finalize
# reads the scan the count's compaction formed (:data:`_DEVICE_SCAN_ATTR`: no scan launch in any backward), and a call
# inside a non-reentrant checkpoint keeps the host count in both passes (``forward_loss``'s ``_one_chunk_count``):
# without these two rules the retained second backward (a device scan in place of the host count's one copy) and the
# checkpointed step (the device prologue in both passes) measured slower with the hidden count (B200 queued backward
# +1.4 to +4.4 us at T = 32 to 1024, checkpointed step at T = 128 2240.5 -> 2411.5; R200 checkpointed step at T = 32
# 1466.5 -> 1576.2).  With both rules, measured on B200 the same way against the host count: the queued forward at
# T = 32 / 1024 841.5 -> 679.4 / 2797.4 -> 2636.4, the queued backward 431.0 -> 426.5 / 1236.6 -> 1232.0, the queued
# T = 1024 forward + backward step 4069.1 -> 3906.4, the checkpointed step at T = 128 2307.0 -> 2304.9 (the host count
# in both), and no slower call at T = 32 to 1024 (the same operations and timings).  R200 keeps the host count for
# these calls (no timing of the two rules there).  The upper bound is at most :data:`HOST_COUNT_MAX_ROWS` and lies
# below every architecture's zero-gradient row floor (:data:`ZERO_DLOGP_MIN_ROWS_BY_ARCH`).  Bitwise the same outputs
# (:func:`hidden_count_default`).
HIDDEN_COUNT_LOSS_ROWS_BY_ARCH: dict[str, tuple[int, int]] = {
    "sm_100a": (32, 1024),
    "sm_103a": (32, 1024),
}
# Calls of at most this many rows form the valid-row count and index of the host-count path on the host
# (:func:`valid_rows`): the bool mask ``labels >= 0`` comes back in one copy of ``T`` bytes -- the call's one
# synchronization -- and the index goes back in one copy, instead of ``nonzero``'s count, scan and select kernels and
# their API calls.  Above it the device forms the index.  The same index and mask either way.  With some rows ignored,
# the index copy back makes :func:`valid_rows` alone a few microseconds slower than the device path from about 128 rows
# up (2-6 us measured at 512-1024 rows).
HOST_COUNT_MAX_ROWS = 1024
SUPPORTED_ABIS = (ABI_CONTRACT,)

# Geometry the kernels of a record were built for (record field ``geometry``;
# the defaults are the GLM-class contract).
GEOMETRY_DEFAULTS: dict[str, Any] = dict(
    stats_tile=256,  # vocabulary columns per (max, sum-exp) partial: stats[C, V / stats_tile, 2]
    row_tile=128,  # output rows per CTA of the GEMMs (m_tiles = ceil(rows / row_tile), rounded to the CTA pair)
    cta_group=2,  # CTAs per GEMM cluster (the pair takes adjacent row tiles)
    k_block=64,  # K step of the GEMMs (k_iters of the weight-gradient GEMM = ceil(rows_c / k_block))
    cast_vec=8,  # elements per vector of the scale-cast kernels (num_vecs = numel / cast_vec)
    vocab_multiple=256,  # V % vocab_multiple == 0
    hidden_multiple=256,  # H % hidden_multiple == 0
    ld_multiple=8,  # row stride of X in elements (16 B TMA pitch)
    labels_dtype="int64",  # element type the row kernels read (``int32`` = one host cast per call)
    hidden=None,  # accepted in a record's geometry table and not read: the kernels take H as a launch scalar
    vocab=None,  # ... and V
    # CTAs per thread-block cluster of each GEMM (the cluster takes adjacent row tiles, so ``m_tiles`` rounds up to it;
    # 2 = the CTA pair, 4 = two pairs sharing the B operand by multicast).  Checked against the module's launch cluster:
    # a module launched with a preferred cluster dimension (two pairs sharing the A operand where the GPC topology allows,
    # a pair elsewhere) declares its required / fallback cluster here, and its grid rule counts the wider work items.
    logits_cluster_ctas=2,
    dx_cluster_ctas=2,
    dw_cluster_ctas=2,
    # Output columns of one work item of each GEMM (the accumulator tile times the item's column tiles): ``N`` must be a
    # multiple of it, ``N // item columns`` is the kernel's column-item count and the default ``group_n`` (the 1-D raster).
    # A record declares its kernels' widths; the defaults (one 256-column tile) are the reference path's geometry.
    logits_item_cols=256,
    dx_item_cols=256,
    dw_item_cols=256,
    # Default raster height of each GEMM in row tiles (the ``group_m`` launch scalar when no rule or explicit knob sets one).
    logits_group_m=32,
    dx_group_m=16,
    dw_group_m=8,
)
LABEL_DTYPES = {"int64": torch.int64, "int32": torch.int32}
_GEOMETRY_OPTIONAL = ("hidden", "vocab")

# The dW label residual fold (the weight gradient's twin of the dX fold).  Every program that writes the FINAL dW --
# the fused weight-gradient cast of a deferred last chunk in its ``_fold`` form (suffix :data:`DW_FOLD_SUFFIX`,
# :func:`stage_variant` ``fold=True``), or, in a plan without that cast, the in-place fold
# :data:`DW_LABEL_FOLD_STAGE` of the FP32 accumulator after its last accumulate and before the flat cast -- adds, per
# element ``(v, h)`` after its FP32 value is formed and before the scale ``g``, the FP32 label residuals ``r_j`` (the
# call's ``rlab``) of the loop rows ``j`` whose label is ``v``: on a finite value only (NaN / inf are never folded), in
# ascending loop row, ``val = fma(r_j, f32(X[xrow_j, h]), val)`` where ``r_j != 0`` and the ``X`` element is nonzero
# (:func:`_fold_dw_label_residual`, the reference).  A row's label is tested at full width (``0 <= label < V``).  The
# rows of each vocabulary row come from the call's label index (:data:`DW_LABEL_INDEX_STAGE`: ``FL_OFF`` int32 ``[V + 1]``
# absolute offsets, ``FL_ENT`` int32 ``[2 n]`` pairs ``(j, xrow)`` sorted by ``(label, j)``; mode
# :data:`DW_FOLD_MODES` ``"index"``) or, for a call of at most :data:`DW_FOLD_SCAN_MAX_ROWS` loop rows, from a scan of its labels
# (mode :data:`DW_FOLD_MODES` ``"scan"``, no index, ``FL_OFF`` / ``FL_ENT`` unread).  The fold operands (:data:`DW_FOLD_TENSORS`,
# :data:`DW_FOLD_SCALARS`; :func:`_dw_fold_values`) belong to the fold programs only: no default of
# :data:`COMMON_SCALARS` / :data:`COMMON_TENSORS` names them, so a fold program bound without them raises
# (:func:`bind_stage`), and ``fl_mode`` takes the values :data:`DW_FOLD_MODES` ``"scan"`` / :data:`DW_FOLD_MODES` ``"index"`` only.  The stage
# names, one place each:
DW_FOLD_SUFFIX = "_fold"
DW_LABEL_INDEX_STAGE = "label_index"
DW_LABEL_FOLD_STAGE = "dw_label_fold"
DW_FOLD_SCAN_MAX_ROWS = 256
DW_FOLD_MODES = {
    "scan": 1,
    "index": 2,
}  # ``fl_mode``; no default (a mode 0 build check is the kernels' test only)
# ``fl_hot``: the entries of a vocabulary row a fold lane runs alone (more: the warp's shared path); the bits do not
# depend on it.  A ``_fold`` cast's scalar only: the in-place fold has none (:func:`_label_fold_values`)
DW_FOLD_HOT = 8
DW_FOLD_TENSORS = ("FL_LAB", "FL_XMAP", "FL_OFF", "FL_ENT", "FL_R", "FL_X")
DW_FOLD_SCALARS = (
    "fl_ldx",
    "fl_n",
    "fl_V",
    "fl_v0",
    "fl_mode",
    "fl_xmap",
    "fl_xvec",
    "fl_hot",
)

# Values the host provides to every stage of one chunk (the kernels' own
# argument names; the argument plan of a stage selects from them).  Tensors:
# ``A`` / ``B`` / ``C`` / ``STATS_OUT`` of the GEMMs (per stage: X_c / W / z_c /
# stats; dz_c / W / dX_acc rows; dz_c / X_c / dW_acc), ``stats``, ``z`` (the
# ``[C, V]`` BF16 workspace: ``z_c`` then ``dz_c`` in place), full-length ``[T]``
# vectors ``labels`` / ``lse`` / ``logp`` / ``infer_logp`` / ``loss_weights`` /
# ``d_in`` (indexed by ``row0 + r``), chunk-local ``d`` / ``term`` (``[C]``), the
# ``loss_acc`` / ``loss_out`` cells and, for the casts, ``acc`` / ``g`` / ``out``.
# ``rlab`` (``[T]`` FP32, indexed like ``labels``): each row's FP32 label residual, which the row-gradient producers
# (``row_grad``, the ``dz`` arms) store and the slab sum folds into the row's ``dX_acc`` (:func:`_fold_values`).
# Scalars: the GEMM launch scalars ``GEMM_SCALARS`` (``M`` / ``m_tiles`` /
# ``k_iters`` / ``first_chunk`` / ``ws_slab`` and the geometry ``ldc``, the K
# slicing ``k_slices`` / ``k_slice_iters``, the raster ``group_m`` / ``group_n``:
# :func:`gemm_scalars`), ``rows_c`` / ``row0`` / ``V`` / ``num_tiles`` / ``mode``
# / ``loss_div`` / ``last_chunk`` / ``d_off`` of the row kernels, ``num_vecs`` of
# the casts, and ``T`` / ``H`` / ``C`` for grid rules.
STAGE_TENSORS = {
    **{stage: ("A", "B", "C", "STATS_OUT", "WS") for stage in GEMM_STAGES},
    # the log-probability arms of the logits GEMM also read the per-token rows (``d_in`` = the kernel's ``dlogp``)
    "gemm_logits_dz": (
        "A",
        "B",
        "C",
        "STATS_OUT",
        "WS",
        "labels",
        "lse",
        "d_in",
        "rlab",
    ),
    "gemm_logits_lbl": ("A", "B", "C", "STATS_OUT", "WS", "labels"),
    # the zero-gradient row skip's counted forms (``_dcnt``, :data:`DCNT_BASES`) also read the chunk's count cell
    **{
        stage: ("A", "B", "C", "STATS_OUT", "WS", "CNT")
        for stage in GEMM_STAGES
        if stage.endswith("_dcnt")
    },
    "gemm_logits_dz_dcnt": (
        "A",
        "B",
        "C",
        "STATS_OUT",
        "WS",
        "labels",
        "lse",
        "d_in",
        "rlab",
        "CNT",
    ),
    "row_finalize": (
        "stats",
        "z",
        "labels",
        "infer_logp",
        "loss_weights",
        "d_in",
        "lse",
        "logp",
        "d",
        "term",
    ),
    "loss_reduce": ("term", "loss_acc", "loss_out"),
    "row_grad": ("z", "labels", "lse", "d", "rlab"),
    "scale_cast_bf16": ("acc", "g", "out"),
    "scale_cast_f32": ("acc", "g", "out"),
    # the slab sum also folds the chunk rows' FP32 label residuals: their ``labels`` / ``rlab`` rows and the head ``W``
    "slab_sum": ("dx", "ws", "labels", "rlab", "W"),
    "scale_cast_scatter_bf16": ("acc", "g", "scan", "idx_lo", "out"),
    # the casts' fold programs also fold the FP32 label residuals of the rows ``[fold_lo, fold_hi)``
    # (:func:`cast_fold_rows`): their ``labels`` / ``rlab`` rows and the head ``W``
    "scale_cast_fold_bf16": ("acc", "g", "out", "labels", "rlab", "W"),
    "scale_cast_scatter_fold_bf16": (
        "acc",
        "g",
        "scan",
        "idx_lo",
        "out",
        "labels",
        "rlab",
        "W",
    ),
    "gather_rows_bf16": ("x", "idx_lo", "count", "out"),
    "zero_dlogp_partition": (
        "labels",
        "dlogp",
        "lse",
        "order",
        "lse_out",
        "scan",
        "counts",
    ),
}
# the temperature forms (:data:`TEMPERATURE_STAGES`): their twin's tensors plus the compact per-token
# ``temperature[row0 + r]``; kept out of :data:`STAGE_TENSORS`, which a call without a temperature reads
TEMPERATURE_STAGE_TENSORS = {
    "gemm_logits_mcnt_tau": ("A", "B", "C", "STATS_OUT", "WS", "temperature"),
    "gemm_logits_dz_tau": (
        "A",
        "B",
        "C",
        "STATS_OUT",
        "WS",
        "labels",
        "lse",
        "d_in",
        "rlab",
        "temperature",
    ),
    # the counted form (the zero-gradient row skip): the twin ``gemm_logits_dz_dcnt``'s tensors plus the temperature
    "gemm_logits_dz_dcnt_tau": (
        "A",
        "B",
        "C",
        "STATS_OUT",
        "WS",
        "labels",
        "lse",
        "d_in",
        "rlab",
        "temperature",
        "CNT",
    ),
    "gemm_logits_lbl_tau": ("A", "B", "C", "STATS_OUT", "WS", "labels", "temperature"),
    "row_finalize_tau": (
        "stats",
        "z",
        "labels",
        "infer_logp",
        "loss_weights",
        "d_in",
        "lse",
        "logp",
        "d",
        "term",
        "temperature",
    ),
}
COMMON_TENSORS = ("workspace", "tma_descriptor_workspace")
COMMON_SCALARS = (
    "rows_c",
    "row0",
    "T",
    "H",
    "V",
    "chunk",
    "num_tiles",
    "mode",
    "loss_div",
    "first_chunk",
    "last_chunk",
    "d_off",
    "ws_slab",
)
# Launch scalars of every GEMM stage (:func:`gemm_scalars`): ``M`` / ``m_tiles`` (output rows and their row tiles,
# rounded up to the cluster), ``k_iters`` (K steps of ``k_block``), ``first_chunk`` (store instead of accumulate),
# ``ws_slab`` (elements between the K-slice slabs of ``WS``), ``ldc`` (the output's leading dimension: V of the logits
# GEMM, H of the dX and weight-gradient GEMMs), ``k_slices`` / ``k_slice_iters`` (K-slice work items per tile and the K
# steps of one), ``group_m`` (raster height in row tiles) and ``group_n`` (raster block width in column ITEMS: the whole
# row of items for the 1-D raster).  The generated kernels take the call geometry through them, so one record serves
# every admissible (H, V).
GEMM_SCALARS = (
    "M",
    "m_tiles",
    "k_iters",
    "first_chunk",
    "ws_slab",
    "ldc",
    "k_slices",
    "k_slice_iters",
    "group_m",
    "group_n",
)
# K-sliced form of the dX GEMM: ``gemm_dx_s`` runs ``k_slices`` K-slice work items per output tile (a
# persistent grid with ``k_slices`` x more items fills the last wave; the count and the slice length
# ``k_slice_iters`` are launch scalars, 2 .. ``DX_K_SLICES_MAX``); slice 0 writes ``dX_acc``, slice ``s >= 1``
# writes slab ``s - 1`` of the FP32 workspace ``WS [k_slices - 1, rows, H]`` (``ws_slab`` = elements between
# slabs) and the host adds the slabs into ``dX_acc`` in fixed slab order (one RN add per element per
# slab, no atomics).  The slice count of a chunk is chosen from its row count and the SM count
# (:func:`recommended_k_slices`) and fitted to the K steps so that every slice holds one (:func:`dx_slices_fit`).
# ``WS`` of the other GEMMs is an unused 16-float dummy (``ws_slab`` 0).
DX_SLICED_STAGE = "gemm_dx_s"
# Fused weight-gradient output: the LAST chunk's ``dz_c^T @ X_c`` GEMM run in the backward (where the upstream scalar
# gradient ``g`` is known) with the scale and the output cast fused into its epilogue, ``C = cast(g * (WS + tile))`` --
# or ``cast(g * tile)`` for a one-chunk plan, which then has no FP32 ``[V, H]`` accumulator at all.  ``WS`` is the FP32
# sum of the chunks before it (read, never written), ``STATS_OUT`` the ``[1]`` FP32 scale cell.  The same FP32
# operations in the same order as ``gemm_dw_acc`` followed by ``scale_cast_*``, so the weight gradient is bitwise
# identical; the flat ``scale_cast`` pass over ``dW`` disappears.  Selected by ``fuse_dw_cast`` (default on).
DW_CAST_STAGES = ("gemm_dw_cast_bf16", "gemm_dw_cast_f32")


def _dw_cast_f32(stage: str) -> bool:
    """Whether the stage that writes the final ``dW`` (:attr:`Plan.dw_cast_stage`) writes it in FP32: the flat FP32
    cast or the fused FP32 cast in every form (the 2-D blocked ``_gn`` raster included)."""
    return stage == "scale_cast_f32" or stage.startswith("gemm_dw_cast_f32")


# TMA-epilogue form of the deferred BF16 dW cast (``gemm_dw_cast_bf16_tma``): the old FP32 sum is read and the
# BF16 tile is stored as TMA sub-tiles.  It runs the cast of the LAST chunk of a call of >= 2 chunks whose last
# chunk has 1 .. DW_CAST_TMA_MAX_ROWS[arch] rows (:func:`dw_cast_tma_rule`); the per-element (old + acc) * g
# and its round-to-nearest order are the shipped form's, so dW is bitwise the same.  A one-chunk call has no old
# sum to read and keeps the shipped form.
DW_CAST_TMA_MAX_ROWS: dict[str, int] = {
    "sm_100a": 1792,
    "sm_103a": 1792,
    "sm_107a": 1792,
}
# Its form under the zero-gradient row skip (:data:`DCNT_BASES`): the same TMA cast with the K steps bounded by the
# last chunk's device count of live rows, so a counted plan keeps the rule's cast (a record without it: the shipped
# cast's counted form).
DW_CAST_TMA_DCNT_STAGE = "gemm_dw_cast_bf16_tma_dcnt"


def dw_cast_tma_rule(num_chunks: int, rows_last: int, arch: Optional[str]) -> bool:
    """Does the deferred BF16 dW cast of a call of ``num_chunks`` chunks, whose last chunk has ``rows_last``
    rows, run the TMA-epilogue form on ``arch``?"""
    limit = DW_CAST_TMA_MAX_ROWS.get(arch) if arch is not None else None
    return (
        limit is not None and int(num_chunks) >= 2 and 0 < int(rows_last) <= int(limit)
    )


# Fused dX finalize (``dx_finalize``, default on): ``slab_sum`` adds the FP32 K-slice slabs of a sliced dX GEMM into
# the chunk's rows of ``dX_acc`` in ascending slab order in one launch (one RN add per element per slab -- the
# evaluation order of the host's ``add_`` chain, ``dX_acc`` read and written once instead of once per slab), and
# ``scale_cast_scatter_bf16`` writes a compacted call's ``[T, H]`` BF16 ``dX`` in one pass: ``bf16(g * dX_acc[scan[r]
# - 1])`` on a valid output row ``r`` (``scan`` = the inclusive int32 count of valid rows, so ``idx[scan[r] - 1] == r``
# exactly on the valid rows), exact zeros elsewhere -- the flat ``scale_cast``, the zero fill and the ``index_copy_``
# of the compact rows in one kernel that writes every output element once.  Bitwise the same ``dX``.
# The scatter's fold program (:data:`DX_FINALIZE_FOLD_STAGE`) also folds the FP32 label residuals of the compact rows
# ``[fold_lo, fold_hi)`` before its scale (:func:`cast_fold_rows`): the one-slice chunks of those rows launch no
# fold-alone slab sum.  The same ``fma`` and predicate as the slab sum's fold and an exact FP32 store / load between
# them, so the same ``dX`` bits.  A call that folds no row launches ``scale_cast_scatter_bf16``, which reads no fold
# operand.
DX_FINALIZE_STAGES = ("slab_sum", "scale_cast_scatter_bf16")
DX_FINALIZE_FOLD_STAGE = "scale_cast_scatter_fold_bf16"
# The flat dX cast's fold program: an uncompacted plan's cast (:func:`cast_fold_rows`) folds the rows
# ``[fold_lo, fold_hi)`` the same way before its scale, so the one-slice chunks of those rows launch no fold-alone slab
# sum either (the same ``dX`` bits); every other row is cast as by ``scale_cast_bf16``.
DX_CAST_FOLD_STAGE = "scale_cast_fold_bf16"
# Hidden valid-row count (:func:`hidden_count_default`, default on): chunk 0's rows of ``X`` are gathered by the
# ``gather_rows_bf16`` kernel -- ``out[r] = X[idx[r]]`` for ``r < min(count, num_rows)`` with the count read from device
# memory, exact zeros after; ``x`` is the int32 alias of ``X``'s storage span (``ld_x_words`` = the row pitch in 4-byte words),
# ``idx_lo`` the int64 compaction index viewed as int32 pairs, ``count`` the int32 cell -- and chunk 0's logits GEMM runs in
# its device-count form (the ``_mcnt`` variants: ``WS`` is that cell; ``M`` / ``m_tiles`` / the raster rule are the
# buffer extent ``min(chunk, T)``), both before the count reaches the host.  Each role of the GEMM reads
# ``n = min(WS[0], M)`` once and runs the work items of the ``ceil(n / 256)`` 256-row pairs below it first, in the plain
# form's order at ``M = n`` (the same K loop and epilogue per row, so the rows below ``n`` keep their bits); the
# scheduler drains every later item, which runs no K step and stores nothing.  The row statistics are stored for the
# rows below ``n`` alone.  Of ``z``, sm_100a stores the rows below ``n`` alone; the staged TMA store of sm_103a /
# sm_107a writes whole 256-row pairs, so the rows ``[n, min(M, 256 * ceil(n / 256)))`` hold +0 (the gather's zero rows)
# and the later rows are not written.
HIDDEN_COUNT_STAGE = "gather_rows_bf16"
# The log-probability entry's logits GEMM arms (one launch per chunk each, no device-count form):
# ``gemm_logits_dz`` -- the backward's recompute writes ``dz_c = bf16(dlogp_t * (1[v = y_t] - exp(z - lse_t)))`` from its
# epilogue (``row_grad``'s per-element sequence on the same BF16-rounded logits, zeros on ignored rows), so the recompute
# is one launch and never stores ``z``: bitwise ``gemm_logits_nostats`` + ``row_grad``; ``gemm_logits_lbl`` -- the
# forward's logits GEMM writes the row statistics and ``z`` at the (clamped) label column alone, the one element
# ``row_finalize`` reads: bitwise the same ``lse`` / ``logp``.  Selected by the ``logprob_dz`` / ``logprob_lbl`` switches
# (default on: :func:`logprob_dz_default` / :func:`logprob_lbl_default`) when the record registers them.
LOGPROB_DZ_STAGE = "gemm_logits_dz"
LOGPROB_DZ_DCNT_STAGE = "gemm_logits_dz_dcnt"  # its form under the zero-gradient row skip (:data:`DCNT_BASES`)
# The zero-gradient row skip's row order (:func:`zero_dlogp_partition`): one launch per backward, before the chunk loop.
ZERO_DLOGP_PARTITION_STAGE = "zero_dlogp_partition"
LOGPROB_LBL_STAGE = "gemm_logits_lbl"
# Temperature forms (``_tau``; :func:`stage_form` ``temperature=True``) of the log-probability entry's kernels: the
# logits GEMM arms, the device-count logits GEMM with the statistics (chunk 0 of the hidden valid-row count path) and
# ``row_finalize``.  Each reads the compact per-token FP32 ``temperature[row0 + r]`` (the row of ``labels`` / ``lse``)
# and divides once per element, ``q = RN(f32(bf16(acc)) / tau_t)`` (IEEE division), before the statistics, the label
# logit and the ``dz`` arm's ``exp``; the ``dz`` arm also divides its row's ``dlogp_t`` once, ``dt = RN(dlogp_t /
# tau_t)``.  A call with a temperature runs exactly these forms on the ``cake`` backend
# (:func:`_check_temperature_operands` refuses a temperature for a stage without the operand); a call without one
# never runs them.
TEMPERATURE_FORM_BASES = (
    "gemm_logits",
    LOGPROB_DZ_STAGE,
    LOGPROB_LBL_STAGE,
    "row_finalize",
)
LOGPROB_DZ_TAU_STAGE = "gemm_logits_dz_tau"
# the ``dz`` arm's temperature form bounded by the device count of the chunk's live rows: the zero-gradient row skip's
# ``dz`` recompute of a call with a temperature (:data:`DCNT_BASES`; the one counted temperature form)
LOGPROB_DZ_DCNT_TAU_STAGE = "gemm_logits_dz_dcnt_tau"
LOGPROB_LBL_TAU_STAGE = "gemm_logits_lbl_tau"
HIDDEN_LOGITS_TAU_STAGE = "gemm_logits_mcnt_tau"
ROW_FINALIZE_TAU_STAGE = "row_finalize_tau"
TEMPERATURE_STAGES = (
    HIDDEN_LOGITS_TAU_STAGE,
    LOGPROB_DZ_TAU_STAGE,
    LOGPROB_DZ_DCNT_TAU_STAGE,
    LOGPROB_LBL_TAU_STAGE,
    ROW_FINALIZE_TAU_STAGE,
)
LOGITS_BASES = (
    "gemm_logits",
    "gemm_logits_nostats",
    LOGPROB_DZ_STAGE,
    LOGPROB_LBL_STAGE,
)
K_SLICE_PENALTY = 0.01  # wave-efficiency score penalty per extra slab (the kernels' fitted per-slab cost share)

# --------------------------------------------------------------------------- per-chunk instance rules
# The GEMM instances of a record come in structural FORMS -- one stage name per kernel body the generated program carries
# (:func:`stage_variant`: the device-count logits GEMM ``_mcnt``, the K-sliced ``_s`` / narrow-tile ``_tn256`` / 3-deep-ring
# ``_st3`` dX GEMMs, the 2-D blocked ``_gn`` weight-gradient GEMMs) -- and take the call geometry and the rules' numeric
# outputs as LAUNCH SCALARS (:func:`gemm_scalars`: ``ldc`` / ``k_iters`` from H and V, ``k_slices`` / ``k_slice_iters``,
# the raster height ``group_m`` and the block width ``group_n``).  The form and the scalars of a chunk are selected by the
# same rules the production launchers of the kernel source apply (same thresholds; an explicit knob wins) -- never by the
# shape itself, so a record carries exactly the forms its architecture's rules can reach, at every (H, V):
# * raster height (``group_m``): at H >= RASTER_RULE_MIN_HIDDEN a chunk of >= RASTER_RULE_MIN_ROWS rows runs the
#   logits GEMM with the shorter grouped raster and the weight-gradient GEMMs (accumulate and fused cast) with the
#   taller one (RASTER_WIDE_GROUPS per architecture); below that H, a chunk of >= LOGITS_LONG_RASTER_MIN_ROWS rows (31
#   row tiles of 128) runs the logits GEMM with the shorter raster (LOGITS_LONG_RASTER_GROUPS per architecture) and a
#   chunk of >= DW_LONG_CHUNK_MIN_ROWS rows runs the weight-gradient GEMMs with the long-chunk raster
#   (DW_LONG_CHUNK_GROUP_M: the same height on every supported architecture); every other chunk -- the default
#   geometry's chunks of up to 30 row tiles, short tail chunks -- keeps the GEMM's default height (the record geometry's
#   ``<gemm>_group_m``).  Bitwise: the raster changes the tile order only.
# * dX tile (``_tn256``): the 512-column pair tile unless H % 512 != 0 or the launch's wide work items would not fill
#   the device's SM pairs (:func:`dx_tile_rule`, evaluated after the K-slice count), or -- on an architecture listed in
#   DX_WIDE_MIN_EFF -- a one-slice launch below RASTER_RULE_MIN_HIDDEN whose wide items fill the SM pairs' waves below that
#   floor (the badly quantized chunk tails); the slice count (the ``_s`` form with ``k_slices`` 2 .. DX_K_SLICES_MAX)
#   comes from :func:`recommended_k_slices` as before.  Bitwise: the same slice boundaries and per-element K order on
#   both tiles.
# * dX operand ring (``_st3``): below RASTER_RULE_MIN_HIDDEN a chunk of >= DW_LONG_CHUNK_MIN_ROWS rows runs the 512-wide dX
#   tile with the 3-deep operand ring (:func:`dx_stages_variant`, DX_LONG_CHUNK_STAGES per architecture); the 256-wide
#   fallback keeps its depth.  Bitwise: the ring depth only changes when a stage is refilled.
# * dW 2-D blocked raster (``_gn`` with ``group_n``): below RASTER_RULE_MIN_HIDDEN a chunk of DW_BLOCK_MIN_ROWS ..
#   DW_BLOCK_MAX_ROWS rows runs the weight-gradient accumulate and the fp32 fused cast with column blocks of
#   DW_BLOCK_GROUPS[arch] tiles (:func:`dw_block_variant`; the bf16 cast keeps the 1-D raster).  Bitwise: a permutation
#   of the same tiles.
# ``gemm_tuning`` (a keyword of :func:`prepare_lm_head_det_loss` and of the eager / autograd entry points; ``None`` = no
# explicit knob) pins knobs explicitly per GEMM -- ``{"logits": {"group_m": 16}, "dx": {"tile_n": 256, "k_slices": 2},
# "dw": {"group_m": 32, "group_n": 0}}``; a knob given as ``None`` pins the default -- and wins over the rule for the
# knobs it names.  A form the record does not register fails closed (``NotImplementedError``).
RASTER_RULE_MIN_HIDDEN = 7168  # first H whose [rows_c, H] BF16 operand panel no longer stays L2-resident at rows_c >= 2049
RASTER_RULE_MIN_ROWS = 2049
RASTER_WIDE_GROUPS = {
    "sm_100a": (16, 32),
    "sm_103a": (16, 32),
    "sm_107a": (32, 32),
}  # (logits group_m, weight-gradient group_m) of the wide geometries, per architecture (sm_107a: the logits slot keeps
#    the record's group_m 32)
DW_LONG_CHUNK_GROUP_M = 16  # weight-gradient group_m of the long chunks (>= DW_LONG_CHUNK_MIN_ROWS rows) below RASTER_RULE_MIN_HIDDEN
DW_LONG_CHUNK_GROUPS = {
    "sm_100a": DW_LONG_CHUNK_GROUP_M,
    "sm_103a": DW_LONG_CHUNK_GROUP_M,
    "sm_107a": DW_LONG_CHUNK_GROUP_M,
}  # the same height on every supported architecture (the kernel source keeps a per-architecture table; the export mirrors it)
DW_LONG_CHUNK_MIN_ROWS = 4097
LOGITS_LONG_RASTER_GROUPS = {
    "sm_100a": 16,
    "sm_103a": 16,
}  # logits group_m of the GLM-class chunks of >= LOGITS_LONG_RASTER_MIN_ROWS rows below RASTER_RULE_MIN_HIDDEN, per architecture
#    (sm_107a is not listed: its chunks keep the record's logits group_m 32)
LOGITS_LONG_RASTER_MIN_ROWS = (
    3841  # 30 row tiles of 128 + 1: the first chunk size with 31 row tiles
)
DX_LONG_CHUNK_STAGES = {
    "sm_100a": 3,
    "sm_103a": 3,
}  # operand-ring depth of the 512-wide dX tile at the long chunks (>= DW_LONG_CHUNK_MIN_ROWS rows) below RASTER_RULE_MIN_HIDDEN
#    (sm_107a is not listed: its long chunks keep the table ring depth DX_WIDE_TILE_STAGES)
DX_WIDE_TILE_STAGES = 4  # the 512-wide dX tile's table ring depth (an explicit ``stages`` of 4 pins the default form)
DW_BLOCK_GROUPS = {
    "sm_100a": 12,
    "sm_103a": 12,
    "sm_107a": 12,
}  # column tiles per raster block of the weight-gradient accumulate / fp32 fused cast at the C 4096 chunk, per architecture
DW_BLOCK_MIN_ROWS = RASTER_RULE_MIN_ROWS  # 2049
DW_BLOCK_MAX_ROWS = (
    DW_LONG_CHUNK_MIN_ROWS - 1
)  # 4096: above, the long-chunk raster owns the instance
DW_BLOCK_BASES = (
    "gemm_dw_acc",
    "gemm_dw_cast_f32",
)  # the fp32 output streams of the weight-gradient GEMM
DW_ITEM_COLS = 2  # column tiles of the A-sharing weight-gradient work item (a block is a multiple of them)
DX_TILE_WIDE = 512
DX_TILE_NARROW = 256
DX_WIDE_MIN_EFF = {
    "sm_100a": 0.83,
}  # wave-efficiency floor of a one-slice 512-wide dX launch below RASTER_RULE_MIN_HIDDEN, per architecture; below it the
#    256-wide cluster form runs the chunk (absent = the wide tile stays)
DX_K_SLICES_MAX = 4
# Mixed-width last wave of the wide dX tile (``_split``): on an architecture listed here, a chunk whose wide work items
# leave a last wave of ``r`` items on ``P`` SM pairs with ``0 < r <= P / 2`` runs its last ``F = r`` wide items as ``2 F``
# 256-wide half items in the same launch (the grid carries ``W + F`` clusters, :func:`dx_split_rule`).  A chunk of whole
# 512-token tiles takes the rule only below RASTER_RULE_MIN_HIDDEN (:func:`dx_split_eligible`): in every call on an
# architecture in DX_SPLIT_WHOLE_ARCHES, and in a call of fewer than DW_STREAM_MIN_CHUNKS chunks on one in
# DX_SPLIT_WHOLE_FEW_CHUNKS_ARCHES -- there the weight-gradient accumulate shares the dX GEMM's stream
# (:func:`dw_side_stream`), so nothing else fills the last wave; in a longer call the side stream's accumulate does.
# Elsewhere a whole chunk keeps its full items.  Bitwise: the same K slices and per-element K order on both widths.
DX_SPLIT_ARCHES = (
    "sm_100a",
    "sm_103a",
    "sm_107a",
)
DX_SPLIT_LONG_RING_ARCHES = (
    "sm_103a",
    "sm_107a",
)  # architectures whose long-chunk ring (``_st3``) also takes the split (on sm_100a it ran slower at the power limit; on
#    sm_107a only an explicit ``stages`` pin selects the ring)
DX_SPLIT_WHOLE_ARCHES: tuple[str, ...] = (
    "sm_103a",
)  # whole-tile chunks below RASTER_RULE_MIN_HIDDEN split in every call
DX_SPLIT_WHOLE_FEW_CHUNKS_ARCHES: tuple[str, ...] = (
    "sm_100a",
    "sm_107a",
)  # ... only in a call of fewer than DW_STREAM_MIN_CHUNKS chunks
DX_TOKEN_TILE = 512  # rows of a whole dX token tile (:func:`dx_whole_tiles`)
# Swapped dX tile (``_swab``): dX^T = W^T dz^T, W's 128 hidden columns of a CTA on the MMA's M and the chunk's
# 512-token tile on its N (two 256-token blocks), C stored per thread.  On an architecture listed here it runs a chunk
# of whole 512-token tiles of a cross-entropy loss call of >= DW_STREAM_MIN_CHUNKS chunks (:func:`dx_swab_rule`), ahead
# of the split-tail rule and of the H >= RASTER_RULE_MIN_HIDDEN base form.  Bitwise: the same bf16 products summed
# over the same K slices in the same K order.
DX_SWAB_ARCHES: tuple[str, ...] = ("sm_103a", "sm_107a")
_TUNING_KNOBS = {
    "logits": ("group_m",),
    "dx": ("k_slices", "tile_n", "stages", "split", "swap_ab"),
    "dw": ("group_m", "epi_store", "group_n"),
}
_STAGE_RE = re.compile(
    r"(?P<base>" + "|".join(sorted(BASE_STAGES, key=len, reverse=True)) + r")"
    r"(?P<mcnt>_mcnt)?(?P<s>_s)?(?:_tn(?P<tile>\d+))?(?:_st(?P<stages>\d+))?(?P<split>_split)?(?P<swab>_swab)?"
    r"(?P<gn>_gn)?(?P<tma>_tma)?(?P<fold>"
    + re.escape(DW_FOLD_SUFFIX)
    + r")?(?P<dcnt>_dcnt)?(?P<tau>_tau)?"
)
STAGE_KNOBS = (
    "count",
    "sliced",
    "tile_n",
    "stages",
    "split",
    "swab",
    "blocked",
    "epi_store",
    "fold",
    "dcnt",
    "temperature",
)
# The zero-gradient row skip of the log-probability backward (``_dcnt``, :func:`zero_dlogp_partition`): the backward
# orders each chunk's rows so that the rows whose upstream gradient ``dlogp`` is nonzero come first and holds their
# number per chunk in an int32 device cell (``CNT``); the ``_dcnt`` form of a GEMM bounds its work by that cell at the
# launch shape of the chunk's full row count (no read-back, one launch sequence, CUDA-graph capturable).  The dz arm
# skips the work items whose pair of row tiles starts at or past the count (their rows keep what they held: never
# read), the weight-gradient accumulate and bf16 fused cast run ``ceil(count / 64)`` of its K steps (one at least on a
# first chunk; none leaves the accumulator as it was, and the cast writes ``bf16(g * WS)``).  The counted forms are
# this package's GEMM template arithmetic with a device row bound: each output element keeps one owner per launch and
# the chunks run in order, so they are deterministic.  The dX GEMM has no counted form here: it computes every row of
# its chunk, as without the skip (the rows past the count read stale ``dz`` and yield ``dX_acc`` rows nothing reads,
# :func:`finalize_dx`).  The bases that have the form (not the accumulate's TMA epilogue; the bf16 fused cast's TMA
# store has it too, :data:`DW_CAST_TMA_DCNT_STAGE`):
DCNT_BASES = (LOGPROB_DZ_STAGE, "gemm_dw_acc", "gemm_dw_cast_bf16")


def stage_variant(
    base: str,
    *,
    count: bool = False,
    sliced: bool = False,
    tile_n: Optional[int] = None,
    stages: Optional[int] = None,
    split: bool = False,
    swab: bool = False,
    blocked: bool = False,
    epi_store: Optional[str] = None,
    fold: bool = False,
    dcnt: bool = False,
) -> str:
    """Stage name of one structural form of ``base``: the rule outputs that select a kernel body, in the fixed suffix
    order ``_mcnt``, ``_s``, ``_tn256``, ``_st<stages>``, ``_split``, ``_swab``, ``_gn``, ``_tma``, ``_fold``, ``_dcnt``; ``split``: the wide
    dX tile with its last wave's trailing items run as half items (:func:`dx_split_rule`); ``swab``: the wide dX tile
    with swapped operands at the table ring depth (:func:`dx_swab_rule`); a default output (the host-bound row
    count, one slice, the wide tile, the table ring depth, the 1-D raster, the default epilogue) adds nothing, so
    ``stage_variant(base)`` is ``base`` itself.  ``count``: the logits GEMM whose valid-row bound is read from device
    memory (chunk 0 of the hidden valid-row count path); ``sliced``: the dX GEMM run as ``k_slices > 1`` K-slice work
    items per tile; ``blocked``: the weight-gradient accumulate / fp32 fused cast on the 2-D blocked raster
    (``group_n`` set); ``epi_store="tma"``: the weight-gradient accumulate's TMA reduce-add or the bf16 fused cast's
    TMA store (:func:`dw_cast_tma_rule`); ``fold``: the fused weight-gradient cast that folds the call's FP32 label
    residuals into each element before its scale (:data:`DW_FOLD_SUFFIX`; every form of the fused cast has one);
    ``dcnt``: the form bounded by the device count of the chunk's live rows
    (:data:`DCNT_BASES`, the zero-gradient row skip; the bf16 fused cast's TMA store has one too,
    :data:`DW_CAST_TMA_DCNT_STAGE`).  The slice count, the raster height and the block width themselves are
    launch scalars (:func:`gemm_scalars`), not part of the name."""
    if base not in BASE_STAGES:
        raise ValueError(f"unknown base stage {base!r}")
    name = base
    if count:
        if base not in ("gemm_logits", "gemm_logits_nostats"):
            raise ValueError(
                f"{base}: the device-count form exists for the logits GEMMs only"
            )
        name += "_mcnt"
    if sliced:
        if base != "gemm_dx":
            raise ValueError(
                f"{base}: the K-slice work-item form exists for gemm_dx only"
            )
        name += "_s"
    if tile_n is not None and int(tile_n) != DX_TILE_WIDE:
        if base != "gemm_dx" or int(tile_n) != DX_TILE_NARROW:
            raise ValueError(
                f"{base}: the only non-default dX tile is {DX_TILE_NARROW}, got {tile_n}"
            )
        name += f"_tn{DX_TILE_NARROW}"
    if stages is not None and int(stages) != DX_WIDE_TILE_STAGES:
        if (
            base != "gemm_dx"
            or int(stages) not in set(DX_LONG_CHUNK_STAGES.values())
            or (tile_n is not None and int(tile_n) != DX_TILE_WIDE)
        ):
            raise ValueError(
                f"{base}: the only ring-depth form is the 512-wide dX tile's {sorted(set(DX_LONG_CHUNK_STAGES.values()))}-deep ring, got {stages} (tile {tile_n})"
            )
        name += f"_st{int(stages)}"
    if split or swab:
        if base != "gemm_dx" or (tile_n is not None and int(tile_n) != DX_TILE_WIDE):
            raise ValueError(
                f"{base}: the split-tail and swapped forms exist for the wide dX tile only"
            )
        if split and swab:
            raise ValueError(
                f"{base}: the split-tail and swapped dX forms exclude each other"
            )
        if swab and stages is not None and int(stages) != DX_WIDE_TILE_STAGES:
            raise ValueError(
                f"{base}: the swapped dX tile runs the table ring depth only"
            )
        name += "_split" if split else "_swab"
    if blocked:
        if base not in DW_BLOCK_BASES:
            raise ValueError(
                f"{base}: the 2-D blocked raster exists for the weight-gradient accumulate and the fp32 fused cast only"
            )
        name += "_gn"
    if epi_store is not None and epi_store != "redsm":
        if base not in ("gemm_dw_acc", "gemm_dw_cast_bf16") or epi_store != "tma":
            raise ValueError(
                f"{base}: the only epilogue variants are the weight-gradient accumulate's TMA reduce-add and the bf16 fused cast's TMA store, got {epi_store!r}"
            )
        name += "_tma"
    if fold:
        if base not in DW_CAST_STAGES:
            raise ValueError(
                f"{base}: the label residual fold form exists for the fused weight-gradient casts {DW_CAST_STAGES} only"
            )
        name += DW_FOLD_SUFFIX
    if dcnt:
        if base not in DCNT_BASES or (
            name.endswith("_tma") and base != "gemm_dw_cast_bf16"
        ):
            raise ValueError(
                f"{base}: the device-count row bound exists for {DCNT_BASES} only (not the accumulate's TMA-epilogue form)"
            )
        name += "_dcnt"
    return name


def stage_form(base: str, *, temperature: bool = False, **knobs: Any) -> str:
    """Stage name of one structural form of ``base`` over every knob of :data:`STAGE_KNOBS` (the inverse of
    :func:`parse_stage`): :func:`stage_variant` of ``knobs``, then ``temperature``: the temperature form
    (:data:`TEMPERATURE_STAGES`, suffix ``_tau`` last) of the log-probability entry's logits GEMM arms, of the
    device-count logits GEMM with the statistics and of ``row_finalize`` -- of these only the ``dz`` arm in a ``_dcnt``
    form (:data:`LOGPROB_DZ_DCNT_TAU_STAGE`: under the zero-gradient row skip a call with a temperature runs it beside
    the counted dW forms, :func:`make_plan_temperature`).  The default path names its stages with
    :func:`stage_variant` alone."""
    name = stage_variant(base, **knobs)
    if temperature:
        if (
            base not in TEMPERATURE_FORM_BASES
            or (base == "gemm_logits" and name != "gemm_logits_mcnt")
            or (knobs.get("dcnt") and base != LOGPROB_DZ_STAGE)
        ):
            raise ValueError(
                f"{base}: the temperature form exists for gemm_logits_lbl, gemm_logits_dz (also counted, _dcnt), the "
                f"device-count gemm_logits (count=True) and row_finalize only, got {name!r}"
            )
        name += "_tau"
    return name


@functools.lru_cache(maxsize=1024)
def _parse_stage(stage: str) -> tuple[str, tuple[tuple[str, Any], ...]]:
    """:func:`parse_stage` with the knobs as an immutable tuple: the stage names of the records are a fixed set, so the
    regular expression and the :func:`stage_form` round trip run once per name (bounded; a failed parse is not
    remembered)."""
    m = _STAGE_RE.fullmatch(stage)
    if m is None:
        raise ValueError(f"not a stage name of this backend: {stage!r}")
    knobs: dict[str, Any] = dict(
        count=bool(m["mcnt"]),
        sliced=bool(m["s"]),
        tile_n=int(m["tile"]) if m["tile"] else None,
        stages=int(m["stages"]) if m["stages"] else None,
        split=bool(m["split"]),
        swab=bool(m["swab"]),
        blocked=bool(m["gn"]),
        epi_store="tma" if m["tma"] else None,
        fold=bool(m["fold"]),
        dcnt=bool(m["dcnt"]),
        temperature=bool(m["tau"]),
    )
    if stage_form(m["base"], **knobs) != stage:
        raise ValueError(f"not a stage name of this backend: {stage!r}")
    return m["base"], tuple(knobs.items())


def parse_stage(stage: str) -> tuple[str, dict[str, Any]]:
    """``(base, {count, sliced, tile_n, stages, split, swab, blocked, epi_store, fold, dcnt, temperature})`` of a stage name (the inverse of
    :func:`stage_variant`; the knob keys are ``STAGE_KNOBS``)."""
    base, knobs = _parse_stage(stage)
    return base, dict(knobs)


def base_stage(stage: str) -> str:
    """The base stage a (variant) stage name instantiates."""
    return _parse_stage(stage)[0]


def gemm_op(stage: str) -> str:
    """``"logits"`` / ``"dx"`` / ``"dw"``: the GEMM a (variant) stage name instantiates (``ValueError`` for a row
    kernel)."""
    base = base_stage(stage)
    if base in LOGITS_BASES:
        return "logits"
    if base == "gemm_dx":
        return "dx"
    if base == "gemm_dw_acc" or base in DW_CAST_STAGES:
        return "dw"
    raise ValueError(f"{stage!r} is not a GEMM stage")


# The ``_fold`` forms of the fused weight-gradient casts (:data:`DW_FOLD_SUFFIX`): one per form of the fused cast -- the
# bf16 cast per thread and through TMA, each counted too (:data:`DCNT_BASES`), and the fp32 cast on the 1-D and the
# 2-D blocked raster.  :data:`GEMM_STAGES` lists them once the registry carries their programs; the host names them
# through this tuple (:func:`_gemm_form`), so a plan and the reference engine run them either way.
DW_FOLD_STAGES = (
    stage_variant("gemm_dw_cast_bf16", fold=True),
    stage_variant("gemm_dw_cast_bf16", fold=True, dcnt=True),
    stage_variant("gemm_dw_cast_bf16", epi_store="tma", fold=True),
    stage_variant("gemm_dw_cast_bf16", epi_store="tma", fold=True, dcnt=True),
    stage_variant("gemm_dw_cast_f32", fold=True),
    stage_variant("gemm_dw_cast_f32", blocked=True, fold=True),
)
_GEMM_FORMS = frozenset(GEMM_STAGES) | frozenset(DW_FOLD_STAGES)


def dw_fold_twin(stage: str) -> str | None:
    """The ``_fold`` form (:data:`DW_FOLD_STAGES`) of a fused weight-gradient cast form, ``None`` for any other stage
    (the dW fold's row programs too, whether or not the registry's stage grammar knows their names yet)."""
    if stage in (DW_LABEL_INDEX_STAGE, DW_LABEL_FOLD_STAGE):
        return None
    if base_stage(stage) not in DW_CAST_STAGES:
        return None
    base, knobs = parse_stage(stage)
    twin = stage_form(base, **dict(knobs, fold=True))
    return twin if twin in _DW_FOLD_SET else None


def _gemm_form(stage: str) -> bool:
    """Whether ``stage`` names a GEMM form of this backend: a stage of :data:`GEMM_STAGES` or a ``_fold`` form of the
    fused weight-gradient cast (:data:`DW_FOLD_STAGES`)."""
    return stage in _GEMM_FORMS


def _dw_fold_stage(stage: str) -> bool:
    """Whether ``stage`` is a ``_fold`` form of the fused weight-gradient cast (:data:`DW_FOLD_STAGES`)."""
    return stage in _DW_FOLD_SET


_DW_FOLD_SET = frozenset(DW_FOLD_STAGES)


def dw_fold_plain(stage: str) -> str:
    """The plain twin of a ``_fold`` form (:data:`DW_FOLD_STAGES`): the same name without :data:`DW_FOLD_SUFFIX`."""
    if not _dw_fold_stage(stage):
        raise ValueError(
            f"{stage!r} is not a _fold form of the fused weight-gradient cast"
        )
    base, knobs = parse_stage(stage)
    return stage_form(base, **dict(knobs, fold=False))


def _with_fold_order(stages) -> tuple[str, ...]:
    """``stages`` (a registry's launch order) with the dW fold programs it does not list: each ``_fold`` form right
    after its plain twin, then the label index builder and the in-place fold at the end.  A fold program the registry
    lists keeps the registry's place, so the registry's own names keep their order whatever places it gives them."""
    listed = set(stages)
    names: list[str] = []
    for stage in stages:
        names.append(stage)
        twin = None if _dw_fold_stage(stage) else dw_fold_twin(stage)
        if twin is not None and twin not in listed:
            names.append(twin)
    rows = [s for s in (DW_LABEL_INDEX_STAGE, DW_LABEL_FOLD_STAGE) if s not in listed]
    return tuple(dict.fromkeys(names + rows))


# Every stage name this backend plans, in launch order: the registry's :data:`STAGES` with the dW fold programs (the
# ``_fold`` forms of :data:`DW_FOLD_STAGES`, :data:`DW_LABEL_INDEX_STAGE`, :data:`DW_LABEL_FOLD_STAGE`), and the same
# with the temperature forms.  A plan names the fold programs it launches whether or not the registry carries them
# (:attr:`Plan.stages`); a record without them refuses the plans that need them (:func:`prepare_lm_head_det_loss`).
STAGE_ORDER = _with_fold_order(STAGES)
STAGE_ORDER_WITH_TEMPERATURE = _with_fold_order(STAGES_WITH_TEMPERATURE)
# the dW fold programs' tensors: a ``_fold`` form reads its plain twin's tensors (the count cell of a counted one) and
# the fold operands, the label index builder writes the index, the in-place fold folds an FP32 accumulator ``ACC``
STAGE_TENSORS.update(
    {
        stage: (*STAGE_TENSORS[dw_fold_plain(stage)], *DW_FOLD_TENSORS)
        for stage in DW_FOLD_STAGES
    }
)
STAGE_TENSORS[DW_LABEL_INDEX_STAGE] = ("FL_LAB", "FL_XMAP", "FL_OFF", "FL_ENT")
STAGE_TENSORS[DW_LABEL_FOLD_STAGE] = ("ACC", *DW_FOLD_TENSORS)


def raster_variant(
    hidden: int, rows_c: int, arch: Optional[str]
) -> Optional[tuple[Optional[int], Optional[int]]]:
    """``(logits group_m, weight-gradient group_m)`` the raster rules select for a chunk -- ``None`` in a slot = that
    GEMM's default raster, ``None`` altogether = the default raster for both.  At ``H >= RASTER_RULE_MIN_HIDDEN`` a chunk
    of ``>= RASTER_RULE_MIN_ROWS`` rows takes ``RASTER_WIDE_GROUPS[arch]``; below that ``H`` a chunk of
    ``>= LOGITS_LONG_RASTER_MIN_ROWS`` rows takes the logits height ``LOGITS_LONG_RASTER_GROUPS[arch]`` and a chunk of
    ``>= DW_LONG_CHUNK_MIN_ROWS`` rows the weight-gradient height ``DW_LONG_CHUNK_GROUP_M``, on every supported
    architecture."""
    if arch is None:
        return None
    if int(hidden) >= RASTER_RULE_MIN_HIDDEN:
        groups = RASTER_WIDE_GROUPS.get(arch)
        if groups is None or int(rows_c) < RASTER_RULE_MIN_ROWS:
            return None
        return groups
    logits_group = LOGITS_LONG_RASTER_GROUPS.get(arch)
    if logits_group is None or int(rows_c) < LOGITS_LONG_RASTER_MIN_ROWS:
        logits_group = None
    dw_group = DW_LONG_CHUNK_GROUPS.get(arch)
    if dw_group is None or int(rows_c) < DW_LONG_CHUNK_MIN_ROWS:
        dw_group = None
    if logits_group is None and dw_group is None:
        return None
    return (logits_group, dw_group)


def dx_stages_variant(
    rows_c: int, hidden: int, tile_n: Optional[int], arch: Optional[str]
) -> Optional[int]:
    """The dX operand-ring depth the ring rule selects for a chunk (``None`` = the table depth): ``DX_LONG_CHUNK_STAGES``
    of the architecture for the 512-wide tile at ``>= DW_LONG_CHUNK_MIN_ROWS`` rows below ``RASTER_RULE_MIN_HIDDEN``."""
    st = DX_LONG_CHUNK_STAGES.get(arch) if arch is not None else None
    if (
        st is None
        or int(hidden) >= RASTER_RULE_MIN_HIDDEN
        or int(rows_c) < DW_LONG_CHUNK_MIN_ROWS
    ):
        return None
    if tile_n is not None and int(tile_n) != DX_TILE_WIDE:
        return None
    return int(st)


def _dw_block_group(arch: Optional[str], hidden: Optional[int]) -> Optional[int]:
    """The weight-gradient block width the block rule can select for a record (``None`` = no block form): the
    architecture's ``DW_BLOCK_GROUPS`` entry below ``RASTER_RULE_MIN_HIDDEN`` when it tiles the ``H / 256`` column tiles
    with whole work items and is narrower than the row of items."""
    gn = DW_BLOCK_GROUPS.get(arch) if arch is not None else None
    if gn is None or hidden is None or int(hidden) >= RASTER_RULE_MIN_HIDDEN:
        return None
    n_tiles = int(hidden) // DX_TILE_NARROW
    if gn % DW_ITEM_COLS or n_tiles % gn or gn >= n_tiles:
        return None
    return int(gn)


def dw_block_variant(rows_c: int, hidden: int, arch: Optional[str]) -> Optional[int]:
    """The weight-gradient block width the block rule selects for a chunk (``None`` = the 1-D raster):
    :func:`_dw_block_group` at ``DW_BLOCK_MIN_ROWS .. DW_BLOCK_MAX_ROWS`` rows."""
    gn = _dw_block_group(arch, hidden)
    if gn is None or not (DW_BLOCK_MIN_ROWS <= int(rows_c) <= DW_BLOCK_MAX_ROWS):
        return None
    return gn


def dx_tile_rule(
    rows_c: int,
    hidden: int,
    num_sms: int,
    k_slices: int,
    geometry: "Geometry",
    arch: Optional[str] = None,
) -> int:
    """Column width of the dX GEMM's pair tile for a chunk: ``DX_TILE_WIDE`` unless ``H % 512 != 0``, or the launch's
    wide work items -- ``(row pairs) x (H / 512) x k_slices`` -- are fewer than the device's SM pairs, or (on an
    architecture listed in ``DX_WIDE_MIN_EFF``) a one-slice launch below ``RASTER_RULE_MIN_HIDDEN`` fills the SM pairs'
    waves below that floor -- each takes the ``DX_TILE_NARROW`` form (the K-slice count is decided first, on the narrow
    form's inputs, so ``dX`` is bitwise the same on both tiles).  Deterministic in the shapes, the slice count, the SM
    count and the architecture."""
    if int(hidden) % DX_TILE_WIDE:
        return DX_TILE_NARROW
    ctas = int(geometry.cta_group)
    pairs = geometry.row_tiles(rows_c, ctas) // ctas
    items = pairs * (int(hidden) // DX_TILE_WIDE) * max(1, int(k_slices))
    device_pairs = max(1, int(num_sms) // ctas)
    if items < device_pairs:
        return DX_TILE_NARROW
    floor = DX_WIDE_MIN_EFF.get(arch) if arch is not None else None
    if (
        floor is not None
        and int(k_slices) == 1
        and int(hidden) < RASTER_RULE_MIN_HIDDEN
        and items / (-(-items // device_pairs) * device_pairs) < floor
    ):
        return DX_TILE_NARROW
    return DX_TILE_WIDE


def dx_split_rule(
    rows_c: int,
    hidden: int,
    num_sms: int,
    k_slices: int,
    geometry: "Geometry",
    arch: Optional[str],
    tile_n: Optional[int],
    stages: Optional[int] = None,
) -> int:
    """Wide dX items of a chunk run as half items (``F``, 0 = none): on an architecture in ``DX_SPLIT_ARCHES``, the
    wide tile's ``W = (row pairs) x (H / 512) x k_slices`` items leave ``r = W mod P`` items in the last wave of the
    ``P`` SM pairs; ``0 < r <= P / 2`` splits those ``r`` (the half items fill the wave's idle pairs).  A chunk on the
    long-chunk ring (``stages``) splits only on an architecture in ``DX_SPLIT_LONG_RING_ARCHES``.  Deterministic in the
    shapes, the slice count, the SM count and the architecture."""
    if arch not in DX_SPLIT_ARCHES or (
        tile_n is not None and int(tile_n) != DX_TILE_WIDE
    ):
        return 0
    if (
        stages is not None
        and int(stages) != DX_WIDE_TILE_STAGES
        and arch not in DX_SPLIT_LONG_RING_ARCHES
    ):
        return 0
    wide, pairs = dx_wide_items(rows_c, hidden, num_sms, k_slices, geometry)
    r = wide % pairs
    return r if 0 < r <= pairs // 2 else 0


def dx_wide_items(
    rows_c: int, hidden: int, num_sms: int, k_slices: int, geometry: "Geometry"
) -> tuple[int, int]:
    """The wide dX tile's work items ``W = (row pairs) x (H / 512) x k_slices`` of a chunk and the SM pairs ``P``."""
    ctas = int(geometry.cta_group)
    wide = (
        (geometry.row_tiles(rows_c, ctas) // ctas)
        * (int(hidden) // DX_TILE_WIDE)
        * max(1, int(k_slices))
    )
    return wide, max(1, int(num_sms) // ctas)


def dx_whole_tiles(rows_c: int, hidden: int, tile_n: Optional[int]) -> bool:
    """The chunk runs the wide tile and its rows are a whole number of ``DX_TOKEN_TILE`` token tiles."""
    if (tile_n is not None and int(tile_n) != DX_TILE_WIDE) or int(
        hidden
    ) % DX_TILE_WIDE:
        return False
    return int(rows_c) > 0 and int(rows_c) % DX_TOKEN_TILE == 0


def dx_split_eligible(
    rows_c: int,
    hidden: int,
    arch: Optional[str],
    tile_n: Optional[int],
    num_chunks: Optional[int] = None,
) -> bool:
    """The chunk may take the split-tail rule (:func:`dx_split_rule`): a chunk that is not a whole number of
    ``DX_TOKEN_TILE`` token tiles always; a chunk of whole token tiles only below ``RASTER_RULE_MIN_HIDDEN``, in every call
    on an architecture in ``DX_SPLIT_WHOLE_ARCHES`` and in a call of ``num_chunks < DW_STREAM_MIN_CHUNKS`` chunks on one
    in ``DX_SPLIT_WHOLE_FEW_CHUNKS_ARCHES`` (``None``: the call's chunk count is unknown -- no)."""
    if not dx_whole_tiles(rows_c, hidden, tile_n):
        return True
    if int(hidden) >= RASTER_RULE_MIN_HIDDEN:
        return False
    if arch in DX_SPLIT_WHOLE_ARCHES:
        return True
    return (
        arch in DX_SPLIT_WHOLE_FEW_CHUNKS_ARCHES
        and num_chunks is not None
        and int(num_chunks) < DW_STREAM_MIN_CHUNKS
    )


def dx_swab_rule(
    rows_c: int,
    hidden: int,
    arch: Optional[str],
    tile_n: Optional[int],
    ce_loss: bool = False,
    num_chunks: Optional[int] = None,
) -> bool:
    """The swapped dX tile runs a chunk of whole ``DX_TOKEN_TILE`` token tiles (wide tile) of a cross-entropy loss call
    (``ce_loss``: the loss entry point with objective ``"ce"``; the policy objective and the log-probability entry point
    keep the other forms) of ``num_chunks >= DW_STREAM_MIN_CHUNKS`` chunks on an architecture in ``DX_SWAB_ARCHES``."""
    return (
        arch in DX_SWAB_ARCHES
        and bool(ce_loss)
        and num_chunks is not None
        and int(num_chunks) >= DW_STREAM_MIN_CHUNKS
        and dx_whole_tiles(rows_c, hidden, tile_n)
    )


def gemm_tuning_default() -> dict[str, dict[str, Any]]:
    """Default of ``gemm_tuning`` (``{}``): no explicit GEMM knob, the per-chunk instance rules choose every form."""
    return {}


def _resolve_gemm_tuning(gemm_tuning) -> dict[str, dict[str, Any]]:
    """Validated copy of an explicit GEMM knob set (``None`` = :func:`gemm_tuning_default`)."""
    if gemm_tuning is None:
        return gemm_tuning_default()
    if not isinstance(gemm_tuning, dict):
        raise ValueError("gemm_tuning must be a dict {GEMM: {knob: value}}")
    out: dict[str, dict[str, Any]] = {}
    for op, knobs in gemm_tuning.items():
        if op not in _TUNING_KNOBS:
            raise ValueError(
                f"gemm_tuning: unknown GEMM {op!r}; one of {sorted(_TUNING_KNOBS)}"
            )
        if not isinstance(knobs, dict) or set(knobs) - set(_TUNING_KNOBS[op]):
            raise ValueError(
                f"gemm_tuning[{op!r}] must be a dict over the knobs {_TUNING_KNOBS[op]}, got {knobs!r}"
            )
        out[op] = {
            k: None if v is None else (str(v) if k == "epi_store" else int(v))
            for k, v in knobs.items()
        }
    return out


def _tuning_key(tuning: dict[str, dict[str, Any]]) -> tuple:
    if not tuning:  # the default (no explicit knob): every call's key
        return ()
    return tuple(
        (op, tuple(sorted(knobs.items()))) for op, knobs in sorted(tuning.items())
    )


@dataclass(frozen=True)
class ChunkVariants:
    """The instance knobs of one chunk's GEMMs as the rules (or the explicit knobs) resolved them; ``None`` = the
    default form of the base stage."""

    logits_group_m: Optional[int] = None
    dx_tile_n: Optional[int] = None  # None = DX_TILE_WIDE
    dx_stages: Optional[int] = None  # None = the table ring depth
    dx_split: Optional[int] = (
        None  # None = no split-tail; F = the wide items run as half items (dx_split_rule)
    )
    dx_swab: bool = False  # the swapped dX tile (dx_swab_rule)
    dw_group_m: Optional[int] = None
    dw_epi_store: Optional[str] = None
    dw_group_n: Optional[int] = None  # None = the 1-D raster
    dw_cast_tma: bool = (
        False  # the deferred bf16 cast's TMA epilogue (dw_cast_tma_rule; last chunk)
    )


# the default instance knobs of a plan without per-chunk variants (:meth:`Plan.variants_of`): frozen, so one instance
# serves every such plan and chunk
_NO_VARIANTS = ChunkVariants()


def chunk_variants(
    rows_c: int,
    hidden: int,
    num_sms: int,
    k_slices: int,
    geometry: "Geometry",
    arch: Optional[str],
    tuning: Optional[dict[str, dict[str, Any]]] = None,
    num_chunks: Optional[int] = None,
    ce_loss: bool = False,
) -> ChunkVariants:
    """Per-chunk instance knobs: the explicit ``tuning`` knob when present (``None`` pins the default), else the rule
    of a registered program's architecture (``arch``; ``None`` -- the reference path -- plans the base stages).
    ``num_chunks`` is the call's chunk count (the whole-chunk split rule of :func:`dx_split_eligible`); ``ce_loss``: the
    call is a cross-entropy loss call (the swap rule :func:`dx_swab_rule`)."""
    tuning = tuning or {}
    logits_t, dx_t, dw_t = (tuning.get(op, {}) for op in ("logits", "dx", "dw"))
    raster = raster_variant(hidden, rows_c, arch)
    logits_g = (
        logits_t["group_m"]
        if "group_m" in logits_t
        else (raster[0] if raster else None)
    )
    dw_g = dw_t["group_m"] if "group_m" in dw_t else (raster[1] if raster else None)
    if "tile_n" in dx_t:
        tile = dx_t["tile_n"]
    else:
        tile = (
            dx_tile_rule(rows_c, hidden, num_sms, k_slices, geometry, arch)
            if arch is not None
            else None
        )
    if "stages" in dx_t:
        stages = dx_t["stages"]
    else:
        stages = (
            dx_stages_variant(rows_c, hidden, tile, arch) if arch is not None else None
        )
    # the swapped tile runs the table ring depth: an explicit ``stages`` other than it, like an explicit ``split``
    # (``None`` included), keeps the pinned form and turns the swap rule off; with ``swap_ab=True`` it is an error
    stages_off_table = (
        "stages" in dx_t
        and dx_t["stages"] is not None
        and int(dx_t["stages"]) != DX_WIDE_TILE_STAGES
    )
    if "swap_ab" in dx_t:
        # an explicit ``swap_ab=True`` applies to every chunk (as an explicit ``split`` does): a chunk whose resolved
        # form cannot run the swapped tile is an error here, not a missing stage at bind time
        swab = bool(dx_t["swap_ab"])
        if swab and arch is not None and arch not in DX_SWAB_ARCHES:
            raise ValueError(
                f"gemm_tuning dx swap_ab=True: {arch} has no swapped dX program (architectures "
                f"{', '.join(DX_SWAB_ARCHES)})"
            )
        if swab and stages_off_table:
            raise ValueError(
                f"gemm_tuning dx swap_ab=True: the swapped dX tile runs the {DX_WIDE_TILE_STAGES}-deep table ring "
                f"only, got stages={dx_t['stages']}"
            )
        if swab and tile is not None and int(tile) != DX_TILE_WIDE:
            how = (
                "pinned"
                if "tile_n" in dx_t
                else "selected by the tile rule (the wide items do not fill the SM pairs)"
            )
            hint = (
                f"H={int(hidden)} has no wide tile (H % {DX_TILE_WIDE} != 0)"
                if int(hidden) % DX_TILE_WIDE
                else f"pin tile_n={DX_TILE_WIDE} as well"
            )
            raise ValueError(
                f"gemm_tuning dx swap_ab=True: the swapped dX form exists for the {DX_TILE_WIDE}-column tile only, "
                f"but the chunk of {int(rows_c)} rows resolves tile_n={int(tile)} ({how}); {hint}"
            )
    else:
        swab = (
            arch is not None
            and "split" not in dx_t
            and not stages_off_table
            and dx_swab_rule(rows_c, hidden, arch, tile, ce_loss, num_chunks)
        )
    if "split" in dx_t:
        split = 0 if dx_t["split"] is None else int(dx_t["split"])
    elif swab:
        split = 0  # the swapped tile takes precedence over the split-tail rule
    elif arch is None or not dx_split_eligible(rows_c, hidden, arch, tile, num_chunks):
        split = 0  # a chunk of whole token tiles keeps its full items where its half items cost more at the power limit
    else:
        split = dx_split_rule(
            rows_c, hidden, num_sms, k_slices, geometry, arch, tile, stages
        )
    if swab:
        stages = None  # the swapped tile runs the table ring depth
    if split and swab:
        raise ValueError(
            "gemm_tuning: the dX split-tail and swapped forms exclude each other"
        )
    epi = dw_t.get(
        "epi_store"
    )  # no rule selects an epilogue form (the SM103 TMA reduce-add rule was retired): explicit pins only
    if "group_n" in dw_t:
        gn = dw_t["group_n"]
    else:
        gn = dw_block_variant(rows_c, hidden, arch) if arch is not None else None
    return ChunkVariants(
        logits_group_m=None if logits_g is None else int(logits_g),
        dx_tile_n=None if tile is None or int(tile) == DX_TILE_WIDE else int(tile),
        dx_stages=None
        if stages is None or int(stages) == DX_WIDE_TILE_STAGES
        else int(stages),
        dx_split=int(split) if split else None,
        dx_swab=bool(swab),
        dw_group_m=None if dw_g is None else int(dw_g),
        dw_epi_store=None if epi in (None, "redsm") else str(epi),
        dw_group_n=None if gn in (None, 0) else int(gn),
    )


def reachable_variants(bases, arch: str, dx_max: int) -> set[str]:
    """Every structural form the per-chunk rules can select on ``arch`` from the base GEMM stages ``bases`` for a record
    that serves ``dx_max`` dX slices (:func:`dx_max_slices`); a program is complete for an entry when it registers them.
    The forms do not depend on the call geometry (``H`` / ``V`` and the rules' numeric outputs are launch scalars), so a
    record serves every admissible geometry with them."""
    st_long = DX_LONG_CHUNK_STAGES.get(arch)
    blocked = arch in DW_BLOCK_GROUPS
    out: set[str] = set()
    for base in bases:
        if base in ("gemm_logits", "gemm_logits_nostats"):
            # the device-count form of the hidden valid-row count path (chunk 0 at the buffer extent min(chunk, T))
            out.add(stage_variant(base, count=True))
        elif base == "gemm_dx":
            for sliced in (False, True) if int(dx_max) > 1 else (False,):
                for tile in (DX_TILE_WIDE, DX_TILE_NARROW):
                    out.add(stage_variant(base, sliced=sliced, tile_n=tile))
                if st_long is not None:
                    out.add(
                        stage_variant(
                            base, sliced=sliced, tile_n=DX_TILE_WIDE, stages=st_long
                        )
                    )
                if arch in DX_SPLIT_ARCHES:
                    for st in (None, st_long):
                        out.add(
                            stage_variant(base, sliced=sliced, stages=st, split=True)
                        )
                if arch in DX_SWAB_ARCHES:
                    out.add(stage_variant(base, sliced=sliced, swab=True))
        elif base in DW_BLOCK_BASES and blocked:
            out.add(stage_variant(base, blocked=True))
        elif base == "gemm_dw_cast_bf16" and arch in DW_CAST_TMA_MAX_ROWS:
            out.add(stage_variant(base, epi_store="tma"))
    return out


# Accepted spellings of the same host value (kernel side -> host side).
CONTRACT_ALIASES = {
    "num_rows": "T",
    "total_rows": "T",
    "hidden": "H",
    "vocab": "V",
    "chunk_size": "chunk",
    "num_vocab_tiles": "num_tiles",
    "vocab_tiles": "num_tiles",
    "objective": "mode",
    "grad_scale": "g",
    "scale": "g",
    "src": "acc",
    "dst": "out",
    "z_c": "z",
    "logits": "z",
    "dz": "z",
    "dz_c": "z",
    "dlogits": "z",
    "dlogp": "d_in",
    "y": "labels",
    "targets": "labels",
    "weights": "loss_weights",
    "w": "loss_weights",
}


@dataclass(frozen=True)
class Geometry:
    stats_tile: int
    row_tile: int
    cta_group: int
    k_block: int
    cast_vec: int
    vocab_multiple: int
    hidden_multiple: int
    ld_multiple: int
    labels_dtype: torch.dtype
    logits_cluster_ctas: int = 2
    dx_cluster_ctas: int = 2
    dw_cluster_ctas: int = 2
    logits_item_cols: int = 256
    dx_item_cols: int = 256
    dw_item_cols: int = 256
    logits_group_m: int = 32
    dx_group_m: int = 16
    dw_group_m: int = 8

    @classmethod
    def from_record(cls, record: Optional[dict[str, Any]]) -> "Geometry":
        raw = dict(GEOMETRY_DEFAULTS)
        if record is not None:
            declared = record.get("geometry", {})
            unknown = sorted(set(declared) - set(GEOMETRY_DEFAULTS))
            if unknown:
                raise ValueError(f"registry record: unknown geometry fields {unknown}")
            raw.update(declared)
        for name in GEOMETRY_DEFAULTS:
            if name == "labels_dtype" or (
                name in _GEOMETRY_OPTIONAL and raw[name] is None
            ):
                continue
            if isinstance(raw[name], bool) or int(raw[name]) < 1:
                raise ValueError(
                    f"registry record: geometry {name} must be a positive integer"
                )
        if raw["labels_dtype"] not in LABEL_DTYPES:
            raise ValueError(
                f"registry record: geometry labels_dtype must be one of {sorted(LABEL_DTYPES)}"
            )
        return cls(
            **{
                name: int(raw[name])
                for name in GEOMETRY_DEFAULTS
                if name != "labels_dtype" and name not in _GEOMETRY_OPTIONAL
            },
            labels_dtype=LABEL_DTYPES[raw["labels_dtype"]],
        )

    def row_tiles(self, rows: int, cluster_ctas: Optional[int] = None) -> int:
        """``ceil(rows / row_tile)`` rounded up to a multiple of the cluster's CTA count (default ``cta_group``: the
        pair takes adjacent row tiles; a wider cluster takes as many)."""
        ctas = self.cta_group if cluster_ctas is None else int(cluster_ctas)
        tiles = -(-int(rows) // self.row_tile)
        return -(-tiles // ctas) * ctas

    def cluster_ctas_of(self, stage: str) -> Optional[int]:
        """CTAs per cluster of a GEMM stage (``None`` for the row kernels and the casts)."""
        base = base_stage(stage) if _gemm_form(stage) else stage
        if base in LOGITS_BASES:
            return self.logits_cluster_ctas
        if base == "gemm_dx":
            return self.dx_cluster_ctas
        if base == "gemm_dw_acc" or base in DW_CAST_STAGES:
            return self.dw_cluster_ctas
        return None

    def k_iters(self, rows_c: int) -> int:
        return -(-int(rows_c) // self.k_block)


class _TemperatureGeometry(Geometry):
    """The geometry a call with a temperature binds with: a temperature GEMM form declares the clusters of its base
    stage (:meth:`Geometry.cluster_ctas_of` reads :data:`GEMM_STAGES`, which lists no temperature form)."""

    def cluster_ctas_of(self, stage: str) -> Optional[int]:
        if stage in TEMPERATURE_GEMM_STAGES:
            stage = base_stage(stage)
        return super().cluster_ctas_of(stage)

    @classmethod
    def of(cls, geometry: Geometry) -> "_TemperatureGeometry":
        return cls(**{f.name: getattr(geometry, f.name) for f in fields(geometry)})


DEFAULT_GEOMETRY = Geometry.from_record(None)


# ---------------------------------------------------------------------------
# Device / registry queries
# ---------------------------------------------------------------------------


def arch_for(device: Optional[torch.device] = None) -> Optional[str]:
    """Architecture tag of ``device`` (``None`` when unsupported or without CUDA)."""
    if not torch.cuda.is_available():
        return None
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type != "cuda":
        return None
    return SUPPORTED_COMPUTE_CAPABILITIES.get(torch.cuda.get_device_capability(device))


def record_for(device: Optional[torch.device] = None) -> tuple[str, dict[str, Any]]:
    """``(module_name, record)`` registered for ``device`` (the architecture's sole record, see
    :func:`cake_jit.select_module`); raises when absent."""
    arch = arch_for(device)
    if arch is None:
        raise ValueError(
            "the chunked LM-head + loss kernels require compute capability 10.0, 10.3 or 10.7"
        )
    name = select_module(arch)
    return name, MODULES[name]


def record_abi(record: dict[str, Any]) -> str:
    abi = str(record.get("abi", ABI_CONTRACT))
    if abi not in SUPPORTED_ABIS:
        raise NotImplementedError(f"unsupported host binding profile {abi!r}")
    return abi


def dx_stage(
    k_slices: int,
    tile_n: Optional[int] = None,
    stages: Optional[int] = None,
    split: bool = False,
    swab: bool = False,
) -> str:
    """Stage name of the dX GEMM run as ``k_slices`` K-slice work items per output tile (the ``_s`` form above one;
    ``tile_n`` = the pair tile's column width, ``None`` / ``DX_TILE_WIDE`` = the wide default; ``stages`` = the
    operand-ring depth, ``None`` = the table depth)."""
    if not 1 <= int(k_slices) <= DX_K_SLICES_MAX:
        raise ValueError(
            f"the dX GEMM runs 1 .. {DX_K_SLICES_MAX} K slices per tile, got {k_slices}"
        )
    return stage_variant(
        "gemm_dx",
        sliced=int(k_slices) > 1,
        tile_n=tile_n,
        stages=stages,
        split=split,
        swab=swab,
    )


def dx_max_slices(stages) -> int:
    """Largest slice count the registered stages serve: ``DX_K_SLICES_MAX`` when the K-sliced form ``DX_SLICED_STAGE``
    is registered (the count is a launch scalar of that one form), else ``1``."""
    return DX_K_SLICES_MAX if DX_SLICED_STAGE in stages else 1


def gemm_scalars(
    stage: str,
    geometry: "Geometry",
    *,
    hidden: int,
    vocab: int,
    rows_c: int,
    k_slices: int = 1,
    group_m: Optional[int] = None,
    group_n: Optional[int] = None,
    first_chunk: int = 1,
    ws_slab: int = 0,
) -> dict[str, int]:
    """The launch scalars ``GEMM_SCALARS`` of one GEMM stage from the record geometry, the call geometry and the rules'
    outputs: ``group_m`` (row tiles; ``None`` = the GEMM's default height ``<gemm>_group_m``), ``group_n`` (the
    weight-gradient block width in column TILES, :func:`dw_block_variant`; ``None`` = the 1-D raster), ``k_slices`` of
    the dX GEMM.  The logits GEMM always stores (``first_chunk`` 0 = no accumulate), the dX GEMM always stores its chunk's
    rows (1); ``first_chunk`` / ``ws_slab`` are taken from the arguments for the weight-gradient / dX GEMM only.  The
    form of ``stage`` must agree with the scalars (the ``_s`` form with ``k_slices > 1``, the ``_gn`` form with a
    ``group_n``).  A pure function of its arguments, remembered per argument tuple (bounded; a rejected tuple is not
    remembered); every call returns a fresh dict."""
    return dict(
        _gemm_scalars(
            stage,
            geometry,
            hidden,
            vocab,
            rows_c,
            k_slices,
            group_m,
            group_n,
            first_chunk,
            ws_slab,
        )
    )


@functools.lru_cache(maxsize=4096)
def _gemm_scalars(
    stage: str,
    geometry: "Geometry",
    hidden: int,
    vocab: int,
    rows_c: int,
    k_slices: int,
    group_m: Optional[int],
    group_n: Optional[int],
    first_chunk: int,
    ws_slab: int,
) -> dict[str, int]:
    _base, knobs = parse_stage(stage)
    op = gemm_op(stage)
    hidden, vocab, rows_c = int(hidden), int(vocab), int(rows_c)
    item_rows = int(getattr(geometry, f"{op}_cluster_ctas"))
    item_cols = int(getattr(geometry, f"{op}_item_cols"))
    ldc = vocab if op == "logits" else hidden
    if ldc % item_cols:
        raise ValueError(
            f"{stage}: N = {ldc} is not a multiple of the {item_cols}-column work item"
        )
    n_items = ldc // item_cols
    gm = int(getattr(geometry, f"{op}_group_m")) if group_m is None else int(group_m)
    if gm < 1:
        raise ValueError(f"{stage}: group_m must be positive, got {group_m}")
    if bool(knobs["blocked"]) != (group_n is not None):
        raise ValueError(
            f"{stage}: the 2-D blocked form takes a group_n and the 1-D raster none, got group_n={group_n}"
        )
    if group_n is None:
        gn = n_items
    else:
        if op != "dw" or int(group_n) < DW_ITEM_COLS or int(group_n) % DW_ITEM_COLS:
            raise ValueError(
                f"{stage}: group_n = {group_n} is not a positive multiple of the {DW_ITEM_COLS}-tile weight-gradient work item"
            )
        gn = int(group_n) // DW_ITEM_COLS
        if gn > n_items or n_items % gn:
            raise ValueError(
                f"{stage}: group_n = {group_n} does not divide the {n_items} column items of N = {ldc}"
            )
    ks = int(k_slices)
    if op == "dw":
        if ks != 1:
            raise ValueError(f"{stage}: the weight-gradient GEMM is not K-sliced")
        k_iters = geometry.k_iters(rows_c)
        return dict(
            M=vocab,
            m_tiles=geometry.row_tiles(vocab, item_rows),
            k_iters=k_iters,
            first_chunk=int(bool(first_chunk)),
            ws_slab=0,
            ldc=ldc,
            k_slices=1,
            k_slice_iters=k_iters,
            group_m=gm,
            group_n=gn,
        )
    k_total = hidden if op == "logits" else vocab
    k_block = int(geometry.k_block)
    if k_total % k_block:
        raise ValueError(
            f"{stage}: K = {k_total} is not a multiple of the K step {k_block}"
        )
    k_iters = k_total // k_block
    if op == "logits":
        if ks != 1:
            raise ValueError(f"{stage}: the logits GEMM is not K-sliced")
    elif not 1 <= ks <= DX_K_SLICES_MAX or bool(knobs["sliced"]) != (ks > 1):
        raise ValueError(
            f"{stage}: the K-sliced form runs 2 .. {DX_K_SLICES_MAX} slices and the plain form one, got k_slices={k_slices}"
        )
    if ks > k_iters:
        raise ValueError(f"{stage}: {ks} K slices over {k_iters} K steps")
    if ks > 1 and dx_slices_fit(ks, k_iters) != ks:
        raise ValueError(
            f"{stage}: {ks} K slices of {-(-k_iters // ks)} K steps over {k_iters} K steps leave the last slice "
            "without a K step"
        )
    return dict(
        M=rows_c,
        m_tiles=geometry.row_tiles(rows_c, item_rows),
        k_iters=k_iters,
        first_chunk=0 if op == "logits" else 1,
        ws_slab=int(ws_slab) if op == "dx" else 0,
        ldc=ldc,
        k_slices=ks,
        k_slice_iters=-(-k_iters // ks) if ks > 1 else k_iters,
        group_m=gm,
        group_n=gn,
    )


def wave_efficiency(
    rows_c: int,
    hidden: int,
    num_sms: int,
    k_slices: int,
    geometry: "Geometry",
    resident: Optional[int] = None,
) -> float:
    """Fraction of the last persistent wave of the dX GEMM that carries work: ``items / (ceil(items / clusters) * clusters)``
    with ``clusters`` = the co-resident ``dx_cluster_ctas``-wide clusters (``resident``; ``None`` = one per SM group of
    that width, the rule of the two-CTA cluster)."""
    ctas = geometry.dx_cluster_ctas
    clusters = (
        max(1, int(num_sms) // ctas) if resident is None else max(1, int(resident))
    )
    items = (
        (geometry.row_tiles(rows_c, ctas) // ctas)
        * (int(hidden) // geometry.hidden_multiple)
        * int(k_slices)
    )
    return items / (-(-items // clusters) * clusters)


def dx_slices_fit(k_slices: int, k_iters: int) -> int:
    """The slice count that runs ``k_slices`` requested slices over ``k_iters`` K steps with every slice holding at least
    one step (the reduction form's launch contract ``k_slice_iters * (k_slices - 1) < k_iters`` with ``k_slice_iters =
    ceil(k_iters / k_slices)``): ``ceil(k_iters / ceil(k_iters / k_slices))`` -- ``k_slices`` itself unless the
    ceil-sized slices cover ``K`` with fewer of them (e.g. 3 requested over 4 steps run as 2)."""
    ks, k = max(1, int(k_slices)), max(1, int(k_iters))
    ksi = -(-k // ks)
    return -(-k // ksi)


def recommended_k_slices(
    rows_c: int,
    hidden: int,
    num_sms: int,
    max_slices: int,
    geometry: "Geometry",
    resident: Optional[int] = None,
    vocab: Optional[int] = None,
) -> int:
    """Slice count of the dX GEMM for a chunk of ``rows_c`` rows: the ``S`` in ``[1, max_slices]`` with the best
    wave efficiency net of ``K_SLICE_PENALTY`` per extra slab.  Deterministic in the shapes, the SM count and the
    device's co-resident cluster count (:func:`cluster_resident`).  ``vocab`` (the dX GEMM's K = V; every planner
    passes it) fits the count to the K steps (:func:`dx_slices_fit`); ``None`` = the wave rule alone."""
    best, best_score = (
        1,
        wave_efficiency(rows_c, hidden, num_sms, 1, geometry, resident),
    )
    for s in range(2, max(1, int(max_slices)) + 1):
        score = wave_efficiency(
            rows_c, hidden, num_sms, s, geometry, resident
        ) - K_SLICE_PENALTY * (s - 1)
        if score > best_score + 1e-9:
            best, best_score = s, score
    if vocab is None:
        return best
    return dx_slices_fit(best, int(vocab) // int(geometry.k_block))


def cluster_resident(
    device: Optional[torch.device], cluster_ctas: int, num_sms: int
) -> int:
    """Co-resident clusters of ``cluster_ctas`` CTAs at one CTA per SM on ``device``: the SM pairs for the two-CTA
    cluster (the source launcher's rule).  Every registered launch is one or two CTAs wide; a wider cluster is
    rejected.  The dX slice rule takes it as ``resident``."""
    cluster_ctas = int(cluster_ctas)
    if cluster_ctas <= 2:
        return max(1, int(num_sms) // max(1, cluster_ctas))
    raise ValueError(
        f"the co-resident count of {cluster_ctas}-CTA clusters is not supported: every registered launch is one or two CTAs wide"
    )


def capped_k_slices(
    k_slices: int, cap: Optional[int], vocab: int, geometry: "Geometry"
) -> int:
    """A chunk's dX slice count under the cap ``cap`` (``None``: unchanged): above it, ``cap`` fitted to the K steps
    (:func:`dx_slices_fit`, never above ``cap``).  The zero-weight split (:func:`forward_loss`) caps its chunk loop at
    the largest slice count of the same call without the split, so its K-slice workspace never outgrows that call's."""
    if cap is None or int(k_slices) <= int(cap):
        return int(k_slices)
    return dx_slices_fit(max(1, int(cap)), int(vocab) // int(geometry.k_block))


def dx_slices_max(
    rows: int,
    *,
    hidden: int,
    vocab: int,
    chunk: int,
    num_sms: int,
    dx_max: int,
    geometry: "Geometry",
    resident: Optional[int],
    explicit_k: Optional[int] = None,
    cap: Optional[int] = None,
) -> int:
    """The largest dX slice count over the chunks of a chunk loop of ``rows`` rows without building the plan:
    :func:`make_plan`'s slice rule (an explicit ``k_slices`` knob ``explicit_k`` wins; ``cap``: its ``dx_slices_cap``);
    1 without K slicing.  :attr:`Plan.dx_ws_slabs` is this minus one."""
    if explicit_k is not None:
        return int(explicit_k)
    if int(dx_max) <= 1 or int(rows) <= 0:
        return 1
    return max(
        capped_k_slices(
            recommended_k_slices(
                rows_c, hidden, num_sms, dx_max, geometry, resident, vocab=vocab
            ),
            cap,
            vocab,
            geometry,
        )
        for _, rows_c in plan_chunks(int(rows), int(chunk))
    )


def _dx_reduce(values: dict[str, Any]) -> None:
    """Add the K-slice slabs into the chunk's rows of ``dX_acc`` in fixed slab order (host side, in place)."""
    out, ws, rows_c, k = (
        values["acc"],
        values["ws"],
        int(values["rows_c"]),
        int(values["k_slices"]),
    )
    for slab in range(k - 1):
        out.add_(ws[slab, :rows_c])


# --------------------------------------------------------------------------- valid-row compaction

# The switches below are keyword arguments of the entry points (``None`` = the documented default, the constant each
# ``*_default()`` returns); this module reads no environment variable.  The public wrapper
# (``cake_pplx.cake_lm_head_det_train``) owns the A/B environment variables of these switches and passes the resolved values
# down.


def logprob_dz_default() -> bool:
    """Default of ``logprob_dz`` (``True``; the log-probability backward): each chunk's recompute is one
    ``gemm_logits_dz`` launch whose epilogue writes the row gradient ``dz`` in place of the logits where the record
    registers that arm; ``False`` (or a record without it) recomputes the logits with ``gemm_logits_nostats`` and forms
    ``dz`` with ``row_grad`` (bitwise the same ``dz``, hence the same ``dX`` / ``dW``)."""
    return True


def logprob_lbl_default() -> bool:
    """Default of ``logprob_lbl`` (``True``; the log-probability forward): each chunk's logits GEMM is
    ``gemm_logits_lbl``, which writes the row statistics and the logit at the label column alone (the one element
    ``row_finalize`` reads) where the record registers that arm; ``False`` (or a record without it) writes the chunk's
    whole logits with ``gemm_logits`` (bitwise the same ``lse`` / ``logp``)."""
    return True


def _resolve_logprob_dz(logprob_dz) -> bool:
    return logprob_dz_default() if logprob_dz is None else bool(logprob_dz)


def _resolve_logprob_lbl(logprob_lbl) -> bool:
    return logprob_lbl_default() if logprob_lbl is None else bool(logprob_lbl)


def _logprob_arm(
    record: Optional[dict[str, Any]], stages: tuple, stage: str, switch: bool
) -> bool:
    """Whether a log-probability plan runs the logits GEMM arm ``stage`` (:data:`LOGPROB_DZ_STAGE` /
    :data:`LOGPROB_LBL_STAGE`): its resolved switch is on and a registered program registers the arm (otherwise the
    plan keeps the stages the arm replaces, bitwise the same outputs).  Resolved once per prepared binding."""
    return bool(switch) and record is not None and stage in stages


def _logprob_arm_temperature(
    record: Optional[dict[str, Any]],
    stages: tuple,
    stage: str,
    switch: bool,
    *,
    temperature: bool = False,
) -> bool:
    """Whether a log-probability plan runs the logits GEMM arm ``stage`` (:data:`LOGPROB_DZ_STAGE` /
    :data:`LOGPROB_LBL_STAGE`): its resolved switch is on and a registered program registers the arm (otherwise the
    plan keeps the stages the arm replaces, bitwise the same outputs).  Resolved once per prepared binding.

    ``temperature`` (the call has one; a registered program): the arm's temperature form is the only kernel that
    serves the call, so the switch must be on (``ValueError`` otherwise) and a record without that form raises
    ``NotImplementedError`` naming it -- never a silent fallback to the stages without the temperature."""
    if not temperature or record is None:
        return bool(switch) and record is not None and stage in stages
    if not switch:
        raise ValueError(
            f"a temperature runs the logits GEMM arm {stage!r}: its switch must stay on"
        )
    tau_stage = stage_form(stage, temperature=True)
    if tau_stage not in stages:
        raise NotImplementedError(
            f"the registered program {record.get('arch')!r} lacks the temperature stage {tau_stage!r} "
            f"(registered: {stages})"
        )
    return True


def compact_rows_default() -> bool:
    """Default of ``compact_rows`` (``True``): chunk over the valid rows only when some labels are ignored."""
    return True


def fuse_dw_cast_default() -> bool:
    """Default of ``fuse_dw_cast`` (``True``): the last chunk's weight-gradient GEMM runs in the backward with the upstream
    scale and the output cast fused into its epilogue (:data:`DW_CAST_STAGES`); ``False`` accumulates every chunk into
    the FP32 ``dW_acc`` and casts it with ``scale_cast`` (bitwise the same ``dW``)."""
    return True


def _resolve_fuse(fuse_dw_cast) -> bool:
    return fuse_dw_cast_default() if fuse_dw_cast is None else bool(fuse_dw_cast)


def dx_finalize_default() -> bool:
    """Default of ``dx_finalize`` (``True``): the K-slice slabs of a sliced dX GEMM are added by the ``slab_sum`` kernel
    and a compacted call's ``dX`` output is written by the ``scale_cast_scatter_bf16`` kernel
    (:data:`DX_FINALIZE_STAGES`); ``False`` adds the slabs with in-place ``add_`` launches on the host and casts,
    zero-fills and ``index_copy_``-scatters the compact rows (bitwise the same ``dX``).  Resolved once per forward; the
    backward follows the forward's choice through the saved valid-row mask."""
    return True


def _resolve_dx_finalize(dx_finalize) -> bool:
    return dx_finalize_default() if dx_finalize is None else bool(dx_finalize)


DW_STREAM_MODES = (
    "0",
    "1",
    "auto",
)  # the normalised ``dw_stream`` modes: never / every multi-chunk call / the chunk rule (:func:`dw_stream_mode`)
DW_STREAM_MIN_CHUNKS = 3  # the side stream pays one cross-stream join per chunk and overlaps only the chunks before a deferred last one
# ``torch.utils._python_dispatch._disable_current_modes`` (private; None on a torch without it): every active torch
# dispatch mode popped for a block -- the per-device / per-thread state below is formed under it, and an entry runs
# under it inside selective activation checkpointing (:func:`_selective_checkpoint_modes`)
_DISABLE_MODES = getattr(_torch_dispatch, "_disable_current_modes", None)


def _modes_off():
    """A context that pops every active torch dispatch mode for its block (a no-op without the private torch API)."""
    return contextlib.nullcontext() if _DISABLE_MODES is None else _DISABLE_MODES()


# the per-thread, per-device host state of the calls (:func:`_thread_state`)
_THREAD_STATE = threading.local()


def _thread_state(name: str) -> dict:
    """The calling thread's per-device dict ``name`` of the calls' host state -- ``"dw_streams"`` (device index ->
    (side stream, fork event), :func:`_dw_stream`), ``"cells"`` / ``"pair_cells"`` (device index -> (pinned int32
    [1] / [2] cell, event), :func:`_hidden_count_cell` / :func:`_hidden_count_pair_cell`), ``"arange"`` (device
    index -> the growing int32 constant 1, 2, ..,
    :func:`_hidden_count_arange`) and ``"arange_streams"`` (device index -> the raw streams the constant was recorded
    on).  None is a tensor of a workspace or a binding.  Calls of different threads on one
    device (each on its own stream) never share a stream, an event, a cell or the constant: one thread's call cannot
    re-record another's fork event, overwrite its count before the read, or reallocate the constant its queued
    kernels read; one thread runs one call at a time."""
    state = getattr(_THREAD_STATE, name, None)
    if state is None:
        state = {}
        setattr(_THREAD_STATE, name, state)
    return state


def dw_stream_mode(dw_stream: Optional[Union[bool, str]] = None) -> str:
    """The ``dw_stream`` keyword as its mode: ``"0"`` (never), ``"1"`` (every multi-chunk call) or ``"auto"`` (the
    default: calls of at least :data:`DW_STREAM_MIN_CHUNKS` chunks, :func:`dw_side_stream`).  ``None`` and ``"auto"``
    select the default, ``True`` / ``"1"`` every multi-chunk call, ``False`` / ``"0"`` never; any other value is a
    ``ValueError``.  A pure normaliser of the keyword (idempotent on a mode); nothing is read from the environment."""
    if dw_stream is None:
        return "auto"
    if isinstance(dw_stream, bool):
        return "1" if dw_stream else "0"
    if isinstance(dw_stream, str):
        value = dw_stream.strip().lower()
        if value in DW_STREAM_MODES:
            return value
    raise ValueError(
        f"dw_stream must be None, True, False or one of {DW_STREAM_MODES}, got {dw_stream!r}"
    )


def dw_side_stream(
    num_chunks: int, dw_stream: Optional[Union[bool, str]] = None
) -> bool:
    """Whether a call of ``num_chunks`` chunks under the ``dw_stream`` keyword (or its mode, :func:`dw_stream_mode`;
    ``None`` = the ``auto`` rule) launches each chunk's weight-gradient accumulate GEMM on the per-device
    side stream: forked right after the chunk's ``row_grad`` (``dz`` is ready; the accumulate depends on it alone, not
    on the dX GEMM launched next) and joined before the next chunk touches the chunk buffer and before the call returns,
    so the accumulate's CTAs fill the tail wave of the chunk's dX GEMM instead of queueing behind it (GLM-class 4096-row
    chunks: 768 dX work items on 76 CTA pairs = 11 waves at 0.919 fill).  Measured on the same device in one process
    (ratio of the step's GPU span to the single-stream step): four-chunk calls 0.991 / 0.995 cross-entropy / policy
    (SM103) and 0.998 / 0.995 (SM100), eight-chunk 2048-row calls 0.996 / 0.993; two-chunk calls pay the join without an
    overlap gain (0.999 / 1.002) and a one-chunk call defers its only accumulate to the backward -- hence the ``auto``
    rule of :data:`DW_STREAM_MIN_CHUNKS` chunks.  Kernels, buffers, launch order per kernel and numerics are unchanged
    (the dX GEMM writes the dX rows / slabs, the accumulate reads the same ``dz`` and read-modify-writes ``dW_acc``;
    each kernel keeps its own order): only the launch stream differs, so every output is bitwise the single-stream
    path's.  The side stream and its fork event are per thread and per device (:func:`_thread_state`): calls of
    different threads on one device never share them."""
    n = int(num_chunks)
    if n <= 1:
        return False
    mode = dw_stream_mode(dw_stream)
    if mode == "0":
        return False
    if mode == "1":
        return True
    return n >= DW_STREAM_MIN_CHUNKS


def _dw_stream(index: int) -> tuple:
    """The calling thread's ``(side stream, fork event)`` of device ``index`` (created on first use; never part of a
    binding or a workspace)."""
    streams = _thread_state("dw_streams")
    pair = streams.get(index)
    if pair is None:
        pair = streams[index] = (
            torch.cuda.Stream(device=index),
            torch.cuda.Event(),
        )
    return pair


def hidden_count_default() -> bool:
    """Default of ``hidden_count`` (``True``; ``cake`` backend, compacted calls): the valid-row index is formed on the
    device and chunk 0's row gather (:data:`HIDDEN_COUNT_STAGE`) and logits GEMM (its ``_mcnt`` variant, its work
    bounded by the count read from device memory) are launched before the count reaches the host through a pinned cell
    and a CUDA event (:func:`_hidden_count_begin`); ``False`` counts and indexes on the host before the first launch
    (:func:`valid_rows`; bitwise the same outputs).  Resolved once per call."""
    return True


def compaction_index(
    labels: torch.Tensor,
    *,
    valid: Optional[torch.Tensor] = None,
    pos: Optional[torch.Tensor] = None,
    idx_full: Optional[torch.Tensor] = None,
    ar: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The valid-row compaction on the device (no host synchronization): ``valid = labels >= 0``, ``pos`` = its
    inclusive int32 scan and ``idx_full[k] = searchsorted(pos, k + 1)`` -- the ascending original row of the ``k``-th
    valid row for ``k < count`` (``== valid.nonzero()``) and ``T`` for every slot after it, ``count = pos[T - 1]``.
    Pre-allocated outputs (``valid`` bool ``[T]``, ``pos`` int32 ``[T]``, ``idx_full`` int64 ``[T]``) and the int32
    constant ``ar = 1, 2, ..`` (``>= T`` entries; a cached prefix) keep the call at three kernels.  Returns
    ``(valid, pos, idx_full)``."""
    T = int(labels.numel())
    if ar is None:
        ar = torch.arange(1, T + 1, dtype=torch.int32, device=labels.device)
    valid = torch.ge(labels, 0, out=valid) if valid is not None else labels >= 0
    pos = (
        torch.cumsum(valid, 0, dtype=torch.int32, out=pos)
        if pos is not None
        else torch.cumsum(valid, 0, dtype=torch.int32)
    )
    idx_full = (
        torch.searchsorted(pos, ar[:T], out=idx_full)
        if idx_full is not None
        else torch.searchsorted(pos, ar[:T])
    )
    return valid, pos, idx_full


def _hidden_count_cell(index: int) -> tuple:
    """The calling thread's ``(pinned int32 [1] cell, event)`` of device ``index``: the count's copy target and the
    event behind it, reused by the thread's calls (each reads its count before the next call)."""
    cells = _thread_state("cells")
    pair = cells.get(index)
    if pair is None:
        # thread state, not part of a call: formed outside active torch dispatch modes (see _device_constants)
        with _modes_off():
            pair = cells[index] = (
                torch.empty((1,), dtype=torch.int32, pin_memory=True),
                torch.cuda.Event(),
            )
    return pair


def _hidden_count_pair_cell(index: int) -> tuple:
    """The calling thread's ``(pinned int32 [2] cell, event)`` of device ``index``: the hidden count of a zero-weight
    split (:func:`_hidden_count_begin` with ``loss_weights``), whose two counts travel in one copy."""
    cells = _thread_state("pair_cells")
    pair = cells.get(index)
    if pair is None:
        # thread state, not part of a call: formed outside active torch dispatch modes (see _device_constants)
        with _modes_off():
            pair = cells[index] = (
                torch.empty((2,), dtype=torch.int32, pin_memory=True),
                torch.cuda.Event(),
            )
    return pair


def _hidden_count_arange(index: int, T: int) -> torch.Tensor:
    """The calling thread's int32 constant ``1, 2, ..`` of device ``index`` with at least ``T`` entries (no kernel per
    call; grown by doubling), recorded on the current stream so a replaced constant is not reused before the
    kernels queued on it have read it.  The allocator keeps every recorded stream until the constant is freed, so
    each stream is recorded once per constant (``"arange_streams"``), not once per call.  Thread state, not part of
    a call: formed and recorded outside active torch dispatch modes (see :func:`_device_constants`; the backward's
    recomputation of a checkpoint runs on the autograd engine's thread)."""
    aranges = _thread_state("arange")
    recorded = _thread_state("arange_streams")
    ar = aranges.get(index)
    if ar is None or ar.numel() < T:
        cap = max(int(T), 2 * (0 if ar is None else int(ar.numel())))
        with _modes_off():
            ar = aranges[index] = torch.arange(
                1, cap + 1, dtype=torch.int32, device=torch.device("cuda", index)
            )
        recorded[index] = set()
    seen = recorded[index]
    raw = _current_raw_stream(index)
    if raw not in seen:
        with _modes_off():
            ar.record_stream(torch.cuda.current_stream(index))
        seen.add(raw)
    return ar


class _TemperatureCountState:
    """The temperature state of a :class:`_HiddenCount` (a call with a temperature,
    :func:`_hidden_count_begin_temperature`): ``tau_c`` the FP32 [T] compact temperature of the valid rows in order
    (``tau[idx_full[k]]``, clamped past the count), filled on the device before chunk 0's GEMM read it; the later
    chunks bind it too.  A plain base class: a typed class default (``None``), not a dataclass field, so the count of
    a call without a temperature is built as before; the temperature prologue sets it on its count."""

    tau_c: Optional[torch.Tensor] = None


@dataclass
class _HiddenCount(_TemperatureCountState):
    """One call's hidden valid-row count prologue: chunk 0's buffers (written before the count is known), the
    compaction outputs and the count once it was read back (:meth:`finish`)."""

    rows0: int  # the buffer extent min(chunk, T): rows of the chunk-0 buffers, M of the device-count GEMM
    stats: bool  # the logits GEMM form launched (True: with the row statistics)
    stage: str  # the device-count logits stage launched
    group_m: Optional[
        int
    ]  # the raster rule's height at the buffer extent (a launch scalar; None = the default)
    valid: torch.Tensor  # bool [T]
    idx_full: torch.Tensor  # int64 [T]: the valid rows in order, then T
    count_host: torch.Tensor  # the pinned int32 [1] cell the count is copied into
    event: Any  # the CUDA event recorded behind that copy
    logits: torch.Tensor = field(
        repr=False
    )  # bf16 [rows0, V]: chunk 0's z on the rows < min(count, rows0) (the later rows: HIDDEN_COUNT_STAGE)
    stats_buf: torch.Tensor = field(repr=False)  # fp32 [rows0, num_tiles, 2]
    x_c: torch.Tensor = field(
        repr=False
    )  # bf16 [rows0, H]: chunk 0's gathered X rows, exact zeros after the count
    count: Optional[int] = None
    # the zero-weight split (:func:`gradient_index`; ``None`` / 0 without it): ``zero_pos`` the inclusive int32 scan of
    # the zero-weight mask (released once :meth:`zero_index` formed the index), ``arange`` the int32 constant
    # ``1, 2, ..``, ``zero_count`` the zero-weight row count (read back with the gradient-row count) and ``zero_rows``
    # the formed index
    zero_pos: Optional[torch.Tensor] = field(default=None, repr=False)
    arange: Optional[torch.Tensor] = field(default=None, repr=False)
    zero_count: int = 0
    zero_rows: Optional[torch.Tensor] = field(default=None, repr=False)
    split: bool = False

    def finish(self) -> int:
        """Wait for the count -- the compaction kernels and the 4-byte copy (8 bytes: both counts of a zero-weight
        split); chunk 0's GEMM is already queued -- and read it (once)."""
        if self.count is None:
            self.event.synchronize()
            self.count = int(self.count_host[0])
            if self.split:
                self.zero_count = int(self.count_host[1])
        return self.count

    def zero_index(self) -> Optional[torch.Tensor]:
        """The ascending int64 index of the zero-weight rows of a zero-weight split (``None``: no such row, or no
        split), formed on the device from the counts already read back (no synchronization); the scan it reads goes
        back to the allocator once the index is formed."""
        # the one readback of both counts (the gradient-row index usually read it first)
        if self.count is None:
            self.finish()
        if self.zero_pos is not None:
            if self.zero_count:
                self.zero_rows = torch.searchsorted(
                    self.zero_pos, self.arange[: self.zero_count]
                )
            self.zero_pos = None
        return self.zero_rows

    @property
    def num_rows(self) -> int:
        return int(self.valid.numel())

    def row_index(self) -> Optional[torch.Tensor]:
        """The compact int64 row index: ``None`` when every row is valid, empty when every row is ignored."""
        count = self.finish()
        return None if count == self.num_rows else self.idx_full[:count]


def hidden_count_chunks_admit(
    rows: int, chunk: int, *, loss_call: bool = False, arch: Optional[str] = None
) -> bool:
    """The chunk rule of the hidden valid-row count: a call of :data:`HIDDEN_COUNT_MIN_CHUNKS` chunks or more, or --
    ``loss_call``, a call of the loss entry without the zero-weight split -- a one-chunk call in the row window
    :data:`HIDDEN_COUNT_LOSS_ROWS_BY_ARCH` gives ``arch`` (``None``, a check ahead of the record lookup: the window
    of any architecture)."""
    rows, chunk = int(rows), int(chunk)
    if rows <= 0:
        return False
    if (rows + chunk - 1) // chunk >= HIDDEN_COUNT_MIN_CHUNKS:
        return True
    if not loss_call:
        return False
    if arch is None:
        windows = list(HIDDEN_COUNT_LOSS_ROWS_BY_ARCH.values())
    else:
        window = HIDDEN_COUNT_LOSS_ROWS_BY_ARCH.get(arch)
        windows = [] if window is None else [window]
    return any(lo <= rows <= min(chunk, hi) for lo, hi in windows)


def hidden_count_eligible(
    problem: "Problem",
    X: torch.Tensor,
    record: Optional[dict[str, Any]],
    module_name: Optional[str],
    *,
    stats: bool,
    loss_call: bool = False,
) -> bool:
    """Whether a compacted call runs the hidden valid-row count: a registered program with the gather kernel and the
    device-count form of chunk 0's logits GEMM (its raster height at the buffer extent ``min(chunk, T)`` is a launch
    scalar), a call of
    :data:`HIDDEN_COUNT_MIN_CHUNKS` chunks or more (``ceil(T / chunk) >= 3``: one- and two-chunk calls cannot hide the
    path's fixed host cost behind chunk 0's logits GEMM and run 5-16 % slower with it) or, ``loss_call`` (the loss
    entry without the zero-weight split), a one-chunk call in the record architecture's row window
    (:data:`HIDDEN_COUNT_LOSS_ROWS_BY_ARCH`, :func:`hidden_count_chunks_admit`), an ``X`` the GEMM reads in
    place -- a 16-byte row pitch (no contiguous copy) and a 16-byte-aligned base -- and a toolchain whose code for the
    record's architecture runs the hidden count's schedule (:func:`cake_jit.toolchain_runs_hidden_count`: not nvcc
    13.0.x for sm_103a).  Every other call takes the shipped :func:`valid_rows` path."""
    rows, chunk = int(problem.num_rows), int(problem.chunk)
    if (
        record is None
        or module_name is None
        or rows <= 0
        or not hidden_count_chunks_admit(
            rows, chunk, loss_call=loss_call, arch=record["arch"]
        )
        or problem.x_copy
        or X.data_ptr() % 16
    ):
        return False
    if not toolchain_runs_hidden_count(record["arch"]):
        return False
    stages = registered_stages(module_name)
    stage = stage_variant("gemm_logits" if stats else "gemm_logits_nostats", count=True)
    return HIDDEN_COUNT_STAGE in stages and stage in stages


def hidden_count_eligible_temperature(
    problem: "Problem",
    X: torch.Tensor,
    record: Optional[dict[str, Any]],
    module_name: Optional[str],
    *,
    stats: bool,
) -> bool:
    """:func:`hidden_count_eligible` of a call with a temperature (:attr:`Problem.temperature`): the same rules, with
    the temperature form of the device-count GEMM with the statistics (:data:`HIDDEN_LOGITS_TAU_STAGE`; the forward
    only -- there is no stats-free device-count form with a temperature, so a recount takes the host count)."""
    if not stats:
        return False
    rows, chunk = int(problem.num_rows), int(problem.chunk)
    if (
        record is None
        or module_name is None
        or rows <= 0
        or (rows + chunk - 1) // chunk < HIDDEN_COUNT_MIN_CHUNKS
        or problem.x_copy
        or X.data_ptr() % 16
    ):
        return False
    if not toolchain_runs_hidden_count(record["arch"]):
        return False
    stages = registered_stages_with_temperature(module_name)
    return HIDDEN_COUNT_STAGE in stages and HIDDEN_LOGITS_TAU_STAGE in stages


def _hidden_count_begin(
    problem: "Problem",
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    record: dict[str, Any],
    module_name: str,
    stats: bool,
    loss_weights: Optional[torch.Tensor] = None,
) -> _HiddenCount:
    """Queue the device compaction, chunk 0's row gather and chunk 0's device-count logits GEMM of a compacted call
    without the valid-row count on the host; the count is read back asynchronously (:meth:`_HiddenCount.finish`).

    Order: (1) chunk 0's buffers at the buffer extent ``rows0 = min(chunk, T)`` -- the BF16 ``[rows0, V]`` logits
    buffer, its row statistics and the BF16 ``[rows0, H]`` gather buffer -- and the compaction outputs; (2) the two
    launches are bound (argument plans, grids: host work only, nothing enqueued yet); (3) ``labels >= 0`` -> ``cumsum``
    -> ``searchsorted`` (:func:`compaction_index`), the count's ``copy_(non_blocking=True)`` into the pinned cell and
    the event behind it; (4) the gather (rows ``< count`` of ``X`` in valid-row order, exact zeros after) and the GEMM
    (``M`` / ``m_tiles`` / the raster rule at ``rows0``; it runs the work items of the 256-row pairs below
    ``min(count, rows0)`` alone, :data:`HIDDEN_COUNT_STAGE`) are launched.  The caller resolves the plan on the count
    afterwards and skips chunk 0's gather and GEMM (:attr:`Plan.hidden_count`).

    ``loss_weights`` (the zero-weight split of a policy call, :func:`gradient_index`): the counted rows are the gradient
    rows ``(labels >= 0) & (loss_weights != 0)`` (``valid`` holds their mask); the zero-weight row count travels in
    the same pinned copy (8 bytes) and :meth:`_HiddenCount.zero_index` forms their index after the readback."""
    device = X.device
    index = int(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    geometry = Geometry.from_record(record)
    T, H, V, C = (
        int(problem.num_rows),
        int(problem.hidden),
        int(problem.vocab),
        int(problem.chunk),
    )
    rows0 = min(C, T)
    num_tiles = -(-V // geometry.stats_tile)
    logits = torch.empty((rows0, V), dtype=torch.bfloat16, device=device)
    stats_buf = torch.empty((rows0, num_tiles, 2), dtype=torch.float32, device=device)
    x_c = torch.empty((rows0, H), dtype=torch.bfloat16, device=device)
    Xd, Wd = X.detach(), W.detach()
    split = loss_weights is not None
    count_host, event = (_hidden_count_pair_cell if split else _hidden_count_cell)(
        index
    )
    ar = _hidden_count_arange(index, T)
    valid = torch.empty((T,), dtype=torch.bool, device=device)
    pos = torch.empty(((2 if split else 1) * T,), dtype=torch.int32, device=device)
    idx_full = torch.empty((T,), dtype=torch.int64, device=device)
    count_dev = pos[T - 1 : T]
    ld = int(Xd.stride(0))
    raster = raster_variant(H, rows0, record["arch"])
    group_m = None if raster is None else raster[0]
    stage = stage_variant("gemm_logits" if stats else "gemm_logits_nostats", count=True)
    common: dict[str, Any] = {name: None for name in COMMON_TENSORS}
    common.update({name: 0 for name in COMMON_SCALARS})
    common.update(
        T=T, H=H, V=V, chunk=C, num_tiles=num_tiles, loss_div=1.0, rows_c=rows0
    )
    # the kernel addresses X by base pointer + ld_x_words: its storage span (padding columns included) as ONE contiguous
    # int32 alias, so a padded-pitch X passes the launch shim's contiguity check without a copy
    gather = dict(
        common,
        x=Xd.as_strided(((T - 1) * ld + H,), (1,)).view(torch.int32),
        idx_lo=idx_full.view(torch.int32),
        count=count_dev,
        out=x_c.view(torch.int32),
        ld_x_words=ld // 2,
        row_vecs=H // geometry.cast_vec,
        num_rows=rows0,
    )
    gemm = dict(
        common,
        A=x_c,
        B=Wd,
        C=logits,
        STATS_OUT=stats_buf,
        WS=count_dev,
        **gemm_scalars(
            stage, geometry, hidden=H, vocab=V, rows_c=rows0, group_m=group_m
        ),
    )
    keys = ((HIDDEN_COUNT_STAGE, "hidden"), (stage, "hidden"))
    launches = _bind_all(
        record,
        module_name,
        keys,
        {keys[0]: gather, keys[1]: gemm},
        device,
        geometry,
    )
    if split:
        # the gradient-row mask goes to ``valid`` (the fused dX finalize's mask); the zero-weight mask is a temporary
        gradient_index(
            labels,
            loss_weights,
            grad=valid,
            zero=torch.empty((T,), dtype=torch.bool, device=device),
            pos=pos,
            ar=ar,
            idx_full=idx_full,
        )
        count_host.copy_(
            pos[T - 1 :: T], non_blocking=True
        )  # both counts in one copy: gradient rows, zero-weight rows
    else:
        compaction_index(labels, valid=valid, pos=pos, idx_full=idx_full, ar=ar)
        count_host.copy_(count_dev, non_blocking=True)
        if rows0 == T:
            # a one-chunk call (the loss entry's row window, :func:`hidden_count_chunks_admit`): its dX finalize reads
            # this scan of ``valid`` (:func:`_row_scan`), so a backward -- a retained graph's second one too -- launches
            # no scan of its own; ``4 T`` bytes, kept with the mask
            setattr(valid, _DEVICE_SCAN_ATTR, pos)
    event.record()
    with _ffi_stream_context(index):
        for key in keys:
            launch = launches[key]
            if launch.prepare is not None:
                launch.prepare(*launch.arguments)
            launch()
    return _HiddenCount(
        rows0=rows0,
        stats=stats,
        stage=stage,
        group_m=group_m,
        valid=valid,
        idx_full=idx_full,
        count_host=count_host,
        event=event,
        logits=logits,
        stats_buf=stats_buf,
        x_c=x_c,
        zero_pos=pos[T:] if split else None,
        arange=ar if split else None,
        split=split,
    )


def _hidden_count_begin_temperature(
    problem: "Problem",
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    record: dict[str, Any],
    module_name: str,
    stats: bool,
    temperature: TemperatureForm = None,
) -> _HiddenCount:
    """:func:`_hidden_count_begin` of a call with a temperature.  Queue the device compaction, chunk 0's row gather
    and chunk 0's device-count logits GEMM of a compacted call without the valid-row count on the host; the count is read back asynchronously (:meth:`_HiddenCount.finish`).

    ``temperature`` (the call's resolved form, :func:`_resolve_temperature`; requires ``stats``): the FP32 ``[T]``
    compact temperature ``tau_c`` is allocated with the chunk-0 buffers (the GEMM's binding captures it) and filled
    behind the count's copy, before the launches: ``tau_c[k] = tau[min(idx_full[k], T - 1)]`` (the valid rows in
    order; the slots past the count, whose ``idx_full`` is ``T``, reach no output) or the scalar's value.  The GEMM is
    the temperature form (:data:`HIDDEN_LOGITS_TAU_STAGE`) with ``row0 = 0``.

    Order: (1) chunk 0's buffers at the buffer extent ``rows0 = min(chunk, T)`` -- the BF16 ``[rows0, V]`` logits
    buffer, its row statistics and the BF16 ``[rows0, H]`` gather buffer -- and the compaction outputs; (2) the two
    launches are bound (argument plans, grids: host work only, nothing enqueued yet); (3) ``labels >= 0`` -> ``cumsum``
    -> ``searchsorted`` (:func:`compaction_index`), the count's ``copy_(non_blocking=True)`` into the pinned cell and
    the event behind it; (4) the gather (rows ``< count`` of ``X`` in valid-row order, exact zeros after) and the GEMM
    (``M`` / ``m_tiles`` / the raster rule at ``rows0``; it runs the work items of the 256-row pairs below
    ``min(count, rows0)`` alone, :data:`HIDDEN_COUNT_STAGE`) are launched.  The caller resolves the plan on the count
    afterwards and skips chunk 0's gather and GEMM (:attr:`Plan.hidden_count`)."""
    device = X.device
    index = int(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    geometry = Geometry.from_record(record)
    T, H, V, C = (
        int(problem.num_rows),
        int(problem.hidden),
        int(problem.vocab),
        int(problem.chunk),
    )
    rows0 = min(C, T)
    num_tiles = -(-V // geometry.stats_tile)
    logits = torch.empty((rows0, V), dtype=torch.bfloat16, device=device)
    stats_buf = torch.empty((rows0, num_tiles, 2), dtype=torch.float32, device=device)
    x_c = torch.empty((rows0, H), dtype=torch.bfloat16, device=device)
    Xd, Wd = X.detach(), W.detach()
    count_host, event = _hidden_count_cell(index)
    ar = _hidden_count_arange(index, T)
    valid = torch.empty((T,), dtype=torch.bool, device=device)
    pos = torch.empty((T,), dtype=torch.int32, device=device)
    idx_full = torch.empty((T,), dtype=torch.int64, device=device)
    count_dev = pos[T - 1 : T]
    ld = int(Xd.stride(0))
    raster = raster_variant(H, rows0, record["arch"])
    group_m = None if raster is None else raster[0]
    stage = stage_variant("gemm_logits" if stats else "gemm_logits_nostats", count=True)
    if temperature is not None:
        if not stats:
            raise ValueError(
                "the hidden valid-row count with a temperature runs the device-count GEMM with the statistics"
            )
        stage = HIDDEN_LOGITS_TAU_STAGE
    # allocated before the binding below captures it; filled on the device behind the compaction
    tau_c = (
        None
        if temperature is None
        else torch.empty((T,), dtype=torch.float32, device=device)
    )
    common: dict[str, Any] = {name: None for name in COMMON_TENSORS}
    common.update({name: 0 for name in COMMON_SCALARS})
    common.update(
        T=T, H=H, V=V, chunk=C, num_tiles=num_tiles, loss_div=1.0, rows_c=rows0
    )
    # the kernel addresses X by base pointer + ld_x_words: its storage span (padding columns included) as ONE contiguous
    # int32 alias, so a padded-pitch X passes the launch shim's contiguity check without a copy
    gather = dict(
        common,
        x=Xd.as_strided(((T - 1) * ld + H,), (1,)).view(torch.int32),
        idx_lo=idx_full.view(torch.int32),
        count=count_dev,
        out=x_c.view(torch.int32),
        ld_x_words=ld // 2,
        row_vecs=H // geometry.cast_vec,
        num_rows=rows0,
    )
    gemm = dict(
        common,
        A=x_c,
        B=Wd,
        C=logits,
        STATS_OUT=stats_buf,
        WS=count_dev,
        **gemm_scalars(
            stage, geometry, hidden=H, vocab=V, rows_c=rows0, group_m=group_m
        ),
    )
    if tau_c is not None:
        # chunk 0: the compact rows 0 .. rows0 - 1
        gemm.update(temperature=tau_c, row0=0)
    keys = ((HIDDEN_COUNT_STAGE, "hidden"), (stage, "hidden"))
    _check_temperature_operands(module_name, keys, {keys[0]: gather, keys[1]: gemm})
    launches = _bind_all(
        record,
        module_name,
        keys,
        {keys[0]: gather, keys[1]: gemm},
        device,
        _TemperatureGeometry.of(geometry),
    )
    compaction_index(labels, valid=valid, pos=pos, idx_full=idx_full, ar=ar)
    count_host.copy_(count_dev, non_blocking=True)
    event.record()
    if tau_c is not None:
        kind, value = temperature
        if kind == "scalar":
            tau_c.fill_(value)
        else:  # idx_full holds T past the count: clamped, those slots reach no output
            torch.index_select(value, 0, idx_full.clamp_max(T - 1), out=tau_c)
    with _ffi_stream_context(index):
        for key in keys:
            launch = launches[key]
            if launch.prepare is not None:
                launch.prepare(*launch.arguments)
            launch()
    hc = _HiddenCount(
        rows0=rows0,
        stats=stats,
        stage=stage,
        group_m=group_m,
        valid=valid,
        idx_full=idx_full,
        count_host=count_host,
        event=event,
        logits=logits,
        stats_buf=stats_buf,
        x_c=x_c,
    )
    hc.tau_c = tau_c
    return hc


def _hidden_count_memory(
    memory: dict[str, Any],
    *,
    num_rows: int,
    hidden: int,
    vocab: int,
    chunk: int,
    stats_tile: int,
) -> dict[str, Any]:
    """The memory report of a call on the hidden valid-row count path: the chunk buffers and the gather buffer exist
    at the buffer extent ``min(chunk, T)`` BEFORE the count is known -- also when the outcome is the uncompacted plan,
    which counts no gather buffer."""
    rows0 = min(int(chunk), max(int(num_rows), 1))
    tiles = -(-int(vocab) // int(stats_tile))
    temporary = dict(memory["temporary"])
    temporary["logits"] = rows0 * int(vocab) * 2
    temporary["stats"] = rows0 * tiles * 2 * 4
    temporary["x_c"] = rows0 * int(hidden) * 2
    out = dict(
        memory,
        temporary=temporary,
        temporary_bytes=sum(temporary.values()),
        gather_bytes=temporary["x_c"],
        hidden_count=True,
    )
    if memory.get("saved_dz_bytes"):
        out["saved_dz_bytes"] = rows0 * int(vocab) * 2
    return out


def _hidden_count_memory_temperature(
    memory: dict[str, Any],
    *,
    num_rows: int,
    hidden: int,
    vocab: int,
    chunk: int,
    stats_tile: int,
    temperature: bool = False,
) -> dict[str, Any]:
    """The memory report of a call on the hidden valid-row count path: the chunk buffers and the gather buffer exist
    at the buffer extent ``min(chunk, T)`` BEFORE the count is known -- also when the outcome is the uncompacted plan,
    which counts no gather buffer.  ``temperature``: the compact temperature is the ``[T]`` FP32 buffer allocated
    before the count (the saved ``[rows]`` view keeps all of it alive) and its gather reads a transient ``[T]`` int64
    clamped index."""
    rows0 = min(int(chunk), max(int(num_rows), 1))
    tiles = -(-int(vocab) // int(stats_tile))
    temporary = dict(memory["temporary"])
    temporary["logits"] = rows0 * int(vocab) * 2
    temporary["stats"] = rows0 * tiles * 2 * 4
    temporary["x_c"] = rows0 * int(hidden) * 2
    accumulators = memory["accumulators"]
    if temperature:
        temporary["temperature_index"] = int(num_rows) * 8
        accumulators = dict(accumulators, temperature_rows=int(num_rows) * 4)
    out = dict(
        memory,
        temporary=temporary,
        temporary_bytes=sum(temporary.values()),
        accumulators=accumulators,
        accumulator_bytes=sum(accumulators.values()),
        gather_bytes=temporary["x_c"],
        hidden_count=True,
    )
    if memory.get("saved_dz_bytes"):
        out["saved_dz_bytes"] = rows0 * int(vocab) * 2
    return out


# The attribute under which :func:`valid_rows` and :func:`gradient_rows` keep, on the bool valid-row mask they return
# (``row_valid``), the host copy of that mask their one synchronization read back (a CUDA call of at most
# :data:`HOST_COUNT_MAX_ROWS` rows): the dX finalize scans it on the host (:func:`_row_scan`).
_HOST_MASK_ATTR = "_cake_host_mask"
# The attribute under which :func:`valid_rows` keeps, on a valid-row index it padded (``extent``), the padded index of
# the extent's rows whose first entries are that index (a view of it): the gather of a plan with a padded A extent
# (:attr:`Plan.a_rows`) reads it to fill every row of the padded gather buffer (:func:`_bind_row_index`).
_PAD_INDEX_ATTR = "_cake_pad_index"
# The attribute under which the hidden valid-row count of a one-chunk call (:func:`_hidden_count_begin`) keeps, on the
# bool valid-row mask it returns, the inclusive int32 scan of that mask its compaction already formed on the device
# (``pos``): the dX finalize reads it (:func:`_row_scan`) instead of scanning the mask again in every backward.
_DEVICE_SCAN_ATTR = "_cake_device_scan"


def _row_scan(row_valid: torch.Tensor) -> torch.Tensor:
    """The inclusive int32 scan of the bool ``[T]`` valid-row mask ``row_valid`` that :func:`scale_cast_scatter` reads
    (:func:`finalize_dx`).  A mask that carries the scan its compaction formed (:data:`_DEVICE_SCAN_ATTR`) gives that
    scan, with no launch.  A mask that carries its host copy (:data:`_HOST_MASK_ATTR`) is scanned on the host and the
    scan goes to the mask's device in one ``4 T``-byte copy, in place of the device's int32 cast, scan-init and scan
    kernels; under a CUDA graph capture (it takes no host copy), from another current device, or for a mask without a
    host copy, the device scans the mask.  All are the integer prefix sum of the same mask: the same scan, so the same
    outputs."""
    formed = getattr(row_valid, _DEVICE_SCAN_ATTR, None)
    if formed is not None:
        return formed
    host = getattr(row_valid, _HOST_MASK_ATTR, None)
    if host is not None:
        device = row_valid.device
        if (
            device.index == torch.cuda.current_device()
            and not torch.cuda.is_current_stream_capturing()
        ):
            # pageable host memory: the copy is staged before it returns, so the host scan may go right away
            return torch.cumsum(host, 0, dtype=torch.int32).to(
                device, non_blocking=True
            )
    return torch.cumsum(row_valid, 0, dtype=torch.int32)


# ``(n, pad)`` -> the host selector of :func:`_pad_select`.  A padded count has ``1 <= n < pad`` with ``n`` in its
# architecture's window and ``pad`` an entry of :data:`A_EXTENT_ROWS_BY_ARCH`, so the keys are bounded: at most
# ``pad - 1`` selectors per extent size, 192 in all on the shipped tables (``n`` 1..10 of 16 entries and 1..182 of
# 256, about 365 KiB).  ``setdefault`` under the GIL: threads that build the same key at once all return the one
# tensor the dict keeps.
_PAD_SELECT: dict[tuple[int, int], torch.Tensor] = {}


def _pad_select(n: int, pad: int) -> torch.Tensor:
    """The host int64 selector ``[min(k, n - 1) for k < pad]``: the ``index_select`` of an ``n``-entry valid-row
    index by it is that index followed by its last entry repeated up to ``pad`` entries (:func:`valid_rows`
    ``extent``).  Built once per ``(n, pad)`` on the CPU whatever the default device, and never written afterwards:
    ``index_select`` reads it into a new tensor, so no caller's tensor aliases it."""
    sel = _PAD_SELECT.get((n, pad))
    if sel is None:
        built = torch.arange(pad, device="cpu", dtype=torch.int64).clamp_(max=n - 1)
        sel = _PAD_SELECT.setdefault((n, pad), built)
    return sel


def valid_rows(
    labels: torch.Tensor, *, mask: bool = False, extent: Optional[tuple[int, str]] = None
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """``(row_index, row_valid)``.  ``row_index`` is ``None`` when every row is valid (or ``T == 0``: the uncompacted
    path, no gather cost), else the ascending int64 index of the valid rows (``labels >= 0``; ``-100`` is the ignore
    index).  Rows with a negative label contribute exactly zero to the loss, ``dX`` and ``dW``, so skipping them is
    exact.  One device synchronization: ``nonzero`` reads its count back once and returns the index with it, so the
    count is the index's length (every row valid: the index is dropped).  ``mask=True`` (the fused dX finalize of a
    call that produces ``dX``) also returns the already materialized bool valid-row mask ``labels >= 0`` (``[T]``;
    :func:`finalize_dx` turns it into the inclusive int32 scan behind the backward's queued GEMMs, not here in the
    synchronization shadow of ``nonzero``); ``None`` whenever ``row_index`` is.  A CUDA call of at most
    :data:`HOST_COUNT_MAX_ROWS` rows reads the mask back instead (the one synchronization) and forms the same index on
    the host, copied back to the labels' device: no count or select kernels; with ``mask=True`` the returned mask
    keeps that host copy (:data:`_HOST_MASK_ATTR`, ``T`` host bytes), which the dX finalize scans on the host
    (:func:`_row_scan`).  ``extent`` (the eager log-probability forms' ``(chunk, arch)``, :func:`_a_extent_of`): such a
    host count whose valid rows take the architecture's padded A extent (the rule of :func:`a_extent_rows`, the
    plan's :attr:`Plan.a_rows`, tested here on the memoized bounds of :func:`_a_extent_bounds`) copies an index of
    the extent's rows instead -- the valid rows, then the last one repeated, one host ``index_select``
    (:func:`_pad_select`) -- and returns its first entries (the same index, a view) carrying the whole
    (:data:`_PAD_INDEX_ATTR`); other counts, and a count on the device, pad nothing."""
    T = int(labels.numel())
    if T == 0:
        return None, None
    valid = labels >= 0
    if T <= HOST_COUNT_MAX_ROWS and labels.is_cuda:
        host = valid.cpu()
        index = host.nonzero().squeeze(1)
        n = int(index.numel())
        if n == T:
            return None, None
        if mask:
            setattr(valid, _HOST_MASK_ATTR, host)
        if extent is not None:
            lo, hi, pad = _a_extent_bounds(extent[0], extent[1])
            if lo <= n <= hi and n < pad:
                # the padded index in the same one copy: the gather fills the padded A extent's rows from it
                padded = index.index_select(0, _pad_select(n, pad)).to(
                    labels.device, non_blocking=True
                )
                index = padded[:n]
                setattr(index, _PAD_INDEX_ATTR, padded)
                return index, (valid if mask else None)
        # pageable host memory: the copy is staged before it returns, so the host index may go right away
        return index.to(labels.device, non_blocking=True), (valid if mask else None)
    index = valid.nonzero().squeeze(1)
    if int(index.numel()) == T:
        return None, None
    return index, (valid if mask else None)


def valid_row_index(
    labels: torch.Tensor, *, extent: Optional[tuple[int, str]] = None
) -> Optional[torch.Tensor]:
    """The valid-row index of :func:`valid_rows` alone (``None`` when every row is valid; ``extent`` as there)."""
    return valid_rows(labels, extent=extent)[0]


# --------------------------------------------------------------------------- zero-weight split (loss entry)


def gradient_index(
    labels: torch.Tensor,
    loss_weights: torch.Tensor,
    *,
    grad: torch.Tensor,
    zero: torch.Tensor,
    pos: torch.Tensor,
    ar: torch.Tensor,
    idx_full: Optional[torch.Tensor] = None,
) -> None:
    """The zero-weight split of a policy call on the device (no host synchronization), into pre-allocated outputs:
    ``grad`` = the gradient-row mask ``G = (labels >= 0) & (loss_weights != 0)`` (a NaN weight is in ``G``), ``zero`` =
    the zero-weight mask ``Z = (labels >= 0) & (loss_weights == 0)`` (``+0`` and ``-0``), ``pos[:T]`` / ``pos[T:]`` =
    the inclusive int32 scans of ``grad`` / ``zero`` (``pos[T - 1] = |G|``, ``pos[2T - 1] = |Z|``: both counts in one
    strided copy) and, when given, ``idx_full[k] = searchsorted(pos[:T], k + 1)`` -- the ``k``-th gradient row for
    ``k < |G|``, ``T`` after it (the hidden valid-row count's gather index).  The ``k``-th zero-weight row is
    ``searchsorted(pos[T:], k + 1)`` (:meth:`_HiddenCount.zero_index`, :func:`gradient_rows`).  Two separate masks, so
    the gradient-row mask kept for the fused dX finalize holds ``T`` bytes, as the valid-row mask of the plain path."""
    T = int(labels.numel())
    valid = labels >= 0
    torch.logical_and(valid, loss_weights != 0, out=grad)
    torch.logical_xor(valid, grad, out=zero)
    torch.cumsum(grad, 0, dtype=torch.int32, out=pos[:T])
    torch.cumsum(zero, 0, dtype=torch.int32, out=pos[T:])
    if idx_full is not None:
        torch.searchsorted(pos[:T], ar[:T], out=idx_full)


# The smallest call (rows ``T``) that splits off its zero-weight rows (:func:`set_zero_weight_min_rows`, no environment
# variable): below it the call keeps every valid row on the gradient path (the split adds row kernels and a second
# count to every call that takes it).  Default 4096 (one default chunk): the floor timed for the non-deterministic
# package's split of the same loss entry (B200 and GB300, policy rows at T = 512 to 3000, no and 16.6 % zero-weight
# rows: the split did not pay off below one default chunk).  This package runs the same kernels on the gradient rows
# and adds the exact loss's term placement and reduction (:func:`set_zero_weight_loss_mode`), so the floor is re-timed
# for this package before it is relied on.
ZERO_WEIGHT_MIN_ROWS_DEFAULT = DEFAULT_CHUNK_SIZE
_ZERO_WEIGHT_MIN_ROWS = {"rows": ZERO_WEIGHT_MIN_ROWS_DEFAULT}


def zero_weight_min_rows() -> int:
    """The smallest call (rows) that splits off its zero-weight rows (:func:`set_zero_weight_min_rows`; default
    :data:`ZERO_WEIGHT_MIN_ROWS_DEFAULT`)."""
    return _ZERO_WEIGHT_MIN_ROWS["rows"]


def set_zero_weight_min_rows(rows: int) -> int:
    """Set the smallest call (rows ``T``) that splits off its zero-weight rows for the following calls of this process
    (``0``: every compacted policy call) and return the previous value.  Read once per call; no binding depends on it
    (the split changes the call's row count of the chunk loop, which the binding key holds)."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(
            f"zero-weight min rows must be a non-negative integer, got {rows!r}"
        )
    previous = _ZERO_WEIGHT_MIN_ROWS["rows"]
    _ZERO_WEIGHT_MIN_ROWS["rows"] = int(rows)
    return previous


# How a zero-weight split forms its loss (:func:`set_zero_weight_loss_mode`, no environment variable):
# * ``"exact"`` (the default): the bits of the same call without the split.  The chunk loop keeps every chunk's per-row
#   loss terms (chunk 0's in the chunk-local ``term`` buffer, chunk ``c >= 1``'s in the compact ``loss_weights`` rows
#   of chunk ``c - 1``, which no launch reads again: no extra buffer, :func:`_term_rows`); after the loop the terms go
#   to their rows' positions among the valid rows, a zero-weight row's slot holding its weight (``+0`` / ``-0``, the
#   term ``w * min(ratio, 2)`` the plain path's ``row_finalize`` forms for any ``ratio``, NaN included), and the
#   shipped ``loss_reduce`` runs over the plain path's chunks of the valid rows (same ``rows_c``, first / last flags,
#   FP32 accumulator and FP32 rounding) -- :func:`_zero_weight_exact_loss`.
# * ``"regroup"``: the chunk loop's own ``loss_reduce`` over the gradient rows (the same FP32 sum of the same terms over
#   the split's chunk boundaries, so the loss may differ from the plain path's in its last FP32 bits; no term
#   placement, no extra launch).
ZERO_WEIGHT_LOSS_MODES = ("exact", "regroup")
_ZERO_WEIGHT_LOSS_MODE = {"mode": "exact"}


def zero_weight_loss_mode() -> str:
    """How a zero-weight split forms its loss (:func:`set_zero_weight_loss_mode`; default ``"exact"``)."""
    return _ZERO_WEIGHT_LOSS_MODE["mode"]


def set_zero_weight_loss_mode(mode: str) -> str:
    """Set how the following zero-weight splits of this process form their loss -- ``"exact"`` (the bits of the call
    without the split) or ``"regroup"`` (the split's own chunk sums, :data:`ZERO_WEIGHT_LOSS_MODES`) -- and return the
    previous mode.  Read once per call; no binding depends on it."""
    if mode not in ZERO_WEIGHT_LOSS_MODES:
        raise ValueError(
            f"zero-weight loss mode must be one of {ZERO_WEIGHT_LOSS_MODES}, got {mode!r}"
        )
    previous = _ZERO_WEIGHT_LOSS_MODE["mode"]
    _ZERO_WEIGHT_LOSS_MODE["mode"] = mode
    return previous


def zero_weight_split(
    problem: "Problem", compact: bool, min_rows: Optional[int] = None
) -> bool:
    """Whether a loss-entry call splits off its zero-weight rows: a compacted policy call of at least ``min_rows`` rows
    (``None`` = :func:`zero_weight_min_rows`)."""
    floor = zero_weight_min_rows() if min_rows is None else int(min_rows)
    return bool(
        compact
        and problem.entry == "loss"
        and problem.objective == "policy"
        and int(problem.num_rows) >= floor
    )


def _split_arange(device: torch.device, n: int) -> torch.Tensor:
    """An int32 ``1, 2, .., >= n`` on ``device``: the calling thread's cached constant on CUDA
    (:func:`_hidden_count_arange`), a fresh ``arange`` elsewhere (the reference backend on the host)."""
    if device.type == "cuda":
        return _hidden_count_arange(
            int(
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            ),
            n,
        )
    return torch.arange(1, n + 1, dtype=torch.int32, device=device)


def gradient_rows(
    labels: torch.Tensor, loss_weights: torch.Tensor, *, mask: bool = False
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """:func:`valid_rows` of a policy call that splits off its zero-weight rows: ``(row_index, row_valid,
    zero_index)``.  ``row_index`` / ``row_valid`` are :func:`valid_rows`' outputs for the gradient rows ``G = (labels
    >= 0) & (loss_weights != 0)`` (a NaN weight is in ``G``; ``None`` when every row is in ``G``), ``zero_index`` the
    ascending int64 index of the zero-weight rows ``Z = (labels >= 0) & (loss_weights == 0)`` (``None`` when there is
    none).  One device synchronization, as :func:`valid_rows`: a CUDA call of at most :data:`HOST_COUNT_MAX_ROWS` rows
    reads both masks back (``2T`` bytes) and forms both indices on the host; a longer one reads both counts back in one
    8-byte copy and forms both indices on the device at their exact sizes (:func:`gradient_index`; ``8 |G|`` and
    ``8 |Z|`` bytes, the ``8 T_v`` of the plain path's index)."""
    T = int(labels.numel())
    if T == 0:
        return None, None, None
    device = labels.device
    if T <= HOST_COUNT_MAX_ROWS and labels.is_cuda:
        valid = labels >= 0
        grad = valid & (loss_weights != 0)
        both = torch.stack((grad, valid & ~grad)).cpu()  # the one synchronization
        g_host, z_host = both[0].nonzero().squeeze(1), both[1].nonzero().squeeze(1)
        if int(g_host.numel()) == T:
            return None, None, None
        if mask:
            # the gradient-row mask's host copy, scanned on the host by the dX finalize (:func:`_row_scan`)
            setattr(grad, _HOST_MASK_ATTR, both[0])
        # pageable host memory: the copies are staged before they return, so the host indices may go right away
        return (
            g_host.to(device, non_blocking=True),
            grad if mask else None,
            z_host.to(device, non_blocking=True) if z_host.numel() else None,
        )
    grad = torch.empty((T,), dtype=torch.bool, device=device)
    pos = torch.empty((2 * T,), dtype=torch.int32, device=device)
    ar = _split_arange(device, T)
    gradient_index(
        labels,
        loss_weights,
        grad=grad,
        zero=torch.empty((T,), dtype=torch.bool, device=device),
        pos=pos,
        ar=ar,
    )
    count, zeros = (int(v) for v in pos[T - 1 :: T].tolist())  # the one synchronization
    if count == T:
        return None, None, None
    row_index = torch.searchsorted(pos[:T], ar[:count])
    zero_index = torch.searchsorted(pos[T:], ar[:zeros]) if zeros else None
    return row_index, (grad if mask else None), zero_index


def _valid_rows_of_count(
    labels: torch.Tensor, count: int, *, mask: bool = False
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """:func:`valid_rows` of a call whose valid-row count ``count`` is already on the host (a zero-weight split's two
    counts, :func:`zero_weight_plan` declined): the same index formed on the device at its exact size, no
    synchronization.  ``(None, None)`` when every row is valid."""
    T = int(labels.numel())
    if int(count) == T:
        return None, None
    valid = labels >= 0
    pos = torch.cumsum(valid, 0, dtype=torch.int32)
    index = torch.searchsorted(
        pos, _split_arange(labels.device, int(count))[: int(count)]
    )
    return index, (valid if mask else None)


def zero_weight_memory(
    *,
    num_rows: int,
    grad_rows: int,
    zero_rows: int,
    hidden: int,
    vocab: int,
    chunk: int,
    stats_tile: int = GEOMETRY_DEFAULTS["stats_tile"],
    need_dx: bool = True,
    need_dw: bool = True,
    fuse_dw_cast: bool = False,
    dx_finalize: bool = False,
    hidden_count: bool = False,
    return_logp: bool = True,
    exact_loss: bool = False,
    plain_dx_ws_slabs: int = 0,
    split_dx_ws_slabs: int = 0,
    pass_arena: bool = False,
) -> dict[str, Any]:
    """The byte model of a loss call with ``zero_rows`` zero-weight rows and ``grad_rows`` gradient rows, with the split
    and without it (host arithmetic on the counts, deterministic): the memory rule's guard (:func:`zero_weight_plan`).
    Both sides count the bytes above the caller's tensors that differ between them (the outputs are the same).

    * ``plain_bytes`` = the chunk loop over the ``T_v = |G| + |Z|`` valid rows: :func:`memory_report`'s temporaries
      plus accumulators (``plain_dx_ws_slabs``: that call's K-slice slabs).
    * the split's phases: ``loop`` = the same report over ``|G|`` rows (``split_dx_ws_slabs``) plus the zero-weight
      index ``8 |Z|`` (plus the pass's compact ``logp`` ``4 |Z|`` when it ran first); ``pass`` = the logp-only pass's
      buffers ``P = workspace_layout(|Z|, logprob, compact) + 8 |Z|`` (its ``lse`` and compact ``logp``) next to the
      held indices ``H_i = 8 |G| + 8 |Z| (+ T row_valid)`` -- first: plus chunk 0's ``logits`` / ``stats`` / ``x_c``
      when the hidden valid-row count holds them; after the loop: plus the accumulators, the deferred chunk's ``dz``
      rows with the operands its cast folds (``saved_fold_bytes``) and the loss cell (``A``); ``exact`` (the exact loss) = ``H_i + A`` plus ``4 T_v`` (``term_v``),
      ``max(8 |G|, 12 |Z|)`` (positions, weights) and the two kept term buffers ``4 |G| + 4 min(C, |G|)``.
    * ``zero_first`` -- where the pass runs: without the hidden count ahead of the loop, except after it when the pass
      would take its own chunk buffers (no ``pass_arena``) and the loop leaves no chunk alive until the backward (it
      reuses the loop's freed chunk buffers, e.g. the gradient-free first forward of a checkpointed step); with the
      hidden count after the loop when no chunk loop follows or no chunk stays alive until the backward; with both (the
      deferred last chunk) the order of the lower split peak, ahead of the loop on a tie (``orders``: both peaks; empty
      when the order is fixed).
    * ``pass_arena`` (the templated binding: the caller's ``backend == "cake"``): a pass ahead of a loop that keeps
      ``dW_acc`` takes its chunk buffers (``logits`` / ``stats`` / ``x_c``) from that FP32 accumulator, allocated ahead
      of the pass, when they fit in it (:func:`_arena_views`; the result's ``pass_arena``): that phase then holds
      ``dW_acc`` and the pass's other buffers instead of the carved ones.  A pass of its own chunk buffers there would
      leave a freed segment of ``min(C, |Z|)`` rows that the loop's larger allocations (its chunk buffers, ``dW_acc``,
      the backward's ``dW``) cannot reuse, a reserved peak above the plain call's.
    * ``split_bytes`` = the largest phase in that order; ``split`` = ``split_bytes <= plain_bytes``."""
    T, n_g, n_z = int(num_rows), int(grad_rows), int(zero_rows)
    n_v = n_g + n_z
    if not (n_g >= 0 and n_z > 0 and n_v <= T):
        raise ValueError(
            f"zero_weight_memory: 0 <= grad_rows, 0 < zero_rows and grad_rows + zero_rows <= num_rows, got "
            f"{n_g}, {n_z}, {T}"
        )
    fuse = bool(need_dw and fuse_dw_cast)
    fused_dx = bool(need_dx and dx_finalize)

    def loop(rows: int, slabs: int) -> dict[str, Any]:
        return memory_report(
            T,
            hidden,
            vocab,
            chunk,
            stats_tile=stats_tile,
            entry="loss",
            need_dx=need_dx,
            need_dw=need_dw,
            return_logp=True,
            dx_ws_slabs=int(slabs) if need_dx else 0,
            valid_rows=None if rows == T else rows,
            fuse_dw_cast=fuse,
            dx_finalize=fused_dx,
            hidden_count=hidden_count,
        )

    plain_m = loop(n_v, plain_dx_ws_slabs)
    plain = int(plain_m["temporary_bytes"]) + int(plain_m["accumulator_bytes"])
    if n_g:
        split_m = loop(n_g, split_dx_ws_slabs)
        loop_bytes = int(split_m["temporary_bytes"]) + int(split_m["accumulator_bytes"])
        acc = int(split_m["accumulator_bytes"])
        # the deferred chunk's dz rows and the operands its cast folds (the forward's FP32 label residuals and loop
        # labels, :func:`_saved_fold_bytes`), held from the loop to the backward
        saved_dz = int(split_m["saved_dz_bytes"]) + int(split_m["saved_fold_bytes"])
        chunk0 = sum(int(split_m["temporary"].get(k, 0)) for k in _ZERO_PASS_CHUNK0)
    else:
        loop_bytes = acc = saved_dz = chunk0 = 0
    held = 8 * n_g + 8 * n_z + (T if fused_dx else 0)
    pass_layout = workspace_layout(
        n_z,
        vocab,
        chunk,
        stats_tile=stats_tile,
        entry="logprob",
        hidden=hidden,
        compact=True,
    )
    pass_bytes = pass_layout["total"] + 8 * n_z
    carved = _carved_bytes(pass_layout)
    dw_acc = int(split_m["accumulators"].get("dW_acc", 0)) if n_g else 0
    arena = bool(pass_arena and dw_acc and carved <= dw_acc)
    after = held + acc + saved_dz + 4
    exact_bytes = (
        4 * n_v + max(8 * n_g, 12 * n_z) + (4 * n_g + 4 * min(int(chunk), n_g))
        if exact_loss
        else 0
    )

    def peak(first: bool) -> tuple[int, dict[str, int]]:
        z_hold = 4 * n_z if (first and return_logp) else 0
        phases: dict[str, int] = {}
        if n_g:
            phases["loop"] = loop_bytes + 8 * n_z + z_hold
        if return_logp:
            phases["pass"] = (
                pass_bytes
                + held
                + (chunk0 if hidden_count else 0)
                + (dw_acc - carved if arena else 0)
                if first
                else pass_bytes + after
            )
        if exact_loss:
            phases["exact"] = after + z_hold + exact_bytes
        return max(phases.values(), default=0), phases

    orders: dict[str, int] = {}
    if not hidden_count:
        # ahead of the loop, unless it would take its own chunk buffers (no arena) and the loop leaves none alive
        # (no deferred last chunk): then after it, in the loop's freed chunk buffers
        first = bool(n_g == 0 or arena or saved_dz)
    elif n_g == 0 or not fuse:
        first = False
    else:
        orders = dict(first=peak(True)[0], after=peak(False)[0])
        first = not orders["after"] < orders["first"]
    split_bytes, phases = peak(first)
    return dict(
        plain_bytes=plain,
        split_bytes=split_bytes,
        phases=phases,
        orders=orders,
        zero_first=bool(first and return_logp),
        pass_arena=bool(arena and first and return_logp),
        split=split_bytes <= plain,
    )


def _dx_slice_rule(
    problem: "Problem",
    device: torch.device,
    *,
    backend: str,
    need_dx: bool,
    tuning: dict,
):
    """``(stats_tile, rule)`` of a loss call: ``rule(rows, cap=None)`` the largest dX slice count of a chunk loop of
    ``rows`` rows on ``device``'s registered program (:func:`dx_slices_max`, the arguments :func:`prepare_lm_head_det_loss`
    plans with); 1 on the reference backend or without ``dX``."""
    record = module_name = None
    if backend == "cake":
        module_name, record = record_for(device)
    geometry = Geometry.from_record(record)
    if record is None or not need_dx:
        return int(geometry.stats_tile), lambda rows, cap=None: 1
    stages = registered_stages(module_name)
    num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    dx_tuning = tuning.get("dx", {})
    explicit_k = (
        (1 if dx_tuning["k_slices"] is None else int(dx_tuning["k_slices"]))
        if "k_slices" in dx_tuning
        else None
    )
    rule = functools.partial(
        dx_slices_max,
        hidden=int(problem.hidden),
        vocab=int(problem.vocab),
        chunk=int(problem.chunk),
        num_sms=num_sms,
        dx_max=dx_max_slices(stages),
        geometry=geometry,
        resident=cluster_resident(device, geometry.dx_cluster_ctas, num_sms),
        explicit_k=explicit_k,
    )
    return int(geometry.stats_tile), lambda rows, cap=None: rule(int(rows), cap=cap)


def zero_weight_plan(
    problem: "Problem",
    device: torch.device,
    *,
    grad_rows: int,
    zero_rows: int,
    backend: str,
    need_dx: bool,
    need_dw: bool,
    fuse_dw_cast: bool,
    dx_finalize: bool,
    hidden_count: bool,
    return_logp: bool,
    exact_loss: bool,
    tuning: dict,
) -> dict[str, Any]:
    """The memory rule of a zero-weight split, decided on the host from the call's two counts (no further
    synchronization): the split's chunk loop never runs more dX K slices per chunk than the call without the split
    (``dx_slices_cap``: that call's largest count, or ``None`` when the split's own rule stays within it), and the
    call splits only when :func:`zero_weight_memory`'s predicted split peak is at most the call's predicted peak
    without the split (``split``; ``zero_first``: where the logp-only pass runs)."""
    n_g, n_z = int(grad_rows), int(zero_rows)
    stats_tile, rule = _dx_slice_rule(
        problem, device, backend=backend, need_dx=need_dx, tuning=tuning
    )
    plain_slices = rule(n_g + n_z)
    split_slices = rule(n_g) if n_g else 1
    cap = None
    if split_slices > plain_slices:
        cap = plain_slices
        split_slices = rule(n_g, cap=cap)
    model = zero_weight_memory(
        num_rows=int(problem.num_rows),
        grad_rows=n_g,
        zero_rows=n_z,
        hidden=int(problem.hidden),
        vocab=int(problem.vocab),
        chunk=int(problem.chunk),
        stats_tile=stats_tile,
        need_dx=need_dx,
        need_dw=need_dw,
        fuse_dw_cast=fuse_dw_cast,
        dx_finalize=dx_finalize,
        hidden_count=hidden_count,
        return_logp=return_logp,
        exact_loss=exact_loss,
        plain_dx_ws_slabs=plain_slices - 1,
        split_dx_ws_slabs=split_slices - 1,
        pass_arena=backend == "cake",
    )
    model["dx_slices_cap"] = cap
    model["plain_dx_slices"] = plain_slices
    model["split_dx_slices"] = split_slices
    return model


# --------------------------------------------------------------------------- zero-gradient row skip


# The smallest log-probability backward (rows of its chunk loop) that runs the zero-gradient row skip
# (:func:`set_zero_dlogp_min_rows`, no environment variable; ``None`` = never).  The skip orders the rows on the device
# (one partition launch per call, no host synchronization) at the start of the backward, where the GPU waits for the
# host.  The generic floor is one row above one default chunk: a smaller call keeps the backward without the skip on an
# architecture without a floor of its own (:data:`ZERO_DLOGP_MIN_ROWS_BY_ARCH`).
ZERO_DLOGP_MIN_ROWS_DEFAULT: Optional[int] = DEFAULT_CHUNK_SIZE + 1
# Per-architecture default floors (valid rows); an architecture not listed (sm_107a included) uses
# :data:`ZERO_DLOGP_MIN_ROWS_DEFAULT`.  The values are those timed for the non-deterministic package's skip (plain and
# temperature log-probability backward, step and checkpointed step, with no zero-gradient row: no slower than the
# same head without the skip at the floor): B200 (sm_100a) 1946 valid rows (T = 2048 with 5 % ignored rows), GB300
# (sm_103a) 3891 valid rows (T = 4096 with 5 % ignored rows).  This package runs the same counted dz / dW forms, but
# its dX GEMM keeps its uncounted forms (it computes every row of a chunk), so the floors are re-timed for this
# package before they are relied on.
ZERO_DLOGP_MIN_ROWS_BY_ARCH: dict[str, int] = {"sm_100a": 1946, "sm_103a": 3891}


class _ArchDefaultFloor:
    """The type of :data:`ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT`, one object per process: a copy, a deep copy and a pickle
    round trip give that object back, and :func:`set_zero_dlogp_min_rows` stores it for any value of this type."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT"

    def __reduce__(self) -> str:
        return "ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT"

    def __copy__(self) -> "_ArchDefaultFloor":
        return ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT

    def __deepcopy__(self, memo: dict) -> "_ArchDefaultFloor":
        return ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT


# The floor setting "no override" (:func:`set_zero_dlogp_min_rows`): each device uses its architecture's default floor.
# ``set_zero_dlogp_min_rows`` returns it when no override was set, and passing it back restores that state.
ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT = _ArchDefaultFloor()
_ZERO_DLOGP_MIN_ROWS: dict[str, Any] = {"rows": ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT}
# Per CUDA device index: its architecture tag (:func:`arch_for`; ``""`` when unsupported), resolved once per device.
_ZERO_DLOGP_ARCH: dict[int, str] = {}


def zero_dlogp_min_rows(device: Optional[int] = None) -> Optional[int]:
    """The smallest log-probability backward (rows of its chunk loop) that runs the zero-gradient row skip, ``None`` =
    never: the override of :func:`set_zero_dlogp_min_rows` when one is set, else the default floor -- of CUDA device
    index ``device`` (its architecture's, :data:`ZERO_DLOGP_MIN_ROWS_BY_ARCH`), or the generic
    :data:`ZERO_DLOGP_MIN_ROWS_DEFAULT` without a device."""
    rows = _ZERO_DLOGP_MIN_ROWS["rows"]
    if rows is not ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT:
        return rows
    if device is None:
        return ZERO_DLOGP_MIN_ROWS_DEFAULT
    arch = _ZERO_DLOGP_ARCH.get(device)
    if arch is None:
        arch = _ZERO_DLOGP_ARCH.setdefault(
            device, arch_for(torch.device("cuda", device)) or ""
        )
    return ZERO_DLOGP_MIN_ROWS_BY_ARCH.get(arch, ZERO_DLOGP_MIN_ROWS_DEFAULT)


def set_zero_dlogp_min_rows(
    rows: Union[Optional[int], _ArchDefaultFloor],
) -> Union[Optional[int], _ArchDefaultFloor]:
    """Set the smallest log-probability backward (rows of its chunk loop) that runs the zero-gradient row skip on every
    architecture for the following calls of this process (``0``: every eligible call; ``None``: never;
    :data:`ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT`: no override, each architecture's default floor; any value of its type, a
    copy or an unpickled one included, stores that object) and return the previous setting, which passed back restores
    it exactly.  Read once per call; the binding key holds whether a call runs it."""
    if (
        rows is not None
        and not isinstance(rows, _ArchDefaultFloor)
        and (isinstance(rows, bool) or int(rows) != rows or int(rows) < 0)
    ):
        raise ValueError(
            "zero-dlogp min rows must be None, a non-negative integer or ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT, "
            f"got {rows!r}"
        )
    previous = _ZERO_DLOGP_MIN_ROWS["rows"]
    if rows is None:
        _ZERO_DLOGP_MIN_ROWS["rows"] = None
    elif isinstance(rows, _ArchDefaultFloor):
        _ZERO_DLOGP_MIN_ROWS["rows"] = ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT
    else:
        _ZERO_DLOGP_MIN_ROWS["rows"] = int(rows)
    return previous


# Whether a log-probability backward with a temperature under the zero-gradient row skip runs the counted temperature
# form of the ``dz`` arm (:data:`LOGPROB_DZ_DCNT_TAU_STAGE`, where the record registers it) or the uncounted one over
# every row (the mixed plan of :func:`make_plan_temperature`; :func:`set_zero_dlogp_temperature_dz_counted`).
_ZERO_DLOGP_TAU_DZ: dict[str, bool] = {"counted": True}


def zero_dlogp_temperature_dz_counted() -> bool:
    """Whether the zero-gradient row skip of a call with a temperature runs the counted temperature form of the ``dz``
    arm (default) or the uncounted one (:func:`set_zero_dlogp_temperature_dz_counted`)."""
    return _ZERO_DLOGP_TAU_DZ["counted"]


def set_zero_dlogp_temperature_dz_counted(counted: bool) -> bool:
    """Set whether the zero-gradient row skip of the following calls with a temperature runs the counted temperature
    form of the ``dz`` arm (``True``, the default) or the uncounted one over every row (``False``: the mixed plan, the
    same outputs) and return the previous value.  Read once per call; the binding key holds it."""
    if not isinstance(counted, bool):
        raise ValueError(f"counted must be a bool, got {counted!r}")
    previous = _ZERO_DLOGP_TAU_DZ["counted"]
    _ZERO_DLOGP_TAU_DZ["counted"] = counted
    return previous


# Per device index (:func:`_skip_record`): the record :func:`record_for` selects and whether it registers the partition
# kernel and the whole zero-gradient row skip (the partition kernel and the counted dz arm).  The registry is fixed at
# import and a device keeps its architecture, so each device resolves this once; the skip path's per-call host work
# (:func:`_zero_dlogp_skip`, :func:`zero_dlogp_partition`, both ahead of the backward's first launch) reads it instead of
# selecting the record and scanning its stages on every call.
_SKIP_RECORDS: dict[int, tuple[str, dict[str, Any], bool, bool]] = {}


def _skip_record(index: int) -> tuple[str, dict[str, Any], bool, bool]:
    """``(module_name, record, partition, skip)`` of CUDA device ``index``: its record (:func:`record_for`; raises when
    absent), whether the record registers :data:`ZERO_DLOGP_PARTITION_STAGE` and whether it also registers
    :data:`LOGPROB_DZ_DCNT_STAGE` (the zero-gradient row skip).  Resolved once per device; threads that resolve it
    together all return the first stored entry (the same values)."""
    entry = _SKIP_RECORDS.get(index)
    if entry is None:
        module_name, record = record_for(torch.device("cuda", index))
        stages = registered_stages(module_name)
        partition = ZERO_DLOGP_PARTITION_STAGE in stages
        entry = _SKIP_RECORDS.setdefault(
            index,
            (
                module_name,
                record,
                partition,
                partition and LOGPROB_DZ_DCNT_STAGE in stages,
            ),
        )
    return entry


def _flat(t: torch.Tensor) -> torch.Tensor:
    """``t.reshape(-1).contiguous()``, without the view when ``t`` already is a contiguous 1-D tensor (``t`` itself)."""
    return t if t.dim() == 1 and t.is_contiguous() else t.reshape(-1).contiguous()


def _partition_outputs(
    rows: int, T: int, num_chunks: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The partition kernel's four outputs: int64 ``order [rows]``, int32 ``scan [T]`` and ``counts [num_chunks]`` split
    from ONE int32 allocation (each region at a :data:`WORKSPACE_ALIGN`-byte boundary, :func:`_align`), and FP32
    ``lse_out [rows]`` on its own.  ``order`` and ``scan`` live until the dX output boundary (:func:`finalize_dx`);
    ``lse_out`` is read by the chunk loop only, so a separate allocation lets the backward release it before the
    output boundary allocates ``dX`` (the boundary holds 4 bytes per valid row less)."""
    o_scan = _align(8 * rows) // 4
    o_counts = o_scan + _align(4 * T) // 4
    block = torch.empty((o_counts + num_chunks,), dtype=torch.int32, device=device)
    order, _, scan, _, counts = block.split_with_sizes(
        (2 * rows, o_scan - 2 * rows, T, o_counts - o_scan - T, num_chunks)
    )
    lse_out = torch.empty((rows,), dtype=torch.float32, device=device)
    return order.view(torch.int64), lse_out, scan, counts


def zero_dlogp_partition(
    labels: torch.Tensor,
    dlogp: torch.Tensor,
    row_index: torch.Tensor,
    lse: torch.Tensor,
    chunk: int,
    *,
    backend: str = "cake",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The zero-gradient row skip's row order of a compacted log-probability backward, on the device (no host
    synchronization; capturable): ``(row_index, lse, scan, counts)``, the outputs of
    :func:`zero_dlogp_partition_reference` bit for bit.

    On a CUDA device whose record registers the partition kernel (:data:`ZERO_DLOGP_PARTITION_STAGE`) and
    ``backend="cake"`` this is ONE launch: the reference's small kernels each pay a host launch at the start of the
    backward, ahead of its first GEMM.  The kernel reads ``labels`` for the valid rows instead of ``row_index``, which
    must be the ascending index of the rows with a non-negative label (the forward's valid-row index, as the backward
    passes it).  Any other call (another device or backend, a record without the kernel, an int64 / FP32 contract the
    inputs do not meet) runs the reference.  The ordering is a stable partition formed from an inclusive scan, so it is
    a pure function of ``labels`` and of which ``dlogp`` entries are zero: the same outputs on every run.

    The call sits on the host path ahead of the backward's first launch, where the GPU waits: the device's record is
    resolved once (:func:`_skip_record`), ``order`` / ``scan`` / ``counts`` are one allocation
    (:func:`_partition_outputs`) and, while :data:`BINDING_CACHE` is enabled, the templated launch of each ``(device,
    T, chunk)`` form is remembered with the eager output-boundary launches (:func:`_eager_launch`'s cache, under a key
    of those values) -- a later call only slots its tensors into it."""
    rows = int(row_index.numel())
    device = dlogp.device
    if (
        backend != "cake"
        or device.type != "cuda"
        or rows == 0
        or labels.dtype != torch.int64
        or row_index.dtype != torch.int64
        or lse.dtype != torch.float32
        or dlogp.dtype != torch.float32
    ):
        return zero_dlogp_partition_reference(labels, dlogp, row_index, lse, chunk)
    index = device.index if device.index is not None else torch.cuda.current_device()
    module_name, record, partition, _skip = _skip_record(index)
    if not partition:
        return zero_dlogp_partition_reference(labels, dlogp, row_index, lse, chunk)
    T = int(labels.numel())
    chunk = int(chunk)
    num_chunks = -(-rows // chunk)
    order, lse_ordered, scan, counts = _partition_outputs(rows, T, num_chunks, device)
    tensors = dict(
        labels=_flat(labels),
        dlogp=_flat(dlogp),
        lse=_flat(lse),
        order=order,
        lse_out=lse_ordered,
        scan=scan,
        counts=counts,
    )
    cache = BINDING_CACHE
    form = (ZERO_DLOGP_PARTITION_STAGE, "form", index, T, chunk, num_chunks)
    launch = cache.eager_lookup(form, record) if cache.enabled else None
    if launch is None:
        record_abi(record)
        values: dict[str, Any] = {name: None for name in COMMON_TENSORS}
        values.update({name: 0 for name in COMMON_SCALARS})
        values.update(tensors, T=T, chunk=chunk, num_chunks=num_chunks)
        key = (ZERO_DLOGP_PARTITION_STAGE, "eager")
        launch = _bind_all(
            record,
            module_name,
            (key,),
            {key: values},
            device,
            Geometry.from_record(record),
        )[key]
        arguments = list(launch.arguments)
        if cache.enabled:
            cache.eager_remember(form, record, launch.templated())
    else:
        arguments = launch.arguments_for(tensors)
    with _ffi_stream_context(int(index)):
        if launch.prepare is not None:
            launch.prepare(*arguments)
        launch.entry(*arguments)
    return order, lse_ordered, scan, counts


def zero_dlogp_partition_reference(
    labels: torch.Tensor,
    dlogp: torch.Tensor,
    row_index: torch.Tensor,
    lse: torch.Tensor,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The PyTorch form of :func:`zero_dlogp_partition` (any device; no host synchronization): ``(row_index, lse, scan,
    counts)``.

    A valid row whose upstream gradient ``dlogp`` (FP32 ``[T]``) is ``+0`` or ``-0`` contributes exact zeros to ``dX``
    and ``dW``; the others (a NaN included) are the live rows.  The returned ``row_index`` holds the forward's valid
    rows (``row_index``, ascending) with the live rows first, each group in ascending order, and ``lse`` the forward's
    compact statistic in that order; ``scan`` is the inclusive int32 count of live rows over the ``[T]`` rows (the
    fused dX finalize's scan: ``scan[r] - 1`` is the position of a live row ``r``, and the rows past the live count are
    never read), ``counts`` the int32 per-chunk count of live rows of the ``chunk``-row chunks (the ``_dcnt`` forms'
    ``CNT``), at least one in the first chunk (whose weight-gradient GEMM stores its first K step)."""
    rows = int(row_index.numel())
    device = dlogp.device
    live = torch.logical_and(labels.reshape(-1) >= 0, dlogp.reshape(-1) != 0)
    scan = torch.cumsum(live, 0, dtype=torch.int32)
    count = scan[-1:]
    # live rows up to and including each valid row
    before = scan.index_select(0, row_index)
    position = torch.arange(rows, dtype=torch.int32, device=device)
    # a live row goes to its rank among the live rows, a zero-gradient row after every live row, by its rank among them
    dest = torch.where(
        live.index_select(0, row_index), before - 1, count + position - before
    )
    dest = dest.long()
    order = torch.empty_like(row_index).index_copy_(0, dest, row_index)
    lse_ordered = torch.empty_like(lse).index_copy_(0, dest, lse)
    num_chunks = -(-rows // int(chunk))
    starts = torch.arange(
        0, num_chunks * int(chunk), int(chunk), dtype=torch.int32, device=device
    )
    counts = torch.clamp(count - starts, 0, int(chunk))
    counts[:1].clamp_(min=1)
    return order, lse_ordered, scan, counts


def _zero_dlogp_skip(
    device: torch.device,
    row_index: Optional[torch.Tensor],
    backend: str,
    dz_arm: bool,
    need_dx: bool,
    fused_dx: bool,
) -> bool:
    """Whether a log-probability backward that reuses the forward's row index is eligible for the zero-gradient row
    skip: a compacted call (``row_index`` given) of at least :func:`zero_dlogp_min_rows` rows on the ``cake`` backend,
    with the ``dz`` arm and, when it produces ``dX``, the fused dX finalize (the only reader of ``dX_acc``: it reads the
    live rows through the partition's scan and writes the skipped rows' exact zeros, so the rows past a chunk's count,
    whose ``dX_acc`` rows the uncounted dX GEMM forms from stale ``dz``, are never read), on a record that registers the
    counted dz arm (:data:`LOGPROB_DZ_DCNT_STAGE`) and the partition kernel (:data:`ZERO_DLOGP_PARTITION_STAGE`).  An
    eligible call runs the skip when its plan has the counted forms (:attr:`Plan.dcnt`), and the backward without it
    otherwise.  The floor is the device's (:func:`zero_dlogp_min_rows` of its index: the override, else its
    architecture's default)."""
    if (
        row_index is None
        or backend != "cake"
        or not dz_arm
        or (need_dx and not fused_dx)
        or device.type != "cuda"
    ):
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    floor = zero_dlogp_min_rows(index)
    if floor is None or int(row_index.numel()) < floor:
        return False
    # the device's record and its stages, resolved once per device (:func:`_skip_record`)
    return _skip_record(index)[3]


# the streams the graphs' label residuals are allocated on (:func:`_graph_rlab_tensor`), one pair per device: the holding
# stream of the calls on the device's default stream, and the side holding stream of the calls on any other stream;
# ``None`` for a device where the stream could not be made (:func:`_rlab_new_stream`)
_RLAB_STREAMS: dict[int, Optional[torch.cuda.Stream]] = {}
_RLAB_SIDE_STREAMS: dict[int, Optional[torch.cuda.Stream]] = {}
# one thread makes a holding stream, the others wait for it (:func:`_rlab_stream`)
_RLAB_STREAMS_LOCK = threading.Lock()
# per device, the default stream's ``(stream_id, device_index, device_type)``
_RLAB_DEFAULT: dict[int, tuple] = {}
_SMALL_BLOCK_BYTES = 1 << 20  # the caching allocator's small-pool request limit
# torch's own current-device and current-stream accessors under ``torch.cuda.current_stream`` / ``torch.cuda.stream``,
# without their Python stream objects and device lookups (:func:`_graph_rlab_tensor`); ``None`` on a build without them
_CUDA_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", None)
_CUDA_GET_STREAM = getattr(torch._C, "_cuda_getCurrentStream", None)
_CUDA_SET_STREAM = getattr(torch._C, "_cuda_setStream", None)
# torch's allocator queries (:func:`_rlab_holding_ok`): the allocator backend's name, and the last allocator settings
# string torch parsed; ``None`` on a build without them
_CUDA_ALLOC_BACKEND = getattr(torch._C, "_cuda_getAllocatorBackend", None)
_CUDA_ALLOC_SETTINGS = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
_EXPANDABLE_SEGMENTS = re.compile(r"expandable_segments\s*:\s*(\w+)")
# the last settings string :func:`_rlab_holding_ok` read, and :func:`_rlab_fixed_segments` of it
_RLAB_SETTINGS: tuple = (None, False)
# the value of a device not yet in a holding stream dict (:func:`_rlab_stream`)
_RLAB_UNMADE = object()


def _rlab_default(index: int) -> tuple:
    """The default stream's ``(stream_id, device_index, device_type)`` on device ``index``, kept in
    :data:`_RLAB_DEFAULT` on first use."""
    s = torch.cuda.default_stream(index)
    default = _RLAB_DEFAULT[index] = (s.stream_id, s.device_index, s.device_type)
    return default


def _cudart_clear_last_error() -> None:
    """Clear this thread's last error of the CUDA runtime torch uses (``cudaGetLastError``): torch's
    ``cudaStreamCreate`` binding returns a failure unchecked and leaves it set, and torch's check after its next kernel
    launch would raise it there.  The runtime is the ``libcudart.so.<major>`` torch loaded, found among the loaded
    libraries (never loaded anew); where it is not found (another platform, a static runtime) nothing is cleared."""
    try:
        name = "libcudart.so." + str(torch.version.cuda).split(".")[0]
        ctypes.CDLL(name, mode=os.RTLD_NOLOAD | os.RTLD_NOW).cudaGetLastError()
    except (AttributeError, OSError):
        pass


def _rlab_new_stream(index: int) -> Optional[torch.cuda.Stream]:
    """A new CUDA stream of device ``index`` that no other code can get: made by the CUDA runtime's
    ``cudaStreamCreate`` (torch's binding, :func:`torch.cuda.cudart`) with the device current, and wrapped as a
    :class:`torch.cuda.ExternalStream`; it is never destroyed.  A ``torch.cuda.Stream`` would be one of torch's pooled
    streams (a fixed number per device and priority, handed out round-robin), which the other holding stream or a
    caller's own stream can also be.  ``None`` when the stream cannot be made (no binding, or the call fails): no
    pooled stream takes its place.  A failed call's error is cleared from the runtime
    (:func:`_cudart_clear_last_error`), so the ordinary allocation that takes the stream's place, and the launches after
    it, do not raise it."""
    try:
        cudart = torch.cuda.cudart()
        slot = ctypes.c_void_p()
        with torch.cuda.device(index):
            err = int(cudart.cudaStreamCreate(ctypes.addressof(slot)))
        if err != 0:
            _cudart_clear_last_error()
        if err != 0 or not slot.value:
            return None
        return torch.cuda.ExternalStream(slot.value, device=torch.device("cuda", index))
    except (AttributeError, RuntimeError, TypeError):
        return None


def _rlab_stream(
    streams: dict[int, Optional[torch.cuda.Stream]], index: int
) -> Optional[torch.cuda.Stream]:
    """The holding stream of ``streams`` on device ``index``, made on first use (:func:`_rlab_new_stream`, once per
    device and holding stream: under :data:`_RLAB_STREAMS_LOCK`, so two threads never make two); ``None`` when it
    could not be made.  A device the lock-free read does not find is read again under the lock, so a call returns the
    stream another thread made in between."""
    stream = streams.get(index, _RLAB_UNMADE)
    if stream is _RLAB_UNMADE:
        with _RLAB_STREAMS_LOCK:
            stream = streams.get(index, _RLAB_UNMADE)
            if stream is _RLAB_UNMADE:
                stream = streams[index] = _rlab_new_stream(index)
    return stream


def _rlab_holding_ok() -> bool:
    """Whether a request of the graphs' label residuals may take a holding stream (:func:`_graph_rlab_tensor`): only
    under torch's native caching allocator with fixed segments.  The default path frees its block without
    ``record_stream``.  Its use on the default stream stays ordered there because a block of a holding stream's segment
    is handed out again only to a request on that stream (another default-path request), and a fixed segment goes back
    to the device by ``cudaFree``, which waits for the device.  With expandable segments the allocator unmaps a
    segment's pages after waiting for that segment's stream only (the idle holding stream); the ``cudaMallocAsync``
    backend frees the block in the holding stream's order into a pool that every stream takes from; a pluggable
    allocator gives no such order either.  There it is ``False``: the request is an ordinary allocation on the caller's
    stream.  It is ``True`` only when the backend is the native one and the allocator settings show fixed segments
    (:func:`_rlab_fixed_segments`); where they cannot show it, it is ``False``.  torch's settings query returns only the
    last settings string torch parsed (the environment's, then each ``torch._C._accelerator_setAllocatorSettings``
    call's), so the answer is found again whenever that string changes: :data:`_RLAB_SETTINGS` keeps the last string
    and its answer, and the backend is read on every call.  ``False`` on a build without the queries."""
    global _RLAB_SETTINGS
    if _CUDA_ALLOC_BACKEND is None or _CUDA_ALLOC_SETTINGS is None:
        return False
    settings = _CUDA_ALLOC_SETTINGS()
    seen = _RLAB_SETTINGS
    if settings != seen[0]:
        seen = _RLAB_SETTINGS = (settings, _rlab_fixed_segments(settings))
    return seen[1] and _CUDA_ALLOC_BACKEND() == "native"


def _rlab_fixed_segments(settings: str) -> bool:
    """Whether allocator settings string ``settings`` (torch's settings query, :func:`_rlab_holding_ok`) shows that
    torch's caching allocator uses fixed segments: it names ``expandable_segments`` with the last value ``False``, or
    it is empty (no allocator settings in the environment and no settings call: torch's default, fixed segments).  Any
    other string is ``False``: a string that does not name ``expandable_segments`` leaves the value that an earlier
    settings call or the environment set, which no query returns (this module reads no environment variable)."""
    named = _EXPANDABLE_SEGMENTS.findall(settings)
    if named:
        return named[-1] == "False"
    return not settings


def _graph_rlab_tensor(rows: int, zero: bool, device: torch.device) -> torch.Tensor:
    """The ``[rows]`` FP32 label residuals of a log-probability autograd graph (:func:`_logprob_graph_rlab`),
    zero-filled when ``zero``.  The graph holds them from its first backward through its later ones, so a forward that
    runs while a graph is alive would find the caching allocator's small blocks split by them and place its own buffers
    elsewhere.  A request the small pool serves is therefore made with a per-device holding stream current: its block
    lies in that stream's segment, never among the blocks the calls on the caller's stream reuse, and the forward's
    buffers keep the placement they have without the held tensor.  The stream switch is torch's ``set_stream`` call
    itself (:data:`_CUDA_SET_STREAM`) around the one request, so the allocator sees the request of the
    ``torch.cuda.stream`` context; the zero fill runs on the caller's stream.  Same values, same launches; the holding
    streams run no work.

    A call on the device's default stream takes the default holding stream (:data:`_RLAB_STREAMS`) and marks no other
    stream on the tensor: every block of that stream's segment serves calls on the default stream only, and the graph's
    launches run on it (its backward on its forward's stream), so a block handed out again is used behind all the
    default stream's earlier work on it -- the order ``record_stream`` would give, without the allocator's events at
    the free and their queries in the requests after it.  A call on any other stream, or from another current device,
    takes the side holding stream (:data:`_RLAB_SIDE_STREAMS`) and marks the tensor as used on the caller's stream
    (``record_stream``), so its block is reused only after that stream's work on it.  Each holding stream is a stream of
    its own (:func:`_rlab_new_stream`): no other request, and no caller, is on it.  Under a CUDA graph capture, above
    the small-pool limit, with an allocator other than torch's native one with fixed segments
    (:func:`_rlab_holding_ok`), or where the holding stream could not be made, it is an ordinary allocation on the
    caller's stream."""
    if (
        rows * 4 > _SMALL_BLOCK_BYTES
        or device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
        or not _rlab_holding_ok()
    ):
        return (torch.zeros if zero else torch.empty)(
            (rows,), dtype=torch.float32, device=device
        )
    index = torch.cuda.current_device() if device.index is None else int(device.index)
    if (
        _CUDA_SET_STREAM is not None
        and _CUDA_GET_STREAM is not None
        and _CUDA_GET_DEVICE is not None
        and _CUDA_GET_DEVICE() == index
    ):
        caller = _CUDA_GET_STREAM(index)
        if caller == (_RLAB_DEFAULT.get(index) or _rlab_default(index)):
            stream = _rlab_stream(_RLAB_STREAMS, index)
            if stream is None:
                return (torch.zeros if zero else torch.empty)(
                    (rows,), dtype=torch.float32, device=device
                )
            _CUDA_SET_STREAM(
                stream_id=stream.stream_id,
                device_index=index,
                device_type=stream.device_type,
            )
            try:
                held = torch.empty((rows,), dtype=torch.float32, device=device)
            finally:
                _CUDA_SET_STREAM(
                    stream_id=caller[0], device_index=caller[1], device_type=caller[2]
                )
            if zero:
                held.zero_()
            return held
    stream = _rlab_stream(_RLAB_SIDE_STREAMS, index)
    if stream is None:
        return (torch.zeros if zero else torch.empty)(
            (rows,), dtype=torch.float32, device=device
        )
    current = torch.cuda.current_stream(index)
    with torch.cuda.stream(stream):
        held = torch.empty((rows,), dtype=torch.float32, device=device)
    held.record_stream(current)
    if zero:
        held.zero_()
    return held


# the graphs' label residual buffers free for another graph (:func:`_graph_rlab`), per caller stream
# ``(stream_id, device_index, device_type)``: entries ``(rows, tensor, capacity, buffer)`` -- ``buffer`` the ``[capacity]``
# FP32 tensor of one holding-stream request, ``tensor`` its ``[rows]`` view the last graph held
_RLAB_POOL: dict[tuple, list] = {}
_RLAB_POOL_MAX = 4  # free buffers kept per caller stream
_RLAB_POOL_STREAMS = 64  # caller streams with a free list
# the largest buffer: the small pool's request limit
_RLAB_POOL_ROWS = _SMALL_BLOCK_BYTES // 4
_RLAB_POOL_ALIGN = 128  # FP32 rows per 512-byte allocator block: a capacity rounded up to it takes the same block
# torch's own capture query under ``torch.cuda.is_current_stream_capturing``; ``None`` on a build without it
_CUDA_IS_CAPTURING = getattr(torch._C, "_cuda_isCurrentStreamCapturing", None)
_RLAB_POOL_ON = None not in (_CUDA_GET_DEVICE, _CUDA_GET_STREAM, _CUDA_IS_CAPTURING)


def _graph_rlab(rows: int, device: torch.device) -> Optional[tuple]:
    """A log-probability graph's ``[rows]`` FP32 label residuals from the free list of the caller's stream
    (:data:`_RLAB_POOL`): ``(list, entry)``, the entry ``(rows, tensor, capacity, buffer)`` the graph's holder owns
    (:attr:`_GraphRlab.own`) until it is freed (:meth:`_GraphRlab.__del__`), which appends the entry back to ``list``
    while the list holds fewer than :data:`_RLAB_POOL_MAX` entries and else lets the buffer go back to the allocator.
    ``None`` (no buffer) under a CUDA graph capture, from another current device, above the small-pool limit, or past
    :data:`_RLAB_POOL_STREAMS` streams.  The take pops the list's last entry; when the list is empty or that buffer has
    fewer than ``rows`` rows, the popped buffer goes back to the allocator and a new one is requested through
    :func:`_graph_rlab_tensor` (the holding stream's segment, so the caller's own blocks keep their placement), its
    capacity rounded up to the allocator's 512-byte block (the same block).  So a take of a large enough buffer makes no
    request, no stream switch and no stream mark.  A new buffer is zero-filled once, at its request (on the caller's
    stream, all ``capacity`` rows); a buffer taken from the list is bound as an earlier graph left it, with no fill: the
    holders bind it only on plans whose producers store every row a fold reads (:func:`_rlab_rows_stored`), so the rows
    they leave keep a zero or an earlier graph's residual, which no fold reads.

    Liveness: an entry is in one free list or owned by one holder, so two live holders never share a buffer.  The
    graph's work on it runs on the caller's stream (its backward on its forward's stream), and the list is that
    stream's, so the next graph to take the buffer works on it behind all of that work.

    A call on the device's default stream makes no capture query: a CUDA graph is captured on another stream (torch's
    capture refuses the default stream, and CUDA refuses a capture of the legacy default stream), so the default
    stream is never capturing."""
    index = device.index
    if _RLAB_POOL_ON and rows <= _RLAB_POOL_ROWS and _CUDA_GET_DEVICE() == index:
        key = _CUDA_GET_STREAM(index)
        if (
            key != (_RLAB_DEFAULT.get(index) or _rlab_default(index))
            and _CUDA_IS_CAPTURING()
        ):
            return None
        free = _RLAB_POOL.get(key)
        if free is None and len(_RLAB_POOL) < _RLAB_POOL_STREAMS:
            free = _RLAB_POOL.setdefault(key, [])
        if free is not None:
            try:
                entry = free.pop()
            except IndexError:  # none free (another thread may take the last one)
                entry = None
            if entry is None or entry[2] < rows:
                capacity = -(-rows // _RLAB_POOL_ALIGN) * _RLAB_POOL_ALIGN
                buffer = _graph_rlab_tensor(capacity, True, device)
                entry = (capacity, buffer, capacity, buffer)
            if entry[0] != rows:
                entry = (rows, entry[3][:rows], entry[2], entry[3])
            return free, entry
    return None


def _logprob_graph_rlab(
    X: torch.Tensor,
    row_index: Optional[torch.Tensor],
    *,
    backend: str,
    need_dx: bool,
    need_dw: bool,
) -> Optional["_GraphRlab"]:
    """The holder of a log-probability autograd graph's label residuals (:class:`_GraphRlab`), for the backward's
    ``[rows]`` loop rows (the forward's valid-row index): ``None`` when no backward can bind them (no gradient, another
    backend, no rows), else an empty holder.  The forward takes no buffer: the first backward that binds the holder
    takes one (:meth:`_Binding._call_rlab`, from the free list of its stream, :func:`_graph_rlab`: zero-filled when it
    is requested, else as an earlier graph left it), where a backward without a holder allocates its own (zero-filled
    for a ``dz`` arm, :func:`_rlab_fresh_zero`); a backward of another form (a counted plan) binds its own.  So no
    forward takes or fills a buffer -- a call that records no graph (no gradient, a reentrant checkpoint's first pass)
    and a checkpoint's recomputation (whose graph runs no backward) included -- and the later backwards of a retained
    graph bind the held tensor."""
    if backend != "cake" or not (need_dx or need_dw) or not X.is_cuda:
        return None
    rows = (
        (int(X.shape[0]) if X.ndim else 0)
        if row_index is None
        else int(row_index.numel())
    )
    if rows <= 0:
        return None
    return _GraphRlab()


# PyTorch's current-graph-task query (a private API), resolved once: ``None`` when this PyTorch lacks it
_GRAPH_TASK_KEEP_GRAPH = getattr(
    getattr(torch._C, "_autograd", None), "_get_current_graph_task_keep_graph", None
)


def _keep_graph() -> bool:
    """Whether the running backward keeps its graph (``retain_graph=True``, ``create_graph=True``), read from PyTorch's
    current graph task (a private API, resolved at import as ``_GRAPH_TASK_KEEP_GRAPH``; as in
    :mod:`.cake_backend_opt_in`).  ``True`` when that API is missing or cannot answer: the log-probability graph then
    keeps its label residuals until it is freed."""
    getter = _GRAPH_TASK_KEEP_GRAPH
    if getter is None:
        return True
    try:
        return bool(getter())
    except Exception:  # noqa: BLE001 -- outside a graph task (or an API change): keep
        return True


def _release_graph_rlab(ctx) -> None:
    """After a log-probability backward through the graph whose label residual holder is ``ctx.rlab``
    (:class:`_GraphRlab`): a backward that frees the graph (no ``retain_graph`` / ``create_graph``, :func:`_keep_graph`)
    drops the holder, so the buffer it owns goes back to the free list of its stream when the backward returns
    (:meth:`_GraphRlab.__del__`; every launch that reads it is queued on that stream by then) instead of when the
    autograd node is freed -- a graph kept alive past its backward (its output held) holds no buffer; a retained graph
    keeps it for its next backward."""
    if getattr(ctx, "rlab", None) is not None and not _keep_graph():
        ctx.rlab = None


def scatter_rows(
    rows: torch.Tensor, idx: Optional[torch.Tensor], num_rows: int
) -> torch.Tensor:
    """Rows of a compacted ``[T_v, ...]`` tensor back into a fresh ``[num_rows, ...]`` tensor with exact zeros
    elsewhere (``idx=None``: the identity, the tensor itself)."""
    if idx is None:
        return rows
    out = torch.zeros(
        (int(num_rows),) + tuple(rows.shape[1:]), dtype=rows.dtype, device=rows.device
    )
    if idx.numel():
        out.index_copy_(0, idx, rows)
    return out


def _gather_rows(values: dict[str, Any]) -> None:
    """Gather ``src[idx]`` into the preallocated ``out`` (host side; a chunk's ``X`` rows into the reusable ``x_c``
    buffer, or a caller's ``[T]`` operand into its compact ``[T_v]`` form)."""
    torch.index_select(values["src"], 0, values["idx"], out=values["out"])


def _rlab_zero(values: dict[str, Any]) -> None:
    """Zero the call's FP32 label residuals ``rlab`` ahead of its first row-gradient producer (:func:`_with_rlab_zero`)
    on a plan whose producers can leave a row a fold reads unwritten (:func:`_rlab_zero_needed`: a counted ``dz`` arm
    leaves the rows past its count, chunks that do not tile ``rlab`` leave rows to no producer): such a row reads 0,
    and the slab sum folds nothing into it.  ``row_grad`` writes every row of its chunk itself (+0 on a row with no
    label column) and an uncounted ``dz`` arm every row whose label lies in the head, the only rows a fold reads
    (:func:`_rlab_rows_stored`), so an uncounted plan over tiling chunks has no zero step."""
    values["rlab"].zero_()


# The host step of :func:`_rlab_zero` (key ``("rlab_zero", None)``, at most one per call; :func:`_rlab_zero_needed`).
RLAB_ZERO_STAGE = "rlab_zero"
_RLAB_ZERO_KEY = (RLAB_ZERO_STAGE, None)

# Host-side steps of the chunk loop (torch operators over the bound tensors, no kernel of the program, no allocation).
HOST_STAGES: dict[str, Callable[[dict[str, Any]], None]] = {
    "dx_reduce": _dx_reduce,
    "gather_rows": _gather_rows,
    RLAB_ZERO_STAGE: _rlab_zero,
}


def stages_for_entry(
    entry: str,
    *,
    need_dx: bool = True,
    need_dw: bool = True,
    grad_weight_dtype=torch.bfloat16,
    fuse_dw_cast: Optional[bool] = None,
    num_chunks: Optional[int] = None,
    dx_cast: bool = True,
) -> tuple[str, ...]:
    """The registry's base stages of an entry point's plans (``need_dx`` / ``need_dw`` drop the GEMMs of frozen
    inputs): the plain forms the per-chunk instance rules start from (:attr:`Plan.stages`, :func:`reachable_variants`).
    A plan launches the ``_fold`` form of its fused weight-gradient cast (:data:`DW_FOLD_STAGES`) instead of the plain
    cast named here, and the dW fold's row programs (:data:`DW_LABEL_INDEX_STAGE` above
    :data:`DW_FOLD_SCAN_MAX_ROWS` loop rows, :data:`DW_LABEL_FOLD_STAGE` without a fused cast); :attr:`Plan.stages`
    names them (:data:`STAGE_ORDER`).  The plain casts stay what the public :func:`dw_cast` without ``dw_fold`` and the
    support path bind.

    ``fuse_dw_cast`` (default :func:`fuse_dw_cast_default`): the weight gradient's last chunk comes out of the fused
    GEMM ``gemm_dw_cast_bf16`` / ``gemm_dw_cast_f32`` instead of the flat ``scale_cast``; ``gemm_dw_acc`` then
    accumulates the chunks before it and is absent when ``num_chunks`` is given as 1 (unknown: kept).
    ``dx_cast=False`` leaves the flat ``dX`` cast out: the caller finalizes ``dx_acc`` itself (the fused dX finalize of
    a compacted log-probability backward scatters it in one pass, :func:`finalize_dx`).  The ``slab_sum`` kernel, the
    last FP32 write of every chunk's dX rows (the slab adds of a K-sliced dX GEMM and the fold of the rows' FP32 label
    residuals), is a per-chunk instance like the dX GEMM's ``_s`` form (:attr:`Plan.stages`), not listed here.
    """
    if entry not in ENTRIES:
        raise ValueError(f"entry must be one of {ENTRIES}")
    fp32 = entry == "loss" and grad_weight_dtype == torch.float32
    stages = ["gemm_logits", "row_finalize"]
    if entry == "loss":
        stages.append("loss_reduce")
    else:
        stages.append("gemm_logits_nostats")
    if need_dx or need_dw:
        stages.append("row_grad")
    if need_dx:
        stages += ["gemm_dx"] + (["scale_cast_bf16"] if dx_cast else [])
    if need_dw:
        if _resolve_fuse(fuse_dw_cast):
            if num_chunks is None or int(num_chunks) > 1:
                stages.append("gemm_dw_acc")
            stages.append("gemm_dw_cast_f32" if fp32 else "gemm_dw_cast_bf16")
        else:
            stages += ["gemm_dw_acc", "scale_cast_f32" if fp32 else "scale_cast_bf16"]
    return tuple(s for s in STAGES if s in stages)


def generated_program_available(
    device: Optional[torch.device] = None,
    *,
    entry: str = "loss",
) -> bool:
    """True when this checkout registers a contract program for ``device`` with every stage the entry point needs --
    the base stages plus every variant the per-chunk instance rules can select for the record's geometry and
    architecture (:func:`reachable_variants`)."""
    arch = arch_for(device)
    if arch is None:
        return False
    try:
        name = select_module(arch)
    except NotImplementedError:
        return False
    record = MODULES[name]
    if str(record.get("abi", ABI_CONTRACT)) != ABI_CONTRACT:
        return False
    stages = registered_stages(name)
    needed = set(stages_for_entry(entry)) | set(
        stages_for_entry(entry, grad_weight_dtype=torch.float32)
    )
    needed |= reachable_variants(needed, arch, dx_max_slices(stages))
    # the dW fold: the ``_fold`` form of every fused cast form and the label index / in-place fold kernels, once the
    # stage table names them (the render of their builds)
    needed |= {
        s
        for s in (
            *(dw_fold_twin(s) for s in needed),
            DW_LABEL_INDEX_STAGE,
            DW_LABEL_FOLD_STAGE,
        )
        if s is not None and s in STAGES
    }
    if dx_finalize_default():
        needed |= set(DX_FINALIZE_STAGES)
    # every call that computes dX folds its rows' FP32 label residuals in the slab sum (:func:`_dx_keys`)
    needed.add("slab_sum")
    if hidden_count_default() and toolchain_runs_hidden_count(arch):
        needed.add(HIDDEN_COUNT_STAGE)
    return all(stage in stages for stage in needed)


# ---------------------------------------------------------------------------
# Validation and planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Problem:
    """Validated geometry and options of one call."""

    num_rows: int  # T
    hidden: int  # H
    vocab: int  # V
    chunk: int  # C
    ld_x: int  # leading stride of X as launched (after a copy: H)
    x_copy: bool  # X is materialized contiguously (leading stride not a TMA pitch)
    objective: str
    loss_div: Optional[float]
    grad_weight_dtype: torch.dtype
    entry: str = "loss"
    # the call has a temperature (log-probability entry; :class:`_TemperatureProblem`, :func:`_with_temperature`): the
    # row vectors include the compact FP32 ``temperature`` every logits / row stage of the chunk loop reads
    # (:func:`stage_values`); the value never enters a plan or a key.  A class attribute, not a field: a call without
    # a temperature constructs exactly the problem it constructed before
    temperature: ClassVar[bool] = False

    @property
    def mode(self) -> int:
        """``mode`` of ``row_finalize`` in the forward."""
        if self.entry == "logprob":
            return MODE_NONE
        return MODE_CE if self.objective == "ce" else MODE_POLICY


class _TemperatureProblem(Problem):
    """The :class:`Problem` of a log-probability call with a temperature (:func:`_with_temperature`)."""

    temperature: ClassVar[bool] = True


def _with_temperature(problem: Problem) -> Problem:
    """``problem`` of a call that has a temperature (:attr:`Problem.temperature`; log-probability entry only)."""
    if problem.entry != "logprob":
        raise ValueError("temperature belongs to the log-probability entry")
    return _TemperatureProblem(*(getattr(problem, f.name) for f in fields(Problem)))


def _assert_on_device(condition: torch.Tensor, message: str) -> None:
    try:
        torch._assert_async(condition, message)
    except TypeError:  # a PyTorch without the message argument
        torch._assert_async(condition)


def _positive_scalar(value, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be a scalar")
        if value.is_cuda:
            raise ValueError(
                f"{name} must be a Python number or a CPU scalar (a device value would synchronize)"
            )
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


class _Temperature(NamedTuple):
    """A validated temperature (:func:`_resolve_temperature`): ``kind`` ``"scalar"`` with ``value`` the FP32 value as
    a Python float, or ``"tensor"`` with ``value`` the caller's FP32 ``[T]`` tensor (contiguous).  Passed on as is by
    a later :func:`_resolve_temperature` of the same call (no second check)."""

    kind: str
    value: Any


# ``_resolve_temperature`` results: ``None`` (the default path, no temperature) or a :class:`_Temperature`.
TemperatureForm = Optional[_Temperature]


def _fp32(value: float) -> float:
    """``value`` rounded once to FP32 (round to nearest even), as a Python float; ``OverflowError`` past FP32's
    range."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _resolve_temperature(
    temperature, T: int, device: torch.device, *, check: bool = False
) -> TemperatureForm:
    """Validate the ``temperature`` keyword of the log-probability entry for a call of ``T`` rows on ``device`` and
    return its form: ``None`` for the default path (no temperature, or a scalar whose FP32 value is exactly 1.0: the
    call runs the path without a temperature, bitwise today's), ``_Temperature("scalar", s)`` (``s`` the FP32 value as
    a Python float) or ``_Temperature("tensor", tau)`` (the per-token FP32 ``[T]`` tensor, made contiguous: a copy
    keeps the bits).  An already resolved :class:`_Temperature` is returned as is (its tensor's shape and device are
    checked again; its values are not).

    * A Python ``int`` / ``float`` or a 0-dim CPU tensor: a positive finite number whose FP32 rounding is still
      positive and finite (no underflow to 0, no overflow to inf); ``bool`` is rejected.  A 0-dim CUDA tensor is
      rejected (reading it would synchronize).
    * A 1-D tensor: ``float32``, shape ``(T,)``, on ``device``; any stride.  Every entry -- ignored rows included --
      must be positive and finite.  On CUDA the values are checked by a device-side assertion queued before every
      kernel that reads them (no host synchronization; like a wrong ``num_valid_rows``, a failing assertion ends the
      CUDA context); ``check=True`` reads the check back once and raises ``ValueError`` instead.  CPU tensors are
      checked on the host.
    * A tensor with ``requires_grad=True`` is rejected: the temperature is not differentiable (pass
      ``temperature.detach()``).
    * Anything else is a ``ValueError``.
    """
    if temperature is None:
        return None
    if type(temperature) in (float, int) and temperature == 1:
        return None  # the default value (``bool`` is not ``int`` here)
    if isinstance(temperature, _Temperature):  # resolved earlier in the same call
        if temperature.kind == "tensor" and (
            tuple(temperature.value.shape) != (int(T),)
            or temperature.value.device != device
        ):
            raise ValueError(
                "the resolved temperature does not match the call's rows or device"
            )
        return temperature
    if isinstance(temperature, torch.Tensor):
        if temperature.requires_grad:
            raise ValueError(
                "temperature is not differentiable: pass temperature.detach() (a tensor with requires_grad=True was given)"
            )
        if temperature.ndim == 0:
            if temperature.device.type != "cpu":
                raise ValueError(
                    "a scalar temperature must be a Python number or a CPU scalar: pass a Python number; reading a "
                    f"{temperature.device.type} value would synchronize with the device"
                )
            value = _positive_scalar(temperature, "temperature")
        elif temperature.ndim == 1:
            if temperature.dtype != torch.float32:
                raise ValueError(
                    f"a per-token temperature must be a float32 tensor, got dtype {temperature.dtype}"
                )
            if int(temperature.shape[0]) != int(T):
                raise ValueError(
                    f"a per-token temperature must have shape ({int(T)},) (one value per row of X), got "
                    f"{tuple(temperature.shape)}"
                )
            if temperature.device != device:
                raise ValueError(
                    f"a per-token temperature must be on X's device {device}, got {temperature.device}"
                )
            tau = temperature.contiguous()
            if int(T) > 0:
                # NaN fails ``> 0``, +inf fails ``< inf``
                ok = (tau > 0) & (tau < math.inf)
                if check or tau.device.type != "cuda":
                    # the one synchronization of the checked path
                    if not bool(ok.all()):
                        raise ValueError(
                            "temperature values must be positive and finite on every row (ignored rows included)"
                        )
                else:
                    _assert_on_device(
                        ok.all(),
                        "temperature values must be positive and finite on every row (ignored rows included)",
                    )
            return _Temperature("tensor", tau)
        else:
            raise ValueError(
                f"temperature must be a number or a float32 [T] tensor, got a tensor of shape {tuple(temperature.shape)}"
            )
    elif isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(
            "temperature must be a positive number or a float32 [T] tensor, got "
            f"{type(temperature).__name__}"
        )
    else:
        try:
            value = _positive_scalar(temperature, "temperature")
        except OverflowError:  # an int past the float range
            raise ValueError(
                "temperature is not a positive finite FP32 number (an int too large for a float)"
            ) from None
    try:
        s = _fp32(value)
    except OverflowError:
        s = math.inf
    if not 0.0 < s < math.inf:
        raise ValueError(
            f"temperature {value!r} is not a positive finite FP32 number (it rounds to {s!r})"
        )
    return None if s == 1.0 else _Temperature("scalar", s)


def _temperature_rows(
    form: TemperatureForm,
    row_index: Optional[torch.Tensor],
    rows: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """The compact FP32 ``[rows]`` temperature the kernels read at ``row0 + r`` (``None`` for the default path): the
    caller's ``[T]`` tensor itself when the chunk loop is not compacted, its ``index_select`` by ``row_index`` when it
    is; ``torch.full`` of the FP32 value for a scalar (the same bits in every row, so a scalar ``s`` and
    ``torch.full((T,), s)`` run the same kernels on the same operands)."""
    if form is None:
        return None
    kind, value = form
    if kind == "scalar":
        return torch.full((int(rows),), value, dtype=torch.float32, device=device)
    return value if row_index is None else value.index_select(0, row_index)


def _check_temperature_arms(
    has_temperature: bool, logprob_lbl=None, logprob_dz=None
) -> None:
    """A temperature runs the log-probability entry's logits GEMM arms (the label-column forward and the ``dz``
    recompute, :data:`TEMPERATURE_STAGES`): with one, an explicit ``logprob_lbl=False`` / ``logprob_dz=False`` is
    rejected on every backend."""
    if not has_temperature:
        return
    for name, value in (("logprob_lbl", logprob_lbl), ("logprob_dz", logprob_dz)):
        if value is not None and not bool(value):
            raise ValueError(
                f"{name}=False is not available with a temperature: the temperature forms are the logits GEMM arms "
                "(leave the switch at its default)"
            )


def validate_lm_head_det_inputs(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str = "ce",
    loss_div=None,
    infer_logp: Optional[torch.Tensor] = None,
    loss_weights: Optional[torch.Tensor] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    entry: str = "loss",
    geometry: Geometry = DEFAULT_GEOMETRY,
) -> Problem:
    """Shape / dtype / stride validation shared by the entry points.

    Returns the :class:`Problem`.  Device placement is checked separately so
    this runs on host tensors.  ``T == 0`` is accepted (the eager entry points
    return zeros for it without launching).
    """
    if entry not in ENTRIES:
        raise ValueError(f"entry must be one of {ENTRIES}")
    if X.ndim != 2 or X.dtype != torch.bfloat16:
        raise ValueError("X must be a BF16 [T, H] tensor")
    if W.ndim != 2 or W.dtype != torch.bfloat16:
        raise ValueError("W must be a BF16 [V, H] tensor")
    if not W.is_contiguous():
        raise ValueError("W must be contiguous")
    num_rows, hidden = int(X.shape[0]), int(X.shape[1])
    vocab, w_hidden = int(W.shape[0]), int(W.shape[1])
    if w_hidden != hidden:
        raise ValueError(
            f"W has {w_hidden} columns, X has {hidden}: the hidden sizes differ"
        )
    if hidden < 1 or hidden % geometry.hidden_multiple:
        raise ValueError(
            f"H must be a positive multiple of {geometry.hidden_multiple}, got {hidden}"
        )
    if vocab < 1 or vocab % geometry.vocab_multiple:
        raise ValueError(
            f"V must be a positive multiple of {geometry.vocab_multiple}, got {vocab}"
        )
    if hidden % geometry.dx_item_cols or hidden % geometry.dw_item_cols:
        raise ValueError(
            f"H must be a multiple of the {geometry.dx_item_cols}-column dX and {geometry.dw_item_cols}-column "
            f"weight-gradient work items, got {hidden}"
        )
    if vocab % geometry.logits_item_cols:
        raise ValueError(
            f"V must be a multiple of the {geometry.logits_item_cols}-column logits work item, got {vocab}"
        )
    if X.stride(1) != 1:
        raise ValueError("X rows must be contiguous (stride(1) == 1)")
    ld_x = int(X.stride(0))
    if num_rows > 1 and ld_x < hidden:
        raise ValueError("X must be row-major with a leading stride of at least H")
    # The TMA operands need a 16 B row pitch and base; otherwise X is materialized contiguously (reported).
    x_copy = bool(
        num_rows and (ld_x < hidden or ld_x % geometry.ld_multiple or X.data_ptr() % 16)
    )
    if x_copy or num_rows == 0:
        ld_x = hidden
    if labels.ndim != 1 or int(labels.shape[0]) != num_rows:
        raise ValueError("labels must be a [T] tensor")
    if labels.dtype != torch.int64:
        raise ValueError("labels must be int64 (-100 marks ignored rows)")
    if (
        isinstance(chunk_size, bool)
        or int(chunk_size) != chunk_size
        or int(chunk_size) < 1
    ):
        raise ValueError("chunk_size must be a positive integer")
    if int(chunk_size) > 65535:
        raise ValueError(
            "chunk_size must not exceed 65535 (the row kernels index the chunk row by blockIdx.y)"
        )
    if grad_weight_dtype not in GRAD_WEIGHT_DTYPES:
        raise ValueError("grad_weight_dtype must be torch.bfloat16 or torch.float32")
    if entry == "logprob":
        if (
            objective != "ce"
            or loss_div is not None
            or infer_logp is not None
            or loss_weights is not None
        ):
            raise ValueError(
                "the log-probability entry point takes no objective arguments"
            )
        return Problem(
            num_rows,
            hidden,
            vocab,
            int(chunk_size),
            ld_x,
            x_copy,
            "ce",
            None,
            grad_weight_dtype,
            entry,
        )
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    if objective == "ce":
        if loss_div is None:
            raise ValueError(
                "objective='ce' needs loss_div (a caller-supplied positive scalar)"
            )
        if infer_logp is not None or loss_weights is not None:
            raise ValueError("infer_logp and loss_weights belong to objective='policy'")
        loss_div = _positive_scalar(loss_div, "loss_div")
    else:
        if loss_div is not None:
            raise ValueError("loss_div belongs to objective='ce'")
        if infer_logp is None or loss_weights is None:
            raise ValueError("objective='policy' needs infer_logp and loss_weights")
        for name, t in (("infer_logp", infer_logp), ("loss_weights", loss_weights)):
            if t.ndim != 1 or int(t.shape[0]) != num_rows or t.dtype != torch.float32:
                raise ValueError(f"{name} must be an FP32 [T] tensor")
            if not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
    return Problem(
        num_rows,
        hidden,
        vocab,
        int(chunk_size),
        ld_x,
        x_copy,
        objective,
        loss_div,
        grad_weight_dtype,
        entry,
    )


def plan_chunks(num_rows: int, chunk: int) -> tuple[tuple[int, int], ...]:
    """``(row0, rows_c)`` of every chunk in launch order: full chunks first, the
    tail (``T % C``) last, never dropped, never padded; empty for ``T == 0``."""
    if int(chunk) < 1:
        raise ValueError("chunk must be positive")
    return tuple(
        (row0, min(int(chunk), int(num_rows) - row0))
        for row0 in range(0, int(num_rows), int(chunk))
    )


def _kept_property(fn: Callable[[Any], Any]) -> property:
    """A read-only property of a frozen plan, formed on first use and kept on the instance under the key of the
    defining class's function (``_kept_<qualname>``), so an override that reads ``super()``'s value reads the base
    class's own kept value: one forming per plan and class, the same value (a plan's fields never change).  The
    getter wraps ``fn`` (:func:`functools.wraps`): its name, docstring and ``__wrapped__`` are ``fn``'s, so
    :func:`inspect.getsource` of the property's ``fget`` reads ``fn``'s body."""
    key = f"_kept_{fn.__qualname__}"

    @functools.wraps(fn)
    def get(self):
        state = self.__dict__
        value = state.get(key)
        if value is None:
            value = state[key] = fn(self)
        return value

    return property(get, doc=fn.__doc__)


@dataclass(frozen=True)
class Plan:
    """The chunk schedule of one binding."""

    problem: Problem
    chunks: tuple[tuple[int, int], ...]
    need_dx: bool
    need_dw: bool
    geometry: Geometry = DEFAULT_GEOMETRY
    dx_slices: tuple[
        int, ...
    ] = ()  # K-slice count of the dX GEMM per chunk (empty = one slice everywhere)
    valid_rows: Optional[int] = (
        None  # rows of the compacted chunk loop (the valid rows); None = every row of the caller
    )
    fuse_dw_cast: bool = False  # the last chunk's weight-gradient GEMM runs in the backward with the fused scale + cast
    variants: tuple[
        ChunkVariants, ...
    ] = ()  # per chunk: the GEMM instance knobs the rules resolved (empty = defaults)
    dx_finalize: bool = False  # a K-sliced dX GEMM's slabs are added by the ``slab_sum`` kernel (else the host's ``add_`` chain)
    dx_cast: bool = True  # the backward casts ``dx_acc`` into ``dx_out`` (False: the caller finalizes ``dx_acc``, :func:`finalize_dx`)
    # the hidden valid-row count (eager entry points): chunk 0's row gather and logits GEMM ran in device-count form before
    # the count was known (:func:`_hidden_count_begin`), so the forward / recompute key sequences start at chunk 0's row
    # kernels; ``hidden_logits_group_m`` is the raster rule's height at the buffer extent, ``hidden_stats`` the GEMM form
    hidden_count: bool = False
    hidden_logits_group_m: Optional[int] = None
    hidden_stats: bool = True
    # the log-probability entry's logits GEMM arms (:data:`LOGPROB_DZ_STAGE`, :data:`LOGPROB_LBL_STAGE`): the backward's
    # recompute writes ``dz`` itself (no ``row_grad``), the forward writes the statistics and the label column only
    logprob_dz: bool = False
    logprob_lbl: bool = False
    # the zero-gradient row skip of the log-probability backward (:data:`DCNT_BASES`): the dz arm and the weight-gradient
    # GEMMs run their ``_dcnt`` forms, bounded by the per-chunk device counts ``t["dcnt"]`` of the rows the call ordered
    # first (:func:`zero_dlogp_partition`); the dX GEMM keeps its forms (every row of the chunk)
    dcnt: bool = False
    # the label residual fold in the compact dX cast (:func:`cast_fold_rows`): the one-slice chunks of a compacted plan
    # under the fused dX finalize launch no fold-alone slab sum; the scatter cast that reads their rows folds them
    cast_fold: bool = False
    # the padded A extents of a small compacted one-chunk call (:func:`a_extent_rows`; 0 = the chunk's rows): the
    # logits GEMMs read the gathered rows through a tensor map of ``a_rows`` rows, the dX GEMM the chunk's ``dz``
    # through one of ``dx_a_rows`` rows, each a chunk buffer of that many rows.  Their rows past the chunk form only
    # accumulator rows that no epilogue stores: the gather buffer's hold copies of the last valid row when a host
    # count padded the call's index (:func:`valid_rows` ``extent``), else zeros, and the ``dz`` buffer's zeros
    # (:func:`_bind_a_extents`).  ``M``, ``C``, the statistics and every per-row operand keep the chunk's rows
    a_rows: int = 0
    dx_a_rows: int = 0
    # the plan runs the temperature forms (:class:`_TemperaturePlan`, :func:`make_plan_temperature`).  A class
    # attribute, not a field: a plan without a temperature is built as before
    temperature: ClassVar[bool] = False
    # the kept-logits form of the log-probability entry (:class:`_KeptPlan`); not a field: the default plan is unchanged
    logprob_keep: ClassVar[bool] = False

    def variants_of(self, index: int) -> ChunkVariants:
        return self.variants[index] if self.variants else _NO_VARIANTS

    @functools.cached_property
    def cast_fold_range(self) -> tuple[int, int]:
        """The rows :func:`cast_fold_rows` names, formed on first use: the plan is frozen, so its key sequences, a
        runner's cast check and every call's fold operands (:func:`cast_fold_operands`) read one range."""
        return _cast_fold_range(self)

    def hidden_logits_stage(self) -> str:
        """The device-count logits GEMM form chunk 0 ran on the hidden valid-row count path (its raster height
        ``hidden_logits_group_m`` is a launch scalar)."""
        return stage_variant(
            "gemm_logits" if self.hidden_stats else "gemm_logits_nostats", count=True
        )

    def logits_stage(self, index: int, *, stats: bool = True) -> str:
        """The logits GEMM form of chunk ``index`` (``stats=False``: the log-probability backward's recompute).  One
        form per entry: the chunk's raster height is a launch scalar (:attr:`ChunkVariants.logits_group_m`)."""
        self.variants_of(index)  # the chunk exists
        return stage_variant("gemm_logits" if stats else "gemm_logits_nostats")

    def forward_logits_stage(self, index: int) -> str:
        """The forward's logits GEMM of chunk ``index``: the label-column arm of the log-probability entry
        (:attr:`logprob_lbl`), else :meth:`logits_stage`."""
        stage = self.logits_stage(index)
        return LOGPROB_LBL_STAGE if self.logprob_lbl else stage

    def recompute_stage(self, index: int) -> str:
        """The log-probability backward's recompute GEMM of chunk ``index``: the ``dz`` arm (:attr:`logprob_dz`; its
        ``_dcnt`` form under the zero-gradient row skip, :attr:`dcnt`), else the stats-free logits GEMM that
        ``row_grad`` follows."""
        stage = self.logits_stage(index, stats=False)
        return (
            stage_variant(LOGPROB_DZ_STAGE, dcnt=self.dcnt)
            if self.logprob_dz
            else stage
        )

    @property
    def row_finalize_stage(self) -> str:
        """The forward's row kernel (its temperature form in a :class:`_TemperaturePlan`)."""
        return "row_finalize"

    def dx_stage_of(self, index: int) -> str:
        """The dX GEMM form of chunk ``index`` (K-sliced or not, its tile and ring depth; the slice count is a launch
        scalar, :meth:`dx_slices_of`)."""
        v = self.variants_of(index)
        return dx_stage(
            self.dx_slices_of(index),
            v.dx_tile_n,
            v.dx_stages,
            split=v.dx_split is not None,
            swab=v.dx_swab,
        )

    def dw_acc_stage(self, index: int) -> str:
        """The weight-gradient accumulate form of chunk ``index`` (blocked when the block rule set a ``group_n``; the
        raster height and the block width are launch scalars; counted under the zero-gradient row skip)."""
        v = self.variants_of(index)
        return stage_variant(
            "gemm_dw_acc",
            blocked=v.dw_group_n is not None,
            epi_store=v.dw_epi_store,
            dcnt=self.dcnt,
        )

    # compact / rows / num_chunks / num_tiles: formed on first use and kept on the plan (it is frozen), so the many
    # reads of a binding's call and of its forming read an attribute

    @functools.cached_property
    def compact(self) -> bool:
        """The chunk loop runs over the valid rows only (gather / scatter around the kernels)."""
        return self.valid_rows is not None

    @functools.cached_property
    def rows(self) -> int:
        """Rows the chunk loop processes: the valid rows when compacted, else ``T``."""
        return int(self.valid_rows) if self.compact else int(self.problem.num_rows)

    @functools.cached_property
    def num_chunks(self) -> int:
        return len(self.chunks)

    @functools.cached_property
    def num_tiles(self) -> int:
        return -(-self.problem.vocab // self.geometry.stats_tile)

    def dx_slices_of(self, index: int) -> int:
        return int(self.dx_slices[index]) if self.dx_slices else 1

    @property
    def dx_ws_slabs(self) -> int:
        """FP32 ``[rows, H]`` slabs of the K-slice workspace the plan needs (largest slice count - 1)."""
        return int(max(self.dx_slices, default=1)) - 1 if self.need_dx else 0

    @property
    def dw_deferred(self) -> bool:
        """The last chunk's weight-gradient GEMM runs in the backward with the upstream scale and the output cast fused
        into its epilogue (:data:`DW_CAST_STAGES`); the forward accumulates the chunks before it only."""
        return bool(self.need_dw and self.fuse_dw_cast and self.num_chunks > 0)

    @property
    def dw_acc_needed(self) -> bool:
        """The FP32 ``[V, H]`` accumulator exists: every unfused plan, and a fused plan of more than one chunk."""
        return bool(self.need_dw and not (self.dw_deferred and self.num_chunks == 1))

    @property
    def dw_fold_mode(self) -> int:
        """How the dW label residual fold (:data:`DW_FOLD_SUFFIX`) finds the rows of a vocabulary row: a scan of the
        labels (:data:`DW_FOLD_MODES` ``"scan"``) for a call of at most :data:`DW_FOLD_SCAN_MAX_ROWS` loop rows, else the call's label
        index (:data:`DW_FOLD_MODES` ``"index"``, built by :data:`DW_LABEL_INDEX_STAGE`)."""
        return (
            DW_FOLD_MODES["scan"]
            if self.rows <= DW_FOLD_SCAN_MAX_ROWS
            else DW_FOLD_MODES["index"]
        )

    @property
    def dw_label_index(self) -> bool:
        """The plan builds the call's label index (:data:`DW_LABEL_INDEX_STAGE`) before its first dW fold."""
        return bool(
            self.need_dw
            and self.num_chunks > 0
            and self.dw_fold_mode == DW_FOLD_MODES["index"]
        )

    @property
    def dw_acc_fold(self) -> bool:
        """The plan folds the call's FP32 label residuals into its FP32 dW accumulator in place
        (:data:`DW_LABEL_FOLD_STAGE`) after the last accumulate: a plan with dW whose last chunk is not deferred to the
        fused cast (its flat cast then reads the folded accumulator, :func:`dw_fold_keys`)."""
        return bool(self.need_dw and not self.dw_deferred and self.num_chunks > 0)

    @property
    def last_chunk(self) -> tuple[int, int]:
        """``(row0, rows_c)`` of the last chunk (``(0, 0)`` without chunks)."""
        return self.chunks[-1] if self.chunks else (0, 0)

    @_kept_property
    def stages(self) -> tuple[str, ...]:
        base = stages_for_entry(
            self.problem.entry,
            need_dx=self.need_dx,
            need_dw=self.need_dw,
            grad_weight_dtype=self.problem.grad_weight_dtype,
            fuse_dw_cast=self.fuse_dw_cast,
            num_chunks=self.num_chunks,
            dx_cast=self.dx_cast,
        )
        used = {s for s in base if s not in GEMM_STAGES}
        if self.need_dx:
            # every chunk's dX rows end with the slab sum: the slab adds of a K-sliced dX GEMM under the fused finalize
            # and the fold of the rows' FP32 label residuals (:func:`_dx_keys`)
            used.add("slab_sum")
        for index in range(self.num_chunks):
            if "gemm_logits" in base:
                used.add(self.forward_logits_stage(index))
            if "gemm_logits_nostats" in base:
                used.add(self.recompute_stage(index))
            if "gemm_dx" in base:
                used.add(self.dx_stage_of(index))
            if "gemm_dw_acc" in base and not (
                self.dw_deferred and index == self.num_chunks - 1
            ):
                used.add(self.dw_acc_stage(index))
        if self.dw_deferred:
            used.add(self.dw_cast_stage)
        if self.dw_label_index:
            used.add(DW_LABEL_INDEX_STAGE)  # the dW fold's label index
        if self.dw_acc_fold:
            used.add(DW_LABEL_FOLD_STAGE)  # the in-place dW fold before the flat cast
        if _flat_cast_folds(self):
            used.add(DX_CAST_FOLD_STAGE)  # the flat dX cast's fold program
        if self.hidden_count:
            used.add(HIDDEN_COUNT_STAGE)
            used.add(self.hidden_logits_stage())
        elif self.logprob_dz:
            used.discard("row_grad")  # every chunk's recompute writes ``dz`` itself
        return tuple(s for s in STAGE_ORDER if s in used)

    @property
    def dw_cast_stage(self) -> str:
        """The stage that writes the final ``dW``: the fused GEMM of the deferred last chunk in its ``_fold`` form (the
        cast folds the call's FP32 label residuals, :data:`DW_FOLD_SUFFIX`), else the flat cast (of the accumulator the
        in-place fold folded, :attr:`dw_acc_fold`)."""
        fp32 = (
            self.problem.entry == "loss"
            and self.problem.grad_weight_dtype == torch.float32
        )
        if self.dw_deferred:
            v = self.variants_of(self.num_chunks - 1)
            return stage_variant(
                "gemm_dw_cast_f32" if fp32 else "gemm_dw_cast_bf16",
                blocked=fp32
                and v.dw_group_n is not None,  # the bf16 cast keeps the 1-D raster
                epi_store="tma"
                if v.dw_cast_tma
                else None,  # the TMA form of the bf16 cast (dw_cast_tma_rule)
                fold=True,  # the cast folds the call's FP32 label residuals (DW_FOLD_SUFFIX)
                dcnt=self.dcnt,  # the counted form under the zero-gradient row skip (bf16 only)
            )
        return "scale_cast_f32" if fp32 else "scale_cast_bf16"


class _TemperaturePlan(Plan):
    """A :class:`Plan` with the temperature forms (:data:`TEMPERATURE_STAGES`, :func:`make_plan_temperature`: a
    log-probability plan of a registered program whose call has a temperature, which then runs both logits GEMM
    arms): the forward's logits GEMM, chunk 0's device-count GEMM, ``row_finalize`` and the backward's ``dz``
    recompute run their ``_tau`` forms.  The reference path keeps the plan without them and reads the temperature
    from the host values (:attr:`Problem.temperature`).  Under the zero-gradient row skip (:attr:`Plan.dcnt`,
    :func:`make_plan_temperature`) this plan is the mixed one: the ``dz`` recompute runs its uncounted temperature form
    over every row of the chunk (a zero-gradient row's ``dz`` is zero: ``RN(0 / tau) = 0``), the weight-gradient GEMMs
    their ``_dcnt`` forms; :class:`_CountedTemperaturePlan` counts the ``dz`` recompute too."""

    temperature: ClassVar[bool] = True
    # the plan class without the temperature forms (:meth:`without_temperature`)
    plain: ClassVar[type] = Plan
    # whether the ``dz`` recompute runs its counted temperature form under the skip (:class:`_CountedTemperaturePlan`)
    counted_dz: ClassVar[bool] = False

    def without_temperature(self) -> Plan:
        """The same plan without the temperature forms: the twin on which :func:`stage_values_temperature` checks a
        temperature form.  The twin of the mixed plan's uncounted ``dz`` temperature form is the uncounted
        ``gemm_logits_dz``, so the twin keeps :attr:`Plan.dcnt` off; the counted dW forms of a plan under the
        zero-gradient row skip are checked on the plan itself (:class:`_CountedTemperaturePlan` keeps it on)."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values["dcnt"] = False
        return self.plain(**values)

    def hidden_logits_stage(self) -> str:
        """The temperature form of :meth:`Plan.hidden_logits_stage`."""
        return stage_form(
            "gemm_logits" if self.hidden_stats else "gemm_logits_nostats",
            count=True,
            temperature=True,
        )

    def forward_logits_stage(self, index: int) -> str:
        """The temperature form of the label-column arm (:attr:`logprob_lbl`)."""
        self.logits_stage(index)  # the chunk exists
        if not self.logprob_lbl:
            raise ValueError("a temperature plan runs the label-column arm")
        return LOGPROB_LBL_TAU_STAGE

    def recompute_stage(self, index: int) -> str:
        """The temperature form of the ``dz`` arm (:attr:`logprob_dz`): the counted one under the skip of a
        :class:`_CountedTemperaturePlan`."""
        self.logits_stage(index, stats=False)  # the chunk exists
        if not self.logprob_dz:
            raise ValueError("a temperature plan runs the dz arm")
        return (
            LOGPROB_DZ_DCNT_TAU_STAGE
            if self.counted_dz and self.dcnt
            else LOGPROB_DZ_TAU_STAGE
        )

    @property
    def row_finalize_stage(self) -> str:
        return ROW_FINALIZE_TAU_STAGE

    @_kept_property
    def stages(self) -> tuple[str, ...]:
        """:attr:`Plan.stages` with the temperature forms, in the launch order of
        :data:`cake_jit.STAGES_WITH_TEMPERATURE`."""
        base = stages_for_entry(
            self.problem.entry,
            need_dx=self.need_dx,
            need_dw=self.need_dw,
            grad_weight_dtype=self.problem.grad_weight_dtype,
            fuse_dw_cast=self.fuse_dw_cast,
            num_chunks=self.num_chunks,
            dx_cast=self.dx_cast,
        )
        used = {s for s in base if s not in GEMM_STAGES}
        if "row_finalize" in used:
            used.discard("row_finalize")
            used.add(ROW_FINALIZE_TAU_STAGE)
        if self.need_dx:
            # every chunk's dX rows end with the slab sum: the slab adds of a K-sliced dX GEMM under the fused finalize
            # and the fold of the rows' FP32 label residuals (:func:`_dx_keys`)
            used.add("slab_sum")
        for index in range(self.num_chunks):
            if "gemm_logits" in base:
                used.add(self.forward_logits_stage(index))
            if "gemm_logits_nostats" in base:
                used.add(self.recompute_stage(index))
            if "gemm_dx" in base:
                used.add(self.dx_stage_of(index))
            if "gemm_dw_acc" in base and not (
                self.dw_deferred and index == self.num_chunks - 1
            ):
                used.add(self.dw_acc_stage(index))
        if self.dw_deferred:
            used.add(self.dw_cast_stage)
        if self.dw_label_index:
            used.add(DW_LABEL_INDEX_STAGE)  # the dW fold's label index
        if self.dw_acc_fold:
            used.add(DW_LABEL_FOLD_STAGE)  # the in-place dW fold before the flat cast
        if self.hidden_count:
            used.add(HIDDEN_COUNT_STAGE)
            used.add(self.hidden_logits_stage())
        if self.logprob_dz:
            # every chunk's recompute writes ``dz`` itself; a hidden-count plan keeps chunk 0's ``row_grad`` for its
            # recount, which a call with a temperature never takes (no temperature form of ``row_grad``)
            used.discard("row_grad")
        return tuple(s for s in STAGE_ORDER_WITH_TEMPERATURE if s in used)


class _CountedTemperaturePlan(_TemperaturePlan):
    """A :class:`_TemperaturePlan` under the zero-gradient row skip (:attr:`Plan.dcnt`) whose ``dz`` recompute runs
    the counted temperature form (:data:`LOGPROB_DZ_DCNT_TAU_STAGE`): no work on the chunk's rows past its count,
    the same ``dz`` bits on the rows before it.  Its twin without the temperature forms keeps :attr:`Plan.dcnt` (the
    twin of the counted temperature form is ``gemm_logits_dz_dcnt``)."""

    counted_dz: ClassVar[bool] = True

    def without_temperature(self) -> Plan:
        """The same plan without the temperature forms, :attr:`Plan.dcnt` kept (the counted twin)."""
        return self.plain(**{f.name: getattr(self, f.name) for f in fields(self)})


class _KeptPlan(Plan):
    """The kept-logits plan of the log-probability entry (:func:`cake_lm_head_det_train_logprob_keep`): a :class:`Plan`
    whose forward runs the plain ``gemm_logits`` per chunk (neither logits GEMM arm) and whose backward recomputes
    nothing -- ``row_grad`` forms each chunk's ``dz`` over the chunk's kept logits (:func:`recompute_keys`).  The same
    fields; only :func:`make_plan` with ``logprob_keep=True`` builds it."""

    logprob_keep: ClassVar[bool] = True

    @_kept_property
    def stages(self) -> tuple[str, ...]:
        n = self.num_chunks
        recompute = {self.recompute_stage(i) for i in range(n)} - {
            self.forward_logits_stage(i) for i in range(n)
        }
        if self.hidden_count:
            recompute.discard(self.hidden_logits_stage())
        return tuple(s for s in super().stages if s not in recompute)


# The padded A extent of a small compacted one-chunk call of the log-probability entry's eager forms without a
# temperature (the plans :func:`prepare_lm_head_det_loss` builds with ``_a_extent``: the forward, the kept forward, the
# recompute backward and the kept backward of :func:`forward_logprob` / :func:`backward_logprob` and their kept forms;
# not the loss entry's zero-weight rows' log-probability pass, :func:`_zero_weight_logp`), per architecture: the logits
# GEMMs (the kept forward's, the label-column arm's forward and the ``dz`` arm's recompute; not the previous path's
# plain logits GEMM of ``logprob_lbl=False`` / ``logprob_dz=False``) of a chunk whose valid rows lie in the
# architecture's window (:data:`A_EXTENT_WINDOW_BY_ARCH`) read their A operand -- the gathered rows -- through a tensor
# map of this many rows (the rows past the chunk: see below); on the architectures of :data:`DX_A_EXTENT_ROWS_BY_ARCH` the
# recompute backward's dX GEMM reads the chunk's ``dz`` the same way.  With fewer rows than the extent the shipped
# programs' logits GEMM is slow or its time follows where the gathered rows land in memory; with the extent it is not
# (CUPTI, us, the log-probability forward's logits GEMM, the gathered rows moved over many placements): B200 at 6 / 1
# valid rows over 130 placements 338.8-428.0 / 357.6-463.5, with the 16-row extent 331.9-337.8 at every placement; GB300
# at 6 / 1 valid rows over 75 placements 337.3-451.4 / 341.9-474.7, with the 16-row extent 316.1-317.8 / 314.2-316.5;
# at 10 valid rows B200 340.2-414.4 and GB300 334.4-442.0, with the extent 337.0-339.0 / 317.3-318.5; from 11 valid rows
# on the time does not follow placement (B200 at 11 to 15 valid rows 337.7-340.1, GB300 at 11 to 13 317.5-319.4), so
# B200's and GB300's windows stop at 10 rows and the calls above them keep their rows (no padded index either);
# R200 (sm_107a) at 1 / 2 / 6 / 8 / 12 valid rows over 24 placements 324.8-474.7, with the 256-row extent
# 165.4-167.2.  On R200 the extent also sets the time at more rows (a log-probability forward + backward step's logits
# GEMM at 14 / 182 / 242 valid rows: 325.6 -> 167.2 / 237.7 -> 175.2 / 178.6 -> 178.6; the default autograd step at
# T = 16 / 192, 15 / 182 valid rows, 1450.7 -> 1230.7 / 1231.4 -> 1183.3, against 0.3.4 at T = 16 1402.3 -> 1230.7; its
# checkpointed step, which runs the recompute backward and its dX GEMM, at T = 16 2142.5 -> 1594.8); the forward at 242
# valid rows measured slower with the extent, so R200's window stops at 182.  The loss entry (its zero-weight rows'
# log-probability pass included), the temperature forms and the prepared runners (CUDA graphs included) were not
# measured with the extent, so they keep the chunk's rows.  ``M`` (the epilogues' row bound), ``C``, the statistics,
# every per-row operand, the grid and the K slices keep the chunk's rows, so the extra rows only form accumulator rows
# that no epilogue stores and no per-row read reaches: every output keeps its bits.  At most a chunk
# (``pad <= chunk``).  The gather writes the rows past the chunk too when the call's valid-row index is padded
# (:func:`valid_rows` ``extent``: a count on the host appends copies of the last valid row, in the same host-to-device
# copy), so no launch fills them; else (a count on the device, a caller's index) they are zeroed per call
# (:func:`_bind_a_extents`).  Either way they hold finite values that form only accumulator rows no epilogue stores.
A_EXTENT_ROWS_BY_ARCH = {"sm_100a": 16, "sm_103a": 16, "sm_107a": 256}
DX_A_EXTENT_ROWS_BY_ARCH = {"sm_107a": 256}
# the valid rows (inclusive) of a chunk that takes its architecture's extent
A_EXTENT_WINDOW_BY_ARCH = {"sm_100a": (1, 10), "sm_103a": (1, 10), "sm_107a": (1, 182)}


def a_extent_pad(chunk: int, arch: Optional[str], *, dx: bool = False) -> int:
    """The rows of a padded chunk buffer on ``arch``: the logits GEMMs' A extent (:data:`A_EXTENT_ROWS_BY_ARCH`), or
    with ``dx`` the dX GEMM's (:data:`DX_A_EXTENT_ROWS_BY_ARCH`); 0 when ``arch`` has no entry or the extent exceeds
    ``chunk``."""
    table = DX_A_EXTENT_ROWS_BY_ARCH if dx else A_EXTENT_ROWS_BY_ARCH
    pad = int(table.get(arch, 0)) if arch is not None else 0
    return pad if pad <= int(chunk) else 0


def a_extent_rows(
    rows: int, chunk: int, arch: Optional[str], *, dx: bool = False
) -> int:
    """The padded A extent (rows) of a compacted one-chunk call of ``rows`` valid rows on ``arch``
    (:func:`a_extent_pad`) when ``rows`` lies in the architecture's window (:data:`A_EXTENT_WINDOW_BY_ARCH`) and below
    the extent (``dx``: the dX GEMM's extent, the same window); else 0 (the chunk keeps its own rows)."""
    rows = int(rows)
    window = A_EXTENT_WINDOW_BY_ARCH.get(arch) if arch is not None else None
    if rows <= 0 or window is None or not window[0] <= rows <= window[1]:
        return 0
    pad = a_extent_pad(chunk, arch, dx=dx)
    return pad if rows < pad else 0


# The memo of :func:`_a_extent_bounds`: the two tables its entries were formed from and the entries
# ``(chunk, arch) -> (lo, hi, pad)``, one per chunk size and architecture a process calls with.  Replaced whole, in
# one assignment, when either table is no longer the module's object.
_A_EXTENT_MEMO: tuple[Optional[dict], Optional[dict], dict] = (None, None, {})


def _a_extent_bounds(chunk: int, arch: Optional[str]) -> tuple[int, int, int]:
    """``(lo, hi, pad)``: a chunk of ``n`` valid rows takes the logits GEMMs' padded A extent of ``pad`` rows
    (:func:`a_extent_rows` without ``dx``) exactly when ``lo <= n <= hi and n < pad`` -- ``pad`` is
    :func:`a_extent_pad` (0: no extent), ``lo`` at least 1, ``(lo, hi) = (1, 0)`` without a window.  Formed once per
    ``(chunk, arch)`` from :data:`A_EXTENT_ROWS_BY_ARCH` and :data:`A_EXTENT_WINDOW_BY_ARCH` and kept while both
    names still hold the same objects: a table replaced by another object (a test's ``monkeypatch.setattr``) starts a
    new memo at the next call; the tables are not changed in place.  Under the GIL two threads at most form an entry
    twice: a memo is swapped in whole, and each entry is formed from its memo's own tables and added with
    ``setdefault``."""
    global _A_EXTENT_MEMO
    pads, windows, memo = _A_EXTENT_MEMO
    if pads is not A_EXTENT_ROWS_BY_ARCH or windows is not A_EXTENT_WINDOW_BY_ARCH:
        pads, windows, memo = A_EXTENT_ROWS_BY_ARCH, A_EXTENT_WINDOW_BY_ARCH, {}
        _A_EXTENT_MEMO = (pads, windows, memo)
    bounds = memo.get((chunk, arch))
    if bounds is None:
        pad = int(pads.get(arch, 0)) if arch is not None else 0
        if pad > int(chunk):
            pad = 0
        window = windows.get(arch) if arch is not None else None
        lo, hi = (max(1, window[0]), window[1]) if window is not None else (1, 0)
        bounds = memo.setdefault((chunk, arch), (lo, hi, pad))
    return bounds


# CUDA device index -> its architecture tag ("" when unsupported), for :func:`_a_extent_of`
_A_EXTENT_ARCH: dict[int, str] = {}


def _a_extent_of(device: torch.device, chunk: int, backend: str) -> Optional[tuple[int, str]]:
    """The ``extent`` of :func:`valid_rows` for an eager log-probability call on ``device`` with chunks of ``chunk``
    rows: ``(chunk, arch)`` of the device's architecture when it has a padded A extent for that chunk
    (:func:`a_extent_pad`, read from the memo of :func:`_a_extent_bounds`), else None (no padding; also off the
    ``cake`` backend or off CUDA).  A count whose rows take the extent (:func:`a_extent_rows`) pads its index; the plan
    of the same rows finds it (:func:`_bind_row_index`)."""
    if backend != "cake" or device.type != "cuda":
        return None
    index = torch.cuda.current_device() if device.index is None else int(device.index)
    arch = _A_EXTENT_ARCH.get(index)
    if arch is None:
        arch = _A_EXTENT_ARCH.setdefault(index, arch_for(torch.device("cuda", index)) or "")
    chunk = int(chunk)
    return (chunk, arch) if arch and _a_extent_bounds(chunk, arch)[2] else None


def make_plan(
    problem: Problem,
    *,
    need_dx: bool,
    need_dw: bool,
    geometry: Geometry = DEFAULT_GEOMETRY,
    dx_max_slices: int = 1,
    num_sms: int = 1,
    valid_rows: Optional[int] = None,
    dx_resident: Optional[int] = None,
    fuse_dw_cast: bool = False,
    arch: Optional[str] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    dx_finalize: bool = False,
    dx_cast: bool = True,
    hidden_count: bool = False,
    hidden_stats: bool = True,
    logprob_dz: bool = False,
    logprob_lbl: bool = False,
    logprob_keep: bool = False,
    dcnt: bool = False,
    counted_tma_cast: bool = True,
    dx_slices_cap: Optional[int] = None,
    cast_fold: bool = False,
    a_extent: bool = False,
) -> Plan:
    """The chunk schedule; ``dx_max_slices`` > 1 (K-sliced dX stages registered) picks each chunk's slice count
    (``dx_resident`` = the device's co-resident dX clusters, :func:`cluster_resident`); ``valid_rows`` (compaction)
    chunks that many rows instead of ``T``; ``fuse_dw_cast`` defers the last chunk's weight-gradient GEMM to the
    backward with the fused scale + cast epilogue.  ``arch`` (a registered program's architecture) applies the
    per-chunk instance rules (:func:`chunk_variants`; ``None`` = the reference path, base stages only) and
    ``gemm_tuning`` pins knobs explicitly (already validated by the caller or :func:`_resolve_gemm_tuning`);
    ``dx_finalize`` adds a sliced dX GEMM's slabs with the ``slab_sum`` kernel and ``dx_cast=False`` leaves ``dx_acc``
    uncast for the caller (:func:`finalize_dx`).  ``hidden_count`` (the eager entry points' hidden valid-row count,
    ``arch`` required): chunk 0's gather and logits GEMM already ran in device-count form (``hidden_stats``: with the
    statistics) at the buffer extent ``min(chunk, T)``, whose raster-rule height the plan records.  ``logprob_dz`` /
    ``logprob_lbl`` (a log-probability plan of a record that registers them) run the entry's logits GEMM arms
    (:attr:`Plan.logprob_dz`, :attr:`Plan.logprob_lbl`).  ``logprob_keep`` (a log-probability plan, a registered
    program): the kept-logits plan (:class:`_KeptPlan`), which runs neither arm.  ``dcnt`` (a log-probability plan
    with the dz arm, a registered program, not the hidden valid-row count): the zero-gradient row skip's ``_dcnt``
    forms (:attr:`Plan.dcnt`) for the dz arm and the weight-gradient GEMMs -- the last chunk's bf16 fused cast in the
    TMA epilogue's counted form where :func:`dw_cast_tma_rule` takes the TMA epilogue (``counted_tma_cast=False``, a
    record without that form: the shipped cast's counted form instead; the same ``dW`` bits).  The chunks, the dX
    slice counts and the dX forms are the plan's without the skip.  Off when a chunk takes a form without a counted
    one (an explicitly pinned weight-gradient TMA epilogue, an fp32 fused cast).  ``dx_slices_cap`` (the zero-weight
    split of the loss entry, :func:`forward_loss`): no chunk's rule-picked dX slice count exceeds it
    (:func:`capped_k_slices`; an explicit ``k_slices`` knob is not capped).  ``cast_fold``: the compact dX cast folds
    the label residuals of the one-slice chunks (:attr:`Plan.cast_fold`, :func:`cast_fold_rows`).  ``a_extent`` (the
    default route's eager log-probability forms, :func:`prepare_lm_head_det_loss`'s ``_a_extent``): a
    compacted one-chunk plan without the hidden valid-row count -- a kept plan, a forward with the label-column arm or a
    backward with the ``dz`` arm -- takes the padded A extents of ``arch`` (:func:`a_extent_rows`, :attr:`Plan.a_rows`
    / :attr:`Plan.dx_a_rows`); every other plan keeps the chunk's rows."""
    if (logprob_dz or logprob_lbl or logprob_keep) and problem.entry != "logprob":
        raise ValueError("the logits GEMM arms belong to the log-probability entry")
    # the padded A extents serve the measured forms only: the kept logits, the label-column arm's forward and the
    # ``dz`` arm's recompute backward (not the previous path's plain logits GEMM of ``logprob_lbl=False`` /
    # ``logprob_dz=False``)
    a_extent = bool(
        a_extent
        and (logprob_keep or (logprob_dz if need_dx or need_dw else logprob_lbl))
    )
    if logprob_keep:
        if arch is None:
            raise ValueError(
                "the kept logits (logprob_keep) belong to a registered program (arch required)"
            )
        logprob_dz = logprob_lbl = (
            False  # the whole z_c is stored and row_grad forms dz from it
        )
    rows = problem.num_rows if valid_rows is None else int(valid_rows)
    chunks = plan_chunks(rows, problem.chunk)
    tuning = gemm_tuning or {}
    dx_tuning = tuning.get("dx", {})
    slices: tuple[int, ...] = ()
    if need_dx and "k_slices" in dx_tuning:
        # an explicit knob wins over the slice rule: a value pins that slice count, ``None`` pins the default form
        # (one slice, the base ``gemm_dx`` stage) -- the same ``None`` semantics as every other pinned knob
        explicit_k = 1 if dx_tuning["k_slices"] is None else int(dx_tuning["k_slices"])
        if not 1 <= explicit_k <= int(dx_max_slices):
            raise ValueError(
                f"gemm_tuning dx k_slices={explicit_k}: the registered program serves 1 .. {int(dx_max_slices)} dX slices"
            )
        k_iters = int(problem.vocab) // int(geometry.k_block)
        if dx_slices_fit(explicit_k, k_iters) != explicit_k:
            raise ValueError(
                f"gemm_tuning dx k_slices={explicit_k}: V = {problem.vocab} has {k_iters} K steps, which "
                f"{explicit_k} slices of {-(-k_iters // explicit_k)} steps do not all reach"
            )
        slices = tuple(explicit_k for _ in chunks)
    elif need_dx and int(dx_max_slices) > 1:
        slices = tuple(
            capped_k_slices(
                recommended_k_slices(
                    rows_c,
                    problem.hidden,
                    num_sms,
                    dx_max_slices,
                    geometry,
                    dx_resident,
                    vocab=problem.vocab,
                ),
                dx_slices_cap,
                problem.vocab,
                geometry,
            )
            for _, rows_c in chunks
        )
    if need_dx and dx_tuning.get("split"):
        # the ``_split`` grid carries ``W + F`` clusters and runs those from ``W - F`` on as the half items of the last
        # ``F`` wide items: ``F < 0`` leaves wide items unrun, ``F > W`` maps half items to negative items
        explicit_f = int(dx_tuning["split"])
        for i, (_, rows_c) in enumerate(chunks):
            wide, _ = dx_wide_items(
                rows_c, problem.hidden, num_sms, slices[i] if slices else 1, geometry
            )
            if not 1 <= explicit_f <= wide:
                raise ValueError(
                    f"gemm_tuning dx split={explicit_f}: the split-tail form runs 1 .. W of a chunk's W wide dX items "
                    f"as half items; the chunk of {rows_c} rows has W = {wide}"
                )
    variants: tuple[ChunkVariants, ...] = ()
    if arch is not None or tuning:
        variants = tuple(
            chunk_variants(
                rows_c,
                problem.hidden,
                num_sms,
                slices[i] if slices else 1,
                geometry,
                arch,
                tuning,
                num_chunks=len(chunks),
                ce_loss=problem.entry == "loss" and problem.objective == "ce",
            )
            for i, (_, rows_c) in enumerate(chunks)
        )
    fp32_cast = problem.entry == "loss" and problem.grad_weight_dtype == torch.float32
    # the zero-gradient row skip's counted forms: a log-probability plan with the dz arm on a registered program; none
    # for an explicitly pinned weight-gradient TMA epilogue (the accumulate's TMA reduce-add has no counted form) or an
    # fp32 fused cast.  The dX GEMM keeps its forms: no dX knob decides the skip.
    dcnt = bool(
        dcnt
        and arch is not None
        and problem.entry == "logprob"
        and logprob_dz
        and not logprob_keep
        and not hidden_count
        and not (need_dw and fp32_cast)
        and not any(v.dw_epi_store not in (None, "redsm") for v in variants)
    )
    if (
        variants
        and (not dcnt or counted_tma_cast)
        and need_dw
        and fuse_dw_cast
        and not fp32_cast
        and "epi_store" not in tuning.get("dw", {})
        and dw_cast_tma_rule(len(chunks), chunks[-1][1], arch)
    ):
        # the deferred last chunk's bf16 cast takes the TMA epilogue (a counted plan its counted form,
        # DW_CAST_TMA_DCNT_STAGE, unless ``counted_tma_cast`` is off); an explicit ``epi_store`` keeps the shipped
        # cast (the same dW bits)
        variants = variants[:-1] + (replace(variants[-1], dw_cast_tma=True),)
    hidden_group: Optional[int] = None
    if hidden_count:
        if arch is None:
            raise ValueError(
                "the hidden valid-row count belongs to a registered program (arch required)"
            )
        raster = raster_variant(
            problem.hidden, min(int(problem.chunk), int(problem.num_rows)), arch
        )
        hidden_group = None if raster is None else raster[0]
    a_rows = dx_a_rows = 0
    if a_extent and valid_rows is not None and len(chunks) == 1 and not hidden_count:
        # a compacted one-chunk call of the log-probability entry's eager forms (``a_extent``; its A operands are the
        # plan's own chunk buffers); the kept dX GEMM reads the caller's kept view, which keeps its rows
        a_rows = a_extent_rows(rows, problem.chunk, arch)
        if need_dx and not logprob_keep:
            dx_a_rows = a_extent_rows(rows, problem.chunk, arch, dx=True)
    return (_KeptPlan if logprob_keep else Plan)(
        problem,
        chunks,
        bool(need_dx),
        bool(need_dw),
        geometry,
        slices,
        None if valid_rows is None else int(valid_rows),
        bool(fuse_dw_cast),
        variants,
        bool(dx_finalize),
        bool(dx_cast),
        bool(hidden_count),
        hidden_group,
        bool(hidden_stats),
        logprob_dz=bool(logprob_dz),
        logprob_lbl=bool(logprob_lbl),
        dcnt=dcnt,
        cast_fold=bool(cast_fold),
        a_rows=a_rows,
        dx_a_rows=dx_a_rows,
    )


def make_plan_temperature(
    problem: Problem, *, counted_dz: bool = True, **kw: Any
) -> Plan:
    """:func:`make_plan` of a log-probability call with a temperature (:attr:`Problem.temperature`) on a registered
    program (``arch``) running both logits GEMM arms (``logprob_dz`` and ``logprob_lbl``): the plan runs the
    temperature forms (:class:`_TemperaturePlan`).  ``dcnt`` (the zero-gradient row skip, :func:`make_plan`'s rule
    and fallbacks): the weight-gradient GEMMs run their ``_dcnt`` forms over the rows the call ordered first, and the
    ``dz`` recompute its counted temperature form (``counted_dz``, :class:`_CountedTemperaturePlan`: no work past the
    chunk's count) or, with ``counted_dz=False``, the uncounted one over every row (the mixed plan: a zero-gradient
    row's ``dz`` is ``RN(0 / tau) * (...) = 0``)."""
    if not (
        problem.temperature
        and kw.get("arch") is not None
        and kw.get("logprob_dz")
        and kw.get("logprob_lbl")
    ):
        raise ValueError(
            "the temperature forms belong to a log-probability plan of a registered program with a temperature, "
            "running both logits GEMM arms (logprob_dz and logprob_lbl)"
        )
    plan = make_plan(problem, **kw)
    kind = _CountedTemperaturePlan if counted_dz and plan.dcnt else _TemperaturePlan
    return kind(**{f.name: getattr(plan, f.name) for f in fields(plan)})


# ---------------------------------------------------------------------------
# Workspace and memory accounting
# ---------------------------------------------------------------------------


def _align(nbytes: int) -> int:
    return (nbytes + WORKSPACE_ALIGN - 1) // WORKSPACE_ALIGN * WORKSPACE_ALIGN


def workspace_layout(
    num_rows: int,
    vocab: int,
    chunk: int,
    *,
    stats_tile: int = GEOMETRY_DEFAULTS["stats_tile"],
    entry: str = "loss",
    tma_workspace_bytes: int = 0,
    scratch_bytes: int = 0,
    dx_ws_slabs: int = 0,
    hidden: int = 0,
    compact: bool = False,
    x_c_rows: int = 0,
    logits_rows: int = 0,
) -> dict:
    """Byte ``(offset, size)`` of every workspace region plus ``"total"``.

    ``dx_ws_slabs`` > 0 adds the FP32 ``dx_ws [slabs, min(T, C), H]`` slabs of
    the K-sliced dX GEMM (``hidden`` = ``H``); ``compact`` adds the BF16
    ``x_c [min(T, C), H]`` buffer the valid rows of ``X`` are gathered into
    (``num_rows`` is then the valid-row count).  ``x_c_rows`` / ``logits_rows``
    (a plan's padded A extents, :attr:`Plan.a_rows` / :attr:`Plan.dx_a_rows`):
    the ``x_c`` / ``logits`` regions hold that many rows where it is more; the
    other regions keep ``min(T, C)`` rows.

    The workspace holds the temporaries only the launches read: the
    vocabulary buffer ``logits`` (``min(T, C) x V`` BF16, ``z_c`` then ``dz_c``
    in place), its row-statistics partials ``stats``, the chunk-local per-row
    gradient scale ``d`` and loss terms ``term``, the loss accumulator and the
    ``grad_scale`` cell, plus the descriptor storage of pointer-ABI programs
    and kernel-private scratch when a record declares them.  The ``O(T)`` row
    vectors a caller or the autograd graph keeps (``lse``, ``logp``, the
    ``loss`` cell) and the FP32 accumulators ``dX_acc`` / ``dW_acc`` are
    allocated separately so that no returned or saved tensor pins the
    vocabulary buffer.
    """
    rows = min(
        int(chunk), max(int(num_rows), 1)
    )  # the logits workspace never exceeds T rows either
    tiles = -(-int(vocab) // int(stats_tile))
    sizes = [
        ("logits", max(rows, int(logits_rows)) * int(vocab) * 2),
        ("stats", rows * tiles * 2 * 4),
        ("d", rows * 4),
        ("term", rows * 4),
        ("loss_acc", 4 * LOSS_ACC_WORDS),  # FP32 [32]: the binary counter of the chunks' loss sums
        ("grad_scale", 4),
    ]
    if dx_ws_slabs:
        if int(hidden) < 1:
            raise ValueError(
                "workspace_layout needs hidden > 0 for the K-slice workspace"
            )
        sizes.append(("dx_ws", int(dx_ws_slabs) * rows * int(hidden) * 4))
    if compact:
        if int(hidden) < 1:
            raise ValueError(
                "workspace_layout needs hidden > 0 for the gather buffer of the compacted rows"
            )
        sizes.append(("x_c", max(rows, int(x_c_rows)) * int(hidden) * 2))
    if scratch_bytes:
        sizes.append(("workspace", int(scratch_bytes)))
    if tma_workspace_bytes:
        sizes.append(("tma_descriptor_workspace", int(tma_workspace_bytes)))
    layout: dict = {}
    offset = 0
    for name, nbytes in sizes:
        layout[name] = (offset, nbytes)
        offset += _align(nbytes)
    layout["total"] = offset
    return layout


def _record_tma_bytes(record: dict[str, Any], stages) -> int:
    return max(
        (int(record[s].get("tma_workspace_bytes", 0)) for s in stages), default=0
    )


def _record_scratch_bytes(record: dict[str, Any], stages) -> int:
    return max((int(record[s].get("workspace_bytes", 0)) for s in stages), default=0)


def _saved_fold_bytes(entry: str, deferred: bool, rows: int) -> int:
    """The bytes a loss entry call with a deferred weight gradient keeps from its forward to its backward for the
    deferred cast's dW fold (:func:`_dw_fold_operands`): the FP32 label residuals of its loop rows (the ``rlab``
    temporary, held) and the int64 loop labels -- the compact labels of a compacted call, the private copy of an
    uncompacted call's labels (its backward never reads the caller's tensor; the launches' own contiguous copy of a
    non-contiguous caller's labels, else a copy of the caller's: one copy either way) --; the launched ``X`` the
    deferred chunk keeps anyway.  One explicit term of the phases after the loop (:func:`zero_weight_memory`'s ``after``,
    :func:`_with_zero_weight_rows`), counted once there: those phases count no ``temporary`` bucket beside it, and the
    valid-row index (``FL_XMAP``) is their held index (``row_index``), not added again."""
    if entry != "loss" or not deferred:
        return 0
    return int(rows) * 4 + int(rows) * 8


def memory_report(
    num_rows: int,
    hidden: int,
    vocab: int,
    chunk: int,
    *,
    stats_tile: int = GEOMETRY_DEFAULTS["stats_tile"],
    entry: str = "loss",
    need_dx: bool = True,
    need_dw: bool = True,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    return_logp: bool = False,
    x_copy: bool = False,
    tma_workspace_bytes: int = 0,
    scratch_bytes: int = 0,
    dx_ws_slabs: int = 0,
    valid_rows: Optional[int] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    hidden_count: bool = False,
) -> dict[str, Any]:
    """The reporting buckets of the memory rule (bytes).

    ``temporary``: the workspace regions of :func:`workspace_layout`, the
    ``O(T)`` row vectors (``lse``; ``logp`` unless it is returned; the
    contiguous ``dlogp`` of the log-probability backward; the FP32 label
    residuals ``rlab`` of a call with a gradient and of every log-probability
    runner, whose backward keys run a row-gradient producer) and a contiguous copy
    of ``X`` when its leading stride forced one; ``outputs``: what the caller
    receives (``loss``, ``logp`` when requested, ``dX`` BF16, ``dW`` in
    ``grad_weight_dtype``); ``accumulators``: the FP32 ``dX_acc`` / ``dW_acc``
    the loss entry keeps alive between forward and backward (the
    log-probability entry allocates them in its backward only) and the row
    statistic the log-probability entry saves; ``weights``: the model tensors
    (``W``, ``X``).  ``vocab_rows_max`` is the largest token extent of any
    vocabulary-sized buffer (``min(T, C)``).

    ``valid_rows`` (compaction): the chunk loop, the workspace, ``lse``, the
    ``dX`` accumulator and the saved statistic span the valid rows ``T_v``;
    the temporaries gain the BF16 ``x_c`` gather buffer (``gather_bytes``),
    the int64 row index, the compact ``[T_v]`` ``logp`` / ``dlogp`` before and
    after the scatter and the compact BF16 ``dX`` rows the backward casts
    before scattering them into the ``[T, H]`` output; a contiguous copy of
    ``X`` is never needed (the gather output is contiguous).

    ``fuse_dw_cast`` (default :func:`fuse_dw_cast_default`): the last chunk's
    weight-gradient GEMM runs in the backward with the scale + cast fused, so
    the BF16 chunk buffer holding its ``dz`` rows stays alive until the
    backward -- the saved rows are a view of the whole ``[min(T, C), V]``
    buffer, never a copy, so ``saved_dz_bytes`` counts that whole buffer (part
    of the ``temporary`` chunk buffer; the eager entry points allocate it on
    its own from the first call on, so it is also the only storage the saved
    view keeps alive, while a prepared runner keeps it inside its workspace) --
    and a one-chunk call has no FP32 ``dW_acc`` at all.

    ``dx_finalize`` (default :func:`dx_finalize_default`): a compacted call's
    ``dX`` is written in one pass from the accumulator, so the compact BF16
    ``dX`` rows disappear from the temporaries; the bool valid-row mask and its
    int32 scan (``row_valid`` / ``row_scan``, ``[T]`` each) take their place.

    ``hidden_count`` (the eager entry points' hidden valid-row count): the chunk
    buffers (``logits``, ``stats``) and the gather buffer ``x_c`` exist at the
    buffer extent ``min(C, T)`` before the count is known -- also when the
    outcome is the uncompacted plan -- and ``gather_bytes`` counts that buffer.
    """
    compact = valid_rows is not None
    rows = (
        int(valid_rows) if compact else int(num_rows)
    )  # rows the chunk loop processes
    chunks = plan_chunks(rows, chunk)
    deferred = bool(need_dw and _resolve_fuse(fuse_dw_cast) and chunks)
    fused_dx = bool(need_dx and _resolve_dx_finalize(dx_finalize))
    layout = workspace_layout(
        rows,
        vocab,
        chunk,
        stats_tile=stats_tile,
        entry=entry,
        tma_workspace_bytes=tma_workspace_bytes,
        scratch_bytes=scratch_bytes,
        dx_ws_slabs=dx_ws_slabs if need_dx else 0,
        hidden=hidden,
        compact=compact,
    )
    temporary = {
        name: size
        for name, (_, size) in ((k, v) for k, v in layout.items() if k != "total")
    }
    temporary["lse"] = rows * 4
    if need_dx or need_dw or entry == "logprob":
        # the row-gradient producers' FP32 label residuals (a log-probability runner allocates them without a
        # gradient too: its backward keys run a producer)
        temporary["rlab"] = rows * 4
    if need_dw and chunks and rows > DW_FOLD_SCAN_MAX_ROWS:
        # the dW fold's label index (:data:`DW_LABEL_INDEX_STAGE`, :func:`label_index_buffers`): int32 [V + 1] offsets and
        # [2 rows] entries, built in the phase of the fold (a call of at most DW_FOLD_SCAN_MAX_ROWS rows scans instead)
        temporary["label_index"] = 4 * (int(vocab) + 1) + 8 * rows
    if entry == "loss" and (compact or not return_logp):
        temporary["logp"] = (
            rows * 4
        )  # compacted: the [T_v] rows before the scatter into the returned [T] logp
    if entry == "logprob":
        temporary["dlogp"] = int(num_rows) * 4
    if compact:
        temporary["row_index"] = rows * 8  # int64 valid-row index
        if entry == "logprob":
            temporary["dlogp_compact"] = rows * 4
        if need_dx and fused_dx:
            temporary["row_valid"] = int(
                num_rows
            )  # the bool valid-row mask the fused dX finalize scatters by
            temporary["row_scan"] = (
                int(num_rows) * 4
            )  # its inclusive int32 scan (formed in the backward)
        elif need_dx:
            temporary["dx_compact"] = (
                rows * int(hidden) * 2
            )  # the cast compact rows, transient before the scatter into dX
    if x_copy and not compact:
        temporary["x_copy"] = int(num_rows) * int(hidden) * 2
    outputs = {
        "loss": 4 if entry == "loss" else 0,
        "logp": int(num_rows) * 4 if (return_logp or entry == "logprob") else 0,
    }
    if need_dx:
        outputs["dX"] = int(num_rows) * int(hidden) * 2
    if need_dw:
        outputs["dW"] = (
            int(vocab)
            * int(hidden)
            * (4 if (entry == "loss" and grad_weight_dtype == torch.float32) else 2)
        )
    accumulators = {}
    if need_dx:
        accumulators["dX_acc"] = rows * int(hidden) * 4
    if need_dw and not (deferred and len(chunks) == 1):
        accumulators["dW_acc"] = int(vocab) * int(hidden) * 4
    if entry == "logprob":
        accumulators["saved_lse"] = rows * 4
    weights = {"W": int(vocab) * int(hidden) * 2, "X": int(num_rows) * int(hidden) * 2}
    if hidden_count:
        return _hidden_count_memory(
            dict(
                temporary_bytes=sum(temporary.values()),
                temporary=temporary,
                outputs_bytes=sum(outputs.values()),
                outputs=outputs,
                accumulator_bytes=sum(accumulators.values()),
                accumulators=accumulators,
                weights_bytes=sum(weights.values()),
                weights=weights,
                vocab_rows_max=min(int(chunk), max(rows, 1)),
                chunk=int(chunk),
                num_chunks=len(chunks),
                compact_rows=compact,
                valid_rows=rows,
                gather_bytes=int(layout["x_c"][1]) if compact else 0,
                fuse_dw_cast=deferred,
                saved_dz_bytes=min(int(chunk), rows) * int(vocab) * 2
                if deferred
                else 0,
                saved_fold_bytes=_saved_fold_bytes(entry, deferred, rows),
                dx_finalize=fused_dx,
                hidden_count=False,
            ),
            num_rows=int(num_rows),
            hidden=int(hidden),
            vocab=int(vocab),
            chunk=int(chunk),
            stats_tile=int(stats_tile),
        )
    return dict(
        temporary_bytes=sum(temporary.values()),
        temporary=temporary,
        outputs_bytes=sum(outputs.values()),
        outputs=outputs,
        accumulator_bytes=sum(accumulators.values()),
        accumulators=accumulators,
        weights_bytes=sum(weights.values()),
        weights=weights,
        vocab_rows_max=min(int(chunk), max(rows, 1)),
        chunk=int(chunk),
        num_chunks=len(chunks),
        compact_rows=compact,
        valid_rows=rows,
        gather_bytes=int(layout["x_c"][1]) if compact else 0,
        fuse_dw_cast=deferred,
        saved_dz_bytes=min(int(chunk), rows) * int(vocab) * 2 if deferred else 0,
        saved_fold_bytes=_saved_fold_bytes(entry, deferred, rows),
        dx_finalize=fused_dx,
        hidden_count=False,
    )


def memory_report_temperature(
    num_rows: int,
    hidden: int,
    vocab: int,
    chunk: int,
    *,
    stats_tile: int = GEOMETRY_DEFAULTS["stats_tile"],
    entry: str = "loss",
    need_dx: bool = True,
    need_dw: bool = True,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    return_logp: bool = False,
    x_copy: bool = False,
    tma_workspace_bytes: int = 0,
    scratch_bytes: int = 0,
    dx_ws_slabs: int = 0,
    valid_rows: Optional[int] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    hidden_count: bool = False,
    temperature: bool = False,
) -> dict[str, Any]:
    """The reporting buckets of the memory rule (bytes).

    ``temporary``: the workspace regions of :func:`workspace_layout`, the
    ``O(T)`` row vectors (``lse``; ``logp`` unless it is returned; the
    contiguous ``dlogp`` of the log-probability backward; the FP32 label
    residuals ``rlab`` of a call with a gradient and of every log-probability
    runner, whose backward keys run a row-gradient producer) and a contiguous copy
    of ``X`` when its leading stride forced one; ``outputs``: what the caller
    receives (``loss``, ``logp`` when requested, ``dX`` BF16, ``dW`` in
    ``grad_weight_dtype``); ``accumulators``: the FP32 ``dX_acc`` / ``dW_acc``
    the loss entry keeps alive between forward and backward (the
    log-probability entry allocates them in its backward only) and the row
    statistic the log-probability entry saves; ``weights``: the model tensors
    (``W``, ``X``).  ``vocab_rows_max`` is the largest token extent of any
    vocabulary-sized buffer (``min(T, C)``).

    ``valid_rows`` (compaction): the chunk loop, the workspace, ``lse``, the
    ``dX`` accumulator and the saved statistic span the valid rows ``T_v``;
    the temporaries gain the BF16 ``x_c`` gather buffer (``gather_bytes``),
    the int64 row index, the compact ``[T_v]`` ``logp`` / ``dlogp`` before and
    after the scatter and the compact BF16 ``dX`` rows the backward casts
    before scattering them into the ``[T, H]`` output; a contiguous copy of
    ``X`` is never needed (the gather output is contiguous).

    ``fuse_dw_cast`` (default :func:`fuse_dw_cast_default`): the last chunk's
    weight-gradient GEMM runs in the backward with the scale + cast fused, so
    the BF16 chunk buffer holding its ``dz`` rows stays alive until the
    backward -- the saved rows are a view of the whole ``[min(T, C), V]``
    buffer, never a copy, so ``saved_dz_bytes`` counts that whole buffer (part
    of the ``temporary`` chunk buffer; the eager entry points allocate it on
    its own from the first call on, so it is also the only storage the saved
    view keeps alive, while a prepared runner keeps it inside its workspace) --
    and a one-chunk call has no FP32 ``dW_acc`` at all.

    ``dx_finalize`` (default :func:`dx_finalize_default`): a compacted call's
    ``dX`` is written in one pass from the accumulator, so the compact BF16
    ``dX`` rows disappear from the temporaries; the bool valid-row mask and its
    int32 scan (``row_valid`` / ``row_scan``, ``[T]`` each) take their place.

    ``hidden_count`` (the eager entry points' hidden valid-row count): the chunk
    buffers (``logits``, ``stats``) and the gather buffer ``x_c`` exist at the
    buffer extent ``min(C, T)`` before the count is known -- also when the
    outcome is the uncompacted plan -- and ``gather_bytes`` counts that buffer.

    ``temperature`` (log-probability entry with a temperature): the compact
    FP32 temperature the forward saves for the backward, 4 bytes per loop row
    (``accumulators["temperature_rows"]``; on the hidden valid-row count path
    the ``[T]`` buffer allocated before the count, plus the transient ``[T]``
    int64 clamped index of its gather, ``temporary["temperature_index"]``).
    An uncompacted call with a contiguous caller tensor saves that tensor
    itself, so its new retained bytes are 0 although the bucket counts them.
    """
    compact = valid_rows is not None
    rows = (
        int(valid_rows) if compact else int(num_rows)
    )  # rows the chunk loop processes
    chunks = plan_chunks(rows, chunk)
    deferred = bool(need_dw and _resolve_fuse(fuse_dw_cast) and chunks)
    fused_dx = bool(need_dx and _resolve_dx_finalize(dx_finalize))
    layout = workspace_layout(
        rows,
        vocab,
        chunk,
        stats_tile=stats_tile,
        entry=entry,
        tma_workspace_bytes=tma_workspace_bytes,
        scratch_bytes=scratch_bytes,
        dx_ws_slabs=dx_ws_slabs if need_dx else 0,
        hidden=hidden,
        compact=compact,
    )
    temporary = {
        name: size
        for name, (_, size) in ((k, v) for k, v in layout.items() if k != "total")
    }
    temporary["lse"] = rows * 4
    if need_dx or need_dw or entry == "logprob":
        # the row-gradient producers' FP32 label residuals (a log-probability runner allocates them without a
        # gradient too: its backward keys run a producer)
        temporary["rlab"] = rows * 4
    if need_dw and chunks and rows > DW_FOLD_SCAN_MAX_ROWS:
        # the dW fold's label index (:data:`DW_LABEL_INDEX_STAGE`, :func:`label_index_buffers`): int32 [V + 1] offsets and
        # [2 rows] entries, built in the phase of the fold (a call of at most DW_FOLD_SCAN_MAX_ROWS rows scans instead)
        temporary["label_index"] = 4 * (int(vocab) + 1) + 8 * rows
    if entry == "loss" and (compact or not return_logp):
        temporary["logp"] = (
            rows * 4
        )  # compacted: the [T_v] rows before the scatter into the returned [T] logp
    if entry == "logprob":
        temporary["dlogp"] = int(num_rows) * 4
    if compact:
        temporary["row_index"] = rows * 8  # int64 valid-row index
        if entry == "logprob":
            temporary["dlogp_compact"] = rows * 4
        if need_dx and fused_dx:
            temporary["row_valid"] = int(
                num_rows
            )  # the bool valid-row mask the fused dX finalize scatters by
            temporary["row_scan"] = (
                int(num_rows) * 4
            )  # its inclusive int32 scan (formed in the backward)
        elif need_dx:
            temporary["dx_compact"] = (
                rows * int(hidden) * 2
            )  # the cast compact rows, transient before the scatter into dX
    if x_copy and not compact:
        temporary["x_copy"] = int(num_rows) * int(hidden) * 2
    outputs = {
        "loss": 4 if entry == "loss" else 0,
        "logp": int(num_rows) * 4 if (return_logp or entry == "logprob") else 0,
    }
    if need_dx:
        outputs["dX"] = int(num_rows) * int(hidden) * 2
    if need_dw:
        outputs["dW"] = (
            int(vocab)
            * int(hidden)
            * (4 if (entry == "loss" and grad_weight_dtype == torch.float32) else 2)
        )
    accumulators = {}
    if need_dx:
        accumulators["dX_acc"] = rows * int(hidden) * 4
    if need_dw and not (deferred and len(chunks) == 1):
        accumulators["dW_acc"] = int(vocab) * int(hidden) * 4
    if entry == "logprob":
        accumulators["saved_lse"] = rows * 4
    if temperature:
        if entry != "logprob":
            raise ValueError("temperature belongs to the log-probability entry")
        accumulators["temperature_rows"] = rows * 4
    weights = {"W": int(vocab) * int(hidden) * 2, "X": int(num_rows) * int(hidden) * 2}
    if hidden_count:
        return _hidden_count_memory_temperature(
            dict(
                temporary_bytes=sum(temporary.values()),
                temporary=temporary,
                outputs_bytes=sum(outputs.values()),
                outputs=outputs,
                accumulator_bytes=sum(accumulators.values()),
                accumulators=accumulators,
                weights_bytes=sum(weights.values()),
                weights=weights,
                vocab_rows_max=min(int(chunk), max(rows, 1)),
                chunk=int(chunk),
                num_chunks=len(chunks),
                compact_rows=compact,
                valid_rows=rows,
                gather_bytes=int(layout["x_c"][1]) if compact else 0,
                fuse_dw_cast=deferred,
                saved_dz_bytes=min(int(chunk), rows) * int(vocab) * 2
                if deferred
                else 0,
                saved_fold_bytes=_saved_fold_bytes(entry, deferred, rows),
                dx_finalize=fused_dx,
                hidden_count=False,
            ),
            num_rows=int(num_rows),
            hidden=int(hidden),
            vocab=int(vocab),
            chunk=int(chunk),
            stats_tile=int(stats_tile),
            temperature=bool(temperature),
        )
    return dict(
        temporary_bytes=sum(temporary.values()),
        temporary=temporary,
        outputs_bytes=sum(outputs.values()),
        outputs=outputs,
        accumulator_bytes=sum(accumulators.values()),
        accumulators=accumulators,
        weights_bytes=sum(weights.values()),
        weights=weights,
        vocab_rows_max=min(int(chunk), max(rows, 1)),
        chunk=int(chunk),
        num_chunks=len(chunks),
        compact_rows=compact,
        valid_rows=rows,
        gather_bytes=int(layout["x_c"][1]) if compact else 0,
        fuse_dw_cast=deferred,
        saved_dz_bytes=min(int(chunk), rows) * int(vocab) * 2 if deferred else 0,
        saved_fold_bytes=_saved_fold_bytes(entry, deferred, rows),
        dx_finalize=fused_dx,
        hidden_count=False,
    )


def kept_memory_report(memory: dict[str, Any], plan: Plan) -> dict[str, Any]:
    """:func:`memory_report` of a kept-logits plan (:class:`_KeptPlan`): the forward keeps every chunk's BF16 logits for
    the backward -- chunk 0 in the chunk buffer (the ``logits`` temporary, alive until the backward), the chunks after
    it in one ``[T_v - rows_0, V]`` buffer (``accumulators["saved_logits"]``); ``saved_logits_bytes`` counts both,
    ``2 * T_v * V``.  The memory rule's chunk bound does not hold for them.  The default report has neither key."""
    if not plan.chunks:
        return dict(memory, saved_logits_bytes=0)
    vocab = plan.problem.vocab
    accumulators = dict(memory["accumulators"])
    accumulators["saved_logits"] = (plan.rows - plan.chunks[0][1]) * vocab * 2
    return dict(
        memory,
        accumulators=accumulators,
        accumulator_bytes=sum(accumulators.values()),
        saved_logits_bytes=plan.rows * vocab * 2,
    )


def lm_head_det_loss_workspace_size(
    num_rows: int,
    vocab: int,
    chunk: int = DEFAULT_CHUNK_SIZE,
    device: Optional[torch.device] = None,
    *,
    entry: str = "loss",
    backend: str = "cake",
    hidden: Optional[int] = None,
    need_dx: bool = True,
    compact_rows: bool = False,
) -> int:
    """Workspace bytes :func:`prepare_lm_head_det_loss` needs for ``(T, V, C)`` on ``device`` (``hidden`` = ``H``,
    required for the compacted path and for a program with K-sliced dX stages).  ``compact_rows`` adds the gather buffer of the
    compacted path; sized for ``T`` rows it bounds every valid-row count -- including the K-slice slabs of a
    compacted plan, whose tail chunk (the valid-row count modulo ``C``) may take more slices than any full-``T``
    chunk (the slab count is taken over every possible tail row count as well)."""
    if compact_rows and not hidden and backend == "reference":
        raise ValueError(
            "lm_head_det_loss_workspace_size needs hidden= for the compacted path"
        )
    if backend == "reference":
        return int(
            workspace_layout(
                num_rows,
                vocab,
                chunk,
                entry=entry,
                hidden=hidden or 0,
                compact=compact_rows,
            )["total"]
        )
    name, record = record_for(device)
    stages = registered_stages(name)
    geometry = Geometry.from_record(record)
    hidden = None if hidden is None else int(hidden)
    slabs = 0
    if need_dx and dx_max_slices(stages) > 1:
        if hidden is None:
            raise ValueError(
                "lm_head_det_loss_workspace_size needs hidden= for a program with K-sliced dX stages"
            )
        num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        resident = cluster_resident(
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device),
            geometry.dx_cluster_ctas,
            num_sms,
        )
        rows_candidates = [rows_c for _, rows_c in plan_chunks(num_rows, chunk)]
        if compact_rows:
            # the valid-row count is unknown here: the compacted plan's tail chunk can have any row count up to one
            # chunk; the slice rule depends on rows only through the row-tile count, so one row count per tile suffices
            cap = min(int(num_rows), int(chunk))
            rows_candidates += list(range(1, cap + 1, int(geometry.row_tile))) + [cap]
        slabs = (
            max(
                (
                    recommended_k_slices(
                        rows_c,
                        hidden,
                        num_sms,
                        dx_max_slices(stages),
                        geometry,
                        resident,
                        vocab=vocab,
                    )
                    for rows_c in rows_candidates
                ),
                default=1,
            )
            - 1
        )
    return int(
        workspace_layout(
            num_rows,
            vocab,
            chunk,
            stats_tile=geometry.stats_tile,
            entry=entry,
            tma_workspace_bytes=_record_tma_bytes(record, stages),
            scratch_bytes=_record_scratch_bytes(record, stages),
            dx_ws_slabs=slabs,
            hidden=hidden or 0,
            compact=bool(compact_rows),
        )["total"]
    )


def _carve(flat: torch.Tensor, layout: dict, name: str, dtype, shape) -> torch.Tensor:
    offset, nbytes = layout[name]
    needed = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if needed > nbytes:
        raise ValueError(
            f"workspace region {name!r} holds {nbytes} bytes, {needed} needed"
        )
    return flat[offset : offset + needed].view(dtype).view(shape)


def _runner_layout(
    plan: Plan,
    workspace_buffer: Optional[torch.Tensor],
    chunk_views: Optional["_HiddenCount"],
    **layout: Any,
) -> tuple[Plan, dict]:
    """A runner's plan and :func:`workspace_layout` (``layout``: its arguments): a plan with padded A extents
    (:attr:`Plan.a_rows` / :attr:`Plan.dx_a_rows`) widens the ``x_c`` / ``logits`` regions to them.  A template on the
    hidden valid-row count's chunk-0 buffers (``chunk_views``) and a given ``workspace_buffer`` sized without them
    take the plan without the padding (the chunk's own rows, as before)."""
    if plan.a_rows or plan.dx_a_rows:
        if chunk_views is None:
            padded = workspace_layout(
                **layout, x_c_rows=plan.a_rows, logits_rows=plan.dx_a_rows
            )
            room = (
                workspace_buffer.view(-1).view(torch.uint8).numel()
                if workspace_buffer is not None
                else padded["total"]
            )
            if room >= padded["total"]:
                return plan, padded
        plan = replace(plan, a_rows=0, dx_a_rows=0)
    return plan, workspace_layout(**layout)


def _bind_a_extents(
    plan: Plan, t: dict[str, Any], rows: int, *, zero: bool = True
) -> None:
    """The padded A operands of a plan with :attr:`Plan.a_rows` / :attr:`Plan.dx_a_rows` from its chunk buffers
    ``t["x_c"]`` / ``t["logits"]`` where they were allocated with that many rows: ``t["x_a"]`` / ``t["logits_a"]``
    the whole buffer, and ``t["x_c"]`` / ``t["logits"]`` its first ``rows`` rows (the chunk's, as without the
    padding).  ``zero``: the rows from ``rows`` on are zeroed here, once per buffer -- no launch writes them (the
    gather, the logits GEMMs' ``C`` views and the row kernels cover the first ``rows``) -- except the gather buffer's
    when the call's padded index is bound (``t["row_index_a"]``, :func:`_bind_row_index`): its gather writes them.
    A plan without either extent binds nothing."""
    if not (plan.a_rows or plan.dx_a_rows):
        return
    for name, padded, pad in (
        ("x_c", "x_a", plan.a_rows),
        ("logits", "logits_a", plan.dx_a_rows),
    ):
        buf = t.get(name)
        if pad and buf is not None and int(buf.shape[0]) == pad > rows:
            if zero and not (name == "x_c" and t.get("row_index_a") is not None):
                buf[rows:].zero_()
            t[padded], t[name] = buf, buf[:rows]


def _bind_label_index(plan: Plan, t: dict[str, Any], device) -> None:
    """Allocate the label index regions ``fl_off`` / ``fl_ent`` (:func:`label_index_buffers`) of a plan whose dW fold
    reads the index (:attr:`Plan.dw_label_index`) into ``t``; nothing for any other plan."""
    if plan.dw_label_index:
        t["fl_off"], t["fl_ent"] = label_index_buffers(
            plan.rows, plan.problem.vocab, device
        )


def _bind_row_index(plan: Plan, t: dict[str, Any], row_index: torch.Tensor) -> None:
    """Bind a compacted call's valid-row index ``t["row_index"]`` and, for a plan with a padded A extent
    (:attr:`Plan.a_rows`) whose index carries a padded index of that many entries (:data:`_PAD_INDEX_ATTR`), that
    index as ``t["row_index_a"]``: the gather then fills the whole padded gather buffer (:func:`_gather_values`)."""
    t["row_index"] = row_index
    padded = getattr(row_index, _PAD_INDEX_ATTR, None) if plan.a_rows else None
    if padded is not None and int(padded.numel()) == plan.a_rows:
        t["row_index_a"] = padded


def _gather_values(t: dict[str, Any], plan: Plan, row0: int, rows_c: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(idx, out)`` of chunk ``(row0, rows_c)``'s row gather: the chunk's index entries into the gather buffer's first
    ``rows_c`` rows, or with a bound padded index (:func:`_bind_row_index`) and the padded gather buffer
    (``t["x_a"]``, :func:`_bind_a_extents`) that index into the whole buffer (one chunk: ``row0 == 0``)."""
    if plan.a_rows:
        idx_a, x_a = t.get("row_index_a"), t.get("x_a")
        if (
            idx_a is not None
            and x_a is not None
            and int(x_a.shape[0]) == int(idx_a.numel())
        ):
            return idx_a, x_a
    return t["row_index"][row0 : row0 + rows_c], t["x_c"][:rows_c]


def _logits_a(t: dict[str, Any], plan: Plan, x_chunk: torch.Tensor) -> torch.Tensor:
    """The A operand of a logits GEMM: the chunk's rows ``x_chunk``, or the padded gather buffer ``t["x_a"]`` of a
    plan with :attr:`Plan.a_rows` (:func:`_bind_a_extents`)."""
    x_a = t.get("x_a")
    return x_a if plan.a_rows and x_a is not None else x_chunk


def _dx_a(t: dict[str, Any], plan: Plan, dz_chunk: torch.Tensor) -> torch.Tensor:
    """The A operand of the dX GEMM: the chunk's ``dz`` rows ``dz_chunk``, or the padded chunk buffer
    ``t["logits_a"]`` of a plan with :attr:`Plan.dx_a_rows` (:func:`_bind_a_extents`)."""
    logits_a = t.get("logits_a")
    return logits_a if plan.dx_a_rows and logits_a is not None else dz_chunk


# the workspace regions (:func:`workspace_layout`) a template runner takes from a call's hidden valid-row count
# (:class:`_HiddenCount`) instead of allocating them: region -> the count's chunk-0 buffer
CHUNK_VIEW_REGIONS = {"logits": "logits", "stats": "stats_buf", "x_c": "x_c"}


def _chunk_view_layout(layout: dict) -> dict:
    """``layout`` (:func:`workspace_layout`) without the regions of :data:`CHUNK_VIEW_REGIONS`: every other region in
    the same order and alignment from offset 0 of one smaller allocation, ``"total"`` its size."""
    out: dict = {}
    offset = 0
    for name, region in layout.items():
        if name == "total" or name in CHUNK_VIEW_REGIONS:
            continue
        out[name] = (offset, region[1])
        offset += _align(region[1])
    out["total"] = offset
    return out


def _chunk_view(hidden: "_HiddenCount", name: str, shape) -> torch.Tensor:
    """Region ``name`` of :data:`CHUNK_VIEW_REGIONS` as the leading ``shape[0]`` rows of the hidden valid-row count's
    chunk-0 buffer (``min(chunk, T)`` rows, at least a runner's ``min(chunk, rows)`` for ``rows <= T``)."""
    view = getattr(hidden, CHUNK_VIEW_REGIONS[name])[: shape[0]]
    if tuple(view.shape) != tuple(shape):
        raise ValueError(
            f"the hidden valid-row count's {name} buffer {tuple(view.shape)} cannot hold the region {tuple(shape)}"
        )
    return view


# ---------------------------------------------------------------------------
# Launch binding
# ---------------------------------------------------------------------------

_GRID_FUNCTIONS = {"min": min, "max": max}


def grid_dims(rule, scalars: dict[str, Any], num_sms: int) -> tuple[int, int, int]:
    """Evaluate a registry grid rule.

    Each of the three entries is an integer or an integer expression over the
    scalar names of the stage's host values (``rows_c``, ``m_tiles``, ``V``,
    ``num_vecs``, ...) and ``sms`` (the SM count) with ``+``, ``-``, ``*``,
    ``/`` (rounds up), ``//`` (rounds down), parentheses and ``min`` / ``max``:
    ``"rows_c/8"`` (one CTA per eight rows), ``"max(1, m_tiles//2*605)*2"`` (the
    whole work-item domain of a dynamically scheduled kernel).
    """
    if len(rule) != 3:
        raise ValueError("grid rule must have three entries")
    # Only the integer host values take part; tensors and None never enter the evaluation environment, and the
    # evaluator is a plain module-level function -- a nested recursive closure would form a reference cycle that
    # keeps every captured host value (the accumulators / outputs of a scale_cast call) alive until the cyclic GC.
    names = {
        key: int(value)
        for key, value in scalars.items()
        if isinstance(value, int) and not isinstance(value, bool)
    }
    names["sms"] = int(num_sms)
    x, y, z = (_grid_term(value, names) for value in rule)
    return max(1, x), max(1, y), max(1, z)


def _grid_term(value, names: dict[str, int]) -> int:
    if isinstance(value, bool):
        raise ValueError("grid rule entries must be integers or expressions")
    if isinstance(value, int):
        return int(value)
    text = str(value).strip()
    try:
        fast = _grid_fast(text)
    except SyntaxError as exc:
        raise ValueError(f"grid rule entry {value!r} is not an expression") from exc
    if fast is not None:
        try:
            return fast(names)
        except (KeyError, ValueError):
            pass  # :func:`_grid_eval` raises the error the rule meets, at the term it meets it
    return _grid_eval(_grid_tree(text), names)


@functools.lru_cache(maxsize=512)
def _grid_tree(text: str) -> ast.Expression:
    """The parsed grid rule entry (the records carry a fixed set of rule texts; bounded, never mutated:
    :func:`_grid_eval` only reads it)."""
    return ast.parse(text, mode="eval")


def _grid_source(node) -> Optional[str]:
    """The Python source of a grid rule node that :func:`_grid_eval` accepts, with its operations: the names read from
    ``_n`` (the integer host values), ``/`` and ``//`` through :func:`_grid_cdiv` / :func:`_grid_fdiv`, ``min`` /
    ``max`` of two or more terms, every operation parenthesized as the tree nests it, the operands in the tree's order;
    ``None`` for a node :func:`_grid_eval` refuses."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return None
        return repr(int(node.value))
    if isinstance(node, ast.Name):
        return f"_n[{node.id!r}]"
    if isinstance(node, ast.BinOp):
        left, right = _grid_source(node.left), _grid_source(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return f"({left} + {right})"
        if isinstance(node.op, ast.Sub):
            return f"({left} - {right})"
        if isinstance(node.op, ast.Mult):
            return f"({left} * {right})"
        if isinstance(node.op, ast.Div):
            return f"_grid_cdiv({left}, {right})"
        if isinstance(node.op, ast.FloorDiv):
            return f"_grid_fdiv({left}, {right})"
        return None
    if isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in _GRID_FUNCTIONS
            or node.keywords
            or len(node.args) < 2
        ):
            return None
        terms = [_grid_source(arg) for arg in node.args]
        if any(term is None for term in terms):
            return None
        return f"_grid_{node.func.id}({', '.join(terms)})"
    return None


def _grid_cdiv(left: int, right: int) -> int:
    if right == 0:
        raise ValueError("grid rule divides by zero")
    return -(-left // right)


def _grid_fdiv(left: int, right: int) -> int:
    if right == 0:
        raise ValueError("grid rule divides by zero")
    return left // right


# the names a compiled grid rule reads besides ``_n`` (no builtins)
_GRID_NAMESPACE = {
    "__builtins__": {},
    "_grid_cdiv": _grid_cdiv,
    "_grid_fdiv": _grid_fdiv,
    "_grid_min": min,
    "_grid_max": max,
}


@functools.lru_cache(maxsize=512)
def _grid_fast(text: str) -> Optional[Callable[[dict[str, int]], int]]:
    """The compiled form of the grid rule entry ``text`` (:func:`_grid_source`): one call evaluates the whole entry
    with the same integer operations, in the same order, as :func:`_grid_eval` -- the same value -- where the tree walk
    makes a call per node; ``None`` for an entry :func:`_grid_eval` refuses (it raises the error).  Formed once per rule
    text, as its tree (:func:`_grid_tree`); a term that raises (an unknown name, a division by zero) is evaluated again
    by :func:`_grid_eval`, which raises the error.  The function holds no host value (the values come in ``_n``)."""
    source = _grid_source(_grid_tree(text).body)
    if source is None:
        return None
    return eval(compile(f"lambda _n: {source}", "<grid rule>", "eval"), _GRID_NAMESPACE)


def _grid_eval(node, names: dict[str, int]) -> int:
    if isinstance(node, ast.Expression):
        return _grid_eval(node.body, names)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError(
                f"grid rule constants must be integers, got {node.value!r}"
            )
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise KeyError(f"grid rule names the unknown scalar {node.id!r}")
        return names[node.id]
    if isinstance(node, ast.BinOp):
        left, right = _grid_eval(node.left, names), _grid_eval(node.right, names)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            if right == 0:
                raise ValueError("grid rule divides by zero")
            return -(-left // right) if isinstance(node.op, ast.Div) else left // right
        raise ValueError(f"grid rule operator {type(node.op).__name__} is not allowed")
    if isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in _GRID_FUNCTIONS
            or node.keywords
        ):
            raise ValueError("grid rule calls must be min(...) or max(...)")
        if len(node.args) < 2:
            raise ValueError("grid rule min()/max() take at least two terms")
        return _GRID_FUNCTIONS[node.func.id](
            _grid_eval(arg, names) for arg in node.args
        )
    raise ValueError(f"grid rule syntax {type(node).__name__} is not allowed")


@dataclass(frozen=True)
class _Launch:
    stage: str
    module: str
    entry: Callable[..., Any] = field(repr=False)
    arguments: tuple = field(repr=False)
    grid: tuple[int, int, int]
    # Descriptor-preparation entry of a pointer-ABI module (same arguments).
    prepare: Optional[Callable[..., Any]] = field(default=None, repr=False)
    # ``(argument index, host value name)`` of every tensor argument (re-bound per call by a remembered binding).
    slots: tuple[tuple[int, str], ...] = ()

    def __call__(self) -> None:
        self.entry(*self.arguments)

    def templated(self) -> "_Launch":
        """Copy whose tensor arguments are ``None`` placeholders (holds no tensor): ``replace(self, arguments=...)``
        -- every other field the same object -- formed as a copy of the fields (the class has no ``__post_init__``),
        which a binding forms for each of its launches."""
        arguments = list(self.arguments)
        for index, _ in self.slots:
            arguments[index] = None
        copy = object.__new__(type(self))
        state = copy.__dict__
        state.update(self.__dict__)
        state["arguments"] = tuple(arguments)
        return copy

    def arguments_for(self, values: dict[str, Any]) -> list:
        """The argument list with every slot filled from ``values`` (fails closed on a missing one)."""
        arguments = list(self.arguments)
        for index, key in self.slots:
            value = values.get(key)
            if value is None:
                raise RuntimeError(
                    f"stage {self.stage!r} of {self.module!r}: the remembered argument plan needs "
                    f"{key!r} (argument {index}) and the call provides no value for it"
                )
            arguments[index] = value
        return arguments


def bind_stage(
    module_name: str, stage: str, values: dict[str, Any], grid: tuple[int, int, int]
) -> _Launch:
    """Order ``values`` by the generated argument plan of ``stage`` and load its entry.

    Fails closed: a keyword the kernel expects that the host does not provide
    raises ``KeyError`` naming both sides.  The returned launch records which
    argument positions hold tensors (re-bound per call by a remembered binding).
    """
    physical = MODULES[module_name][stage]
    grid_values = dict(zip(("grid_x", "grid_y", "grid_z"), grid, strict=True))
    arguments = []
    slots = []
    for kind, name in physical["arg_plan"]:
        key = name if name in values else CONTRACT_ALIASES.get(name, name)
        if kind == "grid":
            arguments.append(grid_values[name])
        elif (
            key in values and values[key] is not None
        ):  # buffer / tma_buffer / workspace / parameter
            value = values[key]
            if isinstance(value, torch.Tensor):
                slots.append((len(arguments), key))
            arguments.append(value)
        else:
            raise KeyError(
                f"generated module {module_name!r} stage {stage!r} expects argument {name!r} ({kind}); "
                f"the host binding provides {sorted(k for k, v in values.items() if v is not None)}"
            )
    module = load_cake_lm_head_det_loss_module(module_name, stage)
    prepare_entry = physical.get("tma_prepare_entry")
    prepare = getattr(module, prepare_entry) if prepare_entry else None
    return _Launch(
        stage,
        module_name,
        getattr(module, physical["ffi_entry"]),
        tuple(arguments),
        grid,
        prepare,
        tuple(slots),
    )


def _check_temperature_operands(
    module_name: str, keys, values: dict[Any, dict[str, Any]]
) -> None:
    """Fail closed before the launches of a call with a temperature are bound (:func:`_bind_all`): a ``temperature``
    host value for a launch whose stage's argument plan has no temperature operand raises ``ValueError`` (a kernel
    without the temperature must never serve a call with one).  Host steps (:data:`HOST_STAGES`) bind no kernel."""
    record = MODULES[module_name]
    for key in keys:
        stage = key[0]
        if stage in HOST_STAGES or values[key].get("temperature") is None:
            continue
        if not any(
            kind != "grid" and CONTRACT_ALIASES.get(name, name) == "temperature"
            for kind, name in record[stage]["arg_plan"]
        ):
            raise ValueError(
                f"generated module {module_name!r} stage {stage!r} has no temperature operand, but the call provides a "
                "temperature: a stage without the temperature cannot serve it"
            )


_FFI_DEVICES: dict[int, Any] = {}


def _constant_cells(device: torch.device) -> dict[str, torch.Tensor]:
    """The cells of :func:`_device_constants`, filled on the current stream."""
    return {
        "grad_scale": torch.ones((1,), dtype=torch.float32, device=device),
        "unit_scale": torch.ones((1,), dtype=torch.float32, device=device),
        "f32_dummy": torch.zeros((16,), dtype=torch.float32, device=device),
    }


# The constant cells of each device index (:func:`_device_constants`): the first cells stored for a device are the
# ones every thread uses.
_DEVICE_CELLS: dict[int, dict[str, torch.Tensor]] = {}


@functools.lru_cache(maxsize=None)
def _device_constants(index: int) -> dict[str, torch.Tensor]:
    """The constant cells a remembered binding binds on every call, allocated once per device:
    ``grad_scale`` / ``unit_scale`` (``[1] = 1.0``; read-only here -- the loss entry's backward
    casts through :func:`backward_loss`, the log-probability entry's cast scale is 1) and the
    unused fp32 ``WS`` of the unsliced GEMMs.  Per-call ``torch.ones`` / ``torch.zeros`` would add
    three fill launches to every remembered forward and backward.

    Every stream and thread shares the cells, so they are filled on a stream from torch's stream
    pool, and an event recorded behind the fills is waited for before they are cached: a call on
    another stream never reads a cell before its fill.  The wait is not a stream or device
    synchronization (PyTorch's synchronization debug mode does not flag it, and the mode is not
    changed), but it can also wait for other work: torch hands out its pool streams round-robin, so
    the caller's current stream can be that same stream (the fills then queue behind the caller's
    work), and with CUDA lazy loading a kernel's first launch can wait for the device.  The first
    calls of threads that miss the cache together each form cells, and all return the first cells
    stored in :data:`_DEVICE_CELLS`; the other cells were waited for and are never read, so freeing
    them is safe.  Under a CUDA graph capture, which cannot wait, the cells are made on the
    capturing stream.  The cells belong to no call, so they are made outside any active torch
    dispatch mode: selective activation checkpointing replays a recomputation's operators against
    its checkpointed forward's, and a first use inside a recomputation would add these."""
    device = torch.device("cuda", int(index))
    with _modes_off():
        if torch.cuda.is_current_stream_capturing():
            cells = _constant_cells(device)
        else:
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                cells = _constant_cells(device)
                filled = torch.cuda.Event()
                filled.record(stream)
            filled.synchronize()
    return _DEVICE_CELLS.setdefault(int(index), cells)


def _unit_scale(device: torch.device) -> torch.Tensor:
    """The ``[1] = 1.0`` fp32 scale of a cast whose incoming gradient is ``None`` (the log-probability
    entry's dX finalize): the per-device cached cell on CUDA -- a per-call ``torch.ones`` would be one
    fill launch inside the backward -- and a fresh cell elsewhere (the reference backend on the host)."""
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        return _device_constants(int(index))["unit_scale"]
    return torch.ones((1,), dtype=torch.float32, device=device)


def _current_raw_stream(index: int) -> int:
    """The raw handle of torch's current stream on device ``index``."""
    getter = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    return (
        getter(index)
        if getter is not None
        else torch.cuda.current_stream(index).cuda_stream
    )


def _ffi_stream_context(index: int):
    """tvm-ffi environment-stream context for torch's current stream on device ``index``."""
    import tvm_ffi

    device = _FFI_DEVICES.get(index)
    if device is None:
        device = _FFI_DEVICES[index] = tvm_ffi.device(f"cuda:{index}")
    return tvm_ffi.use_raw_stream(device, _current_raw_stream(index))


# The launch keys after which a chunk's ``dz`` is complete, by role (every form of ``row_grad`` and of the ``dz``
# recompute, the temperature form included): the dW side stream's fork event is recorded behind them.
DZ_PRODUCER_STAGES = frozenset(
    stage
    for stage in STAGES_WITH_TEMPERATURE
    if base_stage(stage) in ("row_grad", LOGPROB_DZ_STAGE)
)


def side_stream_schedule(
    plan: Plan, keys: tuple, dw_stream: Optional[Union[bool, str]] = None
) -> Optional[tuple]:
    """Side-stream placement of :func:`dw_side_stream` over a launch-key sequence under the ``dw_stream`` keyword (or
    its mode; ``None`` = the ``auto`` rule): ``None`` when the plan has no ``dW``, the mode or the rule says no, or the
    sequence has no per-chunk accumulate (the loss entry's cast keys); else the
    positions ``(joins, forks, sides)`` -- the first key of every chunk after the first and the first key after the last
    chunk's keys (the caller's stream waits for the side stream: the chunk buffer is about to be reused / read), each
    chunk's ``row_grad`` key or ``dz`` recompute (:data:`LOGPROB_DZ_STAGE` or its counted form; the fork event is recorded after it) and the per-chunk ``dW`` accumulate keys (launched
    on the side stream after it waited for the fork).  A deferred last chunk's cast GEMM and the flat casts stay on
    the caller's stream; the sequence always ends with a join."""
    if not (plan.need_dw and dw_side_stream(plan.num_chunks, dw_stream)):
        return None
    chunk_keys = [
        (pos, stage, index)
        for pos, (stage, index) in enumerate(keys)
        if isinstance(index, int) and not isinstance(index, bool)
    ]
    sides = frozenset(
        pos for pos, stage, index in chunk_keys if stage == plan.dw_acc_stage(index)
    )
    if not sides:
        return None
    joins, forks, seen = set(), set(), set()
    for pos, stage, index in chunk_keys:
        if index not in seen:
            seen.add(index)
            if index > 0:
                joins.add(pos)
        if stage in ("row_grad", LOGPROB_DZ_STAGE, LOGPROB_DZ_DCNT_STAGE):
            forks.add(pos)
    after = chunk_keys[-1][0] + 1
    if after < len(keys):
        joins.add(after)
    return frozenset(joins), frozenset(forks), sides


def _side_stream_schedule_temperature(
    plan: Plan, keys: tuple, dw_stream: Optional[Union[bool, str]] = None
) -> Optional[tuple]:
    """:func:`side_stream_schedule` of a plan with the temperature forms.  Side-stream placement of :func:`dw_side_stream` over a launch-key sequence under the ``dw_stream`` keyword (or
    its mode; ``None`` = the ``auto`` rule): ``None`` when the plan has no ``dW``, the mode or the rule says no, or the
    sequence has no per-chunk accumulate (the loss entry's cast keys); else the
    positions ``(joins, forks, sides)`` -- the first key of every chunk after the first and the first key after the last
    chunk's keys (the caller's stream waits for the side stream: the chunk buffer is about to be reused / read), each
    chunk's ``row_grad`` key or ``dz`` recompute (:data:`DZ_PRODUCER_STAGES`, by role: the temperature form too; the
    fork event is recorded after it) and the per-chunk ``dW`` accumulate keys (launched
    on the side stream after it waited for the fork).  A deferred last chunk's cast GEMM and the flat casts stay on
    the caller's stream; the sequence always ends with a join.  Fails closed (``RuntimeError``) when a chunk's
    accumulate has no ``dz`` producer before it in the same chunk: its side launch would wait on a stale event."""
    if not (plan.need_dw and dw_side_stream(plan.num_chunks, dw_stream)):
        return None
    chunk_keys = [
        (pos, stage, index)
        for pos, (stage, index) in enumerate(keys)
        if isinstance(index, int) and not isinstance(index, bool)
    ]
    sides = frozenset(
        pos for pos, stage, index in chunk_keys if stage == plan.dw_acc_stage(index)
    )
    if not sides:
        return None
    joins, forks, seen = set(), set(), set()
    forked: set = set()  # chunks whose fork key came before their side keys
    for pos, stage, index in chunk_keys:
        if index not in seen:
            seen.add(index)
            if index > 0:
                joins.add(pos)
        if stage in DZ_PRODUCER_STAGES:
            forks.add(pos)
            forked.add(index)
        elif pos in sides and index not in forked:
            # fail closed: the side launch would wait on an event recorded before this chunk's ``dz`` exists
            raise RuntimeError(
                f"side-stream schedule: chunk {index}'s dW accumulate {stage!r} has no dz producer "
                "(row_grad or a dz recompute) before it in the same chunk"
            )
    after = chunk_keys[-1][0] + 1
    if after < len(keys):
        joins.add(after)
    return frozenset(joins), frozenset(forks), sides


def _run_keys(
    plan: Plan,
    device_index: int,
    keys: tuple,
    run_key: Callable[[Any], None],
    dw_stream: Optional[Union[bool, str]] = None,
) -> None:
    """Run the launch keys in order on the caller's stream; with the placement of :func:`side_stream_schedule` under
    ``dw_stream`` the per-chunk ``dW`` accumulates go to the side stream.  The generated launches take tvm-ffi's
    environment stream, so a side launch enters its own stream context and the caller's context is re-entered afterwards
    (no nesting)."""
    schedule = side_stream_schedule(plan, keys, dw_stream)
    if schedule is None:
        with _ffi_stream_context(device_index):
            for key in keys:
                run_key(key)
        return
    joins, forks, sides = schedule
    side, fork = _dw_stream(device_index)
    main = torch.cuda.current_stream(device_index)
    with contextlib.ExitStack() as stack:
        stack.enter_context(_ffi_stream_context(device_index))
        for pos, key in enumerate(keys):
            if pos in joins:
                main.wait_stream(side)
            if pos in sides:
                stack.close()
                side.wait_event(fork)
                with torch.cuda.stream(side), _ffi_stream_context(device_index):
                    run_key(key)
                stack.enter_context(_ffi_stream_context(device_index))
                continue
            run_key(key)
            if pos in forks:
                fork.record(main)
    main.wait_stream(side)


def _run_keys_temperature(
    plan: Plan,
    device_index: int,
    keys: tuple,
    run_key: Callable[[Any], None],
    dw_stream: Optional[Union[bool, str]] = None,
) -> None:
    """:func:`_run_keys` of a plan with the temperature forms (:attr:`Plan.temperature`): the side-stream placement
    of :func:`_side_stream_schedule_temperature` (its forks follow the temperature form of the ``dz`` recompute)."""
    schedule = _side_stream_schedule_temperature(plan, keys, dw_stream)
    if schedule is None:
        with _ffi_stream_context(device_index):
            for key in keys:
                run_key(key)
        return
    joins, forks, sides = schedule
    side, fork = _dw_stream(device_index)
    main = torch.cuda.current_stream(device_index)
    with contextlib.ExitStack() as stack:
        stack.enter_context(_ffi_stream_context(device_index))
        for pos, key in enumerate(keys):
            if pos in joins:
                main.wait_stream(side)
            if pos in sides:
                stack.close()
                side.wait_event(fork)
                with torch.cuda.stream(side), _ffi_stream_context(device_index):
                    run_key(key)
                stack.enter_context(_ffi_stream_context(device_index))
                continue
            run_key(key)
            if pos in forks:
                fork.record(main)
    main.wait_stream(side)


# ---------------------------------------------------------------------------
# Host values of the stages
# ---------------------------------------------------------------------------


def stage_values(
    stage: str, t: dict[str, Any], plan: Plan, index: int, *, order_key: Any = None
) -> dict[str, Any]:
    """Host values of ``stage`` for chunk ``index`` (the kernel's own argument names).

    ``t`` holds the bound tensors: ``X`` (as launched), ``W``, ``labels``,
    ``lse``, ``logp``, ``infer_logp`` / ``loss_weights`` (policy), ``d_in``
    (the ``[T]`` incoming ``dlogp`` of the log-probability backward), the
    workspace regions ``logits`` / ``stats`` / ``d`` / ``term`` / ``loss_acc`` /
    ``grad_scale``, ``loss`` (the finished-loss cell), ``dx_acc`` / ``dw_acc``
    and the cast outputs ``dx_out`` / ``dw_out``.  For the casts ``index`` is
    ``"dx"`` or ``"dw"``.

    Compacted plan: the row-indexed tensors (``labels``, ``lse``, ``logp``,
    ``infer_logp``, ``loss_weights``, ``d_in``, ``dx_acc``, ``dx_out``) hold the
    valid rows only (``T`` is the valid-row count), ``t["row_index"]`` is the
    int64 valid-row index, ``t["x_c"]`` the BF16 ``[C, H]`` gather buffer the
    GEMMs read the chunk's ``X`` rows from, and the host stage ``gather_rows``
    fills them: chunk ``index`` gathers the chunk's rows of ``X``; a string
    ``index`` (``"infer_logp"``, ``"loss_weights"``, ``"d_in"``) gathers the
    caller's ``[T]`` operand ``t[index + "_full"]`` into ``t[index]``.
    """
    p, g = plan.problem, plan.geometry
    if stage == RLAB_ZERO_STAGE:
        # the host step ahead of the call's first row-gradient producer (:func:`_with_rlab_zero`): no chunk
        return {"rlab": t["rlab"]}
    if stage in (DW_LABEL_INDEX_STAGE, DW_LABEL_FOLD_STAGE):
        return _dw_fold_stage_values(stage, t, plan, index)
    values: dict[str, Any] = {name: t.get(name) for name in COMMON_TENSORS}
    values.update(
        T=int(plan.rows),
        H=int(p.hidden),
        V=int(p.vocab),
        chunk=int(p.chunk),
        num_tiles=int(plan.num_tiles),
        mode=int(p.mode),
        loss_div=float(p.loss_div) if p.loss_div is not None else 1.0,
        ws_slab=0,
    )
    if (
        stage == "gather_rows"
    ):  # host-side row gather of the compacted path (no kernel of the program)
        if not plan.compact:
            raise ValueError("gather_rows belongs to a compacted plan")
        if isinstance(index, str):
            values.update(
                src=t[index + "_full"],
                idx=t["row_index"],
                out=t[index],
                rows_c=int(plan.rows),
                row0=0,
                first_chunk=0,
                last_chunk=0,
                d_off=0,
            )
            return values
        row0, rows_c = plan.chunks[index]
        idx, out = _gather_values(t, plan, row0, rows_c)
        values.update(
            src=t["X"],
            idx=idx,
            out=out,
            rows_c=int(rows_c),
            row0=int(row0),
            first_chunk=int(index == 0),
            last_chunk=int(index == plan.num_chunks - 1),
            d_off=0,
        )
        return values
    if stage in ("scale_cast_scatter_bf16", DX_FINALIZE_FOLD_STAGE):
        raise ValueError(
            f"{stage} is bound by finalize_dx at the dX output boundary, not by the chunk loop"
        )
    if stage == DX_CAST_FOLD_STAGE and not (index == "dx" and _flat_cast_folds(plan)):
        raise ValueError(
            f"{stage} is the dX cast of an uncompacted plan with a cast-fold range"
        )
    if stage in ("scale_cast_bf16", "scale_cast_f32", DX_CAST_FOLD_STAGE):
        acc = t["dx_acc"] if index == "dx" else t["dw_acc"]
        out = t["dx_out"] if index == "dx" else t["dw_out"]
        if acc.numel() != out.numel() or acc.numel() % g.cast_vec:
            raise ValueError(
                "scale-cast operands must match in size and hold whole vectors"
            )
        # loss entry: the backward writes the incoming scalar gradient into the ``grad_scale`` workspace cell;
        # log-probability entry: the scale is the constant 1, held outside the workspace (a caller may poison
        # the workspace between steps; ``dlogp`` carries the gradient)
        scale = t["grad_scale"] if p.entry == "loss" else t["unit_scale"]
        values.update(
            acc=acc.reshape(-1),
            g=scale,
            out=out.reshape(-1),
            num_vecs=int(acc.numel() // g.cast_vec),
            rows_c=0,
            row0=0,
            first_chunk=0,
            last_chunk=0,
            d_off=0,
        )
        if stage == DX_CAST_FOLD_STAGE:
            values.update(_flat_fold_values(plan, t))
        return values
    row0, rows_c = plan.chunks[index]
    stop = row0 + rows_c
    first, last = int(index == 0), int(index == plan.num_chunks - 1)
    values.update(
        rows_c=int(rows_c), row0=int(row0), first_chunk=first, last_chunk=last, d_off=0
    )
    x_chunk = (
        t["x_c"][:rows_c] if plan.compact else t["X"][row0:stop]
    )  # compacted: the chunk's gathered valid rows
    if t.get("x_last") is not None and index == plan.num_chunks - 1:
        x_chunk = t[
            "x_last"
        ]  # the eager backward of a deferred plan: the saved view of the last chunk's X rows
    logits = t["logits"]
    dz_chunk = logits[:rows_c]
    base = base_stage(stage) if _gemm_form(stage) else stage
    if base in LOGITS_BASES:
        if base == LOGPROB_DZ_STAGE:
            want = plan.recompute_stage(index)
        elif base == LOGPROB_LBL_STAGE:
            want = plan.forward_logits_stage(index)
        else:
            want = plan.logits_stage(index, stats=base == "gemm_logits")
        if stage != want:
            raise ValueError(
                f"chunk {index} plans the logits GEMM {want!r}; stage {stage!r} was requested"
            )
        # ``C`` is the chunk's [rows_c, V] rows of the logits workspace: the TMA-store epilogue's tensor map takes its
        # row extent from it (rows >= rows_c are clipped, never written); a pointer store sees the same base address.
        # ``A`` (a padded extent, :attr:`Plan.a_rows`): its rows >= rows_c hold copies of the last valid row (a padded
        # index, :func:`valid_rows` ``extent``) or zeros, and form rows >= M only
        values.update(
            A=_logits_a(t, plan, x_chunk),
            B=t["W"],
            C=logits[:rows_c],
            STATS_OUT=t["stats"],
            WS=t["f32_dummy"],
            **gemm_scalars(
                stage,
                g,
                hidden=p.hidden,
                vocab=p.vocab,
                rows_c=rows_c,
                group_m=plan.variants_of(index).logits_group_m,
            ),
        )
        if base in (LOGPROB_DZ_STAGE, LOGPROB_LBL_STAGE):
            # the epilogue reads the chunk's labels at ``labels[row0 + r]``; the ``dz`` arm also ``lse[row0 + r]`` and
            # the caller's ``[T]`` ``dlogp`` at ``d_in[d_off + r]`` (the operands ``row_grad`` reads)
            values.update(labels=t["labels"])
        if base == LOGPROB_DZ_STAGE:
            # ... and stores each row's FP32 label residual at ``rlab[row0 + r]``
            values.update(lse=t["lse"], d_in=t["d_in"], d_off=int(row0), rlab=t["rlab"])
    elif base == "gemm_dx":
        # every token chunk writes its own rows of dX_acc: the first K chunk of the GEMM always stores (first_chunk=1);
        # the K-sliced forms write slices >= 1 into the ``dx_ws`` slabs (added by ``dx_reduce`` afterwards)
        k = plan.dx_slices_of(index)
        want = plan.dx_stage_of(index)
        if stage != want:
            raise ValueError(
                f"chunk {index} plans {k} dX slice(s) as {want!r}; stage {stage!r} was requested"
            )
        ws = t["dx_ws"] if k > 1 else t["f32_dummy"]
        # ``C`` / ``WS`` keep the chunk's rows (their tensor maps clip the stores); ``A`` may be padded
        # (:attr:`Plan.dx_a_rows`)
        values.update(
            A=_dx_a(t, plan, dz_chunk),
            B=t["W"],
            C=t["dx_acc"][row0:stop],
            STATS_OUT=t["stats"],
            WS=ws,
            dx_split=int(
                plan.variants_of(index).dx_split or 0
            ),  # the split-tail form's grid term
            **gemm_scalars(
                stage,
                g,
                hidden=p.hidden,
                vocab=p.vocab,
                rows_c=rows_c,
                k_slices=k,
                ws_slab=int(ws.stride(0)) if k > 1 else 0,
            ),
        )
    elif stage == "slab_sum":
        # the last FP32 write of the chunk's rows of dX_acc (:func:`_dx_keys`): the fused dX finalize's slab reduction
        # of a K-sliced dX GEMM, then the fold of the rows' FP32 label residuals; ``n_slabs`` 0 (a one-slice GEMM, or
        # the host's ``dx_reduce`` adds) is the fold alone, ``ws`` unread
        n_slabs = _slab_count(plan, index)
        ws = t["dx_ws"] if n_slabs else t["f32_dummy"]
        values.update(
            dx=t["dx_acc"][row0:stop],
            ws=ws,
            ws_slab=int(ws.stride(0)) if n_slabs else 0,
            num_vecs=int(rows_c * p.hidden // g.cast_vec),
            n_slabs=n_slabs,
            **_fold_values(t, row0, stop, p.hidden, g.cast_vec),
        )
    elif (
        stage == "dx_reduce"
    ):  # host-side slab reduction of the K-sliced dX GEMM (no kernel of the program)
        values.update(
            acc=t["dx_acc"][row0:stop], ws=t["dx_ws"], k_slices=plan.dx_slices_of(index)
        )
    elif base == "gemm_dw_acc":
        want = plan.dw_acc_stage(index)
        if stage != want:
            raise ValueError(
                f"chunk {index} plans the weight-gradient accumulate {want!r}; stage {stage!r} was requested"
            )
        v = plan.variants_of(index)
        values.update(
            A=dz_chunk,
            B=x_chunk,
            C=t["dw_acc"],
            STATS_OUT=t["stats"],
            WS=t["f32_dummy"],
            **gemm_scalars(
                stage,
                g,
                hidden=p.hidden,
                vocab=p.vocab,
                rows_c=rows_c,
                group_m=v.dw_group_m,
                group_n=v.dw_group_n,
                first_chunk=first,
            ),
        )
    elif base in DW_CAST_STAGES:
        # the deferred last chunk (backward): the same GEMM as ``gemm_dw_acc`` with the upstream scale and the output cast
        # fused into its epilogue -- ``C`` is the final ``dW``, ``WS`` the read-only FP32 sum of the chunks before it (a
        # dummy for a one-chunk plan, whose ``first_chunk`` form stores ``cast(g * tile)``), ``STATS_OUT`` the scale cell
        if not plan.dw_deferred or not last:
            raise ValueError(
                f"stage {stage!r} belongs to the last chunk of a plan with fuse_dw_cast (chunk {index} of {plan.num_chunks})"
            )
        if stage != plan.dw_cast_stage:
            raise ValueError(
                f"plan casts its weight gradient through {plan.dw_cast_stage!r}; stage {stage!r} was requested"
            )
        v = plan.variants_of(index)
        values.update(
            A=dz_chunk,
            B=x_chunk,
            C=t["dw_out"],
            STATS_OUT=t["grad_scale"] if p.entry == "loss" else t["unit_scale"],
            WS=t["dw_acc"] if plan.num_chunks > 1 else t["f32_dummy"],
            **gemm_scalars(
                stage,
                g,
                hidden=p.hidden,
                vocab=p.vocab,
                rows_c=rows_c,
                group_m=v.dw_group_m,
                group_n=v.dw_group_n if base == "gemm_dw_cast_f32" else None,
                first_chunk=int(plan.num_chunks == 1),
            ),
        )
        # the ``_fold`` form folds the call's FP32 label residuals over every loop row (:data:`DW_FOLD_SUFFIX`)
        values.update(_dw_fold_values(t, plan))
    elif stage == "row_finalize":
        d = t["d"]

        def present(
            name,
        ):  # policy / external operands: the chunk-local ``d`` stands in when the mode never reads them
            return d if t.get(name) is None else t[name]

        values.update(
            stats=t["stats"],
            z=logits,
            labels=t["labels"],
            infer_logp=present("infer_logp"),
            loss_weights=present("loss_weights"),
            d_in=present("d_in"),
            lse=t["lse"],
            logp=t["logp"],
            d=d,
            term=_term_rows(t, plan, index),
        )
    elif stage == "loss_reduce":
        values.update(
            term=_term_rows(t, plan, index), loss_acc=t["loss_acc"], loss_out=t["loss"]
        )
    elif stage == "row_grad":
        external = (
            p.entry == "logprob"
        )  # the recompute reads the caller's [T] dlogp at d[row0 + r]
        values.update(
            z=logits,
            labels=t["labels"],
            lse=t["lse"],
            d=t["d_in"] if external else t["d"],
            rlab=t["rlab"],  # each row's FP32 label residual, at ``rlab[row0 + r]``
            d_off=int(row0) if external else 0,
        )
    else:
        raise ValueError(f"unknown stage {stage!r}")
    _dcnt_value(stage, t, plan, index, values)
    return values


def _dw_fold_stage_values(
    stage: str, t: dict[str, Any], plan: Plan, index
) -> dict[str, Any]:
    """Host values of the dW fold's row kernels (key index ``"dw"``): the label index builder
    (:data:`DW_LABEL_INDEX_STAGE`, :func:`label_index_values`) of an index-mode plan, and the in-place fold
    (:data:`DW_LABEL_FOLD_STAGE`) of a plan without a deferred cast -- ``ACC`` the FP32 accumulator ``dw_acc`` (its
    rows ``[0, rows_acc)`` the vocabulary rows from 0, row pitch ``ld``), folded over the columns ``[0, H)`` with the
    operands of :func:`_dw_fold_values`."""
    p = plan.problem
    if index != "dw":
        raise ValueError(f"{stage} is the call's dW fold step (key index 'dw')")
    if stage == DW_LABEL_INDEX_STAGE:
        if not plan.dw_label_index:
            raise ValueError(
                f"{stage} belongs to a plan whose dW fold reads the label index"
            )
        return label_index_values(
            t["labels"],
            t["row_index"] if plan.compact else None,
            t["fl_off"],
            t["fl_ent"],
            vocab=p.vocab,
            dummy=t["f32_dummy"],
        )
    if not plan.dw_acc_fold:
        raise ValueError(
            f"{stage} folds the FP32 accumulator of a plan without a deferred weight-gradient cast"
        )
    acc = t["dw_acc"]
    return dict(
        ACC=acc,
        rows_acc=int(acc.shape[0]),
        ld=int(acc.stride(0)),
        H=int(p.hidden),
        **_label_fold_values(_dw_fold_values(t, plan)),
    )


def _label_fold_values(values: dict[str, Any]) -> dict[str, Any]:
    """The operands of the in-place fold (:data:`DW_LABEL_FOLD_STAGE`) among a call's fold operands
    (:func:`fold_operand_values`): its signature has no ``fl_hot`` (a ``_fold`` cast's scalar only), so it is never
    bound to it; ``fl_xvec`` is the call's one value, the casts' too."""
    return {name: value for name, value in values.items() if name != "fl_hot"}


def _slab_count(plan: Plan, index: int) -> int:
    """The slabs chunk ``index``'s slab sum adds: ``k - 1`` of a K-sliced dX GEMM of ``k`` slices under the fused dX
    finalize (slice 0 is the GEMM's own store into ``dX_acc``), else 0 -- a one-slice GEMM, or the host's ``dx_reduce``
    adds -- and the slab sum is the fold of the rows' FP32 label residuals alone."""
    k = plan.dx_slices_of(index)
    return int(k - 1) if plan.dx_finalize and k > 1 else 0


def _fold_values(
    t: dict[str, Any], row0: int, stop: int, hidden: int, cast_vec: int
) -> dict[str, Any]:
    """The label residual fold's operands of a slab sum over the rows ``[row0, stop)`` of the chunk loop: the rows'
    ``labels`` and FP32 residuals ``rlab`` (chunk-local, as the kernel indexes them), the head ``W`` (contiguous:
    ``row_vecs`` 8-element vectors a row) and the fold switch ``lr = 1``."""
    return dict(
        labels=t["labels"][row0:stop],
        rlab=t["rlab"][row0:stop],
        W=t["W"],
        row_vecs=int(hidden) // int(cast_vec),
        lr=1,
    )


def _x_vector_loads(x: torch.Tensor) -> int:
    """``fl_xvec`` of a fold's ``X`` operand, one value per call for the ``_fold`` casts and the in-place fold alike: 1
    when the row pitch ``fl_ldx`` is a multiple of 8 elements and the base address of the view the kernels read is
    16-byte aligned (every row starts on 16 bytes: the casts load 8 BF16 elements at a time), else 0 (element loads:
    an unaligned caller's ``X`` needs no copy)."""
    return int(x.data_ptr() % 16 == 0 and int(x.stride(0)) % 8 == 0)


def fold_x_span(x: torch.Tensor) -> torch.Tensor:
    """``FL_X`` of a fold program: the storage span of the BF16 ``[rows, H]`` ``X`` (row pitch ``fl_ldx = x.stride(0)``,
    its padding columns included) as ONE contiguous 1-D alias of ``(rows - 1) * fl_ldx + H`` elements from its first
    element.  The kernels address row ``r`` of ``X`` at ``r * fl_ldx`` from the base and the rendered bindings check
    ``FL_X`` contiguous, so a padded-pitch ``X`` (served without a copy) binds as this span, as the gather binds its
    ``x``; the data pointer is the caller's (``fl_xvec`` the same)."""
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    span = (rows - 1) * int(x.stride(0)) + hidden if rows else 0
    return x.as_strided((span,), (1,))


def _check_fold_operands(
    labels: torch.Tensor,
    rlab: torch.Tensor,
    x: torch.Tensor,
    xmap: torch.Tensor | None,
) -> int:
    """The loop rows ``n`` of a dW fold's operands (:func:`fold_operand_values`), checked: int64 ``[n]`` labels, FP32
    label residuals of at least ``n`` rows, a BF16 ``[rows, H]`` ``X`` with contiguous rows, an int64 row map of at
    least ``n`` entries or ``None``."""
    n = int(labels.numel())
    if (
        labels.dtype != torch.int64
        or rlab.dtype != torch.float32
        or int(rlab.numel()) < n
    ):
        raise ValueError(
            "the dW fold takes the int64 loop labels and their FP32 label residuals"
        )
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.stride(1) != 1:
        raise ValueError("the dW fold reads a BF16 [rows, H] X with contiguous rows")
    if xmap is not None and (xmap.dtype != torch.int64 or int(xmap.numel()) < n):
        raise ValueError("the dW fold's row map is the int64 [n] valid-row index")
    return n


def fold_operand_values(
    labels: torch.Tensor,
    rlab: torch.Tensor,
    x: torch.Tensor,
    xmap: torch.Tensor | None,
    *,
    vocab: int,
    v0: int,
    dummy: torch.Tensor,
    off: torch.Tensor | None = None,
    ent: torch.Tensor | None = None,
) -> dict[str, Any]:
    """The dW fold operands (:data:`DW_FOLD_TENSORS`, :data:`DW_FOLD_SCALARS`) over the call's loop rows: ``labels``
    the int64 ``[n]`` labels in loop order (``FL_LAB``), ``rlab`` their FP32 label residuals (``FL_R``), ``x`` the BF16
    ``[rows, H]`` ``X`` (``FL_X`` its 1-D storage span, :func:`fold_x_span`; row pitch ``fl_ldx``), row ``j`` of the
    loop at ``x[xmap[j]]`` (``FL_XMAP``, ``fl_xmap`` 1: a compacted call's valid-row index) or ``x[j]`` (``xmap``
    ``None``: a dummy, ``fl_xmap`` 0); the vocabulary rows the
    folding program writes start at ``v0`` (``fl_v0``) of the ``vocab`` rows (``fl_V``).  ``fl_mode``: :data:`DW_FOLD_MODES` ``"scan"``
    for at most :data:`DW_FOLD_SCAN_MAX_ROWS` rows (``FL_OFF`` / ``FL_ENT`` the ``dummy`` cell, unread), else
    :data:`DW_FOLD_MODES` ``"index"`` with the call's label index ``off`` / ``ent`` (:data:`DW_LABEL_INDEX_STAGE`; required).  ``dummy``:
    an FP32 cell of 16 elements, viewed as the int32 / int64 stand-ins."""
    n = _check_fold_operands(labels, rlab, x, xmap)
    mode = (
        DW_FOLD_MODES["scan"] if n <= DW_FOLD_SCAN_MAX_ROWS else DW_FOLD_MODES["index"]
    )
    if mode == DW_FOLD_MODES["index"]:
        if off is None or ent is None:
            raise ValueError(
                f"a dW fold over {n} rows reads the call's label index ({DW_LABEL_INDEX_STAGE})"
            )
    else:
        off = ent = dummy.view(torch.int32)
    return {
        "FL_LAB": labels,
        "FL_XMAP": dummy.view(torch.int64) if xmap is None else xmap,
        "FL_OFF": off,
        "FL_ENT": ent,
        "FL_R": rlab,
        "FL_X": fold_x_span(x),
        "fl_ldx": int(x.stride(0)),
        "fl_n": n,
        "fl_V": int(vocab),
        "fl_v0": int(v0),
        "fl_mode": int(mode),
        "fl_xmap": int(xmap is not None),
        "fl_xvec": _x_vector_loads(x),
        "fl_hot": int(DW_FOLD_HOT),
    }


def label_index_values(
    labels: torch.Tensor,
    xmap: torch.Tensor | None,
    off: torch.Tensor,
    ent: torch.Tensor,
    *,
    vocab: int,
    dummy: torch.Tensor,
) -> dict[str, Any]:
    """The host values of the label index builder (:data:`DW_LABEL_INDEX_STAGE`): the loop labels ``FL_LAB``, the row
    map ``FL_XMAP`` (``xmap``, or the ``dummy`` stand-in with ``fl_xmap`` 0) and the index it writes, ``FL_OFF``
    int32 ``[V + 1]`` and ``FL_ENT`` int32 ``[2 n]`` (:func:`label_index_buffers`)."""
    n = int(labels.numel())
    if (
        off.dtype != torch.int32
        or ent.dtype != torch.int32
        or int(off.numel()) < int(vocab) + 1
        or int(ent.numel()) < 2 * n
    ):
        raise ValueError(
            "the label index is an int32 [V + 1] offset and [2 n] entry pair"
        )
    return {
        "FL_LAB": labels,
        "FL_XMAP": dummy.view(torch.int64) if xmap is None else xmap,
        "FL_OFF": off,
        "FL_ENT": ent,
        "fl_n": n,
        "fl_V": int(vocab),
        "fl_xmap": int(xmap is not None),
        "V": int(vocab),
    }


def label_index_buffers(
    rows: int, vocab: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(FL_OFF, FL_ENT)``: the int32 ``[V + 1]`` offsets and ``[2 rows]`` entries of a call's label index
    (:data:`DW_LABEL_INDEX_STAGE` writes every offset and the entries of the valid rows; nothing reads the others)."""
    return (
        torch.empty((int(vocab) + 1,), dtype=torch.int32, device=device),
        torch.empty((2 * int(rows),), dtype=torch.int32, device=device),
    )


def dw_fold_tuple(dw_fold: dict[str, Any], hidden: int) -> tuple:
    """``(labels, rlab, x, xmap)`` of a ``dw_fold`` dict (:func:`_dw_fold_operands`), its ``X`` checked against the
    ``hidden`` width of the cast that folds it."""
    fold = (dw_fold["labels"], dw_fold["rlab"], dw_fold["x"], dw_fold.get("xmap"))
    if fold[2].ndim != 2 or int(fold[2].shape[1]) != int(hidden):
        raise ValueError("dw_fold's X must be the call's BF16 [rows, H] X")
    return fold


def eager_fold_values(
    fold: tuple,
    vocab: int,
    device,
    *,
    record=None,
    module_name: str | None = None,
) -> dict[str, Any]:
    """:func:`fold_operand_values` (``fl_v0`` 0) of an eager fold cast over ``fold`` = ``(labels, rlab, x, xmap)``:
    for a call of more than :data:`DW_FOLD_SCAN_MAX_ROWS` loop rows the call's label index is built first, once, on
    the caller's stream -- by the program's :data:`DW_LABEL_INDEX_STAGE` (``record`` / ``module_name`` given: the
    ``cake`` backend), else by :func:`label_index_reference`.  A caller that folds several blocks of ``dW`` rows sets
    each launch's ``fl_v0`` on a copy."""
    n = _check_fold_operands(*fold)
    labels, xmap = fold[0], fold[3]
    off = ent = None
    if record is None:
        dummy = torch.zeros(16, dtype=torch.float32, device=device)
        if n > DW_FOLD_SCAN_MAX_ROWS:
            off, ent = label_index_reference(labels, int(vocab), xmap)
    else:
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        dummy = _device_constants(int(index))["f32_dummy"]
        if n > DW_FOLD_SCAN_MAX_ROWS:
            if DW_LABEL_INDEX_STAGE not in registered_stages(module_name):
                raise NotImplementedError(
                    f"the registered program {module_name!r} lacks the stage {DW_LABEL_INDEX_STAGE!r} (dW fold)"
                )
            off, ent = label_index_buffers(n, int(vocab), device)
            ivalues: dict[str, Any] = dict(_EAGER_BASE)
            ivalues.update(
                label_index_values(
                    labels, xmap, off, ent, vocab=int(vocab), dummy=dummy
                )
            )
            launch, arguments = _eager_launch(
                record,
                module_name,
                DW_LABEL_INDEX_STAGE,
                ivalues,
                device,
                Geometry.from_record(record),
                form=(
                    _EAGER_FORMED,
                    module_name,
                    DW_LABEL_INDEX_STAGE,
                    int(index),
                    n,
                    int(vocab),
                    int(xmap is not None),
                ),
            )
            with _ffi_stream_context(int(index)):
                launch.entry(*arguments)
    return fold_operand_values(
        *fold, vocab=int(vocab), v0=0, dummy=dummy, off=off, ent=ent
    )


def _dw_fold_values(t: dict[str, Any], plan: Plan, *, v0: int = 0) -> dict[str, Any]:
    """:func:`fold_operand_values` of a chunk loop's dW fold: the call's ``labels`` / ``rlab`` (its loop rows), ``X``
    as launched, read through the valid-row index of a compacted plan (``row_index``), and the label index regions
    ``fl_off`` / ``fl_ent`` of an index-mode plan (:attr:`Plan.dw_label_index`)."""
    return fold_operand_values(
        t["labels"],
        t["rlab"],
        t["X"],
        t["row_index"] if plan.compact else None,
        vocab=plan.problem.vocab,
        v0=v0,
        dummy=t["f32_dummy"],
        off=t.get("fl_off"),
        ent=t.get("fl_ent"),
    )


def _dw_fold_slots(t: dict[str, Any], plan: Plan) -> dict[str, Any]:
    """The tensor host values of :func:`_dw_fold_values` (a remembered launch's per-call slots)."""
    dummy = t["f32_dummy"]
    index = plan.dw_label_index
    return {
        "FL_LAB": t["labels"],
        "FL_XMAP": t["row_index"] if plan.compact else dummy.view(torch.int64),
        "FL_OFF": t["fl_off"] if index else dummy.view(torch.int32),
        "FL_ENT": t["fl_ent"] if index else dummy.view(torch.int32),
        "FL_R": t["rlab"],
        "FL_X": fold_x_span(t["X"]),
    }


def _term_rows(t: dict[str, Any], plan: Plan, index) -> torch.Tensor:
    """The ``term`` rows chunk ``index``'s ``row_finalize`` writes and its ``loss_reduce`` reads: the chunk-local
    ``term`` buffer -- or, in a forward that keeps its loss terms (``t["keep_terms"]``, the exact loss of a zero-weight
    split, :func:`_zero_weight_exact_loss`), for every chunk after the first the compact ``loss_weights`` rows of the
    chunk before it (``[row0 - C, row0 - C + rows_c)``): the gather filled them before the loop and no launch reads
    them again once that chunk's ``row_finalize`` ran, so the terms of chunk ``c >= 1`` outlive the loop at
    ``loss_weights[(c - 1) C + r]`` and chunk 0's in ``term`` without another buffer.  Both kernels index their
    ``term`` argument chunk-locally (``term[r]``), so only the base moves."""
    if not t.get("keep_terms") or index == 0:
        return t["term"]
    row0, rows_c = plan.chunks[index]
    shift = int(row0) - int(plan.chunks[0][1])
    return t["loss_weights"][shift : shift + int(rows_c)]


def _dcnt_value(
    stage: str, t: dict[str, Any], plan: Plan, index, values: dict[str, Any]
) -> None:
    """The count cell ``CNT`` of a ``_dcnt`` GEMM form of chunk ``index`` (the chunk's element of the call's int32
    ``t["dcnt"]``, :func:`zero_dlogp_partition`), added to ``values`` in place; nothing for any other stage."""
    if _gemm_form(stage) and parse_stage(stage)[1]["dcnt"]:
        if not plan.dcnt:
            raise ValueError(
                f"stage {stage!r} belongs to a plan of the zero-gradient row skip"
            )
        values.update(CNT=t["dcnt"][index : index + 1])


def stage_values_temperature(
    stage: str, t: dict[str, Any], plan: Plan, index: int, *, order_key: Any = None
) -> dict[str, Any]:
    """:func:`stage_values` of a call with a temperature (:attr:`Problem.temperature`): a temperature form is checked
    and valued as its twin without the suffix (``row_finalize_tau`` as ``row_finalize``) on the plan without the
    temperature forms, a stage a temperature form replaces is refused on a plan that runs it, and every logits GEMM /
    row kernel role also reads the compact ``temperature[row0 + r]`` (the ``cake`` backend binds it to the
    temperature forms only, :func:`_check_temperature_operands`; the reference engine reads it in the stages without
    the suffix)."""
    if stage in TEMPERATURE_STAGES:
        if not plan.temperature:
            raise ValueError(
                f"stage {stage!r} is a temperature form; the plan runs the stages without the temperature"
            )
        role = base_stage(stage)
        values = stage_values(
            stage[: -len("_tau")],
            t,
            cast(_TemperaturePlan, plan).without_temperature(),
            index,
            order_key=order_key,
        )
    else:
        role = base_stage(stage) if stage in GEMM_STAGES else stage
        if role == "row_finalize" and plan.temperature:
            raise ValueError(
                f"the plan's row kernel is {plan.row_finalize_stage!r}; stage {stage!r} was requested"
            )
        values = stage_values(stage, t, plan, index, order_key=order_key)
    if role in LOGITS_BASES or role in ("row_finalize", "row_grad"):
        values.update(temperature=t["temperature"])
    return values


def _slot_values(stage: str, t: dict[str, Any], plan: Plan, index) -> dict[str, Any]:
    """The tensor host values of :func:`stage_values` for chunk ``index`` -- the views a remembered launch slots in per
    call (:meth:`_Launch.arguments_for`) and the operands of the ``gather_rows`` host step -- without the scalars and
    the plan checks, which the binding fixed when it was prepared.  Any other host stage gets :func:`stage_values`.
    :meth:`_Binding.from_runner` checks every remembered launch against :func:`stage_values` once."""
    p = plan.problem
    if stage in (RLAB_ZERO_STAGE, DW_LABEL_INDEX_STAGE, DW_LABEL_FOLD_STAGE):
        return stage_values(stage, t, plan, index)
    values: dict[str, Any] = {name: t.get(name) for name in COMMON_TENSORS}
    if stage == "gather_rows":
        if isinstance(index, str):
            values.update(src=t[index + "_full"], idx=t["row_index"], out=t[index])
            return values
        row0, rows_c = plan.chunks[index]
        idx, out = _gather_values(t, plan, row0, rows_c)
        values.update(src=t["X"], idx=idx, out=out)
        return values
    if stage in ("scale_cast_bf16", "scale_cast_f32", DX_CAST_FOLD_STAGE):
        acc = t["dx_acc"] if index == "dx" else t["dw_acc"]
        out = t["dx_out"] if index == "dx" else t["dw_out"]
        values.update(
            acc=acc.reshape(-1),
            g=t["grad_scale"] if p.entry == "loss" else t["unit_scale"],
            out=out.reshape(-1),
        )
        if stage == DX_CAST_FOLD_STAGE:
            values.update(labels=t["labels"], rlab=t["rlab"], W=t["W"])
        return values
    row0, rows_c = plan.chunks[index]
    stop = row0 + rows_c
    base = base_stage(stage) if _gemm_form(stage) else stage
    logits = t["logits"]
    if base in LOGITS_BASES or base == "gemm_dw_acc" or base in DW_CAST_STAGES:
        # compacted: the gather buffer itself when the chunk's rows are all of it (a one-chunk plan's, the padded
        # plan's ``x_c`` view included), as :func:`stage_values`' ``x_c[:rows_c]`` binds it (:func:`_same_view`)
        x_chunk = (
            _chunk_rows(t["x_c"], 0, rows_c) if plan.compact else t["X"][row0:stop]
        )
        if t.get("x_last") is not None and index == plan.num_chunks - 1:
            x_chunk = t["x_last"]
    if base in LOGITS_BASES:
        values.update(
            A=_logits_a(t, plan, x_chunk),
            B=t["W"],
            C=logits[:rows_c],
            STATS_OUT=t["stats"],
            WS=t["f32_dummy"],
        )
        if base in (LOGPROB_DZ_STAGE, LOGPROB_LBL_STAGE):
            values.update(labels=t["labels"])
        if base == LOGPROB_DZ_STAGE:
            values.update(lse=t["lse"], d_in=t["d_in"], rlab=t["rlab"])
    elif base == "gemm_dx":
        values.update(
            A=_dx_a(t, plan, logits[:rows_c]),
            B=t["W"],
            C=t["dx_acc"][row0:stop],
            STATS_OUT=t["stats"],
            WS=t["dx_ws"] if plan.dx_slices_of(index) > 1 else t["f32_dummy"],
        )
    elif stage == "slab_sum":
        values.update(
            dx=_chunk_rows(t["dx_acc"], row0, stop),
            ws=t["dx_ws"] if _slab_count(plan, index) else t["f32_dummy"],
            labels=_chunk_rows(t["labels"], row0, stop),
            rlab=_chunk_rows(t["rlab"], row0, stop),
            W=t["W"],
        )
    elif base == "gemm_dw_acc":
        values.update(
            A=logits[:rows_c],
            B=x_chunk,
            C=t["dw_acc"],
            STATS_OUT=t["stats"],
            WS=t["f32_dummy"],
        )
    elif base in DW_CAST_STAGES:
        values.update(
            A=logits[:rows_c],
            B=x_chunk,
            C=t["dw_out"],
            STATS_OUT=t["grad_scale"] if p.entry == "loss" else t["unit_scale"],
            WS=t["dw_acc"] if plan.num_chunks > 1 else t["f32_dummy"],
        )
        if _dw_fold_stage(stage):
            values.update(_dw_fold_slots(t, plan))
    elif stage == "row_finalize":
        d = t["d"]
        values.update(
            stats=t["stats"],
            z=logits,
            labels=t["labels"],
            infer_logp=d if t.get("infer_logp") is None else t["infer_logp"],
            loss_weights=d if t.get("loss_weights") is None else t["loss_weights"],
            d_in=d if t.get("d_in") is None else t["d_in"],
            lse=t["lse"],
            logp=t["logp"],
            d=d,
            term=_term_rows(t, plan, index),
        )
    elif stage == "loss_reduce":
        values.update(
            term=_term_rows(t, plan, index), loss_acc=t["loss_acc"], loss_out=t["loss"]
        )
    elif stage == "row_grad":
        values.update(
            z=logits,
            labels=t["labels"],
            lse=t["lse"],
            d=t["d_in"] if p.entry == "logprob" else t["d"],
            rlab=t["rlab"],
        )
    else:
        return stage_values(stage, t, plan, index)
    _dcnt_value(stage, t, plan, index, values)
    return values


def _slot_values_temperature(
    stage: str, t: dict[str, Any], plan: Plan, index
) -> dict[str, Any]:
    """:func:`_slot_values` of a binding with the temperature forms (:class:`_TemperatureBinding`): the role's views
    (a temperature form's role is its base stage: ``row_finalize_tau`` is ``row_finalize``'s temperature
    form, ``gemm_logits_dz_tau`` the ``dz`` arm's; the counted ``gemm_logits_dz_dcnt_tau`` takes the role of
    ``gemm_logits_dz_dcnt``, whose views include the count cell) plus the compact ``temperature`` rows, which
    every temperature form reads (:meth:`_Launch.arguments_for` slots the names of its own argument plan only)."""
    if stage == LOGPROB_DZ_DCNT_TAU_STAGE:
        role = LOGPROB_DZ_DCNT_STAGE
    elif stage in TEMPERATURE_STAGES:
        role = base_stage(stage)
    else:
        role = stage
    values = _slot_values(role, t, plan, index)
    values["temperature"] = t["temperature"]
    return values


def _chunk_rows(x: torch.Tensor, row0: int, stop: int) -> torch.Tensor:
    """``x[row0:stop]`` as a per-call slot binds it: ``x`` itself when the rows are all of it (a one-chunk plan's),
    which has the address, shape, strides, dtype and device of that view (:func:`_same_view`), so no view is formed."""
    return x if row0 == 0 and stop == x.shape[0] else x[row0:stop]


def _same_view(a, b) -> bool:
    """Whether two host values bind the same argument: the same object, or tensors with the same address, shape,
    strides, dtype and device."""
    if a is b:
        return True
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return False
    return (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
        and a.device == b.device
    )


def forward_keys(plan: Plan) -> tuple[tuple[str, Any], ...]:
    """Launch keys ``(stage, chunk index)`` of the forward chunk loop (compacted plan: the host gathers first)."""
    keys: list[tuple[str, Any]] = []
    if (
        plan.compact
        and plan.problem.entry == "loss"
        and plan.problem.objective == "policy"
    ):
        keys += [("gather_rows", "infer_logp"), ("gather_rows", "loss_weights")]
    for index in range(plan.num_chunks):
        # the hidden valid-row count: chunk 0's rows were gathered and its logits GEMM queued before the count was known
        queued = plan.hidden_count and index == 0
        if plan.compact and not queued:
            keys.append(("gather_rows", index))
        if not queued:
            keys.append((plan.forward_logits_stage(index), index))
        keys.append(("row_finalize", index))
        if plan.problem.entry == "loss":
            keys.append(("loss_reduce", index))
            if plan.need_dx or plan.need_dw:
                keys.append(("row_grad", index))
            if plan.need_dx:
                keys += _dx_keys(plan, index)
            if plan.need_dw and not (plan.dw_deferred and index == plan.num_chunks - 1):
                keys.append(
                    (plan.dw_acc_stage(index), index)
                )  # a deferred last chunk runs in the backward (cast_keys)
    if plan.problem.entry == "loss":
        keys += dw_fold_keys(
            plan
        )  # the in-place dW fold after the last accumulate (no deferred cast)
    return tuple(_with_rlab_zero(plan, keys))


def _forward_keys_temperature(plan: Plan) -> tuple[tuple[str, Any], ...]:
    """Launch keys ``(stage, chunk index)`` of the forward chunk loop (compacted plan: the host gathers first)."""
    keys: list[tuple[str, Any]] = []
    if (
        plan.compact
        and plan.problem.entry == "loss"
        and plan.problem.objective == "policy"
    ):
        keys += [("gather_rows", "infer_logp"), ("gather_rows", "loss_weights")]
    for index in range(plan.num_chunks):
        # the hidden valid-row count: chunk 0's rows were gathered and its logits GEMM queued before the count was known
        queued = plan.hidden_count and index == 0
        if plan.compact and not queued:
            keys.append(("gather_rows", index))
        if not queued:
            keys.append((plan.forward_logits_stage(index), index))
        keys.append((plan.row_finalize_stage, index))
        if plan.problem.entry == "loss":
            keys.append(("loss_reduce", index))
            if plan.need_dx or plan.need_dw:
                keys.append(("row_grad", index))
            if plan.need_dx:
                keys += _dx_keys(plan, index)
            if plan.need_dw and not (plan.dw_deferred and index == plan.num_chunks - 1):
                keys.append(
                    (plan.dw_acc_stage(index), index)
                )  # a deferred last chunk runs in the backward (cast_keys)
    if plan.problem.entry == "loss":
        keys += dw_fold_keys(
            plan
        )  # the in-place dW fold after the last accumulate (no deferred cast)
    return tuple(_with_rlab_zero(plan, keys))


def forward_early_keys(plan: Plan) -> tuple[tuple[str, Any], ...]:
    """The keys of :func:`forward_keys` a remembered forward on the host-count path launches first, right behind the
    valid-row count (:meth:`_Binding.forward`): chunk 0's row gather (compacted plan) and its forward logits GEMM
    (:meth:`Plan.forward_logits_stage`).  They read ``X`` (the rows of the index), ``W`` and -- the log-probability
    entry's label-column arm only -- the call's labels, and write the chunk buffers only, so the launches ahead of
    them in :func:`forward_keys` (the policy operands' gathers) and the rest of the call's binding can follow them
    unchanged.  Empty on the hidden valid-row count path, whose chunk 0 is already queued."""
    if plan.hidden_count or not plan.chunks:
        return ()
    keys: list[tuple[str, Any]] = []
    if plan.compact:
        keys.append(("gather_rows", 0))
    keys.append((plan.forward_logits_stage(0), 0))
    return tuple(keys)


def _reads_labels(stage: str) -> bool:
    """Whether the host values of ``stage`` (:func:`stage_values`) include the call's labels."""
    base = base_stage(stage) if stage in GEMM_STAGES else stage
    return "labels" in STAGE_TENSORS.get(base, ())


def _reads_labels_temperature(stage: str) -> bool:
    """Whether the host values of ``stage`` (:func:`stage_values`) include the call's labels."""
    base = (
        base_stage(stage)
        if stage in GEMM_STAGES or stage in TEMPERATURE_STAGES
        else stage
    )
    return "labels" in STAGE_TENSORS.get(base, ())


def cast_fold_rows(plan: Plan) -> tuple[int, int]:
    """The loop rows ``[lo, hi)`` whose FP32 label residuals the dX cast folds (:attr:`Plan.cast_fold`): the longest run
    of adjacent one-slice chunks (a slab sum of ``n_slabs`` 0, the fold alone) of a plan that computes dX and whose cast
    reads every row once: a compacted plan under the fused finalize that leaves the cast to :func:`finalize_dx` (the
    scatter cast, :data:`DX_FINALIZE_FOLD_STAGE`): a log-probability plan with ``dx_cast`` False, or a loss plan (its
    eager forward hands ``dx_acc`` to :func:`finalize_dx`; such a runner refuses its own cast,
    :meth:`LmHeadDetLossRunner.backward`); or an uncompacted log-probability plan whose in-loop flat BF16 cast reads
    every row (its key :data:`DX_CAST_FOLD_STAGE`, :func:`cast_keys`; the backward reads the labels and the head its
    autograd context saved).  An uncompacted loss plan folds none: its forward's slab sums fold the residuals and leave
    ``dx_acc`` final, so its backward reads neither the caller's labels nor the head.  ``(0, 0)`` otherwise: every chunk
    keeps its slab sum.  The cast folds the same rows with the same ``fma`` before its scale, so the output bits are
    those of the fold-alone slab sum and the cast.  Formed once per plan (:attr:`Plan.cast_fold_range`)."""
    return plan.cast_fold_range if plan.cast_fold else (0, 0)


def _cast_fold_range(plan: Plan) -> tuple[int, int]:
    """:func:`cast_fold_rows` formed from the plan's fields (:attr:`Plan.cast_fold_range` keeps it)."""
    if not (plan.cast_fold and plan.need_dx):
        return (0, 0)
    if plan.compact:
        if not (
            plan.dx_finalize and (plan.problem.entry == "loss" or not plan.dx_cast)
        ):
            return (0, 0)
    elif not (plan.problem.entry == "logprob" and plan.dx_cast):
        # uncompacted: the log-probability backward's in-loop cast only (a loss plan's dX is final in its forward)
        return (0, 0)
    best, lo, hi = (0, 0), 0, -1
    for index, (row0, rows_c) in enumerate(plan.chunks):
        row0, rows_c = int(row0), int(rows_c)
        if (
            _slab_count(plan, index) != 0
            or plan.dx_slices_of(index) != 1
            or rows_c <= 0
        ):
            hi = -1
            continue
        if row0 != hi:
            lo = row0
        hi = row0 + rows_c
        if hi - lo > best[1] - best[0]:
            best = (lo, hi)
    return best


def _dx_keys(plan: Plan, index: int) -> list:
    """The dX GEMM of chunk ``index``, the host's ``add_`` chain (``dx_reduce``) of a K-sliced GEMM without the fused dX
    finalize, and the ``slab_sum`` kernel, the last FP32 write of the chunk's dX rows: it adds the slabs under the fused
    finalize and folds the rows' FP32 label residuals (alone, ``n_slabs`` 0, after a one-slice GEMM or the host's adds;
    :func:`_slab_count`).  A chunk inside :func:`cast_fold_rows` has no slab sum: the compact dX cast folds its rows."""
    keys = [(plan.dx_stage_of(index), index)]
    if plan.dx_slices_of(index) > 1 and not plan.dx_finalize:
        keys.append(("dx_reduce", index))
    if plan.cast_fold:  # cast_fold_rows(plan), read where the plan has the fold
        lo, hi = plan.cast_fold_range
        if hi > lo:
            row0, rows_c = plan.chunks[index]
            if lo <= int(row0) and int(row0) + int(rows_c) <= hi:
                return keys
    keys.append(("slab_sum", index))
    return keys


def _chunks_tile_rows(plan: Plan) -> bool:
    """Whether the plan's chunks cover its loop rows ``[0, plan.rows)`` in order, each row once: the rows of the call's
    ``rlab`` (every binding allocates it with ``plan.rows`` rows)."""
    end = 0
    for row0, rows_c in plan.chunks:
        if int(row0) != end:
            return False
        end += int(rows_c)
    return end == plan.rows


def _rlab_rows_stored(plan: Plan) -> bool:
    """Whether the call's own row-gradient producers store every row of ``rlab`` that a fold can read: the plan is not
    counted (:attr:`Plan.dcnt`) and its chunks tile ``rlab`` (:func:`_chunks_tile_rows`).  A fold (the slab sums, the
    dX cast's fold programs) adds a row's residual only when the row's label lies in ``[0, V)`` and the residual is
    nonzero.  ``row_grad`` stores every row of its chunk (+0 on a row with no label column); the uncounted ``dz`` arms
    store every row of their chunk whose label lies in ``[0, ldc)``, and their ``ldc`` is ``V`` (:func:`gemm_scalars`).
    So on such a plan every row a fold reads holds this call's residual, whatever ``rlab`` held before the call, and a
    row no producer stores (an ignored row, a label at or past ``V``) is never folded.  A counted ``dz`` arm (the
    zero-gradient row skip) stores only the rows under its count."""
    return not plan.dcnt and _chunks_tile_rows(plan)


def _rlab_zero_needed(plan: Plan, keys: list) -> bool:
    """Whether the launch keys ``keys`` of ``plan`` need the host zero of ``rlab`` (:func:`_rlab_zero`) on every call:
    the plan computes dX or dW (both fold ``rlab``: the slab sums and the dX casts' fold programs, the dW fold of
    :data:`DW_FOLD_SUFFIX`) and a row a fold reads could stay unwritten by the call's own row-gradient producers -- a
    counted plan or chunks that do not tile ``rlab`` (:func:`_rlab_rows_stored`), unless every producer key is
    ``row_grad`` over tiling chunks (it stores every row of its chunk).  A counted plan leaves its rows past each
    chunk's count unwritten, rows whose labels the dW fold reads: their true residual is 0, the zero.  An uncounted
    plan over tiling chunks has no zero step: a fresh ``rlab`` is zero-filled once, where it is allocated
    (:func:`_rlab_fresh_zero`), and a held one (a prepared runner's, a log-probability graph's) is bound again without
    a fill."""
    if not (plan.need_dx or plan.need_dw):
        return False
    tiles = _chunks_tile_rows(plan)
    if tiles and not plan.dcnt:
        return False
    producers = [stage for stage, _ in keys if stage in DZ_PRODUCER_STAGES]
    return not (all(stage == "row_grad" for stage in producers) and tiles)


def _with_rlab_zero(plan: Plan, keys: list) -> list:
    """``keys`` with the host step ``("rlab_zero", None)`` (:func:`_rlab_zero`) right before the first row-gradient
    producer (:data:`DZ_PRODUCER_STAGES`: ``row_grad``, the ``dz`` arms) when a row a fold reads could stay unwritten by
    the call's producers (:func:`_rlab_zero_needed`): the slab sums fold ``rlab``, and such a row must read 0.  Before
    the first producer, so a hidden valid-row count's queued chunk 0 keeps it among the late launches."""
    if not _rlab_zero_needed(plan, keys):
        return keys
    for pos, (stage, _) in enumerate(keys):
        if stage in DZ_PRODUCER_STAGES:
            return keys[:pos] + [_RLAB_ZERO_KEY] + keys[pos:]
    return keys


def _without_rlab_zero(keys: tuple) -> tuple[tuple, bool]:
    """``(keys without the host step ("rlab_zero", None), whether it was there)``: a remembered binding fills each
    call's ``rlab`` with zeros where it allocates it (:meth:`_Binding._call_rlab`), ahead of every launch of the call,
    instead of running the step (:func:`_with_rlab_zero`) inside its launch sequence.  The step is the one key
    :func:`_with_rlab_zero` adds, at most once a sequence: one membership test, and one cut where it is there."""
    if _RLAB_ZERO_KEY not in keys:
        return keys, False
    pos = keys.index(_RLAB_ZERO_KEY)
    return keys[:pos] + keys[pos + 1 :], True


def _rlab_filled(plan: Plan, keys: tuple, tiles: Optional[bool] = None) -> bool:
    """Whether the launch keys ``keys`` store every row of ``rlab``: they have row-gradient producers, all of them
    ``row_grad`` (+0 on a row with no label column), over chunks that tile the rows (:func:`_rlab_zero_needed`;
    ``tiles``: :func:`_chunks_tile_rows` of the plan when the caller has it).  One pass over the keys, ending at the
    first producer that is not ``row_grad``."""
    producers = False
    for stage, _ in keys:
        if stage in DZ_PRODUCER_STAGES:
            if stage != "row_grad":
                return False
            producers = True
    return producers and (_chunks_tile_rows(plan) if tiles is None else tiles)


def _rlab_fresh_zero(plan: Plan, keys: tuple) -> bool:
    """Whether a fresh ``rlab`` for the launch keys ``keys`` (a prepared runner's, a remembered binding's per-call
    buffer) is allocated zero-filled: the plan computes dX, the keys have no zero step (:func:`_with_rlab_zero`) and
    their producers do not store every row (:func:`_rlab_filled`: a ``dz`` arm leaves the rows whose label lies
    outside the head unwritten).  No fold reads those rows (:func:`_rlab_rows_stored`), but the slab sum loads a row's
    residual before its label test: the one zero fill at the buffer's creation keeps every load of a defined value.
    A dW-only plan needs no fill here: the dW fold programs read a row's residual only for a label in ``[0, V)``,
    which every uncounted producer stores, and a counted plan's rows past each count -- a label the fold reads, with
    no producer -- take the zero step of :func:`_rlab_zero_needed` (``need_dx or need_dw``)."""
    return plan.need_dx and _RLAB_ZERO_KEY not in keys and not _rlab_filled(plan, keys)


class _GraphRlab:
    """The FP32 label residuals ``rlab`` of one log-probability autograd graph (its rows of the chunk loop), held from
    its first backward through its later ones (a retained graph runs several): a later backward binds the held tensor
    and allocates and fills none of its own (:meth:`_Binding._call_rlab`).  Only a plan whose producers store every row
    a fold reads binds it (:func:`_rlab_rows_stored`: not counted, chunks that tile the rows), so a row no producer
    stores keeps what it held (a zero from the buffer's creation, or an earlier call's residual), which no fold
    reads.  A counted plan (the zero-gradient row skip, :attr:`Plan.dcnt`) orders the rows per call and leaves the rows
    past its count unwritten: it never binds the held tensor.  A call takes the tensor until it returns, so a
    concurrent backward of the same graph allocates its own; a call that fails leaves none.  ``own``: the free-list
    entry the holder owns and its list (:func:`_graph_rlab`: taken by the first backward that binds the holder), put
    back when the holder is freed (the entry stays the holder's while a backward hands back another tensor)."""

    __slots__ = ("tensor", "own")

    def __init__(
        self,
        tensor: Optional[torch.Tensor] = None,
        own: Optional[tuple] = None,
    ):
        self.tensor, self.own = tensor, own

    def __del__(self):
        own = self.own
        if own is not None:
            try:
                if len(own[0]) < _RLAB_POOL_MAX:
                    own[0].append(own[1])
            except Exception:  # interpreter shutdown: the module globals may be gone
                pass


def recompute_keys(plan: Plan) -> tuple[tuple[str, Any], ...]:
    """Launch keys of the log-probability backward (recompute the logits, then the gradient GEMMs).  A kept-logits
    plan (:class:`_KeptPlan`) recomputes nothing: ``row_grad`` forms each chunk's ``dz`` over its kept logits
    (the chunk's ``X`` rows are gathered for the weight-gradient GEMM only)."""
    keys: list[tuple[str, Any]] = []
    if plan.compact:
        keys.append(("gather_rows", "d_in"))
    for index in range(plan.num_chunks):
        queued = (
            plan.hidden_count and index == 0
        )  # the hidden valid-row count: chunk 0's recompute is already queued
        if plan.logprob_keep:
            if plan.compact and plan.need_dw:
                keys.append(("gather_rows", index))
            keys.append(("row_grad", index))  # dz over the chunk's kept logits
        elif plan.compact and not queued:
            keys.append(("gather_rows", index))
        if plan.logprob_keep:
            pass  # nothing to recompute
        elif queued:
            # the queued device-count recompute stored ``z``
            keys.append(("row_grad", index))
        elif plan.logprob_dz:
            # the recompute stores ``dz`` itself (its ``_dcnt`` form under the zero-gradient row skip)
            keys.append((plan.recompute_stage(index), index))
        else:
            keys.append((plan.logits_stage(index, stats=False), index))
            keys.append(("row_grad", index))
        if plan.need_dx:
            keys += _dx_keys(plan, index)
        if plan.need_dw:
            if plan.dw_deferred and index == plan.num_chunks - 1:
                keys += dw_index_keys(
                    plan
                )  # the fold cast's label index, right before it
                keys.append(
                    (plan.dw_cast_stage, index)
                )  # the scale is 1 here: the GEMM writes the final BF16 dW
            else:
                keys.append((plan.dw_acc_stage(index), index))
    keys += dw_fold_keys(
        plan
    )  # the in-place dW fold after the last accumulate (no deferred cast)
    return tuple(_with_rlab_zero(plan, keys))


def _recompute_keys_temperature(plan: Plan) -> tuple[tuple[str, Any], ...]:
    """Launch keys of the log-probability backward (recompute the logits, then the gradient GEMMs)."""
    keys: list[tuple[str, Any]] = []
    if plan.compact:
        keys.append(("gather_rows", "d_in"))
    for index in range(plan.num_chunks):
        queued = (
            plan.hidden_count and index == 0
        )  # the hidden valid-row count: chunk 0's recompute is already queued
        if plan.compact and not queued:
            keys.append(("gather_rows", index))
        if queued:
            # the queued device-count recompute stored ``z``
            keys.append(("row_grad", index))
        elif plan.logprob_dz:
            # the recompute stores ``dz`` itself
            keys.append((plan.recompute_stage(index), index))
        else:
            keys.append((plan.logits_stage(index, stats=False), index))
            keys.append(("row_grad", index))
        if plan.need_dx:
            keys += _dx_keys(plan, index)
        if plan.need_dw:
            if plan.dw_deferred and index == plan.num_chunks - 1:
                keys += dw_index_keys(
                    plan
                )  # the fold cast's label index, right before it
                keys.append(
                    (plan.dw_cast_stage, index)
                )  # the scale is 1 here: the GEMM writes the final BF16 dW
            else:
                keys.append((plan.dw_acc_stage(index), index))
    keys += dw_fold_keys(
        plan
    )  # the in-place dW fold after the last accumulate (no deferred cast)
    return tuple(_with_rlab_zero(plan, keys))


def cast_keys(plan: Plan) -> tuple[tuple[str, Any], ...]:
    """Launch keys of the output casts: the flat ``dX`` cast and, for ``dW``, the flat cast of the accumulator or -- when
    the plan defers its last chunk -- that chunk's fused GEMM (its ``X`` rows gathered again first when the rows are
    compacted; the log-probability backward runs it inside :func:`recompute_keys` instead)."""
    keys: list[tuple[str, Any]] = []
    if plan.need_dx and plan.dx_cast:
        # an uncompacted plan's cast folds the label residuals of its fold range (:func:`cast_fold_rows`)
        keys.append(
            (DX_CAST_FOLD_STAGE if _flat_cast_folds(plan) else "scale_cast_bf16", "dx")
        )
    if plan.need_dw:
        if not plan.dw_deferred:
            keys.append((plan.dw_cast_stage, "dw"))
        elif plan.problem.entry == "loss":
            last = plan.num_chunks - 1
            if plan.compact:
                keys.append(("gather_rows", last))
            keys += dw_index_keys(plan)  # the fold cast's label index, right before it
            keys.append((plan.dw_cast_stage, last))
    return tuple(keys)


def dw_index_keys(plan: Plan) -> list:
    """The label index key ``(DW_LABEL_INDEX_STAGE, "dw")`` of a plan whose dW fold reads the index
    (:attr:`Plan.dw_label_index`), placed right before its first fold program; none for a scan-mode plan."""
    return [(DW_LABEL_INDEX_STAGE, "dw")] if plan.dw_label_index else []


def dw_fold_keys(plan: Plan) -> list:
    """The in-place dW fold of a plan without a deferred fused cast (:attr:`Plan.dw_acc_fold`): the label index
    (:func:`dw_index_keys`) and ``(DW_LABEL_FOLD_STAGE, "dw")``, after every chunk's accumulate -- the end of the loss
    forward's keys, of the log-probability backward's recompute keys -- so the side stream's accumulates are joined
    first and the flat cast reads the folded accumulator; none otherwise."""
    if not plan.dw_acc_fold:
        return []
    return dw_index_keys(plan) + [(DW_LABEL_FOLD_STAGE, "dw")]


def _runner_backward_keys(
    plan: Plan, template_only: bool = False
) -> tuple[tuple[str, Any], ...]:
    """The backward launch keys a runner of ``plan`` binds (``backward_order``): the log-probability backward
    (:func:`recompute_keys`) and the output casts (:func:`cast_keys`).  A template-only runner of the loss entry
    (``_template_only``, the eager entry points' binding build) binds none: it never launches, and its remembered
    binding (:meth:`_Binding.from_runner`) serves the loss forward only -- the loss backward finalizes the forward's
    accumulators through the eager casts (:func:`finalize_dx`, :func:`dw_cast`), never through a binding."""
    if template_only and plan.problem.entry == "loss":
        return ()
    return (
        recompute_keys(plan) if plan.problem.entry == "logprob" else ()
    ) + cast_keys(plan)


# ---------------------------------------------------------------------------
# Reference engine: the stages as PyTorch operators over the same host values
# ---------------------------------------------------------------------------


def _mm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` of BF16 operands with FP32 accumulation and an FP32 result (no intermediate rounding)."""
    if a.is_cuda:
        try:
            return torch.mm(a, b, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return torch.mm(a.float(), b.float())


def _store_label_residual(
    values: dict[str, Any],
    dz: torch.Tensor,
    index: torch.Tensor,
    labels: torch.Tensor,
    valid: torch.Tensor,
) -> None:
    """The row-gradient producers' label residual (reference): for each row of the chunk whose label lies in
    ``[0, V)``, ``r = s - f32(bf16(s))`` of the label column's FP32 gradient ``s`` (gathered at the clamped label
    ``index``), 0 where ``bf16(s)`` is not finite, into ``rlab[row0 + r]``; 0 on every other row (``row_grad`` stores
    that +0 itself; the ``dz`` arm kernels store nothing there, and no fold reads such a row,
    :func:`_rlab_rows_stored`).  Nothing without an ``rlab`` operand."""
    rlab = values.get("rlab")
    if rlab is None:
        return
    row0, rows_c = ReferenceEngine._rows(values)
    s = dz.gather(1, index[:, None]).squeeze(1)
    hi = s.bfloat16().float()
    keep = valid & (labels < int(values["V"])) & torch.isfinite(hi)
    rlab[row0 : row0 + rows_c] = torch.where(keep, s - hi, torch.zeros_like(s))


def _fold_label_residual(values: dict[str, Any], dx: torch.Tensor) -> None:
    """The slab sum's fold (reference): with ``lr`` nonzero, ``dx[j] + r_j * f32(W[y_j])`` (the product exact but
    where it is subnormal, one FP32 add per element) on each row ``j`` whose label ``y_j`` lies in ``[0, V)`` and whose
    residual ``r_j = rlab[j]`` is nonzero -- the kernel's ``fma`` -- every other row keeping its bits."""
    if not int(values.get("lr", 0)):
        return
    rows = dx.shape[0]
    y = values["labels"][:rows].long()
    r = values["rlab"][:rows]
    fold = (r != 0) & (y >= 0) & (y < int(values["V"]))
    w = values["W"].index_select(0, torch.where(fold, y, torch.zeros_like(y))).float()
    dx.copy_(torch.where(fold[:, None], dx + r[:, None] * w, dx))


def label_index_reference(
    labels: torch.Tensor, vocab: int, xmap: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The label index of :data:`DW_LABEL_INDEX_STAGE` by torch operators, bit for bit the builder's:
    ``(OFF, ENT)`` -- ``OFF`` int32 ``[V + 1]``, ``OFF[v]`` the number of rows whose label lies in ``[0, v)`` (the label
    test on the full 64-bit value; rows of any other label are never indexed), and ``ENT`` int32 ``[2 * OFF[V]]``,
    the pairs ``(j, xrow)`` of those rows sorted by ``(label, j)`` (``xrow = xmap[j]``, or ``j`` without a map), so
    ``L(v)`` is the entries ``[OFF[v], OFF[v + 1])`` in ascending loop row ``j``."""
    n = int(labels.numel())
    lab = labels.reshape(-1).long()
    j = torch.arange(n, dtype=torch.int64, device=labels.device)
    valid = (lab >= 0) & (lab < int(vocab))
    js, ls = j[valid], lab[valid]
    order = torch.argsort(ls * max(n, 1) + js)  # distinct keys: (label, j)
    js, ls = js[order], ls[order]
    xrow = js if xmap is None else xmap.reshape(-1)[js].long()
    ent = torch.stack((js, xrow), 1).to(torch.int32).reshape(-1)
    off = torch.searchsorted(
        ls, torch.arange(int(vocab) + 1, dtype=torch.int64, device=labels.device)
    ).to(torch.int32)
    return off, ent


def _fold_entries(values: dict[str, Any], rows: int) -> tuple:
    """``(y, j, xrow)`` (int64) of every fold entry of the ``dW`` rows ``[fl_v0, fl_v0 + rows)``, sorted by ``(y, j)``
    (``y`` the row of the block): read from the label index in index mode (``FL_OFF`` / ``FL_ENT`` as the builder
    wrote them), formed from ``FL_LAB`` in scan mode -- the same entries in the same order."""
    n, vocab, v0 = int(values["fl_n"]), int(values["fl_V"]), int(values["fl_v0"])
    mode = int(values["fl_mode"])
    device = values["FL_R"].device
    if mode == DW_FOLD_MODES["index"]:
        off = values["FL_OFF"][v0 : v0 + rows + 1].long()
        lo, hi = int(off[0]), int(off[-1])
        ent = values["FL_ENT"][2 * lo : 2 * hi].long().view(-1, 2)
        y = torch.repeat_interleave(
            torch.arange(rows, dtype=torch.int64, device=device), off[1:] - off[:-1]
        )
        return y, ent[:, 0], ent[:, 1]
    if mode != DW_FOLD_MODES["scan"]:
        raise ValueError(
            f"fl_mode must be one of {sorted(DW_FOLD_MODES.values())}, got {mode}"
        )
    lab = values["FL_LAB"].reshape(-1)[:n].long()
    keep = (lab >= 0) & (lab < vocab) & (lab >= v0) & (lab < v0 + rows)
    j = torch.nonzero(keep).reshape(-1)
    y = lab[j] - v0
    order = torch.argsort(y * max(n, 1) + j)
    y, j = y[order], j[order]
    xrow = values["FL_XMAP"].reshape(-1)[j].long() if int(values["fl_xmap"]) else j
    return y, j, xrow


def _fold_dw_label_residual(values: dict[str, Any], acc: torch.Tensor) -> None:
    """The weight-gradient label residual fold (reference), in place on the FP32 ``acc`` (``[rows, H]``, the ``dW``
    rows ``[fl_v0, fl_v0 + rows)``): per element ``(v, h)`` whose value is finite before the fold, for each row ``j``
    of ``L(v)`` in ascending loop row, ``val = fma(r_j, f32(X[xrow_j, h]), val)`` where ``r_j != 0`` and ``x != 0`` --
    each step as ``(val.double() + r.double() * x.double()).float()`` (the product of an FP32 residual of at most 16
    significant bits and a BF16 value is exact, and one rounding of the double sum to FP32 is the ``fma``'s; subnormal
    values too).  A label occurs at most once per occurrence rank, so each rank is one gather / scatter of distinct
    rows.  Non-finite values (an infinite or NaN ``X`` row of an entry already makes them so) are never folded."""
    rows = int(acc.shape[0])
    y, j, xrow = _fold_entries(values, rows)
    if y.numel() == 0:
        return
    r = values["FL_R"].reshape(-1)[j]
    x = values["FL_X"]
    finite = torch.isfinite(acc)  # the guard: once, before the chain
    first = torch.ones_like(y, dtype=torch.bool)
    first[1:] = y[1:] != y[:-1]
    start = torch.cummax(
        torch.where(first, torch.arange(y.numel(), device=y.device), 0), 0
    ).values
    rank = torch.arange(y.numel(), device=y.device) - start
    for k in range(int(rank.max()) + 1):
        at = rank == k
        yk, rk = y[at], r[at]
        xk = x.index_select(0, xrow[at]).float()
        cur = acc.index_select(0, yk)
        step = (cur.double() + rk.double()[:, None] * xk.double()).float()
        take = finite.index_select(0, yk) & (rk != 0)[:, None] & (xk != 0)
        acc.index_copy_(0, yk, torch.where(take, step, cur))


def _fold_x_rows(values: dict[str, Any], hidden: int) -> torch.Tensor:
    """The BF16 ``[rows, H]`` rows of ``X`` a fold program reads from its ``FL_X``: the 1-D contiguous storage span of
    :func:`fold_x_span` (the kernel bindings check ``FL_X`` contiguous), row ``r`` from ``r * fl_ldx`` as the kernels
    address it.  Any other ``FL_X`` (a 2-D ``X``, a strided or non-BF16 span) or a pitch below ``H`` raises."""
    x, ldx = values["FL_X"], int(values["fl_ldx"])
    if (
        x.dtype != torch.bfloat16
        or x.ndim != 1
        or not x.is_contiguous()
        or ldx < hidden
    ):
        raise ValueError(
            "a dW fold program reads FL_X as the 1-D contiguous BF16 storage span of X (row pitch fl_ldx >= H)"
        )
    span = int(x.numel())
    rows = (span - hidden) // ldx + 1 if span >= hidden else 0
    return x.as_strided((rows, hidden), (ldx, 1))


def _reference_dw_fold(values: dict[str, Any], acc: torch.Tensor) -> None:
    """The dW fold of a fold program (reference, :func:`_fold_dw_label_residual`) on ``acc``, the FP32 values of the
    vocabulary rows from ``fl_v0``, after the kernels' operand checks: ``fl_mode`` one of :data:`DW_FOLD_MODES` (no
    default), a scan over at most :data:`DW_FOLD_SCAN_MAX_ROWS` loop rows, and in index mode the label index the call
    built from these labels (:func:`label_index_reference`): a fold program bound without its operands, or before its
    label index, raises.  ``FL_X`` is the span of :func:`fold_x_span`, read at the row pitch ``fl_ldx``
    (:func:`_fold_x_rows`)."""
    mode = values.get("fl_mode")
    if mode not in DW_FOLD_MODES.values():
        raise ValueError(
            f"a dW fold program needs fl_mode in {sorted(DW_FOLD_MODES.values())}, got {mode!r}"
        )
    n = int(values["fl_n"])
    if mode == DW_FOLD_MODES["scan"] and n > DW_FOLD_SCAN_MAX_ROWS:
        raise ValueError(
            f"the dW fold scans at most {DW_FOLD_SCAN_MAX_ROWS} rows, got {n}"
        )
    if mode == DW_FOLD_MODES["index"]:
        vocab = int(values["fl_V"])
        xmap = values["FL_XMAP"][:n] if int(values["fl_xmap"]) else None
        off, ent = label_index_reference(values["FL_LAB"][:n], vocab, xmap)
        if not (
            torch.equal(values["FL_OFF"][: vocab + 1], off)
            and torch.equal(values["FL_ENT"][: ent.numel()], ent)
        ):
            raise RuntimeError(
                "the dW fold reads a label index that was not built from the call's labels"
            )
    rows_x = _fold_x_rows(values, int(acc.shape[1]))
    _fold_dw_label_residual(dict(values, FL_X=rows_x), acc)


class ReferenceEngine:
    """PyTorch implementation of every stage at the kernels' rounding boundaries.

    Each method consumes the host values a generated stage is bound to
    (:func:`stage_values`), so the chunk loop, the plans and the autograd
    Functions are exercised without a generated program.  Not
    allocation-free (a development aid).
    """

    def run(self, stage: str, values: dict[str, Any]) -> None:
        if stage == DW_LABEL_INDEX_STAGE:
            self.label_index(values)
        elif stage == DW_LABEL_FOLD_STAGE:
            self.dw_label_fold(values)
        elif _dw_fold_stage(stage):
            self.gemm_dw_cast_fold(values)
        else:
            getattr(self, stage if hasattr(self, stage) else base_stage(stage))(values)

    @staticmethod
    def _rows(values: dict[str, Any]) -> tuple[int, int]:
        return int(values["row0"]), int(values["rows_c"])

    @staticmethod
    def _valid(values: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        row0, rows_c = ReferenceEngine._rows(values)
        labels = values["labels"][row0 : row0 + rows_c].long()
        return labels, labels >= 0

    @staticmethod
    def _temperature(values: dict[str, Any], rows: int) -> Optional[torch.Tensor]:
        """The chunk's ``[rows, 1]`` FP32 temperatures ``temperature[row0 + r]`` (``None`` without a temperature): every
        division below is tensor by tensor (one correctly rounded FP32 division per element, never a multiply by a
        reciprocal)."""
        tau = values.get("temperature")
        if tau is None:
            return None
        row0 = int(values["row0"])
        return tau[row0 : row0 + rows, None]

    @staticmethod
    def gemm_logits(values: dict[str, Any], stats: bool = True) -> None:
        rows = int(values["M"])
        z = values["C"][:rows]
        torch.mm(
            values["A"], values["B"].t(), out=z
        )  # BF16 result of an FP32 accumulation
        if stats:
            tiles = int(values["num_tiles"])
            zf = z.float()
            tau = ReferenceEngine._temperature(values, rows)
            if tau is not None:
                zf = zf / tau  # q = RN(f32(z) / tau_t)
            zf = zf.view(rows, tiles, -1)
            pmax = zf.amax(-1)
            psum = torch.exp(zf - pmax[..., None]).sum(-1)
            out = values["STATS_OUT"][:rows]
            out[..., 0] = pmax
            out[..., 1] = psum

    @staticmethod
    def gemm_logits_nostats(values: dict[str, Any]) -> None:
        ReferenceEngine.gemm_logits(values, stats=False)

    @staticmethod
    def row_finalize(values: dict[str, Any]) -> None:
        row0, rows_c = ReferenceEngine._rows(values)
        stop = row0 + rows_c
        stats = values["stats"][:rows_c]
        pmax, psum = stats[..., 0], stats[..., 1]
        m = pmax.amax(-1)
        lse = m + torch.log((psum * torch.exp(pmax - m[:, None])).sum(-1))
        labels, valid = ReferenceEngine._valid(values)
        index = torch.where(valid, labels, torch.zeros_like(labels)).clamp_max(
            int(values["V"]) - 1
        )
        zy = values["z"][:rows_c].gather(1, index[:, None]).squeeze(1).float()
        tau = ReferenceEngine._temperature(values, rows_c)
        if tau is not None:
            # zq = RN(z_y / tau_t), the statistics' q at the label column
            zy = zy / tau[:, 0]
        zero = torch.zeros_like(lse)
        logp = torch.where(valid, zy - lse, zero)
        values["lse"][row0:stop] = lse
        values["logp"][row0:stop] = logp
        mode = int(values["mode"])
        d, term = zero, zero
        if mode == MODE_CE:
            d = torch.where(
                valid, torch.full_like(lse, -1.0 / float(values["loss_div"])), zero
            )
            term = logp
        elif mode == MODE_POLICY:
            ratio = torch.exp(logp - values["infer_logp"][row0:stop])
            w = values["loss_weights"][row0:stop]
            d = torch.where(valid & (ratio <= RATIO_CLIP), -w * ratio, zero)
            term = torch.where(valid, w * torch.clamp_max(ratio, RATIO_CLIP), zero)
        elif mode == MODE_EXTERNAL:
            d = torch.where(valid, values["d_in"][row0:stop], zero)
        values["d"][:rows_c] = d
        values["term"][:rows_c] = term

    @staticmethod
    def loss_reduce(values: dict[str, Any]) -> None:
        rows_c = int(values["rows_c"])
        term = values["term"][:rows_c]
        # The kernel's FP32 order, every add rounded to nearest: in each block of 4096 rows thread ``i`` sums its 16
        # terms ``i + 256 j`` (``+0`` past ``rows_c``) by a pairwise tree (``j`` and ``j + 8``, then ``j + 4``, ...)
        # and adds the blocks' sums in block order from ``+0``; then the xor butterfly of each warp's 32 lanes and the
        # one of the 8 warp sums (whose lanes 8 to 31 hold ``+0``).
        lanes = torch.zeros(256, dtype=torch.float32, device=term.device)
        for start in range(0, rows_c, 4096):
            block = torch.zeros(4096, dtype=torch.float32, device=term.device)
            part = term[start : start + 4096]
            block[: part.numel()] = part
            leaves = block.view(16, 256)
            for width in (8, 4, 2, 1):
                leaves = leaves[:width] + leaves[width : 2 * width]
            lanes = lanes + leaves[0]
        xor = torch.arange(32, device=term.device)
        warps = lanes.view(8, 32)
        for k in (16, 8, 4, 2, 1):
            warps = warps + warps[:, xor ^ k]
        sums = torch.cat((warps[:, 0], warps.new_zeros(24)))
        for k in (16, 8, 4, 2, 1):
            sums = sums + sums[xor ^ k]
        total = sums[0]
        # The chunk sums' binary counter ``loss_acc`` (FP32 [32]: word ``j`` the sum of ``2^j`` chunks, word 31 the
        # count ``k`` of chunks summed, 0 on the first chunk): the sum is added to the words of the low run of set bits
        # of ``k`` in ascending order and stored at the first clear bit, or on the last chunk to the words of every set
        # bit and stored in word 0; word 31 becomes ``k + 1``.
        acc = values["loss_acc"]
        last = int(values["last_chunk"])
        k = 0 if int(values["first_chunk"]) else int(acc[31])
        top, j = 0, 0
        while k >> j:
            if (k >> j) & 1:
                total = acc[j] + total
                top = j + 1
            elif not last:
                break
            j += 1
        acc[0 if last else top] = total
        acc[31] = k + 1
        if last:
            if int(values["mode"]) == MODE_CE:
                div = torch.tensor(
                    float(values["loss_div"]), dtype=torch.float32, device=total.device
                )
                total = total / div  # one FP32 division
            # ``0 - total`` as the kernel forms it (``+0`` for a zero sum of either sign; a unary minus would give ``-0``)
            values["loss_out"].copy_(torch.zeros_like(total).sub_(total))

    @staticmethod
    def row_grad(values: dict[str, Any]) -> None:
        row0, rows_c = ReferenceEngine._rows(values)
        z = values["z"][:rows_c]
        labels, valid = ReferenceEngine._valid(values)
        lse = values["lse"][row0 : row0 + rows_c]
        d_off = int(values["d_off"])
        d = values["d"][d_off : d_off + rows_c]
        zf = z.float()
        tau = ReferenceEngine._temperature(values, rows_c)
        if tau is not None:
            d = d / tau[:, 0]  # dt = RN(d_t / tau_t)
            zf = zf / tau  # q = RN(f32(z) / tau_t)
        d = torch.where(valid, d, torch.zeros_like(lse))
        p = torch.exp(zf - lse[:, None])
        index = torch.where(valid, labels, torch.zeros_like(labels)).clamp_max(
            int(values["V"]) - 1
        )
        onehot = torch.zeros_like(p)
        onehot.scatter_(1, index[:, None], 1.0)
        dz = d[:, None] * (onehot - p)
        dz[~valid] = 0.0
        _store_label_residual(values, dz, index, labels, valid)
        z.copy_(dz)  # the BF16 dlogits boundary

    @staticmethod
    def gemm_dx(values: dict[str, Any]) -> None:
        values["C"].copy_(_mm_fp32(values["A"], values["B"]))

    gemm_dx_s = gemm_dx  # the reference path never slices K (one product per chunk)

    @staticmethod
    def dx_reduce(values: dict[str, Any]) -> None:
        _dx_reduce(values)

    @staticmethod
    def slab_sum(values: dict[str, Any]) -> None:
        # the fused dX finalize's slab reduction: the same fixed-order FP32 adds as ``dx_reduce`` (none with
        # ``n_slabs`` 0), then the fold of the rows' FP32 label residuals
        dx, ws = values["dx"], values["ws"]
        for slab in range(int(values["n_slabs"])):
            dx.add_(ws[slab, : dx.shape[0]])
        _fold_label_residual(values, dx)

    @staticmethod
    def scale_cast_scatter_bf16(values: dict[str, Any]) -> None:
        # ``out[idx] = bf16(g * acc)``, exact zeros elsewhere (``idx_lo`` is the int32 view of the int64 index)
        idx = values["idx_lo"].view(torch.int64)
        out = values["out"]
        out.zero_()
        if idx.numel():
            out.index_copy_(0, idx, (values["acc"] * values["g"]).to(out.dtype))

    @staticmethod
    def gemm_dw_acc(values: dict[str, Any]) -> None:
        product = _mm_fp32(values["A"].t(), values["B"])
        if int(values["first_chunk"]):
            values["C"].copy_(product)
        else:
            values["C"].add_(product)

    @staticmethod
    def gemm_dw_cast_bf16(values: dict[str, Any]) -> None:
        product = _mm_fp32(values["A"].t(), values["B"])
        acc = (
            product if int(values["first_chunk"]) else values["WS"] + product
        )  # the FP32 accumulate of gemm_dw_acc (one RN add per element), WS never written
        values["C"].copy_(
            acc * values["STATS_OUT"]
        )  # scale_cast's FP32 multiply, one rounding at the copy

    gemm_dw_cast_f32 = gemm_dw_cast_bf16

    @staticmethod
    def gemm_dw_cast_fold(values: dict[str, Any]) -> None:
        # the ``_fold`` forms (:data:`DW_FOLD_STAGES`): the fused cast's FP32 value, the fold of the call's label
        # residuals into it (:func:`_reference_dw_fold`, over the vocabulary rows from ``fl_v0``), then the scale
        product = _mm_fp32(values["A"].t(), values["B"])
        acc = product if int(values["first_chunk"]) else values["WS"] + product
        _reference_dw_fold(values, acc)
        values["C"].copy_(acc * values["STATS_OUT"])

    @staticmethod
    def label_index(values: dict[str, Any]) -> None:
        # the call's label index (:func:`label_index_reference`): every offset, the entries of the valid rows
        n = int(values["fl_n"])
        xmap = values["FL_XMAP"][:n] if int(values["fl_xmap"]) else None
        off, ent = label_index_reference(
            values["FL_LAB"][:n], int(values["fl_V"]), xmap
        )
        values["FL_OFF"][: off.numel()].copy_(off)
        values["FL_ENT"][: ent.numel()].copy_(ent)

    @staticmethod
    def dw_label_fold(values: dict[str, Any]) -> None:
        # the in-place fold of the FP32 accumulator's rows ``[0, rows_acc)`` (vocabulary rows from ``fl_v0``), columns
        # ``[0, H)``
        acc = values["ACC"][: int(values["rows_acc"]), : int(values["H"])]
        _reference_dw_fold(values, acc)

    @staticmethod
    def scale_cast_bf16(values: dict[str, Any]) -> None:
        values["out"].copy_(values["acc"] * values["g"])  # one rounding at the copy

    scale_cast_f32 = scale_cast_bf16

    @staticmethod
    def _folded_rows(values: dict[str, Any], acc: torch.Tensor) -> torch.Tensor:
        """``acc`` (``[rows, H]``) with the fold of the rows ``[fold_lo, fold_hi)`` (the slab sum's fold, a copy;
        ``acc`` is never written)."""
        lo, hi = int(values["fold_lo"]), int(values["fold_hi"])
        if hi <= lo:
            return acc
        acc = acc.clone()
        _fold_label_residual(
            dict(
                values,
                lr=1,
                labels=values["labels"][lo:hi],
                rlab=values["rlab"][lo:hi],
            ),
            acc[lo:hi],
        )
        return acc

    @staticmethod
    def scale_cast_fold_bf16(values: dict[str, Any]) -> None:
        acc = values["acc"]
        width = int(values["row_vecs"]) * (acc.numel() // int(values["num_vecs"]))
        folded = ReferenceEngine._folded_rows(values, acc.view(-1, width))
        values["out"].copy_(
            folded.reshape(-1) * values["g"]
        )  # one rounding at the copy

    @staticmethod
    def scale_cast_scatter_fold_bf16(values: dict[str, Any]) -> None:
        ReferenceEngine.scale_cast_scatter_bf16(
            dict(values, acc=ReferenceEngine._folded_rows(values, values["acc"]))
        )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class LmHeadDetLossRunner:
    """The prepared launches of one tensor binding.

    Loss entry: ``forward()`` runs the chunk loop (three GEMMs per chunk) and
    returns ``(loss [1], logp [T])`` while filling ``dx_acc`` (FP32 ``[T, H]``)
    and ``dw_acc`` (FP32 ``[V, H]``); ``backward(grad)`` casts ``dX = bf16(g *
    dX_acc)`` into ``dx_out`` and ``dW = cast(g * dW_acc)`` into ``dw_out``
    (``g`` from the ``[1]`` FP32 ``grad_scale`` cell; ``None`` = 1); with
    ``fuse_dw_cast`` the last chunk's weight-gradient GEMM runs there instead
    and writes ``dw_out = cast(g * (dw_acc + dz_c^T @ X_c))`` from its
    epilogue (that chunk's ``dz`` stays in the workspace between the calls).
    Log-probability entry: ``forward()`` returns ``(logp, lse)``;
    ``backward()`` reads ``dlogp`` (the bound FP32 ``[T]`` tensor
    ``tensors["d_in"]``, masked to valid rows by the row kernel), recomputes
    the logits per chunk and produces ``dx_out`` / ``dw_out`` (BF16) through
    the accumulators.  No launch of the ``cake`` backend allocates or
    synchronizes; capture into a CUDA graph belongs to the caller.  Prepare a
    new runner when a shape, dtype, stride, option or tensor binding changes;
    values may change freely.

    Compacted runner (``compact_rows``): the chunk loop covers the valid rows
    of the labels as of preparation (``row_index``, ``valid_rows``); ``logp``,
    ``lse``, ``dx_acc`` and ``dx_out`` are the compact ``[T_v]`` / ``[T_v, H]``
    forms (:meth:`scatter` restores ``[T]``), ``dlogp`` stays the caller's
    ``[T]`` tensor (gathered per step).  Label values decide the compaction,
    so a runner must be re-prepared when the set of ignored rows changes.

    ``dw_stream`` is the mode of the dW side stream the launches use (:func:`dw_stream_mode`: ``"auto"`` = the
    :data:`DW_STREAM_MIN_CHUNKS` rule, ``"1"`` every multi-chunk call, ``"0"`` never; the ``dw_stream`` keyword of
    :func:`prepare_lm_head_det_loss`); it may be reassigned between steps (a CUDA graph records the mode it was captured
    under).
    """

    backend: str
    module_name: Optional[str]
    plan: Plan
    tensors: dict[str, Any] = field(repr=False)
    values: dict[Any, dict[str, Any]] = field(repr=False)
    launches: dict[Any, _Launch] = field(repr=False)
    forward_order: tuple = ()
    backward_order: tuple = ()
    device_index: int = 0
    workspace: Optional[torch.Tensor] = field(default=None, repr=False)
    layout: dict = field(default_factory=dict, repr=False)
    memory: dict = field(default_factory=dict, repr=False)
    engine: Optional[ReferenceEngine] = field(default=None, repr=False)
    dw_stream: str = "auto"
    _tma_prepared: bool = False
    # built only to template a remembered binding (``prepare_lm_head_det_loss(_template_only=True)``; on a hidden
    # valid-row count's chunk-0 buffers, ``_chunk_views=...``, which hold the count's chunk 0): it never launches
    _template_only: bool = False

    @property
    def problem(self) -> Problem:
        return self.plan.problem

    @property
    def loss(self) -> torch.Tensor:
        return self.tensors["loss"]

    @property
    def logp(self) -> torch.Tensor:
        return self.tensors["logp"]

    @property
    def lse(self) -> torch.Tensor:
        return self.tensors["lse"]

    @property
    def dx_acc(self) -> Optional[torch.Tensor]:
        return self.tensors.get("dx_acc")

    @property
    def dw_acc(self) -> Optional[torch.Tensor]:
        return self.tensors.get("dw_acc")

    @property
    def dx_out(self) -> Optional[torch.Tensor]:
        return self.tensors.get("dx_out")

    @property
    def dw_out(self) -> Optional[torch.Tensor]:
        return self.tensors.get("dw_out")

    @property
    def dlogp(self) -> Optional[torch.Tensor]:
        return self.tensors.get("d_in_full", self.tensors.get("d_in"))

    @property
    def row_index(self) -> Optional[torch.Tensor]:
        """Int64 ``[T_v]`` index of the valid rows the compacted chunk loop processes (``None`` when uncompacted)."""
        return self.tensors.get("row_index")

    @property
    def valid_rows(self) -> int:
        return self.plan.rows

    def scatter(self, rows: torch.Tensor) -> torch.Tensor:
        """A compact ``[T_v, ...]`` result (``logp``, ``lse``, ``dx_acc``, ``dx_out``) as the caller's ``[T, ...]`` tensor
        with exact zeros on the ignored rows (the tensor itself when the runner is not compacted)."""
        return scatter_rows(rows, self.row_index, self.problem.num_rows)

    @property
    def stages(self) -> tuple[str, ...]:
        return self.plan.stages

    def prepare_tma(self) -> None:
        """Encode the descriptors of pointer-ABI stages once (idempotent)."""
        if self._tma_prepared or self.backend != "cake":
            return
        with _ffi_stream_context(self.device_index):
            for launch in self.launches.values():
                if launch.prepare is not None:
                    launch.prepare(*launch.arguments)
        self._tma_prepared = True

    def _run(self, keys: tuple) -> None:
        if self._template_only:
            raise RuntimeError(
                "this runner only templates a remembered binding; it never launches"
            )
        if self.backend == "cake":
            self.prepare_tma()

            def run_key(key) -> None:
                host = HOST_STAGES.get(key[0])
                if host is not None:
                    host(self.values[key])
                else:
                    self.launches[key]()

            _run_keys(self.plan, self.device_index, keys, run_key, self.dw_stream)
        else:
            for key in keys:
                host = HOST_STAGES.get(key[0])
                if host is not None:
                    host(self.values[key])
                else:
                    self.engine.run(key[0], self.values[key])

    def forward(self):
        """Loss entry: ``(loss [1], logp [T])``; log-probability entry: ``(logp, lse)``."""
        t = self.tensors
        self._run(self.forward_order)
        return (
            (t["loss"], t["logp"])
            if self.problem.entry == "loss"
            else (t["logp"], t["lse"])
        )

    def backward(self, grad: Optional[torch.Tensor] = None):
        """``(dx_out, dw_out)`` (``None`` for a frozen input).

        Loss entry: ``grad`` is the incoming scalar gradient (``None`` = 1);
        the saved accumulators are read, never written.  Log-probability
        entry: the caller has written ``dlogp`` into the bound ``dlogp``
        tensor; ``grad`` must be ``None`` (the cast scale is 1).
        """
        t = self.tensors
        if (
            self.plan.dx_cast
            and self.plan.need_dx
            and self.plan.compact
            and cast_fold_rows(self.plan)[1] > 0
        ):
            raise RuntimeError(
                "this runner leaves label residuals to the compact dX cast: finalize dx_acc with finalize_dx"
            )
        if self.problem.entry == "logprob":
            if grad is not None:
                raise ValueError(
                    "the log-probability runner takes its gradient from the bound dlogp tensor"
                )
            # the cast scale of this entry is the constant 1 (``unit_scale``, outside the workspace)
        elif grad is None:
            t["grad_scale"].fill_(1.0)
        else:
            t["grad_scale"].copy_(grad.reshape(1).to(torch.float32))
        self._run(self.backward_order)
        dx = (
            t.get("dx_out") if self.plan.dx_cast else t.get("dx_acc")
        )  # dx_cast=False: the caller finalizes the accumulator
        return dx, t.get("dw_out")

    def step(self, grad: Optional[torch.Tensor] = None):
        self.forward()
        return self.backward(grad)

    __call__ = step


class _TemperatureRunner(LmHeadDetLossRunner):
    """A prepared runner of a plan with the temperature forms (:attr:`Plan.temperature`): its chunk loop takes the
    side-stream placement of the temperature forms (:func:`_run_keys_temperature`)."""

    def _run(self, keys: tuple) -> None:
        if self.backend != "cake" or self._template_only:
            super()._run(keys)
            return
        self.prepare_tma()

        def run_key(key) -> None:
            host = HOST_STAGES.get(key[0])
            if host is not None:
                host(self.values[key])
            else:
                self.launches[key]()

        _run_keys_temperature(
            self.plan, self.device_index, keys, run_key, self.dw_stream
        )


class _KeptLossRunner(LmHeadDetLossRunner):
    """The prepared runner of a kept-logits plan (:class:`_KeptPlan`): its kept views are bound per call, so only the
    kept-logits entry points launch it (through :class:`_KeptBinding`)."""

    def forward(self):
        raise NotImplementedError(_KEPT_RUNNER)

    def backward(self, grad: Optional[torch.Tensor] = None):
        raise NotImplementedError(_KEPT_RUNNER)


_KEPT_RUNNER = (
    "a kept-logits plan (logprob_keep) binds its kept views per call: launch it through the eager entry points "
    "(forward_logprob_keep / backward_logprob_keep / cake_lm_head_det_train_logprob_keep)"
)


def _check_output(t: Optional[torch.Tensor], name: str, shape: tuple, dtype) -> None:
    if t is None:
        return
    if tuple(t.shape) != tuple(shape) or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"{name} must be a contiguous {dtype} tensor of shape {tuple(shape)}"
        )


def _prepare_x(
    X: torch.Tensor, problem: Problem, compact: bool = False
) -> torch.Tensor:
    return (
        X.contiguous() if (problem.x_copy and not compact) else X
    )  # the per-chunk gather yields contiguous rows


def _prepare_labels(
    labels: torch.Tensor, geometry: Geometry, row_index: Optional[torch.Tensor] = None
) -> torch.Tensor:
    labels = (
        labels.contiguous() if row_index is None else labels.index_select(0, row_index)
    )
    if geometry.labels_dtype != labels.dtype:
        labels = labels.to(
            geometry.labels_dtype
        )  # one O(T) cast per call when the kernels read int32
    return labels


def _bind_all(
    record, module_name, keys, values, device, geometry: Geometry
) -> dict[Any, _Launch]:
    num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    launches: dict[Any, _Launch] = {}
    for key in keys:
        stage = key[0]
        if (
            stage in HOST_STAGES
        ):  # host-side step (slab reduction, row gather), no kernel
            continue
        physical = record[stage]
        cluster = physical.get("launch", {}).get("cluster") or (1, 1, 1)
        cluster_ctas = int(math.prod(int(c) for c in cluster))
        declared = geometry.cluster_ctas_of(stage)
        if declared is not None and declared != cluster_ctas:
            raise ValueError(
                f"stage {stage!r}: the record's geometry declares {declared}-CTA clusters, its module launches {tuple(cluster)}"
            )
        grid = grid_dims(
            physical.get("grid", ["rows_c", 1, 1]),
            values[key],
            num_sms,
        )
        if cluster_ctas > 1 and any(g % c for g, c in zip(grid, cluster, strict=True)):
            raise ValueError(
                f"stage {stage!r}: grid {grid} is not a multiple of the cluster shape {tuple(cluster)} baked into the module"
            )
        launches[key] = bind_stage(module_name, stage, values[key], grid)
    return launches


# Per-call scalar arguments of an eager stage (:func:`_eager_launch`): a remembered form slots them like its tensors, so
# their values do not key the form.  The scatter fold program's rows ``[fold_lo, fold_hi)`` are compact rows of the call
# (:func:`cast_fold_rows`) and follow its valid-row count; the grid and the other arguments do not read them.  A call
# that folds no row launches the scatter without a fold operand.
EAGER_CALL_SCALARS: dict[str, tuple[str, ...]] = {
    DX_FINALIZE_FOLD_STAGE: ("fold_lo", "fold_hi"),
}
# The stand-in host values every eager launch of the output boundary starts from (:func:`scale_cast`,
# :func:`scale_cast_scatter`, :func:`dw_cast`): no common tensor and every common scalar 0, built once; a call copies it
# and sets its stage's values over it.
_EAGER_BASE: dict[str, Any] = {
    **dict.fromkeys(COMMON_TENSORS),
    **dict.fromkeys(COMMON_SCALARS, 0),
}
# The head of a form an eager caller keys itself (:func:`_eager_launch` ``form``): ``(_EAGER_FORMED, module, stage,
# device index, *the host values its stage varies)``; the caller fixes every other host value of the stage, so the
# tuple names the form :func:`_eager_form` would, without a pass over every value or a sort.  Never equal to a form of
# :func:`_eager_form`.
_EAGER_FORMED = "formed"


def _eager_form(module_name: str, stage: str, device, values: dict[str, Any]) -> tuple:
    """The form an eager launch is remembered under (:func:`_eager_launch`): the module, the stage, the device and every
    host value that is neither a tensor nor a per-call scalar (:data:`EAGER_CALL_SCALARS`), which fix the grid and the
    other scalar arguments."""
    call = EAGER_CALL_SCALARS.get(stage, ())
    keyed = []
    for name, value in values.items():
        if isinstance(value, torch.Tensor):
            keyed.append((name, True, None))
        else:
            keyed.append((name, False, None if name in call else value))
    keyed.sort()
    return (module_name, stage, str(device), tuple(keyed))


def _eager_template(launch: _Launch) -> _Launch:
    """The remembered form of a freshly bound eager launch: its tensor arguments and its per-call scalars
    (:data:`EAGER_CALL_SCALARS`) are slots that each call fills (:meth:`_Launch.arguments_for`); it holds no tensor."""
    call = EAGER_CALL_SCALARS.get(launch.stage)
    if call is not None:
        plan = MODULES[launch.module][launch.stage]["arg_plan"]
        launch = replace(
            launch,
            slots=launch.slots
            + tuple(
                (index, name)
                for index, (kind, name) in enumerate(plan)
                if kind != "grid" and name in call
            ),
        )
    return launch.templated()


def _eager_launch(
    record,
    module_name: str,
    stage: str,
    values: dict[str, Any],
    device,
    geometry,
    form: Optional[tuple] = None,
) -> tuple[_Launch, list]:
    """``(launch, arguments)`` of one eager stage of the output boundary (:func:`scale_cast`, :func:`scale_cast_scatter`,
    :func:`dw_cast`).  Bound by :func:`_bind_all`; while :data:`BINDING_CACHE` is enabled the templated launch is
    remembered there per form (:func:`_eager_form`) -- the record, the stage, the device and every host value that is
    neither a tensor nor a per-call scalar, which fix the grid and the other scalar arguments -- and a later call of the
    same form slots its tensors and per-call scalars into it (:func:`_eager_template`): the same entry, grid and
    arguments as a fresh binding.  ``form``: the caller's own key of the call's form (:data:`_EAGER_FORMED`), used
    instead of :func:`_eager_form`."""
    key = (stage, "eager")
    cache = BINDING_CACHE
    if not cache.enabled:
        launch = _bind_all(
            record, module_name, (key,), {key: values}, device, geometry
        )[key]
        return launch, list(launch.arguments)
    if form is None:
        form = _eager_form(module_name, stage, device, values)
    launch = cache.eager_lookup(form, record)
    if launch is None:
        launch = _bind_all(
            record, module_name, (key,), {key: values}, device, geometry
        )[key]
        cache.eager_remember(form, record, _eager_template(launch))
        return launch, list(launch.arguments)
    return launch, launch.arguments_for(values)


def prepare_lm_head_det_loss(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str = "ce",
    loss_div=None,
    infer_logp: Optional[torch.Tensor] = None,
    loss_weights: Optional[torch.Tensor] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    need_dx: bool = True,
    need_dw: bool = True,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    entry: str = "loss",
    dlogp: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    dx_acc: Optional[torch.Tensor] = None,
    dw_acc: Optional[torch.Tensor] = None,
    dx_out: Optional[torch.Tensor] = None,
    dw_out: Optional[torch.Tensor] = None,
    logp: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    backend: str = "cake",
    compact_rows=False,
    fuse_dw_cast: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    dx_finalize: Optional[bool] = None,
    dx_cast: bool = True,
    dw_stream: Optional[Union[bool, str]] = None,
    logprob_dz: Optional[bool] = None,
    logprob_lbl: Optional[bool] = None,
    logprob_keep: bool = False,
    dcnt: Optional[torch.Tensor] = None,
    dx_slices_cap: Optional[int] = None,
    cast_fold: bool = False,
    _template_only: bool = False,
    _chunk_views: Optional["_HiddenCount"] = None,
    _a_extent: bool = False,
) -> LmHeadDetLossRunner:
    """Validate one binding and prepare its launches.

    Missing outputs, accumulators and the workspace are allocated here (the
    only allocations of the ``cake`` backend).  Pass ``workspace_buffer`` of
    :func:`lm_head_det_loss_workspace_size` bytes to reuse storage across steps.
    For the log-probability entry ``dlogp`` is the FP32 ``[T]`` tensor the
    backward reads (allocated here when absent) and ``lse`` the statistic the
    forward writes / the backward reads.  ``T == 0`` is rejected here (the
    eager entry points return zeros for it without a runner).
    ``backend="reference"`` builds the same runner over PyTorch operators.

    ``compact_rows=True`` compacts the chunk loop to the valid rows of
    ``labels`` (:func:`valid_row_index`; an int64 index tensor is accepted in
    place of ``True``): ``lse`` / ``logp`` / ``dx_acc`` / ``dx_out`` are then
    bound or allocated as compact ``[T_v]`` / ``[T_v, H]`` tensors, the row
    operands are gathered per step and every row ignored is rejected (the
    eager entry points return zeros for it).

    ``fuse_dw_cast`` (default :func:`fuse_dw_cast_default`): the last chunk's
    weight-gradient GEMM runs in ``backward()`` with the scale + cast fused
    (``dw_acc`` is then the FP32 sum of the chunks before it and absent for a
    one-chunk plan); the chunk buffer must not be overwritten between
    ``forward()`` and ``backward()``.

    The registered program of the ``(H, V)`` geometry is selected
    (:func:`record_for`) and each chunk's GEMM instance variants follow the
    per-chunk rules of its architecture (:func:`chunk_variants`);
    ``gemm_tuning`` (default :func:`gemm_tuning_default`) pins knobs
    explicitly, e.g. ``{"logits": {"group_m": 16}}``.

    ``dx_finalize`` (default :func:`dx_finalize_default`): a K-sliced dX GEMM's
    slabs are added into ``dx_acc`` by the ``slab_sum`` kernel instead of the
    host's ``add_`` chain (bitwise the same accumulator).  ``dx_cast=False``
    leaves the flat ``dX`` cast out of ``backward()``, which then returns
    ``dx_acc`` for the caller to finalize (:func:`finalize_dx`: the fused dX
    finalize of a compacted :func:`backward_logprob`); ``dx_out`` is then
    neither bound nor allocated.

    ``dw_stream`` (default ``None`` = ``"auto"``, :func:`dw_stream_mode`): the
    dW side stream of the runner's launches -- ``None`` / ``"auto"`` for plans
    of :data:`DW_STREAM_MIN_CHUNKS` chunks or more, ``True`` for every
    multi-chunk plan, ``False`` never (bitwise the same outputs; the runner's
    ``dw_stream`` attribute holds the mode).

    ``logprob_dz`` / ``logprob_lbl`` (log-probability entry only; defaults
    :func:`logprob_dz_default` / :func:`logprob_lbl_default`): the backward's
    recompute writes ``dz`` from the ``gemm_logits_dz`` epilogue and the
    forward's logits GEMM is ``gemm_logits_lbl``, where the record registers
    them (bitwise the same outputs); ``False`` keeps ``gemm_logits_nostats`` +
    ``row_grad`` / ``gemm_logits``.  A loss-entry runner rejects ``True``.

    ``logprob_keep`` (log-probability entry, ``cake`` backend; default
    ``False``): prepare the kept-logits plan (:class:`_KeptPlan`) for the
    kept-logits entry points, which bind the kept views per call
    (:func:`forward_logprob_keep`, :func:`backward_logprob_keep`); the runner
    itself does not launch it (its ``forward`` / ``backward`` raise
    ``NotImplementedError``).

    ``dcnt`` (log-probability entry, compacted rows ordered by
    :func:`zero_dlogp_partition`): the int32 per-chunk counts of live rows; the
    plan then runs the ``_dcnt`` forms (:attr:`Plan.dcnt`) where the record
    registers every one it needs, and the forms without the count otherwise
    (every row computed).  The counted plan's ``dX_acc`` rows past a chunk's
    count are not defined: only the fused dX finalize with the partition's
    scan (:func:`finalize_dx`) reads such an accumulator.

    ``dx_slices_cap`` (loss entry; the zero-weight split of :func:`forward_loss`):
    the plan's rule-picked dX slice count per chunk stays at or below it
    (:func:`make_plan`), so the K-slice workspace never exceeds the one of the
    call without the split.

    ``_chunk_views`` (private; the call's hidden valid-row count, ``cake``
    backend): a runner built only to template a remembered binding
    (:meth:`_Binding.from_runner`) for a call that missed the binding cache --
    its logits, statistics and gather regions are views of the count's chunk-0
    buffers (:data:`CHUNK_VIEW_REGIONS`) and the other regions one smaller
    allocation (:func:`_chunk_view_layout`), so preparing it beside those
    buffers allocates no second chunk buffer; it never launches.

    ``_template_only`` (private; the eager entry points, ``cake`` backend): the
    runner only templates a remembered binding (:meth:`_Binding.from_runner`),
    which launches with per-call buffers and the device's constant cells
    (:func:`_device_constants`).  It binds those cells too, rather than filling
    cells of its own, and it never launches (a runner of ``_chunk_views`` is
    one).  ``_a_extent`` (private; the log-probability entry's eager forms
    without a temperature): the plan takes the padded A extents of a small
    compacted one-chunk call (:func:`make_plan`'s ``a_extent``); a prepared
    runner keeps the chunk's rows.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if _chunk_views is not None and (backend != "cake" or workspace_buffer is not None):
        raise ValueError(
            "_chunk_views templates a cake-backend runner on its own workspace"
        )
    if _template_only and backend != "cake":
        raise ValueError("a template-only runner templates a cake-backend binding")
    template_only = _template_only or _chunk_views is not None
    if entry != "logprob" and (logprob_dz or logprob_lbl or logprob_keep):
        raise ValueError(
            "logprob_dz / logprob_lbl / logprob_keep select logits GEMM arms of the log-probability entry"
        )
    keep = bool(entry == "logprob" and logprob_keep)
    if keep and backend != "cake":
        raise ValueError("the kept logits (logprob_keep) run on the cake backend")
    device = X.device
    record = None
    module_name = None
    tuning = _resolve_gemm_tuning(gemm_tuning)
    stream_mode = dw_stream_mode(dw_stream)
    if backend == "cake":
        if not X.is_cuda:
            raise ValueError("the cake backend needs CUDA tensors")
        module_name, record = record_for(device)
        record_abi(record)
    geometry = Geometry.from_record(record)
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        objective=objective,
        loss_div=loss_div,
        infer_logp=infer_logp,
        loss_weights=loss_weights,
        chunk_size=chunk_size,
        grad_weight_dtype=grad_weight_dtype,
        entry=entry,
        geometry=geometry,
    )
    if problem.num_rows == 0:
        raise ValueError(
            "a prepared runner needs at least one row (T > 0); the eager entry points return zeros for T == 0"
        )
    given = [
        t
        for t in (
            W,
            labels,
            infer_logp,
            loss_weights,
            dlogp,
            workspace_buffer,
            dx_acc,
            dw_acc,
            dx_out,
            dw_out,
            logp,
            lse,
        )
        if t is not None
    ]
    if not all(t.device == device for t in given):
        raise ValueError("Expected all tensors on one device")
    stages = registered_stages(module_name) if record is not None else STAGE_ORDER
    num_sms = (
        int(torch.cuda.get_device_properties(device).multi_processor_count)
        if device.type == "cuda"
        else 1
    )
    row_index = None
    if isinstance(compact_rows, torch.Tensor):
        row_index = compact_rows
        if (
            row_index.dtype != torch.int64
            or row_index.ndim != 1
            or row_index.device != device
        ):
            raise ValueError(
                "compact_rows given as a tensor must be the int64 [T_v] valid-row index on X's device"
            )
    elif compact_rows:
        row_index = valid_row_index(labels)
    if row_index is not None and row_index.numel() == 0:
        raise ValueError(
            "a prepared runner needs at least one valid row (every label is ignored); the eager entry points return zeros for it"
        )
    dx_resident = (
        cluster_resident(device, geometry.dx_cluster_ctas, num_sms)
        if record is not None
        else None
    )
    plan_of = functools.partial(
        make_plan,
        problem,
        need_dx=need_dx,
        need_dw=need_dw,
        geometry=geometry,
        dx_max_slices=dx_max_slices(stages) if record is not None else 1,
        num_sms=num_sms,
        valid_rows=None if row_index is None else int(row_index.numel()),
        dx_resident=dx_resident,
        fuse_dw_cast=_resolve_fuse(fuse_dw_cast) if need_dw else False,
        arch=record["arch"] if record is not None else None,
        gemm_tuning=tuning,
        dx_finalize=bool(need_dx and _resolve_dx_finalize(dx_finalize)),
        dx_cast=bool(dx_cast),
        logprob_dz=entry == "logprob"
        and _logprob_arm(
            record, stages, LOGPROB_DZ_STAGE, _resolve_logprob_dz(logprob_dz)
        ),
        logprob_lbl=entry == "logprob"
        and _logprob_arm(
            record, stages, LOGPROB_LBL_STAGE, _resolve_logprob_lbl(logprob_lbl)
        ),
        logprob_keep=keep,
        dx_slices_cap=None if dx_slices_cap is None else int(dx_slices_cap),
        # the compact dX cast folds the label residuals of the one-slice chunks (:func:`cast_fold_rows`; a plan of
        # :func:`make_plan` has no temperature forms); the caller passes the fold operands to :func:`finalize_dx`
        # (:func:`cast_fold_operands`)
        cast_fold=bool(cast_fold and backend == "cake"),
        a_extent=bool(_a_extent and entry == "logprob"),
    )
    plan = plan_of(dcnt=dcnt is not None)
    if plan.dcnt and any(s not in stages for s in plan.stages):
        # a record without the counted TMA cast: the counted plan with the shipped cast's counted form
        plan = plan_of(dcnt=True, counted_tma_cast=False)
    if plan.dcnt and any(s not in stages for s in plan.stages):
        # a record without the counted forms: the plan without them, every row computed
        plan = plan_of(dcnt=False)
    missing = [s for s in plan.stages if s not in stages]
    if missing:
        raise NotImplementedError(
            f"the registered program {module_name!r} lacks the stages {missing} (registered: {stages})"
        )
    T, H, V, C = problem.num_rows, problem.hidden, problem.vocab, problem.chunk
    rows_loop = (
        plan.rows
    )  # rows the chunk loop processes (the valid rows when compacted)
    tma_bytes = _record_tma_bytes(record, stages) if record is not None else 0
    scratch_bytes = _record_scratch_bytes(record, stages) if record is not None else 0
    # a plan's padded A extents widen the chunk buffers (:func:`_runner_layout`)
    plan, layout = _runner_layout(
        plan,
        workspace_buffer,
        _chunk_views,
        num_rows=rows_loop,
        vocab=V,
        chunk=C,
        stats_tile=geometry.stats_tile,
        entry=entry,
        tma_workspace_bytes=tma_bytes,
        scratch_bytes=scratch_bytes,
        dx_ws_slabs=plan.dx_ws_slabs,
        hidden=H,
        compact=plan.compact,
    )
    # a template on the hidden valid-row count's chunk-0 buffers: the other regions in one smaller allocation
    carved = layout if _chunk_views is None else _chunk_view_layout(layout)
    if workspace_buffer is None:
        workspace_buffer = torch.empty(
            carved["total"], dtype=torch.uint8, device=device
        )
    flat = workspace_buffer.view(-1).view(torch.uint8)
    if flat.numel() < carved["total"]:
        raise ValueError(
            f"workspace_buffer needs {carved['total']} bytes, got {flat.numel()}"
        )

    def carve(name, dtype, shape):
        if _chunk_views is not None and name in CHUNK_VIEW_REGIONS:
            return _chunk_view(_chunk_views, name, shape)
        return _carve(flat, carved, name, dtype, shape)

    def output(given, name, shape, dtype):
        _check_output(given, name, shape, dtype)
        return (
            given
            if given is not None
            else torch.empty(shape, dtype=dtype, device=device)
        )

    t: dict[str, Any] = dict(
        X=_prepare_x(X, problem, plan.compact),
        W=W,
        labels=_prepare_labels(labels, geometry, row_index),
    )
    # the chunk buffers' rows (logits / x_c: a padded A extent's more)
    rows = layout["d"][1] // 4
    t["logits"] = carve("logits", torch.bfloat16, (max(rows, plan.dx_a_rows), V))
    t["stats"] = carve("stats", torch.float32, (rows, plan.num_tiles, 2))
    t["d"] = carve("d", torch.float32, (rows,))
    t["term"] = carve("term", torch.float32, (rows,))
    t["loss_acc"] = _loss_acc(carve("loss_acc", torch.float32, (LOSS_ACC_WORDS,)))
    t["grad_scale"] = carve("grad_scale", torch.float32, (1,))
    if template_only:
        # the device's constant cells, which the binding this runner templates binds on every call
        # (:func:`_device_constants`): building the template fills no cells of its own
        cell_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        constants = _device_constants(int(cell_index))
        t["unit_scale"] = constants["unit_scale"]
        t["f32_dummy"] = constants["f32_dummy"]
    else:
        t["unit_scale"] = torch.ones(
            (1,), dtype=torch.float32, device=device
        )  # the log-probability entry's cast scale
        t["f32_dummy"] = torch.zeros(
            (16,), dtype=torch.float32, device=device
        )  # unused ``WS`` of the unsliced GEMMs
    if plan.dx_ws_slabs:
        t["dx_ws"] = carve("dx_ws", torch.float32, (plan.dx_ws_slabs, rows, H))
    if plan.compact:
        _bind_row_index(plan, t, row_index)
        t["x_c"] = carve(
            "x_c", torch.bfloat16, (max(rows, plan.a_rows), H)
        )  # the chunk's valid X rows, gathered per chunk
    # the padded A operands: their rows past the chunk zeroed once, here (a template never launches) -- except the
    # gather buffer's when the padded index is bound (``t["row_index_a"]``): its gather writes them
    _bind_a_extents(plan, t, rows, zero=not template_only)
    # O(T) row vectors and the loss cell are separate allocations: a caller (or the autograd graph) keeping
    # ``loss`` / ``logp`` / ``lse`` alive must not pin the vocabulary workspace.
    t["lse"] = output(lse, "lse", (rows_loop,), torch.float32)
    t["logp"] = output(logp, "logp", (rows_loop,), torch.float32)
    t["loss"] = torch.empty((1,), dtype=torch.float32, device=device)
    if plan.need_dx or plan.need_dw or entry == "logprob":
        # the row-gradient producers' FP32 label residuals (``[rows]``, indexed like ``labels``; outside the
        # workspace; ``row_grad`` writes every row of its chunk; the ``rlab_zero`` step zeroes them ahead of a counted
        # ``dz`` arm of a call that computes dX, :func:`_with_rlab_zero`, and below the preparation zeroes them once
        # where an uncounted ``dz`` arm leaves rows to that, :func:`_rlab_fresh_zero`)
        # (a log-probability runner's backward keys run a producer even without a gradient)
        t["rlab"] = torch.empty((rows_loop,), dtype=torch.float32, device=device)
    # the dW fold's label index (outside the workspace; every step builds it again from the bound labels before its
    # first fold, :func:`dw_index_keys`)
    _bind_label_index(plan, t, device)
    if entry == "loss":
        if infer_logp is not None:
            if (
                plan.compact
            ):  # gathered into their compact [T_v] forms at the start of every step
                t["infer_logp_full"], t["loss_weights_full"] = infer_logp, loss_weights
                t["infer_logp"] = torch.empty(
                    (rows_loop,), dtype=torch.float32, device=device
                )
                t["loss_weights"] = torch.empty(
                    (rows_loop,), dtype=torch.float32, device=device
                )
            else:
                t["infer_logp"], t["loss_weights"] = infer_logp, loss_weights
    else:
        d_in = output(dlogp, "dlogp", (T,), torch.float32)
        if plan.compact:
            t["d_in_full"] = d_in
            t["d_in"] = torch.empty((rows_loop,), dtype=torch.float32, device=device)
        else:
            t["d_in"] = d_in
        if plan.dcnt:
            _check_output(dcnt, "dcnt", (plan.num_chunks,), torch.int32)
            t["dcnt"] = dcnt
    if plan.need_dx:
        t["dx_acc"] = output(dx_acc, "dx_acc", (rows_loop, H), torch.float32)
        if plan.dx_cast:
            t["dx_out"] = output(dx_out, "dx_out", (rows_loop, H), torch.bfloat16)
    if plan.need_dw:
        if plan.dw_acc_needed:
            t["dw_acc"] = output(dw_acc, "dw_acc", (V, H), torch.float32)
        t["dw_out"] = output(
            dw_out,
            "dw_out",
            (V, H),
            torch.float32 if _dw_cast_f32(plan.dw_cast_stage) else torch.bfloat16,
        )
    if layout.get("workspace"):
        t["workspace"] = carve("workspace", torch.uint8, (layout["workspace"][1],))
    if layout.get("tma_descriptor_workspace"):
        t["tma_descriptor_workspace"] = carve(
            "tma_descriptor_workspace",
            torch.uint8,
            (layout["tma_descriptor_workspace"][1],),
        )

    fwd = forward_keys(plan)
    bwd = _runner_backward_keys(plan, template_only)
    seq = tuple(fwd) + tuple(bwd)
    if not template_only and "rlab" in t and _rlab_fresh_zero(plan, seq):
        # one zero fill, here: every step's producers store each row a fold reads (:func:`_rlab_rows_stored`), and a
        # row an uncounted ``dz`` arm leaves (an ignored row, a label at or past ``V``) keeps this zero or an earlier
        # step's residual (the labels may change between steps), which no fold reads -- no zero step in the steps
        t["rlab"].zero_()
    # a ``dz``-arm plan also binds chunk 0's ``row_grad``: the hidden valid-row count's backward recomputes chunk 0 in
    # the device-count form, which stores ``z`` (:meth:`_Binding.from_runner`); the runner itself never launches it
    spare = (("row_grad", 0),) if plan.logprob_dz else ()
    values = {key: stage_values(key[0], t, plan, key[1]) for key in fwd + bwd + spare}
    launches: dict[Any, _Launch] = {}
    engine = None
    if backend == "cake":
        launches = _bind_all(
            record, module_name, fwd + bwd + spare, values, device, geometry
        )
    else:
        engine = ReferenceEngine()
    memory = memory_report(
        T,
        H,
        V,
        C,
        stats_tile=geometry.stats_tile,
        entry=entry,
        need_dx=plan.need_dx,
        need_dw=plan.need_dw,
        grad_weight_dtype=problem.grad_weight_dtype,
        return_logp=True,
        x_copy=problem.x_copy and not plan.compact,
        tma_workspace_bytes=tma_bytes,
        scratch_bytes=scratch_bytes,
        dx_ws_slabs=plan.dx_ws_slabs,
        valid_rows=plan.valid_rows,
        fuse_dw_cast=plan.fuse_dw_cast,
        dx_finalize=plan.dx_finalize,
    )
    if plan.logprob_keep:
        memory = kept_memory_report(memory, plan)
    if device.type == "cuda":
        device_index = int(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    else:
        device_index = 0
    return (_KeptLossRunner if plan.logprob_keep else LmHeadDetLossRunner)(
        backend=backend,
        module_name=module_name,
        plan=plan,
        tensors=t,
        values=values,
        launches=launches,
        forward_order=fwd,
        backward_order=bwd,
        device_index=device_index,
        workspace=flat,
        layout=layout,
        memory=memory,
        engine=engine,
        dw_stream=stream_mode,
        _template_only=template_only,
    )


def prepare_lm_head_det_loss_temperature(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str = "ce",
    loss_div=None,
    infer_logp: Optional[torch.Tensor] = None,
    loss_weights: Optional[torch.Tensor] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    need_dx: bool = True,
    need_dw: bool = True,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    entry: str = "loss",
    dlogp: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    dx_acc: Optional[torch.Tensor] = None,
    dw_acc: Optional[torch.Tensor] = None,
    dx_out: Optional[torch.Tensor] = None,
    dw_out: Optional[torch.Tensor] = None,
    logp: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    backend: str = "cake",
    compact_rows=False,
    fuse_dw_cast: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    dx_finalize: Optional[bool] = None,
    dx_cast: bool = True,
    dw_stream: Optional[Union[bool, str]] = None,
    logprob_dz: Optional[bool] = None,
    logprob_lbl: Optional[bool] = None,
    temperature: Optional[torch.Tensor] = None,
    dcnt: Optional[torch.Tensor] = None,
    _template_only: bool = False,
    _chunk_views: Optional["_HiddenCount"] = None,
) -> LmHeadDetLossRunner:
    """Validate one binding and prepare its launches.

    Missing outputs, accumulators and the workspace are allocated here (the
    only allocations of the ``cake`` backend).  Pass ``workspace_buffer`` of
    :func:`lm_head_det_loss_workspace_size` bytes to reuse storage across steps.
    For the log-probability entry ``dlogp`` is the FP32 ``[T]`` tensor the
    backward reads (allocated here when absent) and ``lse`` the statistic the
    forward writes / the backward reads.  ``T == 0`` is rejected here (the
    eager entry points return zeros for it without a runner).
    ``backend="reference"`` builds the same runner over PyTorch operators.

    ``compact_rows=True`` compacts the chunk loop to the valid rows of
    ``labels`` (:func:`valid_row_index`; an int64 index tensor is accepted in
    place of ``True``): ``lse`` / ``logp`` / ``dx_acc`` / ``dx_out`` are then
    bound or allocated as compact ``[T_v]`` / ``[T_v, H]`` tensors, the row
    operands are gathered per step and every row ignored is rejected (the
    eager entry points return zeros for it).

    ``fuse_dw_cast`` (default :func:`fuse_dw_cast_default`): the last chunk's
    weight-gradient GEMM runs in ``backward()`` with the scale + cast fused
    (``dw_acc`` is then the FP32 sum of the chunks before it and absent for a
    one-chunk plan); the chunk buffer must not be overwritten between
    ``forward()`` and ``backward()``.

    The registered program of the ``(H, V)`` geometry is selected
    (:func:`record_for`) and each chunk's GEMM instance variants follow the
    per-chunk rules of its architecture (:func:`chunk_variants`);
    ``gemm_tuning`` (default :func:`gemm_tuning_default`) pins knobs
    explicitly, e.g. ``{"logits": {"group_m": 16}}``.

    ``dx_finalize`` (default :func:`dx_finalize_default`): a K-sliced dX GEMM's
    slabs are added into ``dx_acc`` by the ``slab_sum`` kernel instead of the
    host's ``add_`` chain (bitwise the same accumulator).  ``dx_cast=False``
    leaves the flat ``dX`` cast out of ``backward()``, which then returns
    ``dx_acc`` for the caller to finalize (:func:`finalize_dx`: the fused dX
    finalize of a compacted :func:`backward_logprob`); ``dx_out`` is then
    neither bound nor allocated.

    ``dw_stream`` (default ``None`` = ``"auto"``, :func:`dw_stream_mode`): the
    dW side stream of the runner's launches -- ``None`` / ``"auto"`` for plans
    of :data:`DW_STREAM_MIN_CHUNKS` chunks or more, ``True`` for every
    multi-chunk plan, ``False`` never (bitwise the same outputs; the runner's
    ``dw_stream`` attribute holds the mode).

    ``logprob_dz`` / ``logprob_lbl`` (log-probability entry only; defaults
    :func:`logprob_dz_default` / :func:`logprob_lbl_default`): the backward's
    recompute writes ``dz`` from the ``gemm_logits_dz`` epilogue and the
    forward's logits GEMM is ``gemm_logits_lbl``, where the record registers
    them (bitwise the same outputs); ``False`` keeps ``gemm_logits_nostats`` +
    ``row_grad`` / ``gemm_logits``.  A loss-entry runner rejects ``True``.

    ``temperature`` (log-probability entry only; ``None`` = none): the contiguous FP32 per-row temperature of the
    chunk loop's rows -- like ``lse``, the compact ``[T_v]`` rows of the valid-row index when the runner is compacted,
    else ``[T]`` -- bound as ``tensors["temperature"]`` (new values may be written into it between steps).  Its values
    must be positive and finite; the runner does not check them (the eager entry points validate the caller's
    ``temperature``, :func:`_resolve_temperature`).  On the ``cake`` backend the plan runs the temperature forms
    (:data:`TEMPERATURE_STAGES`, both logits GEMM arms: ``logprob_dz`` / ``logprob_lbl`` must not be ``False``; a
    record without them raises ``NotImplementedError``); the reference backend reads it in the same stages.

    ``dcnt`` (log-probability entry, compacted rows ordered by :func:`zero_dlogp_partition`): the int32 per-chunk
    counts of live rows, as in :func:`prepare_lm_head_det_loss`; with a temperature the plan of
    :func:`make_plan_temperature` whose forms the record registers: the counted ``dz`` temperature form
    (:func:`zero_dlogp_temperature_dz_counted`), else the mixed plan (the uncounted ``dz`` temperature form), each
    with the counted dW forms, and the forms without the count otherwise.

    ``_chunk_views`` (private): a template runner on the hidden valid-row count's chunk-0 buffers, as in
    :func:`prepare_lm_head_det_loss`; it never launches.  ``_template_only`` (private): a template runner that binds the
    device's constant cells, as in :func:`prepare_lm_head_det_loss`.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if _chunk_views is not None and (backend != "cake" or workspace_buffer is not None):
        raise ValueError(
            "_chunk_views templates a cake-backend runner on its own workspace"
        )
    if _template_only and backend != "cake":
        raise ValueError("a template-only runner templates a cake-backend binding")
    template_only = _template_only or _chunk_views is not None
    if entry != "logprob" and (logprob_dz or logprob_lbl):
        raise ValueError(
            "logprob_dz / logprob_lbl select logits GEMM arms of the log-probability entry"
        )
    if temperature is not None and entry != "logprob":
        raise ValueError("temperature belongs to the log-probability entry")
    _check_temperature_arms(temperature is not None, logprob_lbl, logprob_dz)
    device = X.device
    record = None
    module_name = None
    tuning = _resolve_gemm_tuning(gemm_tuning)
    stream_mode = dw_stream_mode(dw_stream)
    if backend == "cake":
        if not X.is_cuda:
            raise ValueError("the cake backend needs CUDA tensors")
        module_name, record = record_for(device)
        record_abi(record)
    geometry = Geometry.from_record(record)
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        objective=objective,
        loss_div=loss_div,
        infer_logp=infer_logp,
        loss_weights=loss_weights,
        chunk_size=chunk_size,
        grad_weight_dtype=grad_weight_dtype,
        entry=entry,
        geometry=geometry,
    )
    if temperature is not None:
        problem = _with_temperature(problem)
    if problem.num_rows == 0:
        raise ValueError(
            "a prepared runner needs at least one row (T > 0); the eager entry points return zeros for T == 0"
        )
    given = [
        t
        for t in (
            W,
            labels,
            infer_logp,
            loss_weights,
            dlogp,
            workspace_buffer,
            dx_acc,
            dw_acc,
            dx_out,
            dw_out,
            logp,
            lse,
            temperature,
        )
        if t is not None
    ]
    if not all(t.device == device for t in given):
        raise ValueError("Expected all tensors on one device")
    stages = (
        (
            registered_stages_with_temperature(module_name)
            if problem.temperature
            else registered_stages(module_name)
        )
        if record is not None
        else STAGE_ORDER
    )
    num_sms = (
        int(torch.cuda.get_device_properties(device).multi_processor_count)
        if device.type == "cuda"
        else 1
    )
    row_index = None
    if isinstance(compact_rows, torch.Tensor):
        row_index = compact_rows
        if (
            row_index.dtype != torch.int64
            or row_index.ndim != 1
            or row_index.device != device
        ):
            raise ValueError(
                "compact_rows given as a tensor must be the int64 [T_v] valid-row index on X's device"
            )
    elif compact_rows:
        row_index = valid_row_index(labels)
    if row_index is not None and row_index.numel() == 0:
        raise ValueError(
            "a prepared runner needs at least one valid row (every label is ignored); the eager entry points return zeros for it"
        )
    dx_resident = (
        cluster_resident(device, geometry.dx_cluster_ctas, num_sms)
        if record is not None
        else None
    )
    plan_of = functools.partial(
        make_plan_temperature
        if problem.temperature and record is not None
        else make_plan,
        problem,
        need_dx=need_dx,
        need_dw=need_dw,
        geometry=geometry,
        dx_max_slices=dx_max_slices(stages) if record is not None else 1,
        num_sms=num_sms,
        valid_rows=None if row_index is None else int(row_index.numel()),
        dx_resident=dx_resident,
        fuse_dw_cast=_resolve_fuse(fuse_dw_cast) if need_dw else False,
        arch=record["arch"] if record is not None else None,
        gemm_tuning=tuning,
        dx_finalize=bool(need_dx and _resolve_dx_finalize(dx_finalize)),
        dx_cast=bool(dx_cast),
        logprob_dz=entry == "logprob"
        and _logprob_arm_temperature(
            record,
            stages,
            LOGPROB_DZ_STAGE,
            _resolve_logprob_dz(logprob_dz),
            temperature=problem.temperature,
        ),
        logprob_lbl=entry == "logprob"
        and _logprob_arm_temperature(
            record,
            stages,
            LOGPROB_LBL_STAGE,
            _resolve_logprob_lbl(logprob_lbl),
            temperature=problem.temperature,
        ),
    )
    # under the skip, the first plan whose stages the record registers: the counted temperature dz arm
    # (:func:`zero_dlogp_temperature_dz_counted`), then the uncounted one (the mixed plan), each with the counted TMA
    # cast, then with the shipped cast's counted form; else the plan without the counted forms, every row computed
    dz_forms: tuple[dict[str, bool], ...] = ({},)
    if problem.temperature and record is not None:
        dz_forms = tuple(
            {"counted_dz": counted}
            for counted in (
                (True, False) if zero_dlogp_temperature_dz_counted() else (False,)
            )
        )
    plan = plan_of(dcnt=dcnt is not None)
    if plan.dcnt:
        for dz_form in dz_forms:
            for cast_form in ({}, {"counted_tma_cast": False}):
                plan = plan_of(dcnt=True, **dz_form, **cast_form)
                if not plan.dcnt or all(s in stages for s in plan.stages):
                    break
            if not plan.dcnt or all(s in stages for s in plan.stages):
                break
    if plan.dcnt and any(s not in stages for s in plan.stages):
        # a record without the counted forms: the plan without them, every row computed
        plan = plan_of(dcnt=False)
    missing = [s for s in plan.stages if s not in stages]
    if missing:
        raise NotImplementedError(
            f"the registered program {module_name!r} lacks the stages {missing} (registered: {stages})"
        )
    T, H, V, C = problem.num_rows, problem.hidden, problem.vocab, problem.chunk
    rows_loop = (
        plan.rows
    )  # rows the chunk loop processes (the valid rows when compacted)
    tma_bytes = _record_tma_bytes(record, stages) if record is not None else 0
    scratch_bytes = _record_scratch_bytes(record, stages) if record is not None else 0
    # a plan's padded A extents widen the chunk buffers (:func:`_runner_layout`)
    plan, layout = _runner_layout(
        plan,
        workspace_buffer,
        _chunk_views,
        num_rows=rows_loop,
        vocab=V,
        chunk=C,
        stats_tile=geometry.stats_tile,
        entry=entry,
        tma_workspace_bytes=tma_bytes,
        scratch_bytes=scratch_bytes,
        dx_ws_slabs=plan.dx_ws_slabs,
        hidden=H,
        compact=plan.compact,
    )
    # a template on the hidden valid-row count's chunk-0 buffers: the other regions in one smaller allocation
    carved = layout if _chunk_views is None else _chunk_view_layout(layout)
    if workspace_buffer is None:
        workspace_buffer = torch.empty(
            carved["total"], dtype=torch.uint8, device=device
        )
    flat = workspace_buffer.view(-1).view(torch.uint8)
    if flat.numel() < carved["total"]:
        raise ValueError(
            f"workspace_buffer needs {carved['total']} bytes, got {flat.numel()}"
        )

    def carve(name, dtype, shape):
        if _chunk_views is not None and name in CHUNK_VIEW_REGIONS:
            return _chunk_view(_chunk_views, name, shape)
        return _carve(flat, carved, name, dtype, shape)

    def output(given, name, shape, dtype):
        _check_output(given, name, shape, dtype)
        return (
            given
            if given is not None
            else torch.empty(shape, dtype=dtype, device=device)
        )

    t: dict[str, Any] = dict(
        X=_prepare_x(X, problem, plan.compact),
        W=W,
        labels=_prepare_labels(labels, geometry, row_index),
    )
    # the chunk buffers' rows (logits / x_c: a padded A extent's more)
    rows = layout["d"][1] // 4
    t["logits"] = carve("logits", torch.bfloat16, (max(rows, plan.dx_a_rows), V))
    t["stats"] = carve("stats", torch.float32, (rows, plan.num_tiles, 2))
    t["d"] = carve("d", torch.float32, (rows,))
    t["term"] = carve("term", torch.float32, (rows,))
    t["loss_acc"] = _loss_acc(carve("loss_acc", torch.float32, (LOSS_ACC_WORDS,)))
    t["grad_scale"] = carve("grad_scale", torch.float32, (1,))
    if template_only:
        # the device's constant cells, which the binding this runner templates binds on every call
        # (:func:`_device_constants`): building the template fills no cells of its own
        cell_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        constants = _device_constants(int(cell_index))
        t["unit_scale"] = constants["unit_scale"]
        t["f32_dummy"] = constants["f32_dummy"]
    else:
        t["unit_scale"] = torch.ones(
            (1,), dtype=torch.float32, device=device
        )  # the log-probability entry's cast scale
        t["f32_dummy"] = torch.zeros(
            (16,), dtype=torch.float32, device=device
        )  # unused ``WS`` of the unsliced GEMMs
    if plan.dx_ws_slabs:
        t["dx_ws"] = carve("dx_ws", torch.float32, (plan.dx_ws_slabs, rows, H))
    if plan.compact:
        _bind_row_index(plan, t, row_index)
        t["x_c"] = carve(
            "x_c", torch.bfloat16, (max(rows, plan.a_rows), H)
        )  # the chunk's valid X rows, gathered per chunk
    # the padded A operands: their rows past the chunk zeroed once, here (a template never launches) -- except the
    # gather buffer's when the padded index is bound (``t["row_index_a"]``): its gather writes them
    _bind_a_extents(plan, t, rows, zero=not template_only)
    # O(T) row vectors and the loss cell are separate allocations: a caller (or the autograd graph) keeping
    # ``loss`` / ``logp`` / ``lse`` alive must not pin the vocabulary workspace.
    t["lse"] = output(lse, "lse", (rows_loop,), torch.float32)
    t["logp"] = output(logp, "logp", (rows_loop,), torch.float32)
    t["loss"] = torch.empty((1,), dtype=torch.float32, device=device)
    if plan.need_dx or plan.need_dw or entry == "logprob":
        # the row-gradient producers' FP32 label residuals (``[rows]``, indexed like ``labels``; outside the
        # workspace; ``row_grad`` writes every row of its chunk; the ``rlab_zero`` step zeroes them ahead of a counted
        # ``dz`` arm of a call that computes dX, :func:`_with_rlab_zero`, and below the preparation zeroes them once
        # where an uncounted ``dz`` arm leaves rows to that, :func:`_rlab_fresh_zero`)
        # (a log-probability runner's backward keys run a producer even without a gradient)
        t["rlab"] = torch.empty((rows_loop,), dtype=torch.float32, device=device)
    # the dW fold's label index (outside the workspace; every step builds it again from the bound labels before its
    # first fold, :func:`dw_index_keys`)
    _bind_label_index(plan, t, device)
    if entry == "loss":
        if infer_logp is not None:
            if (
                plan.compact
            ):  # gathered into their compact [T_v] forms at the start of every step
                t["infer_logp_full"], t["loss_weights_full"] = infer_logp, loss_weights
                t["infer_logp"] = torch.empty(
                    (rows_loop,), dtype=torch.float32, device=device
                )
                t["loss_weights"] = torch.empty(
                    (rows_loop,), dtype=torch.float32, device=device
                )
            else:
                t["infer_logp"], t["loss_weights"] = infer_logp, loss_weights
    else:
        d_in = output(dlogp, "dlogp", (T,), torch.float32)
        if plan.compact:
            t["d_in_full"] = d_in
            t["d_in"] = torch.empty((rows_loop,), dtype=torch.float32, device=device)
        else:
            t["d_in"] = d_in
        if temperature is not None:
            # the chunk loop's rows (compact when compacted), read at ``row0 + r`` like ``lse``
            _check_output(temperature, "temperature", (rows_loop,), torch.float32)
            t["temperature"] = temperature
        if plan.dcnt:
            _check_output(dcnt, "dcnt", (plan.num_chunks,), torch.int32)
            t["dcnt"] = dcnt
    if plan.need_dx:
        t["dx_acc"] = output(dx_acc, "dx_acc", (rows_loop, H), torch.float32)
        if plan.dx_cast:
            t["dx_out"] = output(dx_out, "dx_out", (rows_loop, H), torch.bfloat16)
    if plan.need_dw:
        if plan.dw_acc_needed:
            t["dw_acc"] = output(dw_acc, "dw_acc", (V, H), torch.float32)
        t["dw_out"] = output(
            dw_out,
            "dw_out",
            (V, H),
            torch.float32 if _dw_cast_f32(plan.dw_cast_stage) else torch.bfloat16,
        )
    if layout.get("workspace"):
        t["workspace"] = carve("workspace", torch.uint8, (layout["workspace"][1],))
    if layout.get("tma_descriptor_workspace"):
        t["tma_descriptor_workspace"] = carve(
            "tma_descriptor_workspace",
            torch.uint8,
            (layout["tma_descriptor_workspace"][1],),
        )

    fwd = _forward_keys_temperature(plan)
    bwd = (_recompute_keys_temperature(plan) if entry == "logprob" else ()) + cast_keys(
        plan
    )
    seq = tuple(fwd) + tuple(bwd)
    if not template_only and "rlab" in t and _rlab_fresh_zero(plan, seq):
        # one zero fill, here: every step's producers store each row a fold reads (:func:`_rlab_rows_stored`), and a
        # row an uncounted ``dz`` arm leaves (an ignored row, a label at or past ``V``) keeps this zero or an earlier
        # step's residual (the labels may change between steps), which no fold reads -- no zero step in the steps
        t["rlab"].zero_()
    # a ``dz``-arm plan also binds chunk 0's ``row_grad``: the hidden valid-row count's backward recomputes chunk 0 in
    # the device-count form, which stores ``z`` (:meth:`_Binding.from_runner`); the runner itself never launches it.  A
    # call with a temperature never recounts on the hidden path (no temperature form of ``row_grad``)
    spare = (("row_grad", 0),) if plan.logprob_dz and not problem.temperature else ()
    values_of = stage_values_temperature if problem.temperature else stage_values
    values = {key: values_of(key[0], t, plan, key[1]) for key in fwd + bwd + spare}
    launches: dict[Any, _Launch] = {}
    engine = None
    if backend == "cake":
        if problem.temperature:
            _check_temperature_operands(module_name, fwd + bwd + spare, values)
            launches = _bind_all(
                record,
                module_name,
                fwd + bwd + spare,
                values,
                device,
                _TemperatureGeometry.of(geometry),
            )
        else:
            launches = _bind_all(
                record, module_name, fwd + bwd + spare, values, device, geometry
            )
    else:
        engine = ReferenceEngine()
    memory = memory_report_temperature(
        T,
        H,
        V,
        C,
        stats_tile=geometry.stats_tile,
        entry=entry,
        need_dx=plan.need_dx,
        need_dw=plan.need_dw,
        grad_weight_dtype=problem.grad_weight_dtype,
        return_logp=True,
        x_copy=problem.x_copy and not plan.compact,
        tma_workspace_bytes=tma_bytes,
        scratch_bytes=scratch_bytes,
        dx_ws_slabs=plan.dx_ws_slabs,
        valid_rows=plan.valid_rows,
        fuse_dw_cast=plan.fuse_dw_cast,
        dx_finalize=plan.dx_finalize,
        temperature=problem.temperature,
    )
    if device.type == "cuda":
        device_index = int(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    else:
        device_index = 0
    runner = _TemperatureRunner if plan.temperature else LmHeadDetLossRunner
    return runner(
        backend=backend,
        module_name=module_name,
        plan=plan,
        tensors=t,
        values=values,
        launches=launches,
        forward_order=fwd,
        backward_order=bwd,
        device_index=device_index,
        workspace=flat,
        layout=layout,
        memory=memory,
        engine=engine,
        dw_stream=stream_mode,
        _template_only=template_only,
    )


# ---------------------------------------------------------------------------
# Binding cache of the eager entry points (cake backend)
# ---------------------------------------------------------------------------

BINDING_CACHE_DEFAULT_CAPACITY = 64  # bindings :data:`BINDING_CACHE` keeps by default (:meth:`BindingCache.configure`)


def _meta(t: Optional[torch.Tensor]):
    return (
        None
        if t is None
        else (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
    )


def _layout(t: Optional[torch.Tensor]):
    """``(shape, stride, dtype)``: the key of a per-step operand whose address no plan reads (the remembered launches
    re-bind it on every call)."""
    return None if t is None else (tuple(t.shape), tuple(t.stride()), t.dtype)


def forward_binding_key(
    X,
    W,
    labels,
    *,
    objective,
    loss_div,
    infer_logp,
    loss_weights,
    chunk_size,
    need_dx,
    need_dw,
    grad_weight_dtype,
    entry,
    valid_rows=None,
    fuse_dw_cast=False,
    gemm_tuning=None,
    dx_finalize=False,
    hidden_count=False,
    logprob_lbl=False,
) -> tuple:
    """Cache key of a forward binding: ``(data_ptr, shape, stride, dtype)`` of every
    input plus every option that shapes the argument plans; ``valid_rows`` is the
    compacted row count (a label-dependent fact of the plan; ``None`` = uncompacted);
    ``fuse_dw_cast`` the resolved weight-gradient form; ``gemm_tuning`` the explicit
    GEMM knobs (``None`` = none, :func:`gemm_tuning_default`);
    ``dx_finalize`` the resolved dX finalize form (the slab reduction's launches differ);
    ``hidden_count`` whether chunk 0's gather and logits GEMM ran before the plan
    (the remembered sequence starts at chunk 0's row kernels); ``logprob_lbl``
    the resolved log-probability forward's logits form (:func:`logprob_lbl_default`)."""
    return (
        "fwd",
        entry,
        _meta(X),
        _meta(W),
        _meta(labels),
        _meta(infer_logp),
        _meta(loss_weights),
        objective,
        None if loss_div is None else float(loss_div),
        int(chunk_size),
        bool(need_dx),
        bool(need_dw),
        grad_weight_dtype,
        None if valid_rows is None else int(valid_rows),
        bool(fuse_dw_cast),
        _tuning_key(_resolve_gemm_tuning(gemm_tuning)),
        bool(dx_finalize),
        bool(hidden_count),
        bool(logprob_lbl),
    )


def logprob_backward_binding_key(
    X,
    W,
    labels,
    lse,
    dlogp,
    *,
    chunk_size,
    need_dx,
    need_dw,
    valid_rows=None,
    fuse_dw_cast=False,
    gemm_tuning=None,
    dx_finalize=False,
    hidden_count=False,
    logprob_dz=False,
    zero_dlogp=False,
    cast_fold=False,
) -> tuple:
    """Cache key of a log-probability backward binding (as :func:`forward_binding_key`); ``logprob_dz`` the resolved
    recompute form (:func:`logprob_dz_default`), ``zero_dlogp`` whether the call is eligible for the zero-gradient row
    skip (:func:`_zero_dlogp_skip`; the remembered plan tells whether it runs its counted forms, so a remembered
    binding replays the plan the call took), ``cast_fold`` whether the compact dX cast folds the label residuals of
    the plan's one-slice chunks (:attr:`Plan.cast_fold`, :func:`cast_fold_rows`).  ``lse`` and ``dlogp`` are keyed by
    layout alone (:func:`_layout`): the forward's statistic and the incoming gradient are fresh tensors on every step,
    so their addresses would make every step whose allocations moved a miss (a new runner, its allocations and
    validation), while the remembered launches re-bind both per call.  The kept form
    (:func:`backward_logprob_keep`) appends ``"keep"``: its key ends with it."""
    return (
        "bwd",
        "logprob",
        _meta(X),
        _meta(W),
        _meta(labels),
        _layout(lse),
        _layout(dlogp),
        int(chunk_size),
        bool(need_dx),
        bool(need_dw),
        None if valid_rows is None else int(valid_rows),
        bool(fuse_dw_cast),
        _tuning_key(_resolve_gemm_tuning(gemm_tuning)),
        bool(dx_finalize),
        bool(hidden_count),
        bool(logprob_dz),
        bool(zero_dlogp),
        bool(cast_fold),
    )


def temperature_binding_key(key: tuple) -> tuple:
    """The binding key of a call with a temperature: its :func:`forward_binding_key` /
    :func:`logprob_backward_binding_key` plus the flag (the temperature forms) -- never the temperature tensor's
    address or values: every tensor of a remembered launch, the temperature included, is slotted per call."""
    return key + ("temperature",)


def _kept_views(plan: Plan, chunk_buffer: torch.Tensor, device) -> tuple:
    """The kept logits of a kept-logits forward (:class:`_KeptPlan`): one BF16 ``[rows_c, V]`` view per chunk --
    chunk 0's rows of the call's chunk buffer (also the hidden valid-row count's prologue buffer, which chunk 0's
    device-count GEMM already filled), the later chunks' rows of one fresh ``[rows - rows_0, V]`` allocation."""
    V = plan.problem.vocab
    _, rows_first = plan.chunks[0]
    views = [chunk_buffer[:rows_first]]
    rest_rows = plan.rows - rows_first
    if rest_rows > 0:
        rest = torch.empty((rest_rows, V), dtype=torch.bfloat16, device=device)
        for row0, rows_c in plan.chunks[1:]:
            start = row0 - rows_first
            views.append(rest[start : start + rows_c])
    return tuple(views)


# the attribute :func:`backward_logprob_keep` sets on kept views it consumed (``row_grad`` overwrote them with ``dz``)
_KEPT_SPENT = "_cake_lm_head_kept_logits_spent"


def check_kept_logits(plan: Plan, logits) -> tuple:
    """The forward's kept logits as a backward of ``plan`` binds them: one BF16 contiguous ``[rows_c, V]`` CUDA view per
    chunk of the plan, on the plan's rows, not yet consumed by a backward (``ValueError`` otherwise)."""
    views = tuple(logits)
    if any(getattr(view, _KEPT_SPENT, False) for view in views):
        raise ValueError(
            "logits: these kept views were consumed by an earlier backward (row_grad overwrote them with dz); run "
            "forward_logprob_keep again for another backward"
        )
    V = plan.problem.vocab
    if len(views) != plan.num_chunks:
        raise ValueError(
            f"logits: {len(views)} kept chunk view(s) for a plan of {plan.num_chunks} chunk(s)"
        )
    for (_, rows_c), view in zip(plan.chunks, views, strict=True):
        if (
            not isinstance(view, torch.Tensor)
            or view.dtype != torch.bfloat16
            or tuple(view.shape) != (rows_c, V)
            or not view.is_contiguous()
            or not view.is_cuda
        ):
            raise ValueError(
                f"logits: every kept chunk view must be a contiguous BF16 [rows_c, V] CUDA tensor of the forward "
                f"(chunk of {rows_c} rows, V = {V}); got {getattr(view, 'dtype', type(view))} "
                f"{tuple(getattr(view, 'shape', ()))}"
            )
    return views


# Values a remembered binding owns: the descriptor workspace of pointer-ABI stages and kernel-private scratch (a few
# kilobytes).  The vocabulary workspace, the row vectors, the accumulators and the outputs are allocated per call from
# the caching allocator (their sizes are part of the plan; the allocator reuses the blocks).
_OWNED_VALUES = ("workspace", "tma_descriptor_workspace")


@dataclass
class _Binding:
    """One remembered input binding: templated launches (no tensor pinned) plus the plan."""

    plan: Plan
    device: torch.device
    device_index: int
    launches: dict[Any, _Launch] = field(repr=False)
    forward_order: tuple = ()
    backward_order: tuple = ()
    # the host-count path's split of ``forward_order`` (:func:`forward_early_keys`): chunk 0's gather and logits GEMM,
    # launched right behind the count -- ``forward_early`` before the call's labels are bound, ``forward_early_labels``
    # (the early launches that read them: the label-column arm) right after -- then ``forward_late`` in order (all
    # empty on the hidden valid-row count path)
    forward_early: tuple = ()
    forward_early_labels: tuple = ()
    forward_late: tuple = ()
    owned: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    owned_bytes: int = 0
    layout: dict = field(default_factory=dict, repr=False)
    memory: dict = field(default_factory=dict, repr=False)
    # each call allocates its fresh ``rlab`` zero-filled (:meth:`_call_rlab`): the plan's forward / backward sequence
    # had the ``rlab_zero`` host step (:func:`_with_rlab_zero`; the binding's sequences leave it out), or a ``dz`` arm
    # of the sequence leaves rows unwritten (:func:`_rlab_fresh_zero`)
    forward_rlab_zero: bool = False
    backward_rlab_zero: bool = False
    # the backward sequence stores every row of ``rlab`` (:func:`_rlab_filled`)
    backward_rlab_filled: bool = False
    # every row a fold reads is stored by the call's own producers (:func:`_rlab_rows_stored`: not counted, chunks that
    # tile the rows): a call binds the autograd graph's label residuals (:meth:`_call_rlab`); formed once, with the
    # binding
    rlab_graph: bool = False

    @classmethod
    def from_runner(
        cls, runner: LmHeadDetLossRunner, hidden: Optional[_HiddenCount] = None
    ) -> "_Binding":
        """``hidden`` (the eager entry points' hidden valid-row count): the runner was prepared on the counted rows
        after chunk 0's gather and logits GEMM ran in device-count form; the remembered plan records that and its
        launch sequences start at chunk 0's row kernels (the runner's chunk-0 gather / GEMM launches are dropped).
        The sequences leave out the ``rlab_zero`` host step (:func:`_without_rlab_zero`, :meth:`_call_rlab`)."""
        if runner.backend != "cake":
            raise ValueError("only cake-backend runners are remembered")
        t = runner.tensors
        owned = {name: torch.empty_like(t[name]) for name in _OWNED_VALUES if name in t}
        plan, memory = runner.plan, runner.memory
        forward_order, backward_order = runner.forward_order, runner.backward_order
        if hidden is not None:
            p = plan.problem
            # the count's chunk-0 buffers keep their rows: no padded A extent (:attr:`Plan.a_rows`)
            plan = replace(
                plan,
                hidden_count=True,
                hidden_logits_group_m=hidden.group_m,
                hidden_stats=hidden.stats,
                a_rows=0,
                dx_a_rows=0,
            )
            forward_order = forward_keys(plan)
            backward_order = _runner_backward_keys(plan, runner._template_only)
            memory = _hidden_count_memory(
                memory,
                num_rows=p.num_rows,
                hidden=p.hidden,
                vocab=p.vocab,
                chunk=p.chunk,
                stats_tile=plan.geometry.stats_tile,
            )
        forward_order, forward_zero = _without_rlab_zero(forward_order)
        backward_order, backward_zero = _without_rlab_zero(backward_order)
        # a call's fresh ``rlab`` is zero-filled where the sequence had the zero step or a ``dz`` arm of it leaves rows
        # unwritten (:func:`_rlab_fresh_zero`)
        forward_zero = forward_zero or _rlab_fresh_zero(plan, forward_order)
        backward_zero = backward_zero or _rlab_fresh_zero(plan, backward_order)
        # the calls bind the autograd graph's label residuals (:meth:`_call_rlab`, :attr:`rlab_graph`); only those read
        # ``filled``
        rlab_graph = _rlab_rows_stored(plan)
        filled = rlab_graph and _rlab_filled(plan, backward_order, True)
        # the hidden-count path drops the runner's chunk-0 gather / GEMM launches (not in either sequence)
        keep = None if hidden is None else set(forward_order) | set(backward_order)
        # the per-call slots come from :func:`_slot_values`: check it against :func:`stage_values` on the runner's
        # own tensors for every launch and host gather of this binding (fail closed).  On the runner's own plan (no
        # ``hidden``) those host values are the runner's ``values``: formed by the same function on these tensors
        # when it was prepared, and bound into its launches -- the check reads them rather than forming them again
        formed = runner.values if hidden is None else {}
        for key, launch in runner.launches.items():
            if keep is None or key in keep:
                _check_slot_values(
                    key, t, plan, [name for _, name in launch.slots], formed.get(key)
                )
        for key in forward_order + backward_order:
            if key[0] == "gather_rows":
                _check_slot_values(key, t, plan, ["src", "idx", "out"], formed.get(key))
        early = forward_early_keys(plan)
        split = next(
            (i for i, key in enumerate(early) if _reads_labels(key[0])), len(early)
        )
        return cls(
            plan=plan,
            device=t["X"].device,
            device_index=runner.device_index,
            launches={
                key: launch.templated()
                for key, launch in runner.launches.items()
                if keep is None or key in keep
            },
            forward_order=forward_order,
            backward_order=backward_order,
            forward_early=early[:split],
            forward_early_labels=early[split:],
            forward_late=tuple(key for key in forward_order if key not in early),
            owned=owned,
            owned_bytes=sum(v.numel() * v.element_size() for v in owned.values()),
            layout=runner.layout,
            memory=memory,
            forward_rlab_zero=forward_zero,
            backward_rlab_zero=backward_zero,
            backward_rlab_filled=filled,
            rlab_graph=rlab_graph,
        )

    def holds_no_tensor(self) -> bool:
        return not any(
            isinstance(a, torch.Tensor)
            for launch in self.launches.values()
            for a in launch.arguments
        )

    def _scratch(
        self,
        t: dict[str, Any],
        hidden: Optional[_HiddenCount] = None,
        *,
        chunk_buffers: bool = True,
        stats: bool = True,
        arena: Optional[torch.Tensor] = None,
        dx: bool = False,
    ) -> None:
        """Per-call temporaries from the caching allocator into ``t`` (the runner's regions, minus the owned ones);
        with ``hidden`` the chunk buffers are the prologue's (chunk 0's logits / statistics / gathered rows already in
        them, ``min(chunk, T)`` rows) -- the entry points check that a hidden-count plan gets its prologue.
        ``chunk_buffers=False``: the chunk buffers are already bound (:meth:`_chunk_buffers`, the early launch of
        :meth:`forward`) and the rest is allocated.  ``stats=False`` (the backward of a plan under the zero-gradient
        row skip, :meth:`backward_logprob`): no row-statistics buffer; ``stats`` is bound to the constant ``f32_dummy``
        cell -- no launch of that backward writes or reads its ``STATS_OUT``: the ``dz`` arm's forms store no
        statistics, the counted weight-gradient accumulate takes no ``STATS_OUT`` and the uncounted dX GEMM's epilogue
        never touches it (the fused cast reads the separate scale cell).  ``arena`` (:func:`_arena_views`): the chunk
        buffers are views of its storage when they fit.  ``dx`` (a call that launches the dX GEMM): the logits buffer
        takes the plan's padded dX A extent (:attr:`Plan.dx_a_rows`); the gather buffer takes :attr:`Plan.a_rows`
        (:meth:`_chunk_specs`, :func:`_bind_a_extents`)."""
        p = self.plan.problem
        rows = self.layout["d"][1] // 4
        specs = self._chunk_specs(rows, stats=stats, dx=dx)
        carved = None
        if chunk_buffers and hidden is None:
            carved = _arena_views(arena, specs)
        if chunk_buffers and hidden is not None:
            t["logits"], t["stats"] = hidden.logits, hidden.stats_buf
        elif carved is not None:
            t.update(carved)
        elif chunk_buffers:
            t["logits"] = torch.empty(
                specs["logits"][0], dtype=torch.bfloat16, device=self.device
            )
            if stats:
                t["stats"] = torch.empty(
                    (rows, self.plan.num_tiles, 2),
                    dtype=torch.float32,
                    device=self.device,
                )
        t["d"] = torch.empty((rows,), dtype=torch.float32, device=self.device)
        t["term"] = torch.empty((rows,), dtype=torch.float32, device=self.device)
        t["loss_acc"] = _loss_acc(torch.empty((LOSS_ACC_WORDS,), dtype=torch.float32, device=self.device))
        t["loss"] = torch.empty((1,), dtype=torch.float32, device=self.device)
        t.update(
            _device_constants(self.device_index)
        )  # constant cells: no per-call fill launches
        if "stats" not in t:
            t["stats"] = t["f32_dummy"]  # ``stats=False``: never written or read
        if self.plan.dx_ws_slabs:
            t["dx_ws"] = torch.empty(
                (self.plan.dx_ws_slabs, rows, p.hidden),
                dtype=torch.float32,
                device=self.device,
            )
        if self.plan.compact and chunk_buffers and carved is None:
            t["x_c"] = (
                hidden.x_c
                if hidden is not None
                else torch.empty(
                    specs["x_c"][0], dtype=torch.bfloat16, device=self.device
                )
            )
        if chunk_buffers and hidden is None:
            _bind_a_extents(self.plan, t, rows)
        for name, tensor in self.owned.items():
            t[name] = tensor

    def _chunk_specs(
        self, rows: int, *, stats: bool = True, dx: bool = False
    ) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """``name -> (shape, dtype)`` of the chunk buffers: logits, statistics (``stats``) and, compacted, gathered rows.
        The gather buffer has the plan's padded A extent (:attr:`Plan.a_rows`) when it is more than ``rows``, and the
        logits buffer of a call that launches the dX GEMM (``dx``) the padded dX A extent (:attr:`Plan.dx_a_rows`)."""
        p, plan = self.plan.problem, self.plan
        logits_rows = max(rows, plan.dx_a_rows) if dx else rows
        specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "logits": ((logits_rows, p.vocab), torch.bfloat16)
        }
        if stats:
            specs["stats"] = ((rows, plan.num_tiles, 2), torch.float32)
        if plan.compact:
            specs["x_c"] = ((max(rows, plan.a_rows), p.hidden), torch.bfloat16)
        return specs

    def _chunk_buffers(
        self, t: dict[str, Any], arena: Optional[torch.Tensor] = None, dx: bool = False
    ) -> None:
        """What chunk 0's row gather and logits GEMM bind (the early launch of :meth:`forward`): the chunk's logits,
        statistics and gather buffers of :meth:`_scratch` (the same allocations, ahead of the others; views of
        ``arena``'s storage when they fit, :func:`_arena_views`; ``dx`` and the padded A extents as there), the
        constant cells and the owned regions."""
        rows = self.layout["d"][1] // 4
        specs = self._chunk_specs(rows, dx=dx)
        carved = _arena_views(arena, specs)
        if carved is None:
            carved = {
                name: torch.empty(shape, dtype=dtype, device=self.device)
                for name, (shape, dtype) in specs.items()
            }
        t.update(carved)
        _bind_a_extents(self.plan, t, rows)
        t.update(_device_constants(self.device_index))
        for name, tensor in self.owned.items():
            t[name] = tensor

    def _check_hidden(self, hidden: Optional[_HiddenCount]) -> None:
        """A plan of the hidden valid-row count serves calls that ran the prologue, the shipped plan the others."""
        if (hidden is not None) != self.plan.hidden_count:
            raise ValueError(
                "the remembered binding was planned for the other valid-row count path"
            )

    def _compact(self, t: dict[str, Any], row_index: Optional[torch.Tensor]) -> None:
        """Check the call's valid-row index against the remembered plan and bind it."""
        plan = self.plan
        if plan.compact != (row_index is not None) or (
            plan.compact and int(row_index.numel()) != plan.rows
        ):
            raise ValueError(
                "the remembered binding was planned for another set of valid rows"
            )
        if plan.compact:
            _bind_row_index(plan, t, row_index)

    def _call_rlab(
        self,
        zero: bool,
        graph: Optional[_GraphRlab] = None,
        filled: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """``(rlab, hand)``: the call's FP32 label residuals (``[plan.rows]``) and whether the call hands them to
        ``graph`` when it returns.  ``zero`` (:meth:`from_runner`: the plan had the ``rlab_zero`` step, or a ``dz`` arm
        leaves rows unwritten, :func:`_rlab_fresh_zero`): a fresh tensor is allocated zero-filled, on the call's stream
        ahead of all its launches (the step ran right before the first row-gradient producer; nothing ahead of it reads
        or writes ``rlab``), so the same rows hold +0.  ``graph`` (the log-probability autograd graph's,
        :class:`_GraphRlab`): a plan whose producers store every row a fold reads (:attr:`rlab_graph`,
        :func:`_rlab_rows_stored`) takes the graph's tensor -- no allocation and no fill: the producers store every row
        a fold reads again, and the other rows keep what they held, which no fold reads -- else one for the graph:
        while the graph owns no buffer (its forward takes none), from the free list of the call's stream
        (:func:`_graph_rlab`: zero-filled when it is requested, else as an earlier graph left it), or the holding
        stream's request where no list serves (:func:`_graph_rlab_tensor`), else an ordinary allocation -- these two
        zero-filled unless the call stores every row (``filled``, :func:`_rlab_filled`), as a later backward of the
        graph binds the tensor; a counted plan allocates its own and leaves the graph's."""
        plan = self.plan
        if graph is not None and self.rlab_graph:
            held, graph.tensor = graph.tensor, None  # taken until the call returns
            if (
                held is not None
                and held.numel() == plan.rows
                and held.device == self.device
            ):
                return held, True
            zero = not filled
            if graph.own is None:
                own = _graph_rlab(plan.rows, self.device)
                if own is None:
                    return _graph_rlab_tensor(plan.rows, zero, self.device), True
                graph.own = own
                return own[1][1], True
            hand = True
        else:
            hand = False
        rlab = (torch.zeros if zero else torch.empty)(
            (plan.rows,), dtype=torch.float32, device=self.device
        )
        return rlab, hand

    def _launch(self, keys: tuple, t: dict[str, Any], dw_stream: str = "auto") -> None:
        plan, launches = self.plan, self.launches

        def run_key(key) -> None:
            stage = key[0]
            host = HOST_STAGES.get(stage)
            if host is not None:
                host(
                    _slot_values(stage, t, plan, key[1])
                    if stage == "gather_rows"
                    else stage_values(stage, t, plan, key[1])
                )
                return
            launch = launches[key]
            arguments = launch.arguments_for(_slot_values(stage, t, plan, key[1]))
            if (
                launch.prepare is not None
            ):  # descriptors of a pointer-ABI stage see the fresh tensors
                launch.prepare(*arguments)
            launch.entry(*arguments)

        _run_keys(self.plan, self.device_index, keys, run_key, dw_stream)

    def forward(
        self,
        X,
        W,
        labels,
        infer_logp,
        loss_weights,
        row_index=None,
        hidden=None,
        dw_stream: str = "auto",
        capture: Optional[dict] = None,
        arena: Optional[torch.Tensor] = None,
        dw_acc: Optional[torch.Tensor] = None,
    ):
        """One forward through the remembered launches; ``dw_stream`` is the call's dW side-stream mode
        (:func:`dw_stream_mode`), a launch placement outside the binding.  ``capture`` (a loss forward of a zero-weight
        split with the exact loss, :func:`_zero_weight_exact_loss`): the chunk loop keeps its loss terms
        (:func:`_term_rows`) and ``capture`` receives the two buffers holding them, ``term`` and ``loss_weights``.
        ``arena`` (the zero-weight rows' logp-only pass ahead of the chunk loop, :func:`_arena_views`): the chunk buffers are
        views of its storage when they fit; ``dw_acc``: the FP32 ``[V, H]`` accumulator to use (that arena) instead of
        a new one.

        Host-count path (``hidden`` None, :func:`forward_early_keys`): chunk 0's row gather and logits GEMM are bound
        and launched first, right behind the valid-row count, and the rest of the call -- the policy operands'
        gathers, the row vectors, the accumulators and the remaining launches -- is bound behind the queued GEMM
        instead of in front of it; the compacted labels are bound in front of the first early launch that reads them
        (:attr:`forward_early_labels`, the label-column arm) and behind the early launches otherwise.  The same
        kernels with the same operands on the same stream; the early launches neither read nor write what moved
        behind them, so every output is bitwise the in-order sequence's."""
        p, plan = self.plan.problem, self.plan
        T, H, V = (
            plan.rows,
            p.hidden,
            p.vocab,
        )  # rows of the chunk loop (the valid rows when compacted)
        self._check_hidden(hidden)
        early = hidden is None and bool(self.forward_early or self.forward_early_labels)
        t: dict[str, Any] = dict(X=_prepare_x(X, p, plan.compact), W=W)
        if capture is not None:
            if not (p.entry == "loss" and plan.compact and infer_logp is not None):
                raise ValueError(
                    "only a compacted policy loss forward keeps its loss terms"
                )
            t["keep_terms"] = True
        if early:
            self._compact(t, row_index)
            self._chunk_buffers(t, arena, dx=p.entry == "loss")
            if self.forward_early:
                self._launch(self.forward_early, t, dw_stream)
            t["labels"] = _prepare_labels(labels, plan.geometry, row_index)
            if self.forward_early_labels:
                self._launch(self.forward_early_labels, t, dw_stream)
            self._scratch(t, chunk_buffers=False)
        else:
            t["labels"] = _prepare_labels(labels, plan.geometry, row_index)
            self._compact(t, row_index)
            self._scratch(t, hidden, arena=arena, dx=p.entry == "loss")
        t["lse"] = torch.empty((T,), dtype=torch.float32, device=self.device)
        t["logp"] = torch.empty((T,), dtype=torch.float32, device=self.device)
        if p.entry == "loss":
            if infer_logp is not None:
                if plan.compact:
                    t["infer_logp_full"], t["loss_weights_full"] = (
                        infer_logp,
                        loss_weights,
                    )
                    t["infer_logp"] = torch.empty(
                        (T,), dtype=torch.float32, device=self.device
                    )
                    t["loss_weights"] = torch.empty(
                        (T,), dtype=torch.float32, device=self.device
                    )
                else:
                    t["infer_logp"], t["loss_weights"] = infer_logp, loss_weights
            if plan.need_dx or plan.need_dw:
                t["rlab"] = self._call_rlab(self.forward_rlab_zero)[0]
            if (DW_LABEL_INDEX_STAGE, "dw") in self.forward_order:
                _bind_label_index(plan, t, self.device)  # the in-place dW fold's index
            if plan.need_dx:
                t["dx_acc"] = torch.empty(
                    (T, H), dtype=torch.float32, device=self.device
                )
            if plan.dw_acc_needed:
                t["dw_acc"] = (
                    dw_acc
                    if dw_acc is not None
                    else torch.empty((V, H), dtype=torch.float32, device=self.device)
                )
        self._launch(self.forward_late if early else self.forward_order, t, dw_stream)
        if capture is not None:
            capture.update(term=t["term"], loss_weights=t["loss_weights"])
        if p.entry == "loss":
            return (
                t["loss"],
                t["logp"],
                t.get("dx_acc"),
                t.get("dw_acc"),
                _deferred_operands(plan, t, labels),
            )
        return t["logp"], t["lse"]

    def backward_logprob(
        self,
        X,
        W,
        labels,
        lse,
        dlogp,
        row_index=None,
        hidden=None,
        dw_stream: str = "auto",
        dcnt: Optional[torch.Tensor] = None,
        rlab: Optional[_GraphRlab] = None,
        fold_out: Optional[dict] = None,
    ):
        """One log-probability backward through the remembered launches.  A plan under the zero-gradient row skip
        (:attr:`Plan.dcnt`) takes the call's per-chunk counts ``dcnt`` (:func:`zero_dlogp_partition`; the rows of
        ``row_index``, ``lse`` and the temperature rows in its order) and binds no row-statistics buffer
        (:meth:`_scratch` ``stats=False``).  ``rlab``: the autograd graph's label residuals (:class:`_GraphRlab`,
        :meth:`_call_rlab`).  ``fold_out``: receives ``fold``, the operands of the label residuals the compact dX
        cast folds (:func:`cast_fold_operands`; ``None`` when the plan folds none there)."""
        p, plan = self.plan.problem, self.plan
        T, H, V = plan.rows, p.hidden, p.vocab
        self._check_hidden(hidden)
        t: dict[str, Any] = dict(
            X=_prepare_x(X, p, plan.compact),
            W=W,
            labels=_prepare_labels(labels, plan.geometry, row_index),
            lse=lse,
        )
        self._compact(t, row_index)
        if plan.compact:
            t["d_in_full"] = dlogp
            t["d_in"] = torch.empty((T,), dtype=torch.float32, device=self.device)
        else:
            t["d_in"] = dlogp
        if plan.dcnt:
            if dcnt is None:
                raise ValueError(
                    "the remembered binding runs the zero-gradient row skip: pass its counts"
                )
            _check_output(dcnt, "dcnt", (plan.num_chunks,), torch.int32)
            t["dcnt"] = dcnt
        self._scratch(t, hidden, stats=not plan.dcnt, dx=True)
        hand = False
        if plan.need_dx or plan.need_dw:
            t["rlab"], hand = self._call_rlab(
                self.backward_rlab_zero, rlab, self.backward_rlab_filled
            )
        _bind_label_index(plan, t, self.device)  # the dW fold's index, per call
        if plan.need_dx:
            t["dx_acc"] = torch.empty((T, H), dtype=torch.float32, device=self.device)
            if plan.dx_cast:
                t["dx_out"] = torch.empty(
                    (T, H), dtype=torch.bfloat16, device=self.device
                )
        if plan.need_dw:
            if plan.dw_acc_needed:
                t["dw_acc"] = torch.empty(
                    (V, H), dtype=torch.float32, device=self.device
                )
            t["dw_out"] = torch.empty((V, H), dtype=torch.bfloat16, device=self.device)
        self._launch(self.backward_order, t, dw_stream)
        if hand:
            rlab.tensor = t["rlab"]
        if fold_out is not None:
            fold_out["fold"] = cast_fold_operands(plan, t)
        dx = (
            t.get("dx_out") if plan.dx_cast else t.get("dx_acc")
        )  # dx_cast=False: the caller finalizes the accumulator
        return dx, t.get("dw_out")


class _TemperatureBinding(_Binding):
    """A remembered binding of a call with a temperature (:attr:`Problem.temperature`, the temperature forms).  Each
    call passes its compact FP32 temperature rows (``temperature=``, the rows of the chunk loop like ``lse``); they are
    bound before the first launch (:meth:`_compact`, which every sequence runs first) and every launch slots them
    (:func:`_slot_values_temperature`).  A call without them is refused; a binding without the temperature forms takes
    no ``temperature`` (:class:`_Binding`)."""

    @classmethod
    def from_runner(
        cls, runner: LmHeadDetLossRunner, hidden: Optional[_HiddenCount] = None
    ) -> "_Binding":
        """``hidden`` (the eager entry points' hidden valid-row count): the runner was prepared on the counted rows
        after chunk 0's gather and logits GEMM ran in device-count form; the remembered plan records that and its
        launch sequences start at chunk 0's row kernels (the runner's chunk-0 gather / GEMM launches are dropped)."""
        if runner.backend != "cake":
            raise ValueError("only cake-backend runners are remembered")
        t = runner.tensors
        owned = {name: torch.empty_like(t[name]) for name in _OWNED_VALUES if name in t}
        plan, memory = runner.plan, runner.memory
        forward_order, backward_order = runner.forward_order, runner.backward_order
        if hidden is not None:
            p = plan.problem
            # the count's chunk-0 buffers keep their rows: no padded A extent (:attr:`Plan.a_rows`)
            plan = replace(
                plan,
                hidden_count=True,
                hidden_logits_group_m=hidden.group_m,
                hidden_stats=hidden.stats,
                a_rows=0,
                dx_a_rows=0,
            )
            forward_order = _forward_keys_temperature(plan)
            backward_order = (
                _recompute_keys_temperature(plan) if p.entry == "logprob" else ()
            ) + cast_keys(plan)
            memory = _hidden_count_memory_temperature(
                memory,
                num_rows=p.num_rows,
                hidden=p.hidden,
                vocab=p.vocab,
                chunk=p.chunk,
                stats_tile=plan.geometry.stats_tile,
                temperature=p.temperature,
            )
        forward_order, forward_zero = _without_rlab_zero(forward_order)
        backward_order, backward_zero = _without_rlab_zero(backward_order)
        # a call's fresh ``rlab`` is zero-filled where the sequence had the zero step or a ``dz`` arm of it leaves rows
        # unwritten (:func:`_rlab_fresh_zero`)
        forward_zero = forward_zero or _rlab_fresh_zero(plan, forward_order)
        backward_zero = backward_zero or _rlab_fresh_zero(plan, backward_order)
        # the calls bind the autograd graph's label residuals (:meth:`_call_rlab`, :attr:`rlab_graph`); only those read
        # ``filled``
        rlab_graph = _rlab_rows_stored(plan)
        filled = rlab_graph and _rlab_filled(plan, backward_order, True)
        # the hidden-count path drops the runner's chunk-0 gather / GEMM launches (not in either sequence)
        keep = None if hidden is None else set(forward_order) | set(backward_order)
        # the per-call slots come from :func:`_slot_values`: check it against :func:`stage_values` on the runner's
        # own tensors for every launch and host gather of this binding (fail closed).  On the runner's own plan (no
        # ``hidden``) those host values are the runner's ``values``: formed by the same function on these tensors
        # when it was prepared, and bound into its launches -- the check reads them rather than forming them again
        formed = runner.values if hidden is None else {}
        tau = plan.problem.temperature
        slot_values = _slot_values_temperature if tau else _slot_values
        full_values = stage_values_temperature if tau else stage_values
        for key, launch in runner.launches.items():
            if keep is None or key in keep:
                _check_slot_values_temperature(
                    key,
                    t,
                    plan,
                    [name for _, name in launch.slots],
                    slot_values,
                    full_values,
                    formed.get(key),
                )
        for key in forward_order + backward_order:
            if key[0] == "gather_rows":
                _check_slot_values_temperature(
                    key,
                    t,
                    plan,
                    ["src", "idx", "out"],
                    slot_values,
                    full_values,
                    formed.get(key),
                )
        early = forward_early_keys(plan)
        split = next(
            (i for i, key in enumerate(early) if _reads_labels_temperature(key[0])),
            len(early),
        )
        return (cls if tau else _Binding)(
            plan=plan,
            device=t["X"].device,
            device_index=runner.device_index,
            launches={
                key: launch.templated()
                for key, launch in runner.launches.items()
                if keep is None or key in keep
            },
            forward_order=forward_order,
            backward_order=backward_order,
            forward_early=early[:split],
            forward_early_labels=early[split:],
            forward_late=tuple(key for key in forward_order if key not in early),
            owned=owned,
            owned_bytes=sum(v.numel() * v.element_size() for v in owned.values()),
            layout=runner.layout,
            memory=memory,
            forward_rlab_zero=forward_zero,
            backward_rlab_zero=backward_zero,
            backward_rlab_filled=filled,
            rlab_graph=rlab_graph,
        )

    # the rows of the call in progress, per thread (set and cleared around the inherited sequence)
    _rows = threading.local()

    def forward(
        self,
        X,
        W,
        labels,
        infer_logp,
        loss_weights,
        row_index=None,
        hidden=None,
        dw_stream: str = "auto",
        temperature: Optional[torch.Tensor] = None,
        arena: Optional[torch.Tensor] = None,
        dw_acc: Optional[torch.Tensor] = None,
    ):
        """:meth:`_Binding.forward` with the call's compact temperature rows."""
        return self._with_rows(
            temperature,
            functools.partial(super().forward, arena=arena, dw_acc=dw_acc),
            X,
            W,
            labels,
            infer_logp,
            loss_weights,
            row_index,
            hidden,
            dw_stream,
        )

    def backward_logprob(
        self,
        X,
        W,
        labels,
        lse,
        dlogp,
        row_index=None,
        hidden=None,
        dw_stream: str = "auto",
        dcnt: Optional[torch.Tensor] = None,
        temperature: Optional[torch.Tensor] = None,
        rlab: Optional[_GraphRlab] = None,
    ):
        """:meth:`_Binding.backward_logprob` with the call's compact temperature rows -- in the order of the call's
        ``row_index``, which the zero-gradient row skip reorders -- and, for a plan under the skip
        (:attr:`Plan.dcnt`), the per-chunk counts ``dcnt``."""
        return self._with_rows(
            temperature,
            super().backward_logprob,
            X,
            W,
            labels,
            lse,
            dlogp,
            row_index,
            hidden,
            dw_stream,
            dcnt,
            rlab,
        )

    def _with_rows(self, temperature, call, *args):
        if temperature is None:
            raise ValueError(
                "the remembered binding was planned for a call with a temperature"
            )
        _check_output(temperature, "temperature", (self.plan.rows,), torch.float32)
        self._rows.value = temperature
        try:
            return call(*args)
        finally:
            self._rows.value = None

    def _compact(self, t: dict[str, Any], row_index: Optional[torch.Tensor]) -> None:
        super()._compact(t, row_index)
        t["temperature"] = self._rows.value

    def _launch(self, keys: tuple, t: dict[str, Any], dw_stream: str = "auto") -> None:
        plan, launches = self.plan, self.launches

        def run_key(key) -> None:
            stage = key[0]
            host = HOST_STAGES.get(stage)
            if host is not None:
                host(
                    _slot_values_temperature(stage, t, plan, key[1])
                    if stage == "gather_rows"
                    else stage_values_temperature(stage, t, plan, key[1])
                )
                return
            launch = launches[key]
            arguments = launch.arguments_for(
                _slot_values_temperature(stage, t, plan, key[1])
            )
            if (
                launch.prepare is not None
            ):  # descriptors of a pointer-ABI stage see the fresh tensors
                launch.prepare(*arguments)
            launch.entry(*arguments)

        _run_keys_temperature(self.plan, self.device_index, keys, run_key, dw_stream)


class _KeptBinding(_Binding):
    """A remembered binding of a kept-logits plan (:class:`_KeptPlan`): the templated launches of :class:`_Binding`,
    with every launch of chunk ``i`` bound to the chunk's kept view (one BF16 ``[rows_c, V]`` view per chunk,
    :func:`_kept_views`) where the default plan binds the chunk buffer.  Launched only by the kept-logits entry points
    (:meth:`forward_keep`, :meth:`backward_logprob_keep`)."""

    def _launch(self, keys: tuple, t: dict[str, Any], dw_stream: str = "auto") -> None:
        kept = t.get("logits_keep")
        if kept is None:
            # chunk 0's early launches, ahead of the kept views: chunk 0's view is the chunk buffer's first rows
            super()._launch(keys, t, dw_stream)
            return
        plan, launches = self.plan, self.launches

        def run_key(key) -> None:
            stage = key[0]
            if isinstance(key[1], int):
                # the chunk's kept view stands in for the chunk buffer
                t["logits"] = kept[key[1]]
            host = HOST_STAGES.get(stage)
            if host is not None:
                host(
                    _slot_values(stage, t, plan, key[1])
                    if stage == "gather_rows"
                    else stage_values(stage, t, plan, key[1])
                )
                return
            launch = launches[key]
            arguments = launch.arguments_for(_slot_values(stage, t, plan, key[1]))
            if launch.prepare is not None:
                launch.prepare(*arguments)
            launch.entry(*arguments)

        _run_keys(self.plan, self.device_index, keys, run_key, dw_stream)

    def forward_keep(
        self, X, W, labels, row_index=None, hidden=None, dw_stream: str = "auto"
    ):
        """:meth:`_Binding.forward` of the log-probability entry that keeps the logits: ``(logp, lse, kept,
        labels_c)``, ``kept`` one BF16 ``[rows_c, V]`` view per chunk (:func:`_kept_views`; chunk 0's in the chunk
        buffer), ``labels_c`` the labels the launches read (:func:`_prepare_labels`: compacted by ``row_index``)."""
        p, plan = self.plan.problem, self.plan
        T = plan.rows
        self._check_hidden(hidden)
        early = hidden is None and bool(self.forward_early or self.forward_early_labels)
        t: dict[str, Any] = dict(X=_prepare_x(X, p, plan.compact), W=W)
        if early:
            self._compact(t, row_index)
            self._chunk_buffers(t)
            if self.forward_early:
                self._launch(self.forward_early, t, dw_stream)
            t["labels"] = _prepare_labels(labels, plan.geometry, row_index)
            if self.forward_early_labels:
                self._launch(self.forward_early_labels, t, dw_stream)
            self._scratch(t, chunk_buffers=False)
        else:
            t["labels"] = _prepare_labels(labels, plan.geometry, row_index)
            self._compact(t, row_index)
            self._scratch(t, hidden)
        t["lse"] = torch.empty((T,), dtype=torch.float32, device=self.device)
        t["logp"] = torch.empty((T,), dtype=torch.float32, device=self.device)
        kept = t["logits_keep"] = _kept_views(plan, t["logits"], self.device)
        self._launch(self.forward_late if early else self.forward_order, t, dw_stream)
        return t["logp"], t["lse"], kept, t["labels"]

    def backward_logprob_keep(
        self,
        X,
        W,
        labels,
        lse,
        dlogp,
        logits: tuple,
        row_index=None,
        dw_stream: str = "auto",
        rlab: Optional[_GraphRlab] = None,
        fold_out: Optional[dict] = None,
        labels_c: Optional[torch.Tensor] = None,
    ):
        """:meth:`_Binding.backward_logprob` over the forward's kept views ``logits`` (:func:`check_kept_logits`):
        ``row_grad`` overwrites each with the chunk's ``dz``; no chunk logits buffer is allocated.  ``rlab``: the
        autograd graph's label residuals (:meth:`_call_rlab`); ``fold_out`` as there.  ``labels_c``: the labels the
        kept forward bound (:meth:`forward_keep`; the same rows and values), bound instead of compacting ``labels``
        again."""
        p, plan = self.plan.problem, self.plan
        T, H, V = plan.rows, p.hidden, p.vocab
        self._check_hidden(None)
        if not (
            isinstance(labels_c, torch.Tensor)
            and labels_c.dtype == plan.geometry.labels_dtype
            and tuple(labels_c.shape) == (T,)
            and labels_c.is_contiguous()
            and labels_c.device == self.device
        ):
            labels_c = _prepare_labels(labels, plan.geometry, row_index)
        t: dict[str, Any] = dict(
            X=_prepare_x(X, p, plan.compact),
            W=W,
            labels=labels_c,
            lse=lse,
        )
        self._compact(t, row_index)
        if plan.compact:
            t["d_in_full"] = dlogp
            t["d_in"] = torch.empty((T,), dtype=torch.float32, device=self.device)
        else:
            t["d_in"] = dlogp
        rows = self.layout["d"][1] // 4
        t["logits"] = logits[0]  # the chunk buffer's place: chunk 0's kept view
        t["stats"] = torch.empty(
            (rows, plan.num_tiles, 2), dtype=torch.float32, device=self.device
        )
        if plan.compact:
            t["x_c"] = torch.empty((rows, H), dtype=torch.bfloat16, device=self.device)
        self._scratch(t, chunk_buffers=False)
        t["logits_keep"] = logits
        hand = False
        if plan.need_dx or plan.need_dw:
            t["rlab"], hand = self._call_rlab(
                self.backward_rlab_zero, rlab, self.backward_rlab_filled
            )
        _bind_label_index(plan, t, self.device)  # the dW fold's index, per call
        if plan.need_dx:
            t["dx_acc"] = torch.empty((T, H), dtype=torch.float32, device=self.device)
            if plan.dx_cast:
                t["dx_out"] = torch.empty(
                    (T, H), dtype=torch.bfloat16, device=self.device
                )
        if plan.need_dw:
            if plan.dw_acc_needed:
                t["dw_acc"] = torch.empty(
                    (V, H), dtype=torch.float32, device=self.device
                )
            t["dw_out"] = torch.empty((V, H), dtype=torch.bfloat16, device=self.device)
        self._launch(self.backward_order, t, dw_stream)
        if hand:
            rlab.tensor = t["rlab"]
        if fold_out is not None:
            fold_out["fold"] = cast_fold_operands(plan, t)
        dx = t.get("dx_out") if plan.dx_cast else t.get("dx_acc")
        return dx, t.get("dw_out")


def _check_slot_values(key, t: dict[str, Any], plan: Plan, names, full=None) -> None:
    """:func:`_slot_values` binds what :func:`stage_values` binds for the host values ``names`` of launch ``key``
    (``full``: the host values :func:`stage_values` formed for it, when they are already at hand)."""
    fast = _slot_values(key[0], t, plan, key[1])
    if full is None:
        full = stage_values(key[0], t, plan, key[1])
    for name in names:
        if not _same_view(fast.get(name), full.get(name)):
            raise RuntimeError(
                f"launch {key!r}: the per-call host value {name!r} differs from the stage's host values"
            )


def _check_slot_values_temperature(
    key,
    t: dict[str, Any],
    plan: Plan,
    names,
    slot_values=_slot_values,
    full_values=stage_values,
    full=None,
) -> None:
    """:func:`_slot_values` (or the binding's ``slot_values``) binds what :func:`stage_values` (or the binding's
    ``full_values``) binds for the host values ``names`` of launch ``key`` (``full``: the host values ``full_values``
    formed for it, when they are already at hand)."""
    fast = slot_values(key[0], t, plan, key[1])
    if full is None:
        full = full_values(key[0], t, plan, key[1])
    for name in names:
        if not _same_view(fast.get(name), full.get(name)):
            raise RuntimeError(
                f"launch {key!r}: the per-call host value {name!r} differs from the stage's host values"
            )


def _deferred_operands(
    plan: Plan, t: dict[str, Any], labels: torch.Tensor | None = None
) -> tuple:
    """``(dz_last, x_last, x_src, x_idx, dw_fold)`` of a deferred plan after its forward: the last chunk's BF16 ``dz``
    rows of the chunk buffer and its ``X`` rows -- a view of the launched ``X`` (uncompacted) or the ``X`` plus the
    chunk's int64 row index, gathered again in the backward (compacted) -- so no ``[rows, H]`` copy outlives the
    forward.  The ``dz`` rows are a view too: the whole ``[min(T, C), V]`` chunk buffer stays alive until the backward
    (what :func:`memory_report` reports as ``saved_dz_bytes``) rather than paying a tail copy per step; the eager entry
    points launch through the templated binding from the first call on, so that buffer is a per-call allocation of its
    own and the view pins nothing else (a prepared runner keeps the chunk's ``dz`` inside its workspace).  ``dw_fold``
    (:func:`_dw_fold_operands`; ``labels`` the caller's): what the deferred cast folds, the call's labels and FP32
    label residuals of every loop row with the launched ``X`` and its row map.  All ``None`` for an undeferred plan."""
    if not plan.dw_deferred:
        return None, None, None, None, None
    row0, rows_c = plan.last_chunk
    dz_last = t["logits"][:rows_c]
    fold = _dw_fold_operands(plan, t, labels)
    if plan.compact:
        return dz_last, None, t["X"], t["row_index"][row0 : row0 + rows_c], fold
    return dz_last, t["X"][row0 : row0 + rows_c], None, None, fold


def _dw_fold_operands(
    plan: Plan, t: dict[str, Any], labels: torch.Tensor | None = None
) -> dict[str, Any]:
    """The operands the deferred weight-gradient cast of an eager call folds (:func:`dw_cast` ``dw_fold``; the
    forward's label residuals live until the backward, :func:`memory_report`): ``labels`` the int64 loop labels (the
    compact copy of a compacted call; for an uncompacted loss call with a deferred weight gradient, labels of the
    call's own -- its backward reads neither the caller's labels nor the head, so a labels buffer refilled between the
    forward and the backward leaves ``dX`` and ``dW`` unchanged: the labels the launches read when they are already a
    copy (:func:`_prepare_labels` of a non-contiguous caller's labels), else a private copy of them taken here, at the
    end of its forward, when they share storage with ``labels``, the caller's tensor (``None``: not known, copied);
    else the launches' labels), ``rlab`` their FP32 label residuals (the forward's ``row_grad`` stored every row),
    ``x`` the launched ``X`` (no copy: the deferred chunk's rows already keep it) and ``xmap`` the valid-row index of a
    compacted call (``None`` otherwise)."""
    folded = t["labels"]
    if (
        plan.problem.entry == "loss"
        and plan.dw_deferred
        and not plan.compact
        and (
            labels is None
            or folded.untyped_storage().data_ptr()
            == labels.untyped_storage().data_ptr()
        )
    ):
        folded = folded.clone()
    return {
        "labels": folded,
        "rlab": t["rlab"],
        "x": t["X"],
        "xmap": t["row_index"] if plan.compact else None,
    }


class BindingCache:
    """Remembered input bindings of the eager entry points (least recently used, bounded).

    ``capacity`` (default :data:`BINDING_CACHE_DEFAULT_CAPACITY`, 64 bindings) bounds what is kept; ``enabled=False``
    bypasses the cache (every call validates and binds).  :meth:`configure` changes both at runtime.  The templated
    launches of the eager output-boundary casts (:func:`_eager_launch`) are kept alongside, at most
    :attr:`EAGER_CAPACITY` forms, and follow the same switch and :meth:`clear`.

    Threads share the cache without a lock: each ordered-dict operation is atomic, and a step that finds its key or
    entry gone -- another thread's eviction between a lookup's ``get`` and its recency update, or between an
    eviction's size check and its ``popitem`` -- skips that step (a looked-up binding stays valid for its call; an
    eviction that finds the cache already within its capacity stops).  The hit / miss counters are statistics."""

    # templated launches of the eager output-boundary stages (:func:`_eager_launch`) kept alongside the bindings
    EAGER_CAPACITY = 64

    def __init__(self, capacity: Optional[int] = None, enabled: bool = True):
        self.capacity = BINDING_CACHE_DEFAULT_CAPACITY
        self.enabled = True
        self.hits = 0
        self.misses = 0
        self._bindings: OrderedDict[tuple, _Binding] = OrderedDict()
        self._eager: OrderedDict[tuple, tuple] = OrderedDict()
        self.configure(enabled=enabled, capacity=capacity)

    def configure(
        self, *, enabled: Optional[bool] = None, capacity: Optional[int] = None
    ) -> "BindingCache":
        """Apply ``capacity`` (a positive integer; the least recently used bindings above it are evicted) and / or
        ``enabled`` (``False`` bypasses the cache and drops the remembered bindings); ``None`` leaves a setting as it
        is.  Returns the cache."""
        if capacity is not None:
            if (
                isinstance(capacity, bool)
                or not isinstance(capacity, int)
                or capacity < 1
            ):
                raise ValueError(
                    "BindingCache needs a capacity of at least one binding (a positive integer; use enabled=False "
                    f"to bypass it), got {capacity!r}"
                )
            self.capacity = capacity
            _evict(self._bindings, self.capacity)
        if enabled is not None:
            self.enabled = bool(enabled)
            if not self.enabled:
                self.clear()
        return self

    def __len__(self) -> int:
        return len(self._bindings)

    @property
    def owned_bytes(self) -> int:
        return sum(b.owned_bytes for b in _values(self._bindings))

    def clear(self) -> None:
        self._bindings.clear()
        self._eager.clear()

    def eager_lookup(self, form: tuple, record) -> Optional[_Launch]:
        """The templated eager launch remembered for ``form`` and this very ``record`` (:func:`_eager_launch`)."""
        entry = self._eager.get(form)
        if entry is None or entry[0] is not record:
            return None
        # another thread's eviction since the get: the launch stays valid for this call (one line: a ``try`` line of
        # its own would add a NOP to every hit)
        # fmt: off
        try: self._eager.move_to_end(form)  # noqa: E701, SIM105
        except KeyError: pass  # noqa: E701
        # fmt: on
        return entry[1]

    def eager_remember(self, form: tuple, record, launch: _Launch) -> None:
        self._eager.pop(form, None)
        self._eager[form] = (record, launch)
        if len(self._eager) > self.EAGER_CAPACITY:
            _evict(self._eager, self.EAGER_CAPACITY)

    def lookup(self, key: tuple) -> Optional[_Binding]:
        binding = self._bindings.get(key)
        if binding is None:
            self.misses += 1
        else:
            self.hits += 1
            # another thread's eviction since the get: the binding stays valid for this call (one line, as in
            # :meth:`eager_lookup`)
            # fmt: off
            try: self._bindings.move_to_end(key)  # noqa: E701, SIM105
            except KeyError: pass  # noqa: E701
            # fmt: on
        return binding

    def peek(self, key: tuple) -> Optional[_Binding]:
        return self._bindings.get(key)

    def remember(self, key: tuple, binding: _Binding) -> _Binding:
        self._bindings.pop(key, None)
        self._bindings[key] = binding
        if len(self._bindings) > self.capacity:
            _evict(self._bindings, self.capacity)
        return binding


def _evict(entries: OrderedDict, capacity: int) -> None:
    """Drop the least recently used entries of ``entries`` above ``capacity``; stop when another thread's eviction
    emptied it first."""
    while len(entries) > capacity:
        try:
            entries.popitem(last=False)
        except KeyError:
            return


def _values(entries: OrderedDict) -> list:
    """The values of ``entries`` as a list, copied again when another thread changed it during the copy."""
    while True:
        try:
            return list(entries.values())
        except RuntimeError:  # OrderedDict mutated during iteration
            continue


# Enabled, 64 bindings.  ``cake_pplx.cake_lm_head_det_train`` applies its environment variables through
# :meth:`BindingCache.configure` on its first backend use; this module reads none.
BINDING_CACHE = BindingCache()


# ---------------------------------------------------------------------------
# Eager entry points (allocate, launch, return)
# ---------------------------------------------------------------------------


class _TemperatureResultState:
    """The temperature state of a :class:`ForwardResult` (log-probability entry with a temperature):
    ``temperature_rows`` the compact FP32 ``[rows]`` temperature the forward's kernels read (the rows of
    ``row_index`` when compacted, like ``lse``); :func:`backward_logprob` takes it back (no second gather).  A plain
    base class: a typed class default (``None``), not a dataclass field, so building the result of a call without a
    temperature costs what it did before; a forward with a temperature sets it on its result."""

    temperature_rows: Optional[torch.Tensor] = None


@dataclass
class ForwardResult(_TemperatureResultState):
    loss: Optional[torch.Tensor]  # FP32 [] (loss entry)
    logp: (
        torch.Tensor
    )  # FP32 [T] (0 on ignored rows; scattered back when the rows were compacted)
    lse: Optional[torch.Tensor] = (
        None  # FP32 (log-probability entry: the saved statistic; compact [T_v] rows of ``row_index`` when compacted)
    )
    dx_acc: Optional[torch.Tensor] = (
        None  # FP32 [T, H] (loss entry, X trainable); compact [T_v, H] rows of ``row_index`` when compacted
    )
    dw_acc: Optional[torch.Tensor] = None  # FP32 [V, H] (loss entry, W trainable)
    memory: Optional[dict] = None
    backend: str = "cake"
    row_index: Optional[torch.Tensor] = (
        None  # int64 [T_v] valid-row index when the chunk loop was compacted (None otherwise)
    )
    # the bool [T] valid-row mask when the compacted forward ran with the fused dX finalize (None otherwise): the
    # backward follows the forward's choice through it and forms the inclusive scan the scatter kernel reads
    row_valid: Optional[torch.Tensor] = None
    num_rows: int = 0  # T, the caller's row count
    # Deferred weight gradient (``fuse_dw_cast``, loss entry): the last chunk's BF16 ``dz`` rows (a view of the chunk
    # buffer) and its ``X`` rows -- ``x_last`` (a view of ``X``) on the uncompacted path, ``x_src`` / ``x_idx`` (``X`` and
    # the chunk's int64 row index, gathered in the backward) when compacted.  ``backward_loss`` finishes ``dW`` from them;
    # ``dw_acc`` then holds the chunks before the last one and is ``None`` for a one-chunk call.
    dz_last: Optional[torch.Tensor] = None
    x_last: Optional[torch.Tensor] = None
    x_src: Optional[torch.Tensor] = None
    x_idx: Optional[torch.Tensor] = None
    # the explicit GEMM knobs the forward ran with (``{}`` = none); the deferred weight gradient's GEMM takes its knobs
    gemm_tuning: Optional[dict] = None
    # the deferred weight gradient's fold operands (:func:`_dw_fold_operands`: the call's loop labels, their FP32 label
    # residuals, the launched ``X`` and its row map); ``backward_loss`` folds them in the deferred cast
    dw_fold: dict | None = None

    def backward(self, grad=None, *, grad_weight_dtype=torch.bfloat16, backend=None):
        """``(dX, dW)`` of this forward through :func:`backward_loss` (``grad`` = the upstream scalar, ``None`` = 1)."""
        if self.loss is None:
            raise ValueError(
                "ForwardResult.backward belongs to the loss entry (use backward_logprob)"
            )
        return backward_loss(
            self.dx_acc,
            self.dw_acc,
            grad,
            grad_weight_dtype=grad_weight_dtype,
            backend=self.backend if backend is None else backend,
            row_index=self.row_index,
            num_rows=self.num_rows,
            dz_last=self.dz_last,
            x_last=self.x_last,
            x_src=self.x_src,
            x_idx=self.x_idx,
            row_valid=self.row_valid,
            gemm_tuning=self.gemm_tuning,
            dw_fold=self.dw_fold,
        )


@dataclass
class KeptForwardResult(ForwardResult):
    """:class:`ForwardResult` of :func:`forward_logprob_keep`: ``logits`` holds the kept BF16 logits, one
    ``[rows_c, V]`` view per chunk, for :func:`backward_logprob_keep` (which overwrites them with ``dz``); ``None``
    when nothing was launched (no row, or every row ignored).  ``labels_c``: the labels the forward bound (the
    valid rows' labels in ``row_index`` order when compacted), and ``row_valid``: the forward's bool ``[T]`` valid-row
    mask of a compacted call that counted its rows (``None`` otherwise) -- the autograd entries save both for the
    kept backward, which then forms neither again (``_labels_c`` / ``_row_valid`` of :func:`backward_logprob_keep`)."""

    logits: Optional[tuple] = None
    labels_c: Optional[torch.Tensor] = None
    row_valid: Optional[torch.Tensor] = None


def _kept_result(result: ForwardResult, logits: Optional[tuple]) -> KeptForwardResult:
    return KeptForwardResult(
        **{f.name: getattr(result, f.name) for f in fields(result)}, logits=logits
    )


def _zero_accumulator(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """An FP32 zero accumulator of ``shape`` without its storage: a stride-0 view of one zero element.  A call that
    launches no gradient GEMM (:func:`_empty_forward`) returns it as ``dw_acc``, so no FP32 ``[V, H]`` buffer lives
    from the forward to the backward."""
    return torch.zeros((), dtype=torch.float32, device=device).expand(shape)


def _is_zero_accumulator(acc: torch.Tensor) -> bool:
    """``acc`` is a :func:`_zero_accumulator` (every stride 0, at least one element)."""
    return acc.numel() > 0 and all(s == 0 for s in acc.stride())


def _zero_gradient(
    acc: torch.Tensor, grad: Optional[torch.Tensor], out_dtype: torch.dtype
) -> torch.Tensor:
    """``cast(g * 0)`` of a :func:`_zero_accumulator` in a new ``out_dtype`` tensor of its shape, without reading or
    materializing the FP32 accumulator: the bits :func:`scale_cast` gives for a zero FP32 accumulator (``+0``, ``-0``
    for a negative ``g``, NaN for a non-finite one).  The product is formed in FP32 and cast once, as there, so a
    finite ``g`` beyond the BF16 range still gives a signed zero."""
    if out_dtype not in GRAD_WEIGHT_DTYPES:
        raise ValueError("the cast produces bfloat16 or float32")
    zero = torch.zeros((), dtype=torch.float32, device=acc.device)
    if grad is not None:
        zero = zero * grad.detach().reshape(()).to(
            device=acc.device, dtype=torch.float32
        )
    return torch.empty(acc.shape, dtype=out_dtype, device=acc.device).copy_(zero)


def _empty_forward(
    problem: Problem,
    X: torch.Tensor,
    *,
    need_dx: bool,
    need_dw: bool,
    row_index: Optional[torch.Tensor] = None,
    row_valid: Optional[torch.Tensor] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    backend: str = "cake",
) -> ForwardResult:
    """Zeros without binding or launching: ``T == 0``, or every row ignored (``row_index`` empty).

    ``fuse_dw_cast`` / ``dx_finalize`` are the call's switches (``None`` = the documented default), so the memory
    report records the form the caller asked for, as a launched call's would.  ``backend``: the call's, kept on the
    result for :meth:`ForwardResult.backward`.  The loss entry's ``dw_acc`` is a zero accumulator without ``[V, H]``
    storage (:func:`_zero_accumulator`): the backward forms the zero weight gradient in the output dtype, and the
    memory report counts the accumulator's one FP32 element."""
    device = X.device
    T = int(problem.num_rows)
    memory = memory_report(
        T,
        problem.hidden,
        problem.vocab,
        problem.chunk,
        entry=problem.entry,
        need_dx=need_dx,
        need_dw=need_dw,
        grad_weight_dtype=problem.grad_weight_dtype,
        return_logp=True,
        valid_rows=None if row_index is None else 0,
        fuse_dw_cast=fuse_dw_cast,
        dx_finalize=dx_finalize,
    )
    if problem.entry == "loss" and "dW_acc" in memory["accumulators"]:
        memory["accumulators"]["dW_acc"] = 4  # the zero accumulator's one element
        memory["accumulator_bytes"] = sum(memory["accumulators"].values())
    zeros = torch.zeros((T,), dtype=torch.float32, device=device)
    if problem.entry == "loss":
        return ForwardResult(
            loss=torch.zeros((), dtype=torch.float32, device=device),
            logp=zeros,
            dx_acc=torch.zeros((0, problem.hidden), dtype=torch.float32, device=device)
            if need_dx
            else None,
            dw_acc=_zero_accumulator((problem.vocab, problem.hidden), device)
            if need_dw
            else None,
            memory=memory,
            backend=backend,
            row_index=row_index,
            row_valid=row_valid,
            num_rows=T,
        )
    return ForwardResult(
        loss=None,
        logp=zeros,
        lse=zeros.clone(),
        memory=memory,
        row_index=row_index,
        num_rows=T,
    )


def _resolve_compact(compact_rows) -> bool:
    return compact_rows_default() if compact_rows is None else bool(compact_rows)


def _resolve_hidden_count(hidden_count) -> bool:
    return hidden_count_default() if hidden_count is None else bool(hidden_count)


def _hidden_count(
    problem: Problem,
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    backend: str,
    compact: bool,
    stats: bool,
    hidden_count: bool,
    loss_weights: Optional[torch.Tensor] = None,
    loss_call: bool = False,
) -> Optional[_HiddenCount]:
    """The hidden valid-row count prologue of a compacted ``cake`` call when the switch (``hidden_count``, resolved by
    the caller) is on and the call is eligible (:func:`hidden_count_eligible`); ``None`` = the shipped
    :func:`valid_rows` path.  ``loss_weights``: the zero-weight split (:func:`gradient_index`).  ``loss_call``: a call of
    the loss entry without the zero-weight split (:func:`hidden_count_chunks_admit`)."""
    if not (compact and backend == "cake" and hidden_count):
        return None
    rows, chunk = int(problem.num_rows), int(problem.chunk)
    if not hidden_count_chunks_admit(rows, chunk, loss_call=loss_call):
        return None  # the chunk rule of :func:`hidden_count_eligible`, ahead of the record lookup
    module_name, record = record_for(X.device)
    if not hidden_count_eligible(
        problem, X, record, module_name, stats=stats, loss_call=loss_call
    ):
        return None
    return _hidden_count_begin(
        problem,
        X,
        W,
        labels,
        record=record,
        module_name=module_name,
        stats=stats,
        loss_weights=loss_weights,
    )


def _hidden_count_temperature(
    problem: Problem,
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    backend: str,
    compact: bool,
    hidden_count: bool,
    temperature: TemperatureForm,
) -> Optional[_HiddenCount]:
    """:func:`_hidden_count` of a log-probability forward with a temperature (``temperature``: the call's resolved form,
    :func:`_resolve_temperature`; the problem records that it has one): the device-count GEMM with the statistics in
    its temperature form (:func:`hidden_count_eligible_temperature`)."""
    if temperature is None or not problem.temperature:
        raise ValueError("the temperature form and the problem disagree")
    if not (compact and backend == "cake" and hidden_count):
        return None
    rows, chunk = int(problem.num_rows), int(problem.chunk)
    if rows <= 0 or (rows + chunk - 1) // chunk < HIDDEN_COUNT_MIN_CHUNKS:
        return None  # the chunk rule of :func:`hidden_count_eligible`, ahead of the record lookup
    module_name, record = record_for(X.device)
    if not hidden_count_eligible_temperature(
        problem, X, record, module_name, stats=True
    ):
        return None
    return _hidden_count_begin_temperature(
        problem,
        X,
        W,
        labels,
        record=record,
        module_name=module_name,
        stats=True,
        temperature=temperature,
    )


def forward_loss(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str = "ce",
    loss_div=None,
    infer_logp: Optional[torch.Tensor] = None,
    loss_weights: Optional[torch.Tensor] = None,
    ratio_cap: float = 2.0,
    ratio_weight: str = "masked",
    topk_ids: Optional[torch.Tensor] = None,
    topk_infer_logp: Optional[torch.Tensor] = None,
    tail_infer_prob: Optional[torch.Tensor] = None,
    fp32_logits: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    need_dx: bool = True,
    need_dw: bool = True,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    return_logp: bool = True,
    _one_chunk_count: bool = True,
) -> ForwardResult:
    """Forward of the loss entry: ``loss`` (FP32 scalar), ``logp`` (FP32 ``[T]``) and the
    FP32 gradient accumulators ``dx_acc`` / ``dw_acc`` of the trainable inputs.

    The first call for an input binding validates and binds through
    :func:`prepare_lm_head_det_loss` and launches through the templated binding it
    remembers (:data:`BINDING_CACHE`); later calls with the same binding take
    the remembered launches directly.  A call without rows returns
    loss 0, an empty ``logp`` and zero accumulators without binding or launching.
    ``compact_rows`` (default :func:`compact_rows_default`) chunks over the valid
    rows only: ``logp`` comes back scattered to ``[T]``, ``dx_acc`` is the compact
    ``[T_v, H]`` (``row_index`` / ``num_rows`` of the result restore ``[T, H]``
    through :func:`backward_loss`); every row ignored returns zeros without
    binding or launching.  ``fuse_dw_cast`` (default :func:`fuse_dw_cast_default`):
    the last chunk's weight-gradient GEMM is deferred to :func:`backward_loss`
    (``dw_acc`` holds the chunks before it, ``None`` for a one-chunk call; the
    result carries that chunk's operands ``dz_last`` / ``x_last`` / ``x_src`` /
    ``x_idx``).  ``dx_finalize`` (default :func:`dx_finalize_default`, resolved
    once here) adds a sliced dX GEMM's slabs with the ``slab_sum`` kernel and, on
    a compacted call, keeps the valid-row mask (``row_valid``) for
    :func:`backward_loss`'s one-pass scatter of ``dX``.  ``dw_stream`` (default
    ``None`` = ``"auto"``, :func:`dw_stream_mode`) places each chunk's
    weight-gradient accumulate on the per-device side stream (``True`` every
    multi-chunk call, ``False`` never, ``"auto"`` calls of
    :data:`DW_STREAM_MIN_CHUNKS` chunks or more).  ``hidden_count`` (default
    :func:`hidden_count_default`) runs a compacted call's valid-row count on the
    device.  ``gemm_tuning`` (default :func:`gemm_tuning_default`) pins GEMM
    knobs explicitly; the result carries it for the deferred weight gradient.
    ``_one_chunk_count=False`` (the autograd entry's calls inside a non-reentrant
    ``torch.utils.checkpoint``): a one-chunk call keeps the host count
    (:func:`hidden_count_chunks_admit` without the loss entry's row window).

    Zero-weight rows (a compacted policy call, :func:`zero_weight_split`): the chunk loop runs over the gradient rows
    ``(labels >= 0) & (loss_weights != 0)`` only (``row_index``, ``row_valid``, ``dx_acc`` and the deferred operands
    are theirs); the zero-weight rows contribute exact zeros to ``dX`` and ``dW``.  The loss follows
    :func:`zero_weight_loss_mode` (``"exact"``: the bits of the call without the split,
    :func:`_zero_weight_exact_loss`).  ``return_logp`` (default ``True``): their ``logp`` comes from a logp-only pass
    of the log-probability forward (:func:`_zero_weight_logp`); ``False`` skips that pass and leaves their ``logp`` at
    0 (the loss autograd entry without ``return_logp``).  Both row counts come back in the call's one count readback.
    The memory rule (:func:`zero_weight_plan`, host-only on those counts): the split's chunk loop runs at most the dX K
    slices per chunk of the call without the split, and a call whose predicted split peak
    (:func:`zero_weight_memory`) exceeds its predicted peak without the split runs without it.
    A call whose valid rows all have zero weight launches no gradient GEMM and returns zero accumulators, as a call
    without valid rows.
    """
    if cake_policy.requested(objective, ratio_cap, ratio_weight, topk_ids, topk_infer_logp, tail_infer_prob, fp32_logits):
        from . import cake_backend_opt_in

        return cake_backend_opt_in.forward_loss(
            X, W, labels, objective=objective, loss_div=loss_div,
            infer_logp=infer_logp, loss_weights=loss_weights,
            ratio_cap=ratio_cap,
            ratio_weight=ratio_weight,
            topk_ids=topk_ids,
            topk_infer_logp=topk_infer_logp,
            tail_infer_prob=tail_infer_prob,
            fp32_logits=fp32_logits,
            need_dx=need_dx,
            need_dw=need_dw,
            _one_chunk_count=_one_chunk_count,
            chunk_size=chunk_size, return_logp=return_logp,
            grad_weight_dtype=grad_weight_dtype, backend=backend,
            compact_rows=compact_rows, fuse_dw_cast=fuse_dw_cast,
            dx_finalize=dx_finalize, dw_stream=dw_stream,
            hidden_count=hidden_count, gemm_tuning=gemm_tuning,
        )
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        objective=objective,
        loss_div=loss_div,
        infer_logp=infer_logp,
        loss_weights=loss_weights,
        chunk_size=chunk_size,
        grad_weight_dtype=grad_weight_dtype,
        entry="loss",
    )
    stream_mode = dw_stream_mode(dw_stream)
    tuning = _resolve_gemm_tuning(gemm_tuning)
    T = problem.num_rows
    if T == 0:
        return _empty_forward(
            problem,
            X,
            need_dx=need_dx,
            need_dw=need_dw,
            fuse_dw_cast=fuse_dw_cast,
            dx_finalize=dx_finalize,
            backend=backend,
        )
    fused_dx = bool(
        need_dx and _resolve_dx_finalize(dx_finalize)
    )  # resolved once per call; the backward follows it through row_valid
    compact = _resolve_compact(compact_rows)
    # tensors on another device: the plain path raises the placement error
    split = (
        zero_weight_split(problem, compact)
        and loss_weights is not None
        and loss_weights.device == labels.device == X.device
    )
    hc = _hidden_count(
        problem,
        X,
        W,
        labels,
        backend=backend,
        compact=compact,
        stats=True,
        hidden_count=_resolve_hidden_count(hidden_count),
        loss_weights=loss_weights if split else None,
        loss_call=_one_chunk_count and not split,
    )
    zero_index = None
    if hc is not None:
        # the hidden valid-row count: chunk 0's gather and logits GEMM are queued; the count arrives through the pinned cell
        row_index = hc.row_index()
        row_valid = hc.valid if (row_index is not None and fused_dx) else None
        zero_index = hc.zero_index() if split else None
    elif split:
        row_index, row_valid, zero_index = gradient_rows(
            labels, loss_weights, mask=fused_dx
        )
    else:
        row_index, row_valid = (
            valid_rows(labels, mask=fused_dx) if compact else (None, None)
        )
    zero_rows = 0 if zero_index is None else int(zero_index.numel())
    fuse = bool(need_dw and _resolve_fuse(fuse_dw_cast))
    dx_cap: Optional[int] = None
    zero_order = zero_arena = False
    if zero_rows:
        # the memory rule, on the host from the two counts: the split's chunk loop runs at most the dX K slices per
        # chunk of the call without the split, and the call splits only when the split's predicted peak stays within
        # that call's (else it runs that call: its valid-row index from the counts, no further synchronization; the
        # hidden count's queued chunk-0 work is dropped)
        grad_rows = 0 if row_index is None else int(row_index.numel())
        zplan = zero_weight_plan(
            problem,
            X.device,
            grad_rows=grad_rows,
            zero_rows=zero_rows,
            backend=backend,
            need_dx=need_dx,
            need_dw=need_dw,
            fuse_dw_cast=fuse,
            dx_finalize=fused_dx,
            hidden_count=hc is not None,
            return_logp=bool(return_logp),
            exact_loss=zero_weight_loss_mode() == "exact",
            tuning=tuning,
        )
        if zplan["split"]:
            dx_cap, zero_order = zplan["dx_slices_cap"], bool(zplan["zero_first"])
            zero_arena = bool(zplan["pass_arena"])
        else:
            hc = None
            row_index, row_valid = _valid_rows_of_count(
                labels, grad_rows + zero_rows, mask=fused_dx
            )
            zero_index, zero_rows = None, 0
    exact = bool(zero_rows) and zero_weight_loss_mode() == "exact"
    # Where the zero-weight rows' logp-only pass runs (:func:`zero_weight_memory`'s ``zero_first``): ahead of the chunk
    # loop when its chunk buffers go into the loop's FP32 dW accumulator (``pass_arena``, below) or the loop defers its
    # last chunk; else after the loop / in place of it (no chunk loop: every valid row has zero weight), in the loop's
    # freed chunk buffers, with ``hc`` released -- the two passes' chunk buffers never coexist and the pass adds no
    # allocator segment.  With the hidden count and ``fuse`` the pass runs where the model predicts the lower peak: ahead
    # of the loop next to chunk 0's buffers (``chunk0_alive``, counted in the memory report's peak) or after it next to
    # the accumulators and the deferred chunk's ``dz`` rows.
    zero_pass = bool(zero_rows and return_logp)
    zero_first = zero_pass and zero_order
    chunk0_alive = zero_first and hc is not None
    no_loop = (
        row_index is not None and row_index.numel() == 0
    )  # every row ignored (or of zero weight)
    valid_count = None if row_index is None else int(row_index.numel())
    common = dict(
        objective=objective,
        loss_div=problem.loss_div,
        infer_logp=infer_logp,
        loss_weights=loss_weights,
        chunk_size=chunk_size,
        need_dx=need_dx,
        need_dw=need_dw,
        grad_weight_dtype=grad_weight_dtype,
    )
    # the exact loss of a zero-weight split: the chunk loop keeps its loss terms and hands their two buffers over
    terms: Optional[dict] = {} if exact else None
    cache = BINDING_CACHE
    key = None
    binding = None
    # the pass arena below (the loop's FP32 weight-gradient accumulator, allocated ahead of the logp-only pass)
    with_arena = bool(zero_arena and zero_first and backend == "cake")
    if backend == "cake" and not no_loop:
        if cache.enabled:
            key = forward_binding_key(
                X,
                W,
                labels,
                entry="loss",
                valid_rows=valid_count,
                fuse_dw_cast=fuse,
                gemm_tuning=tuning,
                dx_finalize=fused_dx,
                hidden_count=hc is not None,
                **common,
            )
            if dx_cap is not None:  # the split's capped dX slice counts
                key += ("dx_slices_cap", int(dx_cap))
            binding = cache.lookup(key)
        if binding is None and with_arena:
            # a call that misses the cache prepares its binding (below) before the arena exists, so the runner's
            # workspace and the arena never coexist
            runner = prepare_lm_head_det_loss(
                X,
                W,
                labels,
                entry="loss",
                backend=backend,
                compact_rows=False if row_index is None else row_index,
                fuse_dw_cast=fuse,
                gemm_tuning=tuning,
                dx_finalize=fused_dx,
                dw_stream=stream_mode,
                dx_slices_cap=dx_cap,
                _template_only=True,
                **common,
            )
            binding = _Binding.from_runner(runner, hc)
            del runner
            if key is not None:
                cache.remember(key, binding)
    # Ahead of a loop that keeps the FP32 weight-gradient accumulator (``pass_arena``, :func:`zero_weight_memory`): the
    # accumulator is allocated first and the pass's chunk buffers are views of it (:func:`_arena_views`; the loop writes
    # it before reading it), so the reserved peak stays within the plain call's.
    arena = (
        torch.empty(
            (problem.vocab, problem.hidden), dtype=torch.float32, device=X.device
        )
        if with_arena
        else None
    )
    zero_logp = (
        _zero_weight_logp(
            problem,
            X,
            W,
            labels,
            zero_index,
            backend=backend,
            gemm_tuning=tuning,
            arena=arena,
        )
        if zero_first
        else None
    )
    if no_loop:
        hc = None
        result = _empty_forward(
            problem,
            X,
            need_dx=need_dx,
            need_dw=need_dw,
            row_index=row_index,
            row_valid=row_valid,
            fuse_dw_cast=fuse_dw_cast,
            dx_finalize=fused_dx,
            backend=backend,
        )
        if exact:
            # the plain path's reduction of the zero-weight rows' terms (their weights): its bits on either backend
            result.loss = _zero_weight_exact_loss(
                problem, None, row_index, zero_index, loss_weights, backend=backend
            ).reshape(())
        if zero_pass and not zero_first:
            zero_logp = _zero_weight_logp(
                problem, X, W, labels, zero_index, backend=backend, gemm_tuning=tuning
            )
        return _with_zero_weight_rows(
            result, zero_index, zero_logp, chunk0_alive=chunk0_alive, exact=exact
        )
    if binding is not None:
        memory = binding.memory
    else:
        runner = prepare_lm_head_det_loss(
            X,
            W,
            labels,
            entry="loss",
            backend=backend,
            compact_rows=False if row_index is None else row_index,
            fuse_dw_cast=fuse,
            gemm_tuning=tuning,
            dx_finalize=fused_dx,
            dw_stream=stream_mode,
            dx_slices_cap=dx_cap,
            _template_only=backend == "cake",
            **common,
        )
        if backend == "cake":
            # The first call launches through the templated binding too: its per-call temporaries come from the caching
            # allocator, so the deferred ``dz`` rows keep the chunk buffer alive and nothing else -- a view into the
            # runner's single workspace allocation would pin the whole workspace until the backward.  The runner (and
            # its workspace) is dropped here; only the binding survives.
            binding = _Binding.from_runner(runner, hc)
            del runner
            if key is not None:
                cache.remember(key, binding)
            memory = binding.memory
        else:
            if terms is not None:
                _keep_runner_terms(runner)
            loss, logp = runner.forward()
            dx_acc, dw_acc = runner.dx_acc, runner.dw_acc
            deferred = _deferred_operands(runner.plan, runner.tensors, labels)
            memory = runner.memory
            if terms is not None:
                terms.update(
                    term=runner.tensors["term"],
                    loss_weights=runner.tensors["loss_weights"],
                )
            del runner
    if binding is not None:
        loss, logp, dx_acc, dw_acc, deferred = binding.forward(
            X,
            W,
            labels,
            infer_logp,
            loss_weights,
            row_index,
            hc,
            stream_mode,
            capture=terms,
            dw_acc=arena,
        )
    hc = arena = None
    if terms is not None:
        # after the binding's per-call buffers went back to the allocator: only the two term buffers remain of them
        loss = _zero_weight_exact_loss(
            problem, terms, row_index, zero_index, loss_weights, backend=backend
        )
        terms = None
    if zero_pass and not zero_first:
        zero_logp = _zero_weight_logp(
            problem, X, W, labels, zero_index, backend=backend, gemm_tuning=tuning
        )
    dz_last, x_last, x_src, x_idx, dw_fold = deferred
    return _with_zero_weight_rows(
        ForwardResult(
            loss=loss.reshape(()),
            logp=scatter_rows(logp, row_index, T),
            dx_acc=dx_acc,
            dw_acc=dw_acc,
            memory=memory,
            backend=backend,
            row_index=row_index,
            row_valid=row_valid,
            num_rows=T,
            dz_last=dz_last,
            x_last=x_last,
            x_src=x_src,
            x_idx=x_idx,
            gemm_tuning=tuning,
            dw_fold=dw_fold,
        ),
        zero_index,
        zero_logp,
        chunk0_alive=chunk0_alive,
        exact=exact,
        deferred_alive=zero_pass and not zero_first and fuse,
    )


def _keep_runner_terms(runner: "LmHeadDetLossRunner") -> None:
    """A prepared (``reference`` backend) runner of a zero-weight split's chunk loop that keeps its loss terms
    (:func:`_term_rows`): its ``row_finalize`` / ``loss_reduce`` host values re-formed with ``keep_terms``."""
    t = runner.tensors
    t["keep_terms"] = True
    for key in runner.forward_order:
        if key[0] in ("row_finalize", "loss_reduce"):
            runner.values[key] = stage_values(key[0], t, runner.plan, key[1])


def _zero_weight_exact_loss(
    problem: Problem,
    terms: Optional[dict],
    row_index: torch.Tensor,
    zero_index: torch.Tensor,
    loss_weights: torch.Tensor,
    *,
    backend: str,
) -> torch.Tensor:
    """The FP32 ``[1]`` loss of a zero-weight split, bitwise the loss of the same call without the split.

    The plain path reduces the per-row terms ``term_t = w_t * min(ratio_t, 2)`` of the valid rows in its chunks of the
    valid rows: ``loss_reduce`` per chunk (one CTA; each thread sums its 16 terms of each 4096-row block by a pairwise
    tree, then a warp butterfly and a cross-warp butterfly, then the chunk sum goes into the binary counter of chunk
    sums ``loss_acc`` -- a pairwise tree over the chunks -- and the last chunk stores ``0 - total``).
    This forms that array: ``term_v [T_v]`` (``T_v = |G| + |Z|``, the valid rows in ascending order) holds each
    gradient row's term -- the chunk loop's own ``row_finalize`` value (``terms``: chunk 0's in ``term``, chunk
    ``c >= 1``'s at ``loss_weights[(c - 1) C + r]``, :func:`_term_rows`) -- at its position among the valid rows,
    ``k + |{z < g_k}|``, and each zero-weight row's weight (``+0`` / ``-0``) at ``j + |{g < z_j}|``: the term the plain
    path's ``row_finalize`` forms for that row (``w * clipped`` with ``clipped`` in ``[0, 2]`` -- a NaN or infinite
    ratio clips to 2 -- so ``+-0`` with the weight's sign).  Then the shipped ``loss_reduce`` runs over the plain path's
    chunks of ``term_v`` (``plan_chunks(T_v, C)``: the same ``rows_c`` and first / last flags) on this call's stream:
    every thread adds the same values in the same order, so every partial sum, the accumulator and the rounding are the
    plain path's.  ``terms`` ``None``: no gradient row.  The ``reference`` backend runs its own ``loss_reduce`` over the
    same chunks (the plain reference path's bits).  Temporaries: ``term_v`` (``4 T_v`` bytes), the gradient rows'
    positions (``8 |G|``), then the zero-weight rows' positions and weights (``12 |Z|``)."""
    device = zero_index.device
    n_g = 0 if row_index is None else int(row_index.numel())
    n_z = int(zero_index.numel())
    n_v = n_g + n_z
    chunk = int(problem.chunk)
    ar = _split_arange(device, max(n_g, n_z))
    term_v = torch.empty((n_v,), dtype=torch.float32, device=device)
    weights = loss_weights.detach().index_select(0, zero_index)
    if n_g:
        # the k-th gradient row's position among the valid rows: k + (zero-weight rows ahead of it)
        pos = torch.searchsorted(zero_index, row_index)
        pos.add_(ar[:n_g]).sub_(1)
        head = min(chunk, n_g)
        term_v.index_copy_(0, pos[:head], terms["term"][:head])
        if n_g > head:
            term_v.index_copy_(0, pos[head:], terms["loss_weights"][: n_g - head])
        del pos
        terms.clear()
        pos = torch.searchsorted(row_index, zero_index)
        pos.add_(ar[:n_z]).sub_(1)
        term_v.index_copy_(0, pos, weights)
        del pos
    else:
        term_v.copy_(weights)
    del weights
    acc = _loss_acc(torch.empty((LOSS_ACC_WORDS,), dtype=torch.float32, device=device))
    out = torch.empty((1,), dtype=torch.float32, device=device)
    chunks = plan_chunks(n_v, chunk)
    scalars = dict(
        mode=int(problem.mode),
        loss_div=float(problem.loss_div) if problem.loss_div is not None else 1.0,
    )

    def chunk_values(i: int) -> dict[str, Any]:
        row0, rows_c = chunks[i]
        return dict(
            term=term_v[row0 : row0 + rows_c],
            loss_acc=acc,
            loss_out=out,
            rows_c=int(rows_c),
            first_chunk=int(i == 0),
            last_chunk=int(i == len(chunks) - 1),
            **scalars,
        )

    if backend == "reference":
        for i in range(len(chunks)):
            ReferenceEngine.loss_reduce(chunk_values(i))
        return out
    module_name, record = record_for(device)
    record_abi(record)
    geometry = Geometry.from_record(record)
    index = int(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    with _ffi_stream_context(index):
        for i in range(len(chunks)):
            values: dict[str, Any] = {name: None for name in COMMON_TENSORS}
            values.update({name: 0 for name in COMMON_SCALARS})
            values.update(chunk_values(i))
            launch, arguments = _eager_launch(
                record, module_name, "loss_reduce", values, device, geometry
            )
            if launch.prepare is not None:
                launch.prepare(*arguments)
            launch.entry(*arguments)
    return out


def _zero_weight_logp(
    problem: Problem,
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    zero_index: torch.Tensor,
    *,
    backend: str,
    gemm_tuning: dict[str, dict[str, Any]],
    arena: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict]:
    """``(logp, memory)`` of the zero-weight rows ``zero_index`` of a loss call: the log-probability forward's chunk
    loop compacted to those rows (:func:`_forward_logprob_rows`: ``gemm_logits_lbl`` + ``row_finalize`` where
    registered, chunk-bounded buffers, the call's ``chunk_size`` and logits GEMM knobs, no count, no host
    synchronization).  ``logp`` is compact (``[|Z|]``); per row the same logits and row-statistics arithmetic as the
    loss path's, so the same bits.  ``arena`` (:func:`_arena_views`): the pass's chunk buffers are views of its storage.
    The pass keeps the chunk's rows (``a_extent=False``: no padded A extent, :data:`A_EXTENT_ROWS_BY_ARCH`, which was
    not measured on it)."""
    zproblem = replace(
        problem,
        objective="ce",
        loss_div=None,
        grad_weight_dtype=torch.bfloat16,
        entry="logprob",
    )
    logp, _, memory = _forward_logprob_rows(
        zproblem,
        X,
        W,
        labels,
        zero_index,
        None,
        backend=backend,
        tuning=gemm_tuning,
        lbl=_resolve_logprob_lbl(None),
        arena=arena,
        a_extent=False,
    )
    return logp, memory


# Temporaries of the chunk loop that coexist with the zero-weight rows' logp-only pass in either order: the compaction
# outputs formed before both (:func:`_with_zero_weight_rows`); with ``chunk0_alive`` also the hidden valid-row count's
# chunk-0 buffers (the pass ahead of the loop of a call that defers its last chunk's weight gradient).
_ZERO_PASS_HELD = ("row_index", "row_valid")
_ZERO_PASS_CHUNK0 = ("logits", "stats", "x_c")


def _arena_views(
    arena: Optional[torch.Tensor],
    specs: dict[str, tuple[tuple[int, ...], torch.dtype]],
) -> Optional[dict[str, torch.Tensor]]:
    """``name -> view`` of ``arena``'s storage for each ``(shape, dtype)`` of ``specs`` (offsets 256-byte aligned), or
    ``None`` when they do not fit (or without ``arena``).  The arena is the FP32 ``[V, H]`` weight-gradient accumulator
    of a zero-weight split's chunk loop, allocated ahead of the logp-only pass (:func:`forward_loss`): an empty tensor
    the loop writes before it reads it, so the pass's chunk buffers live in it and the pass leaves no freed allocator
    segment the loop's larger allocations cannot reuse."""
    if arena is None:
        return None
    raw = arena.reshape(-1).view(torch.uint8)
    views, offset = {}, 0
    for name, (shape, dtype) in specs.items():
        size = math.prod(shape) * dtype.itemsize
        if offset + size > raw.numel():
            return None
        views[name] = raw[offset : offset + size].view(dtype).view(shape)
        offset += -(-size // 256) * 256
    return views


def _carved_bytes(layout: dict) -> int:
    """The arena bytes :func:`_arena_views` takes for the chunk buffers of ``layout`` (:func:`workspace_layout`)."""
    return sum(
        -(-int(layout[name][1]) // 256) * 256
        for name in _ZERO_PASS_CHUNK0
        if name in layout
    )


def _with_zero_weight_rows(
    result: Any,
    zero_index: Optional[torch.Tensor],
    zero_logp: Optional[tuple[torch.Tensor, dict]],
    *,
    chunk0_alive: bool = False,
    exact: bool = False,
    deferred_alive: bool = False,
) -> Any:
    """A loss forward's result with its zero-weight rows: their ``logp`` (when the logp-only pass ran) scattered into
    the ``[T]`` output, and the memory report's ``zero_weight_rows`` / ``zero_weight_logp_temporary_bytes`` /
    ``zero_weight_loss_mode`` (only when the call had zero-weight rows) and, with the exact loss,
    ``zero_weight_exact_loss_temporary_bytes`` (:func:`_zero_weight_exact_loss`).  With the pass, the report's
    ``peak_temporary_bytes`` is the larger of the chunk loop's and the pass's phase -- its own temporaries plus the
    loop's that coexist with them (the compaction outputs; with ``chunk0_alive``, the pass ran ahead of the loop while
    the hidden valid-row count held chunk 0's logits / statistics / gather buffers, which count too; with
    ``deferred_alive``, the pass ran after a loop whose deferred last chunk keeps its ``dz`` rows, ``saved_dz_bytes``,
    and the operands its cast folds, ``saved_fold_bytes``, which count too)."""
    if zero_index is None:
        return result
    memory = dict(result.memory or {})
    n_z = int(zero_index.numel())
    n_g = 0 if result.row_index is None else int(result.row_index.numel())
    memory["zero_weight_rows"] = n_z
    memory["zero_weight_loss_mode"] = "exact" if exact else "regroup"
    if exact:
        memory["zero_weight_exact_loss_temporary_bytes"] = 4 * (n_g + n_z) + max(
            8 * n_g, 12 * n_z
        )
    zero_temp = 0 if zero_logp is None else int(zero_logp[1].get("temporary_bytes", 0))
    memory["zero_weight_logp_temporary_bytes"] = zero_temp
    if zero_logp is not None:
        temporary = memory.get("temporary") or {}
        held = sum(int(temporary.get(name, 0)) for name in _ZERO_PASS_HELD)
        if chunk0_alive:
            held += sum(int(temporary.get(name, 0)) for name in _ZERO_PASS_CHUNK0)
        if deferred_alive:
            # the deferred chunk's dz rows and the operands its cast folds (:func:`_saved_fold_bytes`)
            held += int(memory.get("saved_dz_bytes", 0)) + int(
                memory.get("saved_fold_bytes", 0)
            )
        loop = int(memory.get("peak_temporary_bytes", memory.get("temporary_bytes", 0)))
        memory["zero_weight_logp_phase_bytes"] = zero_temp + held
        memory["peak_temporary_bytes"] = max(loop, zero_temp + held)
    result.memory = memory
    if zero_logp is not None:
        result.logp.index_copy_(0, zero_index, zero_logp[0])
    return result


def _eager_fold_values(fold: dict[str, Any], H: int) -> dict[str, Any]:
    """The fold operands of the scatter cast's fold program (:func:`scale_cast_scatter`; ``fold`` of
    :func:`cast_fold_operands`): the int64 labels, the FP32 label residuals and the contiguous BF16 ``[V, H]`` head
    covering the rows ``[lo, hi)``, the head's rows ``V`` and the rows."""
    labels_f, rlab_f, W_f = fold["labels"], fold["rlab"], fold["W"]
    fold_hi = int(fold["hi"])
    if (
        labels_f.dtype != torch.int64
        or rlab_f.dtype != torch.float32
        or W_f.dtype != torch.bfloat16
        or labels_f.numel() < fold_hi
        or rlab_f.numel() < fold_hi
        or W_f.ndim != 2
        or int(W_f.shape[1]) != H
        or not (
            labels_f.is_contiguous() and rlab_f.is_contiguous() and W_f.is_contiguous()
        )
    ):
        raise ValueError(
            "the fold takes the int64 labels, the FP32 residuals and the contiguous BF16 [V, H] head"
        )
    return dict(
        labels=labels_f,
        rlab=rlab_f,
        W=W_f,
        V=int(W_f.shape[0]),
        fold_lo=int(fold["lo"]),
        fold_hi=fold_hi,
    )


def scale_cast(
    acc: torch.Tensor,
    grad: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    *,
    backend: str = "cake",
) -> torch.Tensor:
    """``cast(g * acc)`` into a new tensor of ``out_dtype`` (one rounding); ``acc`` is never written.

    The single fp32 -> output cast of the backward, for ``dW`` and ``dX`` alike
    (``g`` = the incoming scalar gradient, ``None`` = 1).
    """
    if out_dtype not in GRAD_WEIGHT_DTYPES:
        raise ValueError("the cast produces bfloat16 or float32")
    if not acc.is_contiguous() or acc.dtype != torch.float32:
        raise ValueError("the accumulator must be a contiguous FP32 tensor")
    out = torch.empty(acc.shape, dtype=out_dtype, device=acc.device)
    if acc.numel() == 0:
        return out
    g = (
        _unit_scale(acc.device)
        if grad is None
        else grad.detach().reshape(1).to(device=acc.device, dtype=torch.float32)
    )
    if backend == "reference":
        out.reshape(-1).copy_(acc.reshape(-1) * g)
        return out
    module_name, record = record_for(acc.device)
    record_abi(record)
    geometry = Geometry.from_record(record)
    stage = "scale_cast_f32" if out_dtype == torch.float32 else "scale_cast_bf16"
    if acc.numel() % geometry.cast_vec:
        raise ValueError(f"the cast needs a multiple of {geometry.cast_vec} elements")
    index = (
        acc.device.index
        if acc.device.index is not None
        else torch.cuda.current_device()
    )
    num_vecs = int(acc.numel() // geometry.cast_vec)
    values: dict[str, Any] = dict(_EAGER_BASE)
    values.update(
        acc=acc.reshape(-1), g=g, out=out.reshape(-1), num_vecs=num_vecs, loss_div=1.0
    )
    launch, arguments = _eager_launch(
        record,
        module_name,
        stage,
        values,
        acc.device,
        geometry,
        form=(_EAGER_FORMED, module_name, stage, int(index), num_vecs),
    )
    with _ffi_stream_context(int(index)):
        if launch.prepare is not None:
            launch.prepare(*arguments)
        launch.entry(*arguments)
    return out


def scale_cast_scatter(
    acc: torch.Tensor,
    grad: Optional[torch.Tensor],
    row_index: torch.Tensor,
    scan: torch.Tensor,
    num_rows: int,
    *,
    backend: str = "cake",
    fold: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """``scatter_rows(bf16(g * acc), row_index, num_rows)`` as ONE new BF16 ``[num_rows, H]`` tensor written in one
    pass: ``bf16(g * acc[compact row])`` on the valid rows, exact zeros elsewhere.  ``acc`` is the compact FP32
    ``[T_v, H]`` accumulator (never written), ``row_index`` its ascending int64 original rows, ``scan`` the inclusive
    int32 count of valid rows (``cumsum(labels >= 0)``: ``scan[r] - 1`` is the compact row of a valid output row
    ``r``, which the kernel validates through ``row_index[scan[r] - 1] == r``), ``g`` = ``grad`` (``None`` = 1).  The
    same FP32 multiply and BF16 rounding as :func:`scale_cast`, so the valid rows are bitwise the flat cast's; every
    output element is written exactly once.  ``T_v == 0`` (every row ignored) is one zero fill: the kernel reads a
    candidate compact row for every output row and would have none.

    ``fold`` (:func:`cast_fold_operands`; the ``cake`` backend only): the compact rows ``[lo, hi)`` whose FP32 label
    residuals no slab sum folded (:func:`cast_fold_rows`).  The fold program (:data:`DX_FINALIZE_FOLD_STAGE`) reads
    such a row's ``acc``, folds ``fma(rlab[r], f32(W[labels[r]]), acc)`` on a row of a label in ``[0, V)`` and a
    nonzero residual -- the fold-alone slab sum's arithmetic and predicate -- and then scales and rounds it: the bits
    of the slab sum's FP32 store cast as before.  ``None`` or an empty range: no row folds, and the program without a
    fold operand (``scale_cast_scatter_bf16``) runs."""
    if acc.dtype != torch.float32 or acc.ndim != 2 or not acc.is_contiguous():
        raise ValueError("the accumulator must be a contiguous FP32 [T_v, H] tensor")
    T_v, H = (int(s) for s in acc.shape)
    num_rows = int(num_rows)
    if (
        row_index.dtype != torch.int64
        or tuple(row_index.shape) != (T_v,)
        or not row_index.is_contiguous()
        or row_index.device != acc.device
    ):
        raise ValueError(
            f"row_index must be a contiguous int64 [{T_v}] tensor on the accumulator's device"
        )
    if (
        scan.dtype != torch.int32
        or tuple(scan.shape) != (num_rows,)
        or not scan.is_contiguous()
        or scan.device != acc.device
    ):
        raise ValueError(
            f"scan must be a contiguous int32 [{num_rows}] tensor on the accumulator's device"
        )
    if T_v > num_rows:
        raise ValueError(
            f"the accumulator has more rows ({T_v}) than the output ({num_rows})"
        )
    out = torch.empty((num_rows, H), dtype=torch.bfloat16, device=acc.device)
    if out.numel() == 0:
        return out
    if T_v == 0:
        out.zero_()
        return out
    g = (
        _unit_scale(acc.device)
        if grad is None
        else grad.detach().reshape(1).to(device=acc.device, dtype=torch.float32)
    )
    if fold is None:
        fold_lo = fold_hi = 0
    else:
        fold_lo, fold_hi = int(fold["lo"]), int(fold["hi"])
        if not 0 <= fold_lo <= fold_hi <= T_v:
            raise ValueError(
                f"the fold rows [{fold_lo}, {fold_hi}) are not compact rows of [0, {T_v})"
            )
    if backend == "reference":
        if fold_hi > fold_lo:
            raise NotImplementedError(
                "the reference backend folds the label residuals in the slab sum"
            )
        out.zero_()
        out.index_copy_(0, row_index, (acc * g).to(torch.bfloat16))
        return out
    module_name, record = record_for(acc.device)
    record_abi(record)
    geometry = Geometry.from_record(record)
    # the fold program when a row folds, else the program without a fold operand
    stage = DX_FINALIZE_FOLD_STAGE if fold_hi > fold_lo else "scale_cast_scatter_bf16"
    if stage not in record:
        raise NotImplementedError(
            f"the registered program {module_name!r} lacks the stage {stage!r}"
        )
    if H % geometry.cast_vec:
        raise ValueError(
            f"the scatter needs a row width of a multiple of {geometry.cast_vec} elements"
        )
    index = (
        acc.device.index
        if acc.device.index is not None
        else torch.cuda.current_device()
    )
    row_vecs = int(H // geometry.cast_vec)
    values: dict[str, Any] = dict(_EAGER_BASE)
    values.update(
        acc=acc,
        g=g,
        scan=scan,
        idx_lo=row_index.view(
            torch.int32
        ),  # the low int32 word of each int64 index (stride 2)
        out=out,
        row_vecs=row_vecs,
        num_rows=num_rows,
        loss_div=1.0,
    )
    # the form: the output rows and the row width, and with a fold the head's rows; the fold rows are per-call slots
    # (:data:`EAGER_CALL_SCALARS`)
    form: tuple = (_EAGER_FORMED, module_name, stage, int(index), row_vecs, num_rows)
    if fold_hi > fold_lo:
        values.update(_eager_fold_values(fold, H))
        form += (int(values["V"]),)
    launch, arguments = _eager_launch(
        record, module_name, stage, values, acc.device, geometry, form=form
    )
    with _ffi_stream_context(int(index)):
        if launch.prepare is not None:
            launch.prepare(*arguments)
        launch.entry(*arguments)
    return out


def finalize_dx(
    acc: torch.Tensor,
    grad: Optional[torch.Tensor],
    row_index: Optional[torch.Tensor],
    row_valid: Optional[torch.Tensor],
    num_rows: Optional[int],
    *,
    backend: str = "cake",
    scan: Optional[torch.Tensor] = None,
    fold: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """The dX output boundary: ``bf16(g * acc)`` restored to the caller's ``[num_rows, H]`` rows.  Every row valid
    (``row_index`` None): :func:`scale_cast`, already one pass over every row.  Compacted rows with the forward's
    valid-row mask (``row_valid``: the fused dX finalize): the inclusive int32 scan -- one ``cumsum``, issued here
    behind the backward's queued GEMMs, on the host for a mask read back to the host (:func:`_row_scan`) -- and one
    :func:`scale_cast_scatter` launch.  Compacted rows without the mask
    (the forward ran with ``dx_finalize=False``): the flat cast, then :func:`scatter_rows`
    (zero fill + ``index_copy_``).  All three produce the same bits.  ``scan`` (the zero-gradient row skip,
    :func:`zero_dlogp_partition`): the inclusive int32 scan of the live rows ``acc`` holds first, already formed
    (``row_valid`` is then not read, no ``cumsum``): one :func:`scale_cast_scatter` launch reads the accumulator's
    live rows only -- its rows past the live count (formed from stale ``dz`` rows by the uncounted dX GEMM) are never
    read -- and writes exact zeros on every other output row.  ``fold`` (:func:`cast_fold_operands`): the scatter cast
    folds the label residuals of the rows no slab sum folded (:func:`scale_cast_scatter`); only the scatter takes it."""
    if fold is not None and int(fold["hi"]) > int(fold["lo"]):
        if row_index is None or (scan is None and row_valid is None):
            raise ValueError("only the compact scatter cast folds label residuals")
    if row_index is not None and scan is not None:
        if num_rows is None:
            raise ValueError(
                "finalize_dx needs num_rows (the caller's T) with row_index"
            )
        return scale_cast_scatter(
            acc, grad, row_index, scan, int(num_rows), backend=backend, fold=fold
        )
    if row_index is None:
        return scale_cast(acc, grad, torch.bfloat16, backend=backend)
    if num_rows is None:
        raise ValueError("finalize_dx needs num_rows (the caller's T) with row_index")
    if row_valid is None:
        return scatter_rows(
            scale_cast(acc, grad, torch.bfloat16, backend=backend),
            row_index,
            int(num_rows),
        )
    if row_valid.dtype != torch.bool or tuple(row_valid.shape) != (int(num_rows),):
        raise ValueError(f"row_valid must be the bool [{int(num_rows)}] valid-row mask")
    scan = _row_scan(row_valid)
    return scale_cast_scatter(
        acc, grad, row_index, scan, int(num_rows), backend=backend, fold=fold
    )


def _flat_cast_folds(plan: Plan) -> bool:
    """Whether ``plan``'s flat dX cast folds the rows of :func:`cast_fold_rows` (an uncompacted plan with a fold
    range): the in-loop cast's key is :data:`DX_CAST_FOLD_STAGE`."""
    if plan.compact or not plan.cast_fold:
        return False
    lo, hi = plan.cast_fold_range
    return hi > lo


def _flat_fold_values(plan: Plan, t: dict[str, Any]) -> dict[str, Any]:
    """The fold operands of the in-loop flat dX cast's fold program (:data:`DX_CAST_FOLD_STAGE`): the call's labels,
    FP32 label residuals and head, the head's rows, the rows :func:`cast_fold_rows` names and the row width in cast
    vectors."""
    lo, hi = cast_fold_rows(plan)
    return dict(
        labels=t["labels"],
        rlab=t["rlab"],
        W=t["W"],
        V=int(plan.problem.vocab),
        fold_lo=int(lo),
        fold_hi=int(hi),
        row_vecs=int(plan.problem.hidden // plan.geometry.cast_vec),
    )


def cast_fold_operands(plan: Plan, t: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The fold operands :func:`finalize_dx` takes from a call's tensors ``t`` (its compact ``labels``, FP32 ``rlab``
    and head ``W``) for the rows :func:`cast_fold_rows` names; ``None`` when the plan folds no row in the cast."""
    if not (plan.cast_fold and plan.compact):
        return None  # no fold, or the in-loop flat cast's (:data:`DX_CAST_FOLD_STAGE`)
    lo, hi = plan.cast_fold_range
    if hi <= lo:
        return None
    return dict(labels=t["labels"], rlab=t["rlab"], W=t["W"], lo=lo, hi=hi)


def dw_cast(
    dz_last: torch.Tensor,
    x_rows: torch.Tensor,
    dw_acc: Optional[torch.Tensor],
    grad: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    *,
    backend: str = "cake",
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    dw_fold: dict[str, Any] | None = None,
) -> torch.Tensor:
    """The deferred last chunk's weight gradient as a new tensor: ``cast(g * (dw_acc + dz_last^T @ x_rows))``, or
    ``cast(g * dz_last^T @ x_rows)`` when ``dw_acc`` is ``None`` (a one-chunk call), through the fused GEMM
    (:data:`DW_CAST_STAGES`); ``dw_acc`` is read, never written (repeatable).  ``dz_last`` BF16 ``[rows, V]``
    contiguous, ``x_rows`` BF16 ``[rows, H]`` with a 16-byte row pitch (else copied), ``g`` = ``grad`` (``None`` = 1).
    ``gemm_tuning`` (default :func:`gemm_tuning_default`): the call's explicit GEMM knobs, whose ``dw`` entry pins this
    GEMM's form (the forward's knobs, ``ForwardResult.gemm_tuning``).  ``dw_fold`` (``ForwardResult.dw_fold``,
    :func:`_dw_fold_operands`): the cast runs its ``_fold`` form, which folds the call's FP32 label residuals into each
    element before the scale (:data:`DW_FOLD_SUFFIX`; the label index of a call of more than
    :data:`DW_FOLD_SCAN_MAX_ROWS` loop rows is built first, per call); ``None`` casts the plain product."""
    if out_dtype not in GRAD_WEIGHT_DTYPES:
        raise ValueError("the cast produces bfloat16 or float32")
    if (
        dz_last.dtype != torch.bfloat16
        or dz_last.ndim != 2
        or not dz_last.is_contiguous()
    ):
        raise ValueError("dz_last must be a contiguous BF16 [rows, V] tensor")
    rows, V = dz_last.shape
    if (
        x_rows.dtype != torch.bfloat16
        or x_rows.ndim != 2
        or x_rows.shape[0] != rows
        or x_rows.stride(1) != 1
    ):
        raise ValueError("x_rows must be a BF16 [rows, H] tensor with contiguous rows")
    if x_rows.stride(0) % 8 or x_rows.data_ptr() % 16:
        x_rows = x_rows.contiguous()
    H = int(x_rows.shape[1])
    if dw_acc is not None and (
        dw_acc.dtype != torch.float32
        or tuple(dw_acc.shape) != (V, H)
        or not dw_acc.is_contiguous()
    ):
        raise ValueError(
            "dw_acc must be a contiguous FP32 [V, H] tensor (or None for a one-chunk call)"
        )
    device = dz_last.device
    fold = None if dw_fold is None else dw_fold_tuple(dw_fold, H)
    out = torch.empty((V, H), dtype=out_dtype, device=device)
    if rows == 0:
        return out.zero_()
    g = (
        _unit_scale(device)
        if grad is None
        else grad.detach().reshape(1).to(device=device, dtype=torch.float32)
    )
    if backend == "reference":
        product = _mm_fp32(dz_last.t(), x_rows)
        acc = product if dw_acc is None else dw_acc + product
        if fold is not None:
            # the fold cast's operands (with the call's label index above the scan bound), then the reference fold of
            # every vocabulary row
            _reference_dw_fold(eager_fold_values(fold, int(V), device), acc)
        out.copy_(acc * g)
        return out
    module_name, record = record_for(device)
    record_abi(record)
    # the last chunk's form and scalars: the raster / block rules of the record's architecture on this chunk's rows, or
    # the explicit knobs (the block rule and knob apply to the fp32 cast only; the bf16 cast keeps the 1-D raster)
    fp32 = out_dtype == torch.float32
    dw_tuning = _resolve_gemm_tuning(gemm_tuning).get("dw", {})
    raster = raster_variant(H, int(rows), record["arch"])
    group_m = (
        dw_tuning["group_m"]
        if "group_m" in dw_tuning
        else (raster[1] if raster else None)
    )
    group_n = None
    if fp32:
        group_n = (
            dw_tuning["group_n"]
            if "group_n" in dw_tuning
            else dw_block_variant(int(rows), H, record["arch"])
        )
        group_n = None if group_n in (None, 0) else int(group_n)
    stage = stage_variant(
        "gemm_dw_cast_f32" if fp32 else "gemm_dw_cast_bf16",
        blocked=group_n is not None,
        epi_store="tma"
        if (
            not fp32
            and dw_acc is not None
            and "epi_store" not in dw_tuning
            and dw_cast_tma_rule(2, int(rows), record["arch"])
        )
        else None,
        fold=fold is not None,
    )
    registered = registered_stages(module_name)
    if stage not in registered:
        raise NotImplementedError(
            f"the registered program {module_name!r} lacks the stage {stage!r} (fuse_dw_cast)"
        )
    geometry = Geometry.from_record(record)
    index = device.index if device.index is not None else torch.cuda.current_device()
    fold_values: dict[str, Any] = {}
    if fold is not None:
        # the call's label index (above the scan bound, built right before the cast reads it) and the fold operands
        fold_values = eager_fold_values(
            fold, int(V), device, record=record, module_name=module_name
        )
    values: dict[str, Any] = dict(_EAGER_BASE)
    values.update(
        A=dz_last,
        B=x_rows,
        C=out,
        STATS_OUT=g,
        WS=dw_acc if dw_acc is not None else _device_constants(int(index))["f32_dummy"],
        rows_c=int(rows),
        T=int(rows),
        H=H,
        V=int(V),
        loss_div=1.0,
        **gemm_scalars(
            stage,
            geometry,
            hidden=H,
            vocab=int(V),
            rows_c=int(rows),
            group_m=group_m,
            group_n=group_n,
            first_chunk=int(dw_acc is None),
        ),
        **fold_values,
    )
    # the form: the GEMM's rows, width, vocabulary rows, raster / block and first-chunk arguments (its launch scalars
    # are :func:`gemm_scalars` of them; the record fixes the geometry) and the fold's scalars
    launch, arguments = _eager_launch(
        record,
        module_name,
        stage,
        values,
        device,
        geometry,
        form=(
            _EAGER_FORMED,
            module_name,
            stage,
            int(index),
            int(rows),
            H,
            int(V),
            group_m,
            group_n,
            int(dw_acc is None),
            *(fold_values.get(name) for name in DW_FOLD_SCALARS),
        ),
    )
    with _ffi_stream_context(int(index)):
        if launch.prepare is not None:
            launch.prepare(*arguments)
        launch.entry(*arguments)
    return out


def backward_loss(
    dx_acc: Optional[torch.Tensor],
    dw_acc: Optional[torch.Tensor],
    grad: Optional[torch.Tensor] = None,
    *,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    backend: str = "cake",
    row_index: Optional[torch.Tensor] = None,
    num_rows: Optional[int] = None,
    dz_last: Optional[torch.Tensor] = None,
    x_last: Optional[torch.Tensor] = None,
    x_src: Optional[torch.Tensor] = None,
    x_idx: Optional[torch.Tensor] = None,
    row_valid: Optional[torch.Tensor] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    dw_fold: dict[str, Any] | None = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Backward of the loss entry from the saved accumulators: ``(dX, dW)`` = ``bf16(g * dX_acc)``,
    ``cast(g * dW_acc)``; the accumulators are read, never written (repeatable).  A compacted forward
    (``ForwardResult.row_index`` / ``num_rows``): the compact rows are cast once, then scattered into a
    zero BF16 ``[T, H]``.  A deferred weight gradient (``fuse_dw_cast``; ``ForwardResult.dz_last`` with
    ``x_last`` or ``x_src`` / ``x_idx``): ``dW = cast(g * (dW_acc + dz_last^T @ X_last))`` through the fused
    GEMM (:func:`dw_cast`), ``dW_acc`` being the chunks before the last one or ``None``;
    :meth:`ForwardResult.backward` passes everything.  ``row_valid`` (``ForwardResult.row_valid``, the
    valid-row mask of a compacted forward that ran with the fused dX finalize) selects the one-pass
    scale-cast-scatter of the compact rows (:func:`finalize_dx`); without it the compact rows are cast,
    then scattered into a zero BF16 ``[T, H]``.  Both give the same bits.  ``gemm_tuning`` (default
    :func:`gemm_tuning_default`; ``ForwardResult.gemm_tuning``): the forward's explicit GEMM knobs, which pin the
    deferred weight-gradient GEMM's form (:func:`dw_cast`).  ``dw_fold`` (``ForwardResult.dw_fold``): the operands
    the deferred cast folds (the call's FP32 label residuals, :data:`DW_FOLD_SUFFIX`); a deferred weight gradient
    without them raises (an unfolded ``dW`` is never returned).  Pass only the accumulators of this package's
    :func:`forward_loss`: raw FP32 accumulators carry no mode tag, so this function cannot refuse those of another
    package (the non-deterministic package's included)."""
    if dz_last is not None:
        # the deferred operands, checked before any launch
        if x_last is None and (x_src is None or x_idx is None):
            raise ValueError(
                "a deferred weight gradient needs x_last, or x_src with the chunk's row index x_idx"
            )
        if dw_fold is None:
            raise ValueError(
                "a deferred weight gradient folds the call's label residuals: pass dw_fold (ForwardResult.dw_fold)"
            )
    dx = None
    if dx_acc is not None:
        if row_index is not None and num_rows is None:
            raise ValueError(
                "backward_loss needs num_rows (the caller's T) with row_index"
            )
        dx = finalize_dx(dx_acc, grad, row_index, row_valid, num_rows, backend=backend)
    if dz_last is not None:
        if x_last is None:
            if x_src is None or x_idx is None:
                raise ValueError(
                    "a deferred weight gradient needs x_last, or x_src with the chunk's row index x_idx"
                )
            x_last = torch.index_select(
                x_src, 0, x_idx
            )  # the compacted chunk's rows, gathered again
        dw = dw_cast(
            dz_last,
            x_last,
            dw_acc,
            grad,
            grad_weight_dtype,
            backend=backend,
            gemm_tuning=gemm_tuning,
            dw_fold=dw_fold,
        )
    elif dw_acc is not None and _is_zero_accumulator(dw_acc):
        # a call without a gradient GEMM (:func:`_empty_forward`): no FP32 accumulator to read
        dw = _zero_gradient(dw_acc, grad, grad_weight_dtype)
    else:
        dw = (
            None
            if dw_acc is None
            else scale_cast(dw_acc, grad, grad_weight_dtype, backend=backend)
        )
    return dx, dw


# :func:`backward_logprob`'s ``row_index`` default: count the valid rows again
_RECOUNT = object()


def forward_logprob(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    logprob_lbl: Optional[bool] = None,
    keep: Optional[Callable[[Optional[torch.Tensor]], bool]] = None,
) -> ForwardResult:
    """Forward of the log-probability entry: ``logp`` (FP32 ``[T]``, 0 on ignored rows) plus the saved statistic
    ``lse`` (compacted: the ``[T_v]`` rows of ``row_index``, exactly what :func:`backward_logprob` expects back,
    together with ``row_index``).  ``compact_rows`` (default :func:`compact_rows_default`), ``hidden_count`` (default
    :func:`hidden_count_default`) and ``gemm_tuning`` (default :func:`gemm_tuning_default`) as in
    :func:`forward_loss`; ``logprob_lbl`` (default :func:`logprob_lbl_default`) writes only the row statistics and
    the label column's logit from the logits GEMM (bitwise the same ``lse`` / ``logp``).  This forward has no
    weight gradient, so it takes no ``fuse_dw_cast`` / ``dx_finalize`` / ``dw_stream``.  ``keep`` (the opt-in module's
    one-chunk kept logits: its rule's predicate on the valid-row index; ``cake`` backend): a call that counts its valid
    rows on the host and that ``keep`` accepts on this count's index runs :func:`forward_logprob_keep`'s binding
    instead (a :class:`KeptForwardResult`, bitwise the same ``logp`` / ``lse``); the decision follows the count with no
    other work between them, and either form runs on that one count."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if keep is not None and backend != "cake":
        raise ValueError("the kept logits (logprob_keep) run on the cake backend")
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        entry="logprob",
    )
    tuning = _resolve_gemm_tuning(gemm_tuning)
    lbl = _resolve_logprob_lbl(logprob_lbl)
    T = problem.num_rows
    if T == 0:
        return _empty_forward(problem, X, need_dx=False, need_dw=False)
    compact = _resolve_compact(compact_rows)
    hc = _hidden_count(
        problem,
        X,
        W,
        labels,
        backend=backend,
        compact=compact,
        stats=True,
        hidden_count=_resolve_hidden_count(hidden_count),
    )
    row_valid = None
    if hc is not None:
        row_index = hc.row_index()
    elif keep is not None and compact:
        # the one-chunk kept logits' count keeps its valid-row mask for the kept backward (the same count)
        row_index, row_valid = valid_rows(
            labels, mask=True, extent=_a_extent_of(X.device, problem.chunk, backend)
        )
    else:
        row_index = (
            valid_row_index(labels, extent=_a_extent_of(X.device, problem.chunk, backend))
            if compact
            else None
        )
    if row_index is not None and row_index.numel() == 0:  # every row ignored
        return _empty_forward(
            problem, X, need_dx=False, need_dw=False, row_index=row_index
        )
    if keep is not None and hc is None and keep(row_index):
        return _forward_keep_bound(
            problem,
            X,
            W,
            labels,
            row_index,
            None,
            chunk_size=chunk_size,
            backend=backend,
            tuning=tuning,
            row_valid=row_valid,
        )
    logp, lse, memory = _forward_logprob_rows(
        problem,
        X,
        W,
        labels,
        row_index,
        hc,
        backend=backend,
        tuning=tuning,
        lbl=lbl,
    )
    return ForwardResult(
        loss=None,
        logp=scatter_rows(logp, row_index, T),
        lse=lse,
        memory=memory,
        backend=backend,
        row_index=row_index,
        num_rows=T,
    )


def _forward_logprob_rows(
    problem: Problem,
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    row_index: Optional[torch.Tensor],
    hc: Optional[_HiddenCount],
    *,
    backend: str,
    tuning: dict[str, dict[str, Any]],
    lbl: bool,
    arena: Optional[torch.Tensor] = None,
    a_extent: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """``(logp, lse, memory)`` of the log-probability forward's chunk loop over the rows ``row_index`` (``None`` =
    every row; non-empty otherwise), through the remembered binding or a new one: :func:`forward_logprob`'s body after
    its count, and the zero-weight rows' logp-only pass of a loss call (:func:`_zero_weight_logp`).  ``logp`` / ``lse``
    are compact when ``row_index`` is given.  ``arena`` (the zero-weight pass, :func:`_arena_views`): the chunk buffers are
    views of its storage, so the first call launches through the binding too (the runner's workspace is never
    written).  ``a_extent`` (:func:`prepare_lm_head_det_loss`'s ``_a_extent``): the eager log-probability forward's
    plan may take the padded A extents; the zero-weight pass passes ``False`` (the chunk's rows) and keys its binding
    apart (the key ends with ``"chunk_rows"``), so neither form takes the other's binding of the same inputs and
    rows."""
    chunk_size = problem.chunk
    valid_rows = None if row_index is None else int(row_index.numel())
    cache = BINDING_CACHE
    key = None
    if backend == "cake" and cache.enabled:
        key = forward_binding_key(
            X,
            W,
            labels,
            objective="ce",
            loss_div=None,
            infer_logp=None,
            loss_weights=None,
            chunk_size=chunk_size,
            need_dx=False,
            need_dw=False,
            grad_weight_dtype=torch.bfloat16,
            entry="logprob",
            valid_rows=valid_rows,
            gemm_tuning=tuning,
            hidden_count=hc is not None,
            logprob_lbl=lbl,
        )
        if not a_extent:
            key += ("chunk_rows",)
        binding = cache.lookup(key)
        if binding is not None:
            logp, lse = binding.forward(
                X, W, labels, None, None, row_index, hc, arena=arena
            )
            return logp, lse, binding.memory
    runner = prepare_lm_head_det_loss(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        need_dx=False,
        need_dw=False,
        entry="logprob",
        backend=backend,
        compact_rows=False if row_index is None else row_index,
        gemm_tuning=tuning,
        logprob_lbl=lbl,
        _template_only=arena is not None and backend == "cake",
        _chunk_views=hc,
        _a_extent=bool(a_extent),
    )
    if hc is not None or (arena is not None and backend == "cake"):
        # the hidden valid-row count: chunk 0's logits already sit in the prologue's buffers, so the first call launches
        # through the templated binding too -- a template whose chunk buffers are views of the prologue's
        # (``_chunk_views``: no second chunk buffer beside them); the same with an arena (the runner's own workspace is
        # never written)
        binding = _Binding.from_runner(runner, hc)
        del runner
        if key is not None:
            cache.remember(key, binding)
        logp, lse = binding.forward(
            X, W, labels, None, None, row_index, hc, arena=arena
        )
        return logp, lse, binding.memory
    logp, lse = runner.forward()
    if key is not None:
        cache.remember(key, _Binding.from_runner(runner))
    return logp, lse, runner.memory


def backward_logprob(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    lse: torch.Tensor,
    dlogp: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    need_dx: bool = True,
    need_dw: bool = True,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    logprob_dz: Optional[bool] = None,
    row_index: Any = _RECOUNT,
    _rlab: Optional[_GraphRlab] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Backward of the log-probability entry: recompute each chunk's logits, ``dz = dlogp_t *
    (1[v = y_t] - softmax)`` (ignored rows zero), then ``dX`` (BF16) and ``dW`` (BF16) through
    the FP32 accumulators.  ``(None, None)`` when neither input is trainable.  ``compact_rows``
    must match the forward's: the valid-row index is the forward's ``row_index``
    (:attr:`ForwardResult.row_index`; ``None`` = uncompacted) when given -- no count, no host
    synchronization -- else recomputed from ``labels`` (identical to the forward's); ``lse`` is then
    the forward's compact ``[T_v]`` statistic and ``dX`` comes back scattered to ``[T, H]``; every
    row ignored returns zeros without launching.  ``fuse_dw_cast``
    (default :func:`fuse_dw_cast_default`): the last chunk's weight-gradient GEMM writes the final BF16
    ``dW`` from its epilogue (the scale is 1 here).  ``dx_finalize`` (default :func:`dx_finalize_default`,
    resolved once here): a compacted backward writes ``dX`` in one pass from the accumulator.  ``dw_stream``
    (default ``None`` = ``"auto"``, :func:`dw_stream_mode`), ``hidden_count`` (default
    :func:`hidden_count_default`; the recount path only) and ``gemm_tuning`` (default
    :func:`gemm_tuning_default`) as in :func:`forward_loss`.  ``logprob_dz`` (default
    :func:`logprob_dz_default`): each chunk's recompute writes ``dz`` from the logits GEMM's
    epilogue instead of storing the logits for ``row_grad`` (bitwise the same ``dX`` / ``dW``).

    Zero-gradient row skip (:func:`zero_dlogp_partition`; a compacted backward that reuses the forward's row index,
    with the ``dz`` arm and, when it produces ``dX``, the fused dX finalize, of at least :func:`zero_dlogp_min_rows`
    valid rows, on a record with the ``_dcnt`` forms): the chunk loop takes the valid rows whose ``dlogp`` is nonzero
    first (a stable partition: each group in ascending row order) and its dz and dW GEMMs bound their work by the
    per-chunk device count of those rows (no host synchronization; capturable); the dX GEMM computes every row of its
    chunk as without the skip.  The rows of a zero ``dlogp`` get exact-zero ``dX`` rows and add nothing to ``dW``; a
    live row's ``dX`` row is the same per-row arithmetic (its chunk may change, and with it the chunk's dX slice
    count); ``dW`` sums the same nonzero products over the live rows in the new row order (FP32).  Every output is the
    same on every run.  The call's plan decides: a plan whose chunks take a form without a counted one (an explicitly
    pinned weight-gradient TMA epilogue) runs the backward without the skip, rows in the forward's order.

    ``_rlab`` (internal, the autograd Function's): the graph's label residuals (:class:`_GraphRlab`), bound by a
    remembered binding instead of its own (:meth:`_Binding._call_rlab`)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        entry="logprob",
    )
    stream_mode = dw_stream_mode(dw_stream)
    tuning = _resolve_gemm_tuning(gemm_tuning)
    dz_arm = _resolve_logprob_dz(logprob_dz)
    if not (need_dx or need_dw):
        return None, None
    T, H, V = problem.num_rows, problem.hidden, problem.vocab
    fused_dx = bool(
        need_dx and _resolve_dx_finalize(dx_finalize)
    )  # resolved once per call
    compact = bool(T and _resolve_compact(compact_rows))
    hc = None
    # the zero-gradient row skip: eligible for a call that reuses the forward's row index, run when the call's plan has
    # its counted forms (``order_rows``)
    skip = False
    scan = counts = None
    if row_index is not _RECOUNT:
        # the forward's valid-row index: the plan is known without a count (the valid-row mask of the fused dX finalize
        # is one device comparison, no synchronization; an eligible call forms none: its finalize reads the
        # partition's scan, and a plan without the counted forms forms it in ``order_rows``)
        if row_index is not None and not compact:
            raise ValueError("a valid-row index belongs to a compacted backward")
        skip = _zero_dlogp_skip(X.device, row_index, backend, dz_arm, need_dx, fused_dx)
        row_valid = (
            (labels >= 0) if (row_index is not None and fused_dx and not skip) else None
        )
    else:
        hc = _hidden_count(
            problem,
            X,
            W,
            labels,
            backend=backend,
            compact=compact,
            stats=False,
            hidden_count=_resolve_hidden_count(hidden_count),
        )
        if hc is not None:
            # the hidden valid-row count: chunk 0's gather and its recompute GEMM (no statistics) are queued
            row_index = hc.row_index()
            row_valid = hc.valid if (row_index is not None and fused_dx) else None
        else:
            row_index, row_valid = (
                valid_rows(
                    labels, mask=fused_dx, extent=_a_extent_of(X.device, problem.chunk, backend)
                )
                if compact
                else (None, None)
            )
    rows = T if row_index is None else int(row_index.numel())
    if rows == 0:  # no rows, or every row ignored
        return (
            torch.zeros((T, H), dtype=torch.bfloat16, device=X.device)
            if need_dx
            else None,
            torch.zeros((V, H), dtype=torch.bfloat16, device=X.device)
            if need_dw
            else None,
        )
    _check_output(lse, "lse", (rows,), torch.float32)
    dlogp = dlogp.detach().reshape(T).to(torch.float32).contiguous()
    cache = BINDING_CACHE
    key = None
    valid_count = None if row_index is None else rows
    fuse = bool(need_dw and _resolve_fuse(fuse_dw_cast))
    # the fused dX finalize of a compacted backward: the runner leaves dx_acc uncast and finalize_dx writes the [T, H]
    # dX in one pass (uncompacted: the in-loop flat cast is already one pass over every row)
    dx_cast = not (fused_dx and row_index is not None)
    # the dX cast folds the label residuals of the one-slice chunks (:func:`cast_fold_rows`): no fold-alone slab sum on
    # those chunks; the binding or the runner hands the fold operands to the compact scatter cast, and an uncompacted
    # plan's in-loop flat cast folds them itself
    cast_fold = bool(backend == "cake" and (not dx_cast or row_index is None))
    fold_out: dict[str, Any] = {}

    def finish_dx(dx):
        if dx is None:
            return None
        if dx_cast:
            return scatter_rows(dx, row_index, T)
        return finalize_dx(
            dx,
            None,
            row_index,
            row_valid,
            T,
            backend=backend,
            scan=scan,
            fold=fold_out.pop("fold", None),
        )

    def order_rows(counted: bool) -> None:
        # the plan decides the skip: its counted forms order the rows (one partition launch); a plan without them runs
        # the backward without the skip over the forward's row order (no partition, the fused finalize's valid-row
        # mask, formed here as the call without the skip forms it before its first launch)
        nonlocal skip, row_index, lse, scan, counts, row_valid
        skip = skip and counted
        if skip:
            row_index, lse, scan, counts = zero_dlogp_partition(
                labels, dlogp, row_index, lse, problem.chunk
            )
        elif row_valid is None and row_index is not None and fused_dx:
            row_valid = labels >= 0

    if backend == "cake" and cache.enabled:
        key = logprob_backward_binding_key(
            X,
            W,
            labels,
            lse,
            dlogp,
            chunk_size=chunk_size,
            need_dx=need_dx,
            need_dw=need_dw,
            valid_rows=valid_count,
            fuse_dw_cast=fuse,
            gemm_tuning=tuning,
            dx_finalize=fused_dx,
            hidden_count=hc is not None,
            logprob_dz=dz_arm,
            zero_dlogp=skip,
            cast_fold=cast_fold,
        )
        binding = cache.lookup(key)
        if binding is not None:
            # the key of an eligible call remembers the plan it took (counted, or the one without the counts)
            order_rows(binding.plan.dcnt)
            dx, dw = binding.backward_logprob(
                X,
                W,
                labels,
                lse,
                dlogp,
                row_index,
                hc,
                stream_mode,
                counts,
                _rlab,
                fold_out,
            )
            # the reordered statistic is read by the chunk loop only: released before the dX output boundary
            lse = None
            return finish_dx(dx), dw
    runner = prepare_lm_head_det_loss(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        need_dx=need_dx,
        need_dw=need_dw,
        entry="logprob",
        dlogp=dlogp,
        lse=lse,
        backend=backend,
        compact_rows=False if row_index is None else row_index,
        fuse_dw_cast=fuse,
        gemm_tuning=tuning,
        dx_finalize=fused_dx,
        dx_cast=dx_cast,
        dw_stream=stream_mode,
        logprob_dz=dz_arm,
        # an eligible call plans with the counted forms; the counts follow the plan (the runner binds this slot, the
        # call launches from its binding with the counts of the rows it ordered)
        dcnt=torch.empty(
            (-(-rows // problem.chunk),), dtype=torch.int32, device=X.device
        )
        if skip
        else None,
        cast_fold=cast_fold,
        _template_only=hc is not None and backend == "cake",
        _a_extent=True,
    )
    if hc is not None or (skip and runner.plan.dcnt):
        binding = _Binding.from_runner(runner, hc)
        # the runner's workspace and accumulators are released before the partition allocates its outputs and the
        # binding its per-call buffers (the skip launches from the binding with the rows it ordered)
        del runner
        if key is not None:
            cache.remember(key, binding)
        order_rows(binding.plan.dcnt)
        dx, dw = binding.backward_logprob(
            X,
            W,
            labels,
            lse,
            dlogp,
            row_index,
            hc,
            stream_mode,
            counts,
            _rlab,
            fold_out,
        )
        lse = None
        return finish_dx(dx), dw
    order_rows(False)
    dx, dw = runner.backward()
    fold_out["fold"] = cast_fold_operands(runner.plan, runner.tensors)
    if key is not None:
        cache.remember(key, _Binding.from_runner(runner))
    # the runner's chunk workspace is not needed by the dX finalize: dropped before its output is allocated
    del runner
    return finish_dx(dx), dw


def forward_logprob_temperature(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    logprob_lbl: Optional[bool] = None,
    temperature=None,
    check_temperature: bool = False,
) -> ForwardResult:
    """:func:`forward_logprob` with a temperature (:func:`_forward_logprob` is the path without one).  Forward of
    the log-probability entry: ``logp`` (FP32 ``[T]``, 0 on ignored rows) plus the saved statistic
    ``lse`` (compacted: the ``[T_v]`` rows of ``row_index``, exactly what :func:`backward_logprob` expects back,
    together with ``row_index``).  ``compact_rows`` (default :func:`compact_rows_default`), ``hidden_count`` (default
    :func:`hidden_count_default`) and ``gemm_tuning`` (default :func:`gemm_tuning_default`) as in
    :func:`forward_loss`; ``logprob_lbl`` (default :func:`logprob_lbl_default`) writes only the row statistics and
    the label column's logit from the logits GEMM (bitwise the same ``lse`` / ``logp``).  This forward has no
    weight gradient, so it takes no ``fuse_dw_cast`` / ``dx_finalize`` / ``dw_stream``.

    ``temperature`` (``None`` / a positive number / a float32 ``[T]`` tensor; :func:`_resolve_temperature`, whose
    ``check`` is ``check_temperature``): ``logp_t = z_y / tau_t - logsumexp_v(z_v / tau_t)`` with ``z`` the BF16
    logits widened to FP32 and one FP32 division per element; ``lse`` is then the statistic of ``z / tau``.  A scalar
    whose FP32 value is 1.0 (and ``None``) runs the path without a temperature.  The result's ``temperature_rows`` is
    the compact FP32 temperature :func:`backward_logprob` takes back."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        entry="logprob",
    )
    tau = _resolve_temperature(
        temperature, problem.num_rows, X.device, check=check_temperature
    )
    _check_temperature_arms(tau is not None, logprob_lbl=logprob_lbl)
    if tau is not None:
        problem = _with_temperature(problem)
    tuning = _resolve_gemm_tuning(gemm_tuning)
    lbl = _resolve_logprob_lbl(logprob_lbl)
    T = problem.num_rows
    if T == 0:
        return _empty_forward(problem, X, need_dx=False, need_dw=False)
    compact = _resolve_compact(compact_rows)
    hc = (
        _hidden_count(
            problem,
            X,
            W,
            labels,
            backend=backend,
            compact=compact,
            stats=True,
            hidden_count=_resolve_hidden_count(hidden_count),
        )
        if tau is None
        else _hidden_count_temperature(
            problem,
            X,
            W,
            labels,
            backend=backend,
            compact=compact,
            hidden_count=_resolve_hidden_count(hidden_count),
            temperature=tau,
        )
    )
    if hc is not None:
        row_index = hc.row_index()
    else:
        row_index = valid_row_index(labels) if compact else None
    if row_index is not None and row_index.numel() == 0:  # every row ignored
        return _empty_forward(
            problem, X, need_dx=False, need_dw=False, row_index=row_index
        )
    valid_rows = None if row_index is None else int(row_index.numel())
    # the compact temperature the kernels read at ``row0 + r`` (the hidden count's [T] buffer, already filled on the
    # device: its first ``rows`` slots); the call without a temperature makes none
    tau_rows: Optional[torch.Tensor] = None
    if tau is not None:
        rows = T if valid_rows is None else valid_rows
        if hc is not None and hc.tau_c is not None:
            tau_rows = hc.tau_c[:rows]
        else:
            tau_rows = _temperature_rows(tau, row_index, rows, X.device)
    cache = BINDING_CACHE
    key = None
    if backend == "cake" and cache.enabled:
        key = forward_binding_key(
            X,
            W,
            labels,
            objective="ce",
            loss_div=None,
            infer_logp=None,
            loss_weights=None,
            chunk_size=chunk_size,
            need_dx=False,
            need_dw=False,
            grad_weight_dtype=torch.bfloat16,
            entry="logprob",
            valid_rows=valid_rows,
            gemm_tuning=tuning,
            hidden_count=hc is not None,
            logprob_lbl=lbl,
        )
        if tau is not None:
            key = temperature_binding_key(key)
        binding = cache.lookup(key)
        if binding is not None:
            logp, lse = (
                binding.forward(X, W, labels, None, None, row_index, hc)
                if tau is None
                else cast(_TemperatureBinding, binding).forward(
                    X, W, labels, None, None, row_index, hc, temperature=tau_rows
                )
            )
            result = ForwardResult(
                loss=None,
                logp=scatter_rows(logp, row_index, T),
                lse=lse,
                memory=binding.memory,
                backend=backend,
                row_index=row_index,
                num_rows=T,
            )
            result.temperature_rows = tau_rows
            return result
    runner = prepare_lm_head_det_loss_temperature(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        need_dx=False,
        need_dw=False,
        entry="logprob",
        backend=backend,
        compact_rows=False if row_index is None else row_index,
        gemm_tuning=tuning,
        logprob_lbl=lbl,
        temperature=tau_rows,
        _chunk_views=hc,
    )
    if hc is not None:
        # the hidden valid-row count: chunk 0's logits already sit in the prologue's buffers, so the first call launches
        # through the templated binding too -- a template whose chunk buffers are views of the prologue's
        # (``_chunk_views``: no second chunk buffer beside them)
        binding = _TemperatureBinding.from_runner(runner, hc)
        del runner
        if key is not None:
            cache.remember(key, binding)
        logp, lse = (
            binding.forward(X, W, labels, None, None, row_index, hc)
            if tau is None
            else cast(_TemperatureBinding, binding).forward(
                X, W, labels, None, None, row_index, hc, temperature=tau_rows
            )
        )
        memory = binding.memory
    else:
        logp, lse = runner.forward()
        if key is not None:
            cache.remember(key, _TemperatureBinding.from_runner(runner))
        memory = runner.memory
    result = ForwardResult(
        loss=None,
        logp=scatter_rows(logp, row_index, T),
        lse=lse,
        memory=memory,
        backend=backend,
        row_index=row_index,
        num_rows=T,
    )
    result.temperature_rows = tau_rows
    return result


def backward_logprob_temperature(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    lse: torch.Tensor,
    dlogp: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    need_dx: bool = True,
    need_dw: bool = True,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    logprob_dz: Optional[bool] = None,
    row_index: Any = _RECOUNT,
    temperature=None,
    check_temperature: bool = False,
    temperature_rows: Optional[torch.Tensor] = None,
    _rlab: Optional[_GraphRlab] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """:func:`backward_logprob` with a temperature (:func:`_backward_logprob` is the path without one).  Backward
    of the log-probability entry: recompute each chunk's logits, ``dz = dlogp_t *
    (1[v = y_t] - softmax)`` (ignored rows zero), then ``dX`` (BF16) and ``dW`` (BF16) through
    the FP32 accumulators.  ``(None, None)`` when neither input is trainable.  ``compact_rows``
    must match the forward's: the valid-row index is the forward's ``row_index``
    (:attr:`ForwardResult.row_index`; ``None`` = uncompacted) when given -- no count, no host
    synchronization -- else recomputed from ``labels`` (identical to the forward's); ``lse`` is then
    the forward's compact ``[T_v]`` statistic and ``dX`` comes back scattered to ``[T, H]``; every
    row ignored returns zeros without launching.  ``fuse_dw_cast``
    (default :func:`fuse_dw_cast_default`): the last chunk's weight-gradient GEMM writes the final BF16
    ``dW`` from its epilogue (the scale is 1 here).  ``dx_finalize`` (default :func:`dx_finalize_default`,
    resolved once here): a compacted backward writes ``dX`` in one pass from the accumulator.  ``dw_stream``
    (default ``None`` = ``"auto"``, :func:`dw_stream_mode`), ``hidden_count`` (default
    :func:`hidden_count_default`; the recount path only) and ``gemm_tuning`` (default
    :func:`gemm_tuning_default`) as in :func:`forward_loss`.  ``logprob_dz`` (default
    :func:`logprob_dz_default`): each chunk's recompute writes ``dz`` from the logits GEMM's
    epilogue instead of storing the logits for ``row_grad`` (bitwise the same ``dX`` / ``dW``).

    Temperature (the forward's): ``temperature_rows`` -- the forward's compact FP32 ``[rows]`` temperature
    (:attr:`ForwardResult.temperature_rows`, the rows of ``row_index``; the autograd Function passes it) -- or
    ``temperature`` / ``check_temperature`` as given to :func:`forward_logprob` (validated again and gathered by the
    valid-row index; a recount with a temperature takes the host count).  ``dz = (dlogp_t / tau_t) * (1[v = y_t] -
    softmax(z_t / tau_t))`` with one FP32 division for ``dlogp_t / tau_t`` per row and one per logit.

    Zero-gradient row skip (:func:`backward_logprob`'s: a compacted backward that reuses the forward's row index, the
    same eligibility and floor, run when the call's plan has the counted forms): the chunk loop takes the live rows
    first (:func:`zero_dlogp_partition`) and the temperature rows follow that order -- a per-token temperature is
    gathered from the caller's ``[T]`` tensor by the reordered row index (one gather, as the forward's), a scalar's
    rows are the same in any order.  The ``dz`` recompute runs its counted temperature form (no work on the rows past
    the chunk's count; the uncounted form over every row where the record lacks it or
    :func:`set_zero_dlogp_temperature_dz_counted` turns it off: a zero-gradient row's ``dz`` is ``RN(0 / tau) * (...)
    = 0``), the weight-gradient GEMMs their counted forms (:func:`make_plan_temperature`).  ``logp`` and a live row's
    ``dX`` arithmetic are the same as without the skip; ``dW`` sums the live rows in the new row order (FP32), so its
    bits may differ when a row is zero.  The skip needs the temperature itself: the call's ``temperature``, or with
    ``temperature_rows`` the forward's resolved temperature (the autograd Function passes both);
    ``temperature_rows`` alone runs the backward without the skip.  A call without a temperature (none, or a scalar
    whose FP32 value is 1.0) is :func:`backward_logprob`, the skip included.  ``_rlab`` (internal) as in
    :func:`backward_logprob`."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        entry="logprob",
    )
    if (
        temperature_rows is not None
        and temperature is not None
        and not isinstance(temperature, _Temperature)
    ):
        raise ValueError(
            "pass the forward's temperature_rows or the call's temperature, not both"
        )
    # beside ``temperature_rows`` a temperature is the forward's resolved one (returned as is): the source of the
    # zero-gradient row skip's temperature rows
    tau = _resolve_temperature(
        temperature, problem.num_rows, X.device, check=check_temperature
    )
    has_tau = temperature_rows is not None or tau is not None
    _check_temperature_arms(has_tau, logprob_dz=logprob_dz)
    if not has_tau:
        # no temperature (a scalar whose FP32 value is 1.0): the backward without one, the zero-gradient row skip
        # included, so the call is bitwise the call without the keyword
        return backward_logprob(
            X,
            W,
            labels,
            lse,
            dlogp,
            chunk_size=chunk_size,
            need_dx=need_dx,
            need_dw=need_dw,
            backend=backend,
            compact_rows=compact_rows,
            fuse_dw_cast=fuse_dw_cast,
            dx_finalize=dx_finalize,
            dw_stream=dw_stream,
            hidden_count=hidden_count,
            gemm_tuning=gemm_tuning,
            logprob_dz=logprob_dz,
            row_index=row_index,
        )
    problem = _with_temperature(problem)
    stream_mode = dw_stream_mode(dw_stream)
    tuning = _resolve_gemm_tuning(gemm_tuning)
    dz_arm = _resolve_logprob_dz(logprob_dz)
    if not (need_dx or need_dw):
        return None, None
    T, H, V = problem.num_rows, problem.hidden, problem.vocab
    fused_dx = bool(
        need_dx and _resolve_dx_finalize(dx_finalize)
    )  # resolved once per call
    compact = bool(T and _resolve_compact(compact_rows))
    hc = None
    # the zero-gradient row skip: eligible for a call that reuses the forward's row index and has the temperature
    # itself (the source of the reordered temperature rows), run when the call's plan has its counted forms
    # (``order_rows``)
    skip = False
    scan = counts = None
    if row_index is not _RECOUNT:
        # the forward's valid-row index: the plan is known without a count (the valid-row mask of the fused dX finalize
        # is one device comparison, no synchronization; an eligible call forms none: its finalize reads the
        # partition's scan, and a plan without the counted forms forms it in ``order_rows``)
        if row_index is not None and not compact:
            raise ValueError("a valid-row index belongs to a compacted backward")
        skip = tau is not None and _zero_dlogp_skip(
            X.device, row_index, backend, dz_arm, need_dx, fused_dx
        )
        row_valid = (
            (labels >= 0) if (row_index is not None and fused_dx and not skip) else None
        )
    else:
        # a recount with a temperature takes the host count: the device-count recompute stores ``z`` for ``row_grad``,
        # which has no temperature form
        hc = (
            None
            if has_tau
            else _hidden_count(
                problem,
                X,
                W,
                labels,
                backend=backend,
                compact=compact,
                stats=False,
                hidden_count=_resolve_hidden_count(hidden_count),
            )
        )
        if hc is not None:
            # the hidden valid-row count: chunk 0's gather and its recompute GEMM (no statistics) are queued
            row_index = hc.row_index()
            row_valid = hc.valid if (row_index is not None and fused_dx) else None
        else:
            row_index, row_valid = (
                valid_rows(labels, mask=fused_dx) if compact else (None, None)
            )
    rows = T if row_index is None else int(row_index.numel())
    if rows == 0:  # no rows, or every row ignored
        return (
            torch.zeros((T, H), dtype=torch.bfloat16, device=X.device)
            if need_dx
            else None,
            torch.zeros((V, H), dtype=torch.bfloat16, device=X.device)
            if need_dw
            else None,
        )
    _check_output(lse, "lse", (rows,), torch.float32)
    if temperature_rows is not None:
        # the forward's compact temperature (checked like ``lse``: the same rows)
        _check_output(temperature_rows, "temperature_rows", (rows,), torch.float32)
        if temperature_rows.device != X.device:
            raise ValueError("temperature_rows must be on X's device")
    forward_index = row_index

    def tau_rows_of(index: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        # the forward's rows serve the forward's order and, for a scalar, any order; else the gather by ``index``
        if temperature_rows is not None and (
            index is forward_index or (tau is not None and tau.kind == "scalar")
        ):
            return temperature_rows
        return _temperature_rows(tau, index, rows, X.device)

    # the compact temperature of the chunk loop's rows, in the order of the call's row index (``order_rows``)
    tau_rows = tau_rows_of(row_index)
    dlogp = dlogp.detach().reshape(T).to(torch.float32).contiguous()
    cache = BINDING_CACHE
    key = None
    valid_count = None if row_index is None else rows
    fuse = bool(need_dw and _resolve_fuse(fuse_dw_cast))
    # the fused dX finalize of a compacted backward: the runner leaves dx_acc uncast and finalize_dx writes the [T, H]
    # dX in one pass (uncompacted: the in-loop flat cast is already one pass over every row)
    dx_cast = not (fused_dx and row_index is not None)

    def finish_dx(dx):
        if dx is None:
            return None
        if dx_cast:
            return scatter_rows(dx, row_index, T)
        return finalize_dx(
            dx, None, row_index, row_valid, T, backend=backend, scan=scan
        )

    def order_rows(counted: bool) -> None:
        # :func:`backward_logprob`'s: the plan decides the skip (its counted forms order the rows, one partition
        # launch; a plan without them runs over the forward's row order); the temperature rows follow the order
        nonlocal skip, row_index, lse, scan, counts, row_valid, tau_rows
        skip = skip and counted
        if skip:
            row_index, lse, scan, counts = zero_dlogp_partition(
                labels, dlogp, row_index, lse, problem.chunk
            )
            tau_rows = tau_rows_of(row_index)
        elif row_valid is None and row_index is not None and fused_dx:
            row_valid = labels >= 0

    if backend == "cake" and cache.enabled:
        key = logprob_backward_binding_key(
            X,
            W,
            labels,
            lse,
            dlogp,
            chunk_size=chunk_size,
            need_dx=need_dx,
            need_dw=need_dw,
            valid_rows=valid_count,
            fuse_dw_cast=fuse,
            gemm_tuning=tuning,
            dx_finalize=fused_dx,
            hidden_count=hc is not None,
            logprob_dz=dz_arm,
            zero_dlogp=skip,
        )
        # an eligible call's key also holds which temperature form of the dz arm its plan may take
        key = temperature_binding_key(key) + (
            (zero_dlogp_temperature_dz_counted(),) if skip else ()
        )
        binding = cache.lookup(key)
        if binding is not None:
            # the key of an eligible call remembers the plan it took (counted, or the one without the counts)
            order_rows(binding.plan.dcnt)
            dx, dw = cast(_TemperatureBinding, binding).backward_logprob(
                X,
                W,
                labels,
                lse,
                dlogp,
                row_index,
                hc,
                stream_mode,
                counts,
                temperature=tau_rows,
                rlab=_rlab,
            )
            # the reordered statistic and temperature rows are read by the chunk loop only: released before the dX
            # output boundary
            lse = tau_rows = None
            return finish_dx(dx), dw
    runner = prepare_lm_head_det_loss_temperature(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        need_dx=need_dx,
        need_dw=need_dw,
        entry="logprob",
        dlogp=dlogp,
        lse=lse,
        backend=backend,
        compact_rows=False if row_index is None else row_index,
        fuse_dw_cast=fuse,
        gemm_tuning=tuning,
        dx_finalize=fused_dx,
        dx_cast=dx_cast,
        dw_stream=stream_mode,
        logprob_dz=dz_arm,
        temperature=tau_rows,
        # an eligible call plans with the counted forms; the counts and the reordered rows follow the plan (the call
        # launches from its binding with the rows it ordered)
        dcnt=torch.empty(
            (-(-rows // problem.chunk),), dtype=torch.int32, device=X.device
        )
        if skip
        else None,
        _template_only=hc is not None and backend == "cake",
    )
    if hc is not None or (skip and runner.plan.dcnt):
        binding = cast(_TemperatureBinding, _TemperatureBinding.from_runner(runner, hc))
        # the runner's workspace and accumulators are released before the partition allocates its outputs and the
        # binding its per-call buffers
        del runner
        if key is not None:
            cache.remember(key, binding)
        order_rows(binding.plan.dcnt)
        dx, dw = binding.backward_logprob(
            X,
            W,
            labels,
            lse,
            dlogp,
            row_index,
            hc,
            stream_mode,
            counts,
            temperature=tau_rows,
            rlab=_rlab,
        )
        lse = tau_rows = None
        return finish_dx(dx), dw
    order_rows(False)
    dx, dw = runner.backward()
    if key is not None:
        cache.remember(key, _TemperatureBinding.from_runner(runner))
    # the runner's chunk workspace is not needed by the dX finalize: dropped before its output is allocated
    del runner
    return finish_dx(dx), dw


def forward_logprob_keep(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    row_index: Any = _RECOUNT,
) -> KeptForwardResult:
    """:func:`forward_logprob` that keeps every chunk's BF16 logits for the backward (``cake`` backend): the logits
    GEMM is the plain ``gemm_logits`` (the whole ``z_c``, not the label-column arm), chunk 0's logits stay in the
    chunk buffer and the later chunks' go to one ``[T_v - rows_0, V]`` buffer, ``2 * T_v * V`` bytes in all
    (:attr:`KeptForwardResult.logits`).  Pass them to :func:`backward_logprob_keep`, which forms ``dz`` from them
    instead of recomputing the logits.  Bitwise the same ``logp`` / ``lse`` as :func:`forward_logprob`.
    ``row_index``: the caller's valid-row index of a compacted call (the ascending int64 rows whose label is ``>= 0``,
    ``None`` when every row is valid; the opt-in module forms it on the device from ``num_valid_rows``) -- the call
    then counts nothing (no host synchronization, no hidden count); the default counts the valid rows itself."""
    if backend != "cake":
        raise ValueError("the kept logits (logprob_keep) run on the cake backend")
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        entry="logprob",
    )
    tuning = _resolve_gemm_tuning(gemm_tuning)
    T = problem.num_rows
    if T == 0:
        return _kept_result(
            _empty_forward(problem, X, need_dx=False, need_dw=False), None
        )
    compact = _resolve_compact(compact_rows)
    hc = None
    row_valid = None
    if row_index is _RECOUNT:
        hc = _hidden_count(
            problem,
            X,
            W,
            labels,
            backend=backend,
            compact=compact,
            stats=True,
            hidden_count=_resolve_hidden_count(hidden_count),
        )
        if hc is not None:
            row_index = hc.row_index()
            row_valid = hc.valid if row_index is not None else None
        elif compact:
            # the valid-row mask of the count is kept for the kept backward (the same count)
            row_index, row_valid = valid_rows(
                labels, mask=True, extent=_a_extent_of(X.device, problem.chunk, backend)
            )
        else:
            row_index = None
    elif row_index is not None:
        if not compact:
            raise ValueError("a valid-row index belongs to a compacted forward")
        if isinstance(row_index, torch.Tensor):
            row_index = row_index.contiguous()  # the dX finalize reads a dense index
    if row_index is not None and row_index.numel() == 0:  # every row ignored
        return _kept_result(
            _empty_forward(
                problem, X, need_dx=False, need_dw=False, row_index=row_index
            ),
            None,
        )
    return _forward_keep_bound(
        problem,
        X,
        W,
        labels,
        row_index,
        hc,
        chunk_size=chunk_size,
        backend=backend,
        tuning=tuning,
        row_valid=row_valid,
    )


def _forward_keep_bound(
    problem: Problem,
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    row_index: Optional[torch.Tensor],
    hc: Optional[_HiddenCount],
    *,
    chunk_size: int,
    backend: str,
    tuning: dict[str, dict[str, Any]],
    row_valid: Optional[torch.Tensor] = None,
) -> KeptForwardResult:
    """:func:`forward_logprob_keep`'s body after its count (``row_index`` non-empty, or ``None``): the kept binding from
    the cache or a new one, launched; also the kept form of :func:`forward_logprob` under its ``keep``.  ``row_valid``:
    the count's valid-row mask (:attr:`KeptForwardResult.row_valid`; kept only with ``row_index``)."""
    T = problem.num_rows
    cache = BINDING_CACHE
    key = None
    binding: Optional[_KeptBinding] = None
    if cache.enabled:
        key = forward_binding_key(
            X,
            W,
            labels,
            objective="ce",
            loss_div=None,
            infer_logp=None,
            loss_weights=None,
            chunk_size=chunk_size,
            need_dx=False,
            need_dw=False,
            grad_weight_dtype=torch.bfloat16,
            entry="logprob",
            valid_rows=None if row_index is None else int(row_index.numel()),
            gemm_tuning=tuning,
            hidden_count=hc is not None,
            logprob_lbl=False,
        ) + ("keep",)
        found = cache.lookup(key)  # a kept key binds a kept binding only
        if isinstance(found, _KeptBinding):
            binding = found
    if binding is None:
        runner = prepare_lm_head_det_loss(
            X,
            W,
            labels,
            chunk_size=chunk_size,
            need_dx=False,
            need_dw=False,
            entry="logprob",
            backend=backend,
            compact_rows=False if row_index is None else row_index,
            gemm_tuning=tuning,
            logprob_lbl=False,
            logprob_keep=True,
            _template_only=backend == "cake",
            _a_extent=True,
        )
        # the kept views are bound per call: every call launches through the templated binding
        binding = cast(_KeptBinding, _KeptBinding.from_runner(runner, hc))
        del runner
        if key is not None:
            cache.remember(key, binding)
    logp, lse, kept, labels_c = binding.forward_keep(X, W, labels, row_index, hc)
    return KeptForwardResult(
        loss=None,
        logp=scatter_rows(logp, row_index, T),
        lse=lse,
        memory=binding.memory,
        backend=backend,
        row_index=row_index,
        num_rows=T,
        logits=kept,
        labels_c=labels_c,
        row_valid=row_valid if row_index is not None else None,
    )


def backward_logprob_keep(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    lse: torch.Tensor,
    dlogp: torch.Tensor,
    logits: tuple,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    need_dx: bool = True,
    need_dw: bool = True,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    row_index: Any = _RECOUNT,
    _rlab: Optional[_GraphRlab] = None,
    _row_valid: Optional[torch.Tensor] = None,
    _labels_c: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """:func:`backward_logprob` over the kept logits ``logits`` of :func:`forward_logprob_keep`
    (:attr:`KeptForwardResult.logits`, ``cake`` backend): each chunk's ``dz`` is formed by ``row_grad`` over its kept
    view in place -- no logits GEMM; the chunk's ``X`` rows are gathered for the weight gradient only -- then ``dX`` /
    ``dW`` as there (bitwise the same).  The views serve one backward: this call marks them consumed and a second
    backward on them is a ``ValueError``.  ``row_index`` as in :func:`backward_logprob`
    (the forward's valid-row index, or a recount); the hidden valid-row count and ``logprob_dz`` do not apply.
    ``_rlab`` (internal) as in :func:`backward_logprob`.  ``_row_valid`` / ``_labels_c`` (internal; with the forward's
    ``row_index``): the forward's valid-row mask and bound labels (:attr:`KeptForwardResult.row_valid` /
    :attr:`KeptForwardResult.labels_c`) -- the backward forms neither again (the same mask and labels)."""
    if backend != "cake":
        raise ValueError("the kept logits (logprob_keep) run on the cake backend")
    problem = validate_lm_head_det_inputs(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        entry="logprob",
    )
    stream_mode = dw_stream_mode(dw_stream)
    tuning = _resolve_gemm_tuning(gemm_tuning)
    if not (need_dx or need_dw):
        return None, None
    T, H, V = problem.num_rows, problem.hidden, problem.vocab
    fused_dx = bool(need_dx and _resolve_dx_finalize(dx_finalize))
    compact = bool(T and _resolve_compact(compact_rows))
    if row_index is not _RECOUNT:
        if row_index is not None and not compact:
            raise ValueError("a valid-row index belongs to a compacted backward")
        if row_index is None or not fused_dx:
            row_valid = None
        elif _row_valid is not None:
            row_valid = _row_valid  # the forward's mask (the same count)
        else:
            row_valid = labels >= 0
    else:
        _labels_c = None
        row_index, row_valid = (
            valid_rows(
                labels, mask=fused_dx, extent=_a_extent_of(X.device, problem.chunk, backend)
            )
            if compact
            else (None, None)
        )
    rows = T if row_index is None else int(row_index.numel())
    if rows == 0:  # no rows, or every row ignored
        return (
            torch.zeros((T, H), dtype=torch.bfloat16, device=X.device)
            if need_dx
            else None,
            torch.zeros((V, H), dtype=torch.bfloat16, device=X.device)
            if need_dw
            else None,
        )
    _check_output(lse, "lse", (rows,), torch.float32)
    dlogp = dlogp.detach().reshape(T).to(torch.float32).contiguous()
    fuse = bool(need_dw and _resolve_fuse(fuse_dw_cast))
    dx_cast = not (fused_dx and row_index is not None)
    # the compact dX cast folds the label residuals of the one-slice chunks (:func:`cast_fold_rows`)
    cast_fold = not dx_cast
    fold_out: dict[str, Any] = {}
    cache = BINDING_CACHE
    key = None
    binding: Optional[_KeptBinding] = None
    if cache.enabled:
        key = logprob_backward_binding_key(
            X,
            W,
            labels,
            lse,
            dlogp,
            chunk_size=chunk_size,
            need_dx=need_dx,
            need_dw=need_dw,
            valid_rows=None if row_index is None else rows,
            fuse_dw_cast=fuse,
            gemm_tuning=tuning,
            dx_finalize=fused_dx,
            hidden_count=False,
            logprob_dz=False,
            cast_fold=cast_fold,
        ) + ("keep",)
        found = cache.lookup(key)  # a kept key binds a kept binding only
        if isinstance(found, _KeptBinding):
            binding = found
    if binding is None:
        runner = prepare_lm_head_det_loss(
            X,
            W,
            labels,
            chunk_size=chunk_size,
            need_dx=need_dx,
            need_dw=need_dw,
            entry="logprob",
            dlogp=dlogp,
            lse=lse,
            backend=backend,
            compact_rows=False if row_index is None else row_index,
            fuse_dw_cast=fuse,
            gemm_tuning=tuning,
            dx_finalize=fused_dx,
            dx_cast=dx_cast,
            dw_stream=stream_mode,
            logprob_dz=False,
            logprob_keep=True,
            cast_fold=cast_fold,
            _template_only=backend == "cake",
            _a_extent=True,
        )
        binding = cast(_KeptBinding, _KeptBinding.from_runner(runner))
        del runner
        if key is not None:
            cache.remember(key, binding)
    views = check_kept_logits(binding.plan, logits)
    for view in views:  # consumed from here on: row_grad overwrites them with dz
        setattr(view, _KEPT_SPENT, True)
    dx, dw = binding.backward_logprob_keep(
        X,
        W,
        labels,
        lse,
        dlogp,
        views,
        row_index,
        stream_mode,
        _rlab,
        fold_out,
        labels_c=_labels_c,
    )
    if dx is not None:
        dx = (
            scatter_rows(dx, row_index, T)
            if dx_cast
            else finalize_dx(
                dx,
                None,
                row_index,
                row_valid,
                T,
                backend=backend,
                fold=fold_out.pop("fold", None),
            )
        )
    return dx, dw


# ---------------------------------------------------------------------------
# Autograd Functions and the backend-level entry points
# ---------------------------------------------------------------------------


# Gradient placement of the loss entry (:func:`set_gradient_placement`).  ``"auto"`` (the default): the loss entry forms
# its gradient accumulators only where a backward can use them -- no gradient GEMM without an autograd graph (grad mode
# off, ``torch.no_grad`` / ``torch.inference_mode``, the first pass of a reentrant ``torch.utils.checkpoint``, no input
# requiring a gradient), and inside a non-reentrant ``torch.utils.checkpoint`` (selective activation checkpointing
# included) the checkpointed forward computes the loss only while the recomputation in the backward forms the
# accumulators (one gradient pass per step instead of two).  CPU offload or other saved-tensor hooks innermost and a
# torch whose checkpoint lacks the hook structure read below keep the fused forward.  The log-probability entry forms
# no gradient in its forward; under ``"auto"`` its checkpoint recomputation takes the checkpointed call's row results
# (:class:`_LogprobKept`).  ``"forward"``: every call with an input that requires a gradient forms
# them in its forward, also when no backward follows.  The outputs are the same bits either way (the same kernels on
# the same operands, in the same order).
GRADIENT_PLACEMENTS = ("auto", "forward")
_GRADIENT_PLACEMENT = {"mode": "auto"}


def gradient_placement() -> str:
    """The gradient placement of the loss entry (default ``"auto"``, see :func:`set_gradient_placement`)."""
    return _GRADIENT_PLACEMENT["mode"]


def set_gradient_placement(mode: str) -> str:
    """Set the gradient placement of the following loss entry calls of this process and return the previous one:
    ``"auto"`` (the default) forms the loss entry's gradients only where a backward can use them and, inside a
    non-reentrant ``torch.utils.checkpoint``, once per step (in the recomputation); ``"forward"`` forms them in every
    forward with an input that requires a gradient.  Read once per call; a checkpointed region's recomputation follows
    the placement its forward ran under."""
    if mode not in GRADIENT_PLACEMENTS:
        raise ValueError(
            f"gradient placement must be one of {GRADIENT_PLACEMENTS}, got {mode!r}"
        )
    previous = _GRADIENT_PLACEMENT["mode"]
    _GRADIENT_PLACEMENT["mode"] = mode
    return previous


# torch.utils.checkpoint (non-reentrant) packs the tensors an autograd Function saves through its own saved-tensor hooks:
# the checkpointed forward through ``_checkpoint_hook``'s pack hook (a closure over the call's ``_CheckpointFrame``), the
# recomputation in the backward through ``_recomputation_hook``'s (a closure over a weak reference to that frame and the
# graph key).  The innermost (top) hooks tell which pass a call runs in; any other hooks on top (CPU offload, ...) keep
# the call's fused forward.  A torch whose checkpoint lacks this structure keeps the fused forward everywhere.
#
# Selective activation checkpointing (``context_fn`` of ``create_selective_checkpoint_contexts``) also records the
# checkpointed forward's operators through a torch dispatch mode and replays them by position in the recomputation,
# which must therefore run the same operators.  An entry's operators are its own -- its buffers, bindings (keyed by the
# inputs' addresses, which a recomputation can change) and per-thread state, and the loss-only or fused forward each
# pass takes -- so while a selective checkpoint's mode is active every det autograd Function's forward runs with ALL
# active torch dispatch modes popped (:func:`_modes_off`): the selective checkpoint's, and any other on the stack (a
# user mode such as ``FlopCounterMode`` then does not see the entry's operators; a tracing mode such as
# ``FakeTensorMode`` or a ``torch.compile`` trace then gets real launches on fake inputs and fails loudly).  The call
# then behaves as in a plain non-reentrant checkpoint.
_DISPATCH_MODES = getattr(torch._C, "_len_torch_dispatch_stack", None)
_SELECTIVE_MODES = tuple(
    mode
    for mode in (
        getattr(_torch_checkpoint, "_CachingTorchDispatchMode", None),
        getattr(_torch_checkpoint, "_CachedTorchDispatchMode", None),
    )
    if isinstance(mode, type)
)
_MODE_STACK = getattr(_torch_dispatch, "_get_current_dispatch_mode_stack", None)


def _selective_checkpoint_modes() -> bool:
    """Whether a selective activation checkpoint's dispatch mode is active (read by every det autograd Function's
    forward under saved-tensor hooks; the forward then runs again with every active dispatch mode popped).  False on
    a torch without the private APIs read here (the entries then behave as before)."""
    if (
        not _SELECTIVE_MODES
        or _MODE_STACK is None
        or _DISPATCH_MODES is None
        or _DISABLE_MODES is None
    ):
        return False
    return _DISPATCH_MODES() > 0 and any(
        isinstance(mode, _SELECTIVE_MODES) for mode in _MODE_STACK()
    )


_CHECKPOINT_FIRST = "_checkpoint_hook.__init__.<locals>.pack_hook"
_CHECKPOINT_RECOMPUTE = "_recomputation_hook.__init__.<locals>.pack_hook"
_CHECKPOINT_SUPPORT: dict[str, bool] = {}
_TOP_SAVED_HOOKS_C = getattr(
    torch._C._autograd, "_top_saved_tensors_default_hooks", None
)
# the loss entry's forward reads it once per call with an input requiring a gradient (None: no saved-tensor hooks)
_TOP_SAVED_HOOKS = (
    _TOP_SAVED_HOOKS_C
    if _TOP_SAVED_HOOKS_C is not None
    else (lambda ignore_is_tracing: None)
)


def _nested_code(cls, name: str) -> Optional[types.CodeType]:
    code = getattr(getattr(cls, "__init__", None), "__code__", None)
    for const in getattr(code, "co_consts", ()):
        if isinstance(const, types.CodeType) and const.co_name == name:
            return const
    return None


def _checkpoint_supported() -> bool:
    """Whether this torch's ``torch.utils.checkpoint`` has the hook structure :func:`_checkpoint_pass` reads (checked
    once per process)."""
    ok = _CHECKPOINT_SUPPORT.get("ok")
    if ok is None:
        frame = getattr(_torch_checkpoint, "_CheckpointFrame", None)
        first = _nested_code(
            getattr(_torch_checkpoint, "_checkpoint_hook", None), "pack_hook"
        )
        again = _nested_code(
            getattr(_torch_checkpoint, "_recomputation_hook", None), "pack_hook"
        )
        ok = bool(
            _TOP_SAVED_HOOKS_C is not None
            and isinstance(frame, type)
            and "__weakref__" in vars(frame)
            and first is not None
            and "frame" in first.co_freevars
            and again is not None
            and {"target_frame_ref", "gid"} <= set(again.co_freevars)
        )
        _CHECKPOINT_SUPPORT["ok"] = ok
    return ok


class _CheckpointPass(NamedTuple):
    first: bool  # the checkpointed forward (False: its recomputation in a backward)
    frame: Any  # the call's torch.utils.checkpoint frame (None: not readable)
    graph: Any = None  # the recomputation's graph key


def _checkpoint_pass() -> Optional[_CheckpointPass]:
    """The non-reentrant ``torch.utils.checkpoint`` pass this call runs in, read from the top saved-tensor default
    hooks; ``None`` outside one (no hooks, other hooks on top, or an unsupported torch)."""
    hooks = _TOP_SAVED_HOOKS(False)
    if hooks is None or not _checkpoint_supported():
        return None
    # the recomputation's pack hook is wrapped by torch._dynamo.disable
    pack = inspect.unwrap(hooks[0])
    if getattr(pack, "__module__", None) != _torch_checkpoint.__name__:
        return None
    name = getattr(pack, "__qualname__", None)
    if name not in (_CHECKPOINT_FIRST, _CHECKPOINT_RECOMPUTE):
        return None
    cells = dict(zip(pack.__code__.co_freevars, pack.__closure__ or (), strict=False))
    frame_type = _torch_checkpoint._CheckpointFrame
    try:
        if name == _CHECKPOINT_FIRST:
            frame = cells["frame"].cell_contents
            return _CheckpointPass(
                True, frame if isinstance(frame, frame_type) else None
            )
        ref, graph = cells["target_frame_ref"].cell_contents, cells["gid"].cell_contents
    except (KeyError, ValueError):
        return _CheckpointPass(name == _CHECKPOINT_FIRST, None)
    frame = ref() if isinstance(ref, weakref.ReferenceType) else None
    return _CheckpointPass(
        False, frame if isinstance(frame, frame_type) else None, graph
    )


def _graph_key() -> Any:
    """The key ``torch.utils.checkpoint`` files a backward's recomputation under (its unpack hook's rule)."""
    group = getattr(
        getattr(_torch_checkpoint, "GraphExecGroup", None), "_get_current_group", None
    )
    key = group() if group is not None else None
    return torch._C._current_graph_task_id() if key is None else key


class _CheckpointCalls:
    """The loss entry calls of one checkpoint frame: per call of the checkpointed forward (in order) its key and whether
    it left its gradients to the recomputation; per graph the recomputation's call count; the state each recomputed
    call hands to its checkpointed call's backward (the fused forward's result, taken once)."""

    __slots__ = ("calls", "recomputed", "handed", "__weakref__")

    def __init__(self) -> None:
        self.calls: list = []
        self.recomputed: dict = {}
        self.handed: dict = {}


_CHECKPOINT_CALLS: "weakref.WeakKeyDictionary[Any, _CheckpointCalls]" = (
    weakref.WeakKeyDictionary()
)
_CHECKPOINT_LOCK = threading.Lock()


def _checkpoint_first_call(ckpt: _CheckpointPass, key: tuple, deferred: bool):
    """Record a call of the checkpointed forward; ``(calls, index)`` (``None``: the frame is not readable)."""
    if ckpt.frame is None:
        return None
    with _CHECKPOINT_LOCK:
        calls = _CHECKPOINT_CALLS.get(ckpt.frame)
        if calls is None:
            calls = _CHECKPOINT_CALLS[ckpt.frame] = _CheckpointCalls()
        calls.calls.append((key, deferred))
        return calls, len(calls.calls) - 1


def _checkpoint_recomputed_call(ckpt: _CheckpointPass):
    """The checkpointed call a call of the recomputation repeats: ``(calls, index, key, deferred)`` (``None``: unknown)."""
    if ckpt.frame is None:
        return None
    with _CHECKPOINT_LOCK:
        calls = _CHECKPOINT_CALLS.get(ckpt.frame)
        if calls is None:
            return None
        index = calls.recomputed.get(ckpt.graph, 0)
        calls.recomputed[ckpt.graph] = index + 1
        if index >= len(calls.calls):
            return None
        key, deferred = calls.calls[index]
        return calls, index, key, deferred


def _meta_key(t: Optional[torch.Tensor]):
    return None if t is None else (tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _detached(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return t.detach() if t is not None and t.requires_grad else t


class _SplitCall(NamedTuple):
    """A loss entry call whose gradients the checkpoint recomputation forms (gradient placement ``"auto"``)."""

    # the checkpointed call's frame record (None: not readable) and its position in the frame's calls
    calls: Optional[_CheckpointCalls]
    position: Optional[int]
    result: Optional[ForwardResult]  # the recomputed call: its fused forward's result


def _loss_call_key(
    X, W, labels, infer_logp, loss_weights, need_dx, need_dw, options
) -> tuple:
    """What a recomputed call must match to take over its checkpointed call's gradients: the inputs' metadata and the
    call's options (not their storage: hooks around the checkpoint, CPU offload for one, hand the recomputation copies)."""
    return (
        _meta_key(X),
        _meta_key(W),
        _meta_key(labels),
        _meta_key(infer_logp),
        _meta_key(loss_weights),
        need_dx,
        need_dw,
        repr(sorted(options.items())),
    )


def _loss_checkpoint_split(
    ctx,
    ckpt: _CheckpointPass,
    X,
    W,
    labels,
    infer_logp,
    loss_weights,
    need_dx,
    need_dw,
    options,
):
    """For a loss entry call in the checkpoint pass ``ckpt`` (:func:`_checkpoint_pass`, not ``None``): whether the call
    leaves its gradients to the recomputation, and (a recomputed call) the checkpointed call it hands its result to.  A
    checkpointed call that does gets ``ctx.split`` (with the options its backward's own fused forward would take)."""
    key = _loss_call_key(
        X, W, labels, infer_logp, loss_weights, need_dx, need_dw, options
    )
    if ckpt.first:
        split = gradient_placement() == "auto"
        record = _checkpoint_first_call(ckpt, key, split)
        if split:
            calls, index = record if record is not None else (None, None)
            ctx.split = _SplitCall(calls, index, None)
            ctx.options, ctx.need = options, (need_dx, need_dw)
        return split, None
    # the recomputation follows its checkpointed call (unknown: the placement decides, as it did there)
    record = _checkpoint_recomputed_call(ckpt)
    if record is None:
        return gradient_placement() == "auto", None
    calls, index, first_key, split = record
    return split, ((calls, index) if split and first_key == key else None)


def _detached_fold(fold: dict | None) -> dict | None:
    """A deferred weight gradient's fold operands (:func:`_dw_fold_operands`) with the call's ``X`` detached."""
    return None if fold is None else dict(fold, x=_detached(fold["x"]))


def _fold_tensors(fold: dict | None) -> tuple:
    """``(labels, rlab, x, xmap)`` of a deferred weight gradient's fold operands (``None`` each without them): the
    tensors the loss Function saves for its backward (:func:`_fold_of_saved`)."""
    if fold is None:
        return (None, None, None, None)
    return (fold["labels"], fold["rlab"], fold["x"], fold.get("xmap"))


def _fold_of_saved(labels, rlab, x, xmap) -> dict | None:
    """The fold operands of :func:`_fold_tensors` again (``None`` when the call deferred nothing)."""
    if labels is None:
        return None
    return {"labels": labels, "rlab": rlab, "x": x, "xmap": xmap}


def _row_view(part: torch.Tensor | None, whole: torch.Tensor | None):
    """``(row0, stop)`` when ``part`` is the row view ``whole[row0:stop]`` (same storage, dtype, strides and columns),
    else ``None``."""
    if part is None or whole is None or part.ndim != 2 or whole.ndim != 2:
        return None
    if (
        part.dtype != whole.dtype
        or part.device != whole.device
        or part.stride() != whole.stride()
        or part.shape[1] != whole.shape[1]
        or part.untyped_storage().data_ptr() != whole.untyped_storage().data_ptr()
    ):
        return None
    pitch = int(whole.stride(0)) * whole.element_size()
    offset = part.data_ptr() - whole.data_ptr()
    if pitch <= 0 or offset < 0 or offset % pitch:
        return None
    row0 = offset // pitch
    stop = row0 + int(part.shape[0])
    return (row0, stop) if stop <= int(whole.shape[0]) else None


def _save_deferred(ctx, result, *extra) -> None:
    """``ctx.save_for_backward`` of what a loss Function's backward reads of its forward's deferred weight gradient --
    ``(dz_last, x_last, x_src, x_idx, *extra, labels, rlab, x, xmap)``, the last four the operands its cast folds
    (:func:`_fold_tensors`) -- each tensor once: a view equal to an earlier one (:func:`_same_view`; the fold's ``X``
    is a compacted call's ``x_src``, an uncompacted one's ``X`` saved in ``extra``) is saved through it, and the
    deferred chunk's ``x_last``, rows of the fold's ``X``, is not saved but cut from it again, so saved-tensor hooks
    (an offload) pack ``X`` once.  Every saved tensor stays version-checked; :func:`_saved_deferred` gives the tuple
    back."""
    fold = _fold_tensors(getattr(result, "dw_fold", None))
    x_last = result.x_last
    rows = _row_view(x_last, fold[2])
    if rows is not None:
        x_last = None  # rows of the fold's X, saved through it
    unique: list[torch.Tensor] = []
    layout: list[int | None] = []
    for tensor in (result.dz_last, x_last, result.x_src, result.x_idx, *extra, *fold):
        if tensor is None:
            layout.append(None)
            continue
        at = next((i for i, u in enumerate(unique) if _same_view(u, tensor)), None)
        if at is None:
            at = len(unique)
            unique.append(tensor)
        layout.append(at)
    ctx.save_for_backward(*unique)
    ctx.deferred_saved = (tuple(layout), rows)


def _saved_deferred(ctx) -> tuple:
    """The tuple :func:`_save_deferred` saved, from ``ctx.saved_tensors`` (version-checked), ``x_last`` cut from the
    fold's ``X`` again."""
    layout, rows = ctx.deferred_saved
    saved = ctx.saved_tensors
    out = [None if at is None else saved[at] for at in layout]
    if rows is not None:
        out[1] = out[-2][rows[0] : rows[1]]
    return tuple(out)


def _hand_over(ctx, ckpt: _CheckpointPass, handed, result):
    """A recomputed call's fused-forward result, as the gradient state of its checkpointed call's backward (the outputs
    and the autograd history of its inputs left out)."""
    state = replace(
        result,
        loss=None,
        logp=None,
        x_last=_detached(result.x_last),
        x_src=_detached(result.x_src),
        dw_fold=_detached_fold(result.dw_fold),
    )
    # attributes set on the result past its fields (the opt-in budget forms' memory plan, row state, plan, inputs)
    names = {f.name for f in fields(result)}
    for name, value in vars(result).items():
        if name not in names:
            if isinstance(value, tuple):
                value = tuple(
                    _detached(v) if isinstance(v, torch.Tensor) else v for v in value
                )
            setattr(state, name, value)
    ctx.split = _SplitCall(None, None, state)
    if handed is not None:
        with _CHECKPOINT_LOCK:
            handed[0].handed[(ckpt.graph, handed[1])] = state


# The log-probability entries inside a non-reentrant ``torch.utils.checkpoint`` (gradient placement ``"auto"``): the
# checkpointed forward keeps its call's row results -- ``logp``, the FP32 row statistic ``lse``, the valid-row index
# and the compact temperature, O(T) bytes -- in the checkpoint frame, and the recomputation in the backward takes them
# instead of running the logits GEMMs again: it returns a copy of the same ``logp`` and saves the same row results, so
# the backward reads the bits the plain call's backward reads.  A recomputed call takes them only when it repeats its
# checkpointed call (paired per frame and graph by call order) on the same input tensors (the same objects, unchanged
# since: version counters) under the same options; otherwise, under the placement ``"forward"``, or after the kept
# ``logp`` was modified in place, it runs the forward.
class _LogprobKept(NamedTuple):
    """A checkpointed log-probability call's row results, kept for its recomputation."""

    key: tuple  # the call's options and its inputs' metadata and version counters
    refs: tuple  # weak references to the call's input tensors (None for an absent one)
    # an alias of the returned logp (its version counter tells an in-place change)
    logp: torch.Tensor
    logp_version: int
    saved: tuple  # the tensors the forward saves past X, W and labels
    extra: Any = None  # a non-tensor the backward reads (the scalar temperature)


class _LogprobCalls:
    """The log-probability entry calls of one checkpoint frame: per call of the checkpointed forward (in order) its kept
    row results (``None``: kept none) and per graph the recomputation's call count."""

    __slots__ = ("calls", "recomputed", "__weakref__")

    def __init__(self) -> None:
        self.calls: list = []
        self.recomputed: dict = {}


_LOGPROB_CHECKPOINT_CALLS: "weakref.WeakKeyDictionary[Any, _LogprobCalls]" = (
    weakref.WeakKeyDictionary()
)


def _logprob_call_key(inputs: tuple, options: tuple) -> tuple:
    """What a recomputed log-probability call must match to take its checkpointed call's row results."""
    meta = tuple(None if t is None else (_meta_key(t), t._version) for t in inputs)
    return meta + (repr(options),)


def _logprob_checkpoint_keep(
    ctx, ckpt: _CheckpointPass, key: tuple, inputs: tuple, logp, saved, extra=None
) -> None:
    """Record a log-probability call of the checkpointed forward, with its row results when a backward can follow
    (placement ``"auto"``, an input requiring a gradient)."""
    if ckpt.frame is None:
        return
    kept = None
    if gradient_placement() == "auto" and any(ctx.needs_input_grad[:2]):
        kept = _LogprobKept(
            key,
            tuple(None if t is None else weakref.ref(t) for t in inputs),
            logp.detach(),
            logp._version,
            tuple(_detached(t) for t in saved),
            extra,
        )
    with _CHECKPOINT_LOCK:
        calls = _LOGPROB_CHECKPOINT_CALLS.get(ckpt.frame)
        if calls is None:
            calls = _LOGPROB_CHECKPOINT_CALLS[ckpt.frame] = _LogprobCalls()
        calls.calls.append(kept)


def _logprob_checkpoint_take(
    ckpt: _CheckpointPass, key: tuple, inputs: tuple
) -> Optional[_LogprobKept]:
    """The kept row results of the checkpointed call a call of the recomputation repeats (``None``: run the
    forward)."""
    if ckpt.frame is None:
        return None
    with _CHECKPOINT_LOCK:
        calls = _LOGPROB_CHECKPOINT_CALLS.get(ckpt.frame)
        if calls is None:
            return None
        index = calls.recomputed.get(ckpt.graph, 0)
        calls.recomputed[ckpt.graph] = index + 1
        kept = calls.calls[index] if index < len(calls.calls) else None
    if (
        kept is None
        or kept.key != key
        or kept.logp._version != kept.logp_version
        or any(
            (ref is None) != (t is None) or (ref is not None and ref() is not t)
            for ref, t in zip(kept.refs, inputs, strict=True)
        )
    ):
        return None
    return kept


def _split_state(ctx, inputs, forward):
    """The gradient state of a call with ``ctx.split`` in its backward (after its inputs were unpacked, which ran the
    recomputation): the recomputed call's result, else ``forward`` (the fused forward) on the inputs."""
    split = ctx.split
    state = split.result
    if state is None and split.calls is not None:
        with _CHECKPOINT_LOCK:
            state = split.calls.handed.pop((_graph_key(), split.position), None)
    if state is None:
        X, W, labels, infer_logp, loss_weights = inputs
        need_dx, need_dw = ctx.need
        state = forward(
            X,
            W,
            labels,
            infer_logp=infer_logp,
            loss_weights=loss_weights,
            need_dx=need_dx,
            need_dw=need_dw,
            **ctx.options,
        )
    return state


def _loss_forward_hooked(
    ctx, X, W, labels, infer_logp, loss_weights, need_dx, need_dw, options
):
    """The loss entry's forward under saved-tensor hooks: inside a non-reentrant ``torch.utils.checkpoint`` with the
    gradient placement ``"auto"`` the checkpointed forward computes the loss (and logp) only and the recomputation
    hands its fused forward's gradient state to the checkpointed call's backward (``ctx.split``); both save the call's
    inputs.  ``None``: the fused forward (other hooks on top, an unsupported torch, the placement ``"forward"``)."""
    ckpt = _checkpoint_pass()
    if ckpt is None:
        return None
    split, handed = _loss_checkpoint_split(
        ctx, ckpt, X, W, labels, infer_logp, loss_weights, need_dx, need_dw, options
    )
    if not split:
        return None
    ctx.set_materialize_grads(False)
    ctx.num_rows = int(X.shape[0])
    ctx.grad_weight_dtype = options["grad_weight_dtype"]
    ctx.backend = options["backend"]
    # a checkpointed call saves its inputs in both passes: the same count and metadata for checkpoint's check
    ctx.save_for_backward(X, W, labels, infer_logp, loss_weights)
    first = ckpt.first
    result = forward_loss(
        X,
        W,
        labels,
        infer_logp=infer_logp,
        loss_weights=loss_weights,
        need_dx=need_dx and not first,
        need_dw=need_dw and not first,
        **options,
    )
    if not first:
        _hand_over(ctx, ckpt, handed, result)
    ctx.mark_non_differentiable(result.logp)
    return result.loss, result.logp


def _loss_backward_split(ctx, grad_loss):
    """``(dX, dW)`` of a call with ``ctx.split``: its gradient state is the recomputation's (unpacking the inputs runs
    it) or, without a handed result, this backward's own fused forward."""
    state = _split_state(ctx, ctx.saved_tensors, forward_loss)
    if ctx.num_rows == 0 or (
        state.row_index is not None and state.row_index.numel() == 0
    ):
        dx = (
            None
            if state.dx_acc is None
            else torch.zeros(
                (ctx.num_rows, state.dx_acc.shape[1]),
                dtype=torch.bfloat16,
                device=state.dx_acc.device,
            )
        )
        dw = (
            None
            if state.dw_acc is None
            else _zero_gradient(state.dw_acc, grad_loss, ctx.grad_weight_dtype)
        )  # cast(g * 0), as ForwardResult.backward forms it
        return dx, dw
    return backward_loss(
        state.dx_acc,
        state.dw_acc,
        grad_loss,
        grad_weight_dtype=ctx.grad_weight_dtype,
        backend=ctx.backend,
        row_index=state.row_index,
        num_rows=ctx.num_rows,
        dz_last=state.dz_last,
        x_last=state.x_last,
        x_src=state.x_src,
        x_idx=state.x_idx,
        row_valid=state.row_valid,
        gemm_tuning=state.gemm_tuning,
        dw_fold=state.dw_fold,
    )


class CakeLMHeadDetLossFunction(torch.autograd.Function):
    """Entry (a): the forward produces the FP32 gradient accumulators; the backward scales and casts them.

    Gradient placement ``"auto"`` (:func:`set_gradient_placement`) inside a non-reentrant ``torch.utils.checkpoint``:
    the checkpointed forward computes the loss only and saves the call's inputs; the recomputation in the backward runs
    the fused forward, saves the same inputs and hands its result to the checkpointed call's backward (which runs the
    fused forward itself when nothing was handed over).  The outputs are the fused forward's bits either way."""

    @staticmethod
    def forward(
        ctx,
        X,
        W,
        labels,
        objective,
        loss_div,
        infer_logp,
        loss_weights,
        chunk_size,
        return_logp,
        grad_weight_dtype,
        backend,
        compact_rows,
        fuse_dw_cast,
        dx_finalize,
        dw_stream,
        hidden_count,
        gemm_tuning,
    ):
        need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        one_chunk_count = True
        # under saved-tensor hooks: a non-reentrant torch.utils.checkpoint's passes leave the gradients to the
        # recomputation (gradient placement "auto"); the plain step (no hooks) and other hooks run the fused forward.
        # Under a selective checkpoint's modes (any need_dx / need_dw): again, with the dispatch modes popped
        if _TOP_SAVED_HOOKS(False) is not None and (
            need_dx or need_dw or _selective_checkpoint_modes()
        ):
            if _selective_checkpoint_modes():
                with _modes_off():
                    return CakeLMHeadDetLossFunction.forward(
                        ctx,
                        X,
                        W,
                        labels,
                        objective,
                        loss_div,
                        infer_logp,
                        loss_weights,
                        chunk_size,
                        return_logp,
                        grad_weight_dtype,
                        backend,
                        compact_rows,
                        fuse_dw_cast,
                        dx_finalize,
                        dw_stream,
                        hidden_count,
                        gemm_tuning,
                    )
            out = _loss_forward_hooked(
                ctx,
                X,
                W,
                labels,
                infer_logp,
                loss_weights,
                need_dx,
                need_dw,
                dict(
                    objective=objective,
                    loss_div=loss_div,
                    chunk_size=chunk_size,
                    grad_weight_dtype=grad_weight_dtype,
                    backend=backend,
                    compact_rows=compact_rows,
                    fuse_dw_cast=fuse_dw_cast,
                    dx_finalize=dx_finalize,
                    dw_stream=dw_stream,
                    hidden_count=hidden_count,
                    gemm_tuning=gemm_tuning,
                    return_logp=bool(return_logp),
                    # both passes of a checkpointed one-chunk call keep the host count: measured slower with the
                    # loss entry's one-chunk hidden count (its device prologue runs in both passes)
                    _one_chunk_count=False,
                ),
            )
            if out is not None:
                return out
            one_chunk_count = _checkpoint_pass() is None
        result = forward_loss(
            X,
            W,
            labels,
            objective=objective,
            loss_div=loss_div,
            infer_logp=infer_logp,
            loss_weights=loss_weights,
            chunk_size=chunk_size,
            need_dx=need_dx,
            need_dw=need_dw,
            grad_weight_dtype=grad_weight_dtype,
            backend=backend,
            compact_rows=compact_rows,
            fuse_dw_cast=fuse_dw_cast,
            dx_finalize=dx_finalize,
            dw_stream=dw_stream,
            hidden_count=hidden_count,
            gemm_tuning=gemm_tuning,
            return_logp=bool(return_logp),
            _one_chunk_count=one_chunk_count,
        )
        ctx.set_materialize_grads(False)
        ctx.dx_acc, ctx.dw_acc = (
            result.dx_acc,
            result.dw_acc,
        )  # saved state, never mutated
        # the deferred weight gradient's operands: the last chunk's dz rows and its X rows, the latter a view of the
        # input X (or X itself with the chunk's row index when compacted) -- saved through the autograd context so an
        # in-place write to X between the forward and the backward raises PyTorch's saved-tensor version error
        # instead of yielding a stale dW; with the operands its cast folds (the call's loop labels, their FP32 label
        # residuals, the launched X and its row map, :func:`_dw_fold_operands`), X saved once (:func:`_save_deferred`)
        _save_deferred(ctx, result)
        ctx.row_index, ctx.num_rows = (
            result.row_index,
            int(X.shape[0]),
        )  # compacted: dx_acc holds the rows of row_index
        ctx.row_valid = (
            result.row_valid
        )  # the fused dX finalize's valid-row mask (None otherwise)
        ctx.grad_weight_dtype = grad_weight_dtype
        ctx.backend = backend
        # the forward's resolved GEMM knobs: the deferred weight-gradient GEMM takes them
        ctx.gemm_tuning = result.gemm_tuning
        ctx.empty = X.shape[0] == 0 or (
            result.row_index is not None and result.row_index.numel() == 0
        )
        ctx.split = None
        ctx.mark_non_differentiable(result.logp)
        return result.loss, result.logp

    @staticmethod
    def backward(ctx, grad_loss, grad_logp=None):
        none = (None,) * 17
        if grad_loss is None:
            return none
        if ctx.split is not None:
            return _loss_backward_split(ctx, grad_loss) + none[2:]
        if ctx.empty:  # T == 0 or every row ignored: zero gradients without binding or launching a program
            dx = (
                None
                if ctx.dx_acc is None
                else torch.zeros(
                    (ctx.num_rows, ctx.dx_acc.shape[1]),
                    dtype=torch.bfloat16,
                    device=ctx.dx_acc.device,
                )
            )
            dw = (
                None
                if ctx.dw_acc is None
                else _zero_gradient(ctx.dw_acc, grad_loss, ctx.grad_weight_dtype)
            )  # cast(g * 0), as ForwardResult.backward forms it
            return (dx, dw) + none[2:]
        dz_last, x_last, x_src, x_idx, *fold = _saved_deferred(ctx)
        dx, dw = backward_loss(
            ctx.dx_acc,
            ctx.dw_acc,
            grad_loss,
            grad_weight_dtype=ctx.grad_weight_dtype,
            backend=ctx.backend,
            row_index=ctx.row_index,
            num_rows=ctx.num_rows,
            dz_last=dz_last,
            x_last=x_last,
            x_src=x_src,
            x_idx=x_idx,
            row_valid=ctx.row_valid,
            gemm_tuning=ctx.gemm_tuning,
            dw_fold=_fold_of_saved(*fold),
        )
        return (dx, dw) + none[2:]


class CakeLMHeadDetLogprobFunction(torch.autograd.Function):
    """Entry (b): the forward saves the row statistic; the backward recomputes the logits."""

    @staticmethod
    def forward(
        ctx,
        X,
        W,
        labels,
        chunk_size,
        backend,
        compact_rows,
        fuse_dw_cast,
        dx_finalize,
        dw_stream,
        hidden_count,
        gemm_tuning,
        logprob_dz,
        logprob_lbl,
    ):
        if _TOP_SAVED_HOOKS(False) is not None and _selective_checkpoint_modes():
            with _modes_off():  # under a selective checkpoint's modes: popped (see _selective_checkpoint_modes)
                return CakeLMHeadDetLogprobFunction.forward(
                    ctx,
                    X,
                    W,
                    labels,
                    chunk_size,
                    backend,
                    compact_rows,
                    fuse_dw_cast,
                    dx_finalize,
                    dw_stream,
                    hidden_count,
                    gemm_tuning,
                    logprob_dz,
                    logprob_lbl,
                )
        # every switch is resolved (and validated) once here, before any launch: the backward plans its chunks on the
        # forward's valid-row index under the same switches, the forward and the backward bind with the same GEMM knobs
        compact = _resolve_compact(compact_rows)
        fuse = _resolve_fuse(fuse_dw_cast)
        fused_dx = _resolve_dx_finalize(dx_finalize)
        stream_mode = dw_stream_mode(dw_stream)
        hidden = _resolve_hidden_count(hidden_count)
        tuning = _resolve_gemm_tuning(gemm_tuning)
        dz_arm = _resolve_logprob_dz(logprob_dz)
        lbl_arm = _resolve_logprob_lbl(logprob_lbl)
        ckpt = _checkpoint_pass() if _TOP_SAVED_HOOKS(False) is not None else None
        if ckpt is not None:
            inputs = (X, W, labels)
            key = _logprob_call_key(
                inputs,
                (chunk_size, backend, compact, hidden, _tuning_key(tuning), lbl_arm),
            )
            kept = None if ckpt.first else _logprob_checkpoint_take(ckpt, key, inputs)
        ctx.set_materialize_grads(False)
        if ckpt is not None and kept is not None:
            # the recomputation of a checkpointed call: its row results, no logits GEMM (see _LogprobKept)
            logp, (lse, row_index) = kept.logp.clone(), kept.saved
        else:
            result = forward_logprob(
                X,
                W,
                labels,
                chunk_size=chunk_size,
                backend=backend,
                compact_rows=compact,
                hidden_count=hidden,
                gemm_tuning=tuning,
                logprob_lbl=lbl_arm,
            )
            logp, lse, row_index = result.logp, result.lse, result.row_index
            if ckpt is not None and ckpt.first:
                _logprob_checkpoint_keep(ctx, ckpt, key, inputs, logp, (lse, row_index))
        # the valid-row index rides along: the backward plans its chunks without counting the rows again
        ctx.save_for_backward(X, W, labels, lse, row_index)
        ctx.chunk_size, ctx.backend, ctx.compact = (
            chunk_size,
            backend,
            compact,
        )
        ctx.fuse_dw_cast = fuse
        ctx.dx_finalize = fused_dx
        ctx.dw_stream = stream_mode
        ctx.hidden_count = hidden
        ctx.gemm_tuning = tuning
        ctx.logprob_dz = dz_arm
        # the graph's label residuals (_logprob_graph_rlab: its first backward takes them); a checkpoint's
        # recomputation hands its row results to the checkpointed call, whose backward binds that call's
        ctx.rlab = (
            None
            if ckpt is not None and kept is not None
            else _logprob_graph_rlab(
                X,
                row_index,
                backend=backend,
                need_dx=bool(ctx.needs_input_grad[0]),
                need_dw=bool(ctx.needs_input_grad[1]),
            )
        )
        return logp

    @staticmethod
    def backward(ctx, dlogp):
        if dlogp is None:
            return (None,) * 13
        dx, dw = _logprob_backward(ctx, dlogp, ctx.saved_tensors)
        return (dx, dw) + (None,) * 11


def _logprob_backward(ctx, dlogp, saved) -> tuple:
    """``(dX, dW)`` of :class:`CakeLMHeadDetLogprobFunction`'s backward from its saved tensors ``saved`` (``X``,
    ``W``, ``labels``, ``lse``, ``row_index``), unpacked once by the caller (a subclass that reads them first, the
    package's opt-in automatic form among them; a second unpack inside a non-reentrant checkpoint raises)."""
    X, W, labels, lse, row_index = saved
    need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
    grads = backward_logprob(
        X,
        W,
        labels,
        lse,
        dlogp,
        chunk_size=ctx.chunk_size,
        need_dx=need_dx,
        need_dw=need_dw,
        backend=ctx.backend,
        compact_rows=ctx.compact,
        fuse_dw_cast=ctx.fuse_dw_cast,
        dx_finalize=ctx.dx_finalize,
        dw_stream=ctx.dw_stream,
        hidden_count=ctx.hidden_count,
        gemm_tuning=ctx.gemm_tuning,
        logprob_dz=ctx.logprob_dz,
        row_index=row_index,
        _rlab=getattr(ctx, "rlab", None),
    )
    _release_graph_rlab(ctx)
    return grads


class CakeLMHeadDetLogprobTemperatureFunction(torch.autograd.Function):
    """:class:`CakeLMHeadDetLogprobFunction` of a call with a temperature (:func:`cake_lm_head_det_train_logprob`)."""

    @staticmethod
    def forward(
        ctx,
        X,
        W,
        labels,
        chunk_size,
        backend,
        compact_rows,
        fuse_dw_cast,
        dx_finalize,
        dw_stream,
        hidden_count,
        gemm_tuning,
        logprob_dz,
        logprob_lbl,
        temperature,
        check_temperature,
    ):
        if _TOP_SAVED_HOOKS(False) is not None and _selective_checkpoint_modes():
            with _modes_off():  # under a selective checkpoint's modes: popped (see _selective_checkpoint_modes)
                return CakeLMHeadDetLogprobTemperatureFunction.forward(
                    ctx,
                    X,
                    W,
                    labels,
                    chunk_size,
                    backend,
                    compact_rows,
                    fuse_dw_cast,
                    dx_finalize,
                    dw_stream,
                    hidden_count,
                    gemm_tuning,
                    logprob_dz,
                    logprob_lbl,
                    temperature,
                    check_temperature,
                )
        # every switch is resolved (and validated) once here, before any launch: the backward plans its chunks on the
        # forward's valid-row index under the same switches, the forward and the backward bind with the same GEMM knobs
        compact = _resolve_compact(compact_rows)
        fuse = _resolve_fuse(fuse_dw_cast)
        fused_dx = _resolve_dx_finalize(dx_finalize)
        stream_mode = dw_stream_mode(dw_stream)
        hidden = _resolve_hidden_count(hidden_count)
        tuning = _resolve_gemm_tuning(gemm_tuning)
        dz_arm = _resolve_logprob_dz(logprob_dz)
        lbl_arm = _resolve_logprob_lbl(logprob_lbl)
        ckpt = _checkpoint_pass() if _TOP_SAVED_HOOKS(False) is not None else None
        if ckpt is not None:
            tau_in = temperature if isinstance(temperature, torch.Tensor) else None
            inputs = (X, W, labels, tau_in)
            key = _logprob_call_key(
                inputs,
                (
                    chunk_size,
                    backend,
                    compact,
                    hidden,
                    _tuning_key(tuning),
                    lbl_arm,
                    logprob_dz,
                    None if tau_in is not None else temperature,
                    bool(check_temperature),
                ),
            )
            kept = None if ckpt.first else _logprob_checkpoint_take(ckpt, key, inputs)
        ctx.set_materialize_grads(False)
        if ckpt is not None and kept is not None:
            # the recomputation of a checkpointed call: its row results, no logits GEMM (see _LogprobKept)
            logp, saved, temperature_scalar = kept.logp.clone(), kept.saved, kept.extra
        else:
            # the temperature is validated once, before any launch (both arms' explicit switches are known here)
            tau = _resolve_temperature(
                temperature,
                int(X.shape[0]) if X.ndim else 0,
                X.device,
                check=bool(check_temperature),
            )
            _check_temperature_arms(tau is not None, logprob_lbl, logprob_dz)
            result = forward_logprob_temperature(
                X,
                W,
                labels,
                chunk_size=chunk_size,
                backend=backend,
                compact_rows=compact,
                hidden_count=hidden,
                gemm_tuning=tuning,
                logprob_lbl=lbl_arm,
                temperature=tau,
            )
            logp = result.logp
            saved = (
                result.lse,
                result.row_index,
                result.temperature_rows,
                tau.value if tau is not None and tau.kind == "tensor" else None,
            )
            temperature_scalar = (
                tau.value if tau is not None and tau.kind == "scalar" else None
            )
            if ckpt is not None and ckpt.first:
                _logprob_checkpoint_keep(
                    ctx, ckpt, key, inputs, logp, saved, temperature_scalar
                )
        # the valid-row index rides along: the backward plans its chunks without counting the rows again; so does the
        # compact temperature the forward's kernels read (no second gather) and the resolved temperature itself -- the
        # caller's per-token [T] tensor (saved, not copied) or the scalar -- which the zero-gradient row skip gathers
        # in its own row order
        ctx.save_for_backward(X, W, labels, *saved)
        ctx.temperature_scalar = temperature_scalar
        ctx.chunk_size, ctx.backend, ctx.compact = (
            chunk_size,
            backend,
            compact,
        )
        ctx.fuse_dw_cast = fuse
        ctx.dx_finalize = fused_dx
        ctx.dw_stream = stream_mode
        ctx.hidden_count = hidden
        ctx.gemm_tuning = tuning
        ctx.logprob_dz = dz_arm
        # the graph's label residuals (as in CakeLMHeadDetLogprobFunction.forward)
        ctx.rlab = (
            None
            if ckpt is not None and kept is not None
            else _logprob_graph_rlab(
                X,
                saved[1],
                backend=backend,
                need_dx=bool(ctx.needs_input_grad[0]),
                need_dw=bool(ctx.needs_input_grad[1]),
            )
        )
        return logp

    @staticmethod
    def backward(ctx, dlogp):
        if dlogp is None:
            return (None,) * 15
        dx, dw = _logprob_temperature_backward(ctx, dlogp, ctx.saved_tensors)
        return (dx, dw) + (None,) * 13


def _logprob_temperature_backward(ctx, dlogp, saved) -> tuple:
    """``(dX, dW)`` of :class:`CakeLMHeadDetLogprobTemperatureFunction`'s backward from its saved tensors ``saved``
    (``X``, ``W``, ``labels``, ``lse``, ``row_index``, ``tau_rows``, ``tau_tokens``), unpacked once by the caller (as
    :func:`_logprob_backward`)."""
    X, W, labels, lse, row_index, tau_rows, tau_tokens = saved
    # the forward's resolved temperature (None: the forward ran without one)
    tau = (
        _Temperature("tensor", tau_tokens)
        if tau_tokens is not None
        else _Temperature("scalar", ctx.temperature_scalar)
        if ctx.temperature_scalar is not None
        else None
    )
    need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
    grads = backward_logprob_temperature(
        X,
        W,
        labels,
        lse,
        dlogp,
        chunk_size=ctx.chunk_size,
        need_dx=need_dx,
        need_dw=need_dw,
        backend=ctx.backend,
        compact_rows=ctx.compact,
        fuse_dw_cast=ctx.fuse_dw_cast,
        dx_finalize=ctx.dx_finalize,
        dw_stream=ctx.dw_stream,
        hidden_count=ctx.hidden_count,
        gemm_tuning=ctx.gemm_tuning,
        logprob_dz=ctx.logprob_dz,
        row_index=row_index,
        temperature=tau if tau_rows is not None else None,
        temperature_rows=tau_rows,
        _rlab=getattr(ctx, "rlab", None),
    )
    _release_graph_rlab(ctx)
    return grads


class CakeLMHeadDetLogprobKeepFunction(torch.autograd.Function):
    """Entry (b) with the kept logits (:func:`cake_lm_head_det_train_logprob_keep`): the forward saves the row statistic
    and the kept logits; the first backward forms ``dz`` from them, a later one (a retained graph) recomputes.
    ``row_index`` (optional, last): the caller's valid-row index (:func:`forward_logprob_keep`; the opt-in module's
    ``num_valid_rows``); omitted, the forward counts the valid rows itself.  The backward returns one gradient slot per
    input either way (PyTorch drops trailing ``None`` slots past the inputs given)."""

    @staticmethod
    def forward(
        ctx,
        X,
        W,
        labels,
        chunk_size,
        compact_rows,
        fuse_dw_cast,
        dx_finalize,
        dw_stream,
        hidden_count,
        gemm_tuning,
        logprob_dz,
        row_index=_RECOUNT,
    ):
        if _TOP_SAVED_HOOKS(False) is not None and _selective_checkpoint_modes():
            with _modes_off():  # under a selective checkpoint's modes: popped (see _selective_checkpoint_modes)
                return CakeLMHeadDetLogprobKeepFunction.forward(
                    ctx,
                    X,
                    W,
                    labels,
                    chunk_size,
                    compact_rows,
                    fuse_dw_cast,
                    dx_finalize,
                    dw_stream,
                    hidden_count,
                    gemm_tuning,
                    logprob_dz,
                    row_index,
                )
        compact = _resolve_compact(compact_rows)
        hidden = _resolve_hidden_count(hidden_count)
        tuning = _resolve_gemm_tuning(gemm_tuning)
        result = forward_logprob_keep(
            X,
            W,
            labels,
            chunk_size=chunk_size,
            compact_rows=compact,
            hidden_count=hidden,
            gemm_tuning=tuning,
            row_index=row_index,
        )
        ctx.set_materialize_grads(False)
        # the kept logits are saved tensors too, so a non-reentrant checkpoint drops them with the rest; ``row_grad``
        # overwrites them with ``dz`` through a raw pointer (no version-counter bump), so the first backward spends
        # them (``ctx.kept`` True -> False) and a later one through a retained graph recomputes (bitwise the same).
        # The forward's valid-row mask and bound labels follow the row index: the kept backward forms neither again.
        ctx.save_for_backward(
            X,
            W,
            labels,
            result.lse,
            result.row_index,
            result.row_valid,
            result.labels_c,
            *(result.logits or ()),
        )
        ctx.kept = result.logits is not None
        ctx.chunk_size, ctx.compact = (
            chunk_size,
            compact,
        )
        ctx.fuse_dw_cast = _resolve_fuse(fuse_dw_cast)
        ctx.dx_finalize = _resolve_dx_finalize(dx_finalize)
        ctx.dw_stream = dw_stream_mode(dw_stream)
        ctx.hidden_count = hidden
        ctx.gemm_tuning = tuning
        ctx.logprob_dz = _resolve_logprob_dz(logprob_dz)
        # the graph's label residuals (_logprob_graph_rlab): the first backward's row_grad over the kept logits stores
        # every row, a later one (a retained graph) recomputes with the dz arm over the same rows
        ctx.rlab = _logprob_graph_rlab(
            X,
            result.row_index,
            backend="cake",
            need_dx=bool(ctx.needs_input_grad[0]),
            need_dw=bool(ctx.needs_input_grad[1]),
        )
        return result.logp

    @staticmethod
    def backward(ctx, dlogp):
        if dlogp is None:
            return (None,) * 12
        need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        X, W, labels, lse, row_index, row_valid, labels_c, *kept = ctx.saved_tensors
        common = dict(
            chunk_size=ctx.chunk_size,
            need_dx=need_dx,
            need_dw=need_dw,
            compact_rows=ctx.compact,
            fuse_dw_cast=ctx.fuse_dw_cast,
            dx_finalize=ctx.dx_finalize,
            dw_stream=ctx.dw_stream,
            gemm_tuning=ctx.gemm_tuning,
            row_index=row_index,
            _rlab=getattr(ctx, "rlab", None),
        )
        if ctx.kept and (need_dx or need_dw):
            ctx.kept = False  # spent: row_grad overwrites them with dz
            dx, dw = backward_logprob_keep(
                X,
                W,
                labels,
                lse,
                dlogp,
                tuple(kept),
                _row_valid=row_valid,
                _labels_c=labels_c,
                **common,
            )
        else:
            dx, dw = backward_logprob(
                X,
                W,
                labels,
                lse,
                dlogp,
                hidden_count=ctx.hidden_count,
                logprob_dz=ctx.logprob_dz,
                **common,
            )
        _release_graph_rlab(ctx)
        return (dx, dw) + (None,) * 10


def cake_lm_head_det_train_loss(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str = "ce",
    loss_div=None,
    infer_logp: Optional[torch.Tensor] = None,
    loss_weights: Optional[torch.Tensor] = None,
    ratio_cap: float = 2.0,
    ratio_weight: str = "masked",
    topk_ids: Optional[torch.Tensor] = None,
    topk_infer_logp: Optional[torch.Tensor] = None,
    tail_infer_prob: Optional[torch.Tensor] = None,
    fp32_logits: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    return_logp: bool = False,
    grad_weight_dtype: torch.dtype = torch.bfloat16,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
):
    """Differentiable chunked LM-head + loss (see the module docstring); returns the FP32 scalar
    ``loss`` and, with ``return_logp``, the detached FP32 ``logp [T]``.

    ``grad_weight_dtype`` must equal ``W.dtype`` here: PyTorch's autograd engine
    casts every gradient to its leaf's dtype, so an FP32 ``dW`` cannot leave
    this entry through ``W.grad`` for a BF16 ``W``.  Use ``forward_loss(...,
    need_dw=True)`` + ``backward_loss(dx_acc, dw_acc, g, grad_weight_dtype=
    torch.float32, row_index=result.row_index, num_rows=result.num_rows)`` for
    an FP32 weight gradient.

    The switches, each a keyword whose ``None`` (the default) selects the
    documented default -- this module reads no environment variable:

    * ``compact_rows`` (default ``True``, :func:`compact_rows_default`): chunk
      over the valid rows only; the ``dX`` rows of ignored tokens are exact
      zeros either way.
    * ``fuse_dw_cast`` (default ``True``, :func:`fuse_dw_cast_default`): the last
      chunk's weight-gradient GEMM runs in the backward with the upstream scale
      and the cast fused into its epilogue (bitwise the same ``dW``, one pass
      over ``dW`` fewer; a one-chunk call keeps no FP32 ``dW`` accumulator).
    * ``dx_finalize`` (default ``True``, :func:`dx_finalize_default`): a sliced
      dX GEMM's slabs are added with one kernel and a compacted call's
      ``[T, H]`` ``dX`` is written in one pass (bitwise the same ``dX``).
    * ``dw_stream`` (default ``None`` = ``"auto"``, :func:`dw_stream_mode`):
      each chunk's weight-gradient accumulate GEMM on the per-device side
      stream -- ``"auto"`` for calls of :data:`DW_STREAM_MIN_CHUNKS` chunks or
      more, ``True`` every multi-chunk call, ``False`` never (bitwise the same
      outputs).
    * ``hidden_count`` (default ``True``, :func:`hidden_count_default`): a
      compacted call counts its valid rows on the device and queues chunk 0's
      gather and logits GEMM before the count reaches the host (bitwise the
      same outputs).
    * ``gemm_tuning`` (default ``None`` = ``{}``, :func:`gemm_tuning_default`):
      explicit per-GEMM knobs, e.g. ``{"dx": {"tile_n": 256}}``, winning over
      the per-chunk rules for the knobs they name.

    Gradient placement (:func:`set_gradient_placement`, default ``"auto"``): a
    call that no backward can follow (grad mode off, also the first pass of a
    reentrant ``torch.utils.checkpoint``, or no input requiring a gradient)
    computes ``loss`` (and ``logp``) only, without a gradient GEMM; inside a
    non-reentrant ``torch.utils.checkpoint`` the checkpointed forward computes
    the loss only and the recomputation in the backward forms the gradient
    accumulators, so a checkpointed step runs the gradient GEMMs once (CPU
    offload or other saved-tensor hooks innermost keep the fused forward).
    Under selective activation checkpointing the call runs with every active
    torch dispatch mode popped (``_selective_checkpoint_modes``) and behaves
    the same way.
    The outputs are the same bits as with ``"forward"`` (gradients formed in
    every forward).

    Zero-weight policy rows (a compacted policy call of at least
    :func:`zero_weight_min_rows` rows, :func:`forward_loss`): the rows whose
    ``loss_weights`` entry is ``+0`` / ``-0`` stay out of the gradient GEMMs
    (their ``dX`` rows are exact ``+0``); with ``return_logp`` their ``logp``
    comes from a logp-only pass (the same bits); the loss follows
    :func:`set_zero_weight_loss_mode` (default ``"exact"``: the bits of the
    call without the split).
    """
    if cake_policy.requested(objective, ratio_cap, ratio_weight, topk_ids, topk_infer_logp, tail_infer_prob, fp32_logits):
        from . import cake_backend_opt_in

        return cake_backend_opt_in.cake_lm_head_det_train_loss(
            X, W, labels, objective=objective, loss_div=loss_div,
            infer_logp=infer_logp, loss_weights=loss_weights,
            ratio_cap=ratio_cap,
            ratio_weight=ratio_weight,
            topk_ids=topk_ids,
            topk_infer_logp=topk_infer_logp,
            tail_infer_prob=tail_infer_prob,
            fp32_logits=fp32_logits,
            chunk_size=chunk_size, return_logp=return_logp,
            grad_weight_dtype=grad_weight_dtype, backend=backend,
            compact_rows=compact_rows, fuse_dw_cast=fuse_dw_cast,
            dx_finalize=dx_finalize, dw_stream=dw_stream,
            hidden_count=hidden_count, gemm_tuning=gemm_tuning,
        )
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if grad_weight_dtype not in GRAD_WEIGHT_DTYPES:
        raise ValueError("grad_weight_dtype must be torch.bfloat16 or torch.float32")
    if grad_weight_dtype != W.dtype:
        raise ValueError(
            f"grad_weight_dtype={grad_weight_dtype} differs from W.dtype={W.dtype}: the autograd engine casts "
            "every gradient to its leaf's dtype, so this entry cannot return it; use forward_loss(..., need_dw=True) + "
            "backward_loss(dx_acc, dw_acc, g, grad_weight_dtype=torch.float32, row_index=..., num_rows=...) for an FP32 dW"
        )
    if (
        not (
            torch.is_grad_enabled()
            and (
                X.requires_grad
                or W.requires_grad
                or (infer_logp is not None and infer_logp.requires_grad)
                or (loss_weights is not None and loss_weights.requires_grad)
            )
        )
        and _GRADIENT_PLACEMENT["mode"] == "auto"
    ):
        # no autograd graph follows (grad mode off -- also a reentrant checkpoint's first pass -- or no input that
        # requires a gradient; an infer_logp / loss_weights that does keeps the autograd entry, whose forward forms no
        # gradient when X and W are frozen): the loss (and logp) only, no gradient GEMM
        result = forward_loss(
            X,
            W,
            labels,
            objective=objective,
            loss_div=loss_div,
            infer_logp=infer_logp,
            loss_weights=loss_weights,
            chunk_size=int(chunk_size),
            need_dx=False,
            need_dw=False,
            grad_weight_dtype=grad_weight_dtype,
            backend=backend,
            compact_rows=compact_rows,
            fuse_dw_cast=fuse_dw_cast,
            dx_finalize=dx_finalize,
            dw_stream=dw_stream,
            hidden_count=hidden_count,
            gemm_tuning=gemm_tuning,
            return_logp=bool(return_logp),
        )
        return (result.loss, result.logp) if return_logp else result.loss
    loss, logp = CakeLMHeadDetLossFunction.apply(
        X,
        W,
        labels,
        objective,
        loss_div,
        infer_logp,
        loss_weights,
        int(chunk_size),
        bool(return_logp),
        grad_weight_dtype,
        backend,
        compact_rows,
        fuse_dw_cast,
        dx_finalize,
        dw_stream,
        hidden_count,
        gemm_tuning,
    )
    return (loss, logp.detach()) if return_logp else loss


def cake_lm_head_det_train_logprob(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    logprob_dz: Optional[bool] = None,
    logprob_lbl: Optional[bool] = None,
) -> torch.Tensor:
    """Differentiable FP32 ``logp [T]`` (0 on ignored rows) for arbitrary downstream losses.  The switches
    ``compact_rows`` / ``fuse_dw_cast`` / ``dx_finalize`` / ``dw_stream`` / ``hidden_count`` / ``gemm_tuning`` and
    their defaults (``None`` = the documented default) as in :func:`cake_lm_head_det_train_loss`, plus the logits GEMM arms
    of this entry: ``logprob_lbl`` (default ``True``, :func:`logprob_lbl_default`) -- the forward's logits GEMM
    writes the row statistics and the label column's logit only -- and ``logprob_dz`` (default ``True``,
    :func:`logprob_dz_default`) -- the backward's recompute writes ``dz`` from its epilogue, no ``row_grad`` launch
    (both bitwise the same outputs).  Every switch is resolved once in the forward; the backward reuses the
    forward's valid-row index (no count, no host synchronization) and recomputes under the same values."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    return CakeLMHeadDetLogprobFunction.apply(
        X,
        W,
        labels,
        int(chunk_size),
        backend,
        compact_rows,
        fuse_dw_cast,
        dx_finalize,
        dw_stream,
        hidden_count,
        gemm_tuning,
        logprob_dz,
        logprob_lbl,
    )


def cake_lm_head_det_train_logprob_temperature(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    logprob_dz: Optional[bool] = None,
    logprob_lbl: Optional[bool] = None,
    temperature: Union[None, float, torch.Tensor] = None,
    check_temperature: bool = False,
) -> torch.Tensor:
    """Differentiable FP32 ``logp [T]`` (0 on ignored rows) for arbitrary downstream losses.  The switches
    ``compact_rows`` / ``fuse_dw_cast`` / ``dx_finalize`` / ``dw_stream`` / ``hidden_count`` / ``gemm_tuning`` and
    their defaults (``None`` = the documented default) as in :func:`cake_lm_head_det_train_loss`, plus the logits GEMM arms
    of this entry: ``logprob_lbl`` (default ``True``, :func:`logprob_lbl_default`) -- the forward's logits GEMM
    writes the row statistics and the label column's logit only -- and ``logprob_dz`` (default ``True``,
    :func:`logprob_dz_default`) -- the backward's recompute writes ``dz`` from its epilogue, no ``row_grad`` launch
    (both bitwise the same outputs).  Every switch is resolved once in the forward; the backward reuses the
    forward's valid-row index (no count, no host synchronization) and recomputes under the same values.

    ``temperature`` (default ``None``, the same as ``1.0``: no temperature): a positive number or a float32 ``[T]`` tensor on ``X``'s device (one value per
    row, any stride), not differentiable.  ``logp_t = z_y / tau_t - logsumexp_v(z_v / tau_t)`` and ``dlogp_t / dz_v =
    (1[v = y_t] - softmax(z_t / tau_t)_v) / tau_t``: the BF16 projection ``z`` is unchanged and widened to FP32, each
    logit is divided once (IEEE FP32 division, ``RN(z / tau_t)``), the upstream ``dlogp_t`` once per row; the
    statistics, the label logit and the gradient use the same divided values, and ``dX`` / ``dW`` see the temperature
    only through ``dz``.  A scalar is the same as ``torch.full((T,), s)`` bit for bit; ``1.0`` (and any scalar whose
    FP32 value is 1.0) runs the path without a temperature (bitwise the same as omitting it).  Every value must be
    positive and finite -- also on ignored rows (``-100``), whose temperature reaches no output (``logp``, ``dX``,
    ``dW``).  A bad tensor value stops the CUDA stream with a device-side assertion (no host synchronization; it ends
    the CUDA context, like a wrong ``num_valid_rows``); ``check_temperature=True`` reads the check back once and
    raises ``ValueError``.
    Outputs are defined while ``|z / tau_t| < 3e38`` on every row.  With a temperature, ``logprob_lbl`` /
    ``logprob_dz`` must stay on (the temperature forms are those arms)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if temperature is None or (type(temperature) is float and temperature == 1.0):
        # the default path: no temperature operation (a scalar 1.0 resolves to none)
        return CakeLMHeadDetLogprobFunction.apply(
            X,
            W,
            labels,
            int(chunk_size),
            backend,
            compact_rows,
            fuse_dw_cast,
            dx_finalize,
            dw_stream,
            hidden_count,
            gemm_tuning,
            logprob_dz,
            logprob_lbl,
        )
    return CakeLMHeadDetLogprobTemperatureFunction.apply(
        X,
        W,
        labels,
        int(chunk_size),
        backend,
        compact_rows,
        fuse_dw_cast,
        dx_finalize,
        dw_stream,
        hidden_count,
        gemm_tuning,
        logprob_dz,
        logprob_lbl,
        temperature,
        check_temperature,
    )


def cake_lm_head_det_train_logprob_keep(
    X: torch.Tensor,
    W: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    backend: str = "cake",
    compact_rows: Optional[bool] = None,
    fuse_dw_cast: Optional[bool] = None,
    dx_finalize: Optional[bool] = None,
    dw_stream: Optional[Union[bool, str]] = None,
    hidden_count: Optional[bool] = None,
    gemm_tuning: Optional[dict[str, dict[str, Any]]] = None,
    logprob_dz: Optional[bool] = None,
    logprob_lbl: Optional[bool] = None,
) -> torch.Tensor:
    """:func:`cake_lm_head_det_train_logprob` with the kept logits (opt-in; the opt-in module's
    ``memory_mode="keep_logits"``).  Where a backward can follow -- grad mode on and ``X`` or ``W`` requiring a
    gradient, ``cake`` backend -- the forward keeps every chunk's BF16 logits as saved tensors (``2 * T_v * V``
    bytes until the backward; :func:`forward_logprob_keep`) and the first backward forms ``dz`` from them with
    ``row_grad`` instead of recomputing the logits (three GEMMs per chunk instead of four); a later backward through
    a retained graph recomputes.  Elsewhere -- grad mode off (``torch.no_grad``, ``torch.inference_mode``, the first
    pass of a reentrant ``torch.utils.checkpoint``), no input requiring a gradient, the reference backend -- the call
    is :func:`cake_lm_head_det_train_logprob` (the label-column forward).  A forward with a trainable input whose
    backward never runs pays the full-logits forward and holds the kept logits until the graph is freed.  Bitwise
    the same ``logp`` / ``dX`` / ``dW`` as the default entry."""
    if (
        backend == "cake"
        and torch.is_grad_enabled()
        and (X.requires_grad or W.requires_grad)
    ):
        return CakeLMHeadDetLogprobKeepFunction.apply(
            X,
            W,
            labels,
            int(chunk_size),
            compact_rows,
            fuse_dw_cast,
            dx_finalize,
            dw_stream,
            hidden_count,
            gemm_tuning,
            logprob_dz,
        )
    return cake_lm_head_det_train_logprob(
        X,
        W,
        labels,
        chunk_size=chunk_size,
        backend=backend,
        compact_rows=compact_rows,
        fuse_dw_cast=fuse_dw_cast,
        dx_finalize=dx_finalize,
        dw_stream=dw_stream,
        hidden_count=hidden_count,
        gemm_tuning=gemm_tuning,
        logprob_dz=logprob_dz,
        logprob_lbl=logprob_lbl,
    )
