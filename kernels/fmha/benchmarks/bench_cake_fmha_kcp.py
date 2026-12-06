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

Benchmark of the context-parallel (KCP) routes of the dense multi-head attention training kernels, the
non-deterministic ``cake_pplx.cake_fmha_nondet_train_kcp`` (``--mode nondet``, the default) and the deterministic
``cake_pplx.cake_fmha_det_train_kcp`` (``--mode det``), inside one synthetic attention layer: one process per rank
(Slurm tasks or ``torchrun``), every arm on the same inputs with the same piece plan and the same Cake calls.  Only the
order of the layer's work, the placement of the waits and the presence of the collectives differ between the Cake arms
of one module (the head-split arms excepted: they make other calls, see below).  The mode's module serves every Cake
arm (its entries are written ``..._start``, ``..._kcp`` below); ``kcp_det`` and ``kcp_heads_det`` alone run the
deterministic module on ``--mode nondet`` rows.

Layer (one rank, batch 1; ``H`` heads of dimension ``D``, hidden size ``H * D``, ``T`` local tokens; no model is
known to use these sizes): ``k = RoPE(x W_k^T)`` (FP32 by default, sent as BF16; ``--k-dtype``), ``v = x W_v^T``,
``q = RoPE(x W_q^T)`` (BF16), gate logits ``g = x W_g^T`` (``--gate``), the attention, ``y = (out * sigmoid(g))
W_o^T``.  Rotate-half RoPE over the full ``D`` at the tokens' global positions (base 10000); weights
``randn / sqrt(fan_in)``; ``x`` and ``dy`` unit ``randn`` per rank; softmax scale ``D ** -0.5``.  The attention
forward is ``--attn-forward`` (PyTorch's private cuDNN op by default, its private FlashAttention-2 op with ``flash``,
FlashAttention-4's private forward ``flash_attn.cute.interface._flash_attn_fwd`` with ``fa4``, whose ``lse`` is taken
as the natural-log FP32 ``[B, H, S]`` the routes need and is judged by ``--check``; none is a Cake kernel; with
``fa4`` and no FlashAttention-4 every row is skipped with the reason), its backward the family's Cake kernels.  The
backward is ``y.backward(dy)``; ``dx`` is the FP32 sum of the four projections' input gradients in a fixed order, one
BF16 rounding.

Arms (``--arms``; by default every Cake arm of the mode but the head-split ones, ``kcp_det`` included on ``--mode
nondet``):

* ``kcp``: the autograd entries in the figure order: key / value path, ``..._start``, query path and gate projection
  (under the all-gathers), ``..._kcp(..., overlap_with=(g,))``, tail; ``overlap=True``.  Autograd runs the query
  path's and the gate's backward under the ``dK`` / ``dV`` reductions.
* ``kcp_explicit``: the same layer on the explicit entries (``..._gather_start``, ``..._forward``,
  ``..._backward_start``, ``..._backward_finish``) with the backward placed by hand in the figure order: output
  projection dgrad, gate, attention backward (reductions issued), query path and gate backward, output projection
  wgrad, finish (reductions waited), key / value path backward.
* ``sync``: today's order (query path, key / value path, start, attention, gate projection, tail) with
  ``overlap=False``: every collective is waited right after its issue, which on the device is a synchronous
  collective; autograd then runs the attention backward (reductions waited at once), the key / value path backward
  and the query path backward.  Same layout, pieces, ``kv_backward`` and ``dkv_reduce`` as ``kcp``.
* ``async_naive``: the ``kcp`` layer and order with ``overlap=False`` (the context's per-shape fallback).
* ``nocomm``: ``sync`` without communication: inside the engine module, ``torch.distributed`` is replaced for the
  step by a stand-in whose all-gather, reduce-scatter and all-to-all return a completed Work; the gathered buffers
  keep whatever the caching allocator returns.  A lower bound (diagnostic), not a result.
* ``kcp_det`` (``--mode nondet`` rows only): the ``kcp`` layer and order on the deterministic module
  (``cake_fmha_det_train_kcp_start``, ``cake_fmha_det_kcp``, the deterministic single-rank backward), ``overlap=True``,
  with contexts of its own (the row's layout, pieces and ``kv_backward``); its ``dK`` / ``dV`` reduction is the BF16
  all-to-all, the module's only one, whatever the row's ``--dkv-reduce``.  With ``--mode det`` every Cake arm is the
  deterministic module and ``kcp_det`` is not an arm.
* ``kcp_heads``: the ``kcp`` layer and order on the head split of the mode's module (``split="heads"``,
  ``kv_backward="keep"``, ``overlap=True``): the start exchanges the keys and values by all-to-all, so that each rank
  holds ``H / W`` heads of the whole sequence; the attention exchanges the queries, makes one single-rank call per
  head group over the ``W T`` rows and exchanges ``out`` and ``lse`` back; its backward exchanges ``dout`` and ``dq``
  and issues the ``dK`` / ``dV`` exchanges, which run under the query path's backward (the start node waits them).
  ``pieces``, ``dkv_reduce``, ``rs_inflight`` and ``regather_depth`` do not apply: the context takes their defaults
  and the row's values are ignored.
* ``kcp_heads_det`` (``--mode nondet`` rows only): ``kcp_heads`` on the deterministic module, as ``kcp_det`` is
  ``kcp``.  With ``--mode det`` ``kcp_heads`` is the deterministic module and ``kcp_heads_det`` is not an arm.
* ``kcp_heads_g2``, ``kcp_heads_g4``: ``kcp_heads`` with 2 and 4 head groups (the private ``head_groups`` test knob
  of the context: the exchanges of one group overlap the calls of another).
* ``--sota``: non-Cake context-parallel attention in the same layer, today's order, with the load-balanced layout of
  ``2 W`` chunks (rank ``r`` holds chunks ``r`` and ``2 W - 1 - r``, the ``zigzag`` layout) whatever the row's
  layout: Transformer Engine ``DotProductAttention`` on its cuDNN fused-attention backend with ``cp_comm_type``
  ``p2p``, ``all_gather``, ``a2a`` or ``a2a+p2p`` (``te_p2p``, ``te_all_gather``, ``te_a2a``, ``te_a2a_p2p``;
  ``a2a`` over all ``W`` ranks needs ``H`` a multiple of ``W``, ``--te-a2a-size`` ranks per all-to-all group of
  ``a2a+p2p``), on its FlashAttention-4 backend (``flash-attn-4``) with ``p2p`` or ``a2a`` (``te_fa4_p2p``,
  ``te_fa4_a2a``; Transformer Engine 2.21 finds no backend for ``a2a+p2p`` there), and PyTorch's
  ``context_parallel`` SDPA on cuDNN with the all-gather or all-to-all rotation (``torch_cp_allgather``,
  ``torch_cp_alltoall``).  Transformer Engine selects its backend from ``NVTE_FLASH_ATTN`` / ``NVTE_FUSED_ATTN``
  and caches the selection in the process, so one run has one backend: the bench sets them from the requested arms
  before the import, refuses fused-backend and FlashAttention-4 arms in one run, and records the selection the
  arm's first call made (``backend_selected``); ``--sota all`` is every fused-backend TE arm and the PyTorch arms.
  Imported on first use; an arm that does not import or fails its setup on every rank is reported as unsupported
  with the reason.

Head-split arms (``kcp_heads``, ``kcp_heads_det``, ``kcp_heads_g2``, ``kcp_heads_g4``): not in the default arm set.
They need ``H`` a multiple of ``W`` and ``H / W`` a multiple of the head groups, and an emulated row does not run
them; each such arm is reported as unsupported with the reason.  Of the rows of one shape, layout and mask, which
differ only in ``--pieces``, ``--kv-backward`` or ``--dkv-reduce``, the first runs them and the others report them as
not measured.  A row whose keys-split contexts do not build (no valid piece count, for example) runs the head-split
arms alone and reports its other Cake arms as unsupported; with no head-split arm requested such a row is skipped.

``--mode det``: the deterministic module serves every Cake arm (its backward is ``cake_fmha_det_train``'s);
``--dkv-reduce`` is ``all_to_all`` (its default there; ``reduce_scatter`` is refused, an NCCL sum has no fixed order).

Ops: ``fwd``, ``bwd`` and ``step`` (``fwd`` + ``bwd``) of one sample; ``ckpt``: a separate sample of the layer under
``torch.utils.checkpoint(..., use_reentrant=False)`` and its backward (two forwards and one backward, each with its
collectives).  ``kcp_explicit`` has no autograd form: its ``ckpt`` is derived, ``2 fwd + bwd`` per round.

Method (as the prototype layer bench): before every sample a device synchronization and a host barrier, then on the
compute stream a GPU sleep of ``--delay-ms`` (the host queues ahead) and a 1-element all-reduce that aligns the
ranks' GPU start; CUDA events at the op boundaries and at named points (the engine's ``marks`` test hook, the
layer's points and autograd node hooks) give the per-op breakdown.  ``--warmup`` samples of every arm, then
``--rounds`` rounds; the arm order is rotated by one each round and reversed every other round; ``--samples`` samples
per arm and round.  A sample's time is the slowest rank's (MAX over ranks); a round's figure is the median of its
samples; an arm's figure is the median of its round figures, with their ``[min, max]``.  Paired ratios per round: an
arm's round figure over ``sync``'s and over the per-round ``min(sync, async_naive)``; their median and ``[min, max]``.
The timed samples run with PyTorch's deterministic mode off, det arms too.  A run with a det arm (``--mode det``, or
``kcp_det`` or ``kcp_heads_det``) sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` before CUDA starts unless it is set
already, so every arm of that run, timed or checked, runs with it; the value is recorded.

Emulation (``--emulate-world E`` above the world size ``W``; contiguous causal rows only): every rank plays rank
``E - 1`` of ``E``: ``T`` queries over the ``(E - 1) T`` prefix rows plus its ``T x T`` causal diagonal, with
receive-matched gathers: every rank sends ``R = (E - 1) T / (W - 1)`` rows (its ``T`` rows, then static random
filler), so that the ``W - 1`` peers deliver ``(E - 1) T`` rows.  The route has no emulation entry: the bench builds
the context for ``R`` tokens per rank and overrides the context's plan (per piece one prefix call of the ``T``
queries over the rows of ranks ``0 .. W - 2``, and the diagonal); ``q``, ``k``, ``v`` and ``dout`` are padded to
``R`` rows.  The padding and the ``R``-row ``dq``, ``dk``, ``dv`` and reduction buffers move more bytes than rank
``E - 1`` of a real run does (in every Cake arm alike), and with ``dkv_reduce="all_to_all"`` the receive side is not
rank ``E - 1``'s (ranks ``0 .. W - 2`` receive the blocks of every rank, rank ``W - 1`` none).  The det arms are
emulated too: they reduce with the all-to-all, so that receive-side caveat applies to every det arm, and each
receiver sums the blocks of ``W`` ranks, not of ``E``, so their bits and their sum's cost are the emulation's.

Check (``--check``, before the timing): one step of every Cake arm on the same inputs (``sync`` twice, on ``--mode
nondet`` rows ``kcp_det`` twice, and every head-split arm twice: A/A pairs).  The bits (the same bits in every element)
of an arm are compared with the first step of its own module: ``sync`` for the mode's arms, the first ``kcp_det`` step
for ``kcp_det``; no arm of one module is compared with an arm of the other.  A head-split arm is compared with its own
first step only (its A/A repeat): the split and the head groups fix its calls, and its bits depend on them.

* Non-deterministic arms: recorded without a verdict (the module promises no bits): which of ``y``, ``out``, ``lse``,
  ``dk``, ``dv``, ``dWk``, ``dWv``, ``dWo`` and ``dWg`` differ from ``sync``'s, noted when the A/A pair repeats them
  (a head-split arm: which differ from its first step, noted as run to run); ``dq``, ``dWq`` and ``dx`` are not noted
  (the single-rank backward adds ``dq`` tiles in arrival order).
* Det arms (every Cake arm of ``--mode det``, ``kcp_det`` and ``kcp_heads_det``): the step runs under
  ``torch.use_deterministic_algorithms(True, warn_only=True)``.  Every det step has a verdict against the first step
  of its module: the A/A repeat run to run, the other arms (``--mode det``: ``kcp``, ``kcp_explicit``,
  ``async_naive``) because the module's bits do not depend on ``overlap``, the form or the layer's order; a head-split
  arm against its own first step (run to run).  When the
  step's route inputs (``q``, ``k``, ``v`` and ``dout``) and its ``out`` and ``lse`` have the first step's bits
  (``attn_forward`` repeated), so must its ``out``, ``lse``, ``dq``, ``dk`` and ``dv``, and a difference fails the
  run; otherwise the step is noted without a verdict.  The other keys are recorded.  A warning raised in such a step
  from the det module (its facade, its package or the single-rank package its backward calls), or naming it, fails
  the run, except the attention entry's creation-order notice on ``sync`` (today's order creates the query path
  before the start); other warnings (the layer's non-Cake ops) are recorded.

Every output of every checked arm (``nocomm`` excepted) and of every ``--sota`` arm must be finite.  ``kcp`` and
``kcp_heads`` run with their contexts' ``debug_order``: a query-path node that ran after the start node is reported.
Judges at the row's shape and rank count, each beside the BF16 naive tier with the ``NEAR_TIE`` rule of
``tests/cake_naive.py`` in the L2 and max norms over every rank's sampled rows, one draw (a miss of ``kcp``,
``kcp_det`` or a head-split arm fails the run, a ``--sota`` miss is recorded).  Each head-split arm has the three
judges of ``kcp`` under its own name (``kcp_heads``, ``kcp_heads_dq``, ``kcp_heads_dkv``, and so on); its ``dq``,
``dk`` and ``dv`` are one single-rank call's BF16 outputs:

* forward: on ``--check-rows`` sampled query rows per rank, ``out`` and ``lse`` of ``kcp`` and of ``kcp_det`` (and
  ``out`` of each ``--sota`` arm) against an FP64 oracle over the gathered keys and values the rows see; the tier is
  PyTorch's BF16 ops on the same rows;
* ``dk`` / ``dv`` of ``kcp`` and of ``kcp_det`` on ``--check-rows`` sampled key rows per rank (``kcp_dkv``,
  ``kcp_det_dkv``): the oracle is the family judge's FP64 backward formula
  (``tests/cake/test_helpers/cake_fmha_naive.py``, ``backward_outputs``) on the route's own ``out`` and ``lse``; every
  rank sums it over its own queries for the sampled rows of every rank, then an FP64 all-reduce adds the ranks.  The
  tier (the naive formula cannot run on the whole sequence on one GPU) is estimated the same way: per rank the
  formula's BF16 operands and roundings (``ds`` and ``p`` rounded to BF16), the products summed in FP32 over its
  queries, an FP32 all-reduce, then one BF16 rounding (and the BF16 scale for ``dk``), as a BF16 matmul with an FP32
  accumulator over all queries would round.  With ``--emulate-world`` the judged rows are the emulation's: each key
  row's gradient is the sum over the ``W`` ranks' prefix calls (the emulation drops the diagonal's ``dk`` / ``dv``),
  not rank ``E - 1``'s ``E``-rank sum; the ``E``-rank accumulation needs a real ``E``-rank run.
* ``dq`` of ``kcp`` and of ``kcp_det`` on the forward judge's sampled query rows (``kcp_dq``, ``kcp_det_dq``; the
  route's ``dq`` is the FP32 sum of its calls' BF16 ``dq``, one rounding): the oracle is the same FP64 backward
  formula on the route's own ``out`` and ``lse`` over the keys and values the rows see (the forward judge's gather),
  ``ds k`` summed over every key, times the scale.  The tier is estimated as the ``dk`` one: the formula's BF16
  operands and roundings, ``ds k`` summed in FP32 over every key, one BF16 rounding and the BF16 scale.  Each rank
  judges its own rows (no all-reduce).  With ``--emulate-world`` the rows see the emulation's keys, as in the forward
  judge: the ``(E - 1) T`` prefix rows and the causal diagonal, whose ``dq`` the route adds (it drops only the
  diagonal's ``dk`` / ``dv``), so the judged ``dq`` is the emulated rank's whole ``dq``.

The route's accuracy at 2 and 4 ranks is judged by the family's test suites over 32 draws; this checks the
production shape.  The JSON also records, per arm, the caching allocator's retries and cudaMalloc calls in the timed
rounds (``memory_stats``), a cost no CUDA event attributes to a kernel.

Output (rank 0, ``--out DIR``): ``bench_cake_fmha_kcp.<tag>.json`` (every row: configuration, plan, byte queries,
per-arm statistics and round figures, paired ratios, the other arms' speedups over ``kcp`` and, with ``kcp_heads``,
over ``kcp_heads``, per-op medians of ranks 0 and ``W - 1``, checks) and ``bench_cake_fmha_kcp.<tag>.SUMMARY.txt`` (a
short table per row).  Recorded: the mode, torch, CUDA, cuDNN, NCCL,
Python and the package versions, the GPU, driver, power limit and clocks (``nvidia-smi``), every rank's host, the
Slurm ids, ``PYTORCH_CUDA_ALLOC_CONF``, ``CUBLAS_WORKSPACE_CONFIG``, the ``NCCL_*`` settings, and the environment
variables ``CAKE_BENCH_GIT_HEAD`` and ``CAKE_BENCH_IMAGE`` (the source head and the container image, set by the
launcher).

Rendezvous: ``--rdzv-dir DIR`` (a directory every node shares): ``file://DIR/<id>.store``, ``<id>`` from
``--rdzv-id`` or the Slurm job and step ids (the file must not exist yet); else ``env://`` (``MASTER_ADDR`` /
``MASTER_PORT``, as torchrun sets them).  Rank and world size come from ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK``
(torchrun) or ``SLURM_PROCID`` / ``SLURM_NTASKS`` / ``SLURM_LOCALID`` (Slurm tasks); a task uses GPU ``LOCAL_RANK``
modulo the GPUs it sees.

Run it out of tree (``benchmarks/`` and ``tests/`` copied beside each other) so that the installed package is measured.
Official numbers: whole nodes, one process per GPU, no other work on the nodes.  Examples::

    torchrun --nproc_per_node 4 benchmarks/bench_cake_fmha_kcp.py --out results --check
    torchrun --nproc_per_node 4 benchmarks/bench_cake_fmha_kcp.py --mode det --out results --check
    srun --ntasks-per-node 4 --gpu-bind=none python benchmarks/bench_cake_fmha_kcp.py --rdzv-dir "$SHARED/rdzv" \\
        --out "$SHARED/results" --layouts contiguous zigzag --kv-backward keep regather --check
    torchrun --nproc_per_node 4 benchmarks/bench_cake_fmha_kcp.py --arms sync kcp kcp_heads kcp_heads_det \\
        --layouts zigzag --k-dtype bf16 --sota te_a2a --out results --check
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import functools
import importlib
import importlib.metadata as md
import itertools
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
import traceback
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from cake_pplx import cake_fmha_det_train_kcp, cake_fmha_nondet_train_kcp

# the family's tests/ beside benchmarks/ (for NEAR_TIE); added after the installed package is imported, so that a
# source tree on the path cannot shadow it
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.cake.test_helpers.cake_fmha_naive import LOG2_E, scale_log2  # noqa: E402
from tests.cake_naive import NEAR_TIE  # noqa: E402

MODES = ("nondet", "det")
# the facade of each mode (imported above, before the path insert)
FACADES = {"nondet": cake_fmha_nondet_train_kcp, "det": cake_fmha_det_train_kcp}
# the dK / dV reduction each mode's rows default to; the det module has the all-to-all only
DEFAULT_REDUCE = {"nondet": "reduce_scatter", "det": "all_to_all"}
# set for a run with a det arm (before CUDA starts) unless already set
DET_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
HOST = socket.gethostname()
BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
ROPE_BASE = 10000.0
# arm -> (creation order, overlap, form); kcp_det: the det module on nondet rows; kcp_heads*: the head split
CAKE_ARMS = {
    "kcp": ("figure", True, "autograd"),
    "kcp_explicit": ("figure", True, "explicit"),
    "sync": ("today", False, "autograd"),
    "async_naive": ("figure", False, "autograd"),
    "nocomm": ("today", False, "autograd"),
    "kcp_det": ("figure", True, "autograd"),
    "kcp_heads": ("figure", True, "autograd"),
    "kcp_heads_det": ("figure", True, "autograd"),
    "kcp_heads_g2": ("figure", True, "autograd"),
    "kcp_heads_g4": ("figure", True, "autograd"),
}
# the head-split arms (split="heads", not in the default arm set) -> their head groups (the private head_groups knob)
HEADS_ARMS = {"kcp_heads": 1, "kcp_heads_det": 1, "kcp_heads_g2": 2, "kcp_heads_g4": 4}
# the arms of the det module on --mode nondet rows (not arms of --mode det)
OTHER_MODULE_ARMS = ("kcp_det", "kcp_heads_det")
# the arms with the forward, dq and dk / dv judges (a miss fails the run)
JUDGED_ARMS = ("kcp", "kcp_det", *HEADS_ARMS)
# the attn_forward of every Cake arm (none is a Cake kernel)
ATTN_FORWARDS = ("cudnn", "flash", "fa4")
TE_COMM = {
    "te_p2p": "p2p",
    "te_all_gather": "all_gather",
    "te_a2a": "a2a",
    "te_a2a_p2p": "a2a+p2p",
    "te_fa4_p2p": "p2p",
    "te_fa4_a2a": "a2a",
}
# Transformer Engine's attention backend of each TE arm and the environment that selects it: read at its backend
# selection, which it caches in the process, so one run has one backend (set before its import)
TE_BACKEND = {arm: "flash_attn_4" if arm.startswith("te_fa4_") else "fused" for arm in TE_COMM}
TE_BACKEND_ENV = {
    "fused": {"NVTE_FLASH_ATTN": "0", "NVTE_FUSED_ATTN": "1", "NVTE_UNFUSED_ATTN": "0"},
    "flash_attn_4": {"NVTE_FLASH_ATTN": "1", "NVTE_FUSED_ATTN": "0", "NVTE_UNFUSED_ATTN": "0"},
}
TE_BACKEND_NAME = {"fused": "FusedAttention (cuDNN)", "flash_attn_4": "FlashAttention (flash-attn-4)"}
TORCH_CP_ROTATE = {"torch_cp_allgather": "allgather", "torch_cp_alltoall": "alltoall"}
SOTA_ARMS = tuple(TE_COMM) + tuple(TORCH_CP_ROTATE)
# --sota all: the arms that can share a process (the FlashAttention-4 backend's TE arms need a run of their own)
SOTA_ALL = tuple(a for a in SOTA_ARMS if TE_BACKEND.get(a) != "flash_attn_4")
OPS = ("fwd", "bwd", "step", "ckpt")
STEP_OPS = ("fwd", "bwd", "step")
CKPT_OPS = ("ckpt", "ckpt_fwd", "ckpt_bwd")
# the check runs the reference arm first, then its A/A repeat, then the other arms, then kcp_det's A/A pair, then each
# head-split arm's A/A pair (the first step of each is its own reference)
CHECK_ORDER = (
    "sync",
    "sync",
    "kcp",
    "kcp_explicit",
    "async_naive",
    "kcp_det",
    "kcp_det",
    "kcp_heads",
    "kcp_heads",
    "kcp_heads_g2",
    "kcp_heads_g2",
    "kcp_heads_g4",
    "kcp_heads_g4",
    "kcp_heads_det",
    "kcp_heads_det",
)
# compared bit for bit with the first step of the arm's module (recorded; a det step also has a verdict)
BITS_COMPARED = ("y", "out", "lse", "dk", "dv", "dWk", "dWv", "dWo", "dWg")
# not expected to repeat in the non-deterministic module (dq tiles in arrival order): their differences are not noted
NONDET_KEYS = ("dq", "dWq", "dx")
# the det verdict of a step against its module's first step: when the route's inputs and the attn_forward outputs
# repeat, the route's outputs must too
ROUTE_INPUTS = ("q", "k", "v", "dout")
DET_FORWARD_KEYS = ("out", "lse")
DET_ROUTE_KEYS = ("out", "lse", "dq", "dk", "dv")
# the attention entry's creation-order notice (once per process): expected of the arms in today's order, which create
# the query path before the start
ORDER_NOTICE = "was created before"
# the emulation override replaces these fields of the context's plan (and zero_runs, where the plan has it: the
# non-deterministic plan's reduce-scatter runs)
PLAN_FIELDS = (
    "calls",
    "diagonals",
    "blocks",
    "send_kinds",
    "recv_kinds",
    "recv_runs",
    "send_base",
    "recv_base",
    "send_blocks",
    "recv_blocks",
)
PACKAGES = (
    "cake-pplx-fmha",
    "apache-tvm-ffi",
    "torch",
    "triton",
    "transformer_engine",
    "transformer_engine_torch",
    "transformer_engine_cu13",
    "nvidia-cudnn-cu13",
    "nvidia-nccl-cu13",
    "nvidia-cudnn-frontend",
)


class Unsupported(Exception):
    """An arm the installed libraries or the row's shape do not support."""


class Route:
    """One mode's KCP module: its facade entries under mode-free names, its package modules and its file locations,
    with those of the single-rank package its backward calls (the check classifies the warnings raised under the
    deterministic mode by these)."""

    ENTRIES = (
        "build_context",
        "local_positions",
        "pieces",
        "workspace_bytes",
        "comm_bytes",
        "start",
        "gather_start",
        "forward",
        "backward_start",
        "backward_finish",
        "torch_cudnn_forward",
    )

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.api = FACADES[mode]
        self.facade = self.api.__name__
        self.package = f"cake_pplx._backends.cake_fmha_{mode}_train_kcp"
        self.single_rank = f"cake_pplx._backends.cake_fmha_{mode}_train"
        self.plan_module = f"{self.package}.cake_kcp_plan"
        self.engine_module = f"{self.package}.cake_kcp"
        for name in self.ENTRIES:
            setattr(self, name, getattr(self.api, f"cake_fmha_{mode}_train_kcp_{name}"))
        self.attention = getattr(self.api, f"cake_fmha_{mode}_kcp")

    def files(self) -> tuple[Path, Path, Path]:
        """The facade's file, the package's directory and the single-rank package's directory."""
        package, single = (importlib.import_module(name) for name in (self.package, self.single_rank))
        return (
            Path(self.api.__file__).resolve(),
            Path(package.__file__).resolve().parent,
            Path(single.__file__).resolve().parent,
        )

    def owns(self, filename: str) -> bool:
        facade, *roots = self.files()
        path = Path(filename).resolve()
        return path == facade or any(root in path.parents for root in roots)


ROUTES = {mode: Route(mode) for mode in MODES}


# ----------------------------------------------------------------------------------------------------------------
# Helpers


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(msg: str, rank: int) -> None:
    print(f"[fmha-kcp {_utc()} {HOST} r{rank}] {msg}", flush=True)


def _stats(xs: list[float]) -> dict[str, float]:
    xs = sorted(xs)
    if not xs:
        return {"n": 0}

    def pct(q: float) -> float:
        return xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))]

    return {
        "n": len(xs),
        "median": statistics.median(xs),
        "min": xs[0],
        "max": xs[-1],
        "p10": pct(0.1),
        "p90": pct(0.9),
    }


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    os.replace(tmp, path)


def _version(name: str) -> Optional[str]:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _env_int(names: tuple[str, ...], default: int) -> int:
    for name in names:
        value = os.environ.get(name)
        if value not in (None, ""):
            return int(value)
    return default


def _env_info(device: torch.device, hosts: list[str]) -> dict[str, Any]:
    p = torch.cuda.get_device_properties(device)
    try:
        nccl = torch.cuda.nccl.version()
        nccl = ".".join(map(str, nccl)) if isinstance(nccl, tuple) else str(nccl)
    except Exception as exc:  # noqa: BLE001 -- recorded, not fatal
        nccl = f"{type(exc).__name__}: {exc}"[:200]
    info: dict[str, Any] = {
        "gpu": p.name,
        "cc": f"{p.major}.{p.minor}",
        "arch": f"sm_{p.major}{p.minor}a",
        "sms": p.multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nccl": nccl,
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in PACKAGES},
        "git_head": os.environ.get("CAKE_BENCH_GIT_HEAD"),
        "image": os.environ.get("CAKE_BENCH_IMAGE"),
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "nccl_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")},
        "hosts": hosts,
        "nodes": sorted(set(hosts)),
        "slurm": {
            k: os.environ.get(k)
            for k in (
                "SLURM_JOB_ID",
                "SLURM_STEP_ID",
                "SLURM_JOB_NODELIST",
                "SLURM_NNODES",
            )
        },
    }
    query = "index,name,uuid,driver_version,power.limit,clocks.max.sm,clocks.sm"
    with contextlib.suppress(Exception):
        smi = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        info["nvidia_smi"] = smi.stdout.strip().splitlines()[:8]
    return info


def _randw(gen: torch.Generator, shape: tuple[int, ...], fan_in: int, device) -> torch.Tensor:
    """BF16 ``randn / sqrt(fan_in)``."""
    return _fill(torch.empty(shape, dtype=BF16, device=device), gen, fan_in**-0.5)


def _fill(t: torch.Tensor, gen: torch.Generator, std: float = 1.0) -> torch.Tensor:
    """``t <- N(0, std^2)`` in 2^26-element pieces (bounded FP32 temporaries)."""
    flat = t.view(-1)
    step = 1 << 26
    for i in range(0, flat.numel(), step):
        j = min(flat.numel(), i + step)
        flat[i:j].copy_(torch.randn(j - i, device=t.device, generator=gen) * std)
    return t


def _rope_tables(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 ``cos`` / ``sin`` ``[T, D / 2]`` of the angles (FP64) at ``positions``."""
    inv = ROPE_BASE ** (-torch.arange(0, head_dim, 2, dtype=FP64, device=positions.device) / head_dim)
    angles = positions.to(FP64)[:, None] * inv[None]
    return angles.cos().to(FP32), angles.sin().to(FP32)


def _zigzag_positions(rank: int, world: int, tokens: int, device) -> torch.Tensor:
    """Global positions of chunk ``rank`` then chunk ``2 W - 1 - rank`` (chunks of ``T / 2``)."""
    c = tokens // 2
    return torch.cat(
        (
            torch.arange(rank * c, (rank + 1) * c, device=device),
            torch.arange((2 * world - 1 - rank) * c, (2 * world - rank) * c, device=device),
        )
    )


def _flash_forward(q, k, v, *, causal, softmax_scale):
    """An ``attn_forward`` on PyTorch's private FlashAttention-2 op (not a Cake kernel); its causal mask is
    bottom-right, which equals top-left on the square causal calls the route makes."""
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    result = torch.ops.aten._scaled_dot_product_flash_attention.default(
        qh, kh, vh, 0.0, causal, False, scale=softmax_scale
    )
    return result[0].transpose(1, 2), result[1].reshape(q.shape[0], q.shape[2], q.shape[1])


def _fa4_forward(fwd, q, k, v, *, causal, softmax_scale):
    """An ``attn_forward`` on FlashAttention-4's private forward ``fwd`` (``flash_attn.cute.interface._flash_attn_fwd``,
    not a Cake kernel): ``out`` ``[B, Sq, H, D]``, ``lse`` FP32 ``[B, H, Sq]`` taken as the natural log the routes need
    (``--check`` judges it); its causal mask is bottom-right, which equals top-left on the square causal calls the
    routes make."""
    out, lse = fwd(q, k, v, softmax_scale=softmax_scale, causal=causal, return_lse=True)[:2]
    return out, lse


def _attn_forward(route: Route, name: str) -> Callable[..., Any]:
    """The ``attn_forward`` of every Cake arm of a row (``--attn-forward``): ``cudnn`` the module's cuDNN helper (the
    two modules' helpers are the same PyTorch op), ``flash`` :func:`_flash_forward`, ``fa4`` :func:`_fa4_forward`
    (``Unsupported`` when FlashAttention-4 does not import)."""
    if name == "cudnn":
        return route.torch_cudnn_forward
    if name == "flash":
        return _flash_forward
    try:
        fwd = importlib.import_module("flash_attn.cute.interface")._flash_attn_fwd
    except Exception as exc:  # noqa: BLE001 -- the row is unsupported, with the reason
        raise Unsupported(f"--attn-forward fa4: flash_attn.cute.interface: {type(exc).__name__}: {exc}"[:500]) from exc
    return functools.partial(_fa4_forward, fwd)


def _store(cap: dict[str, Any], name: str, grad: torch.Tensor) -> None:
    cap[name] = grad


# ----------------------------------------------------------------------------------------------------------------
# Layer pieces


class Elementwise:
    """The layer's elementwise ops, FP32 math: RoPE (FP32 or BF16 result), the sigmoid gate, the ``dx`` sums.  Mode
    ``"compile"``: each through ``torch.compile`` (fused forward and backward kernels, as a framework runs them);
    ``"eager"``: plain torch ops.  The same functions serve every arm."""

    def __init__(self, mode: str) -> None:
        self.mode = mode

        def rope(x, cos, sin):  # [T, H * D] -> FP32 [T, H, D]
            half = cos.shape[-1]
            xf = x.float().view(x.shape[0], -1, 2 * half)
            c, s = cos[:, None], sin[:, None]
            x1, x2 = xf[..., :half], xf[..., half:]
            return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), -1)

        def rope_bf16(x, cos, sin):
            return rope(x, cos, sin).to(BF16)

        def gate(o, g):
            return (o.float() * torch.sigmoid(g.float())).to(BF16)

        def sum4(a, b, c, d):
            return (((a.float() + b.float()) + c.float()) + d.float()).to(BF16)

        def sum3(a, b, c):
            return ((a.float() + b.float()) + c.float()).to(BF16)

        fns = {
            "rope": rope,
            "rope_bf16": rope_bf16,
            "gate": gate,
            "sum4": sum4,
            "sum3": sum3,
        }
        for name, fn in fns.items():
            setattr(
                self,
                name,
                torch.compile(fn, dynamic=False, fullgraph=True) if mode == "compile" else fn,
            )


class Marks:
    """CUDA events at named points on the compute stream (a point's duration: since the previous point); calls made
    while another stream is current are ignored."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self.stream = stream
        self.on = False
        self.events: list[tuple[str, torch.cuda.Event]] = []

    def start(self) -> None:
        self.events = []
        self.on = True

    def __call__(self, name: str) -> None:
        if self.on and torch.cuda.current_stream().cuda_stream == self.stream.cuda_stream:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append((name, event))

    def read(self, first: torch.cuda.Event) -> list[tuple[str, float]]:
        out, prev = [], first
        for name, event in self.events:
            out.append((name, round(prev.elapsed_time(event), 4)))
            prev = event
        self.on, self.events = False, []
        return out


class _DoneWork:
    """A completed collective."""

    def wait(self, timeout: Any = None) -> bool:
        return True

    def is_completed(self) -> bool:
        return True


class _NoCommDist:
    """``torch.distributed`` for the engine module during a ``nocomm`` step: the three collectives the engine issues
    return a completed Work without communicating; every other name is the real module's."""

    def __init__(self, real: Any) -> None:
        self._real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def all_gather_into_tensor(self, *args: Any, **kwargs: Any) -> _DoneWork:
        return _DoneWork()

    def reduce_scatter_tensor(self, *args: Any, **kwargs: Any) -> _DoneWork:
        return _DoneWork()

    def all_to_all_single(self, *args: Any, **kwargs: Any) -> _DoneWork:
        return _DoneWork()


@contextlib.contextmanager
def _no_comm(route: Route):
    engine = importlib.import_module(route.engine_module)
    real = engine.dist
    engine.dist = _NoCommDist(real)
    try:
        yield
    finally:
        engine.dist = real


def _emulated_rows(world: int, tokens: int, emulate: int) -> int:
    """``R``: the rows every rank sends so that its ``W - 1`` peers deliver the ``(E - 1) T`` prefix rows of rank
    ``E - 1`` of ``E``; exact (the plan's calls read whole source ranks)."""
    if world < 2:
        raise ValueError("emulation needs at least 2 ranks")
    if (emulate - 1) * tokens % (world - 1):
        raise ValueError(f"emulation needs (E - 1) * T divisible by W - 1: E {emulate}, T {tokens}, W {world}")
    return (emulate - 1) * tokens // (world - 1)


def _emulate_plan(ctx: Any, tokens: int) -> None:
    """Override the plan of a contiguous causal context built for ``R`` tokens per rank: this rank's ``tokens``
    queries attend per piece the rows of ranks ``0 .. W - 2`` (one call) and their own causal diagonal.  The
    diagonal is filed under half 1, which the contiguous finish does not read: its ``dk`` / ``dv`` are computed and
    dropped (rows ``>= tokens`` are filler; rank ``E - 1``'s own rows would add them).  The context's own plan
    module (the mode's) builds the override."""
    plan = importlib.import_module(type(ctx).__module__)
    missing = [f for f in (*PLAN_FIELDS, "world", "rank", "halves", "kinds", "causal") if not hasattr(ctx, f)]
    if missing:
        raise RuntimeError(f"the context has no {missing}: the emulation override needs updating")
    if ctx.halves != 1 or ctx.kinds != 2 or not ctx.causal:
        raise ValueError("emulation supports contiguous causal contexts only")
    w, r = ctx.world, ctx.rank
    calls = (plan.KcpCall(0, 0, tokens, 0, w - 1),)
    diagonals = (plan.KcpDiagonal(1, 0, tokens),)
    send = plan.call_kinds(calls, w)
    recv = tuple(send[r] for _ in range(w))  # every source runs the same calls
    send_base, recv_base = [0], [0]
    for kinds in send[:-1]:
        send_base.append(send_base[-1] + len(kinds))
    for kinds in recv[:-1]:
        recv_base.append(recv_base[-1] + len(kinds))
    if hasattr(ctx, "zero_runs"):  # the non-deterministic plan: the reduce-scatter's rows no rank writes
        ctx.__dict__["zero_runs"] = tuple(
            tuple((first, length) for first, length, absent in plan.runs([k not in kinds for kinds in send]) if absent)
            for k in range(ctx.kinds)
        )
    ctx.__dict__.update(
        calls=calls,
        diagonals=diagonals,
        blocks=plan.merge_blocks(calls, diagonals),
        send_kinds=send,
        recv_kinds=recv,
        recv_runs=tuple(plan.runs(recv)),
        send_base=tuple(send_base),
        recv_base=tuple(recv_base),
        send_blocks=sum(len(k) for k in send),
        recv_blocks=sum(len(k) for k in recv),
    )


# ----------------------------------------------------------------------------------------------------------------
# Non-Cake context-parallel attention (the --sota arms)


def _te_backend_selection() -> Optional[dict[str, str]]:
    """Transformer Engine's cached attention backend selection (its module-level ``_attention_backends``) without the
    attention parameters; None when no imported Transformer Engine module has it."""
    for name, module in list(sys.modules.items()):
        if not name.startswith("transformer_engine."):
            continue
        selection = getattr(module, "__dict__", {}).get("_attention_backends")
        if isinstance(selection, dict) and "backend_selection_requires_update" in selection:
            return {k: str(v) for k, v in selection.items() if k != "attention_params"}
    return None


class SotaGroups:
    """The process groups and device mesh of the requested ``--sota`` arms, created on every rank in one order."""

    def __init__(self, names: list[str], a2a_size: int, rank: int, world: int, timeout: timedelta) -> None:
        self.te = self.a2a = self.p2p = self.mesh = None
        self.a2a_size = a2a_size
        self.a2a_reason: Optional[str] = None
        self.mesh_error: Optional[str] = None
        if any(n in TE_COMM for n in names):
            self.te = dist.new_group(list(range(world)), timeout=timeout)
        if "te_a2a_p2p" in names:
            a = a2a_size
            if a < 2 or a >= world or world % a:
                self.a2a_reason = f"--te-a2a-size {a} must be at least 2, below W = {world} and divide it"
            else:
                for i in range(world // a):
                    ranks = list(range(i * a, (i + 1) * a))
                    group = dist.new_group(ranks, timeout=timeout)
                    if rank in ranks:
                        self.a2a = group
                for j in range(a):
                    ranks = list(range(j, world, a))
                    group = dist.new_group(ranks, timeout=timeout)
                    if rank in ranks:
                        self.p2p = group
        if any(n in TORCH_CP_ROTATE for n in names):
            try:
                from torch.distributed.device_mesh import init_device_mesh

                self.mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
            except Exception as exc:  # noqa: BLE001 -- the arm is reported as unsupported
                self.mesh_error = f"{type(exc).__name__}: {exc}"[:500]


class SotaAttention:
    """One non-Cake context-parallel attention of a row: ``(q, k, v)`` BF16 ``[1, T, H, D]`` (the load-balanced
    layout) -> ``out`` ``[1, T, H, D]``; :meth:`context` wraps a whole step."""

    def __init__(self, name: str, row: "RowRunner", groups: SotaGroups) -> None:
        self.name, self.row = name, row
        rt = row.rt
        if name in TE_COMM:
            # the backend's environment is set in main, before Transformer Engine is imported
            backend = TE_BACKEND[name]
            try:
                te = importlib.import_module("transformer_engine.pytorch")
            except Exception as exc:  # noqa: BLE001
                raise Unsupported(f"transformer_engine.pytorch: {type(exc).__name__}: {exc}"[:500]) from exc
            comm = TE_COMM[name]
            if comm == "a2a+p2p":
                if groups.a2a is None:
                    raise Unsupported(groups.a2a_reason or "no all-to-all group")
                if row.H % groups.a2a_size:
                    raise Unsupported(f"heads {row.H} are not a multiple of --te-a2a-size {groups.a2a_size}")
                group: Any = [groups.a2a, groups.p2p]
            else:
                if comm == "a2a" and row.H % rt.world:
                    raise Unsupported(f"heads {row.H} are not a multiple of W = {rt.world} (cp_comm_type a2a)")
                group = groups.te
            self.module = te.DotProductAttention(
                row.H,
                row.D,
                attention_dropout=0.0,
                qkv_format="bshd",
                attn_mask_type="causal" if row.causal else "no_mask",
                softmax_scale=row.scale,
            )
            self.module.set_context_parallel_group(
                group, list(range(rt.world)), torch.cuda.Stream(device=rt.device), comm
            )
            self.info = {
                "impl": "transformer_engine.pytorch.DotProductAttention",
                "version": _version("transformer_engine") or getattr(te, "__version__", None),
                "backend": f"{TE_BACKEND_NAME[backend]}: "
                + " ".join(f"{k}={os.environ.get(k)}" for k in TE_BACKEND_ENV[backend]),
                # Transformer Engine's cached selection after the arm's first call (None: not found)
                "backend_selected": None,
                "cp_comm_type": comm,
                "a2a_size": groups.a2a_size if comm == "a2a+p2p" else rt.world if comm == "a2a" else None,
                "layout": "load-balanced 2W chunks (DUAL_CHUNK_SWAP = zigzag)",
            }
            if backend == "flash_attn_4":
                self.info["flash_attn_4"] = _version("flash-attn-4")
            self.selected = False
        else:
            if groups.mesh is None:
                raise Unsupported(f"device mesh: {groups.mesh_error}")
            try:
                from torch.distributed.tensor.experimental import context_parallel
                from torch.distributed.tensor.experimental._attention import (
                    set_rotate_method,
                )
                from torch.nn.attention import SDPBackend, sdpa_kernel
            except Exception as exc:  # noqa: BLE001
                raise Unsupported(f"torch context_parallel: {type(exc).__name__}: {exc}"[:500]) from exc
            self.mesh = groups.mesh
            self.cp, self.set_rotate = context_parallel, set_rotate_method
            self.sdpa_kernel, self.backend = sdpa_kernel, SDPBackend.CUDNN_ATTENTION
            self.rotate = TORCH_CP_ROTATE[name]
            self.info = {
                "impl": "torch.distributed.tensor.experimental.context_parallel + F.scaled_dot_product_attention",
                "version": torch.__version__,
                "backend": "SDPBackend.CUDNN_ATTENTION",
                "rotate_method": self.rotate,
                "layout": "load-balanced 2W chunks (head-tail = zigzag)",
            }

    def context(self) -> Any:
        if self.name in TE_COMM:
            return contextlib.nullcontext()
        row = self.row
        self.set_rotate(self.rotate)
        stack = contextlib.ExitStack()
        # the API shards its buffers in place; a global-length placeholder selects the head-tail layout
        dummy = torch.zeros(1, 1, row.rt.world * row.T, device=row.rt.device)
        stack.enter_context(
            self.cp(
                self.mesh,
                buffers=[dummy],
                buffer_seq_dims=[2],
                no_restore_buffers={dummy},
            )
        )
        stack.enter_context(self.sdpa_kernel(self.backend))
        return stack

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        row = self.row
        if self.name in TE_COMM:
            out = self.module(q, k, v).view(1, row.T, row.H, row.D)
            if not self.selected:  # the first call (the untimed setup step) made the selection
                self.selected = True
                self.info["backend_selected"] = _te_backend_selection()
            return out
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=row.causal,
            scale=row.scale,
        )
        return out.transpose(1, 2)


# ----------------------------------------------------------------------------------------------------------------
# Process state


class Runtime:
    """This process: rank, device, groups, compute stream, marks, elementwise ops, the run document (rank 0) and the
    host-side (gloo) agreement that keeps the ranks' collectives matched."""

    def __init__(self, args: argparse.Namespace, rank: int, world: int, device: torch.device) -> None:
        self.args, self.rank, self.world, self.device = args, rank, world, device
        self.last = world - 1
        timeout = timedelta(minutes=args.nccl_timeout_min)
        self.gloo = dist.new_group(backend="gloo", timeout=timeout)
        self.cp_group = dist.new_group(list(range(world)), timeout=timeout)
        self.sota_groups = SotaGroups(args.sota, args.te_a2a_size, rank, world, timeout)
        self.comp = torch.cuda.Stream(device=device)
        self.marks = Marks(self.comp)
        self.align = torch.zeros(1, device=device)
        self.delay_cycles = int(args.delay_ms * 1.9e6)  # about 1.9 GHz; only lets the host queue ahead
        self.doc: dict[str, Any] = {}
        self.summary: list[str] = []
        self.paths: Optional[tuple[Path, Path]] = None
        self.ew, self.ew_error = self._elementwise(args.ew)

    def gather(self, obj: Any) -> list[Any]:
        out: list[Any] = [None] * self.world
        dist.all_gather_object(out, obj, group=self.gloo)
        return out

    def agree(self, ok: bool) -> bool:
        """True iff every rank passes ``ok=True`` (host only, no device sync)."""
        t = torch.tensor([1 if ok else 0], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.gloo)
        return int(t.item()) == 1

    def hbar(self) -> None:
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.gloo)

    def write(self) -> None:
        if self.rank != 0 or self.paths is None:
            return
        _write(self.paths[0], json.dumps(self.doc, indent=1, default=str))
        _write(self.paths[1], "\n".join(self.summary) + "\n")

    def abort(self, msg: str) -> None:
        """Some rank failed after possibly enqueuing collectives: record, write, exit without a device sync."""
        _log(f"FAIL {msg}", self.rank)
        if self.rank == 0:
            self.doc.setdefault("fails", []).append(msg[:4000])
            self.doc.update(aborted=True, end=_utc())
            self.summary.append(f"ABORTED: {msg.splitlines()[0][:300]}")
            self.write()
        _log(
            "aborting after an agreed failure (peers may hold unmatched collectives)",
            self.rank,
        )
        sys.stdout.flush()
        os._exit(1)

    def guarded(self, what: str, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` (enqueue only); every rank agrees before anything waits on the device."""
        err, result = None, None
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 -- agreed below, then fatal
            err = f"{what}: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}"
        if not self.agree(err is None):
            self.abort(err or f"{what}: failed on another rank")
        return result

    def _elementwise(self, mode: str) -> tuple[Elementwise, Optional[str]]:
        """``compile`` only if a probe compiles and runs on every rank."""
        if mode != "compile":
            return Elementwise("eager"), None
        err = None
        try:
            ew = Elementwise("compile")
            dev = self.device
            x = torch.randn(256, 512, device=dev).to(BF16).requires_grad_()
            g = torch.randn(256, 512, device=dev).to(BF16).requires_grad_()
            cos, sin = torch.rand(256, 32, device=dev), torch.rand(256, 32, device=dev)
            ew.gate(ew.rope_bf16(x, cos, sin).view(256, 512), g).float().sum().backward()
            ew.rope(x, cos, sin).sum().backward()
            with torch.no_grad():
                ew.sum4(x, x, x, x)
                ew.sum3(x, x, x)
            torch.cuda.synchronize(dev)
        except Exception as exc:  # noqa: BLE001 -- falls back to eager on every rank
            err = f"{type(exc).__name__}: {exc}"[:600]
        if self.agree(err is None):
            return ew, None
        return Elementwise("eager"), err or "compile failed on another rank"


class LayerData:
    """The layer's weights (the same on every rank) and this rank's ``x`` and ``dy``."""

    def __init__(
        self,
        heads: int,
        head_dim: int,
        tokens: int,
        gate: bool,
        seed: int,
        rank: int,
        device,
    ) -> None:
        hd = heads * head_dim
        gw = torch.Generator(device=device)
        gw.manual_seed(seed + 13)
        self.Wq, self.Wk, self.Wv = (_randw(gw, (hd, hd), hd, device) for _ in range(3))
        self.Wo = _randw(gw, (hd, hd), hd, device)
        self.Wg = _randw(gw, (hd, hd), hd, device) if gate else None
        for w in self.params():
            w.requires_grad_(True)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed * 1000 + 41 + rank)
        self.x = torch.randn(tokens, hd, device=device, generator=self.gen).to(BF16)
        self.dy = torch.randn(tokens, hd, device=device, generator=self.gen).to(BF16)

    def params(self) -> list[torch.Tensor]:
        return [w for w in (self.Wq, self.Wk, self.Wv, self.Wo, self.Wg) if w is not None]


# ----------------------------------------------------------------------------------------------------------------
# One row on this rank


class RowRunner:
    """The layer, the contexts and the arms of one row on this rank."""

    def __init__(self, cfg: dict[str, Any], rt: Runtime) -> None:
        args = rt.args
        self.cfg, self.rt = cfg, rt
        self.H, self.D, self.T = cfg["heads"], cfg["head_dim"], cfg["tokens"]
        self.HD = self.H * self.D
        self.scale = self.D**-0.5
        self.layout, self.causal = cfg["layout"], cfg["causal"]
        self.gate = bool(args.gate)
        self.emulated = args.emulate_world > rt.world
        if self.emulated:
            if self.layout != "contiguous" or not self.causal:
                raise Unsupported("--emulate-world: contiguous causal rows only")
            self.R = _emulated_rows(rt.world, self.T, args.emulate_world)
        else:
            self.R = self.T
        # the mode's module serves every Cake arm but kcp_det and kcp_heads_det (the det module on nondet rows)
        self.route, self.det_route = ROUTES[args.mode], ROUTES["det"]
        # one forward callable for every Cake arm
        self.attn_forward = _attn_forward(self.route, args.attn_forward)
        heads = [a for a in args.arms if a in HEADS_ARMS]
        # the requested Cake arms this row does not run, with the reason (only with a head-split arm requested: the
        # arms of a split whose contexts do not build, and head-split arms another row measures)
        self.unsupported: dict[str, str] = {}
        self.ctx_on = self.ctx_off = self.ctx_det = None
        if any(a not in HEADS_ARMS for a in args.arms):  # the keys split's contexts
            try:
                self.ctx_on = self._context(self.route, True)
                self.ctx_off = self._context(self.route, False)
                self.ctx_det = self._context(self.det_route, True) if "kcp_det" in args.arms else None
            except ValueError as exc:
                if not heads:  # the row is skipped, as without the head split
                    raise
                self.ctx_on = self.ctx_off = self.ctx_det = None
                reason = f"unsupported: ValueError: {exc}"[:600]
                self.unsupported.update({a: reason for a in args.arms if a not in HEADS_ARMS})
        self.ctx_dbg: Any = None
        self.heads_ctx: dict[str, Any] = {}
        self.heads_dbg: Any = None
        for arm in heads:
            if self.emulated:
                self.unsupported[arm] = "unsupported: emulation is a plan override of the keys split"
            elif cfg["heads_row"] != cfg["id"]:
                self.unsupported[arm] = (
                    "not measured: the head split ignores --pieces, --kv-backward and --dkv-reduce; "
                    f"row {cfg['heads_row']} measures it"
                )
            else:
                try:
                    self.heads_ctx[arm] = self._heads_context(self.arm_route(arm), HEADS_ARMS[arm])
                except ValueError as exc:  # heads not a multiple of W, or heads per rank of the head groups
                    self.unsupported[arm] = f"unsupported: ValueError: {exc}"[:600]
        if self.ctx_on is None and not self.heads_ctx:
            raise Unsupported("; ".join(f"{a}: {reason}" for a, reason in self.unsupported.items()))
        dev = rt.device
        if self.emulated:
            e = args.emulate_world
            self.positions = torch.arange((e - 1) * self.T, e * self.T, device=dev)
        elif self.ctx_on is not None:
            self.positions = self.route.local_positions(self.ctx_on)
        else:  # no keys-split context: a head-split one (the same positions)
            arm, ctx = next(iter(self.heads_ctx.items()))
            self.positions = self.arm_route(arm).local_positions(ctx)
        self.cos, self.sin = _rope_tables(self.positions, self.D)
        self.data = LayerData(self.H, self.D, self.T, self.gate, args.seed, rt.rank, dev)
        self.k_fp32 = args.k_dtype == "fp32"
        self.leaves = [self.data.x.detach().requires_grad_() for _ in range(4)]  # x of the q, k, v, g paths
        self.q_fill = self.k_fill = self.v_fill = self.out_fill = None
        if self.emulated:
            pad = (1, self.R - self.T, self.H, self.D)
            self.q_fill = torch.zeros(pad, dtype=BF16, device=dev)
            self.out_fill = torch.zeros(pad, dtype=BF16, device=dev)
            k_dtype = FP32 if self.k_fp32 else BF16
            self.k_fill = _fill(torch.empty(pad, dtype=k_dtype, device=dev), self.data.gen)
            self.v_fill = _fill(torch.empty(pad, dtype=BF16, device=dev), self.data.gen)
        self.sota: dict[str, SotaAttention] = {}
        self.ckpt_unsupported: dict[str, Optional[str]] = {}
        self.sota_positions = None
        if args.sota:
            self.sota_positions = _zigzag_positions(rt.rank, rt.world, self.T, dev)
            self.sota_cos, self.sota_sin = _rope_tables(self.sota_positions, self.D)

    # ------------------------------------------------------------------------------------------------ setup

    def _context(self, route: Route, overlap: bool, debug_order: bool = False) -> Any:
        """A context of ``route``: the row's options; ``dkv_reduce`` is the row's for the mode's module and the
        all-to-all (its only reduction) for the det module of ``kcp_det``."""
        args = self.rt.args
        ctx = route.build_context(
            self.rt.cp_group,
            self.rt.rank,
            self.rt.device,
            tokens_per_rank=self.R,
            heads=self.H,
            head_dim=self.D,
            layout=self.layout,
            causal=self.causal,
            pieces=self.cfg["pieces"] or None,
            kv_backward=self.cfg["kv_backward"],
            dkv_reduce=self.cfg["dkv_reduce"] if route is self.route else "all_to_all",
            rs_inflight=None if args.rs_inflight < 0 else args.rs_inflight,
            regather_depth=args.regather_depth,
            overlap=overlap,
            debug_order=debug_order,
            _kcp_test_knobs={"marks": self.rt.marks},
        )
        if self.emulated:
            _emulate_plan(ctx, self.T)
        return ctx

    def _heads_context(self, route: Route, groups: int, debug_order: bool = False) -> Any:
        """A head-split context of ``route``: ``split="heads"``, ``kv_backward="keep"``, ``overlap=True``, ``groups``
        head groups (the private ``head_groups`` knob, passed above 1); ``pieces``, ``dkv_reduce``, ``rs_inflight``
        and ``regather_depth`` are left at the defaults, the only values the split takes."""
        knobs: dict[str, Any] = {"marks": self.rt.marks}
        if groups > 1:
            knobs["head_groups"] = groups
        return route.build_context(
            self.rt.cp_group,
            self.rt.rank,
            self.rt.device,
            tokens_per_rank=self.T,
            heads=self.H,
            head_dim=self.D,
            layout=self.layout,
            causal=self.causal,
            split="heads",
            kv_backward="keep",
            overlap=True,
            debug_order=debug_order,
            _kcp_test_knobs=knobs,
        )

    def plan(self) -> dict[str, Any]:
        ctx, route = self.ctx_on, self.route
        if ctx is None:  # no keys-split context (its arms are unsupported): no piece plan
            found: dict[str, Any] = {
                "module": route.facade,
                "pieces": None,
                "piece_rows": None,
                "rows_sent_per_rank": self.R,
            }
        else:
            found = {
                "module": route.facade,
                "pieces": route.pieces(ctx),
                "piece_rows": ctx.piece_rows,
                "rows_sent_per_rank": self.R,
                "calls": [tuple(c) for c in ctx.calls],
                "diagonals": [tuple(d) for d in ctx.diagonals],
                "workspace_bytes": route.workspace_bytes(ctx),
                "comm_bytes": route.comm_bytes(ctx),
            }
        if self.ctx_det is not None:  # kcp_det: the det module's byte queries (the all-to-all)
            found["kcp_det"] = {
                "module": self.det_route.facade,
                "pieces": self.det_route.pieces(self.ctx_det),
                "workspace_bytes": self.det_route.workspace_bytes(self.ctx_det),
                "comm_bytes": self.det_route.comm_bytes(self.ctx_det),
            }
        for arm, heads_ctx in self.heads_ctx.items():  # a head-split arm: its module's byte queries (all-to-alls)
            heads_route = self.arm_route(arm)
            found[arm] = {
                "module": heads_route.facade,
                "split": heads_ctx.split,
                "heads_per_rank": heads_ctx.heads_local,
                "head_groups": heads_ctx.head_groups,
                "pieces": heads_route.pieces(heads_ctx),
                "workspace_bytes": heads_route.workspace_bytes(heads_ctx),
                "comm_bytes": heads_route.comm_bytes(heads_ctx),
            }
        return found

    def zero_grads(self) -> None:
        for t in (*self.leaves, *self.data.params()):
            t.grad = None

    def _pad(self, t: torch.Tensor, fill: Optional[torch.Tensor]) -> torch.Tensor:
        return t if fill is None else torch.cat((t, fill), 1)

    def arm_route(self, arm: str) -> Route:
        return self.det_route if arm in OTHER_MODULE_ARMS else self.route

    def arm_ctx(self, arm: str) -> Any:
        if arm in HEADS_ARMS:
            return self.heads_ctx[arm]
        if arm == "kcp_det":
            return self.ctx_det
        return self.ctx_on if CAKE_ARMS[arm][1] else self.ctx_off

    def arm_context(self, arm: str) -> Any:
        if arm == "nocomm":
            return _no_comm(self.route)
        if arm in self.sota:
            return self.sota[arm].context()
        return contextlib.nullcontext()

    # ------------------------------------------------------------------------------------------------ layer

    def _kv_path(self, xk, xv, cos, sin, rope):
        d, shape = self.data, (1, self.T, self.H, self.D)
        k_raw = torch.mm(xk, d.Wk.t())
        k = rope(k_raw, cos, sin).view(shape)
        v_raw = torch.mm(xv, d.Wv.t())
        self.rt.marks("kv")
        return k_raw, k, v_raw, v_raw.view(shape)

    def _q_path(self, xq, cos, sin):
        q_raw = torch.mm(xq, self.data.Wq.t())
        q = self.rt.ew.rope_bf16(q_raw, cos, sin).view(1, self.T, self.H, self.D)
        self.rt.marks("q")
        return q_raw, q

    def _g_path(self, xg):
        if not self.gate:
            return None
        g = torch.mm(xg, self.data.Wg.t())
        self.rt.marks("g")
        return g

    def _tail(self, out: torch.Tensor, g: Optional[torch.Tensor]):
        o = out.reshape(self.T, self.HD)
        og = self.rt.ew.gate(o, g) if g is not None else o
        y = torch.mm(og, self.data.Wo.t())
        self.rt.marks("gate_o")
        return y, og

    def _k_rope(self):
        return self.rt.ew.rope if self.k_fp32 else self.rt.ew.rope_bf16

    def _cake_layer(self, route, ctx, order, xq, xk, xv, xg, cap=None):
        """The layer forward on the autograd entries; returns ``y`` and the nodes to mark in the backward."""
        cos, sin = self.cos, self.sin
        if order == "figure":
            k_raw, k, v_raw, v = self._kv_path(xk, xv, cos, sin, self._k_rope())
            kp, vp = self._pad(k, self.k_fill), self._pad(v, self.v_fill)
            handle = route.start(kp, vp, ctx)
            q_raw, q = self._q_path(xq, cos, sin)
            g = self._g_path(xg)
            qp = self._pad(q, self.q_fill)
            overlap_with = () if g is None else (g,)
        else:
            q_raw, q = self._q_path(xq, cos, sin)
            k_raw, k, v_raw, v = self._kv_path(xk, xv, cos, sin, self._k_rope())
            kp, vp = self._pad(k, self.k_fill), self._pad(v, self.v_fill)
            handle = route.start(kp, vp, ctx)
            qp = self._pad(q, self.q_fill)
            overlap_with = ()
        out, lse = route.attention(
            qp,
            handle,
            attn_forward=self.attn_forward,
            softmax_scale=self.scale,
            return_lse=True,
            overlap_with=overlap_with,
        )
        if order != "figure":
            g = self._g_path(xg)
        out, lse = out[:, : self.T], lse[:, :, : self.T]
        y, og = self._tail(out, g)
        if cap is not None:
            cap["fwd"] = {
                "q": qp.detach(),
                "k": kp.detach(),
                "v": vp.detach(),
                "out": out.detach(),
                "lse": lse,
            }
            # the attention's dout (the real rows) for the dk / dv judge
            for name, t in (("dq", q), ("dk", k), ("dv", v), ("dout", out)):
                t.register_hook(functools.partial(_store, cap, name))
        nodes = {
            "b_o": y,
            "b_gate": og if g is not None else None,
            "b_g": g,
            "b_q": q_raw,
            "b_k": k_raw,
            "b_v": v_raw,
        }
        return y, nodes

    def _cake_y(self, route, ctx, order, xq, xk, xv, xg):
        return self._cake_layer(route, ctx, order, xq, xk, xv, xg)[0]

    def _sota_layer(self, att, xq, xk, xv, xg, cap=None):
        """Today's order with a non-Cake attention (BF16 ``k``, the load-balanced layout's positions)."""
        cos, sin = self.sota_cos, self.sota_sin
        q_raw, q = self._q_path(xq, cos, sin)
        k_raw, k, v_raw, v = self._kv_path(xk, xv, cos, sin, self.rt.ew.rope_bf16)
        out = att(q, k, v)
        self.rt.marks("attn")
        g = self._g_path(xg)
        y, og = self._tail(out, g)
        if cap is not None:
            cap["fwd"] = {
                "q": q.detach(),
                "k": k.detach(),
                "v": v.detach(),
                "out": out.detach(),
                "lse": None,
            }
            for name, t in (("dq", q), ("dk", k), ("dv", v)):
                t.register_hook(functools.partial(_store, cap, name))
        nodes = {
            "b_o": y,
            "b_gate": og if g is not None else None,
            "b_g": g,
            "b_q": q_raw,
            "b_k": k_raw,
            "b_v": v_raw,
        }
        return y, nodes

    def _sota_y(self, att, xq, xk, xv, xg):
        return self._sota_layer(att, xq, xk, xv, xg)[0]

    def _mark_nodes(self, nodes: dict[str, Any]) -> None:
        if not self.rt.marks.on:
            return
        for name, t in nodes.items():
            node = getattr(t, "grad_fn", None)
            if node is not None:
                node.register_hook(functools.partial(self._node_mark, name))

    def _node_mark(self, name: str, grad_inputs: Any, grad_outputs: Any) -> None:
        self.rt.marks(name)

    def _dx_sum(self) -> torch.Tensor:
        xq, xk, xv, xg = self.leaves
        ew = self.rt.ew
        with torch.no_grad():
            dx = ew.sum4(xg.grad, xq.grad, xk.grad, xv.grad) if self.gate else ew.sum3(xq.grad, xk.grad, xv.grad)
        self.rt.marks("b_sum")
        return dx

    def _explicit_forward(self, ctx, cap=None) -> dict[str, Any]:
        xq, xk, xv, xg = self.leaves
        cos, sin = self.cos, self.sin
        k_raw, k, v_raw, v = self._kv_path(xk, xv, cos, sin, self._k_rope())
        with torch.no_grad():
            kp, vp = (
                self._pad(k.detach(), self.k_fill),
                self._pad(v.detach(), self.v_fill),
            )
        handle = self.route.gather_start(kp, vp, ctx)
        q_raw, q = self._q_path(xq, cos, sin)
        g = self._g_path(xg)
        with torch.no_grad():
            qp = self._pad(q.detach(), self.q_fill)
        out, lse, saved = self.route.forward(qp, handle, attn_forward=self.attn_forward, softmax_scale=self.scale)
        out, lse = out[:, : self.T], lse[:, :, : self.T]
        out_leaf = out.detach().requires_grad_()
        y, og = self._tail(out_leaf, g)
        if cap is not None:
            cap["fwd"] = {"q": qp, "k": kp, "v": vp, "out": out, "lse": lse}
        return {
            "y": y,
            "og": og,
            "g": g,
            "q": q,
            "k": k,
            "v": v,
            "q_raw": q_raw,
            "k_raw": k_raw,
            "v_raw": v_raw,
            "out_leaf": out_leaf,
            "saved": saved,
        }

    def _explicit_backward(self, st: dict[str, Any], cap=None) -> torch.Tensor:
        """Figure order by hand: o dgrad and gate, attention backward (reductions issued), query path and gate
        backward, o wgrad, finish (reductions waited), key / value path backward, ``dx``."""
        d, mk, T = self.data, self.rt.marks, self.T
        g = st["g"]
        self._mark_nodes({"b_o": st["y"], "b_gate": st["og"] if g is not None else None})
        inputs = (st["out_leaf"],) if g is None else (st["out_leaf"], g)
        grads = torch.autograd.grad(st["y"], inputs, d.dy)
        dout = self._pad(grads[0], self.out_fill)
        dq, pending = self.route.backward_start(dout, st["saved"])
        st["saved"] = None
        dq = dq[:, :T]
        self._mark_nodes({"b_q": st["q_raw"], "b_g": g})
        roots, root_grads = [st["q"]], [dq]
        if g is not None:
            roots.append(g)
            root_grads.append(grads[1])
        torch.autograd.backward(roots, root_grads)
        dwo = torch.mm(d.dy.t(), st["og"])
        mk("b_o_w")
        dk, dv = self.route.backward_finish(pending)
        dk, dv = dk[:, :T].to(st["k"].dtype), dv[:, :T].to(st["v"].dtype)
        self._mark_nodes({"b_k": st["k_raw"], "b_v": st["v_raw"]})
        torch.autograd.backward([st["k"], st["v"]], [dk, dv])
        if cap is not None:
            cap.update(dq=dq, dk=dk, dv=dv, dWo=dwo, dout=grads[0])
        return self._dx_sum()

    def forward(self, arm: str, ckpt: bool = False, cap=None, ctx=None) -> dict[str, Any]:
        if arm in self.sota:
            att = self.sota[arm]
            if ckpt:
                fn = functools.partial(self._sota_y, att)
                return {
                    "y": checkpoint(fn, *self.leaves, use_reentrant=False),
                    "nodes": {},
                }
            y, nodes = self._sota_layer(att, *self.leaves, cap=cap)
            return {"y": y, "nodes": nodes}
        order, _, form = CAKE_ARMS[arm]
        route = self.arm_route(arm)
        ctx = ctx if ctx is not None else self.arm_ctx(arm)
        if form == "explicit":
            return self._explicit_forward(ctx, cap)
        if ckpt:
            fn = functools.partial(self._cake_y, route, ctx, order)
            return {"y": checkpoint(fn, *self.leaves, use_reentrant=False), "nodes": {}}
        y, nodes = self._cake_layer(route, ctx, order, *self.leaves, cap=cap)
        return {"y": y, "nodes": nodes}

    def backward(self, arm: str, st: dict[str, Any], cap=None) -> torch.Tensor:
        if arm in CAKE_ARMS and CAKE_ARMS[arm][2] == "explicit":
            return self._explicit_backward(st, cap)
        self._mark_nodes(st["nodes"])
        st["y"].backward(self.data.dy)
        return self._dx_sum()

    # ------------------------------------------------------------------------------------------------ timing

    def sample(self, arm: str, ckpt: bool) -> dict[str, Any]:
        """One timed step (``ckpt``: under checkpoint) of ``arm`` on this rank."""
        rt = self.rt
        self.zero_grads()
        rt.hbar()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        host = [0.0]

        def enqueue() -> None:
            t0 = time.perf_counter()
            with self.arm_context(arm), torch.cuda.stream(rt.comp):
                torch.cuda._sleep(rt.delay_cycles)
                dist.all_reduce(rt.align)  # align the ranks' GPU start (outside the timed region)
                ev[0].record(rt.comp)
                if not ckpt:
                    rt.marks.start()
                st = self.forward(arm, ckpt)
                ev[1].record(rt.comp)
                self.backward(arm, st)
                ev[2].record(rt.comp)
                del st
            host[0] = (time.perf_counter() - t0) * 1e3

        rt.guarded(f"{self.cfg['id']} {arm}{' ckpt' if ckpt else ''}", enqueue)
        torch.cuda.synchronize(rt.device)
        a, b, c = ev
        if ckpt:
            return {
                "ckpt": a.elapsed_time(c),
                "ckpt_fwd": a.elapsed_time(b),
                "ckpt_bwd": b.elapsed_time(c),
                "host_ms": host[0],
            }
        return {
            "fwd": a.elapsed_time(b),
            "bwd": b.elapsed_time(c),
            "step": a.elapsed_time(c),
            "host_ms": host[0],
            "marks": rt.marks.read(a),
        }

    # ------------------------------------------------------------------------------------------------ check

    def check_step(self, arm: str, ctx=None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """One untimed step of ``arm`` with its outputs captured."""
        rt, d = self.rt, self.data
        cap: dict[str, Any] = {}
        result: dict[str, Any] = {}

        def run() -> None:
            with self.arm_context(arm), torch.cuda.stream(rt.comp):
                st = self.forward(arm, cap=cap, ctx=ctx)
                result["dx"] = self.backward(arm, st, cap)
                result["y"] = st["y"].detach()

        self.zero_grads()
        rt.hbar()
        rt.guarded(f"check {self.cfg['id']} {arm}", run)
        rt.hbar()
        fwd = cap["fwd"]
        outs = {
            "y": result["y"],
            "out": fwd["out"],
            "dq": cap.get("dq"),
            "dk": cap.get("dk"),
            "dv": cap.get("dv"),
            "dWq": d.Wq.grad,
            "dWk": d.Wk.grad,
            "dWv": d.Wv.grad,
            "dWo": cap.get("dWo", d.Wo.grad),
            "dx": result["dx"],
        }
        if fwd["lse"] is not None:
            outs["lse"] = fwd["lse"]
        if self.gate:
            outs["dWg"] = d.Wg.grad
        fwd.update(dout=cap.get("dout"), dq=cap.get("dq"), dk=cap.get("dk"), dv=cap.get("dv"))
        return {k: v for k, v in outs.items() if v is not None}, fwd

    def _gather_rows(self, t: torch.Tensor) -> torch.Tensor:
        t = t.contiguous()
        out = torch.empty((self.rt.world * t.shape[0], *t.shape[1:]), dtype=t.dtype, device=t.device)
        dist.all_gather_into_tensor(out, t, group=self.rt.cp_group)
        return out

    def _check_rows(self) -> torch.Tensor:
        """The sampled local rows of the judges (query rows of the forward and dq judges, key rows of the dk / dv
        judge)."""
        T = self.T
        return torch.linspace(0, T - 1, min(self.rt.args.check_rows, T), device=self.rt.device).round().long().unique()

    def judge_inputs(self, fwd: dict[str, Any], positions: torch.Tensor, emulated: bool) -> tuple[Any, ...]:
        """Gather the keys, values and positions the sampled query rows see (collective: every rank calls it)."""
        T, W, dev = self.T, self.rt.world, self.rt.device
        rows = self._check_rows()
        k, v = fwd["k"][0].to(BF16), fwd["v"][0].to(BF16)
        q_rows, out_rows = fwd["q"][0, rows], fwd["out"][0, rows]
        lse_rows = None if fwd["lse"] is None else fwd["lse"][0][:, rows].t()
        keys, values = self._gather_rows(k), self._gather_rows(v)
        if emulated:
            pre = (W - 1) * self.R
            segments = [
                (
                    keys[:pre],
                    values[:pre],
                    torch.full((pre,), -1, dtype=torch.int64, device=dev),
                ),
                (k[:T], v[:T], torch.arange(T, device=dev)),
            ]
            query_pos = rows
        else:
            segments = [(keys, values, self._gather_rows(positions.to(torch.int64)))]
            query_pos = positions[rows].to(torch.int64)
        return q_rows, segments, query_pos, self.causal, self.scale, out_rows, lse_rows

    def judge(
        self, what: str, fwd: dict[str, Any], positions: torch.Tensor, emulated: bool, dq: bool = False
    ) -> dict[str, Any]:
        """The forward judge's per-rank sums under ``what`` (with ``dq``: also the ``dq`` judge's under
        ``what + "_dq"``, on the same rows and gathered keys): gather (agreed before any wait), then the local oracles
        and tiers."""
        rt = self.rt
        inputs = rt.guarded(f"judge {what} gather", lambda: self.judge_inputs(fwd, positions, emulated))
        torch.cuda.synchronize(rt.device)
        found = {what: rt.guarded(f"judge {what}", lambda: _forward_judge(*inputs))}
        if dq:
            rows = self._check_rows()
            found[f"{what}_dq"] = rt.guarded(
                f"judge {what} dq", lambda: _dq_judge(*inputs, fwd["dout"][0, rows], fwd["dq"][0, rows])
            )
        return found

    def dkv_inputs(self, fwd: dict[str, Any], positions: torch.Tensor, emulated: bool) -> tuple[Any, ...]:
        """Gather the sampled key rows of every rank (collective: every rank calls it) and which of them each of this
        rank's queries sees; this rank's query rows, ``out``, ``dout`` and ``lse``; its own slots and its route
        ``dk`` / ``dv`` on them."""
        T, W, dev = self.T, self.rt.world, self.rt.device
        rows = self._check_rows()
        n = rows.numel()
        keys = self._gather_rows(fwd["k"][0][rows].to(BF16))
        values = self._gather_rows(fwd["v"][0][rows].to(BF16))
        visible = None
        if emulated:
            # every rank plays rank E - 1: the rows of ranks 0 .. W - 2 are its prefix (all seen); the emulation drops
            # the diagonal's dk / dv, so only the prefix reaches the key rows' gradients
            owner = torch.arange(W, device=dev).repeat_interleave(n)
            visible = (owner <= W - 2)[None, :].expand(T, -1)
        elif self.causal:
            key_pos = self._gather_rows(positions[rows].to(torch.int64))
            visible = key_pos[None, :] <= positions.to(torch.int64)[:, None]
        mine = slice(self.rt.rank * n, (self.rt.rank + 1) * n)
        route = (fwd["dk"][0][rows], fwd["dv"][0][rows])
        return fwd["q"][0, :T], fwd["out"][0], fwd["dout"][0], fwd["lse"][0], keys, values, visible, mine, route

    def judge_dkv(self, fwd: dict[str, Any], positions: torch.Tensor, emulated: bool) -> dict[str, Any]:
        """The ``dk`` / ``dv`` judge's per-rank sums on this rank's sampled key rows: gather, this rank's partials over
        its own queries, FP64 / FP32 all-reduce (each step agreed before any wait), then the errors."""
        rt = self.rt
        inputs = rt.guarded("judge kcp dk/dv gather", lambda: self.dkv_inputs(fwd, positions, emulated))
        q, out, dout, lse, keys, values, visible, mine, route = inputs
        partials = rt.guarded(
            "judge kcp dk/dv partials",
            lambda: _dkv_partials(q, out, dout, lse, keys, values, visible, self.scale),
        )

        def reduce() -> None:
            for t in partials:
                dist.all_reduce(t, group=rt.cp_group)

        rt.guarded("judge kcp dk/dv all-reduce", reduce)
        torch.cuda.synchronize(rt.device)
        return rt.guarded("judge kcp dk/dv", lambda: _dkv_errors(partials, mine, route, self.scale))


# ----------------------------------------------------------------------------------------------------------------
# Check helpers


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """The same dtype, shape and bits in every element (``-0.0`` and ``0.0`` differ, a NaN equals its own bits)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    view = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return bool(torch.equal(a.contiguous().view(view), b.contiguous().view(view)))


def _compare(ref: dict[str, torch.Tensor], cur: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    rows = {}
    for key, a in ref.items():
        b = cur.get(key)
        if b is None:
            continue
        equal = _same_bits(a, b)
        rows[key] = {
            "bitwise": equal,
            "maxdiff": 0.0 if equal else float((a.float() - b.float()).abs().max()),
            "ref_absmax": float(a.float().abs().max()),
        }
    return rows


def _finite(outs: dict[str, torch.Tensor]) -> list[str]:
    return [k for k, v in outs.items() if not bool(torch.isfinite(v).all())]


def _accumulate(slot: list[float], value: torch.Tensor, oracle: torch.Tensor) -> None:
    diff = value.to(FP64) - oracle
    slot[0] += float(diff.square().sum())
    slot[1] = max(slot[1], float(diff.abs().max()))


def _forward_judge(q_rows, segments, query_pos, causal, scale, out_rows, lse_rows) -> dict[str, Any]:
    """FP64 oracle and BF16 naive tier of the attention forward on sampled query rows, head by head.

    ``q_rows`` BF16 ``[n, H, D]``; ``segments``: ``(keys, values, key positions)`` BF16 ``[S_i, H, D]`` and int64
    ``[S_i]``; ``query_pos`` int64 ``[n]`` (causal: key ``j`` is seen when its position is at most the query's);
    ``out_rows`` ``[n, H, D]``, ``lse_rows`` FP32 ``[n, H]`` or None.  Returns, per output, the route's and the tier's
    ``[sum of squared errors, max abs error]`` against the oracle."""
    heads = q_rows.shape[1]
    visible = None
    if causal:
        key_pos = torch.cat([s[2] for s in segments])
        visible = key_pos[None, :] <= query_pos[:, None]
    acc: dict[str, Any] = {"out": {"route": [0.0, 0.0], "naive": [0.0, 0.0]}}
    if lse_rows is not None:
        acc["lse"] = {"route": [0.0, 0.0], "naive": [0.0, 0.0]}
    for h in range(heads):
        keys = torch.cat([s[0][:, h] for s in segments])
        values = torch.cat([s[1][:, h] for s in segments])
        q = q_rows[:, h]
        scores = (q.to(FP64) @ keys.to(FP64).t()) * scale
        if visible is not None:
            scores.masked_fill_(~visible, -math.inf)
        lse = torch.logsumexp(scores, -1)
        oracle = torch.exp(scores - lse[:, None]) @ values.to(FP64)
        del scores
        naive = (q @ keys.t()) * scale  # the BF16 tier: PyTorch's BF16 ops
        if visible is not None:
            naive = naive.masked_fill(~visible, -math.inf)
        naive_lse = torch.logsumexp(naive, -1)
        naive_out = torch.softmax(naive, -1) @ values
        del naive
        _accumulate(acc["out"]["route"], out_rows[:, h], oracle)
        _accumulate(acc["out"]["naive"], naive_out, oracle)
        if lse_rows is not None:
            _accumulate(acc["lse"]["route"], lse_rows[:, h], lse)
            _accumulate(acc["lse"]["naive"], naive_lse.float(), lse)
    return acc


def _dkv_partials(q, out, dout, lse, keys, values, visible, scale) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's share of ``dk`` / ``dv`` of the sampled key rows: the sums over its own queries, head by head, of
    the family judge's backward formula (``cake_fmha_naive.backward_outputs``) on the route's ``out`` and ``lse``, in
    FP64 (the oracle) and with the BF16 tier's operands and roundings (``ds`` and ``p`` rounded to BF16), the products
    summed in FP32 as the BF16 matmul's accumulator does.

    ``q``, ``out``, ``dout`` BF16 ``[T, H, D]``; ``lse`` FP32 ``[H, T]``; ``keys``, ``values`` BF16 ``[S, H, D]``;
    ``visible`` bool ``[T, S]`` (query ``i`` sees key ``j``) or None (every key).  Returns FP64 and FP32
    ``[2, S, H, D]``: ``dk`` before the softmax scale, then ``dv``."""
    heads = q.shape[1]
    oracle = torch.zeros((2, *keys.shape), dtype=FP64, device=keys.device)
    tier = torch.zeros((2, *keys.shape), dtype=FP32, device=keys.device)
    exp_scale = scale_log2(scale)
    for h in range(heads):
        for dtype, acc in ((FP64, oracle), (BF16, tier)):
            qd, kd, vd, od, dd = (x[:, h].to(dtype) for x in (q, keys, values, out, dout))
            lse_d = lse[h].to(FP64) if dtype == FP64 else lse[h]  # FP32 as stored in the tier
            logits = (qd @ kd.t()) * exp_scale - (lse_d * LOG2_E)[:, None]
            if visible is not None:
                logits = logits.masked_fill(~visible, -math.inf)
            p = torch.exp2(logits)
            dpsum = (od * dd).sum(-1)
            ds = (p * (dd @ vd.t() - dpsum[:, None])).to(dtype)
            p = p.to(dtype)
            acc[0, :, h] = ds.t().to(acc.dtype) @ qd.to(acc.dtype)
            acc[1, :, h] = p.t().to(acc.dtype) @ dd.to(acc.dtype)
            del logits, p, ds
    return oracle, tier


def _dkv_errors(partials, mine: slice, route: tuple[torch.Tensor, torch.Tensor], scale: float) -> dict[str, Any]:
    """This rank's own sampled key rows after the all-reduce: the route's ``dk`` / ``dv`` and the tier's (the FP32
    sums rounded to BF16 once, ``dk`` then scaled in BF16) against the oracle, as ``[sum of squared errors, max abs
    error]`` per output."""
    oracle, tier = partials
    want = {"dk": oracle[0, mine] * scale, "dv": oracle[1, mine]}
    naive = {"dk": tier[0, mine].to(BF16) * scale, "dv": tier[1, mine].to(BF16)}
    acc: dict[str, Any] = {}
    for name, got in zip(("dk", "dv"), route, strict=True):
        acc[name] = {"route": [0.0, 0.0], "naive": [0.0, 0.0]}
        _accumulate(acc[name]["route"], got, want[name])
        _accumulate(acc[name]["naive"], naive[name], want[name])
    return acc


def _dq_judge(q_rows, segments, query_pos, causal, scale, out_rows, lse_rows, dout_rows, dq_rows) -> dict[str, Any]:
    """FP64 oracle and BF16 naive tier of ``dq`` on sampled query rows, head by head: the family judge's backward
    formula (``cake_fmha_naive.backward_outputs``) on the route's ``out`` and ``lse`` over every key the rows see,
    evaluated as :func:`_dkv_partials` does (FP64; BF16 operands and roundings with ``ds`` rounded to BF16), ``ds k``
    summed in FP64 (the oracle) and in FP32 (the BF16 matmul's accumulator), then the tier rounded to BF16 once and
    scaled in BF16 (as the ``dk`` tier of :func:`_dkv_errors`).

    The arguments of :func:`_forward_judge` (``lse_rows`` required), then ``dout_rows`` BF16 and ``dq_rows`` (the
    route's ``dq``) ``[n, H, D]``.  Returns the route's and the tier's ``[sum of squared errors, max abs error]``
    against the oracle."""
    heads = q_rows.shape[1]
    visible = None
    if causal:
        key_pos = torch.cat([s[2] for s in segments])
        visible = key_pos[None, :] <= query_pos[:, None]
    exp_scale = scale_log2(scale)
    acc: dict[str, Any] = {"dq": {"route": [0.0, 0.0], "naive": [0.0, 0.0]}}
    for h in range(heads):
        keys = torch.cat([s[0][:, h] for s in segments])
        values = torch.cat([s[1][:, h] for s in segments])
        sums = {}
        for dtype, acc_dtype in ((FP64, FP64), (BF16, FP32)):
            qd, od, dd = (x[:, h].to(dtype) for x in (q_rows, out_rows, dout_rows))
            kd, vd = keys.to(dtype), values.to(dtype)
            lse_d = lse_rows[:, h].to(FP64) if dtype == FP64 else lse_rows[:, h]  # FP32 as stored in the tier
            logits = (qd @ kd.t()) * exp_scale - (lse_d * LOG2_E)[:, None]
            if visible is not None:
                logits = logits.masked_fill(~visible, -math.inf)
            p = torch.exp2(logits)
            del logits
            dpsum = (od * dd).sum(-1)
            ds = (p * (dd @ vd.t() - dpsum[:, None])).to(dtype)
            del p
            sums[dtype] = ds.to(acc_dtype) @ kd.to(acc_dtype)
            del ds
        want = sums[FP64] * scale
        _accumulate(acc["dq"]["route"], dq_rows[:, h], want)
        _accumulate(acc["dq"]["naive"], sums[BF16].to(BF16) * scale, want)
    return acc


def _judge_verdict(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """The rows of every rank together: L2 and max errors, ratios to the tier, and the NEAR_TIE verdict."""
    out = {}
    for name in parts[0]:
        route = [
            sum(p[name]["route"][0] for p in parts),
            max(p[name]["route"][1] for p in parts),
        ]
        naive = [
            sum(p[name]["naive"][0] for p in parts),
            max(p[name]["naive"][1] for p in parts),
        ]
        norms = {
            "l2": (math.sqrt(route[0]), math.sqrt(naive[0])),
            "max": (route[1], naive[1]),
        }
        meets = all(r <= NEAR_TIE * t and (t > 0 or r == 0) for r, t in norms.values())
        out[name] = {
            **{f"{n}_{who}": v for n, (r, t) in norms.items() for who, v in (("route", r), ("naive", t))},
            **{f"{n}_ratio": (r / t if t > 0 else (0.0 if r == 0 else math.inf)) for n, (r, t) in norms.items()},
            "meets_tier": meets,
        }
    return out


@contextlib.contextmanager
def _det_mode(on: bool):
    """A det arm's check step (``on``): ``torch.use_deterministic_algorithms(True, warn_only=True)`` inside the block,
    every warning recorded in the yielded list; the prior setting after.  Otherwise nothing changes."""
    if not on:
        yield []
        return
    prior = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            yield caught
        finally:
            torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


def _det_verdict(label: str, ref_label: str, tab: dict[str, Any], inputs_repeated: bool, mine: dict[str, Any]) -> None:
    """The verdict of a det step against its module's first step (the A/A repeat: run to run; another arm: the
    overlap and form invariance): with the route's inputs (``q``, ``k``, ``v``, ``dout``) and ``out`` / ``lse``
    repeated (``attn_forward`` repeated), the route's outputs must repeat; otherwise a note and no verdict."""
    forward_repeated = all(tab[k]["bitwise"] for k in DET_FORWARD_KEYS if k in tab)
    differs = [k for k in DET_ROUTE_KEYS if k in tab and not tab[k]["bitwise"]]
    mine["det_run_to_run"][label] = {
        "vs": ref_label,
        "route_inputs_repeated": inputs_repeated,
        "attn_forward_repeated": forward_repeated,
        "route_differs": differs,
        "other_differs": [k for k, v in tab.items() if k not in DET_ROUTE_KEYS and not v["bitwise"]],
    }
    if not inputs_repeated:
        mine["notes"].append(f"check {label}: the route's inputs differ from {ref_label}'s: no det verdict")
    elif not forward_repeated:
        mine["notes"].append(
            f"check {label}: out / lse differ from {ref_label} (the route's inputs repeat): no det verdict"
        )
    elif differs:
        mine["fails"].append(f"check {label}: det bits: {differs} differ from {ref_label} (inputs, out and lse repeat)")


def run_check(row: RowRunner, arms: list[str]) -> dict[str, Any]:
    """The bits, run-to-run, finiteness, order and judge checks of one row (collective)."""
    rt = row.rt
    mine: dict[str, Any] = {
        "bits": {},
        "bits_reference": {},
        "det_run_to_run": {},
        "det_warnings": {},
        "nonfinite": {},
        "notes": [],
        "fails": [],
        "order": None,
    }
    order = [a for a in CHECK_ORDER if a in arms]
    # per module and split (facade name, and a head-split arm's head groups, 0 for the keys split): the label, outputs
    # and route inputs of its first checked step, the reference of its other steps; no step is compared with the other
    # module's, and a head-split arm's only with its own A/A repeat
    refs: dict[tuple[str, int], tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    route_fwd: dict[str, Any] = {}
    for i, arm in enumerate(order):
        route = row.arm_route(arm)
        det = route.mode == "det"
        label = f"{arm}#{i}"
        ctx = None
        if arm == "kcp":
            if row.ctx_dbg is None:
                row.ctx_dbg = row._context(row.route, True, debug_order=True)
            ctx = row.ctx_dbg
        elif arm == "kcp_heads":  # both steps of its A/A pair on one debug_order context
            if row.heads_dbg is None:
                row.heads_dbg = row._heads_context(row.route, HEADS_ARMS[arm], debug_order=True)
            ctx = row.heads_dbg
        with _det_mode(det) as caught:
            outs, fwd = row.check_step(arm, ctx)
        if det:
            texts = [f"{w.category.__name__}: {w.message} ({Path(w.filename).name}:{w.lineno})" for w in caught]
            mine["det_warnings"][label] = texts
            today = CAKE_ARMS[arm][0] == "today"
            for w, text in zip(caught, texts, strict=True):
                if today and ORDER_NOTICE in str(w.message):  # recorded: this arm's order is the notice's case
                    continue
                if route.owns(w.filename) or "cake_fmha_det" in str(w.message):
                    mine["fails"].append(f"check {label}: the det module warned under the deterministic mode: {text}")
        bad = _finite(outs)
        if bad:
            mine["nonfinite"][label] = bad
            mine["fails"].append(f"check {label}: non-finite {bad}")
        if arm in ("kcp", "kcp_heads"):
            reports = ctx.order_reports
            late = list(reports[-1]) if reports else None
            mine["order" if arm == "kcp" else "order_kcp_heads"] = {"late_query_path_nodes": late, "ok": late == []}
        if arm in JUDGED_ARMS and arm not in route_fwd:
            route_fwd[arm] = fwd
        inputs = {name: fwd[name] for name in ROUTE_INPUTS if fwd.get(name) is not None}
        ref_key = (route.facade, HEADS_ARMS.get(arm, 0))
        if ref_key not in refs:
            refs[ref_key] = (label, outs, inputs)
            continue
        ref_label, ref_outs, ref_inputs = refs[ref_key]
        tab = _compare(ref_outs, outs)
        mine["bits"][label] = tab
        mine["bits_reference"][label] = ref_label
        if det:  # every det step: the A/A repeat (run to run) and the other arms (overlap and form invariance)
            repeated = set(inputs) == set(ROUTE_INPUTS) == set(ref_inputs) and all(
                _same_bits(ref_inputs[name], inputs[name]) for name in inputs
            )
            _det_verdict(label, ref_label, tab, repeated, mine)
        del outs
    refs.clear()
    # the non-deterministic module: recorded only (no output carries a bit constraint; the judges below are the
    # accuracy verdict); a key that differs from sync but repeats in the A/A pair is noted as a schedule effect.  The
    # det module's steps have their verdicts above.  A head-split arm's step is compared with its own first step only
    # (its A/A repeat): a difference is noted as run to run
    aa = mine["bits"].get("sync#1", {})
    for key, tab in mine["bits"].items():
        if key in mine["det_run_to_run"]:
            continue
        heads_ref = mine["bits_reference"][key] if key.split("#")[0] in HEADS_ARMS else None
        for k, v in tab.items():
            if v["bitwise"] or k in NONDET_KEYS:
                continue
            if heads_ref is not None:
                mine["notes"].append(f"check {key}: {k} differs from {heads_ref} (its A/A repeat: run to run)")
            elif key == "sync#1":
                mine["notes"].append(f"A/A differs in {k} (run to run, not a schedule effect)")
            elif aa.get(k, {}).get("bitwise", False):
                mine["notes"].append(f"check {key}: {k} differs from sync but is bitwise in the A/A repeat")
            else:
                mine["notes"].append(f"check {key}: {k} differs from sync (also in the A/A repeat)")
    judges: dict[str, Any] = {}
    for arm in JUDGED_ARMS:
        fwd = route_fwd.pop(arm, None)
        if fwd is not None:
            judges.update(row.judge(arm, fwd, row.positions, row.emulated, dq=True))
            judges[f"{arm}_dkv"] = row.judge_dkv(fwd, row.positions, row.emulated)
        del fwd
    for arm in [a for a in arms if a in row.sota]:
        outs, fwd = row.check_step(arm)
        bad = _finite(outs)
        if bad:
            mine["nonfinite"][arm] = bad
            mine["fails"].append(f"check {arm}: non-finite {bad}")
        del outs
        judges.update(row.judge(arm, fwd, row.sota_positions, False))
    torch.cuda.empty_cache()
    mine["judge_parts"] = judges
    every = rt.gather(mine)
    if rt.rank != 0:
        return {}
    report: dict[str, Any] = {
        "mode": rt.args.mode,
        "rank0_bits": every[0]["bits"],
        "bits_reference": every[0]["bits_reference"],
        "nonbitwise_per_rank": {
            key: [sum(1 for v in e["bits"].get(key, {}).values() if not v["bitwise"]) for e in every]
            for key in every[0]["bits"]
        },
        "det_run_to_run": {r: e["det_run_to_run"] for r, e in enumerate(every) if e["det_run_to_run"]},
        "det_warnings": {r: e["det_warnings"] for r, e in enumerate(every) if any(e["det_warnings"].values())},
        "nonfinite": {r: e["nonfinite"] for r, e in enumerate(every) if e["nonfinite"]},
        "order": {r: e["order"] for r, e in enumerate(every) if e["order"] and not e["order"]["ok"]},
        "order_ok": all(e["order"] is None or e["order"]["ok"] for e in every),
        "notes": sorted({n for e in every for n in e["notes"]}),
        "fails": [f"rank {r}: {f}" for r, e in enumerate(every) for f in e["fails"]],
        "judge": {arm: _judge_verdict([e["judge_parts"][arm] for e in every]) for arm in every[0]["judge_parts"]},
        "judge_rows_per_rank": min(rt.args.check_rows, row.T),
        "bits_compared": list(BITS_COMPARED),
        "nondet_keys": list(NONDET_KEYS),
        "det_route_keys": list(DET_ROUTE_KEYS),
    }
    if any("order_kcp_heads" in e for e in every):  # kcp_heads's debug_order report, in the same verdict
        heads_order = [e.get("order_kcp_heads") for e in every]
        report["order_kcp_heads"] = {r: o for r, o in enumerate(heads_order) if o and not o["ok"]}
        report["order_ok"] = report["order_ok"] and all(o is None or o["ok"] for o in heads_order)
    for judged in (f"{arm}{part}" for arm in JUDGED_ARMS for part in ("", "_dq", "_dkv")):
        for name, verdict in report["judge"].get(judged, {}).items():
            if not verdict["meets_tier"]:
                report["fails"].append(f"judge {judged}: {name} misses the BF16 naive tier")
    return report


# ----------------------------------------------------------------------------------------------------------------
# Timing and aggregation


def _arm_info(arm: str, row: RowRunner) -> dict[str, Any]:
    if arm in row.sota:
        return dict(row.sota[arm].info)
    order, overlap, form = CAKE_ARMS[arm]
    ctx = row.arm_ctx(arm)
    info = {
        "module": row.arm_route(arm).facade,
        "order": order,
        "overlap": overlap,
        "form": form,
        "dkv_reduce": ctx.dkv_reduce,
        "attn_forward": row.rt.args.attn_forward,
        "collectives": "none: no-op Works (diagnostic lower bound)" if arm == "nocomm" else "engine (NCCL)",
    }
    if arm in HEADS_ARMS:  # the head split: all-to-alls, no dK / dV reduction (dkv_reduce None)
        info.update(
            split=ctx.split,
            kv_backward=ctx.kv_backward,
            heads_per_rank=ctx.heads_local,
            head_groups=ctx.head_groups,
        )
    return info


def _setup_sota(row: RowRunner, unsupported: dict[str, str]) -> list[str]:
    """Build every requested non-Cake arm and run one step and one checkpointed step of each; an arm that fails on
    every rank is unsupported (its ``ckpt`` alone may be), on some ranks only the run aborts."""
    rt, ready = row.rt, []
    for name in rt.args.sota:
        if row.emulated:
            unsupported[name] = "unsupported: emulation is a plan override of the Cake route"
            continue
        err = None
        try:
            row.sota[name] = SotaAttention(name, row, rt.sota_groups)
        except Exception as exc:  # noqa: BLE001 -- before any collective of the arm
            err = f"unsupported: {type(exc).__name__}: {exc}"[:600]
        errors = rt.gather(err)
        if any(errors):
            unsupported[name] = next(e for e in errors if e)
            row.sota.pop(name, None)
            continue
        for ckpt in (False, True):
            if ckpt and "ckpt" not in rt.args.ops:
                break
            what = f"{name}{' ckpt' if ckpt else ''}"
            # enqueue, agree (host only), then wait: a rank never blocks on a collective a failed peer skipped
            for phase in ("enqueue", "wait"):
                err = None
                try:
                    if phase == "enqueue":
                        row.zero_grads()
                        with row.arm_context(name), torch.cuda.stream(rt.comp):
                            st = row.forward(name, ckpt)
                            row.backward(name, st)
                            del st
                    else:
                        torch.cuda.synchronize(rt.device)
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"
                errors = rt.gather(err)
                if any(errors):
                    break
            if any(errors) and not all(errors):
                rt.abort(f"{what} setup failed on some ranks only: {next(e for e in errors if e)}")
            if all(errors):
                if ckpt:
                    row.ckpt_unsupported[name] = f"unsupported under checkpoint: {errors[0][:500]}"
                else:
                    unsupported[name] = f"unsupported: {errors[0][:600]}"
                    row.sota.pop(name)
                    break
        if name in row.sota:
            ready.append(name)
    torch.cuda.empty_cache()
    return ready


def _alloc_counts(device: torch.device) -> tuple[int, int]:
    """The caching allocator's ``num_alloc_retries`` and ``num_device_alloc`` (cudaMalloc calls; 0 when PyTorch does
    not count them) so far on ``device``."""
    stats = torch.cuda.memory_stats(device)
    return int(stats.get("num_alloc_retries", 0)), int(stats.get("num_device_alloc", 0))


def _marks_medians(samples: list[list[tuple[str, float]]]) -> dict[str, float]:
    per: dict[str, list[float]] = {}
    for marks in samples:
        sums: dict[str, float] = {}
        for name, ms in marks:
            sums[name] = sums.get(name, 0.0) + ms
        for name, ms in sums.items():
            per.setdefault(name, []).append(ms)
    return {name: round(statistics.median(v), 4) for name, v in per.items()}


def _aggregate(every: list[dict[str, Any]], arms: list[str], last: int) -> dict[str, Any]:
    """Rank 0: per arm and op the per-round figures (median over samples of the MAX over ranks), their statistics,
    the paired ratios and the per-op medians of ranks 0 and ``W - 1``."""
    table: dict[str, Any] = {}
    for arm in arms:
        recs = [e["timing"][arm] for e in every]
        entry: dict[str, Any] = {"ms": {}, "rounds": {}}
        for kind, ops in (("step", STEP_OPS), ("ckpt", CKPT_OPS)):
            per_rank = [r.get(kind) or [] for r in recs]
            n_rounds = min(len(x) for x in per_rank)
            for op in ops:
                figures = []
                for rd in range(n_rounds):
                    n = min(len(x[rd]) for x in per_rank)
                    if n:
                        figures.append(statistics.median(max(x[rd][s][op] for x in per_rank) for s in range(n)))
                if figures:
                    entry["rounds"][op] = figures
                    entry["ms"][op] = _stats(figures)
        steps = [[s["step"] for rd in (r.get("step") or []) for s in rd] for r in recs]
        entry["step_median_by_rank"] = [round(statistics.median(x), 3) if x else None for x in steps]
        hosts = [[s["host_ms"] for rd in (r.get("step") or []) for s in rd] for r in recs]
        entry["host_ms_max_over_ranks"] = max((statistics.median(x) for x in hosts if x), default=None)
        for rank in sorted({0, last}):
            marks = [s["marks"] for rd in (recs[rank].get("step") or []) for s in rd if s.get("marks")]
            entry[f"ops_rank{rank}"] = _marks_medians(marks)
        table[arm] = entry
    if "kcp_explicit" in table:  # no autograd form: 2 forwards + 1 backward per round
        e = table["kcp_explicit"]
        if "fwd" in e["rounds"] and "bwd" in e["rounds"]:
            e["rounds"]["ckpt_derived"] = [2 * f + b for f, b in zip(e["rounds"]["fwd"], e["rounds"]["bwd"])]
            e["ms"]["ckpt_derived"] = _stats(e["rounds"]["ckpt_derived"])
    sync = table.get("sync", {}).get("rounds", {})
    naive = table.get("async_naive", {}).get("rounds", {})
    for entry in table.values():
        vs_sync, vs_min = {}, {}
        for op, figures in entry["rounds"].items():
            base_op = "ckpt" if op == "ckpt_derived" else op
            if base_op in sync:
                n = min(len(figures), len(sync[base_op]))
                vs_sync[op] = _stats([figures[i] / sync[base_op][i] for i in range(n)])
                if base_op in naive:
                    n = min(n, len(naive[base_op]))
                    vs_min[op] = _stats([figures[i] / min(sync[base_op][i], naive[base_op][i]) for i in range(n)])
        entry["paired_vs_sync"] = vs_sync
        entry["paired_vs_min_sync_async_naive"] = vs_min
    found = {"arms": table, "speedup_baseline_over_kcp": _speedups(table, "kcp")}
    if "kcp_heads" in table:
        found["speedup_baseline_over_kcp_heads"] = _speedups(table, "kcp_heads")
    return found


def _speedups(table: dict[str, Any], arm: str) -> dict[str, dict[str, float]]:
    """Per other arm (``"<base>/<arm>"``) and op: its median over ``arm``'s (above 1: ``arm`` faster)."""
    ref = table.get(arm, {}).get("ms", {})
    speedups: dict[str, Any] = {}
    for base in [a for a in table if a != arm]:
        ms = table[base]["ms"]
        speedups[f"{base}/{arm}"] = {
            op: ms[op]["median"] / ref[op]["median"] for op in OPS if op in ms and op in ref and ref[op]["median"] > 0
        }
    return speedups


def _fmt(s: Optional[dict[str, float]], digits: int = 2) -> str:
    if not s or not s.get("n"):
        return "-"
    return f"{s['median']:.{digits}f} [{s['min']:.{digits}f}, {s['max']:.{digits}f}]"


def _summary_lines(row: dict[str, Any], world: int) -> list[str]:
    c = row["config"]
    head = (
        f"=== {c['id']}  {row['plan'].get('module')}  W={world} nodes={row['nodes']}"
        + (
            f" emulating rank {c['emulate_world'] - 1} of {c['emulate_world']}"
            f" (rows sent {row['plan']['rows_sent_per_rank']})"
            if row.get("emulated")
            else ""
        )
        + (
            f"  P={row['plan']['pieces']} (piece rows {row['plan']['piece_rows']})"
            if row["plan"]["pieces"] is not None
            else "  no keys-split context"
        )
    )
    lines = [head]
    for arm, reason in row.get("unsupported", {}).items():
        lines.append(f"  {arm}: {reason.splitlines()[0][:300]}")
    for arm, info in row.get("arms", {}).items():
        if arm in TE_COMM:
            selected = info.get("backend_selected")
            lines.append(
                f"  {arm}: Transformer Engine {info['version']} cp_comm_type {info['cp_comm_type']}, {info['backend']}"
                + (f" (flash-attn-4 {info['flash_attn_4']})" if "flash_attn_4" in info else "")
                + "; selected: "
                + (", ".join(f"{k} {v}" for k, v in selected.items()) if selected else "not found")
            )
    table = row.get("timing", {}).get("arms", {})
    if table:
        lines.append(
            "  arm            step ms med [min, max]        fwd       bwd      ckpt       "
            "/sync paired med [min, max]  /min(sync,async_naive) paired"
        )
        for arm, e in table.items():
            ms = e["ms"]
            ckpt = ms.get("ckpt") or ms.get("ckpt_derived")
            mark = "*" if "ckpt" not in ms and ckpt else ""
            lines.append(
                f"  {arm:14s} {_fmt(ms.get('step')):28s} {ms.get('fwd', {}).get('median', float('nan')):9.2f} "
                f"{ms.get('bwd', {}).get('median', float('nan')):9.2f} "
                f"{(ckpt or {}).get('median', float('nan')):9.2f}{mark:1s} "
                f"{_fmt(e['paired_vs_sync'].get('step'), 4):28s} "
                f"{_fmt(e['paired_vs_min_sync_async_naive'].get('step'), 4)}"
            )
        lines.append("  (* ckpt derived as 2 fwd + bwd; step = MAX over ranks per sample; paired = same-round ratio)")
        for arm, e in table.items():
            paired = e["paired_vs_sync"]
            if arm != "sync" and paired:
                lines.append(f"  paired /sync {arm}: " + " ".join(f"{op} {_fmt(s, 4)}" for op, s in paired.items()))
        for base, ops in row["timing"]["speedup_baseline_over_kcp"].items():
            lines.append(f"  speedup {base}: " + " ".join(f"{op} {v:.4f}" for op, v in ops.items()))
        for base, ops in row["timing"].get("speedup_baseline_over_kcp_heads", {}).items():
            lines.append(f"  speedup {base}: " + " ".join(f"{op} {v:.4f}" for op, v in ops.items()))
        last = world - 1
        for arm in [a for a in ("kcp", "kcp_explicit", "sync", "kcp_det", *HEADS_ARMS) if a in table]:
            for rank in sorted({last, 0}, reverse=True):
                ops = table[arm].get(f"ops_rank{rank}", {})
                if ops:
                    lines.append(f"  ops {arm} r{rank}: " + " ".join(f"{k}={v:.3f}" for k, v in ops.items()))
        ops = table.get("sync", {}).get(f"ops_rank{last}", {})
        if ops:
            fwd = ops.get("attn_diag", 0.0) + sum(v for k, v in ops.items() if k.startswith("attn_piece"))
            lines.append(
                f"  non-Cake forward calls (sync, rank {last}): {fwd:.3f} ms; Cake merge {ops.get('merge', 0.0):.3f} ms"
            )
    check = row.get("check")
    if check:
        nb = {k: v for k, v in check["nonbitwise_per_rank"].items()}
        lines.append(
            f"  check: fails {len(check['fails'])}; non-bitwise entries per rank (incl. nondet keys): "
            + "; ".join(f"{k} max {max(v)}" for k, v in nb.items())
            + f"; order {'ok' if check['order_ok'] else 'LATE NODES'}; non-finite {len(check['nonfinite'])} ranks"
        )
        pairs: dict[str, list[dict[str, Any]]] = {}
        for by_label in check.get("det_run_to_run", {}).values():
            for label, v in by_label.items():
                pairs.setdefault(label, []).append(v)
        for label, found in pairs.items():
            repeated = [v for v in found if v["route_inputs_repeated"] and v["attn_forward_repeated"]]
            differ = sum(1 for v in repeated if v["route_differs"])
            lines.append(
                f"  det bits {label} vs {found[0]['vs']}: "
                f"inputs, out / lse repeat on {len(repeated)}/{len(found)} ranks; "
                f"route outputs differ on {differ} of those (a difference fails)"
            )
        if check.get("det_warnings"):
            ranks = sorted(check["det_warnings"])
            lines.append(
                f"  warnings under the deterministic mode on {len(ranks)} ranks (first {ranks[0]}; see the JSON)"
            )
        for arm, j in check["judge"].items():
            lines.append(
                f"  judge {arm}: "
                + "; ".join(
                    f"{name} L2 {v['l2_route']:.3e}/{v['l2_naive']:.3e} ({v['l2_ratio']:.3f}) "
                    f"max {v['max_route']:.3e}/{v['max_naive']:.3e} ({v['max_ratio']:.3f}) "
                    f"{'meets' if v['meets_tier'] else 'MISSES'} the BF16 tier"
                    for name, v in j.items()
                )
            )
        for f in check["fails"][:10]:
            lines.append(f"  FAIL {f[:300]}")
    return lines


def run_row(cfg: dict[str, Any], rt: Runtime) -> tuple[dict[str, Any], int]:
    """One row on every rank; rank 0 gets the full record.  Returns ``(record, fails)``."""
    args = rt.args
    record: dict[str, Any] = {"config": cfg, "unsupported": {}}
    holder: dict[str, Any] = {}
    err = None
    try:  # local only: no collective before the agreement below
        holder["row"] = RowRunner(cfg, rt)
    except (Unsupported, ValueError) as exc:  # the row's geometry or options
        err = f"{type(exc).__name__}: {exc}"[:800]
    except Exception as exc:  # noqa: BLE001 -- agreed, then fatal
        err = f"error: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
    errors = rt.gather(err)
    if any(errors):
        first = next(e for e in errors if e)
        if not all(errors) or any(e.startswith("error: ") for e in errors):
            rt.abort(f"row {cfg['id']} setup failed: {first}")
        record["skipped"] = errors[0]
        return record, 0
    row = holder.pop("row")
    plan = row.plan()
    record.update(emulated=row.emulated, rows_sent_per_rank=row.R)
    record["unsupported"].update(row.unsupported)
    arms = [a for a in args.arms if a not in row.unsupported]
    arms += _setup_sota(row, record["unsupported"])
    record["arms"] = {a: _arm_info(a, row) for a in arms}
    fails = 0
    if args.check:
        _log(f"row {cfg['id']}: check", rt.rank)
        record["check"] = run_check(row, arms)
        fails += len(record["check"].get("fails", []))
    want_ckpt = "ckpt" in args.ops
    ckpt_arms = {
        a
        for a in arms
        if want_ckpt and CAKE_ARMS.get(a, ("", "", "autograd"))[2] == "autograd" and not row.ckpt_unsupported.get(a)
    }
    timing: dict[str, Any] = {a: {"step": [], "ckpt": []} for a in arms}
    peak: dict[str, float] = {}
    _log(f"row {cfg['id']}: warm-up", rt.rank)
    for _ in range(args.warmup):
        for a in arms:
            torch.cuda.reset_peak_memory_stats(rt.device)
            row.sample(a, False)
            if a in ckpt_arms:
                row.sample(a, True)
            peak[a] = max(peak.get(a, 0.0), torch.cuda.max_memory_allocated(rt.device) / 1e9)
    alloc: dict[str, list[int]] = {a: [0, 0] for a in arms}
    for rd in range(args.rounds):
        order = arms[rd % len(arms) :] + arms[: rd % len(arms)]
        if rd % 2:
            order.reverse()
        for a in order:
            before = _alloc_counts(rt.device)
            timing[a]["step"].append([row.sample(a, False) for _ in range(args.samples)])
            if a in ckpt_arms:
                timing[a]["ckpt"].append([row.sample(a, True) for _ in range(args.samples)])
            alloc[a] = [n + now - was for n, now, was in zip(alloc[a], _alloc_counts(rt.device), before, strict=True)]
        if rt.rank == 0:
            _log(f"row {cfg['id']}: round {rd + 1}/{args.rounds}", rt.rank)
    keep_marks = rt.rank in (0, rt.last)
    if not keep_marks:
        for a in arms:
            for rd in timing[a]["step"]:
                for s in rd:
                    s.pop("marks", None)
    mine = {
        "timing": timing,
        "peak_gb": peak,
        "alloc": alloc,
        "plan": plan if rt.rank in (0, rt.last) else None,
        "host": HOST,
    }
    every = rt.gather(mine)
    ckpt_reasons = dict(row.ckpt_unsupported)
    del row
    torch.cuda.empty_cache()
    if rt.rank != 0:
        return {}, fails
    record["plan"] = every[0]["plan"]
    record["plan_last_rank"] = every[rt.last]["plan"]
    record["nodes"] = len({e["host"] for e in every})
    record["peak_gb_max_over_ranks"] = {a: max(e["peak_gb"].get(a, 0.0) for e in every) for a in arms}
    # the caching allocator's retries (frees and cudaMalloc again after a failed allocation) and cudaMalloc calls in
    # the timed rounds, per arm: a cost no CUDA event attributes to a kernel
    record["alloc_retries_and_device_allocs_max_over_ranks"] = {
        a: [max(e["alloc"][a][i] for e in every) for i in range(2)] for a in arms
    }
    record["timing"] = _aggregate(every, arms, rt.last)
    for a in arms:
        if want_ckpt and a not in ckpt_arms and a != "kcp_explicit":
            record["unsupported"][f"{a} ckpt"] = ckpt_reasons.get(a) or "not measured"
    return record, fails


# ----------------------------------------------------------------------------------------------------------------
# Main


def _rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    # with a head-split arm: per shape, layout and mask the row that measures the head-split arms (the first; they
    # ignore --pieces, --kv-backward and --dkv-reduce)
    split_heads = any(a in HEADS_ARMS for a in args.arms)
    heads_rows: dict[tuple[str, str, int], str] = {}
    for shape, layout, causal, pieces, kv_backward, dkv_reduce in itertools.product(
        args.shapes,
        args.layouts,
        args.causal,
        args.pieces,
        args.kv_backward,
        args.dkv_reduce,
    ):
        heads, _, head_dim = shape.partition("x")
        cfg = {
            "heads": int(heads),
            "head_dim": int(head_dim),
            "tokens": args.tokens,
            "layout": layout,
            "causal": bool(causal),
            "pieces": pieces,
            "kv_backward": kv_backward,
            "dkv_reduce": dkv_reduce,
            "mode": args.mode,
            "emulate_world": args.emulate_world,
            "k_dtype": args.k_dtype,
            "gate": bool(args.gate),
        }
        cfg["id"] = (
            f"H{cfg['heads']}xD{cfg['head_dim']}-T{args.tokens}-{layout}-{'causal' if causal else 'full'}"
            f"-P{pieces or 'auto'}-{kv_backward}-{dkv_reduce}"
            + (f"-emu{args.emulate_world}" if args.emulate_world else "")
            + ("-det" if args.mode == "det" else "")
        )
        if split_heads:
            cfg["heads_row"] = heads_rows.setdefault((shape, layout, causal), cfg["id"])
        rows.append(cfg)
    return rows


def _init(args: argparse.Namespace) -> tuple[int, int, torch.device]:
    rank = _env_int(("RANK", "SLURM_PROCID"), 0)
    world = _env_int(("WORLD_SIZE", "SLURM_NTASKS"), 1)
    local = _env_int(("LOCAL_RANK", "SLURM_LOCALID"), 0)
    device = torch.device("cuda", local % torch.cuda.device_count())
    torch.cuda.set_device(device)
    timeout = timedelta(minutes=args.nccl_timeout_min)
    if args.rdzv_dir:
        rdzv_id = args.rdzv_id or (
            f"{os.environ['SLURM_JOB_ID']}.{os.environ.get('SLURM_STEP_ID', 'x')}.fmha-kcp"
            if os.environ.get("SLURM_JOB_ID")
            else None
        )
        if not rdzv_id:
            raise SystemExit("--rdzv-dir needs --rdzv-id outside a Slurm job")
        store = Path(args.rdzv_dir) / f"{rdzv_id}.store"
        store.parent.mkdir(parents=True, exist_ok=True)
        init_method = f"file://{store}"
    elif os.environ.get("MASTER_ADDR"):
        init_method = "env://"
    else:
        raise SystemExit("no rendezvous: pass --rdzv-dir (shared storage) or set MASTER_ADDR / MASTER_PORT")
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world,
        device_id=device,
        timeout=timeout,
    )
    return rank, world, device


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("limitations under the License.")[-1].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["32x128"],
        help="HxD (heads x head dim), e.g. 32x128 64x64",
    )
    parser.add_argument("--tokens", type=int, default=16384, help="T, tokens per rank")
    parser.add_argument("--layouts", nargs="+", default=["contiguous"], choices=("contiguous", "zigzag"))
    parser.add_argument("--causal", type=int, nargs="+", default=[1], choices=(0, 1))
    parser.add_argument(
        "--pieces",
        type=int,
        nargs="+",
        default=[0],
        help="P per row (0: the route's default)",
    )
    parser.add_argument("--kv-backward", nargs="+", default=["keep"], choices=("keep", "regather"))
    parser.add_argument(
        "--mode",
        default="nondet",
        choices=MODES,
        help="the module of the Cake arms: nondet (kcp_det adds the det module) or det (every Cake arm)",
    )
    parser.add_argument(
        "--dkv-reduce",
        nargs="+",
        default=None,
        choices=("reduce_scatter", "all_to_all"),
        help="the mode's dK / dV reduction (default: reduce_scatter for nondet, all_to_all for det, its only one)",
    )
    parser.add_argument(
        "--rs-inflight",
        type=int,
        default=1,
        help="the context's rs_inflight (-1: None)",
    )
    parser.add_argument("--regather-depth", type=int, default=2)
    parser.add_argument(
        "--k-dtype",
        default="fp32",
        choices=("fp32", "bf16"),
        help="dtype of k given to the start",
    )
    parser.add_argument("--gate", type=int, default=1, choices=(0, 1))
    parser.add_argument(
        "--attn-forward",
        default="cudnn",
        choices=ATTN_FORWARDS,
        help="the forward of every Cake arm, none a Cake kernel: PyTorch's private cuDNN op, its private "
        "FlashAttention-2 op, or FlashAttention-4's private forward (flash_attn.cute)",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        choices=list(CAKE_ARMS),
        help="default: every Cake arm of the mode but the head-split ones (kcp_det on nondet rows only)",
    )
    parser.add_argument(
        "--sota",
        nargs="*",
        default=[],
        choices=(*SOTA_ARMS, "all"),
        help="all: every fused-backend TE arm and the torch arms (the te_fa4_* arms need a run of their own)",
    )
    parser.add_argument(
        "--te-a2a-size",
        type=int,
        default=4,
        help="ranks per all-to-all group of te_a2a_p2p (te_a2a and te_fa4_a2a: all W ranks)",
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        default=list(OPS),
        choices=OPS,
        help="fwd, bwd and step come from the same samples (always run); ckpt adds the checkpointed samples",
    )
    parser.add_argument(
        "--emulate-world",
        type=int,
        default=0,
        help="E: play rank E-1 of E (contiguous causal)",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--samples", type=int, default=1, help="samples per arm and round")
    parser.add_argument("--delay-ms", type=float, default=10.0)
    parser.add_argument("--check", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--check-rows",
        type=int,
        default=64,
        help="sampled rows per rank of the judges (query rows: forward and dq; key rows: dk / dv)",
    )
    parser.add_argument("--seed", type=int, default=26312)
    parser.add_argument("--ew", default="compile", choices=("compile", "eager"), help="elementwise ops")
    parser.add_argument("--rdzv-dir", default="", help="file:// rendezvous directory on shared storage")
    parser.add_argument(
        "--rdzv-id",
        default="",
        help="rendezvous file name (default: Slurm job and step ids)",
    )
    parser.add_argument("--nccl-timeout-min", type=float, default=20.0)
    parser.add_argument(
        "--timeout-min",
        type=float,
        default=240.0,
        help="dump the stacks and exit after this",
    )
    parser.add_argument("--out", required=True, help="rank 0 writes the JSON and the SUMMARY here")
    parser.add_argument(
        "--tag",
        default="",
        help="file tag (default: Slurm job.step, else the UTC time)",
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.samples < 1 or args.warmup < 0:
        parser.error("--rounds and --samples must be at least 1, --warmup at least 0")
    if args.dkv_reduce is None:
        args.dkv_reduce = [DEFAULT_REDUCE[args.mode]]
    if args.mode == "det" and "reduce_scatter" in args.dkv_reduce:
        parser.error(
            "--mode det reduces with --dkv-reduce all_to_all only (an NCCL reduce-scatter sum has no fixed order); "
            "the reduce-scatter is --mode nondet's"
        )
    if args.arms is None:
        args.arms = [a for a in CAKE_ARMS if a not in HEADS_ARMS and (args.mode == "nondet" or a != "kcp_det")]
    for arm in OTHER_MODULE_ARMS:
        if args.mode == "det" and arm in args.arms:
            parser.error(f"--mode det: every Cake arm is the det module already; {arm} is an arm of --mode nondet rows")
    other_module = any(a in OTHER_MODULE_ARMS for a in args.arms)
    if args.mode == "det" or other_module:  # before CUDA starts: cuBLAS reads it when it initializes
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", DET_CUBLAS_WORKSPACE_CONFIG)
    if "all" in args.sota:
        args.sota = [a for a in args.sota if a != "all"] + list(SOTA_ALL)
    args.sota = list(dict.fromkeys(args.sota))
    te_backends = {TE_BACKEND[a] for a in args.sota if a in TE_BACKEND}
    if len(te_backends) > 1:
        parser.error(
            "--sota: the fused-backend TE arms and the FlashAttention-4 ones (te_fa4_*) cannot share a process "
            "(Transformer Engine caches its attention backend selection per process); run them in separate invocations"
        )
    if te_backends:  # before Transformer Engine is imported: its backend selection reads them
        os.environ.update(TE_BACKEND_ENV[te_backends.pop()])
    if "sync" not in args.arms:
        print(
            "note: without the sync arm there are no paired ratios and no A/A check",
            file=sys.stderr,
        )
    faulthandler.enable()
    faulthandler.dump_traceback_later(args.timeout_min * 60, exit=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rank, world, device = _init(args)
    if 0 < args.emulate_world <= world:
        raise SystemExit(f"--emulate-world {args.emulate_world} must exceed the world size {world}")
    rt = Runtime(args, rank, world, device)
    hosts = rt.gather(HOST)
    tag = args.tag or (
        f"{os.environ['SLURM_JOB_ID']}.{os.environ.get('SLURM_STEP_ID', 'x')}"
        if os.environ.get("SLURM_JOB_ID")
        else time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    )
    if rank == 0:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        rt.paths = (
            out / f"bench_cake_fmha_kcp.{tag}.json",
            out / f"bench_cake_fmha_kcp.{tag}.SUMMARY.txt",
        )
        env = _env_info(device, hosts)
        rt.doc = {
            "bench": "bench_cake_fmha_kcp",
            "tag": tag,
            "mode": args.mode,
            "modules": sorted({ROUTES[args.mode].facade} | ({ROUTES["det"].facade} if other_module else set())),
            "start": _utc(),
            "world": world,
            "env": env,
            "elementwise": {
                "requested": args.ew,
                "mode": rt.ew.mode,
                "error": rt.ew_error,
            },
            "args": vars(args),
            "protocol": {
                "ops": "fwd, bwd, step from one sample; ckpt: a separate sample under non-reentrant checkpoint",
                "timer": "CUDA events on the compute stream; GPU sleep and a 1-element all-reduce before the first",
                "statistic": "per sample MAX over ranks; per round the median of its samples; per arm the median "
                "of the rounds with [min, max]",
                "order": "arms rotated by one each round, reversed every other round",
                "paired": "per-round ratio of an arm's figure to sync's and to min(sync, async_naive)",
                "speedup": "baseline median / kcp median (above 1: kcp faster)",
                "forward": f"attn_forward {args.attn_forward} (not a Cake kernel); cuDNN "
                f"{torch.backends.cudnn.version()}"
                + (f"; flash-attn-4 {_version('flash-attn-4')}" if args.attn_forward == "fa4" else ""),
                "deterministic": "timed samples with torch's deterministic mode off; det arms' check steps under "
                "use_deterministic_algorithms(True, warn_only=True); CUBLAS_WORKSPACE_CONFIG "
                f"{os.environ.get('CUBLAS_WORKSPACE_CONFIG')} for every arm of the run",
            },
            "rows": [],
            "fails": [],
        }
        if "kcp_heads" in args.arms:
            rt.doc["protocol"]["speedup_heads"] = "baseline median / kcp_heads median (above 1: kcp_heads faster)"
        rt.summary = [
            f"bench_cake_fmha_kcp {tag} {_utc()} mode {args.mode}  W={world} nodes={len(set(hosts))} "
            f"gpu={env['gpu']} ({env['arch']}) "
            f"torch {env['torch']} cuda {env['cuda']} cudnn {env['cudnn']} nccl {env['nccl']} "
            f"fmha {env['packages'].get('cake-pplx-fmha')} head {env['git_head']} elementwise {rt.ew.mode}",
        ]
        rt.write()
        _log(
            f"env {json.dumps({k: env[k] for k in ('gpu', 'torch', 'cuda', 'cudnn', 'nccl')})}",
            rank,
        )
    total_fails = 0
    for cfg in _rows(args):
        if rank == 0:
            _log(f"row {cfg['id']}", rank)
        record, fails = run_row(cfg, rt)
        total_fails += fails
        if rank == 0:
            rt.doc["rows"].append(record)
            if "skipped" in record:
                rt.summary.append(f"=== {cfg['id']}  skipped: {record['skipped']}")
            else:
                rt.summary += _summary_lines(record, world)
                if record.get("check"):
                    rt.doc["fails"] += [f"{cfg['id']}: {f}" for f in record["check"]["fails"]]
            rt.write()
    rt.hbar()
    if rank == 0:
        rt.doc["end"] = _utc()
        rt.summary.append(f"fails {len(rt.doc['fails'])}")
        rt.write()
        print("\n".join(rt.summary), flush=True)
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()
    return 1 if total_fails else 0


if __name__ == "__main__":
    sys.exit(main())
