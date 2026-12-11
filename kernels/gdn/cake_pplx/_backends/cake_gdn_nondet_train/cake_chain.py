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

Host plan and autograd chain of the non-deterministic GDN chunked training
(head dimension 128, chunk 64): the chunk and segment tables, the scan
configuration and segment planner, the workspace pool, the forward and backward
launch order, the adjoint-scan and finalize selection and the autograd wrapper
:func:`cake_gdn_nondet` with FLA's ``chunk_gated_delta_rule`` signature (no
context parallelism).

The forward runs the prep (``prep_tma``, the q / k tiles staged by TMA and one
CTA per (chunk, key head), unless its dispatch rule :func:`use_prep_tma` keeps
the plain prep; both give the same bits), the tcgen05 WY stage
(:func:`wy_stage`: ``wy_tc2``, five CTAs per SM, on the architectures of
``WY_TC2_ARCHS``, else ``wy_tc``; the same bits) and the fused tcgen05 scan
and output (``fwd_ho``; a split plan first runs the pre-scan and the stitch
for the segment start states; on the architectures of ``FWD_HO_VH2_ARCHS`` a
scan of one launch whose CTAs fill at most half of the SMs runs as
``fwd_ho_vh2``, two CTAs per segment and value head, one value half each,
:func:`fwd_ho_vh2_engaged`, where the record is the split program,
:func:`fwd_ho_vh2_splits`; the same bits).  On the architectures of
``FWD_A_ARCHS`` a host-built table whose forward segment table is serial
runs two launches instead (:func:`fwd_a_route`): the WY A
producer ``wy_a`` (A by tcgen05 and TF32x3 merges beside the prep's bits) and
the fused scan and output on its A, qn and kn, ``fwd_ho_a``, which writes the
tape's h / v_new / w only when the call keeps a tape; the backward reads that
tape unchanged.  On the architectures of ``FWD_SPLIT_ARCHS`` a host-built table
whose forward segment table splits a sequence runs the one-wave split forward
on the host plan's piece table (:func:`fwd_split_route`): ``wy_a``, ``wy_tc2``
on its A (w and u), then the first pieces of the split sequences
(``fwd_fused``, their end states into the stitch's segment state) beside the
middle pieces' affine maps (``fwd_summary``, side stream), the stitch, and
the other pieces from the stitched start states (``fwd_fused``).  The backward runs ``dv_local`` and
the register scan of the adjoint state (with the pre-scan and the stitch on a
split plan), or on a serial plan the tcgen05 adjoint scan with ``dv_local``
fused (``dhu_tc2``) when its selection rule (:func:`dhu_tc_pricing`) prices it
at most ``DHU_TC_GAIN`` of the register path; a split plan at ``SDT_CONFIG``
on a host-built table runs its pass 2 on ``dhu_tc2`` from the stitched segment
states when its rule (:func:`sdt_pricing`) prices that pass 2 below the
register one, and then launches no ``dv_local``: its pre-scan
(``dhu_pre_dvl_r64k1``) computes the ``dv_local`` tiles of the chunks it scans.
On the architectures of ``DVL32_ARCHS`` the tcgen05 adjoint scan adds the
FP32 ``dv_local`` values to ``dv2`` (``dhu_tc2_dvl32``: one rounding of ``dv2``
instead of two, :func:`dhu_tc2_stage`); on those of ``PRE_DVL32_ARCHS`` the
split pre-scan does too (``dhu_pre_dvl32_r64k1``, :func:`sdt_prescan`).  Then the tail :func:`tail_form`
dispatches: for a value-head group of two or three the cluster tail of
``CLUSTER_TAILS``, whose CTAs exchange the group's FP32 ``dq`` / ``dk``
partials over distributed shared memory and round ``dq`` / ``dk`` to BF16 once
(``tail_g2_f32x`` / ``tail_g3_f32x``: the deterministic package's cluster
kernels ``tail_g2`` / ``tail_g3`` with FP32 partials; they write ``dq``,
``dk`` and ``dv`` through token-row strides, so a call on the head views of one
packed row writes one packed gradient row, :class:`CakeGDNNondetPackedFunction`);
for other groups the package's tail, one tcgen05 kernel per (chunk, value head)
whose value heads write their FP32 ``dq`` / ``dk`` partials to a workspace slot
each, the last arriving CTA of a (chunk, key head) summing the slots in
value-head order, running the finalize and rounding ``dq`` / ``dk`` to BF16
once (:func:`tail_segments` bounds the workspace), at every size.  The
deterministic package's ``dqkwg``, WY pullback and finalize ("unfused"), which
round each value head's partials before their sum, run only when pinned.
Every launch is fixed-order.  A host-built table lists the sequences longest first
(:func:`lpt_sequence_order`; every chunk keeps its token offset, the state rows
are gathered into that order and the final state and its gradient scattered
back) and ``fwd_ho`` walks the forward segments longest first
(:func:`lpt_walk`): each CTA computes what it computes in the caller's order.
Where a serial scan leaves its last round partly idle, a host-built table runs
it as two contiguous sequence groups (:func:`sequence_groups`), one on a
high-priority side stream forked from the caller's stream and joined back
before the stage returns: the forward's ``wy_tc`` and ``fwd_ho`` of the partial
group overlap the full rounds of the other, and the adjoint ``dhu_tc2`` of the
partial group overlaps the fused tail of the other (:func:`adjoint_r_form`:
beside a value-head group of two's tail, and beside a group of three's cluster
tail on the architectures of ``TWO_STREAM_SERIAL_G3_ARCHS``).  Where the serial
adjoint scan is one round that fills most of the device and its sequences end
at different steps, a device of ``ONE_ROUND_TAIL_DEVICES`` forks before the
walks: the shortest sequences walk on the side stream and run their cluster
tail on the SMs that the longer walks leave (:func:`one_round_split`).  On an
architecture of ``SPLIT_R_FORM`` the ``dhu_tc2`` pass 2 of a split adjoint plan
beside a group of three's cluster tail runs the same way over its segments
(:func:`split_r_form`).  On an architecture of ``ADJOINT_SPLIT_ARCHS`` the
adjoint walk of a host-built table is either the serial table or the exact
one-wave split (:func:`bwd_piece_table`, :func:`adjoint_split_pricing`, both
priced at their full cost): the last piece of every sequence walks from
``dht`` (``dhu_tc2_dvl32_modes``) beside the affine maps of every piece but the
first (``dhu_tc2_dvl32_gm`` under its warm-up bound, the register pre-scan's:
a piece whose gates decay below the bound keeps only the chunks before it and
copies ``B``), the stitch composing every other piece's end adjoint and their
walks, all on a side stream (or every launch on the caller's stream where the
host's fork and join would cost more than the overlap buys, or with
``streams=1``).  Where :func:`adjoint_split_pricing` puts wave 1 on the
caller's stream (``one_stream``; ``streams=1`` does not enter this rule) and
the pieces do not fit one wave, a device of ``ONE_WAVE_TABLE_DEVICES`` takes
the longer pieces of :func:`bwd_one_wave_table`, at which every piece of every
value head fits one wave, where they price no higher, and walks every piece
once after the summaries and the stitch.  The plan and its price do not depend
on the gates; the time of the maps does.  A backward whose final state receives
a gradient may leave this rule: where :func:`pv_dht_walk` gives it the walk
``"vtape_form"`` (a value-head group other than two at the values here),
:func:`_dht_form` gives it the deterministic package's adjoint table and form
of its layout, the serial table or a pre-scan's split table, whose pre-scan or
segment maps stop at the warm-up bound.

Every launch is a record of :mod:`.cake_jit` selected by its stage and the
device's architecture (:func:`.cake_backend.launch_stage`); the stages a plan
may use are the ones the registry delivers for that architecture.  The
planner's per-configuration facts (the register scans' shared-memory figure,
the chunks one pre-scan CTA covers) are the records' ``scan`` constants; the
``dhu_tc2`` selection constants (serial plans and the split pass 2) and the
``prep_tma`` dispatch window are those
records' ``select`` tables.

Every launch is fixed-order today, so two runs of one call on one device give
the same bits; the non-deterministic contract does not promise run-to-run bits.
The results are not bitwise equal to those of the deterministic package
(``cake_pplx._backends.cake_gdn_det_train``): the tails of a value-head group of two or more sum the group's FP32
``dq`` / ``dk`` partials before one BF16 rounding, the tcgen05 adjoint adds the
FP32 ``dv_local`` to ``dv2`` before its one rounding, and the adjoint table
priced for ``dhu_tc2`` splits the sequences at other segment boundaries (a
call that walks ``PV_VTAPE_SCAN`` on the deterministic package's table and form,
:func:`_dht_form`, runs that package's walk on its table).
The plan pins that tests and tuning use are explicit keyword arguments of
:func:`cake_gdn_nondet` (``scan_config``, ``segment_chunks``,
``finalize``, ``warmup_log2``, ``dhu_scan``, ``prep``, ``lpt``, ``streams``,
``tail``);
nothing here reads an environment variable.
"""

from __future__ import annotations

import math
import threading
import warnings
import weakref
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import cache, lru_cache
from operator import is_, itemgetter
from types import CodeType, FunctionType, MappingProxyType
from typing import Any, cast

import torch

from . import cake_backend, cake_jit, cake_plan

__all__ = [
    "CHUNK",
    "FINALIZE_STAGES",
    "FULL",
    "HEAD_DIM",
    "PRESCAN_CONFIGS",
    "REG_SCAN_CONFIGS",
    "R_FORM_GROUPS",
    "TWO_STREAM_SERIAL_G3_ARCHS",
    "CLUSTER_TAILS",
    "TAIL_DEFAULT",
    "TAIL_FORMS",
    "TAIL_TILE_FLOATS",
    "TAIL_WORKSPACE_TILES",
    "ADJOINT_SPLIT_ARCHS",
    "ADJOINT_SPLIT_COSTS",
    "ADJOINT_SPLIT_DEVICE_COSTS",
    "adjoint_split_costs",
    "ADJOINT_CHAIN_STAGES",
    "CHAIN_VSPLIT",
    "AdjointSplit",
    "adjoint_split_lists",
    "adjoint_split_pricing",
    "adjoint_split_tables",
    "bwd_one_wave_table",
    "bwd_piece_table",
    "ONE_WAVE_TABLE_DEVICES",
    "CHAIN_PLAN",
    "FWD_HO_VH2_ARCHS",
    "FWD_HO_VH2_STEP",
    "FWD_A_ARCHS",
    "FWD_A_SERIAL_KEEP",
    "WY_A_MAX_GROUP",
    "SPLIT_R_FORM",
    "TC_PLAN",
    "TC_PLAN_GAIN",
    "TC_PLAN_MIN_SAVING",
    "TC_PLAN_SELECT",
    "TC_PLAN_STEP",
    "CakeGDNNondetFunction",
    "CakeGDNNondetPackedFunction",
    "DVL32_ARCHS",
    "F32X_TAILS",
    "GROUP_TAILS",
    "PACKED_ROW",
    "PRE_DVL32_ARCHS",
    "ChainOptions",
    "ChunkMeta",
    "ScanPlan",
    "SegmentTable",
    "StageSet",
    "StreamGroups",
    "adjoint_r_form",
    "build_chunk_meta",
    "build_chunk_meta_from_cu_seqlens",
    "cake_gdn_nondet",
    "cake_gdn_nondet_train_backward",
    "cake_gdn_nondet_train_forward",
    "choose_scan_plan",
    "chain_plan_pricing",
    "dhu_tc2_stage",
    "dhu_tc_pricing",
    "finalize_stage",
    "fwd_ho_vh2_engaged",
    "fwd_ho_vh2_splits",
    "fwd_a_route",
    "fwd_serial_keep_pricing",
    "host_plans",
    "lpt_sequence_order",
    "lpt_walk",
    "make_options",
    "scan_plans",
    "sdt_prescan",
    "sdt_pricing",
    "split_r_form",
    "tc_plan_pricing",
    "tc_plan_thresholds",
    "sequence_groups",
    "stage_set",
    "tail_form",
    "tail_segments",
    "two_stream_split",
    "ONE_ROUND_TAIL_DEVICES",
    "one_round_split",
    "use_prep_tma",
    "wy_stage",
]

CHUNK: int = int(cake_jit.CHUNK)
HEAD_DIM: int = int(cake_jit.HEAD_DIM)

# Register-scan configurations ``(value block, key split)`` in the planner's preference order, and the ones with a
# segment-parallel route (pre-scan + split scan for the forward, pre-scan + stitch for the adjoint).
REG_SCAN_CONFIGS: tuple[tuple[int, int], ...] = ((32, 2), (32, 1), (64, 1))
PRESCAN_CONFIGS: tuple[tuple[int, int], ...] = ((32, 2), (64, 1))
SCAN_KINDS = ("fwd_h", "dhu")
STITCH_VSPLIT = 4  # CTAs per (sequence, value head) of the stitch launch
CHAIN_VSPLIT = 8  # CTAs per (sequence, value head) of the piece chain launch

# The tag of this package's forward tape: the backward reads only a tape that carries it (the deterministic package's
# tape carries ``"mode": "det"``, so it is refused).
_TAPE_MODE = "nondet"

# Kernel parameter names of every stage in call-site order; a delivered record whose parameters are these names in
# another order is launched with the values reordered.  The stages that read v by rows (wy_tc2, wy_bwd, the tails but
# the FP32-partial cluster tails, which take v's token-row stride) take its token pitch in heads last (``v_row_heads``,
# :func:`_v_rows`).
_PREP_ARGS = ("q", "k", "g", "beta", "beta32_out", "qn", "kn", "rstd_q", "rstd_k", "g_cs", "chunk_start", "chunk_len",
              "num_heads", "num_v_heads", "normalize_qk")  # fmt: skip
# prep_tma takes q / k (dhu_tc2 qn / kn / w / do) as the tensors its binding encodes the tensor maps from
_PREP_TMA_ARGS = ("q_tma", "k_tma") + _PREP_ARGS[2:]
_WY_ARGS = ("kn", "v", "g_cs", "beta", "A_out", "w_out", "u_out", "chunk_start", "chunk_len", "num_heads",
            "num_v_heads", "recompute")  # fmt: skip
_FWD_H_ARGS = ("kn", "w", "u", "g_cs", "h0", "h_out", "v_new", "final_state", "seg_state", "chunk_start",
               "chunk_len", "seg_chunk_start", "seg_seq", "seq_chunk_start", "num_heads", "num_v_heads",
               "use_initial_state", "store_final_state")  # fmt: skip
_FWD_H_SPLIT_ARGS = _FWD_H_ARGS + ("seg_flag",)
_FWD_H_PRE_ARGS = _FWD_H_SPLIT_ARGS + ("warmup_thresh_log2",)
_STITCH_ARGS = ("seg_state", "init_state", "state_out", "seq_seg_start", "seg_flag", "num_v_heads", "use_init",
                "reverse")  # fmt: skip
# the piece chain: the stitch's arguments without ``reverse`` (the chain walks backward)
_CHAIN_ARGS = _STITCH_ARGS[:-1]
_FWD_HO_ARGS = ("qn_tma", "kn_tma", "w_tma", "u_tma", "g_cs", "h0", "seg_start", "h_tma", "v_new_tma", "v_new",
                "o_tma", "o_out", "final_state", "chunk_start", "chunk_len", "seg_chunk_start", "seg_seq",
                "seq_chunk_start", "walk", "num_heads", "num_v_heads", "use_initial_state", "store_final_state",
                "use_seg_start", "scale")  # fmt: skip
_DV_LOCAL_ARGS = ("qn", "kn", "do", "g_cs", "dv_local", "chunk_start", "chunk_len", "num_heads", "num_v_heads",
                  "scale")  # fmt: skip
_DHU_ARGS = ("qn", "kn", "w", "do", "dv_local", "g_cs", "dht", "dh_out", "dv2", "dh0", "seg_state", "chunk_start",
             "chunk_len", "seg_chunk_start", "seg_seq", "seq_chunk_start", "num_heads", "num_v_heads",
             "use_final_state_grad", "store_initial_state_grad", "scale")  # fmt: skip
_DHU_PRE_ARGS = _DHU_ARGS + ("seg_flag", "warmup_thresh_log2")
# the (64, 1) pre-scan that computes the dv_local tiles of its chunks in the CTA
_DHU_PRE_DVL_ARGS = tuple(a for a in _DHU_PRE_ARGS if a != "dv_local")
_DHU_TC2_ARGS = ("qn_tma", "kn_tma", "w_tma", "do_tma") + tuple(
    a for a in _DHU_ARGS[4:] if a != "dv_local"
)
# the dhu_tc2_dvl32 forms of the one-wave adjoint split: the scan's arguments, then the entry table (segment index and
# mode bits per CTA row)
_DHU_TC2_FORM_ARGS = (*_DHU_TC2_ARGS, "seg_index", "seg_mode")
_DHU_TC2_GM_ARGS = (*_DHU_TC2_FORM_ARGS, "warmup_thresh_log2", "seg_flag")
_DQKWG_ARGS = ("qn", "kn", "v_new", "do", "dv2", "h", "dh", "g_cs", "dq_out", "dk_out", "dw_out", "dg_out",
               "chunk_start", "chunk_len", "num_heads", "num_v_heads", "scale")  # fmt: skip
_WY_BWD_ARGS = ("kn", "v", "A", "dw", "du", "g_cs", "beta", "dk2_out", "dv_out", "dbeta_out", "dg2_out",
                "chunk_start", "chunk_len", "num_heads", "num_v_heads")  # fmt: skip
_FINALIZE_ARGS = ("qn", "kn", "rstd_q", "rstd_k", "dq_hv", "dk_hv", "dk2", "dg1", "dg2", "dq_out", "dk_out", "dg_out",
                  "chunk_start", "chunk_len", "num_heads", "num_v_heads", "normalize_qk")  # fmt: skip
_TAIL_ARGS = ("qn", "kn", "rstd_q", "rstd_k", "v_new", "do", "dv2", "h", "dh", "g_cs", "v", "A", "beta", "dq_out",
              "dk_out", "dg_out", "dv_out", "dbeta_out", "chunk_start", "chunk_len", "num_heads", "num_v_heads", "scale",
              "normalize_qk")  # fmt: skip
# the tail of any value-head group: the operands of tail_g2, then the workspace, its arrival counters and its tiles
_TAIL_WS_ARGS = (*_TAIL_ARGS[:18], "ws", "ws_count", *_TAIL_ARGS[18:], "ws_tiles")
# the cluster tails with FP32 partials: the operands of tail_g2 / tail_g3, then the token-row strides (elements) of v,
# dq, dk and dv
_TAIL_F32X_ARGS = (
    *_TAIL_ARGS,
    "v_row_stride",
    "dq_row_stride",
    "dk_row_stride",
    "dv_row_stride",
)
# the WY A producer of package v2's forward: k bound to two tensor maps (64- and 32-row boxes), then q; A, qn and kn are
# written as BF16 pairs (32-bit words)
_WY_A_ARGS = ("k_tma64", "k_tma32", "q_tma", "glog", "beta", "a_out", "rk_out", "rq_out", "gcs_out", "qn_out", "kn_out",
              "chunk_start", "chunk_len", "num_chunks", "num_heads", "num_v_heads")  # fmt: skip
# the fused scan and output on wy_a's A, qn and kn: every tape tensor bound as its tensor map and its pointer, the tape
# word last
_FWD_A_ARGS = ("qn_tma", "kn_tma", "v_tma", "a_tma", "g_cs", "beta", "h0", "seg_start", "h_tma", "h_out", "v_new_tma",
               "v_new", "o_tma", "o_out", "final_state", "w_tma", "w_out", "chunk_start", "chunk_len",
               "seg_chunk_start", "seg_seq", "seq_chunk_start", "walk", "num_heads", "num_v_heads", "use_initial_state",
               "store_final_state", "use_seg_start", "scale", "tape")  # fmt: skip
# the fused scan and output on the WY stage's w / u (both waves of the split forward): fwd_ho's arguments, the tape
# word, the stitch's segment state and flags, and ``split_out`` (a first piece's end state into the B half of seg_state)
_FWD_FUSED_ARGS = (*_FWD_HO_ARGS, "tape", "seg_state", "seg_flag", "split_out")
# the affine map [B | M] of each middle piece of the split forward
_FWD_SUMMARY_ARGS = ("kn_tma", "w_tma", "u_tma", "g_cs", "b_out", "m_out", "seg_flag", "chunk_start", "chunk_len",
                     "seg_chunk_start", "walk", "m_slot", "num_heads", "num_v_heads", "b_head", "b_row", "m_head",
                     "m_row", "m_col")  # fmt: skip
# the same map formed from wy_a's A, kn, v and beta (u and w formed in the CTA: the split forward on wy_a's A)
_FWD_SUMMARY_A_ARGS = ("kn_tma", "v_tma", "a_tma", "g_cs", "beta", "b_out", "m_out", "seg_flag", "chunk_start",
                       "chunk_len", "seg_chunk_start", "walk", "m_slot", "num_heads", "num_v_heads", "b_head", "b_row",
                       "m_head", "m_row", "m_col")  # fmt: skip
_META_ARGS = ("cu_seqlens", "chunk_start", "chunk_len", "seq_chunk_start", "fwd_seg_chunk_start", "fwd_seg_seq",
              "fwd_seq_seg_start", "bwd_seg_chunk_start", "bwd_seg_seq", "bwd_seq_seg_start", "num_seqs",
              "num_chunks_max", "total_tokens", "fwd_segment_len", "bwd_segment_len", "fwd_num_segments_max",
              "bwd_num_segments_max")  # fmt: skip
LAUNCH_ARGS: dict[str, tuple[str, ...]] = {
    "meta": _META_ARGS,
    "prep": _PREP_ARGS,
    "prep_bf16beta": _PREP_ARGS,
    "prep_tma": _PREP_TMA_ARGS,
    "prep_tma_bf16beta": _PREP_TMA_ARGS,
    "wy_tc": _WY_ARGS,
    "wy_tc2": _WY_ARGS + ("v_row_heads",),
    "wy_a": _WY_A_ARGS,
    "fwd_ho": _FWD_HO_ARGS,
    "fwd_ho_a": _FWD_A_ARGS,
    "fwd_fused": _FWD_FUSED_ARGS,
    "fwd_summary": _FWD_SUMMARY_ARGS,
    "fwd_summary_a": _FWD_SUMMARY_A_ARGS,
    "fwd_ho_vh2": _FWD_HO_ARGS,
    "stitch": _STITCH_ARGS,
    "stitch_mt": _STITCH_ARGS,
    "piece_chain": _CHAIN_ARGS,
    "dv_local": _DV_LOCAL_ARGS,
    "dhu_tc2": _DHU_TC2_ARGS,
    "dhu_tc2_dvl32": _DHU_TC2_ARGS,
    "dhu_tc2_dvl32_modes": _DHU_TC2_FORM_ARGS,
    "dhu_tc2_dvl32_gm": _DHU_TC2_GM_ARGS,
    "dqkwg": _DQKWG_ARGS,
    "wy_bwd": _WY_BWD_ARGS + ("v_row_heads",),
    "wy_bwd_bf16": _WY_BWD_ARGS + ("v_row_heads",),
    "finalize": _FINALIZE_ARGS,
    "finalize_mlp": _FINALIZE_ARGS,
    "tail_g2": _TAIL_ARGS + ("v_row_heads",),
    "tail_g2_bf16": _TAIL_ARGS + ("v_row_heads",),
    "tail_g3": _TAIL_ARGS + ("v_row_heads",),
    "tail_g3_bf16": _TAIL_ARGS + ("v_row_heads",),
    "tail_g2_f32x": _TAIL_F32X_ARGS,
    "tail_g2_f32x_bf16": _TAIL_F32X_ARGS,
    "tail_g3_f32x": _TAIL_F32X_ARGS,
    "tail_g3_f32x_bf16": _TAIL_F32X_ARGS,
    "dhu_pre_dvl_r64k1": _DHU_PRE_DVL_ARGS,
    "dhu_pre_dvl32_r64k1": _DHU_PRE_DVL_ARGS,
    "tail": _TAIL_WS_ARGS + ("v_row_heads",),
    "tail_bf16": _TAIL_WS_ARGS + ("v_row_heads",),
    **{f"fwd_h_r{vb}k{ks}": _FWD_H_ARGS for vb, ks in REG_SCAN_CONFIGS},
    **{f"fwd_h_r{vb}k{ks}_split": _FWD_H_SPLIT_ARGS for vb, ks in PRESCAN_CONFIGS},
    **{f"fwd_h_pre_r{vb}k{ks}": _FWD_H_PRE_ARGS for vb, ks in PRESCAN_CONFIGS},
    **{f"dhu_r{vb}k{ks}": _DHU_ARGS for vb, ks in REG_SCAN_CONFIGS},
    **{f"dhu_pre_r{vb}k{ks}": _DHU_PRE_ARGS for vb, ks in PRESCAN_CONFIGS},
}


def _with_after(
    args: tuple[str, ...], name: str, extra: tuple[str, ...]
) -> tuple[str, ...]:
    """``args`` with ``extra`` right after ``name``."""
    i = args.index(name) + 1
    return (*args[:i], *extra, *args[i:])


# :data:`PV_TF32`: the call sites of the programs built with ``pv_tf32=True``.  The scan reads h and
# v_new and writes the FP32 dg state terms after ``dh_out``: ``hdh32_out`` [chunks, HV, 2] (sum h * dh at the chunk's
# end adjoint, then the chunk's sum of e) and ``e_out`` [T, HV] (each token's K1 . kn term); its tails read them after
# ``dh`` in place of their BF16 sum(h dh) and K1 . kn terms (the package tail's workspace operands then follow the
# first 20 operands instead of 18).  These records serve stages of their own (the stage + ``_pv_tf32``), so every
# other record keeps its call site.
_DHU_TC2_PV_ARGS = (
    *_with_after(
        _DHU_TC2_ARGS,
        "dh_out",
        ("h", "v_new", "hdh32_out", "e_out", "k_raw", "rstd_k", "vn32"),
    ),
    "k_rows",
)
# the vn32 stage: vn32 = u - w hs^T in FP32 per (chunk, value head), grid (chunks, HV), the v_new the pv dv_lo walk's e
# term reads where the walk reads vn32 (:func:`pv_dht_walk`; ``PV_VTAPE_SCAN`` reads the tape's BF16 v_new, no vn32).
# A backward with a segmented pre-scan and that walk runs the vn32 rebuild on the caller's stream while the pre-scan and
# the stitch run on the side stream from VN32_OV_MIN_TILES (chunk, value head) tiles inside a CUDA graph capture and
# from VN32_OV_MIN_TILES_EAGER outside one (below them the rebuild runs first, on the caller's stream: the fork and
# join cost an eager call more than the overlap saves)
VN32_OV_MIN_TILES = 2048
VN32_OV_MIN_TILES_EAGER = 4096
LAUNCH_ARGS["vn32"] = ("A", "v", "beta", "w", "h", "vn32", "chunk_start", "chunk_len", "num_v_heads", "v_row_heads",
                       "round_u")  # fmt: skip
_TAIL_PV_ARGS = _with_after(_TAIL_ARGS, "dh", ("hdh32", "e32"))
_TAIL_WS_PV_ARGS = (
    *_TAIL_PV_ARGS[:20],
    "ws",
    "ws_count",
    *_TAIL_PV_ARGS[20:],
    "ws_tiles",
)
_TAIL_F32X_PV_ARGS = _with_after(_TAIL_F32X_ARGS, "dh", ("hdh32", "e32"))
LAUNCH_ARGS.update(
    {
        "dhu_tc2_dvl32_pv_tf32": _DHU_TC2_PV_ARGS,
        "tail_pv_tf32": _TAIL_WS_PV_ARGS + ("v_row_heads",),
        "tail_bf16_pv_tf32": _TAIL_WS_PV_ARGS + ("v_row_heads",),
        "tail_g2_f32x_pv_tf32": _TAIL_F32X_PV_ARGS,
        "tail_g2_f32x_bf16_pv_tf32": _TAIL_F32X_PV_ARGS,
        "tail_g3_f32x_pv_tf32": _TAIL_F32X_PV_ARGS,
        "tail_g3_f32x_bf16_pv_tf32": _TAIL_F32X_PV_ARGS,
    }
)
# The low word of dv2 (see the pv_tf32 section): every pv_tf32 scan and the one-wave split's dvlo walk
# (dhu_tc2_dvl32_modes_dvlo) also write ``dv2_lo`` [T, HV, 128] right after ``dv2`` (their FP32 dv2 minus the BF16
# word of the tape, rounded to BF16), and every pv_tf32 tail and every dvlo tail (MODES_DV_LO_TAILS) reads it right
# after ``dv2``.  The dvlo records serve stages of their own (the stage + ``_dvlo``).
LAUNCH_ARGS.update(
    {
        stage: _with_after(LAUNCH_ARGS[stage], "dv2", ("dv2_lo",))
        for stage in LAUNCH_ARGS
        if stage.endswith("_pv_tf32")
    }
)
LAUNCH_ARGS.update(
    {
        f"{stage}_dvlo": _with_after(LAUNCH_ARGS[stage], "dv2", ("dv2_lo",))
        for stage in (
            "dhu_tc2_dvl32_modes",
            "tail_g2_f32x",
            "tail_g2_f32x_bf16",
            "tail_g3_f32x",
            "tail_g3_f32x_bf16",
            "tail",
            "tail_bf16",
        )
    }
)
# the dvlo walk's seed_lo build (MODES_SEED_LO_WALK) takes the dvlo walk's arguments
LAUNCH_ARGS["dhu_tc2_dvl32_modes_dvlo_slo"] = LAUNCH_ARGS["dhu_tc2_dvl32_modes_dvlo"]
# The deterministic package's builds a backward whose final state receives a gradient may run: its pv_tf32 walk
# (:data:`PV_VTAPE_SCAN`, chosen by :func:`pv_dht_walk`), the pv_tf32 scan's arguments without vn32 (its e term reads
# the BF16 v_new of the tape), and its segment maps on two CTAs per (entry, value head)
# (:data:`ADJOINT_MAP_SPLIT_STAGE`, on the table and form of :func:`_dht_form` alone), the maps'.
LAUNCH_ARGS["dhu_tc2_dvl32_pv_tf32_vtape"] = tuple(
    a for a in LAUNCH_ARGS["dhu_tc2_dvl32_pv_tf32"] if a != "vn32"
)
LAUNCH_ARGS["dhu_tc2_dvl32_gm2"] = _DHU_TC2_GM_ARGS


# --------------------------------------------------------------------------- #
# the planner's per-configuration facts, read from the registry's scan records
# --------------------------------------------------------------------------- #
def _scan_facts() -> tuple[dict[tuple[str, int, int], int], int]:
    smem: dict[tuple[str, int, int], int] = {}
    chunks: set[int] = set()
    for name, found in cake_jit.MODULES.items():
        stage = found["stage"]
        scan = found.get("scan")
        for kind in SCAN_KINDS:
            for vb, ks in REG_SCAN_CONFIGS:
                if stage in (
                    f"{kind}_r{vb}k{ks}",
                    f"{kind}_pre_r{vb}k{ks}",
                    f"fwd_h_r{vb}k{ks}_split",
                ):
                    if scan is None or (scan.get("v_block"), scan.get("k_split")) != (
                        vb,
                        ks,
                    ):
                        raise ValueError(
                            f"record {name}: scan constants {scan} do not match stage {stage}"
                        )
        if scan is None:
            continue
        key = (stage.split("_r")[0], scan["v_block"], scan["k_split"])
        if "select_smem_bytes" in scan:
            if smem.setdefault(key, int(scan["select_smem_bytes"])) != int(
                scan["select_smem_bytes"]
            ):
                raise ValueError(f"records of {stage} disagree on select_smem_bytes")
        if "max_segment_chunks" in scan:
            chunks.add(int(scan["max_segment_chunks"]))
    missing = [
        (k, vb, ks)
        for k in SCAN_KINDS
        for vb, ks in REG_SCAN_CONFIGS
        if (k, vb, ks) not in smem
    ]
    if missing or len(chunks) != 1:
        raise ValueError(
            f"registry scan records incomplete: missing {missing}, pre-scan chunks {sorted(chunks)}"
        )
    return smem, chunks.pop()


REG_SCAN_SMEM, PRESCAN_BLOCK_THREADS = _scan_facts()


# --------------------------------------------------------------------------- #
# options (the plan pins)
# --------------------------------------------------------------------------- #
FINALIZE_MLP_GROUP = 3
FINALIZE_MLP_MIN_BLOCKS = 4
FINALIZE_STAGES = ("finalize", "finalize_mlp")
DHU_SCANS = ("reg", "tc")
PREP_FORMS = ("plain", "tma")
STREAM_COUNTS = (1, 2)
TAIL_FORMS = ("tail", "tail_g2", "tail_g3", "tail_g2_f32x", "tail_g3_f32x", "unfused")
# the cluster tails per value-head group (one launch per chunk table, clusters of the group's CTAs), and the ones that
# sum FP32 partials and take token-row strides
GROUP_TAILS: dict[str, int] = {
    "tail_g2": 2,
    "tail_g2_f32x": 2,
    "tail_g3": 3,
    "tail_g3_f32x": 3,
}
F32X_TAILS: tuple[str, ...] = ("tail_g2_f32x", "tail_g3_f32x")


@dataclass(frozen=True)
class ChainOptions:
    """The explicit plan pins of one call.

    ``scan_config`` forces the register-scan configuration ``(value block, key split)`` of both scans;
    ``segment_chunks`` forces the segment length in chunks (0: the serial scan; above the chunks one pre-scan
    CTA covers, 128, a plan that splits a sequence raises); ``finalize`` forces the finalize stage of the
    ``"unfused"`` tail; ``warmup_log2`` overrides the pre-scans' warm-up threshold; ``dhu_scan``
    forces the adjoint scan of a serial plan (``"reg"``: ``dv_local`` + the register scan, ``"tc"``: ``dhu_tc2``;
    ``None``: the selection rule) and the pass 2 of a split ``SDT_CONFIG`` plan on a host-built table (``"reg"``:
    ``dv_local`` + the register scan, ``"tc"``: ``dhu_tc2`` after the fused pre-scan; the same bits on ``dhu_tc2``, other
    bits on ``dhu_tc2_dvl32``); ``prep``
    forces the prep (``"plain"``: grid (chunks, HV); ``"tma"``: ``prep_tma``,
    grid (chunks, H), where q and k are 16-byte aligned; ``None``: the dispatch rule); ``save_state`` keeps the
    forward state of the architecture's tape level for the backward (``T_full``: ``w`` / ``h`` / ``v_new``,
    :data:`cake_plan.TAPE_LEVELS`; else they are recomputed); ``host_cache`` keeps the
    chunk tables, the selection results, the per-stream workspaces and the forward's and the backward's launch
    records (:class:`_ForwardPlan`, :class:`_BackwardPlan`) between calls; ``lpt`` dispatches the
    sequences of a host-built table longest first (the same bits; ``False``: the caller's order); ``streams`` is
    ``2`` to let a host-built table's serial scans run as two sequence groups on the caller's stream and a side stream
    where their rule (:func:`two_stream_split`) fills the last round (the same bits), ``1`` to keep every launch on
    the caller's stream; ``tail`` forces the backward tail (``None``: the rule of :func:`tail_form`): the package's
    tail ``"tail"`` and the cluster tails ``"tail_g2_f32x"`` / ``"tail_g3_f32x"`` (a value-head group of two /
    three), which sum the FP32 ``dq`` / ``dk`` partials in value-head order (the same bits), or the deterministic
    package's fixed-order tails ``"tail_g2"`` / ``"tail_g3"`` and ``"unfused"`` (``dqkwg``, the WY pullback and the
    finalize), which round each value head's ``dq`` / ``dk`` partials to BF16 before their sum (``dv``, ``dg`` and
    ``dbeta`` are the same bits in every form, except in a call with a final-state gradient: the fixed-order forms have
    no pv_tf32 twin, :func:`pv_tf32_stages`, so they keep the 0.2.8 programs and their own table where the other forms
    take the pv_tf32 programs and the walk, table and form of :func:`pv_dht_walk`).
    """

    scan_config: tuple[int, int] | None = None
    segment_chunks: int | None = None
    finalize: str | None = None
    warmup_log2: float | None = None
    save_state: bool = True
    host_cache: bool = True
    dhu_scan: str | None = None
    prep: str | None = None
    lpt: bool = True
    streams: int = 2
    tail: str | None = None

    @property
    def pins(self) -> tuple:
        return (self.segment_chunks, self.scan_config)


def make_options(
    *,
    scan_config: tuple[int, int] | None = None,
    segment_chunks: int | None = None,
    finalize: str | None = None,
    warmup_log2: float | None = None,
    save_state: bool = True,
    host_cache: bool = True,
    dhu_scan: str | None = None,
    prep: str | None = None,
    lpt: bool = True,
    streams: int = 2,
    tail: str | None = None,
) -> ChainOptions:
    """Validated :class:`ChainOptions`."""
    if scan_config is not None:
        if (
            not isinstance(scan_config, (tuple, list))
            or len(scan_config) != 2
            or not all(
                isinstance(x, int) and not isinstance(x, bool) and x > 0
                for x in scan_config
            )
        ):
            raise ValueError(
                f"scan_config must be a pair of positive ints; got {scan_config!r}"
            )
        scan_config = (int(scan_config[0]), int(scan_config[1]))
    if segment_chunks is not None:
        if (
            not isinstance(segment_chunks, int)
            or isinstance(segment_chunks, bool)
            or segment_chunks < 0
        ):
            raise ValueError(
                f"segment_chunks must be a non-negative int; got {segment_chunks!r}"
            )
    if (
        not isinstance(streams, int)
        or isinstance(streams, bool)
        or streams not in STREAM_COUNTS
    ):
        raise ValueError(f"streams must be one of {STREAM_COUNTS}; got {streams!r}")
    if finalize is not None and finalize not in FINALIZE_STAGES:
        raise ValueError(f"finalize must be one of {FINALIZE_STAGES}; got {finalize!r}")
    if warmup_log2 is not None:
        warmup_log2 = float(warmup_log2)
        if not math.isfinite(warmup_log2):
            raise ValueError(f"warmup_log2 must be finite; got {warmup_log2!r}")
    if dhu_scan is not None and dhu_scan not in DHU_SCANS:
        raise ValueError(
            f"dhu_scan must be one of {DHU_SCANS} or None; got {dhu_scan!r}"
        )
    if prep is not None and prep not in PREP_FORMS:
        raise ValueError(f"prep must be one of {PREP_FORMS} or None; got {prep!r}")
    if tail is not None and tail not in TAIL_FORMS:
        raise ValueError(f"tail must be one of {TAIL_FORMS} or None; got {tail!r}")
    return ChainOptions(
        scan_config,
        segment_chunks,
        finalize,
        warmup_log2,
        bool(save_state),
        bool(host_cache),
        dhu_scan,
        prep,
        bool(lpt),
        int(streams),
        tail,
    )


# the options of a call without plan pins (what ``make_options()`` returns), shared by such calls
_DEFAULT_OPTIONS = ChainOptions()


# --------------------------------------------------------------------------- #
# stage availability and launch
# --------------------------------------------------------------------------- #
@cache
def _available(stage: str, arch: str) -> bool:
    try:
        cake_backend.stage_record(stage, arch)
    except KeyError:
        return False
    return True


@cache
def _order(stage: str, arch: str) -> tuple[int, ...] | None:
    names = cake_backend.parameters(cake_backend.stage_record(stage, arch))
    wanted = LAUNCH_ARGS[stage]
    if names == wanted:
        return None
    if sorted(names) == sorted(wanted):
        return tuple(wanted.index(n) for n in names)
    raise ValueError(
        f"{stage}: record parameters {names} do not match the call site {wanted}"
    )


def _device_index(device) -> int:
    """The CUDA device index of ``device`` (the current device for a bare ``cuda``)."""
    index = torch.device(device).index
    return int(index) if index is not None else torch.cuda.current_device()


def _tensor_index(t) -> int:
    """``_device_index(t.device)`` from ``Tensor.get_device()``, without a ``torch.device`` object: a host or meta
    tensor (``-1``) maps to the current device too, so its launch reaches the binding's device checks."""
    index = t.get_device()
    return index if index >= 0 else torch.cuda.current_device()


# (stage, device index) -> (the architecture lookup it was resolved with, the record's parameter order of
# :func:`_order`), filled by the stage's first launch on the device, so a launch reads one entry instead of the
# device's architecture and the order cache (host time per launch counts on a Grace host); a replaced
# ``cake_backend.device_arch`` resolves it again
_LAUNCH_ORDERS: dict = {}


def _prepared(stage, gx, gy, gz, *values):
    """The launch of ``stage`` on ``(gx, gy, gz)`` resolved ahead of time, for :func:`_fire`: ``values`` in call-site
    order (the first a tensor on the device) put in the record's parameter order."""
    device_index = values[0].get_device()
    if device_index < 0:
        device_index = torch.cuda.current_device()
    key = (stage, device_index)
    found = _LAUNCH_ORDERS.get(key)
    arch_of = cake_backend.device_arch
    if found is None or found[0] is not arch_of:
        found = _LAUNCH_ORDERS[key] = (arch_of, _order(stage, arch_of(device_index)))
    order = found[1]
    if order is not None:
        values = tuple([values[i] for i in order])
    return stage, (gx, gy, gz), values, device_index


def _fire(launch) -> None:
    """Run one launch of :func:`_prepared`."""
    stage, grid, values, device_index = launch
    cake_backend.launch_stage(stage, grid, values, device_index=device_index)


def _launch(stage, gx, gy, gz, *values):
    """Launch ``stage`` on ``(gx, gy, gz)``; ``values`` in call-site order, the first a tensor on the device."""
    _fire(_prepared(stage, gx, gy, gz, *values))


# --------------------------------------------------------------------------- #
# chunk table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ScanPlan:
    config: tuple[int, int]
    segment_len: int


@dataclass(frozen=True)
class SegmentTable:
    seg_chunk_start: torch.Tensor
    seg_seq: torch.Tensor
    seq_seg_start: torch.Tensor
    num_segments: int
    segment_len: int
    scan_config: tuple[int, int]
    # fwd_ho's segment order (CTA group b runs walk[b]); None: the identity
    walk: torch.Tensor | None = None
    # the entry table of the segment maps (:func:`split_map_stage`) of an adjoint table built with ``summary``
    # (:func:`build_chunk_meta`; the final-state gradient's table, :func:`_dht_meta`) that splits a sequence: row 0
    # every segment but each sequence's first, in table order, row 1 its mode (``SPLIT_WARM``); None: the other tables
    summary: torch.Tensor | None = None
    num_summary: int = 0
    # the two rows of ``summary``, the map launch's ``seg_index`` and ``seg_mode``, taken once with the table; None with
    # ``summary``
    seg_index: torch.Tensor | None = None
    seg_mode: torch.Tensor | None = None


@dataclass(frozen=True)
class TableReady:
    """The write of a cached device table (:func:`_table_ready`): the raw handle of the stream that wrote it and an
    event recorded on that stream after the write."""

    stream: int
    event: torch.cuda.Event


@dataclass(frozen=True)
class ChunkMeta:
    """The chunk and segment tables of one layout.  ``order`` (host route): table sequence ``vs`` is the caller's
    sequence ``order[vs]``, its chunks at their original token offsets (``None``: the caller's order);
    ``order_index`` holds it on the device as ``[order, inverse]`` for the state rows.  ``fwd_groups`` /
    ``bwd_groups``: the two-stream sequence groups of the forward / adjoint scan (``None``: one stream);
    ``bwd_tc``: the adjoint table is priced for ``dhu_tc2`` (:func:`tc_plan_pricing`), which runs it; ``bwd_split``:
    the entry tables of the one-wave split of the adjoint walk over ``bwd_segments`` (:class:`AdjointSplit`), which
    the backward runs instead of a pre-scan (``None``: the other plans); ``fwd_split``: the tables of the one-wave split
    of the forward scan on the host plan's piece table (:class:`ForwardSplit`), which the forward of
    :func:`fwd_split_route` runs instead of the pre-scan (``None``: the other plans); ``m_share``: both splits run on one
    piece table and the plan takes M-share there (:func:`_m_share_planned`): the taped split forward keeps its segment
    state for the backward's first wave.  ``ready``: the write of a cached chunk table (:func:`_use_table`; ``None``: a
    table built for its call); the split tables carry their own.  ``written_on``: the stream of a ``_META_FRONT`` entry
    on which a hit needs nothing of :func:`_use_tables` (:func:`_written_on`; ``None``: every hit runs it)."""

    chunk_start: torch.Tensor
    chunk_len: torch.Tensor
    seq_chunk_start: torch.Tensor
    num_chunks: int
    num_seqs: int
    seq_lens: tuple[int, ...] | None
    fwd_segments: SegmentTable
    bwd_segments: SegmentTable
    order: tuple[int, ...] | None = None
    order_index: torch.Tensor | None = None
    fwd_groups: StreamGroups | None = None
    bwd_groups: StreamGroups | None = None
    # the adjoint table was priced for dhu_tc2 (:func:`tc_plan_pricing`): the backward runs it on dhu_tc2
    bwd_tc: bool = False
    # the one-wave split of the adjoint walk over bwd_segments (:func:`adjoint_split_pricing`)
    bwd_split: AdjointSplit | None = None
    # the one-wave split of the forward scan on the host plan's piece table (:func:`forward_split_tables`)
    fwd_split: ForwardSplit | None = None
    # the split forward tables for a CUDA graph capture on pieces below FORWARD_SPLIT_MIN_PIECE
    fwd_split_graph: ForwardSplit | None = None
    # M-share on this table (:data:`M_SHARE_ARCHS`)
    m_share: bool = False
    ready: TableReady | None = None
    written_on: int | None = None


@dataclass(frozen=True)
class StreamGroups:
    """Two sequence groups of a serial scan: group A is the table's segments ``[0, split)`` (its chunks
    ``[0, split_chunk)``), group B the rest; one is launched on a side stream (:func:`sequence_groups`).  ``early``
    (adjoint scan of one round, :func:`one_round_split`): the backward forks before both walks, group A walks and
    runs its tail on the caller's stream, group B (the sequences whose walks end first) walks and runs its tail on
    the side stream."""

    split: int
    split_chunk: int
    early: bool = False


def segment_bounds(num_chunks: int, segment_len: int) -> list[int]:
    if segment_len <= 0 or num_chunks <= segment_len:
        return [0, num_chunks]
    count = -(-num_chunks // segment_len)
    return [(s * num_chunks) // count for s in range(count + 1)]


def _segment_lists(seq_chunk_start: list[int], segment_len: int):
    seg_chunk_start = [0]
    seg_seq: list[int] = []
    seq_seg_start = [0]
    for seq in range(len(seq_chunk_start) - 1):
        c0 = seq_chunk_start[seq]
        bounds = segment_bounds(seq_chunk_start[seq + 1] - c0, segment_len)
        seg_chunk_start.extend(c0 + b for b in bounds[1:])
        seg_seq.extend([seq] * (len(bounds) - 1))
        seq_seg_start.append(len(seg_seq))
    return seg_chunk_start, seg_seq, seq_seg_start


def split_summary_entries(seq_seg_start) -> list[int]:
    """The segments whose maps the stitch composes, over a segment table whose sequence ``vs`` owns the segments
    ``seq_seg_start[vs] .. seq_seg_start[vs + 1]``: every segment but each sequence's first, in table order (empty
    when no sequence splits)."""
    starts = [int(x) for x in seq_seg_start]
    return [
        seg
        for s0, s1 in zip(starts[:-1], starts[1:], strict=True)
        for seg in range(s0 + 1, s1)
    ]


def lpt_sequence_order(seq_lens) -> tuple[int, ...] | None:
    """The sequences longest first by chunk count, ties in the caller's order (``None`` when that is the caller's
    order)."""
    chunks = [-(-int(x) // CHUNK) for x in seq_lens]
    order = tuple(sorted(range(len(chunks)), key=lambda s: (-chunks[s], s)))
    return None if order == tuple(range(len(chunks))) else order


def lpt_walk(seg_chunk_start) -> list[int] | None:
    """The segments of a segment table longest first by chunk count, ties in table order (``None`` when that is the
    table order)."""
    lens = [
        b - a for a, b in zip(seg_chunk_start[:-1], seg_chunk_start[1:], strict=True)
    ]
    walk = sorted(range(len(lens)), key=lambda s: (-lens[s], s))
    return None if walk == list(range(len(lens))) else walk


def build_chunk_meta(
    seq_lens,
    device,
    *,
    scan_plans: tuple[ScanPlan, ScanPlan],
    lpt: bool = False,
    summary: bool = False,
) -> ChunkMeta:
    """Host route: the chunk and segment tables of known sequence lengths, copied to ``device`` in one transfer.

    ``lpt`` dispatches longest first: the tables list the sequences in :func:`lpt_sequence_order` (each chunk keeps its
    token offset; the state rows follow ``order_index``) and ``fwd_ho`` walks the forward segments in
    :func:`lpt_walk` order.  Every CTA computes what it computes in the caller's order: the same bits.  With
    ``summary`` an adjoint table that splits a sequence also carries the entry table of its segment maps
    (``SegmentTable.summary``)."""
    lengths = [int(x) for x in seq_lens]
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    order = lpt_sequence_order(lengths) if lpt else None
    starts: list[int] = []
    lens: list[int] = []
    seq_chunk_start = [0]
    for seq in order if order is not None else range(len(lengths)):
        seq_len, token = lengths[seq], offsets[seq]
        for chunk_start in range(0, seq_len, CHUNK):
            starts.append(token + chunk_start)
            lens.append(min(CHUNK, seq_len - chunk_start))
        seq_chunk_start.append(len(starts))
    parts: list[list[int]] = [starts, lens, seq_chunk_start]
    for plan in scan_plans:
        parts.extend(_segment_lists(seq_chunk_start, int(plan.segment_len)))
    walk = lpt_walk(parts[3]) if lpt else None
    extra: dict[str, int] = {}
    if walk is not None:
        extra["walk"] = len(parts)
        parts.append(walk)
    # the adjoint table's map entries (parts[8]: its seq_seg_start)
    entries = split_summary_entries(parts[8]) if summary else []
    if entries:
        extra["summary"] = len(parts)
        parts.append(entries + [SPLIT_WARM] * len(entries))
    if order is not None:
        inverse = [0] * len(order)
        for vs, seq in enumerate(order):
            inverse[seq] = vs
        extra["order_index"] = len(parts)
        parts.append(list(order) + inverse)
    table = torch.tensor([x for part in parts for x in part], dtype=torch.int32)
    device = torch.device(device)
    table = (
        table.pin_memory().to(device, non_blocking=True)
        if device.type == "cuda"
        else table.to(device)
    )
    views = []
    offset = 0
    for part in parts:
        views.append(table[offset : offset + len(part)])
        offset += len(part)
    summary_table = views[extra["summary"]].view(2, -1) if "summary" in extra else None
    seg_index = summary_table[0] if summary_table is not None else None
    seg_mode = summary_table[1] if summary_table is not None else None
    segments = [
        SegmentTable(
            seg_chunk_start=views[3 + 3 * i],
            seg_seq=views[4 + 3 * i],
            seq_seg_start=views[5 + 3 * i],
            num_segments=len(parts[4 + 3 * i]),
            segment_len=int(scan_plans[i].segment_len),
            scan_config=cast("tuple[int, int]", tuple(scan_plans[i].config)),
            walk=views[extra["walk"]] if i == 0 and "walk" in extra else None,
            summary=summary_table if i == 1 else None,
            num_summary=len(entries) if i == 1 else 0,
            seg_index=seg_index if i == 1 else None,
            seg_mode=seg_mode if i == 1 else None,
        )
        for i in range(2)
    ]
    order_index = views[extra["order_index"]].view(2, -1) if order is not None else None
    return ChunkMeta(views[0], views[1], views[2], len(starts), len(lengths), tuple(lengths), segments[0],
                     segments[1], order, order_index)  # fmt: skip


# --------------------------------------------------------------------------- #
# cached device tables
# --------------------------------------------------------------------------- #
# A cached device table (a host-built layout's chunk and segment tables, its split tables, the identity walk of the
# forward scan) is written on the stream of the call that builds it, by a non-blocking copy or a launch, and read by
# later calls on any stream.  The build records an event after the write; a hit on another stream waits for that event
# and records the table's use on its stream, so the caching allocator reuses an evicted table only after that stream's
# launches.  A table built inside a CUDA graph capture is written only when the graph replays, so it is not cached.  A
# capture reads a cached table without waiting (a capturing stream cannot wait for an event recorded outside the
# capture), so the table's write must be done when the capture starts: torch.cuda.graph synchronizes the device first.
# That covers only work queued before the capture; a table another thread builds during the capture must have its
# stream synchronized before the capture reads it.  The table is then kept for the process, since every replay reads it.
# A hit on the layout's ChunkMeta (``_META_FRONT``) covers its split tables too: the backward reads the adjoint split's
# tables, and a replayed backward plan reads them without a lookup of its own.  A hit on the default stream (handle 0)
# makes no CUDA call: PyTorch captures CUDA graphs only on other streams (:func:`_capturing`), and a hit on the stream
# that wrote the tables has nothing to wait for; a ``_META_FRONT`` hit there is one comparison (``written_on``).
# entries of each of the three host table caches, least recently used first out
_HOST_TABLES_LIMIT = 256
_HOST_META: dict = {}
_ADJOINT_SPLITS: dict = {}
_FORWARD_SPLITS: dict = {}
_GRAPH_TABLES: dict[int, torch.Tensor] = {}


def _table_ready(device_index: int) -> TableReady:
    """The :class:`TableReady` of a table just written on the current stream."""
    stream = torch.cuda.current_stream(device_index)
    event = torch.cuda.Event()
    event.record(stream)
    return TableReady(stream.cuda_stream, event)


def _use_table(
    ready: TableReady | None, device_index: int, *tables: torch.Tensor
) -> None:
    """Make the cached tables of one write (``tables``: any view of each) safe to read by the current stream's next
    launches: under a CUDA graph capture keep them for the process; on a stream other than the one that wrote them,
    wait for the write and record their use.  ``ready`` ``None``: tables built for their call, nothing to do."""
    if ready is None:
        return
    current = _raw_stream(device_index)
    # the default stream never captures (:func:`_capturing`): no CUDA call there
    if current and torch.cuda.is_current_stream_capturing():
        for table in tables:
            _GRAPH_TABLES.setdefault(table.untyped_storage().data_ptr(), table)
    elif current != ready.stream:
        stream = torch.cuda.current_stream(device_index)
        stream.wait_event(ready.event)
        for table in tables:
            table.record_stream(stream)


def _use_tables(found, device_index: int) -> None:
    """:func:`_use_table` for every cached device table of ``found``: a :class:`ChunkMeta` (its chunk table and its
    split tables), an :class:`AdjointSplit` or a :class:`ForwardSplit`."""
    if isinstance(found, ChunkMeta):
        _use_table(found.ready, device_index, found.chunk_start)
        if found.bwd_split is not None:
            _use_tables(found.bwd_split, device_index)
        if found.fwd_split is not None:
            _use_tables(found.fwd_split, device_index)
        if found.fwd_split_graph is not None:
            _use_tables(found.fwd_split_graph, device_index)
    elif isinstance(found, AdjointSplit):
        _use_table(found.ready, device_index, found.walk)
    else:
        _use_table(found.ready, device_index, found.seg_chunk_start, found.first_index)


def _written_on(meta: ChunkMeta) -> int | None:
    """The ``written_on`` of a ``_META_FRONT`` entry: the stream that wrote every cached table ``meta`` reads (its chunk
    table and split tables; 0 where it reads none), else ``None``.  A hit on that stream needs nothing of
    :func:`_use_tables` where it is the default stream (the only one :func:`_chunk_meta` compares with)."""
    splits = (meta, meta.bwd_split, meta.fwd_split, meta.fwd_split_graph)
    streams = {s.ready.stream for s in splits if s is not None and s.ready is not None}
    if not streams:
        return 0
    return streams.pop() if len(streams) == 1 else None


def _cached_tables(cache: dict, key, device_index: int, build):
    """The tables ``build()`` makes on the device (a :class:`ChunkMeta`, :class:`AdjointSplit` or
    :class:`ForwardSplit`), cached in ``cache`` under ``key`` for the ``_HOST_TABLES_LIMIT`` most recently used keys
    with the write's :class:`TableReady` (outside a CUDA graph capture); a hit is made safe to read
    (:func:`_use_tables`)."""
    found = cache.pop(key, None)
    if found is not None:
        cache[key] = found
        _use_tables(found, device_index)
        return found
    found = build()
    if _capturing(device_index):
        return found
    found = replace(found, ready=_table_ready(device_index))
    if len(cache) >= _HOST_TABLES_LIMIT:
        cache.pop(next(iter(cache)), None)
    cache[key] = found
    return found


def _host_chunk_meta(
    seq_lens: tuple[int, ...],
    plans: tuple[ScanPlan, ScanPlan],
    device_index: int,
    lpt: bool,
    summary: bool = False,
) -> ChunkMeta:
    """:func:`build_chunk_meta` on the device, cached (:func:`_cached_tables`); ``summary``: with the map entries of the
    adjoint table (a key of its own)."""
    key = (seq_lens, plans, device_index, lpt, *(("summary",) if summary else ()))
    return _cached_tables(_HOST_META, key, device_index,
                          lambda: build_chunk_meta(seq_lens, torch.device("cuda", device_index), scan_plans=plans,
                                                   lpt=lpt, summary=summary))  # fmt: skip


def segments_upper_bound(num_chunks_max: int, num_seqs: int, segment_len: int) -> int:
    return num_seqs + (
        num_chunks_max // int(segment_len) if int(segment_len) > 0 else 0
    )


def build_chunk_meta_from_cu_seqlens(
    cu_seqlens, total_tokens: int, *, scan_plans
) -> ChunkMeta:
    """Device route: the ``meta`` stage builds the tables on the GPU (padded launch extents)."""
    num_seqs = int(cu_seqlens.numel()) - 1
    num_chunks_max = total_tokens // CHUNK + num_seqs
    seg_max = [
        segments_upper_bound(num_chunks_max, num_seqs, plan.segment_len)
        for plan in scan_plans
    ]
    cu32 = (
        cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
    ).contiguous()
    layout = (num_chunks_max, num_seqs,
              tuple((n, int(plan.segment_len), tuple(plan.config)) for n, plan in zip(seg_max, scan_plans, strict=True)))  # fmt: skip
    table = torch.empty(sum(_device_table_sizes(layout)), dtype=torch.int32, device=cu_seqlens.device)  # fmt: skip
    meta, views = _device_meta(table, layout)
    _launch("meta", 1, 1, 1, cu32, *views, num_seqs, num_chunks_max, int(total_tokens),
            int(scan_plans[0].segment_len), int(scan_plans[1].segment_len), seg_max[0], seg_max[1])  # fmt: skip
    return meta


def _device_table_sizes(layout) -> list[int]:
    """The lengths of the device route's table views in the ``meta`` kernel's argument order; ``layout``: (chunk
    bound, sequences, (segment bound, segment length, scan config) of the forward and the backward scan plans)."""
    num_chunks_max, num_seqs, segments = layout
    sizes = [num_chunks_max, num_chunks_max, num_seqs + 1]
    for n, _, _ in segments:
        sizes.extend((n + 1, n, num_seqs + 1))
    return sizes


def _device_meta(table: torch.Tensor, layout) -> tuple[ChunkMeta, tuple]:
    """The device route's ``ChunkMeta`` over its one int32 table (the ``meta`` kernel's output) and the table's
    views; the backward builds the forward's ``ChunkMeta`` again over the saved table and the same ``layout``."""
    num_chunks_max, num_seqs, segments = layout
    views = table.split(_device_table_sizes(layout))
    tables = [SegmentTable(views[3 + 3 * i], views[4 + 3 * i], views[5 + 3 * i], n, segment_len, config)
              for i, (n, segment_len, config) in enumerate(segments)]  # fmt: skip
    meta = ChunkMeta(views[0], views[1], views[2], num_chunks_max, num_seqs, None, tables[0], tables[1])  # fmt: skip
    return meta, views


# --------------------------------------------------------------------------- #
# scan configuration and segment planner
# --------------------------------------------------------------------------- #
@cache
def _device_props(device_index: int) -> tuple[int, int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return (
        int(props.multi_processor_count),
        int(props.shared_memory_per_block_optin),
        int(props.major),
    )


def finalize_stage(
    num_chunks: int,
    num_heads: int,
    num_v_heads: int,
    sm_count: int,
    forced: str | None = None,
) -> str:
    """The finalize stage of one backward: ``forced`` when given, else the three-head MLP finalize while its grid
    stays within ``FINALIZE_MLP_MIN_BLOCKS`` CTAs per SM, else the generic finalize."""
    if num_heads <= 0 or num_v_heads % num_heads != 0:
        raise ValueError(
            f"num_v_heads={num_v_heads} must be a positive multiple of num_heads={num_heads}"
        )
    group_ok = num_v_heads == FINALIZE_MLP_GROUP * num_heads
    if forced:
        if forced not in FINALIZE_STAGES:
            raise ValueError(f"finalize={forced!r}")
        if forced == "finalize_mlp" and not group_ok:
            raise ValueError("finalize_mlp is unrolled for a value-head group of 3")
        return forced
    if group_ok and int(num_chunks) * int(num_heads) <= FINALIZE_MLP_MIN_BLOCKS * int(
        sm_count
    ):
        return "finalize_mlp"
    return "finalize"


# The package tail's workspace (a value-head group of two or more), per (device, stream of the launch): FP32 rows of
# 64 ``dq`` rows then 64 ``dk`` rows (65,536 bytes each), one slot per (chunk, value head) (written before it is
# read), and one u32 arrival counter per (chunk, key head) tile (zero when created, left zero by every launch).  A
# backward launches its chunk table in segments of at most ``TAIL_WORKSPACE_TILES`` slots (at least one chunk), so a
# workspace holds at most ``max(TAIL_WORKSPACE_TILES, num_v_heads)`` slots.  ``TAIL_WS_ZERO``: the slots are created by
# ``torch.zeros``; off, without a fill (:meth:`Workspaces.take_unfilled`, :func:`_empty_unfilled`, also under
# ``torch.use_deterministic_algorithms``), since the last CTA of a tile reads only the slot rows that each CTA of the
# tile writes in that launch before it takes its ticket: every output keeps its bits.  The counters stay zeroed.
TAIL_TILE_FLOATS = 2 * CHUNK * HEAD_DIM
TAIL_WORKSPACE_TILES = 4096
TAIL_WS_ZERO: bool = False
# The cluster tail the rule takes per architecture and value-head group; every other group takes the package tail at
# every size, so dq / dk round once in every form the rule takes.  The cluster tails exchange the group's FP32 dq / dk
# partials over distributed shared memory, so dq / dk round once, as the package tail's (the same bits).  B200 kernel
# times (CUPTI, cold L2, four processes, both gate regimes): tail_g3_f32x is 1.024-1.034 x tail_g3 (which rounds each
# value head's partials to BF16) on the (2, 6) head pair at 241,817-262,144 tokens and the (16, 48) pair at 32,768
# tokens, 1.034-1.051 x on the pairs (8, 24) .. (1, 3), where the package tail is 1.073-1.081 x tail_g3 at 3,782 or more
# (chunk, value head) CTAs, 1.05 x at the (4, 12) pair and 0.99-1.006 x at the (2, 6) and (1, 3) pairs (1,539 and 3,078
# CTAs); tail_g2_f32x is 1.014-1.036 x tail_g2, which measured 16-19 % faster than the package tail at G = 2 (B200 and
# GB300).  sm_103a and sm_107a take the same forms until they are measured there.
CLUSTER_TAILS: dict[str, dict[int, str]] = {
    "sm_100a": {2: "tail_g2_f32x", 3: "tail_g3_f32x"},
    "sm_103a": {2: "tail_g2_f32x", 3: "tail_g3_f32x"},
    "sm_107a": {2: "tail_g2_f32x", 3: "tail_g3_f32x"},
}
TAIL_DEFAULT = "tail"
# The value-head groups whose adjoint dhu_tc2 scan runs as two sequence groups (two streams) feeding the fused tail
# (the R form) where :func:`sequence_groups` splits it.
R_FORM_GROUPS: tuple[int, ...] = (2,)
# The architectures where a serial dhu_tc2 adjoint scan feeding a cluster tail of a value-head group of three
# (``tail_g3_f32x`` or the pinned ``tail_g3``) also runs as
# the R form: group B (the partial round) on the side stream beside the tail of group A; elsewhere one launch (the
# deterministic package's rule).  Measured on the (2, 6) head pair over 64 x 4096 tokens (FP32 beta, one process per
# GPU, both arm orders), fwd+bwd against one launch: 3.3489 -> 3.3169 ms on B200 (49 + 15 sequences, sustained
# protocol) and 3.0008 -> 2.9691 ms on GB300 (25 + 39).
TWO_STREAM_SERIAL_G3_ARCHS: tuple[str, ...] = ("sm_100a", "sm_103a")


def adjoint_r_form(
    arch: str, group: int, form: str, *, serial_tc: bool, split_tc: bool
) -> bool:
    """Whether a call's adjoint scan runs as its two groups (the R form) where :func:`sequence_groups` splits it:
    the serial ``dhu_tc2`` scan (``serial_tc``) feeding a fused tail for a value-head group ``group`` of
    ``R_FORM_GROUPS``, or feeding a group of three's cluster tail on an architecture of
    ``TWO_STREAM_SERIAL_G3_ARCHS``; the ``dhu_tc2`` pass 2 of a split plan (``split_tc``) feeding a group of three's
    cluster tail (its segments are grouped on an architecture of ``SPLIT_R_FORM`` only).  ``form`` is the call's
    backward tail (:func:`tail_form`)."""
    g3 = GROUP_TAILS.get(form) == 3
    if serial_tc:
        return form != "unfused" and (
            group in R_FORM_GROUPS or (g3 and arch in TWO_STREAM_SERIAL_G3_ARCHS)
        )
    return split_tc and g3


def tail_form(
    num_heads: int,
    num_v_heads: int,
    forced: str | None = None,
    *,
    arch: str,
    num_chunks: int | None = None,
) -> str:
    """The backward tail of one call on ``arch`` over ``num_chunks`` chunks (``None``: a large call; the size does not
    change the form): ``forced`` when given (``"tail_g2"`` / ``"tail_g2_f32x"`` serve a value-head group of two,
    ``"tail_g3"`` / ``"tail_g3_f32x"`` a group of three), else the cluster tail of ``CLUSTER_TAILS[arch]`` for the
    call's value-head group ``G = num_v_heads / num_heads``, otherwise the package tail ``TAIL_DEFAULT``.  Every form
    the rule takes sums a value-head group's FP32 ``dq`` / ``dk`` partials and rounds them to BF16 once; the
    fixed-order ``"tail_g2"`` / ``"tail_g3"`` / ``"unfused"``, which round each value head's partials first, run only
    when pinned."""
    if num_heads <= 0 or num_v_heads % num_heads != 0:
        raise ValueError(
            f"num_v_heads={num_v_heads} must be a positive multiple of num_heads={num_heads}"
        )
    group = num_v_heads // num_heads
    if forced is None:
        return CLUSTER_TAILS[arch].get(group, TAIL_DEFAULT)
    if forced not in TAIL_FORMS:
        raise ValueError(f"tail={forced!r}")
    serves = GROUP_TAILS.get(forced)
    if serves is not None and group != serves:
        raise ValueError(
            f"the {forced} form serves a value-head group of {'two' if serves == 2 else 'three'}"
        )
    return forced


def tail_segments(num_chunks: int, num_heads: int, num_v_heads: int,
                  slots: int | None = None) -> tuple[tuple[tuple[int, int], ...], int]:  # fmt: skip
    """The chunk ranges ``[c0, c1)`` the package tail launches in stream order over a chunk table of ``num_chunks``
    chunks, and the (chunk, key head) tiles a launch may index (a tile is the group's ``num_v_heads // num_heads``
    workspace slots and one arrival counter): one launch and no tile at a value-head group of one, else ranges of
    ``max(1, slots // num_v_heads)`` chunks (``slots``: the workspace slots, default ``TAIL_WORKSPACE_TILES``)."""
    num_chunks, num_heads = int(num_chunks), int(num_heads)
    if num_chunks <= 0:
        return (), 0
    if int(num_v_heads) == num_heads:
        return ((0, num_chunks),), 0
    cap = TAIL_WORKSPACE_TILES if slots is None else int(slots)
    per = min(num_chunks, max(1, cap // int(num_v_heads)))
    return tuple(
        (c, min(c + per, num_chunks)) for c in range(0, num_chunks, per)
    ), per * num_heads


MIN_SEGMENT_CHUNKS = 4
SCAN_CO_RESIDENT_FACTOR = 1.60
PRESCAN_STEP_FACTOR = 1.16
PRESCAN_WARMUP_CHUNKS = 3.3
STITCH_FIXED_CHUNKS = 2.75
STITCH_COPY_CHUNKS = 2.3
SPLIT_GAIN_THRESHOLD = 0.95
MAX_SCAN_ROUNDS = 2
MAX_SCAN_WAVES_SERIAL = 4
SCAN_STEP_FACTOR = {(32, 2): 1.0, (32, 1): 1.18, (64, 1): 1.27}
WARMUP_THRESH_LOG2 = -10.0 / math.log(2.0)


def warmup_thresh_log2(options: ChainOptions) -> float:
    return (
        options.warmup_log2 if options.warmup_log2 is not None else WARMUP_THRESH_LOG2
    )


@dataclass(frozen=True)
class StageSet:
    """The scan stages a plan may use: register-scan configs per kind, and the configs whose split path (pre-scan +
    split scan for fwd_h, pre-scan + stitch for dhu) is complete.  ``FULL`` is every configuration."""

    reg: tuple[tuple[str, tuple[tuple[int, int], ...]], ...]
    split: tuple[tuple[str, tuple[tuple[int, int], ...]], ...]
    label: str

    def reg_of(self, kind):
        return dict(self.reg)[kind]

    def split_of(self, kind):
        return dict(self.split)[kind]


FULL = StageSet(
    reg=(("fwd_h", REG_SCAN_CONFIGS), ("dhu", REG_SCAN_CONFIGS)),
    split=(("fwd_h", PRESCAN_CONFIGS), ("dhu", PRESCAN_CONFIGS)),
    label="all register scans, pre-scan, split, stitch",
)


@cache
def stage_set(arch: str) -> StageSet:
    """The scan stages the registry delivers for ``arch``."""
    reg = []
    split = []
    for kind in SCAN_KINDS:
        reg.append(
            (
                kind,
                tuple(
                    c
                    for c in REG_SCAN_CONFIGS
                    if _available(f"{kind}_r{c[0]}k{c[1]}", arch)
                ),
            )
        )
        ok = []
        for vb, ks in PRESCAN_CONFIGS:
            pre = _available(f"{kind}_pre_r{vb}k{ks}", arch)
            tail = (
                _available(f"fwd_h_r{vb}k{ks}_split", arch)
                if kind == "fwd_h"
                else _available("stitch", arch)
            )
            if pre and tail and _available(f"{kind}_r{vb}k{ks}", arch):
                ok.append((vb, ks))
        split.append((kind, tuple(ok)))
    return StageSet(tuple(reg), tuple(split), f"registry for {arch}")


def _residency(kind, vb, ks, smem_optin) -> int:
    threads = 32 * (vb // 16) * ks
    smem = REG_SCAN_SMEM[(kind, vb, ks)]
    return min(2048 // threads, 65536 // (256 * threads), smem_optin // smem, 4)


def choose_register_scan_config(kind, num_seqs, num_v_heads, device_index, sset: StageSet, pinned=True,
                                forced: tuple[int, int] | None = None):  # fmt: skip
    """The first configuration of ``sset`` in preference order whose grid is co-resident; else (64, 1) if available,
    else the last available configuration.  ``forced`` (honoured when ``pinned``) wins."""
    if pinned and forced is not None:
        return tuple(forced)
    sm_count, smem_optin, _major = _device_props(device_index)
    configs = sset.reg_of(kind)
    for vb, ks in REG_SCAN_CONFIGS:
        if (vb, ks) not in configs:
            continue
        ctas = num_seqs * num_v_heads * (HEAD_DIM // vb)
        resident = _residency(kind, vb, ks, smem_optin)
        if resident >= 1 and ctas <= sm_count * resident:
            return vb, ks
    if (64, 1) in configs:
        return 64, 1
    return configs[-1] if configs else (64, 1)


def _scan_fits(kind, config, device_index, sset: StageSet) -> str | None:
    vb, ks = config
    _sm, smem_optin, major = _device_props(device_index)
    if config not in sset.reg_of(kind):
        return f"no {kind}_r{vb}k{ks} stage in {sset.label}"
    if major < 9:
        return f"compute capability {major}.x has no register scan"
    if REG_SCAN_SMEM[(kind, vb, ks)] > smem_optin:
        return (
            f"{kind} {config} needs {REG_SCAN_SMEM[(kind, vb, ks)]} B of shared memory"
        )
    return None


def _prescan_fits(kind, config, device_index, sset: StageSet) -> str | None:
    if config not in PRESCAN_CONFIGS:
        return f"{config} has no pre-scan stage"
    if config not in sset.split_of(kind):
        return f"no complete split path ({kind}_pre_r{config[0]}k{config[1]} + split/stitch) in {sset.label}"
    return _scan_fits(kind, config, device_index, sset)


def _scan_residency(kind, vb, ks, device_index) -> int:
    _sm, smem_optin, _major = _device_props(device_index)
    return max(1, _residency(kind, vb, ks, smem_optin))


def _wave_factor(ctas: int, sm_count: int, residency: int) -> float:
    co_resident = residency >= 2
    per_wave = sm_count * (2 if co_resident else 1)
    full_factor = SCAN_CO_RESIDENT_FACTOR if co_resident else 1.0
    full, tail = divmod(ctas, per_wave)
    cost = full * full_factor
    if tail:
        cost += full_factor if (full or tail > sm_count) else 1.0
    return cost


def _scan_makespan(chunks, splits, per_segment, sm_count, residency) -> float:
    runs = sorted(
        (-(-n // k), k * per_segment) for n, k in zip(chunks, splits, strict=False)
    )
    slots = sm_count * (2 if residency >= 2 else 1)
    longest = runs[-1][0]
    releases = []
    capacity, waiting = slots, 0
    for steps, ctas in runs:
        resident = min(ctas, capacity)
        capacity -= resident
        if resident:
            releases.append((steps, resident))
        waiting += ctas - resident
    makespan = longest
    while waiting > 0 and releases:
        next_releases = []
        for at, count in releases:
            if waiting <= 0:
                break
            started = min(count, waiting)
            waiting -= started
            makespan = max(makespan, at + longest)
            next_releases.append((at + longest, started))
        releases = next_releases
    factor = (
        SCAN_CO_RESIDENT_FACTOR
        if (residency >= 2 and sum(c for _s, c in runs) > sm_count)
        else 1.0
    )
    return factor * makespan


def bound_layout_chunks(chunks_bound: int, num_seqs: int) -> tuple[int, ...]:
    return (chunks_bound - (num_seqs - 1),) + (1,) * (num_seqs - 1)


def _serial_cost(chunks, per_segment, sm_count, residency, step_factor) -> float:
    return step_factor * _scan_makespan(
        chunks, (1,) * len(chunks), per_segment, sm_count, residency
    )


def split_cta_limit(sm_count: int, residency: int) -> int:
    return (
        MAX_SCAN_ROUNDS * 2 * sm_count
        if residency >= 2
        else MAX_SCAN_WAVES_SERIAL * sm_count
    )


@cache
def _prescan_capacity(kind: str, config: tuple[int, int]) -> int:
    """Chunks one pre-scan CTA of ``kind`` at ``config`` covers (the registry's ``scan.max_segment_chunks``): the
    longest segment the split route can run."""
    vb, ks = config
    for found in cake_jit.MODULES.values():
        if found["stage"] == f"{kind}_pre_r{vb}k{ks}":
            return int(found["scan"]["max_segment_chunks"])
    return 0


def _best_split(chunks, per_segment, sm_count, residency, step_factor, max_segment_len):
    """The cheapest split ``(segment_len, cost)``; a candidate longer than ``max_segment_len`` chunks (the pre-scan
    capacity) is not admissible, so the search keeps the best of the rest (``(0, inf)`` when none is left)."""
    longest = max(chunks)
    limit = split_cta_limit(sm_count, residency)
    best_len, best_cost = 0, math.inf
    for segments in range(2, longest // MIN_SEGMENT_CHUNKS + 1):
        seg_len = -(-longest // segments)
        if seg_len < MIN_SEGMENT_CHUNKS or seg_len >= longest:
            continue
        if seg_len > max_segment_len:
            continue
        splits = tuple(max(1, -(-n // seg_len)) for n in chunks)
        if sum(splits) * per_segment > limit:
            continue
        scan = step_factor * _scan_makespan(
            chunks, splits, per_segment, sm_count, residency
        )
        pre = (
            PRESCAN_WARMUP_CHUNKS
            * PRESCAN_STEP_FACTOR
            * step_factor
            * _wave_factor(
                sum(k - 1 for k in splits) * per_segment, sm_count, residency
            )
        )
        cost = scan + pre + STITCH_FIXED_CHUNKS + STITCH_COPY_CHUNKS * (max(splits) - 1)
        if cost < best_cost:
            best_len, best_cost = seg_len, cost
    return best_len, best_cost


def choose_scan_plan(kind, total_tokens, num_seqs, num_v_heads, device_index, seq_lens, sset: StageSet,
                     pinned: bool = True, *, scan_config: tuple[int, int] | None = None,
                     segment_chunks: int | None = None) -> tuple[ScanPlan, dict]:  # fmt: skip
    """The scan plan of one scan kind over ``sset`` and its pricing record.  ``pinned`` honours the
    ``scan_config`` / ``segment_chunks`` pins."""
    forced_len = segment_chunks if pinned else None
    forced_config = scan_config if pinned else None
    baseline = choose_register_scan_config(
        kind, num_seqs, num_v_heads, device_index, sset, pinned, forced_config
    )
    rec: dict[str, Any] = {"baseline": list(baseline)}
    if forced_len is not None:
        unsplittable = _prescan_fits(kind, baseline, device_index, sset)
        if forced_len > 0 and unsplittable is not None:
            warnings.warn(
                f"forced segment length {forced_len} ignored: {unsplittable}",
                RuntimeWarning,
                stacklevel=2,
            )
            rec["forced_seg_ignored"] = unsplittable
            return ScanPlan(baseline, 0), rec
        rec["forced_seg"] = forced_len
        return ScanPlan(baseline, forced_len), rec
    unfit = _scan_fits(kind, baseline, device_index, sset)
    if unfit is not None:
        rec["baseline_unfit"] = unfit
        return ScanPlan(baseline, 0), rec
    is_pinned = forced_config is not None
    chunks_bound = total_tokens // CHUNK + num_seqs
    chunks = (
        tuple(-(-int(x) // CHUNK) for x in seq_lens)
        if seq_lens is not None
        else bound_layout_chunks(chunks_bound, num_seqs)
    )
    sm_count, _smem_optin, _major = _device_props(device_index)
    candidates = (
        [baseline]
        if is_pinned
        else [
            c
            for c in REG_SCAN_CONFIGS
            if _scan_fits(kind, c, device_index, sset) is None
        ]
    )
    baseline_cost = _serial_cost(
        chunks,
        num_v_heads * (HEAD_DIM // baseline[0]),
        sm_count,
        _scan_residency(kind, baseline[0], baseline[1], device_index),
        SCAN_STEP_FACTOR[baseline],
    )
    best = (baseline, 0, baseline_cost)
    priced = []
    for config in candidates:
        per_segment = num_v_heads * (HEAD_DIM // config[0])
        residency = _scan_residency(kind, config[0], config[1], device_index)
        options = [
            (
                0,
                _serial_cost(
                    chunks, per_segment, sm_count, residency, SCAN_STEP_FACTOR[config]
                ),
            )
        ]
        if _prescan_fits(kind, config, device_index, sset) is None:
            options.append(
                _best_split(
                    chunks,
                    per_segment,
                    sm_count,
                    residency,
                    SCAN_STEP_FACTOR[config],
                    _prescan_capacity(kind, tuple(config)),
                )
            )
        for seg_len, cost in options:
            priced.append(
                [list(config), seg_len, round(cost, 3) if math.isfinite(cost) else None]
            )
            if cost < best[2]:
                best = (config, seg_len, cost)
    rec["priced"] = priced
    rec["baseline_cost"] = round(baseline_cost, 3)
    config, seg_len, cost = best
    if (config, seg_len) != (
        baseline,
        0,
    ) and cost >= SPLIT_GAIN_THRESHOLD * baseline_cost:
        return ScanPlan(baseline, 0), rec
    return ScanPlan(config, seg_len), rec


@lru_cache(maxsize=4096)
def _scan_plans_memo(
    total_tokens,
    num_seqs,
    num_v_heads,
    device_index,
    seq_lens,
    sset,
    pinned,
    props,
    pins,
):
    segment_chunks, scan_config = pins
    f, _ = choose_scan_plan("fwd_h", total_tokens, num_seqs, num_v_heads, device_index, seq_lens, sset, pinned,
                            scan_config=scan_config, segment_chunks=segment_chunks)  # fmt: skip
    b, _ = choose_scan_plan("dhu", total_tokens, num_seqs, num_v_heads, device_index, seq_lens, sset, pinned,
                            scan_config=scan_config, segment_chunks=segment_chunks)  # fmt: skip
    return f, b


def scan_plans(total_tokens, num_seqs, num_v_heads, device_index, seq_lens=None, sset: StageSet | None = None,
               pinned: bool = True, *, scan_config: tuple[int, int] | None = None,
               segment_chunks: int | None = None) -> tuple[ScanPlan, ScanPlan]:  # fmt: skip
    """The forward and adjoint scan plans of one layout on one device (``seq_lens`` ``None``: the device route's
    bound layout)."""
    sset = sset or stage_set(cake_backend.device_arch(int(device_index)))
    seq_key = None if seq_lens is None else tuple(int(x) for x in seq_lens)
    return _scan_plans_memo(int(total_tokens), int(num_seqs), int(num_v_heads), int(device_index), seq_key, sset,
                            bool(pinned), _device_props(int(device_index)), (segment_chunks, scan_config))  # fmt: skip


# --------------------------------------------------------------------------- #
# workspace pool
# --------------------------------------------------------------------------- #
WORKSPACE_SHAPES_PER_ROLE = 4


# The handle of the current stream of a device without building a ``torch.cuda.Stream`` (that costs microseconds of
# host time per call); ``torch.cuda.current_stream`` where this PyTorch build lacks the getter.
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _current_stream_handle(device_index: int) -> int:
    return torch.cuda.current_stream(device_index).cuda_stream


# the handle of the current stream of a device (0: the default stream): the C getter itself where PyTorch has it
_raw_stream = _RAW_STREAM if _RAW_STREAM is not None else _current_stream_handle


def _capturing(device_index: int) -> bool:
    """``torch.cuda.is_current_stream_capturing()`` for launches on the current stream of ``device_index``, without
    that CUDA call on the default stream (handle 0): PyTorch captures a CUDA graph only on another stream
    (``torch.cuda.graph`` refuses the default one).  The per-call paths (:func:`_workspaces`,
    :func:`_function_backward`) test the same inline."""
    return _raw_stream(device_index) != 0 and torch.cuda.is_current_stream_capturing()


def _stream_key(device_index: int) -> tuple[int, int]:
    """(device, handle of its current stream): the key of the per-stream workspaces."""
    if _RAW_STREAM is not None:
        return device_index, _RAW_STREAM(device_index)
    return device_index, torch.cuda.current_stream(device_index).cuda_stream


class Workspaces:
    def __init__(self):
        self.tables: dict = {}
        # buffers per (device, stream): the ones of take_zeroed, created by torch.zeros (the tail's counters, left zero
        # by every launch, and its slots under TAIL_WS_ZERO, written before they are read), and the ones of
        # take_unfilled (made without a fill: every launch writes their rows before it reads them)
        self.zeroed: dict = {}

    def take_zeroed(
        self, device_index: int, role: str, rows: int, row_shape: tuple, dtype, device
    ) -> torch.Tensor:
        """The first ``rows`` rows of the ``role`` buffer of the current stream of ``device_index``: created (or grown)
        by ``torch.zeros`` on that stream, then reused without a memset: a counter is left zero by every launch, a
        slot (``TAIL_WS_ZERO``) is written before it is read.  The stream is read at the launch, so launches that may
        run concurrently (other streams, a CUDA graph capture on its capture stream) take distinct buffers."""
        buffers = self.zeroed.setdefault(_stream_key(device_index), {})
        buffer = buffers.get(role)
        if (
            buffer is None
            or buffer.shape[0] < rows
            or tuple(buffer.shape[1:]) != tuple(row_shape)
        ):
            if buffer is not None:
                # no recorded plan keeps a buffer the pool let go
                _clear_plans()
            buffer = buffers[role] = _zeros((rows, *row_shape), dtype, device)
        return buffer[:rows]

    def take_unfilled(
        self, device_index: int, role: str, rows: int, row_shape: tuple, dtype, device
    ) -> torch.Tensor:
        """The first ``rows`` rows of the ``role`` buffer of the current stream of ``device_index`` (the key and the
        growth of :meth:`take_zeroed`), made without a fill (:func:`_empty_unfilled`): for rows that every launch
        writes before it reads them."""
        buffers = self.zeroed.setdefault(_stream_key(device_index), {})
        buffer = buffers.get(role)
        if (
            buffer is None
            or buffer.shape[0] < rows
            or tuple(buffer.shape[1:]) != tuple(row_shape)
            or buffer.dtype != dtype
        ):
            if buffer is not None:
                # no recorded plan keeps a buffer the pool let go
                _clear_plans()
            buffer = buffers[role] = _empty_unfilled((rows, *row_shape), dtype, device)
        return buffer[:rows]

    def table(self, device_index: int) -> dict:
        return self.tables.setdefault(_stream_key(device_index), {})

    def take(self, table, role, shape, dtype, device):
        key = (tuple(shape), dtype)
        buffers = table.setdefault(role, {})
        buffer = buffers.get(key)
        if buffer is None:
            buffer = buffers[key] = torch.empty(shape, dtype=dtype, device=device)
            if len(buffers) > WORKSPACE_SHAPES_PER_ROLE:
                del buffers[next(iter(buffers))]
                # no recorded plan keeps a buffer the pool let go
                _clear_plans()
        return buffer


class FreshWorkspaces(Workspaces):
    def table(self, device_index):
        return {}

    def take(self, table, role, shape, dtype, device):
        return torch.empty(shape, dtype=dtype, device=device)

    def take_zeroed(self, device_index, role, rows, row_shape, dtype, device):
        return _zeros((rows, *row_shape), dtype, device)

    def take_unfilled(self, device_index, role, rows, row_shape, dtype, device):
        return _empty_unfilled((rows, *row_shape), dtype, device)


def _zeros(shape: tuple, dtype, device) -> torch.Tensor:
    """``torch.zeros`` on the current stream; an unsigned 32-bit buffer is zeroed as int32 and viewed."""
    if dtype == torch.uint32:
        return torch.zeros(shape, dtype=torch.int32, device=device).view(torch.uint32)
    return torch.zeros(shape, dtype=dtype, device=device)


def _empty_unfilled(shape: tuple, dtype, device) -> torch.Tensor:
    """``torch.empty`` with no fill, also under ``torch.use_deterministic_algorithms(True)``, where PyTorch fills each
    new tensor (NaN for floating point) while ``torch.utils.deterministic.fill_uninitialized_memory`` is on, its
    default: for rows that every launch writes before it reads them, where that fill changes no value.  The setting is
    turned off around the allocation only and restored."""
    deterministic = torch.utils.deterministic
    if not (
        torch.are_deterministic_algorithms_enabled()
        and deterministic.fill_uninitialized_memory
    ):
        return torch.empty(shape, dtype=dtype, device=device)
    deterministic.fill_uninitialized_memory = False
    try:
        return torch.empty(shape, dtype=dtype, device=device)
    finally:
        deterministic.fill_uninitialized_memory = True


_POOLED = Workspaces()
_FRESH = FreshWorkspaces()


def _workspaces(options: ChainOptions, device_index: int) -> Workspaces:
    """The pooled per-stream workspaces under ``host_cache``, else fresh buffers, for launches on CUDA device
    ``device_index``.  A CUDA graph capture takes fresh buffers (from the graph's memory pool): pooled ones would be
    shared with the other graphs captured on that stream and with eager calls on it, and an eviction would free them
    while the graph still writes them."""
    # not _capturing(device_index), inline (a call per launch path)
    if options.host_cache and not (
        _raw_stream(device_index) and torch.cuda.is_current_stream_capturing()
    ):
        return _POOLED
    return _FRESH


@cache
def _scan_stages(kind: str, config: tuple[int, int], arch: str):
    """(scan stage, value block, pre-scan stage or None, chunks the pre-scan covers)."""
    vb, ks = config
    stage = f"{kind}_r{vb}k{ks}"
    if not _available(stage, arch):
        raise NotImplementedError(
            f"the {kind} register scan {config} has no record for {arch}"
        )
    pre = f"{kind}_pre_r{vb}k{ks}"
    if not _available(pre, arch):
        return stage, vb, None, 0
    return stage, vb, pre, PRESCAN_BLOCK_THREADS


# --------------------------------------------------------------------------- #
# adjoint-scan selection: dhu_tc2 (dv_local fused) or dv_local + the register scan
# --------------------------------------------------------------------------- #
# The rule: T_tc = makespan steps x t(n), t(n) = t_lat + (t_full - t_lat) x clamp((n - 48) / (SMs - 48), 0, 1) with n
# the resident CTAs (one per (sequence, value head)); T_reg = the planner's serial cost of the register scan at the
# bound-layout plan's configuration x t_unit + tiles x c_dvl / SMs.  dhu_tc2 is selected iff T_tc <= DHU_TC_GAIN T_reg.
DHU_TC_GAIN = 0.95
DHU_TC_LOW_RESIDENT = 48  # resident CTAs up to which a tcgen05 scan step takes t_lat
DHU_TC_CONSTANTS = ("t_lat", "t_full", "t_unit", "c_dvl")
_DHU_AUTO: dict = {}
_DHU_AUTO_LIMIT = 256


@cache
def _dhu_tc_constants(arch: str) -> tuple[tuple[str, float], ...] | None:
    """The ``dhu_tc2`` record's ``select`` constants for ``arch`` (``None`` when the record carries none)."""
    for found in cake_jit.MODULES.values():
        if found["stage"] == "dhu_tc2" and arch in found["arches"]:
            const = (found.get("select") or {}).get(arch)
            if const is None or any(key not in const for key in DHU_TC_CONSTANTS):
                return None
            return tuple((key, float(const[key])) for key in DHU_TC_CONSTANTS)
    return None


def dhu_tc_pricing(chunks, num_v_heads, device_index, sset: StageSet | None = None, *,
                   scan_config: tuple[int, int] | None = None, segment_chunks: int | None = None) -> dict:  # fmt: skip
    """The selection rule's two sides for a serial layout of ``chunks`` (chunks per sequence); ``select`` is the
    answer.  The register path is priced at the configuration of the bound layout's adjoint plan, under the same
    pins as the call."""
    arch = cake_backend.device_arch(int(device_index))
    found = _dhu_tc_constants(arch)
    sm_count, _smem, _major = _device_props(device_index)
    n = min(len(chunks) * num_v_heads, sm_count)
    steps_tc = _scan_makespan(chunks, (1,) * len(chunks), num_v_heads, sm_count, 1)
    rec: dict[str, Any] = {"arch": arch, "steps_tc": steps_tc, "resident": n}
    if found is None:
        rec["missing_constants"] = True
        return rec
    const = dict(found)
    low = DHU_TC_LOW_RESIDENT
    t_n = const["t_lat"] + (const["t_full"] - const["t_lat"]) * min(
        max((n - low) / (sm_count - low), 0.0), 1.0
    )
    total = sum(chunks) * CHUNK
    plan, _pricing = choose_scan_plan("dhu", total, len(chunks), num_v_heads, device_index, None,
                                      sset or stage_set(arch), True, scan_config=scan_config,
                                      segment_chunks=segment_chunks)  # fmt: skip
    cfg = cast("tuple[int, int]", tuple(plan.config))
    cost_units = SCAN_STEP_FACTOR[cfg] * _scan_makespan(
        chunks,
        (1,) * len(chunks),
        num_v_heads * (HEAD_DIM // cfg[0]),
        sm_count,
        _scan_residency("dhu", *cfg, device_index),
    )
    tiles = sum(chunks) * num_v_heads
    rec.update(t_n=t_n, T_tc=steps_tc * t_n, reg_config=list(cfg), reg_cost_units=cost_units,
               T_reg=cost_units * const["t_unit"] + tiles * const["c_dvl"] / sm_count)  # fmt: skip
    rec["select"] = rec["T_tc"] <= DHU_TC_GAIN * rec["T_reg"]
    return rec


def _dhu_tc_selected(
    meta: ChunkMeta, num_v_heads: int, device_index: int, options: ChainOptions
) -> bool:
    """Whether a serial plan's adjoint scan is ``dhu_tc2``: the ``dhu_scan`` pin, else the rule on a host-built table
    (a device-built table has no layout on the host: the register path)."""
    if options.dhu_scan is not None:
        return options.dhu_scan == "tc"
    if meta.seq_lens is None:
        return False
    key = (meta.seq_lens, int(num_v_heads), int(device_index), options.pins)
    hit = _DHU_AUTO.get(key) if options.host_cache else None
    if hit is None:
        chunks = tuple(-(-int(x) // CHUNK) for x in meta.seq_lens)
        hit = bool(dhu_tc_pricing(chunks, num_v_heads, device_index, scan_config=options.scan_config,
                                  segment_chunks=options.segment_chunks).get("select", False))  # fmt: skip
        if options.host_cache:
            if len(_DHU_AUTO) >= _DHU_AUTO_LIMIT:
                del _DHU_AUTO[next(iter(_DHU_AUTO))]
            _DHU_AUTO[key] = hit
    return hit


# --------------------------------------------------------------------------- #
# pass 2 of a split adjoint plan: dhu_tc2 from the stitched segment states, or the register scan
# --------------------------------------------------------------------------- #
# A split plan at ``SDT_CONFIG`` runs the pre-scan and the stitch, then pass 2 either as ``dv_local`` + the register
# scan or on ``dhu_tc2`` (one CTA per (segment, value head), ``dv_local`` fused) from the stitched per-segment ``dht``;
# on the ``dhu_tc2`` form the pre-scan is ``dhu_pre_dvl_r64k1``, which computes the ``dv_local`` tiles of the chunks it
# scans, so no ``dv_local`` stage runs.  Both forms give the same bits at the same segment table.  The rule prices pass
# 2 the way :func:`dhu_tc_pricing` prices a serial scan: T_tc2 = steps x t(n), steps the makespan of the segment table
# at one CTA per (segment, value head) and one CTA per SM, n = min(segments x HV, SMs) and t(n) the ``dhu_tc2``
# interpolation above; T_reg2 = SCAN_STEP_FACTOR[SDT_CONFIG] x the planner makespan of the register pass 2 x t_unit +
# tiles x c_dvl / SMs (the ``dv_local`` stage that form needs, tiles = chunks x HV).  ``dhu_tc2`` runs pass 2 iff T_tc2
# <= sdt_gain x T_reg2 and T_reg2 - T_tc2 >= sdt_min_saving (microseconds), both per-architecture constants of the
# ``dhu_tc2`` record's ``select`` (an architecture without them keeps the register pass 2).  A device-built table has no
# layout on the host: the register pass 2.
SDT_CONFIG = (64, 1)
SDT_PRESCAN = "dhu_pre_dvl_r64k1"
SDT_CONSTANTS = ("sdt_gain", "sdt_min_saving")
_SDT_AUTO: dict = {}
_SDT_AUTO_LIMIT = 256
# The architectures whose tcgen05 adjoint scan adds the FP32 ``dv_local`` values to ``dv2``, so ``dv2`` rounds once
# (``dhu_tc2_dvl32`` for ``dhu_tc2``: the same arguments, tables and selection constants; :func:`dhu_tc2_stage`), and
# those whose split pre-scan does (``dhu_pre_dvl32_r64k1`` for ``SDT_PRESCAN``, :func:`sdt_prescan`).  B200 (CUPTI,
# cold L2, fresh processes): ``dhu_tc2_dvl32`` 0.990-0.995 x ``dhu_tc2``, -0.3 to -0.4 % of the backward;
# ``dhu_pre_dvl32_r64k1`` costs up to +1.2 % of the backward on the split plans of the long-sequence regime (its FP32
# tile adds 16 KiB of shared memory, still one CTA per SM), so no architecture routes it.
DVL32_ARCHS: tuple[str, ...] = ("sm_100a", "sm_103a", "sm_107a")
PRE_DVL32_ARCHS: tuple[str, ...] = ()


def dhu_tc2_stage(arch: str) -> str:
    """The tcgen05 adjoint scan's stage on ``arch``: ``dhu_tc2_dvl32`` on an architecture of ``DVL32_ARCHS`` whose
    registry delivers it, else ``dhu_tc2``."""
    if arch in DVL32_ARCHS and _available("dhu_tc2_dvl32", arch):
        return "dhu_tc2_dvl32"
    return "dhu_tc2"


def sdt_prescan(arch: str) -> str:
    """The pre-scan of a split plan whose pass 2 runs on the tcgen05 scan, on ``arch``: ``dhu_pre_dvl32_r64k1`` on an
    architecture of ``PRE_DVL32_ARCHS`` whose registry delivers it, else ``SDT_PRESCAN``."""
    if arch in PRE_DVL32_ARCHS and _available("dhu_pre_dvl32_r64k1", arch):
        return "dhu_pre_dvl32_r64k1"
    return SDT_PRESCAN


# --------------------------------------------------------------------------- #
# The pv_tf32 adjoint scan and tails
# --------------------------------------------------------------------------- #
# A backward whose final state receives a gradient (a ``dht`` given to the low-level backward; under autograd, a
# gradient that autograd gives the final state, :func:`_grads_of`) runs, with PV_TF32 on (the default) and on an
# architecture of PV_TF32_ARCHS, the programs built with ``pv_tf32=True``: the tcgen05 adjoint scan of PV_TF32_SCANS
# (P_v on one TF32-rounded FP32 word of dh, the FP32 dg state terms) and the tail of PV_TF32_TAILS, with the FP32
# workspaces ``b_hdh32`` / ``b_e32`` between them (the scan writes every element the tail reads).  These calls get dv
# and dg within the BF16 naive tier where the 0.2.8 programs miss it; their programs cost more time.  A call planned
# on the one-wave adjoint split (whose forms have no pv_tf32 build) runs its table's split route instead: the
# pre-scan, the stitch and the pv_tf32 walk as pass 2 (:func:`_pv_tf32_split_route`); a one-wave table that route
# cannot take keeps the split and runs its walk and tail as their dvlo builds (:func:`modes_dv_lo_stages`), or the
# 0.2.8 programs where its tail has none.  The switches of the section on the table and form of a backward whose final
# state receives a gradient (:func:`pv_dht_walk`) narrow this: at their values here the scan of PV_TF32_SCANS (whose e
# term reads vn32) runs only at a value-head group of two on a tape that keeps u in FP32; any other such call walks
# ``PV_VTAPE_SCAN`` in its place with the same tail, and a group other than two may also take the deterministic
# package's table and form (:func:`_dht_form`) in place of its own table and the split route above.  Every other call
# (no state, an initial state alone, a final state that receives no gradient) keeps the 0.2.8 programs and bits, and
# so does a call whose route has no pv_tf32 pair (pv_tf32_stages): a register scan or an unfused or pinned tail form
# (such a call keeps the 0.2.8 accuracy as well).
# The pv_tf32 scan and the dvlo walk also write the low BF16 word of dv2 (``dv2_lo``, workspace ``b_dv2_lo``: the FP32
# dv2 minus its BF16 word, rounded to BF16, on every row of the dv2 tape) and their tails add it on the diagonal of
# A^T du (A[i][i] = 1) before the beta scale and the dbeta sum: the diagonal term of dv and dbeta reads dv2 as two BF16
# words instead of one, and dq, dk, dg, dh0 and the final state keep the bits of the programs without that word.  The
# selection rules still price the 0.2.8 scan.  The flags are module globals of the backward, so a recorded backward
# plan replays only under the values it was recorded with (:func:`_plan_globals`); a call with a final-state gradient
# neither records nor replays a plan, so a plan never holds the pv_tf32 or dvlo programs.  PV_TF32 off: every call
# keeps the 0.2.8 programs (MODES_DV_LO acts only with PV_TF32 on).
PV_TF32: bool = True
PV_TF32_ARCHS: tuple[str, ...] = ("sm_100a", "sm_103a", "sm_107a")
PV_TF32_SCANS: dict[str, str] = {"dhu_tc2_dvl32": "dhu_tc2_dvl32_pv_tf32"}
PV_TF32_TAILS: dict[str, str] = {
    "tail": "tail_pv_tf32",
    "tail_bf16": "tail_bf16_pv_tf32",
    "tail_g2_f32x": "tail_g2_f32x_pv_tf32",
    "tail_g2_f32x_bf16": "tail_g2_f32x_bf16_pv_tf32",
    "tail_g3_f32x": "tail_g3_f32x_pv_tf32",
    "tail_g3_f32x_bf16": "tail_g3_f32x_bf16_pv_tf32",
}


def pv_tf32_stages(arch: str, scan: str | None, tail: str) -> tuple[str, str] | None:
    """The pv_tf32 ``(scan, tail)`` stages of a backward on ``arch`` whose dh / dv2 come from the tcgen05 adjoint scan
    ``scan`` (``None``: another scan) and whose tail stage is ``tail`` (``dqkwg`` for the unfused tail); ``None`` when
    :data:`PV_TF32` is off, ``arch`` is not in ``PV_TF32_ARCHS`` or the scan or the tail has no pv_tf32 record there
    (the call keeps the 0.2.8 programs)."""
    if not PV_TF32 or arch not in PV_TF32_ARCHS or scan is None:
        return None
    pv_scan, pv_tail = PV_TF32_SCANS.get(scan), PV_TF32_TAILS.get(tail)
    if (
        pv_scan is None
        or pv_tail is None
        or not (_available(pv_scan, arch) and _available(pv_tail, arch))
    ):
        return None
    return pv_scan, pv_tail


def _pv_tf32_split_route(arch: str, segs) -> bool:
    """Whether the split route on the tcgen05 pass 2 serves the adjoint table ``segs`` of a one-wave split on
    ``arch``: its pre-scan (``sdt_prescan``) and the stitch delivered, the table's segments within the pre-scan's
    chunks."""
    _scan, _vb, pre, pre_threads = _scan_stages("dhu", segs.scan_config, arch)
    return (
        pre is not None
        and _available("stitch", arch)
        and _available(sdt_prescan(arch), arch)
        and segs.segment_len <= pre_threads
    )


# The one-wave split of a call with a final-state gradient whose table the pv_tf32 split route cannot take
# (:func:`_pv_tf32_split_route`): with PV_TF32 and MODES_DV_LO on, every walk of the split (dhu_tc2_dvl32_modes) runs
# as dhu_tc2_dvl32_modes_dvlo, which also writes dv2's low word on the rows of its tape entries, and the tail as its
# MODES_DV_LO_TAILS twin, which adds that word; the summaries (dhu_tc2_dvl32_gm) and the composition write no tape and
# stay.  The same pieces, launches and order as the 0.2.8 split.
MODES_DV_LO: bool = True
MODES_DV_LO_TAILS: dict[str, str] = {
    "tail": "tail_dvlo",
    "tail_bf16": "tail_bf16_dvlo",
    "tail_g2_f32x": "tail_g2_f32x_dvlo",
    "tail_g2_f32x_bf16": "tail_g2_f32x_bf16_dvlo",
    "tail_g3_f32x": "tail_g3_f32x_dvlo",
    "tail_g3_f32x_bf16": "tail_g3_f32x_bf16_dvlo",
}
MODES_DV_LO_WALK = "dhu_tc2_dvl32_modes_dvlo"
# The dvlo walk's seed_lo build: a seeded entry (dht, or the end adjoint a composition wrote) also reads its FP32 seed
# as a second BF16 word in its first step (the low word's product added to P_v in FP32), which brings dv within the
# BF16 naive tier on split tables where the dvlo walk misses it.  Every split route but M-share walks it in the dvlo
# walk's place (:func:`_adjoint_split_walk`): the rule depends on a piece's seed alone, so the one-wave and the
# two-wave route keep equal bits.  M-share (:func:`_m_share_split_walk`) keeps the dvlo walk, its time and its bits:
# its dv meets the tier without the low word.
MODES_SEED_LO_WALK = "dhu_tc2_dvl32_modes_dvlo_slo"


def modes_dv_lo_stages(arch: str, tail: str) -> tuple[str, str] | None:
    """The ``(walk, tail)`` stages of the one-wave split of a call with a final-state gradient on ``arch`` whose tail
    stage is ``tail``: the dvlo walk and ``tail``'s dvlo twin (a split route other than M-share walks the dvlo walk's
    seed_lo build, :data:`MODES_SEED_LO_WALK`); ``None`` when :data:`PV_TF32` or :data:`MODES_DV_LO` is off, ``arch``
    is not in ``PV_TF32_ARCHS`` or a walk or the tail has no record there (the call keeps the 0.2.8 programs)."""
    if not (PV_TF32 and MODES_DV_LO) or arch not in PV_TF32_ARCHS:
        return None
    lo_tail = MODES_DV_LO_TAILS.get(tail)
    if lo_tail is None or not (
        _available(MODES_DV_LO_WALK, arch)
        and _available(MODES_SEED_LO_WALK, arch)
        and _available(lo_tail, arch)
    ):
        return None
    return MODES_DV_LO_WALK, lo_tail


@cache
def _sdt_constants(arch: str) -> tuple[float, float] | None:
    """``(sdt_gain, sdt_min_saving)`` of the ``dhu_tc2`` record's ``select`` for ``arch`` (``None``: none)."""
    for found in cake_jit.MODULES.values():
        if found["stage"] == "dhu_tc2" and arch in found["arches"]:
            const = (found.get("select") or {}).get(arch)
            if const is None or any(key not in const for key in SDT_CONSTANTS):
                return None
            return float(const["sdt_gain"]), float(const["sdt_min_saving"])
    return None


def sdt_pricing(chunks, segment_len: int, num_v_heads: int, device_index: int) -> dict:
    """The rule's two sides for pass 2 of a split ``SDT_CONFIG`` plan of ``segment_len`` chunks over ``chunks`` (chunks
    per sequence); ``select`` is the answer."""
    arch = cake_backend.device_arch(int(device_index))
    sm_count, _smem, _major = _device_props(device_index)
    splits = tuple(max(1, -(-int(c) // int(segment_len))) for c in chunks)
    n_tc = sum(splits) * int(num_v_heads)
    rec: dict[str, Any] = {
        "arch": arch,
        "segment_len": int(segment_len),
        "segments": sum(splits),
        "tc2_ctas": n_tc,
    }
    found, sdt = _dhu_tc_constants(arch), _sdt_constants(arch)
    if found is None or sdt is None:
        rec["missing_constants"] = True
        rec["select"] = False
        return rec
    const = dict(found)
    gain, min_saving = sdt
    vb, ks = SDT_CONFIG
    reg_units = SCAN_STEP_FACTOR[SDT_CONFIG] * _scan_makespan(chunks, splits, int(num_v_heads) * (HEAD_DIM // vb),
                                                              sm_count, _scan_residency("dhu", vb, ks, device_index))  # fmt: skip
    steps_tc = _scan_makespan(chunks, splits, int(num_v_heads), sm_count, 1)
    n = min(n_tc, sm_count)
    low = DHU_TC_LOW_RESIDENT
    t_n = const["t_lat"] + (const["t_full"] - const["t_lat"]) * min(
        max((n - low) / (sm_count - low), 0.0), 1.0
    )
    tiles = sum(chunks) * int(num_v_heads)
    t_dvl = tiles * const["c_dvl"] / sm_count
    t_tc2, t_reg2 = steps_tc * t_n, reg_units * const["t_unit"] + t_dvl
    rec.update(steps_tc=steps_tc, t_n=t_n, T_tc2=t_tc2, reg2_units=reg_units, T_dvl=t_dvl, T_reg2=t_reg2,
               saving=t_reg2 - t_tc2, gain=gain, min_saving=min_saving)  # fmt: skip
    rec["select"] = t_tc2 <= gain * t_reg2 and t_reg2 - t_tc2 >= min_saving
    return rec


def _sdt_selected(meta: ChunkMeta, segs: SegmentTable, num_v_heads: int, device_index: int, options: ChainOptions,
                  arch: str) -> bool:  # fmt: skip
    """Whether a split adjoint plan runs pass 2 on ``dhu_tc2``: a split ``SDT_CONFIG`` plan of a host-built table,
    the ``dhu_scan`` pin, else the rule (see above)."""
    if options.dhu_scan == "reg" or meta.seq_lens is None:
        return False
    if not (segs.segment_len > 0 and segs.num_segments > meta.num_seqs):
        return False
    if tuple(segs.scan_config) != SDT_CONFIG or not (
        _available("dhu_tc2", arch) and _available(SDT_PRESCAN, arch)
    ):
        return False
    if options.dhu_scan == "tc":
        return True
    key = (meta.seq_lens, int(num_v_heads), int(device_index), int(segs.segment_len))
    hit = _SDT_AUTO.get(key) if options.host_cache else None
    if hit is None:
        chunks = tuple(-(-int(x) // CHUNK) for x in meta.seq_lens)
        hit = bool(
            sdt_pricing(chunks, segs.segment_len, num_v_heads, device_index)["select"]
        )
        if options.host_cache:
            if len(_SDT_AUTO) >= _SDT_AUTO_LIMIT:
                del _SDT_AUTO[next(iter(_SDT_AUTO))]
            _SDT_AUTO[key] = hit
    return hit


# --------------------------------------------------------------------------- #
# the adjoint table priced for dhu_tc2 (host route)
# --------------------------------------------------------------------------- #
# The register planner prices the adjoint table for the register scans (two CTAs per (segment, value head) at
# ``v_block`` 64, their step and co-residency factors); the pass-2 rules then run ``dhu_tc2`` on THAT table.  With
# ``TC_PLAN`` a host-built table without plan pins whose planner configuration is ``SDT_CONFIG`` may instead take the
# table priced for ``dhu_tc2`` itself.  Candidates: the serial table and the ``SDT_CONFIG`` split tables of ``L``
# chunks (``MIN_SEGMENT_CHUNKS`` to the pre-scan capacity), each priced (microseconds) T = makespan(segments x HV CTAs,
# one per SM) x t(n) (the ``dhu_tc2`` interpolation of :func:`sdt_pricing` over ``TC_PLAN_STEP``) + the register
# planner's pre-scan and stitch terms x ``t_unit`` + the ``dv_local`` tiles of the pre-scan's warm-up window.  The planner's table is priced
# in the form its rules run (tcgen05, or the register pass with ``dv_local``), and the cheapest candidate replaces it
# when it saves at least ``TC_PLAN_MIN_SAVING`` us and a fraction ``1 - TC_PLAN_GAIN``; the backward then runs the
# candidate on ``dhu_tc2``.  A serial planner table that the two-stream rule groups (:func:`two_stream_split`) keeps
# its form: its scan overlaps the tail (the R form), which the pricing does not credit.  Another table moves the warm-up truncation and the stitch points, so the bits follow the
# plan: plan pins keep the planner's table.
TC_PLAN = True
TC_PLAN_GAIN = 0.95
TC_PLAN_MIN_SAVING = 10.0
# (gain, min_saving) of an architecture in place of (TC_PLAN_GAIN, TC_PLAN_MIN_SAVING) (:func:`tc_plan_thresholds`).
# R200 measured the priced table against the planner's (backward, det-vs-nondet bench): faster at 4.2-5.6 us priced
# savings (r07 -3.2 %, (2, 6) -2.6 %, P1 -0.9 %), slower at 0.9 us ((8, 24) +0.35 %).
TC_PLAN_SELECT = {"sm_107a": (1.0, 2.0)}
# The dhu_tc2 step time (microseconds) at low and full residency that prices these tables, measured (CUPTI kernel
# durations of L = 64 tables, 3 to 288 CTAs: B200 2.32-2.44, GB300 2.15-2.26 per step); an architecture not listed takes
# the dhu_tc2 record's t_lat / t_full.
TC_PLAN_STEP = {"sm_100a": (2.35, 2.44), "sm_103a": (2.17, 2.25)}
# The table of a backward whose final state receives a gradient (:func:`dht_plans`) prices the pre-scan of a split
# candidate as the deterministic package prices it: the pre-scan of a split table scans each segment but one of its
# sequence until the decay sum passes ``warmup_thresh_log2``, so a value head that decays slowly scans its whole
# segment, and the launch lasts as long as its slowest CTA.  On an architecture listed here that price is
# (microseconds) ``fixed`` + the longest pre-scanned segment x ``step`` x w, w = 1 while its CTAs (pre-scanned segments
# x HV x HEAD_DIM / v_block) fit one per SM, else ``co_resident`` x their rounds of two per SM, and a split candidate is
# admissible only if its dhu_tc2 CTAs (segments x HV) fit one per SM (measured on B200 and GB300: CUPTI kernel sums of
# the pre-scan, dhu_tc2 and stitch of pinned tables of 11000 / 12000 / 9768 tokens over H = 1 to 8 value-head groups of
# three, per-head decay rates 1e-4 to 1 per token; every measured table of two rounds was slower than the best table of
# one).  Fast decay in every head ends the pre-scan within a few chunks, so these prices then over-state the split
# tables.  An architecture not listed keeps the warm-up price and every candidate; every other table of this package
# (``tc_plan_pricing`` without ``dht``) keeps the warm-up price too.
TC_PLAN_PRESCAN = {"sm_100a": (10.0, 2.95, 1.55), "sm_103a": (25.0, 2.5, 1.55)}
# The devices and layouts (arch, SMs, H, HV, chunks per sequence in the caller's order) whose final-state gradient's
# table takes the warm-up price in place of ``TC_PLAN_PRESCAN``, keeping its one-round admission (:func:`tc_plan_pricing`
# with ``warmup``).  Listed: H = 8, HV = 24 over 11000 / 12000 / 9768 tokens (172 / 188 / 153 chunks), where that price
# gives the split table of 128-chunk pieces (two per sequence; the segment maps, the stitch and the vtape walk) in place
# of the serial table of ``TC_PLAN_PRESCAN``.  Measured on B200 and GB300 on that layout with a final-state gradient,
# FP32 beta and the state kept: that table was faster on every measured row, the backward, the forward + backward and
# the checkpointed step, eager and in a CUDA graph, under fast-decay, initial-training and slow gates, and the backward
# under four more regimes up to every pre-scan running its exact form (B200 166-359 us, GB300 154-320 us); of the
# pinned piece lengths 16, 32, 64 and 128 the backward in a CUDA graph was fastest at 128.  GB200 plans that table as
# GB300 does (the same SM count; not timed).  R200 runs its own split table (``CHAIN_PLAN``) and is not listed; neither
# is any other layout of that head shape (not timed).
DHT_WARMUP_FORMS = frozenset(
    (arch, sm_count, 8, 24, (172, 188, 153))
    for arch, sm_count in (("sm_100a", 148), ("sm_103a", 152), ("sm_100a", 152))
)


def tc_plan_thresholds(arch: str) -> tuple[float, float]:
    """``(gain, min_saving)`` that select the tc-priced adjoint table on ``arch``."""
    return TC_PLAN_SELECT.get(arch, (TC_PLAN_GAIN, TC_PLAN_MIN_SAVING))


def _tc_table_price(
    chunks,
    num_v_heads: int,
    segment_len: int,
    sm_count: int,
    const: dict,
    pre_residency: int,
    prescan: tuple[float, float, float] | None = None,
    stitch_first: bool = False,
) -> dict:
    """The priced ``dhu_tc2`` form of one adjoint table (``segment_len`` 0 or not below the longest sequence: serial);
    ``prescan`` the architecture's ``TC_PLAN_PRESCAN`` constants (``None``: the warm-up price); ``stitch_first``: the
    warm-up price adds the stitch terms to each other before the pre-scan's (the final-state gradient's table,
    :func:`dht_plans`: the deterministic package's sum), else in turn (this package's other tables)."""
    if segment_len <= 0 or max(chunks) <= segment_len:
        splits = (1,) * len(chunks)
    else:
        splits = tuple(max(1, -(-int(n) // int(segment_len))) for n in chunks)
    ctas = sum(splits) * int(num_v_heads)
    steps = _scan_makespan(chunks, splits, int(num_v_heads), sm_count, 1)
    low = DHU_TC_LOW_RESIDENT
    n = min(ctas, sm_count)
    t_n = const["t_lat"] + (const["t_full"] - const["t_lat"]) * min(
        max((n - low) / (sm_count - low), 0.0), 1.0
    )
    extra = 0.0
    if max(splits) > 1:
        tails = sum(k - 1 for k in splits) * int(num_v_heads)
        pre_ctas = tails * (HEAD_DIM // SDT_CONFIG[0])
        stitch = STITCH_FIXED_CHUNKS + STITCH_COPY_CHUNKS * (max(splits) - 1)
        if prescan is not None:
            fixed, step, co_resident = prescan
            pre_steps = max(
                -(-int(c) // k) for c, k in zip(chunks, splits, strict=True) if k > 1
            )
            rounds = (
                1.0
                if pre_ctas <= sm_count
                else co_resident * -(-pre_ctas // (2 * sm_count))
            )
            extra = fixed + pre_steps * step * rounds + stitch * const["t_unit"]
        else:
            pre = (
                PRESCAN_WARMUP_CHUNKS * PRESCAN_STEP_FACTOR * SCAN_STEP_FACTOR[SDT_CONFIG]
                * _wave_factor(pre_ctas, sm_count, pre_residency)
            )  # fmt: skip
            units = (
                pre + stitch
                if stitch_first
                else pre + STITCH_FIXED_CHUNKS + STITCH_COPY_CHUNKS * (max(splits) - 1)
            )
            extra = (
                units * const["t_unit"]
                + tails * PRESCAN_WARMUP_CHUNKS * const["c_dvl"] / sm_count
            )
    return {"segment_len": int(segment_len) if max(splits) > 1 else 0, "segments": sum(splits), "ctas": ctas,
            "steps": steps, "T_tc2": steps * t_n, "T_extra": extra, "T": steps * t_n + extra}  # fmt: skip


@lru_cache(maxsize=1024)
def _tc_plan_memo(
    chunks: tuple[int, ...],
    num_v_heads: int,
    device_index: int,
    plan: ScanPlan,
    props,
    arch: str,
    _gain: float,
    _min_saving: float,
    prescan: tuple[float, float, float] | None = None,
    stitch_first: bool = False,
    one_round: bool = False,
) -> dict:
    rec: dict[str, Any] = {
        "arch": arch,
        "select": False,
        "planner": [list(plan.config), plan.segment_len],
    }
    found = _dhu_tc_constants(arch)
    if found is None or tuple(plan.config) != SDT_CONFIG:
        return rec
    if not (_available("dhu_tc2", arch) and _available(SDT_PRESCAN, arch)):
        return rec
    const = dict(found)
    if arch in TC_PLAN_STEP:
        const["t_lat"], const["t_full"] = TC_PLAN_STEP[arch]
    sm_count = props[0]
    pre_res = _scan_residency("dhu", *SDT_CONFIG, device_index)
    serial = plan.segment_len <= 0 or max(chunks) <= plan.segment_len
    price = (sm_count, const, pre_res, prescan, stitch_first)
    at = _tc_table_price(chunks, num_v_heads, 0 if serial else plan.segment_len, *price)
    if serial:
        rule = dhu_tc_pricing(chunks, num_v_heads, device_index)
        plan_t = (
            at["T"] if rule.get("select") else min(at["T"], rule.get("T_reg", math.inf))
        )
    else:
        rule = sdt_pricing(chunks, plan.segment_len, num_v_heads, device_index)
        plan_t = (
            at["T"]
            if rule.get("select")
            else at["T_extra"] + rule.get("T_reg2", math.inf)
        )
    cap = _prescan_capacity("dhu", SDT_CONFIG)
    cands = [_tc_table_price(chunks, num_v_heads, 0, *price)]
    for seg_len in range(MIN_SEGMENT_CHUNKS, min(cap, max(chunks) - 1) + 1):
        cand = _tc_table_price(chunks, num_v_heads, seg_len, *price)
        if (
            (prescan is not None or one_round)
            and cand["segment_len"]
            and cand["ctas"] > sm_count
        ):
            continue  # TC_PLAN_PRESCAN, DHT_WARMUP_FORMS: a split table runs its dhu_tc2 CTAs in one round
        cands.append(cand)
    best = min(cands, key=lambda c: (c["T"], -c["segment_len"]))
    rec.update(plan_T=plan_t, best=best, saving=plan_t - best["T"])
    rec["select"] = bool(
        best["segment_len"] != (0 if serial else plan.segment_len)
        and plan_t - best["T"] >= _min_saving
        and best["T"] <= _gain * plan_t
    )
    rec["segment_len"] = best["segment_len"]
    return rec


def tc_plan_pricing(
    chunks,
    num_v_heads: int,
    device_index: int,
    plan: ScanPlan,
    *,
    dht: bool = False,
    warmup: bool = False,
) -> dict:
    """The adjoint table priced for ``dhu_tc2`` against the planner's ``plan`` for a host layout of ``chunks`` (chunks
    per sequence); ``select`` is the answer and ``segment_len`` the table (0: serial).  See above.  ``dht``: the table
    of a backward whose final state receives a gradient (:func:`dht_plans`), priced with ``TC_PLAN_PRESCAN``, or with
    ``warmup`` (a layout of ``DHT_WARMUP_FORMS``) with the warm-up price and the one-round admission."""
    arch = cake_backend.device_arch(int(device_index))
    gain, min_saving = tc_plan_thresholds(arch)
    prescan = None if warmup else TC_PLAN_PRESCAN.get(arch)
    return dict(
        _tc_plan_memo(
            tuple(int(c) for c in chunks),
            int(num_v_heads),
            int(device_index),
            plan,
            _device_props(int(device_index)),
            arch,
            gain,
            min_saving,
            *((prescan, True, warmup) if dht else ()),
        )  # fmt: skip
    )


# --------------------------------------------------------------------------- #
# deeper split tables priced for the tcgen05 chains (fwd_ho, dhu_tc2), per architecture
# --------------------------------------------------------------------------- #
# The register planner prices the forward table for the register scans (``HEAD_DIM / v_block`` CTAs per (segment, value
# head), two per SM), but ``fwd_ho`` runs it with one CTA per (segment, value head) and one per SM; the adjoint table
# that ``TC_PLAN`` keeps can likewise stay shallower than the ``dhu_tc2`` chain needs on a device with many SMs.  With
# ``TC_PLAN`` (False keeps the planner's tables in both directions), on an architecture of ``CHAIN_PLAN``, a host-built
# table without plan pins whose scan the two-stream rule does not group may take a DEEPER ``SDT_CONFIG`` split table
# (more segments than the chosen table) for each direction, priced with the architecture's measured constants
# (microseconds): T = makespan(segments x HV CTAs, one per SM) x t(n), t(n) = t_lat + (t_full - t_lat) x clamp((n - 48)
# / (SMs - 48), 0, 1) for n = min(CTAs, SMs) resident, plus, for a split table, ``fixed`` + ``per_segment`` x (most
# segments of a sequence - 1) + ``per_wave`` x the pre-scan's waves (segments x HV x 2 HEAD_DIM / v_block CTAs over 2 x
# SMs).  The cheapest deeper table replaces the chosen one when it saves at least ``min_saving`` and prices at most
# ``gain`` x the chosen table; the forward then runs the pre-scan, the stitch and ``fwd_ho`` on it, the backward the
# fused pre-scan, the stitch and ``dhu_tc2``.  The constants are R200 measurements (212 SMs, ``fwd_ho`` / ``dhu_tc2``
# step times of serial tables of 48 to 208 CTAs, split costs fitted to pinned split tables of 12 rows; the fit's error
# per table: forward median 1.8 %, up to 11.7 % on the 6-sequence (2, 6) pack, adjoint 0.9 %, up to 4.7 %, hence
# ``gain`` 0.95); an architecture not listed keeps its tables.  Another table moves the segment boundaries, so the bits
# follow the plan (plan pins keep the planner's tables).  On an architecture of ``FWD_HO_VH2_ARCHS`` the forward prices a
# table whose launch runs the value-half split (:func:`fwd_ho_vh2_engaged`: twice its segments x HV CTAs fit one round)
# with its chain term scaled by ``FWD_HO_VH2_STEP``, the split's chain time over ``fwd_ho``'s on the same table (R200,
# 216 SMs, the 96-CTA table of one 16384-token sequence over 16 value heads: 61.44 against 81.76 us, 0.7515); the
# deeper tables the split does not fit keep the ``fwd_ho`` price.
CHAIN_PLAN_CONSTANTS = ("t_lat", "t_full", "fixed", "per_segment", "per_wave")
CHAIN_PLAN: dict[str, dict[str, Any]] = {
    "sm_107a": {
        "fwd": (1.77, 2.31, 0.0, 1.7, 6.5),
        "bwd": (1.66, 1.88, 0.0, 0.6, 10.8),
        "gain": 0.95,
        "min_saving": 2.0,
    },
}
FWD_HO_VH2_STEP = 0.75


def _chain_table_price(
    chunks,
    num_v_heads: int,
    segment_len: int,
    sm_count: int,
    const: tuple,
    vh2: float = 1.0,
) -> float:
    """The priced tcgen05 chain of one table (``segment_len`` 0 or not below the longest sequence: serial); ``vh2``
    scales the chain term of a table whose launch runs the value-half split (:func:`fwd_ho_vh2_engaged`)."""
    t_lat, t_full, fixed, per_segment, per_wave = const
    if segment_len <= 0 or max(chunks) <= segment_len:
        splits = (1,) * len(chunks)
    else:
        splits = tuple(max(1, -(-int(n) // int(segment_len))) for n in chunks)
    ctas = sum(splits) * int(num_v_heads)
    steps = _scan_makespan(chunks, splits, int(num_v_heads), sm_count, 1)
    n = min(ctas, sm_count)
    low = DHU_TC_LOW_RESIDENT
    t_n = t_lat + (t_full - t_lat) * min(max((n - low) / (sm_count - low), 0.0), 1.0)
    extra = 0.0
    if max(splits) > 1:
        pre_ctas = ctas * (2 * HEAD_DIM // SDT_CONFIG[0])
        extra = (
            fixed
            + per_segment * (max(splits) - 1)
            + per_wave * -(-pre_ctas // (2 * sm_count))
        )
    chain = steps * t_n
    if vh2 != 1.0 and fwd_ho_vh2_engaged(sum(splits), num_v_heads, sm_count):
        chain *= vh2
    return chain + extra


@lru_cache(maxsize=1024)
def _chain_plan_memo(
    kind: str,
    chunks: tuple[int, ...],
    num_v_heads: int,
    segment_len: int,
    sm_count: int,
    arch: str,
    const: tuple,
    gain: float,
    min_saving: float,
    vh2: float,
) -> dict:
    current = 0 if segment_len <= 0 or max(chunks) <= segment_len else int(segment_len)
    segments = sum(max(1, -(-int(n) // current)) if current else 1 for n in chunks)
    plan_t = _chain_table_price(chunks, num_v_heads, current, sm_count, const, vh2)
    rec: dict[str, Any] = {
        "arch": arch,
        "kind": kind,
        "select": False,
        "segment_len": current,
        "plan_T": plan_t,
    }
    best = None
    for seg_len in range(MIN_SEGMENT_CHUNKS, min(_prescan_capacity("dhu" if kind == "bwd" else "fwd_h", SDT_CONFIG),
                                                    max(chunks) - 1) + 1):  # fmt: skip
        if sum(max(1, -(-int(n) // seg_len)) for n in chunks) <= segments:
            continue  # deeper tables only
        t = _chain_table_price(chunks, num_v_heads, seg_len, sm_count, const, vh2)
        if best is None or t < best[1]:
            best = (seg_len, t)
    if best is None:
        return rec
    rec.update(best={"segment_len": best[0], "T": best[1]}, saving=plan_t - best[1])
    if plan_t - best[1] >= min_saving and best[1] <= gain * plan_t:
        rec.update(select=True, segment_len=best[0])
    return rec


def chain_plan_pricing(
    kind: str, chunks, num_v_heads: int, device_index: int, plan: ScanPlan
) -> dict:
    """``kind`` ``"fwd"`` (the ``fwd_ho`` chain) or ``"bwd"`` (``dhu_tc2``): the deeper split table priced for that
    chain against ``plan`` for a host layout of ``chunks`` (chunks per sequence) on the device's architecture;
    ``select`` is the answer and ``segment_len`` the table; on an architecture of ``FWD_HO_VH2_ARCHS`` a forward table
    whose launch runs the value-half split is priced as that split (``FWD_HO_VH2_STEP``).  An architecture without
    ``CHAIN_PLAN`` constants never selects.  See above."""
    arch = cake_backend.device_arch(int(device_index))
    found = CHAIN_PLAN.get(arch)
    if found is None:
        return {
            "arch": arch,
            "kind": kind,
            "select": False,
            "segment_len": int(plan.segment_len),
        }
    return dict(
        _chain_plan_memo(
            kind,
            tuple(int(c) for c in chunks),
            int(num_v_heads),
            int(plan.segment_len),
            _device_props(int(device_index))[0],
            arch,
            tuple(float(x) for x in found[kind]),
            float(found["gain"]),
            float(found["min_saving"]),
            FWD_HO_VH2_STEP if kind == "fwd" and arch in FWD_HO_VH2_ARCHS else 1.0,
        )  # fmt: skip
    )


# --------------------------------------------------------------------------- #
# the split adjoint plan beside a group of three's cluster tail on two streams (the R form over segments), per
# architecture
# --------------------------------------------------------------------------- #
# On an architecture of ``SPLIT_R_FORM``, a call of a value-head group of three whose backward tail is a cluster tail
# (``tail_g3_f32x``, or the pinned ``tail_g3``) runs
# the ``dhu_tc2`` pass 2 of a split adjoint plan as two groups of segments where :func:`two_stream_split` groups them
# (:func:`sequence_groups` with ``split_adjoint``): the caller's stream runs group A (the full rounds), then the fused
# tail of its chunks while a side stream runs group B (the partial round), then the tail of the rest.  The
# deterministic package runs the same form on every split table beside ``tail_g3``.  On a host-built table without
# plan pins (and without a ``dhu_scan`` pin), a planner's split adjoint table that this form groups, with its pass 2 on
# ``dhu_tc2`` (the ``sdt_pricing`` rule), keeps its form: ``TC_PLAN`` and ``CHAIN_PLAN`` do not replace it (their
# pricing does not credit the overlap with the tail), as a serial table that the two-stream rule groups keeps its form.
# Measured on R200 (212 SMs, one process, sustained protocol): the backward of the (16, 48) head pair on this form of
# its planner table (94-chunk segments, 6 segments, groups of 4 + 2) took 1.3261 ms in the deterministic package,
# against 1.3454 ms on this package's tc-priced table (46-chunk segments, 13 segments, one stream).  On B200 and GB300
# (FP32 beta, one process per GPU, both arm orders) the (2, 6) head pair over six packed sequences (241,817 tokens)
# took 2.8153 ms fwd+bwd on GB300 on this form (110-chunk segments, 37 segments, groups of 25 + 12) against 2.8271 ms
# on the tc-priced table (49 segments, one stream), and 3.1311 against 3.1337 ms on B200 (groups of 24 + 13; sustained
# protocol, within its noise).  The architectures not listed run one stream there.
SPLIT_R_FORM: tuple[str, ...] = ("sm_100a", "sm_103a", "sm_107a")


def _split_r_groups(arch: str, group: int | None, options: ChainOptions) -> bool:
    """Whether a call on ``arch`` of value-head group ``group`` groups the segments of a split adjoint table (the R
    form beside a group of three's cluster tail; :func:`sequence_groups` with ``split_adjoint``)."""
    return (
        arch in SPLIT_R_FORM
        and group == 3
        and GROUP_TAILS.get(tail_form(1, 3, options.tail, arch=arch)) == 3
    )


def split_r_form(
    chunks,
    num_v_heads: int,
    group: int | None,
    device_index: int,
    plan: ScanPlan,
    options: ChainOptions,
) -> bool:
    """Whether a host layout of ``chunks`` (chunks per sequence) keeps the planner's adjoint table ``plan`` for the R
    form of a split plan beside a group of three's cluster tail (see above): the device's architecture in
    ``SPLIT_R_FORM``, a value-head group ``group`` of three with a cluster tail, no plan or ``dhu_scan`` pin, a split
    ``SDT_CONFIG`` table whose pass 2 the ``sdt_pricing`` rule runs on ``dhu_tc2`` and whose segments
    :func:`two_stream_split` groups.  Both stream counts keep the same table (``streams=1`` runs it on one stream: the
    same bits)."""
    index = int(device_index)
    arch = cake_backend.device_arch(index)
    if not _split_r_groups(arch, group, options):
        return False
    if options.pins != (None, None) or options.dhu_scan is not None:
        return False
    seg_len = int(plan.segment_len)
    if tuple(plan.config) != SDT_CONFIG or seg_len <= 0 or max(chunks) <= seg_len:
        return False
    if not (_available("dhu_tc2", arch) and _available(SDT_PRESCAN, arch)):
        return False
    segments = sum(max(1, -(-int(n) // seg_len)) for n in chunks)
    if two_stream_split(segments, int(num_v_heads), _device_props(index)[0]) is None:
        return False
    return bool(sdt_pricing(tuple(chunks), seg_len, int(num_v_heads), index)["select"])


# --------------------------------------------------------------------------- #
# the one-wave split of the adjoint walk (exact, independent of the gates)
# --------------------------------------------------------------------------- #
# On the architectures of ADJOINT_SPLIT_ARCHS a host-built table splits each long sequence's adjoint walk into pieces
# of at most ``L`` chunks (:func:`bwd_piece_table`, or :func:`bwd_one_wave_table` on a one-stream wave 1 of a device of
# ONE_WAVE_TABLE_DEVICES; the bounds of :func:`segment_bounds`) and runs it with the
# ``dhu_tc2_dvl32`` forms.  The caller's stream: ``dhu_tc2_dvl32_modes`` walks each sequence's last piece from ``dht``
# with its tapes.  A side stream: ``dhu_tc2_dvl32_gm`` walks the affine map ``[B | M]`` of every piece but each
# sequence's first (``B`` from zero, ``M`` from the identity) under its warm-up bound (mode SPLIT_WARM, the register
# pre-scan's bound and threshold :func:`warmup_thresh_log2`: where the running sum of a piece's log2 chunk decays from
# its start falls below the threshold before its end, the map keeps only the chunks up to there, ``B`` alone, and
# writes ``seg_flag`` 0; elsewhere the whole piece and 1); the stitch composes every other piece's end adjoint from
# ``dht`` with those flags; ``dhu_tc2_dvl32_modes`` walks those pieces from their end adjoints with their tapes, the
# first piece storing ``dh0``; the side stream is joined back.  A sequence of one piece is walked whole from ``dht``.
# The end adjoints come from the stitch (3xBF16 products, about 16 mantissa bits per step); ``piece_chain`` (FP32 FFMA,
# one dot product per element and step, slower) is the FP32 composition a caller selects through
# ADJOINT_CHAIN_STAGES.  Every chunk's walk is the serial walk's from its end adjoint, which the split computes up to
# that composition's rounding and the warm-up bound's truncation (the pre-scan route's).  The plan and its price do
# not depend on the gates (:func:`adjoint_split_pricing` prices every map at its whole piece); the maps' time does.
ADJOINT_SPLIT_ARCHS: frozenset[str] = frozenset({"sm_100a", "sm_103a", "sm_107a"})
ADJOINT_SPLIT_STAGES = ("dhu_tc2_dvl32_modes", "dhu_tc2_dvl32_gm")
# the stages that compose the end adjoints, in preference order
ADJOINT_CHAIN_STAGES = ("stitch", "piece_chain")
# M-share (:func:`cake_plan.m_share`): on these architectures, a call whose forward runs the split forward and whose
# backward runs this split on the same piece table, where the plan prices it, keeps the forward's segment state on its
# tape (``"m_share"``: each middle piece's map ``[B | M]``, M as the forward applies it); wave 1 then walks the middle
# pieces from zero for their start adjoint alone (``dhu_tc2_dvl32_modes``, mode ``SPLIT_OUT``) into the B half of that
# state, and ``stitch_mt`` (the stitch's ``transpose_m`` build: ``x -> M^T x + B``, the adjoint of the forward's map)
# composes the end adjoints.  The adjoint's own map (``dhu_tc2_dvl32_gm``) is not walked.  ``M_SHARE_ONE_LAUNCH``:
# wave 1 as one launch of the walk form over the last pieces' and the middle pieces' entries (no fork), else the
# middle pieces' walks take the summaries' place beside the last pieces' walks (the same kernels and bits).  The
# backward of a call with BF16 beta whose final state receives a gradient on a kept state does not read those maps
# (:func:`split_a_m_share`).
M_SHARE_ARCHS: frozenset[str] = frozenset({"sm_100a", "sm_103a"})
M_SHARE_STAGES = ("dhu_tc2_dvl32_modes", "stitch_mt")
M_SHARE_ONE_LAUNCH = False
# The one-wave route of the split (:func:`_adjoint_split_walk`): on an architecture of ONE_WAVE_SPLIT_ARCHS whose
# composer is the stitch, a table whose pieces all fit one wave beside one another (pieces x HV <= SMs) runs the
# summaries, the stitch and ONE walk of every piece from the stitched end adjoints on the caller's stream (the stitch
# writes the end adjoint of each sequence's last piece too: its ``dht`` row, or zeros).  The two-stream route walks
# the last pieces beside the summaries instead, which the walk of the other pieces then waits for; where every piece
# fits one wave that overlap buys no device time (the summaries take at least as long), while the fork, the stream
# switches and the join hold the device idle on the host.  The same kernels and bits as the two-stream route.
ONE_WAVE_SPLIT_ARCHS: frozenset[str] = frozenset({"sm_100a", "sm_103a", "sm_107a"})
# The one-wave table of a one-stream wave 1, by (architecture, SM count): where wave 1 runs on the caller's stream
# (:func:`adjoint_split_pricing`'s ``one_stream``) its summaries, last pieces' walks, stitch and other pieces' walks run
# in series, two walks of about ``L`` chunks.  Where the pieces of :func:`bwd_piece_table` do not fit one wave, a device
# of ONE_WAVE_TABLE_DEVICES takes the longer pieces of :func:`bwd_one_wave_table`, at which every piece of every value
# head fits one wave (``one_wave_len``), and the one-wave route above (one walk of every piece), where that prices no
# higher than the series and the table it builds fits one wave.  Measured on the two 152-SM Grace-host boards: GB300
# at the group-of-three pair rows of HV 3 and 6, GB200 at HV 6 (its HV 3 rows take the form of
# cake_plan.ADJOINT_FORMS).  Elsewhere the piece table stays (B200 and R200 run no wave 1 on one stream; B300 is not
# measured).
ONE_WAVE_TABLE_DEVICES: frozenset[tuple[str, int]] = frozenset(
    {("sm_100a", 152), ("sm_103a", 152)}
)
# the mode bits of an entry of the forms (``seg_mode``): seed the walk from ``dht`` (row of the segment, or of its
# sequence with SPLIT_SEED_SEQ), write the dh / dv2 tapes, store the adjoint at the segment's start into the B half of
# ``seg_state`` (the stitch's layout), bound a summary (``dhu_tc2_dvl32_gm``) by the warm-up and write its seg_flag
SPLIT_SEED, SPLIT_SEED_SEQ, SPLIT_TAPE, SPLIT_OUT, SPLIT_WARM = 1, 2, 4, 8, 16
# Per architecture, microseconds: the step of the walk with its tapes in a full wave (``walk``) and of wave 1, the
# summaries beside the last pieces' walks (``summary``); the step of the serial walk at an empty and at a full wave
# (``serial_low`` / ``serial_full``, interpolated by the fill); the composition's fixed cost and its cost per
# composed piece (``stitch`` / ``stitch_piece``); the split's fixed cost (its extra launches and the stream fork and
# join); the host's cost of wave 1's fork and join (``fork``): where the overlap that the side stream buys, the shorter
# of wave 1's two launches, is at most ``fork``, wave 1 runs on the caller's stream, summaries first (the same kernels
# and bits; the host's fork and join, not the GPU, then decides wave 1's time: measured on GB200's Grace host at the
# group-of-three pair rows).  sm_100a measured on B200 (148 SMs), sm_103a on GB300 (152 SMs; its ``fork`` from the
# pair rows there: one stream at the (1, 3) and (2, 6) pairs, two from (4, 12) on; B300 not measured), sm_107a on R200
# (212 SMs; ``serial_full`` extrapolated from the 144-CTA rows, the fullest serial wave of the bench rows there).
ADJOINT_SPLIT_COSTS: dict[str, dict[str, float]] = {
    "sm_100a": {
        "walk": 2.69,
        "summary": 2.77,
        "serial_low": 2.29,
        "serial_full": 2.72,
        "stitch": 10.5,
        "stitch_piece": 3.0,
        "fixed": 15.0,
        "fork": 0.0,
    },
    "sm_103a": {
        "walk": 2.24,
        "summary": 2.64,
        "serial_low": 2.13,
        "serial_full": 2.19,
        "stitch": 8.8,
        "stitch_piece": 3.1,
        "fixed": 15.0,
        "fork": 65.0,
    },
    "sm_107a": {
        "walk": 2.0,
        "summary": 2.09,
        "serial_low": 1.67,
        "serial_full": 1.7,
        "stitch": 8.1,
        "stitch_piece": 3.4,
        "fixed": 15.0,
        "fork": 0.0,
    },
}
# The cost entries of a device whose SM count differs from the one its architecture's entry was measured on (the same
# keys), by (architecture, SM count): sm_100a on GB200 (152 SMs, Grace host), where wave 1's fork and join cost 65 us
# of host time (wave 1 then runs on one stream at the group-of-three pair rows of HV 3 and 6, on two at HV 12).
ADJOINT_SPLIT_DEVICE_COSTS: dict[tuple[str, int], dict[str, float]] = {
    ("sm_100a", 152): {
        "walk": 2.38,
        "summary": 2.79,
        "serial_low": 2.18,
        "serial_full": 2.42,
        "stitch": 9.3,
        "stitch_piece": 3.1,
        "fixed": 15.0,
        "fork": 65.0,
    },
}


def adjoint_split_costs(arch: str, sm_count: int) -> dict[str, float] | None:
    """The cost entry of ``arch`` on a device of ``sm_count`` SMs: the device's (``ADJOINT_SPLIT_DEVICE_COSTS``) where
    one was measured, else the architecture's (``ADJOINT_SPLIT_COSTS``); ``None`` without either."""
    found = ADJOINT_SPLIT_DEVICE_COSTS.get((arch, int(sm_count)))
    return found if found is not None else ADJOINT_SPLIT_COSTS.get(arch)


def bwd_piece_table(chunks, num_v_heads: int, sm_count: int) -> int | None:
    """The piece length ``L`` (chunks) of the one-wave split of the adjoint walk over sequences of ``chunks`` chunks:
    the smallest ``L`` whose first wave fits one CTA per SM, ``sum_d max(ceil(n_d / L) - 1, 1) * HV <= sm_count`` (a
    sequence of ``P`` pieces puts its last piece and its ``P - 2`` middle pieces in the first wave, a sequence of one
    piece its whole walk); the second wave, ``sum_d (P_d - 1) * HV`` CTAs, fits too.  ``None`` where no ``L`` splits a
    sequence (more sequences x value heads than SMs, or every sequence one piece at the smallest fitting ``L``).
    Depends on the shapes, ``HV`` and the SM count alone: the piece table the forward and the backward share
    (:func:`cake_plan.piece_length`), except on the one-stream rows where :func:`bwd_one_wave_table` applies
    (:data:`ONE_WAVE_TABLE_DEVICES`)."""
    return cake_plan.piece_length(chunks, num_v_heads, sm_count)


def bwd_one_wave_table(chunks, num_v_heads: int, sm_count: int) -> int | None:
    """The piece length ``L`` (chunks) at which every piece of every value head fits one wave: the smallest ``L`` with
    ``sum_d max(ceil(n_d / L), 1) * HV <= sm_count`` (an empty sequence is one piece, as :func:`segment_bounds` builds
    it).  ``None`` where no ``L`` splits a sequence (more sequences x value heads than SMs, or every sequence one piece
    at the smallest fitting ``L``).  The backward's alone (:data:`ONE_WAVE_TABLE_DEVICES`)."""
    chunks = [int(n) for n in chunks]
    hv, sms = int(num_v_heads), int(sm_count)
    if not chunks or hv <= 0 or len(chunks) * hv > sms or max(chunks) < 2:
        return None

    def ctas(length: int) -> int:
        # len(segment_bounds(n, length)) - 1 pieces per sequence
        return sum(max(-(-n // length), 1) for n in chunks) * hv

    lo, hi = 1, max(chunks)  # ctas(max(chunks)) = N x HV fits
    while lo < hi:
        mid = (lo + hi) // 2
        if ctas(mid) <= sms:
            hi = mid
        else:
            lo = mid + 1
    return lo if max(chunks) > lo else None


def adjoint_split_pricing(chunks, num_v_heads: int, sm_count: int, arch: str) -> dict:
    """The one-wave split (:func:`bwd_piece_table`) against the serial table of ``chunks``, both at their full cost
    (:func:`adjoint_split_costs`, microseconds): the split pays wave 1 (its longest last piece or one-piece sequence at
    the walk's step, its longest middle piece at the summary's), the stitch over the most pieces of a sequence, wave 2
    (its longest other piece) and its fixed cost; the serial table pays its longest sequence at the step of its fill.
    ``select`` where the split is cheaper; ``segment_len`` is ``L`` (0 without a split); ``one_stream`` where wave 1
    runs on the caller's stream: it has summaries and the shorter of its two launches is at most the ``fork`` cost.
    Where wave 1 runs on one stream and the pieces do not fit one wave, ``one_stream_us`` prices that route (the
    summaries of every piece but each sequence's first, the last pieces' walks, the stitch and the other pieces' walks
    in series) and ``one_wave_us`` the one-wave route on the pieces of :func:`bwd_one_wave_table` (the summaries of
    every piece but each sequence's first, the stitch and one walk of every piece); ``one_wave_len`` is that table's
    ``L`` where it prices no higher (0 elsewhere).  The other keys do not depend on these."""
    chunks = tuple(int(n) for n in chunks)
    hv, sms = int(num_v_heads), int(sm_count)
    out: dict[str, Any] = {
        "select": False,
        "segment_len": 0,
        "split_us": None,
        "serial_us": None,
        "one_stream": False,
        "one_wave_len": 0,
        "one_wave_us": None,
        "one_stream_us": None,
    }
    costs = adjoint_split_costs(arch, sms)
    if costs is None or not chunks:
        return out
    fill = min(1.0, len(chunks) * hv / sms)
    rounds = -(-len(chunks) * hv // sms)
    step = costs["serial_low"] + (costs["serial_full"] - costs["serial_low"]) * fill
    out["serial_us"] = rounds * max(chunks) * step
    length = bwd_piece_table(chunks, hv, sms)
    if length is None:
        return out
    last = middle = front = summary = count = 0
    pieces = 1
    for n in chunks:
        bounds = segment_bounds(n, length)
        lens = [b - a for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        pieces = max(pieces, len(lens))
        count += len(lens)
        last = max(last, lens[-1])
        if len(lens) > 2:
            middle = max(middle, max(lens[1:-1]))
        if len(lens) > 1:
            front = max(front, max(lens[:-1]))
            summary = max(summary, max(lens[1:]))
    split = (
        max(last * costs["walk"], middle * costs["summary"])
        + costs["stitch"]
        + costs["stitch_piece"] * (pieces - 1)
        + front * costs["walk"]
        + costs["fixed"]
    )
    one_stream = middle > 0 and min(
        last * costs["walk"], middle * costs["summary"]
    ) <= costs.get("fork", 0.0)
    out.update(
        select=split < out["serial_us"],
        segment_len=length,
        split_us=split,
        one_stream=one_stream,
    )
    length1 = (
        bwd_one_wave_table(chunks, hv, sms) if one_stream and count * hv > sms else None
    )
    if length1 is not None:
        # wave 1 on one stream runs its summaries, the last pieces' walks, the stitch and the other walks in series;
        # the one-wave route runs the summaries, the stitch and one walk of every piece (every piece fits one wave);
        # both price the summary launch at its longest piece, every piece of a split sequence but its first
        series = (
            summary * costs["summary"]
            + last * costs["walk"]
            + costs["stitch"]
            + costs["stitch_piece"] * (pieces - 1)
            + front * costs["walk"]
            + costs["fixed"]
        )
        pieces1 = summary1 = walk1 = 0
        for n in chunks:
            bounds = segment_bounds(n, length1)
            lens = [b - a for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
            pieces1, walk1 = max(pieces1, len(lens)), max(walk1, max(lens))
            if len(lens) > 1:
                summary1 = max(summary1, max(lens[1:]))
        wave = (
            summary1 * costs["summary"]
            + costs["stitch"]
            + costs["stitch_piece"] * (pieces1 - 1)
            + walk1 * costs["walk"]
            + costs["fixed"]
        )
        out.update(
            one_stream_us=series,
            one_wave_us=wave,
            one_wave_len=length1 if wave <= series else 0,
        )
    return out


def _adjoint_chain_stage(arch: str) -> str | None:
    """The stage that composes the split's end adjoints on ``arch``: the first of
    ``ADJOINT_CHAIN_STAGES`` delivered."""
    delivered = [stage for stage in ADJOINT_CHAIN_STAGES if _available(stage, arch)]
    return delivered[0] if delivered else None


def _adjoint_form(
    device_index: int, num_v_heads: int, group: int | None, options: ChainOptions
) -> str | None:
    """The backward form that :data:`cake_plan.ADJOINT_FORMS` fixes for a call of ``num_v_heads`` value heads in groups
    of ``group`` on device ``device_index`` (``None``: the pricing decides; so does a call with a plan or ``dhu_scan``
    pin, or without a known group)."""
    if not group or options.pins != (None, None) or options.dhu_scan is not None:
        return None
    index = int(device_index)
    return cake_plan.adjoint_form(
        cake_backend.device_arch(index),
        _device_props(index)[0],
        int(num_v_heads) // int(group),
        int(num_v_heads),
    )


def _adjoint_split_length(
    seq_lens,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions,
    group: int | None = None,
) -> int | None:
    """``L`` of the one-wave split a host layout takes on device ``device_index``, ``None`` for the other plans: the
    device's architecture in ``ADJOINT_SPLIT_ARCHS`` with the forms and a chain stage delivered, no plan or ``dhu_scan``
    pin, no form of :data:`cake_plan.ADJOINT_FORMS` for the call (value-head group ``group``), and
    :func:`adjoint_split_pricing` selecting it.  ``L`` is the pricing's ``segment_len``, or its ``one_wave_len`` on a
    device of ``ONE_WAVE_TABLE_DEVICES`` whose architecture runs the one-wave route (``ONE_WAVE_SPLIT_ARCHS``, the
    stitch) where the table built at that length fits one wave."""
    index = int(device_index)
    arch = cake_backend.device_arch(index)
    if (
        arch not in ADJOINT_SPLIT_ARCHS
        or options.pins != (None, None)
        or options.dhu_scan is not None
        or _adjoint_form(index, num_v_heads, group, options) is not None
    ):
        return None
    if not all(_available(stage, arch) for stage in ADJOINT_SPLIT_STAGES):
        return None
    if _adjoint_chain_stage(arch) is None:
        return None
    priced = _adjoint_split_priced(seq_lens, num_v_heads, index, arch)
    if not priced["select"]:
        return None
    length1 = int(priced["one_wave_len"])
    sm_count = _device_props(index)[0]
    if (
        length1
        and (arch, sm_count) in ONE_WAVE_TABLE_DEVICES
        and arch in ONE_WAVE_SPLIT_ARCHS
        and _adjoint_chain_stage(arch) == "stitch"
    ):
        # the table _host_adjoint_split builds at length1 fits one wave, so it runs the one-wave route
        pieces = sum(len(segment_bounds(n, length1)) - 1 for n in cake_plan.chunk_counts(seq_lens))  # fmt: skip
        if pieces * int(num_v_heads) <= sm_count:
            return length1
    return int(priced["segment_len"])


def _adjoint_split_priced(
    seq_lens, num_v_heads: int, device_index: int, arch: str
) -> dict:
    """:func:`adjoint_split_pricing` of a host layout on device ``device_index`` of architecture ``arch``."""
    return adjoint_split_pricing(
        cake_plan.chunk_counts(seq_lens),
        int(num_v_heads),
        _device_props(int(device_index))[0],
        arch,
    )


@dataclass(frozen=True)
class AdjointSplit:
    """The entry tables of the one-wave split of the adjoint walk over a table's adjoint segments (the pieces): rows
    ``[segment index, mode bits]`` of each launch of the ``dhu_tc2_dvl32`` forms (:func:`adjoint_split_tables`; the
    summaries write the stitch's ``seg_flag``); ``one_stream``: every launch on the caller's stream, summaries first
    (:func:`adjoint_split_pricing`), instead of the summaries, the composition and the other pieces' walks on a side
    stream beside the last pieces' walks (the same kernels and bits); ``one_wave``: the one-wave route of
    ONE_WAVE_SPLIT_ARCHS, ``every`` (every piece from its stitched end adjoint, tapes) after the summaries and the
    stitch, all on the caller's stream.  Under M-share (:data:`M_SHARE_ARCHS`, :func:`_m_share_split_walk`) wave 1
    reads ``ms_walk`` (the last pieces' walks, a split sequence's storing its start adjoint) and ``gonly`` (each split
    sequence's middle pieces, ``num_gonly`` of them, each walked from zero for its start adjoint alone: mode
    ``SPLIT_OUT``), or ``pass1`` (``ms_walk``'s rows, then ``gonly``'s, one launch) with :data:`M_SHARE_ONE_LAUNCH`,
    and the stitch reads the host ``seg_flag`` (``[segments, HV]``: 0 at each sequence's last piece, whose B half the
    stitch copies).  ``ready``: the write of a cached table (:func:`_use_table`; ``None``: a table built for its
    call)."""

    walk: torch.Tensor
    summary: torch.Tensor
    front: torch.Tensor
    num_walk: int
    num_summary: int
    num_front: int
    one_stream: bool = False
    every: torch.Tensor | None = None
    num_every: int = 0
    one_wave: bool = False
    ms_walk: torch.Tensor | None = None
    seg_flag: torch.Tensor | None = None
    gonly: torch.Tensor | None = None
    pass1: torch.Tensor | None = None
    num_gonly: int = 0
    ready: TableReady | None = None


def adjoint_split_lists(
    seq_seg_start,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """The host entry lists of the split over a segment table whose sequence ``vs`` owns the segments
    ``seq_seg_start[vs] .. seq_seg_start[vs + 1]``: the last pieces' walks (each sequence's last piece, seeded from its
    sequence's ``dht`` row, tapes), the summaries (every piece but each sequence's first, unseeded, under the warm-up
    bound), the other pieces' walks (every piece but the last, seeded from its own end adjoint, tapes), each as segment
    indices and modes, in table order."""
    walk_i: list[int] = []
    summary_i: list[int] = []
    front_i: list[int] = []
    for s0, s1 in zip(seq_seg_start[:-1], seq_seg_start[1:], strict=True):
        walk_i.append(s1 - 1)
        summary_i.extend(range(s0 + 1, s1))
        front_i.extend(range(s0, s1 - 1))
    return (walk_i, [SPLIT_SEED | SPLIT_SEED_SEQ | SPLIT_TAPE] * len(walk_i), summary_i, [SPLIT_WARM] * len(summary_i),
            front_i, [SPLIT_SEED | SPLIT_TAPE] * len(front_i))  # fmt: skip


def _m_share_split_lists(seq_seg_start) -> tuple[list[int], list[int], list[int]]:
    """M-share's host entry lists over the same segment table (:func:`_m_share_split_walk`): the last pieces' walks,
    seeded from their sequence's ``dht`` row with tapes, the last piece of a split sequence also storing its start
    adjoint (``SPLIT_OUT``) for the stitch to copy, as segment indices and modes, and each split sequence's middle
    pieces (every piece but its first and last), in table order."""
    walk_i: list[int] = []
    walk_m: list[int] = []
    middle_i: list[int] = []
    for s0, s1 in zip(seq_seg_start[:-1], seq_seg_start[1:], strict=True):
        walk_i.append(s1 - 1)
        walk_m.append(
            SPLIT_SEED | SPLIT_SEED_SEQ | SPLIT_TAPE | (SPLIT_OUT if s1 - s0 > 1 else 0)
        )
        middle_i.extend(range(s0 + 1, s1 - 1))
    return walk_i, walk_m, middle_i


def adjoint_split_tables(
    seq_seg_start,
    num_v_heads: int,
    device,
    one_stream: bool = False,
    one_wave: bool = False,
) -> AdjointSplit:
    """:class:`AdjointSplit` of a segment table (:func:`adjoint_split_lists`), copied to ``device`` in one transfer;
    ``one_stream`` as given; with ``one_wave`` also ``every``, each segment seeded from its own end adjoint with
    tapes."""
    seq_seg_start = [int(x) for x in seq_seg_start]
    walk_i, walk_m, summary_i, summary_m, front_i, front_m = adjoint_split_lists(
        seq_seg_start
    )
    # M-share's entries (:func:`_m_share_split_lists`) and the stitch's host seg_flag beside the warm split's
    ms_walk_i, ms_walk_m, middle_i = _m_share_split_lists(seq_seg_start)
    flags: list[int] = []
    for s0, s1 in zip(seq_seg_start[:-1], seq_seg_start[1:], strict=True):
        flags.extend([1] * ((s1 - s0 - 1) * int(num_v_heads)) + [0] * int(num_v_heads))
    gonly_m = [SPLIT_OUT] * len(middle_i)
    every_i = list(range(seq_seg_start[-1])) if one_wave else []
    parts = [walk_i + walk_m, summary_i + summary_m, front_i + front_m, ms_walk_i + ms_walk_m, flags,
             middle_i + gonly_m, ms_walk_i + middle_i + ms_walk_m + gonly_m,
             every_i + [SPLIT_SEED | SPLIT_TAPE] * len(every_i)]  # fmt: skip
    table = torch.tensor([x for part in parts for x in part], dtype=torch.int32)
    device = torch.device(device)
    table = (
        table.pin_memory().to(device, non_blocking=True)
        if device.type == "cuda"
        else table.to(device)
    )
    views = []
    offset = 0
    for part in parts:
        views.append(table[offset : offset + len(part)])
        offset += len(part)
    return AdjointSplit(
        walk=views[0].view(2, -1),
        summary=views[1].view(2, -1),
        front=views[2].view(2, -1),
        num_walk=len(walk_i),
        num_summary=len(summary_i),
        num_front=len(front_i),
        one_stream=bool(one_stream),
        every=views[7].view(2, -1) if one_wave else None,
        num_every=len(every_i),
        one_wave=bool(one_wave),
        ms_walk=views[3].view(2, -1),
        seg_flag=views[4].view(-1, int(num_v_heads)),
        gonly=views[5].view(2, -1),
        pass1=views[6].view(2, -1),
        num_gonly=len(middle_i),
    )


def _host_adjoint_split(
    seq_lens: tuple[int, ...],
    segment_len: int,
    num_v_heads: int,
    device_index: int,
    lpt: bool,
    one_stream: bool = False,
    wave_sms: int = 0,
) -> AdjointSplit:
    """:func:`adjoint_split_tables` of the adjoint segments :func:`build_chunk_meta` builds for ``seq_lens`` (the
    sequences in :func:`lpt_sequence_order` with ``lpt``) at ``segment_len``, wave 1 on one stream with
    ``one_stream``; the one-wave route where ``wave_sms`` (the SM count, 0 without the route) holds every piece of
    every value head.  Cached (:func:`_cached_tables`)."""

    def build() -> AdjointSplit:
        order = lpt_sequence_order(seq_lens) if lpt else None
        seq_seg_start = [0]
        for seq in order if order is not None else range(len(seq_lens)):
            n = -(-int(seq_lens[seq]) // CHUNK)
            seq_seg_start.append(
                seq_seg_start[-1] + len(segment_bounds(n, int(segment_len))) - 1
            )
        one_wave = 0 < seq_seg_start[-1] * int(num_v_heads) <= int(wave_sms)
        return adjoint_split_tables(
            seq_seg_start,
            num_v_heads,
            torch.device("cuda", device_index),
            one_stream,
            one_wave,
        )

    key = (seq_lens, segment_len, num_v_heads, device_index, lpt, one_stream, wave_sms)
    return _cached_tables(_ADJOINT_SPLITS, key, device_index, build)


# --------------------------------------------------------------------------- #
# prep selection: prep_tma (TMA-staged q / k, one CTA per (chunk, key head)) or the plain prep
# --------------------------------------------------------------------------- #
# The rule: CTAs = chunks x H and slots = ctas_per_sm x SMs; the plain prep (grid (chunks, HV)) runs where prep_tma's
# grid needs a second, short wave, slots < CTAs <= window x slots, prep_tma elsewhere.  Both give the same bits.  The
# tensor maps need q and k 16-byte aligned; an unaligned q or k takes the plain prep.  The tensor maps read q and k
# through their strides, so prep_tma reads the head views of a packed row (token stride (2 H + HV) x 128) in place;
# the plain prep reads contiguous rows, so a view it runs on is copied first (:func:`_prep_inputs`).
PREP_TMA_CONSTANTS = ("ctas_per_sm", "window")
TMA_ALIGN_BYTES = 16
# the plain prep reads q / k rows in 8-byte words: a contiguous q / k at a base off that alignment is copied first
PLAIN_PREP_ALIGN_BYTES = 8
# q / k views that prep_tma reads in place run prep_tma inside the rule's plain band too (no copy of q / k); a
# ``prep`` pin still decides
VIEWS_TAKE_PREP_TMA = True
# a strided q / k / v is copied into contiguous rows as the widest of these words its strides allow (:func:`_dense`):
# 16 bytes (a pair of FP64 lanes, moved without arithmetic), else 8 bytes
_COPY_WORDS = (torch.complex128, torch.int64)


@cache
def _prep_tma_constants(arch: str) -> tuple[int, float] | None:
    """The ``prep_tma`` record's ``select`` window for ``arch`` (``None`` when the record carries none)."""
    for found in cake_jit.MODULES.values():
        if found["stage"] == "prep_tma" and arch in found["arches"]:
            const = (found.get("select") or {}).get(arch)
            if const is None or any(key not in const for key in PREP_TMA_CONSTANTS):
                return None
            return int(const["ctas_per_sm"]), float(const["window"])
    return None


def use_prep_tma(num_chunks: int, num_heads: int, device_index: int) -> bool:
    """The dispatch rule: ``prep_tma`` for ``num_chunks`` x ``num_heads`` CTAs unless slots < CTAs <= window x slots
    (``False`` when the architecture's record carries no window)."""
    found = _prep_tma_constants(cake_backend.device_arch(int(device_index)))
    if found is None:
        return False
    ctas_per_sm, window = found
    sm_count, _smem, _major = _device_props(device_index)
    ctas, slots = int(num_chunks) * int(num_heads), ctas_per_sm * int(sm_count)
    return not (slots < ctas <= window * slots)


def _prep_stage(
    q,
    k,
    num_chunks: int,
    num_heads: int,
    arch: str,
    options: ChainOptions,
    *,
    views: bool = False,
) -> str:
    """``prep_tma`` or ``prep`` for one call: the ``prep`` pin, else the rule (``views``: ``prep_tma`` without the
    rule); the plain prep when q or k is not 16-byte aligned or the architecture has no ``prep_tma`` record."""
    if options.prep == "plain" or not _available("prep_tma", arch):
        return "prep"
    if any(t.data_ptr() % TMA_ALIGN_BYTES for t in (q, k)):
        return "prep"
    if (
        options.prep == "tma"
        or views
        or use_prep_tma(num_chunks, num_heads, _tensor_index(q))
    ):
        return "prep_tma"
    return "prep"


def _tma_rows(t: torch.Tensor) -> bool:
    """Whether the ``prep_tma`` tensor map of ``t`` (``[..., T, H, 128]``) reads it in place: a unit channel stride,
    row-major non-overlapping head and token strides that are 16-byte multiples, a 16-byte aligned address, and
    leading axes that fold into the token axis (the binding's ``check_dense_leading_dims``)."""
    if t.dim() < 3 or t.stride(-1) != 1:
        return False
    head, token = t.stride(-2), t.stride(-3)
    if head < t.size(-1) or token < t.size(-2) * head:
        return False
    size = t.element_size()
    if (
        (head * size) % TMA_ALIGN_BYTES
        or (token * size) % TMA_ALIGN_BYTES
        or t.data_ptr() % TMA_ALIGN_BYTES
    ):
        return False
    expected = token
    for axis in range(t.dim() - 4, -1, -1):
        expected *= t.size(axis + 1)
        if t.size(axis) > 1 and t.stride(axis) != expected:
            return False
    return True


def _dense(t: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``t`` as contiguous rows with the same bits: without ``out``, ``t`` itself when contiguous, else one copy; with
    ``out`` (a contiguous tensor of ``t``'s shape and dtype) always one copy into ``out``, contiguous ``t`` too (a
    caller that reads ``out`` instead of ``t``: a contiguous ``t`` whose base is not 16-byte aligned is copied as well).
    A view with a unit innermost stride whose row length, element offset and other strides are multiples of a word of
    :data:`_COPY_WORDS` (a head view of a packed row) is copied as the widest such word: the same bytes in an eighth
    (16-byte words) or a quarter (8-byte words) of the elements of a BF16 copy, which PyTorch's strided copy moves one
    element per thread step.  The word copy is a plain load and store of each word, so every bit pattern survives."""
    if out is None:
        if t.is_contiguous():
            return t
        out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    size = t.element_size()
    if t.dim() > 0 and t.stride(-1) == 1:
        for word in _COPY_WORDS:
            ratio = word.itemsize // size
            if (
                ratio > 1
                and t.size(-1) % ratio == 0
                and t.storage_offset() % ratio == 0
                and all(stride % ratio == 0 for stride in t.stride()[:-1])
            ):
                out.view(word).copy_(t.view(word))
                return out
    out.copy_(t)
    return out


def _aligned_rows(t: torch.Tensor) -> torch.Tensor:
    """``t`` where it is contiguous at a 16-byte aligned base, else a contiguous copy of it in a fresh allocation: the
    stages read their row operands (``do``, the state rows) with 16-byte loads."""
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t
    return _dense(t, torch.empty(t.shape, dtype=t.dtype, device=t.device))


def _float_rows(t: torch.Tensor) -> torch.Tensor:
    """:func:`_aligned_rows` of ``t`` as float32: ``t`` itself where it is contiguous float32 at a 16-byte aligned
    base, else a new tensor (the copy that a cast reads is freed inside the call, as on the general path)."""
    rows = _aligned_rows(t)
    return rows if rows.dtype == torch.float32 else rows.float()


def _row_stride(t: torch.Tensor) -> int:
    """The token-row stride in elements of a ``[..., T, heads, 128]`` tensor that a kernel addresses through that
    stride (its pointer declared strided, its binding checks no layout): a unit channel stride, head stride 128, rows
    at least ``heads x 128`` apart, and leading axes that fold into the token axis (``ValueError`` otherwise).  Every
    backward of a cluster tail asks it four times, so it reads the shape and the strides once each."""
    shape = t.shape
    heads, dim = shape[-2], shape[-1]
    if t.is_contiguous():
        return heads * dim
    stride = t.stride()
    token = expected = stride[-3]
    for axis in range(len(shape) - 4, -1, -1):
        expected *= shape[axis + 1]
        if shape[axis] > 1 and stride[axis] != expected:
            raise ValueError(
                f"the leading axes of a {tuple(shape)} tensor of strides {stride} do not fold into its token axis"
            )
    if stride[-1] != 1 or stride[-2] != dim or token < heads * dim:
        raise ValueError(
            f"a {tuple(shape)} tensor of strides {stride} is not token rows of {heads} heads x {dim} "
            "contiguous elements"
        )
    return token


def _v_rows(v: torch.Tensor) -> int | None:
    """The token pitch of ``v`` (``[..., T, HV, 128]``) in 128-element heads when the stages that read v by rows take
    it in place (``wy_tc2``, ``wy_bwd``, the package tail and the fixed-order cluster tails: a packed row's value
    heads, or contiguous rows), else ``None``: unit element stride, a head pitch of 128 elements, a token pitch of
    whole heads and at least ``HV`` of them, a 16-byte aligned base (the 16-byte ``cp.async`` rows), and leading axes
    that flatten into the token axis.  The deterministic package's rule."""
    if v.dim() < 3 or v.stride(-1) != 1 or v.stride(-2) != HEAD_DIM:
        return None
    pitch = v.stride(-3)
    if pitch % HEAD_DIM or pitch < v.size(-2) * HEAD_DIM or v.data_ptr() % 16:
        return None
    expected = pitch
    for axis in range(v.dim() - 4, -1, -1):
        expected *= v.size(axis + 1)
        if v.size(axis) > 1 and v.stride(axis) != expected:
            return None
    return pitch // HEAD_DIM


def _raw_k_operands(
    forward: dict, kn: torch.Tensor, rstd_k: torch.Tensor
) -> tuple[tuple, tuple]:
    """The pv dv_lo scans' raw-k operands ``(k_raw, rstd_k)`` and trailing ``(k_rows,)``: the tape's ``k`` (the
    forward's input view, read in place when its rows are whole heads at a 16-byte aligned base, else a contiguous
    copy at such a base, :func:`_aligned_rows`: the scans load k in 16-byte words, which a contiguous view off that
    boundary would fault on) as u32 words; a tape without ``k`` (one the caller built without it) passes ``kn`` with a
    unit rstd, which is the scans' operand before they read raw k (kn widened)."""
    k = forward.get("k")
    if k is None:
        ones = torch.ones(rstd_k.shape, dtype=torch.float32, device=kn.device)
        return (kn.view(torch.uint32), ones), (kn.shape[-2],)
    pitch = _v_rows(k)
    if pitch is None:
        k = _aligned_rows(k)
        pitch = k.shape[-2]
    return (k.view(torch.uint32), rstd_k), (int(pitch),)


def _prep_inputs(
    q, k, num_chunks: int, num_heads: int, arch: str, options: ChainOptions, ex=None
):
    """``(q, k, prep)``: the q / k the prep reads and its stage.  Strided views that ``prep_tma`` reads in place stay
    views when it runs (:data:`VIEWS_TAKE_PREP_TMA`: without the rule; a ``prep`` pin still decides); otherwise q / k
    become contiguous rows (:func:`_dense`; a fresh copy when the base is off :data:`PLAIN_PREP_ALIGN_BYTES`) and
    :func:`_prep_stage` picks the stage, as for contiguous inputs.  ``ex``: the forward's executor (:data:`_DIRECT`
    when ``None``), which makes the copies."""
    if not (q.is_contiguous() and k.is_contiguous()) and _tma_rows(q) and _tma_rows(k):
        prep = _prep_stage(
            q, k, num_chunks, num_heads, arch, options, views=VIEWS_TAKE_PREP_TMA
        )
        if prep == "prep_tma":
            return q, k, prep
    ex = ex or _DIRECT
    q, k = (
        ex.rows(_aligned_rows if t.data_ptr() % PLAIN_PREP_ALIGN_BYTES else _dense, t)
        for t in (q, k)
    )
    return q, k, _prep_stage(q, k, num_chunks, num_heads, arch, options)


# --------------------------------------------------------------------------- #
# two-stream sequence groups
# --------------------------------------------------------------------------- #
# A serial scan launches one CTA per (segment, value head) and holds one CTA per SM, so its last round can leave SMs
# idle.  Split into two contiguous groups of segments, the group that fills whole rounds runs on one stream while the
# other group's scan overlaps the neighbouring stage (forward: wy_tc of the other group; adjoint: the tail of the
# first group) on a second stream.  On an architecture of ``SPLIT_R_FORM`` the adjoint ``dhu_tc2`` pass 2 of a split
# plan beside a group of three's cluster tail (one CTA per (segment, value head), every segment starting from its
# stitched state) is grouped
# the same way over its segments: a sequence's segments are contiguous in the table, so group A covers the chunks
# before the first segment of group B.  A group launch is the full launch restricted to its segments (fwd_ho through a
# slice of its walk, dhu_tc2 through views of the segment table and of dht) or chunks (wy_tc and the fused tails
# through views of the chunk table and of h / dh): every CTA does the work of the CTA of the full launch that covers
# the same (segment or chunk, value head), so the bits are the same.


def _idle_slots(ctas: int, sm_count: int) -> int:
    """The SM slots the last round of ``ctas`` one-per-SM CTAs leaves idle."""
    return -(-ctas // sm_count) * sm_count - ctas


@lru_cache(maxsize=1024)
def two_stream_split(num_segments: int, num_v_heads: int, sm_count: int) -> int | None:
    """The segments ``k`` of a serial scan's full-round group: the fewest idle slots of ``k * num_v_heads`` CTAs over
    ``k`` in ``[1, num_segments)``, ties to the larger ``k``, when that leaves fewer idle slots than the whole scan;
    ``None`` (one stream) otherwise, for fewer than two segments and for a scan of one round.  The adjoint scan runs
    the first ``k`` segments first; the forward scan runs the last ``k`` on the caller's stream."""
    n = int(num_segments)
    if n < 2 or n * num_v_heads <= sm_count:
        return None
    best = min(range(1, n), key=lambda k: (_idle_slots(k * num_v_heads, sm_count), -k))
    if _idle_slots(best * num_v_heads, sm_count) >= _idle_slots(
        n * num_v_heads, sm_count
    ):
        return None
    return best


# A serial adjoint scan of one round (every (sequence, value head) CTA resident at once) waits for its longest sequence
# before one tail launch over the whole table, while the SMs of the sequences that end first stay idle.  On a device of
# ``ONE_ROUND_TAIL_DEVICES`` such a scan that fills more than half of the SMs runs as two groups forked before both
# walks: the longer sequences (group A, the table's first segments in its longest-first order) walk on the caller's
# stream and then run their tail there; the shortest ones (group B) walk on the side stream and run their tail there,
# on the SMs that the walks leave idle.  Every launch covers whole sequences: the same CTAs and bits as one walk and
# one tail.  Group B is the sequences of the fewest chunks: a longer group would start its tail later, and the SMs of
# every other sequence are free to it from the end of that sequence's walk.  The value is the device's floor on the
# idle SM time from group B's end to the longest walk's end (the spare SMs and those of every sequence that has
# ended), per SM, in walk steps: 12 on B200 (about 29 us at 2.41 us per step), which the (16, 48) head pair over
# three sequences of 12000 / 11000 / 9768 tokens passes with 17.5.
ONE_ROUND_TAIL_DEVICES: dict[tuple[str, int], float] = {("sm_100a", 148): 12.0}


@lru_cache(maxsize=1024)
def one_round_split(
    chunks: tuple[int, ...], num_v_heads: int, sm_count: int, min_steps: float
) -> int | None:
    """Group A's sequences ``split`` of a serial adjoint scan of one round over sequences of ``chunks`` chunks (in table
    order, longest first): group B, the last ``n - split`` sequences, is every sequence of the fewest chunks.
    ``None`` (one walk, one tail) for fewer than two sequences, a scan of more than one round or of at most half the
    SMs, a table that is not longest first, sequences of one length, and an idle SM time from group B's end to the
    longest walk's end below ``min_steps`` walk steps per SM."""
    n, hv, sms = len(chunks), int(num_v_heads), int(sm_count)
    if n < 2 or n * hv > sms or 2 * n * hv <= sms:
        return None
    if any(chunks[i] < chunks[i + 1] for i in range(n - 1)):
        return None
    longest, end = chunks[0], chunks[-1]
    if end >= longest:
        return None
    split = min(i for i in range(n) if chunks[i] == end)
    idle = (sms - n * hv) * (longest - end) + hv * sum(
        longest - max(c, end) for c in chunks
    )
    return split if idle >= min_steps * sms else None


def sequence_groups(
    meta: ChunkMeta,
    num_v_heads: int,
    sm_count: int,
    *,
    split_adjoint: bool = False,
    one_round: float | None = None,
) -> tuple[StreamGroups | None, StreamGroups | None]:
    """The two-stream groups of a host-built table's forward and adjoint scans (``None``: one stream).  A scan is
    grouped on a serial plan (one segment per sequence, the table's walk) when :func:`two_stream_split` splits it: the
    adjoint scan's group A is its full-round group, the forward scan's group A the rest.  With ``split_adjoint`` (the
    R form of :func:`split_r_form`) the adjoint table of a split plan is grouped over its segments by the same rule:
    group A its first ``k`` segments, the chunks before segment ``k``.  With ``one_round`` (the device's floor of
    ``ONE_ROUND_TAIL_DEVICES``) a serial adjoint scan of one round is grouped by :func:`one_round_split`, forked
    before both walks (``early``)."""
    if meta.seq_lens is None:
        return None, None
    order = meta.order if meta.order is not None else range(meta.num_seqs)
    chunks = [-(-meta.seq_lens[seq] // CHUNK) for seq in order]
    groups: list[StreamGroups | None] = []
    for segs, adjoint in ((meta.fwd_segments, False), (meta.bwd_segments, True)):
        k = None
        if segs.num_segments == meta.num_seqs and segs.walk is None:
            k = two_stream_split(meta.num_seqs, int(num_v_heads), int(sm_count))
            if k is None and adjoint and one_round is not None:
                early = one_round_split(
                    tuple(chunks), int(num_v_heads), int(sm_count), float(one_round)
                )
                split_chunk = 0 if early is None else sum(chunks[:early])
                groups.append(
                    StreamGroups(early, split_chunk, True)
                    if early is not None and 0 < split_chunk < meta.num_chunks
                    else None
                )
                continue
        elif (
            adjoint
            and split_adjoint
            and segs.segment_len > 0
            and segs.num_segments > meta.num_seqs
        ):
            seq_chunk_start = [0]
            for n in chunks:
                seq_chunk_start.append(seq_chunk_start[-1] + n)
            seg_chunk_start = _segment_lists(seq_chunk_start, int(segs.segment_len))[0]
            if len(seg_chunk_start) - 1 == segs.num_segments:
                k = two_stream_split(segs.num_segments, int(num_v_heads), int(sm_count))
            split_chunk = 0 if k is None else seg_chunk_start[k]
            groups.append(
                StreamGroups(k, split_chunk)
                if k is not None and 0 < split_chunk < meta.num_chunks
                else None
            )
            continue
        split = None if k is None else (k if adjoint else meta.num_seqs - k)
        split_chunk = 0 if split is None else sum(chunks[:split])
        groups.append(
            StreamGroups(split, split_chunk)
            if split is not None and 0 < split_chunk < meta.num_chunks
            else None
        )
    return groups[0], groups[1]


_SIDE_STREAMS: dict[tuple[int, int], torch.cuda.Stream] = {}


def _side_stream(device_index: int, main: torch.cuda.Stream) -> torch.cuda.Stream:
    """The side stream of the two-stream groups forked from the caller's stream ``main``: one per (device, caller
    stream), a stream of PyTorch's pool at the greatest priority the device offers, created once.  Callers on
    different streams (another thread, a CUDA graph capture on its capture stream) fork different side streams.

    Every tensor a side stream reads or writes is allocated on the caller's stream before the fork and stays
    referenced by the stage until the join (``main.wait_stream(side)``, also when a launch raises), so the caching
    allocator reuses its memory only after the side stream's work: no ``record_stream``.  A cached device table it
    reads was built on some stream; the caller's stream waited for its write and recorded its use before the fork
    (:func:`_use_table`)."""
    key = (device_index, main.cuda_stream)
    stream = _SIDE_STREAMS.get(key)
    if stream is None:
        _least, greatest = torch.cuda.Stream.priority_range()
        stream = torch.cuda.Stream(device=device_index, priority=greatest)
        _SIDE_STREAMS[key] = stream
    return stream


# The forward's tensors that the tape keeps are views of one allocation: one ``torch.empty`` and one view per tensor
# cost the host less than one ``torch.empty`` per tensor, which matters where the host, not the GPU, sets the
# forward's time (a Grace host at the short pair rows).  Each view starts at a multiple of ``_CARVE_ALIGN`` bytes,
# the caching allocator's own block alignment, so every kernel sees the alignment a separate allocation would give.
_CARVE_ALIGN = 512


@lru_cache(maxsize=256)
def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= max(int(size), 1)
    return tuple(reversed(strides))


def _carve(device, pieces) -> list[torch.Tensor]:
    """Contiguous uninitialized tensors of the ``(shape, dtype)`` of ``pieces``, as views of one fresh allocation (they
    live as long as any of them does)."""
    offsets, total = [], 0
    for shape, dtype in pieces:
        offsets.append(total)
        nbytes = math.prod(shape) * dtype.itemsize
        total += -(-nbytes // _CARVE_ALIGN) * _CARVE_ALIGN
    arena = torch.empty((total,), dtype=torch.uint8, device=device)
    typed: dict = {}
    views = []
    for (shape, dtype), offset in zip(pieces, offsets, strict=True):
        base = typed.get(dtype)
        if base is None:
            base = typed[dtype] = arena.view(dtype)
        shape = tuple(shape)
        views.append(
            base.as_strided(shape, _contiguous_strides(shape), offset // dtype.itemsize)
        )
    return views


# --------------------------------------------------------------------------- #
# forward
# --------------------------------------------------------------------------- #
# The forward WY stage: on an architecture of ``WY_TC2_ARCHS`` every ``wy_tc`` launch (the forward, both sequence
# groups of the P form and the backward's recompute) runs ``wy_tc2`` instead, the same per-element chains, grid and
# outputs (so the same bits) with a 64-column TMEM accumulator and packed shared-memory operands, so five CTAs fit
# on an SM where ``wy_tc`` fits four.
WY_TC2_ARCHS = ("sm_100a", "sm_103a", "sm_107a")


def wy_stage(arch: str) -> str:
    """The stage of the forward WY launches on ``arch``: ``wy_tc2`` on ``WY_TC2_ARCHS``, else ``wy_tc``."""
    return "wy_tc2" if arch in WY_TC2_ARCHS else "wy_tc"


def _wy_outputs(kn, v, total_tokens, num_v_heads):
    w = torch.empty(
        (total_tokens, num_v_heads, HEAD_DIM), dtype=kn.dtype, device=kn.device
    )
    u = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    return w, u


def _launch_wy(
    arch,
    kn,
    v,
    g_cs,
    beta32,
    A,
    meta,
    num_heads,
    num_v_heads,
    total_tokens,
    *,
    recompute,
    v_rows,
    out=None,
    deferred=None,
    ex=None,
):
    """``v_rows``: v's token pitch in heads (:func:`_v_rows`), which ``wy_tc2`` takes.  ``deferred``: a list the
    launch is appended to (:func:`_prepared`) for the caller to fire, else launched here.  ``ex``: the forward's
    executor (:data:`_DIRECT` when ``None``)."""
    ex = ex or _DIRECT
    w, u = _wy_outputs(kn, v, total_tokens, num_v_heads) if out is None else out
    stage = wy_stage(arch)
    launch = ex.prepared(stage, meta.num_chunks, num_v_heads, 1, kn, v, g_cs, beta32, A, w, u, meta.chunk_start,
                         meta.chunk_len, num_heads, num_v_heads, 1 if recompute else 0,
                         *((v_rows,) if stage == "wy_tc2" else ()))  # fmt: skip
    if deferred is None:
        ex.fire(launch)
    else:
        deferred.append(launch)
    return w, u


def _launch_fwd_h(arch, kn, w, u, g_cs, initial_state, meta, num_heads, num_v_heads, *, store_final_state, table,
                  workspaces, options):  # fmt: skip
    device = kn.device
    h = torch.empty(
        (meta.num_chunks, num_v_heads, HEAD_DIM, HEAD_DIM),
        dtype=kn.dtype,
        device=device,
    )
    v_new = torch.empty(u.shape, dtype=u.dtype, device=device)
    if store_final_state:
        final_state = torch.empty(
            (meta.num_seqs, num_v_heads, HEAD_DIM, HEAD_DIM),
            dtype=torch.float32,
            device=device,
        )
    else:
        final_state = workspaces.take(table, "f_zero_state", (0, num_v_heads, HEAD_DIM, HEAD_DIM), torch.float32,
                                      device)  # fmt: skip
    if initial_state is not None:
        h0 = initial_state.contiguous()
        if h0.dtype != torch.float32:
            h0 = h0.float()
        use_init = 1
    else:
        h0, use_init = final_state, 0
    segs = meta.fwd_segments
    stage, vb, pre, pre_threads = _scan_stages("fwd_h", segs.scan_config, arch)
    if segs.segment_len > 0 and segs.num_segments > meta.num_seqs:
        split_stage = f"{stage}_split"
        if pre is None or not _available(split_stage, arch):
            raise NotImplementedError(f"the segmented fwd_h scan needs {stage.replace('fwd_h_r', 'fwd_h_pre_r')} and "
                                      f"{split_stage} for {arch}")  # fmt: skip
        if segs.segment_len > pre_threads:
            raise ValueError(
                f"segment_len {segs.segment_len} exceeds the {pre_threads} chunks of {pre}"
            )
        seg_state = workspaces.take(table, "f_seg_state", (segs.num_segments, num_v_heads, HEAD_DIM, 2 * HEAD_DIM),
                                    torch.float32, device)  # fmt: skip
        seg_flag = workspaces.take(
            table, "f_seg_flag", (segs.num_segments, num_v_heads), torch.int32, device
        )
        _launch(pre, segs.num_segments, num_v_heads, 2 * HEAD_DIM // vb, kn, w, u, g_cs, h0, h, v_new, final_state,
                seg_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq, meta.seq_chunk_start,
                num_heads, num_v_heads, use_init, 0, seg_flag, warmup_thresh_log2(options))  # fmt: skip
        _launch(split_stage, segs.num_segments, num_v_heads, HEAD_DIM // vb, kn, w, u, g_cs, h0, h, v_new,
                final_state, seg_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq,
                meta.seq_chunk_start, num_heads, num_v_heads, use_init, 1 if store_final_state else 0,
                seg_flag)  # fmt: skip
        return h, v_new, final_state
    _launch(stage, segs.num_segments, num_v_heads, HEAD_DIM // vb, kn, w, u, g_cs, h0, h, v_new, final_state,
            final_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq, meta.seq_chunk_start,
            num_heads, num_v_heads, use_init, 1 if store_final_state else 0)  # fmt: skip
    return h, v_new, final_state


# The value-half split of the fused forward scan and output: on an architecture of ``FWD_HO_VH2_ARCHS`` a forward
# scan of one launch (no two-stream groups) whose CTAs fill at most half of the SMs runs ``fwd_ho_vh2``, two CTAs per
# (segment, value head) on twice the grid, each the scan and output of one value half.  Its per-element math is
# fwd_ho's, so the bits are the same; the split shortens each CTA's per-chunk chain where the SMs would sit idle.  The
# deeper split tables of ``CHAIN_PLAN`` price that form (``FWD_HO_VH2_STEP``).
FWD_HO_VH2_ARCHS = ("sm_107a",)


@cache
def fwd_ho_vh2_splits(arch: str) -> bool:
    """Whether the ``fwd_ho_vh2`` record of ``arch`` is the split program (two CTAs per segment and value head).  On
    ``sm_100a`` and ``sm_103a`` the record is the ``fwd_ho`` program itself, which runs on ``fwd_ho``'s grid."""
    split = cake_backend.record(cake_backend.stage_record("fwd_ho_vh2", arch))
    plain = cake_backend.record(cake_backend.stage_record("fwd_ho", arch))
    return split["library"] != plain["library"]


def fwd_ho_vh2_engaged(num_segments: int, num_v_heads: int, sm_count: int) -> bool:
    """Whether a one-launch forward scan of ``num_segments`` segments runs as ``fwd_ho_vh2``: its ``2 x num_segments
    x num_v_heads`` CTAs fit one round of ``sm_count`` SMs (one CTA per SM)."""
    return 2 * int(num_segments) * int(num_v_heads) <= int(sm_count)


_WALKS: dict = {}


def _walk(device, segs: SegmentTable, options: ChainOptions, ex=None) -> torch.Tensor:
    """The walk of ``fwd_ho`` (CTA group ``b // HV`` runs segment ``walk[b]``): the table's own (longest first) when it
    has one, else the identity, a constant table per (device, segment count) kept between calls under
    ``host_cache`` with its write (see "cached device tables"; one built inside a CUDA graph capture is not kept).
    ``ex``: the forward's executor (:data:`_DIRECT` when ``None``): a missing table is built as a cache fill
    (:meth:`_DirectExecutor.fill`), and the kept one is used through it (on the stream that built it, a use has
    nothing to wait for)."""
    if segs.walk is not None:
        return segs.walk
    ex = ex or _DIRECT
    num_segments = segs.num_segments
    key = (_device_index(device), int(num_segments))
    hit = _WALKS.get(key) if options.host_cache else None
    if hit is None:
        with ex.fill():
            walk = torch.arange(int(num_segments), dtype=torch.int32, device=device)
            if options.host_cache and not _capturing(key[0]):
                hit = _WALKS[key] = (walk, _table_ready(key[0]))
        if hit is None:
            return walk
    ex.use(key, hit)
    return hit[0]


def _table_rows(state, meta: ChunkMeta):
    """Per-sequence state rows (``initial_state``, ``dht``) in the table's sequence order, contiguous at a 16-byte
    aligned base (:func:`_aligned_rows`)."""
    if state is None:
        return None
    if meta.order_index is None:
        return _aligned_rows(state)
    return state.index_select(0, meta.order_index[0])


def _caller_rows(state, meta: ChunkMeta):
    """Per-sequence state rows (``final_state``, ``dh0``) back in the caller's sequence order."""
    if meta.order_index is None:
        return state
    return state.index_select(0, meta.order_index[1])


def _launch_fwd_ho(arch, qn, kn, w, u, g_cs, initial_state, meta, num_heads, num_v_heads, *, store_final_state, table,
                   workspaces, options, scale, wy=None, out=None, deferred=None, ex=None):  # fmt: skip
    """The fused forward scan and output on the plan's forward segment table: a split plan first runs the pre-scan
    and the stitch (``reverse = 0``) for the segments' start states.  ``wy`` (``(v, beta32, A, v_rows)``, with
    ``meta.fwd_groups``): ``wy_tc`` has not run; it runs here with the scan as two sequence groups (P form).  ``out``:
    the caller's ``(h, v_new, o)``, else allocated here.  Every workspace is taken before the first launch, so the
    launches follow one another without host work between them.  ``deferred`` (a list; not with ``wy``): the
    launches are appended to it in order (:func:`_prepared`) for the caller to fire, and nothing launches here.
    ``ex``: the forward's executor (:data:`_DIRECT` when ``None``)."""
    if deferred is not None and wy is not None:
        raise ValueError("the P form launches its two sequence groups itself")
    ex = ex or _DIRECT
    run = ex.fire if deferred is None else deferred.append
    device = kn.device
    if out is None:
        h = ex.empty(
            (meta.num_chunks, num_v_heads, HEAD_DIM, HEAD_DIM), kn.dtype, device
        )
        v_new = ex.empty(u.shape, u.dtype, device)
        o = ex.empty(u.shape, u.dtype, device)
    else:
        h, v_new, o = out
    if store_final_state:
        final_state = ex.empty(
            (meta.num_seqs, num_v_heads, HEAD_DIM, HEAD_DIM), torch.float32, device
        )
    else:
        final_state = workspaces.take(table, "f_zero_state", (0, num_v_heads, HEAD_DIM, HEAD_DIM), torch.float32,
                                      device)  # fmt: skip
    if initial_state is not None:
        h0 = ex.rows(torch.Tensor.contiguous, initial_state)
        if h0.dtype != torch.float32:
            h0 = ex.call(torch.Tensor.float, h0)
        use_init = 1
    else:
        h0, use_init = final_state, 0
    segs = meta.fwd_segments
    seg_start, use_seg = final_state, 0
    if segs.segment_len > 0 and segs.num_segments > meta.num_seqs:
        stage, vb, pre, pre_threads = _scan_stages("fwd_h", segs.scan_config, arch)
        if pre is None or not _available("stitch", arch):
            raise NotImplementedError(f"the segmented fwd_ho path needs {stage.replace('fwd_h_r', 'fwd_h_pre_r')} and "
                                      f"stitch for {arch}")  # fmt: skip
        if segs.segment_len > pre_threads:
            raise ValueError(
                f"segment_len {segs.segment_len} exceeds the {pre_threads} chunks of {pre}"
            )
        seg_state = workspaces.take(table, "f_seg_state", (segs.num_segments, num_v_heads, HEAD_DIM, 2 * HEAD_DIM),
                                    torch.float32, device)  # fmt: skip
        seg_flag = workspaces.take(
            table, "f_seg_flag", (segs.num_segments, num_v_heads), torch.int32, device
        )
        seg_start = workspaces.take(table, "f_seg_start", (segs.num_segments, num_v_heads, HEAD_DIM, HEAD_DIM),
                                    torch.float32, device)  # fmt: skip
        walk = _walk(device, segs, options, ex)
        run(ex.prepared(pre, segs.num_segments, num_v_heads, 2 * HEAD_DIM // vb, kn, w, u, g_cs, h0, h, v_new,
                        final_state, seg_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq,
                        meta.seq_chunk_start, num_heads, num_v_heads, use_init, 0, seg_flag,
                        warmup_thresh_log2(options)))  # fmt: skip
        run(ex.prepared("stitch", meta.num_seqs, num_v_heads, STITCH_VSPLIT, seg_state, h0, seg_start,
                        segs.seq_seg_start, seg_flag, num_v_heads, use_init, 0))  # fmt: skip
        use_seg = 1
    else:
        walk = _walk(device, segs, options, ex)
    if wy is None:
        stage, ctas = "fwd_ho", segs.num_segments * num_v_heads
        if arch in FWD_HO_VH2_ARCHS and fwd_ho_vh2_engaged(
            segs.num_segments, num_v_heads, _device_props(_tensor_index(kn))[0]
        ):
            stage = "fwd_ho_vh2"
            if fwd_ho_vh2_splits(arch):
                ctas = 2 * ctas
        run(ex.prepared(stage, ctas, 1, 1, qn, kn, w, u, g_cs, h0, seg_start, h, v_new, v_new, o, o, final_state,
                        meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq, meta.seq_chunk_start,
                        walk, num_heads, num_v_heads, use_init, 1 if store_final_state else 0, use_seg,
                        float(scale)))  # fmt: skip
        return h, v_new, final_state, o
    # P form: the side stream runs wy_tc and fwd_ho of group A (the partial round); the caller's stream runs those of
    # group B (the full rounds) once wy_tc(A) is done, then joins the side stream.  fwd_ho(A) can read w / u rows past
    # the length of a partial chunk (its 64-row tiles) while wy_tc(B) writes them: such rows enter fwd_ho only
    # through selects (v_new rows past the chunk's length are 0), so they do not change a bit.  A kernel that used them
    # arithmetically (a multiply by a zero mask) would make this form nondeterministic.
    v, beta32, A, v_rows = wy
    groups = cast("StreamGroups", meta.fwd_groups)
    n, na, ca = segs.num_segments, groups.split, groups.split_chunk

    wy_name = wy_stage(arch)
    v_args = (v_rows,) if wy_name == "wy_tc2" else ()

    def wy_tc(c0, c1):
        ex.launch(wy_name, c1 - c0, num_v_heads, 1, kn, v, g_cs, beta32, A, w, u, meta.chunk_start[c0:c1],
                  meta.chunk_len[c0:c1], num_heads, num_v_heads, 0, *v_args)  # fmt: skip

    def fwd_ho(s0, s1):
        ex.launch("fwd_ho", (s1 - s0) * num_v_heads, 1, 1, qn, kn, w, u, g_cs, h0, seg_start, h, v_new, v_new, o, o,
                  final_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq,
                  meta.seq_chunk_start, walk[s0:s1], num_heads, num_v_heads, use_init, 1 if store_final_state else 0,
                  use_seg, float(scale))  # fmt: skip

    main, side = ex.fork(_tensor_index(kn))
    try:
        with ex.on(side):
            wy_tc(0, ca)
            wy_a = ex.signal(side)
            fwd_ho(0, na)
        ex.wait(main, wy_a)
        wy_tc(ca, meta.num_chunks)
        fwd_ho(na, n)
    finally:
        ex.join(main, side)  # the join
    return h, v_new, final_state, o


# --------------------------------------------------------------------------- #
# the forward on the WY stage's A (the rows whose forward scan is serial)
# --------------------------------------------------------------------------- #
# On an architecture of ``FWD_A_ARCHS`` a call on a host-built table whose forward segment table is serial (no sequence
# split over several scan CTAs, ``ChunkMeta.fwd_segments``) runs two launches instead of the prep, ``wy_tc2`` and
# ``fwd_ho``: ``wy_a``, the WY A producer (``A = bf16(X)``, ``X = (I + L)^-1`` of every chunk and value head by a
# tcgen05 product and TF32x3 merges, within half a BF16 ulp of the FP64 ``X``, beside the prep's rstd_q / rstd_k / g_cs
# / qn / kn bits; one persistent CTA per SM over the (chunk, key head) items), and ``fwd_ho_a``, the fused scan and
# output on that A, qn and kn (``u = A bf16(beta v)`` in FP32, ``w = bf16(A bf16(beta 2^g kn))`` formed in the CTA, w at
# the deterministic forward's rounding point; one CTA per (segment, value head) on ``fwd_ho``'s walk).  ``fwd_ho_a``
# writes the tape's h / v_new / w (:data:`FWD_A_TAPE`) when the call keeps a tape and none when it keeps none
# (:func:`_forward_tape`); o and the final state are the same bits either way.  The tape is the ``T_full`` level's in
# the same layouts, so the backward reads it unchanged (u is never formed in memory: its entry is a placeholder, as
# under ``T_full``).  The route serves FP32 beta, normalized q / k, value-head groups of at most :data:`WY_A_MAX_GROUP`
# and calls without a ``prep`` pin; every other call (BF16 beta among them), and every row whose forward segment table
# splits a sequence, runs the prep, ``wy_tc2`` and ``fwd_ho`` (the split forward keeps its own route).  On sm_107a
# (R200, 212 SMs) the route takes the long serial row of 64 sequences of 4096 tokens: fwd 0.77, fwd+bwd 0.92 and
# checkpoint 0.86 of the prep route's time under both gate regimes, the same bits run to run; the split forward stays
# off there.
FWD_A_ARCHS = ("sm_100a", "sm_103a", "sm_107a")
WY_A_MAX_GROUP = 3
# On an architecture of ``FWD_A_SERIAL_KEEP`` (price factor, fill) a host-built table without plan pins keeps a SERIAL
# forward table where the register planner takes a split one, prices its cheapest serial table at most the factor above
# it (the planner record's ``priced`` entries, :func:`fwd_serial_keep_pricing`) and the serial table's CTAs (sequences x
# HV) fill at least the fill fraction of the SMs; ``CHAIN_PLAN`` then deepens no forward table there and
# :func:`fwd_a_route` serves the row.  A planner table that is serial already keeps every rule.  R200
# (sm_107a, 212 SMs; 4 fresh processes, CUPTI, cold L2) against the split tables: the 3 sequences of 11000 / 12000 /
# 9768 tokens with HV 48 (144 serial CTAs, ratio 1.06) run fwd 0.71-0.85, fwd+bwd 0.89-0.95, checkpoint 0.82-0.90 and
# bwd 1.00 of the split table's time under both gate regimes, the same bits run to run; with HV 24 (72 CTAs, ratio
# 1.51) the serial table is slower (fwd 1.25, fwd+bwd 1.08, checkpoint 1.08 under the bandwidth gate), with HV 12
# (2.74) 21-34 % slower.  The crossover between 1.06 and 1.51 is not measured: 1.10 keeps the measured win, and the
# fill of 0.65 (138 CTAs on 212 SMs) keeps it off the layouts of fewer serial CTAs the price alone admits (4 sequences
# of 4096 tokens with HV 24: 96 CTAs, ratio 1.08, whose split table the forward's value-half split prices), measured
# nowhere.  On B200 the planner keeps the serial table of the HV 48 layout itself.
FWD_A_SERIAL_KEEP: dict[str, tuple[float, float]] = {"sm_107a": (1.10, 0.65)}
# fwd_ho_a's tape word per tape entry (the qn / kn tapes are wy_a's outputs)
FWD_A_TAPE = {"h": 1, "v_new": 2, "w": 8}


def fwd_a_route(
    meta: ChunkMeta, arch: str, q, k, v, beta, normalize_qk: bool, options: ChainOptions
) -> bool:
    """Whether a forward on ``meta`` runs ``wy_a`` and ``fwd_ho_a`` (see :data:`FWD_A_ARCHS`): q and k 16-byte aligned
    (wy_a's tensor maps), the rest as there."""
    if arch not in FWD_A_ARCHS or not _fwd_a_inputs(
        meta, q, k, v, beta, normalize_qk, options
    ):
        return False
    segs = meta.fwd_segments
    if segs.segment_len > 0 and segs.num_segments > meta.num_seqs:
        return False
    return _available("wy_a", arch) and _available("fwd_ho_a", arch)


@lru_cache(maxsize=4096)
def _fwd_scan_record(total_tokens, seq_lens, num_v_heads, device_index, sset, props):
    """The register planner's pricing record of a host layout's forward table without plan pins."""
    _plan, rec = choose_scan_plan("fwd_h", total_tokens, len(seq_lens), num_v_heads, device_index, seq_lens,
                                  sset)  # fmt: skip
    return rec


def fwd_serial_keep_pricing(
    seq_lens,
    num_v_heads: int,
    device_index: int,
    plan: ScanPlan,
    *,
    total_tokens: int | None = None,
) -> dict:
    """The forward table rule of :data:`FWD_A_SERIAL_KEEP` on a host layout whose planner forward table without plan
    pins is ``plan``: ``{"select", "ratio", "fill", "serial", "limit", "min_fill"}``, ``serial`` the planner's cheapest
    serial table, ``ratio`` its price over the price of ``plan`` and ``fill`` its CTAs over the SMs (``select``: ``plan``
    splits a sequence, ``ratio`` is at most the architecture's ``limit`` and ``fill`` at least its ``min_fill``).  Host
    work only."""
    index = int(device_index)
    arch = cake_backend.device_arch(index)
    seq_lens = tuple(int(n) for n in seq_lens)
    limit, min_fill = FWD_A_SERIAL_KEEP.get(arch, (None, None))
    rec: dict[str, Any] = {
        "select": False,
        "ratio": None,
        "fill": None,
        "serial": None,
        "limit": limit,
        "min_fill": min_fill,
    }
    chunks = tuple(-(-n // CHUNK) for n in seq_lens)
    if (
        limit is None
        or min_fill is None
        or not chunks
        or plan.segment_len <= 0
        or max(chunks) <= plan.segment_len
    ):
        return rec
    tokens = sum(seq_lens) if total_tokens is None else int(total_tokens)
    priced = _fwd_scan_record(tokens, seq_lens, int(num_v_heads), index, stage_set(arch),
                              _device_props(index)).get("priced") or []  # fmt: skip
    chosen = [
        cost
        for config, seg_len, cost in priced
        if tuple(config) == tuple(plan.config) and seg_len == plan.segment_len and cost
    ]
    serial = [
        (cost, tuple(config))
        for config, seg_len, cost in priced
        if seg_len == 0 and cost is not None
    ]
    if not chosen or not serial:
        return rec
    cost, config = min(serial)
    ratio = cost / chosen[0]
    fill = len(seq_lens) * int(num_v_heads) / _device_props(index)[0]
    rec.update(
        select=ratio <= limit and fill >= min_fill,
        ratio=round(ratio, 4),
        fill=round(fill, 4),
        serial=ScanPlan(config, 0),
    )
    return rec


def _fwd_a_inputs(
    meta: ChunkMeta,
    q,
    k,
    v,
    beta,
    normalize_qk: bool,
    options: ChainOptions,
    *,
    bf16_beta: bool = False,
) -> bool:
    """The input conditions of the forwards on wy_a's A (:func:`fwd_a_route`, :func:`fwd_split_route`): normalized
    q / k, FP32 beta (BF16 beta too with ``bf16_beta``: the split forward on wy_a's A on an architecture of
    :data:`FWD_SPLIT_A_BF16_BETA_ARCHS` at a value-head group of :data:`FWD_SPLIT_A_BF16_BETA_GROUPS`, outside
    :data:`FWD_SPLIT_A_BF16_BETA_KEEP`), no ``prep``
    pin, a host-built table, value-head groups of at most :data:`WY_A_MAX_GROUP`, q and k 16-byte aligned."""
    num_heads, num_v_heads = int(q.shape[-2]), int(v.shape[-2])
    if (
        not normalize_qk
        or not (
            beta.dtype == torch.float32 or (bf16_beta and beta.dtype == torch.bfloat16)
        )
        or options.prep is not None
        or meta.seq_lens is None
        or num_v_heads > WY_A_MAX_GROUP * num_heads
        or (q.data_ptr() | k.data_ptr()) % TMA_ALIGN_BYTES
    ):
        return False
    return True


# Whether the forward of the call in flight keeps a tape: :func:`cake_gdn_nondet` sets it off around a call that
# records no backward (grad mode off, or no input that requires grad); an autograd Function applied directly keeps one.
_RECORDS_BACKWARD: ContextVar[bool] = ContextVar(
    "cake_gdn_nondet_records_backward", default=True
)
_TOP_SAVED_TENSORS_HOOKS = getattr(
    torch._C._autograd, "_top_saved_tensors_default_hooks", None
)


def _checkpoint_first_pass() -> bool:
    """Whether the call runs in the first pass of a non-reentrant activation checkpoint (``torch.utils.checkpoint``,
    ``use_reentrant=False``): that pass's saved tensors are dropped and the forward runs again before the backward, so
    it keeps no tape.  Read from the innermost saved-tensor hooks: the checkpoint's own pack hook; any other hooks, or
    none, keep the tape."""
    if _TOP_SAVED_TENSORS_HOOKS is None:
        return False
    hooks = _TOP_SAVED_TENSORS_HOOKS(False)
    if hooks is None:
        return False
    pack = hooks[0]
    return getattr(pack, "__module__", None) == "torch.utils.checkpoint" and getattr(
        pack, "__qualname__", ""
    ).startswith("_checkpoint_hook.")


def _forward_tape() -> bool:
    """Whether the forward in flight keeps a tape (:data:`_RECORDS_BACKWARD`, outside a checkpoint's first pass)."""
    return _RECORDS_BACKWARD.get() and not _checkpoint_first_pass()


def _forward_a(q, k, v, g32, beta32, *, meta, arch, scale, initial_state, output_final_state, normalize_qk, options,
               tape, ex) -> dict[str, Any]:  # fmt: skip
    """The forward of :func:`fwd_a_route`'s calls: ``wy_a`` then ``fwd_ho_a``; the tape of
    :func:`cake_gdn_nondet_train_forward`.  ``ex``: the forward's executor (:func:`_train_forward`)."""
    num_heads, num_v_heads = q.shape[-2], v.shape[-2]
    total_tokens = q.numel() // (num_heads * HEAD_DIM)
    device = q.device
    index = _tensor_index(q)
    f32, bf16 = torch.float32, q.dtype
    # wy_a's tensor maps take q / k at their strides: the head views of a packed row are read in place; any other
    # layout is copied into contiguous rows (:func:`_tma_rows`)
    if not (_tma_rows(q) and _tma_rows(k)):
        q, k = ex.rows(_dense, q), ex.rows(_dense, k)
    # fwd_ho_a's tensor map reads v in place where the stages that read v by rows do (:func:`_v_rows`), else a copy
    copy_v = _v_rows(v) is None
    pieces = [(q.shape, bf16), (k.shape, bf16), ((total_tokens, num_heads), f32), ((total_tokens, num_heads), f32),
              ((total_tokens, num_v_heads), f32), ((total_tokens, num_v_heads, CHUNK), bf16)]  # fmt: skip
    if copy_v:
        pieces.append((v.shape, v.dtype))
    state = [((total_tokens, num_v_heads, HEAD_DIM), bf16), (v.shape, v.dtype),
             ((meta.num_chunks, num_v_heads, HEAD_DIM, HEAD_DIM), bf16), (v.shape, v.dtype)]  # fmt: skip
    # the state the tape keeps (cake_plan.tape_state; none without a tape) are views of the forward's one allocation,
    # the rest of the state stands as placeholders (u is never formed in memory)
    kept = cake_plan.tape_state(arch, options.save_state) if tape else ()
    on_tape = [name in kept for name in cake_plan.STATE_NAMES]
    views = ex.carve(
        device, pieces + [s for s, on in zip(state, on_tape, strict=True) if on]
    )
    qn, kn, rstd_q, rstd_k, g_cs, A = views[:6]
    v_dense = views[6] if copy_v else None
    kept_views = iter(views[len(pieces) :])
    w, u, h, v_new = (
        next(kept_views) if on else ex.placeholder(shape, dtype, device)
        for (shape, dtype), on in zip(state, on_tape, strict=True)
    )
    o = ex.empty(v.shape, v.dtype, device)
    workspaces = _workspaces(options, index)
    table = workspaces.table(index)
    # fwd_ho_a binds every tape tensor it does not write to a one-row stand-in (its tensor map encodes, nothing stores)
    word = sum(FWD_A_TAPE[name] for name in kept if name in FWD_A_TAPE)
    rows = workspaces.take(table, "fa_rows_off", (1, 1, HEAD_DIM), bf16, device)
    h_t = (
        h
        if "h" in kept
        else workspaces.take(
            table, "fa_h_off", (1, 1, HEAD_DIM, HEAD_DIM), bf16, device
        )
    )
    v_new_t = v_new if "v_new" in kept else rows
    w_t = w if "w" in kept else rows
    if output_final_state:
        final_state = ex.empty(
            (meta.num_seqs, num_v_heads, HEAD_DIM, HEAD_DIM), f32, device
        )
    else:
        final_state = workspaces.take(
            table, "f_zero_state", (0, num_v_heads, HEAD_DIM, HEAD_DIM), f32, device
        )
    initial_rows = ex.rows(_table_rows, initial_state, meta)
    if initial_rows is not None:
        h0 = ex.rows(torch.Tensor.contiguous, initial_rows)
        if h0.dtype != f32:
            h0 = ex.call(torch.Tensor.float, h0)
        use_init = 1
    else:
        h0, use_init = final_state, 0
    segs = meta.fwd_segments
    walk = _walk(device, segs, options, ex)
    sm_count = _device_props(index)[0]
    launches = [
        ex.prepared(
            "wy_a",
            min(sm_count, meta.num_chunks * num_heads),
            1,
            1,
            k,
            k,
            q,
            g32,
            beta32,
            ex.view(A, torch.uint32),
            rstd_k,
            rstd_q,
            g_cs,
            ex.view(qn, torch.uint32),
            ex.view(kn, torch.uint32),
            meta.chunk_start,
            meta.chunk_len,
            meta.num_chunks,
            num_heads,
            num_v_heads,
        ),  # fmt: skip
        ex.prepared(
            "fwd_ho_a",
            segs.num_segments * num_v_heads,
            1,
            1,
            qn,
            kn,
            v_dense if copy_v else v,
            A,
            g_cs,
            beta32,
            h0,
            final_state,
            h_t,
            h_t,
            v_new_t,
            v_new_t,
            o,
            o,
            final_state,
            w_t,
            w_t,
            meta.chunk_start,
            meta.chunk_len,
            segs.seg_chunk_start,
            segs.seg_seq,
            meta.seq_chunk_start,
            walk,
            num_heads,
            num_v_heads,
            use_init,
            1 if output_final_state else 0,
            0,
            float(scale),
            word,
        ),  # fmt: skip
    ]
    if copy_v:
        ex.call(_dense, v, v_dense)
    for launch in launches:
        ex.fire(launch)
    if output_final_state:
        final_state = ex.rows(_caller_rows, final_state, meta)
    return {
        "arch": arch, "normalize_qk": normalize_qk, "num_heads": num_heads, "num_v_heads": num_v_heads,
        "total_tokens": total_tokens, "qn": qn, "kn": kn, "rstd_q": rstd_q, "rstd_k": rstd_k, "g_cs": g_cs, "A": A,
        "w": w, "u": u, "v": v_dense if copy_v else v, "beta32": beta32, "meta": meta, "scale": float(scale),
        "output": o, "final_state": final_state if output_final_state else None, "initial_state": initial_state,
        "h": h, "v_new": v_new, "options": options, "mode": _TAPE_MODE, "forward": "fwd_ho_a",
        "u_fp32": True,
    }  # fmt: skip


# --------------------------------------------------------------------------- #
# the split forward (the rows whose forward segment table splits a sequence)
# --------------------------------------------------------------------------- #
# On an architecture of ``FWD_SPLIT_ARCHS`` a call on a host-built table whose forward segment table splits a sequence
# runs the one-wave split of the forward scan on the host plan's piece table (:func:`cake_plan.pieces`, the table the
# adjoint split reads, except where it takes the longer pieces of :func:`bwd_one_wave_table`) instead of the
# pre-scan, the stitch and ``fwd_ho``: the front ``wy_a`` (A, rstd_q / rstd_k /
# g_cs / qn / kn) and ``wy_tc2`` with ``recompute = 1`` on that A (w and u), then wave 1, the first piece of every split
# sequence from its initial state (``fwd_fused``, its end state into the B half of the stitch's segment state by
# ``split_out``, its flag 0) beside the affine maps ``[B | M]`` of the middle pieces (``fwd_summary``, side stream,
# joined back), the stitch (``reverse = 0``: the start state of every piece), and wave 2, every other piece from its
# stitched start state (``fwd_fused``; a sequence of one piece runs whole there from its initial state, which the
# stitch copies).  ``fwd_fused`` is ``fwd_ho``'s scan and output on the WY stage's w / u with the tape word of
# :data:`FWD_FUSED_TAPE`: h and v_new when the call keeps a tape (w is the WY stage's), none without one.  The rows
# outside the split's shape class, whose pieces are shorter than the architecture's
# :data:`cake_plan.FORWARD_SPLIT_MIN_PIECE`, keep the prep forward (there the split's fixed costs exceed what it
# saves); so does every call the serial route would refuse (the conditions of :func:`fwd_a_route` but the serial
# table), except a BF16 beta that the split on wy_a's A serves (:data:`FWD_SPLIT_A_BF16_BETA_ARCHS`,
# :data:`FWD_SPLIT_A_BF16_BETA_GROUPS`, :data:`FWD_SPLIT_A_BF16_BETA_KEEP`).  The piece table, the front and the waves
# are the planned form of a (device, row): another form (the A-form waves on wy_a's A) takes the same tables.
FWD_SPLIT_ARCHS = ("sm_100a", "sm_103a")
# fwd_fused's tape word per tape entry
FWD_FUSED_TAPE = {"h": 1, "v_new": 2}
# On an architecture of ``FWD_SPLIT_A_ARCHS`` the split forward runs on wy_a's A alone (no WY stage, u and w never
# formed in memory): both waves are ``fwd_ho_a`` (the serial route's fused scan and output, with the h / v_new / w
# tapes of :data:`FWD_A_TAPE`) on the split tables, and the middle pieces' maps are ``fwd_summary_a`` (the same maps
# and layout as ``fwd_summary``, u and w formed in the CTA, u rounded to BF16 where ``fwd_ho_a`` keeps it in FP32).
# ``fwd_ho_a`` has no ``split_out``: wave 1 stores the end state of each first piece as its sequence's final state,
# which is copied into the B half of the segment state, the first pieces' flags 0 (:data:`SPLIT_A_FLAGS`), before the
# stitch.  B200 (148 SMs, CUPTI, cold L2, the issue row of three sequences of 131071 / 87531 / 43385 tokens at HV 6):
# 145-193 us less per taped forward and 193-238 us less per forward without a tape than the waves on the WY stage's
# w / u.
FWD_SPLIT_A_ARCHS = ("sm_100a", "sm_103a")
# the shortest piece (chunks, the planned piece length) whose split forward runs on wy_a's A, per architecture (none
# listed: every split forward).  Ratios are A-form / W-form time (below 1 the A form is faster), CUPTI, cold L2.  GB300
# (sm_103a, 152 SMs, four fresh processes): the rows of 152- and 155-chunk pieces (the issue row, P3) take 0.91 per
# forward, 0.97 per forward and backward and 0.94 per checkpointed step, the row of 132-chunk pieces (P1) 0.90 / 0.97 /
# 0.96.  The 63-chunk pieces of the pair_h8_hv24 row took 0.88 / 0.97 there but 1.028 (gL) / 1.032 (gB) per checkpointed
# step before the forward replayed its launches (FWD_PLAN).  With the replay (GB300, six fresh processes per form in
# ABBA order, three gate regimes) they take 0.84-0.85 per forward (0.85-0.86 in a CUDA graph), 0.95 per forward and
# backward (eager and in a CUDA graph) and 0.91 per checkpointed step in a CUDA graph; the backward is unchanged (1.00).
# The eager checkpointed step is slower on A: under the logsigmoid(N(0, 1)) gate and FLA's initialization all 12
# readings of six runs (four cross-process, two in-process) are 1.009-1.044 (0.999-1.020 under the other gate regimes),
# and one in-process A/B (five groups) has every group slower there (1.019, 1.015).  The A form launches once more per
# forward (19 launches per checkpointed step instead of 17), and the eager step's CUPTI span minus its GPU busy time
# rises by 0.17-0.21 ms.  Pieces of 63 chunks and more run on A.  No piece of 48-62 chunks (the split's shape class,
# cake_plan.FORWARD_SPLIT_MIN_PIECE, starts at 48) was measured: those keep the waves on the WY stage's w / u.  B200
# (sm_100a) takes the A form on every split row, 63-chunk pieces included (pair_h8_hv24: 0.85 / 0.95 / 0.98).  B300
# (sm_103a, 148 SMs; the pair_h8_hv24 row cuts 63-chunk pieces there too) is not measured.
FWD_SPLIT_A_MIN_PIECE: Mapping[str, int] = MappingProxyType({"sm_103a": 63})
# The shortest piece (chunks) whose split forward runs on wy_a's A inside a CUDA graph capture, per architecture (none
# listed: every captured split forward outside PV_VN32_U_FP32_GROUPS in the graph-only short-piece band).  Inside a
# capture host issue is absent, so sm_103a takes wy_a's A on short pieces too (faster than the W form and admits
# BF16 beta at HV = 3 H); in the graph-only band (< FORWARD_SPLIT_MIN_PIECE), value-head groups in
# PV_VN32_U_FP32_GROUPS (G = 2) keep the W form so a dht backward stays on pv_tf32 instead of walking vn32.
FWD_SPLIT_A_GRAPH_MIN_PIECE: Mapping[str, int] = MappingProxyType({})
# On an architecture of ``FWD_SPLIT_A_BF16_BETA_ARCHS``, at a value-head group of ``FWD_SPLIT_A_BF16_BETA_GROUPS``, the
# split forward on wy_a's A (:func:`_fwd_split_a`) also takes a call with BF16 beta: the forward writes an FP32 copy of
# beta (``beta32``, exact) into its allocation right before ``wy_a``, and the launches and the tape read that copy as
# they read an FP32 beta.  So o and the final state of such a call have the bits of the same call with that beta in
# FP32, and its backward runs on that call's tape (u in FP32, the M-share maps where the call plans M-share but the
# case of :data:`FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE`, and under save_state=False with a final-state gradient the state
# rebuilt on this route) with the tails' BF16 dbeta form, as after the prep forward.  The serial A form, the split's
# waves on the WY stage's w / u, the value-head groups of one and two (no split row of theirs was timed; a group of two
# with a final-state gradient would walk vn32) and the device forms of :data:`FWD_SPLIT_A_BF16_BETA_KEEP` keep FP32
# beta only: a BF16 beta runs the prep forward there.  ``()`` in either switch keeps every call with BF16 beta on the
# prep forward (0.2.14).  Timed against 0.2.14 in the same processes (BF16 beta, decays log-spaced per value head, 12
# fresh processes per row, CUPTI span, cold L2, an A/A noise band; eager and in a CUDA graph; with a final-state
# gradient, save_state True and False, and without states) on the three H = 2, HV = 6 packs (131,071 + 87,531 + 43,385,
# 128,147 + 131,027 and 126,565 + 32,714 + 33,696 + 15,081 + 22,979 + 10,782 tokens) and, on B200, the H = 8, HV = 24
# row, every row is faster or within noise.  0.2.15 / 0.2.14 time (time saved per call): B200 forward 0.545-0.769
# (250..605 us), forward + backward 0.812-0.934 (158..884 us), checkpointed step 0.756-0.949 (162..1482 us); GB300
# 0.558-0.779 (297..588 us), 0.813-0.920 (292..840 us) and 0.757-0.872 (538..1423 us); GB200 0.583-0.769 (322..582 us),
# 0.813-0.921 (293..850 us) and 0.759-0.854 (716..1428 us).  The backward alone: with a final-state gradient under
# save_state=False 0.907-0.975 (84..295 us; the state is rebuilt on this route), on a kept state within noise (0.2.14's
# walk), and without states 0.981-0.987 (30..48 us) on B200's three packs (M-share), within noise elsewhere.  The
# 32-draw BF16 naive tier vs FP64 held on every output of those calls on B200 and GB300.  sm_107a keeps 0.2.14's
# launches and bits; B300 (sm_103a, 148 SMs) was not timed.
FWD_SPLIT_A_BF16_BETA_ARCHS: tuple[str, ...] = ("sm_100a", "sm_103a")
FWD_SPLIT_A_BF16_BETA_GROUPS: tuple[int, ...] = (3,)
# The device forms (architecture, SM count, H, HV) at which a call with BF16 beta keeps the prep forward although the
# two switches above admit it (:func:`fwd_split_route`; an FP32 beta is not affected).  Empty: every call the two
# switches admit takes the split forward on wy_a's A.  0.2.15 listed H = 8, HV = 24 on the two 152-SM Grace-host boards
# (GB300: sm_103a, GB200: sm_100a): there, on the 11000 / 12000 / 9768-token row with a final-state gradient on a kept
# state, the eager checkpointed step on the split forward was slower than on the prep forward beyond the noise band
# (CUPTI span; GB300 +183.6 us, GB200 +131.5 us), its eager step being bound by the host's issue.  0.2.16 cuts that
# issue (:data:`SPLIT_A_FLAGS`: no fill of the first pieces' flags; the forward's plan holds the end-state view and
# the placeholders) and takes the split there.  Against 0.2.15's prep forward on that layout (BF16 beta, decays
# log-spaced per value head, 12 fresh processes per row, CUPTI span, cold L2, an A/A noise band; eager and in a CUDA
# graph; with a final-state gradient, save_state True and False, and without states) no row is slower beyond the band
# on GB300 or GB200: the forward takes 0.53-0.71 times 0.2.15's time, the forward and backward 0.81-0.94 times, the
# checkpointed step in a CUDA graph 0.75-0.80 times, and the eager checkpointed step with a final-state gradient on a
# kept state is within noise (GB300 +117.0 us [+49.4, +184.7], and on three more nodes +36.6 us [-7.1, +80.3], +72.9
# us [+35.2, +110.5] and +123.3 us [+15.0, +231.7]; GB200 +14.2 us [-12.9, +41.2] and on a second node +12.2 us [-27.7,
# +52.2]), above 0.2.15's median on every GB300 run.  That row's gap depends on the node: 0.2.15's split forward there
# took +125 to +301 us more than the prep forward on the GB300 nodes timed and +131 to +171 us on GB200 (CUPTI span),
# and 0.2.16 cuts about 110 us of it.
# ``{("sm_103a", 152, 8, 24), ("sm_100a", 152, 8, 24)}`` restores 0.2.15's routes there.
FWD_SPLIT_A_BF16_BETA_KEEP: frozenset[tuple[str, int, int, int]] = frozenset()
# M-share (:data:`M_SHARE_ARCHS`) in the backward of a call with BF16 beta (on the split forward on wy_a's A, the only
# forward that keeps M-share's maps for one) whose final state receives a gradient on a kept state (``save_state``:
# the backward rebuilds nothing): ``False`` leaves the maps the forward kept unread where the call's table plans
# M-share, so that backward walks the adjoint's own maps (``dhu_tc2_dvl32_gm``, the plain stitch and the walks the
# backward of 0.2.14's prep forward runs there, on the FP32-u tape); ``True`` reads them as planned.  The backward
# decides it from the gradient autograd gives the final state (:func:`split_a_m_share`, read in
# :func:`_general_backward`): the forward, its tape and its saved list are the plan's either way.  On B200 (the only
# device whose plan takes M-share) with a final-state gradient on the kept state of the 131,071 + 87,531 +
# 43,385-token row, M-share's backward was no faster than that walk, and eager in one of two runs 17.7 us slower than
# 0.2.14's backward beyond the noise band (that walk: within noise of 0.2.14, -2.3..+1.5 us on the three H = 2, HV = 6
# packs); under ``save_state=False`` and without states it was faster, and those calls keep M-share, as does a call
# whose final state receives no gradient.  FP32-beta calls keep M-share as planned.
FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE = False
# The flags of the segment state of the split forward on wy_a's A and of its state rebuild (:func:`_split_flags`):
# the stitch reads the flag of every first and middle piece of a split sequence (1: the segment holds a map, 0: an
# end state), ``fwd_summary_a`` sets the flag of each middle piece it summarizes to 1, and no launch writes another
# flag or another value.  So a flag buffer of one layout (one :class:`ForwardSplit` of the host table cache) and
# value-head count, zeroed once when it is made, holds every flag the stitch reads on each of that layout's calls: the
# calls skip the fill of the first pieces' flags (``index_fill_``) that the buffer pooled for every layout needs, one
# aten launch and its host work per forward and per state rebuild, and a forward plan also keeps the view of the B
# halves of the pooled segment state (the copy of wave 1's end states writes through it) instead of making it per call.
# The first call of a layout on a stream makes the buffer (``torch.zeros``, one aten launch), so the saving is for a
# layout that repeats.  The bits do not change.  A CUDA graph capture, a call on fresh workspaces (``host_cache`` off)
# and a split built for its call (not cached: ``ready`` ``None``) take the pooled buffer and the fill.  ``False``:
# every call takes the pooled buffer, the fill and a view per call (0.2.15).
SPLIT_A_FLAGS = True
# (device, caller stream, id of the split, HV) -> (weakref to the split, its zeroed flag buffer) of
# :func:`_split_flags`, for the ``_HOST_TABLES_LIMIT`` most recently used keys (the weakref holds no strong reference
# to the split so evicting or dropping the table frees it, and its callback drops the entry when the split is collected
# so the id never aliases a new split); changed and read under ``_SPLIT_FLAGS_LOCK`` (reentrant: a collection during an
# eviction can run the callback on the same thread)
_SPLIT_FLAGS: dict = {}
_SPLIT_FLAGS_LOCK = threading.RLock()
# the stages of the split forward on wy_a's A, and of the split forward on the WY stage's w / u
FWD_SPLIT_A_STAGES = ("wy_a", "fwd_ho_a", "fwd_summary_a", "stitch")
FWD_SPLIT_W_STAGES = ("wy_a", "wy_tc2", "fwd_fused", "fwd_summary", "stitch")
# fwd_summary's output layout into the stitch's [B | M] FP32 [K][V + K] block: b_head, b_row, m_head, m_row, m_col
_SUMMARY_LAYOUT = (
    HEAD_DIM * 2 * HEAD_DIM,
    2 * HEAD_DIM,
    HEAD_DIM * 2 * HEAD_DIM,
    2 * HEAD_DIM,
    HEAD_DIM,
)


@dataclass(frozen=True)
class ForwardSplit:
    """The tables of the one-wave split forward over a piece table (:func:`forward_split_tables`): the pieces as a
    segment table (``seg_chunk_start``, ``seg_seq``, ``seq_seg_start``), ``first_end`` (the table's
    ``seq_chunk_start`` with each split sequence ending at the end of its first piece, so wave 1 stores that piece's
    end state), the walks of wave 1 (``first``: each split sequence's first piece), of the summary (``middle``) and of
    wave 2 (``rest``: every other piece, and the one piece of every unsplit sequence), and ``slot`` (the identity: the
    summary's map of piece ``s`` goes to segment ``s``); ``first_index`` (``first`` as int64) and ``first_seq`` (int64,
    the sequence of each first piece; ``None`` where every sequence splits, in table order) index the copy of wave 1's
    end states into the segment state when the waves run ``fwd_ho_a`` (:data:`FWD_SPLIT_A_ARCHS`).  ``one_stream``:
    the summary then wave 1 on the caller's stream instead of the summary on a side stream (the same kernels and
    bits).  ``ready``: the write of cached tables (both copies; :func:`_use_table`; ``None``: tables built for their
    call)."""

    seg_chunk_start: torch.Tensor
    seg_seq: torch.Tensor
    seq_seg_start: torch.Tensor
    first_end: torch.Tensor
    first: torch.Tensor
    middle: torch.Tensor
    rest: torch.Tensor
    slot: torch.Tensor
    first_index: torch.Tensor
    first_seq: torch.Tensor | None
    num_segments: int
    num_first: int
    num_middle: int
    num_rest: int
    length: int
    one_stream: bool = False
    ready: TableReady | None = None


def forward_split_lists(chunks, length: int) -> tuple[list[int], ...]:
    """The host lists of :class:`ForwardSplit` for sequences of ``chunks`` chunks (table order) at piece length
    ``length``: ``seg_chunk_start``, ``seg_seq``, ``seq_seg_start``, ``first_end``, ``first``, ``middle``, ``rest``
    (pieces by :func:`segment_bounds`: balanced to within one chunk, ``ceil(n / length)`` of them)."""
    seg_chunk_start: list[int] = [0]
    seg_seq: list[int] = []
    seq_seg_start: list[int] = [0]
    first_end: list[int] = [0]
    first: list[int] = []
    middle: list[int] = []
    rest: list[int] = []
    for seq, n in enumerate(int(c) for c in chunks):
        c0, s0 = seg_chunk_start[-1], len(seg_seq)
        bounds = segment_bounds(n, int(length))
        seg_chunk_start.extend(c0 + b for b in bounds[1:])
        seg_seq.extend([seq] * (len(bounds) - 1))
        seq_seg_start.append(len(seg_seq))
        count = len(bounds) - 1
        if count >= 2:
            first.append(s0)
            first_end.append(c0 + bounds[1])
            middle.extend(range(s0 + 1, s0 + count - 1))
            rest.extend(range(s0 + 1, s0 + count))
        else:
            first_end.append(c0 + n)
            rest.append(s0)
    return seg_chunk_start, seg_seq, seq_seg_start, first_end, first, middle, rest


def forward_split_tables(
    chunks: tuple[int, ...], length: int, device_index: int, one_stream: bool = False
) -> ForwardSplit:
    """:class:`ForwardSplit` of sequences of ``chunks`` chunks (table order) at piece length ``length``, copied to CUDA
    device ``device_index`` in two transfers (the int32 tables, the int64 indices)."""
    lists = forward_split_lists(chunks, length)
    num_segments = len(lists[1])
    parts = [*lists, list(range(num_segments))]
    # an empty walk binds a one-entry table (its launch is skipped)
    parts = [part if part else [0] for part in parts]
    table = torch.tensor([x for part in parts for x in part], dtype=torch.int32)
    device = torch.device("cuda", int(device_index))
    table = table.pin_memory().to(device, non_blocking=True)
    views = []
    offset = 0
    for part in parts:
        views.append(table[offset : offset + len(part)])
        offset += len(part)
    # the int64 indices of the copy of wave 1's end states (fwd_ho_a waves): first pieces and their sequences
    first = lists[4]
    first_seq = [lists[1][s] for s in first]
    index = torch.tensor(
        first + (first_seq if first_seq != list(range(len(chunks))) else []),
        dtype=torch.int64,
    )
    index = index.pin_memory().to(device, non_blocking=True)
    first_index = index[: len(first)]
    first_seq_index = index[len(first) :] if index.numel() > len(first) else None
    return ForwardSplit(seg_chunk_start=views[0], seg_seq=views[1], seq_seg_start=views[2], first_end=views[3],
                        first=views[4], middle=views[5], rest=views[6], slot=views[7],
                        first_index=first_index, first_seq=first_seq_index, num_segments=num_segments,
                        num_first=len(first), num_middle=len(lists[5]), num_rest=len(lists[6]), length=int(length),
                        one_stream=bool(one_stream))  # fmt: skip


def forward_split_length(
    meta: ChunkMeta,
    arch: str,
    num_v_heads: int,
    device_index: int,
    *,
    capturing: bool = False,
) -> int | None:
    """The piece length of the split forward of a host-built ``meta`` on ``arch``: the host plan's
    (:func:`cake_plan.pieces`) where ``meta``'s forward segment table splits a sequence and the row is in the split's
    shape class (:func:`cake_plan.forward_split_length`), else ``None``."""
    segs = meta.fwd_segments
    if arch not in FWD_SPLIT_ARCHS or meta.seq_lens is None:
        return None
    if not (segs.segment_len > 0 and segs.num_segments > meta.num_seqs):
        return None
    plan = cake_plan.host_plan(
        tuple(meta.seq_lens), int(num_v_heads), int(device_index)
    )
    return cake_plan.forward_split_length(arch, plan.pieces, capturing=capturing)


def _m_share_planned(meta: ChunkMeta, num_v_heads: int, device_index: int) -> bool:
    """Whether a host-built ``meta`` takes M-share (:data:`M_SHARE_ARCHS`): it carries the split forward's tables and the
    one-wave split of the adjoint walk on the same pieces (one length, the same segments, the forward's middle pieces
    the backward's (``num_gonly``)), the device's architecture is one of :data:`M_SHARE_ARCHS` with the stitch composing the
    end adjoints and the M-share stages delivered, and :func:`cake_plan.m_share` takes it on the device."""
    split, split1, segs = meta.fwd_split, meta.bwd_split, meta.bwd_segments
    if split is None or split1 is None or not split1.num_gonly or meta.seq_lens is None:
        return False
    if (
        split.length != segs.segment_len
        or split.num_segments != segs.num_segments
        or split.num_middle != split1.num_gonly
    ):
        return False
    index = int(device_index)
    arch = cake_backend.device_arch(index)
    if arch not in M_SHARE_ARCHS or _adjoint_chain_stage(arch) != "stitch":
        return False
    if not all(_available(stage, arch) for stage in M_SHARE_STAGES):
        return False
    plan = cake_plan.host_plan(tuple(meta.seq_lens), int(num_v_heads), index)
    return cake_plan.m_share(plan.chunks, int(num_v_heads), arch, plan.sm_count)


def _host_forward_split(
    meta: ChunkMeta,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions,
    *,
    capturing: bool = False,
) -> ForwardSplit | None:
    """:func:`forward_split_tables` of a host-built ``meta`` (its sequences in table order; wave 1 on one stream under
    ``streams = 1``), cached (:func:`_cached_tables`), or ``None`` where :func:`forward_split_length` gives none or
    ``options`` pin the scan tables (``scan_config`` / ``segment_chunks``: the prep forward's split scan runs as
    pinned)."""
    if options.scan_config is not None or options.segment_chunks is not None:
        return None
    one_stream = options.streams == 1
    length = forward_split_length(
        meta,
        cake_backend.device_arch(int(device_index)),
        num_v_heads,
        device_index,
        capturing=capturing,
    )
    if length is None:
        return None
    chunks = cake_plan.chunk_counts(meta.seq_lens)
    if meta.order is not None:
        chunks = tuple(chunks[seq] for seq in meta.order)
    key = (tuple(chunks), length, int(device_index), one_stream)
    return _cached_tables(_FORWARD_SPLITS, key, int(device_index),
                          lambda: forward_split_tables(*key))  # fmt: skip


def _active_fwd_split(meta: ChunkMeta, capturing: bool) -> ForwardSplit | None:
    """The split forward tables active for a call on ``meta``: ``meta.fwd_split`` always, or
    ``meta.fwd_split_graph`` inside a CUDA graph capture."""
    if meta.fwd_split is not None:
        return meta.fwd_split
    return getattr(meta, "fwd_split_graph", None) if capturing else None


def fwd_split_route(
    meta: ChunkMeta,
    arch: str,
    q,
    k,
    v,
    beta,
    normalize_qk: bool,
    options: ChainOptions,
    *,
    capturing: bool = False,
) -> bool:
    """Whether a forward on ``meta`` runs the split forward (see :data:`FWD_SPLIT_ARCHS`): ``meta`` carries its tables
    (:attr:`ChunkMeta.fwd_split`, or :attr:`ChunkMeta.fwd_split_graph` when ``capturing``) and the call meets
    :func:`fwd_a_route`'s other conditions, a BF16 beta included where the split runs on wy_a's A on an architecture of
    :data:`FWD_SPLIT_A_BF16_BETA_ARCHS` at a value-head group of :data:`FWD_SPLIT_A_BF16_BETA_GROUPS`, outside the
    device forms of :data:`FWD_SPLIT_A_BF16_BETA_KEEP`."""
    split = _active_fwd_split(meta, capturing)
    if split is None or arch not in FWD_SPLIT_ARCHS:
        return False
    num_heads, num_v_heads = int(q.shape[-2]), int(v.shape[-2])
    group = (
        num_v_heads // num_heads if num_heads and num_v_heads % num_heads == 0 else None
    )
    a_form = _fwd_split_a(arch, split.length, capturing=capturing, group=group)
    bf16_beta = (
        a_form
        and beta.dtype == torch.bfloat16
        and arch in FWD_SPLIT_A_BF16_BETA_ARCHS
        and any(num_v_heads == g * num_heads for g in FWD_SPLIT_A_BF16_BETA_GROUPS)
        and not _bf16_beta_keeps_prep(arch, num_heads, num_v_heads, q)
    )
    if not _fwd_a_inputs(
        meta, q, k, v, beta, normalize_qk, options, bf16_beta=bf16_beta
    ):
        return False
    return a_form or all(_available(stage, arch) for stage in FWD_SPLIT_W_STAGES)


def _fwd_split_a(
    arch: str,
    length: int,
    *,
    capturing: bool = False,
    group: int | None = None,
) -> bool:
    """Whether the split forward on ``arch`` at piece length ``length`` (chunks) runs on wy_a's A
    (:data:`FWD_SPLIT_A_ARCHS`, pieces of at least :data:`FWD_SPLIT_A_MIN_PIECE` chunks, or
    :data:`FWD_SPLIT_A_GRAPH_MIN_PIECE` when ``capturing``, its stages delivered): a shape-only choice from the host
    plan's piece length (in the graph-only band below :data:`cake_plan.FORWARD_SPLIT_MIN_PIECE`, groups in
    :data:`PV_VN32_U_FP32_GROUPS` keep the W form so a dht backward avoids ``vn32``)."""
    if arch not in FWD_SPLIT_A_ARCHS:
        return False
    if capturing:
        floor = FWD_SPLIT_A_GRAPH_MIN_PIECE.get(arch, 0)
        if (
            int(length) < cake_plan.FORWARD_SPLIT_MIN_PIECE.get(arch, 1 << 30)
            and group is not None
            and int(group) in PV_VN32_U_FP32_GROUPS
        ):
            return False
    else:
        floor = FWD_SPLIT_A_MIN_PIECE.get(arch, 0)
    return int(length) >= floor and all(
        _available(stage, arch) for stage in FWD_SPLIT_A_STAGES
    )


def _bf16_beta_keeps_prep(arch: str, num_heads: int, num_v_heads: int, q) -> bool:
    """Whether a call with BF16 beta at ``num_heads`` / ``num_v_heads`` on ``arch`` keeps the prep forward on q's
    device (:data:`FWD_SPLIT_A_BF16_BETA_KEEP`).  The device's SM count is read only where the switch lists a form of
    that architecture and those head counts."""
    heads = (int(num_heads), int(num_v_heads))
    listed = {(form[0], *form[2:]) for form in FWD_SPLIT_A_BF16_BETA_KEEP}
    if (arch, *heads) not in listed:
        return False
    sm_count = int(_device_props(_tensor_index(q))[0])
    return (arch, sm_count, *heads) in FWD_SPLIT_A_BF16_BETA_KEEP


def split_a_m_share(
    planned: bool, beta_dtype: torch.dtype, final_state_grad: bool, save_state: bool
) -> bool:
    """Whether the backward of a call reads M-share's maps (the segment state its taped split forward kept,
    :data:`M_SHARE_ARCHS`): where the forward kept them (``planned``: ``ctx.m_share``, the table's
    :attr:`ChunkMeta.m_share`), except the backward of a call with BF16 beta (``beta_dtype``; only the split forward on
    wy_a's A keeps the maps for one) whose final state receives a gradient (``final_state_grad``, :func:`_grads_of`) on
    a kept state (``save_state``) while :data:`FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE` is off.  Read by the backward alone
    (:func:`_general_backward`): the forward, its tape, the saved segment state or its placeholder and ``ctx.m_share``
    are the plan's, so a checkpoint's first pass and its recompute agree, and a call with a final-state gradient
    records and replays no backward plan."""
    if not planned:
        return False
    if FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE or beta_dtype != torch.bfloat16:
        return True
    return not (final_state_grad and save_state)


def _split_flags(
    split: ForwardSplit, num_v_heads: int, device_index: int, workspaces: Workspaces
) -> torch.Tensor | None:
    """The flag buffer ``[num_segments, HV]`` (int32) of ``split``'s layout at ``num_v_heads`` value heads on the
    current stream of CUDA device ``device_index`` (:data:`SPLIT_A_FLAGS`), made by ``torch.zeros`` on that stream at
    its first use, so every launch that reads or writes it on that stream runs after its zeros; ``None`` where the call
    takes the pooled buffer and fills its first pieces' flags: the switch off, ``workspaces`` other than the pooled ones
    (a CUDA graph capture, ``host_cache`` off), or a split built for its call (``ready`` ``None``: not of the host table
    cache, so a buffer of its own would be zeroed on each call and kept past it)."""
    if not SPLIT_A_FLAGS or workspaces is not _POOLED or split.ready is None:
        return None
    key = (_stream_key(device_index), id(split), int(num_v_heads))
    with _SPLIT_FLAGS_LOCK:
        table = _SPLIT_FLAGS
        found = table.pop(key, None)
        if found is not None and found[0]() is split:
            table[key] = found
            return found[1]
    flags = torch.zeros((split.num_segments, int(num_v_heads)), dtype=torch.int32,
                        device=torch.device("cuda", device_index))  # fmt: skip
    with _SPLIT_FLAGS_LOCK:
        table = _SPLIT_FLAGS
        found = table.pop(key, None)
        if found is not None and found[0]() is split:
            table[key] = found
            return found[1]

        def _evict(ref, *, _key=key, _table=table) -> None:
            with _SPLIT_FLAGS_LOCK:
                cur = _table.get(_key)
                if cur is not None and cur[0] is ref:
                    del _table[_key]

        ref = weakref.ref(split, _evict)
        if key not in table and len(table) >= _HOST_TABLES_LIMIT:
            del table[next(iter(table))]
        table[key] = (ref, flags)
    return flags


# (device, caller stream) -> the fork and the join event of the state rebuild's side stream (:func:`_fork_events`)
_FORK_EVENTS: dict = {}


def _fork_events(device_index: int, main) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    """The fork and the join event of the side stream forked from the caller's stream ``main`` by the state rebuild of
    the split forward on wy_a's A (:func:`_rebuild_state_on_route`), made once per (device, caller stream) and recorded
    again by each rebuild right before its wait, as a recorded plan's (:class:`_ForwardPlan`): a wait reads the event's
    latest record."""
    key = (device_index, main.cuda_stream)
    found = _FORK_EVENTS.get(key)
    if found is None:
        found = _FORK_EVENTS[key] = (torch.cuda.Event(), torch.cuda.Event())
    return found


def _forward_split(q, k, v, g32, beta, *, meta, arch, scale, initial_state, output_final_state, normalize_qk, options,
                   tape, ex, capturing: bool = False) -> dict[str, Any]:  # fmt: skip
    """The forward of :func:`fwd_split_route`'s calls (:data:`FWD_SPLIT_ARCHS`); the tape of
    :func:`cake_gdn_nondet_train_forward`.  ``beta``: FP32 rows, or BF16 ones on wy_a's A
    (:data:`FWD_SPLIT_A_BF16_BETA_ARCHS`).  ``ex``: the forward's executor (:func:`_train_forward`)."""
    split = cast("ForwardSplit", _active_fwd_split(meta, capturing))
    num_heads, num_v_heads = q.shape[-2], v.shape[-2]
    group = num_v_heads // num_heads
    if _fwd_split_a(arch, split.length, capturing=capturing, group=group):
        return _forward_split_a(q, k, v, g32, beta, meta=meta, arch=arch, scale=scale, initial_state=initial_state,
                                output_final_state=output_final_state, normalize_qk=normalize_qk, options=options,
                                tape=tape, ex=ex, split=split)  # fmt: skip
    beta32 = beta  # FP32 (fwd_split_route)
    total_tokens = q.numel() // (num_heads * HEAD_DIM)
    device = q.device
    index = _tensor_index(q)
    f32, bf16 = torch.float32, q.dtype
    if not (_tma_rows(q) and _tma_rows(k)):
        q, k = ex.rows(_dense, q), ex.rows(_dense, k)
    # wy_tc2 reads v by rows at its token pitch (:func:`_v_rows`); any other layout, a contiguous v whose base is not
    # 16-byte aligned among them, is copied into contiguous rows
    v_rows = _v_rows(v)
    copy_v = v_rows is None
    if v_rows is None:
        v_rows = num_v_heads
    pieces = [(q.shape, bf16), (k.shape, bf16), ((total_tokens, num_heads), f32), ((total_tokens, num_heads), f32),
              ((total_tokens, num_v_heads), f32), ((total_tokens, num_v_heads, CHUNK), bf16)]  # fmt: skip
    if copy_v:
        pieces.append((v.shape, v.dtype))
    state = [((total_tokens, num_v_heads, HEAD_DIM), bf16), (v.shape, v.dtype),
             ((meta.num_chunks, num_v_heads, HEAD_DIM, HEAD_DIM), bf16), (v.shape, v.dtype)]  # fmt: skip
    # the tape's state are views of the forward's one allocation; w and u are formed in memory either way (both waves
    # and the summary read them): off the tape each is an allocation of its own, freed when the forward returns; h and
    # v_new off the tape stand as placeholders (fwd_fused stores neither)
    kept = cake_plan.tape_state(arch, options.save_state) if tape else ()
    on_tape = [name in kept for name in cake_plan.STATE_NAMES]
    views = ex.carve(
        device, pieces + [s for s, on in zip(state, on_tape, strict=True) if on]
    )
    qn, kn, rstd_q, rstd_k, g_cs, A = views[:6]
    v_dense = views[6] if copy_v else None
    kept_views = iter(views[len(pieces) :])
    named: dict[str, torch.Tensor] = {}
    for name, (shape, dtype), on in zip(
        cake_plan.STATE_NAMES, state, on_tape, strict=True
    ):
        if on:
            named[name] = next(kept_views)
        elif name in ("w", "u"):
            named[name] = ex.empty(shape, dtype, device)
        else:
            named[name] = ex.placeholder(shape, dtype, device)
    w, u, h, v_new = (named[name] for name in cake_plan.STATE_NAMES)
    o = ex.empty(v.shape, v.dtype, device)
    workspaces = _workspaces(options, index)
    table = workspaces.table(index)
    word = sum(FWD_FUSED_TAPE[name] for name in kept if name in FWD_FUSED_TAPE)
    rows = workspaces.take(table, "fa_rows_off", (1, 1, HEAD_DIM), bf16, device)
    h_t = (
        h
        if "h" in kept
        else workspaces.take(
            table, "fa_h_off", (1, 1, HEAD_DIM, HEAD_DIM), bf16, device
        )
    )
    v_new_t = v_new if "v_new" in kept else rows
    if output_final_state:
        final_state = ex.empty(
            (meta.num_seqs, num_v_heads, HEAD_DIM, HEAD_DIM), f32, device
        )
    else:
        final_state = workspaces.take(
            table, "f_zero_state", (0, num_v_heads, HEAD_DIM, HEAD_DIM), f32, device
        )
    initial_rows = ex.rows(_table_rows, initial_state, meta)
    if initial_rows is not None:
        h0 = ex.rows(torch.Tensor.contiguous, initial_rows)
        if h0.dtype != f32:
            h0 = ex.call(torch.Tensor.float, h0)
        use_init = 1
    else:
        h0, use_init = final_state, 0
    hv = num_v_heads
    # under M-share (``meta.m_share``) a taped forward's segment state is an allocation of its own, kept on the tape
    # (``"m_share"``): the backward's first wave reads the middle pieces' M halves the summary stores in it
    m_share = tape and meta.m_share
    seg_state = (
        ex.empty((split.num_segments, hv, HEAD_DIM, 2 * HEAD_DIM), f32, device)
        if m_share
        else workspaces.take(
            table,
            "f_seg_state",
            (split.num_segments, hv, HEAD_DIM, 2 * HEAD_DIM),
            f32,
            device,
        )
    )
    seg_flag = workspaces.take(
        table, "f_seg_flag", (split.num_segments, hv), torch.int32, device
    )
    seg_start = workspaces.take(
        table, "f_seg_start", (split.num_segments, hv, HEAD_DIM, HEAD_DIM), f32, device
    )
    sm_count = _device_props(index)[0]
    v_in = v_dense if copy_v else v

    def fused(walk, count, ends, use_seg, store_final, split_out):
        return ex.prepared("fwd_fused", count * hv, 1, 1, qn, kn, w, u, g_cs, h0, seg_start, h_t, v_new_t, v_new_t, o,
                           o, final_state, meta.chunk_start, meta.chunk_len, split.seg_chunk_start, split.seg_seq,
                           ends, walk, num_heads, hv, use_init, store_final, use_seg, float(scale), word, seg_state,
                           seg_flag, split_out)  # fmt: skip

    front = [
        ex.prepared(
            "wy_a",
            min(sm_count, meta.num_chunks * num_heads),
            1,
            1,
            k,
            k,
            q,
            g32,
            beta32,
            ex.view(A, torch.uint32),
            rstd_k,
            rstd_q,
            g_cs,
            ex.view(qn, torch.uint32),
            ex.view(kn, torch.uint32),
            meta.chunk_start,
            meta.chunk_len,
            meta.num_chunks,
            num_heads,
            hv,
        ),  # fmt: skip
        ex.prepared(
            "wy_tc2",
            meta.num_chunks,
            hv,
            1,
            kn,
            v_in,
            g_cs,
            beta32,
            A,
            w,
            u,
            meta.chunk_start,
            meta.chunk_len,
            num_heads,
            hv,
            1,
            v_rows,
        ),  # fmt: skip
    ]
    wave1 = (
        fused(split.first, split.num_first, split.first_end, 0, 1, 1)
        if split.num_first
        else None
    )
    summary = (
        ex.prepared(
            "fwd_summary",
            split.num_middle * hv,
            1,
            1,
            kn,
            w,
            u,
            g_cs,
            seg_state,
            seg_state,
            seg_flag,
            meta.chunk_start,
            meta.chunk_len,
            split.seg_chunk_start,
            split.middle,
            split.slot,
            num_heads,
            hv,
            *_SUMMARY_LAYOUT,
        )  # fmt: skip
        if split.num_middle
        else None
    )
    stitch = ex.prepared("stitch", meta.num_seqs, hv, STITCH_VSPLIT, seg_state, h0, seg_start, split.seq_seg_start,
                         seg_flag, hv, use_init, 0)  # fmt: skip
    wave2 = fused(
        split.rest,
        split.num_rest,
        meta.seq_chunk_start,
        1,
        1 if output_final_state else 0,
        0,
    )
    if copy_v:
        ex.call(_dense, v, v_dense)
    for launch in front:
        ex.fire(launch)
    if summary is None or wave1 is None or split.one_stream:
        for launch in (summary, wave1):
            if launch is not None:
                ex.fire(launch)
    else:
        main, side = ex.fork(index)
        try:
            with ex.on(side):
                ex.fire(summary)
            ex.fire(wave1)
        finally:
            ex.join(main, side)  # the join
    ex.fire(stitch)
    ex.fire(wave2)
    if output_final_state:
        final_state = ex.rows(_caller_rows, final_state, meta)
    return {
        "arch": arch, "normalize_qk": normalize_qk, "num_heads": num_heads, "num_v_heads": num_v_heads,
        "total_tokens": total_tokens, "qn": qn, "kn": kn, "rstd_q": rstd_q, "rstd_k": rstd_k, "g_cs": g_cs, "A": A,
        "w": w, "u": u, "v": v_in, "beta32": beta32, "meta": meta, "scale": float(scale),
        "output": o, "final_state": final_state if output_final_state else None, "initial_state": initial_state,
        "h": h, "v_new": v_new, "options": options, "mode": _TAPE_MODE, "forward": "fwd_split",
        "m_share": seg_state if m_share else None,
        "m_share_shape": tuple(seg_state.shape) if meta.m_share else None,
    }  # fmt: skip


def _forward_split_a(q, k, v, g32, beta, *, meta, arch, scale, initial_state, output_final_state, normalize_qk,
                     options, tape, ex, split: ForwardSplit | None = None) -> dict[str, Any]:  # fmt: skip
    """The split forward on wy_a's A (:data:`FWD_SPLIT_A_ARCHS`): ``wy_a``, then wave 1 (``fwd_ho_a`` on the first
    pieces, their end states as the final states) beside the middle pieces' maps (``fwd_summary_a``, side stream), the
    copy of those end states into the segment state, the stitch and wave 2 (``fwd_ho_a`` on every other piece from its
    stitched start state); the tape of :func:`cake_gdn_nondet_train_forward`, as the serial route's (u a placeholder).
    ``beta``: FP32 rows, which the launches read, or BF16 ones (:data:`FWD_SPLIT_A_BF16_BETA_ARCHS`), whose FP32 copy
    (``beta32``, a piece of the forward's allocation) is written right before ``wy_a``.  ``ex``: the forward's executor
    (:func:`_train_forward`)."""
    split = cast("ForwardSplit", split if split is not None else meta.fwd_split)
    num_heads, num_v_heads = q.shape[-2], v.shape[-2]
    total_tokens = q.numel() // (num_heads * HEAD_DIM)
    device = q.device
    index = _tensor_index(q)
    f32, bf16 = torch.float32, q.dtype
    if not (_tma_rows(q) and _tma_rows(k)):
        q, k = ex.rows(_dense, q), ex.rows(_dense, k)
    # fwd_ho_a's and fwd_summary_a's tensor maps read v in place where the stages that read v by rows do, else a copy
    copy_v = _v_rows(v) is None
    pieces = [(q.shape, bf16), (k.shape, bf16), ((total_tokens, num_heads), f32), ((total_tokens, num_heads), f32),
              ((total_tokens, num_v_heads), f32), ((total_tokens, num_v_heads, CHUNK), bf16)]  # fmt: skip
    if copy_v:
        pieces.append((v.shape, v.dtype))
    # a BF16 beta's FP32 copy, in beta's shape, the last piece of the call's own tensors (the prep forward keeps its
    # beta32 in its allocation too)
    beta_bf16 = beta.dtype == torch.bfloat16
    if beta_bf16:
        pieces.append((beta.shape, f32))
    state = [((total_tokens, num_v_heads, HEAD_DIM), bf16), (v.shape, v.dtype),
             ((meta.num_chunks, num_v_heads, HEAD_DIM, HEAD_DIM), bf16), (v.shape, v.dtype)]  # fmt: skip
    # the state the tape keeps are views of the forward's one allocation (w from the waves' tape, never u), the rest
    # placeholders, as on the serial route
    kept = cake_plan.tape_state(arch, options.save_state) if tape else ()
    on_tape = [name in kept for name in cake_plan.STATE_NAMES]
    views = ex.carve(
        device, pieces + [s for s, on in zip(state, on_tape, strict=True) if on]
    )
    qn, kn, rstd_q, rstd_k, g_cs, A = views[:6]
    v_dense = views[6] if copy_v else None
    beta32 = views[len(pieces) - 1] if beta_bf16 else beta
    kept_views = iter(views[len(pieces) :])
    w, u, h, v_new = (
        next(kept_views) if on else ex.placeholder(shape, dtype, device)
        for (shape, dtype), on in zip(state, on_tape, strict=True)
    )
    o = ex.empty(v.shape, v.dtype, device)
    workspaces = _workspaces(options, index)
    table = workspaces.table(index)
    word = sum(FWD_A_TAPE[name] for name in kept if name in FWD_A_TAPE)
    rows = workspaces.take(table, "fa_rows_off", (1, 1, HEAD_DIM), bf16, device)
    h_t = (
        h
        if "h" in kept
        else workspaces.take(
            table, "fa_h_off", (1, 1, HEAD_DIM, HEAD_DIM), bf16, device
        )
    )
    v_new_t = v_new if "v_new" in kept else rows
    w_t = w if "w" in kept else rows
    hv = num_v_heads
    state_shape = (meta.num_seqs, hv, HEAD_DIM, HEAD_DIM)
    if output_final_state:
        final_state = ex.empty(state_shape, f32, device)
        first_final = final_state
    else:
        final_state = workspaces.take(
            table, "f_zero_state", (0, hv, HEAD_DIM, HEAD_DIM), f32, device
        )
        # wave 1 stores the first pieces' end states as final states: a buffer of every sequence's rows
        first_final = workspaces.take(table, "f_first_final", state_shape, f32, device)
    initial_rows = ex.rows(_table_rows, initial_state, meta)
    if initial_rows is not None:
        h0 = ex.rows(torch.Tensor.contiguous, initial_rows)
        if h0.dtype != f32:
            h0 = ex.call(torch.Tensor.float, h0)
        use_init = 1
    else:
        h0, use_init = final_state, 0
    # under M-share (``meta.m_share``) a taped forward's segment state is an allocation of its own, kept on the tape
    m_share = tape and meta.m_share
    seg_shape = (split.num_segments, hv, HEAD_DIM, 2 * HEAD_DIM)
    seg_state = (
        ex.empty(seg_shape, f32, device)
        if m_share
        else workspaces.take(table, "f_seg_state", seg_shape, f32, device)
    )
    # the layout's flags, zeroed once (SPLIT_A_FLAGS), else the pooled buffer, whose first pieces' flags each call fills
    flags = _split_flags(split, hv, index, workspaces)
    seg_flag = (
        flags
        if flags is not None
        else workspaces.take(
            table, "f_seg_flag", (split.num_segments, hv), torch.int32, device
        )
    )
    seg_start = workspaces.take(
        table, "f_seg_start", (split.num_segments, hv, HEAD_DIM, HEAD_DIM), f32, device
    )
    sm_count = _device_props(index)[0]
    v_in = v_dense if copy_v else v

    def wave(walk, count, ends, init, use_seg, store_final, final):
        return ex.prepared("fwd_ho_a", count * hv, 1, 1, qn, kn, v_in, A, g_cs, beta32, h0, seg_start, h_t, h_t,
                           v_new_t, v_new_t, o, o, final, w_t, w_t, meta.chunk_start, meta.chunk_len,
                           split.seg_chunk_start, split.seg_seq, ends, walk, num_heads, hv, init, store_final, use_seg,
                           float(scale), word)  # fmt: skip

    front = ex.prepared("wy_a", min(sm_count, meta.num_chunks * num_heads), 1, 1, k, k, q, g32, beta32,
                        ex.view(A, torch.uint32), rstd_k, rstd_q, g_cs, ex.view(qn, torch.uint32),
                        ex.view(kn, torch.uint32), meta.chunk_start, meta.chunk_len, meta.num_chunks, num_heads,
                        hv)  # fmt: skip
    wave1 = (
        wave(split.first, split.num_first, split.first_end, use_init, 0, 1, first_final)
        if split.num_first
        else None
    )
    summary = (
        ex.prepared(
            "fwd_summary_a",
            split.num_middle * hv,
            1,
            1,
            kn,
            v_in,
            A,
            g_cs,
            beta32,
            seg_state,
            seg_state,
            seg_flag,
            meta.chunk_start,
            meta.chunk_len,
            split.seg_chunk_start,
            split.middle,
            split.slot,
            num_heads,
            hv,
            *_SUMMARY_LAYOUT,
        )  # fmt: skip
        if split.num_middle
        else None
    )
    stitch = ex.prepared("stitch", meta.num_seqs, hv, STITCH_VSPLIT, seg_state, h0, seg_start, split.seq_seg_start,
                         seg_flag, hv, use_init, 0)  # fmt: skip
    wave2 = wave(
        split.rest,
        split.num_rest,
        meta.seq_chunk_start,
        0,
        1,
        1 if output_final_state else 0,
        final_state,
    )
    if copy_v:
        ex.call(_dense, v, v_dense)
    if beta_bf16:
        ex.call(torch.Tensor.copy_, beta32, beta)
    ex.fire(front)
    if split.num_first and flags is None:
        # the first pieces' segments hold their end states (flag 0: a state, not a map) for the stitch
        ex.call(torch.Tensor.index_fill_, seg_flag, 0, split.first_index, 0)
    if summary is None or wave1 is None or split.one_stream:
        for launch in (summary, wave1):
            if launch is not None:
                ex.fire(launch)
    else:
        main, side = ex.fork(index)
        try:
            with ex.on(side):
                ex.fire(summary)
            ex.fire(wave1)
        finally:
            ex.join(main, side)  # the join
    if split.num_first:
        ends = (
            first_final
            if split.first_seq is None
            else ex.call(torch.Tensor.index_select, first_final, 0, split.first_seq)
        )
        # the B halves of the segment state (seg_state[:, :, :, :HEAD_DIM]): with the layout's flags, a view of the
        # pooled segment state made here, which a forward plan keeps as a constant (no view per replayed call)
        b_half = (
            seg_state.narrow(3, 0, HEAD_DIM)
            if flags is not None and not m_share
            else ex.call(torch.Tensor.narrow, seg_state, 3, 0, HEAD_DIM)
        )
        ex.call(torch.Tensor.index_copy_, b_half, 0, split.first_index, ends)
    ex.fire(stitch)
    ex.fire(wave2)
    if output_final_state:
        final_state = ex.rows(_caller_rows, final_state, meta)
    return {
        "arch": arch, "normalize_qk": normalize_qk, "num_heads": num_heads, "num_v_heads": num_v_heads,
        "total_tokens": total_tokens, "qn": qn, "kn": kn, "rstd_q": rstd_q, "rstd_k": rstd_k, "g_cs": g_cs, "A": A,
        "w": w, "u": u, "v": v_in, "beta32": beta32, "meta": meta, "scale": float(scale),
        "output": o, "final_state": final_state if output_final_state else None, "initial_state": initial_state,
        "h": h, "v_new": v_new, "options": options, "mode": _TAPE_MODE, "forward": "fwd_split",
        "u_fp32": True,
        "m_share": seg_state if m_share else None,
        "m_share_shape": tuple(seg_state.shape) if meta.m_share else None,
    }  # fmt: skip


def cake_gdn_nondet_train_forward(q, k, v, g, beta, *, meta, arch, scale=None, initial_state=None,
                                  output_final_state=False, normalize_qk=True,
                                  options: ChainOptions | None = None,
                                  tape: bool = True) -> dict[str, Any]:  # fmt: skip
    """The forward chain over flattened ``[T, H, 128]`` / ``[T, HV, 128]`` inputs and one chunk table; returns the
    output and the tape the backward reads (the tape carries this package's tag, ``"mode": "nondet"``).  ``tape``
    (``False``: a call that records no backward) lets the forward of :func:`fwd_a_route` skip the state of the tape
    (placeholders stand for it).  A tape of a call that outputs the final state (PV_TF32 on) also carries ``"k"``, a
    reference to ``k``.  The forward runs fixed-order programs only today: it raises no determinism alert under
    PyTorch's deterministic algorithms."""
    fwd = _train_forward(q, k, v, g, beta, meta=meta, arch=arch, scale=scale, initial_state=initial_state,
                         output_final_state=output_final_state, normalize_qk=normalize_qk, options=options,
                         tape=tape, ex=_DIRECT)  # fmt: skip
    if tape and output_final_state and PV_TF32:
        # the pv dv_lo scans of a backward with a final-state gradient read raw k (:func:`_raw_k_operands`): the tape
        # keeps a reference to the input, as the autograd forward does
        fwd["k"] = k
    return fwd


def _train_forward(q, k, v, g, beta, *, meta, arch, scale, initial_state, output_final_state, normalize_qk, options,
                   tape, ex) -> dict[str, Any]:  # fmt: skip
    """:func:`cake_gdn_nondet_train_forward` with its allocations, views, eager copies, launches, stream switches and
    cached-table uses through the executor ``ex`` (:data:`_DIRECT`, or a :class:`_FwdRecorder` that also records
    them as a :class:`_ForwardPlan`)."""
    options = options or ChainOptions()
    if not q.is_cuda:
        # a host q reaches the first launch's operand checks, which refuse it; the buffers taken before them would
        # stay pooled, as host tensors, under the current device's key (_tensor_index), so such a call pools none
        options = replace(options, host_cache=False)
    num_heads, key_dim = q.shape[-2], q.shape[-1]
    num_v_heads, value_dim = v.shape[-2], v.shape[-1]
    if key_dim != HEAD_DIM or value_dim != HEAD_DIM:
        raise ValueError("cake_gdn_nondet_train_forward requires K = V = 128")
    if num_v_heads % num_heads != 0:
        raise ValueError("num_v_heads must be a multiple of num_heads")
    total_tokens = q.numel() // (num_heads * key_dim)
    if scale is None:
        scale = 1.0 / math.sqrt(key_dim)
    device = q.device
    # g as float32 and beta as contiguous rows at a 16-byte aligned base (a copy otherwise): the stages read them in
    # words
    g32 = ex.rows(_float_rows, g)
    beta = ex.rows(_aligned_rows, beta)
    capturing = q.is_cuda and _capturing(_tensor_index(q))
    if fwd_split_route(
        meta, arch, q, k, v, beta, normalize_qk, options, capturing=capturing
    ):
        return _forward_split(q, k, v, g32, beta, meta=meta, arch=arch, scale=scale, initial_state=initial_state,
                              output_final_state=output_final_state, normalize_qk=normalize_qk, options=options,
                              tape=tape, ex=ex, capturing=capturing)  # fmt: skip
    if fwd_a_route(meta, arch, q, k, v, beta, normalize_qk, options):
        return _forward_a(q, k, v, g32, beta, meta=meta, arch=arch, scale=scale, initial_state=initial_state,
                          output_final_state=output_final_state, normalize_qk=normalize_qk, options=options,
                          tape=tape, ex=ex)  # fmt: skip
    # q / k stay views where prep_tma reads them in place (the head views of a packed row)
    q, k, prep = _prep_inputs(q, k, meta.num_chunks, num_heads, arch, options, ex)
    beta_bf16 = beta.dtype == torch.bfloat16
    # every tensor of the forward is made before its first launch, so the launches follow one another without host
    # work between them: the tape's tensors (and the state its tape level keeps under save_state,
    # :func:`cake_plan.tape_state`) as views of one allocation (:func:`_carve`), the rest of the state in allocations
    # of its own, freed when the forward returns, the output as its own (the caller keeps it past the tape)
    f32 = torch.float32
    # v stays a view where the stages that read it by rows take its token pitch (``wy_tc2`` on every architecture
    # today; :func:`_v_rows`; the other WY stage reads contiguous rows only), else it is copied once into contiguous
    # rows: a contiguous v whose base is not 16-byte aligned too (the 16-byte ``cp.async`` rows)
    v_rows = _v_rows(v)
    if wy_stage(arch) != "wy_tc2" and v_rows != num_v_heads:
        v_rows = None
    copy_v = v_rows is None
    if v_rows is None:
        v_rows = num_v_heads
    pieces = [(q.shape, q.dtype), (k.shape, k.dtype), ((total_tokens, num_heads), f32), ((total_tokens, num_heads), f32),
              ((total_tokens, num_v_heads), f32), ((total_tokens, num_v_heads, CHUNK), q.dtype)]  # fmt: skip
    if copy_v:
        pieces.append((v.shape, v.dtype))
    if beta_bf16:
        pieces.append(((total_tokens, num_v_heads), f32))
    state = [((total_tokens, num_v_heads, HEAD_DIM), k.dtype), (v.shape, v.dtype),
             ((meta.num_chunks, num_v_heads, HEAD_DIM, HEAD_DIM), k.dtype), (v.shape, v.dtype)]  # fmt: skip
    kept = cake_plan.tape_state(arch, options.save_state)
    on_tape = [name in kept for name in cake_plan.STATE_NAMES]
    kept_state = [s for s, on in zip(state, on_tape, strict=True) if on]
    off_state = [s for s, on in zip(state, on_tape, strict=True) if not on]
    views = ex.carve(device, pieces + kept_state)
    kept_views = iter(views[len(pieces) :])
    # the state off the tape (u under T_full): one torch.empty each (no carve's view), freed when the forward returns
    off_views = iter([ex.empty(shape, dtype, device) for shape, dtype in off_state])
    views = views[: len(pieces)]
    views += [next(kept_views) if on else next(off_views) for on in on_tape]
    qn, kn, rstd_q, rstd_k, g_cs, A = views[:6]
    rest = views[6:]
    v_dense = rest.pop(0) if copy_v else None
    if beta_bf16:
        beta32 = rest.pop(0)
    else:
        beta32 = (
            beta if beta.dtype == torch.float32 else ex.call(torch.Tensor.float, beta)
        )
    w, u, h, v_new = rest
    o = ex.empty(v.shape, v.dtype, device)
    # a v the stages do not read in place is copied once byte for byte: the copy (into v_dense) is the first launch,
    # the launches below read v_dense
    v_in, v = v, (v_dense if copy_v else v)
    # every launch is resolved before the first one (the fused scan's workspaces, start states and walk among them),
    # so on a slow host the launches go back to back while the GPU runs the short kernels of a small row
    launches = [ex.prepared(prep + ("_bf16beta" if beta_bf16 else ""), meta.num_chunks,
                            num_heads if prep == "prep_tma" else num_v_heads, 1, q, k, g32, beta, beta32, qn, kn,
                            rstd_q, rstd_k, g_cs, meta.chunk_start, meta.chunk_len, num_heads, num_v_heads,
                            1 if normalize_qk else 0)]  # fmt: skip
    index = _tensor_index(kn)
    workspaces = _workspaces(options, index)
    table = workspaces.table(index)
    fwd_ho = {"store_final_state": output_final_state, "table": table, "workspaces": workspaces, "options": options,
              "scale": scale, "out": (h, v_new, o)}  # fmt: skip
    initial_rows = ex.rows(_table_rows, initial_state, meta)
    if meta.fwd_groups is None:
        _launch_wy(arch, kn, v, g_cs, beta32, A, meta, num_heads, num_v_heads, total_tokens, recompute=False,
                   v_rows=v_rows, out=(w, u), deferred=launches, ex=ex)  # fmt: skip
        h, v_new, final_state, o = _launch_fwd_ho(arch, qn, kn, w, u, g_cs, initial_rows, meta, num_heads,
                                                  num_v_heads, deferred=launches, ex=ex, **fwd_ho)  # fmt: skip
        if copy_v:
            ex.call(_dense, v_in, v_dense)
        for launch in launches:
            ex.fire(launch)
    else:  # wy_tc runs with fwd_ho as two sequence groups
        if copy_v:
            ex.call(_dense, v_in, v_dense)
        ex.fire(launches[0])
        h, v_new, final_state, o = _launch_fwd_ho(arch, qn, kn, w, u, g_cs, initial_rows, meta, num_heads,
                                                  num_v_heads, wy=(v, beta32, A, v_rows), ex=ex,
                                                  **fwd_ho)  # fmt: skip
    if output_final_state:
        final_state = ex.rows(_caller_rows, final_state, meta)
    return {
        "arch": arch, "normalize_qk": normalize_qk, "num_heads": num_heads, "num_v_heads": num_v_heads,
        "total_tokens": total_tokens, "qn": qn, "kn": kn, "rstd_q": rstd_q, "rstd_k": rstd_k, "g_cs": g_cs, "A": A,
        "w": w, "u": u, "v": v, "beta32": beta32, "meta": meta, "scale": float(scale), "output": o,
        "final_state": final_state if output_final_state else None, "initial_state": initial_state, "h": h,
        "v_new": v_new, "options": options, "mode": _TAPE_MODE, "forward": "fwd_ho",
    }  # fmt: skip


# --------------------------------------------------------------------------- #
# executors and the recorded forward and backward plans
# --------------------------------------------------------------------------- #
# The backward's host work up to its first launch (the tape's checks, the plan's selections, the workspaces, every
# launch's arguments in its record's parameter order) is the same for every call of one layout on one stream.  The
# autograd functions record it once, as the straight launch sequence of a :class:`_BackwardPlan` (the general path run
# through a :class:`_Recorder`), and replay that sequence afterwards (:func:`_replay`): the saved tensors, ``do`` and
# the gradients allocated by the call fill its slots, every other launch argument is a constant of the plan (a
# per-stream workspace of the pool, a chunk table of the layout's ``ChunkMeta``, a scalar).  The plan holds no tensor
# of a call.  ``BWD_PLAN = False`` keeps every call on the general path.
BWD_PLAN = True
# plan key (:func:`_function_forward`) -> :class:`_BackwardPlan`; the oldest entry leaves first
_BWD_PLANS: dict = {}
_BWD_PLANS_LIMIT = 256
# The forward's host work (the route's checks, the carve of its tensors, every launch's arguments in its record's
# parameter order) is the same for every call of one class: one layout on one stream, one tape mode (a checkpoint's
# first pass and its recompute are two), one set of arguments, and inputs of one shape, strides, dtype and 16-byte
# base alignment each, the same ones being one object.  The autograd functions record it once per class, as the
# straight step sequence of a :class:`_ForwardPlan` (the general path run through a :class:`_FwdRecorder`), and replay
# that sequence afterwards (:func:`_replay_forward`): the inputs and the tensors the call allocates, views and computes
# eagerly fill its slots, every other operand is a constant of the plan (a per-stream workspace of the pool, a chunk
# table of the layout's ``ChunkMeta``, the cached walk, a scalar).  A replay makes the general path's allocations,
# eager calls, launches and event records and waits in its order on its streams; the plan holds no tensor of a call.
# ``FWD_PLAN = False`` keeps every forward on the general path.
FWD_PLAN = True
# plan key (:func:`_function_forward`) -> :class:`_ForwardPlan`; the oldest entry leaves first
_FWD_PLANS: dict = {}
_FWD_PLANS_LIMIT = 256
# the insert and eviction of both plan caches (threads that record at once)
_PLANS_LOCK = threading.Lock()
# the steps of a plan: a launch, an allocation, a dim-0 range of a slot, the caller's gradient views, the fork of the
# side stream, a stream switch, the join; and the forward's: a view of a slot (a dtype view, a piece of the carve), an
# eager call, an event recorded on one stream of the fork and a wait for it, the use of a cached table outside ``meta``
_OP_LAUNCH, _OP_EMPTY, _OP_NARROW, _OP_QKV, _OP_FORK, _OP_STREAM, _OP_JOIN = range(7)
_OP_VIEW, _OP_CALL, _OP_SIGNAL, _OP_WAIT, _OP_USE = range(7, 12)
# the backward functions whose module globals decide a plan's steps (:func:`_plan_globals`), and the ones a plan never
# reaches (the state rebuild of a tape without the state; the table and form of a call with a final-state gradient,
# which records no plan)
_PLAN_ROOTS = ("_backward_chain", "_adjoint_split_walk")
_PLAN_SKIP = frozenset(
    {
        "_launch_wy",
        "_launch_fwd_h",
        "_table_rows",
        "_rebuild_state_on_route",
        "_dht_form",
    }
)
_PLAN_GLOBALS: Any = None  # their getter, made at the first call
# the forward functions a forward plan stands for (the direct executor's steps reach some of them only through
# ``_DIRECT``): a plan replays only while they and the module globals they read are the recorded objects
# (:func:`_fwd_plan_globals`)
_FWD_PLAN_ROOTS = ("_train_forward", "_forward_a", "_forward_split", "_forward_split_a", "_launch_wy", "_launch_fwd_ho",
                   "_walk", "_prep_inputs", "_prepared", "_fire", "_carve", "_side_stream", "_use_table")  # fmt: skip
_FWD_PLAN_GLOBALS: Any = None  # their getter, made at the first call
# the entries of the forward's result that :func:`_function_forward` reads, the ones a forward plan returns
_FWD_OUTPUTS = ("qn", "kn", "rstd_q", "rstd_k", "v", "g_cs", "beta32", "A", "w", "u", "h", "v_new", "output",
                "final_state", "m_share", "m_share_shape", "mode", "u_fp32", "forward")  # fmt: skip


class _DirectExecutor:
    """The chain's launches, allocations, views, eager calls, stream switches and uses of cached tables as the chain
    reaches them (the forward of :func:`_train_forward`, the backward of :func:`_backward_chain`)."""

    __slots__ = ()

    def launch(self, stage, gx, gy, gz, *values):
        _fire(_prepared(stage, gx, gy, gz, *values))

    def prepared(self, stage, gx, gy, gz, *values):
        """The launch of :func:`_prepared`, resolved now and run by :meth:`fire` (the forward resolves its launches
        before the first one runs)."""
        return _prepared(stage, gx, gy, gz, *values)

    def fire(self, launch) -> None:
        _fire(launch)

    def bind(self, stage, gx, gy, gz, *values):
        """:meth:`launch` with its device, argument order and grid resolved now: the returned call only launches (on
        the stream current when it runs).  Two launches meant to start together are bound first and fired back to
        back."""
        launch = _prepared(stage, gx, gy, gz, *values)
        return lambda: _fire(launch)

    def empty(self, shape, dtype, device):
        return torch.empty(shape, dtype=dtype, device=device)

    def carve(self, device, pieces) -> list[torch.Tensor]:
        """The forward's tensors as views of one allocation (:func:`_carve`)."""
        return _carve(device, pieces)

    def view(self, t, dtype):
        """``t`` viewed as ``dtype`` (the 32-bit words a kernel reads)."""
        return t.view(dtype)

    def call(self, fn, *args):
        """``fn(*args)``: an eager step of the forward (a copy, an index fill / select / copy, a cast, a view)."""
        return fn(*args)

    def rows(self, fn, t, *args):
        """``fn(t, *args)`` for a function that returns ``t`` itself where ``t`` already has the layout it makes
        (:func:`_aligned_rows`, :func:`_float_rows`, :func:`_dense`, :func:`_table_rows`, :func:`_caller_rows`,
        ``Tensor.contiguous``), else a new tensor."""
        return fn(t, *args)

    def placeholder(self, shape, dtype, device):
        """An entry of the state that the call does not keep (:func:`cake_plan.placeholder`)."""
        return cake_plan.placeholder(shape, dtype, device)

    def qkv(self, grad_qkv):
        return grad_qkv() if callable(grad_qkv) else grad_qkv

    def fork(self, index):
        """(the caller's stream, its side stream), the side stream after the caller's work so far."""
        main = torch.cuda.current_stream(index)
        side = _side_stream(index, main)
        fork = torch.cuda.Event()
        fork.record(main)
        side.wait_event(fork)
        return main, side

    def on(self, side):
        return torch.cuda.stream(side)

    def join(self, main, side):
        main.wait_stream(side)

    def signal(self, stream):
        """An event recorded on ``stream`` now, for a :meth:`wait` of the other stream of the fork."""
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def wait(self, stream, event) -> None:
        stream.wait_event(event)

    def use(self, key, entry) -> None:
        """Make the cached walk ``entry`` (``_WALKS[key]``: the walk and its write) safe to read by the current
        stream's next launches (:func:`_use_table`)."""
        _use_table(entry[1], key[0], entry[0])

    def fill(self):
        """The context of a cached table's build (its write and the event after it), which a later call does not
        repeat."""
        return nullcontext()

    def grads(self, meta, dq, dk, dv, dg, dbeta, dh0):
        return {"dq": dq, "dk": dk, "dv": dv, "dg": dg, "dbeta": dbeta,
                "dinitial_state": None if dh0 is None else _caller_rows(dh0, meta)}  # fmt: skip

    def refuse(self, reason: str) -> None:
        """A step a plan cannot replay (``reason``): the call runs it on the general path."""


_DIRECT = _DirectExecutor()


def _storages(obj, out: set, depth: int = 0) -> None:
    """Add the storage addresses of the tensors in ``obj`` (a tensor, a tuple / list or a dataclass of them, nested)."""
    if isinstance(obj, torch.Tensor):
        out.add(obj.untyped_storage().data_ptr())
    elif depth < 4 and isinstance(obj, (tuple, list)):
        for x in obj:
            _storages(x, out, depth + 1)
    elif depth < 4 and is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            _storages(getattr(obj, f.name), out, depth + 1)


def _reached_globals(roots, skip=frozenset()) -> set[str]:
    """The module globals that the functions ``roots`` read, themselves or through this module's functions they reach
    (found from their code; not through the functions of ``skip``)."""
    g = globals()
    names, seen = set(), set()
    todo = [g[name].__code__ for name in roots]
    while todo:
        code = todo.pop()
        if code in seen:
            continue
        seen.add(code)
        todo.extend(c for c in code.co_consts if isinstance(c, CodeType))
        for name in code.co_names:
            if name not in g:
                continue
            names.add(name)
            fn = getattr(g[name], "__wrapped__", g[name])
            if (
                name not in skip
                and isinstance(fn, FunctionType)
                and fn.__globals__ is g
            ):
                todo.append(fn.__code__)
    return names


def _plan_globals() -> tuple:
    """The module globals the backward chain reads (through this module's functions, found once from their code) and
    ``cake_backend.device_arch``: a plan replays only while they are the ones it was recorded with."""
    global _PLAN_GLOBALS
    if _PLAN_GLOBALS is None:
        _PLAN_GLOBALS = itemgetter(*sorted(_reached_globals(_PLAN_ROOTS, _PLAN_SKIP)))
    try:
        return cake_backend.device_arch, _PLAN_GLOBALS(globals())
    except KeyError:  # a global of the chain was deleted: no recorded plan applies
        return (None,)


def _fwd_plan_globals() -> tuple:
    """``cake_backend.device_arch``, the forward's functions (:data:`_FWD_PLAN_ROOTS`) and the module globals they read
    (through this module's functions, found once from their code), one flat tuple: a forward plan replays only while
    each is the object it was recorded with.  The plan compares them by identity: some are table caches (``_WALKS``: a
    dict of tensors, which ``==`` would read)."""
    global _FWD_PLAN_GLOBALS
    if _FWD_PLAN_GLOBALS is None:
        names = {*_FWD_PLAN_ROOTS, *_reached_globals(_FWD_PLAN_ROOTS)}
        _FWD_PLAN_GLOBALS = itemgetter(*sorted(names))
    try:
        return (cake_backend.device_arch, *_FWD_PLAN_GLOBALS(globals()))
    except KeyError:  # a global of the forward was deleted: a new object, which no plan holds (none replays)
        return (object(),)


def _keep_plan(plans: dict, limit: int, key, plan) -> None:
    """``plans[key] = plan`` (``_BWD_PLANS`` or ``_FWD_PLANS``), the oldest entry leaving first at ``limit`` entries;
    under one lock, since threads that record at once would evict one entry twice."""
    with _PLANS_LOCK:
        plans.pop(key, None)
        if len(plans) >= limit:
            del plans[next(iter(plans))]
        plans[key] = plan


def _clear_plans() -> None:
    """Drop every recorded plan, under :func:`_keep_plan`'s lock: a pool let go of a buffer that one may read."""
    with _PLANS_LOCK:
        _BWD_PLANS.clear()
        _FWD_PLANS.clear()


class _BackwardPlan:
    """One recorded backward (:class:`_Recorder`): its steps, the number of its slots, the stream it runs on (the
    caller's, ``main``, and its side stream), the layout's ``ChunkMeta``, whether the caller gives its gradient views
    (``packed``), the module globals and pool tables it was recorded with, the slots of the six gradients and the
    layout of the saved tensors and ``do`` it read (:func:`_slot_layout`).  ``ops`` is ``None`` for a key whose
    backward cannot be planned: its calls run the general path without recording."""

    __slots__ = ("ops", "size", "stream", "main", "side", "meta", "packed", "names", "tables", "zeroed", "grads",
                 "layout", "fork_event", "join_event")  # fmt: skip

    def __init__(self, ops, size, stream, main, side, meta, packed, names, tables, zeroed, grads, layout):  # fmt: skip
        self.ops = ops
        self.size = size
        self.stream = stream
        self.main = main
        self.side = side
        self.meta = meta
        self.packed = packed
        self.names = names
        self.tables = tables
        self.zeroed = zeroed
        self.grads = grads
        self.layout = layout
        # the fork and the join of a plan with a side stream (recorded right before each wait)
        self.fork_event = torch.cuda.Event() if main is not None else None
        self.join_event = torch.cuda.Event() if main is not None else None

    def ready(self, saved, do, grad_qkv) -> bool:
        """Whether this call may replay the plan: the same stream, the caller's gradient views when the plan takes
        them, the pool's tables of the stream, the module globals of the recording, and saved tensors and a ``do`` of
        the recorded layout.  A saved-tensor hook may give the backward tensors of another layout than the forward's
        key names (``torch.autograd.graph.save_on_cpu`` unpacks a strided v contiguous), and a plan's launches hold
        the recorded strides as constants."""
        stream = _stream_key(self.stream[0])
        return (
            stream == self.stream
            and (grad_qkv is not None) == self.packed
            and _POOLED.tables.get(stream) is self.tables
            and _POOLED.zeroed.get(stream) is self.zeroed
            and _plan_globals() == self.names
            and _slot_layout((*saved, do)) == self.layout
        )


def _slot_layout(slots) -> tuple:
    """The shape, strides, dtype and 16-byte base alignment of every tensor of ``slots`` (``None`` for another
    entry): what a recorded plan's launches assume of the saved tensors and ``do`` beyond their addresses."""
    return tuple(
        (t.shape, t.stride(), t.dtype, t.data_ptr() % 16)
        if isinstance(t, torch.Tensor)
        else None
        for t in slots
    )


class _SlotRecorder(_DirectExecutor):
    """A general path that also records its steps.  ``slots``: the call's tensors the plan starts from.  Every tensor
    a recorded step reads is a slot (one of those, or one a recorded step made), a dim-0 range of a slot, or a view of
    a constant of the plan (:meth:`_constants`: a pooled workspace of the stream, a chunk table of ``meta``); anything
    else, or a :meth:`refuse`, leaves the call without a plan."""

    __slots__ = (
        "slots",
        "slot_of",
        "ops",
        "why",
        "stream",
        "meta",
        "streams",
        "ranges",
    )

    def __init__(self, slots, index: int, meta: ChunkMeta):
        self.slots = list(slots)
        self.slot_of = {id(t): i for i, t in enumerate(self.slots) if t is not None}
        self.ops: list = []
        self.why: str | None = None
        self.stream = _stream_key(index)
        self.meta = meta
        self.streams = None
        self.ranges: dict = {}

    def refuse(self, reason: str) -> None:
        if self.why is None:
            self.why = reason

    def _add(self, t) -> int:
        self.slots.append(t)
        self.slot_of[id(t)] = len(self.slots) - 1
        return len(self.slots) - 1

    def _slot(self, t):
        i = self.slot_of.get(id(t))
        return i if i is not None and self.slots[i] is t else None

    def _ref(self, t):
        """The slot of ``t`` (a range of a slot gets a slot of its own, filled by a narrow step), ``None`` for a
        constant, ``-1`` for a tensor the plan cannot rebuild."""
        i = self._slot(t)
        if i is not None:
            return i
        ptr = t.untyped_storage().data_ptr()
        for i, s in enumerate(self.slots):
            if (
                not isinstance(s, torch.Tensor)
                or s.dim() == 0
                or s.stride(0) <= 0
                or s.dtype != t.dtype
                or s.stride() != t.stride()
                or s.shape[1:] != t.shape[1:]
                or s.untyped_storage().data_ptr() != ptr
            ):
                continue
            start, rest = divmod(t.storage_offset() - s.storage_offset(), s.stride(0))
            if rest == 0 and start >= 0 and start + t.shape[0] <= s.shape[0]:
                key = (i, start, t.shape[0])
                j = self.ranges.get(key)
                if j is None:
                    j = self.ranges[key] = self._add(t)
                    self.ops.append((_OP_NARROW, j, i, start, t.shape[0]))
                return j
        constants: set = set()
        self._constants(constants)
        return None if ptr in constants else -1

    def _constants(self, out: set) -> None:
        """Add the storage addresses of the plan's constants: the pooled workspaces of the stream and the tables of
        ``meta``."""
        for buffers in (self._tables() or {}).values():
            _storages(list(buffers.values()), out)
        _storages(list((self._zeroed() or {}).values()), out)
        _storages(self.meta, out)

    def _tables(self):
        return _POOLED.tables.get(self.stream)

    def _zeroed(self):
        return _POOLED.zeroed.get(self.stream)

    def launch(self, stage, gx, gy, gz, *values):
        self.fire(_prepared(stage, gx, gy, gz, *values))

    def bind(self, stage, gx, gy, gz, *values):
        """The bound launch of :meth:`_DirectExecutor.bind` that also records itself when it runs (the plan keeps the
        order the launches ran in)."""
        launch = _prepared(stage, gx, gy, gz, *values)

        def fire():
            self.fire(launch)

        return fire

    def fire(self, launch) -> None:
        """Run a launch of :func:`_prepared` and record it (in the order the launches run)."""
        _fire(launch)
        self._record(launch)

    def _record(self, launch) -> None:
        if self.why is not None:
            return
        stage, grid, ordered, device_index = launch
        template, refs = list(ordered), []
        for pos, value in enumerate(ordered):
            if isinstance(value, torch.Tensor):
                i = self._ref(value)
                if i == -1:
                    self.refuse(
                        f"{stage} reads a tensor that is neither a slot nor a constant"
                    )
                    return
                if i is not None:
                    template[pos] = None
                    refs.append((pos, i))
        self.ops.append(
            (_OP_LAUNCH, stage, grid, device_index, tuple(template), tuple(refs))
        )

    def empty(self, shape, dtype, device):
        t = torch.empty(shape, dtype=dtype, device=device)
        self.ops.append((_OP_EMPTY, self._add(t), tuple(shape), dtype, device))
        return t

    def fork(self, index):
        main, side = super().fork(index)
        if self.streams is not None and self.streams != (main, side):
            self.refuse("two forks on different streams")
        self.streams = (main, side)
        self.ops.append((_OP_FORK,))
        return main, side

    @contextmanager
    def on(self, side):
        self.ops.append((_OP_STREAM, 1))
        with torch.cuda.stream(side):
            yield
        self.ops.append((_OP_STREAM, 0))

    def join(self, main, side):
        super().join(main, side)
        self.ops.append((_OP_JOIN,))


class _Recorder(_SlotRecorder):
    """The backward's general path that also records its steps (:meth:`plan`).  ``slots``: the saved list and ``do``;
    the gradients made by :meth:`empty` / :meth:`qkv` are slots too."""

    __slots__ = ("layout", "grads_of")

    def __init__(self, slots, index: int, meta: ChunkMeta):
        super().__init__(slots, index, meta)
        self.layout = _slot_layout(slots)
        self.grads_of = None

    def qkv(self, grad_qkv):
        if not callable(grad_qkv):
            self.refuse("the caller's gradient tensors")
            return grad_qkv
        made = grad_qkv()
        first = len(self.slots)
        for t in made[:3]:
            self._add(t)
        self.ops.append((_OP_QKV, first))
        return made

    def grads(self, meta, dq, dk, dv, dg, dbeta, dh0):
        slots = [
            None if t is None else self._slot(t) for t in (dq, dk, dv, dg, dbeta, dh0)
        ]
        if any(i is None for i in slots[:5]) or (dh0 is not None and slots[5] is None):
            self.refuse("a gradient that is not a slot")
        self.grads_of = tuple(slots)
        return super().grads(meta, dq, dk, dv, dg, dbeta, dh0)

    def plan(self, packed: bool) -> _BackwardPlan | None:
        """The recorded plan, ``None`` when the call refused one."""
        if self.why is not None or self.grads_of is None:
            return None
        main, side = self.streams or (None, None)
        return _BackwardPlan(tuple(self.ops), len(self.slots), self.stream, main, side, self.meta, packed,
                             _plan_globals(), self._tables(), self._zeroed(), self.grads_of, self.layout)  # fmt: skip


def _replay(plan: _BackwardPlan, saved, do, grad_qkv):
    """Run ``plan`` on the call's saved list and ``do`` (``grad_qkv``: the caller's gradient views); returns ``dq``,
    ``dk``, ``dv``, ``dg``, ``dbeta`` and the initial state's gradient (``None`` without one) in the caller's
    sequence order."""
    slots = [*saved, do]
    slots += [None] * (plan.size - len(slots))
    launch_stage = cake_backend.launch_stage
    main, side = plan.main, plan.side
    forked = False
    try:
        for op in plan.ops:
            code = op[0]
            if code == _OP_LAUNCH:
                values = list(op[4])
                for pos, i in op[5]:
                    values[pos] = slots[i]
                launch_stage(op[1], op[2], tuple(values), device_index=op[3])
            elif code == _OP_EMPTY:
                slots[op[1]] = torch.empty(op[2], dtype=op[3], device=op[4])
            elif code == _OP_NARROW:
                slots[op[1]] = slots[op[2]].narrow(0, op[3], op[4])
            elif code == _OP_QKV:
                made, i = grad_qkv(), op[1]
                slots[i], slots[i + 1], slots[i + 2] = made[0], made[1], made[2]
            elif code == _OP_FORK:
                plan.fork_event.record(main)
                side.wait_event(plan.fork_event)
                forked = True
            elif code == _OP_STREAM:
                torch.cuda.set_stream(side if op[1] else main)
            else:  # the join
                plan.join_event.record(side)
                main.wait_event(plan.join_event)
                forked = False
    except BaseException:
        if forked:  # back on the caller's stream, after the side stream's work (as the general path's join)
            torch.cuda.set_stream(main)
            main.wait_stream(side)
        raise
    dq, dk, dv, dg, dbeta, dh0 = plan.grads
    return (slots[dq], slots[dk], slots[dv], slots[dg], slots[dbeta],
            None if dh0 is None else _caller_rows(slots[dh0], plan.meta))  # fmt: skip


# A forward's recording watches the stream and event operations of :data:`_WATCHED` (:func:`_watched`): one that the
# recording thread makes outside the recorder's own steps and cache fills would be missing from the plan, so it leaves
# the call without one.  The first recording in flight installs the hooks and the last one removes them; a call of
# another thread, or of this one outside a recording, passes through.
_WATCHED = ((torch.cuda, "set_stream"), (torch.cuda.Event, "record"), (torch.cuda.Event, "wait"),
            (torch.cuda.Stream, "wait_event"))  # fmt: skip
# the recorder of the recording in flight on this thread
_WATCHING: ContextVar[Any] = ContextVar("cake_gdn_nondet_watching", default=None)
_WATCH_LOCK = threading.Lock()
# the recordings in flight, and (owner, name, original, whether the owner itself held it) of every hooked attribute
_WATCH_STATE: dict[str, Any] = {"count": 0, "saved": ()}
_NO_WATCH = nullcontext()


def _watch_hook(name: str, original):
    def hook(*args, **kwargs):
        recorder = _WATCHING.get()
        if recorder is not None and not recorder.trusted:
            recorder.refuse(f"{name} outside the forward's executor")
        return original(*args, **kwargs)

    return hook


@contextmanager
def _watched(recorder):
    """Run a forward's recording by ``recorder`` with the operations of :data:`_WATCHED` hooked."""
    with _WATCH_LOCK:
        if not _WATCH_STATE["count"]:
            saved = []
            for owner, name in _WATCHED:
                original = getattr(owner, name)
                saved.append((owner, name, original, name in vars(owner)))
                setattr(owner, name, _watch_hook(name, original))
            _WATCH_STATE["saved"] = tuple(saved)
        _WATCH_STATE["count"] += 1
    token = _WATCHING.set(recorder)
    try:
        yield
    finally:
        _WATCHING.reset(token)
        with _WATCH_LOCK:
            _WATCH_STATE["count"] -= 1
            if not _WATCH_STATE["count"]:
                for owner, name, original, own in _WATCH_STATE["saved"]:
                    if own:
                        setattr(owner, name, original)
                    else:
                        delattr(owner, name)
                _WATCH_STATE["saved"] = ()


class _ForwardPlan:
    """One recorded forward (:class:`_FwdRecorder`): its steps, the number of its slots, the stream it runs on (the
    caller's, ``main``, and its side stream), the layout's ``ChunkMeta``, the module globals, pool tables and cached
    walks it was recorded with, the entries of its result (:data:`_FWD_OUTPUTS`, each ``(name, 0, slot)``, ``(name, 1,
    placeholder)`` for a placeholder that the recording made, the same storage-free view on every call, or ``(name, 2,
    value)``) and the backward's plan key of its calls (``None`` without a kept tape; :func:`_function_forward` decides
    per call whether it applies).
    ``ops`` is ``None`` for a key whose forward cannot be planned: its calls run the general path without
    recording."""

    __slots__ = ("ops", "size", "stream", "main", "side", "meta", "names", "tables", "walks", "outputs",
                 "backward_key", "fork_event", "join_event", "events")  # fmt: skip

    def __init__(self, ops, size, stream, main, side, meta, names, tables, walks, signals, outputs,
                 backward_key):  # fmt: skip
        self.ops = ops
        self.size = size
        self.stream = stream
        self.main = main
        self.side = side
        self.meta = meta
        self.names = names
        self.tables = tables
        self.walks = walks
        self.outputs = outputs
        self.backward_key = backward_key
        # the fork and the join of a plan with a side stream (recorded right before each wait), and the events one
        # stream records for the other (:meth:`_DirectExecutor.signal`)
        self.fork_event = torch.cuda.Event() if main is not None else None
        self.join_event = torch.cuda.Event() if main is not None else None
        self.events = tuple(torch.cuda.Event() for _ in range(signals))

    def ready(self, meta: ChunkMeta, stream) -> bool:
        """Whether this call (of the plan's key) may replay the plan: the layout's ``ChunkMeta``, the pool's tables of
        the stream, its side stream and the cached walks it uses are the ones of the recording (a cleared cache makes
        new ones), and so is every module global the forward reads (:func:`_fwd_plan_globals`, by identity)."""
        if self.meta is not meta or _POOLED.tables.get(stream) is not self.tables:
            return False
        if self.side is not None and _SIDE_STREAMS.get(stream) is not self.side:
            return False
        if not all(_WALKS.get(key) is entry for key, entry in self.walks):
            return False
        names = _fwd_plan_globals()
        return len(names) == len(self.names) and all(map(is_, names, self.names))


class _FwdRecorder(_SlotRecorder):
    """The forward's general path that also records its steps (:meth:`plan`).  ``slots``: the call's ``q``, ``k``,
    ``v``, ``g``, ``beta`` and ``initial_state``; the carve, the views, the allocations and the eager results of the
    call are slots too, the cached walks it uses (:meth:`use`) constants.  A cache it fills (:meth:`fill`: the walk's
    build and the event after it) is not recorded, since a later general-path call does not repeat it; a refusal of
    such a call is not kept (``filled``).  ``trusted``: inside one of the recorder's own stream or event steps or a
    fill, which :func:`_watched` lets pass."""

    __slots__ = ("uses", "events", "placeholders", "trusted", "filled")

    def __init__(self, inputs, index: int, meta: ChunkMeta):
        super().__init__(inputs, index, meta)
        self.uses: list = []
        self.events: list = []
        self.placeholders: dict = {}
        self.trusted = 0
        self.filled = False

    @contextmanager
    def _trust(self):
        self.trusted += 1
        try:
            yield
        finally:
            self.trusted -= 1

    def _constants(self, out: set) -> None:
        super()._constants(out)
        for _key, entry in self.uses:
            out.add(entry[0].untyped_storage().data_ptr())
        # the layouts' zeroed flag buffers of the stream (:func:`_split_flags`): the plan keeps the one it reads.  A
        # snapshot under the cache's lock: another thread's call may change the cache meanwhile
        with _SPLIT_FLAGS_LOCK:
            entries = tuple(_SPLIT_FLAGS.items())
        for key, (ref, flags) in entries:
            if key[0] == self.stream and ref() is not None:
                out.add(flags.untyped_storage().data_ptr())

    def carve(self, device, pieces):
        views = _carve(device, pieces)
        # the pieces view one allocation of bytes through a view of it per dtype; a dtype view of another item size is
        # no view of the bytes in autograd's sense (the pieces of each dtype take that view as their ``_base``), so the
        # check is the storage the pieces share
        storage = views[0].untyped_storage()
        if any(t.untyped_storage().data_ptr() != storage.data_ptr() for t in views):
            self.refuse("a carve whose pieces are not views of one allocation")
            return views
        # the allocation: a slot of the replay only
        self.slots.append(None)
        whole = len(self.slots) - 1
        self.ops.append((_OP_EMPTY, whole, (storage.nbytes(),), torch.uint8, device))
        typed: dict = {}
        for t in views:
            base = typed.get(t.dtype)
            if base is None:
                # the allocation viewed as the piece's dtype: a slot of the replay only
                self.slots.append(None)
                base = typed[t.dtype] = len(self.slots) - 1
                self.ops.append((_OP_VIEW, base, whole, t.dtype, None, None, None))
            self.ops.append((_OP_VIEW, self._add(t), base, None, tuple(t.shape), t.stride(), t.storage_offset()))  # fmt: skip
        return views

    def view(self, t, dtype):
        out = t.view(dtype)
        i = self._slot(t)
        if i is not None:  # a view of a constant is a constant
            self.ops.append((_OP_VIEW, self._add(out), i, dtype, None, None, None))
        return out

    def call(self, fn, *args):
        out = fn(*args)
        self._call(fn, args, out)
        return out

    def rows(self, fn, t, *args):
        out = fn(t, *args)
        if out is not t:  # ``t`` itself: the layout in the key fixes that, no step
            self._call(fn, (t, *args), out)
        return out

    def _call(self, fn, args, out) -> None:
        if self.why is not None:
            return
        template, refs = list(args), []
        for pos, value in enumerate(args):
            if isinstance(value, torch.Tensor):
                i = self._ref(value)
                if i == -1:
                    self.refuse(
                        f"{getattr(fn, '__name__', fn)} reads a tensor that is neither a slot nor a constant"
                    )
                    return
                if i is not None:
                    template[pos] = None
                    refs.append((pos, i))
        # a new tensor is a slot; an in-place call returns one of its operands
        slot = None
        if isinstance(out, torch.Tensor) and not any(out is value for value in args):
            slot = self._add(out)
        self.ops.append((_OP_CALL, fn, tuple(template), tuple(refs), slot))

    def placeholder(self, shape, dtype, device):
        t = cake_plan.placeholder(shape, dtype, device)
        self.placeholders[id(t)] = t
        return t

    def fork(self, index):
        with self._trust():
            return super().fork(index)

    @contextmanager
    def on(self, side):
        self.ops.append((_OP_STREAM, 1))
        context = torch.cuda.stream(side)
        with self._trust():
            context.__enter__()
        try:
            yield
        finally:
            with self._trust():
                context.__exit__(None, None, None)
        self.ops.append((_OP_STREAM, 0))

    def join(self, main, side):
        with self._trust():
            super().join(main, side)

    def _role(self, stream) -> int | None:
        """0 for the caller's stream of the fork, 1 for its side stream, ``None`` for another or before the fork."""
        for role, s in enumerate(self.streams or ()):
            if stream is s:
                return role
        return None

    def signal(self, stream):
        with self._trust():
            event = super().signal(stream)
        role = self._role(stream)
        if role is None:
            self.refuse("an event recorded outside the fork")
        else:
            self.ops.append((_OP_SIGNAL, len(self.events), role))
        self.events.append(event)
        return event

    def wait(self, stream, event) -> None:
        with self._trust():
            super().wait(stream, event)
        role = self._role(stream)
        k = next((k for k, e in enumerate(self.events) if e is event), None)
        if role is None or k is None:
            self.refuse("an event wait outside the fork")
        else:
            self.ops.append((_OP_WAIT, k, role))

    def use(self, key, entry) -> None:
        with self._trust():
            super().use(key, entry)
        self.uses.append((key, entry))
        self.ops.append((_OP_USE, entry, key[0]))

    @contextmanager
    def fill(self):
        self.filled = True
        with self._trust():
            yield

    def plan(self, fwd: dict, backward_key) -> _ForwardPlan | None:
        """The recorded plan of a call whose general path returned ``fwd``, ``None`` when the call refused one."""
        if self.why is not None:
            return None
        outputs = []
        for name in _FWD_OUTPUTS:
            value = fwd.get(name)
            if not isinstance(value, torch.Tensor):
                outputs.append((name, 2, value))
                continue
            i = self._slot(value)
            if i is not None:
                outputs.append((name, 0, i))
                continue
            if self.placeholders.get(id(value)) is not value:
                return None  # an entry that is neither a slot nor a placeholder of the call
            # the placeholder itself: a view of one element per (device, dtype) that the plan returns on every call
            outputs.append((name, 1, value))
        main, side = self.streams or (None, None)
        return _ForwardPlan(tuple(self.ops), len(self.slots), self.stream, main, side, self.meta, _fwd_plan_globals(),
                            self._tables(), tuple(self.uses), len(self.events), tuple(outputs),
                            backward_key)  # fmt: skip


def _replay_forward(plan: _ForwardPlan, inputs) -> dict[str, Any]:
    """Run ``plan`` on the call's ``q``, ``k``, ``v``, ``g``, ``beta`` and ``initial_state`` (``inputs``); returns the
    entries of the forward's result that :func:`_function_forward` reads (:data:`_FWD_OUTPUTS`).  A stream switch
    makes the stream's device current, which the general path's stream context restores on its exit: a plan with a
    side stream makes the caller's current device current again when it returns or raises."""
    slots = [*inputs]
    slots += [None] * (plan.size - len(slots))
    launch_stage = cake_backend.launch_stage
    main, side = plan.main, plan.side
    caller = None if main is None else torch.cuda.current_device()
    forked = False
    try:
        for op in plan.ops:
            code = op[0]
            if code == _OP_LAUNCH:
                values = list(op[4])
                for pos, i in op[5]:
                    values[pos] = slots[i]
                launch_stage(op[1], op[2], tuple(values), device_index=op[3])
            elif code == _OP_VIEW:
                t = slots[op[2]]
                if op[3] is not None:
                    t = t.view(op[3])
                slots[op[1]] = t if op[4] is None else t.as_strided(op[4], op[5], op[6])
            elif code == _OP_CALL:
                args = list(op[2])
                for pos, i in op[3]:
                    args[pos] = slots[i]
                out = op[1](*args)
                if op[4] is not None:
                    slots[op[4]] = out
            elif code == _OP_EMPTY:
                slots[op[1]] = torch.empty(op[2], dtype=op[3], device=op[4])
            elif code == _OP_USE:
                _use_table(op[1][1], op[2], op[1][0])
            elif code == _OP_FORK:
                plan.fork_event.record(main)
                side.wait_event(plan.fork_event)
                forked = True
            elif code == _OP_STREAM:
                torch.cuda.set_stream(side if op[1] else main)
            elif code == _OP_SIGNAL:
                plan.events[op[1]].record(side if op[2] else main)
            elif code == _OP_WAIT:
                (side if op[2] else main).wait_event(plan.events[op[1]])
            elif code == _OP_JOIN:
                plan.join_event.record(side)
                main.wait_event(plan.join_event)
                forked = False
            else:  # a dim-0 range of a slot
                slots[op[1]] = slots[op[2]].narrow(0, op[3], op[4])
    except BaseException:
        if forked:  # back on the caller's stream, after the side stream's work (as the general path's join)
            torch.cuda.set_stream(main)
            main.wait_stream(side)
        raise
    finally:
        if caller is not None and caller != plan.stream[0]:
            torch.cuda.set_device(caller)
    # a slot, or the placeholder or value the plan holds
    return {
        name: slots[value] if kind == 0 else value for name, kind, value in plan.outputs
    }


# --------------------------------------------------------------------------- #
# backward
# --------------------------------------------------------------------------- #
def _adjoint_split_walk(split1: AdjointSplit, segs: SegmentTable, meta: ChunkMeta, qn, kn, w, do, g_cs, dht32,
                        use_dht: int, dh, dv2, dh0, has_initial_state: bool, num_heads: int, num_v_heads: int,
                        scale: float, table, workspaces: Workspaces, index: int, device, ex=None,
                        warmup_log2: float = WARMUP_THRESH_LOG2, m_share=None, walk: str = "dhu_tc2_dvl32_modes",
                        lo_x: tuple = ()) -> None:  # fmt: skip
    """The adjoint walk of a table's segments as the one-wave split (:class:`AdjointSplit`): the last pieces' walks
    from ``dht`` (``dhu_tc2_dvl32_modes``, caller's stream) beside, on a side stream joined back, the summaries of
    every piece but each sequence's first (``dhu_tc2_dvl32_gm`` under the warm-up bound at ``warmup_log2``, writing
    ``seg_flag``), the composition of the pieces' end adjoints (the stitch with ``reverse``, or ``piece_chain``: each
    sequence's last piece ends at ``dht``, every earlier one at ``M x + B`` of the piece after it, or ``B`` where that
    piece's flag is 0) and the other pieces' walks from those end adjoints; every launch bound before the fork, or with
    ``one_stream`` all of them on the caller's stream, summaries first; with ``one_wave`` the summaries, the stitch and
    one walk of every piece from its end adjoint on the caller's stream.  ``dh`` / ``dv2`` receive every chunk's tapes,
    ``dh0`` each sequence's start adjoint (with ``has_initial_state``).  ``ex``: the backward's executor
    (:data:`_DIRECT` when ``None``).  ``m_share``: the forward's segment state (M-share, :data:`M_SHARE_ARCHS`): where
    the table has middle pieces and the stitch composes, :func:`_m_share_split_walk` instead (no summary).  ``walk``:
    the stage of every walk (:func:`modes_dv_lo_stages`: dhu_tc2_dvl32_modes_dvlo, which takes ``lo_x``, dv2's low
    word, right after ``dv2``; walked here as its seed_lo build :data:`MODES_SEED_LO_WALK`, M-share keeps it)."""
    ex = ex or _DIRECT
    hv = num_v_heads
    if (
        m_share is not None
        and split1.num_gonly > 0
        and split1.gonly is not None
        and _adjoint_chain_stage(cake_backend.device_arch(index)) == "stitch"
    ):
        _m_share_split_walk(split1, segs, meta, qn, kn, w, do, g_cs, dht32, use_dht, dh, dv2, dh0, has_initial_state,
                            num_heads, hv, scale, table, workspaces, index, device, ex, m_share, walk,
                            lo_x)  # fmt: skip
        return
    if walk == MODES_DV_LO_WALK:
        # every other route walks the dvlo walk's seed_lo build (the same arguments)
        walk = MODES_SEED_LO_WALK
    store0 = 1 if has_initial_state else 0
    common = (meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq, meta.seq_chunk_start, num_heads,
              hv)  # fmt: skip
    seg_state = workspaces.take(table, "b_seg_state", (segs.num_segments, hv, HEAD_DIM, 2 * HEAD_DIM), torch.float32,
                                device)  # fmt: skip
    if not split1.num_summary:
        # every sequence is one piece: its walk from dht is the whole adjoint walk
        ex.launch(walk, split1.num_walk, hv, 1, qn, kn, w, do, g_cs, dht32, dh, dv2, *lo_x, dh0, seg_state, *common,
                  use_dht, store0, scale, split1.walk[0], split1.walk[1])  # fmt: skip
        return
    seg_flag = workspaces.take(
        table, "b_seg_flag", (segs.num_segments, hv), torch.int32, device
    )
    dh_end = workspaces.take(
        table,
        "b_dh_end",
        (segs.num_segments, hv, HEAD_DIM, HEAD_DIM),
        torch.float32,
        device,
    )

    def bound(stage, entries, count, dht, use_final, store_initial, *tail):
        # dv2's low word after dv2 for the walks alone (the summaries write no tape)
        return ex.bind(stage, count, hv, 1, qn, kn, w, do, g_cs, dht, dh, dv2, *(lo_x if stage == walk else ()), dh0,
                       seg_state, *common, use_final, store_initial, scale, entries[0], entries[1], *tail)  # fmt: skip

    summaries = bound("dhu_tc2_dvl32_gm", split1.summary, split1.num_summary, dht32, 0, 0, float(warmup_log2),
                      seg_flag)  # fmt: skip
    walks = bound(walk, split1.walk, split1.num_walk, dht32, use_dht, store0)
    if _adjoint_chain_stage(cake_backend.device_arch(index)) == "piece_chain":
        compose = ex.bind("piece_chain", meta.num_seqs, hv, CHAIN_VSPLIT, seg_state, dht32, dh_end,
                          segs.seq_seg_start, seg_flag, hv, use_dht)  # fmt: skip
    else:
        compose = ex.bind("stitch", meta.num_seqs, hv, STITCH_VSPLIT, seg_state, dht32, dh_end, segs.seq_seg_start,
                          seg_flag, hv, use_dht, 1)  # fmt: skip
    if split1.one_wave:
        # the one-wave route (ONE_WAVE_SPLIT_ARCHS): the summaries, the stitch (every end adjoint, the last pieces'
        # from dht) and one walk of every piece, all on the caller's stream
        summaries()
        compose()
        bound(walk, split1.every, split1.num_every, dh_end, 1, store0)()
        return
    fronts = bound(walk, split1.front, split1.num_front, dh_end, 1, store0)
    if split1.one_stream:
        summaries()
        walks()
        compose()
        fronts()
        return
    main, side = ex.fork(index)
    try:
        with ex.on(side):
            summaries()
        walks()
        with ex.on(side):
            compose()
            fronts()
    finally:
        ex.join(main, side)  # the join


def _m_share_split_walk(split1: AdjointSplit, segs: SegmentTable, meta: ChunkMeta, qn, kn, w, do, g_cs, dht32,
                        use_dht: int, dh, dv2, dh0, has_initial_state: bool, num_heads: int, num_v_heads: int,
                        scale: float, table, workspaces: Workspaces, index: int, device, ex, m_share,
                        walk: str = "dhu_tc2_dvl32_modes", lo_x: tuple = ()) -> None:  # fmt: skip
    """The split walk under M-share (:data:`M_SHARE_ARCHS`): wave 1, the last pieces' walks from ``dht``
    (``ms_walk``: a split sequence's storing its start adjoint into the B half of ``m_share``) beside the middle
    pieces walked from zero for their B halves alone (``gonly``, side stream joined back, or both on the caller's
    stream with ``one_stream``; with :data:`M_SHARE_ONE_LAUNCH`, one launch of ``pass1``), into the forward's segment
    state beside the M halves its summary stored; ``stitch_mt`` composes the end adjoints with the host ``seg_flag``,
    reading those M halves transposed (the forward applies M, the adjoint its transpose); wave 2, the other pieces'
    walks from them.  ``walk`` / ``lo_x``: as :func:`_adjoint_split_walk`'s (every launch here is a walk); the dvlo
    walk stays the dvlo walk here, not its seed_lo build (:data:`MODES_SEED_LO_WALK`)."""
    hv = num_v_heads
    seg_state = m_share
    store0 = 1 if has_initial_state else 0
    common = (meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq, meta.seq_chunk_start, num_heads,
              hv)  # fmt: skip

    def bound(stage, entries, count, dht, use_final, store_initial):
        return ex.bind(stage, count, hv, 1, qn, kn, w, do, g_cs, dht, dh, dv2, *lo_x, dh0, seg_state, *common,
                       use_final, store_initial, scale, entries[0], entries[1])  # fmt: skip

    if M_SHARE_ONE_LAUNCH:
        bound(
            walk,
            split1.pass1,
            split1.num_walk + split1.num_gonly,
            dht32,
            use_dht,
            store0,
        )()
    else:
        summaries = bound(walk, split1.gonly, split1.num_gonly, dht32, 0, 0)
        walks = bound(
            walk,
            split1.ms_walk,
            split1.num_walk,
            dht32,
            use_dht,
            store0,
        )
        if split1.one_stream:
            summaries()
            walks()
        else:
            main, side = ex.fork(index)
            try:
                with ex.on(side):
                    summaries()
                walks()
            finally:
                ex.join(main, side)  # the join
    if not split1.num_front:
        return
    dh_end = workspaces.take(table, "b_dh_end", (segs.num_segments, hv, HEAD_DIM, HEAD_DIM), torch.float32,
                             device)  # fmt: skip
    ex.launch("stitch_mt", meta.num_seqs, hv, STITCH_VSPLIT, seg_state, dht32, dh_end, segs.seq_seg_start,
              split1.seg_flag, hv, use_dht, 1)  # fmt: skip
    bound(walk, split1.front, split1.num_front, dh_end, 1, store0)()


# The state rebuild of a call with a final-state gradient on a tape without the state (``save_state = False``): the
# backward runs the state-producing launches of the forward's own route (the tape's ``"forward"``) on
# the tape's A, qn, kn, g_cs and beta32, with the tape word of the architecture's tape level, so w, h and v_new are the
# bits the same call keeps under ``save_state = True`` (``fwd_ho_a`` keeps u in FP32 there, where the WY stage rounds it
# to BF16) and every gradient equals that call's: ``fwd_ho`` (the WY stage with ``recompute = 1``, then
# :func:`_launch_fwd_ho` on the plan's forward table), ``fwd_ho_a`` (``fwd_ho_a`` on the serial table) and
# ``fwd_split`` (the split forward's waves, summary and stitch in their A or W form).  The output and the final state
# those launches also compute go to a scratch output and the zero-row workspace.  A call without a final-state
# gradient, PV_TF32 off, or a tape without its route keeps the 0.2.11 rebuild (the WY stage and the register forward
# scan).  The rebuild runs on the general path only (a tape without the state refuses a plan).
SAME_ROUTE_REBUILD = True
SAME_ROUTE_FORWARDS = ("fwd_ho", "fwd_ho_a", "fwd_split")


def _same_route_rebuild(forward, dht) -> bool:
    """Whether the backward of ``forward`` rebuilds the state on its forward's route (:data:`SAME_ROUTE_REBUILD`)."""
    return (
        SAME_ROUTE_REBUILD
        and PV_TF32
        and bool(forward.get("final_state_grad", dht is not None))
        and forward.get("forward") in SAME_ROUTE_FORWARDS
    )


def _rebuild_state_on_route(forward, qn, kn, v, v_rows, g_cs, beta32, A, initial_state, meta, arch, num_heads,
                            num_v_heads, total_tokens, table, workspaces, options):  # fmt: skip
    """``(w, h, v_new)`` of a tape without the state, rebuilt by the launches of the forward's route
    (:func:`_same_route_rebuild`), as that forward writes them under ``save_state = True``."""
    route = forward["forward"]
    scale = float(forward["scale"])
    device = kn.device
    index = _tensor_index(kn)
    hv = num_v_heads
    f32, bf16 = torch.float32, kn.dtype
    level = cake_plan.LEVEL_STATE[cake_plan.TAPE_LEVELS[arch]]
    initial_rows = _table_rows(initial_state, meta)
    if route == "fwd_ho":
        w, u = _launch_wy(arch, kn, v, g_cs, beta32, A, meta, num_heads, hv, total_tokens, recompute=True,
                          v_rows=v_rows)  # fmt: skip
        h, v_new, _final, _o = _launch_fwd_ho(arch, qn, kn, w, u, g_cs, initial_rows, meta, num_heads, hv,
                                              store_final_state=False, table=table, workspaces=workspaces,
                                              options=options, scale=scale)  # fmt: skip
        return w, h, v_new
    w = torch.empty((total_tokens, hv, HEAD_DIM), dtype=bf16, device=device)
    h = torch.empty(
        (meta.num_chunks, hv, HEAD_DIM, HEAD_DIM), dtype=bf16, device=device
    )
    v_new = torch.empty(v.shape, dtype=v.dtype, device=device)
    o = torch.empty(v.shape, dtype=v.dtype, device=device)
    final_state = workspaces.take(
        table, "f_zero_state", (0, hv, HEAD_DIM, HEAD_DIM), f32, device
    )
    if initial_rows is not None:
        h0 = initial_rows.contiguous()
        if h0.dtype != f32:
            h0 = h0.float()
        use_init = 1
    else:
        h0, use_init = final_state, 0
    if route == "fwd_ho_a":
        word = sum(FWD_A_TAPE[name] for name in level if name in FWD_A_TAPE)
        segs = meta.fwd_segments
        walk = _walk(device, segs, options)
        _launch("fwd_ho_a", segs.num_segments * hv, 1, 1, qn, kn, v, A, g_cs, beta32, h0, final_state, h, h, v_new,
                v_new, o, o, final_state, w, w, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq,
                meta.seq_chunk_start, walk, num_heads, hv, use_init, 0, 0, scale, word)  # fmt: skip
        return w, h, v_new
    split = cast(
        "ForwardSplit",
        meta.fwd_split if meta.fwd_split is not None else meta.fwd_split_graph,
    )
    seg_state = workspaces.take(
        table,
        "f_seg_state",
        (split.num_segments, hv, HEAD_DIM, 2 * HEAD_DIM),
        f32,
        device,
    )
    a_form = (
        bool(forward["u_fp32"])
        if "u_fp32" in forward
        else _fwd_split_a(arch, split.length)
    )
    # on wy_a's A the layout's flags, zeroed once (SPLIT_A_FLAGS), else the pooled buffer (filled below on A)
    flags = _split_flags(split, hv, index, workspaces) if a_form else None
    seg_flag = (
        flags
        if flags is not None
        else workspaces.take(
            table, "f_seg_flag", (split.num_segments, hv), torch.int32, device
        )
    )
    seg_start = workspaces.take(
        table, "f_seg_start", (split.num_segments, hv, HEAD_DIM, HEAD_DIM), f32, device
    )

    def first_wave(summary, wave1):
        if summary is None or wave1 is None or split.one_stream:
            for launch in (summary, wave1):
                if launch is not None:
                    launch()
            return
        if flags is None:
            main, side = _DIRECT.fork(index)
            try:
                with _DIRECT.on(side):
                    summary()
                wave1()
            finally:
                _DIRECT.join(main, side)  # the join
            return
        # with the layout's flags: the fork and the join on the stream's two events, recorded again per rebuild
        main = torch.cuda.current_stream(index)
        side = _side_stream(index, main)
        fork, join = _fork_events(index, main)
        fork.record(main)
        side.wait_event(fork)
        try:
            with torch.cuda.stream(side):
                summary()
            wave1()
        finally:
            join.record(side)
            main.wait_event(join)  # the join

    if a_form:
        word = sum(FWD_A_TAPE[name] for name in level if name in FWD_A_TAPE)
        first_final = workspaces.take(
            table, "f_first_final", (meta.num_seqs, hv, HEAD_DIM, HEAD_DIM), f32, device
        )

        def wave(walk, count, ends, init, use_seg, store_final, final):
            _launch("fwd_ho_a", count * hv, 1, 1, qn, kn, v, A, g_cs, beta32, h0, seg_start, h, h, v_new, v_new, o,
                    o, final, w, w, meta.chunk_start, meta.chunk_len, split.seg_chunk_start, split.seg_seq, ends,
                    walk, num_heads, hv, init, store_final, use_seg, scale, word)  # fmt: skip

        def summary_a():
            _launch("fwd_summary_a", split.num_middle * hv, 1, 1, kn, v, A, g_cs, beta32, seg_state, seg_state,
                    seg_flag, meta.chunk_start, meta.chunk_len, split.seg_chunk_start, split.middle, split.slot,
                    num_heads, hv, *_SUMMARY_LAYOUT)  # fmt: skip

        if split.num_first and flags is None:
            seg_flag.index_fill_(0, split.first_index, 0)
        first_wave(
            summary_a if split.num_middle else None,
            (
                lambda: wave(
                    split.first,
                    split.num_first,
                    split.first_end,
                    use_init,
                    0,
                    1,
                    first_final,
                )
            )
            if split.num_first
            else None,
        )
        if split.num_first:
            ends = (
                first_final
                if split.first_seq is None
                else first_final.index_select(0, split.first_seq)
            )
            seg_state.narrow(3, 0, HEAD_DIM).index_copy_(0, split.first_index, ends)
        _launch("stitch", meta.num_seqs, hv, STITCH_VSPLIT, seg_state, h0, seg_start, split.seq_seg_start, seg_flag,
                hv, use_init, 0)  # fmt: skip
        wave(split.rest, split.num_rest, meta.seq_chunk_start, 0, 1, 0, final_state)
        return w, h, v_new
    word = sum(FWD_FUSED_TAPE[name] for name in level if name in FWD_FUSED_TAPE)
    u = torch.empty(v.shape, dtype=v.dtype, device=device)
    _launch("wy_tc2", meta.num_chunks, hv, 1, kn, v, g_cs, beta32, A, w, u, meta.chunk_start, meta.chunk_len,
            num_heads, hv, 1, v_rows)  # fmt: skip

    def fused(walk, count, ends, use_seg, store_final, split_out):
        _launch("fwd_fused", count * hv, 1, 1, qn, kn, w, u, g_cs, h0, seg_start, h, v_new, v_new, o, o, final_state,
                meta.chunk_start, meta.chunk_len, split.seg_chunk_start, split.seg_seq, ends, walk, num_heads, hv,
                use_init, store_final, use_seg, scale, word, seg_state, seg_flag, split_out)  # fmt: skip

    def summary():
        _launch("fwd_summary", split.num_middle * hv, 1, 1, kn, w, u, g_cs, seg_state, seg_state, seg_flag,
                meta.chunk_start, meta.chunk_len, split.seg_chunk_start, split.middle, split.slot, num_heads, hv,
                *_SUMMARY_LAYOUT)  # fmt: skip

    first_wave(
        summary if split.num_middle else None,
        (lambda: fused(split.first, split.num_first, split.first_end, 0, 1, 1))
        if split.num_first
        else None,
    )
    _launch("stitch", meta.num_seqs, hv, STITCH_VSPLIT, seg_state, h0, seg_start, split.seq_seg_start, seg_flag, hv,
            use_init, 0)  # fmt: skip
    fused(split.rest, split.num_rest, meta.seq_chunk_start, 1, 0, 0)
    return w, h, v_new


def cake_gdn_nondet_train_backward(
    forward, do, dht=None, *, initial_state=None, dbeta_dtype=None, grad_qkv=None
) -> dict[str, Any]:
    """The backward chain over one forward tape of :func:`cake_gdn_nondet_train_forward`; returns ``dq``, ``dk``,
    ``dv``, ``dg``, ``dbeta`` and ``dinitial_state``.  The tape must carry this package's tag (``"mode": "nondet"``):
    any other tape, such as one of the deterministic package, is refused (``ValueError``).  ``grad_qkv``, three
    tensors of the shapes of ``dq``, ``dk`` and ``dv`` with a unit channel stride, head stride 128 and any token-row
    stride (the head views of one packed gradient row), or a callable that returns them (optionally followed by
    their common token-row stride, which the tail then takes without reading their strides), receives ``dq`` /
    ``dk`` / ``dv`` in place when the call's tail is a cluster tail of ``F32X_TAILS`` (a callable is called then,
    right before the tail, and only then); the returned ``dq`` / ``dk`` / ``dv`` are then those tensors (other tails
    return tensors of their own).  With PyTorch's deterministic algorithms enabled it runs as usual: every launch is
    fixed-order today.  A call with ``dht`` runs the pv_tf32 programs where its route has them (:data:`PV_TF32`) and a
    call without it the 0.2.8 ones; the tape entry ``final_state_grad`` (set by the autograd functions,
    :func:`_grads_of`) overrides ``dht is not None``.  The tape of a call that keeps none or part of the state
    (``save_state`` off; the forwards on wy_a's A keep no u) holds placeholders for the rest
    (:func:`cake_plan.placeholder`): the backward rebuilds what they stand for, as the autograd backward rebuilds the
    state its saved list does not keep."""
    absent = [
        name for name in cake_plan.STATE_NAMES if _is_placeholder(forward.get(name))
    ]
    if absent:
        forward = {**forward, **dict.fromkeys(absent)}
    return _backward_chain(
        forward, do, dht, initial_state, dbeta_dtype, grad_qkv, _DIRECT
    )


def _is_placeholder(t) -> bool:
    """Whether the tape entry ``t`` is a :func:`cake_plan.placeholder` (every stride 0), from its metadata, never its
    values: a state tensor the forward made has a unit last stride (its 128 channels)."""
    return isinstance(t, torch.Tensor) and t.dim() > 0 and not any(t.stride())


def _backward_chain(
    forward, do, dht, initial_state, dbeta_dtype, grad_qkv, ex
) -> dict[str, Any]:
    """:func:`cake_gdn_nondet_train_backward` with its launches, gradient allocations and stream switches through the
    executor ``ex`` (:data:`_DIRECT`, or a :class:`_Recorder` that also records them as a :class:`_BackwardPlan`)."""
    if forward.get("mode") != _TAPE_MODE:
        raise ValueError("cake_gdn_nondet_train_backward reads the tape of a non-deterministic forward "
                         "(cake_gdn_nondet_train_forward, tag 'mode': 'nondet'); this tape does not carry that tag "
                         "(a tape of the deterministic package, for example)")  # fmt: skip
    arch = forward["arch"]
    meta = forward["meta"]
    options = forward.get("options") or ChainOptions()
    qn, kn, A, g_cs = forward["qn"], forward["kn"], forward["A"], forward["g_cs"]
    scale = float(forward["scale"])
    v, beta32 = forward["v"], forward["beta32"]
    num_heads, num_v_heads = qn.shape[-2], v.shape[-2]
    v_rows = _v_rows(v)
    # a tape whose v is not one the stages read in place: copied into fresh contiguous rows
    if v_rows is None:
        ex.refuse("v is not read in place")
        v = _dense(v, torch.empty(v.shape, dtype=v.dtype, device=v.device))
        v_rows = num_v_heads
    form = tail_form(
        num_heads, num_v_heads, options.tail, arch=arch, num_chunks=meta.num_chunks
    )
    total_tokens = qn.numel() // (num_heads * qn.shape[-1])
    device = qn.device
    index = _tensor_index(qn)
    workspaces = _workspaces(options, index)
    table = workspaces.table(index)
    do = _aligned_rows(do)
    if initial_state is None:
        initial_state = forward.get("initial_state")
    has_initial_state = initial_state is not None
    # u is read only to rebuild h / v_new (a T_full tape keeps w, h and v_new without u); the rebuilt u is the WY
    # stage's, rounded to BF16, where fwd_ho_a keeps u in FP32
    rebuild_state = forward.get("h") is None or forward.get("v_new") is None
    if rebuild_state or forward.get("w") is None:
        ex.refuse("the tape rebuilds the state")
    # a call with a final-state gradient rebuilds the state on its forward's route (:func:`_same_route_rebuild`)
    same_route = rebuild_state and _same_route_rebuild(forward, dht)
    if same_route:
        w, h, v_new = _rebuild_state_on_route(forward, qn, kn, v, v_rows, g_cs, beta32, A, initial_state, meta, arch,
                                              num_heads, num_v_heads, total_tokens, table, workspaces,
                                              options)  # fmt: skip
    elif forward.get("w") is None or (rebuild_state and forward.get("u") is None):
        w, u = _launch_wy(
            arch,
            kn,
            v,
            g_cs,
            beta32,
            A,
            meta,
            num_heads,
            num_v_heads,
            total_tokens,
            recompute=True,
            v_rows=v_rows,
        )
    else:
        w, u = forward["w"], forward.get("u")
    if same_route:
        pass
    elif rebuild_state:
        h, v_new, _ = _launch_fwd_h(arch, kn, w, u, g_cs, _table_rows(initial_state, meta), meta, num_heads,
                                    num_v_heads,
                                    store_final_state=False, table=table, workspaces=workspaces,
                                    options=options)  # fmt: skip
    else:
        h, v_new = forward["h"], forward["v_new"]
    token_hv = (total_tokens, num_v_heads, HEAD_DIM)
    segs = meta.bwd_segments
    # the one-wave split of the adjoint walk (:class:`AdjointSplit`): its own launches, then the tail as one launch
    split1 = meta.bwd_split
    # A call whose final state receives a gradient (the autograd functions' tape entry ``final_state_grad``, else
    # a dht given) runs the pv_tf32 scan and tail where its route has them (pv_tf32_stages); one planned on the
    # one-wave split takes its table's split route on the tcgen05 pass 2 when that route serves the table; the walk,
    # table and form switches (:func:`pv_dht_walk`, below) may then give it PV_VTAPE_SCAN, and a group other than two
    # the deterministic package's table and form (:func:`_dht_form`) in place of that route
    tail_stage = (
        "dqkwg"
        if form == "unfused"
        else form + ("_bf16" if dbeta_dtype == torch.bfloat16 else "")
    )
    pv_call = forward.get("final_state_grad", dht is not None)
    pv_split = (
        pv_call
        and split1 is not None
        and pv_tf32_stages(arch, dhu_tc2_stage(arch), tail_stage) is not None
        and _pv_tf32_split_route(arch, segs)
    )
    if pv_split:
        split1 = None
    serial = split1 is None and not (
        segs.segment_len > 0 and segs.num_segments > meta.num_seqs
    )
    use_tc = serial and (
        meta.bwd_tc or _dhu_tc_selected(meta, num_v_heads, index, options)
    )
    # a split plan's pass 2 on dhu_tc2: the fused pre-scan computes the dv_local tiles it reads, no dv_local stage
    split_tc = pv_split or (
        split1 is None
        and not serial
        and (
            meta.bwd_tc or _sdt_selected(meta, segs, num_v_heads, index, options, arch)
        )
    )
    # a value-head group outside PV_VN32_GROUPS on a route with the pv_tf32 walk: the walk that reads the tape's BF16
    # v_new (PV_VTAPE_SCAN, no vn32), and under PV_DHT_FORMS the deterministic package's table and form (_dht_form:
    # its tables, which list the chunks in this table's order, its scan and its segment maps); a group of
    # PV_VN32_U_FP32_GROUPS on a tape whose u is BF16: the same walk on this call's table and form (pv_dht_walk; the
    # walk "vtape", for which _pv_dht_form asks for no table and form)
    u_fp32 = bool(forward.get("u_fp32"))
    pv_walk = pv_dht_walk(num_v_heads // num_heads, u_fp32) if pv_call else None
    vtape = (
        pv_walk is not None
        and split1 is None
        and (use_tc or split_tc)
        and _available(PV_VTAPE_SCAN, arch)
        and pv_tf32_stages(arch, dhu_tc2_stage(arch), tail_stage) is not None
    )
    map_launch = None
    if vtape:
        dht_form = _pv_dht_form(
            pv_walk, meta, num_heads, num_v_heads, index, options, arch
        )
        if dht_form is not None:
            meta, serial, use_tc, split_tc, map_launch = dht_form
            segs = meta.bwd_segments
    # two groups (R form, :func:`adjoint_r_form`): the tcgen05 serial scan feeding a fused tail (a group of
    # R_FORM_GROUPS; a group of three's cluster tail on TWO_STREAM_SERIAL_G3_ARCHS), and the dhu_tc2 pass 2 of a split
    # plan feeding that tail (its segments; grouped on an architecture of SPLIT_R_FORM only)
    two_groups = adjoint_r_form(
        arch, num_v_heads // num_heads, form, serial_tc=use_tc, split_tc=split_tc
    )
    groups = meta.bwd_groups if split1 is None else None
    if groups is not None and not (
        (use_tc and form in GROUP_TAILS) if groups.early else two_groups
    ):
        groups = None  # early groups: the serial dhu_tc2 scan beside a cluster tail; the R form: adjoint_r_form
    if not (use_tc or split_tc or split1 is not None):
        dv_local = workspaces.take(table, "b_dv_local", token_hv, v.dtype, device)
        ex.launch("dv_local", meta.num_chunks, num_v_heads, 1, qn, kn, do, g_cs, dv_local, meta.chunk_start,
                  meta.chunk_len, num_heads, num_v_heads, scale)  # fmt: skip
    dh = workspaces.take(table, "b_dh", h.shape, h.dtype, device)
    dv2 = workspaces.take(table, "b_dv2", token_hv, v.dtype, device)
    if has_initial_state:
        dh0 = ex.empty(
            (meta.num_seqs, num_v_heads, HEAD_DIM, HEAD_DIM), torch.float32, device
        )
    else:
        dh0 = workspaces.take(
            table,
            "b_zero_state",
            (0, num_v_heads, HEAD_DIM, HEAD_DIM),
            torch.float32,
            device,
        )
    if dht is not None:
        ex.refuse("the call has a final-state gradient")
        dht32 = _table_rows(dht, meta).contiguous()
        if dht32.dtype != torch.float32:
            dht32 = dht32.float()
        use_dht = 1
    else:
        dht32, use_dht = dh0, 0
    scan_stage, vb, pre, pre_threads = _scan_stages("dhu", segs.scan_config, arch)
    tc_stage = dhu_tc2_stage(arch)
    # the pv_tf32 scan's extra operands after dh_out (h, v_new, hdh32, e) and the tail's after dh (hdh32, e32; a chunk
    # range reads its rows of hdh32 and the whole e, :func:`rows` below)
    pv = None
    if pv_call and split1 is None and (use_tc or split_tc):
        pv = pv_tf32_stages(arch, tc_stage, tail_stage)
    hdh32 = e32 = None
    scan_x: tuple = ()
    scan_k: tuple = ()
    tail_x: tuple = ()
    # dv2's low word (the pv_tf32 section) after dv2 on every launch that writes or reads the dv2 tape: the pv_tf32 scan
    # and tail, or the dvlo walks and tail of the one-wave split (modes_dv_lo_stages); never zero filled (the scan or
    # the walks write every row a tail reads)
    lo_x: tuple = ()
    walk = "dhu_tc2_dvl32_modes"
    vn32_go = (
        None  # the bound vn32 launch, fired before the first launch that reads vn32
    )
    if pv is not None:
        tc_stage, tail_stage = pv
        hdh32 = workspaces.take(
            table, "b_hdh32", (meta.num_chunks, num_v_heads, 2), torch.float32, device
        )
        e32 = workspaces.take(
            table, "b_e32", (total_tokens, num_v_heads), torch.float32, device
        )
        scan_x, tail_x = (h, v_new, hdh32, e32), (hdh32, e32)
        k_ops, scan_k = _raw_k_operands(forward, kn, forward["rstd_k"])
        if vtape:
            # e reads the tape's BF16 v_new (the vtape walk): no vn32
            tc_stage = PV_VTAPE_SCAN
            scan_x = (*scan_x, *k_ops)
        else:
            # e reads vn32, the FP32 v_new rebuilt from the tensors this backward holds (u kept in FP32 where the
            # forward kept it, fwd_ho_a and the A split, also when the state is rebuilt on the forward's route; u
            # rounded to BF16 under the WY stage's rebuild); a fresh allocation, freed with the backward's other
            # temporaries.  The launch is bound here and fired on the caller's stream while the segmented pre-scan
            # and stitch run on the side stream (the greater priority: the scan's path), or right before the walk
            # where the call has no pre-scan
            vn32 = ex.empty(
                (total_tokens, num_v_heads, HEAD_DIM), torch.float32, device
            )
            round_u = (
                0
                if bool(forward.get("u_fp32")) and (not rebuild_state or same_route)
                else 1
            )
            vn32_go = ex.bind("vn32", meta.num_chunks, num_v_heads, 1, A, v, beta32, w, h, vn32, meta.chunk_start,
                              meta.chunk_len, num_v_heads, v_rows, round_u)  # fmt: skip
            scan_x = (*scan_x, *k_ops, vn32)
        lo_x = (workspaces.take(table, "b_dv2_lo", token_hv, v.dtype, device),)
    elif pv_call and split1 is not None:
        lo = modes_dv_lo_stages(arch, tail_stage)
        if lo is not None:
            walk, tail_stage = lo
            lo_x = (workspaces.take(table, "b_dv2_lo", token_hv, v.dtype, device),)
    if split1 is not None:
        _adjoint_split_walk(split1, segs, meta, qn, kn, w, do, g_cs, dht32, use_dht, dh, dv2, dh0, has_initial_state,
                            num_heads, num_v_heads, scale, table, workspaces, index, device, ex,
                            warmup_thresh_log2(options), m_share=forward.get("m_share"), walk=walk,
                            lo_x=lo_x)  # fmt: skip
    elif use_tc and groups is None:
        # dv_local fused into the tcgen05 serial scan: the same dh / dv2 / dh0 (seg_state is not read)
        if vn32_go is not None:
            vn32_go()
            vn32_go = None
        ex.launch(tc_stage, segs.num_segments, num_v_heads, 1, qn, kn, w, do, g_cs, dht32, dh, *scan_x, dv2, *lo_x, dh0,
                  dh0, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq, meta.seq_chunk_start,
                  num_heads, num_v_heads, use_dht, 1 if has_initial_state else 0, scale, *scan_k)  # fmt: skip
    elif segs.segment_len > 0 and segs.num_segments > meta.num_seqs:
        if pre is None or not _available("stitch", arch):
            raise NotImplementedError(f"the segmented dhu scan needs {scan_stage.replace('dhu_r', 'dhu_pre_r')} and "
                                      f"stitch for {arch}")  # fmt: skip
        if segs.segment_len > pre_threads:
            raise ValueError(
                f"segment_len {segs.segment_len} exceeds the {pre_threads} chunks of {pre}"
            )
        seg_state = workspaces.take(table, "b_seg_state", (segs.num_segments, num_v_heads, HEAD_DIM, 2 * HEAD_DIM),
                                    torch.float32, device)  # fmt: skip
        seg_flag = workspaces.take(
            table, "b_seg_flag", (segs.num_segments, num_v_heads), torch.int32, device
        )
        dh_end = workspaces.take(table, "b_dh_end", (segs.num_segments, num_v_heads, HEAD_DIM, HEAD_DIM),
                                 torch.float32, device)  # fmt: skip

        def pre_and_stitch():
            if map_launch is not None:
                # the deterministic package's split form (_dht_form): the maps [B | M] of every segment but each
                # sequence's first on the tcgen05 walk, with the pre-scan's warm-up threshold (the same seg_state /
                # seg_flag; a sequence's first map is never read)
                gm_stage, gm_z = map_launch
                ex.launch(gm_stage, segs.num_summary, num_v_heads, gm_z, qn, kn, w, do, g_cs, dht32, dh, dv2, dh0,
                          seg_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq,
                          meta.seq_chunk_start, num_heads, num_v_heads, 0, 0, scale, segs.seg_index, segs.seg_mode,
                          warmup_thresh_log2(options), seg_flag)  # fmt: skip
            elif split_tc:
                # the pre-scan with the dv_local tiles of its chunks computed in the CTA (the same seg_state / seg_flag)
                ex.launch(sdt_prescan(arch), segs.num_segments, num_v_heads, 2 * HEAD_DIM // vb, qn, kn, w, do, g_cs,
                          dht32, dh, dv2, dh0, seg_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start,
                          segs.seg_seq, meta.seq_chunk_start, num_heads, num_v_heads, use_dht, 0, scale, seg_flag,
                          warmup_thresh_log2(options))  # fmt: skip
            else:
                ex.launch(pre, segs.num_segments, num_v_heads, 2 * HEAD_DIM // vb, qn, kn, w, do, dv_local, g_cs,
                          dht32, dh, dv2, dh0, seg_state, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start,
                          segs.seg_seq, meta.seq_chunk_start, num_heads, num_v_heads, use_dht, 0, scale, seg_flag,
                          warmup_thresh_log2(options))  # fmt: skip
            ex.launch("stitch", meta.num_seqs, num_v_heads, STITCH_VSPLIT, seg_state, dht32, dh_end,
                      segs.seq_seg_start, seg_flag, num_v_heads, use_dht, 1)  # fmt: skip

        if vn32_go is None:
            pre_and_stitch()
        elif meta.num_chunks * num_v_heads < (
            VN32_OV_MIN_TILES if _capturing(index) else VN32_OV_MIN_TILES_EAGER
        ):
            # a small rebuild runs before the pre-scan on the caller's stream
            vn32_go()
            vn32_go = None
            pre_and_stitch()
        else:
            # the pre-scan and stitch (the scan's path) on the side stream, the vn32 rebuild on the caller's stream
            # meanwhile; every tensor either reads or writes exists before the fork
            main_s, side_s = ex.fork(index)
            try:
                with ex.on(side_s):
                    pre_and_stitch()
                vn32_go()
                vn32_go = None
            finally:
                ex.join(main_s, side_s)  # the join
        dht32, use_dht = dh_end, 1
    if vn32_go is not None:
        # any other path (the walks below): fired before the walks that read vn32
        vn32_go()
        vn32_go = None
    if split_tc and groups is None:
        # pass 2 on the tcgen05 scan: segment ``seg`` starts from dht[seg], the stitched dh_end[seg]; the first segment
        # of a sequence stores its dh0 (the register pass 2's contract)
        ex.launch(tc_stage, segs.num_segments, num_v_heads, 1, qn, kn, w, do, g_cs, dht32, dh, *scan_x, dv2, *lo_x, dh0,
                  dh0, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq, meta.seq_chunk_start,
                  num_heads, num_v_heads, use_dht, 1 if has_initial_state else 0, scale, *scan_k)  # fmt: skip
    elif not (use_tc or split_tc or split1 is not None):
        ex.launch(scan_stage, segs.num_segments, num_v_heads, HEAD_DIM // vb, qn, kn, w, do, dv_local, g_cs, dht32, dh,
                  dv2, dh0, dh0, meta.chunk_start, meta.chunk_len, segs.seg_chunk_start, segs.seg_seq,
                  meta.seq_chunk_start, num_heads, num_v_heads, use_dht, 1 if has_initial_state else 0,
                  scale)  # fmt: skip
    dbeta_bf16 = dbeta_dtype == torch.bfloat16
    if form != "unfused":
        # one kernel per (chunk, value head) for dqkwg, the WY pullback and the finalize: a package tail for every
        # value-head group (its workspace bounded by segmented launches), or the cluster kernel of a group of two or
        # three (GROUP_TAILS); the FP32-partial cluster tails write dq / dk / dv through their token-row strides, into
        # the caller's views (``grad_qkv``) when given
        forked = None  # the early groups' (caller's stream, side stream) from their fork before the walks
        if groups is not None:
            # R form: group A's dhu_tc2 (the caller's stream) first, so the host work that makes the tail's outputs
            # below runs while it does.  The early groups (one_round_split) bind both walks, fork and fire them back to
            # back here, group A's on the caller's stream and group B's on the side stream, so that host work runs
            # while both walk (a fork after it would hold the device idle for its length); their tails follow below
            na, ca = groups.split, groups.split_chunk

            def dhu_tc2(s0, s1):
                return ex.bind(tc_stage, s1 - s0, num_v_heads, 1, qn, kn, w, do, g_cs,
                               dht32[s0:s1] if use_dht else dht32, dh, *scan_x, dv2, *lo_x, dh0, dh0,
                               meta.chunk_start, meta.chunk_len, segs.seg_chunk_start[s0:s1 + 1], segs.seg_seq[s0:s1],
                               meta.seq_chunk_start, num_heads, num_v_heads, use_dht, 1 if has_initial_state else 0,
                               scale, *scan_k)  # fmt: skip

            if groups.early:
                walk_a, walk_b = dhu_tc2(0, na), dhu_tc2(na, segs.num_segments)
                forked = ex.fork(index)
                try:
                    walk_a()
                    with ex.on(forked[1]):
                        walk_b()
                except BaseException:
                    ex.join(*forked)
                    raise
            else:
                dhu_tc2(0, na)()
        try:
            # the host work that makes the tail's outputs (an early fork's walks run meanwhile)
            qkv_stride = None
            if grad_qkv is not None and form in F32X_TAILS:
                qkv = ex.qkv(grad_qkv)
                dq, dk, dv = qkv[0], qkv[1], qkv[2]
                if len(qkv) > 3:
                    qkv_stride = qkv[3]
            else:
                dq = ex.empty(qn.shape, qn.dtype, device)
                dk = ex.empty(kn.shape, kn.dtype, device)
                dv = ex.empty(v.shape, v.dtype, device)
            dbeta = ex.empty(forward.get("beta_shape") or (total_tokens, num_v_heads),
                             torch.bfloat16 if dbeta_bf16 else torch.float32, device)  # fmt: skip
            dg = ex.empty(
                forward.get("g_shape") or (total_tokens, num_v_heads),
                torch.float32,
                device,
            )
            normalize = 1 if forward.get("normalize_qk", True) else 0
            rstd_q, rstd_k = forward["rstd_q"], forward["rstd_k"]
            num_chunks = meta.num_chunks
            # the token-row strides of v, dq, dk and dv, which these tails take after their operands (dq / dk / dv's
            # from the caller when it gives it); the fixed-order cluster tails take v's token pitch in heads
            if form not in F32X_TAILS:
                strides: tuple[int, ...] = (v_rows,)
            elif qkv_stride is not None:
                strides = (_row_stride(v), qkv_stride, qkv_stride, qkv_stride)
            else:
                strides = tuple(_row_stride(t) for t in (v, dq, dk, dv))
            if form in GROUP_TAILS and groups is None:
                # one launch over the whole table, issued directly: the host path of the deterministic package's tail
                ex.launch(tail_stage, num_chunks * num_v_heads, 1, 1, qn, kn, rstd_q, rstd_k, v_new, do, dv2, *lo_x,
                          h, dh, *tail_x, g_cs, v, A, beta32, dq, dk, dg, dv, dbeta, meta.chunk_start,
                          meta.chunk_len, num_heads, num_v_heads, scale, normalize, *strides)  # fmt: skip
                return ex.grads(
                    meta, dq, dk, dv, dg, dbeta, dh0 if has_initial_state else None
                )

            def rows(a, b):
                # the chunk rows [a, b) of the per-chunk tensors (and the pv_tf32 tail's hdh32 rows and whole e): the
                # tensors themselves for the whole table (no slicing on the host path of a one-launch tail)
                if (a, b) == (0, num_chunks):
                    return h, dh, tail_x, meta.chunk_start, meta.chunk_len
                x_r = () if pv is None else (hdh32[a:b], e32)
                return h[a:b], dh[a:b], x_r, meta.chunk_start[a:b], meta.chunk_len[a:b]

            if form in GROUP_TAILS:
                stage = tail_stage

                def tail(c0, c1):
                    h_r, dh_r, x_r, cs_r, cl_r = rows(c0, c1)
                    ex.launch(stage, (c1 - c0) * num_v_heads, 1, 1, qn, kn, rstd_q, rstd_k, v_new, do, dv2, *lo_x,
                              h_r, dh_r, *x_r, g_cs, v, A, beta32, dq, dk, dg, dv, dbeta, cs_r, cl_r, num_heads,
                              num_v_heads, scale, normalize, *strides)  # fmt: skip

            else:
                stage = tail_stage
                group = num_v_heads // num_heads

                def tail(c0, c1):
                    # the workspace of the stream that launches (every tail runs on the caller's stream), and launches of
                    # at most its rows in stream order
                    ranges, tiles = tail_segments(c1 - c0, num_heads, num_v_heads)
                    # the slots: zeroed, or without a fill (TAIL_WS_ZERO off; every launch writes the rows it reads)
                    take = (
                        workspaces.take_zeroed
                        if TAIL_WS_ZERO
                        else workspaces.take_unfilled
                    )
                    ws = take(
                        index,
                        "tail_ws" if TAIL_WS_ZERO else "tail_rows",
                        max(tiles * group, 1),
                        (TAIL_TILE_FLOATS,),
                        torch.float32,
                        device,
                    )
                    ws_count = workspaces.take_zeroed(
                        index, "tail_count", max(tiles, 1), (), torch.uint32, device
                    )
                    for s0, s1 in ranges:
                        a, b = c0 + s0, c0 + s1
                        h_r, dh_r, x_r, cs_r, cl_r = rows(a, b)
                        ex.launch(stage, (b - a) * num_v_heads, 1, 1, qn, kn, rstd_q, rstd_k, v_new, do, dv2, *lo_x,
                                  h_r, dh_r, *x_r, g_cs, v, A, beta32, dq, dk, dg, dv, dbeta, ws, ws_count, cs_r, cl_r,
                                  num_heads, num_v_heads, scale, normalize, tiles, v_rows)  # fmt: skip
        except BaseException:
            # the early groups' side stream, joined as the dispatch below would
            if forked is not None:
                ex.join(*forked)
            raise

        if groups is None:
            tail(0, meta.num_chunks)
        elif groups.early:
            # one round (one_round_split): both walks forked and fired above; the caller's stream runs group A's tail
            # (the longer sequences) after its walk, the side stream group B's (the sequences that end first) after
            # its walk, on the SMs the walks leave
            main, side = forked
            try:
                with ex.on(side):
                    tail(ca, meta.num_chunks)
                tail(0, ca)
            finally:
                ex.join(main, side)  # the join
        else:
            # R form: the caller's stream runs dhu_tc2 of group A (the full rounds; sequences, or the segments of a
            # split plan's pass 2), then the tail of A while the side stream runs dhu_tc2 of group B (the partial
            # round), then joins it and runs the tail of B
            main, side = ex.fork(index)
            try:
                with ex.on(side):
                    dhu_tc2(na, segs.num_segments)()
                tail(0, ca)
            finally:
                ex.join(main, side)  # the join
            tail(ca, meta.num_chunks)
        return ex.grads(meta, dq, dk, dv, dg, dbeta, dh0 if has_initial_state else None)
    dq_hv = workspaces.take(table, "b_dq_hv", token_hv, qn.dtype, device)
    dk_hv = workspaces.take(table, "b_dk_hv", token_hv, qn.dtype, device)
    dw = workspaces.take(table, "b_dw", w.shape, w.dtype, device)
    dg1 = workspaces.take(
        table, "b_dg1", (total_tokens, num_v_heads), torch.float32, device
    )
    ex.launch(tail_stage, meta.num_chunks, num_v_heads, 1, qn, kn, v_new, do, dv2, h, dh, *tail_x, g_cs, dq_hv, dk_hv,
              dw, dg1, meta.chunk_start, meta.chunk_len, num_heads, num_v_heads, scale)  # fmt: skip
    dk2 = workspaces.take(table, "b_dk2", token_hv, qn.dtype, device)
    dv = ex.empty(v.shape, v.dtype, device)
    dbeta = ex.empty(forward.get("beta_shape") or (total_tokens, num_v_heads),
                     torch.bfloat16 if dbeta_bf16 else torch.float32, device)  # fmt: skip
    dg2 = workspaces.take(
        table, "b_dg2", (total_tokens, num_v_heads), torch.float32, device
    )
    ex.launch("wy_bwd_bf16" if dbeta_bf16 else "wy_bwd", meta.num_chunks, num_v_heads, 1, kn, v, A, dw, dv2, g_cs,
              beta32, dk2, dv, dbeta, dg2, meta.chunk_start, meta.chunk_len, num_heads, num_v_heads,
              v_rows)  # fmt: skip
    dq = ex.empty(qn.shape, qn.dtype, device)
    dk = ex.empty(kn.shape, kn.dtype, device)
    dg = ex.empty(
        forward.get("g_shape") or (total_tokens, num_v_heads), torch.float32, device
    )
    sm_count, _smem, _major = _device_props(index)
    fin = forward.get("finalize_stage") or finalize_stage(meta.num_chunks, num_heads, num_v_heads, sm_count,
                                                          options.finalize)  # fmt: skip
    ex.launch(fin, meta.num_chunks, num_heads, 1, qn, kn,
              forward["rstd_q"], forward["rstd_k"], dq_hv, dk_hv, dk2, dg1, dg2, dq, dk, dg, meta.chunk_start,
              meta.chunk_len, num_heads, num_v_heads, 1 if forward.get("normalize_qk", True) else 0)  # fmt: skip
    return ex.grads(meta, dq, dk, dv, dg, dbeta, dh0 if has_initial_state else None)


# --------------------------------------------------------------------------- #
# autograd wrapper with FLA's signature (no context parallelism)
# --------------------------------------------------------------------------- #
_META_FRONT: dict = {}
_META_FRONT_LIMIT = 256
_OFFSET_DTYPES = (torch.int32, torch.int64)
# the checked tensors in check order; the last two are optional (None skips them)
_INPUT_NAMES = ("q", "k", "v", "g", "beta", "initial_state", "cu_seqlens")
_OPTIONAL_INPUT = 5


def _check_inputs(q, k, v, g, beta, initial_state, cu_seqlens, cu_seqlens_cpu) -> None:
    """The API-boundary checks of :func:`cake_gdn_nondet`: devices, shapes and the offsets' form, from tensor
    metadata only (no device synchronization; the values of ``cu_seqlens_cpu`` are checked when its layout is first
    planned, those of the device ``cu_seqlens`` not at all).  FLA's ``chunk_gated_delta_rule`` checks the head
    counts, the batch of a packed call and the rows of ``initial_state``; the rest is this backend's contract.

    Every call pays these checks, so they read the cheapest metadata: ``is_cuda`` and ``get_device()`` instead of
    ``torch.device`` objects (made only for an error message), each shape once."""
    index = -1
    for i, t in enumerate((q, k, v, g, beta, initial_state, cu_seqlens)):
        if t is None and i >= _OPTIONAL_INPUT:
            continue
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            raise ValueError(f"{_INPUT_NAMES[i]} must be a CUDA tensor")
        if i == 0:
            index = t.get_device()
        elif t.get_device() != index:
            raise ValueError(f"{_INPUT_NAMES[i]} is on {t.device}, q on {q.device}")
    q_shape, v_shape = q.shape, v.shape
    if len(q_shape) != 4 or q_shape[3] != HEAD_DIM:
        raise ValueError(f"q must be [B, T, H, {HEAD_DIM}]; got {tuple(q_shape)}")
    if k.shape != q_shape:
        raise ValueError(
            f"k must have q's shape {tuple(q_shape)}; got {tuple(k.shape)}"
        )
    if (
        len(v_shape) != 4
        or v_shape[0] != q_shape[0]
        or v_shape[1] != q_shape[1]
        or v_shape[3] != HEAD_DIM
    ):
        raise ValueError(
            f"v must be [{q_shape[0]}, {q_shape[1]}, HV, {HEAD_DIM}]; got {tuple(v_shape)}"
        )
    num_heads, num_v_heads = q_shape[2], v_shape[2]
    if num_heads == 0 or num_v_heads == 0 or num_v_heads % num_heads != 0:
        raise ValueError(f"the value heads (HV={num_v_heads}) must be a positive multiple of the q / k heads "
                         f"(H={num_heads})")  # fmt: skip
    gate_shape = v_shape[:3]
    if g.shape != gate_shape:
        raise ValueError(f"g must be {tuple(gate_shape)}; got {tuple(g.shape)}")
    if beta.shape != gate_shape:
        raise ValueError(f"beta must be {tuple(gate_shape)}; got {tuple(beta.shape)}")
    if cu_seqlens is None:
        num_seqs = q_shape[0]
    else:
        offsets = cu_seqlens.numel()
        if (
            cu_seqlens.dim() != 1
            or offsets < 2
            or cu_seqlens.dtype not in _OFFSET_DTYPES
        ):
            raise ValueError(f"cu_seqlens must be a 1-D int32 / int64 tensor of at least two offsets; got "
                             f"{cu_seqlens.dtype} {tuple(cu_seqlens.shape)}")  # fmt: skip
        if q_shape[0] != 1:
            raise ValueError("cu_seqlens requires a leading batch dimension of 1")
        num_seqs = offsets - 1
        if cu_seqlens_cpu is not None:
            if isinstance(cu_seqlens_cpu, torch.Tensor):
                if (
                    cu_seqlens_cpu.dim() != 1
                    or cu_seqlens_cpu.dtype not in _OFFSET_DTYPES
                ):
                    raise ValueError(f"cu_seqlens_cpu must be a 1-D int32 / int64 tensor; got {cu_seqlens_cpu.dtype} "
                                     f"{tuple(cu_seqlens_cpu.shape)}")  # fmt: skip
                count = cu_seqlens_cpu.numel()
            else:
                count = len(cu_seqlens_cpu)
            if count != offsets:
                raise ValueError(
                    f"cu_seqlens_cpu has {count} offsets, cu_seqlens {offsets}"
                )
    if initial_state is not None:
        state_shape = (num_seqs, num_v_heads, HEAD_DIM, HEAD_DIM)
        if initial_state.shape != state_shape:
            raise ValueError(f"initial_state must be {state_shape} (one state per sequence); got "
                             f"{tuple(initial_state.shape)}")  # fmt: skip


def _host_offsets(cu_seqlens_cpu) -> tuple[int, ...]:
    """The host offsets as a tuple of ints (one ``tolist`` for a tensor, which may also live on the device)."""
    if isinstance(cu_seqlens_cpu, torch.Tensor):
        return tuple(cu_seqlens_cpu.tolist())
    return tuple(int(x) for x in cu_seqlens_cpu)


def _check_offsets(layout: tuple[int, ...], total_tokens: int) -> None:
    """The host offsets of a packed call start at 0, do not decrease and end at the tokens of ``q`` (an empty
    sequence is allowed)."""
    if (
        layout[0] != 0
        or layout[-1] != total_tokens
        or any(b < a for a, b in zip(layout[:-1], layout[1:], strict=True))
    ):
        raise ValueError(f"cu_seqlens_cpu must start at 0, not decrease and end at the {total_tokens} tokens of q; "
                         f"got {list(layout[:4])}{' ...' if len(layout) > 4 else ''} ending at {layout[-1]}")  # fmt: skip


def host_plans(
    seq_lens,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions | None = None,
    *,
    total_tokens: int | None = None,
    group: int | None = None,
) -> tuple[tuple[ScanPlan, ScanPlan], bool]:
    """The forward and adjoint tables of a host layout (``seq_lens``, tokens per sequence) on device ``device_index``
    and whether the adjoint table is priced for ``dhu_tc2`` (``ChunkMeta.bwd_tc``): the planner's tables, the serial
    forward table of ``FWD_A_SERIAL_KEEP``, the adjoint table priced for ``dhu_tc2`` (``TC_PLAN``) and the deeper split
    tables of ``CHAIN_PLAN``; plan pins (and a ``dhu_scan`` pin) keep the planner's tables.  ``group`` is the call's
    value-head group ``HV / H`` (``None``: a group the R form of :func:`split_r_form` does not serve), the one input
    besides the layout that changes a table: on an architecture of ``SPLIT_R_FORM`` a group of three keeps a planner's
    split adjoint table that the R form groups.  Host work only."""
    return _host_plans(
        seq_lens,
        num_v_heads,
        device_index,
        options,
        total_tokens=total_tokens,
        group=group,
    )[:2]


def _host_plans(
    seq_lens,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions | None = None,
    *,
    total_tokens: int | None = None,
    group: int | None = None,
) -> tuple[tuple[ScanPlan, ScanPlan], bool, bool]:
    """:func:`host_plans` and whether the adjoint table is the planner's table kept for the R form
    (:func:`split_r_form`)."""
    options = options or ChainOptions()
    seq_lens = tuple(int(n) for n in seq_lens)
    index = int(device_index)
    if total_tokens is None:
        total_tokens = sum(seq_lens)
    plans = scan_plans(int(total_tokens), len(seq_lens), int(num_v_heads), index, seq_lens,
                       scan_config=options.scan_config, segment_chunks=options.segment_chunks)  # fmt: skip
    bwd_tc = kept = keep_serial = False
    if options.pins == (None, None):
        # the serial forward table of FWD_A_SERIAL_KEEP (fwd_a_route serves it; CHAIN_PLAN deepens no forward table)
        keep = fwd_serial_keep_pricing(
            seq_lens, int(num_v_heads), index, plans[0], total_tokens=total_tokens
        )
        if keep["select"]:
            plans, keep_serial = (keep["serial"], plans[1]), True
    if TC_PLAN and options.pins == (None, None) and options.dhu_scan is None:
        chunks = tuple(-(-int(n) // CHUNK) for n in seq_lens)
        bwd = plans[1]
        # a serial planner table that the two-stream rule groups keeps its form (the R form overlaps its scan with the
        # tail, which the pricing does not credit), with one stream too: both stream counts plan the same tables; so
        # does a split planner table of the R form beside a group of three's cluster tail (SPLIT_R_FORM)
        kept = group is not None and split_r_form(
            chunks, int(num_v_heads), group, index, bwd, options
        )
        grouped = kept or (
            (bwd.segment_len <= 0 or max(chunks) <= bwd.segment_len)
            and two_stream_split(
                len(chunks), int(num_v_heads), _device_props(int(index))[0]
            )
            is not None
        )
        priced = (
            None
            if grouped
            else tc_plan_pricing(chunks, int(num_v_heads), int(index), bwd)
        )
        if priced is not None and priced["select"]:
            plans, bwd_tc = (
                (plans[0], ScanPlan(SDT_CONFIG, priced["segment_len"])),
                True,
            )
        if cake_backend.device_arch(index) in CHAIN_PLAN:
            # deeper split tables priced for fwd_ho / dhu_tc2 (CHAIN_PLAN); a serial table that the two-stream rule
            # groups keeps its form in each direction, as above
            sm_count = _device_props(index)[0]
            stream_split = two_stream_split(len(chunks), int(num_v_heads), sm_count)
            for kind in ("fwd", "bwd"):
                plan = plans[0] if kind == "fwd" else plans[1]
                serial = plan.segment_len <= 0 or max(chunks) <= plan.segment_len
                if (
                    (serial and stream_split is not None)
                    or (kind == "bwd" and kept)
                    or (kind == "fwd" and keep_serial)
                ):
                    continue
                deeper = chain_plan_pricing(kind, chunks, int(num_v_heads), index, plan)
                if not deeper["select"]:
                    continue
                table = ScanPlan(SDT_CONFIG, deeper["segment_len"])
                if kind == "fwd":
                    plans = (table, plans[1])
                else:
                    plans, bwd_tc = (plans[0], table), True
    if (
        cake_backend.device_arch(index) in ADJOINT_SPLIT_ARCHS
        and options.pins == (None, None)
        and (options.dhu_scan is None)
        and _adjoint_form(index, int(num_v_heads), group, options) is None
    ):
        # the one-wave split of the adjoint walk (at the length of _adjoint_split_length) or the serial table, priced
        # at their full cost: never a pre-scan's split table, whose cost follows the gates (a form of
        # cake_plan.ADJOINT_FORMS keeps the planner's tables)
        length = _adjoint_split_length(seq_lens, int(num_v_heads), index, options)
        bwd = plans[1]
        if length is not None:
            plans, bwd_tc, kept = (plans[0], ScanPlan(SDT_CONFIG, length)), False, False
        elif (
            bwd.segment_len > 0
            and max(-(-n // CHUNK) for n in seq_lens) > bwd.segment_len
        ):
            serial_config = (
                bwd.config
                if tuple(bwd.config) in REG_SCAN_CONFIGS
                else REG_SCAN_CONFIGS[0]
            )
            plans, bwd_tc, kept = (plans[0], ScanPlan(serial_config, 0)), False, False
    return plans, bwd_tc, kept


# --------------------------------------------------------------------------- #
# the table and form of a backward whose final state receives a gradient
# --------------------------------------------------------------------------- #
# A backward whose final state receives a gradient runs the pv_tf32 programs where its route has them (the pv_tf32
# section).  Four switches choose that call's walk, table and form: ``PV_VN32_GROUPS``, ``PV_VN32_U_FP32_GROUPS``,
# ``PV_DHT_FORMS`` and ``PV_DHT_KEEP``.  Their values here: a call of a value-head group other than two walks
# ``PV_VTAPE_SCAN`` on the deterministic package's table and form of its layout; a call of a group of two reads vn32
# on a tape that keeps u in FP32 and walks ``PV_VTAPE_SCAN`` on its own table and form on a tape with BF16 u (each
# where the paragraphs below allow); no layout keeps its route.  ``PV_VN32_GROUPS = None``,
# ``PV_VN32_U_FP32_GROUPS = ()`` and ``PV_DHT_FORMS = False`` keep every call on the route of the pv_tf32 section (the
# planner's table, this package's forms, the walk that reads vn32).  :func:`pv_dht_walk` gives the walk of a call
# from its value-head group and its tape's u.
#
# ``PV_VN32_GROUPS``: the value-head groups (HV / H) whose pv_tf32 walk reads vn32, the FP32 rebuild of v_new
# (``None``: every group); a group also in ``PV_VN32_U_FP32_GROUPS`` reads it on a tape with FP32 u only (below).  A
# call of another group on a route with the pv_tf32 walk (the serial tcgen05 scan, or a split pass 2 on it: not the
# one-wave split's forms) walks ``PV_VTAPE_SCAN`` instead, the deterministic package's pv_tf32 walk (its program,
# without programmatic dependent launch), whose e term reads the BF16 v_new of the tape: no vn32 launch or buffer.
#
# ``PV_DHT_FORMS``: such a call (a group outside ``PV_VN32_GROUPS``) on a host-built table also takes the deterministic
# package's adjoint table and form of its layout (:func:`_dht_form`): the table of :func:`dht_plans` (the planner's,
# the serial-scan rule's adjoint plan, the table priced for dhu_tc2 with the pre-scan price of ``TC_PLAN_PRESCAN`` and
# its one-round admission, the deeper tables of ``CHAIN_PLAN``, and the forms the two-stream rule keeps; a layout
# of ``DHT_WARMUP_FORMS`` takes the warm-up price there, where this package leaves the deterministic package's table),
# its serial tcgen05 scan or its split pass 2 on the tcgen05 scan after the segment maps of :func:`split_map_stage`
# (or the fused pre-scan where that rule keeps it) and the stitch; this package's two-stream groups of that table
# (:func:`sequence_groups`, the one-round groups of ``ONE_ROUND_TAIL_DEVICES`` too), the vtape walk and this package's
# tails.  Plan pins and a ``dhu_scan`` pin act on that table as they act in the deterministic package.  A layout
# whose table there would not run the tcgen05 walk (a register scan, or a split the pv_tf32 split route cannot take,
# :func:`_pv_tf32_split_route`) keeps its route with the vtape walk, and so does a device-built table (both packages
# plan it alike).  The table is built at the first such call of a layout (:func:`_dht_meta`): the forward and every
# call without the gradient keep their tables and their host time.  A recorded backward plan never holds these calls
# (a call with a final-state gradient records none), so :func:`_dht_form` is outside the search of :func:`_plan_globals`.
# :func:`_pv_dht_form` asks for that table and form for the walk ``"vtape_form"`` (:func:`pv_dht_walk`) alone.
#
# ``PV_DHT_KEEP``: the layouts (:func:`pv_dht_key`) that keep their route, with the vtape walk, under ``PV_DHT_FORMS``.
#
# ``PV_VN32_U_FP32_GROUPS``: the groups of ``PV_VN32_GROUPS`` whose walk reads vn32 only on a tape that keeps u in FP32
# (the tape entry ``u_fp32``: the forward on the WY stage's A, ``fwd_ho_a``, and the split forward on that A).  A call
# of such a group on a tape whose u the forward rounded to BF16 (the prep forward, the split forward on the WY stage's
# w / u) walks ``PV_VTAPE_SCAN`` on its own route: the table this package plans for it, this package's forms and its
# pv_tf32 tail (``tail_g2_f32x_pv_tf32`` for a group of two); ``PV_DHT_FORMS`` and ``PV_DHT_KEEP`` do not act on it.
# Its calls on a tape with FP32 u keep the walk that reads vn32.  The evidence: a pv_tf32 walk without vn32 (its e term
# on the tape's BF16 v_new, as in ``PV_VTAPE_SCAN``) missed dg's BF16 naive tier at a group of two on the serial A form,
# whose tape keeps u in FP32, and met it on GB300 on the five calls of a group of two on BF16-u tapes judged against
# it.  ``PV_VTAPE_SCAN`` is another program (the deterministic package's walk): its own verdicts come from the tier
# tests.  ``()``: every group of ``PV_VN32_GROUPS`` reads vn32 on every tape.
#
# ``TAIL_WS_ZERO`` (the package tail's workspace, :class:`Workspaces`) is a fifth switch beside them; it chooses no
# walk, table or form.  It acts on every call that runs the package tail, with or without a final-state gradient: the
# slots are zeroed (``True``) or take no fill (``False``, its value here), and every output keeps its bits either way.
PV_VN32_GROUPS: tuple[int, ...] | None = (2,)
PV_VN32_U_FP32_GROUPS: tuple[int, ...] = (2,)
PV_VTAPE_SCAN = "dhu_tc2_dvl32_pv_tf32_vtape"
PV_DHT_FORMS: bool = True
PV_DHT_KEEP: frozenset[tuple] = frozenset()
# The segment maps of a split pass 2 on dhu_tc2_dvl32 (the deterministic package's rule and switches): a split plan of a
# value-head group of three whose pass 2 runs on ``dhu_tc2_dvl32`` forms the segment maps the stitch composes with
# ``ADJOINT_MAP_STAGE`` on the architectures of ``ADJOINT_MAP_ARCHS`` instead of the fused pre-scan: one CTA per
# (entry, value head) over the table's ``summary`` entries (every segment but each sequence's first, mode
# ``SPLIT_WARM``), each walking two states in one pass with the tcgen05 scan and storing the segment's map ``[B | M]``
# into ``seg_state`` with the pre-scan's warm-up threshold (where the running sum of a segment's log2 chunk decays from
# its start falls below the threshold before its last chunk, the map keeps the chunks up to there, ``B`` alone, and
# ``seg_flag`` is 0; elsewhere the whole segment and 1).  ``ADJOINT_MAP_SPLIT_STAGE`` forms the same maps on two CTAs
# per (entry, value head) (grid z 2: the same bits) on the architectures of ``ADJOINT_MAP_SPLIT_ARCHS`` where that grid
# fits one wave of the SMs, and on those of ``ADJOINT_MAP_ONE_WAVE_PRESCAN_ARCHS`` such a grid keeps the fused pre-scan
# (:func:`split_map_launch`).  The maps add the FP32 ``dv_local`` values where the pre-scan rounds its tiles to BF16.
ADJOINT_MAP_ARCHS: tuple[str, ...] = ("sm_100a", "sm_103a", "sm_107a")
ADJOINT_MAP_STAGE = "dhu_tc2_dvl32_gm"
ADJOINT_MAP_SPLIT_ARCHS: tuple[str, ...] = ("sm_100a", "sm_103a", "sm_107a")
ADJOINT_MAP_SPLIT_STAGE = "dhu_tc2_dvl32_gm2"
ADJOINT_MAP_ONE_WAVE_PRESCAN_ARCHS: tuple[str, ...] = ("sm_107a",)
# The serial-scan rule of that table: on a host-built table of a value-head group of two without plan pins, a split
# adjoint plan becomes serial when the serial dhu_tc2 scan prices at most the split plan as it runs (the pre-scan, the
# stitch and pass 2, :func:`serial_scan_pricing`) and the serial plan's own rule (:func:`dhu_tc_pricing`) runs it on
# dhu_tc2; on the architectures of ``SERIAL_SCAN_ARCHS``.
SERIAL_SCAN_ARCHS: tuple[str, ...] = ("sm_107a",)
# the cached tables of :func:`_dht_meta`, least recently used first out
_DHT_META: dict = {}
_DHT_META_LIMIT = 256


def pv_dht_key(
    arch: str, sm_count: int, num_heads: int, num_v_heads: int, seq_lens
) -> tuple:
    """The key of a layout in ``PV_DHT_KEEP``: ``(arch, SMs, H, HV, sequences, the most chunks of a sequence, chunks)``,
    host facts of a host-built table."""
    chunks = [-(-int(n) // CHUNK) for n in seq_lens]
    return (arch, int(sm_count), int(num_heads), int(num_v_heads), len(chunks), max(chunks, default=0),
            sum(chunks))  # fmt: skip


def pv_dht_walk(group: int, u_fp32: bool) -> str | None:
    """The walk of a backward whose final state receives a gradient, on a route with the pv_tf32 walk, of value-head
    group ``group`` (HV / H) on a tape whose u is FP32 (``u_fp32``, the tape entry) or BF16: ``None`` for the walk that
    reads vn32; ``"vtape_form"`` for ``PV_VTAPE_SCAN`` with, under ``PV_DHT_FORMS``, the table and form of
    :func:`_dht_form` (a group outside ``PV_VN32_GROUPS``); ``"vtape"`` for ``PV_VTAPE_SCAN`` on the call's own table
    and form (a group of ``PV_VN32_U_FP32_GROUPS`` on a BF16-u tape).  Host facts only."""
    if PV_VN32_GROUPS is not None and group not in PV_VN32_GROUPS:
        return "vtape_form"
    if group in PV_VN32_U_FP32_GROUPS and not u_fp32:
        return "vtape"
    return None


def split_map_launch(
    arch: str, num_summary: int, num_v_heads: int, sm_count: int
) -> tuple[str, int] | None:
    """The stage and grid z of the segment maps that :func:`split_map_stage` names ``ADJOINT_MAP_STAGE``, over
    ``num_summary`` entries of ``num_v_heads`` value heads on ``sm_count`` SMs.  Where ``2 x num_summary x
    num_v_heads`` CTAs fit one wave (one CTA per SM): None (no map launch: the fused pre-scan forms the maps) on an
    architecture of ``ADJOINT_MAP_ONE_WAVE_PRESCAN_ARCHS``, else ``(ADJOINT_MAP_SPLIT_STAGE, 2)`` on one of
    ``ADJOINT_MAP_SPLIT_ARCHS`` whose registry delivers it; every other grid ``(ADJOINT_MAP_STAGE, 1)``.  Host facts
    only."""
    most, one_wave = _split_map_entries(
        ADJOINT_MAP_SPLIT_ARCHS,
        ADJOINT_MAP_ONE_WAVE_PRESCAN_ARCHS,
        arch,
        num_v_heads,
        sm_count,
    )
    if num_summary <= most:
        return one_wave
    return ADJOINT_MAP_STAGE, 1


@cache
def _split_map_entries(
    split_archs: tuple[str, ...],
    prescan_archs: tuple[str, ...],
    arch: str,
    num_v_heads: int,
    sm_count: int,
) -> tuple[int, tuple[str, int] | None]:
    """The most map entries whose two-CTA grid (``2 x entries x num_v_heads`` CTAs) fits one wave of ``sm_count`` SMs
    and :func:`split_map_launch`'s answer there: None where ``prescan_archs`` names ``arch``, else
    ``(ADJOINT_MAP_SPLIT_STAGE, 2)`` where ``split_archs`` names ``arch`` and its registry delivers the stage; else
    ``(-1, None)`` (every grid keeps ``ADJOINT_MAP_STAGE``).  ``split_archs`` and ``prescan_archs`` are the
    switches' values."""
    most = int(sm_count) // (2 * int(num_v_heads))
    if arch in prescan_archs:
        return most, None
    if arch in split_archs and _available(ADJOINT_MAP_SPLIT_STAGE, arch):
        return most, (ADJOINT_MAP_SPLIT_STAGE, 2)
    return -1, None


def split_map_stage(arch: str, num_heads: int, num_v_heads: int) -> str:
    """The stage that forms the segment maps of a split plan whose pass 2 runs on the tcgen05 scan:
    ``ADJOINT_MAP_STAGE`` for a value-head group of three whose scan is ``dhu_tc2_dvl32`` (:func:`dhu_tc2_stage`) on an
    architecture of ``ADJOINT_MAP_ARCHS`` whose registry delivers it, else the fused pre-scan ``SDT_PRESCAN``."""
    if (
        num_v_heads == 3 * num_heads
        and arch in ADJOINT_MAP_ARCHS
        and dhu_tc2_stage(arch) == "dhu_tc2_dvl32"
        and _available(ADJOINT_MAP_STAGE, arch)
    ):
        return ADJOINT_MAP_STAGE
    return SDT_PRESCAN


@lru_cache(maxsize=1024)
def _split_map_call(
    map_archs: tuple[str, ...],
    dvl32_archs: tuple[str, ...],
    split_archs: tuple[str, ...],
    prescan_archs: tuple[str, ...],
    arch: str,
    num_heads: int,
    num_v_heads: int,
    num_summary: int,
    sm_count: int,
) -> tuple[str, int] | None:
    """The map launch of a backward whose split pass 2 runs on the tcgen05 scan over a table of ``num_summary`` map
    entries: :func:`split_map_launch` where :func:`split_map_stage` names ``ADJOINT_MAP_STAGE``, else None (the fused
    pre-scan forms the maps).  ``map_archs``, ``dvl32_archs``, ``split_archs`` and ``prescan_archs`` are the values of
    the switches those rules read (``ADJOINT_MAP_ARCHS``, ``DVL32_ARCHS``, ``ADJOINT_MAP_SPLIT_ARCHS``,
    ``ADJOINT_MAP_ONE_WAVE_PRESCAN_ARCHS``), so the answer is decided once per (switches, architecture, heads, entries,
    SMs)."""
    if split_map_stage(arch, num_heads, num_v_heads) != ADJOINT_MAP_STAGE:
        return None
    return split_map_launch(arch, num_summary, num_v_heads, sm_count)


def serial_scan_pricing(
    chunks, plan: ScanPlan, num_v_heads: int, device_index: int
) -> dict:
    """The serial-scan rule's two sides for the split adjoint ``plan`` of a host layout of ``chunks`` (chunks per
    sequence); ``select`` is the answer.  T_ser = :func:`dhu_tc_pricing`'s ``T_tc``; T_cur = the split plan's pre-scan
    and stitch in planner units (:func:`_best_split`'s terms) x t_unit plus the dhu_tc2 pass 2's ``T_tc2`` where
    :func:`sdt_pricing` selects it, else the plan's planner units x t_unit + tiles x c_dvl / SMs."""
    arch = cake_backend.device_arch(int(device_index))
    sm_count, _smem, _major = _device_props(device_index)
    cfg = cast("tuple[int, int]", tuple(plan.config))
    seg_len = int(plan.segment_len)
    rec: dict[str, Any] = {
        "arch": arch,
        "config": list(cfg),
        "segment_len": seg_len,
        "select": False,
    }
    found = _dhu_tc_constants(arch)
    if found is None or arch not in SERIAL_SCAN_ARCHS or seg_len <= 0:
        rec["missing_constants"] = True
        return rec
    const = dict(found)
    vb, ks = cfg
    splits = tuple(max(1, -(-int(c) // seg_len)) for c in chunks)
    per_segment = int(num_v_heads) * (HEAD_DIM // vb)
    residency = _scan_residency("dhu", vb, ks, device_index)
    scan = SCAN_STEP_FACTOR[cfg] * _scan_makespan(
        chunks, splits, per_segment, sm_count, residency
    )
    pre = (
        PRESCAN_WARMUP_CHUNKS
        * PRESCAN_STEP_FACTOR
        * SCAN_STEP_FACTOR[cfg]
        * _wave_factor(sum(k - 1 for k in splits) * per_segment, sm_count, residency)
    )
    stitch = STITCH_FIXED_CHUNKS + STITCH_COPY_CHUNKS * (max(splits) - 1)
    pass2 = (
        sdt_pricing(chunks, seg_len, num_v_heads, device_index)
        if cfg == SDT_CONFIG
        and _available("dhu_tc2", arch)
        and _available(SDT_PRESCAN, arch)
        else {"select": False}
    )
    sdt = bool(pass2["select"])
    if sdt:
        t_cur = (pre + stitch) * const["t_unit"] + pass2["T_tc2"]
    else:
        t_dvl = sum(chunks) * int(num_v_heads) * const["c_dvl"] / sm_count
        t_cur = (scan + pre + stitch) * const["t_unit"] + t_dvl
    serial = dhu_tc_pricing(chunks, num_v_heads, device_index)
    rec.update(segments=sum(splits), pass2_tc=sdt, T_cur=t_cur, T_ser=serial["T_tc"],
               serial_tc=bool(serial["select"]))  # fmt: skip
    rec["select"] = rec["serial_tc"] and serial["T_tc"] <= t_cur
    return rec


def _serial_adjoint_plan(
    seq_lens: tuple[int, ...],
    plans: tuple[ScanPlan, ScanPlan],
    num_heads: int | None,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions,
) -> tuple[ScanPlan, ScanPlan]:
    """``plans`` with the adjoint plan made serial where the serial-scan rule selects it (see above): a value-head
    group of two, no ``scan_config`` / ``segment_chunks`` / ``dhu_scan`` pin, a split adjoint plan."""
    bwd = plans[1]
    if (
        num_heads is None
        or int(num_v_heads) != 2 * int(num_heads)
        or options.scan_config is not None
        or options.segment_chunks is not None
        or options.dhu_scan is not None
        or bwd.segment_len <= 0
    ):
        return plans
    chunks = tuple(-(-int(x) // CHUNK) for x in seq_lens)
    if sum(max(1, -(-c // bwd.segment_len)) for c in chunks) <= len(chunks):
        return plans
    if not serial_scan_pricing(chunks, bwd, int(num_v_heads), device_index)["select"]:
        return plans
    return plans[0], ScanPlan(bwd.config, 0)


def _two_stream_kept(
    chunks,
    plan: ScanPlan,
    num_heads: int | None,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions,
) -> bool:
    """Whether the adjoint table ``plan`` of a host layout of ``chunks`` (chunks per sequence) keeps its form because
    its scan runs as two groups beside the fused tail, an overlap the pricing does not credit: a serial table that
    :func:`two_stream_split` groups, or a split ``SDT_CONFIG`` table of a value-head group of three beside ``tail_g3``
    (no ``finalize`` pin) whose pass 2 the ``sdt_pricing`` rule runs on ``dhu_tc2`` and whose segments
    :func:`two_stream_split` groups (the deterministic package's rule)."""
    index = int(device_index)
    sm_count = _device_props(index)[0]
    seg_len = int(plan.segment_len)
    if seg_len <= 0 or max(chunks) <= seg_len:
        return two_stream_split(len(chunks), int(num_v_heads), sm_count) is not None
    arch = cake_backend.device_arch(index)
    if num_heads is None or int(num_v_heads) != 3 * int(num_heads):
        return False
    if options.finalize is not None or not _available("tail_g3", arch):
        return False
    if tuple(plan.config) != SDT_CONFIG:
        return False
    if not (_available("dhu_tc2", arch) and _available(SDT_PRESCAN, arch)):
        return False
    segments = sum(max(1, -(-int(n) // seg_len)) for n in chunks)
    if two_stream_split(segments, int(num_v_heads), sm_count) is None:
        return False
    return bool(sdt_pricing(tuple(chunks), seg_len, int(num_v_heads), index)["select"])


def _priced_plans(
    seq_lens: tuple[int, ...],
    plans: tuple[ScanPlan, ScanPlan],
    num_heads: int | None,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions,
) -> tuple[tuple[ScanPlan, ScanPlan], bool]:
    """``plans`` with the adjoint table priced for ``dhu_tc2`` (``TC_PLAN``, with ``TC_PLAN_PRESCAN``, or the warm-up
    price for a layout of ``DHT_WARMUP_FORMS``) and the deeper split tables of ``CHAIN_PLAN``, and whether the
    adjoint table runs on ``dhu_tc2`` for that pricing (``ChunkMeta.bwd_tc``); plan pins (and a ``dhu_scan`` pin) keep
    the planner's tables; a table kept by :func:`_two_stream_kept` keeps its form."""
    if not TC_PLAN or options.pins != (None, None) or options.dhu_scan is not None:
        return plans, False
    index = int(device_index)
    chunks = tuple(-(-int(n) // CHUNK) for n in seq_lens)
    bwd_tc = False
    kept = _two_stream_kept(chunks, plans[1], num_heads, num_v_heads, index, options)
    if not kept:
        arch, sms = cake_backend.device_arch(index), int(_device_props(index)[0])
        warmup = (arch, sms, num_heads, int(num_v_heads), chunks) in DHT_WARMUP_FORMS
        priced = tc_plan_pricing(
            chunks, int(num_v_heads), index, plans[1], dht=True, warmup=warmup
        )
        if priced["select"]:
            plans, bwd_tc = (
                (plans[0], ScanPlan(SDT_CONFIG, priced["segment_len"])),
                True,
            )
    if cake_backend.device_arch(index) in CHAIN_PLAN:
        stream_split = two_stream_split(
            len(chunks), int(num_v_heads), _device_props(index)[0]
        )
        for kind in ("fwd", "bwd"):
            plan = plans[0] if kind == "fwd" else plans[1]
            serial = plan.segment_len <= 0 or max(chunks) <= plan.segment_len
            if (serial and stream_split is not None) or (kind == "bwd" and kept):
                continue
            deeper = chain_plan_pricing(kind, chunks, int(num_v_heads), index, plan)
            if not deeper["select"]:
                continue
            table = ScanPlan(SDT_CONFIG, deeper["segment_len"])
            if kind == "fwd":
                plans = (table, plans[1])
            else:
                plans, bwd_tc = (plans[0], table), True
    return plans, bwd_tc


def dht_plans(
    seq_lens,
    num_heads: int | None,
    num_v_heads: int,
    device_index: int,
    options: ChainOptions | None = None,
    *,
    total_tokens: int | None = None,
) -> tuple[tuple[ScanPlan, ScanPlan], bool]:
    """The tables of a host layout (``seq_lens``, tokens per sequence) on device ``device_index`` for a backward whose
    final state receives a gradient under ``PV_DHT_FORMS``, and whether the adjoint table runs on ``dhu_tc2`` for its
    pricing: the planner's tables, the serial-scan rule's adjoint plan (``num_heads``, the key heads; ``None``: no
    value-head group), then the tables priced for the tcgen05 chains (:func:`_priced_plans`); plan pins (and a
    ``dhu_scan`` pin) keep the planner's tables.  The adjoint table is the deterministic package's for the layout,
    except on a layout of ``DHT_WARMUP_FORMS``, priced with this package's warm-up price (its forward table is not
    read).  Host work only."""
    options = options or ChainOptions()
    seq_lens = tuple(int(n) for n in seq_lens)
    index = int(device_index)
    if total_tokens is None:
        total_tokens = sum(seq_lens)
    plans = scan_plans(int(total_tokens), len(seq_lens), int(num_v_heads), index, seq_lens,
                       scan_config=options.scan_config, segment_chunks=options.segment_chunks)  # fmt: skip
    plans = _serial_adjoint_plan(
        seq_lens, plans, num_heads, int(num_v_heads), index, options
    )
    return _priced_plans(seq_lens, plans, num_heads, int(num_v_heads), index, options)


def _dht_meta(
    meta: ChunkMeta, num_heads: int, num_v_heads: int, index: int, options: ChainOptions
) -> ChunkMeta:
    """The tables of ``meta``'s host-built layout for a backward whose final state receives a gradient under
    ``PV_DHT_FORMS``: the adjoint table of :func:`dht_plans` with its map entries (``summary``), its ``bwd_tc`` and,
    with ``streams=2``, this package's two-stream groups of that table (:func:`sequence_groups`); the chunk tables and
    the sequence order are ``meta``'s.  ``meta`` itself for a device-built table.  Cached per layout and switches
    (outside a CUDA graph capture, with ``host_cache``); a hit is made safe to read (:func:`_use_tables`)."""
    if meta.seq_lens is None:
        return meta
    index = int(index)
    key = (meta.seq_lens, int(num_heads), int(num_v_heads), index, options, TC_PLAN, tuple(sorted(CHAIN_PLAN)),
           SERIAL_SCAN_ARCHS, tuple(sorted(TC_PLAN_PRESCAN.items())), DHT_WARMUP_FORMS,
           SPLIT_R_FORM, tuple(sorted(ONE_ROUND_TAIL_DEVICES.items())))  # fmt: skip
    if options.host_cache:
        found = _DHT_META.pop(key, None)
        if found is not None:
            _DHT_META[key] = found
            _use_tables(found, index)
            return found
    plans, bwd_tc = dht_plans(meta.seq_lens, num_heads, num_v_heads, index, options)
    dmeta = _host_chunk_meta(meta.seq_lens, plans, index, options.lpt, summary=True)
    if dmeta.num_chunks != meta.num_chunks or dmeta.order != meta.order:
        return meta  # never: both tables list the layout's chunks in one order
    arch = cake_backend.device_arch(index)
    group = int(num_v_heads) // int(num_heads)
    bwd_groups = None
    if options.streams == 2:
        sm_count = _device_props(index)[0]
        _fwd_groups, bwd_groups = sequence_groups(
            dmeta,
            int(num_v_heads),
            sm_count,
            split_adjoint=_split_r_groups(arch, group, options),
            one_round=ONE_ROUND_TAIL_DEVICES.get((arch, int(sm_count))),
        )
    dmeta = replace(dmeta, bwd_tc=bool(bwd_tc), fwd_groups=None, bwd_groups=bwd_groups)
    if options.host_cache and not _capturing(index):
        if len(_DHT_META) >= _DHT_META_LIMIT:
            _DHT_META.pop(next(iter(_DHT_META)), None)
        _DHT_META[key] = dmeta
    return dmeta


def _dht_form(
    meta: ChunkMeta,
    num_heads: int,
    num_v_heads: int,
    index: int,
    options: ChainOptions,
    arch: str,
):
    """``(tables, serial, use_tc, split_tc, map_launch)`` of the deterministic package's table and form for a backward
    whose final state receives a gradient under ``PV_DHT_FORMS`` (:func:`_dht_meta`; ``map_launch``: the stage and
    grid z of its segment maps, :func:`_split_map_call`, None for the fused pre-scan or a serial table), or None where
    the call keeps its route: a device-built table, a layout of ``PV_DHT_KEEP``, a table whose form there would not run
    the tcgen05 walk."""
    if meta.seq_lens is None:
        return None
    sm_count = _device_props(int(index))[0]
    if pv_dht_key(arch, sm_count, num_heads, num_v_heads, meta.seq_lens) in PV_DHT_KEEP:
        return None
    dmeta = _dht_meta(meta, num_heads, num_v_heads, index, options)
    if dmeta is meta:
        return None
    segs = dmeta.bwd_segments
    serial = not (segs.segment_len > 0 and segs.num_segments > dmeta.num_seqs)
    use_tc = serial and (
        dmeta.bwd_tc or _dhu_tc_selected(dmeta, num_v_heads, index, options)
    )
    split_tc = (
        not serial
        and (
            dmeta.bwd_tc
            or _sdt_selected(dmeta, segs, num_v_heads, index, options, arch)
        )
        and _pv_tf32_split_route(arch, segs)
    )
    if not (use_tc or split_tc):
        return None
    map_launch = (
        _split_map_call(ADJOINT_MAP_ARCHS, DVL32_ARCHS, ADJOINT_MAP_SPLIT_ARCHS, ADJOINT_MAP_ONE_WAVE_PRESCAN_ARCHS,
                        arch, num_heads, num_v_heads, segs.num_summary, sm_count)
        if split_tc and segs.summary is not None
        else None
    )  # fmt: skip
    return dmeta, serial, use_tc, split_tc, map_launch


def _pv_dht_form(
    walk: str | None,
    meta: ChunkMeta,
    num_heads: int,
    num_v_heads: int,
    index: int,
    options: ChainOptions,
    arch: str,
):
    """The table and form that a vtape call of walk ``walk`` (:func:`pv_dht_walk`) takes: :func:`_dht_form` for the
    walk ``"vtape_form"`` under ``PV_DHT_FORMS``; None (the call's own table and form) for every other walk, the walk
    ``"vtape"`` of a group of ``PV_VN32_U_FP32_GROUPS`` on a BF16-u tape among them, and with ``PV_DHT_FORMS`` off."""
    if walk != "vtape_form" or not PV_DHT_FORMS:
        return None
    return _dht_form(meta, num_heads, num_v_heads, index, options, arch)


def _chunk_meta(
    cu_seqlens,
    cu_seqlens_cpu,
    batch,
    seq_len,
    index: int,
    num_v_heads,
    options: ChainOptions,
    group: int | None = None,
) -> ChunkMeta:
    """The chunk and segment tables of one call on device ``index`` (``group``: its value-head group ``HV / H``): a
    ``host_cache`` hit on the layout's key, else planned (the layout's sequence lengths are derived only then)."""
    total_tokens = int(batch) * int(seq_len)
    if cu_seqlens is None:
        layout: tuple[Any, ...] = ("equal", int(batch), int(seq_len))
    elif batch != 1:
        raise ValueError("cu_seqlens requires a leading batch dimension of 1")
    elif cu_seqlens_cpu is None:
        num_seqs = int(cu_seqlens.numel()) - 1
        return build_chunk_meta_from_cu_seqlens(
            cu_seqlens,
            total_tokens,
            scan_plans=scan_plans(total_tokens, num_seqs, int(num_v_heads), int(index),
                                  scan_config=options.scan_config, segment_chunks=options.segment_chunks),
        )  # fmt: skip
    else:
        layout = _host_offsets(cu_seqlens_cpu)
    key = (
        layout,
        int(num_v_heads),
        int(index),
        total_tokens,
        options.pins,
        options.dhu_scan,
        options.lpt,
        options.streams,
        TC_PLAN,
        tuple(sorted(CHAIN_PLAN)),
        FWD_HO_VH2_ARCHS,
        FWD_HO_VH2_STEP,
        group,
        options.tail,
        SPLIT_R_FORM,
        tuple(sorted(ADJOINT_SPLIT_ARCHS)),
        tuple(sorted(ONE_WAVE_SPLIT_ARCHS)),
        id(cake_plan.ADJOINT_FORMS),
        FWD_SPLIT_ARCHS,
        tuple(sorted(cake_plan.FORWARD_SPLIT_MIN_PIECE.items())),
        tuple(sorted(cake_plan.FORWARD_SPLIT_GRAPH_MIN_PIECE.items())),
        tuple(sorted(FWD_A_SERIAL_KEEP.items())),
        tuple(sorted(M_SHARE_ARCHS)),
        id(cake_plan.M_SHARE_COSTS),
        cake_plan.M_SHARE_MIN_SAVING,
        M_SHARE_ONE_LAUNCH,
        tuple(sorted(ONE_ROUND_TAIL_DEVICES.items())),
        ONE_WAVE_TABLE_DEVICES,
    )
    if options.host_cache:
        meta = _META_FRONT.get(key)
        if meta is not None:
            if meta.written_on != 0 or _raw_stream(int(index)):
                _use_tables(meta, int(index))
            return meta
    if cu_seqlens is None:
        seq_lens = (int(seq_len),) * int(batch)
    else:
        # a layout reaches the table cache only after this check, so a cache hit is a checked layout
        _check_offsets(layout, total_tokens)
        seq_lens = tuple(b - a for a, b in zip(layout[:-1], layout[1:], strict=True))
    plans, bwd_tc, _kept = _host_plans(seq_lens, int(num_v_heads), int(index), options, total_tokens=total_tokens,
                                       group=group)  # fmt: skip
    meta = _host_chunk_meta(seq_lens, plans, int(index), options.lpt)
    if bwd_tc:
        meta = replace(meta, bwd_tc=True)
    split_len = _adjoint_split_length(
        seq_lens, int(num_v_heads), int(index), options, group
    )
    if split_len is not None and int(plans[1].segment_len) == split_len:
        # wave 1 on one stream where the pricing says so or where the caller keeps every launch on its stream
        arch = cake_backend.device_arch(int(index))
        one_stream = options.streams == 1 or bool(
            _adjoint_split_priced(seq_lens, num_v_heads, index, arch)["one_stream"]
        )
        # the one-wave route needs the stitch, which writes the last pieces' end adjoints too
        wave_sms = (
            _device_props(int(index))[0]
            if arch in ONE_WAVE_SPLIT_ARCHS and _adjoint_chain_stage(arch) == "stitch"
            else 0
        )
        meta = replace(
            meta,
            bwd_split=_host_adjoint_split(
                seq_lens,
                split_len,
                int(num_v_heads),
                int(index),
                options.lpt,
                one_stream,
                wave_sms,
            ),
        )
    fwd_split = _host_forward_split(meta, int(num_v_heads), int(index), options)
    if fwd_split is not None:
        meta = replace(meta, fwd_split=fwd_split)
        if _m_share_planned(meta, int(num_v_heads), int(index)):
            meta = replace(meta, m_share=True)
    else:
        fwd_split_graph = _host_forward_split(
            meta, int(num_v_heads), int(index), options, capturing=True
        )
        if fwd_split_graph is not None:
            meta = replace(meta, fwd_split_graph=fwd_split_graph)
    if options.streams == 2:
        split_adjoint = _split_r_groups(
            cake_backend.device_arch(int(index)), group, options
        )
        sm_count = _device_props(int(index))[0]
        fwd_groups, bwd_groups = sequence_groups(
            meta,
            int(num_v_heads),
            sm_count,
            split_adjoint=split_adjoint,
            one_round=ONE_ROUND_TAIL_DEVICES.get(
                (cake_backend.device_arch(int(index)), int(sm_count))
            ),
        )
        if meta.bwd_split is not None:
            bwd_groups = None  # the split's two waves fill the device; the tail runs as one launch after them
        if fwd_groups is not None or bwd_groups is not None:
            meta = replace(meta, fwd_groups=fwd_groups, bwd_groups=bwd_groups)
    # a table built inside a CUDA graph capture (see "cached device tables") is not kept
    if options.host_cache and not _capturing(int(index)):
        meta = replace(meta, written_on=_written_on(meta))
        if len(_META_FRONT) >= _META_FRONT_LIMIT:
            del _META_FRONT[next(iter(_META_FRONT))]
        _META_FRONT[key] = meta
    return meta


def _function_forward(ctx, q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu,
                      use_qk_l2norm_in_kernel, options):  # fmt: skip
    """The forward of :class:`CakeGDNNondetFunction` and :class:`CakeGDNNondetPackedFunction` over q / k / v (the
    inputs, or the head views of the packed row): the chain, the saved tape and ``ctx``'s fields.  A call with the
    forward's plan of its key replays it (:func:`_replay_forward`); any other runs the general path, which records the
    plan of the key when the call has one (a layout of the host table cache with ``host_cache``, outside a CUDA graph
    capture: a plan's launches read the pooled workspaces of its stream, and a capture takes its own)."""
    batch, seq_len, num_heads, key_dim = q.shape
    num_v_heads = v.shape[2]
    index = _tensor_index(q)
    arch = cake_backend.device_arch(index)
    meta = _chunk_meta(cu_seqlens, cu_seqlens_cpu, batch, seq_len, index, num_v_heads, options,
                       num_v_heads // num_heads)  # fmt: skip
    tape = _forward_tape()
    kept = cake_plan.tape_state(arch, options.save_state)
    # a layout of the host table cache (host-built or equal-length) with host_cache: the forward and the backward plan
    host = options.host_cache and (cu_seqlens is None or cu_seqlens_cpu is not None)
    pins = None if options is _DEFAULT_OPTIONS else options
    # CakeGDNNondetPackedFunction's forward sets row_shape
    packed = getattr(ctx, "row_shape", None) is not None
    plan = recorder = None
    # _capturing(index) inline; a host q runs the general path, which pools nothing and refuses it at the first launch
    # (the key's layouts do not name the device: such a call must not replay a plan of device inputs)
    if (
        FWD_PLAN
        and host
        and q.is_cuda
        and not (_raw_stream(index) and torch.cuda.is_current_stream_capturing())
    ):
        # the forward's plan (:class:`_ForwardPlan`): besides meta's tables and the module globals (ready()), the key
        # holds what the general path's steps follow: the stream, the tape mode (a checkpoint's first pass and its
        # recompute differ), the arguments, the inputs' layouts and which inputs are one object (a call with
        # ``k is q`` records q's slot for both, so a plan of another pattern would read k for q)
        inputs = (q, k, v, g, beta, initial_state)
        alias = (None if len({id(t) for t in inputs}) == len(inputs)
                 else tuple(next(j for j, s in enumerate(inputs) if s is t) for t in inputs))  # fmt: skip
        stream = _stream_key(index)
        fkey = (id(meta), stream, arch, pins, tape, packed, num_heads, num_v_heads, float(scale),
                bool(use_qk_l2norm_in_kernel), bool(output_final_state), _slot_layout(inputs), alias, kept)  # fmt: skip
        plan = _FWD_PLANS.get(fkey)
        if plan is None or (plan.ops is not None and not plan.ready(meta, stream)):
            plan, recorder = None, _FwdRecorder(inputs, index, meta)
        elif plan.ops is None:  # the key's calls keep the general path
            plan = None
    if plan is not None:
        fwd = _replay_forward(plan, inputs)
    else:
        with _NO_WATCH if recorder is None else _watched(recorder):
            fwd = _train_forward(q, k, v, g, beta, meta=meta, arch=arch, scale=scale, initial_state=initial_state,
                                 output_final_state=output_final_state, normalize_qk=use_qk_l2norm_in_kernel,
                                 options=options, tape=tape, ex=_DIRECT if recorder is None else recorder)  # fmt: skip
    # the saved list keeps its arity whatever the tape level keeps (a metadata-equal placeholder stands for the rest
    # of the state, :func:`cake_plan.placeholder`; the forward's own where it made one); the backward reads the kept
    # names from the plan, never a placeholder
    state_tensors = tuple(
        fwd[name]
        if name in kept or _is_placeholder(fwd[name])
        else cake_plan.placeholder(fwd[name].shape, fwd[name].dtype, fwd[name].device)
        for name in cake_plan.STATE_NAMES
    )
    # the M-share segment state (:data:`M_SHARE_ARCHS`) is the saved list's entry before raw k, a placeholder without
    # it: metadata-equal to the segment state where the call plans M-share but keeps no tape (a non-reentrant
    # checkpoint's first pass saves what its recompute saves), else empty.  Whether the backward reads it follows
    # the plan, as the kept state does: a non-reentrant checkpoint's backward runs on the first pass's ctx with the
    # recompute's saved tensors
    m_share = fwd.get("m_share")
    ctx.m_share = fwd.get("m_share_shape") is not None
    if m_share is None:
        m_share = cake_plan.placeholder(
            fwd.get("m_share_shape") or (0,), torch.float32, fwd["qn"].device
        )
    # the pv dv_lo scans read raw k: a forward that outputs the final state and records a backward (PV_TF32 on) saves
    # a reference to it, a placeholder otherwise (the saved list's last entry before the device route's table).
    # Decided by the recording, not by the tape: the backward of a non-reentrant checkpoint reads the context of its
    # first pass (which keeps no tape), and the recompute supplies the k that pass saved
    keep_k = _RECORDS_BACKWARD.get() and bool(output_final_state) and PV_TF32
    ctx.keep_k = keep_k
    # whether the forward kept u in FP32 (fwd_ho_a, the A split): the vn32 rebuild's u, and the walk of a group of
    # PV_VN32_U_FP32_GROUPS (pv_dht_walk)
    ctx.u_fp32 = bool(fwd.get("u_fp32"))
    k_saved = k if keep_k else cake_plan.placeholder(k.shape, k.dtype, k.device)
    ctx.save_for_backward(fwd["qn"], fwd["kn"], fwd["rstd_q"], fwd["rstd_k"], fwd["v"], fwd["g_cs"],
                          fwd["beta32"], fwd["A"], initial_state, *state_tensors, m_share, k_saved)  # fmt: skip
    ctx.meta, ctx.arch, ctx.scale = meta, arch, float(scale)
    ctx.grad_shapes = (g.shape, beta.shape)
    ctx.normalize_qk = bool(use_qk_l2norm_in_kernel)
    ctx.has_initial_state_input = initial_state is not None
    ctx.dtypes = (g.dtype, beta.dtype)
    ctx.options = options
    # the forward tape's tag; the backward reads only a tape of its own
    ctx.mode = fwd["mode"]
    # the forward's route, which a backward that rebuilds the state runs again (:func:`_same_route_rebuild`)
    ctx.forward_route = fwd.get("forward")
    # the backward's plan (:class:`_BackwardPlan`) for a layout of the host table cache with a kept tape: its key,
    # and the plan when one was recorded (the backward checks that it still applies before replaying it).  A forward
    # plan holds the key of its calls (every field of it follows the forward plan's key); whether a call takes the
    # backward's plan stays a decision per call (``BWD_PLAN``)
    ctx.plan = ctx.plan_key = None
    key = None if plan is None else plan.backward_key
    if (
        key is None
        and host
        and options.save_state
        and (BWD_PLAN or recorder is not None)
    ):
        # the head counts too: one ChunkMeta serves every value-head group whose host tables agree (G = 2 and G = 4 of
        # a layout at HV = 4), and a plan's launches and gradients are those of the H it was recorded with
        key = (id(meta), _stream_key(index), arch, pins, num_heads, num_v_heads, ctx.scale, ctx.normalize_qk,
               ctx.grad_shapes, ctx.dtypes, fwd["v"].stride(), initial_state is not None, kept, packed,
               ctx.m_share)  # fmt: skip
    if recorder is not None:
        recorded = recorder.plan(fwd, key)
        # the call's tensors that are not in its result go now, as the general path's go when it returns
        recorder.slots.clear()
        # a refusal of a call that filled a table cache is not kept: the key's next call records again
        if recorded is not None or not recorder.filled:
            if recorded is None:  # the key's calls keep the general path
                recorded = _ForwardPlan(None, 0, recorder.stream, None, None, meta, (), None, (), 0, (), None)  # fmt: skip
            _keep_plan(_FWD_PLANS, _FWD_PLANS_LIMIT, fkey, recorded)
    if BWD_PLAN and key is not None:
        found = _BWD_PLANS.get(key)
        if found is None or found.meta is not meta:
            ctx.plan_key = key
        elif found.ops is not None:
            ctx.plan_key, ctx.plan = key, found
    if cu_seqlens is not None and cu_seqlens_cpu is None and _saved_hooks_active():
        # the device route's tables are one int32 tensor of this call (the ``meta``
        # kernel's output).  Under saved-tensor hooks (non-reentrant checkpointing,
        # offload) it is saved after the tape (``_function_backward`` takes it off
        # and builds the ChunkMeta over it again), so checkpointing drops it with the
        # tape and its replayed forward builds it again; ``ctx`` keeps only the host
        # layout (#7039).  A plain call keeps ``ctx.meta`` (no work in the backward)
        ctx.meta_layout = (meta.num_chunks, meta.num_seqs,
                           tuple((s.num_segments, s.segment_len, s.scan_config)
                                 for s in (meta.fwd_segments, meta.bwd_segments)))  # fmt: skip
        ctx.save_for_backward(*ctx.to_save, meta.chunk_start._base)
        ctx.meta = None
    output = fwd["output"]
    if output.dtype != q.dtype:
        output = output.to(q.dtype)
    final_state = fwd["final_state"] if output_final_state else None
    if output_final_state:
        # autograd passes None for an output that receives no gradient (:func:`_grads_of`), which tells a final state
        # without a gradient apart from a zero one; the zeros autograd would fill in: their shapes, dtypes and device.
        # A call without a final state keeps autograd's zero fill and sets no zero_fill (its backward is 0.2.8's)
        ctx.set_materialize_grads(False)
        ctx.zero_fill = (output.shape, output.dtype, output.device,
                         None if final_state is None else (final_state.shape, final_state.dtype))  # fmt: skip
    return output, final_state


def _saved_hooks_active() -> bool:
    """Whether default saved-tensor hooks pack this call's saved tensors (non-reentrant
    checkpointing, CPU offload): the hook stack ``torch.utils.checkpoint`` itself reads;
    ``True`` when this PyTorch has no such query (the table is then always saved)."""
    top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if top is None:
        return True
    try:
        return top(False) is not None
    except TypeError:  # an older signature without ``ignore_is_tracing``
        return top() is not None


def _grads_of(ctx, do, dht):
    """``(do, dht, final_state_grad)`` of an autograd backward: ``final_state_grad`` is whether autograd gave the final
    state a gradient (the forward turned autograd's zero fill off, so ``dht`` is None for a final state that receives
    none, also when the caller asked for it), and ``do`` / ``dht`` are the gradients with the zeros that autograd
    would fill in for an output without one, the chain's 0.2.8 inputs, path and bits (:data:`PV_TF32` runs the pv_tf32
    programs only with ``final_state_grad``).  A call without a final state (no ``zero_fill``: the forward kept
    autograd's zero fill) has no final-state gradient and takes ``do`` / ``dht`` as autograd gives them."""
    zero_fill = getattr(ctx, "zero_fill", None)
    if zero_fill is None:
        return do, dht, False
    o_shape, o_dtype, device, state = zero_fill
    final_state_grad = dht is not None
    if do is None:
        do = torch.zeros(o_shape, dtype=o_dtype, device=device)
    if dht is None and state is not None:
        dht = torch.zeros(state[0], dtype=state[1], device=device)
    return do, dht, final_state_grad


def _function_backward(ctx, do, dht, grad_qkv=None):
    """The backward of both autograd functions: the gradients of q, k, v, g, beta and the initial state (``grad_qkv``:
    see :func:`cake_gdn_nondet_train_backward`).  A call with the forward's plan replays it (:func:`_replay`); any
    other runs the general path, which records the plan of the forward's key.  A call inside a CUDA graph capture does
    neither: a plan's launches read the pooled workspaces of its stream, and a capture takes its own
    (:func:`_workspaces`)."""
    do, dht, final_state_grad = _grads_of(ctx, do, dht)
    saved = ctx.saved_tensors
    layout = getattr(ctx, "meta_layout", None)
    if layout is not None:
        # the device route: its table is the last saved tensor (see _function_forward)
        saved, table = saved[:-1], saved[-1]
        ctx.meta = _device_meta(table, layout)[0]
    # raw k off the saved list (the plans keep their slots)
    saved, k_saved = saved[:-1], saved[-1]
    ctx.k_raw = k_saved if getattr(ctx, "keep_k", False) else None
    plan, key = ctx.plan, ctx.plan_key
    # _capturing(device) inline, key[1]: the forward's _stream_key (device, stream)
    if (
        key is not None
        and _raw_stream(key[1][0])
        and torch.cuda.is_current_stream_capturing()
    ):
        plan = key = None
    if plan is not None and dht is None:
        # the do the general path reads (contiguous at a 16-byte aligned base) and the plan recorded
        do = _aligned_rows(do)
    if plan is not None and dht is None and plan.ready(saved, do, grad_qkv):
        dq, dk, dv, dg, dbeta, dh0 = _replay(plan, saved, do, grad_qkv)
    else:
        dq, dk, dv, dg, dbeta, dh0 = _general_backward(
            ctx, saved, do, dht, grad_qkv, key, final_state_grad
        )
    if layout is not None:
        ctx.meta = None
    g_dtype, beta_dtype = ctx.dtypes
    if dg.dtype != g_dtype:
        dg = dg.to(g_dtype)
    if dbeta.dtype != beta_dtype:
        dbeta = dbeta.to(beta_dtype)
    return dq, dk, dv, dg, dbeta, (dh0 if ctx.has_initial_state_input else None)


def _general_backward(ctx, saved, do, dht, grad_qkv, key, final_state_grad):
    """The backward chain over the saved tape (:func:`_backward_chain`); records the plan of the forward's ``key``
    when there is one (a call without a final-state gradient).  ``final_state_grad``: see :func:`_grads_of`."""
    (
        qn,
        kn,
        rstd_q,
        rstd_k,
        v_flat,
        g_cs,
        beta32,
        A,
        saved_state,
        *state_tensors,
        m_share,
    ) = saved
    g_shape, beta_shape = ctx.grad_shapes
    tape = {"arch": ctx.arch, "qn": qn, "kn": kn, "rstd_q": rstd_q, "rstd_k": rstd_k, "v": v_flat, "g_cs": g_cs,
            "beta32": beta32, "A": A, "meta": ctx.meta, "scale": ctx.scale, "normalize_qk": ctx.normalize_qk,
            "g_shape": g_shape, "beta_shape": beta_shape, "options": ctx.options, "mode": ctx.mode,
            "final_state_grad": final_state_grad, "forward": getattr(ctx, "forward_route", None)}  # fmt: skip
    kept = cake_plan.tape_state(ctx.arch, ctx.options.save_state)
    tape.update(
        (name, t)
        for name, t in zip(cake_plan.STATE_NAMES, state_tensors, strict=True)
        if name in kept
    )
    # the forward's M-share maps where it kept them (``ctx.m_share``), but not for the backward of a call with BF16 beta
    # whose final state receives a gradient on a kept state (split_a_m_share): that walk reads the adjoint's own maps
    # and leaves the saved segment state unread
    if split_a_m_share(
        ctx.m_share, ctx.dtypes[1], final_state_grad, ctx.options.save_state
    ):
        tape["m_share"] = m_share
    if getattr(ctx, "k_raw", None) is not None:
        tape["k"] = ctx.k_raw
    tape["u_fp32"] = getattr(ctx, "u_fp32", False)
    do = _aligned_rows(do)
    recorder = None
    if key is not None and dht is None:
        recorder = _Recorder((*saved, do), _tensor_index(qn), ctx.meta)
    grads = _backward_chain(
        tape, do, dht, saved_state, ctx.dtypes[1], grad_qkv, recorder or _DIRECT
    )
    if recorder is not None:
        plan = recorder.plan(grad_qkv is not None)
        if plan is None:  # the key's calls keep the general path
            plan = _BackwardPlan(None, 0, recorder.stream, None, None, ctx.meta, False, (), None, None, (), None)  # fmt: skip
        _keep_plan(_BWD_PLANS, _BWD_PLANS_LIMIT, key, plan)
    return (
        grads["dq"],
        grads["dk"],
        grads["dv"],
        grads["dg"],
        grads["dbeta"],
        grads["dinitial_state"],
    )


class CakeGDNNondetFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu,
                use_qk_l2norm_in_kernel, options):  # fmt: skip
        return _function_forward(ctx, q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens,
                                 cu_seqlens_cpu, use_qk_l2norm_in_kernel, options)  # fmt: skip

    @staticmethod
    def backward(ctx, do, dht):
        dq, dk, dv, dg, dbeta, dh0 = _function_backward(ctx, do, dht)
        return dq, dk, dv, dg, dbeta, None, dh0, None, None, None, None, None


# --------------------------------------------------------------------------- #
# q / k / v as the head views of one packed row: one autograd input, one packed gradient row
# --------------------------------------------------------------------------- #
# The customer layout: one BF16 row [..., T, (2 H + HV) x 128] per token, q / k / v its head views
# (``row.split((H * 128, H * 128, HV * 128), -1)``, each viewed as [B, T, heads, 128]).  Run on the views, autograd
# would return dq / dk / dv as three tensors and the split's backward would copy them into a new row gradient.  With
# the packed row as the one input instead, the backward allocates the row gradient and the cluster tails write dq /
# dk / dv straight into its head views through their token-row strides: no concatenation.  The views are recognized
# from their metadata alone (:func:`_packed_row`); any other layout takes :class:`CakeGDNNondetFunction`, as does a
# call whose tail is not a cluster tail of ``F32X_TAILS`` or that records no gradient for the row.
PACKED_ROW = True


def _packed_row(q, k, v) -> torch.Tensor | None:
    """The packed row whose head views ``q``, ``k`` and ``v`` are, or ``None``: their common base, a contiguous BF16
    tensor of ``B x T`` rows of ``(2 H + HV) x 128`` elements that requires grad, q / k / v at its row offsets 0,
    ``H x 128`` and ``2 H x 128`` with its row stride, head stride 128 and unit channel stride, each requiring grad
    through a view of it.  Every call with grad asks it, so it reads each tensor's shape, strides and offset once
    (tuples compared whole; the strides of size-one axes, which any value may take, only when the whole compare
    fails), after :func:`_check_inputs`, whose shape checks (q ``[B, T, H, 128]``, k of q's shape, v ``[B, T, HV,
    128]``) it does not repeat."""
    base = q._base
    if base is None or k._base is not base or v._base is not base:
        return None
    if not (
        base.requires_grad and q.requires_grad and k.requires_grad and v.requires_grad
    ):
        return None
    if base.dtype != torch.bfloat16:
        return None
    shape = q.shape
    batch, seq_len, num_heads, dim = shape
    width = (2 * num_heads + v.shape[2]) * dim
    base_shape = base.shape
    if (
        not base_shape
        or base_shape[-1] != width
        or base.numel() != batch * seq_len * width
        or not base.is_contiguous()
    ):
        return None
    offset = base.storage_offset()
    if (
        q.storage_offset() != offset
        or k.storage_offset() != offset + num_heads * dim
        or v.storage_offset() != offset + 2 * num_heads * dim
    ):
        return None
    strides = (seq_len * width, width, dim, 1)
    for t in (q, k, v):
        stride = t.stride()
        if stride != strides and any(
            size > 1 and got != want
            for size, got, want in zip(t.shape, stride, strides, strict=True)
        ):
            return None
    return base


class CakeGDNNondetPackedFunction(torch.autograd.Function):
    """:class:`CakeGDNNondetFunction` with the packed row as its one q / k / v input (see :func:`_packed_row`): the
    same forward on the caller's head views of the row, and a backward that returns the row's gradient, written by
    the tail.  ``views`` is the tuple of those views: a container, so autograd does not take them as inputs, and the
    forward reads them as they are instead of viewing the row again."""

    @staticmethod
    def forward(ctx, row, g, beta, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu,
                use_qk_l2norm_in_kernel, options, views):  # fmt: skip
        q, k, v = views
        ctx.row_shape = row.shape
        ctx.view_shapes = (q.shape, v.shape)
        return _function_forward(ctx, q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens,
                                 cu_seqlens_cpu, use_qk_l2norm_in_kernel, options)  # fmt: skip

    @staticmethod
    def backward(ctx, do, dht):
        # the gradient row and its q / k / v head views (one strided view each, at the row offsets of the forward's
        # views), which the tail writes through their token-row strides; made when the chain reaches the tail, so the
        # host work runs while the adjoint scan's kernels do instead of before the first of them
        made = []

        def row_views():
            q_shape, v_shape = ctx.view_shapes
            seq_len, num_heads, dim = q_shape[1], q_shape[2], q_shape[3]
            width = ctx.row_shape[-1]
            strides = (seq_len * width, width, dim, 1)
            # on the output's device (do is None when the output receives no gradient, :func:`_grads_of`; never
            # for a call without a final state, which sets no zero_fill)
            d_row = torch.empty(
                ctx.row_shape,
                dtype=torch.bfloat16,
                device=ctx.zero_fill[2] if do is None else do.device,
            )
            views = (
                d_row.as_strided(q_shape, strides, 0),
                d_row.as_strided(q_shape, strides, num_heads * dim),
                d_row.as_strided(v_shape, strides, 2 * num_heads * dim),
            )
            made.append((d_row, views))
            return (*views, width)

        dq, dk, dv, dg, dbeta, dh0 = _function_backward(ctx, do, dht, row_views)
        if not made:
            # a tail that does not write the row's views (not one of F32X_TAILS)
            row_views()
        d_row, views = made[0]
        for view, grad in zip(views, (dq, dk, dv), strict=True):
            if grad is not view:
                view.copy_(grad)
        return d_row, dg, dbeta, None, dh0, None, None, None, None, None, None


def cake_gdn_nondet(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    use_qk_l2norm_in_kernel=False,
    *,
    scan_config: tuple[int, int] | None = None,
    segment_chunks: int | None = None,
    finalize: str | None = None,
    warmup_log2: float | None = None,
    save_state: bool = True,
    host_cache: bool = True,
    dhu_scan: str | None = None,
    prep: str | None = None,
    lpt: bool = True,
    streams: int = 2,
    tail: str | None = None,
):
    """Non-deterministic chunked gated delta rule with FLA's signature (head dimension 128, ``HV`` a multiple of ``H``).

    ``q`` / ``k`` are ``[B, T, H, 128]`` and ``v`` ``[B, T, HV, 128]`` bfloat16; ``g`` is ``[B, T, HV]`` (computed in
    float32); ``beta`` is ``[B, T, HV]`` float32 or bfloat16 (its gradient comes back in its dtype).  Packed
    variable-length batches pass ``B = 1`` and ``cu_seqlens`` on the device; ``cu_seqlens_cpu`` (the same offsets on
    the host) selects the host-table route, without it the ``meta`` kernel builds the tables on the device.  Returns
    ``(o, final_state)``; ``final_state`` is ``None`` unless ``output_final_state``.  The keyword-only arguments are
    the plan pins of :class:`ChainOptions`.

    The inputs are checked before the first launch (``ValueError``): every tensor on q's CUDA device, ``k`` of q's
    shape, ``v`` / ``g`` / ``beta`` of q's tokens, ``HV`` a positive multiple of ``H``, ``initial_state`` ``[N, HV,
    128, 128]``, ``cu_seqlens`` 1-D int32 / int64 with a batch of 1, ``cu_seqlens_cpu`` as many offsets, from 0, not
    decreasing, to the tokens of ``q``.  The device route trusts the values of ``cu_seqlens`` (reading them would
    synchronize): the same contract, unchecked.

    The package is the non-deterministic route: the outputs and gradients are not bitwise
    equal to the deterministic package's.  The mode is in the name; there is no ``deterministic`` keyword.  Every launch is
    fixed-order today, so PyTorch's deterministic algorithms (``torch.use_deterministic_algorithms(True)``, with or
    without ``warn_only``) change nothing: no alert, no warning, no fallback.  The contract does not promise run-to-run
    bits.  ``tail`` pins the backward tail (:class:`ChainOptions`).

    When q, k and v are the head views of one packed BF16 row that requires grad (``row.split((H * 128, H * 128,
    HV * 128), -1)``, each viewed as ``[B, T, heads, 128]``; :func:`_packed_row`) and the backward tail is a cluster
    tail of ``F32X_TAILS``, the row is the autograd input (:class:`CakeGDNNondetPackedFunction`): the backward writes
    dq / dk / dv into one packed gradient row, the same bits as on the views.
    """
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        raise NotImplementedError("q/k/v must be bfloat16")
    _check_inputs(q, k, v, g, beta, initial_state, cu_seqlens, cu_seqlens_cpu)
    if (
        scan_config is None and segment_chunks is None and finalize is None and warmup_log2 is None
        and save_state is True and host_cache is True and dhu_scan is None and prep is None and lpt is True
        and type(streams) is int and streams == 2 and tail is None
    ):  # fmt: skip
        options = _DEFAULT_OPTIONS  # no pins: the validation of make_options has nothing to check
    else:
        options = make_options(scan_config=scan_config, segment_chunks=segment_chunks, finalize=finalize,
                               warmup_log2=warmup_log2, save_state=save_state, host_cache=host_cache,
                               dhu_scan=dhu_scan, prep=prep, lpt=lpt, streams=streams, tail=tail)  # fmt: skip
    records = torch.is_grad_enabled() and (
        q.requires_grad
        or k.requires_grad
        or v.requires_grad
        or g.requires_grad
        or beta.requires_grad
        or (initial_state is not None and initial_state.requires_grad)
    )
    if not records:
        # the forward keeps no tape (_forward_tape): nothing will read it
        token = _RECORDS_BACKWARD.set(False)
        try:
            return _apply(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu,
                          use_qk_l2norm_in_kernel, options)  # fmt: skip
        finally:
            _RECORDS_BACKWARD.reset(token)
    return _apply(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu,
                  use_qk_l2norm_in_kernel, options)  # fmt: skip


def _apply(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu,
           use_qk_l2norm_in_kernel, options):  # fmt: skip
    """The autograd Function of a checked call of :func:`cake_gdn_nondet` (the packed row's where it applies)."""
    if g.dtype != torch.float32:
        g = g.float()
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if PACKED_ROW and torch.is_grad_enabled():
        row = _packed_row(q, k, v)
        if row is not None:
            arch = cake_backend.device_arch(_tensor_index(q))
            if tail_form(q.shape[2], v.shape[2], options.tail, arch=arch) in F32X_TAILS:
                return CakeGDNNondetPackedFunction.apply(row, g, beta, float(scale), initial_state, output_final_state,
                                                         cu_seqlens, cu_seqlens_cpu, use_qk_l2norm_in_kernel, options,
                                                         (q, k, v))  # fmt: skip
    return CakeGDNNondetFunction.apply(q, k, v, g, beta, float(scale), initial_state, output_final_state, cu_seqlens,
                                       cu_seqlens_cpu, use_qk_l2norm_in_kernel, options)  # fmt: skip
