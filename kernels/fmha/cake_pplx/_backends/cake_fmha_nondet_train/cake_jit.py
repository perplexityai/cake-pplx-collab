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

Registry of the Cake dense multi-head attention backward kernels, head
dimension 64 or 128, non-causal or causal (SM100 / SM103 / SM107).  The
loader and the launch plan are :mod:`.cake_backend`.

Every record of ``MODULES`` is one mechanically exported program: a CUDA
device translation unit plus a tvm-ffi binding, compiled once per
architecture.  A record is keyed by its stage name for the head-dimension 128
build (non-causal for ``bwd_main``), or ``<stage>_<variant>`` for the other
builds of the stage (``bwd_main_2cta[_causal]`` and ``bwd_post_pair`` are the
pair route's), and carries the host plan: the ``stage`` it serves, the
architectures it is delivered for and the ``run`` entry.  The derived leaves
(``library``, ``kernel_symbol``, ``launch``, ``arg_plan``) are written by the
exporter from the rendered binding; ``library`` is the program identity
(``cake_fmha_train_<20 hex>``), so a kernel swap renames it.  ``MODULES`` is a
literal table (the exporter and the manifest checker read it with
``ast.literal_eval``).

The stages of the three-kernel routes, in launch order: ``bwd_pre``
(``dPsum = rowsum(O * dO)``, ``LSE * log2(e)`` and the cleared FP32 dQ
accumulator), ``bwd_main`` (per key block: S, P, dP and dS against every
query block, dK and dV stored once, the dQ tiles added into the FP32
accumulator by bulk reductions) and ``bwd_post`` (``dQ = bf16(acc *
softmax_scale)`` in the layout of Q).  The dQ tiles of the
key blocks of one head reach the accumulator in scheduling order, so dQ is
not bitwise reproducible run to run; dK, dV and the preprocess outputs have
one fixed order.  Every launch is a plain stream-ordered launch: nothing
cooperative, no PDL.  Each of these kernels runs on the grid
``(S / 128, H, B)``: S is the query length for ``bwd_pre`` and ``bwd_post``
and the key length for ``bwd_main``.

The pair route (head dimension 128, a key length that is a multiple of 256, and
either at least as many queries as keys with ``B * H`` and the key length in a
region of ``PAIR_REGIONS`` for the architecture and mask, or no mask and fewer
queries than keys within the bounds of ``PAIR_FEWER_QUERIES`` for the
architecture): the main stage is the 2-CTA
kernel (``bwd_main_2cta`` / ``bwd_main_2cta_causal``, clusters of two CTAs
along x: one CTA pair per 256 keys), which adds the dQ tiles in the pair-row
order, and the postprocess is the build that reads that order
(``bwd_post_pair``).  The two change together: the other postprocess would
read the pair-row order as the tile order.  :func:`variant` picks the route of
a call.  Every record ships for the three architectures; where no region
routes a call (``sm_100a`` with the mask) the pair build ships and no call
takes it.

The split route (the pair route split along the queries; no mask, head
dimension 128, one batch, a key length that is a multiple of 256 and at
least half the query length (at least a quarter of it in a piece of
``QSPLIT_QUARTER``) and at most the query length, inside a piece of
``QSPLIT_REGION`` for the architecture; or a call of ``QSPLIT_WIDE`` for the
architecture, in any batch split of its heads): the main stage is the
2-CTA kernel built with ``q_split`` S of 2 or 4 (``bwd_main_2cta_qsplit2`` /
``bwd_main_2cta_qsplit4``), S CTA pairs per 256 keys on the grid
``(Skv / 128, H, B * S)``, each over every S-th query block; it adds the dQ
tiles in the pair-row order and writes unscaled FP32 dK and dV partials
``[B * S, Skv, H, D]`` (S per batch, every element) in place of dK and dV.
The postprocess of the same S (``bwd_post_pair_qsplit2`` /
``bwd_post_pair_qsplit4``) writes dQ as ``bwd_post_pair`` does, and its
``2 * S * Skv / 128`` more CTAs per (head, batch) fold the S partials in
their order into dK (times the softmax scale) and dV, each element rounded
to BF16 once, so dK and dV keep one fixed order.  These records launch only
through their host sequence: ``grid`` has no grid for them.
:func:`qsplit_piece` gives the piece of a call; :func:`variant` and
:func:`fused_record` find the same piece (they share ``_qsplit_find`` with
it).  :func:`variant` reads ``QSPLIT_WIDE`` before the pieces.

The one-launch route (head dimension 128 or 64, without the mask or with it):
one kernel, the ``bwd_fused`` stage (``bwd_fused`` / ``bwd_fused_hd64``
without the mask, ``bwd_fused_causal`` / ``bwd_fused_hd64_causal`` with it),
does the whole backward of a call on few CTAs (short sequences, or long ones
with few heads).  On the grid ``(Sq / 128 + Skv / 128, H, B)`` the first
``Sq / 128`` CTAs of a (head, batch) are Q-owners, each the dq of one
query block, and the others are KV-owners, each dk and dv of one key block;
the kernel makes ``LSE * log2(e)`` and ``dPsum`` itself, needs no workspace
and writes dq, dk and dv once each in one fixed order.  ``FUSED_OF`` names its
record per (head dimension, causal) and :func:`fused_record` picks the
one-launch route for a call without the mask inside one of the pieces of
``FUSED_REGION`` that no piece of ``QSPLIT_REGION`` read before it holds,
and for a causal call (``Sq == Skv``) inside one of the pieces of
``FUSED_CAUSAL_REGION``; every other call takes the route of
:func:`variant`.  Inside a piece of ``FUSED_LPT_REGION`` the call takes the
``FUSED_LPT_OF`` record instead (``bwd_fused_lpt``,
``bwd_fused_hd64_k3v2_lpt``, ``bwd_fused_causal_lpt``,
``bwd_fused_hd64_causal_lpt``): the same CTAs launched longest walk first,
each over the same blocks in the same order, so it writes the bits of the
``FUSED_OF`` record.  No ``RECORD_OF`` variant and no host sequence names a
``bwd_fused`` record.

The one-key-block route (head dimension 64, no mask, ``Skv == 128``): one
kernel, the main kernel's direct build ``bwd_main_hd64_direct`` (stage
``bwd_main``), does the whole backward of a call with one key block.  On the
grid ``(1, H, B)`` the CTA of a (head, batch) walks every query block of the
head: it makes ``LSE * log2(e)`` from ``lse`` and ``dPsum`` from ``out`` and
``dout`` in the preprocess's order, and stores ``dq = bf16(dq *
softmax_scale)`` straight to the layout of Q beside dk and dv.  It needs no
workspace and writes dq, dk and dv once each in one fixed order.
:func:`direct_record` picks the route on ``DIRECT_ARCHES`` for a call whose
``B * H`` CTAs fill the SMs of the device, after :func:`fused_record` and
before :func:`variant`.  No ``RECORD_OF`` variant and no host sequence names
the record.

The longest-first main route (head dimension 128, causal, ``Sq == Skv``, the
1-CTA route): the variant ``(128, True, False, "lpt")`` runs the main
kernel's build ``bwd_main_causal_lpt`` in place of ``bwd_main_causal``: the
same CTAs launched longest walk first, each over the same blocks in the same
order, so dk and dv keep the bits of ``bwd_main_causal`` and only the order of
dq's adds changes.  :func:`main_lpt_variant` picks it for a call whose
``(B * H, S)`` lies in a piece of ``MAIN_LPT_REGION[(arch, sms)]``, after
:func:`variant`; a device whose SM count has no entry keeps
``bwd_main_causal``.  The ``dkv_fp32=True`` backward keeps the variant of
:func:`variant`.
"""

from __future__ import annotations

from typing import Any

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY = {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
HEAD_DIMS = (64, 128)
# Rows of a query block and of a key block; the sequence lengths are multiples of it.
BLOCK = 128
PACKAGE = "cake_pplx._backends.cake_fmha_nondet_train"
LIBRARY_PREFIX = "cake_fmha_train"
MANIFEST = "build.json"

# The stages: the three of one three-kernel backward call, in launch order,
# then the one-launch backward.
STAGES = ("bwd_pre", "bwd_main", "bwd_post", "bwd_fused")

MODULES: dict[str, dict[str, Any]] = {
    "bwd_pre": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "O"], ["buffer", "dO"], ["buffer", "LSE"], ["buffer", "LSE_log2"], ["buffer", "dPsum"], ["buffer", "dQ_accum"], ["parameter", "seqlen_q"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_f0b639ee014a01d20db0",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_f0b639ee014a01d20db0",
        "stage": "bwd_pre",
    },
    "bwd_pre_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "O"], ["buffer", "dO"], ["buffer", "LSE"], ["buffer", "LSE_log2"], ["buffer", "dPsum"], ["buffer", "dQ_accum"], ["parameter", "seqlen_q"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_25802c9246ef8b10ba9f",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_25802c9246ef8b10ba9f",
        "stage": "bwd_pre",
    },
    "bwd_main": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_32aa42a31904b8901ae7",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231936,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_32aa42a31904b8901ae7",
        "stage": "bwd_main",
    },
    "bwd_main_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_d63e403fa023c1cfba55",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231936,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_d63e403fa023c1cfba55",
        "stage": "bwd_main",
    },
    "bwd_main_causal_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_ad6ccc4eb07c830e5194",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231936,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_ad6ccc4eb07c830e5194",
        "stage": "bwd_main",
    },
    "bwd_main_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_18086b28fd0ceef0c320",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182784,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_18086b28fd0ceef0c320",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_1f0c2f01d6f6b42a6b60",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182784,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_1f0c2f01d6f6b42a6b60",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_21e84d45ca8411abad33",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182784,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_21e84d45ca8411abad33",
        "stage": "bwd_main",
    },
    "bwd_main_causal_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_fe6536d337f04e34779f",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231936,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_fe6536d337f04e34779f",
        "stage": "bwd_main",
    },
    "bwd_main_2cta": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_95e4e45dde43783fdf83",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_95e4e45dde43783fdf83",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_f52478391bbcd6308069",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_f52478391bbcd6308069",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_causal_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_5dfdb314256228e64f24",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_5dfdb314256228e64f24",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_qsplit2": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_cd2c9b670b9df03ff0b7",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_cd2c9b670b9df03ff0b7",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_qsplit4": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_8cd7046dce10a4ee6908",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_8cd7046dce10a4ee6908",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_direct": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "dQ_out"], ["buffer", "LSE_gmem"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_d85997650e64a04a97d0",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182784,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_d85997650e64a04a97d0",
        "stage": "bwd_main",
    },
    "bwd_post": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_465f6043909255815e00",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 65536,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_465f6043909255815e00",
        "stage": "bwd_post",
    },
    "bwd_post_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_7057c4c605e7b2cc2436",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 32768,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_7057c4c605e7b2cc2436",
        "stage": "bwd_post",
    },
    "bwd_post_pair": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_1a125639d68d30b57111",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 65536,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_1a125639d68d30b57111",
        "stage": "bwd_post",
    },
    "bwd_post_pair_qsplit2": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_d35767c0136e7222051a",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 65536,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_d35767c0136e7222051a",
        "stage": "bwd_post",
    },
    "bwd_post_pair_qsplit4": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_55b721f6ac9852210dc4",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 65536,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_55b721f6ac9852210dc4",
        "stage": "bwd_post",
    },
    "bwd_fused": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_956bb8b5689c91f2dafe",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_956bb8b5689c91f2dafe",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_535529048441929389ae",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_535529048441929389ae",
        "stage": "bwd_fused",
    },
    "bwd_fused_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_45471caca3efd9427760",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_45471caca3efd9427760",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_38ec1d22736060c57a93",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_38ec1d22736060c57a93",
        "stage": "bwd_fused",
    },
    "bwd_fused_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_cd67365c509fcca4994e",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_cd67365c509fcca4994e",
        "stage": "bwd_fused",
    },
    "bwd_fused_causal_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_45adf827c67566f56260",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_45adf827c67566f56260",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64_causal_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_506d4b25d44697e7c83a",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_506d4b25d44697e7c83a",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64_k3v2_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_train_99438ef4c51f1e1d054d",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_train_99438ef4c51f1e1d054d",
        "stage": "bwd_fused",
    },
}

# (head dim, causal, pair) -> the records of the three stages, in launch order.
# The preprocess depends on the head dimension only; the postprocess reads the
# dQ accumulator in the order of the variant's main stage: the pair-row order
# of the 2-CTA main kernels (``pair`` True, head dimension 128 only) or the
# tile order of the others.  A key (head dim, causal, pair, q_split) names
# the pair route split along the queries (no mask, head dimension 128): its
# main stage writes q_split FP32 dK / dV partials, one per range of the query
# blocks, and its postprocess folds them.  The key (128, True, False, "lpt")
# names the causal 1-CTA route with the main kernel launched longest walk
# first (:func:`main_lpt_variant`); its records are the 1-CTA route's but
# the main one.
RECORD_OF: dict[tuple[Any, ...], tuple[str, str, str]] = {
    (128, False, False): ("bwd_pre", "bwd_main", "bwd_post"),
    (128, True, False): ("bwd_pre", "bwd_main_causal", "bwd_post"),
    (128, True, False, "lpt"): ("bwd_pre", "bwd_main_causal_lpt", "bwd_post"),
    (64, False, False): ("bwd_pre_hd64", "bwd_main_hd64", "bwd_post_hd64"),
    (64, True, False): ("bwd_pre_hd64", "bwd_main_hd64_causal", "bwd_post_hd64"),
    (128, False, True): ("bwd_pre", "bwd_main_2cta", "bwd_post_pair"),
    (128, True, True): ("bwd_pre", "bwd_main_2cta_causal", "bwd_post_pair"),
    (128, False, True, 2): ("bwd_pre", "bwd_main_2cta_qsplit2", "bwd_post_pair_qsplit2"),
    (128, False, True, 4): ("bwd_pre", "bwd_main_2cta_qsplit4", "bwd_post_pair_qsplit4"),
}

# (head dim, causal, pair) -> the host sequence of the variant: one library whose ``run`` launches the three records
# RECORD_OF names for it, in order, in one host call.  Derived by the exporter.
# A split variant's key is (head dim, causal, pair, q_split), as in RECORD_OF.
SEQUENCES: dict[tuple[Any, ...], dict[str, Any]] = {
    (128, False, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_495bb89b89eb8b41327e",
        "records": ("bwd_pre", "bwd_main", "bwd_post"),
    },
    (128, True, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_5f9dc314733948320c47",
        "records": ("bwd_pre", "bwd_main_causal", "bwd_post"),
    },
    (128, True, False, "lpt"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_14850bfda4a0dfb57d47",
        "records": ("bwd_pre", "bwd_main_causal_lpt", "bwd_post"),
    },
    (64, False, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_a69536754fc8eb40cf51",
        "records": ("bwd_pre_hd64", "bwd_main_hd64", "bwd_post_hd64"),
    },
    (64, True, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_f4f0d4f37340ee62f928",
        "records": ("bwd_pre_hd64", "bwd_main_hd64_causal", "bwd_post_hd64"),
    },
    (128, False, True): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_354c53aa1bd7a12eec41",
        "records": ("bwd_pre", "bwd_main_2cta", "bwd_post_pair"),
    },
    (128, True, True): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_011ecf5b8485c428cdc9",
        "records": ("bwd_pre", "bwd_main_2cta_causal", "bwd_post_pair"),
    },
    (128, False, True, 2): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_b1178bca2279ba9ae8e1",
        "records": ("bwd_pre", "bwd_main_2cta_qsplit2", "bwd_post_pair_qsplit2"),
    },
    (128, False, True, 4): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_train_38554f8faf328d46197e",
        "records": ("bwd_pre", "bwd_main_2cta_qsplit4", "bwd_post_pair_qsplit4"),
    },
}

# (head dim, causal) -> the record of the one-launch backward (the ``bwd_fused``
# stage): the build without the mask, or the causal build (top-left mask,
# ``Sq == Skv``).
FUSED_OF: dict[tuple[int, bool], str] = {
    (128, False): "bwd_fused",
    (64, False): "bwd_fused_hd64",
    (128, True): "bwd_fused_causal",
    (64, True): "bwd_fused_hd64_causal",
}

# (head dim, causal) -> the record of the one-launch backward that starts the
# longest walks first: the same CTAs, each over the same blocks in the same
# order as the ``FUSED_OF`` record, launched in another order, so its bits are
# that record's.  Without the mask at head dimension 64 it is the build with
# a K ring of 3 stages and a V ring of 2 stages in the Q-owner (each load is
# issued a block earlier; the same arithmetic in the same order).
FUSED_LPT_OF: dict[tuple[int, bool], str] = {
    (128, False): "bwd_fused_lpt",
    (64, False): "bwd_fused_hd64_k3v2_lpt",
    (128, True): "bwd_fused_causal_lpt",
    (64, True): "bwd_fused_hd64_causal_lpt",
}

# The main record of a causal ``RECORD_OF`` variant -> its FP32 dK / dV build:
# the same kernel, the same arithmetic in the same order, storing ``dK``
# (times the softmax scale) and ``dV`` as FP32 ``[B, Skv, H, D]`` where the
# record rounds them to BF16.  A causal call with ``dkv_fp32=True`` runs the
# variant's three records through the stage launchers with this record in
# place of the main one; no ``RECORD_OF`` variant and no host sequence names
# it.
DKV_F32_OF: dict[str, str] = {
    "bwd_main_causal": "bwd_main_causal_dkvf32",
    "bwd_main_hd64_causal": "bwd_main_hd64_causal_dkvf32",
    "bwd_main_2cta_causal": "bwd_main_2cta_causal_dkvf32",
}


def grid(stage: str, batch: int, heads: int, seqlen_q: int, seqlen_kv: int) -> tuple[int, int, int]:
    """The launch grid of ``stage``: one CTA per 128-row block of one (head,
    batch); query blocks for ``bwd_pre`` and ``bwd_post``, key blocks for
    ``bwd_main``, and for ``bwd_fused`` the query blocks (the Q-owners) then
    the key blocks (the KV-owners).  The kernels read the head from
    ``blockIdx.y`` and the batch from ``blockIdx.z``."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; the stages are {list(STAGES)}")
    if stage == "bwd_fused":
        return (seqlen_q // BLOCK + seqlen_kv // BLOCK, heads, batch)
    rows = seqlen_kv if stage == "bwd_main" else seqlen_q
    return (rows // BLOCK, heads, batch)


# Architecture -> mask (``causal``) -> the regions of the pair route (:func:`variant`).  A region ``(least, most,
# length)`` holds the calls with ``least <= B * H`` (and ``B * H <= most`` unless ``most`` is None) and at least
# ``length`` keys; the regions route only calls with at least as many queries as keys.  Every measured call inside
# a region was FASTER than 0.1.4 in every counted round of the crossover run, beyond the identical-kernel controls'
# single-round noise, and every bound is a measured value (``B * H`` 1, 4, 8, 16, 32, 64 and 128; lengths 256 to
# 8192, and 7936).  The ``sm_103a`` causal region ``(32, None, 8192)`` comes from a later measurement against the
# 1-CTA route (``B * H`` 16, 32, 64, 128 and 256 with 4096, 8192 and 16384 keys): every measured call inside it was
# faster in every counted round of both replicate runs, in eager calls and in CUDA-graph replays, beyond the
# identical-kernel controls' noise; at ``B * H`` 128 and 256 with 4096 keys, and at ``B * H`` 16 with 8192 keys, not
# every run was, so calls with fewer keys or fewer heads keep the 1-CTA route.  The ``sm_103a`` causal region
# ``(32, 64, 7936)`` comes from a later timing against the 1-CTA route of the calls ``(B, H, Sq, Skv)``
# (1, 32, 7936, 7936) and (1, 64, 7936, 7936): each was faster in every counted round of both replicate runs, in eager
# calls and in CUDA-graph replays (per call and per kernel), beyond the identical-kernel controls' noise.  The
# ``sm_107a`` region ``(8, 8, 2048)`` without the mask comes from a later timing against the 1-CTA route of the calls
# (1, 8, 2048, 2048), (1, 8, 4096, 2048), (1, 8, 8192, 2048), (1, 8, 16384, 2048), (1, 8, 4096, 3072) and
# (2, 4, 4096, 2048).  In one replicate run each was faster in every counted round, in eager calls and in CUDA-graph
# replays (per call and per kernel), beyond the identical-kernel controls' noise.  In the other run (1, 8, 2048, 2048)
# was faster in every counted round but not beyond that noise in two readings (per call, in CUDA-graph replays and in
# eager calls, in one of the two software environments), and no reading was slower.  The two runs decided
# differently, so one more replicate run was timed, read by a rule fixed after the second run's result and before any
# number of the third: in it each call was faster in every counted round, in eager calls and in CUDA-graph replays
# (per call and per kernel), beyond the identical-kernel controls' noise, and that run decided the region.  An empty
# tuple routes no call: the ``sm_100a`` causal pair build ships and no call takes it.
PAIR_REGIONS: dict[str, dict[bool, tuple[tuple[int, int | None, int], ...]]] = {
    "sm_100a": {False: ((1, 1, 4096), (1, 4, 8192), (128, None, 8192)), True: ()},
    "sm_103a": {False: ((1, 4, 2048), (1, None, 8192)), True: ((1, 4, 2048), (32, None, 8192), (32, 64, 7936))},
    "sm_107a": {
        False: ((1, 4, 2048), (8, 8, 2048), (1, None, 4096)),
        True: ((1, 4, 2048), (1, 16, 4096), (1, None, 8192)),
    },
}
# Architecture -> mask -> the least ``length`` of its regions, or None (no region): a call with fewer keys takes the
# 1-CTA route before the regions are read.
PAIR_LEAST: dict[str, dict[bool, int | None]] = {
    arch: {causal: min((length for _, _, length in regions), default=None) for causal, regions in masks.items()}
    for arch, masks in PAIR_REGIONS.items()
}
# Architecture -> the bounds of the pair route for a call without the mask with fewer queries than keys, or None (no
# such call takes it): ``(least_count, least_q, least_kv, most_per_q)``.  :func:`variant` routes such a call (head
# dimension 128, a key length that is a multiple of 256) to the pair route when ``B * H >= least_count``, ``Sq >=
# least_q``, ``Skv >= least_kv`` and ``Skv <= most_per_q * Sq``.  Every bound is a measured value (``B * H`` 2, 4096
# queries, 8192 keys, twice the queries).  Every measured call of ``B * H`` 8 or more inside the bounds was faster than
# 0.1.8 (the 1-CTA route) in every counted round of both replicate runs of the CUDA-graph timing, beyond the
# identical-kernel controls' noise.  Two later timings against the 1-CTA route measured the calls ``(B, H, Sq, Skv)``
# (1, 2, 4096, 8192), (2, 2, 4096, 8192) and (1, 4, 4096, 8192), then (1, H, 4096, 8192) for ``H`` 3, 5, 6 and 7 and
# (1, H, 8192, 16384) for ``H`` 2, 4 and 7, on ``sm_103a`` and ``sm_107a``: each was faster with the pair route in
# every counted round of both replicate runs of the CUDA-graph timing (per call and per kernel), beyond the
# identical-kernel controls' noise.  In eager calls none of them was slower beyond that noise and each was faster in
# every counted round; each was also faster beyond that noise in both runs, except on ``sm_103a`` (1, 6, 4096, 8192)
# and (1, 7, 4096, 8192), in one run each.  For (1, 7, 4096, 8192) that eager reading kept an identical-kernel spread
# wider than 3 % after one repeat (a repeat replaced its other eager readings wider than 3 %), and the bound was kept
# by a decision made after that result.  ``sm_100a`` has none: no measured call was faster there in both replicate
# runs.
PAIR_FEWER_QUERIES: dict[str, tuple[int, int, int, int] | None] = {
    "sm_100a": None,
    "sm_103a": (2, 4096, 8192, 2),
    "sm_107a": (2, 4096, 8192, 2),
}
# Architecture -> the region of the split route (the ``RECORD_OF`` keys ``(128, False, True, q_split)``): one or more
# pieces, each ``(q_split, least_kv, most_kv, least_q, most_q, before_fused)``.  A call is a candidate when it has no
# mask, head dimension 128, one batch (``B == 1``), a key length that is a multiple of 256 and ``Sq / 2 <= Skv <= Sq``,
# or ``Sq / 4 <= Skv <= Sq`` for a piece of ``QSPLIT_QUARTER`` (below); with ``kv = B * H * Skv / 128`` (the key blocks
# of all heads), it is inside a piece when ``least_kv <= kv <= most_kv`` and ``least_q <= Sq <= most_q``, and then
# takes the split of ``q_split`` (:func:`qsplit_piece`).  The pieces do not overlap.  A piece with ``before_fused``
# True is read before ``FUSED_REGION``: :func:`fused_record` gives its calls no record.  The other pieces route only the
# calls that ``FUSED_REGION`` leaves to :func:`variant`.  Every measured call that takes the split (``B * H`` 1 to 8,
# 4096 to 16384 queries, 2048 to 16384 keys) was faster with it, in one host
# call, than on its route without it in every counted round of both replicate runs of the CUDA-graph timing (per call
# and per kernel), beyond the identical-kernel controls' noise, and not slower beyond that noise in eager calls (a call
# measured twice counts by the later measurement).  ``most_kv`` and ``most_q`` are measured values; each ``least_q`` is
# a measured value or one past one (4097 in the second ``sm_107a`` piece, one past the 4096 queries of the piece before
# it); each ``least_kv`` is 1, one past a measured value or, in the last ``sm_107a`` piece, a measured value: that piece
# holds only the 512 key blocks of its measured calls, because a later timing measured the call of 384 key blocks
# (three heads, 16384 queries and keys) slower with the split than without it in every counted round, in eager calls
# and in CUDA-graph replays.  Every measured call that was not faster lies outside every piece or, at 4096 queries with
# 33 to 64 key blocks, inside ``FUSED_REGION``, which is read before the piece that holds it.  On ``sm_100a`` and
# ``sm_103a`` the piece of 4096 queries with at most 32 key blocks is read before ``FUSED_REGION``: an earlier
# measurement read its one-launch calls (one head with 2048 and 4096 keys, two heads with 2048 keys) slower with the
# split in eager calls, and a later measurement on the shipped call path read them faster with it in every counted
# round of both replicate runs, in eager calls and in CUDA-graph replays (per call and per kernel), beyond the
# identical-kernel controls' noise.  On ``sm_107a`` a later timing measured the call of two heads with 4096 queries and
# keys slower with the split than with the one-launch route in eager calls on one node in every counted round, while
# faster in CUDA-graph replays: so the piece of 4096 queries and 33 to 64 key blocks of ``sm_107a`` is read after
# ``FUSED_REGION``, as on ``sm_100a`` and ``sm_103a``, and the piece after it, read before ``FUSED_REGION``, begins at
# 4097 queries.  A call outside every piece keeps the route it had without the split, but a call of ``QSPLIT_WIDE``
# (below), which :func:`variant` reads before these pieces: it takes the split in any batch split of its heads.  An
# architecture without an entry has no split route but the calls of ``QSPLIT_WIDE``.
QSPLIT_REGION: dict[str, tuple[tuple[int, int, int, int, int, bool], ...]] = {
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
# Architecture -> the pieces of ``QSPLIT_REGION`` that also hold calls with ``Sq / 4 <= Skv < Sq / 2`` (a key length
# from a quarter of the query length); every other piece holds only calls with ``Sq / 2 <= Skv``.  On ``sm_100a`` and
# ``sm_103a`` it is the piece of 8192 queries and at most 32 key blocks: later timings measured one head with 8192
# queries and 2048, 3072 and 3840 keys (on ``sm_103a`` also 2304 keys), on the one-launch route without the split, and
# two heads with 8192 queries and 2048 keys, on the 1-CTA route of ``sm_100a`` and the pair route of ``sm_103a``: each
# was faster with the split in every counted round of both replicate runs, in eager calls and in CUDA-graph replays
# (per call and per kernel), beyond the identical-kernel controls' noise.  The bound ``Sq / 4 <= Skv`` is the 2048 keys
# of the measured calls of 8192 queries.  An architecture without an entry has no such piece.
QSPLIT_QUARTER: dict[str, tuple[tuple[int, int, int, int, int, bool], ...]] = {
    "sm_100a": ((4, 1, 32, 8192, 8192, True),),
    "sm_103a": ((4, 1, 32, 8192, 8192, True),),
}
# Architecture -> the calls ``(B * H, Sq, Skv): q_split`` (no mask, head dimension 128) that take the split variant
# ``(128, False, True, q_split)`` in any batch split of their heads, or None (no call): :func:`variant` reads it before
# the pieces of ``QSPLIT_REGION``, so these calls take the split with more than one batch too, where no piece holds
# them, and with more than twice as many queries as keys.  The keys are those of the deterministic package's
# ``DD_WIDE`` on the same architecture: a call that takes the deterministic planes route there takes the split here.
# Each call was faster with the split than on its route without it (the pair route), and faster than the
# deterministic package's planes route of the same call, in every paired round, with CUDA graphs and eager, on two
# nodes, measured on VR200 (``sm_107a``) as ``B * H`` batches of one head and, for ``(8, 32768, 2048)``, also as one
# batch of eight heads; with one batch, ``(4, 16384, 8192)`` and ``(2, 16384, 16384)`` already take this split in a
# piece of ``QSPLIT_REGION``.  The FP32 dK and dV partials of a call are ``[B * q_split, Skv, H, D]``, as on every
# split call.  No call of the table is inside a piece of ``FUSED_REGION``.  Constants of the package version.
QSPLIT_WIDE: dict[str, dict[tuple[int, int, int], int] | None] = {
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
# The least ``least_q`` of all pieces of ``QSPLIT_REGION`` (0 when it has none): a call with fewer queries is inside
# no piece, so :func:`variant` and :func:`fused_record` do not look for its piece.
QSPLIT_LEAST_Q: int = min((piece[3] for pieces in QSPLIT_REGION.values() for piece in pieces), default=0)


def _qsplit_find(arch: str, H: int, Sq: int, Skv: int) -> tuple[int, int, int, int, int, bool] | None:
    """The piece of ``QSPLIT_REGION[arch]`` that holds a call with no mask,
    ``D == 128`` and ``B == 1`` (the caller checks these), or None: the rest
    of :func:`qsplit_piece`, which :func:`variant` and :func:`fused_record`
    call after their own checks."""
    if Skv % (2 * BLOCK) or Skv > Sq or Sq > (4 if arch in QSPLIT_QUARTER else 2) * Skv:
        return None
    try:
        pieces = QSPLIT_REGION[arch]
    except KeyError:
        return None
    kv = H * (Skv // BLOCK)
    for piece in pieces:
        _, least_kv, most_kv, least_q, most_q, _ = piece
        if least_kv <= kv <= most_kv and least_q <= Sq <= most_q:
            if Sq <= 2 * Skv or piece in QSPLIT_QUARTER[arch]:
                return piece
            return None
    return None


def qsplit_piece(
    arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool
) -> tuple[int, int, int, int, int, bool] | None:
    """The piece of ``QSPLIT_REGION[arch]`` that holds a call, or None (the
    call does not take the split route of a piece; a call of
    ``QSPLIT_WIDE[arch]`` takes the split without a piece, :func:`variant`).
    The call is a candidate when it has
    no mask, ``D == 128``, ``B == 1``, ``Skv`` is a multiple of
    ``2 * BLOCK``, ``Skv <= Sq`` and ``Sq <= 2 * Skv`` (``Sq <= 4 * Skv``
    for a piece of ``QSPLIT_QUARTER[arch]``); with ``(q_split, least_kv,
    most_kv, least_q, most_q, before_fused)`` the bounds of a piece, it is
    inside the piece when ``least_kv <= B * H * (Skv // BLOCK) <= most_kv``
    and ``least_q <= Sq <= most_q``.  Reads the shapes and the architecture
    only; an architecture outside ``QSPLIT_REGION`` holds no call."""
    if causal or D != 128 or B != 1:
        return None
    return _qsplit_find(arch, H, Sq, Skv)


def variant(
    D: int, causal: bool, *, batch: int, heads: int, seqlen_q: int, seqlen_kv: int, arch: str
) -> tuple[int, bool, bool] | tuple[int, bool, bool, int]:
    """The ``RECORD_OF`` key of a call on ``arch``: ``(D, causal, pair)``, or
    ``(128, False, True, q_split)`` for a call without the mask at head
    dimension 128 whose ``(batch * heads, seqlen_q, seqlen_kv)`` is a call of
    ``QSPLIT_WIDE[arch]`` (its listed ``q_split``, read first) or inside a
    piece of ``QSPLIT_REGION[arch]`` (:func:`qsplit_piece`; the split route).
    Otherwise ``pair`` is True for the pair route: head dimension 128, a key
    length that is a multiple of ``2 * BLOCK`` (a CTA pair of the 2-CTA main
    kernel covers two key blocks), and either at least as many queries as keys
    with ``batch * heads`` and ``seqlen_kv`` in a region of
    ``PAIR_REGIONS[arch][causal]``, or no mask and fewer queries than keys
    within the bounds ``PAIR_FEWER_QUERIES[arch]``.  ``arch``
    is one of ``ARCHES``; every argument after ``causal`` is keyword-only.  An
    unknown ``arch`` raises ``KeyError`` (the backend's ``device_arch`` raises
    ``RuntimeError`` for a device outside ``ARCHES`` before the call)."""
    causal = bool(causal)
    least = PAIR_LEAST[arch][causal]
    if seqlen_q < seqlen_kv:
        bounds = PAIR_FEWER_QUERIES[arch]
        if D != 128 or causal or bounds is None or seqlen_kv % (2 * BLOCK):
            return (D, causal, False)
        least_count, least_q, least_kv, most_per_q = bounds
        pair = batch * heads >= least_count and seqlen_q >= least_q and least_kv <= seqlen_kv <= most_per_q * seqlen_q
        return (D, causal, pair)
    if not causal and D == 128:
        wide = (QSPLIT_WIDE.get(arch) or {}).get((batch * heads, seqlen_q, seqlen_kv))
        if wide is not None:
            return (D, causal, True, wide)
    if not causal and batch == 1 and D == 128 and seqlen_q >= QSPLIT_LEAST_Q:
        piece = _qsplit_find(arch, heads, seqlen_q, seqlen_kv)
        if piece is not None:
            return (D, causal, True, piece[0])
    if D != 128 or least is None or seqlen_kv < least or seqlen_kv % (2 * BLOCK):
        return (D, causal, False)
    count = batch * heads
    for low, high, length in PAIR_REGIONS[arch][causal]:
        if low <= count and (high is None or count <= high) and seqlen_kv >= length:
            return (D, causal, True)
    return (D, causal, False)


# The longest-first main route: the 1-CTA variant -> its key with the main kernel launched longest walk first.
MAIN_LPT_OF: dict[tuple[Any, ...], tuple[Any, ...]] = {(128, True, False): (128, True, False, "lpt")}
# (architecture, SM count) -> the pieces where a causal head-dimension 128 call on the 1-CTA route takes
# ``MAIN_LPT_OF``'s key: each ``(least_bh, most_bh, least_s, most_s)``.  A call with ``Sq == Skv == S`` is inside a
# piece when ``least_bh <= B * H <= most_bh`` and ``least_s <= S <= most_s``.  Each piece is a box of the measured
# lattice (B * H 6, 8, 12, 16, 24, 32, 48, 64 and 128; S from 2048 to 12416) whose every measured 1-CTA call was
# faster with ``bwd_main_causal_lpt`` than with ``bwd_main_causal`` beyond the identical-kernel controls' band in
# every counted round (per call and per kernel, two environments, two replicate runs on two nodes), on GB200
# (``sm_100a``, 152 SMs), GB300 (``sm_103a``, 152 SMs) and VR200 (``sm_107a``, 212 SMs); calls between lattice values
# inside a piece take the route of its corners.  No measured call that was not faster lies inside a piece.  A device
# with another SM count (B200 and B300, 148 SMs) has no entry: its calls keep ``bwd_main_causal``.  The pieces may
# overlap, and their order does not change the route.
MAIN_LPT_REGION: dict[tuple[str, int], tuple[tuple[int, int, int, int], ...]] = {
    ("sm_100a", 152): (
        (6, 16, 4224, 6784),
        (6, 32, 4224, 4224),
        (6, 6, 4224, 12416),
        (6, 12, 8320, 12416),
        (8, 16, 2944, 6784),
        (8, 32, 2944, 4224),
        (12, 16, 2048, 6784),
        (12, 32, 2048, 4224),
        (12, 48, 2048, 2176),
    ),
    ("sm_103a", 152): (
        (6, 32, 4224, 6784),
        (6, 6, 4224, 12416),
        (6, 16, 8320, 12416),
        (6, 24, 8320, 8320),
        (8, 32, 2944, 6784),
        (8, 48, 2944, 3200),
        (12, 32, 2048, 6784),
        (12, 48, 2048, 3200),
        (12, 64, 2048, 2048),
        (24, 24, 2048, 8320),
        (24, 32, 2048, 7680),
    ),
    ("sm_107a", 212): (
        (6, 32, 6272, 12416),
        (8, 32, 4224, 12416),
        (8, 48, 4224, 4224),
        (12, 64, 2944, 3200),
        (16, 64, 2048, 3200),
        (24, 24, 2048, 12416),
    ),
}


def main_lpt_variant(
    variant: tuple[Any, ...], arch: str, B: int, H: int, Sq: int, Skv: int, sms: int
) -> tuple[Any, ...]:
    """The ``RECORD_OF`` key of a call whose :func:`variant` is ``variant``, on ``arch`` with ``sms`` SMs:
    ``MAIN_LPT_OF[variant]`` when ``variant`` has one, ``Sq == Skv`` and ``(B * H, Sq)`` lies in a piece of
    ``MAIN_LPT_REGION[(arch, sms)]``; else ``variant``.  Reads the shapes, the architecture and the SM count only."""
    lpt = MAIN_LPT_OF.get(variant)
    if lpt is None or Sq != Skv:
        return variant
    count = B * H
    for least_bh, most_bh, least_s, most_s in MAIN_LPT_REGION.get((arch, sms), ()):
        if least_bh <= count <= most_bh and least_s <= Sq <= most_s:
            return lpt
    return variant


# (architecture, head dim) -> the region of the one-launch route there, or
# None (no call takes it): one or more pieces, each (max_ctas, s_max,
# skv_any, skv_per_sq).  A call without the mask is inside a piece when
# ``B * H * (Sq / 128 + Skv / 128) <= max_ctas`` (the CTAs of the one-launch
# grid), ``max(Sq, Skv) <= s_max`` and ``Skv <= skv_any`` or ``Skv <=
# skv_per_sq * Sq``, and inside the region when it is inside any of its
# pieces (:func:`fused_record`).  Each entry is the measured region of its
# architecture and head dimension, where the one-launch route measured faster
# than the three-kernel routes; pieces may overlap, and their order does not
# change the route.
FUSED_REGION: dict[tuple[str, int], tuple[tuple[int, int, int, int], ...] | None] = {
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

# (architecture, head dimension) -> the region of the one-launch route for a
# causal call there, or None (no causal call takes it): one or more pieces,
# each (least_ctas, most_ctas, least_s, most_s).  A causal call (top-left
# mask, ``Sq == Skv == S``) is inside a piece when ``least_ctas <= B * H *
# (Sq / 128 + Skv / 128) <= most_ctas`` (the CTAs of the one-launch grid) and
# ``least_s <= S <= most_s`` (a lower bound of 0 bounds nothing), and inside
# the region when it is inside any of its pieces (:func:`fused_record`).
# Every bound is a measured call.  Inside the pieces without a lower bound
# every measured causal call (``B * H`` 1 to 128, S 128 to 4096) was faster
# on the one-launch route than on the route of :func:`variant` in both
# replicate runs of the CUDA-graph timing, beyond the identical-kernel
# controls' noise; inside the pieces with a lower bound every measured call
# was faster than that route and than cuDNN's fastest measured plan in every
# counted round of both replicate runs, in CUDA-graph replays and in eager
# calls.  Every measured call that was not lies outside every piece (a call
# measured in both runs by the later one; some calls that were lie outside
# too: a piece holds no measured call that was not).  The pieces may
# overlap, and their order does not change the route.
FUSED_CAUSAL_REGION: dict[tuple[str, int], tuple[tuple[int, int, int, int], ...] | None] = {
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

# (architecture, head dimension, causal) -> the pieces of the one-launch
# region where a call takes the ``FUSED_LPT_OF`` record, or None (no call
# takes it): each (least_ctas, most_ctas, least_sq, sq_per_skv, skv_per_sq).
# A call inside the region of its mask is inside a piece when ``least_ctas <=
# B * H * (Sq / 128 + Skv / 128) <= most_ctas`` (the CTAs of the one-launch
# grid), ``Sq >= least_sq``, ``Sq >= sq_per_skv * Skv`` and ``Skv >=
# skv_per_sq * Sq`` (a bound of 0 bounds nothing).  The ``sm_103a`` pieces are
# measured on GB300 with the deterministic package's one-launch calls, and a
# piece holds only calls that both packages route to the same one-launch
# build: this package's one-launch regions lie inside the deterministic
# package's there, and its causal regions hold no call of a causal piece
# (fewer CTAs or a shorter S), so it has no causal piece.  The other
# architectures have none yet.  The pieces may overlap, and their order does
# not change the route.
FUSED_LPT_REGION: dict[tuple[str, int, bool], tuple[tuple[int, int, int, int, int], ...] | None] = {
    ("sm_100a", 128, False): None,
    ("sm_100a", 64, False): None,
    ("sm_100a", 128, True): None,
    ("sm_100a", 64, True): None,
    ("sm_103a", 128, False): ((153, 301, 0, 2, 0), (0, 96, 0, 0, 2)),
    ("sm_103a", 64, False): ((0, 528, 0, 0, 3), (0, 528, 0, 2, 0)),
    ("sm_103a", 128, True): ((153, 2432, 512, 0, 0),),
    ("sm_103a", 64, True): None,
    ("sm_107a", 128, False): None,
    ("sm_107a", 64, False): None,
    ("sm_107a", 128, True): None,
    ("sm_107a", 64, True): None,
}


def _lpt(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool) -> bool:
    """Whether a call inside the one-launch region is inside a piece of
    ``FUSED_LPT_REGION[(arch, D, causal)]``.  Reads the shapes and the
    architecture only."""
    region = FUSED_LPT_REGION.get((arch, D, bool(causal)))
    if region is None:
        return False
    ctas = B * H * (Sq // BLOCK + Skv // BLOCK)
    for least_ctas, most_ctas, least_sq, sq_per_skv, skv_per_sq in region:
        if least_ctas <= ctas <= most_ctas and Sq >= least_sq and Sq >= sq_per_skv * Skv and Skv >= skv_per_sq * Sq:
            return True
    return False


def fused_record(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool) -> str | None:
    """The ``bwd_fused`` record of a call on ``arch`` (one of ``ARCHES``), or
    None: the call then takes the route of :func:`variant`.  The record is
    ``FUSED_OF[(D, causal)]`` when the call is inside the region of its mask.
    Without the mask: no piece of ``QSPLIT_REGION[arch]`` with
    ``before_fused`` True holds the call (:func:`qsplit_piece`), the region
    ``FUSED_REGION[(arch, D)]`` is not None and the call is inside any of
    its pieces: with ``(max_ctas, s_max, skv_any,
    skv_per_sq)`` the bounds of a piece, ``B * H * (Sq // BLOCK + Skv //
    BLOCK) <= max_ctas`` (the CTAs of the one-launch grid), ``max(Sq, Skv) <=
    s_max`` and ``Skv <= skv_any`` or ``Skv <= skv_per_sq * Sq``.  With the
    mask: ``Sq == Skv``, the region ``FUSED_CAUSAL_REGION[(arch, D)]`` is not
    None and the call is inside any of its pieces: with ``(least_ctas,
    most_ctas, least_s, most_s)`` the bounds of a piece, ``least_ctas <= B * H
    * (Sq // BLOCK + Skv // BLOCK) <= most_ctas`` and ``least_s <= Sq <=
    most_s``.  Inside a piece of ``FUSED_LPT_REGION[(arch, D, causal)]`` the
    record is ``FUSED_LPT_OF[(D, causal)]`` instead, the build that starts the
    longest walks first.  Reads the shapes and the architecture only."""
    record = FUSED_OF.get((D, bool(causal)))
    if record is None:
        return None
    if causal:
        region = FUSED_CAUSAL_REGION.get((arch, D))
        if region is None or Sq != Skv:
            return None
        ctas = B * H * (Sq // BLOCK + Skv // BLOCK)
        for least_ctas, most_ctas, least_s, most_s in region:
            if least_ctas <= ctas <= most_ctas and least_s <= Sq <= most_s:
                return FUSED_LPT_OF[(D, True)] if _lpt(arch, B, H, Sq, Skv, D, True) else record
        return None
    region = FUSED_REGION.get((arch, D))
    if region is None:
        return None
    if B == 1 and D == 128 and Skv <= Sq and Sq >= QSPLIT_LEAST_Q:
        piece = _qsplit_find(arch, H, Sq, Skv)
        if piece is not None and piece[5]:
            return None
    for max_ctas, s_max, skv_any, skv_per_sq in region:
        if B * H * (Sq // BLOCK + Skv // BLOCK) > max_ctas or max(Sq, Skv) > s_max:
            continue
        if Skv <= skv_any or Skv <= skv_per_sq * Sq:
            return FUSED_LPT_OF[(D, False)] if _lpt(arch, B, H, Sq, Skv, D, False) else record
    return None


# The one-key-block route (head dimension 64, no mask, ``Skv == BLOCK``): the record of the main kernel's direct build,
# one CTA per (head, batch) on the grid ``(1, H, B)`` that makes ``LSE * log2(e)`` and ``dPsum`` itself and stores the
# scaled BF16 dq, dk and dv once each; no workspace.  Read after the one-launch route, before :func:`variant`.
DIRECT_RECORD = "bwd_main_hd64_direct"
# The architectures the route serves: measured on GB200 (``sm_100a``) and GB300 (``sm_103a``).  On ``sm_107a`` the
# record ships and no call takes it.
DIRECT_ARCHES: tuple[str, ...] = ("sm_100a", "sm_103a")


def direct_record(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool, sms: int) -> str | None:
    """``DIRECT_RECORD`` for a call on ``arch`` with ``sms`` SMs, or None:
    the call then takes the route of :func:`variant`.  The call takes the
    record when ``arch`` is in ``DIRECT_ARCHES``, ``D == 64``, without the
    mask, with ``Skv == BLOCK``, and its ``B * H`` CTAs fill the SMs: ``B * H
    >= sms`` and the ``W = ceil(B * H / sms)`` waves are at least three
    quarters full on average (``4 * B * H >= 3 * sms * W``).  ``Sq`` is free.  Each
    CTA walks every query block of its head, so the route wins only when
    the CTAs keep the SMs busy; the rule follows the SM count of the device.
    It was measured on GB200 and GB300 (152 SMs); B200 (148 SMs) follows the
    same rule, unmeasured."""
    if arch not in DIRECT_ARCHES or D != 64 or causal or Skv != BLOCK:
        return None
    ctas = B * H
    waves = -(-ctas // sms)
    if ctas < sms or 4 * ctas < 3 * sms * waves:
        return None
    return DIRECT_RECORD
