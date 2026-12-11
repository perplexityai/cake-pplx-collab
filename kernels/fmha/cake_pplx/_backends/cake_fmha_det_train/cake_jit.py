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
dimension 64 or 128, non-causal or causal (SM100 / SM103 / SM107),
deterministic package.  The loader and the launch plan are
:mod:`.cake_backend`.

Every record of ``MODULES`` is one mechanically exported program: a CUDA
device translation unit plus a tvm-ffi binding, compiled once per
architecture.  A record is keyed by its stage name for the head-dimension 128
build (non-causal for ``bwd_main``), or ``<stage>_<variant>`` for the other
builds of the stage (``bwd_main_2cta[_causal]`` and ``bwd_post_pair`` are the
pair route's, the ``_dqplanes`` records the planes route's), and carries the
host plan: the ``stage`` it serves, the architectures it is delivered for and
the ``run`` entry.  The derived leaves
(``library``, ``kernel_symbol``, ``launch``, ``arg_plan``) are written by the
exporter from the rendered binding; ``library`` is the program identity
(``cake_fmha_det_train_<20 hex>``), so a kernel swap renames it.  ``MODULES``
is a literal table (the exporter and the manifest checker read it with
``ast.literal_eval``).

The stages of the three-kernel routes (the planes route's builds, below,
aside), in launch order: ``bwd_pre`` (``dPsum = rowsum(O * dO)``, ``LSE *
log2(e)``, the cleared FP32 dQ accumulator, and the cleared turn words
``dQ_turn`` and work ticket ``dQ_ticket``), ``bwd_main`` (per key block: S,
P, dP and dS against every query block, dK and dV stored once, the dQ tiles
added into the FP32 accumulator) and ``bwd_post`` (``dQ = bf16(acc *
softmax_scale)`` in the layout of Q).  The main kernel's CTAs take work
tickets from ``dQ_ticket`` in one order, and each query tile's dQ adds wait
for their turn in ``dQ_turn``: the dQ tiles of the key blocks of one head
reach the accumulator in the order of the key blocks, so dq, dk and dv are
bitwise reproducible run to run.  The tickets walk the heads in L2 sections
of balanced widths (:func:`det_sections`).  A complete main launch leaves
every turn word and the ticket at 0, and the preprocess clears them, so one
``dQ_turn`` / ``dQ_ticket`` pair serves one call in flight at a time.  Each
of these launches is a plain stream-ordered launch: nothing cooperative, no
PDL.  Each of these kernels runs on the grid ``(S / 128, H, B)``: S is the
query length for ``bwd_pre`` and ``bwd_post`` and the key length for
``bwd_main``.

The pair route (head dimension 128, a key length that is a multiple of 256, and
either at least as many queries as keys with ``B * H`` and the key length in a
region of ``PAIR_REGIONS`` for the architecture and mask, or no mask and fewer
queries than keys within the bounds of ``PAIR_FEWER_QUERIES`` for the
architecture): the main stage is the 2-CTA kernel (``bwd_main_2cta`` /
``bwd_main_2cta_causal``, clusters of two CTAs along x: one CTA pair per 256
keys), which adds the dQ tiles in the pair-row order, one turn per CTA pair,
and the postprocess is the build that reads that order (``bwd_post_pair``).
The two change together: the other postprocess would read the pair-row order
as the tile order.  :func:`variant` picks the route of a call.  Every record
ships for the three architectures.

The 1-CTA main kernel ships in two turn-release forms: the immediate records
``bwd_main[_hd64][_causal]`` and their delayed records
``bwd_main[_hd64][_causal]_delayed`` (``turn_release="behind"``: a CTA passes
a query tile's turn on behind its first adds of the next tile).
:func:`variant` takes the delayed form for a 1-CTA call whose main grid lies
in the release band of ``RELEASE_WAVES`` (:func:`delayed_release`).  Both
forms add in the same order, so their bits are equal.  Where no band holds a
call (``sm_107a``, head dimension 128) the delayed records ship and no call
takes them.

The causal 1-CTA main kernel also ships its turn-scout records
``bwd_main[_hd64]_causal[_delayed]_scout``, one per release form: a scout
warp polls each query tile's turn word ahead of the thread that issues the
tile's dQ adds and hands the turn over through shared memory, so the poll
leaves the issuing thread's per-tile path.  The ranks, the turn words, the
release form and the order of every tile's adds are those of the record
without the ``_scout`` suffix, so the bits are equal.  :func:`variant` takes
the scout form for a causal 1-CTA call with at least ``SCOUT_LEAST_KV`` keys
on ``SCOUT_ARCHES`` (``sm_100a``, ``sm_103a`` and ``sm_107a``, measured on
GB200, GB300 and VR200).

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
``FUSED_REGION`` and for a causal call (``Sq == Skv``) inside one of the
pieces of ``FUSED_CAUSAL_REGION``; every other call takes the route of
:func:`variant`.  Inside a piece of ``FUSED_LPT_REGION`` the call takes the
``FUSED_LPT_OF`` record instead (``bwd_fused_lpt``,
``bwd_fused_hd64_k3v2_lpt``, ``bwd_fused_causal_lpt``,
``bwd_fused_hd64_causal_lpt``): the same CTAs launched longest walk first,
each over the same blocks in the same order, so it writes the bits of the
``FUSED_OF`` record.  A call without the mask outside the region but inside a
piece of ``FUSED_LPT_BEYOND`` takes the ``FUSED_LPT_OF`` record too, in place
of its 1-CTA route.  No ``RECORD_OF`` variant and no host sequence names a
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
the record; it is the non-deterministic package's program.

The planes route (head dimension 128, no mask, a key length that is a
multiple of 256): :func:`planes_variant` gives a call of ``DD_WIDE``, or a
call inside a box of ``DD_S_REGION`` or a piece of ``DD_REGION``, for its
architecture the variant ``(128, False, True, "planes", S, W)``, and the
backend reads it before
:func:`fused_record`; a call whose ``(B * H, Sq, Skv)`` is in ``DD_EXCLUDED``
takes the route of :func:`fused_record` instead.  It
runs three launches.  ``bwd_pre_dqplanes`` makes ``LSE * log2(e)`` and
``dPsum`` and clears the ``ARRIVE_WORDS`` arrival words of each query tile in
``dQ_arrive``.  The 2-CTA main kernel's planes build
(``bwd_main_2cta_dqplanes[_qsplit<S>]``: one CTA pair per 256 keys and per
range, the query tiles walked in S ranges) stores each pair's FP32 dQ partial
of a query tile once into that pair's plane of ``dQ_part`` and counts it in
the tile's arrival words; for S > 1 it writes FP32 dK and dV partials of each
range in place of dK and dV.  The postprocess's planes build
(``bwd_post_dqplanes``, ``bwd_post_dqplanes_slice16`` or
``bwd_post_dqplanes_qsplit<S>``: a 1-D grid of fold slices of W columns)
waits until a tile's words reach the pair count ``Np = Skv / 256``, writes
``dQ = BF16(scale * ((P_0 + P_1) + ... + P_{Np-1}))``, the planes added in
pair order, and leaves the words at the pair count; for S > 1 it also folds the dK
and dV partials in range order.  The postprocess is a programmatic dependent
launch (PDL: ``launch["use_pdl"]`` True, on these five records only) of the
main kernel: it may start before the main kernel ends and fold the finished
tiles on the SMs the main kernel leaves idle, which changes the time only.
Each dQ element is one sum in one order, read only after all its planes are
stored, so dq, dk and dv are bitwise identical run to run.  The workspace of
a call: ``dq_part`` (FP32, ``2 * B * H * Sq * Skv`` bytes, at most
``DD_WORKSPACE_CAP``, 512 MiB: a call with more takes another route, but the
three ``sm_107a`` calls of ``DD_WIDE``, whose planes need 1 GiB each and,
with their dK and dV partials, about 1.06 GiB of workspace), ``dq_arrive``
(``ARRIVE_WORDS * B * H * Sq / 128`` int32 words), ``lse_log2`` and ``dpsum``,
and for S > 1 ``dk_part`` and ``dv_part`` (FP32 ``[B * S, Skv, H, D]``
each).  Each buffer is written before it is read: the preprocess clears the
arrival words and the postprocess leaves them at the pair count, so one
``dq_arrive`` serves one call in flight at a time.  S (the listed S of a
call of ``DD_WIDE``, the box's inside a box of ``DD_S_REGION``, else
:func:`planes_split`) and W (16 columns for one
query tile, else 32) come from the shape and the architecture only, never
from the SM count.
The three records launch only through the variant's host sequence.  The
boxes and pieces of the three architectures are measured on GB200
(``sm_100a``), GB300 (``sm_103a``) and VR200 (``sm_107a``), the calls of
``DD_WIDE`` on VR200.

The accumulator postprocess (``bwd_post``, ``bwd_post_hd64``,
``bwd_post_pair``), the one-launch backward and the one-key-block main kernel
run in one fixed order in the non-deterministic package too: their records
here are the same programs.  The
regions and bands of the three architectures are measured with this package's
programs on GB200 (``sm_100a``, 152 SMs), GB300 (``sm_103a``, 152 SMs) and
VR200 (``sm_107a``, 212 SMs).
"""

from __future__ import annotations

from typing import Any

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY = {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
HEAD_DIMS = (64, 128)
# Rows of a query block and of a key block; the sequence lengths are multiples of it.
BLOCK = 128
PACKAGE = "cake_pplx._backends.cake_fmha_det_train"
LIBRARY_PREFIX = "cake_fmha_det_train"
MANIFEST = "build.json"

# The stages: the three of one three-kernel backward call, in launch order,
# then the one-launch backward.
STAGES = ("bwd_pre", "bwd_main", "bwd_post", "bwd_fused")

MODULES: dict[str, dict[str, Any]] = {
    "bwd_pre": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "O"], ["buffer", "dO"], ["buffer", "LSE"], ["buffer", "LSE_log2"], ["buffer", "dPsum"], ["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["parameter", "seqlen_q"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_76bf62eb09825432e5a5",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_76bf62eb09825432e5a5",
        "stage": "bwd_pre",
    },
    "bwd_pre_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "O"], ["buffer", "dO"], ["buffer", "LSE"], ["buffer", "LSE_log2"], ["buffer", "dPsum"], ["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["parameter", "seqlen_q"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_9dbbe7b5ba5e11903124",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_9dbbe7b5ba5e11903124",
        "stage": "bwd_pre",
    },
    "bwd_main": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_9ebbb8158875076d537d",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_9ebbb8158875076d537d",
        "stage": "bwd_main",
    },
    "bwd_main_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_e1ecdf1edfd40cd34086",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_e1ecdf1edfd40cd34086",
        "stage": "bwd_main",
    },
    "bwd_main_causal_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_8b848a52bc2341272d19",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_8b848a52bc2341272d19",
        "stage": "bwd_main",
    },
    "bwd_main_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_4d7cfdfe3e7bce780b53",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_4d7cfdfe3e7bce780b53",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_735a018721417fe442de",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_735a018721417fe442de",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_262cadaad46769cf0bfe",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_262cadaad46769cf0bfe",
        "stage": "bwd_main",
    },
    "bwd_main_delayed": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_b52d61f4dd831878638e",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_b52d61f4dd831878638e",
        "stage": "bwd_main",
    },
    "bwd_main_causal_delayed": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_e4e367827cedf7a8a641",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_e4e367827cedf7a8a641",
        "stage": "bwd_main",
    },
    "bwd_main_causal_delayed_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_99882da0a56921660d79",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_99882da0a56921660d79",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_delayed": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_3bc4efd515d00f00d4b8",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_3bc4efd515d00f00d4b8",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal_delayed": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_f04f35986f6dff8c0324",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_f04f35986f6dff8c0324",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal_delayed_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_c443f713b65472689f5e",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_c443f713b65472689f5e",
        "stage": "bwd_main",
    },
    "bwd_main_causal_scout": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_b8abdac009cceee9babd",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_b8abdac009cceee9babd",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal_scout": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_37defd200c652c16c3b8",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_37defd200c652c16c3b8",
        "stage": "bwd_main",
    },
    "bwd_main_causal_delayed_scout": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_abf8b0f87b37a308b7cf",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 232064,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_abf8b0f87b37a308b7cf",
        "stage": "bwd_main",
    },
    "bwd_main_hd64_causal_delayed_scout": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_kv_blocks"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_07765e53935110dd2aad",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182912,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_07765e53935110dd2aad",
        "stage": "bwd_main",
    },
    "bwd_main_2cta": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_e2bd862e7fca3d0070b8",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231552,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_e2bd862e7fca3d0070b8",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_0f08d61c461047a72e83",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231552,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_0f08d61c461047a72e83",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_causal_dkvf32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ_turn"], ["buffer", "dQ_ticket"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["parameter", "det_wide_heads"], ["parameter", "det_wide_width"], ["parameter", "det_width"], ["parameter", "det_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_0a2985eb6b982a9d386d",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231552,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_0a2985eb6b982a9d386d",
        "stage": "bwd_main",
    },
    "bwd_post": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_465f6043909255815e00",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 65536,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_465f6043909255815e00",
        "stage": "bwd_post",
    },
    "bwd_post_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_7057c4c605e7b2cc2436",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 32768,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_7057c4c605e7b2cc2436",
        "stage": "bwd_post",
    },
    "bwd_post_pair": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_accum"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_1a125639d68d30b57111",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 65536,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_1a125639d68d30b57111",
        "stage": "bwd_post",
    },
    "bwd_fused": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_956bb8b5689c91f2dafe",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_956bb8b5689c91f2dafe",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_535529048441929389ae",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_535529048441929389ae",
        "stage": "bwd_fused",
    },
    "bwd_fused_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_45471caca3efd9427760",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_45471caca3efd9427760",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64_causal": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_38ec1d22736060c57a93",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_38ec1d22736060c57a93",
        "stage": "bwd_fused",
    },
    "bwd_fused_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_cd67365c509fcca4994e",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_cd67365c509fcca4994e",
        "stage": "bwd_fused",
    },
    "bwd_fused_causal_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_45adf827c67566f56260",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 199168,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_45adf827c67566f56260",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64_causal_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_506d4b25d44697e7c83a",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_506d4b25d44697e7c83a",
        "stage": "bwd_fused",
    },
    "bwd_fused_hd64_k3v2_lpt": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ"], ["buffer", "LSE"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_n_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_99438ef4c51f1e1d054d",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 117248,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_99438ef4c51f1e1d054d",
        "stage": "bwd_fused",
    },
    "bwd_main_hd64_direct": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "dQ_out"], ["buffer", "LSE_gmem"], ["buffer", "O_gmem"], ["buffer", "dO_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_d85997650e64a04a97d0",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 182784,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_d85997650e64a04a97d0",
        "stage": "bwd_main",
    },
    "bwd_pre_dqplanes": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "O"], ["buffer", "dO"], ["buffer", "LSE"], ["buffer", "LSE_log2"], ["buffer", "dPsum"], ["buffer", "dQ_arrive"], ["parameter", "seqlen_q"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_f1d2109df2e1aa76155d",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_f1d2109df2e1aa76155d",
        "stage": "bwd_pre",
    },
    "bwd_main_2cta_dqplanes": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "dK_gmem"], ["buffer", "dV_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_f54ff0f34bdb4d71fa46",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_f54ff0f34bdb4d71fa46",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_dqplanes_qsplit2": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_ac84a1e2c0a6dd06758a",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_ac84a1e2c0a6dd06758a",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_dqplanes_qsplit4": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_dc17f2981e9878b40156",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_dc17f2981e9878b40156",
        "stage": "bwd_main",
    },
    "bwd_main_2cta_dqplanes_qsplit8": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "LSE_log2_gmem"], ["buffer", "dPsum_gmem"], ["buffer", "Q"], ["buffer", "K"], ["buffer", "V"], ["buffer", "dO"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale_log2"], ["parameter", "num_m_blocks"], ["parameter", "num_heads"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_62af18edfe27ec20e7f6",
        "launch": {
            "block": (512, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 231424,
            "use_pdl": False,
        },
        "library": "cake_fmha_det_train_62af18edfe27ec20e7f6",
        "stage": "bwd_main",
    },
    "bwd_post_dqplanes": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["parameter", "num_m_blocks"], ["parameter", "num_bh"], ["parameter", "num_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_8551bcf2ff8bdc6f6825",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 66560,
            "use_pdl": True,
        },
        "library": "cake_fmha_det_train_8551bcf2ff8bdc6f6825",
        "stage": "bwd_post",
    },
    "bwd_post_dqplanes_slice16": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "dQ"], ["parameter", "seqlen_q"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["parameter", "num_m_blocks"], ["parameter", "num_bh"], ["parameter", "num_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_3e7157e357180ab1cc06",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 66560,
            "use_pdl": True,
        },
        "library": "cake_fmha_det_train_3e7157e357180ab1cc06",
        "stage": "bwd_post",
    },
    "bwd_post_dqplanes_qsplit2": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "dQ"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["parameter", "num_m_blocks"], ["parameter", "num_bh"], ["parameter", "num_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_1425d0ba67ab0810c7d0",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 66560,
            "use_pdl": True,
        },
        "library": "cake_fmha_det_train_1425d0ba67ab0810c7d0",
        "stage": "bwd_post",
    },
    "bwd_post_dqplanes_qsplit4": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "dQ"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["parameter", "num_m_blocks"], ["parameter", "num_bh"], ["parameter", "num_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_9053b45f65f51a890f0b",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 66560,
            "use_pdl": True,
        },
        "library": "cake_fmha_det_train_9053b45f65f51a890f0b",
        "stage": "bwd_post",
    },
    "bwd_post_dqplanes_qsplit8": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dQ_part"], ["buffer", "dQ_arrive"], ["buffer", "dQ"], ["buffer", "dK_part"], ["buffer", "dV_part"], ["buffer", "dK"], ["buffer", "dV"], ["parameter", "seqlen_q"], ["parameter", "seqlen_kv"], ["parameter", "softmax_scale"], ["parameter", "num_heads"], ["parameter", "num_m_blocks"], ["parameter", "num_bh"], ["parameter", "num_pairs"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_fmha_det_train_a9f1a8f7c06a33c7be3b",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 66560,
            "use_pdl": True,
        },
        "library": "cake_fmha_det_train_a9f1a8f7c06a33c7be3b",
        "stage": "bwd_post",
    },
}

# (head dim, causal, pair) -> the records of the three stages, in launch order.
# The preprocess depends on the head dimension only; the postprocess reads the
# dQ accumulator in the order of the variant's main stage: the pair-row order
# of the 2-CTA main kernels (``pair`` True, head dimension 128 only) or the
# tile order of the others.  A key (head dim, causal, pair, "delayed") names
# the 1-CTA route with the main kernel's delayed release form
# (:func:`variant`).  A key (head dim, True, False, "scout") or (head dim,
# True, False, "delayed", "scout") names the causal 1-CTA route with the
# main kernel's turn-scout build of that release form: the same ranks, adds
# and bits, the turns polled by a scout warp (:func:`variant`).  A key (128,
# False, True, "planes", S, W) names the planes route: the preprocess that
# clears the arrival words, the 2-CTA main kernel's planes build of
# ``q_split`` S and the postprocess's planes build of S that folds W columns
# per slice (16 for S = 1 only).
RECORD_OF: dict[tuple[Any, ...], tuple[str, str, str]] = {
    (128, False, False): ("bwd_pre", "bwd_main", "bwd_post"),
    (128, True, False): ("bwd_pre", "bwd_main_causal", "bwd_post"),
    (64, False, False): ("bwd_pre_hd64", "bwd_main_hd64", "bwd_post_hd64"),
    (64, True, False): ("bwd_pre_hd64", "bwd_main_hd64_causal", "bwd_post_hd64"),
    (128, False, True): ("bwd_pre", "bwd_main_2cta", "bwd_post_pair"),
    (128, True, True): ("bwd_pre", "bwd_main_2cta_causal", "bwd_post_pair"),
    (128, False, False, "delayed"): ("bwd_pre", "bwd_main_delayed", "bwd_post"),
    (128, True, False, "delayed"): ("bwd_pre", "bwd_main_causal_delayed", "bwd_post"),
    (64, False, False, "delayed"): ("bwd_pre_hd64", "bwd_main_hd64_delayed", "bwd_post_hd64"),
    (64, True, False, "delayed"): ("bwd_pre_hd64", "bwd_main_hd64_causal_delayed", "bwd_post_hd64"),
    (128, True, False, "scout"): ("bwd_pre", "bwd_main_causal_scout", "bwd_post"),
    (64, True, False, "scout"): ("bwd_pre_hd64", "bwd_main_hd64_causal_scout", "bwd_post_hd64"),
    (128, True, False, "delayed", "scout"): ("bwd_pre", "bwd_main_causal_delayed_scout", "bwd_post"),
    (64, True, False, "delayed", "scout"): ("bwd_pre_hd64", "bwd_main_hd64_causal_delayed_scout", "bwd_post_hd64"),
    (128, False, True, "planes", 1, 32): ("bwd_pre_dqplanes", "bwd_main_2cta_dqplanes", "bwd_post_dqplanes"),
    (128, False, True, "planes", 1, 16): ("bwd_pre_dqplanes", "bwd_main_2cta_dqplanes", "bwd_post_dqplanes_slice16"),
    (128, False, True, "planes", 2, 32): (
        "bwd_pre_dqplanes",
        "bwd_main_2cta_dqplanes_qsplit2",
        "bwd_post_dqplanes_qsplit2",
    ),
    (128, False, True, "planes", 4, 32): (
        "bwd_pre_dqplanes",
        "bwd_main_2cta_dqplanes_qsplit4",
        "bwd_post_dqplanes_qsplit4",
    ),
    (128, False, True, "planes", 8, 32): (
        "bwd_pre_dqplanes",
        "bwd_main_2cta_dqplanes_qsplit8",
        "bwd_post_dqplanes_qsplit8",
    ),
}

# variant -> the host sequence of the variant: one library whose ``run`` launches the three records
# RECORD_OF names for it, in order, in one host call.  Derived by the exporter.
SEQUENCES: dict[tuple[Any, ...], dict[str, Any]] = {
    (128, False, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_8836fb10edcd77625d2b",
        "records": ("bwd_pre", "bwd_main", "bwd_post"),
    },
    (128, True, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_cea8259c713b4d222cf1",
        "records": ("bwd_pre", "bwd_main_causal", "bwd_post"),
    },
    (64, False, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_c287f9d32432d9ae8871",
        "records": ("bwd_pre_hd64", "bwd_main_hd64", "bwd_post_hd64"),
    },
    (64, True, False): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_a463b10461a26f1d26e9",
        "records": ("bwd_pre_hd64", "bwd_main_hd64_causal", "bwd_post_hd64"),
    },
    (128, False, True): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_37e2a93c5a0f92e55925",
        "records": ("bwd_pre", "bwd_main_2cta", "bwd_post_pair"),
    },
    (128, True, True): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_5c0428f293d296e28df4",
        "records": ("bwd_pre", "bwd_main_2cta_causal", "bwd_post_pair"),
    },
    (128, False, False, "delayed"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_0aa9b70650d4c1715b25",
        "records": ("bwd_pre", "bwd_main_delayed", "bwd_post"),
    },
    (128, True, False, "delayed"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_f8c5b29dcdd61f88f958",
        "records": ("bwd_pre", "bwd_main_causal_delayed", "bwd_post"),
    },
    (64, False, False, "delayed"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_97ab443f576f73c1b473",
        "records": ("bwd_pre_hd64", "bwd_main_hd64_delayed", "bwd_post_hd64"),
    },
    (64, True, False, "delayed"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_7b6b41662143388ed3a3",
        "records": ("bwd_pre_hd64", "bwd_main_hd64_causal_delayed", "bwd_post_hd64"),
    },
    (128, True, False, "scout"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_fcb222e06f695bdf0ad5",
        "records": ("bwd_pre", "bwd_main_causal_scout", "bwd_post"),
    },
    (64, True, False, "scout"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_8a68361b7d0a86ecb93f",
        "records": ("bwd_pre_hd64", "bwd_main_hd64_causal_scout", "bwd_post_hd64"),
    },
    (128, True, False, "delayed", "scout"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_b706c028f1995eefd8a0",
        "records": ("bwd_pre", "bwd_main_causal_delayed_scout", "bwd_post"),
    },
    (64, True, False, "delayed", "scout"): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_2a0df88077c54e540863",
        "records": (
            "bwd_pre_hd64",
            "bwd_main_hd64_causal_delayed_scout",
            "bwd_post_hd64",
        ),
    },
    (128, False, True, "planes", 1, 32): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_0b8b45381d2d225b22a0",
        "records": ("bwd_pre_dqplanes", "bwd_main_2cta_dqplanes", "bwd_post_dqplanes"),
    },
    (128, False, True, "planes", 1, 16): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_1f06aae6fb11b9fada38",
        "records": (
            "bwd_pre_dqplanes",
            "bwd_main_2cta_dqplanes",
            "bwd_post_dqplanes_slice16",
        ),
    },
    (128, False, True, "planes", 2, 32): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_58cf3f13ddb51180a2b0",
        "records": (
            "bwd_pre_dqplanes",
            "bwd_main_2cta_dqplanes_qsplit2",
            "bwd_post_dqplanes_qsplit2",
        ),
    },
    (128, False, True, "planes", 4, 32): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_0fbff6d2f788c1db8e12",
        "records": (
            "bwd_pre_dqplanes",
            "bwd_main_2cta_dqplanes_qsplit4",
            "bwd_post_dqplanes_qsplit4",
        ),
    },
    (128, False, True, "planes", 8, 32): {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "library": "cake_fmha_det_train_e1a62813f8c077234ffa",
        "records": (
            "bwd_pre_dqplanes",
            "bwd_main_2cta_dqplanes_qsplit8",
            "bwd_post_dqplanes_qsplit8",
        ),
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
# the same kernel, the same arithmetic in the same order (the dQ adds take the
# same turns), storing ``dK`` (times the softmax scale) and ``dV`` as FP32
# ``[B, Skv, H, D]`` where the record rounds them to BF16.  A causal call with
# ``dkv_fp32=True`` runs the variant's three records through the stage
# launchers with this record in place of the main one; no ``RECORD_OF``
# variant and no host sequence names it.  A turn-scout main record maps to the
# FP32 build of the record it keeps the bits of (the ``_scout`` suffix
# dropped): the FP32 builds have no scout form.
DKV_F32_OF: dict[str, str] = {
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


# The int32 words of one query tile's turn slot in ``dQ_turn``: the turn
# workspace of a call holds ``TURN_SLOT_WORDS * B * H * (Sq / BLOCK)`` words,
# and ``dQ_ticket`` one word.
TURN_SLOT_WORDS = 4
TICKET_WORDS = 1
# The bytes of Q, dO and dQ accumulator rows that one L2 section of heads
# keeps in L2 (BF16 Q and dO, FP32 accumulator: ``8 * D * Sq`` bytes a head).
DET_SECTION_BYTES = 50 * 2**20


def det_section_heads(batch: int, heads: int, seqlen_q: int, head_dim: int) -> int:
    """The most heads of one L2 section: the largest power of two of heads whose
    rows fit in ``DET_SECTION_BYTES``; at least 1 and at most ``batch * heads``."""
    fit = DET_SECTION_BYTES // (8 * head_dim * seqlen_q)
    return max(1, min(1 << max(fit.bit_length() - 1, 0), batch * heads))


def det_sections(batch: int, heads: int, seqlen_q: int, head_dim: int) -> tuple[int, int, int]:
    """The ticket sections of a deterministic main launch: the ``batch * heads``
    heads in ``ceil(batch * heads / G)`` sections of balanced widths, the wide
    ones first, as ``(wide_heads, wide_width, width)`` (G is
    :func:`det_section_heads`).  Heads ``[0, wide_heads)`` lie in sections of
    ``wide_width = width + 1`` heads and the rest in sections of ``width``
    heads.  The main kernels take the three as ``det_wide_heads``,
    ``det_wide_width`` and ``det_width``; the sections change the order of the
    work, never the order of a tile's dQ adds, so the bits do not depend on
    them."""
    count_heads = batch * heads
    count = -(-count_heads // det_section_heads(batch, heads, seqlen_q, head_dim))
    width = count_heads // count
    return (count_heads - width * count) * (width + 1), width + 1, width


# The 1-CTA main kernel's release forms: the immediate form passes a query
# tile's turn on right after the tile's adds, the delayed form behind the next
# tile's first adds.  ``RELEASE_WAVES`` gives the band ``(least, most)`` of the
# delayed form per (architecture, head dim, causal), or per (architecture,
# head dim) where both masks have the same band: a launch whose main grid
# holds more than ``least`` and at most ``most`` waves of resident CTAs
# (``MAIN_CTAS_PER_SM`` CTAs of the main kernel per SM: its shared memory)
# takes the delayed form, every other launch the immediate form; ``most``
# None bounds nothing, and an infinite ``least`` (``sm_107a``, head dim 128)
# puts no launch in the band: the immediate form only; the delayed records
# ship and no call takes them.  The bands are measured on GB200 (``sm_100a``,
# 152 SMs), GB300 (``sm_103a``, 152 SMs) and VR200 (``sm_107a``, 212 SMs):
# ``most`` is the wave count of the largest measured grid (3 decimals, rounded
# up).  A (head dim, causal) pair whose ``RECORD_OF`` has a key ``(D, causal,
# False, "delayed")`` has the delayed form; the others have the immediate form
# only.
RELEASE_WAVES: dict[tuple[Any, ...], tuple[float, float | None]] = {
    ("sm_100a", 128, False): (3, 855.579),
    ("sm_100a", 128, True): (8, 855.579),
    ("sm_100a", 64, False): (4, 862.316),
    ("sm_100a", 64, True): (8, 862.316),
    ("sm_103a", 128): (3, 855.579),
    ("sm_103a", 64, False): (4, 862.316),
    ("sm_103a", 64, True): (8, 862.316),
    ("sm_107a", 128): (float("inf"), None),
    ("sm_107a", 64, False): (8, 618.265),
    ("sm_107a", 64, True): (32, 618.265),
}
MAIN_CTAS_PER_SM = 1
DELAYED: frozenset[tuple[int, bool]] = frozenset(
    (key[0], key[1]) for key in RECORD_OF if len(key) == 4 and key[3] == "delayed"
)


def release_band(arch: str, D: int, causal: bool) -> tuple[float, float | None]:
    """The ``RELEASE_WAVES`` band of ``(arch, D, causal)``: its own entry, else
    the entry of ``(arch, D)``.  An unknown ``arch`` raises ``KeyError``."""
    band = RELEASE_WAVES.get((arch, D, bool(causal)))
    return band if band is not None else RELEASE_WAVES[(arch, D)]


def delayed_release(arch: str, D: int, causal: bool, batch: int, heads: int, seqlen_kv: int, sms: int) -> bool:
    """True when the 1-CTA main grid ``(seqlen_kv / BLOCK, heads, batch)``
    holds more CTAs than ``least`` and at most ``most`` waves of ``sms`` SMs
    with ``MAIN_CTAS_PER_SM`` resident CTAs each, ``(least, most)`` the
    :func:`release_band` of ``(arch, D, causal)``."""
    least, most = release_band(arch, D, causal)
    ctas = batch * heads * (seqlen_kv // BLOCK)
    wave = MAIN_CTAS_PER_SM * sms
    return ctas > least * wave and (most is None or ctas <= most * wave)


# The turn scout of the causal 1-CTA main kernel: in its ``_scout`` builds a
# scout warp polls each query tile's turn word ahead of the thread that issues
# the tile's dQ adds and hands the turn over through shared memory, so the
# poll leaves the issuing thread's per-tile path.  The ranks, the turn words,
# the release form and the order of every tile's adds are the build's
# without the scout, so the bits are the same.  ``SCOUTED`` holds the
# ``RECORD_OF`` keys with a scout form ``(*key, "scout")``: the causal 1-CTA
# variants in both release forms.  :func:`variant` takes the scout form on
# ``SCOUT_ARCHES`` for a call with at least ``SCOUT_LEAST_KV`` keys (16 key
# blocks), the domain where it was measured on GB200 (``sm_100a``), GB300
# (``sm_103a``) and VR200 (``sm_107a``).
SCOUTED: frozenset[tuple[Any, ...]] = frozenset(key[:-1] for key in RECORD_OF if key[-1] == "scout")
SCOUT_ARCHES: tuple[str, ...] = ("sm_100a", "sm_103a", "sm_107a")
SCOUT_LEAST_KV = 16 * BLOCK


# Architecture -> mask (``causal``) -> the regions of the pair route (:func:`variant`).  A region ``(least, most,
# length)`` holds the calls with ``least <= B * H`` (and ``B * H <= most`` unless ``most`` is None) and at least
# ``length`` keys; the regions route only calls with at least as many queries as keys.  The regions are measured with
# this package's programs on GB200, GB300 and VR200.  An empty tuple routes no call.
PAIR_REGIONS: dict[str, dict[bool, tuple[tuple[int, int | None, int], ...]]] = {
    "sm_100a": {False: ((1, 65, 1024), (1, None, 4096)), True: ((31, 65, 1792), (7, 65, 3840), (1, None, 8192))},
    "sm_103a": {False: ((1, 128, 1024), (1, None, 2048)), True: ((1, None, 4096),)},
    "sm_107a": {False: ((1, None, 2048),), True: ((1, None, 2048),)},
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
# least_q``, ``Skv >= least_kv`` and ``Skv <= most_per_q * Sq``.  The bounds are measured with this package's programs
# on GB200, GB300 and VR200.
PAIR_FEWER_QUERIES: dict[str, tuple[int, int, int, int] | None] = {
    "sm_100a": (7, 4096, 7936, 2),
    "sm_103a": (2, 2048, 4096, 4),
    "sm_107a": (2, 2048, 4096, 4),
}


def variant(
    D: int, causal: bool, *, batch: int, heads: int, seqlen_q: int, seqlen_kv: int, arch: str, sms: int
) -> tuple[Any, ...]:
    """The ``RECORD_OF`` key of a call on ``arch`` with ``sms`` SMs:
    ``(D, causal, pair)`` or ``(D, causal, False, "delayed")``, with
    ``"scout"`` appended for the turn-scout form.  ``pair`` is
    True for the pair route: head dimension 128, a key length that is a
    multiple of ``2 * BLOCK`` (a CTA pair of the 2-CTA main kernel covers two
    key blocks), and either at least as many queries as keys with
    ``batch * heads`` and ``seqlen_kv`` in a region of
    ``PAIR_REGIONS[arch][causal]``, or no mask and fewer queries than keys
    within the bounds ``PAIR_FEWER_QUERIES[arch]``.  A 1-CTA call of a
    ``(D, causal)`` in ``DELAYED`` whose main grid lies in its release band
    (:func:`delayed_release`) takes the delayed form.  A call on
    ``SCOUT_ARCHES`` with at least ``SCOUT_LEAST_KV`` keys whose key so far is
    in ``SCOUTED`` (causal, the 1-CTA route, either release form) takes its
    turn-scout form.  ``arch`` is one of
    ``ARCHES``; every argument after ``causal`` is keyword-only.  An unknown
    ``arch`` raises ``KeyError`` (the backend's ``device_arch`` raises
    ``RuntimeError`` for a device outside ``ARCHES`` before the call)."""
    causal = bool(causal)
    key: tuple[Any, ...] = _pair_key(
        D, causal, batch=batch, heads=heads, seqlen_q=seqlen_q, seqlen_kv=seqlen_kv, arch=arch
    )
    if not key[2] and (D, causal) in DELAYED and delayed_release(arch, D, causal, batch, heads, seqlen_kv, sms):
        key = (D, causal, False, "delayed")
    if arch in SCOUT_ARCHES and seqlen_kv >= SCOUT_LEAST_KV and key in SCOUTED:
        return (*key, "scout")
    return key


def _pair_key(
    D: int, causal: bool, *, batch: int, heads: int, seqlen_q: int, seqlen_kv: int, arch: str
) -> tuple[int, bool, bool]:
    """``(D, causal, pair)`` of a call (:func:`variant`, the release form aside)."""
    least = PAIR_LEAST[arch][causal]
    if seqlen_q < seqlen_kv:
        bounds = PAIR_FEWER_QUERIES[arch]
        if D != 128 or causal or bounds is None or seqlen_kv % (2 * BLOCK):
            return (D, causal, False)
        least_count, least_q, least_kv, most_per_q = bounds
        pair = batch * heads >= least_count and seqlen_q >= least_q and least_kv <= seqlen_kv <= most_per_q * seqlen_q
        return (D, causal, pair)
    if D != 128 or least is None or seqlen_kv < least or seqlen_kv % (2 * BLOCK):
        return (D, causal, False)
    count = batch * heads
    for low, high, length in PAIR_REGIONS[arch][causal]:
        if low <= count and (high is None or count <= high) and seqlen_kv >= length:
            return (D, causal, True)
    return (D, causal, False)


# (architecture, head dim) -> the region of the one-launch route there, or
# None (no call takes it): one or more pieces, each (max_ctas, s_max,
# skv_any, skv_per_sq).  A call without the mask is inside a piece when
# ``B * H * (Sq / 128 + Skv / 128) <= max_ctas`` (the CTAs of the one-launch
# grid), ``max(Sq, Skv) <= s_max`` and ``Skv <= skv_any`` or ``Skv <=
# skv_per_sq * Sq``, and inside the region when it is inside any of its
# pieces (:func:`fused_record`).  The regions are measured on GB200, GB300 and
# VR200.  Pieces may overlap, and their order does not change the route.
FUSED_REGION: dict[tuple[str, int], tuple[tuple[int, int, int, int], ...] | None] = {
    ("sm_100a", 128): (
        (306, 16512, 16512, 0),
        (645, 256, 256, 0),
        (642, 512, 256, 0),
        (648, 256, 256, 0),
        (648, 256, 128, 0),
        (654, 256, 128, 0),
        (648, 128, 128, 0),
        (654, 128, 128, 0),
    ),
    ("sm_100a", 64): (
        (258, 16512, 16512, 0),
        (528, 1024, 1024, 0),
        (612, 256, 128, 0),
        (616, 128, 128, 0),
        (624, 128, 128, 0),
        (615, 256, 128, 0),
    ),
    ("sm_103a", 128): (
        (288, 16384, 16384, 0),
        (257, 16512, 16512, 0),
        (528, 1024, 1024, 0),
        (387, 16384, 128, 0),
        (531, 1024, 128, 0),
        (530, 128, 128, 0),
        (540, 128, 128, 0),
    ),
    ("sm_103a", 64): (
        (258, 16512, 16512, 0),
        (528, 4096, 4096, 0),
        (530, 128, 128, 0),
        (540, 128, 128, 0),
    ),
    ("sm_107a", 128): (
        (480, 16384, 16384, 0),
        (512, 8192, 8192, 0),
        (1024, 2048, 2048, 0),
        (832, 4096, 2048, 1),
    ),
    ("sm_107a", 64): (
        (768, 16384, 16384, 0),
        (1152, 8192, 8192, 0),
    ),
}

# (architecture, head dimension) -> the region of the one-launch route for a
# causal call there, or None (no causal call takes it): one or more pieces,
# each (least_ctas, most_ctas, least_s, most_s).  A causal call (top-left
# mask, ``Sq == Skv == S``) is inside a piece when ``least_ctas <= B * H *
# (Sq / 128 + Skv / 128) <= most_ctas`` (the CTAs of the one-launch grid) and
# ``least_s <= S <= most_s`` (a lower bound of 0 bounds nothing), and inside
# the region when it is inside any of its pieces (:func:`fused_record`).  The
# regions are measured on GB200, GB300 and VR200.  The pieces may overlap, and
# their order does not change the route.
FUSED_CAUSAL_REGION: dict[tuple[str, int], tuple[tuple[int, int, int, int], ...] | None] = {
    ("sm_100a", 128): (
        (0, 258, 0, 16512),
        (0, 520, 0, 256),
        (0, 2436, 256, 256),
        (0, 8192, 512, 512),
        (0, 528, 0, 1024),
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
    ("sm_100a", 64): (
        (0, 258, 0, 16512),
        (0, 528, 0, 1024),
        (0, 768, 16384, 16384),
        (612, 612, 1152, 1152),
        (1060, 1060, 256, 256),
        (2436, 2436, 256, 256),
    ),
    ("sm_103a", 128): (
        (0, 258, 0, 16512),
        (0, 544, 0, 2048),
        (0, 512, 16384, 16384),
        (0, 2432, 0, 256),
        (912, 912, 384, 384),
        (918, 918, 384, 384),
        (2436, 2436, 256, 256),
        (3654, 3654, 384, 384),
        (2464, 2464, 256, 256),
    ),
    ("sm_103a", 64): (
        (0, 768, 0, 16512),
        (770, 770, 128, 128),
        (1540, 1540, 256, 256),
        (780, 780, 128, 128),
        (2436, 2436, 256, 256),
        (2432, 2432, 256, 256),
    ),
    ("sm_107a", 128): (
        (0, 264, 0, 16384),
        (0, 576, 0, 4096),
        (0, 2080, 0, 2048),
        (960, 960, 4096, 4096),
        (3392, 3392, 256, 256),
    ),
    ("sm_107a", 64): ((0, 768, 0, 16384), (0, 1056, 0, 2048)),
}

# (architecture, head dimension, causal) -> the pieces of the one-launch
# region where a call takes the ``FUSED_LPT_OF`` record, or None (no call
# takes it): each (least_ctas, most_ctas, least_sq, sq_per_skv, skv_per_sq).
# A call inside the region of its mask is inside a piece when ``least_ctas <=
# B * H * (Sq / 128 + Skv / 128) <= most_ctas`` (the CTAs of the one-launch
# grid), ``Sq >= least_sq``, ``Sq >= sq_per_skv * Skv`` and ``Skv >=
# skv_per_sq * Sq`` (a bound of 0 bounds nothing).  The pieces are measured
# on GB200 (``sm_100a``), GB300 (``sm_103a``) and VR200 (``sm_107a``); head
# dimension 64 without the mask has pieces on ``sm_103a`` only.  The pieces
# may overlap, and their order does not change the route.
FUSED_LPT_REGION: dict[tuple[str, int, bool], tuple[tuple[int, int, int, int, int], ...] | None] = {
    ("sm_100a", 128, False): (
        (160, 192, 1024, 2, 0),
        (288, 288, 256, 0, 8),
        (288, 640, 512, 4, 0),
        (192, 192, 512, 0, 2),
        (144, 144, 2048, 0, 8),
        (160, 160, 4096, 0, 4),
    ),
    ("sm_100a", 64, False): None,
    ("sm_100a", 128, True): ((256, 256, 512, 0, 0), (128, 128, 8192, 0, 0)),
    ("sm_100a", 64, True): ((256, 256, 2048, 0, 0),),
    ("sm_103a", 128, False): ((153, 301, 0, 2, 0), (0, 96, 0, 0, 2)),
    ("sm_103a", 64, False): ((0, 528, 0, 0, 3), (0, 528, 0, 2, 0)),
    ("sm_103a", 128, True): ((153, 2432, 512, 0, 0),),
    ("sm_103a", 64, True): ((153, 768, 512, 0, 0),),
    ("sm_107a", 128, False): (
        (288, 384, 2048, 2, 0),
        (288, 288, 256, 0, 8),
        (576, 640, 4096, 4, 0),
        (384, 384, 1024, 0, 2),
        (272, 272, 16384, 8, 0),
    ),
    ("sm_107a", 64, False): None,
    ("sm_107a", 128, True): ((288, 512, 3072, 0, 0), (960, 960, 4096, 0, 0)),
    ("sm_107a", 64, True): ((288, 768, 3072, 0, 0), (192, 192, 4096, 0, 0)),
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


# (architecture, head dimension) -> the pieces outside the one-launch region
# where a call without the mask takes the ``FUSED_LPT_OF`` record instead of
# the route of :func:`variant`, or None (no call): each (most_ctas, most_s,
# skv_per_sq).  A call outside the region is inside a piece when ``B * H * (Sq
# / 128 + Skv / 128) <= most_ctas``, ``max(Sq, Skv) <= most_s`` and ``Skv >=
# skv_per_sq * Sq``.  The head-dimension 64 pieces are measured on GB200
# (``sm_100a``), GB300 (``sm_103a``) and VR200 (``sm_107a``) against the 1-CTA
# route these calls take otherwise; head dimension 128 has none.
# The non-deterministic package has no such piece: its own routes serve these
# calls there.
FUSED_LPT_BEYOND: dict[tuple[str, int], tuple[tuple[int, int, int], ...] | None] = {
    ("sm_100a", 128): None,
    ("sm_100a", 64): ((2112, 16384, 4),),
    ("sm_103a", 128): None,
    ("sm_103a", 64): ((1056, 16384, 4),),
    ("sm_107a", 128): None,
    ("sm_107a", 64): ((2112, 16384, 16),),
}


def _lpt_beyond(arch: str, B: int, H: int, Sq: int, Skv: int, D: int) -> bool:
    """Whether a call without the mask outside the one-launch region is inside
    a piece of ``FUSED_LPT_BEYOND[(arch, D)]``.  Reads the shapes and the
    architecture only."""
    pieces = FUSED_LPT_BEYOND.get((arch, D))
    if pieces is None:
        return False
    ctas = B * H * (Sq // BLOCK + Skv // BLOCK)
    for most_ctas, most_s, skv_per_sq in pieces:
        if ctas <= most_ctas and max(Sq, Skv) <= most_s and Skv >= skv_per_sq * Sq:
            return True
    return False


def fused_record(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool) -> str | None:
    """The ``bwd_fused`` record of a call on ``arch`` (one of ``ARCHES``), or
    None: the call then takes the route of :func:`variant`.  The record is
    ``FUSED_OF[(D, causal)]`` when the call is inside the region of its mask.
    Without the mask: the region ``FUSED_REGION[(arch, D)]`` is not None and
    the call is inside any of its pieces: with ``(max_ctas, s_max, skv_any,
    skv_per_sq)`` the bounds of a piece, ``B * H * (Sq // BLOCK + Skv //
    BLOCK) <= max_ctas`` (the CTAs of the one-launch grid), ``max(Sq, Skv) <=
    s_max`` and ``Skv <= skv_any`` or ``Skv <= skv_per_sq * Sq``.  With the
    mask: ``Sq == Skv``, the region ``FUSED_CAUSAL_REGION[(arch, D)]`` is not
    None and the call is inside any of its pieces: with ``(least_ctas,
    most_ctas, least_s, most_s)`` the bounds of a piece, ``least_ctas <= B * H
    * (Sq // BLOCK + Skv // BLOCK) <= most_ctas`` and ``least_s <= Sq <=
    most_s``.  Inside a piece of ``FUSED_LPT_REGION[(arch, D, causal)]`` the
    record is ``FUSED_LPT_OF[(D, causal)]`` instead, the build that starts the
    longest walks first.  A call without the mask outside the region but
    inside a piece of ``FUSED_LPT_BEYOND[(arch, D)]`` takes that record too.
    Reads the shapes and the architecture only."""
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
    for max_ctas, s_max, skv_any, skv_per_sq in region:
        if B * H * (Sq // BLOCK + Skv // BLOCK) > max_ctas or max(Sq, Skv) > s_max:
            continue
        if Skv <= skv_any or Skv <= skv_per_sq * Sq:
            return FUSED_LPT_OF[(D, False)] if _lpt(arch, B, H, Sq, Skv, D, False) else record
    return FUSED_LPT_OF[(D, False)] if _lpt_beyond(arch, B, H, Sq, Skv, D) else None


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


# The planes route (head dimension 128, no mask): ``RECORD_OF[(128, False, True, "planes", S, W)]``, read before the
# one-launch route.  The int32 arrival words of one query tile in ``dQ_arrive``: a call holds ``ARRIVE_WORDS * B * H *
# (Sq / BLOCK)`` words.
ARRIVE_WORDS = 16
# The most bytes of the FP32 dQ planes ``dq_part`` of a call on the planes route: ``2 * B * H * Sq * Skv`` bytes (one
# plane of ``B * H * Sq * 128`` FP32 elements per 256 keys).  A call whose planes need more takes another route, but a
# call of ``DD_WIDE`` (below: three ``sm_107a`` calls, each 1 GiB of planes).  A constant of the package version, never
# a runtime setting: it decides the route of a call, never its bits there.
DD_WORKSPACE_CAP = 2**29
# The ``dq_part`` bytes up to which ``DD_CTAS[arch][0]`` bounds the main CTAs of a split call, else
# ``DD_CTAS[arch][1]`` (:func:`planes_split`).
DD_SMALL = 64 * 2**20
# Architecture -> the most CTAs of the main grid ``(Skv / 128, H, B * S)`` of a call split along the queries, for at
# most ``DD_SMALL`` bytes of planes and for more, or None (:func:`planes_split` splits no call there).  Constants of
# the architecture, never the SM count of the device.
DD_CTAS: dict[str, tuple[int, int] | None] = {"sm_100a": (136, 128), "sm_103a": (144, 136), "sm_107a": (192, 176)}
# Architecture -> the pieces of the planes region, or None (no piece): each ``(bh_lo, bh_hi, sq_lo, sq_hi, skv_lo,
# skv_hi)``, inclusive bounds of ``B * H``, ``Sq`` and ``Skv``, measured on GB200 (``sm_100a``), GB300 (``sm_103a``)
# and VR200 (``sm_107a``); a call inside a piece takes the S of :func:`planes_split` (a box of ``DD_S_REGION`` is read
# first), and a call whose ``(B * H, Sq, Skv)`` is in ``DD_EXCLUDED`` takes no planes route.  The pieces may overlap,
# and their order does not change the route.
DD_REGION: dict[str, tuple[tuple[int, int, int, int, int, int], ...] | None] = {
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
# Architecture -> the boxes of the planes route with a measured ``q_split``, or None (no box): each ``(S, bh_lo,
# bh_hi, sq_lo, sq_hi, skv_lo, skv_hi)``, S and the inclusive bounds of ``B * H``, ``Sq`` and ``Skv``.  A call of the
# planes route's shape (head dimension 128, no mask, ``Sq`` a multiple of 128 and ``Skv`` of 256, at most
# ``DD_WORKSPACE_CAP`` bytes of planes) inside a box takes the planes variant of the box's S, read before
# ``DD_REGION`` and :func:`planes_split`.  The cut boxes, first in the entry of each architecture, are cut to the
# measured lattice of each architecture, measured on GB200 (``sm_100a``), GB300 (``sm_103a``) and VR200 (``sm_107a``):
# the lattice points are the combinations of the ``B * H``, ``Sq`` and ``Skv`` values of the measured calls of the
# planes route's shape, and every lattice point inside a cut box is a measured call that was faster at the box's S than
# on its route of 0.2.1 in every paired round, with CUDA graphs and eager (where more S were, the S of the smallest
# geometric mean of the paired time ratios).  No lattice point without a reading, and no call of the measurement that
# lost, gave no reading or was not gated, lies inside a cut box.  Calls between lattice points inside a cut box are not
# measured and take the box's S.  A call that the release A/B measured slower than on its route of 0.2.1 cuts its box
# too: the box leaves out the call and the calls between its neighbouring lattice points (on ``sm_100a`` the lattice
# point ``(2, 1024, 1792)``; on ``sm_107a`` the lattice point ``(5, 1024, 2048)`` and the calls between
# ``(4, 2048, 3072)`` and ``(4, 4096, 3072)``).  The point boxes that follow them each hold one size ``(B * H, Sq,
# Skv)`` (``bh_lo == bh_hi``, ``sq_lo == sq_hi``, ``skv_lo == skv_hi``), outside every cut box, measured on 0.3.3 with
# the planes route forced at the box's S: faster than on its route of 0.3.3 in every paired round, with CUDA graphs and
# eager, in four runs, and in no round faster than the non-deterministic backward beyond the timing noise.  Two boxes
# of different S never overlap, so their order does not change the route, and each S leaves at least four query tiles
# per range (``Sq >= 512 * S`` in every box).  Constants of the package version, never runtime settings.
DD_S_REGION: dict[str, tuple[tuple[int, int, int, int, int, int, int], ...] | None] = {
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
# Architecture -> the sizes ``(B * H, Sq, Skv)`` inside a piece of ``DD_REGION`` whose calls take the route of
# :func:`fused_record` instead of the planes route, or None (no size): each was faster on its longest-walk-first
# record than on the planes route in every paired round, with CUDA graphs and eager, measured on VR200 (``sm_107a``)
# as one batch of ``B * H`` heads.  A call of such a size takes that route in any batch split of its heads, as every
# planes and one-launch table reads ``B * H``; a call of another size keeps its route.  No box of ``DD_S_REGION``
# holds them.
DD_EXCLUDED: dict[str, tuple[tuple[int, int, int], ...] | None] = {
    "sm_100a": None,
    "sm_103a": None,
    "sm_107a": (
        (3, 8192, 4096),
        (4, 8192, 3072),
        (8, 4096, 1792),
    ),
}
# Architecture -> the calls ``(B * H, Sq, Skv): S`` that take the planes variant of q_split S although their planes need
# more than ``DD_WORKSPACE_CAP`` bytes, or None (no call); :func:`planes_variant` reads it before the cap, the boxes and
# the pieces.  Each call was faster at its S than on its route of 0.2.2 in every paired round, with CUDA graphs and
# eager, and not slower than the fastest cuDNN plan in any round, measured on VR200 (``sm_107a``) as one batch of
# ``B * H`` heads (of such S, the fastest with CUDA graphs); a call of such a size takes it in any batch split of its
# heads.  Each needs ``2**30`` bytes (1 GiB) of ``dq_part`` and, at its S, 64 MiB of dK and dV partials: 1088 to 1090
# MiB of workspace per call on VR200, where its route of 0.2.2 takes 16 to 130 MiB.  The route never depends on free
# memory: a call whose workspace cannot be allocated raises, it takes no other route.  Constants of the package version.
DD_WIDE: dict[str, dict[tuple[int, int, int], int] | None] = {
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
# The ``q_split`` values of the planes route's main kernel beyond 1, the largest first.
PLANES_SPLITS = (8, 4, 2)


def planes_split(arch: str, B: int, H: int, Sq: int, Skv: int) -> int:
    """The ``q_split`` S of a call on the planes route of ``arch`` outside every box of ``DD_S_REGION[arch]`` (a call
    inside a box takes the box's S): the largest s of ``PLANES_SPLITS`` with ``s <= Sq / 128 / 4`` (each range walks
    at least four query tiles) and ``2 * Np * B * H * s <= cap`` (the CTAs of the main grid, ``Np = Skv // 256``),
    else 1.  ``cap`` is ``DD_CTAS[arch][0]`` when the planes hold at most ``DD_SMALL`` bytes (``2 * B * H * Sq *
    Skv``), else ``DD_CTAS[arch][1]``; an architecture whose ``DD_CTAS`` entry is None splits no call.  Reads the
    shapes and the architecture only."""
    caps = DD_CTAS[arch]
    if caps is None:
        return 1
    cap = caps[0] if 2 * B * H * Sq * Skv <= DD_SMALL else caps[1]
    m_blocks = Sq // BLOCK
    pairs = Skv // (2 * BLOCK)
    for split in PLANES_SPLITS:
        if 4 * split <= m_blocks and 2 * pairs * B * H * split <= cap:
            return split
    return 1


def planes_variant(arch: str, B: int, H: int, Sq: int, Skv: int, D: int, causal: bool) -> tuple[Any, ...] | None:
    """The ``RECORD_OF`` key ``(128, False, True, "planes", S, W)`` of a call on ``arch`` (one of ``ARCHES``) that
    takes the planes route, or None: the call then takes the route of :func:`fused_record` and :func:`variant`.  A
    call takes the route when ``D == 128``, it has no mask, ``Sq`` is a multiple of 128 and ``Skv`` of 256, and either
    ``(B * H, Sq, Skv)`` is a call of ``DD_WIDE[arch]`` (read first: its listed S, whatever its planes bytes) or its
    planes hold at most ``DD_WORKSPACE_CAP`` bytes (``2 * B * H * Sq * Skv``) and ``(B * H, Sq, Skv)`` is inside a
    box of ``DD_S_REGION[arch]`` (S is the box's) or, ``(B * H, Sq, Skv)`` not in ``DD_EXCLUDED[arch]``, inside a
    piece of ``DD_REGION[arch]`` (S is :func:`planes_split`); the boxes are read before the pieces, and a table that is
    None holds no call.  W, the columns of a fold slice of the postprocess, is 16 for a call of one query tile
    (``Sq <= 128``), else 32.  Reads the shapes and the architecture only, never the SM count."""
    if D != 128 or causal or Sq % BLOCK or Skv % (2 * BLOCK):
        return None
    count = B * H
    width = 16 if Sq <= BLOCK else 32
    wide = (DD_WIDE.get(arch) or {}).get((count, Sq, Skv))
    if wide is not None:
        return (128, False, True, "planes", wide, width)
    if 2 * B * H * Sq * Skv > DD_WORKSPACE_CAP:
        return None
    for split, bh_lo, bh_hi, sq_lo, sq_hi, skv_lo, skv_hi in DD_S_REGION.get(arch) or ():
        if bh_lo <= count <= bh_hi and sq_lo <= Sq <= sq_hi and skv_lo <= Skv <= skv_hi:
            return (128, False, True, "planes", split, width)
    region = DD_REGION.get(arch)
    if region is None or (count, Sq, Skv) in (DD_EXCLUDED.get(arch) or ()):
        return None
    for bh_lo, bh_hi, sq_lo, sq_hi, skv_lo, skv_hi in region:
        if bh_lo <= count <= bh_hi and sq_lo <= Sq <= sq_hi and skv_lo <= Skv <= skv_hi:
            return (128, False, True, "planes", planes_split(arch, B, H, Sq, Skv), width)
    return None
