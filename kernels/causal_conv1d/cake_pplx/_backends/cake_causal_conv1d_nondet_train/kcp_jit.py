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

Host plan and loader glue of the Cake context-parallel (KCP) packed width-4
depthwise causal convolution + SiLU training kernels of the non-deterministic
package (SM100 / SM103 / SM107): the halo-aware programs the KCP host flow
(:mod:`.kcp`) launches, recorded beside the zero-history registry
:mod:`.cake_jit`, whose tables this module never touches.

Every module below is one mechanically exported production build: a CUDA
device translation unit plus a tvm-ffi binding compiled together for exactly
one architecture.  ``MODULES`` and ``ROUTES`` carry the host plan only, in the
vocabulary of :mod:`.cake_jit`: the kernel's ``library`` stem, the
architectures it is delivered for, its launch record, grid rule, workspace
rule, selection rule and the kernel-parameter -> logical-argument map.  What to
compile -- sources, digests, nvcc flags -- is recorded once in ``build.json``
next to this file (its entries sit beside the zero-history entries);
:mod:`.cake_build` serves the library ``<library>_<arch>`` from a prebuilt
``aot/`` file when a builder compiled it and otherwise through the package's JIT
(``_cake_pplx_jit``) from the same sources and flags, verifying every source digest first.

The routes of an architecture are the three KCP kinds of the det package
(``cake_pplx.cake_causal_conv1d_det_train_kcp``): ``kcp_fwd``
(this package's copy of the det KCP forward: ``y`` and the fragments' history
rows ``hist``), ``kcp_bwd_head`` (this package's copy of the det head program:
the head-row derivatives ``dpre_head`` every consumer fragment sends back;
grid :func:`head_grid`) and ``kcp_bwd`` (the fallback program and the
big-channel ``_st8`` program, selected by the det channel rule).  Neither copy
has a cross-CTA reduction, so their outputs are the det programs' bits.  The
``kcp_bwd`` programs are the det KCP backward bodies with the accumulator
reduction of this package: ONE ORDINARY launch (``occupancy`` grid of
``ctas_per_sm x SM count`` CTAs, no cooperative attribute, no grid barrier)
writes ``dx`` (the received ``dpre_tail`` rows folded in before the one BF16
rounding: the det program's bits) and the rank-local FP32 ``dweight``
partial, which every CTA adds into the FP32 accumulator ``acc`` (``[C, 4]``)
before its channel tile's last CTA (a ticket on ``work``, uint32
``[n_ch_tiles]``) stores ``dw`` and zeroes the tile's accumulators and
counter.  So ``acc`` / ``work`` are zero before and after every launch; only
the run-to-run bits of ``dweight`` are relaxed.

Two more routes carry the overlapped backward the host runs for up to
:data:`DYN_MAX_CHANNELS` channels (:data:`ROUTE_KINDS`; :data:`KINDS` stays the
det package's three): ``kcp_bwd_dyn``, ONE ORDINARY launch of
:func:`dyn_plan`'s ``n_ctas`` CTAs that runs while the halo exchange is in
flight, every ``tail_row_off`` entry ``-1`` (``dx`` of every row, a fragment's
last rows as at a document end, and the rank's FP32 ``dweight`` partial, whose
CTAs take their units of tokens from lanes, from the back of other lanes and
from the CTAs they cancel through Cluster Launch Control, and add their runs
into ``DW_COPIES`` (the rule's ``slots``) FP32 copies of the accumulators
``acc`` before each channel tile's last warp sums the copies, stores ``dw`` and
zeroes them; its ``skip_row_off`` table names the fragments whose last
``min(3, len)`` rows it leaves unwritten: none with an all ``-1`` table, the
fragments with a tail row with ``tail_row_off``), and ``kcp_bwd_halo``,
launched once the exchanged ``dpre_tail`` rows arrived (grid
:func:`head_grid`), which writes the last ``min(3, len)`` rows of every
fragment with a tail row with the tail rows folded in, after the main program
on its stream or beside it on another when the main program leaves those
rows, so ``dx`` is the det program's bits on every row.  The main program's ``work``
words are the tiles' warp words ``tile_tk`` (``DYN_TILE_WORDS`` per tile of
:data:`DYN_TILE` channels), the claim words ``claims`` (``L``, one per lane)
and the departure word ``departs`` (one), all zero before and after every
launch (:func:`dyn_workspace_layout`).  The opt-in route ``kcp_bwd_dyn_pair``
(:data:`DYN_PAIR_KIND`, ``dweight_sum="fp32_pair"``) holds the main program's
FP32 hi/lo pair build: the same work plan, workspace and ``dx``, the copies of
a tile's ``dweight`` summed as an FP32 (hi, lo) pair and rounded once; the
host runs it in place of the ``kcp_bwd_dyn`` program, never by default.

One more route carries the two-launch forward's history-row program
(:data:`FWD_HALO_KIND`, ``kcp_fwd_halo``: this package's copy of the det
program of the det package's route of that name).  The host can run the
forward as a main program that reads no history row -- the zero-history
registry's single-rank forward program on the rank's fragments, or the
``kcp_fwd`` program with every ``hist_row_off`` entry ``-1`` -- launched before
or after the forward halo exchange is waited; after the wait this program
writes ``y`` of the first ``min(3, len)`` rows of every fragment with a history
row again from the received ``hist`` rows, with the ``kcp_fwd`` program's
instructions in its order, so ``y`` is the one-launch forward's bits.  Its grid
is the head program's rule, :func:`head_grid`.

The host plan reuses :mod:`.cake_jit`'s functions over a record (:func:`plan`,
:func:`launch_grid`, :func:`accumulator_layout`, :func:`channel_split`)
unchanged; the functions bound to the tables (:func:`route_modules`,
:func:`selected_modules`, :func:`workspace_record`, :func:`library_name`,
:func:`load`, :func:`run_module`) are spelled here over ``MODULES`` and
``ROUTES``.  The logical tensor names are :mod:`.cake_jit`'s plus the KCP
tables ``hist``, ``hist_row_off``, ``dpre_tail``, ``tail_row_off``,
``skip_row_off``, ``dpre_head`` and ``head_row_off``; the two ``CUtensorMap`` parameters
``x_map`` / ``dy_map`` of the TMA backward programs map onto ``x`` / ``dy``
(the binding encodes the descriptors from the tensors at every launch); the
scalars are :mod:`.cake_jit`'s.

The program names are ``cake_causal_conv1d_train_<20 hex>_kcp``: the copies of
the det forward, history-row and head programs take the det programs' identity
digits under this package's prefix, the backward programs the identity digests
of their own kernel module key.
"""

from __future__ import annotations

import functools
from typing import Any, Sequence

import tvm_ffi

from . import cake_build
from . import cake_jit as _zero_history
from .cake_jit import (  # noqa: F401  (re-exported: the host plan over a record is the zero-history one)
    ARCH_BY_CAPABILITY,
    ARCHES,
    CHANNEL_MULTIPLE,
    INT32_MAX,
    SELECT_KINDS,
    WIDTH,
    accumulator_layout,
    arch_for_capability,
    channel_split,
    launch_grid,
    plan,
    sm_count,
)

# The derived leaves of every record (``kernel_symbol``, ``launch.block``,
# ``launch.cluster``, ``launch.cooperative``, ``launch.dynamic_smem_bytes``,
# ``launch.use_pdl``, ``arg_plan`` and ``logical``) are rewritten by the
# exporter from the rendered program; every other field is host plan.
MODULES: dict[str, dict[str, Any]] = {
    # Route ``kcp_fwd``: this package's copy of the det program
    # ``cake_causal_conv1d_det_train_675940a7a4fc0dba4b53_kcp`` (the same build keywords and kernel under this
    # package's prefix; no cross-CTA reduction, so its outputs are bitwise the det program's).
    "cake_causal_conv1d_train_675940a7a4fc0dba4b53_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "y"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["parameter", "S"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["parameter", "search_steps"],
            ["parameter", "ct_vec"],
            ["parameter", "n_sub"],
            ["parameter", "n_ch_tiles"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 4,
            "geometry": {
                "threads": 128,
                "vec": 8,
            },
            "kind": "co_resident",
        },
        "kernel": "cake_causal_conv1d_train_675940a7a4fc0dba4b53_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_675940a7a4fc0dba4b53_kcp",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 33792,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_675940a7a4fc0dba4b53_kcp",
        "logical": {
            "C": "C",
            "S": "S",
            "ct_vec": "ct_vec",
            "cu": "cu",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "n_ch_tiles": "n_ch_tiles",
            "n_sub": "n_sub",
            "num_docs": "num_docs",
            "search_steps": "search_steps",
            "w": "w",
            "x": "x",
            "y": "y",
        },
        "role": "kcp_fwd",
        "workspace_rule": None,
    },
    # Route ``kcp_bwd``: the f32x2 packed channel-pair build (``pair=True``) of the unordered-dweight KCP backward
    # fallback on sm_100a and sm_103a (token arithmetic on packed f32x2 pairs of adjacent channels, same bits as the
    # scalar build): an ORDINARY launch (no cooperative attribute, no grid barrier) of ``ctas_per_sm x SM count``
    # CTAs, each adding its FP32 CTA row into ``acc`` (FP32 ``[C x 4]``, ``red.global.add`` v4) and taking a ticket on
    # its channel tile's ``work`` counter (uint32 ``[n_ch_tiles]``); the tile's last CTA stores the rank-local FP32
    # ``dw`` and zeroes its accumulators and counter, so ``acc`` / ``work`` are zero before and after every launch.
    # ``dx`` (with the folded ``dpre_tail`` rows) is bitwise the det program's.
    "cake_causal_conv1d_train_b86e08cbbdf39fcc9cb9_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "dy"],
            ["buffer", "dx"],
            ["buffer", "dw"],
            ["buffer", "dw_acc"],
            ["buffer", "work"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["buffer", "dpre_tail"],
            ["buffer", "tail_row_off"],
            ["parameter", "S"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["parameter", "search_steps"],
            ["parameter", "ct_vec"],
            ["parameter", "n_sub"],
            ["parameter", "n_ch_tiles"],
            ["buffer", "x_map"],
            ["buffer", "dy_map"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 3,
            "geometry": {
                "threads": 128,
                "vec": 8,
            },
            "grid_mult": {
                "sm_100a": 1,
                "sm_103a": 1,
            },
            "kind": "occupancy",
        },
        "kernel": "cake_causal_conv1d_train_b86e08cbbdf39fcc9cb9_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_b86e08cbbdf39fcc9cb9_kcp",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 50176,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_b86e08cbbdf39fcc9cb9_kcp",
        "logical": {
            "C": "C",
            "S": "S",
            "ct_vec": "ct_vec",
            "cu": "cu",
            "dpre_tail": "dpre_tail",
            "dw": "dw",
            "dw_acc": "acc",
            "dx": "dx",
            "dy": "dy",
            "dy_map": "dy",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "n_ch_tiles": "n_ch_tiles",
            "n_sub": "n_sub",
            "num_docs": "num_docs",
            "search_steps": "search_steps",
            "tail_row_off": "tail_row_off",
            "w": "w",
            "work": "work",
            "x": "x",
            "x_map": "x",
        },
        "role": "kcp_bwd",
        "workspace_rule": {
            "acc": "float32",
            "kind": "accumulators",
            "slots": 1,
            "taps": 4,
            "work": "uint32",
        },
    },
    # Route ``kcp_bwd``: the KCP backward body of the det program
    # ``cake_causal_conv1d_det_train_6ea6d5fc9e7fa3f2d039_kcp`` (the same build keywords and channel rule) whose
    # cross-CTA dweight reduction is the accumulator form: an ORDINARY launch (no cooperative attribute, no grid
    # barrier) of ``ctas_per_sm x SM count`` CTAs, each adding its FP32 CTA row into ``acc`` (FP32 ``[C x 4]``,
    # ``red.global.add`` v4) and taking a ticket on its channel tile's ``work`` counter (uint32
    # ``[n_ch_tiles]``); the tile's last CTA stores the rank-local FP32 ``dw`` and zeroes its accumulators and
    # counter, so ``acc`` / ``work`` are zero before and after every launch.  ``dx`` (with the folded
    # ``dpre_tail`` rows) is bitwise the det program's.
    "cake_causal_conv1d_train_777e24f8771c3f7abdf8_kcp": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "dy"],
            ["buffer", "dx"],
            ["buffer", "dw"],
            ["buffer", "dw_acc"],
            ["buffer", "work"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["buffer", "dpre_tail"],
            ["buffer", "tail_row_off"],
            ["parameter", "S"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["parameter", "search_steps"],
            ["parameter", "ct_vec"],
            ["parameter", "n_sub"],
            ["parameter", "n_ch_tiles"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 2,
            "geometry": {
                "threads": 128,
                "vec": 8,
            },
            "grid_mult": {
                "sm_107a": 1,
            },
            "kind": "occupancy",
        },
        "kernel": "cake_causal_conv1d_train_777e24f8771c3f7abdf8_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_777e24f8771c3f7abdf8_kcp",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 50176,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_777e24f8771c3f7abdf8_kcp",
        "logical": {
            "C": "C",
            "S": "S",
            "ct_vec": "ct_vec",
            "cu": "cu",
            "dpre_tail": "dpre_tail",
            "dw": "dw",
            "dw_acc": "acc",
            "dx": "dx",
            "dy": "dy",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "n_ch_tiles": "n_ch_tiles",
            "n_sub": "n_sub",
            "num_docs": "num_docs",
            "search_steps": "search_steps",
            "tail_row_off": "tail_row_off",
            "w": "w",
            "work": "work",
            "x": "x",
        },
        "role": "kcp_bwd",
        "workspace_rule": {
            "acc": "float32",
            "kind": "accumulators",
            "slots": 1,
            "taps": 4,
            "work": "uint32",
        },
    },
    # Route ``kcp_bwd``: the KCP backward body of the det program
    # ``cake_causal_conv1d_det_train_7485529a1755e5bd3036_kcp`` (the same build keywords and channel rule) whose
    # cross-CTA dweight reduction is the accumulator form: an ORDINARY launch (no cooperative attribute, no grid
    # barrier) of ``ctas_per_sm x SM count`` CTAs, each adding its FP32 CTA row into ``acc`` (FP32 ``[C x 4]``,
    # ``red.global.add`` v4) and taking a ticket on its channel tile's ``work`` counter (uint32
    # ``[n_ch_tiles]``); the tile's last CTA stores the rank-local FP32 ``dw`` and zeroes its accumulators and
    # counter, so ``acc`` / ``work`` are zero before and after every launch.  ``dx`` (with the folded
    # ``dpre_tail`` rows) is bitwise the det program's.
    "cake_causal_conv1d_train_584216799fed8caece3a_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "dy"],
            ["buffer", "dx"],
            ["buffer", "dw"],
            ["buffer", "dw_acc"],
            ["buffer", "work"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["buffer", "dpre_tail"],
            ["buffer", "tail_row_off"],
            ["parameter", "S"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["parameter", "search_steps"],
            ["parameter", "ct_vec"],
            ["parameter", "n_sub"],
            ["parameter", "n_ch_tiles"],
            ["buffer", "x_map"],
            ["buffer", "dy_map"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 2,
            "geometry": {
                "threads": 128,
                "vec": 8,
            },
            "grid_mult": {
                "sm_100a": 1,
                "sm_103a": 1,
                "sm_107a": 1,
            },
            "kind": "occupancy",
        },
        "kernel": "cake_causal_conv1d_train_584216799fed8caece3a_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_584216799fed8caece3a_kcp",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 82944,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_584216799fed8caece3a_kcp",
        "logical": {
            "C": "C",
            "S": "S",
            "ct_vec": "ct_vec",
            "cu": "cu",
            "dpre_tail": "dpre_tail",
            "dw": "dw",
            "dw_acc": "acc",
            "dx": "dx",
            "dy": "dy",
            "dy_map": "dy",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "n_ch_tiles": "n_ch_tiles",
            "n_sub": "n_sub",
            "num_docs": "num_docs",
            "search_steps": "search_steps",
            "tail_row_off": "tail_row_off",
            "w": "w",
            "work": "work",
            "x": "x",
            "x_map": "x",
        },
        "role": "kcp_bwd",
        "select_rule": {
            "channels": {
                "sm_100a": 512,
                "sm_103a": 512,
                "sm_107a": 1024,
            },
            "kind": "channels_at_least",
        },
        "workspace_rule": {
            "acc": "float32",
            "kind": "accumulators",
            "slots": 1,
            "taps": 4,
            "work": "uint32",
        },
    },
    # Route ``kcp_bwd_head``: this package's copy of the det program
    # ``cake_causal_conv1d_det_train_17cd42fb05079bbbf840_kcp`` (the same build keywords and kernel under this
    # package's prefix; no cross-CTA reduction, so its outputs are bitwise the det program's).
    "cake_causal_conv1d_train_17cd42fb05079bbbf840_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "dy"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["buffer", "dpre_head"],
            ["buffer", "head_row_off"],
            ["parameter", "S"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 5,
            "geometry": {
                "threads": 128,
                "vec": 8,
            },
            "kind": "co_resident",
        },
        "kernel": "cake_causal_conv1d_train_17cd42fb05079bbbf840_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_17cd42fb05079bbbf840_kcp",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_17cd42fb05079bbbf840_kcp",
        "logical": {
            "C": "C",
            "S": "S",
            "cu": "cu",
            "dpre_head": "dpre_head",
            "dy": "dy",
            "head_row_off": "head_row_off",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "num_docs": "num_docs",
            "w": "w",
            "x": "x",
        },
        "role": "kcp_bwd_head",
        "workspace_rule": None,
    },
    # Route ``kcp_bwd_dyn``: the main program of the overlapped backward (no det program: its own kernel module key).
    "cake_causal_conv1d_train_4fb1b7f750457bfedfdb_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "dy"],
            ["buffer", "dx"],
            ["buffer", "dw"],
            ["buffer", "dw_acc"],
            ["buffer", "tile_tk"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["buffer", "dpre_tail"],
            ["buffer", "tail_row_off"],
            ["buffer", "skip_row_off"],
            ["buffer", "claims"],
            ["buffer", "departs"],
            ["parameter", "S"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["parameter", "M"],
            ["parameter", "NL"],
            ["parameter", "P"],
            ["parameter", "L"],
            ["parameter", "n_ctas"],
            ["buffer", "x_map"],
            ["buffer", "dy_map"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 1,
            "geometry": {
                "threads": 384,
                "vec": 8,
            },
            "kind": "co_resident",
        },
        "kernel": "cake_causal_conv1d_train_4fb1b7f750457bfedfdb_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_4fb1b7f750457bfedfdb_kcp",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197760,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_4fb1b7f750457bfedfdb_kcp",
        "logical": {
            "C": "C",
            "L": "L",
            "M": "M",
            "NL": "NL",
            "P": "P",
            "S": "S",
            "claims": "claims",
            "cu": "cu",
            "departs": "departs",
            "dpre_tail": "dpre_tail",
            "dw": "dw",
            "dw_acc": "acc",
            "dx": "dx",
            "dy": "dy",
            "dy_map": "dy",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "n_ctas": "n_ctas",
            "num_docs": "num_docs",
            "skip_row_off": "skip_row_off",
            "tail_row_off": "tail_row_off",
            "tile_tk": "tile_tk",
            "w": "w",
            "x": "x",
            "x_map": "x",
        },
        "role": "kcp_bwd_dyn",
        "workspace_rule": {
            "acc": "float32",
            "kind": "accumulators",
            "slots": 4,
            "taps": 4,
            "work": "uint32",
        },
    },
    # Route ``kcp_bwd_dyn_pair`` (opt-in, ``dweight_sum="fp32_pair"``): the overlapped backward's main program
    # built with ``dw_df32=True``: the ``DW_COPIES`` FP32 copies of a tile's ``dweight`` are summed as an FP32
    # (hi, lo) pair (TwoSum, FP32 operations only) and rounded once when the tile is stored; ``dx``, the work
    # plan, the workspace and the launch are the ``kcp_bwd_dyn`` program's.  The exporter fills the derived
    # leaves (shared memory included).
    "cake_causal_conv1d_train_41fae982d4ff234293cb_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "dy"],
            ["buffer", "dx"],
            ["buffer", "dw"],
            ["buffer", "dw_acc"],
            ["buffer", "tile_tk"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["buffer", "dpre_tail"],
            ["buffer", "tail_row_off"],
            ["buffer", "skip_row_off"],
            ["buffer", "claims"],
            ["buffer", "departs"],
            ["parameter", "S"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["parameter", "M"],
            ["parameter", "NL"],
            ["parameter", "P"],
            ["parameter", "L"],
            ["parameter", "n_ctas"],
            ["buffer", "x_map"],
            ["buffer", "dy_map"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 1,
            "geometry": {
                "threads": 384,
                "vec": 8,
            },
            "kind": "co_resident",
        },
        "kernel": "cake_causal_conv1d_train_41fae982d4ff234293cb_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_41fae982d4ff234293cb_kcp",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 197760,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_41fae982d4ff234293cb_kcp",
        "logical": {
            "C": "C",
            "L": "L",
            "M": "M",
            "NL": "NL",
            "P": "P",
            "S": "S",
            "claims": "claims",
            "cu": "cu",
            "departs": "departs",
            "dpre_tail": "dpre_tail",
            "dw": "dw",
            "dw_acc": "acc",
            "dx": "dx",
            "dy": "dy",
            "dy_map": "dy",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "n_ctas": "n_ctas",
            "num_docs": "num_docs",
            "skip_row_off": "skip_row_off",
            "tail_row_off": "tail_row_off",
            "tile_tk": "tile_tk",
            "w": "w",
            "x": "x",
            "x_map": "x",
        },
        "role": "kcp_bwd_dyn_pair",
        "workspace_rule": {
            "acc": "float32",
            "kind": "accumulators",
            "slots": 4,
            "taps": 4,
            "work": "uint32",
        },
    },
    # Route ``kcp_bwd_halo``: the tail-row program of the overlapped backward (its own kernel module key).
    "cake_causal_conv1d_train_ae0c093e1e0ac46aec3f_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "dy"],
            ["buffer", "dx"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["buffer", "dpre_tail"],
            ["buffer", "tail_row_off"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 5,
            "geometry": {
                "threads": 128,
                "vec": 8,
            },
            "kind": "co_resident",
        },
        "kernel": "cake_causal_conv1d_train_ae0c093e1e0ac46aec3f_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_ae0c093e1e0ac46aec3f_kcp",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_ae0c093e1e0ac46aec3f_kcp",
        "logical": {
            "C": "C",
            "cu": "cu",
            "dpre_tail": "dpre_tail",
            "dx": "dx",
            "dy": "dy",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "num_docs": "num_docs",
            "tail_row_off": "tail_row_off",
            "w": "w",
            "x": "x",
        },
        "role": "kcp_bwd_halo",
        "workspace_rule": None,
    },
    # Route ``kcp_fwd_halo``: this package's copy of the det program
    # ``cake_causal_conv1d_det_train_138311f76132280b1e94_kcp`` (the same kernel module key under this package's
    # prefix; no cross-CTA reduction, so its outputs are bitwise the det program's): the history-row program of the
    # two-launch forward.  ``y`` of the first ``min(3, len)`` rows of every fragment with a history row
    # (``hist_row_off``, ``-1`` = none), written again from the received ``hist`` rows after a main program that read
    # no history row (the zero-history registry's ``fwd`` route program on the fragments, or the ``kcp_fwd`` program
    # with every ``hist_row_off`` entry ``-1``), with the ``kcp_fwd`` program's instructions in its order, so ``y`` is
    # the one-launch forward's bits.  One CTA per (fragment, block of ``threads x vec`` channels) work item, the head
    # program's rule (:func:`head_grid`).
    "cake_causal_conv1d_train_138311f76132280b1e94_kcp": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "w"],
            ["buffer", "cu"],
            ["buffer", "y"],
            ["buffer", "hist"],
            ["buffer", "hist_row_off"],
            ["parameter", "C"],
            ["parameter", "num_docs"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "cooperative": False,
            "ctas_per_sm": 5,
            "geometry": {
                "threads": 128,
                "vec": 8,
            },
            "kind": "co_resident",
        },
        "kernel": "cake_causal_conv1d_train_138311f76132280b1e94_kcp",
        "kernel_symbol": "kernel_cake_causal_conv1d_train_138311f76132280b1e94_kcp",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": False,
        },
        "library": "cake_causal_conv1d_train_138311f76132280b1e94_kcp",
        "logical": {
            "C": "C",
            "cu": "cu",
            "hist": "hist",
            "hist_row_off": "hist_row_off",
            "num_docs": "num_docs",
            "w": "w",
            "x": "x",
            "y": "y",
        },
        "role": "kcp_fwd_halo",
        "workspace_rule": None,
    },
}

# architecture -> KCP kind -> the records the route may launch, in launch
# order.  The forward and the head route carry one program; the backward
# route carries the architecture's fallback program first and the
# big-channel ``_st8`` program second (:func:`selected_modules` launches one);
# the overlapped backward's two routes and the two-launch forward's
# history-row route carry one program each.
ROUTES: dict[str, dict[str, list[str]]] = {
    "sm_100a": {
        "kcp_bwd": [
            "cake_causal_conv1d_train_b86e08cbbdf39fcc9cb9_kcp",
            "cake_causal_conv1d_train_584216799fed8caece3a_kcp",
        ],
        "kcp_bwd_dyn": [
            "cake_causal_conv1d_train_4fb1b7f750457bfedfdb_kcp",
        ],
        "kcp_bwd_dyn_pair": [
            "cake_causal_conv1d_train_41fae982d4ff234293cb_kcp",
        ],
        "kcp_bwd_halo": [
            "cake_causal_conv1d_train_ae0c093e1e0ac46aec3f_kcp",
        ],
        "kcp_bwd_head": [
            "cake_causal_conv1d_train_17cd42fb05079bbbf840_kcp",
        ],
        "kcp_fwd": [
            "cake_causal_conv1d_train_675940a7a4fc0dba4b53_kcp",
        ],
        "kcp_fwd_halo": [
            "cake_causal_conv1d_train_138311f76132280b1e94_kcp",
        ],
    },
    "sm_103a": {
        "kcp_bwd": [
            "cake_causal_conv1d_train_b86e08cbbdf39fcc9cb9_kcp",
            "cake_causal_conv1d_train_584216799fed8caece3a_kcp",
        ],
        "kcp_bwd_dyn": [
            "cake_causal_conv1d_train_4fb1b7f750457bfedfdb_kcp",
        ],
        "kcp_bwd_dyn_pair": [
            "cake_causal_conv1d_train_41fae982d4ff234293cb_kcp",
        ],
        "kcp_bwd_halo": [
            "cake_causal_conv1d_train_ae0c093e1e0ac46aec3f_kcp",
        ],
        "kcp_bwd_head": [
            "cake_causal_conv1d_train_17cd42fb05079bbbf840_kcp",
        ],
        "kcp_fwd": [
            "cake_causal_conv1d_train_675940a7a4fc0dba4b53_kcp",
        ],
        "kcp_fwd_halo": [
            "cake_causal_conv1d_train_138311f76132280b1e94_kcp",
        ],
    },
    "sm_107a": {
        "kcp_bwd": [
            "cake_causal_conv1d_train_777e24f8771c3f7abdf8_kcp",
            "cake_causal_conv1d_train_584216799fed8caece3a_kcp",
        ],
        "kcp_bwd_dyn": [
            "cake_causal_conv1d_train_4fb1b7f750457bfedfdb_kcp",
        ],
        "kcp_bwd_dyn_pair": [
            "cake_causal_conv1d_train_41fae982d4ff234293cb_kcp",
        ],
        "kcp_bwd_halo": [
            "cake_causal_conv1d_train_ae0c093e1e0ac46aec3f_kcp",
        ],
        "kcp_bwd_head": [
            "cake_causal_conv1d_train_17cd42fb05079bbbf840_kcp",
        ],
        "kcp_fwd": [
            "cake_causal_conv1d_train_675940a7a4fc0dba4b53_kcp",
        ],
        "kcp_fwd_halo": [
            "cake_causal_conv1d_train_138311f76132280b1e94_kcp",
        ],
    },
}

# The KCP kinds (the zero-history kinds are ``cake_jit.KINDS``): the launch
# roles of the det package's KCP registry.
KINDS = ("kcp_fwd", "kcp_bwd", "kcp_bwd_head")
# The overlapped backward's routes: its main program and its tail-row program.
DYN_KIND = "kcp_bwd_dyn"
HALO_KIND = "kcp_bwd_halo"
# The opt-in route of the main program's FP32 hi/lo pair build (``dweight_sum="fp32_pair"``): the overlapped
# backward runs it in place of ``kcp_bwd_dyn``'s program; no default selects it.
DYN_PAIR_KIND = "kcp_bwd_dyn_pair"
# The route of the two-launch forward's history-row program: after a main
# program that read no history row, it writes the first rows of every fragment
# with a history row again (module docstring).
FWD_HALO_KIND = "kcp_fwd_halo"
# Every route of ``ROUTES[arch]``.
ROUTE_KINDS = (*KINDS, DYN_KIND, DYN_PAIR_KIND, HALO_KIND, FWD_HALO_KIND)
# The history / halo rows every fragment carries (the convolution width minus one).
HALO = WIDTH - 1
# Logical argument names the KCP host flow binds: the zero-history vocabulary
# (``cake_jit.LOGICAL_TENSORS``, spelled out so the registry stays a literal)
# plus the KCP tables.  ``hist``: BF16 history rows ``[n_hist_rows, C]``;
# ``hist_row_off``: int32 ``[n_frag, 3]`` (``-1`` = none); ``dpre_tail``: FP32
# ``[n_tail_rows, C]`` tail derivatives with ``tail_row_off`` int32
# ``[n_frag, 3]``; ``skip_row_off``: int32 ``[n_frag, 3]``, the fragments
# whose last rows the overlapped main program leaves to the tail-row program
# (an entry ``>= 0``); ``dpre_head``: FP32 ``[n_head_rows, C]`` head derivatives
# with ``head_row_off`` int32 ``[n_frag, 3, 3]``; ``acc`` / ``work``: the
# backward's FP32 ``[C, 4]`` accumulators and uint32 ``[n_ch_tiles]`` ticket
# counters (zero before and after every launch); ``tile_tk`` / ``claims`` /
# ``departs``: the overlapped main program's uint32 tile words, claim words
# and departure word (its ``acc`` holds ``slots`` copies of the accumulators;
# :func:`dyn_workspace_layout`).
LOGICAL_TENSORS = (
    "x",
    "w",
    "cu",
    "y",
    "dy",
    "dx",
    "dw",
    "acc",
    "work",
    "hist",
    "hist_row_off",
    "dpre_tail",
    "tail_row_off",
    "skip_row_off",
    "dpre_head",
    "head_row_off",
    "tile_tk",
    "claims",
    "departs",
)
# The scalars: the zero-history scalars (``cake_jit.LOGICAL_SCALARS``) and the
# overlapped main program's work plan (:func:`dyn_plan`).
LOGICAL_SCALARS = (*_zero_history.LOGICAL_SCALARS, "M", "NL", "P", "L", "n_ctas")
# The overlapped main program's channel tile (eight compute warps of 256
# channels), its words per tile (one per warp), its most lanes and channels,
# the smallest unit of tokens its plan considers, a unit's fixed cost in
# tenths of a lane token (start, claim and run switch: about 0.69 us per unit
# against 0.215 us per token of a lane, measured on B200), and the tail's cost
# in tenths of a token per token of a unit: a lane's last unit is the granule
# at which the other CTAs finish a lane whose SM is busy (a held SM or another
# stream's kernel); on B200, 112-token units of 3 x 8192 channels lose 2-6%
# against 64-token units with 16 or 32 SMs held.  ``DYN_IDLE_UNIT``: the
# smaller unit of a plan whose 64-token lanes leave lanes idle, taken when it
# leaves more CTAs without a lane of their own (the CTAs that start by taking
# units from the other lanes absorb the SMs another stream holds): on VR200
# (212 SMs), 3 x 8192 channels of 16384 tokens leave 16 such CTAs with 56-token
# units against 4 with 64-token units, and the backward with 16 / 32 SMs held
# ran 1.130x / 1.055x faster (other phases within 0.6%).
DYN_TILE = 2048
DYN_TILE_WORDS = 8
DYN_MAX_LANES = 256
DYN_MAX_CHANNELS = 32 * DYN_TILE
DYN_UNIT = 64
DYN_IDLE_UNIT = 56
DYN_UNIT_COST_TENTHS = 32
DYN_TAIL_COST_TENTHS = 3
# The context-parallel unit table (:func:`dyn_cp_unit`; a call whose world size is known): a call of at most
# ``DYN_CP_MAX_CHANNELS`` channels takes ``DYN_CP_SHORT_UNIT``-token units when its rank has at most
# ``DYN_CP_SHORT_TOKENS[world_size]`` tokens, and with world size ``DYN_CP_LONG_WORLD`` ``DYN_CP_LONG_UNIT``-token
# units from ``DYN_CP_LONG_TOKENS`` tokens on, unless those make a lane's run (``NL * M`` tokens) longer than the
# ``DYN_UNIT`` plan's.  Measured against the plan without the table on B200, GB300 and VR200 (backward and
# checkpointed backward; contiguous, zigzag, three-tensor and CUDA Graph replay calls; world sizes 2 and 4, and 8
# on B200): faster or equal on every measured row of the table.  56-token units ran 6-28% slower at 12288 tokens on
# VR200 (220 units for 212 CTAs: 112-token runs against 64), which the lane-run check keeps out, and 32-token units
# at world size 8 ran 2% slower at 4096 tokens (one checkpointed zigzag row on B200), so the table stops at 2048 there.
DYN_CP_MAX_CHANNELS = 512
DYN_CP_SHORT_UNIT = 32
DYN_CP_SHORT_TOKENS = {2: 4096, 4: 4096, 8: 2048}
DYN_CP_LONG_UNIT = 56
DYN_CP_LONG_WORLD = 2
DYN_CP_LONG_TOKENS = 16384
# The table's measured parts (:func:`dyn_cp_v2_applies`): a call on one of these (architecture, SM count) devices with
# one of their world sizes, at most ``DYN_CP_MAX_CHANNELS`` channels and at most ``DYN_CP_V2_MAX_TOKENS`` tokens on
# the rank also gets, in this order (:func:`dyn_cp_units`):
# - ``DYN_CP_V2_UNIT``-token units on the ``DYN_CP_V2_UNIT_ARCHES`` with world sizes ``DYN_CP_V2_UNIT_WORLDS`` from
#   ``DYN_CP_V2_UNIT_TOKENS`` tokens while a lane has at most ``DYN_CP_V2_UNIT_MAX_NL`` units and its run is no longer
#   than the ``DYN_UNIT`` plan's (VR200: 16384 tokens give 2 units of 40 per lane instead of 64-token lanes of 2 units
#   with 56-token lanes left idle);
# - ``DYN_CP_LONG_UNIT``-token units with world size ``DYN_CP_LONG_WORLD`` from ``DYN_CP_V2_LONG_TOKENS`` tokens, and
#   on the ``DYN_CP_V2_LONG4_ARCHES`` with world size ``DYN_CP_V2_LONG4_WORLD`` from ``DYN_CP_LONG_TOKENS`` tokens,
#   both with the lane-run check;
# - without a table unit: the ``DYN_IDLE_UNIT`` plan only when its lanes' runs are no longer than the ``DYN_UNIT``
#   plan's (the idle-unit branch re-took the 56-token plan the lane-run check had refused, for example 18432 tokens
#   on B200 and GB300 and 24576 tokens on VR200 at world size 2: runs of 168 tokens against 128).
# Measured on 0.2.23 against its plan on 148-SM B200, 152-SM GB300 and 212-SM VR200 (backward and checkpointed
# backward; contiguous, zigzag, three-tensor and CUDA Graph replay calls); every other call keeps the plan above.
DYN_CP_V2_PARTS = {
    ("sm_100a", 148): (2, 4, 8),
    ("sm_103a", 152): (2, 4),
    ("sm_107a", 212): (2, 4),
}
DYN_CP_V2_MAX_TOKENS = 32768
DYN_CP_V2_UNIT = 40
DYN_CP_V2_UNIT_ARCHES = ("sm_107a",)
DYN_CP_V2_UNIT_WORLDS = (2, 4)
DYN_CP_V2_UNIT_TOKENS = 16384
DYN_CP_V2_UNIT_MAX_NL = 2
DYN_CP_V2_LONG_TOKENS = 8192
DYN_CP_V2_LONG4_ARCHES = ("sm_103a",)
DYN_CP_V2_LONG4_WORLD = 4
# Single-wave short-unit table for C > DYN_CP_MAX_CHANNELS on measured Blackwell devices (0.2.31): when the default
# 64-token plan fits in one unit per lane (NL == 1) and leaves idle SMs (L < sms), shrinking the unit to 24 tokens
# (S <= 1536) or 32 tokens while staying in one unit per lane (n_tiles * ceil(S / M) <= sms) launches 2x-2.6x more
# active CTAs in a single wave with zero extra lane iterations and no kernel rebuild (both main programs check
# M % 8 == 0 and M >= 24 at run time).  Applies to both default fp32 and dweight_sum="fp32_pair" calls; dx does not
# depend on the plan.
DYN_SHORT_WAVE_PARTS: dict[tuple[str, int], tuple[int, ...]] = {
    ("sm_100a", 148): (2, 4, 8),
    ("sm_100a", 152): (2, 4),
    ("sm_103a", 152): (2, 4),
}
DYN_SHORT_WAVE_MIN_CHANNELS = 513
DYN_SHORT_WAVE_UNIT = 32
DYN_SHORT_WAVE_FINE_UNIT = 24
DYN_SHORT_WAVE_FINE_MAX_TOKENS = 1536

# The L1o route table (0.2.25): a backward call on one of these measured (architecture, SM count) devices whose
# (world size, channels, tokens on the rank) is a listed key runs the one-program backward (kind ``kcp_bwd``) in place
# of the overlapped pair's main program: launched on the current stream before the halo exchange's wait, with every
# ``tail_row_off`` entry ``-1`` and its grid less ``L1O_RESERVE_SMS[arch]`` SMs' CTAs (``kcp._bwd_grid``); the tail-row
# program runs after the exchange's wait and after that program.  ``dx`` is the overlapped pair's; ``dweight`` is
# summed in the one-program backward's FP32 accumulators.  Measured on 148-SM B200, 152-SM GB300 and 212-SM VR200
# (world sizes 2 / 4, and 8 on B200; backward and checkpointed step; contiguous and zigzag single-tensor and 3-tensor
# eager calls, and graph replay): a key is listed when, on every call form timed on it in both of two runs on
# different nodes, its backward ran faster than the better of the 0.2.23 and 0.2.24 plans beyond the noise band, its
# checkpointed step ran no slower than the better of the two plans, and neither its backward nor its checkpointed
# step ran slower than det (a form timed in one run only did not count; the
# route takes every call form at a key; the nondet backend README gives the two-run re-time (0.2.27) of the forms the
# first run alone timed).  Every
# other call (other devices, world sizes or shapes, the forms a key of :data:`L1O_ROUTE_FORMS` does not list, and
# ``dweight_sum="fp32_pair"``) keeps the overlapped pair.  The
# one-program grid is one wave with a static share of tokens per CTA: beside a kernel on another stream that holds
# more than ``L1O_RESERVE_SMS[arch]`` SMs, the CTAs that do not fit wait for a free SM (a second wave).
L1O_ROUTE: dict[tuple[str, int], frozenset[tuple[int, int, int]]] = {
    ("sm_100a", 148): frozenset(
        {(2, 256, 32768)}
        | {(2, 512, s) for s in (4096, 8192, 12288, 16384, 18432, 20480, 24576, 26624, 28672, 32768)}
        | {(2, 768, s) for s in (16384, 20480, 24576, 32768)}
        | {(2, 1024, s) for s in (20480, 24576, 32768)}
        | {(4, 512, s) for s in (4096, 16384, 18432, 24576, 32768)}
        | {(4, 768, s) for s in (20480, 24576, 32768)}
        | {(4, 1024, s) for s in (24576, 32768)}
        | {(8, 512, s) for s in (16384, 18432, 32768)}
    ),
    ("sm_100a", 152): frozenset(
        {(2, 256, 32768)}
        | {(2, 512, s) for s in (6144, 8192, 12288, 16384, 18432, 20480, 24576, 28672, 32768)}
        | {(4, 512, s) for s in (8192, 12288, 16384, 18432, 20480, 24576, 28672, 32768)}
        | {(w, c, s) for w in (2, 4) for c in (768, 1024) for s in (20480, 24576, 32768)}
    ),
    ("sm_103a", 152): frozenset(
        {(2, 256, 32768)}
        | {(2, 512, s) for s in (4096, 6144, 8192, 12288, 16384, 18432, 20480, 24576, 28672, 32768)}
        | {(2, 768, s) for s in (16384, 20480, 24576, 32768)}
        | {(2, 1024, s) for s in (20480, 24576, 32768)}
        | {(4, 512, s) for s in (4096, 16384, 18432, 24576, 32768)}
        | {(4, c, s) for c in (768, 1024) for s in (20480, 24576, 32768)}
    ),
    ("sm_107a", 212): frozenset(
        {(2, 512, s) for s in (14336, 16384, 18432, 20480, 28672, 32768)}
        | {(2, 768, 16384), (2, 768, 32768)}
        | {(4, 512, s) for s in (16384, 32768)}
    ),
}
# SMs the L1o route's one-program grid leaves free per architecture (the measured sub-arms: B200 3, GB300 10; VR200
# none, i.e. the grid of :func:`kcp._bwd_grid` without a reserve; a per-form key may set its own in
# :data:`L1O_RESERVE_FORMS`)
L1O_RESERVE_SMS = {"sm_100a": 3, "sm_103a": 10, "sm_107a": 0}
# The L1o route's per-form keys (0.2.27; the world size 4 key of 512 channels, 24576 tokens from 0.2.29): a backward
# call on one of these devices whose (world size, channels, tokens on the rank) is a key here runs the one-program
# backward (as for an :data:`L1O_ROUTE` key) only in the listed call forms ``(entry, layout)``: entry ``"single"`` (one
# tensor, also a multi call of one tensor) or ``"multi"`` (a multi call of two or more tensors), and the context's
# partition layout.  The keys were not taken from every row that meets the :data:`L1O_ROUTE` rule: they come from the
# VR200 rows where det ran faster than the 0.2.25 backward, plus the re-timed 0.2.25 key below.  At the world size 2
# keys, the listed multi form is the one that met the rule there in both of two runs on different nodes.  Every other
# form of a key keeps the overlapped pair.  VR200 world size 4, 512 channels, 4096 tokens was an :data:`L1O_ROUTE` key
# (0.2.25, listed from its three-tensor contiguous form); a re-time of its single-tensor forms in two runs found their
# backward slower than the 0.2.24 plan (contiguous) or than det (zigzag), so from 0.2.27 it takes the route in the
# listed form only.  From 0.2.29 the single forms at 512 channels, 24576 tokens (contiguous and zigzag at world size 2,
# contiguous at world size 4) take the route with one SM free (:data:`L1O_RESERVE_FORMS`): with that SM the halo
# exchange runs beside the one-program backward.  Each met the rule against the overlapped pair and det in both of two
# runs on different nodes, in every call it reaches (eager and graph replay, single calls and multi calls of one
# tensor).
L1O_ROUTE_FORMS: dict[tuple[str, int], dict[tuple[int, int, int], frozenset[tuple[str, str]]]] = {
    ("sm_100a", 148): {
        (2, 264, 32768): frozenset({("single", "contiguous"), ("multi", "contiguous")}),
        **{
            (w, c, s): frozenset({("single", "contiguous"), ("multi", "contiguous")})
            for w in (2, 4)
            for c in (768, 1024)
            for s in (12288, 28672)
        },
        (4, 1024, 20480): frozenset({("single", "contiguous"), ("multi", "contiguous")}),
    },
    ("sm_100a", 152): {
        (2, 264, 32768): frozenset({("single", "contiguous")}),
        (2, 512, 4096): frozenset({("single", "contiguous"), ("multi", "contiguous")}),
        (4, 512, 4096): frozenset({("single", "contiguous"), ("multi", "contiguous")}),
        **{
            (w, c, s): frozenset({("single", "contiguous"), ("multi", "contiguous")})
            for w in (2, 4)
            for c in (768, 1024)
            for s in (12288, 28672)
        },
    },
    ("sm_103a", 152): {
        (2, 264, 32768): frozenset({("single", "contiguous"), ("multi", "contiguous")}),
        **{
            (w, c, s): frozenset({("single", "contiguous"), ("multi", "contiguous")})
            for w in (2, 4)
            for c in (768, 1024)
            for s in (12288, 28672)
        },
    },
    ("sm_107a", 212): {
        (2, 256, 32768): frozenset({("multi", "contiguous")}),
        (2, 512, 24576): frozenset({("multi", "contiguous"), ("single", "contiguous"), ("single", "zigzag")}),
        (4, 512, 4096): frozenset({("multi", "contiguous")}),
        (4, 512, 24576): frozenset({("single", "contiguous")}),
    },
}
# SMs the one-program grid leaves free in a listed form of an :data:`L1O_ROUTE_FORMS` key, where that differs from the
# architecture's :data:`L1O_RESERVE_SMS` (every entry is a listed form of that key; a listed form without an entry
# takes :data:`L1O_RESERVE_SMS`).  VR200: 1 SM in the single forms at 512 channels, 24576 tokens (422 CTAs, det's
# grid there); the contiguous multi form of the world size 2 key keeps none (424 CTAs).
L1O_RESERVE_FORMS: dict[tuple[str, int], dict[tuple[int, int, int], dict[tuple[str, str], int]]] = {
    ("sm_107a", 212): {
        (2, 512, 24576): {("single", "contiguous"): 1, ("single", "zigzag"): 1},
        (4, 512, 24576): {("single", "contiguous"): 1},
    },
}


def route_applies(*, device_capability: Sequence[int], kind: str) -> bool:
    """Whether the verified export owns one KCP training call on a device."""

    arch = arch_for_capability(device_capability)
    if arch is None:
        return False
    return kind in ROUTES.get(arch, {})


def route_modules(arch: str, kind: str) -> tuple[str, ...]:
    """Ordered module names of one KCP route on ``arch`` (every program the route may launch).

    The forward and the head route launch their one program; the backward
    launches the one :func:`selected_modules` picks for the call's channel
    count.
    """

    if kind not in ROUTE_KINDS:
        raise ValueError(f"kind must be one of {ROUTE_KINDS}, got {kind!r}")
    names = ROUTES.get(arch, {}).get(kind)
    if not names:
        raise ValueError(
            f"unsupported Cake causal conv1d KCP training route {kind!r} on {arch!r}; "
            f"exported architectures: {ARCHES}"
        )
    return tuple(names)


def select_rule(record: dict[str, Any]) -> dict[str, Any] | None:
    """The selection rule of one module record, ``None`` when the record carries none.

    A backward record without a rule (no ``select_rule`` key, or ``None``) is
    its route's fallback program.  ``{"kind": "channels_at_least", "channels":
    {arch: C_min, ...}}`` owns the calls whose channel count is at least
    ``channels[arch]`` on the architectures it names and never hits on the
    others.  Forward and head records carry no rule.
    """

    return record.get("select_rule")


def selected_modules(
    arch: str, kind: str, *, C: int, S: int | None = None
) -> tuple[str, ...]:
    """Ordered module names one KCP call launches on ``arch`` for ``C`` channels.

    The forward and the head route launch every program of their route
    (:func:`route_modules`, one each).  The backward route carries the
    architecture's fallback program and the big-channel program and launches
    exactly one: the record whose :func:`select_rule` admits ``C`` on ``arch``
    when one does, else the route's single fallback record (the one without a
    rule) -- the rule of the zero-history backward.  The choice is a pure
    function of the architecture and the channel count (``S`` is accepted and
    unused, and the host never reads the data), so a given ``(S, C, device)``
    always runs the same program (``dx`` is that program's bits; the cross-CTA
    sum of ``dweight`` is unordered).
    Several admitting records, or zero or several fallbacks, are registry
    errors (``RuntimeError``); an unknown rule kind is a ``ValueError``.
    """

    names = route_modules(arch, kind)
    if kind != "kcp_bwd":
        return names
    positive: list[str] = []
    fallback: list[str] = []
    for name in names:
        rule = select_rule(MODULES[name])
        if rule is None:
            fallback.append(name)
        elif _zero_history._admits(rule, arch=arch, C=C):
            positive.append(name)
    if len(fallback) != 1:
        raise RuntimeError(
            f"the exported KCP backward route on {arch} declares {len(fallback)} fallback "
            "programs (records without a select_rule); expected exactly one"
        )
    if len(positive) > 1:
        raise RuntimeError(
            f"the exported KCP backward route on {arch} selects {len(positive)} programs "
            f"for C={int(C)} ({positive}); expected at most one"
        )
    if positive:
        return (positive[0],)
    return (fallback[0],)


def workspace_owners(arch: str) -> tuple[dict[str, Any], ...]:
    """The KCP backward module records of ``arch`` (each owns an ``accumulators`` workspace), in route order."""

    owners = tuple(MODULES[name] for name in route_modules(arch, "kcp_bwd"))
    if not owners:
        raise RuntimeError(
            f"the exported KCP backward route on {arch} declares no workspace owner; "
            "expected at least one"
        )
    for owner in owners:
        rule = owner["workspace_rule"]
        if rule is None or rule["kind"] != "accumulators":
            raise RuntimeError(
                f"the KCP backward program {owner['kernel']} on {arch} declares the workspace rule "
                f"{rule!r}; every KCP backward program of this package owns an 'accumulators' workspace"
            )
    return owners


def workspace_record(arch: str) -> dict[str, Any]:
    """The capacity owner of the KCP backward accumulator workspace on ``arch``.

    As for the zero-history route: the owners share one build geometry (one
    legacy ``n_ch_tiles`` per ``C``), so their workspaces differ only in the
    accumulator bytes per channel; the first record with the most bounds them
    all (every KCP program accumulates ``[C, 4]`` FP32 words).
    """

    owners = workspace_owners(arch)
    geometries = {
        tuple(sorted(owner["grid_rule"]["geometry"].items())) for owner in owners
    }
    if len(geometries) != 1:
        raise RuntimeError(
            f"the KCP backward programs on {arch} declare {len(geometries)} build "
            "geometries; one workspace serves them only when they share one"
        )

    def per_channel(owner: dict[str, Any]) -> int:
        rule = owner["workspace_rule"]
        return (
            _zero_history.accumulator_words_per_channel(owner)
            * _zero_history.ACCUMULATOR_DTYPES[rule["acc"]]
        )

    best = owners[0]
    for owner in owners[1:]:
        if per_channel(owner) > per_channel(best):
            best = owner
    return best


def workspace_bytes(arch: str, C: int) -> int:
    """Bytes of the KCP backward's ``acc`` / ``work`` workspace for ``C`` channels on ``arch``: the largest
    :func:`accumulator_layout` over the route's programs under the legacy channel tile rule the KCP path plans
    with (``ct_vec = min(C / 8, 128)``)."""

    nbytes = 0
    for owner in workspace_owners(arch):
        _, _, n_ch_tiles = channel_split(
            C, geometry=owner["grid_rule"]["geometry"], legacy=True
        )
        nbytes = max(
            nbytes, int(accumulator_layout(owner, C, n_ch_tiles)["total_bytes"])
        )
    return nbytes


def dyn_applies(C: int, S: int) -> bool:
    """Whether the overlapped backward runs a call of ``C`` channels and ``S`` tokens (at least one token and at most
    :data:`DYN_MAX_CHANNELS` channels); the ``kcp_bwd`` route runs the calls with tokens above that channel count, and
    a rank without tokens launches no main program."""

    return int(S) >= 1 and int(C) <= DYN_MAX_CHANNELS


def dyn_cp_unit(world_size: int, S: int, C: int) -> int | None:
    """The context-parallel unit table's unit size for a call of ``C`` channels and ``S`` tokens on its rank with
    ``world_size`` ranks: :data:`DYN_CP_SHORT_UNIT` up to ``DYN_CP_SHORT_TOKENS[world_size]`` tokens,
    :data:`DYN_CP_LONG_UNIT` from :data:`DYN_CP_LONG_TOKENS` tokens with world size :data:`DYN_CP_LONG_WORLD`, both
    for at most :data:`DYN_CP_MAX_CHANNELS` channels; ``None`` otherwise (the plan of :func:`dyn_plan` without the
    table)."""

    world_size, S, C = int(world_size), int(S), int(C)
    if C > DYN_CP_MAX_CHANNELS:
        return None
    short = DYN_CP_SHORT_TOKENS.get(world_size)
    if short is not None and S <= short:
        return DYN_CP_SHORT_UNIT
    if world_size == DYN_CP_LONG_WORLD and S >= DYN_CP_LONG_TOKENS:
        return DYN_CP_LONG_UNIT
    return None


def dyn_cp_v2_applies(
    arch: str | None, sms: int, world_size: int | None, S: int, C: int
) -> bool:
    """Whether a call is on one of the table's measured parts (:data:`DYN_CP_V2_PARTS`): a known architecture and
    world size, an (architecture, SM count) device listed with that world size, at most
    :data:`DYN_CP_MAX_CHANNELS` channels and 1 to :data:`DYN_CP_V2_MAX_TOKENS` tokens on the rank."""

    if arch is None or world_size is None:
        return False
    worlds = DYN_CP_V2_PARTS.get((arch, int(sms)))
    return (
        worlds is not None
        and int(world_size) in worlds
        and int(C) <= DYN_CP_MAX_CHANNELS
        and 1 <= int(S) <= DYN_CP_V2_MAX_TOKENS
    )


def l1o_route(
    arch: str | None,
    sms: int,
    world_size: int | None,
    S: int,
    C: int,
    form: tuple[str, str] | None = None,
) -> int | None:
    """The SMs the L1o route's one-program backward leaves free when a call's (architecture, SM count) device and
    (world size, channels, tokens on the rank) are a key of :data:`L1O_ROUTE` (:data:`L1O_RESERVE_SMS`), or a key of
    :data:`L1O_ROUTE_FORMS` listing the call's ``form`` (``(entry, layout)``; ``None`` matches no per-form key): the
    form's :data:`L1O_RESERVE_FORMS` entry, else :data:`L1O_RESERVE_SMS`; ``None`` (the overlapped pair) for every
    other call, and without an architecture or a world size."""

    if arch is None or world_size is None:
        return None
    key = (int(world_size), int(C), int(S))
    if key in L1O_ROUTE.get((arch, int(sms)), frozenset()):
        return L1O_RESERVE_SMS[arch]
    if form is not None and tuple(form) in L1O_ROUTE_FORMS.get((arch, int(sms)), {}).get(key, frozenset()):
        reserves = L1O_RESERVE_FORMS.get((arch, int(sms)), {}).get(key, {})
        return reserves.get(tuple(form), L1O_RESERVE_SMS[arch])
    return None


def dyn_cp_units(
    world_size: int | None,
    S: int,
    C: int,
    *,
    arch: str | None = None,
    sms: int | None = None,
) -> tuple[int, ...]:
    """The context-parallel table's units for a call, in the order :func:`dyn_plan` tries them: the unit of
    :func:`dyn_cp_unit`, or on the measured parts (:func:`dyn_cp_v2_applies`) :data:`DYN_CP_V2_UNIT` and then
    :data:`DYN_CP_LONG_UNIT` where they apply; ``()`` without ``world_size`` or a unit."""

    if world_size is None:
        return ()
    world_size, S, C = int(world_size), int(S), int(C)
    unit = dyn_cp_unit(world_size, S, C)
    if (
        sms is None
        or unit == DYN_CP_SHORT_UNIT
        or not dyn_cp_v2_applies(arch, sms, world_size, S, C)
    ):
        return () if unit is None else (unit,)
    units = []
    if (
        arch in DYN_CP_V2_UNIT_ARCHES
        and world_size in DYN_CP_V2_UNIT_WORLDS
        and S >= DYN_CP_V2_UNIT_TOKENS
    ):
        units.append(DYN_CP_V2_UNIT)
    if (world_size == DYN_CP_LONG_WORLD and S >= DYN_CP_V2_LONG_TOKENS) or (
        arch in DYN_CP_V2_LONG4_ARCHES
        and world_size == DYN_CP_V2_LONG4_WORLD
        and S >= DYN_CP_LONG_TOKENS
    ):
        units.append(DYN_CP_LONG_UNIT)
    return tuple(units)


def dyn_short_wave_unit(
    arch: str | None,
    sms: int,
    world_size: int | None,
    S: int,
    C: int,
) -> int | None:
    """Single-wave short unit ``M`` (:data:`DYN_SHORT_WAVE_PARTS`) for ``C >= DYN_SHORT_WAVE_MIN_CHANNELS`` on
    measured Blackwell devices: returns :data:`DYN_SHORT_WAVE_FINE_UNIT` (24) when ``S <= DYN_SHORT_WAVE_FINE_MAX_TOKENS``
    and the 24-token plan fits in one unit per lane with strictly more lanes than the 64-token plan; else
    :data:`DYN_SHORT_WAVE_UNIT` (32) when the 32-token plan fits in one unit per lane with strictly more lanes than
    the 64-token plan; ``None`` otherwise."""

    if arch is None or world_size is None:
        return None
    sms = int(sms)
    S, C = int(S), int(C)
    if (
        S < 1
        or C < DYN_SHORT_WAVE_MIN_CHANNELS
        or C > DYN_MAX_CHANNELS
        or int(world_size) not in DYN_SHORT_WAVE_PARTS.get((arch, sms), ())
    ):
        return None
    n_tiles = -(-C // DYN_TILE)
    max_p = min(sms // n_tiles, DYN_MAX_LANES // n_tiles)
    base_p = -(-S // DYN_UNIT)
    if base_p > max_p or n_tiles * base_p >= sms:
        return None
    if S <= DYN_SHORT_WAVE_FINE_MAX_TOKENS:
        fine_p = -(-S // DYN_SHORT_WAVE_FINE_UNIT)
        if fine_p <= max_p and fine_p > base_p:
            return DYN_SHORT_WAVE_FINE_UNIT
    short_p = -(-S // DYN_SHORT_WAVE_UNIT)
    if short_p <= max_p and short_p > base_p:
        return DYN_SHORT_WAVE_UNIT
    return None


def dyn_plan(
    S: int, C: int, sms: int, *, world_size: int | None = None, arch: str | None = None
) -> dict[str, int]:
    """The overlapped main program's work plan on a device of ``sms`` SMs: ``P`` lanes per tile of
    :data:`DYN_TILE` channels (as many as give every SM's CTA a lane, at most one per unit of tokens and
    :data:`DYN_MAX_LANES` lanes in all), each of ``NL`` units of ``M`` tokens, ``L`` lanes, ``n_ctas = max(L, sms)``
    CTAs (the grid) and ``n_tiles``.  Lane ``j`` of a tile starts at token ``j * NL * M``, and a CTA whose lane is
    done takes units from the ends of the other lanes.  When the plan of :data:`DYN_UNIT` tokens leaves the last
    lane of each tile without tokens (``ceil(S / (NL * M)) < P``), that plan is taken, or the plan of
    :data:`DYN_IDLE_UNIT` tokens when it leaves more idle CTAs (``n_ctas`` less the lanes with tokens; the
    :data:`DYN_UNIT` plan on a tie): the empty lanes' CTAs and the spare CTAs take units from the start, and the
    small units balance the lanes better than larger units shorten them.  Otherwise every lane is busy, the lane
    bound sets the time, and ``M`` is the multiple of 8 from
    :data:`DYN_UNIT` to twice it whose plan fits the lanes' 16-bit claim counts at the least lane cost ``NL * M``
    tokens plus ``NL`` units of :data:`DYN_UNIT_COST_TENTHS` plus the tail's ``M`` tokens of
    :data:`DYN_TAIL_COST_TENTHS` (the smaller ``M`` on a tie); when none fits, ``M`` doubles from
    ``4 * DYN_UNIT`` until a plan fits.  With ``world_size`` (the call's context-parallel world size), a unit of
    the context-parallel table (:func:`dyn_cp_unit`) comes first: its plan is taken when it fits the claim counts
    and, for :data:`DYN_CP_LONG_UNIT`, when its lanes' runs (``NL * M`` tokens) are no longer than those of the
    :data:`DYN_UNIT` plan; otherwise, and with ``world_size=None``, the plan above.  With ``arch`` too (the device's
    architecture), a call on the table's measured parts (:func:`dyn_cp_v2_applies`) tries the units of
    :func:`dyn_cp_units` in order (:data:`DYN_CP_V2_UNIT` also needs at most :data:`DYN_CP_V2_UNIT_MAX_NL` units per
    lane, and both it and :data:`DYN_CP_LONG_UNIT` the lane-run check), and without a table unit takes the
    :data:`DYN_IDLE_UNIT` plan only when its lanes' runs are no longer than the :data:`DYN_UNIT` plan's.  A pure
    function of ``(S, C, sms, world_size, arch)``; ``dx`` does not depend on it."""

    S, C, sms = int(S), int(C), int(sms)
    if S < 1 or C < 1 or C > DYN_MAX_CHANNELS:
        raise ValueError(
            f"the overlapped backward plans 1 <= C <= {DYN_MAX_CHANNELS} and S >= 1, got C={C}, S={S}"
        )
    n_tiles = -(-C // DYN_TILE)

    def plan_for(M: int) -> dict[str, int] | None:
        P = max(1, min(sms // n_tiles, -(-S // M), DYN_MAX_LANES // n_tiles))
        per_lane = -(-S // P)
        NL = -(-per_lane // M)
        L = n_tiles * P
        n_ctas = max(L, sms)
        if (L + 1) * NL + n_ctas > 65535 or NL > 32768:
            return None
        return {"M": M, "NL": NL, "P": P, "L": L, "n_ctas": n_ctas, "n_tiles": n_tiles}

    def idle_ctas(p: dict[str, int]) -> int:
        """The plan's CTAs without a lane of their own that has tokens."""
        return p["n_ctas"] - p["n_tiles"] * min(p["P"], -(-S // (p["NL"] * p["M"])))

    def run(p: dict[str, int]) -> int:
        """A lane's run: its ``NL`` units of ``M`` tokens."""
        return p["NL"] * p["M"]

    sw_unit = dyn_short_wave_unit(arch, sms, world_size, S, C)
    if sw_unit is not None:
        sw = plan_for(sw_unit)
        if sw is not None:
            return sw
    v2 = dyn_cp_v2_applies(arch, sms, world_size, S, C)
    for cp_unit in dyn_cp_units(world_size, S, C, arch=arch, sms=sms):
        cp = plan_for(cp_unit)
        if cp is not None and cp_unit != DYN_CP_SHORT_UNIT:
            ref = plan_for(DYN_UNIT)
            if ref is None or run(cp) > run(ref):
                cp = None
            elif cp_unit == DYN_CP_V2_UNIT and cp["NL"] > DYN_CP_V2_UNIT_MAX_NL:
                cp = None
        if cp is not None:
            return cp
    base = plan_for(DYN_UNIT)
    if base is not None and -(-S // (base["NL"] * DYN_UNIT)) < base["P"]:
        # measured on GB300, GB200 and VR200: with idle lanes, 64-token units beat the larger units the cost picks;
        # 56-token units that leave more CTAs idle absorb held SMs better (VR200, DYN_IDLE_UNIT); on the table's
        # measured parts not when they lengthen the lanes' runs
        small = plan_for(DYN_IDLE_UNIT)
        if small is not None and idle_ctas(small) > idle_ctas(base):
            if not (v2 and run(small) > run(base)):
                return small
        return base
    fits = [
        p for p in map(plan_for, range(DYN_UNIT, 2 * DYN_UNIT + 1, 8)) if p is not None
    ]
    if fits:
        return min(
            fits,
            key=lambda p: (
                p["NL"] * (10 * p["M"] + DYN_UNIT_COST_TENTHS)
                + DYN_TAIL_COST_TENTHS * p["M"],
                p["M"],
            ),
        )
    M = 4 * DYN_UNIT
    p = plan_for(M)
    while p is None:
        M *= 2
        p = plan_for(M)
    return p


def dyn_workspace_layout(
    record: dict[str, Any], C: int, n_tiles: int, L: int
) -> dict[str, Any]:
    """:func:`accumulator_layout` of the overlapped main program: ``slots`` copies of the ``[C, 4]`` FP32
    accumulators, then ``DYN_TILE_WORDS x n_tiles`` tile words, ``L`` claim words and one departure word
    (``tile_tk`` is ``work[:DYN_TILE_WORDS * n_tiles]``, then ``claims``, then ``departs``)."""

    return accumulator_layout(record, C, DYN_TILE_WORDS * int(n_tiles) + int(L) + 1)


def head_grid(record: dict[str, Any], *, n_frag: int, C: int) -> tuple[int, int, int]:
    """The grid of the head program, of the tail-row program and of the history-row program: ``max(1, n_frag x ceil(C
    / (threads x vec)))`` work items over the record's geometry."""

    geometry = record["grid_rule"]["geometry"]
    channels_per_cta = int(geometry["threads"]) * int(geometry["vec"])
    if channels_per_cta <= 0:
        raise ValueError(
            "the head record's geometry must cover at least one channel per CTA"
        )
    items = int(n_frag) * (-(-int(C) // channels_per_cta))
    return (max(1, items), 1, 1)


def device_arch(device_index: int) -> str:
    """Exported architecture of one CUDA device (``RuntimeError`` when it is not an exported target)."""

    return _zero_history.device_arch(device_index)


def library_name(name: str, arch: str) -> str:
    """``build.json`` library of KCP module record ``name`` built for ``arch``: ``<library>_<arch>``."""

    record = MODULES[name]
    if arch not in record["arches"]:
        raise RuntimeError(
            f"Cake causal conv1d KCP training module {name} is not delivered for {arch}; "
            f"its architectures: {record['arches']}"
        )
    return f"{record['library']}_{arch}"


@functools.cache
def load(name: str, arch: str) -> Any:
    """The loaded tvm-ffi module of KCP record ``name`` built for ``arch``.

    The prebuilt ``aot/`` library when a builder compiled it, else the package's
    JIT build of the same sources and flags (``cake_build.load_library``).
    """

    return cake_build.load_library(library_name(name, arch))


def specs_for_arch(arch: str) -> list[Any]:
    """JIT specifications of every ``arch`` library of the package's ``build.json`` without a prebuilt file
    (the zero-history and the KCP entries alike; for ahead-of-time warm-up: ``spec.build()`` of each)."""

    return cake_build.jit_specs(arch)


def run_module(
    name: str,
    values: dict[str, Any],
    *,
    device_index: int,
    grid: tuple[int, int, int] | None = None,
) -> None:
    """Launch one exported KCP module with logical argument ``values``.

    ``values`` maps the logical names in ``LOGICAL_TENSORS`` /
    ``LOGICAL_SCALARS`` to tensors and Python scalars; the module record maps
    its kernel parameter names onto that vocabulary.  The launch grid is the
    module's :func:`launch_grid` on ``device_index`` (``ctas_per_sm x SM
    count``) unless ``grid`` gives it (the head program's work-item grid,
    :func:`head_grid`), and the kernel runs on the current torch stream.
    """

    record = MODULES[name]
    logical = record["logical"]
    if grid is None:
        grid = launch_grid(record, device_index=device_index)
    grid_values = {
        "grid_x": int(grid[0]),
        "grid_y": int(grid[1]),
        "grid_z": int(grid[2]),
    }
    args = []
    for kind, key in record["arg_plan"]:
        if kind == "grid":
            args.append(grid_values[key])
            continue
        logical_name = logical[key]
        if logical_name not in values:
            raise ValueError(
                f"module {name} needs {logical_name!r} (kernel parameter {key!r})"
            )
        args.append(values[logical_name])
    module = load(name, device_arch(device_index))
    with tvm_ffi.use_torch_stream():
        getattr(module, record["ffi_entry"])(*args)


__all__ = [
    "ARCHES",
    "ARCH_BY_CAPABILITY",
    "CHANNEL_MULTIPLE",
    "DYN_CP_LONG_TOKENS",
    "DYN_CP_LONG_UNIT",
    "DYN_CP_LONG_WORLD",
    "DYN_CP_MAX_CHANNELS",
    "DYN_CP_SHORT_TOKENS",
    "DYN_CP_SHORT_UNIT",
    "DYN_CP_V2_PARTS",
    "DYN_CP_V2_MAX_TOKENS",
    "DYN_CP_V2_UNIT",
    "DYN_CP_V2_UNIT_ARCHES",
    "DYN_CP_V2_UNIT_WORLDS",
    "DYN_CP_V2_UNIT_TOKENS",
    "DYN_CP_V2_UNIT_MAX_NL",
    "DYN_CP_V2_LONG_TOKENS",
    "DYN_CP_V2_LONG4_ARCHES",
    "DYN_CP_V2_LONG4_WORLD",
    "DYN_KIND",
    "DYN_PAIR_KIND",
    "DYN_MAX_CHANNELS",
    "DYN_MAX_LANES",
    "DYN_TILE",
    "DYN_TILE_WORDS",
    "DYN_IDLE_UNIT",
    "DYN_SHORT_WAVE_FINE_MAX_TOKENS",
    "DYN_SHORT_WAVE_FINE_UNIT",
    "DYN_SHORT_WAVE_MIN_CHANNELS",
    "DYN_SHORT_WAVE_PARTS",
    "DYN_SHORT_WAVE_UNIT",
    "DYN_UNIT",
    "DYN_TAIL_COST_TENTHS",
    "DYN_UNIT_COST_TENTHS",
    "FWD_HALO_KIND",
    "HALO",
    "HALO_KIND",
    "INT32_MAX",
    "KINDS",
    "LOGICAL_SCALARS",
    "LOGICAL_TENSORS",
    "MODULES",
    "ROUTES",
    "ROUTE_KINDS",
    "SELECT_KINDS",
    "WIDTH",
    "accumulator_layout",
    "arch_for_capability",
    "channel_split",
    "device_arch",
    "dyn_applies",
    "dyn_cp_unit",
    "dyn_cp_units",
    "dyn_cp_v2_applies",
    "dyn_plan",
    "dyn_short_wave_unit",
    "dyn_workspace_layout",
    "L1O_RESERVE_FORMS",
    "L1O_RESERVE_SMS",
    "L1O_ROUTE",
    "L1O_ROUTE_FORMS",
    "l1o_route",
    "head_grid",
    "launch_grid",
    "library_name",
    "load",
    "plan",
    "route_applies",
    "route_modules",
    "run_module",
    "select_rule",
    "selected_modules",
    "sm_count",
    "specs_for_arch",
    "workspace_bytes",
    "workspace_owners",
    "workspace_record",
]
