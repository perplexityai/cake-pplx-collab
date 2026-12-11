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

from __future__ import annotations

import functools
from typing import Any, Optional

from . import cake_build

# Registry of the generated ragged grouped GEMM programs of the
# non-deterministic package.  ``PROGRAMS`` and ``ROUTES`` are written by the
# Cake generated-program export; the host plan constants and the functions
# below are this package's.
#
# ``PROGRAMS``: one record per physical program -- one kernel source plus its
# host binding, shared by every architecture in ``arches`` (genuine
# per-architecture lowering differences live inside the source under exact
# ``__CUDA_ARCH__`` regions) -- with its architecture-free ``library`` stem, FFI
# entry, argument plan and launch shape (a lead twin's record also names, in
# ``twin_of``, the program it twins; below).  What to compile (the translation
# units, the compile flags, the per-architecture closure digest) is recorded in
# ``build.json`` (see ``cake_build``), whose entry for a program is
# ``<library>[<specialization tag>]_<arch>``; a program is built once per
# (architecture, compile-line specialization), prebuilt under ``aot/`` or by
# the package's JIT shim.
#
# ``ROUTES``: one record per route -- the public routes ``fwd``, ``dgrad`` and
# ``wgrad_{bf16,f32}_k{256,512}`` and the lead twin of each (below) -- naming
# its architectures and ordered stages.  Each stage binds a program and the compile-line specializations the
# loader defines for it (``WGRAD_OUT`` = 16 for bf16 or 32 for fp32 weight
# gradients, from the route's output dtype; ``WGRAD_TILE``, the k width of the
# partials the tail-reduce program sums, from the route's tile).  A stage
# serves the architectures its program is built for among the route's: a route
# may name two stages of one name whose programs serve disjoint architectures,
# so a stage is looked up per architecture (``stage_binding``).
#
# The forward, data-gradient and 256-wide k tile weight-gradient routes bind
# this package's copies of the deterministic package's programs
# (``cake_pplx._backends.cake_moe_grouped_gemm_det_train``: the same builds of the
# same kernels, so the same output bits) with the same stages: ``main``,
# ``main_wide``, ``main_wide_ef`` and ``main_wide_ts33`` of ``fwd`` / ``dgrad``,
# ``main_wide_ts22`` of ``fwd`` (sm_100a) and ``dgrad`` (sm_100a and sm_103a),
# and ``main``, ``main_wave`` and
# the ordered fp32 ``tail_reduce`` of the 256-wide k tile.  The
# ``main_wide_ef`` programs are
# the deterministic package's L2 evict-first twins of the wide tile: on
# sm_107a the A-collector programs of ``fwd`` and ``dgrad``; on sm_100a and
# sm_103a the forward pass's domain-scheduled program with the X loads and Y
# stores evict-first, and on sm_100a the data gradient's with the G loads and
# dX stores evict-first.  The
# 512-wide k tile's weight-gradient routes bind the
# builds of the deterministic package's k512 forms -- ``main``, ``main_wave``,
# ``main_halves`` (with the planned tile walk and the slack tail placement),
# ``main_wave_halves`` (waves synchronised every eight) and, on sm_107a,
# ``main_halves_k256t`` (with the slack tail placement) -- whose split tail is
# finished in the same launch in a fixed order (the ordered one-launch tail):
# every unit of a split tail tile stores its fp32 partial to its slot
# ``j * tail_splits + s`` of ``tail_sums`` and counts its arrival on the tile's
# tickets in ``tail_tickets``; the tile's last unit to arrive reads the tile's
# slots back, adds them from 0.0 in slot order (the sum of the deterministic
# tail reduce), rounds once and stores (an accumulate build adds the sum to C
# once).  Each launch overwrites the slots it reads, so ``tail_sums`` needs no
# value between launches; only the tickets rest at zero (the last unit wraps
# them).  Those routes have no ``tail_reduce`` stage and launch one kernel.
# The bf16 routes also name this package's copies of the deterministic
# package's accumulate builds (the deterministic copies, ``DET_COPY_SUFFIX``):
# in the 512-wide k tile's route ``main_halves_acc_st`` (sm_100a, sm_103a and
# sm_107a, each its own build), ``main_halves_k256t_acc_st`` (sm_107a),
# ``main_halves_queue_acc_st`` (sm_100a, sm_103a), ``main_wave_halves_acc_st``
# (sm_100a) and ``tail_reduce_acc`` (all three), and in the 256-wide k tile's
# route ``tail_reduce_acc`` (the same program, all three; the split tail of
# ``main_halves_k256t_acc_st``): the same builds of the same kernels,
# with the deterministic two-launch tail (fp32 ``partials``, summed in a fixed
# order by the second launch, which adds the sum into C once).  The host binds
# them where ``det_copy_accumulate_rules`` names the call.  The fp32 512-wide k
# tile's route names the copies ``main_halves_acc_st`` and ``tail_reduce_acc``
# (all three; the tail reduce's fp32 512-wide copy is the deterministic
# package's build, as it sums copies of all three) and
# ``main_halves_queue_acc_st`` (sm_100a, sm_103a) too, and
# ``main_wave_halves_acc_st`` runs on sm_103a as well.
# The 512-wide k tile's routes also name this package's copies of the
# deterministic package's overwrite builds: ``main_halves_st``,
# ``main_wave_halves_st`` and ``main_halves_queue_st`` (sm_100a, sm_103a) on
# the fp32 route, and ``main_halves_queue_st`` (sm_100a, sm_103a) on the bf16
# one, with ``tail_reduce_st`` (this package's tail reduce at the
# 512-wide tile, a program of its own on sm_100a and sm_103a on each route)
# summing their split tail.  The host binds them where
# ``det_copy_overwrite_rules`` names the call.
# The k512 routes also name this package's queue-walk builds on sm_100a and
# sm_103a: ``main_halves_queue`` and ``main_halves_queue_acc`` (both
# routes), the wave-free half-release builds with the planned split
# tail whose tiles before the tail are claimed from one global counter in tile
# order instead of strided over the clusters.  Each tile keeps its k-step order,
# so a queue build gives the bits of its strided twin (the same build on the
# strided walk).  It takes one more workspace, ``sched``: two u32 words, the
# counter and the retired-cluster count, at zero before and after a launch
# (the last cluster to retire sets them back to zero).  The deterministic
# package has its own queue-walk builds and rules; here the host binds this
# package's in place of ``main_halves`` /
# ``main_wave_halves`` (and their accumulate stages) where ``queue_walk``
# names the call.
# Every whole tile is reduced in a fixed order by one CTA pair, as in the
# deterministic package, so the output repeats bit for bit for the same
# inputs, shapes, device SM count and ``tail_splits``.  With the slack tail
# placement the kernel plans each launch's tail on the device: when every tail
# tile fits in the room the full waves leave on the least-loaded clusters,
# each runs whole on one of them (no slot or ticket is touched), else the tail
# splits as above.
#
# The host chooses among the stages a route serves by ``HOST_PLAN_CONSTANTS``,
# with the deterministic package's rules and constants (``cake_backend``,
# program choice); ``ordered_tail_archs`` lists the architectures whose 512-wide k
# tile routes bind the ordered one-launch tail builds -- every architecture of
# those routes; ``unordered_tail_archs`` is empty (the registry holds no build
# that adds its split tail with unordered reductions); and
# ``atomic_tail_plan`` holds the cost-model constants of the one-launch split
# tail (``tail_plan`` stays the two-launch tail reduce's); ``queue_walk`` names
# the calls that bind the queue walk and ``queue_sched_words`` sizes its
# counters; ``det_copy_accumulate_rules`` names the accumulating calls that
# bind this package's copies of deterministic accumulate builds with their
# two-launch tail, ``det_copy_overwrite_rules`` the overwriting calls that bind
# the copies of the deterministic overwrite builds, and
# ``composed_accumulate_rules`` those that take the
# composed route where they would be fused (this package's keys).
#
# The lead routes: beside each public route ``ROUTES`` holds its lead twin
# ``<route>_lead`` (``LEAD_SUFFIX``, ``lead_route``; not a public route) with
# the route's op, architectures, stage names and specializations, whose every
# stage binds the ``offs_lead`` twin of the program the route binds there
# (``lead_twin``: the ``PROGRAMS`` record ``<program>_lead`` whose ``twin_of``
# names the program).  A twin takes its program's argument
# plan with the ``m_begin`` buffer after ``offs``: the first entry of an
# ``m_indptr[E + 1]`` row table, read on the device, so that group 0 starts at
# row ``m_indptr[0]`` instead of row 0; on the rows ``[m_begin, sum_m)`` it
# gives the bits of its program launched over ``offs - m_begin`` with the same
# grid and scalars.  The host binds the lead route for an ``m_indptr`` row
# table and the route itself for ``[E]`` end offsets; it selects the stages and
# plans the launch on the route either way (``cake_backend``, row tables).
PROGRAMS: dict[str, dict[str, Any]] = {
    "cake_moe_grouped_gemm_001f83d4fc1d538b8731": {
        "library": "cake_moe_grouped_gemm_001f83d4fc1d538b8731",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_001f83d4fc1d538b8731_lead": {
        "library": "cake_moe_grouped_gemm_001f83d4fc1d538b8731_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_001f83d4fc1d538b8731",
    },
    "cake_moe_grouped_gemm_09a336207c15c131f5dc": {
        "library": "cake_moe_grouped_gemm_09a336207c15c131f5dc",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_09a336207c15c131f5dc_lead": {
        "library": "cake_moe_grouped_gemm_09a336207c15c131f5dc_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_09a336207c15c131f5dc",
    },
    "cake_moe_grouped_gemm_0b0e0054a067aad0467b": {
        "library": "cake_moe_grouped_gemm_0b0e0054a067aad0467b",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_0b0e0054a067aad0467b_lead": {
        "library": "cake_moe_grouped_gemm_0b0e0054a067aad0467b_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_0b0e0054a067aad0467b",
    },
    "cake_moe_grouped_gemm_0cd02eae908fb8bac380": {
        "library": "cake_moe_grouped_gemm_0cd02eae908fb8bac380",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_0cd02eae908fb8bac380_lead": {
        "library": "cake_moe_grouped_gemm_0cd02eae908fb8bac380_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_0cd02eae908fb8bac380",
    },
    "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0": {
        "library": "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0_lead": {
        "library": "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0",
    },
    "cake_moe_grouped_gemm_132141e22a088b84faef": {
        "library": "cake_moe_grouped_gemm_132141e22a088b84faef",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_132141e22a088b84faef_lead": {
        "library": "cake_moe_grouped_gemm_132141e22a088b84faef_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_132141e22a088b84faef",
    },
    "cake_moe_grouped_gemm_17f5c6c000f559668e9a": {
        "library": "cake_moe_grouped_gemm_17f5c6c000f559668e9a",
        "ffi_entry": "run",
        "arg_plan": [
            ["buffer", "partials"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["parameter", "num_clusters"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [256, 1, 1], "cluster": [1, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_17f5c6c000f559668e9a_lead": {
        "library": "cake_moe_grouped_gemm_17f5c6c000f559668e9a_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["buffer", "partials"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["parameter", "num_clusters"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [256, 1, 1], "cluster": [1, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_17f5c6c000f559668e9a",
    },
    "cake_moe_grouped_gemm_1b55a6c96db1eef95254": {
        "library": "cake_moe_grouped_gemm_1b55a6c96db1eef95254",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_1b55a6c96db1eef95254_lead": {
        "library": "cake_moe_grouped_gemm_1b55a6c96db1eef95254_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_1b55a6c96db1eef95254",
    },
    "cake_moe_grouped_gemm_1edcad995dcc790600cb": {
        "library": "cake_moe_grouped_gemm_1edcad995dcc790600cb",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_1edcad995dcc790600cb_lead": {
        "library": "cake_moe_grouped_gemm_1edcad995dcc790600cb_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_1edcad995dcc790600cb",
    },
    "cake_moe_grouped_gemm_202c025cfd7c9d75c8e4": {
        "library": "cake_moe_grouped_gemm_202c025cfd7c9d75c8e4",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_202c025cfd7c9d75c8e4_lead": {
        "library": "cake_moe_grouped_gemm_202c025cfd7c9d75c8e4_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_202c025cfd7c9d75c8e4",
    },
    "cake_moe_grouped_gemm_276cec1f1d2c8ba1e4cb": {
        "library": "cake_moe_grouped_gemm_276cec1f1d2c8ba1e4cb",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_276cec1f1d2c8ba1e4cb_lead": {
        "library": "cake_moe_grouped_gemm_276cec1f1d2c8ba1e4cb_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_276cec1f1d2c8ba1e4cb",
    },
    "cake_moe_grouped_gemm_27a75f32c7a0e39f50f3": {
        "library": "cake_moe_grouped_gemm_27a75f32c7a0e39f50f3",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_27a75f32c7a0e39f50f3_lead": {
        "library": "cake_moe_grouped_gemm_27a75f32c7a0e39f50f3_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_27a75f32c7a0e39f50f3",
    },
    "cake_moe_grouped_gemm_2803c50f00dd015bf1d4": {
        "library": "cake_moe_grouped_gemm_2803c50f00dd015bf1d4",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_2803c50f00dd015bf1d4_lead": {
        "library": "cake_moe_grouped_gemm_2803c50f00dd015bf1d4_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_2803c50f00dd015bf1d4",
    },
    "cake_moe_grouped_gemm_3193de3faf82702b98c4": {
        "library": "cake_moe_grouped_gemm_3193de3faf82702b98c4",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_3193de3faf82702b98c4_lead": {
        "library": "cake_moe_grouped_gemm_3193de3faf82702b98c4_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_3193de3faf82702b98c4",
    },
    "cake_moe_grouped_gemm_36c7dfbd2cb7d72ddefb": {
        "library": "cake_moe_grouped_gemm_36c7dfbd2cb7d72ddefb",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
    },
    "cake_moe_grouped_gemm_36c7dfbd2cb7d72ddefb_lead": {
        "library": "cake_moe_grouped_gemm_36c7dfbd2cb7d72ddefb_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_36c7dfbd2cb7d72ddefb",
    },
    "cake_moe_grouped_gemm_37b073cfeebb9979eb25": {
        "library": "cake_moe_grouped_gemm_37b073cfeebb9979eb25",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_37b073cfeebb9979eb25_lead": {
        "library": "cake_moe_grouped_gemm_37b073cfeebb9979eb25_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_37b073cfeebb9979eb25",
    },
    "cake_moe_grouped_gemm_3edd5c53a1269a6095a7": {
        "library": "cake_moe_grouped_gemm_3edd5c53a1269a6095a7",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_3edd5c53a1269a6095a7_lead": {
        "library": "cake_moe_grouped_gemm_3edd5c53a1269a6095a7_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_3edd5c53a1269a6095a7",
    },
    "cake_moe_grouped_gemm_412177509e084ace65e7": {
        "library": "cake_moe_grouped_gemm_412177509e084ace65e7",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_412177509e084ace65e7_lead": {
        "library": "cake_moe_grouped_gemm_412177509e084ace65e7_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_412177509e084ace65e7",
    },
    "cake_moe_grouped_gemm_44362c8c2aff6f4811dc": {
        "library": "cake_moe_grouped_gemm_44362c8c2aff6f4811dc",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
    },
    "cake_moe_grouped_gemm_44362c8c2aff6f4811dc_lead": {
        "library": "cake_moe_grouped_gemm_44362c8c2aff6f4811dc_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_44362c8c2aff6f4811dc",
    },
    "cake_moe_grouped_gemm_49d2a4c9e5f8c6cf9f10": {
        "library": "cake_moe_grouped_gemm_49d2a4c9e5f8c6cf9f10",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_49d2a4c9e5f8c6cf9f10_lead": {
        "library": "cake_moe_grouped_gemm_49d2a4c9e5f8c6cf9f10_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_49d2a4c9e5f8c6cf9f10",
    },
    "cake_moe_grouped_gemm_4b5788aa552dab1c904b": {
        "library": "cake_moe_grouped_gemm_4b5788aa552dab1c904b",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_4b5788aa552dab1c904b_lead": {
        "library": "cake_moe_grouped_gemm_4b5788aa552dab1c904b_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_4b5788aa552dab1c904b",
    },
    "cake_moe_grouped_gemm_4eb36a0ca1fbe2d0f590": {
        "library": "cake_moe_grouped_gemm_4eb36a0ca1fbe2d0f590",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_4eb36a0ca1fbe2d0f590_lead": {
        "library": "cake_moe_grouped_gemm_4eb36a0ca1fbe2d0f590_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_4eb36a0ca1fbe2d0f590",
    },
    "cake_moe_grouped_gemm_4f40b5f07baf6e086fdd": {
        "library": "cake_moe_grouped_gemm_4f40b5f07baf6e086fdd",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_4f40b5f07baf6e086fdd_lead": {
        "library": "cake_moe_grouped_gemm_4f40b5f07baf6e086fdd_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_4f40b5f07baf6e086fdd",
    },
    "cake_moe_grouped_gemm_5064b19de3716266ed03": {
        "library": "cake_moe_grouped_gemm_5064b19de3716266ed03",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_5064b19de3716266ed03_lead": {
        "library": "cake_moe_grouped_gemm_5064b19de3716266ed03_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_5064b19de3716266ed03",
    },
    "cake_moe_grouped_gemm_54cfd77630ca787df84a": {
        "library": "cake_moe_grouped_gemm_54cfd77630ca787df84a",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_54cfd77630ca787df84a_lead": {
        "library": "cake_moe_grouped_gemm_54cfd77630ca787df84a_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_54cfd77630ca787df84a",
    },
    "cake_moe_grouped_gemm_555ff41378e1c40e194e": {
        "library": "cake_moe_grouped_gemm_555ff41378e1c40e194e",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_555ff41378e1c40e194e_lead": {
        "library": "cake_moe_grouped_gemm_555ff41378e1c40e194e_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_555ff41378e1c40e194e",
    },
    "cake_moe_grouped_gemm_55833be10c8515562245": {
        "library": "cake_moe_grouped_gemm_55833be10c8515562245",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_55833be10c8515562245_lead": {
        "library": "cake_moe_grouped_gemm_55833be10c8515562245_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_55833be10c8515562245",
    },
    "cake_moe_grouped_gemm_57f04c87c1fcb31565c6": {
        "library": "cake_moe_grouped_gemm_57f04c87c1fcb31565c6",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_57f04c87c1fcb31565c6_lead": {
        "library": "cake_moe_grouped_gemm_57f04c87c1fcb31565c6_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_57f04c87c1fcb31565c6",
    },
    "cake_moe_grouped_gemm_5c42b1468eacb80847b3": {
        "library": "cake_moe_grouped_gemm_5c42b1468eacb80847b3",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_5c42b1468eacb80847b3_lead": {
        "library": "cake_moe_grouped_gemm_5c42b1468eacb80847b3_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_5c42b1468eacb80847b3",
    },
    "cake_moe_grouped_gemm_5c7372a761f608717143": {
        "library": "cake_moe_grouped_gemm_5c7372a761f608717143",
        "ffi_entry": "run",
        "arg_plan": [
            ["buffer", "partials"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["parameter", "num_clusters"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [256, 1, 1], "cluster": [1, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_5c7372a761f608717143_lead": {
        "library": "cake_moe_grouped_gemm_5c7372a761f608717143_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["buffer", "partials"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["parameter", "num_clusters"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [256, 1, 1], "cluster": [1, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_5c7372a761f608717143",
    },
    "cake_moe_grouped_gemm_68b9978a6b64cc618fc3": {
        "library": "cake_moe_grouped_gemm_68b9978a6b64cc618fc3",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_68b9978a6b64cc618fc3_lead": {
        "library": "cake_moe_grouped_gemm_68b9978a6b64cc618fc3_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_68b9978a6b64cc618fc3",
    },
    "cake_moe_grouped_gemm_6a59255fb29a214cdc3c": {
        "library": "cake_moe_grouped_gemm_6a59255fb29a214cdc3c",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_6a59255fb29a214cdc3c_lead": {
        "library": "cake_moe_grouped_gemm_6a59255fb29a214cdc3c_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_6a59255fb29a214cdc3c",
    },
    "cake_moe_grouped_gemm_6b2d4157a15035904205": {
        "library": "cake_moe_grouped_gemm_6b2d4157a15035904205",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_6b2d4157a15035904205_lead": {
        "library": "cake_moe_grouped_gemm_6b2d4157a15035904205_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_6b2d4157a15035904205",
    },
    "cake_moe_grouped_gemm_6b795cefd960a34a58a1": {
        "library": "cake_moe_grouped_gemm_6b795cefd960a34a58a1",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_6b795cefd960a34a58a1_lead": {
        "library": "cake_moe_grouped_gemm_6b795cefd960a34a58a1_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_6b795cefd960a34a58a1",
    },
    "cake_moe_grouped_gemm_6bd667b99e236d0c69df": {
        "library": "cake_moe_grouped_gemm_6bd667b99e236d0c69df",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_6bd667b99e236d0c69df_lead": {
        "library": "cake_moe_grouped_gemm_6bd667b99e236d0c69df_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_6bd667b99e236d0c69df",
    },
    "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6": {
        "library": "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6_lead": {
        "library": "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6",
    },
    "cake_moe_grouped_gemm_7e39db00fc7c99693f3e": {
        "library": "cake_moe_grouped_gemm_7e39db00fc7c99693f3e",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_7e39db00fc7c99693f3e_lead": {
        "library": "cake_moe_grouped_gemm_7e39db00fc7c99693f3e_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_7e39db00fc7c99693f3e",
    },
    "cake_moe_grouped_gemm_80e69ac96868bc756d22": {
        "library": "cake_moe_grouped_gemm_80e69ac96868bc756d22",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_80e69ac96868bc756d22_lead": {
        "library": "cake_moe_grouped_gemm_80e69ac96868bc756d22_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_80e69ac96868bc756d22",
    },
    "cake_moe_grouped_gemm_873fe27cc9768872de88": {
        "library": "cake_moe_grouped_gemm_873fe27cc9768872de88",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_873fe27cc9768872de88_lead": {
        "library": "cake_moe_grouped_gemm_873fe27cc9768872de88_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_873fe27cc9768872de88",
    },
    "cake_moe_grouped_gemm_8789735ee4ba6186b90a": {
        "library": "cake_moe_grouped_gemm_8789735ee4ba6186b90a",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_8789735ee4ba6186b90a_lead": {
        "library": "cake_moe_grouped_gemm_8789735ee4ba6186b90a_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_8789735ee4ba6186b90a",
    },
    "cake_moe_grouped_gemm_8c18556e0356149478d2": {
        "library": "cake_moe_grouped_gemm_8c18556e0356149478d2",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_8c18556e0356149478d2_lead": {
        "library": "cake_moe_grouped_gemm_8c18556e0356149478d2_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_8c18556e0356149478d2",
    },
    "cake_moe_grouped_gemm_8ca0902085eec3278fe9": {
        "library": "cake_moe_grouped_gemm_8ca0902085eec3278fe9",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_8ca0902085eec3278fe9_lead": {
        "library": "cake_moe_grouped_gemm_8ca0902085eec3278fe9_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_8ca0902085eec3278fe9",
    },
    "cake_moe_grouped_gemm_8e138952fb43d0900c61": {
        "library": "cake_moe_grouped_gemm_8e138952fb43d0900c61",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_8e138952fb43d0900c61_lead": {
        "library": "cake_moe_grouped_gemm_8e138952fb43d0900c61_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_8e138952fb43d0900c61",
    },
    "cake_moe_grouped_gemm_932cb8a0d39a950ac28f": {
        "library": "cake_moe_grouped_gemm_932cb8a0d39a950ac28f",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_932cb8a0d39a950ac28f_lead": {
        "library": "cake_moe_grouped_gemm_932cb8a0d39a950ac28f_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_932cb8a0d39a950ac28f",
    },
    "cake_moe_grouped_gemm_994f65a456ae68a92e84": {
        "library": "cake_moe_grouped_gemm_994f65a456ae68a92e84",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
    },
    "cake_moe_grouped_gemm_994f65a456ae68a92e84_lead": {
        "library": "cake_moe_grouped_gemm_994f65a456ae68a92e84_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_994f65a456ae68a92e84",
    },
    "cake_moe_grouped_gemm_9960bcbb867befa14b14": {
        "library": "cake_moe_grouped_gemm_9960bcbb867befa14b14",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_9960bcbb867befa14b14_lead": {
        "library": "cake_moe_grouped_gemm_9960bcbb867befa14b14_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_9960bcbb867befa14b14",
    },
    "cake_moe_grouped_gemm_9a9c6a67bd1829681700": {
        "library": "cake_moe_grouped_gemm_9a9c6a67bd1829681700",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_9a9c6a67bd1829681700_lead": {
        "library": "cake_moe_grouped_gemm_9a9c6a67bd1829681700_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_9a9c6a67bd1829681700",
    },
    "cake_moe_grouped_gemm_9df3c426f0afac83124c": {
        "library": "cake_moe_grouped_gemm_9df3c426f0afac83124c",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_9df3c426f0afac83124c_lead": {
        "library": "cake_moe_grouped_gemm_9df3c426f0afac83124c_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_9df3c426f0afac83124c",
    },
    "cake_moe_grouped_gemm_9f489f95d8e138f00f9f": {
        "library": "cake_moe_grouped_gemm_9f489f95d8e138f00f9f",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_9f489f95d8e138f00f9f_lead": {
        "library": "cake_moe_grouped_gemm_9f489f95d8e138f00f9f_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_9f489f95d8e138f00f9f",
    },
    "cake_moe_grouped_gemm_a15e2364075bd5afd8e8": {
        "library": "cake_moe_grouped_gemm_a15e2364075bd5afd8e8",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_a15e2364075bd5afd8e8_lead": {
        "library": "cake_moe_grouped_gemm_a15e2364075bd5afd8e8_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_a15e2364075bd5afd8e8",
    },
    "cake_moe_grouped_gemm_a446e9049402ed1f950a": {
        "library": "cake_moe_grouped_gemm_a446e9049402ed1f950a",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_a446e9049402ed1f950a_lead": {
        "library": "cake_moe_grouped_gemm_a446e9049402ed1f950a_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_a446e9049402ed1f950a",
    },
    "cake_moe_grouped_gemm_a4d562373baafc224880": {
        "library": "cake_moe_grouped_gemm_a4d562373baafc224880",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_a4d562373baafc224880_lead": {
        "library": "cake_moe_grouped_gemm_a4d562373baafc224880_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_a4d562373baafc224880",
    },
    "cake_moe_grouped_gemm_a74b6965e0a22384e2bb": {
        "library": "cake_moe_grouped_gemm_a74b6965e0a22384e2bb",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_a74b6965e0a22384e2bb_lead": {
        "library": "cake_moe_grouped_gemm_a74b6965e0a22384e2bb_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_a74b6965e0a22384e2bb",
    },
    "cake_moe_grouped_gemm_ab7b3ddcf59d6517c602": {
        "library": "cake_moe_grouped_gemm_ab7b3ddcf59d6517c602",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_ab7b3ddcf59d6517c602_lead": {
        "library": "cake_moe_grouped_gemm_ab7b3ddcf59d6517c602_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_ab7b3ddcf59d6517c602",
    },
    "cake_moe_grouped_gemm_aba5ff762eb9355f540a": {
        "library": "cake_moe_grouped_gemm_aba5ff762eb9355f540a",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_aba5ff762eb9355f540a_lead": {
        "library": "cake_moe_grouped_gemm_aba5ff762eb9355f540a_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_aba5ff762eb9355f540a",
    },
    "cake_moe_grouped_gemm_acf0067774c18559ffac": {
        "library": "cake_moe_grouped_gemm_acf0067774c18559ffac",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
    },
    "cake_moe_grouped_gemm_acf0067774c18559ffac_lead": {
        "library": "cake_moe_grouped_gemm_acf0067774c18559ffac_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_acf0067774c18559ffac",
    },
    "cake_moe_grouped_gemm_afaf3525ef60281e3aef": {
        "library": "cake_moe_grouped_gemm_afaf3525ef60281e3aef",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_afaf3525ef60281e3aef_lead": {
        "library": "cake_moe_grouped_gemm_afaf3525ef60281e3aef_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_afaf3525ef60281e3aef",
    },
    "cake_moe_grouped_gemm_b0cd861f4de637fc78ad": {
        "library": "cake_moe_grouped_gemm_b0cd861f4de637fc78ad",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_b0cd861f4de637fc78ad_lead": {
        "library": "cake_moe_grouped_gemm_b0cd861f4de637fc78ad_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_b0cd861f4de637fc78ad",
    },
    "cake_moe_grouped_gemm_b0fc259b54d6672efb91": {
        "library": "cake_moe_grouped_gemm_b0fc259b54d6672efb91",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_b0fc259b54d6672efb91_lead": {
        "library": "cake_moe_grouped_gemm_b0fc259b54d6672efb91_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_b0fc259b54d6672efb91",
    },
    "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c": {
        "library": "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c",
        "ffi_entry": "run",
        "arg_plan": [
            ["buffer", "partials"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["parameter", "num_clusters"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [256, 1, 1], "cluster": [1, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c_lead": {
        "library": "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["buffer", "partials"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["parameter", "num_clusters"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [256, 1, 1], "cluster": [1, 1, 1]},
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c",
    },
    "cake_moe_grouped_gemm_bcd90000cc752d22a392": {
        "library": "cake_moe_grouped_gemm_bcd90000cc752d22a392",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_bcd90000cc752d22a392_lead": {
        "library": "cake_moe_grouped_gemm_bcd90000cc752d22a392_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_bcd90000cc752d22a392",
    },
    "cake_moe_grouped_gemm_c02933788d6551e9c7b3": {
        "library": "cake_moe_grouped_gemm_c02933788d6551e9c7b3",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_c02933788d6551e9c7b3_lead": {
        "library": "cake_moe_grouped_gemm_c02933788d6551e9c7b3_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "sched"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_c02933788d6551e9c7b3",
    },
    "cake_moe_grouped_gemm_c0707a18bedd8e11a8b6": {
        "library": "cake_moe_grouped_gemm_c0707a18bedd8e11a8b6",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
    },
    "cake_moe_grouped_gemm_c0707a18bedd8e11a8b6_lead": {
        "library": "cake_moe_grouped_gemm_c0707a18bedd8e11a8b6_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_c0707a18bedd8e11a8b6",
    },
    "cake_moe_grouped_gemm_c2eb359803c5ac12c727": {
        "library": "cake_moe_grouped_gemm_c2eb359803c5ac12c727",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_c2eb359803c5ac12c727_lead": {
        "library": "cake_moe_grouped_gemm_c2eb359803c5ac12c727_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_c2eb359803c5ac12c727",
    },
    "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3": {
        "library": "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3_lead": {
        "library": "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["parameter", "lda"],
            ["parameter", "ldb"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3",
    },
    "cake_moe_grouped_gemm_c7f8e44729fadf838003": {
        "library": "cake_moe_grouped_gemm_c7f8e44729fadf838003",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_c7f8e44729fadf838003_lead": {
        "library": "cake_moe_grouped_gemm_c7f8e44729fadf838003_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_c7f8e44729fadf838003",
    },
    "cake_moe_grouped_gemm_ce655879551e583539e2": {
        "library": "cake_moe_grouped_gemm_ce655879551e583539e2",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
    },
    "cake_moe_grouped_gemm_ce655879551e583539e2_lead": {
        "library": "cake_moe_grouped_gemm_ce655879551e583539e2_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_ce655879551e583539e2",
    },
    "cake_moe_grouped_gemm_d71880b87db77ea2b1cb": {
        "library": "cake_moe_grouped_gemm_d71880b87db77ea2b1cb",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
    },
    "cake_moe_grouped_gemm_d71880b87db77ea2b1cb_lead": {
        "library": "cake_moe_grouped_gemm_d71880b87db77ea2b1cb_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a"],
        "twin_of": "cake_moe_grouped_gemm_d71880b87db77ea2b1cb",
    },
    "cake_moe_grouped_gemm_d8b4bc5530d29550347b": {
        "library": "cake_moe_grouped_gemm_d8b4bc5530d29550347b",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_d8b4bc5530d29550347b_lead": {
        "library": "cake_moe_grouped_gemm_d8b4bc5530d29550347b_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_d8b4bc5530d29550347b",
    },
    "cake_moe_grouped_gemm_de7addbc2e812f974684": {
        "library": "cake_moe_grouped_gemm_de7addbc2e812f974684",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_de7addbc2e812f974684_lead": {
        "library": "cake_moe_grouped_gemm_de7addbc2e812f974684_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_de7addbc2e812f974684",
    },
    "cake_moe_grouped_gemm_ea1efd6e71b6d57d1208": {
        "library": "cake_moe_grouped_gemm_ea1efd6e71b6d57d1208",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_ea1efd6e71b6d57d1208_lead": {
        "library": "cake_moe_grouped_gemm_ea1efd6e71b6d57d1208_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_ea1efd6e71b6d57d1208",
    },
    "cake_moe_grouped_gemm_ed9a74f36ba13a52183d": {
        "library": "cake_moe_grouped_gemm_ed9a74f36ba13a52183d",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_ed9a74f36ba13a52183d_lead": {
        "library": "cake_moe_grouped_gemm_ed9a74f36ba13a52183d_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_ed9a74f36ba13a52183d",
    },
    "cake_moe_grouped_gemm_f2b304a9af5613f646f4": {
        "library": "cake_moe_grouped_gemm_f2b304a9af5613f646f4",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_f2b304a9af5613f646f4_lead": {
        "library": "cake_moe_grouped_gemm_f2b304a9af5613f646f4_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_f2b304a9af5613f646f4",
    },
    "cake_moe_grouped_gemm_f413bbae04acd2d37f22": {
        "library": "cake_moe_grouped_gemm_f413bbae04acd2d37f22",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_f413bbae04acd2d37f22_lead": {
        "library": "cake_moe_grouped_gemm_f413bbae04acd2d37f22_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_f413bbae04acd2d37f22",
    },
    "cake_moe_grouped_gemm_f5037fff53b7593e1172": {
        "library": "cake_moe_grouped_gemm_f5037fff53b7593e1172",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_f5037fff53b7593e1172_lead": {
        "library": "cake_moe_grouped_gemm_f5037fff53b7593e1172_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_f5037fff53b7593e1172",
    },
    "cake_moe_grouped_gemm_f7a4a8e1241b09c33be5": {
        "library": "cake_moe_grouped_gemm_f7a4a8e1241b09c33be5",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_f7a4a8e1241b09c33be5_lead": {
        "library": "cake_moe_grouped_gemm_f7a4a8e1241b09c33be5_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "tail_sums"],
            ["buffer", "tail_tickets"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_f7a4a8e1241b09c33be5",
    },
    "cake_moe_grouped_gemm_f82a5d240f5fd7ad829b": {
        "library": "cake_moe_grouped_gemm_f82a5d240f5fd7ad829b",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
    },
    "cake_moe_grouped_gemm_f82a5d240f5fd7ad829b_lead": {
        "library": "cake_moe_grouped_gemm_f82a5d240f5fd7ad829b_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["buffer", "sched"],
            ["parameter", "c0"],
            ["parameter", "c1"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [320, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_107a"],
        "twin_of": "cake_moe_grouped_gemm_f82a5d240f5fd7ad829b",
    },
    "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb": {
        "library": "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
    },
    "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb_lead": {
        "library": "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb_lead",
        "ffi_entry": "run",
        "arg_plan": [
            ["tma_buffer", "A"],
            ["tma_buffer", "B"],
            ["buffer", "C"],
            ["buffer", "offs"],
            ["buffer", "m_begin"],
            ["buffer", "tensormap_workspace"],
            ["buffer", "partials"],
            ["parameter", "tail_splits"],
            ["parameter", "raster_rows"],
            ["parameter", "num_groups"],
            ["parameter", "sum_m"],
            ["parameter", "N"],
            ["parameter", "K"],
            ["parameter", "ldc"],
            ["parameter", "stride_e"],
            ["buffer", "wave_sync"],
            ["parameter", "wave_mode"],
            ["buffer", "A_rows"],
            ["buffer", "B_rows"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "launch": {"block": [192, 1, 1], "cluster": [2, 1, 1]},
        "arches": ["sm_100a", "sm_103a"],
        "twin_of": "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb",
    },
}
ROUTES: dict[str, dict[str, Any]] = {
    "cake_moe_grouped_gemm_dgrad": {
        "op": "dgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_7e39db00fc7c99693f3e",
                "specializations": {},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_1edcad995dcc790600cb",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_6bd667b99e236d0c69df",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_aba5ff762eb9355f540a",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_5064b19de3716266ed03",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33",
                "program": "cake_moe_grouped_gemm_994f65a456ae68a92e84",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22",
                "program": "cake_moe_grouped_gemm_555ff41378e1c40e194e",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_932cb8a0d39a950ac28f",
                "specializations": {},
            },
            {
                "name": "main_r64",
                "program": "cake_moe_grouped_gemm_9960bcbb867befa14b14",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64",
                "program": "cake_moe_grouped_gemm_a4d562373baafc224880",
                "specializations": {},
            },
            {
                "name": "main_wide_pw",
                "program": "cake_moe_grouped_gemm_9a9c6a67bd1829681700",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw",
                "program": "cake_moe_grouped_gemm_c0707a18bedd8e11a8b6",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw",
                "program": "cake_moe_grouped_gemm_8e138952fb43d0900c61",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw",
                "program": "cake_moe_grouped_gemm_1b55a6c96db1eef95254",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64_pw",
                "program": "cake_moe_grouped_gemm_a446e9049402ed1f950a",
                "specializations": {},
            },
            {
                "name": "main_sw",
                "program": "cake_moe_grouped_gemm_202c025cfd7c9d75c8e4",
                "specializations": {},
            },
            {
                "name": "main_wide_pw_y16",
                "program": "cake_moe_grouped_gemm_c7f8e44729fadf838003",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw_y16",
                "program": "cake_moe_grouped_gemm_44362c8c2aff6f4811dc",
                "specializations": {},
            },
            {
                "name": "main_sw_y16",
                "program": "cake_moe_grouped_gemm_ea1efd6e71b6d57d1208",
                "specializations": {},
            },
            {
                "name": "main_wide_y16",
                "program": "cake_moe_grouped_gemm_f82a5d240f5fd7ad829b",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_y16",
                "program": "cake_moe_grouped_gemm_8789735ee4ba6186b90a",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw_y16",
                "program": "cake_moe_grouped_gemm_f413bbae04acd2d37f22",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw_y16",
                "program": "cake_moe_grouped_gemm_37b073cfeebb9979eb25",
                "specializations": {},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_dgrad_lead": {
        "op": "dgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_7e39db00fc7c99693f3e_lead",
                "specializations": {},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_1edcad995dcc790600cb_lead",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_6bd667b99e236d0c69df_lead",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_aba5ff762eb9355f540a_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_5064b19de3716266ed03_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33",
                "program": "cake_moe_grouped_gemm_994f65a456ae68a92e84_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22",
                "program": "cake_moe_grouped_gemm_555ff41378e1c40e194e_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_932cb8a0d39a950ac28f_lead",
                "specializations": {},
            },
            {
                "name": "main_r64",
                "program": "cake_moe_grouped_gemm_9960bcbb867befa14b14_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64",
                "program": "cake_moe_grouped_gemm_a4d562373baafc224880_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_pw",
                "program": "cake_moe_grouped_gemm_9a9c6a67bd1829681700_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw",
                "program": "cake_moe_grouped_gemm_c0707a18bedd8e11a8b6_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw",
                "program": "cake_moe_grouped_gemm_8e138952fb43d0900c61_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw",
                "program": "cake_moe_grouped_gemm_1b55a6c96db1eef95254_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64_pw",
                "program": "cake_moe_grouped_gemm_a446e9049402ed1f950a_lead",
                "specializations": {},
            },
            {
                "name": "main_sw",
                "program": "cake_moe_grouped_gemm_202c025cfd7c9d75c8e4_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_pw_y16",
                "program": "cake_moe_grouped_gemm_c7f8e44729fadf838003_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw_y16",
                "program": "cake_moe_grouped_gemm_44362c8c2aff6f4811dc_lead",
                "specializations": {},
            },
            {
                "name": "main_sw_y16",
                "program": "cake_moe_grouped_gemm_ea1efd6e71b6d57d1208_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_y16",
                "program": "cake_moe_grouped_gemm_f82a5d240f5fd7ad829b_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_y16",
                "program": "cake_moe_grouped_gemm_8789735ee4ba6186b90a_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw_y16",
                "program": "cake_moe_grouped_gemm_f413bbae04acd2d37f22_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw_y16",
                "program": "cake_moe_grouped_gemm_37b073cfeebb9979eb25_lead",
                "specializations": {},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_fwd": {
        "op": "fwd",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_9df3c426f0afac83124c",
                "specializations": {},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_276cec1f1d2c8ba1e4cb",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_55833be10c8515562245",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_3edd5c53a1269a6095a7",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_4f40b5f07baf6e086fdd",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33",
                "program": "cake_moe_grouped_gemm_ce655879551e583539e2",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22",
                "program": "cake_moe_grouped_gemm_d71880b87db77ea2b1cb",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_27a75f32c7a0e39f50f3",
                "specializations": {},
            },
            {
                "name": "main_r64",
                "program": "cake_moe_grouped_gemm_5c42b1468eacb80847b3",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64",
                "program": "cake_moe_grouped_gemm_0b0e0054a067aad0467b",
                "specializations": {},
            },
            {
                "name": "main_wide_pw",
                "program": "cake_moe_grouped_gemm_de7addbc2e812f974684",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw",
                "program": "cake_moe_grouped_gemm_acf0067774c18559ffac",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw",
                "program": "cake_moe_grouped_gemm_80e69ac96868bc756d22",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw",
                "program": "cake_moe_grouped_gemm_c2eb359803c5ac12c727",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64_pw",
                "program": "cake_moe_grouped_gemm_4eb36a0ca1fbe2d0f590",
                "specializations": {},
            },
            {
                "name": "main_stg",
                "program": "cake_moe_grouped_gemm_873fe27cc9768872de88",
                "specializations": {},
            },
            {
                "name": "main_wide_pw_y16",
                "program": "cake_moe_grouped_gemm_f5037fff53b7593e1172",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw_y16",
                "program": "cake_moe_grouped_gemm_36c7dfbd2cb7d72ddefb",
                "specializations": {},
            },
            {
                "name": "main_wide_y16",
                "program": "cake_moe_grouped_gemm_54cfd77630ca787df84a",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_y16",
                "program": "cake_moe_grouped_gemm_6a59255fb29a214cdc3c",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw_y16",
                "program": "cake_moe_grouped_gemm_b0cd861f4de637fc78ad",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw_y16",
                "program": "cake_moe_grouped_gemm_49d2a4c9e5f8c6cf9f10",
                "specializations": {},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_fwd_lead": {
        "op": "fwd",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_9df3c426f0afac83124c_lead",
                "specializations": {},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_276cec1f1d2c8ba1e4cb_lead",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_55833be10c8515562245_lead",
                "specializations": {},
            },
            {
                "name": "main_wide",
                "program": "cake_moe_grouped_gemm_3edd5c53a1269a6095a7_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_4f40b5f07baf6e086fdd_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33",
                "program": "cake_moe_grouped_gemm_ce655879551e583539e2_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22",
                "program": "cake_moe_grouped_gemm_d71880b87db77ea2b1cb_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef",
                "program": "cake_moe_grouped_gemm_27a75f32c7a0e39f50f3_lead",
                "specializations": {},
            },
            {
                "name": "main_r64",
                "program": "cake_moe_grouped_gemm_5c42b1468eacb80847b3_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64",
                "program": "cake_moe_grouped_gemm_0b0e0054a067aad0467b_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_pw",
                "program": "cake_moe_grouped_gemm_de7addbc2e812f974684_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw",
                "program": "cake_moe_grouped_gemm_acf0067774c18559ffac_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw",
                "program": "cake_moe_grouped_gemm_80e69ac96868bc756d22_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw",
                "program": "cake_moe_grouped_gemm_c2eb359803c5ac12c727_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_r64_pw",
                "program": "cake_moe_grouped_gemm_4eb36a0ca1fbe2d0f590_lead",
                "specializations": {},
            },
            {
                "name": "main_stg",
                "program": "cake_moe_grouped_gemm_873fe27cc9768872de88_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_pw_y16",
                "program": "cake_moe_grouped_gemm_f5037fff53b7593e1172_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts33_pw_y16",
                "program": "cake_moe_grouped_gemm_36c7dfbd2cb7d72ddefb_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_y16",
                "program": "cake_moe_grouped_gemm_54cfd77630ca787df84a_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_y16",
                "program": "cake_moe_grouped_gemm_6a59255fb29a214cdc3c_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ts22_pw_y16",
                "program": "cake_moe_grouped_gemm_b0cd861f4de637fc78ad_lead",
                "specializations": {},
            },
            {
                "name": "main_wide_ef_pw_y16",
                "program": "cake_moe_grouped_gemm_49d2a4c9e5f8c6cf9f10_lead",
                "specializations": {},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_bf16_k256": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_ed9a74f36ba13a52183d",
                "specializations": {},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_09a336207c15c131f5dc",
                "specializations": {},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb",
                "specializations": {},
            },
            {
                "name": "main_linef",
                "program": "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3",
                "specializations": {},
            },
            {
                "name": "tail_reduce",
                "program": "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c",
                "specializations": {"WGRAD_TILE": 256},
            },
            {
                "name": "tail_reduce_acc",
                "program": "cake_moe_grouped_gemm_5c7372a761f608717143",
                "specializations": {"WGRAD_TILE": 256},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_bf16_k256_lead": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_ed9a74f36ba13a52183d_lead",
                "specializations": {},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_09a336207c15c131f5dc_lead",
                "specializations": {},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb_lead",
                "specializations": {},
            },
            {
                "name": "main_linef",
                "program": "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3_lead",
                "specializations": {},
            },
            {
                "name": "tail_reduce",
                "program": "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c_lead",
                "specializations": {"WGRAD_TILE": 256},
            },
            {
                "name": "tail_reduce_acc",
                "program": "cake_moe_grouped_gemm_5c7372a761f608717143_lead",
                "specializations": {"WGRAD_TILE": 256},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_bf16_k512": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_68b9978a6b64cc618fc3",
                "specializations": {},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_57f04c87c1fcb31565c6",
                "specializations": {},
            },
            {
                "name": "main_halves",
                "program": "cake_moe_grouped_gemm_001f83d4fc1d538b8731",
                "specializations": {},
            },
            {
                "name": "main_wave_halves",
                "program": "cake_moe_grouped_gemm_4b5788aa552dab1c904b",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t",
                "program": "cake_moe_grouped_gemm_d8b4bc5530d29550347b",
                "specializations": {},
            },
            {
                "name": "main_halves_acc",
                "program": "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0",
                "specializations": {},
            },
            {
                "name": "main_wave_halves_acc",
                "program": "cake_moe_grouped_gemm_f2b304a9af5613f646f4",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_acc",
                "program": "cake_moe_grouped_gemm_a15e2364075bd5afd8e8",
                "specializations": {},
            },
            {
                "name": "main_halves_queue",
                "program": "cake_moe_grouped_gemm_2803c50f00dd015bf1d4",
                "specializations": {},
            },
            {
                "name": "main_halves_queue_acc",
                "program": "cake_moe_grouped_gemm_6b2d4157a15035904205",
                "specializations": {},
            },
            {
                "name": "main_halves_gaddr",
                "program": "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_gaddr",
                "program": "cake_moe_grouped_gemm_8c18556e0356149478d2",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_gaddr",
                "program": "cake_moe_grouped_gemm_a74b6965e0a22384e2bb",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_acc_gaddr",
                "program": "cake_moe_grouped_gemm_0cd02eae908fb8bac380",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_afaf3525ef60281e3aef",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_acc_st",
                "program": "cake_moe_grouped_gemm_412177509e084ace65e7",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_6b795cefd960a34a58a1",
                "specializations": {},
            },
            {
                "name": "main_halves_queue_acc_st",
                "program": "cake_moe_grouped_gemm_8ca0902085eec3278fe9",
                "specializations": {},
            },
            {
                "name": "main_wave_halves_acc_st",
                "program": "cake_moe_grouped_gemm_bcd90000cc752d22a392",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_gaddr_st",
                "program": "cake_moe_grouped_gemm_132141e22a088b84faef",
                "specializations": {},
            },
            {
                "name": "tail_reduce_acc",
                "program": "cake_moe_grouped_gemm_5c7372a761f608717143",
                "specializations": {"WGRAD_TILE": 512},
            },
            {
                "name": "main_halves_queue_st",
                "program": "cake_moe_grouped_gemm_3193de3faf82702b98c4",
                "specializations": {},
            },
            {
                "name": "tail_reduce_st",
                "program": "cake_moe_grouped_gemm_17f5c6c000f559668e9a",
                "specializations": {"WGRAD_TILE": 512},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_bf16_k512_lead": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_68b9978a6b64cc618fc3_lead",
                "specializations": {},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_57f04c87c1fcb31565c6_lead",
                "specializations": {},
            },
            {
                "name": "main_halves",
                "program": "cake_moe_grouped_gemm_001f83d4fc1d538b8731_lead",
                "specializations": {},
            },
            {
                "name": "main_wave_halves",
                "program": "cake_moe_grouped_gemm_4b5788aa552dab1c904b_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t",
                "program": "cake_moe_grouped_gemm_d8b4bc5530d29550347b_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_acc",
                "program": "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0_lead",
                "specializations": {},
            },
            {
                "name": "main_wave_halves_acc",
                "program": "cake_moe_grouped_gemm_f2b304a9af5613f646f4_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_acc",
                "program": "cake_moe_grouped_gemm_a15e2364075bd5afd8e8_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_queue",
                "program": "cake_moe_grouped_gemm_2803c50f00dd015bf1d4_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_queue_acc",
                "program": "cake_moe_grouped_gemm_6b2d4157a15035904205_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_gaddr",
                "program": "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_gaddr",
                "program": "cake_moe_grouped_gemm_8c18556e0356149478d2_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_gaddr",
                "program": "cake_moe_grouped_gemm_a74b6965e0a22384e2bb_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_acc_gaddr",
                "program": "cake_moe_grouped_gemm_0cd02eae908fb8bac380_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_afaf3525ef60281e3aef_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_k256t_acc_st",
                "program": "cake_moe_grouped_gemm_412177509e084ace65e7_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_6b795cefd960a34a58a1_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_queue_acc_st",
                "program": "cake_moe_grouped_gemm_8ca0902085eec3278fe9_lead",
                "specializations": {},
            },
            {
                "name": "main_wave_halves_acc_st",
                "program": "cake_moe_grouped_gemm_bcd90000cc752d22a392_lead",
                "specializations": {},
            },
            {
                "name": "main_halves_acc_gaddr_st",
                "program": "cake_moe_grouped_gemm_132141e22a088b84faef_lead",
                "specializations": {},
            },
            {
                "name": "tail_reduce_acc",
                "program": "cake_moe_grouped_gemm_5c7372a761f608717143_lead",
                "specializations": {"WGRAD_TILE": 512},
            },
            {
                "name": "main_halves_queue_st",
                "program": "cake_moe_grouped_gemm_3193de3faf82702b98c4_lead",
                "specializations": {},
            },
            {
                "name": "tail_reduce_st",
                "program": "cake_moe_grouped_gemm_17f5c6c000f559668e9a_lead",
                "specializations": {"WGRAD_TILE": 512},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_f32_k256": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_ed9a74f36ba13a52183d",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_09a336207c15c131f5dc",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_linef",
                "program": "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "tail_reduce",
                "program": "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c",
                "specializations": {"WGRAD_OUT": 32, "WGRAD_TILE": 256},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_f32_k256_lead": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_ed9a74f36ba13a52183d_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_09a336207c15c131f5dc_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_fc0a5c2da4d4782f42eb_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_linef",
                "program": "cake_moe_grouped_gemm_c41cce942dfb7f3ecde3_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "tail_reduce",
                "program": "cake_moe_grouped_gemm_bc774d802e4f0b3ac27c_lead",
                "specializations": {"WGRAD_OUT": 32, "WGRAD_TILE": 256},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_f32_k512": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_68b9978a6b64cc618fc3",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_57f04c87c1fcb31565c6",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves",
                "program": "cake_moe_grouped_gemm_001f83d4fc1d538b8731",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves",
                "program": "cake_moe_grouped_gemm_4b5788aa552dab1c904b",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t",
                "program": "cake_moe_grouped_gemm_d8b4bc5530d29550347b",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc",
                "program": "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves_acc",
                "program": "cake_moe_grouped_gemm_f2b304a9af5613f646f4",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t_acc",
                "program": "cake_moe_grouped_gemm_a15e2364075bd5afd8e8",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue",
                "program": "cake_moe_grouped_gemm_2803c50f00dd015bf1d4",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_acc",
                "program": "cake_moe_grouped_gemm_6b2d4157a15035904205",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_c4",
                "program": "cake_moe_grouped_gemm_ab7b3ddcf59d6517c602",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves_acc_c4",
                "program": "cake_moe_grouped_gemm_f7a4a8e1241b09c33be5",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_acc_c4",
                "program": "cake_moe_grouped_gemm_c02933788d6551e9c7b3",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_gaddr",
                "program": "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t_gaddr",
                "program": "cake_moe_grouped_gemm_8c18556e0356149478d2",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_gaddr",
                "program": "cake_moe_grouped_gemm_a74b6965e0a22384e2bb",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t_acc_gaddr",
                "program": "cake_moe_grouped_gemm_0cd02eae908fb8bac380",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_afaf3525ef60281e3aef",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_6b795cefd960a34a58a1",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_acc_st",
                "program": "cake_moe_grouped_gemm_8ca0902085eec3278fe9",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_gaddr_st",
                "program": "cake_moe_grouped_gemm_132141e22a088b84faef",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "tail_reduce_acc",
                "program": "cake_moe_grouped_gemm_5c7372a761f608717143",
                "specializations": {"WGRAD_OUT": 32, "WGRAD_TILE": 512},
            },
            {
                "name": "main_halves_st",
                "program": "cake_moe_grouped_gemm_b0fc259b54d6672efb91",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_st",
                "program": "cake_moe_grouped_gemm_3193de3faf82702b98c4",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves_st",
                "program": "cake_moe_grouped_gemm_9f489f95d8e138f00f9f",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "tail_reduce_st",
                "program": "cake_moe_grouped_gemm_17f5c6c000f559668e9a",
                "specializations": {"WGRAD_OUT": 32, "WGRAD_TILE": 512},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
    "cake_moe_grouped_gemm_wgrad_f32_k512_lead": {
        "op": "wgrad",
        "stages": [
            {
                "name": "main",
                "program": "cake_moe_grouped_gemm_68b9978a6b64cc618fc3_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave",
                "program": "cake_moe_grouped_gemm_57f04c87c1fcb31565c6_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves",
                "program": "cake_moe_grouped_gemm_001f83d4fc1d538b8731_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves",
                "program": "cake_moe_grouped_gemm_4b5788aa552dab1c904b_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t",
                "program": "cake_moe_grouped_gemm_d8b4bc5530d29550347b_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc",
                "program": "cake_moe_grouped_gemm_12a3b3c91ad6f91315e0_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves_acc",
                "program": "cake_moe_grouped_gemm_f2b304a9af5613f646f4_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t_acc",
                "program": "cake_moe_grouped_gemm_a15e2364075bd5afd8e8_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue",
                "program": "cake_moe_grouped_gemm_2803c50f00dd015bf1d4_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_acc",
                "program": "cake_moe_grouped_gemm_6b2d4157a15035904205_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_c4",
                "program": "cake_moe_grouped_gemm_ab7b3ddcf59d6517c602_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves_acc_c4",
                "program": "cake_moe_grouped_gemm_f7a4a8e1241b09c33be5_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_acc_c4",
                "program": "cake_moe_grouped_gemm_c02933788d6551e9c7b3_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_gaddr",
                "program": "cake_moe_grouped_gemm_75cc75b5f70e0c08e6c6_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t_gaddr",
                "program": "cake_moe_grouped_gemm_8c18556e0356149478d2_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_gaddr",
                "program": "cake_moe_grouped_gemm_a74b6965e0a22384e2bb_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_k256t_acc_gaddr",
                "program": "cake_moe_grouped_gemm_0cd02eae908fb8bac380_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_afaf3525ef60281e3aef_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_st",
                "program": "cake_moe_grouped_gemm_6b795cefd960a34a58a1_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_acc_st",
                "program": "cake_moe_grouped_gemm_8ca0902085eec3278fe9_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_acc_gaddr_st",
                "program": "cake_moe_grouped_gemm_132141e22a088b84faef_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "tail_reduce_acc",
                "program": "cake_moe_grouped_gemm_5c7372a761f608717143_lead",
                "specializations": {"WGRAD_OUT": 32, "WGRAD_TILE": 512},
            },
            {
                "name": "main_halves_st",
                "program": "cake_moe_grouped_gemm_b0fc259b54d6672efb91_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_halves_queue_st",
                "program": "cake_moe_grouped_gemm_3193de3faf82702b98c4_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "main_wave_halves_st",
                "program": "cake_moe_grouped_gemm_9f489f95d8e138f00f9f_lead",
                "specializations": {"WGRAD_OUT": 32},
            },
            {
                "name": "tail_reduce_st",
                "program": "cake_moe_grouped_gemm_17f5c6c000f559668e9a_lead",
                "specializations": {"WGRAD_OUT": 32, "WGRAD_TILE": 512},
            },
        ],
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
    },
}
HOST_PLAN_CONSTANTS: dict[str, Any] = {
    "block_n": 256,
    "wide_block_n": 512,
    "wide_fwd_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "wide_dgrad_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "dgrad_evict_first_archs": ["sm_100a", "sm_107a"],
    "dgrad_evict_first_min_rows": {"sm_100a": 4096, "sm_103a": 16384, "sm_107a": 16384},
    "dgrad_evict_first_min_k": 4096,
    # A data gradient whose reduction N (w.shape[1]) is at most the architecture's
    # value keeps main_wide in place of its evict-first twin.  Timed on 148-SM
    # sm_100a at N 64 to 1024, dX 4096 to 8192 columns and 4096 to 131072 rows per
    # group: main_wide was faster or level on every row.
    "dgrad_evict_first_skip_max_n": {"sm_100a": 1024},
    # A data gradient on sm_107a also takes main_wide_ef in place of main_wide in a band
    # of fewer rows per group (sum_m // E from min_rows to max_rows) at a reduction N
    # from min_n to max_n, dX columns K from min_k to max_k and min_groups to
    # max_groups groups, every end included.  Timed against main_wide on 212-SM
    # sm_107a GPUs (four GPUs of each of two hosts per shape) at 5120 to 16383 rows per
    # group, N 1024 to 4096, K 4096 and 7168 and 8 to 64 groups (balanced and skewed
    # rows, 43 shapes): main_wide_ef was faster than or level with main_wide in every
    # timed call at N 1536 to 4096; at N 1024 it was slower on some calls (5120 and
    # 10240 rows per group), so the band starts at N 1536.
    "dgrad_evict_first_band": {
        "sm_107a": {
            "min_rows": 5120,
            "max_rows": 16383,
            "min_n": 1536,
            "max_n": 4096,
            "min_k": 4096,
            "max_k": 7168,
            "min_groups": 8,
            "max_groups": 64,
        },
    },
    "fwd_lwh_ef_archs": ["sm_107a"],
    "fwd_lwh_ef_max_k": 2048,
    "fwd_evict_first_archs": ["sm_100a", "sm_103a"],
    "fwd_evict_first_min_k": 6144,
    "dgrad_wide_ts33_archs": ["sm_103a"],
    "dgrad_wide_ts33_min_rows": {"sm_103a": 8192},
    "dgrad_wide_ts33_min_k": 4096,
    # A data gradient whose reduction N is from the architecture's
    # dgrad_wide_ts33_short_n_min to its dgrad_wide_ts33_short_n takes main_wide_ts33
    # from dgrad_wide_ts33_short_n_min_rows rows per group in place of
    # dgrad_wide_ts33_min_rows.  Timed on 152-SM sm_103a: faster or level at N 512 to
    # 1024 (dX 4096 to 8192 columns, 1024 to 8191 rows per group); slower at N 256,
    # so the rule starts at N 512.
    "dgrad_wide_ts33_short_n": {"sm_103a": 1024},
    "dgrad_wide_ts33_short_n_min": {"sm_103a": 512},
    "dgrad_wide_ts33_short_n_min_rows": {"sm_103a": 1024},
    "fwd_wide_ts33_archs": ["sm_103a"],
    "fwd_wide_ts33_max_k": 2048,
    "fwd_wide_ts33_max_rows": 4096,
    # A forward reduction K from the architecture's fwd_wide_ts33_short_k_min to its
    # fwd_wide_ts33_short_k takes main_wide_ts33 at any rows per group.  Timed on
    # 152-SM sm_103a: faster or level at K 512 to 1024 (1024 to 8192 output columns,
    # 4097 to 131071 rows per group); slower at K 256, so the rule starts at K 512.
    "fwd_wide_ts33_short_k": {"sm_103a": 1024},
    "fwd_wide_ts33_short_k_min": {"sm_103a": 512},
    # The 2 / 2 head / tail twin of the domain-scheduled wide tile (main_wide_ts22),
    # checked before the other wide twins: a forward pass or data gradient takes it
    # where one rectangle [min reduction, max reduction, min width, max width] of its
    # architecture and op (every end included) holds its reduction (fwd K, dgrad N)
    # and its output width (fwd N, dgrad K), and the call lies in wide_ts22_envelope:
    # a group count in "groups", sum_m // E in "rows_per_group", at most
    # "max_out_elems" output elements (sum_m times the output width) and, with
    # "one_launch", one launch: sum_m times the row stride of out at most int32_elems
    # (cake_backend.row_chunked; past it the call launches in row chunks, which a
    # row-padded out can reach below "max_out_elems").  Timed against the stage of
    # 0.3.5 on 152-SM sm_103a at reductions 512 to 4096, output widths 1024 to 7168,
    # 4 to 64 groups and 1024 to 65536 rows per group (balanced and skewed rows): the
    # rectangle spans timed reductions and widths where no timed call was slower
    # beyond the A/A noise of the GPU; a reduction or width between two timed ones
    # takes their rule.  The sm_103a forward pass was faster at one timed shape only,
    # so it keeps its stage.  On 148-SM sm_100a the 0.3.6 timing found calls slower
    # than the 0.3.5 stage inside every forward and data-gradient rectangle the
    # earlier timing had given it, so sm_100a has no rectangle: it takes the twin in
    # the boxes of wide_ts22_boxes (below).  sm_107a has no such twin.
    "wide_ts22_regions": {
        "sm_103a": {
            "dgrad": [[1024, 2048, 1024, 2048]],
        },
    },
    "wide_ts22_envelope": {
        "groups": [4, 64],
        "rows_per_group": [1024, 65536],
        "max_out_elems": 2147483647,
        "one_launch": True,
    },
    # A forward pass or data gradient takes main_wide_ts22 too where a box of the
    # "take" list of wide_ts22_boxes for its architecture and op holds the call and no
    # box of its "skip" list does (cake_backend.wide_ts22_box).  A box gives [min, max]
    # ranges, both ends included, of some of: the "reduction" (the forward K, the data
    # gradient's N), the output "width" (fwd N, dgrad K), the "groups" E and the
    # "rows_per_group" (sum_m // E); a field it leaves out holds any value.  The rule
    # holds at any row stride of out, in row chunks too: wide_ts22_envelope does not
    # apply.  A call in a band of wide_main_bands keeps main.  Timed against the stage
    # each call takes without the rule (main_wide or main_wide_ef) on 148-SM sm_100a,
    # both row tables, eager and in CUDA graphs, over 115 shapes at reductions 1024 to
    # 2048 (output widths 512 to 8192, 1 to 128 groups, 512 to 131072 rows per group,
    # balanced and skewed rows, row chunks and a row-padded out), per shape class of
    # reduction (1024, 1088 to 1984, 2048), output width (512 to 2048, 2560 to 3584,
    # 4096, 4608 to 8192), groups (1, 2 to 8, 9 to 16, 17 to 32, 33 to 64, 65 and up)
    # and rows per group (up to 1024, 1025 to 4096, 4097 to 8192, 8193 to 16384, 16385
    # to 65536, above 65536): the boxes held the 37 classes where no timed group was
    # slower (two GPUs slower beyond the A/A noise of the GPU, or one slower and one
    # faster) and main_wide_ts22 was faster beyond that noise in at least one group
    # (72 shapes, faster in 372 of their 576 groups), and left out the 7 classes with
    # a slower group and the 10 where no group was faster.  Three of the 7 are forward
    # classes whose one such group was a CUDA-graph group with one GPU slower and one
    # faster and a faster median, under the 1000 W power cap of the GPU: reduction
    # 1024 at width 4096 with 17 to 32 groups and 8193 to 16384 rows per group or with
    # 33 to 64 groups and 4097 to 8192 rows per group, and reductions 1088 to 1984 at
    # widths 512 to 2048 with 17 to 32 groups and 4097 to 8192 rows per group.  Such a
    # call binds the posted twin main_wide_ts22_pw (wide_posted_stages); forced to it
    # against the posted twin of the stage it takes without the boxes (main_wide_pw),
    # at the 11 timed shapes of the three classes on one 148-SM sm_100a node (both row
    # tables, both packages, eager and in CUDA graphs: 88 cells), the twin was slower
    # beyond the A/A noise in no cell and faster in 23 (14 of them in CUDA graphs), so
    # the forward boxes take the three classes as well.  A value between two timed
    # ones takes their rule.
    "wide_ts22_boxes": {
        "sm_100a": {
            "fwd": {
                "take": [
                    {"reduction": [1024, 1024]},
                    {
                        "reduction": [1088, 1984],
                        "width": [512, 3584],
                        "groups": [17, 32],
                        "rows_per_group": [4097, 8192],
                    },
                    {"reduction": [2048, 2048], "rows_per_group": [0, 1024]},
                ],
            },
            "dgrad": {
                "take": [
                    {"reduction": [1024, 1984]},
                    {"reduction": [2048, 2048], "width": [4096, 2147483647]},
                    {"reduction": [2048, 2048], "rows_per_group": [0, 1024]},
                ],
                "skip": [
                    {"reduction": [1088, 1984], "width": [0, 2048]},
                    {
                        "reduction": [2048, 2048],
                        "width": [4608, 8192],
                        "groups": [9, 16],
                    },
                    {"reduction": [2048, 2048], "rows_per_group": [65537, 2147483647]},
                ],
            },
        },
    },
    # A wide program issues its first head and last tail k steps (64 each) around the
    # release of the accumulator's halves and requires a reduction (the forward K, the
    # data gradient's N) of at least (head_steps + tail_steps) * 64: 4 + 3 steps for
    # main_wide and the sm_100a / sm_103a main_wide_ef, 3 + 3 for main_wide_ts33, 2 + 2
    # for main_wide_ts22 and the sm_107a main_wide_ef.  A shorter reduction takes the
    # 256-column tile (wide_takes_reduction).
    "wide_min_reduction": {
        "sm_100a": {"main_wide": 448, "main_wide_ef": 448, "main_wide_ts22": 256},
        "sm_103a": {
            "main_wide": 448,
            "main_wide_ef": 448,
            "main_wide_ts33": 384,
            "main_wide_ts22": 256,
        },
        "sm_107a": {"main_wide": 448, "main_wide_ef": 256},
    },
    # A forward pass or data gradient whose call lies in a band of its architecture and
    # op in wide_main_bands takes the 256-column tile (main) in place of its wide stage:
    # the band holds the reduction (the forward K, the data gradient's N) from
    # "min_reduction" to "max_reduction", every end included, and, where the band names
    # them, at most "max_rows_per_group" rows per group (sum_m // E), a wide stage in
    # "stages" (the stage the call takes without the bands) and one launch
    # ("one_launch": sum_m times the row stride of out at most int32_elems,
    # cake_backend.row_chunked).  The bands are checked once the wide stage is chosen,
    # before its reduction floor.  Timed against the stage each call takes without the
    # bands (main_wide) on 148-SM sm_100a, both row tables, eager and in CUDA graphs:
    # data gradients at N 448 and 512 (11 shapes: dX 4096 and 8192 columns, 2 to 64
    # groups, 1024 to 131072 rows per group, balanced and skewed rows), forward passes
    # at K 448 and 512 (3 shapes: N 4096, 8 and 16 groups, 8192 and 16384 rows per
    # group) and at K 1024 with 512 rows per group (one shape: N 4096, 64 groups).  main
    # was faster beyond the A/A noise of the GPU in 118 of the 120 timed groups and no
    # group was slower.  On sm_103a the bands replace the 3 / 3 twin (main_wide_ts33)
    # and main_wide at reductions 384 to 512, so both ops take the twin from a reduction
    # of 576.  Timed against the stage each call takes without the bands on 152-SM
    # sm_103a, both row tables, eager and in CUDA graphs, at reductions 384, 448 and 512
    # (29 shapes: output widths 2048 and 4096, 8 to 128 groups, 512 to 131072 rows per
    # group, one launch and row chunks, a dense and a row-padded out): main was faster
    # beyond the A/A noise of the GPU in 199 of the 232 timed groups.  One group was
    # slower: a forward pass at K 448 that takes main_wide_ts33 in row chunks (128
    # groups of 4096 rows, N 4096), so such a call keeps the twin.  A second timing of
    # the other calls found main faster in 198 of 224 groups and no group slower.  On
    # 152-SM sm_103a a data gradient with N 576 to 2560 and at most 512 rows per group
    # takes main_wide without the bands (main_wide_ts33 and main_wide_ts22 there need at
    # least 1024 rows per group).  Timed against it, nondet, eager and in CUDA graphs,
    # end-offset (E) form, at N 768, 1024, 1536 and 2048 (33 shapes: dX 2048, 4096 and
    # 7168 columns, 16 and 64 groups, 256 and 512 rows per group, balanced and skewed
    # rows, two GPUs each): main was faster in all 132 timed cells, by 2 to 16 %.  At
    # 1024 and 2048 rows per group main was slower than main_wide_ts33 or main_wide_ts22
    # on some calls, so that band stops at 512 rows per group.  At N 576, 640, 704,
    # 2112, 2176 and 2560 such a call takes main_wide_pw, the posted twin of main_wide,
    # without the bands; timed against it (nondet, eager and in CUDA graphs, end-offset
    # (E) form, 10 shapes: dX 2048, 4096 and 7168 columns, 16 and 64 groups, 512 rows
    # per group, balanced and skewed rows, two GPUs each), main was faster beyond the
    # A/A noise in all 40 timed cells, by 3 to 17 %; at N 3072 and 4096 it was not, so
    # that band stops at 2560.  A second timing (both packages and row tables, eager and
    # in CUDA graphs, four GPUs on each of two nodes per shape) at N 576 to 2560 with at
    # most 512 rows per group found main faster beyond the A/A noise in all 112 groups
    # of 14 one-launch shapes, by 2.5 to 19 %; in row chunks (1024 groups of 512 rows,
    # dX 4096 columns) main was slower in all 8 groups at N 2560, by 1 to 3 %, and not
    # slower at N 576, so outside N 768 to 2048 that band holds one launch only.  A
    # reduction between two timed ones takes their rule.  Both tiles give the same bits.
    "wide_main_bands": {
        "sm_100a": {
            "fwd": [
                {"min_reduction": 448, "max_reduction": 512},
                {
                    "min_reduction": 1024,
                    "max_reduction": 1024,
                    "max_rows_per_group": 1024,
                },
            ],
            "dgrad": [{"min_reduction": 448, "max_reduction": 512}],
        },
        "sm_103a": {
            "fwd": [
                {"min_reduction": 384, "max_reduction": 384},
                {"min_reduction": 448, "max_reduction": 448, "stages": ["main_wide"]},
                {
                    "min_reduction": 448,
                    "max_reduction": 448,
                    "stages": ["main_wide_ts33"],
                    "one_launch": True,
                },
                {"min_reduction": 512, "max_reduction": 512},
            ],
            "dgrad": [
                {"min_reduction": 384, "max_reduction": 512},
                {
                    "min_reduction": 768,
                    "max_reduction": 2048,
                    "max_rows_per_group": 512,
                },
                {
                    "min_reduction": 576,
                    "max_reduction": 2560,
                    "max_rows_per_group": 512,
                    "one_launch": True,
                },
            ],
        },
    },
    # A forward pass or data gradient that takes the 256-column tile (main) launches, in its
    # place, the posted build with staged stores (main_stg: it claims its tiles from the
    # scheduler workspace's queues and writes each Y tile through shared memory in coalesced
    # 16-byte lines) where a band [lo, hi] of staged_main_bands for its architecture and op
    # holds the reduction (the forward K, the data gradient's N; both ends included), the call
    # launches in one piece and the route serves main_stg (cake_backend.staged_main).  Both
    # builds give the same bits.
    "staged_main_bands": {
        "sm_107a": {"fwd": [[64, 128]]},
    },
    # A data gradient that takes the 256-column tile (main) launches, in its place, the
    # swapped-tail build (main_sw) where a band of swap_tail_bands for its architecture
    # and op holds the call (cake_backend.swapped_tails): its reduction N from
    # min_reduction to max_reduction, its output width K from min_width to max_width,
    # at most max_rows_per_group rows per group (sum_m // E), at least
    # min_rows_per_group where the band names it and, where the band names it, at
    # most max_rows rows (sum_m), every end included; the
    # call launches in one piece and the route serves main_sw. A call in a band whose
    # wide stage is chosen outside wide_main_bands takes main_sw in place of that stage
    # where the band's stages name it. main_sw is main whose clusters compute the last
    # 256-row tile of a group, when it holds fewer than 256 rows, with the operands
    # swapped: the weight's 256 columns are the MMA's M side and the tile's rows,
    # rounded up to 16, its N side, on the same pair of CTAs. Timed at the kernel level
    # on one 152-SM sm_103a GPU (CUDA graphs of 20 launches, 31 rounds, median; dX 2048,
    # 4096 and 7168 columns, 8 to 128 groups, balanced and skewed rows): where a group
    # ends in a tile of fewer than 256 rows, main_sw took 0.86 to 0.97 times the time of
    # main at 64 to 512 rows per group and N 576 to 2560, and 0.81 to 0.98 times the
    # time of main_wide's posted twin (the stage it replaces) at 513 to 768 rows per
    # group and N 576 to 2624; where every group is a multiple of 256 rows it took 1.00
    # times the time of main. Through the package on two 152-SM sm_103a GPUs (eager and
    # CUDA graphs, both packages, 12 rounds, 64 and 128 groups, balanced and skewed
    # rows, at most 768 rows per group), main_sw took 0.86 to 0.98 times the time of
    # the stage it replaces at N 1024 and K 1280 to 1792, and 0.79 to 0.99 times at
    # K 4096 and N 2688 to 3584; at K 1024 with 256 rows per group it took up to 1.006
    # times the time of main, and at N 4096 with 512 rows per group up to 1.010 times
    # the time of main_wide's posted twin, so the first band starts at K 1280 and the
    # second stops at N 3584. Through the package on eight 152-SM sm_103a GPUs of two
    # nodes (eager and CUDA graphs, 24 rounds, [E] and m_indptr tables), at N 3648 with
    # 256 groups of 767 or 768 rows main_sw took 1.02 times the time of main_wide's
    # posted twin in CUDA graphs at K 4096 and 1.03 times at K 6144. At N 4096
    # and 6144 with 4096 to 28144 rows per group it was 1 to 2.4 % slower than main,
    # and at 1024 to 1537 rows per group the posted twin with two head and two tail
    # k steps (main_wide_ts22_pw) was as fast or faster; at 769 to 800 rows per
    # group (64 groups, N 1024 to 3584, K 1280 to 7168, balanced and skewed rows)
    # main_sw took 0.87 to 0.99 times the time of the stage it replaces. Through the
    # package on 152-SM sm_103a GPUs (four GPUs on each of four nodes, eager and CUDA
    # graphs, both packages, 24 rounds, [E] and m_indptr tables), at 801 to 832 rows
    # per group (16 to 256 groups, N 576 to 3584, K 1536 to 7168, balanced and skewed
    # rows) main_sw took 0.82 to 0.98 times the time of the stage it replaces, so the
    # bands stop at 832 rows per group. At N 3648 and 3712 (N is a multiple of 64; the
    # second band stops at 3584) with K 2048 to 7168 and at most 32768 rows (1 to
    # 512 groups, 64 to 832 rows per group, balanced, skewed and one-empty rows) it
    # took 0.67 to 1.00 times the time of the stage it replaces, and at 65536 to
    # 147456 rows (128 to 512 groups of 256 to 768 rows) up to 1.037 times in CUDA
    # graphs, so the third band holds N 3648 to 3712 at K 2048 to 7168 up to 32768
    # rows. Every element accumulates its k steps in the order of main, so the bands
    # change no output bit.
    "swap_tail_bands": {
        # On sm_100a the band holds data gradients of K 4096 at N 576 to 1024
        # with 257 to 385 rows per group (main_wide below N 1024, main_wide_ts22
        # at N 1024).  Through both packages on eight 148-SM sm_100a GPUs of two
        # nodes (eager and CUDA graphs, [E] and m_indptr tables, 64 groups,
        # balanced and skewed rows), main_sw took 0.88 to 0.98 times the time of
        # the stage it replaces at 257 to 385 rows per group; at 512 rows per
        # group it took 1.01 to 1.02 times, and at 256 rows per group (whole
        # tiles) the reading was not complete, so the band holds 257 to 385 rows
        # per group at the timed K and N.
        "sm_100a": {
            "dgrad": [
                {
                    "min_reduction": 576,
                    "max_reduction": 1024,
                    "min_width": 4096,
                    "max_width": 4096,
                    "min_rows_per_group": 257,
                    "max_rows_per_group": 385,
                    "stages": ["main_wide", "main_wide_ts22"],
                },
                {
                    "min_reduction": 1024,
                    "max_reduction": 4096,
                    "min_width": 2048,
                    "max_width": 7168,
                    "min_rows_per_group": 257,
                    "max_rows_per_group": 480,
                    "stages": ["main_wide", "main_wide_ts22"],
                },
                {
                    "min_reduction": 1024,
                    "max_reduction": 4096,
                    "min_width": 2048,
                    "max_width": 7168,
                    "min_rows_per_group": 513,
                    "max_rows_per_group": 704,
                    "stages": ["main_wide", "main_wide_ts22"],
                },
            ],
        },
        "sm_103a": {
            "dgrad": [
                {
                    "min_reduction": 576,
                    "max_reduction": 2624,
                    "min_width": 1280,
                    "max_width": 7168,
                    "max_rows_per_group": 832,
                    "stages": ["main_wide"],
                },
                {
                    "min_reduction": 576,
                    "max_reduction": 3584,
                    "min_width": 2048,
                    "max_width": 7168,
                    "max_rows_per_group": 832,
                    "stages": ["main_wide"],
                },
                {
                    "min_reduction": 3648,
                    "max_reduction": 3712,
                    "min_width": 2048,
                    "max_width": 7168,
                    "max_rows_per_group": 832,
                    "max_rows": 32768,
                    "stages": ["main_wide"],
                },
                {
                    "min_reduction": 3648,
                    "max_reduction": 4096,
                    "min_width": 2048,
                    "max_width": 3072,
                    "max_rows_per_group": 768,
                    "stages": ["main_wide"],
                },
                {
                    "min_reduction": 3648,
                    "max_reduction": 4096,
                    "min_width": 3584,
                    "max_width": 7168,
                    "min_rows_per_group": 257,
                    "max_rows_per_group": 480,
                    "stages": ["main_wide"],
                },
                {
                    "min_reduction": 3648,
                    "max_reduction": 4096,
                    "min_width": 3584,
                    "max_width": 7168,
                    "min_rows_per_group": 513,
                    "max_rows_per_group": 704,
                    "stages": ["main_wide"],
                },
            ],
        },
    },
    # A weight gradient of one group that takes the 256-wide k tile and main with fewer tiles
    # than SM pairs launches on every SM pair on these architectures: every tile is its split tail, cut into
    # the units its cost model (split_all_tail_plan) picks for that grid, in the whole-line f32
    # build (main_linef: it stores each f32 row it writes, a unit's partial or an FP32 dW tile,
    # in 128-byte row segments), where that model splits the tiles and the route serves
    # main_linef (cake_backend.wgrad_split_all).  The ordered tail reduce sums the units.
    "split_all_archs": ["sm_107a"],
    # The SM counts per architecture of the devices that launch was timed on (212-SM VR200
    # GPUs): a device of another SM count (a 216-SM R200) keeps the plan it has without it.
    "split_all_sm_counts": {"sm_107a": [212]},
    # The most rows of the one group that launch takes per architecture: on 212-SM VR200
    # GPUs it was timed slower than main at 196607 and 262142 rows over 90 tiles (N 1536 x
    # K 3840; 64 CPUs per timing process), 524287 rows over 95 tiles (fp32 accumulate) and
    # 1048576 rows over 99 tiles.  A call of more rows keeps the plan it has without it.
    "split_all_max_rows": {"sm_107a": 131071},
    # The fewest rows of the one group that launch takes per architecture: on 212-SM VR200
    # GPUs it was timed slower than main below them (one tile of 1025 rows; 64 CPUs per
    # timing process).  A call of fewer rows keeps the plan it has without it.
    "split_all_min_rows": {"sm_107a": 2561},
    # The cost model of that launch per architecture, in the form of tail_plan: fitted to the
    # kernel timing of main_linef and the tail reduce on a VR200 GPU at 1 to 8 units per tile
    # (cheaper k steps, a costlier unit and a cheaper second launch than tail_plan).
    "split_all_tail_plan": {
        "sm_107a": {
            "max_splits": 16,
            "sm_clock_ghz": 1.8,
            "dram_tbps": 4.8,
            "launch_us": 2.7,
            "cycles_per_step": {256: 432, 512: 1024},
        },
    },
    "block_k": 64,
    "cta_group": 2,
    "cluster_m": 256,
    "epi_chunk": 16,
    "tmap_slot_bytes": 128,
    "tmap_slots_per_cta": 18,
    "k512_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "k512_release_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "k256_tail_archs": ["sm_107a"],
    "k256_tail_max_k": 2048,
    "k256_tail_min_rows": 8192,
    "k512_min_rows_per_group": {"sm_100a": 3072, "sm_103a": 3072, "sm_107a": 4096},
    # Calls that take the 512-wide k tile below ``k512_min_rows_per_group``
    # (``cake_backend.wgrad_k512_rule``): a rule names the architecture and SM
    # count, the output (``"bfloat16"`` / ``"float32"`` overwrite, ``"accumulate"``
    # for any call with accumulate=True) and a group range ``[min, max]``, and may
    # bound the rows, the mean rows per group, N and K as a ``queue_walk`` rule
    # does (``cake_backend.QUEUE_RULE_BOUNDS``).  K must still be a multiple of
    # 512 on an architecture of ``k512_archs``; the stage and the plan are then
    # the 512-wide tile's (``main_halves`` here, its own raster and tail split),
    # and the ``queue_walk`` rules apply to the call as to any 512-wide tile.
    # The rules bind exactly the timed call: the bfloat16 overwrite at N of 7168,
    # K of 2048, 64 groups and 131072 to 131073 rows (about 2048 rows per group)
    # on 148-SM sm_100a and 152-SM sm_103a, where a ``queue_walk`` rule then
    # binds the queue walk.  There the 256-wide k tile ran at the GEMM cycles
    # of the cuDNN grouped GEMM but drew more energy per call, so the
    # power-capped clock was lower.  With the same 2 s matmul before every arm,
    # 3 s of back-to-back calls ran 2415 us on the 256-wide tile, 2319 us on
    # ``main_halves`` and 2299 us on the queue walk on GB300 (cuDNN 2368 us),
    # and 3135, 2984 and 2813 us on B200 (cuDNN 2879 us).
    # Two more rules bind the bfloat16 overwrite of two small-M calls on 152-SM
    # sm_103a (wgrad_small_m: their bfloat16 output keeps the 256-wide tile),
    # each bound to exactly its timed call: N of 4096, K of 7168, 32 groups and
    # 65536 rows, and N of 7168, K of 7168, 33 groups and 65537 rows (about
    # 2048 and 1986 rows per group).  A ``queue_walk`` rule of each binds the
    # queue walk in the plan's own tile order.  There too the 512-wide tile
    # drew less energy per call and the power-capped clock ran higher: with
    # the same 2 s matmul before every arm, 3 s of back-to-back calls ran 2223
    # us on the queue walk against 2276 us on the 256-wide tile (cuDNN 2274
    # us; 1500 against 1402 MHz) at N 4096, and 4031 against 4142 us (cuDNN
    # 4089 us) at N 7168, where ``main_halves`` alone ran 4093 us.
    # A fifth rule binds the bfloat16 accumulate of that 33-group call on 152-SM
    # sm_103a, only where ``out`` has the storage class ``ACC_ALIGN`` (its
    # ``"align"`` key; ``cake_backend._storage_class``), as the deterministic
    # package's rule does: there a ``det_copy_accumulate_rules`` rule binds the
    # copy of the deterministic queue walk's fused accumulate build, one launch
    # where the 256-wide tile writes a scratch and adds it in a second kernel.
    # Timed on GB300 per call in a CUDA graph (power-capped), the deterministic
    # build ran 4276.8 to 4352.4 us for a dense ``out`` against 5078.8 to 5209.1
    # us on the 256-wide tile (cuDNN 5032.5 to 5076.6 us), and the copy (the same
    # machine code) within 0.6 % of the deterministic build in the median.  An
    # ``out`` of the 16-byte class (a view 16 bytes in, a row pitch 16 bytes over
    # K) keeps the 256-wide tile, as in the deterministic package: there this
    # package would run its own 512-wide build through a scratch, which did not
    # match the deterministic one's speed at every form.
    # Every other call keeps the row threshold.
    "k512_tile_rules": [
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "outputs": ["bfloat16"],
            "groups": [64, 64],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "rows": [131072, 131073],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "outputs": ["bfloat16"],
            "groups": [64, 64],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "rows": [131072, 131073],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "n": [4096, 4096],
            "k": [7168, 7168],
            "rows": [65536, 65536],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "outputs": ["bfloat16"],
            "groups": [33, 33],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "rows": [65537, 65537],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "outputs": ["accumulate"],
            "groups": [33, 33],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "rows": [65537, 65537],
            "align": 32,
        },
    ],
    "wave_sync_min_k": 4096,
    "wave_sync_archs": {
        256: ["sm_100a", "sm_103a"],
        512: ["sm_100a", "sm_103a"],
    },
    "wave_sync_mode": {"sm_100a": 2, "sm_103a": 2},
    # The small-M weight-gradient class (cake_backend.wgrad_small_m): on the
    # architectures of "archs", a weight gradient whose K is a multiple of 512
    # from "min_k" to "max_k", whose N is from "min_n" to "max_n", with a group
    # count in "groups" and at least "min_rows_per_group" rows per group
    # (min_rows_per_group * E <= sum_m) but fewer than the architecture's
    # k512_min_rows_per_group (sum_m / E), every end included: its float32
    # output (the overwrite and the FP32 accumulate, which then fuses where
    # wgrad_accumulate_mode allows) takes the 512-wide k tile and launches
    # without wave synchronisation; its bfloat16 output keeps the 256-wide k
    # tile and launches without wave synchronisation when dW has at most
    # "k256_max_out_elems" elements (E * N * K).
    # Timed on B200 (sm_100a) and GB300 (sm_103a), back-to-back launches of
    # each call for 4 s after the same warm-up, against the plan without the
    # class (wave-synchronised 256-wide k tile): every timed class call was as
    # fast or faster except the bfloat16 output of N 7168, K 7168 over 33
    # groups (65537 rows), up to 4 % slower without wave synchronisation;
    # k256_max_out_elems is the largest timed bfloat16 dW that was not slower
    # (N 4096, K 7168, 32 groups).
    "wgrad_small_m": {
        "archs": ["sm_100a", "sm_103a"],
        "min_k": 4096,
        "max_k": 7168,
        "min_n": 256,
        "max_n": 7168,
        "groups": [4, 64],
        "min_rows_per_group": 1024,
        "k256_max_out_elems": 939524096,
    },
    "wave_sync_words": 2,
    "sched_words": 4224,
    "sched_rest": [0, 2147483648, 0],
    "domain_split_archs": ["sm_100a", "sm_103a"],
    "domain_split_ops": ["dgrad"],
    "domain_split_max_weight_elems": 12582912,
    # A forward pass with the 512-column tile (wide_block_n) over at least
    # one_queue_fwd_min_rows[arch] rows passes every cluster to claim queue 0 (c0 =
    # clusters, c1 = 0; cake_backend.one_queue_fwd) in place of the even split: one
    # row-block-major walk that all clusters share, so the two locality domains walk
    # the same row blocks at the same time and each X row block is read from DRAM
    # once.  With the even split each domain takes half of the column tiles of every
    # row block through its own queue; the two walks drift apart over a long launch,
    # and a row block that one domain reads late has left L2, so X is read again.
    # Measured on 148-SM sm_100a (1000 W power cap) with ncu at base clock: the
    # wide programs read 1.36 to 1.79 times the X and W bytes from DRAM with the
    # even split and 1.000 to 1.010 times with one queue (seven forward shapes of
    # 524287 and 2097024 rows, 32 and 128 groups, reductions 1024 and 1792, outputs
    # 3584 to 8192 columns), the same instructions and DRAM writes; in sustained
    # power-capped eager calls one queue was faster at all 19 timed shapes of 262144
    # to 2097024 rows (1.0005 to 1.0282 times), level at 163808 rows (1.0011) and
    # slower at 16384 and 32768 rows (0.990).  The split only orders the claims;
    # every tile is still computed once with its k steps in order, so the output
    # bits do not depend on it.
    "one_queue_fwd_min_rows": {"sm_100a": 262144},
    # A forward pass with the 512-column tile over at least
    # one_queue_fwd_capture_min_rows[arch] rows (per launch) whose group weight has at
    # most one_queue_fwd_capture_max_weight_elems[arch] elements (N * K) plans
    # capture_queue_split "die_gated" (cake_backend.one_queue_fwd_capture): captured
    # into a CUDA graph on a reserved scheduler workspace whose probed split differs
    # by at least one_queue_fwd_capture_min_pair_gap[arch] SM pairs, it passes every
    # cluster to claim queue 0 (c0 = clusters, c1 = 0).  On a 152-SM sm_103a GPU the
    # gap is 4 pairs where a die of 80 SMs sits beside one of 72 (40 and 36 pairs),
    # 2 for 78 and 74 SMs and 0 for 76 and 76.  An eager launch, a launch for
    # another device and a captured launch without a probed reserved workspace keep
    # the plan's split.  Timed in CUDA graphs through both packages on six 80/72
    # GPUs of three nodes (8 rounds; 131072 to 655360 rows, 32 and 64 groups, N 1024
    # and 4096, K 1024 and 1088), one queue took 0.959 to 0.992 times the time of the
    # even split.  In an earlier run one queue was 1.012 times slower at 65536 rows
    # on one 80/72 GPU, and on 76/76 GPUs 1.007 to 1.009 times slower at 262144 and
    # 327680 rows, hence the floor and the gap.  The weight bound is
    # domain_split_max_weight_elems (the timed weights had at most 4456448 elements).
    # The split only orders the claims, so the output bits do not depend on it.
    "one_queue_fwd_capture_min_rows": {"sm_103a": 131072},
    "one_queue_fwd_capture_min_pair_gap": {"sm_103a": 4},
    "one_queue_fwd_capture_max_weight_elems": {"sm_103a": 12582912},
    "wgrad_tail_split": 1,
    "tail_plan": {
        "max_splits": 16,
        "sm_clock_ghz": 1.8,
        "dram_tbps": 6.0,
        "launch_us": 5.0,
        "cycles_per_step": {256: 512, 512: 1024},
    },
    # The architectures whose 512-wide k tile routes bind builds that add their
    # split tail in place with unordered reductions
    # (``cake_backend.wgrad_unordered_tail``): none, the registry holds no such
    # build.  An architecture listed here launches an order-varying weight
    # gradient, which alerts under torch's deterministic mode.
    "unordered_tail_archs": [],
    # The architectures whose 512-wide k tile routes bind the ordered one-launch
    # split-tail builds (``cake_backend.wgrad_ordered_tail``): every architecture
    # of the k512 routes.  No architecture may be listed in both lists.
    "ordered_tail_archs": ["sm_100a", "sm_103a", "sm_107a"],
    # The cost model of the one-launch split tail, ordered or unordered
    # (``cake_backend.wgrad_atomic_tail_plan``): the keys of ``tail_plan``.
    "atomic_tail_plan": {
        "max_splits": 16,
        "sm_clock_ghz": 1.8,
        "dram_tbps": 6.0,
        "launch_us": 5.0,
        "cycles_per_step": {256: 512, 512: 1024},
    },
    # Where a 512-wide k tile weight gradient binds the queue walk
    # (``cake_backend.wgrad_queue_walk``): the ``main_halves_queue`` stage, or
    # ``main_halves_queue_acc`` for a fused accumulate, in place of the
    # stage the host selects.  A call takes it when one rule names the device's
    # architecture and SM count, the selected stage, the kind of output
    # (``"bfloat16"`` / ``"float32"`` overwrite, the fused BF16 accumulate
    # under ``"bfloat16"``, ``"accumulate"`` for the fused FP32 accumulate)
    # and a range ``[min, max]`` holding the group count,
    # and meets the rule's optional bounds (``cake_backend.QUEUE_RULE_BOUNDS``),
    # each a ``[min, max]`` with both ends included (a None end leaves that side
    # open) that applies only where the rule has its key: ``"rows"`` on the
    # rows ``sum_m`` (every row of ``g`` and ``x``, for an ``m_indptr`` row
    # table too), ``"rows_per_group"`` on ``sum_m / E`` (exactly:
    # ``min * E <= sum_m <= max * E``), ``"n"`` on ``N`` and ``"k"`` on ``K``
    # of ``dW[e]``; every other call keeps its stage.  The sm_100a rules have
    # no optional bound, except the tile-order rule described below.  The
    # 152-SM sm_103a rules were timed against the
    # stage they replace on GB300 GPUs (nine GPUs of three host sets), at N of
    # 2048 to 4096 with K of 4096 to 7168 (``main_wave_halves``) and N of 4096
    # to 7168 with K of 1024 and 2048 (``main_halves``), 4 to 32 groups and
    # 65536 to 655360 rows (balanced, skewed and one empty group), eager and
    # graph, ``[E]`` and ``m_indptr`` row tables:
    #
    # - ``main_wave_halves``, bfloat16 and the fused accumulate at 4 to 32
    #   groups: N <= 2048 with K >= 4097 at any row count, and N >= 2049 up to
    #   196608 rows; at 32 groups also N of 4096 with K of 4096 to 7168 up to
    #   327680 rows, and bfloat16 at N of 2048 and K of 4096 up to 327680 rows;
    #   at 8 groups also the fused accumulate at N of 3072 to 4096 with K of
    #   6144 to 7168 up to 327680 rows, and bfloat16 at N of 4096 with K of
    #   5120 to 6144 up to 262144 rows.  The 0.3.5 rule (every such call) named
    #   49 timed calls that were slower than ``main_wave_halves``, mostly at
    #   large row counts.  The rules fitted to that timing name three of them,
    #   all at 32 groups and 327680 balanced rows (bfloat16 and the fused
    #   accumulate at N of 4096 and K of 4096; bfloat16 at N of 2048 and K of
    #   4096): with skewed rows the same shapes were faster, and the host does
    #   not see how the rows split, so these shapes keep their 0.3.5 binding.
    #   N of 2048 was timed at K of 4096, where the queue walk was level or
    #   slower on most calls, and at K of 7168, where it was faster on every
    #   call; K between them was not timed.  The 8-group rules and the fused
    #   accumulate at 32 groups with K above 6144 keep the 0.3.5 binding where
    #   the release timing on GB300 (three hosts) found calls that the fitted
    #   rules moved off the queue walk slower than 0.3.5: the fused accumulate
    #   at 8 groups (N of 3072 with K of 7168 and 327680 balanced rows, N of
    #   4096 with K of 6144 and 262144 skewed rows) and at 32 groups (N of 4096
    #   with K of 7168, 327680 skewed rows), and bfloat16 at 8 groups (N of
    #   4096 with K of 5120 and of 6144, 262144 rows).
    # - ``main_halves``, the fused accumulate at 8 to 16 groups, except at 8
    #   groups with N of 4096 and K of 1024, where a call with one empty group
    #   was slower.
    # - ``main_wave_halves``, float32, at 4 to 32 groups: N of 2048 to 4096
    #   with K of 5632 to 7168, 65536 to 196608 rows and at least 4096 rows per
    #   group.  ``main_halves``, float32, at 8 to 16 groups: N of 6144 to 7168
    #   with K of 2048 and 8192 to 40960 rows per group.  No timed call in
    #   these bounds was slower, with balanced, skewed and one-empty rows; the
    #   bounds are the edges of the timed calls.  At 4 groups ``main_halves``
    #   was slower with skewed and one-empty rows.  A composed float32
    #   accumulate binds the float32 rules (its overwrite programs).
    # The first rules (``"raster_rows": 0``, ``cake_backend.QUEUE_RULE_RASTER``)
    # bind the queue walk with k blocks fastest at exactly the timed calls:
    # N of 6144 with K of 1024, 16 groups and 655360 rows (float32, 148-SM
    # sm_100a and 152-SM sm_103a), N of 6144 with K of 2048, 16 groups and
    # 327680 rows (bfloat16, the bound programs of a bfloat16 accumulate
    # included, composed or fused; 152-SM sm_103a), and N of 6144 with K of
    # 2048, 6 groups and
    # 131072 rows (float32, 152-SM sm_103a).  On the queue walk adjacent tile
    # indices run together, and with k blocks fastest the tiles that read the
    # same G strip, the larger operand of these calls, are adjacent: the
    # launch reads about the DRAM bytes of the cuDNN grouped GEMM instead of
    # 40 to 90 % more.  Timed with the same 2 s matmul before every arm (the
    # sustained power-capped state), five rounds: on GB300 the float32
    # 655360-row call ran 5045 us against 5205 us on its stage (cuDNN 5057
    # us), the bfloat16 call 5091 against 5281 us, the 6-group call 2024
    # against 2040 us; on B200 the float32 655360-row call ran 6150 against
    # 6359 us.  The raster of the stage's own plan (n blocks fastest for the
    # 1024-wide K) was slower on the queue walk (GB300 5145 us, B200 6325 us).
    # Calls outside these exact shapes keep their stage (their bounds are
    # the timed calls only; skewed rows were timed for the bfloat16 call).
    # The two rules for N of 7168 with K of 2048, 64 groups and 131072 to 131073
    # rows (bfloat16, 148-SM sm_100a and 152-SM sm_103a, ``"raster_rows": 0``)
    # bind the queue walk with k blocks fastest at the call ``k512_tile_rules``
    # gives the 512-wide k tile.  At base clock the queue walk took 1.026
    # (GB300) / 0.997 (B200) times the GEMM cycles of the cuDNN grouped GEMM,
    # against 1.045 / 1.014 on ``main_halves``; with the same 2 s matmul
    # before every arm it ran 2299 against 2319 us (GB300) and 2813 against
    # 2984 us (B200) per call (``k512_tile_rules``).  Calls outside these exact
    # shapes keep their stage.
    # The rule for N of 2048 with K of 7168, 4 groups and 16384 rows (float32,
    # 152-SM sm_103a, ``main_wave_halves``; no tile order, so the stage's plan
    # applies) binds the queue walk at exactly that call, where the
    # deterministic package's float32 rule for N of 2048 with K of 6144 or more
    # binds its own.  The call's tail tiles run whole (``tail_splits`` 1), so
    # the gain is the queue walk's tile order.  Timed on GB300 with the same
    # 2 s matmul before every arm and 3 s of back-to-back calls (five rounds)
    # it ran 275.5 against 282.3 us per call (cuDNN 283.3 us), and with CUPTI
    # at full clock 258.3 against 263.0 us in a CUDA graph.  Calls outside this
    # exact shape keep their stage.
    # The two rules for N of 4096 with K of 7168, 32 groups and 65536 rows and
    # for N of 7168 with K of 7168, 33 groups and 65537 rows (bfloat16, 152-SM
    # sm_103a, no tile-order key: the plan's own order) bind the queue walk at
    # the two small-M calls ``k512_tile_rules`` gives the 512-wide k tile.  At
    # N 7168, at base clock, the queue walk took 1.024 times the GEMM cycles of
    # the cuDNN grouped GEMM against 1.042 on the 256-wide tile, and with the
    # same 2 s matmul before every arm it ran 4031 against 4093 us on
    # ``main_halves``; at N 4096 the queue walk ran 2223 us (``main_halves``
    # 2239 us in the earlier timing, the 256-wide tile 2276 to 2299 us).
    # Calls outside these exact shapes keep their stage.
    # The two rules for N of 6144 and of 7168 with K of 2048, 8 groups and
    # 131072 rows (bfloat16, the bound programs of a bfloat16 accumulate
    # included; 152-SM sm_103a, no tile-order key) are the deterministic
    # package's rules for the same calls.  Timed on GB300 per call in one
    # process against ``main_halves`` (eight cells per group; balanced, skewed,
    # one, two and four of eight groups empty; eager and CUDA graphs; ``[E]``
    # and ``m_indptr`` row tables), the bfloat16 overwrite on the queue walk
    # was faster in 39 of 40 groups (confirmed in 38) and mixed in one (N 6144,
    # skewed groups, eager, ``[E]``: 2010.6 against 1998.6 us in the median):
    # for example 2080.9 against 2169.5 us eager at N 6144 with four of eight
    # groups empty (cuDNN 2082.4 us).  The composed bfloat16 accumulate of these
    # calls was confirmed faster in 37 of 40 groups and slower in one (N 6144,
    # skewed groups, CUDA graph, ``m_indptr``: 2074.4 against 2068.6 us).
    # Calls outside these exact shapes keep their stage.
    "queue_walk": [
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [64, 64],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "rows": [131072, 131073],
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [64, 64],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "rows": [131072, 131073],
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [16, 16],
            "n": [6144, 6144],
            "k": [1024, 1024],
            "rows": [655360, 655360],
            "raster_rows": 0,
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [16, 16],
            "n": [6144, 6144],
            "k": [1024, 1024],
            "rows": [655360, 655360],
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [16, 16],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "rows": [327680, 327680],
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [6, 6],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "rows": [131072, 131072],
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "n": [4096, 4096],
            "k": [7168, 7168],
            "rows": [65536, 65536],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [33, 33],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "rows": [65537, 65537],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16", "accumulate"],
            "groups": [4, 32],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["bfloat16", "accumulate"],
            "groups": [8, 32],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["accumulate"],
            "groups": [4, 32],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [16, 32],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16", "accumulate"],
            "groups": [4, 32],
            "n": [None, 2048],
            "k": [4097, None],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16", "accumulate"],
            "groups": [4, 32],
            "n": [2049, None],
            "rows": [None, 196608],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16", "accumulate"],
            "groups": [32, 32],
            "n": [4096, 4096],
            "k": [4096, 7168],
            "rows": [None, 327680],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["accumulate"],
            "groups": [8, 8],
            "n": [3072, 4096],
            "k": [6144, 7168],
            "rows": [None, 327680],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [8, 8],
            "n": [4096, 4096],
            "k": [5120, 6144],
            "rows": [None, 262144],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "n": [2048, 2048],
            "k": [4096, 4096],
            "rows": [None, 327680],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["accumulate"],
            "groups": [8, 16],
            "n": [None, 4095],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["accumulate"],
            "groups": [8, 16],
            "n": [4097, None],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["accumulate"],
            "groups": [8, 16],
            "n": [4096, 4096],
            "k": [None, 1023],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["accumulate"],
            "groups": [8, 16],
            "n": [4096, 4096],
            "k": [1025, None],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["accumulate"],
            "groups": [9, 16],
            "n": [4096, 4096],
            "k": [1024, 1024],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["float32"],
            "groups": [4, 32],
            "n": [2048, 4096],
            "k": [5632, 7168],
            "rows": [65536, 196608],
            "rows_per_group": [4096, None],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["float32"],
            "groups": [4, 4],
            "n": [2048, 2048],
            "k": [7168, 7168],
            "rows": [16384, 16384],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [8, 16],
            "n": [6144, 7168],
            "k": [2048, 2048],
            "rows_per_group": [8192, 40960],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [8, 8],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "rows": [131072, 131072],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [8, 8],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "rows": [131072, 131072],
        },
    ],
    # The u32 words of the queue walk's tile counters (``queue_sched``).
    "queue_sched_words": 2,
    # The accumulating weight gradients that bind the deterministic copies
    # (``cake_backend.wgrad_det_copy``; ``plan["accumulate"] == "fused"``): this
    # package's copies of the deterministic package's accumulate build of the
    # selected stage (``stage + ACC_SUFFIX + DET_COPY_SUFFIX``), or of its queue
    # walk's where the rule's ``"queue"`` key is true (``QUEUE_STAGE + ACC_SUFFIX
    # + DET_COPY_SUFFIX``; no ``queue_walk`` rule is read for a copy), and of its
    # tail reduce (``TAIL_REDUCE_ACC``, on the route of the split tail), launched
    # with the deterministic package's two-launch plan.  A rule names the
    # device's architecture and SM count, the dtype of ``out`` (``"bfloat16"`` /
    # ``"float32"``), the selected stage (``"stage"``, before the queue walk) and
    # a range ``[min, max]`` holding the group count (a None ``max`` leaves it
    # open above), and may add the optional bounds of a ``queue_walk`` rule
    # (``cake_backend.QUEUE_RULE_BOUNDS``, read the same way).  The host checks
    # these rules before ``composed_accumulate_rules``.  The rules name the bf16
    # accumulate on 212-SM sm_107a whose selected stage is main_halves (any
    # group count and shape), single shapes on 148-SM sm_100a and 152-SM
    # sm_103a, for a bf16 or an fp32 out, three single shapes on 212-SM
    # sm_107a whose selected stage is main_halves_k256t, for a bf16 out (the
    # split tail is the 256-wide k tile's), and one single shape on 212-SM
    # sm_107a whose selected stage is main_halves, for an fp32 out: each its
    # group count, its rows (every row of g and x; a skewed split of the same
    # shape is the same call), N and K, with the stage the call selects and the
    # deterministic package's queue walk choice for it.  The last eight rules
    # name shapes where this package's route was slower than the deterministic
    # package in the same process in some group (eager or CUDA graph): there the
    # call runs the deterministic package's machine code and plan, even where
    # this package's own route was faster in another group of the shape.
    "det_copy_accumulate_rules": [
        {
            "arch": "sm_107a",
            "sm_counts": [212],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [1, None],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [33, 33],
            "rows": [135168, 135168],
            "n": [4096, 4096],
            "k": [2048, 2048],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [16, 16],
            "rows": [131073, 131073],
            "n": [4096, 4096],
            "k": [4096, 4096],
            "queue": True,
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [16, 16],
            "rows": [327680, 327680],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "queue": True,
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "rows": [131072, 131072],
            "n": [4096, 4096],
            "k": [6144, 6144],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [4, 4],
            "rows": [112576, 112576],
            "n": [6144, 6144],
            "k": [2048, 2048],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "rows": [131072, 131072],
            "n": [4096, 4096],
            "k": [2048, 2048],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [16, 16],
            "rows": [327680, 327680],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "queue": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "rows": [131072, 131072],
            "n": [4096, 4096],
            "k": [6144, 6144],
            "queue": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [4, 4],
            "rows": [112576, 112576],
            "n": [6144, 6144],
            "k": [2048, 2048],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [33, 33],
            "rows": [65537, 65537],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "queue": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "rows": [655360, 655360],
            "n": [4096, 4096],
            "k": [4096, 4096],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "queue": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "queue": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [4096, 4096],
            "k": [1024, 1024],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [6, 6],
            "rows": [16384, 16384],
            "n": [1024, 1024],
            "k": [4096, 4096],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [8, 8],
            "rows": [8192, 8192],
            "n": [256, 256],
            "k": [4096, 4096],
            "queue": True,
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "rows": [131072, 131072],
            "n": [4096, 4096],
            "k": [2048, 2048],
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [16, 16],
            "rows": [131072, 131072],
            "n": [4096, 4096],
            "k": [4096, 4096],
            "queue": True,
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [33, 33],
            "rows": [65537, 65537],
            "n": [7168, 7168],
            "k": [7168, 7168],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "rows": [655360, 655360],
            "n": [3840, 3840],
            "k": [7168, 7168],
            "queue": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [6, 6],
            "rows": [16384, 16384],
            "n": [1024, 1024],
            "k": [4096, 4096],
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [8, 8],
            "rows": [16384, 16384],
            "n": [2048, 2048],
            "k": [4096, 4096],
            "queue": True,
        },
        {
            "arch": "sm_107a",
            "sm_counts": [212],
            "stage": "main_halves_k256t",
            "outputs": ["bfloat16"],
            "groups": [16, 16],
            "rows": [327680, 327680],
            "n": [6144, 6144],
            "k": [2048, 2048],
        },
        {
            "arch": "sm_107a",
            "sm_counts": [212],
            "stage": "main_halves_k256t",
            "outputs": ["bfloat16"],
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [6144, 6144],
            "k": [2048, 2048],
        },
        {
            "arch": "sm_107a",
            "sm_counts": [212],
            "stage": "main_halves_k256t",
            "outputs": ["bfloat16"],
            "groups": [32, 32],
            "rows": [327680, 327680],
            "n": [4096, 4096],
            "k": [1024, 1024],
        },
        {
            "arch": "sm_107a",
            "sm_counts": [212],
            "stage": "main_halves",
            "outputs": ["float32"],
            "groups": [32, 32],
            "rows": [131072, 131072],
            "n": [4096, 4096],
            "k": [4096, 4096],
        },
    ],
    # The overwriting weight gradients that bind the deterministic copies of the
    # overwrite builds (``cake_backend.wgrad_det_copy_overwrite``; module docstring,
    # overwrite copies): this package's copy of the deterministic package's stage of
    # the call (``rule["copy"] + DET_COPY_SUFFIX``), and this package's tail reduce at
    # the 512-wide k tile (``TAIL_REDUCE_ST``), launched with the deterministic
    # package's two-launch plan.  A rule names the device's architecture and SM count,
    # the dtype of ``out``, the selected stage (``"stage"``), the storage class of
    # ``out`` (``"align"``: 32 for an ``ACC_ALIGN``-byte aligned base and pitches, 16
    # for ``F32_OUT_ALIGN``-byte aligned only), a range ``[min, max]`` holding the group
    # count, the optional bounds of a ``queue_walk`` rule
    # (``cake_backend.QUEUE_RULE_BOUNDS``), the copy (``"copy"``) and, where the
    # deterministic package's queue rule for the call has one, its tile order
    # (``"raster_rows"``).  The rules name single shapes on 148-SM sm_100a and 152-SM
    # sm_103a, each by its group count, rows (every row of g and x), N, K and storage
    # class, with the stage the call selects and the deterministic package's stage for
    # it.  A rule of the 32-byte class with a true ``"composed"`` key
    # (``cake_backend.OVERWRITE_RULE_COMPOSED``) also names the composed accumulate of
    # the call, whose overwrite writes a contiguous scratch of that class before
    # ``out.add_``.
    # The last fifteen rules name shapes where this package's route was slower than
    # the deterministic package in the same process in some group (eager or CUDA
    # graph): there the call runs the deterministic package's machine code and plan,
    # even where this package's own route was faster in another group of the shape.
    "det_copy_overwrite_rules": [
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [32, 32],
            "rows": [327680, 327680],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [16, 16],
            "rows": [16384, 16384],
            "n": [7168, 7168],
            "k": [4096, 4096],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [16, 16],
            "rows": [16384, 16384],
            "n": [7168, 7168],
            "k": [4096, 4096],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [24, 24],
            "rows": [98304, 98304],
            "n": [4096, 4096],
            "k": [5632, 5632],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [6, 6],
            "rows": [16384, 16384],
            "n": [1024, 1024],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [6, 6],
            "rows": [16384, 16384],
            "n": [1024, 1024],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_wave_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [4, 4],
            "rows": [16384, 16384],
            "n": [2048, 2048],
            "k": [7168, 7168],
            "copy": "main_wave_halves",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [8, 8],
            "rows": [8192, 8192],
            "n": [256, 256],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [8, 8],
            "rows": [8192, 8192],
            "n": [256, 256],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "align": 32,
            "groups": [64, 64],
            "rows": [131073, 131073],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "copy": "main_halves_queue",
            "raster_rows": 0,
        },
        # The four rules for N of 6144 and of 7168 with K of 2048, 8 groups and
        # 131072 rows (bfloat16, both storage classes; 152-SM sm_103a, no tile-order
        # key) bind the copy of the deterministic package's queue walk, which the
        # ``queue_walk`` rules of both packages give these calls.  Timed on GB300 per
        # call (eight cells per group, the arms prepared in a balanced order), this
        # package's own queue walk build ran slower than the deterministic package's
        # at N 6144 in 9 of the 12 groups of an ``out`` 32 or 16 bytes past its
        # base or with a row pitch 16 bytes past K (by 0.5 to 0.9 % in the median
        # of the paired cells, e.g. 2084.1 against 2066.7 us eager with that row
        # pitch).
        # The two of the 32-byte class also name the composed bfloat16 accumulate of
        # these calls (an ``out`` 16 or 8 bytes off its 32-byte alignment): there the
        # composed route on this package's queue walk ran slower than the
        # deterministic package's composed route at N 6144 in 6 of 8 groups (by 0.5
        # to 1.0 %, e.g. 2030.7 against 2012.8 us in a CUDA graph).
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "align": 32,
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "copy": "main_halves_queue",
            "composed": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "align": 16,
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "align": 32,
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "copy": "main_halves_queue",
            "composed": True,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["bfloat16"],
            "align": 16,
            "groups": [8, 8],
            "rows": [131072, 131072],
            "n": [7168, 7168],
            "k": [2048, 2048],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [33, 33],
            "rows": [65537, 65537],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "copy": "main_halves",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [33, 33],
            "rows": [65537, 65537],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "copy": "main_halves",
        },
        {
            "arch": "sm_100a",
            "sm_counts": [148],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [16, 16],
            "rows": [655360, 655360],
            "n": [6144, 6144],
            "k": [1024, 1024],
            "copy": "main_halves_queue",
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [6, 6],
            "rows": [131072, 131072],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [4, 4],
            "rows": [16384, 16384],
            "n": [2048, 2048],
            "k": [7168, 7168],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_wave_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [4, 4],
            "rows": [16384, 16384],
            "n": [2048, 2048],
            "k": [7168, 7168],
            "copy": "main_halves_queue",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [16, 16],
            "rows": [655360, 655360],
            "n": [6144, 6144],
            "k": [1024, 1024],
            "copy": "main_halves_queue",
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [16, 16],
            "rows": [655360, 655360],
            "n": [6144, 6144],
            "k": [1024, 1024],
            "copy": "main_halves_queue",
            "raster_rows": 0,
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [4, 4],
            "rows": [131072, 131072],
            "n": [6144, 6144],
            "k": [2048, 2048],
            "copy": "main_wave_halves",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [6, 6],
            "rows": [16384, 16384],
            "n": [1024, 1024],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [6, 6],
            "rows": [16384, 16384],
            "n": [1024, 1024],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [8, 8],
            "rows": [8192, 8192],
            "n": [256, 256],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [8, 8],
            "rows": [8192, 8192],
            "n": [256, 256],
            "k": [4096, 4096],
            "copy": "main_halves",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 32,
            "groups": [33, 33],
            "rows": [65537, 65537],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "copy": "main_halves",
        },
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "stage": "main_halves",
            "outputs": ["float32"],
            "align": 16,
            "groups": [33, 33],
            "rows": [65537, 65537],
            "n": [7168, 7168],
            "k": [7168, 7168],
            "copy": "main_halves",
        },
    ],
    # The accumulating weight gradients that take the composed route where they
    # would be fused (``cake_backend.wgrad_composed_rule``;
    # ``plan["accumulate_reason"] == "rule"``): the overwrite into a scratch of
    # ``out.dtype``, then ``out.add_``.  A rule names the device's architecture
    # and SM count, the dtype of ``out`` (``"bfloat16"`` / ``"float32"``) and a
    # range ``[min, max]`` holding the group count (a None ``max`` leaves it open
    # above); it may name the selected stage (``"stage"``, before the queue walk;
    # a rule without it names every stage) and add the optional bounds of a
    # ``queue_walk`` rule (``cake_backend.QUEUE_RULE_BOUNDS``, read the same way).
    # The composed route binds the overwrite's programs, so the overwrite's
    # ``queue_walk`` rules bind them.  The first rule names every bf16 accumulate on
    # 152-SM sm_103a (any stage, group count and shape), where the one-launch
    # fused build was never faster than the composed route and was slower at four
    # of six timed shapes.  Timed on GB300 per call against the composed route of
    # the previous release, eight cells over two hosts each, it was slower in 10
    # of 24 groups and faster in none, e.g. 4258 against 4151 us (composed) eager
    # and 4157 against 4048 us in a CUDA graph at N of 4096, K of 6144, 32 groups
    # and 131072 rows; with the same binary forced to compose, N of 6144, K of
    # 2048, 16 groups and 327680 skewed rows ran 4692 us composed against 4728 us
    # fused in a CUDA graph.  The composed route allocates its ``E * N * K``
    # scratch per preparation (384 MiB at that call).  The second rule names the
    # bf16 accumulate on 212-SM sm_107a whose selected stage is main_halves (any
    # group count and shape; main_halves_k256t keeps its fused build).  Timed on
    # VR200 per call against the composed route of the previous release, eight
    # cells over two hosts each, the fused build was slower in all 8 groups at N
    # of 4096, K of 4096 and 6144, 32 groups and 131072 rows, e.g. 2526 against
    # 2435 us in a CUDA graph at K of 6144 (the deterministic package's fused
    # build was faster there); the scratch is 1.5 GiB at that call.  A call that
    # a ``det_copy_accumulate_rules`` rule names binds the deterministic copies
    # where they can bind, so the second rule names only such a call whose
    # copies cannot (a library that cannot load, a route without them).  The
    # deterministic package keeps its fused builds, and every other call keeps
    # its route.
    "composed_accumulate_rules": [
        {
            "arch": "sm_103a",
            "sm_counts": [152],
            "outputs": ["bfloat16"],
            "groups": [1, None],
        },
        {
            "arch": "sm_107a",
            "sm_counts": [212],
            "outputs": ["bfloat16"],
            "groups": [1, None],
            "stage": "main_halves",
        },
    ],
    # The architectures where a forward or data gradient whose output span passes ``int32_elems``
    # elements launches its stage once per row chunk that fits (``cake_backend``, wide outputs); on the
    # others such a call is refused.
    "wide_rows_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "int32_elems": 2147483647,
    # A forward or data gradient whose output span passes int32_elems launches, in place of
    # its stage in row chunks, the 64-bit row twin of the stage that rows64_stages names for
    # the architecture where the route serves it, once over the whole call
    # (cake_backend.rows64_stage): the same build with 64-bit row offsets into out (main_r64
    # also stages its stores through shared memory and writes them in coalesced 16-byte
    # lines), which gives the bits of the stage, with no row-table kernel and no second
    # launch.  main's twin serves a reduction (the forward K, the data gradient's N) of at
    # most rows64_main_max_reduction: its operand ring is five stages deep (seven in main).
    # Such a call whose reduction lies in a band of rows64_main_bands for its architecture
    # and op (both ends included) takes main and its twin in place of the stage it selects
    # (both tiles give the same bits).  The routes also serve main_wide_ts22_r64, the twin of
    # main_wide_ts22 on sm_100a, but no stage here names it: a wide call that selects
    # main_wide_ts22 keeps its row chunks.  Timed on 148-SM sm_100a against those chunks (18
    # calls of 516,223 to 4,194,304 rows, both row tables, eager and in CUDA graphs), that
    # twin was slower or mixed beyond the A/A noise in 45 of 144 groups: in CUDA graphs where
    # the call takes two chunks, and in both modes where it takes four to nine; main_r64 was
    # faster than main's row chunks in all 144 groups of 18 calls.
    "rows64_stages": {
        "sm_100a": {"main": "main_r64"},
        "sm_103a": {"main": "main_r64"},
    },
    "rows64_main_max_reduction": 512,
    "rows64_main_bands": {
        "sm_103a": {"fwd": [384, 512], "dgrad": [384, 512]},
    },
    # A forward or data gradient whose output span fits int32_elems launches main_r64 (main's
    # 64-bit row twin above) with the 256-column tile in place of the stage it selects where a
    # band of main_r64_bands for its architecture and op holds it (cake_backend.main_r64_band):
    # its reduction (the forward K, the data gradient's N) from "min_reduction" to
    # "max_reduction" (at most rows64_main_max_reduction), at least "min_rows" rows (sum_m) and
    # at least "min_rows_per_group" rows per group (sum_m // E), every end included.  Timed in one
    # process per shape against the stage each call takes without the bands (main on 148-SM
    # sm_100a; main, main_wide or main_wide_ts33 on 152-SM sm_103a), [E] row tables (and m_indptr
    # tables for two shapes), eager and in CUDA graphs: in the bands (35 shapes: reductions 64 to
    # 512, 262144 to 524287 rows, 1 to 65 groups, 4096 to 262144 rows per group, outputs 2048 to
    # 7168 columns) main_r64 was faster beyond the A/A noise in 142 of the 148 cells (the stage it
    # replaces took 1.06 to 1.43 times as long on sm_100a, 1.05 to 1.44 times on sm_103a) and no
    # cell was slower.  Below the bands it was slower in some cells: groups of 512 to 1023 rows at a
    # reduction of 384 (32768 rows, both architectures) and 163808 rows in 32 groups at 320
    # (sm_103a).  main_r64 differs from main in its stores, its 64-bit row offsets and its operand
    # ring; every element accumulates its k steps in the same order, so the bands change no output
    # bit.
    "main_r64_bands": {
        "sm_100a": {
            "fwd": [
                {
                    "min_reduction": 64,
                    "max_reduction": 512,
                    "min_rows": 262144,
                    "min_rows_per_group": 4096,
                }
            ],
            "dgrad": [
                {
                    "min_reduction": 64,
                    "max_reduction": 512,
                    "min_rows": 262144,
                    "min_rows_per_group": 4096,
                }
            ],
        },
        "sm_103a": {
            "fwd": [
                {
                    "min_reduction": 64,
                    "max_reduction": 512,
                    "min_rows": 262144,
                    "min_rows_per_group": 4096,
                }
            ],
            "dgrad": [
                {
                    "min_reduction": 64,
                    "max_reduction": 512,
                    "min_rows": 262144,
                    "min_rows_per_group": 4096,
                }
            ],
        },
    },
    # A forward or data gradient whose reduction (the forward K, the data gradient's N) is at
    # least wide_posted_min_reduction binds, in place of its wide stage (after the 64-bit row
    # twin), the posted twin of that stage that wide_posted_stages names for the architecture
    # where the route serves it (cake_backend.wide_posted_stage): the same build whose leader
    # load thread decodes each claimed ticket once and posts the item to a shared work ring
    # the other roles read, which gives the bits of the stage.  A reduction of at most 512
    # keeps the stage.  main_wide_ts22_r64_pw twins main_wide_ts22_r64, which rows64_stages
    # names for no stage, so no call binds it.
    "wide_posted_stages": {
        "sm_100a": {
            "main_wide": "main_wide_pw",
            "main_wide_ts22": "main_wide_ts22_pw",
            "main_wide_ef": "main_wide_ef_pw",
            "main_wide_ts22_r64": "main_wide_ts22_r64_pw",
        },
        "sm_103a": {
            "main_wide": "main_wide_pw",
            "main_wide_ts33": "main_wide_ts33_pw",
            "main_wide_ts22": "main_wide_ts22_pw",
            "main_wide_ef": "main_wide_ef_pw",
        },
    },
    "wide_posted_min_reduction": 513,
    # A forward or data gradient that a box of wide_posted_skip_boxes for its architecture and op
    # holds keeps its wide stage in place of the posted twin (cake_backend.wide_posted_skip).  A
    # box gives [min, max] ranges, both ends included, of the reduction (the forward K, the data
    # gradient's N), the output width (the forward N, the data gradient's K), the groups and the
    # rows per group (sum_m // groups).  Timed on 148-SM sm_100a against the stage (both row
    # tables, eager and in CUDA graphs), the posted twin was slower beyond the A/A noise of the
    # GPU in CUDA graphs at these three calls, by up to 0.15 % (25,258.85 us against 25,210.58 us
    # for the data gradient); the stage and its twin give the same bits and the same plan.
    "wide_posted_skip_boxes": {
        "sm_100a": {
            "fwd": [
                {
                    "reduction": [1344, 1344],
                    "width": [4096, 4096],
                    "groups": [32, 32],
                    "rows_per_group": [16383, 16383],
                },
                {
                    "reduction": [1600, 1600],
                    "width": [4096, 4096],
                    "groups": [32, 32],
                    "rows_per_group": [16383, 16383],
                },
            ],
            "dgrad": [
                {
                    "reduction": [2048, 2048],
                    "width": [4096, 4096],
                    "groups": [16, 16],
                    "rows_per_group": [131072, 131072],
                },
            ],
        },
    },
}

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
OPS = ("fwd", "dgrad", "wgrad")
# The name suffix of a route's lead twin (the lead routes, above).
LEAD_SUFFIX = "_lead"


def lead_route(name: str) -> str:
    """The lead twin of route ``name``: the route whose stages bind the ``offs_lead`` twins of its
    programs (``lead_twin``), which the host binds for an ``m_indptr[E + 1]`` row table."""
    if is_lead_route(name):
        raise ValueError(f"route {name!r} is a lead route; it has no lead twin")
    return name + LEAD_SUFFIX


def is_lead_route(name: str) -> bool:
    """True for the name of a lead twin route (``lead_route``)."""
    return name.endswith(LEAD_SUFFIX)


def lead_route_served(name: str, arch: str) -> bool:
    """True when this checkout registers the lead twin of route ``name`` for ``arch``."""
    route = ROUTES.get(lead_route(name))
    return route is not None and arch in route["arches"]


def lead_twin(program: str) -> str:
    """The ``offs_lead`` twin of ``program``: the ``PROGRAMS`` record ``<program>_lead``
    whose ``twin_of`` names ``program`` (``KeyError`` for a program without one)."""
    twin = program + LEAD_SUFFIX
    if PROGRAMS.get(twin, {}).get("twin_of") != program:
        raise KeyError(f"program {program!r} has no lead twin in PROGRAMS")
    return twin


def record_name(
    op: str, *, out_dtype: Optional[str] = None, tile_k: Optional[int] = None
) -> str:
    """Route key of ``op``; weight-gradient routes are further keyed by output dtype and k tile."""
    if op not in OPS:
        raise ValueError(
            f"unknown grouped GEMM operation {op!r}; expected one of {OPS}"
        )
    base = f"cake_moe_grouped_gemm_{op}"
    if op == "wgrad":
        if out_dtype not in ("bfloat16", "float32") or tile_k not in (256, 512):
            raise ValueError(
                "weight-gradient routes are keyed by out_dtype ('bfloat16' / "
                f"'float32') and tile_k (256 / 512); got {out_dtype!r}, {tile_k!r}"
            )
        base += f"_{'f32' if out_dtype == 'float32' else 'bf16'}_k{tile_k}"
    return base


def program_registered(
    op: str,
    arch: str,
    *,
    out_dtype: Optional[str] = None,
    tile_k: Optional[int] = None,
    lead: bool = False,
) -> bool:
    """True when this checkout registers a route of ``op`` for ``arch``.

    For the weight gradient with ``tile_k=None`` any k tile of ``out_dtype``
    counts; ``out_dtype=None`` accepts either output dtype.  With ``lead=True`` a
    route counts only when its lead twin (``lead_route``) is registered for
    ``arch`` too: then both row-table forms, ``[E]`` and ``m_indptr[E + 1]``, run.
    """
    if arch not in ARCHES:
        return False
    if op != "wgrad":
        names = [record_name(op)]
    else:
        dtypes = (out_dtype,) if out_dtype else ("bfloat16", "float32")
        tiles = (tile_k,) if tile_k else (256, 512)
        names = [
            record_name(op, out_dtype=dtype, tile_k=tile)
            for dtype in dtypes
            for tile in tiles
        ]
    for name in names:
        route = ROUTES.get(name)
        if route is None or arch not in route["arches"]:
            continue
        if not lead or lead_route_served(name, arch):
            return True
    return False


def select_module(
    op: str,
    arch: str,
    *,
    out_dtype: Optional[str] = None,
    tile_k: Optional[int] = None,
) -> str:
    """Return the registered route name serving ``op`` on ``arch`` or raise."""
    if arch not in ARCHES:
        raise ValueError(f"unknown architecture {arch!r}; expected one of {ARCHES}")
    name = record_name(op, out_dtype=out_dtype, tile_k=tile_k)
    route = ROUTES.get(name)
    if route is None or arch not in route["arches"]:
        raise NotImplementedError(
            f"The generated ragged grouped GEMM route {name!r} is not registered for "
            f"{arch} in this checkout (the registry of "
            "cake_pplx._backends.cake_moe_grouped_gemm_nondet_train.cake_jit is filled by the "
            "generated-program export)"
        )
    if route["op"] != op:
        raise RuntimeError(
            f"registered route {name!r} is a {route['op']} route, bound to {op}"
        )
    return name


def stage_binding(name: str, stage: str, arch: str) -> dict[str, Any]:
    """The ``{"name", "program", "specializations"}`` record of ``stage`` of route ``name`` on ``arch``."""
    route = ROUTES[name]
    for item in route["stages"]:
        if item["name"] == stage and arch in PROGRAMS[item["program"]]["arches"]:
            return item
    raise KeyError(f"route {name!r} has no {stage!r} stage on {arch}")


def stage_served(name: str, stage: str, arch: str) -> bool:
    """True when route ``name`` has a ``stage`` stage whose program is built for ``arch``."""
    return any(
        item["name"] == stage and arch in PROGRAMS[item["program"]]["arches"]
        for item in ROUTES[name]["stages"]
    )


def _specialization_items(
    specializations: dict[str, Any],
) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(specializations.items()))


def specialization_tag(specializations: tuple[tuple[str, Any], ...]) -> str:
    """Library-name suffix of a compile-line specialization set: ``_wgrad_tile256`` for
    ``{"WGRAD_TILE": 256}``, empty for none.  ``build.json`` names a specialized build
    ``<library><tag>_<arch>`` and carries its ``-D<KEY>=<value>`` defines in that entry's ``nvcc_flags``."""
    return "".join(f"_{key.lower()}{value}" for key, value in specializations)


def library_name(
    program: str, arch: str, specializations: Optional[dict[str, Any]] = None
) -> str:
    """``build.json`` entry of ``program`` built for ``arch`` under ``specializations``."""
    record = PROGRAMS[program]
    if arch not in record["arches"]:
        raise ValueError(f"program {program!r} is not delivered for {arch}")
    tag = specialization_tag(_specialization_items(specializations or {}))
    return f"{record['library']}{tag}_{arch}"


@functools.cache
def _load_module(program: str, arch: str, specializations: tuple[tuple[str, Any], ...]):
    return cake_build.load_library(library_name(program, arch, dict(specializations)))


def load_module(
    program: str, arch: str, specializations: Optional[dict[str, Any]] = None
):
    """Load (once per program, exact target and specialization) one physical program: the prebuilt
    library under ``aot/`` when the package ships it, else the JIT shim's build of its ``build.json``
    entry."""
    return _load_module(program, arch, _specialization_items(specializations or {}))
