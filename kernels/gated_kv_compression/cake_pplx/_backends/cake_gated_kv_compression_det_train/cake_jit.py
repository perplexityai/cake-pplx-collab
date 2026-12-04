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

Registry and loader glue of the Cake ratio-2 gated KV compression training
kernels: document-bounded pooling of token pairs, forward and backward, width
512 (SM100 / SM103 / SM107).  The checks, the launches and the autograd nodes
are :mod:`.cake_backend`.

Every record of ``MODULES`` is one mechanically generated program: a CUDA
device translation unit plus a tvm-ffi binding, compiled once per
architecture.  A record is keyed by its role name (or ``<role>_<arch>`` for a
role that ships a different program per architecture) and carries the host
plan: the ``role`` it serves, the architectures it is delivered for, the
``run`` entry and its ``grid_rule``.  Every role is served on every
architecture of ``ARCHES`` (of its ``ROLE_ARCHES`` entry, for a role served
on some architectures only) by exactly one record; :func:`role_record` names
it, and :func:`run_module` launches the record of the device's
architecture.  The derived leaves (``library``, ``kernel_symbol``,
``launch``, ``arg_plan``) are written by the generator from the rendered
binding; ``library`` is the program identity
(``cake_gated_kv_compression_det_train_<20 hex>``), so a kernel swap renames
it.  ``MODULES`` is a literal table (the generator and the manifest checker
read it with ``ast.literal_eval``).  What to compile -- sources, digests, nvcc
flags -- is recorded once in ``build.json`` next to this file;
:mod:`.cake_build` serves the library ``<library>_<arch>`` from a prebuilt
``aot/`` file when a builder compiled it and otherwise through the package's
JIT shim from the same sources and flags.

The roles, in launch order:

* ``pair_table`` and ``pair_table_small``: the exclusive prefix of the pair
  counts, ``cu_pairs[0] = 0`` and ``cu_pairs[s + 1] = cu_pairs[s] +
  (cu_seqlens[s + 1] - cu_seqlens[s]) // 2`` (int32 ``[S + 1]``), by one CTA
  that walks the documents in passes with a carried running total:
  ``pair_table`` in passes of 8192 documents (1024 threads of 8),
  ``pair_table_small`` in passes of 256 (256 threads of one), the faster for
  one or two passes.  A pair-table launch of ``S <= small_docs`` documents
  (:func:`small_docs`, 512) runs ``pair_table_small``, of more ``pair_table``;
  both write the same bytes.  A forward launches a pair table only for
  ``S > fuse_docs`` (:func:`fuse_docs`); an explicit backward without a table
  launches one for every ``S``.
* ``fwd`` and ``fwd_unfused``: the forward.  A launch of ``S <= fuse_docs``
  documents runs ``fwd``, of more ``fwd_unfused``; both write the same bytes.
  ``fwd``: one row of 512 columns per output row ``r < G``: the document ``s``
  of ``r`` by a binary search of ``cu_pairs``, the tokens
  ``t0 = cu_seqlens[s] + 2 (r - cu_pairs[s])`` and ``t1 = t0 + 1``, and
  ``out[r] = BF16(softmax-weighted sum of C[t0], C[t1])`` in FP32.  A row
  ``r >= cu_pairs[S]`` (a caller ``G`` above the pair count) is stored as
  zeros and reads nothing.  A launch of ``S <= fuse_docs`` documents (the
  record's ``fuse_docs`` leaf) builds the pair table itself and does not
  search: row ``r``'s ``t0`` is ``cu_seqlens[0] + 2 r`` plus the number of
  odd-length documents before ``r``'s document, counted from ``cu_seqlens``.
  It reads no entry of ``cu_pairs``, and CTA 0 writes all ``S + 1`` entries,
  the bytes ``pair_table`` writes, for the backward.  ``fwd_unfused`` is the
  same forward without the table build: it searches the table the pair table
  wrote, a declared read-only input, with the 32 lanes of a warp (one probe
  of ``cu_pairs`` a lane in each of ``ceil(log2(S) / 5)`` rounds, the last
  also reading the row's ``cu_seqlens`` entry), and is no slower for a pack of
  more than ``fuse_docs`` documents.  One kernel with two schedules, each
  the faster on its architectures: ``fwd`` on ``sm_100a`` and ``sm_103a``,
  and ``fwd_unfused`` on ``sm_100a`` and ``fwd_unfused_sm_103a`` on
  ``sm_103a`` (one program, a record an architecture, so each carries its
  own grid leaves), read ``C`` and ``Z`` in 128-bit lanes (4 FP32 channels,
  128 lanes a row); ``fwd_sm_107a`` and ``fwd_unfused_sm_107a`` on
  ``sm_107a`` read them in 256-bit lanes (8 channels, 64 lanes a row), with
  the same FP32 operations per element.
* ``fwd_wide``: the program of ``fwd_unfused_sm_107a`` (256-bit lanes, two
  warps a row, so two searches a row where the 128-bit lanes run four) on
  ``sm_100a`` (``fwd_wide``) and ``sm_103a`` (``fwd_wide_sm_103a``).  A
  forward of more than ``fuse_docs`` documents runs it in place of
  ``fwd_unfused`` for the packs of its record's capped range, its
  ``capped_min_docs`` to ``capped_max_docs`` documents and at least its
  ``capped_min_rows`` rows (:func:`fwd_wide_region`: 1048577 to 16777216
  documents, at any ``G`` on ``sm_100a`` and ``G >= 6802`` on
  ``sm_103a``), on its own capped grid (5 CTAs a multiprocessor); it
  writes the bytes of ``fwd_unfused``.
* ``bwd``, ``bwd_small``, ``bwd_warp`` and ``bwd_tail``: the backward.
  Virtual rows ``v < G + S``.  Row ``v < G`` is pair ``v``: it writes the
  ``dC`` and ``dZ`` rows of ``t0`` and ``t1`` (nothing for a pair
  ``v >= cu_pairs[S]``), its document ``s`` by a binary search of
  ``cu_pairs``.  Row ``v >= G`` is document ``s = v - G``: when its length
  is odd it stores +0.0 into the ``dC`` and ``dZ`` rows of its last token.
  Every token row below ``cu_seqlens[S]`` is written exactly once.  One
  kernel with three searches:
  ``bwd`` (``bwd`` on ``sm_100a`` and ``sm_103a``, ``bwd_sm_107a`` on
  ``sm_107a``, one program) searches a launch of ``S <= 16384`` documents in
  two levels (each CTA with pair rows copies every 16th entry of
  ``cu_pairs`` to shared memory, and a row picks its window of 16 entries
  there and searches only that window of ``cu_pairs``), and a launch of more
  documents in one level; ``bwd_small`` (``bwd_small`` on ``sm_100a`` and
  ``sm_103a``, ``bwd_small_sm_107a`` on ``sm_107a``, one program) searches
  all of ``cu_pairs`` in one level; ``bwd_warp`` (``bwd_warp`` on
  ``sm_100a``, ``bwd_warp_sm_103a`` on ``sm_103a``, ``bwd_warp_sm_107a`` on
  ``sm_107a``, one program) searches with the 32 lanes of a warp, as
  ``fwd_unfused`` does (one probe of ``cu_pairs`` a lane in each of
  ``ceil(log2(S) / 5)`` rounds, no shared memory); the three read ``C`` and
  ``Z`` in 256-bit lanes.  A backward launch of ``S`` documents runs
  ``bwd_warp`` for ``S > above`` or ``lo <= S <= hi``
  (:func:`bwd_warp_region`: ``(lo, hi, above)``, ``above`` 16384 on the three
  architectures, ``lo`` to ``hi`` 15 to 32 on ``sm_103a``, none on ``sm_100a``
  and ``sm_107a``), else ``bwd`` for
  ``bwd_small_docs < S <= bwd_max_docs`` and ``bwd_small`` otherwise
  (:func:`bwd_small_docs`: 26 on ``sm_100a`` and ``sm_103a``, 125 on
  ``sm_107a``; :func:`bwd_max_docs`: 16384 on ``sm_107a``, no bound on
  ``sm_100a`` and ``sm_103a``; the leaves of the records serving the roles
  on the architecture).  Every search finds the same document for every
  row, so every backward writes the same bytes.  ``bwd_tail`` is the warp
  search with the document rows in units of 256 documents of their own,
  the pair units and the document units in turn (``bwd_tail`` on
  ``sm_100a`` and ``bwd_tail_sm_107a`` on ``sm_107a``, one program; no
  record on ``sm_103a``): of the launches of ``bwd_warp`` it runs those of
  ``lo <= S <= hi`` (:func:`bwd_tail_range`: 65537 to 16777216), on the
  ``rows_docs`` grid; ``bwd_warp`` keeps 16385 to 65536 documents there.
* the large-pack pair tables, the bytes of ``pair_table`` by other programs,
  each the role of its range of packs (:func:`pair_table_routes`, the
  ``table_min_docs`` and ``table_max_docs`` leaves of its record):
  ``pair_table_chunks1`` (one CTA a chunk of 1024 documents, 1024 threads of
  one, each CTA also summing the earlier documents' pair counts: one
  kernel) for 8193 to 131071 documents on ``sm_100a`` and ``sm_103a`` and
  8193 to 65536 on ``sm_107a``; ``pair_table_totals8`` then
  ``pair_table_scan8`` (chunks of 8192 documents, 1024 threads of 8) from
  131072 documents on ``sm_100a`` and ``sm_103a`` and from 4194305 on
  ``sm_107a``, up to 16777216, and ``pair_table_totals1`` then
  ``pair_table_scan1`` (chunks of 1024) for 65537 to 4194304 on ``sm_107a``:
  two kernels on one stream, each chunk's pair count into a ``workspace`` of
  ``ceil(S / chunk)`` int32 words, then each chunk's scan.  On ``sm_107a``
  the workspace of either chunk is ``ceil(S / 1024)`` words
  (:data:`WORKSPACE_CHUNK`), of which the chunks of 8192 use the first
  ``ceil(S / 8192)`` (:func:`pair_table_workspace`).  A pair-table
  launch of ``S`` documents runs :func:`pair_table_roles`:
  ``pair_table_small`` for ``S <= small_docs``, the roles of the route of
  ``S`` where one holds it, else ``pair_table``.  A pair table of chunks has
  the ``rows`` rule over its ``S`` documents with one lane a row and
  ``items`` rows a lane group, a chunk a CTA.

Every output element depends on its own pair (or token) only: no reduction
across threads, CTAs or calls, no atomic, so every output repeats bit for bit.
Grids come from host scalars only (``G``, ``S``) and the device's
multiprocessor count: the host never reads ``cu_seqlens`` or ``cu_pairs``.
:func:`launch_grid` sizes them from the record's ``grid_rule`` and its launch
block: ``one_cta`` is ``(1, 1, 1)``; ``rows`` covers ``rows`` rows with
``block_x // lanes_per_row * rows_per_lane_group`` rows per CTA
(``lanes_per_row`` threads share one 512-wide row, ``rows_per_lane_group``
rows per group of them); ``rows_capped`` (the ``fwd_unfused`` records:
2048 to 16777216 documents, any number of rows and 6 CTAs a multiprocessor
on ``sm_100a``; 4097 to 16777216 documents, at least 6802 rows and 6 on
``sm_103a``; 12289 to 16777216 documents, at least 9364 rows and 4 on
``sm_107a``) is ``rows`` but for a launch of
``capped_min_docs <= S <= capped_max_docs`` documents and at least
``capped_min_rows`` rows (0 for a record without that leaf)
(:func:`capped_leaves`), whose grid is at most ``ctas_per_sm`` CTAs a
multiprocessor (:func:`sm_count`): its CTAs stride over the row blocks, so
every grid writes the same bytes; the ``fwd_wide`` records are capped at 5
CTAs a multiprocessor in their range (1048577 to 16777216 documents, any
number of rows on ``sm_100a`` and at least 6802 on ``sm_103a``).
``rows_docs`` (the ``bwd_tail`` records) covers the ``G``
pair rows of ``rows = G + S`` as ``rows`` does and the ``S`` documents in
units of ``docs_per_cta``: ``ceil(G / rows_per_cta) + ceil(S / docs_per_cta)``
CTAs.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping, Sequence
from typing import Any

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY: dict[tuple[int, int], str] = {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
PACKAGE = "cake_pplx._backends.cake_gated_kv_compression_det_train"
LIBRARY_PREFIX = "cake_gated_kv_compression_det_train"
MANIFEST = "build.json"

# The roles of the package's programs, in launch order (a pair table first, ``pair_table_small`` for at most
# ``small_docs`` documents and ``pair_table`` for more, then the forward, ``fwd`` for at most ``fuse_docs`` documents
# and ``fwd_unfused`` for more (``fwd_wide`` in its place for the packs of its capped range), or the backward,
# ``bwd_warp`` for more than ``bwd_warp_docs`` documents and for the ``bwd_warp_min_docs`` to ``bwd_warp_max_docs``
# documents of its record where it has them (``bwd_tail`` in its place for the ``bwd_tail_min_docs`` to
# ``bwd_tail_max_docs`` documents of its record), else ``bwd`` for more than ``bwd_small_docs`` and at most
# ``bwd_max_docs`` documents and ``bwd_small`` for the others), then the
# large-pack pair tables, each launched in place of ``pair_table`` for its range of packs (``pair_table_routes``).
# Every role is served on every architecture of ROLE_ARCHES (of ARCHES for a role it does not name) by exactly one
# record of MODULES (``role_record``).
ROLES = (
    "pair_table",
    "pair_table_small",
    "fwd",
    "fwd_unfused",
    "fwd_wide",
    "bwd",
    "bwd_small",
    "bwd_warp",
    "bwd_tail",
    "pair_table_chunks1",
    "pair_table_totals8",
    "pair_table_scan8",
    "pair_table_totals1",
    "pair_table_scan1",
)
# Role -> the architectures it is served on, for a role not served on every architecture: the forward's 8-channel warp
# search on sm_100a and sm_103a (sm_107a's ``fwd_unfused`` is that program), the backward with document units of its
# own on sm_100a and sm_107a, and the two-phase pair table of chunks of 1024 documents on sm_107a, below its chunks of
# 8192.  Every other role is served on the three, the two-phase pair table of chunks of 8192 documents among them.
ROLE_ARCHES: dict[str, tuple[str, ...]] = {
    "fwd_wide": ("sm_100a", "sm_103a"),
    "bwd_tail": ("sm_100a", "sm_107a"),
    "pair_table_totals1": ("sm_107a",),
    "pair_table_scan1": ("sm_107a",),
}
# Architecture -> the documents a word of a two-phase pair table's workspace covers there, when its routes' chunks are
# larger: on sm_107a every two-phase route takes ``ceil(S / 1024)`` words (the workspace of its chunks of 1024, from
# 65537 documents up), so the chunks of 8192 use the first ``ceil(S / 8192)`` of them and the memory report and the
# buffer a call allocates are those of chunks of 1024 at every pack.  Elsewhere a route's workspace is its own chunk's.
WORKSPACE_CHUNK: dict[str, int] = {"sm_107a": 1024}
# The large-pack pair-table roles that open a route: a one-kernel table, or the totals phase of a two-phase table,
# whose scan phase is the role of the same name with ``scan`` for ``totals``.
_TABLE_ROUTE_ROLES = ("pair_table_chunks1", "pair_table_totals8", "pair_table_totals1")
GRID_KINDS = ("one_cta", "rows", "rows_capped", "rows_docs")

# Columns of C, Z, dC, dZ, out and dout; ``cz`` holds C in columns [0, 512) and Z in [512, 1024).
WIDTH = 512
CZ_WIDTH = 2 * WIDTH
# Row strides of the strided FP32 operands (C, Z, dC, dZ) are multiples of this many elements (32 bytes), so every
# row starts on the 32-byte boundary of the 256-bit accesses of the backward and of the sm_107a forward.  The sm_100a /
# sm_103a forward reads C and Z as 128-bit vectors (a multiple of 4 elements would do there); the host keeps one rule on
# every architecture, so an input one record takes is one every record takes.
ROW_STRIDE_MULTIPLE = 8
# Base alignment of each operand (bytes).  The backward reads C and Z and writes dC and dZ as 256-bit vectors and reads
# dout as 128-bit vectors; the forward reads C and Z as 128-bit vectors and writes out as 64-bit vectors on sm_100a /
# sm_103a, and reads 256-bit and writes 128-bit vectors on sm_107a (16 bytes for out, as for dout); the int32 tables
# are read as words.
ALIGNMENT_BYTES: dict[str, int] = {
    "c": 32,
    "z": 32,
    "dc": 32,
    "dz": 32,
    "out": 16,
    "dout": 16,
    "cu_seqlens": 4,
    "cu_pairs": 4,
}
# The kernels take G, S, the token rows and the pair-table entries as int32 and form every element offset in 64 bits
# (row times row stride).  Their launch preconditions bound S by 2^24 and G by 2^26 (the backward's G + S virtual rows
# stay int32); T is bounded by the int32 cu_seqlens.
INT32_MAX = 2**31 - 1
MAX_PAIRS = 1 << 26
MAX_DOCS = 1 << 24
MAX_TOKENS = INT32_MAX

# The derived leaves of every record (``library``, ``kernel_symbol``, ``launch.block``, ``launch.cluster``,
# ``launch.cooperative``, ``launch.dynamic_smem_bytes``, ``launch.use_pdl`` and ``arg_plan``), the ``fuse_docs`` of
# the ``fwd`` records (the most documents a forward launch builds the pair table for), the ``small_docs`` of
# ``pair_table_small`` (the most documents a pair-table launch runs it for), the ``bwd_small_docs`` of the
# ``bwd_small`` records (the most documents a backward launch runs it for below ``bwd``), the ``bwd_max_docs`` of
# the ``bwd_sm_107a`` record (the most documents a backward launch runs ``bwd`` for there), the ``bwd_warp_docs`` of
# the ``bwd_warp`` records (the most documents a backward launch runs ``bwd`` or ``bwd_small`` for), the
# ``bwd_warp_min_docs`` and ``bwd_warp_max_docs`` of the ``bwd_warp_sm_103a`` record (the documents below that a
# backward launch also runs ``bwd_warp`` for), the ``bwd_tail_min_docs`` and ``bwd_tail_max_docs`` of the
# ``bwd_tail`` records (the documents of ``bwd_warp`` a backward launch runs ``bwd_tail`` for), the
# ``capped_min_docs``, ``capped_max_docs``, ``ctas_per_sm`` and ``capped_min_rows`` of a ``rows_capped`` record (the
# documents and rows a forward launch caps its grid for, and the CTAs a multiprocessor it keeps; of a ``fwd_wide``
# record also the packs a forward launch runs it for) and the ``table_min_docs`` and ``table_max_docs`` of the
# large-pack pair tables (the documents a pair-table launch runs them for) are rewritten by the generator; every other
# field is host plan.
MODULES: dict[str, dict[str, Any]] = {
    "pair_table": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "one_cta"},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_8997a924b74a8200ddac",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_8997a924b74a8200ddac",
        "role": "pair_table",
    },
    "pair_table_small": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "one_cta"},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_68cbef2c67f1d183366f",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_68cbef2c67f1d183366f",
        "role": "pair_table_small",
        "small_docs": 512,
    },
    "fwd": {
        "arches": ["sm_100a", "sm_103a"],
        "arg_plan": [
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "out"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "fuse_docs": 256,
        "grid_rule": {"kind": "rows", "lanes_per_row": 128, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_748a06110130c8ab8ec4",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_748a06110130c8ab8ec4",
        "role": "fwd",
    },
    "fwd_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "out"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "fuse_docs": 256,
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_3bf8a60e0ac13a63d496",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_3bf8a60e0ac13a63d496",
        "role": "fwd",
    },
    "fwd_unfused": {
        "arches": ["sm_100a"],
        "arg_plan": [
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "out"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "capped_max_docs": 16777216,
        "capped_min_docs": 2048,
        "capped_min_rows": 0,
        "ctas_per_sm": 6,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows_capped", "lanes_per_row": 128, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_2ac79e6766ca09bf2903",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_2ac79e6766ca09bf2903",
        "role": "fwd_unfused",
    },
    "fwd_unfused_sm_103a": {
        "arches": ["sm_103a"],
        "arg_plan": [
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "out"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "capped_max_docs": 16777216,
        "capped_min_docs": 4097,
        "capped_min_rows": 6802,
        "ctas_per_sm": 6,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows_capped", "lanes_per_row": 128, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_2ac79e6766ca09bf2903",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_2ac79e6766ca09bf2903",
        "role": "fwd_unfused",
    },
    "fwd_unfused_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "out"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "capped_max_docs": 16777216,
        "capped_min_docs": 12289,
        "capped_min_rows": 9364,
        "ctas_per_sm": 4,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows_capped", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_64aae35cfb0e308d103a",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_64aae35cfb0e308d103a",
        "role": "fwd_unfused",
    },
    "fwd_wide": {
        "arches": ["sm_100a"],
        "arg_plan": [
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "out"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "capped_max_docs": 16777216,
        "capped_min_docs": 1048577,
        "capped_min_rows": 0,
        "ctas_per_sm": 5,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows_capped", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_64aae35cfb0e308d103a",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_64aae35cfb0e308d103a",
        "role": "fwd_wide",
    },
    "fwd_wide_sm_103a": {
        "arches": ["sm_103a"],
        "arg_plan": [
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "out"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "capped_max_docs": 16777216,
        "capped_min_docs": 1048577,
        "capped_min_rows": 6802,
        "ctas_per_sm": 5,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows_capped", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_64aae35cfb0e308d103a",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_64aae35cfb0e308d103a",
        "role": "fwd_wide",
    },
    "bwd": {
        "arches": ["sm_100a", "sm_103a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_857e5499b5edd675ffd3",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 4096,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_857e5499b5edd675ffd3",
        "role": "bwd",
    },
    "bwd_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_max_docs": 16384,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_857e5499b5edd675ffd3",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 4096,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_857e5499b5edd675ffd3",
        "role": "bwd",
    },
    "bwd_small": {
        "arches": ["sm_100a", "sm_103a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_small_docs": 26,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_0a0e2df45d6eb8316daf",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_0a0e2df45d6eb8316daf",
        "role": "bwd_small",
    },
    "bwd_small_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_small_docs": 125,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_0a0e2df45d6eb8316daf",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_0a0e2df45d6eb8316daf",
        "role": "bwd_small",
    },
    "bwd_warp": {
        "arches": ["sm_100a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_warp_docs": 16384,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_aa24263114554decff8e",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_aa24263114554decff8e",
        "role": "bwd_warp",
    },
    "bwd_warp_sm_103a": {
        "arches": ["sm_103a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_warp_docs": 16384,
        "bwd_warp_max_docs": 32,
        "bwd_warp_min_docs": 15,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_aa24263114554decff8e",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_aa24263114554decff8e",
        "role": "bwd_warp",
    },
    "bwd_warp_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_warp_docs": 16384,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 64, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_aa24263114554decff8e",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_aa24263114554decff8e",
        "role": "bwd_warp",
    },
    "bwd_tail": {
        "arches": ["sm_100a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_tail_max_docs": 16777216,
        "bwd_tail_min_docs": 65537,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows_docs", "lanes_per_row": 64, "rows_per_lane_group": 1, "docs_per_cta": 256},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_ecede2f6fb27a9d6eac9",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_ecede2f6fb27a9d6eac9",
        "role": "bwd_tail",
    },
    "bwd_tail_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "dout"],
            ["buffer", "c"],
            ["buffer", "z"],
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "dc"],
            ["buffer", "dz"],
            ["parameter", "num_docs"],
            ["parameter", "G"],
            ["parameter", "c_ld"],
            ["parameter", "z_ld"],
            ["parameter", "dc_ld"],
            ["parameter", "dz_ld"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "bwd_tail_max_docs": 16777216,
        "bwd_tail_min_docs": 65537,
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows_docs", "lanes_per_row": 64, "rows_per_lane_group": 1, "docs_per_cta": 256},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_ecede2f6fb27a9d6eac9",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_ecede2f6fb27a9d6eac9",
        "role": "bwd_tail",
    },
    "pair_table_chunks1": {
        "arches": ["sm_100a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_a2652ccddb86ddab3d08",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_a2652ccddb86ddab3d08",
        "role": "pair_table_chunks1",
        "table_max_docs": 131071,
        "table_min_docs": 8193,
    },
    "pair_table_chunks1_sm_103a": {
        "arches": ["sm_103a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_a2652ccddb86ddab3d08",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_a2652ccddb86ddab3d08",
        "role": "pair_table_chunks1",
        "table_max_docs": 131071,
        "table_min_docs": 8193,
    },
    "pair_table_chunks1_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_a2652ccddb86ddab3d08",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_a2652ccddb86ddab3d08",
        "role": "pair_table_chunks1",
        "table_max_docs": 65536,
        "table_min_docs": 8193,
    },
    "pair_table_totals8": {
        "arches": ["sm_100a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 8},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_7f1086e2d261582c7740",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_7f1086e2d261582c7740",
        "role": "pair_table_totals8",
        "table_max_docs": 16777216,
        "table_min_docs": 131072,
    },
    "pair_table_totals8_sm_103a": {
        "arches": ["sm_103a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 8},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_7f1086e2d261582c7740",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_7f1086e2d261582c7740",
        "role": "pair_table_totals8",
        "table_max_docs": 16777216,
        "table_min_docs": 131072,
    },
    "pair_table_totals8_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 8},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_7f1086e2d261582c7740",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_7f1086e2d261582c7740",
        "role": "pair_table_totals8",
        "table_max_docs": 16777216,
        "table_min_docs": 4194305,
    },
    "pair_table_scan8": {
        "arches": ["sm_100a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 8},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_b2e8112209b0598a0643",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_b2e8112209b0598a0643",
        "role": "pair_table_scan8",
        "table_max_docs": 16777216,
        "table_min_docs": 131072,
    },
    "pair_table_scan8_sm_103a": {
        "arches": ["sm_103a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 8},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_b2e8112209b0598a0643",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_b2e8112209b0598a0643",
        "role": "pair_table_scan8",
        "table_max_docs": 16777216,
        "table_min_docs": 131072,
    },
    "pair_table_scan8_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 8},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_b2e8112209b0598a0643",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_b2e8112209b0598a0643",
        "role": "pair_table_scan8",
        "table_max_docs": 16777216,
        "table_min_docs": 4194305,
    },
    "pair_table_totals1_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_226d77a045d657b1ed90",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 128,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_226d77a045d657b1ed90",
        "role": "pair_table_totals1",
        "table_max_docs": 4194304,
        "table_min_docs": 65537,
    },
    "pair_table_scan1_sm_107a": {
        "arches": ["sm_107a"],
        "arg_plan": [
            ["buffer", "cu_seqlens"],
            ["buffer", "cu_pairs"],
            ["buffer", "workspace"],
            ["parameter", "num_docs"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {"kind": "rows", "lanes_per_row": 1, "rows_per_lane_group": 1},
        "kernel_symbol": "kernel_cake_gated_kv_compression_det_train_c82665f54344c397fa6e",
        "launch": {
            "block": (1024, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "use_pdl": "runtime",
        },
        "library": "cake_gated_kv_compression_det_train_c82665f54344c397fa6e",
        "role": "pair_table_scan1",
        "table_max_docs": 4194304,
        "table_min_docs": 65537,
    },
}


def arch_for_capability(capability: Sequence[int]) -> str | None:
    """The delivered architecture of one device capability, if any."""
    values = tuple(int(value) for value in capability)
    if len(values) != 2:
        return None
    return ARCH_BY_CAPABILITY.get((values[0], values[1]))


@functools.cache
def device_arch(device_index: int) -> str:
    """Delivered architecture of one CUDA device (``RuntimeError`` when the device is not a delivered target); cached
    per device index."""
    import torch

    capability = tuple(torch.cuda.get_device_capability(device_index))
    arch = arch_for_capability(capability)
    if arch is None:
        raise RuntimeError(
            f"device {device_index} (capability {capability}) is not a delivered Cake gated KV compression target; "
            f"the delivered architectures are {ARCHES}"
        )
    return arch


@functools.cache
def role_record(role: str, arch: str) -> str:
    """The record of ``MODULES`` serving ``role`` on ``arch`` (``KeyError`` when none does); cached per pair."""
    for name, found in MODULES.items():
        if found["role"] == role and arch in found["arches"]:
            return name
    raise KeyError(f"no record of the Cake gated KV compression registry serves role {role!r} on {arch}")


@functools.cache
def small_docs(arch: str) -> int:
    """The most documents a pair-table launch on ``arch`` runs ``pair_table_small`` for (the ``small_docs`` leaf of
    the record serving that role on ``arch``); a launch of more documents runs ``pair_table``.  Cached per
    architecture."""
    return int(record(role_record("pair_table_small", arch))["small_docs"])


@functools.cache
def bwd_small_docs(arch: str) -> int:
    """The most documents a backward launch on ``arch`` runs ``bwd_small`` for below ``bwd`` (the ``bwd_small_docs``
    leaf of the record serving that role on ``arch``): a launch of more documents runs ``bwd``, up to
    :func:`bwd_max_docs`.  Cached per architecture."""
    return int(record(role_record("bwd_small", arch))["bwd_small_docs"])


@functools.cache
def bwd_max_docs(arch: str) -> int | None:
    """The most documents a backward launch on ``arch`` runs ``bwd`` for (the ``bwd_max_docs`` leaf of the record
    serving that role on ``arch``): a launch of more documents runs ``bwd_small``, up to the bound of
    :func:`bwd_warp_region`.  ``None`` when the record has no such leaf: no bound, ``bwd`` serves every launch of more
    than :func:`bwd_small_docs` documents that :func:`bwd_warp_region` leaves to it.  Cached per architecture."""
    found = record(role_record("bwd", arch)).get("bwd_max_docs")
    return None if found is None else int(found)


@functools.cache
def bwd_warp_region(arch: str) -> tuple[int | None, int | None, int] | None:
    """The documents a backward launch on ``arch`` runs ``bwd_warp`` for, from the leaves of the record serving that
    role on ``arch``: ``(lo, hi, above)``, a launch of ``lo <= S <= hi`` or of ``S > above`` documents.  ``lo`` and
    ``hi`` are its ``bwd_warp_min_docs`` and ``bwd_warp_max_docs`` leaves (``None`` where the record has none, as on
    ``sm_100a`` and ``sm_107a``), ``above`` its ``bwd_warp_docs`` leaf; every other launch runs the rule of ``bwd``
    and ``bwd_small``.
    ``None`` when no record serves ``bwd_warp`` on ``arch``.  Cached per architecture."""
    if arch not in ROLE_ARCHES.get("bwd_warp", ARCHES):
        return None
    found = record(role_record("bwd_warp", arch))
    lo, hi = found.get("bwd_warp_min_docs"), found.get("bwd_warp_max_docs")
    return (None if lo is None else int(lo), None if hi is None else int(hi), int(found["bwd_warp_docs"]))


@functools.cache
def bwd_tail_range(arch: str) -> tuple[int, int] | None:
    """The documents of the launches of ``bwd_warp`` on ``arch`` that run ``bwd_tail`` in its place: ``(lo, hi)``, the
    ``bwd_tail_min_docs`` and ``bwd_tail_max_docs`` leaves of the record serving ``bwd_tail`` on ``arch``, a launch of
    ``lo <= S <= hi`` documents.  ``None`` when no record serves ``bwd_tail`` on ``arch`` (``sm_103a``, whose
    ``bwd_warp`` keeps its launches).  Cached per architecture."""
    if arch not in ROLE_ARCHES.get("bwd_tail", ARCHES):
        return None
    found = record(role_record("bwd_tail", arch))
    return int(found["bwd_tail_min_docs"]), int(found["bwd_tail_max_docs"])


@functools.cache
def fwd_wide_region(arch: str) -> tuple[int, int, int, int] | None:
    """The forwards of more than :func:`fuse_docs` documents on ``arch`` that run ``fwd_wide`` in place of
    ``fwd_unfused``: ``(lo, hi, ctas_per_sm, min_rows)``, the :func:`capped_leaves` of the record serving ``fwd_wide``
    on ``arch``, a launch of ``lo <= S <= hi`` documents and at least ``min_rows`` rows ``G`` (on its capped grid).
    ``None`` when no record serves ``fwd_wide`` on ``arch`` (``sm_107a``, whose ``fwd_unfused`` is that program).
    Cached per architecture."""
    if arch not in ROLE_ARCHES.get("fwd_wide", ARCHES):
        return None
    return capped_leaves(role_record("fwd_wide", arch))


@functools.cache
def capped_leaves(name: str) -> tuple[int, int, int, int] | None:
    """The capped grid of record ``name``: ``(lo, hi, ctas_per_sm, min_rows)``, its ``capped_min_docs``,
    ``capped_max_docs``, ``ctas_per_sm`` and ``capped_min_rows`` leaves (``min_rows`` 0, no row bound, for a record
    without the last), for a ``rows_capped`` grid rule (a launch of ``lo <= S <= hi`` documents and at least
    ``min_rows`` rows runs at most ``ctas_per_sm`` CTAs a multiprocessor); ``None`` for another rule.  Cached per
    record."""
    found = record(name)
    if found["grid_rule"]["kind"] != "rows_capped":
        return None
    return (
        int(found["capped_min_docs"]),
        int(found["capped_max_docs"]),
        int(found["ctas_per_sm"]),
        int(found.get("capped_min_rows", 0)),
    )


@functools.cache
def sm_count(device_index: int) -> int:
    """The multiprocessor count of CUDA device ``device_index`` (the cap of a ``rows_capped`` grid is ``ctas_per_sm``
    times it).  Cached per device index: a launch reads it at most once a process."""
    import torch

    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.cache
def pair_table_routes(arch: str) -> tuple[tuple[int, int, tuple[str, ...], int], ...]:
    """The large-pack pair-table routes of ``arch``, ``(lo, hi, roles, chunk)`` in the order of their ranges: a launch
    of ``lo <= S <= hi`` documents runs ``roles`` in order, the one-kernel table (``chunk`` 0, no workspace) or the
    totals then the scan phase of a two-phase table (``chunk``, its documents a CTA: :func:`rows_per_cta`, so the
    workspace is ``ceil(S / chunk)`` int32 words).  ``lo`` and ``hi`` are the ``table_min_docs`` and
    ``table_max_docs`` leaves of the record serving the role on ``arch``; the scan record of a two-phase table has
    its totals record's range (``ValueError`` otherwise, as for overlapping routes).  Cached per architecture."""
    routes: list[tuple[int, int, tuple[str, ...], int]] = []
    for role in _TABLE_ROUTE_ROLES:
        if arch not in ROLE_ARCHES.get(role, ARCHES):
            continue
        name = role_record(role, arch)
        found = record(name)
        span = (int(found["table_min_docs"]), int(found["table_max_docs"]))
        if role.startswith("pair_table_totals"):
            scan = role.replace("_totals", "_scan")
            other = role_record(scan, arch)
            if (int(record(other)["table_min_docs"]), int(record(other)["table_max_docs"])) != span:
                raise ValueError(f"record {other}: its range is not the range {span} of {name} on {arch}")
            routes.append((*span, (role, scan), rows_per_cta(name)))
        else:
            routes.append((*span, (role,), 0))
    routes.sort()
    for (_, hi, roles, _), (lo, _, others, _) in itertools.pairwise(routes):
        if lo <= hi:
            raise ValueError(f"the pair-table routes {roles} and {others} overlap on {arch}")
    return tuple(routes)


_SMALL_TABLE = ("pair_table_small",)
_DEFAULT_TABLE = ("pair_table",)


def pair_table_roles(S: int, arch: str) -> tuple[str, ...]:
    """The pair-table roles of a launch of ``S`` documents on ``arch``, in launch order: ``pair_table_small`` for
    ``S <=`` :func:`small_docs`; the roles of the route of :func:`pair_table_routes` whose range holds ``S``; else
    ``pair_table`` (all write the same bytes)."""
    if S <= small_docs(arch):
        return _SMALL_TABLE
    for lo, hi, roles, _ in pair_table_routes(arch):
        if lo <= S <= hi:
            return roles
    return _DEFAULT_TABLE


def pair_table_workspace(S: int, arch: str) -> int:
    """The int32 words of workspace a pair-table launch of ``S`` documents on ``arch`` takes: ``ceil(S / unit)`` for
    a two-phase route of :func:`pair_table_routes`, ``unit`` its chunk or, where smaller, the
    :data:`WORKSPACE_CHUNK` entry of ``arch`` (the totals phase writes and the scan phase reads only the first
    ``ceil(S / chunk)`` words); 0 for every other launch (every route is past ``small_docs``)."""
    for lo, hi, _, chunk in pair_table_routes(arch):
        if lo <= S <= hi:
            return -(-S // min(chunk, WORKSPACE_CHUNK.get(arch, chunk))) if chunk else 0
    return 0


@functools.cache
def fuse_docs(arch: str) -> int:
    """The most documents a forward launch on ``arch`` builds the pair table for itself (the ``fuse_docs`` leaf of the
    ``fwd`` record serving ``arch``; 0 when the record has none): the host launches ``fwd`` for at most that many
    documents, and for more a pair table then ``fwd_unfused``.  Cached per architecture."""
    return int(record(role_record("fwd", arch)).get("fuse_docs", 0))


def record(name: str) -> dict[str, Any]:
    """The registry record ``name`` (a key of ``MODULES``)."""
    found = MODULES.get(name)
    if found is None:
        raise KeyError(f"{name!r} is not a record of the Cake gated KV compression registry")
    return found


def library_name(name: str, arch: str) -> str:
    """``build.json`` library of record ``name`` built for ``arch``: ``<library>_<arch>``."""
    found = record(name)
    if arch not in found["arches"]:
        raise RuntimeError(
            f"Cake gated KV compression record {name} is not delivered for {arch}; its architectures: {found['arches']}"
        )
    return f"{found['library']}_{arch}"


@functools.cache
def load(name: str, arch: str) -> Any:
    """The loaded tvm-ffi module of record ``name`` built for ``arch``: the prebuilt ``aot/`` library when a builder
    compiled it, else the JIT build of the same sources and flags (``cake_build.load_library``).  Loaded once per
    process: later calls of any shape reuse it."""
    from . import cake_build  # noqa: PLC0415 - the generated loader, read on first use

    return cake_build.load_library(library_name(name, arch))


def specs_for_arch(arch: str) -> list[Any]:
    """JIT specifications of every ``arch`` library of ``build.json`` without a prebuilt file (for ahead-of-time
    warm-up builds, before a CUDA graph capture)."""
    from . import cake_build  # noqa: PLC0415

    return cake_build.jit_specs(arch)


@functools.cache
def parameters(name: str) -> tuple[str, ...]:
    """The kernel parameter names of record ``name`` in ``run`` order (the argument plan without the launch options,
    such as ``enable_pdl``, and the grid)."""
    names: list[str] = []
    axes: list[str] = []
    for kind, key in record(name)["arg_plan"]:
        if kind == "grid":
            axes.append(key)
        elif kind == "launch":
            if axes:
                raise ValueError(f"record {name}: launch option {key!r} follows the grid arguments")
        else:
            if axes:
                raise ValueError(f"record {name}: argument {key!r} follows the grid arguments")
            names.append(key)
    if axes != ["grid_x", "grid_y", "grid_z"]:
        raise ValueError(f"record {name}: the argument plan must end with grid_x, grid_y, grid_z; got {axes}")
    return tuple(names)


def rows_per_cta(name: str) -> int:
    """Rows one CTA of record ``name`` covers (a ``rows``, ``rows_capped`` or ``rows_docs`` grid rule, of the last the
    pair rows of a pair unit): ``block_x // lanes_per_row * rows_per_lane_group``."""
    found = record(name)
    rule = found["grid_rule"]
    if rule["kind"] not in ("rows", "rows_capped", "rows_docs"):
        raise ValueError(f"record {name} has a {rule['kind']!r} grid rule, not 'rows', 'rows_capped' or 'rows_docs'")
    rows = int(found["launch"]["block"][0]) // int(rule["lanes_per_row"]) * int(rule["rows_per_lane_group"])
    if rows < 1:
        raise ValueError(f"record {name}: its block {found['launch']['block']} covers no row ({rule})")
    return rows


def launch_grid(name: str, rows: int, num_docs: int | None = None, sms: int | None = None) -> tuple[int, int, int]:
    """The grid of record ``name``: ``(1, 1, 1)`` for a ``one_cta`` rule; for a ``rows`` rule, one CTA per
    :func:`rows_per_cta` rows of ``rows`` (``G`` for the forward, ``G + S`` for the backward), at least one; for a
    ``rows_capped`` rule the same, but at most ``ctas_per_sm * sms`` CTAs for ``lo <= num_docs <= hi`` and
    ``rows >= min_rows`` (:func:`capped_leaves`; ``sms``, the device's multiprocessor count, is needed only then); for
    a ``rows_docs`` rule, of the backward's ``rows = G + num_docs`` virtual rows, one pair unit per
    :func:`rows_per_cta` rows of ``G`` and one document unit per ``docs_per_cta`` documents, at least one CTA
    (``num_docs`` is needed: ``ValueError`` without it, or for ``rows < num_docs``)."""
    rule = record(name)["grid_rule"]
    kind = rule["kind"]
    if kind == "one_cta":
        return (1, 1, 1)
    if kind == "rows_docs":
        if num_docs is None or int(rows) < int(num_docs):
            raise ValueError(f"record {name}: the rows_docs grid of {rows} rows needs num_docs, at most the rows")
        docs = int(num_docs)
        pairs = -(-(int(rows) - docs) // rows_per_cta(name))
        return (max(1, pairs + -(-docs // int(rule["docs_per_cta"]))), 1, 1)
    if kind in ("rows", "rows_capped"):
        blocks = max(1, -(-int(rows) // rows_per_cta(name)))
        leaves = capped_leaves(name) if kind == "rows_capped" else None
        if leaves is not None and num_docs is not None:
            lo, hi, ctas, min_rows = leaves
            if blocks > ctas and lo <= int(num_docs) <= hi and int(rows) >= min_rows:
                if sms is None:
                    raise ValueError(f"record {name}: the capped grid of {num_docs} documents needs the SM count")
                blocks = min(blocks, ctas * int(sms))
        return (blocks, 1, 1)
    raise ValueError(f"unknown Cake gated KV compression grid rule {kind!r} (known: {GRID_KINDS})")


_TVM_FFI: Any = None
_TVM_DEVICES: dict[int, Any] = {}
_RAW_STREAM: Any = None


def _tvm_ffi() -> Any:
    global _TVM_FFI
    if _TVM_FFI is None:
        import tvm_ffi  # noqa: PLC0415 - imported on the first launch

        _TVM_FFI = tvm_ffi
    return _TVM_FFI


def _tvm_device(device_index: int) -> Any:
    found = _TVM_DEVICES.get(device_index)
    if found is None:
        found = _TVM_DEVICES[device_index] = _tvm_ffi().device("cuda", device_index)
    return found


def _raw_stream(device_index: int) -> int:
    """The handle of torch's current stream on CUDA device ``device_index``: the value of
    ``torch.cuda.current_stream(device_index).cuda_stream``, read through ``torch._C._cuda_getCurrentRawStream`` when
    torch has it (no stream object is made)."""
    global _RAW_STREAM
    if _RAW_STREAM is None:
        import torch  # noqa: PLC0415

        raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
        _RAW_STREAM = raw if raw is not None else lambda index: torch.cuda.current_stream(index).cuda_stream
    return _RAW_STREAM(device_index)


_GRID_AXES = ("grid_x", "grid_y", "grid_z")


@functools.cache
def _launch_plan(name: str) -> tuple[int, bool, int, tuple[tuple[int, Any, str], ...]]:
    """``(per, capped, docs_per_cta, slots)`` of record ``name``, made once per process (the records are constant).
    ``per`` is :func:`rows_per_cta` for a ``rows``, ``rows_capped`` or ``rows_docs`` grid rule and 0 for a ``one_cta``
    rule, ``capped`` is whether the rule is ``rows_capped`` and ``docs_per_cta`` the documents of a document unit of a
    ``rows_docs`` rule (0 for the others), so the grid of ``rows`` rows is :func:`launch_grid`'s.  ``slots`` is the
    argument plan in ``run`` order: ``(0, axis, key)`` for a grid dimension (``axis`` 0, 1 or 2), ``(1, key, key)``
    for a launch option and ``(2, name in values, key)`` for a kernel parameter (through the record's ``logical``
    map)."""
    found = record(name)
    kind = found["grid_rule"]["kind"]
    if kind == "one_cta":
        per = 0
    elif kind in ("rows", "rows_capped", "rows_docs"):
        per = rows_per_cta(name)
    else:
        raise ValueError(f"unknown Cake gated KV compression grid rule {kind!r} (known: {GRID_KINDS})")
    capped = kind == "rows_capped"
    docs_per_cta = int(found["grid_rule"]["docs_per_cta"]) if kind == "rows_docs" else 0
    logical = found.get("logical", {})
    slots: list[tuple[int, Any, str]] = []
    for kind, key in found["arg_plan"]:
        if kind == "grid":
            slots.append((0, _GRID_AXES.index(key), key))
        elif kind == "launch":
            slots.append((1, key, key))
        else:
            slots.append((2, logical.get(key, key), key))
    return per, capped, docs_per_cta, tuple(slots)


@functools.cache
def _libraries(arch: str) -> None:
    """Load the library of every role of :data:`ROLES` served on ``arch`` (:data:`ROLE_ARCHES`), once per process.
    The pair table, the forward and the backward of a launch depend on its document count, so loading only the records
    a first call launched would leave ``pair_table``, a large-pack pair table, ``fwd_unfused``, ``fwd_wide``, ``bwd``,
    ``bwd_small``, ``bwd_warp`` or ``bwd_tail`` to load (or build) at the first pack of another document count, possibly
    inside a CUDA graph capture."""
    for role in ROLES:
        if arch in ROLE_ARCHES.get(role, ARCHES):
            load(role_record(role, arch), arch)


@functools.cache
def _entry(name: str, arch: str) -> Any:
    """The FFI entry of record ``name`` in its ``arch`` library (looked up once per process).  The first lookup on
    ``arch`` loads every library of that architecture (:func:`_libraries`), so later calls of any shape load none."""
    _libraries(arch)
    return getattr(load(name, arch), record(name)["ffi_entry"])


def run_module(role: str, values: Mapping[str, Any], *, rows: int, device_index: int, arch: str | None = None) -> None:
    """Launch the record serving ``role`` on the architecture of device ``device_index`` (:func:`role_record`) with
    its kernel arguments named in ``values`` on the grid :func:`launch_grid` gives ``rows`` (and, for a
    ``rows_capped`` record, ``values["num_docs"]`` and the device's :func:`sm_count`, read only when the grid has
    more CTAs than ``ctas_per_sm`` in the capped range of documents and rows; for a ``rows_docs`` record,
    ``values["num_docs"]``), on the current torch stream of that device.  ``arch``: that architecture when
    the caller has looked it up (``device_arch(device_index)``); ``None`` looks it up here.

    ``values`` maps the kernel parameter names of the record (through its ``logical`` map when the record has one) to
    tensors and Python scalars.  A ``["launch", "enable_pdl"]`` entry of the argument plan (a binding whose PDL launch
    is chosen per call, an int64 host parameter) gets ``1`` unless ``values`` sets it.  The record's argument plan and
    grid rule are read once per process (:func:`_launch_plan`).  Nothing here reads device memory or synchronizes."""
    if arch is None:
        arch = device_arch(device_index)
    name = role_record(role, arch)
    per, capped, docs_per_cta, slots = _launch_plan(name)
    if docs_per_cta:
        docs = values.get("num_docs")
        if docs is None:
            raise ValueError(f"record {name} needs 'num_docs' (the documents of its rows_docs grid)")
        docs = int(docs)
        blocks = max(1, -(-(int(rows) - docs) // per) + -(-docs // docs_per_cta))
    else:
        blocks = max(1, -(-int(rows) // per)) if per else 1
    if capped:
        leaves = capped_leaves(name)
        docs = values.get("num_docs")
        if (
            leaves is not None
            and docs is not None
            and blocks > leaves[2]
            and leaves[0] <= int(docs) <= leaves[1]
            and int(rows) >= leaves[3]
        ):
            blocks = min(blocks, leaves[2] * sm_count(device_index))
    grid = (blocks, 1, 1)
    try:
        args = [
            grid[slot] if kind == 0 else values[slot] if kind == 2 else int(bool(values.get(slot, True)))
            for kind, slot, _ in slots
        ]
    except KeyError:
        for kind, slot, key in slots:
            if kind == 2 and slot not in values:
                raise ValueError(f"record {name} needs {slot!r} (kernel parameter {key!r})") from None
        raise
    run = _entry(name, arch)
    with _tvm_ffi().use_raw_stream(_tvm_device(device_index), _raw_stream(device_index)):
        run(*args)


__all__ = [
    "ALIGNMENT_BYTES",
    "ARCHES",
    "ARCH_BY_CAPABILITY",
    "CZ_WIDTH",
    "GRID_KINDS",
    "INT32_MAX",
    "LIBRARY_PREFIX",
    "MANIFEST",
    "MAX_DOCS",
    "MAX_PAIRS",
    "MAX_TOKENS",
    "MODULES",
    "PACKAGE",
    "ROLES",
    "ROLE_ARCHES",
    "ROW_STRIDE_MULTIPLE",
    "WIDTH",
    "WORKSPACE_CHUNK",
    "arch_for_capability",
    "bwd_max_docs",
    "bwd_small_docs",
    "bwd_tail_range",
    "bwd_warp_region",
    "capped_leaves",
    "device_arch",
    "fuse_docs",
    "fwd_wide_region",
    "launch_grid",
    "library_name",
    "load",
    "pair_table_roles",
    "pair_table_routes",
    "pair_table_workspace",
    "parameters",
    "record",
    "role_record",
    "rows_per_cta",
    "run_module",
    "sm_count",
    "small_docs",
    "specs_for_arch",
]
