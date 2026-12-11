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

Host-plan, packaging and mode-policy tests of the Cake four-stream mHC training
package ``cake_pplx._backends.cake_mhc_nondet_train`` (no GPU needed,
nothing is built or launched).

The package is a standalone copy of the deterministic package
(``cake_pplx._backends.cake_mhc_det_train``) under the ``cake_mhc_train_``
prefix at its hidden sizes (4096, 5120 and 7168 on every architecture:
``ND_HIDDEN_SIZES``), except the ``bwd_finish`` routes.  This module checks the registry ``cake_jit.py`` against the
deterministic registry's records, routes and record scalars of this package's
(architecture, hidden size) pairs on its boards of record
(``RULES_BOARDS``) and token counts of record (``RULES_T_VALUES``):

* the program set is the deterministic set without its column-slab
  (``bwd_slab__*``) and final-reduction (``bwd_reduce__*``) records and its
  activation-checkpoint carry (role ``fn_split_carry``), renamed and otherwise
  equal field for field (the token owner's group-row forms ``_trows_dyn``
  included), plus the programs of this package: at hidden 4096
  ``cake_mhc_train_fn_split_atomic__tv128_dep`` on sm_100a / sm_103a,
  ``cake_mhc_train_fn_split_atomic__tv128_t128_dep1`` on sm_107a (its last CTA
  alone waits for the token-owner pass: ``SPLIT_CHAIN``),
  ``cake_mhc_train_bwd_slab_fold__dynr`` and its slab-fastest copy
  ``cake_mhc_train_bwd_slab_fold__dynr_os`` on all three; at 5120
  and 7168 ``cake_mhc_train_fn_split_atomic__tv128_dep__h<H>`` on sm_100a /
  sm_103a, ``cake_mhc_train_fn_split_atomic__tv128_t128_dep__h<H>`` on sm_107a,
  ``cake_mhc_train_bwd_slab_fold__dynr__h<H>`` and
  ``cake_mhc_train_bwd_slab_fold__dynr_os__h<H>`` on all three (no
  two-size record, ``lpt`` / ``lpt_os``, of a calibration: no two-size
  calibration of record; the one two-size record is below); the
  late-draw copies of the fold (``BWD_SLAB_DRAW_OVERRIDES``: program key
  ``<program>_late``) ``cake_mhc_train_bwd_slab_fold__dynr_late`` (sm_100a,
  sm_103a), ``cake_mhc_train_bwd_slab_fold__dynr_os_late`` (sm_100a) and
  ``cake_mhc_train_bwd_slab_fold__dynr_late__h7168`` (sm_100a, sm_103a), the
  after-loop copies of ``dynr_late`` (``BWD_SLAB_FOLD_AT_OVERRIDES``: program
  key ``dynr_late_cf``) ``cake_mhc_train_bwd_slab_fold__dynr_late_cf`` (sm_100a,
  sm_103a) and ``cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168`` (sm_100a),
  the warp-3 arrival copy of ``dynr_os__h5120`` (``BWD_SLAB_ARRIVAL_OVERRIDES``:
  program key ``dynr_os_late_cf_w3``)
  ``cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120`` (sm_100a; on the
  ``bwd_finish`` route alone), the static-first-unit copy of ``dynr_late_cf``
  (``BWD_SLAB_FIRST_UNIT_OVERRIDES``: program key ``dynr_late_cf_fs``)
  ``cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs`` (sm_100a), the copies of
  ``dynr__h7168`` and ``dynr_late_cf__h7168`` without the dX-store delay
  (``BWD_SLAB_STORE_DELAY_OVERRIDES``: program keys ``dynr_sd0`` /
  ``dynr_late_cf_sd0``) ``cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168`` and
  ``cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168`` (sm_100a), the
  warp-3 dX-store copy of ``dynr__h7168`` without the dX-store delay
  (``BWD_SLAB_DX_STORE_OVERRIDES`` with ``BWD_SLAB_STORE_DELAY_OVERRIDES``:
  program key ``dynr_dxw_sd0``)
  ``cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168`` (sm_103a), its
  per-box X-stage copy (``BWD_SLAB_X_STAGE_OVERRIDES``: program key
  ``dynr_dxw_xrb_xfb_sd0``)
  ``cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168`` (sm_103a), that
  copy's unit-end copy (``BWD_SLAB_UNIT_END_OVERRIDES`` with
  ``BWD_SLAB_RESET_OVERRIDES``: program key ``dynr_dxw_xrb_xfb_ues_srs_sd0``)
  ``cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168``
  (sm_103a), the EVICT_NORMAL copies (``BWD_SLAB_SLOT_L2_OVERRIDES`` with
  ``BWD_SLAB_RESET_OVERRIDES``: program-key suffix ``_en``)
  ``cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168`` and
  ``cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168`` (sm_103a), the
  slot-drop copy of ``dynr_dxw_sd0__h7168`` (``BWD_SLAB_SLOT_DROP_OVERRIDES``:
  program key ``dynr_dl_dxw_sd0``)
  ``cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168`` (sm_103a), the
  two-size records ``cake_mhc_train_bwd_slab_fold__lpt__h7168`` (sm_100a;
  ``BWD_SLAB_LPT_OVERRIDES``: one geometry on B200 at 7168) and
  ``cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120`` (sm_103a; two geometries
  on GB300 at 5120, with the EVICT_NORMAL slot stores and the count reset),
  and the ``"dep1"`` fn splits ``cake_mhc_train_fn_split_atomic__tv128_dep1`` and
  ``__tv128_dep1__h7168`` (sm_100a, sm_103a) and ``__tv128_dep1__h5120``
  (sm_100a) (``FN_SPLIT_CHAIN_OVERRIDES``: each split of a form that ships in
  both chains selects its chain by ``fn_split_bwd_program``) and the fn splits
  that store 0 to arrival-count word 127, ``__tv128_dep_srs__h7168`` and
  ``__tv128_dep_srs__h5120`` (sm_103a; ``fn_split_bwd_program`` names
  ``"dep_srs"`` exactly where the column slab of the call carries ``_srs``,
  :data:`SPLIT_PAIRS`); the
  two-word column slab ``cake_mhc_train_bwd_slab_fold__dynr_pair`` (hidden 4096,
  all three; in no route: only ``accumulation="fp32x2"`` selects it, beside the
  copied two-word records of the mapping pass and the token owner); on sm_107a
  the reduction forms of the column slab (``BWD_SLAB_DFN``):
  ``cake_mhc_train_bwd_slab_red__dynr``, ``__dynr_os``, ``__dynr__h<H>`` and
  ``__dynr_os__h<H>``, each its fold record without the slots, the arrival counts
  and ``prow``, under its own name and program key (``<program>_red``).  Their
  records keep the launch, grid and roles of the deterministic records they
  replace (the fn splits with the static PDL attribute: they follow the
  token-owner pass; the column slab with its fold arguments ``dfn_slot``,
  ``slab_cnt`` and ``prow``), and each ``_os`` record is its base record of the
  same size under its own name and program, on the architectures of its base
  record whose ``BWD_SLAB_ORDER`` of the size, or a board cell of
  ``BWD_SLAB_ORDER_OVERRIDES`` at the size, has a ``"slab"`` band (on sm_107a
  the cell of the 212-SM board alone);
* no record, route, record scalar or PDL edge names a deterministic library;
* every route and the selection on every route equal the deterministic ones,
  except ``bwd_finish`` (and its handoff twin ``bwd_finish_handoff``, which is
  ``bwd_finish`` with the token-owner swaps and without the warp-3 arrival
  record): the deterministic token-owner records (the group-row
  forms inside ``BWD_ROW_BANDS``, the run-time-count record at another Sinkhorn
  count), the atomic fn split of the architecture and size, the column slab's
  forms (one per call by ``bwd_slab_atomic_program``: ``dynr`` and
  ``dynr_os`` at every hidden size on every architecture; on sm_107a each
  fold record followed by its reduction form, which a call with the default
  ``accumulation="fp32"`` selects outside
  ``torch.use_deterministic_algorithms(True)``), no final
  reduction; every program the column slab's tables and board cells can name
  has a record on the route, and every ``_os`` record a band of them that names
  it; the route plans bind the column slab's parameter rows (``prow`` and
  ``param_rows``: the group rows where the token owner writes them, else the
  per-CTA rows);
* the PDL bands without an SM count are the deterministic ones, but on sm_107a,
  whose column slab keeps the attribute on at hidden 4096 (a cell without a
  band; at 5120 and 7168 it takes the deterministic bands); this package's own bands (``PDL_BAND_OVERRIDES``: B200 with 148 SMs,
  GB200 and GB300 with 152) replace them on their board alone, the most
  specific key first (the order of the keys under a test table), and the route
  plan passes the device's SM count;
* the workspaces: ``fwd`` the deterministic one; ``bwd`` the ticket region and
  the column slab's arrival counts ``slab_cnt`` first (a zero prefix of
  ``ZERO_PREFIX_BYTES`` at every token count and hidden size), then the
  deterministic regions without the trailing ``dfn_part`` (the parameter region
  the deterministic one: the group rows inside ``BWD_ROW_BANDS``), then the
  column slab's per-chunk ``dfn`` slots ``dfn_slot``; larger than the
  deterministic workspace at every token count;
* the host rules are copies (equal outputs, not the deterministic objects;
  the per-size tables the deterministic ones without the column-slab and
  reduction tables; ``host_plan`` the deterministic one plus the column slab's
  ``prow``, ``param_rows`` and ``slot_parts``), but this package's own
  column-slab rule (``BWD_SLAB_LPT``, ``BWD_SLAB_LPT_HIDDEN``,
  ``BWD_SLAB_ORDER``, ``BWD_SLAB_ORDER_OVERRIDES``, ``BWD_SLAB_LPT_OVERRIDES``,
  ``BWD_SLAB_DRAW_OVERRIDES``, ``BWD_SLAB_FOLD_AT_OVERRIDES``,
  ``BWD_SLAB_ARRIVAL_OVERRIDES``, ``BWD_SLAB_ARRIVAL_KINDS``,
  ``BWD_SLAB_FIRST_UNIT_OVERRIDES``, ``BWD_SLAB_DX_STORE_OVERRIDES``,
  ``BWD_SLAB_X_STAGE_OVERRIDES``, ``BWD_SLAB_UNIT_END_OVERRIDES``,
  ``BWD_SLAB_RESET_OVERRIDES``, ``BWD_SLAB_SLOT_L2_OVERRIDES``,
  ``BWD_SLAB_SLOT_DROP_OVERRIDES``,
  ``BWD_SLAB_STORE_DELAY_OVERRIDES``, ``lpt_chunks``, ``bwd_slab_order``,
  ``bwd_slab_draw``, ``bwd_slab_fold_at``, ``bwd_slab_arrival``,
  ``bwd_slab_first_unit``, ``bwd_slab_dx_store``, ``bwd_slab_x_stage``,
  ``bwd_slab_unit_end``, ``bwd_slab_reset``, ``bwd_slab_slot_l2``,
  ``bwd_slab_slot_drop``, ``bwd_slab_store_delay``,
  ``bwd_slab_atomic_program``, ``slab_plan``) and fn split
  rule (``FN_SPLIT_CHAIN_OVERRIDES``, ``fn_split_bwd_program``): the draw
  cells of B200 (148 SMs) and GB300 (152 SMs) at 4096 and 7168, whose ``"late"``
  bands are the 64-token tiles where ``k7_chunks`` gives at most one unit per SM,
  the fold-at cells of B200 at 4096 and 7168 and of GB300 at 4096, whose
  ``"cta_end"`` bands (the after-loop fold ``dynr_late_cf``; :data:`FOLD_AT_SPANS`)
  hold token counts where the column slab is ``dynr_late`` alone, the arrival
  cell of B200 at 5120, whose ``"w3"`` band (the warp-3 arrival form
  ``dynr_os_late_cf_w3``, 449 to 576 tokens; :data:`ARRIVAL_SPANS`) holds token
  counts where the column slab is ``dynr_os`` alone and which the ``bwd_finish``
  route reads but not ``bwd_finish_handoff`` (``BWD_SLAB_ARRIVAL_KINDS``),
  the first-unit cell of B200 at 4096, whose ``"static"`` band (the
  static-first-unit form ``dynr_late_cf_fs``, 128 to 1664 tokens:
  :data:`FIRST_UNIT_SPANS`) holds token counts where the column slab is
  ``dynr_late_cf`` alone, the store-delay cell of B200 at 7168, whose 0-ns bands
  (the forms without the dX-store delay ``dynr_late_cf_sd0``, 128 to 576 tokens,
  and ``dynr_sd0``, 4097 to 4160: :data:`STORE_DELAY_SPANS`) hold token counts
  where the column slab is ``dynr_late_cf`` or ``dynr`` alone, the slot-store-hint
  and slot-drop cells of B200 at 4096, 5120 and 7168, read on ``bwd_finish``
  alone (:data:`SLOT_KINDS`), whose ``"normal"`` bands (the EVICT_NORMAL forms of
  the after-loop folds ``dynr_en_late_cf_fs``, 1025 to 1664 tokens at 4096,
  ``dynr_os_en_late_cf_w3``, 449 to 576 at 5120, ``dynr_en_late_cf_sd0`` and
  ``dynr_en_late_cf``, 512 to 576 and 961 to 1024 at 7168) hold token counts
  where the column slab is an after-loop fold and whose ``"discard"`` bands (the
  slot-drop form ``dynr_os_dl``, 3713 to 5184 tokens at 4096 and 577 to 4096 at
  5120) hold token counts where it is ``dynr_os``, the dX-store cell
  of GB300 at 7168 with that board's store-delay cell, whose ``"w3"`` bands, each
  of 0 ns (the warp-3 dX-store form without the dX-store delay
  ``dynr_dxw_sd0``, 385 to 544 and 577 to 1600 tokens: :data:`DX_STORE_SPANS`),
  hold token counts where the column slab is ``dynr`` alone, the X-stage cell
  of GB300 at 7168, whose ``"box"`` bands (the per-box X-stage form
  ``dynr_dxw_xrb_xfb_sd0``, 385 to 512 and 1024 to 1536 tokens:
  :data:`X_STAGE_SPANS`) hold token counts where the column slab is
  ``dynr_dxw`` / ``dynr_en_dxw`` alone, the unit-end cell of GB300 at 7168,
  whose ``"stg_first"`` band (the unit-end forms, 385 to 512 tokens:
  :data:`UNIT_END_SPANS`) holds token counts where the column slab is
  ``dynr_en_dxw_xrb_xfb`` alone, the reset and slot-store-hint cells of GB300
  at 7168 and 5120, whose ``"split"`` and ``"normal"`` bands (257 to 512 and 545
  to 576 tokens at 7168, 449 to 576 at 5120: :data:`RESET_SPANS`,
  :data:`SLOT_L2_SPANS`; the forms ``dynr_en_late_srs``,
  ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` and ``lpt_en_srs``) hold token counts
  where the column slab is ``dynr_late``, ``dynr_dxw_xrb_xfb_ues`` or ``lpt``
  without the two cells and where the fn split of the call is ``dep_srs``
  (:data:`SPLIT_PAIRS`), the slot-drop cell of GB300 at 7168, whose
  ``"discard"`` bands (the forms ``dynr_dl_dxw_sd0``, 513 to 544, 577 to 1023
  and 1537 to 1600 tokens, ``dynr_dl_dxw_xrb_xfb_sd0``, 1024 to 1152 and 1408 to
  1536, and ``dynr_dl``, 1601 to 4096: :data:`SLOT_DROP_SPANS`) hold token counts
  where the column slab is ``dynr_dxw``, ``dynr_dxw_xrb_xfb`` or ``dynr``
  without the cell, the part-count cell of GB300 at 7168, whose band (five
  chunks of 128 tokens, 513 to 544 tokens: :data:`PARTS_SPANS`) moves the
  column slab's one-size chunks there (``k7_chunks`` of the board,
  ``host_plan``, ``slab_plan``), the two-size cells
  of B200 at 7168, whose one band of a geometry (``(7, 768, 5, 128)``, 4033 to
  4096 tokens: :data:`LPT_OVERRIDES`) holds token counts where the column slab
  is ``dynr`` alone without the cell, and of GB300 at 5120, whose two bands of
  a geometry (``(5, 128, 3, 64)`` from 449 to 512 tokens and
  ``(3, 192, 3, 192)`` from 513 to 576) hold token counts where the column slab
  is ``dynr`` alone without the cell,
  and the chain cells of B200 at 4096, 5120 and 7168 (``"dep1"`` to 4096 tokens
  at 4096, but not from 1665 to 1728, and at 7168; from 2048 to 4096 tokens at
  5120) and of GB300 at 4096 and 7168 (``"dep1"`` from 4096 to 8192 tokens at
  4096, from 1024 to 49152 tokens at 7168), each
  changing the selection of its own board alone; its geometries, its token-count bands (the unit order of
  record, and the banded calibration form under a test table), its board cells
  (those of record: the order cells of sm_107a with 212 SMs at every hidden
  size, whose ``"slab"`` bands at 5120 hold column-slab chunk counts of at least
  21, and of sm_103a with 152 SMs at 7168, whose ``"slab"`` bands below 63092
  hold column-slab chunk counts of at least 19; the exact key ``(arch, SM count,
  hidden)`` under a test table; every other board, the 212-SM board outside the
  ``"slab"`` bands of its cells and the 152-SM board outside those of its cell,
  and B200's two-size cell at 7168, whose geometry band selects ``lpt``;
  selecting and planning as
  without them, also in the route plans) and
  its selection at every hidden size (no table of record calibrates an
  architecture, so every call off B200's two-size band runs the one-size chunks
  of ``k7_chunks``, the deterministic column slab's but in GB300's part-count
  band; the rule under the former
  calibrations and the
  kernel test's screen), its
  call-time lookup and a workspace envelope that never runs its screen;
* the package is standalone: no source file imports another ``cake_pplx``
  module (the shared ``cake_build.py`` falls back to the package's own JIT
  shim inside a function), and a copy under another name imports and plans;
* the mode policy without a device: the mode is part of the names (every
  exported name but the ALL_CAPS constants carries the ``nondet`` token), no
  public callable has a ``deterministic`` parameter (the autograd
  ``Function.forward`` included) and a ``deterministic`` keyword is the
  interpreter's ``TypeError`` before any operand check; every entry point has
  the deterministic package's counterpart of the same verb; no call of the
  package raises PyTorch's alert of a non-deterministic operation, and under
  ``torch.use_deterministic_algorithms(True)`` (strict and ``warn_only``) every
  entry point refuses CPU operands with its operand error and no alert; the
  package reads the mode in one place, once per backward call, and under it
  selects the column slab's fold on every architecture (``BWD_SLAB_DFN``, the
  rule's ``deterministic_algorithms``), its route plans keyed on the flag;
* the top-level module ``cake_pplx.cake_mhc_nondet_train`` (read as source):
  every entry point forwards to this package's function of the same name with
  this package's parameters, the package is imported only on first use, and
  nothing is imported from the deterministic package;
* the wiring: the test-helper key, the namespace, the package data and
  ``build.json`` (the build-manifest checker's row where
  ``scripts/check_cake_build_manifests.py`` is beside this test).
"""

from __future__ import annotations

import ast
import contextlib
import heapq
import importlib.util
import inspect
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

from tests.cake.test_helpers.cake_package import PACKAGES, cake_package

KEY = "cake.cake_mhc_nondet_train"
PACKAGE_NAME = "cake_pplx._backends.cake_mhc_nondet_train"
# The former import paths of this package: removed, with no alias.
FORMER_PACKAGES = (
    "cake_pplx._backends.cake_mhc_train_backend",
    "cake_pplx.cake_mhc_train_backend",
)
pkg = cake_package(KEY)
nd = cake_package(KEY, "cake_jit")
cake_build = cake_package(KEY, "cake_build")
det = cake_package("cake.cake_mhc_det_train", "cake_jit")
det_build = cake_package("cake.cake_mhc_det_train", "cake_build")

PACKAGE_DIR = Path(nd.__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
HIDDEN = 4096
# The package's hidden sizes: 4096 on every architecture, 5120 and 7168 on the architectures of NEW_HIDDEN_ARCHES
# (all three, like the deterministic package).
HIDDEN_SIZES = (4096, 5120, 7168)
NEW_HIDDEN_SIZES = HIDDEN_SIZES[1:]
NEW_HIDDEN_ARCHES = ("sm_100a", "sm_103a", "sm_107a")
# The architectures whose token owner writes group rows (``BWD_ROW_BANDS``, hidden 4096 above 14927 tokens).
GROUP_ROW_ARCHES = ("sm_100a", "sm_103a")
# The hidden sizes this package exports per architecture: the (architecture, hidden size) pairs on which it is
# compared with the deterministic records, routes and record scalars (test_exported_hidden_sizes_per_architecture).
ND_HIDDEN_SIZES = {
    arch: HIDDEN_SIZES if arch in NEW_HIDDEN_ARCHES else (HIDDEN,)
    for arch in det.ARCHES
}
ND_PREFIX, DET_PREFIX = "cake_mhc_train_", "cake_mhc_det_train_"
# The programs of this package and their architectures (the library suffix ``__h<H>`` names a size other than 4096).
OWN = {
    "cake_mhc_train_fn_split_atomic__tv128_dep": ("sm_100a", "sm_103a"),
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep1": ("sm_107a",),
    "cake_mhc_train_bwd_slab_fold__dynr": ("sm_100a", "sm_103a", "sm_107a"),
    **{
        f"cake_mhc_train_{program}__h{hidden}": arches
        for hidden in NEW_HIDDEN_SIZES
        for program, arches in (
            ("fn_split_atomic__tv128_dep", ("sm_100a", "sm_103a")),
            ("fn_split_atomic__tv128_t128_dep", ("sm_107a",)),
            ("bwd_slab_fold__dynr", NEW_HIDDEN_ARCHES),
        )
    },
    # The two-word column slab of the opt-in accumulation="fp32x2" (hidden 4096; in no route: only that mode selects
    # it, by the program key dynr_pair, which bwd_slab_atomic_program never names).
    "cake_mhc_train_bwd_slab_fold__dynr_pair": ("sm_100a", "sm_103a", "sm_107a"),
    # The slab-fastest copies of dynr, on the architectures whose BWD_SLAB_ORDER bands of the size, or a board cell of
    # BWD_SLAB_ORDER_OVERRIDES at the size (sm_107a: the 212-SM board's), hold a "slab" band. No two-size record of a
    # calibration (lpt, lpt_os) ships: no two-size calibration of record is other than None (LPT_OF_RECORD), so no table
    # can name one; the two-size records are those of the geometry bands of B200 at 7168 and GB300 at 5120 (below).
    "cake_mhc_train_bwd_slab_fold__dynr_os": ("sm_100a", "sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_os__h5120": ("sm_100a", "sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_os__h7168": ("sm_100a", "sm_103a", "sm_107a"),
    # The reduction forms of the column slab (BWD_SLAB_DFN "red": dfn added with relaxed reductions, no slots, no
    # arrival counts, no prow), on the architectures whose form of record is "red" (DFN_FORM): copies of the fold
    # records dynr / dynr_os of each size the architecture routes under their own names and program keys
    # (``<program>_red``).
    "cake_mhc_train_bwd_slab_red__dynr": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr_os": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr__h5120": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr__h7168": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr_os__h5120": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr_os__h7168": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr_os_dxw_xrb_xfb_sd0": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h5120": ("sm_107a",),
    "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h7168": ("sm_107a",),
    # The late-draw copies of the fold records (program key ``<program>_late``): on the architectures of a board cell
    # of BWD_SLAB_DRAW_OVERRIDES at the size with a "late" band in the record's unit order (DRAW_CELLS).
    "cake_mhc_train_bwd_slab_fold__dynr_late": ("sm_100a", "sm_103a"),
    "cake_mhc_train_bwd_slab_fold__dynr_os_late": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_late__h7168": ("sm_100a", "sm_103a"),
    # The after-loop copies of the late-draw fold dynr_late (program key ``dynr_late_cf``): on the architectures of a
    # board cell of BWD_SLAB_FOLD_AT_OVERRIDES at the size with a "cta_end" band (FOLD_AT_CELLS).
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf": ("sm_100a", "sm_103a"),
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168": ("sm_100a",),
    # The warp-3 arrival copy of the slab-fastest fold dynr_os (program key ``dynr_os_late_cf_w3``: the late draw, the
    # after-loop fold and each unit's arrival made by spare warp 3): on the architectures of a board cell of
    # BWD_SLAB_ARRIVAL_OVERRIDES at the size with a "w3" band (ARRIVAL_CELLS), on the bwd_finish route alone.
    "cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120": ("sm_100a",),
    # The static-first-unit copy of the after-loop fold dynr_late_cf (program key ``dynr_late_cf_fs``): on the
    # architectures of a board cell of BWD_SLAB_FIRST_UNIT_OVERRIDES at the size with a "static" band
    # (FIRST_UNIT_CELLS).
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs": ("sm_100a",),
    # The copies of dynr and dynr_late_cf without the dX-store delay (program keys ``dynr_sd0`` /
    # ``dynr_late_cf_sd0``): on the architectures of a board cell of BWD_SLAB_STORE_DELAY_OVERRIDES at the size with a
    # band of 0 ns (STORE_DELAY_CELLS).
    "cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168": ("sm_100a",),
    # The warp-3 dX-store copy of dynr without the dX-store delay (program key ``dynr_dxw_sd0``): on the architectures
    # of a board cell of BWD_SLAB_DX_STORE_OVERRIDES at the size with a "w3" band (DX_STORE_CELLS), each such band of
    # 0 ns in the board's cell of BWD_SLAB_STORE_DELAY_OVERRIDES.
    "cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168": ("sm_103a",),
    # Its per-box X-stage copy (program key ``dynr_dxw_xrb_xfb_sd0``): on the architectures of a board cell of
    # BWD_SLAB_X_STAGE_OVERRIDES at the size with a "box" band (X_STAGE_CELLS), each such band inside a "w3" band.
    "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168": ("sm_103a",),
    # That copy's unit-end copy (program key ``dynr_dxw_xrb_xfb_ues_srs_sd0``: the ordered unit end and the unit count
    # on arrival-count word 127, reset by the fn split of the call): on the architectures of a board cell of
    # BWD_SLAB_UNIT_END_OVERRIDES at the size with a "stg_first" band (UNIT_END_CELLS), each such band a "split" band
    # of BWD_SLAB_RESET_OVERRIDES (RESET_CELLS) inside a "box" band.
    "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168": ("sm_103a",),
    # The EVICT_NORMAL copies of the grid folds (program-key suffix ``_en`` right after the base: the dfn slot stores
    # hinted EVICT_NORMAL): on the architectures of a board cell of BWD_SLAB_SLOT_L2_OVERRIDES at the size with a
    # "normal" band (SLOT_L2_CELLS), each band a "split" band of BWD_SLAB_RESET_OVERRIDES (RESET_CELLS): the unit-end
    # copy's form, the late draw's form with the count reset (``dynr_en_late_srs``) and, at 5120, the two-size form
    # with the count reset (``lpt_en_srs``, in the geometry bands of the board's two-size cell).
    "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h5120": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120": ("sm_103a",),
    # The EVICT_NORMAL copies of the after-loop folds of B200 (no count reset: each slab counts on its own word), in the
    # "normal" bands of its slot-store-hint cells (SLOT_L2_CELLS), on bwd_finish alone (SLOT_KINDS).
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs": ("sm_100a", "sm_103a"),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs__h5120": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0": ("sm_107a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h5120": ("sm_107a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168": ("sm_100a", "sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3_sd0": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf": ("sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120": ("sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_os_late_sd0": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0": ("sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120": ("sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168": ("sm_100a", "sm_103a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0": ("sm_100a", "sm_107a"),
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h5120": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h7168": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_dl__h7168": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__dynr_dl": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__dynr_dl__h5120": ("sm_103a",),
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120": ("sm_100a",),
    "cake_mhc_train_bwd_slab_fold__lpt__h7168": ("sm_100a",),
    "cake_mhc_train_fn_split_atomic__tv128_dep1": ("sm_100a", "sm_103a"),
    "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120": ("sm_100a", "sm_103a"),
    "cake_mhc_train_fn_split_atomic__tv128_dep1__h7168": ("sm_100a", "sm_103a"),
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h5120": ("sm_107a",),
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h7168": ("sm_107a",),
    # The "dep" fn split that also stores 0 to arrival-count word 127 (program key ``dep_srs``): on the architectures
    # of a board cell of BWD_SLAB_RESET_OVERRIDES at the size with a "split" band in a "dep" band of its chain cell,
    # beside the "dep" one (SPLIT_PAIRS).
    "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120": ("sm_103a",),
    "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168": ("sm_103a",),
}
# The (architecture, hidden size) pairs whose atomic fn split is the "dep1" form (only the last CTA waits for the
# token-owner pass); the "dep" form elsewhere.
SPLIT_CHAIN = {("sm_107a", HIDDEN): "dep1"}
# The (architecture, hidden size) pairs whose route holds the "dep" fn split and its "dep1" copy, one per call by
# fn_split_bwd_program (each record's select rule names its chain).
SPLIT_BOTH = (
    ("sm_100a", HIDDEN),
    ("sm_100a", 5120),
    ("sm_100a", 7168),
    ("sm_103a", HIDDEN),
    ("sm_103a", 5120),
    ("sm_103a", 7168),
    ("sm_107a", 5120),
    ("sm_107a", 7168),
)
SPLIT_RULE = "fn_split_bwd_program"
# The (architecture, hidden size) pairs whose route holds the "dep" fn split's "_srs" copy (program key ``dep_srs``)
# right after it: the fn split of the calls whose column slab carries "_srs" (at 5120 on both backward routes).
SPLIT_SRS = (("sm_103a", 5120), ("sm_103a", 7168))
# The late-draw copies of the fold's two records (program keys ``dynr_late`` / ``dynr_os_late``).
SLAB_LATE = "cake_mhc_train_bwd_slab_fold__dynr_late"
SLAB_OS_LATE = "cake_mhc_train_bwd_slab_fold__dynr_os_late"
# The after-loop copy of dynr_late (program key ``dynr_late_cf``: each column slab folded after the unit loop of the
# CTA that ran the slab's last unit).
SLAB_LATE_CF = "cake_mhc_train_bwd_slab_fold__dynr_late_cf"
# The warp-3 arrival copy of dynr_os (program key ``dynr_os_late_cf_w3``: dynr_os built with the late draw and the
# after-loop fold, each unit's arrival on its slab's word made by the CTA's spare warp 3).
SLAB_OS_LATE_CF_W3 = "cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3"
# The static-first-unit copy of dynr_late_cf (program key ``dynr_late_cf_fs``: each CTA starts on unit bid without a
# draw).
SLAB_LATE_CF_FS = "cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs"
# The copies of dynr and dynr_late_cf without the dX-store delay (program keys ``dynr_sd0`` / ``dynr_late_cf_sd0``).
SLAB_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_sd0"
SLAB_LATE_CF_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0"
# The warp-3 dX-store copy of dynr without the dX-store delay (program key ``dynr_dxw_sd0``: the CTA's spare warp 3
# issues each tile's dX bulk stores in place of the epilogue).
SLAB_DXW_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0"
# Its per-box X-stage copy (program key ``dynr_dxw_xrb_xfb_sd0``: warp 3 frees each X box of the stage once its own
# dX stores have read it, and each X box lands on its own barrier).
SLAB_DXW_XRB_XFB_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0"
# That copy's unit-end copy (program key ``dynr_dxw_xrb_xfb_ues_srs_sd0``: warp 3 issues the dX stores of a unit's last
# tile once the epilogue warps have issued the unit's dfn slot stores, and the grid counts its units on arrival-count
# word 127, which the fn split of the call zeroes, with no departure count and no reset).
SLAB_DXW_XRB_XFB_UES_SRS_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0"
# The fn split that pairs with it (program key ``dep_srs``: the "dep" fn split that also stores 0 to word 127).
SPLIT_DEP_SRS = "cake_mhc_train_fn_split_atomic__tv128_dep_srs"
# The EVICT_NORMAL forms (program-key suffix ``_en``: the dfn slot stores hinted EVICT_NORMAL in place of EVICT_LAST)
# of the unit-end copy, of the late draw with the count reset and of the two-size record with the count reset.
SLAB_EN_DXW_XRB_XFB_UES_SRS_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0"
SLAB_EN_LATE_SRS = "cake_mhc_train_bwd_slab_fold__dynr_en_late_srs"
LPT_EN_SRS = "cake_mhc_train_bwd_slab_fold__lpt_en_srs"
# The slot-drop copy of the warp-3 dX-store fold (program key ``dynr_dl_dxw_sd0``: after the grid fold each epilogue
# warp drops the dfn slot lines it folded from the L2).
SLAB_DL_DXW_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0"
# The other slot-drop copies (program-key ``_dl`` right after the base and its ``_os``): of the per-box X-stage fold, of
# dynr and of dynr_os.
SLAB_DL_DXW_XRB_XFB_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0"
SLAB_DL = "cake_mhc_train_bwd_slab_fold__dynr_dl"
SLAB_OS_DL = "cake_mhc_train_bwd_slab_fold__dynr_os_dl"
# The EVICT_NORMAL forms of the after-loop folds (B200): of dynr_late_cf_fs, dynr_os_late_cf_w3, dynr_late_cf_sd0 and
# dynr_late_cf.
SLAB_EN_LATE_CF_FS = "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs"
SLAB_OS_EN_LATE_CF_W3 = "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3"
SLAB_EN_LATE_CF_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0"
SLAB_EN_LATE_CF = "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf"
SLAB_OS_LATE_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_os_late_sd0"
SLAB_OS_DL_DXW_XRB_XFB_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0"
SLAB_OS_EN_LATE_CF_W3_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3_sd0"
SLAB_EN_LATE_CF_FS_SD0 = "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0"
RED_DXW_XRB_XFB_SD0 = "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0"
RED_OS_DXW_XRB_XFB_SD0 = "cake_mhc_train_bwd_slab_red__dynr_os_dxw_xrb_xfb_sd0"
# The board cells of record of the fold's draw (BWD_SLAB_DRAW_OVERRIDES) and of the fn split's chain
# (FN_SPLIT_CHAIN_OVERRIDES), keyed (arch, SM count, hidden): B200 (sm_100a with 148 SMs) and GB300 (sm_103a with 152
# SMs) draw late at 4096 and 7168 on the 64-token tiles where k7_chunks gives at most one unit per SM (one unit per
# CTA), minus the tiles of DRAW_DROPPED; the chain cells run the "dep1" split in the token-count spans of
# RELAY_SPANS, minus the token ranges of CHAIN_DROPPED (B200 at 4096: 1665 to 1728): B200 at 4096 and 7168 up to 4096
# tokens and at 5120 from 2048 to 4096, GB300 at 4096 from 4096 to 8192 and at 7168 from 1024 to 49152.
DRAW_CELLS = {('sm_100a', 148, 4096): ((1664, 'late'), (1728, 'ahead'), (2048, 'late'), (2112, 'ahead'), (2176, 'late'), (2304, 'ahead'), (2432, 'late'), (2496, 'ahead'), (2688, 'late'), (2880, 'ahead'), (2944, 'late'), (3072, 'ahead'), (3200, 'late'), (3520, 'ahead'), (3712, 'late'), (5184, 'ahead'), (5248, 'late'), (None, 'ahead')), ('sm_100a', 148, 7168): ((576, 'late'), (640, 'ahead'), (704, 'late'), (768, 'ahead'), (832, 'late'), (960, 'ahead'), (1024, 'late'), (None, 'ahead')), ('sm_103a', 152, 4096): ((384, 'late'), (448, 'ahead'), (768, 'late'), (896, 'ahead'), (1152, 'late'), (1344, 'ahead'), (1536, 'late'), (1792, 'ahead'), (1920, 'late'), (None, 'ahead')), ('sm_103a', 152, 5120): ((128, 'late'), (None, 'ahead')), ('sm_103a', 152, 7168): ((192, 'late'), (256, 'ahead'), (384, 'late'), (None, 'ahead')), ('sm_107a', 212, 4096): ((1024, 'late'), (None, 'ahead')), ('sm_107a', 212, 5120): ((1024, 'late'), (None, 'ahead')), ('sm_107a', 212, 7168): ((128, 'late'), (None, 'ahead'))}  # fmt: skip
CHAIN_CELLS = {('sm_100a', 148, 4096): ((1664, 'dep1'), (1728, 'dep'), (4096, 'dep1'), (None, 'dep')), ('sm_100a', 148, 5120): ((2047, 'dep'), (4096, 'dep1'), (None, 'dep')), ('sm_100a', 148, 7168): ((4096, 'dep1'), (None, 'dep')), ('sm_103a', 152, 4096): ((4095, 'dep'), (8192, 'dep1'), (None, 'dep')), ('sm_103a', 152, 5120): ((128, 'dep1'), (2047, 'dep'), (12288, 'dep1'), (None, 'dep')), ('sm_103a', 152, 7168): ((1023, 'dep'), (49152, 'dep1'), (None, 'dep')), ('sm_107a', 212, 5120): ((512, 'dep'), (4096, 'dep1'), (None, 'dep')), ('sm_107a', 212, 7168): ((448, 'dep1'), (576, 'dep'), (1536, 'dep1'), (2559, 'dep'), (8192, 'dep1'), (None, 'dep'))}
# The "dep1" span (first, last token count, both included) of each chain cell, the cell's CHAIN_DROPPED ranges inside
# it kept at "dep"; every token count outside a span runs "dep".
RELAY_SPANS = {('sm_100a', 148, 4096): (1, 4096), ('sm_100a', 148, 5120): (2048, 4096), ('sm_100a', 148, 7168): (1, 4096), ('sm_103a', 152, 4096): (4096, 8192), ('sm_103a', 152, 5120): (1, 12288), ('sm_103a', 152, 7168): (1024, 49152), ('sm_107a', 212, 5120): (513, 4096), ('sm_107a', 212, 7168): (1, 8192)}
# The token counts the relay sweep reads: every token count up to RELAY_SWEEP, then both ends of every 64-token tile
# up to DRAW_SPAN.
RELAY_SWEEP = 65536
# The 64-token tiles ``(first, last)`` of a draw cell, and the token ranges of a chain cell, that a cell keeps at the
# fold's draw / at "dep" although the unit count would allow the late draw / the relay applies: no draw tile; at 4096
# the B200 chain cell keeps "dep" from 1665 to 1728 tokens (the fold "dynr" with its own draw there).
DRAW_DROPPED: dict = {}
CHAIN_DROPPED: dict = {('sm_100a', 148, 4096): ((1665, 1728),), ('sm_103a', 152, 5120): ((129, 2047),), ('sm_107a', 212, 7168): ((449, 576), (1537, 2559))}
# The board cells of record of the late-draw fold's fold placement (BWD_SLAB_FOLD_AT_OVERRIDES), keyed as DRAW_CELLS:
# B200 (sm_100a with 148 SMs) at 4096 and 7168 and GB300 (sm_103a with 152 SMs) at 4096 fold after the unit loop
# ("cta_end": the after-loop record dynr_late_cf) in the token-count spans of FOLD_AT_SPANS (first, last token count,
# both included), on the grid ("grid") at every other token count.
FOLD_AT_CELLS = {('sm_100a', 148, 4096): ((1664, 'cta_end'), (1728, 'grid'), (2047, 'cta_end'), (None, 'grid')), ('sm_100a', 148, 7168): ((576, 'cta_end'), (640, 'grid'), (704, 'cta_end'), (768, 'grid'), (832, 'cta_end'), (960, 'grid'), (1024, 'cta_end'), (None, 'grid')), ('sm_103a', 152, 4096): ((384, 'cta_end'), (448, 'grid'), (768, 'cta_end'), (1023, 'grid'), (1152, 'cta_end'), (None, 'grid')), ('sm_103a', 152, 5120): ((128, 'cta_end'), (None, 'grid')), ('sm_103a', 152, 7168): ((192, 'cta_end'), (256, 'grid'), (384, 'cta_end'), (None, 'grid')), ('sm_107a', 212, 4096): ((1024, 'cta_end'), (None, 'grid')), ('sm_107a', 212, 5120): ((1024, 'cta_end'), (None, 'grid')), ('sm_107a', 212, 7168): ((128, 'cta_end'), (None, 'grid'))}  # fmt: skip
FOLD_AT_SPANS = {('sm_100a', 148, 4096): ((1, 1664), (1729, 2047)), ('sm_100a', 148, 7168): ((1, 576), (641, 704), (769, 832), (961, 1024)), ('sm_103a', 152, 4096): ((1, 384), (449, 768), (1024, 1152)), ('sm_103a', 152, 5120): ((1, 128),), ('sm_103a', 152, 7168): ((1, 192), (257, 384)), ('sm_107a', 212, 4096): ((1, 1024),), ('sm_107a', 212, 5120): ((1, 1024),), ('sm_107a', 212, 7168): ((1, 128),)}
# The token counts the fold-at sweep reads: every token count up to FOLD_AT_SWEEP, then both ends of every 64-token
# tile up to DRAW_SPAN.
FOLD_AT_SWEEP = 8192
# The board cells of record of the column slab fold's arrival (BWD_SLAB_ARRIVAL_OVERRIDES), keyed as DRAW_CELLS: B200
# (sm_100a with 148 SMs) at 5120 hands each unit's arrival to spare warp 3 ("w3": the warp-3 arrival record
# dynr_os_late_cf_w3) in the token-count spans of ARRIVAL_SPANS (first, last token count, both included), the
# epilogue makes it ("epi") at every other token count; the route kinds of ARRIVAL_KINDS read the cells, every other
# kind (bwd_finish_handoff) makes the arrival in the epilogue everywhere.
ARRIVAL_CELLS = {('sm_100a', 148, 4096): ((2047, 'epi'), (2048, 'w3'), (2112, 'epi'), (2176, 'w3'), (2304, 'epi'), (2432, 'w3'), (2496, 'epi'), (2688, 'w3'), (2880, 'epi'), (2944, 'w3'), (3072, 'epi'), (3200, 'w3'), (3520, 'epi'), (3712, 'w3'), (5184, 'epi'), (5248, 'w3'), (None, 'epi')), ('sm_100a', 148, 5120): ((448, 'epi'), (576, 'w3'), (None, 'epi'))}
ARRIVAL_SPANS = {('sm_100a', 148, 4096): ((2048, 2048), (2113, 2176), (2305, 2432), (2497, 2688), (2881, 2944), (3073, 3200), (3521, 3712), (5185, 5248)), ('sm_100a', 148, 5120): ((449, 576),)}
ARRIVAL_KINDS = ("bwd_finish",)
# The band edges of the arrival cells and their outside neighbours (the token counts the edge tests read).
ARRIVAL_EDGES = {('sm_100a', 148, 4096): (2047, 2048, 2049, 2112, 2113, 2176, 2177, 2304, 2305, 2432, 2433, 2496, 2497, 2688, 2689, 2880, 2881, 2944, 2945, 3072, 3073, 3200, 3201, 3520, 3521, 3712, 3713, 5184, 5185, 5248, 5249), ('sm_100a', 148, 5120): (448, 449, 576, 577)}
# The board cells of record of the after-loop fold's first unit (BWD_SLAB_FIRST_UNIT_OVERRIDES), keyed as DRAW_CELLS:
# B200 (sm_100a with 148 SMs) at 4096 starts each CTA on unit bid without a draw ("static": the record dynr_late_cf_fs)
# in the token-count spans of FIRST_UNIT_SPANS (first, last token count, both included), and draws it from the ticket
# ("ticket") at every other token count.
FIRST_UNIT_CELLS = {('sm_100a', 148, 4096): ((127, 'ticket'), (1664, 'static'), (None, 'ticket')), ('sm_100a', 148, 7168): ((576, 'static'), (None, 'ticket')), ('sm_103a', 152, 4096): ((384, 'static'), (448, 'ticket'), (768, 'static'), (1023, 'ticket'), (1152, 'static'), (None, 'ticket')), ('sm_103a', 152, 5120): ((128, 'static'), (None, 'ticket')), ('sm_103a', 152, 7168): ((192, 'static'), (256, 'ticket'), (384, 'static'), (None, 'ticket')), ('sm_107a', 212, 4096): ((1024, 'static'), (None, 'ticket')), ('sm_107a', 212, 5120): ((1024, 'static'), (None, 'ticket')), ('sm_107a', 212, 7168): ((128, 'static'), (None, 'ticket'))}
FIRST_UNIT_SPANS = {('sm_100a', 148, 4096): ((128, 1664),), ('sm_100a', 148, 7168): ((1, 576),), ('sm_103a', 152, 4096): ((1, 384), (449, 768), (1024, 1152)), ('sm_103a', 152, 5120): ((1, 128),), ('sm_103a', 152, 7168): ((1, 192), (257, 384)), ('sm_107a', 212, 4096): ((1, 1024),), ('sm_107a', 212, 5120): ((1, 1024),), ('sm_107a', 212, 7168): ((1, 128),)}
# The band edges of the first-unit cells and their outside neighbours (the token counts the edge tests read).
FIRST_UNIT_EDGES = {('sm_100a', 148, 4096): (127, 128, 1664, 1665), ('sm_100a', 148, 7168): (1, 576, 577), ('sm_103a', 152, 4096): (1, 384, 385, 448, 449, 768, 769, 1023, 1024, 1152, 1153), ('sm_103a', 152, 5120): (1, 128, 129), ('sm_103a', 152, 7168): (1, 192, 193, 256, 257, 384, 385), ('sm_107a', 212, 4096): (1, 1024, 1025), ('sm_107a', 212, 5120): (1, 1024, 1025), ('sm_107a', 212, 7168): (1, 128, 129)}
# The board cells of record of the fold's dX-store issuer (BWD_SLAB_DX_STORE_OVERRIDES), keyed as DRAW_CELLS: GB300
# (sm_103a with 152 SMs) at 7168 issues the dX bulk stores from the CTA's spare warp 3 ("w3": the record dynr_dxw_sd0)
# in the token-count spans of DX_STORE_SPANS (first, last token count, both included), and from the epilogue ("epi")
# at every other token count.
DX_STORE_CELLS = {('sm_100a', 148, 4096): ((3712, 'epi'), (5184, 'w3'), (5248, 'epi'), (16384, 'w3'), (None, 'epi')), ('sm_100a', 148, 5120): ((383, 'epi'), (448, 'w3'), (576, 'epi'), (16384, 'w3'), (None, 'epi')), ('sm_100a', 148, 7168): ((576, 'epi'), (640, 'w3'), (704, 'epi'), (768, 'w3'), (832, 'epi'), (960, 'w3'), (1024, 'epi'), (4032, 'w3'), (4096, 'epi'), (16384, 'w3'), (None, 'epi')), ('sm_103a', 152, 4096): ((1152, 'epi'), (1344, 'w3'), (1536, 'epi'), (1792, 'w3'), (1920, 'epi'), (12288, 'w3'), (None, 'epi')), ('sm_103a', 152, 5120): ((128, 'epi'), (448, 'w3'), (1023, 'epi'), (8192, 'w3'), (None, 'epi')), ('sm_103a', 152, 7168): ((384, 'epi'), (16384, 'w3'), (None, 'epi')), ('sm_107a', 212, 4096): ((1535, 'epi'), (16384, 'w3'), (None, 'epi')), ('sm_107a', 212, 5120): ((2047, 'epi'), (8192, 'w3'), (None, 'epi')), ('sm_107a', 212, 7168): ((1023, 'epi'), (12288, 'w3'), (None, 'epi'))}
DX_STORE_SPANS = {('sm_100a', 148, 4096): ((3713, 5184), (5249, 16384)), ('sm_100a', 148, 5120): ((384, 448), (577, 16384)), ('sm_100a', 148, 7168): ((577, 640), (705, 768), (833, 960), (1025, 4032), (4097, 16384)), ('sm_103a', 152, 4096): ((1153, 1344), (1537, 1792), (1921, 12288)), ('sm_103a', 152, 5120): ((129, 448), (1024, 8192)), ('sm_103a', 152, 7168): ((385, 16384),), ('sm_107a', 212, 4096): ((1536, 16384),), ('sm_107a', 212, 5120): ((2048, 8192),), ('sm_107a', 212, 7168): ((1024, 12288),)}
# The band edges of the dX-store cells and their outside neighbours (the token counts the edge tests read).
DX_STORE_EDGES = {('sm_100a', 148, 4096): (3712, 3713, 5184, 5185, 5248, 5249, 16384, 16385), ('sm_100a', 148, 5120): (383, 384, 448, 449, 576, 577, 16384, 16385), ('sm_100a', 148, 7168): (576, 577, 640, 641, 704, 705, 768, 769, 832, 833, 960, 961, 1024, 1025, 4032, 4033, 4096, 4097, 16384, 16385), ('sm_103a', 152, 4096): (1152, 1153, 1344, 1345, 1536, 1537, 1792, 1793, 1920, 1921, 12288, 12289), ('sm_103a', 152, 5120): (128, 129, 448, 449, 1023, 1024, 8192, 8193), ('sm_103a', 152, 7168): (384, 385, 16384, 16385), ('sm_107a', 212, 4096): (1535, 1536, 16384, 16385), ('sm_107a', 212, 5120): (2047, 2048, 8192, 8193), ('sm_107a', 212, 7168): (1023, 1024, 12288, 12289)}
# The board cells of record of the warp-3 dX-store fold's X stage (BWD_SLAB_X_STAGE_OVERRIDES), keyed as DRAW_CELLS:
# GB300 (sm_103a with 152 SMs) at 7168 hands on the X stage per box ("box": the record dynr_dxw_xrb_xfb_sd0, from 385
# to 512 tokens its unit-end copy dynr_dxw_xrb_xfb_ues_srs_sd0) in the token-count spans of X_STAGE_SPANS (first, last
# token count, both included; each inside a "w3" span of the board's dX-store cell), and whole ("tile") at every
# other token count.
X_STAGE_CELLS = {('sm_100a', 148, 4096): ((3712, 'tile'), (5184, 'box'), (5248, 'tile'), (16384, 'box'), (None, 'tile')), ('sm_100a', 148, 5120): ((383, 'tile'), (448, 'box'), (576, 'tile'), (16384, 'box'), (None, 'tile')), ('sm_100a', 148, 7168): ((576, 'tile'), (640, 'box'), (704, 'tile'), (768, 'box'), (832, 'tile'), (960, 'box'), (1024, 'tile'), (4032, 'box'), (4096, 'tile'), (16384, 'box'), (None, 'tile')), ('sm_103a', 152, 4096): ((1152, 'tile'), (1344, 'box'), (1536, 'tile'), (1792, 'box'), (1920, 'tile'), (12288, 'box'), (None, 'tile')), ('sm_103a', 152, 5120): ((128, 'tile'), (448, 'box'), (1023, 'tile'), (8192, 'box'), (None, 'tile')), ('sm_103a', 152, 7168): ((384, 'tile'), (512, 'box'), (1023, 'tile'), (1536, 'box'), (1600, 'tile'), (16384, 'box'), (None, 'tile')), ('sm_107a', 212, 4096): ((1535, 'tile'), (16384, 'box'), (None, 'tile')), ('sm_107a', 212, 5120): ((2047, 'tile'), (8192, 'box'), (None, 'tile')), ('sm_107a', 212, 7168): ((1023, 'tile'), (12288, 'box'), (None, 'tile'))}
X_STAGE_SPANS = {('sm_100a', 148, 4096): ((3713, 5184), (5249, 16384)), ('sm_100a', 148, 5120): ((384, 448), (577, 16384)), ('sm_100a', 148, 7168): ((577, 640), (705, 768), (833, 960), (1025, 4032), (4097, 16384)), ('sm_103a', 152, 4096): ((1153, 1344), (1537, 1792), (1921, 12288)), ('sm_103a', 152, 5120): ((129, 448), (1024, 8192)), ('sm_103a', 152, 7168): ((385, 512), (1024, 1536), (1601, 16384)), ('sm_107a', 212, 4096): ((1536, 16384),), ('sm_107a', 212, 5120): ((2048, 8192),), ('sm_107a', 212, 7168): ((1024, 12288),)}
# The band edges of the X-stage cells and their outside neighbours (the token counts the edge tests read).
X_STAGE_EDGES = {('sm_100a', 148, 4096): (3712, 3713, 5184, 5185, 5248, 5249, 16384, 16385), ('sm_100a', 148, 5120): (383, 384, 448, 449, 576, 577, 16384, 16385), ('sm_100a', 148, 7168): (576, 577, 640, 641, 704, 705, 768, 769, 832, 833, 960, 961, 1024, 1025, 4032, 4033, 4096, 4097, 16384, 16385), ('sm_103a', 152, 4096): (1152, 1153, 1344, 1345, 1536, 1537, 1792, 1793, 1920, 1921, 12288, 12289), ('sm_103a', 152, 5120): (128, 129, 448, 449, 1023, 1024, 8192, 8193), ('sm_103a', 152, 7168): (384, 385, 512, 513, 1023, 1024, 1536, 1537, 1600, 1601, 16384, 16385), ('sm_107a', 212, 4096): (1535, 1536, 16384, 16385), ('sm_107a', 212, 5120): (2047, 2048, 8192, 8193), ('sm_107a', 212, 7168): (1023, 1024, 12288, 12289)}
# The board cells of record of the per-box X-stage fold's unit end (BWD_SLAB_UNIT_END_OVERRIDES), keyed as DRAW_CELLS:
# GB300 (sm_103a with 152 SMs) at 7168 orders the unit end ("stg_first": the records dynr_dxw_xrb_xfb_ues_srs_sd0 and
# its EVICT_NORMAL form) in the token-count spans of UNIT_END_SPANS (first, last token count, both included; each
# inside a "box" span of the board's X-stage cell and a "split" span of its reset cell), and runs "overlap" at every
# other token count.
UNIT_END_CELLS = {('sm_103a', 152, 5120): ((128, 'overlap'), (448, 'stg_first'), (None, 'overlap')), ('sm_103a', 152, 7168): ((384, 'overlap'), (512, 'stg_first'), (None, 'overlap'))}
UNIT_END_SPANS = {('sm_103a', 152, 5120): ((129, 448),), ('sm_103a', 152, 7168): ((385, 512),)}
# The board cells of record of the grid fold's count reset (BWD_SLAB_RESET_OVERRIDES) and of the slot stores' L2 hint
# (BWD_SLAB_SLOT_L2_OVERRIDES), keyed as DRAW_CELLS: GB300 (sm_103a with 152 SMs) counts the units on arrival-count
# word 127, which the fn split of the call zeroes ("split"), and stores the dfn slots with EVICT_NORMAL ("normal") in
# the same token-count spans of RESET_SPANS / SLOT_L2_SPANS: at 7168 from 257 to 512 and from 545 to 576 tokens (the
# records dynr_en_late_srs, 257 to 384 and 545 to 576, and dynr_en_dxw_xrb_xfb_ues_srs_sd0, 385 to 512), at 5120 from
# 449 to 576 (the record lpt_en_srs, in the geometry bands of the board's two-size cell); "last" / "evict_last" at
# every other token count. B200 (sm_100a with 148 SMs) stores the dfn slots with EVICT_NORMAL in the "normal" spans of
# its SLOT_L2_CELLS (no reset cell: the after-loop records dynr_en_late_cf_fs at 4096, dynr_os_en_late_cf_w3 at 5120,
# dynr_en_late_cf_sd0 and dynr_en_late_cf at 7168), on the route kinds of SLOT_KINDS alone.
RESET_CELLS = {('sm_103a', 152, 5120): ((128, 'last'), (576, 'split'), (None, 'last')), ('sm_103a', 152, 7168): ((384, 'last'), (512, 'split'), (None, 'last'))}
RESET_SPANS = {('sm_103a', 152, 5120): ((129, 576),), ('sm_103a', 152, 7168): ((385, 512),)}
SLOT_L2_CELLS = {('sm_100a', 148, 4096): ((255, 'evict_last'), (511, 'normal'), (1024, 'evict_last'), (1664, 'normal'), (2047, 'evict_last'), (2048, 'normal'), (2112, 'evict_last'), (2176, 'normal'), (2304, 'evict_last'), (2432, 'normal'), (2496, 'evict_last'), (2688, 'normal'), (2880, 'evict_last'), (2944, 'normal'), (3072, 'evict_last'), (3200, 'normal'), (3520, 'evict_last'), (3712, 'normal'), (5184, 'evict_last'), (5248, 'normal'), (None, 'evict_last')), ('sm_100a', 148, 5120): ((448, 'evict_last'), (576, 'normal'), (None, 'evict_last')), ('sm_100a', 148, 7168): ((576, 'normal'), (960, 'evict_last'), (1024, 'normal'), (None, 'evict_last')), ('sm_103a', 152, 4096): ((384, 'normal'), (448, 'evict_last'), (768, 'normal'), (1023, 'evict_last'), (1152, 'normal'), (None, 'evict_last')), ('sm_103a', 152, 5120): ((576, 'normal'), (None, 'evict_last')), ('sm_103a', 152, 7168): ((192, 'normal'), (256, 'evict_last'), (512, 'normal'), (None, 'evict_last')), ('sm_107a', 212, 4096): ((1024, 'normal'), (None, 'evict_last')), ('sm_107a', 212, 5120): ((1024, 'normal'), (None, 'evict_last')), ('sm_107a', 212, 7168): ((128, 'normal'), (None, 'evict_last'))}  # fmt: skip
SLOT_L2_SPANS = {('sm_100a', 148, 4096): ((256, 511), (1025, 1664), (2048, 2048), (2113, 2176), (2305, 2432), (2497, 2688), (2881, 2944), (3073, 3200), (3521, 3712), (5185, 5248)), ('sm_100a', 148, 5120): ((449, 576),), ('sm_100a', 148, 7168): ((1, 576), (961, 1024)), ('sm_103a', 152, 4096): ((1, 384), (449, 768), (1024, 1152)), ('sm_103a', 152, 5120): ((1, 576),), ('sm_103a', 152, 7168): ((1, 192), (257, 512)), ('sm_107a', 212, 4096): ((1, 1024),), ('sm_107a', 212, 5120): ((1, 1024),), ('sm_107a', 212, 7168): ((1, 128),)}
# The board cells of record of the grid fold's slot drop (BWD_SLAB_SLOT_DROP_OVERRIDES), keyed as DRAW_CELLS: GB300
# (sm_103a with 152 SMs) at 7168 drops the folded dfn slot lines from the L2 after the grid fold ("discard") in the
# token-count spans of SLOT_DROP_SPANS (first, last token count, both included): the record dynr_dl_dxw_sd0 in the "w3"
# spans of the board's dX-store cell outside its "box" spans (from 513 to 544 tokens over the five chunks of
# PARTS_CELLS), dynr_dl_dxw_xrb_xfb_sd0 in its "box" spans and dynr_dl above the "w3" spans; B200 (sm_100a with 148
# SMs) drops them in its slab-fastest fold (dynr_os_dl) at 4096 and 5120, on the route kinds of SLOT_KINDS alone; every
# other token count leaves them ("none").
SLOT_DROP_CELLS = {('sm_100a', 148, 4096): ((3712, 'none'), (5184, 'discard'), (5248, 'none'), (16384, 'discard'), (None, 'none')), ('sm_100a', 148, 5120): ((383, 'none'), (448, 'discard'), (576, 'none'), (16384, 'discard'), (None, 'none')), ('sm_100a', 148, 7168): ((576, 'none'), (640, 'discard'), (704, 'none'), (768, 'discard'), (832, 'none'), (960, 'discard'), (1024, 'none'), (4032, 'discard'), (4096, 'none'), (16384, 'discard'), (None, 'none')), ('sm_103a', 152, 4096): ((1152, 'none'), (1344, 'discard'), (1536, 'none'), (1792, 'discard'), (1920, 'none'), (12288, 'discard'), (None, 'none')), ('sm_103a', 152, 5120): ((1023, 'none'), (10240, 'discard'), (None, 'none')), ('sm_103a', 152, 7168): ((512, 'none'), (16384, 'discard'), (None, 'none')), ('sm_107a', 212, 4096): ((1535, 'none'), (16384, 'discard'), (None, 'none')), ('sm_107a', 212, 5120): ((2047, 'none'), (8192, 'discard'), (None, 'none')), ('sm_107a', 212, 7168): ((1023, 'none'), (12288, 'discard'), (None, 'none'))}  # fmt: skip
SLOT_DROP_SPANS = {('sm_100a', 148, 4096): ((3713, 5184), (5249, 16384)), ('sm_100a', 148, 5120): ((384, 448), (577, 16384)), ('sm_100a', 148, 7168): ((577, 640), (705, 768), (833, 960), (1025, 4032), (4097, 16384)), ('sm_103a', 152, 4096): ((1153, 1344), (1537, 1792), (1921, 12288)), ('sm_103a', 152, 5120): ((1024, 10240),), ('sm_103a', 152, 7168): ((513, 16384),), ('sm_107a', 212, 4096): ((1536, 16384),), ('sm_107a', 212, 5120): ((2048, 8192),), ('sm_107a', 212, 7168): ((1024, 12288),)}
# The route kinds of the boards whose slot cells (SLOT_L2_CELLS, SLOT_DROP_CELLS) apply on some kinds alone
# (BWD_SLAB_SLOT_KINDS): the B200 cells on bwd_finish (bwd_finish_handoff keeps its records); every other board's
# cells apply on every kind.
SLOT_KINDS = {("sm_100a", 148, hidden): ("bwd_finish",) for hidden in HIDDEN_SIZES}
# The board cells of record of the column slab's one-size chunk count (BWD_SLAB_PARTS_OVERRIDES), keyed as DRAW_CELLS:
# GB300 (sm_103a with 152 SMs) at 7168 runs five chunks (560 units) in PARTS_SPANS, where k7_chunks' cost screen gives
# one; None (the screen's count) at every other token count.
PARTS_CELLS = {("sm_103a", 152, 7168): ((512, None), (576, 5), (None, None))}
PARTS_SPANS = {("sm_103a", 152, 7168): ((513, 576, 5),)}
PARTS_EDGES = {("sm_103a", 152, 7168): (512, 513, 576, 577)}
# The band edges of the unit-end, reset, slot-store-hint and slot-drop cells and their outside neighbours (the token
# counts the edge tests read).
UNIT_END_EDGES = {('sm_103a', 152, 5120): (128, 129, 448, 449), ('sm_103a', 152, 7168): (384, 385, 512, 513)}
RESET_EDGES = {('sm_103a', 152, 5120): (128, 129, 576, 577), ('sm_103a', 152, 7168): (384, 385, 512, 513)}
SLOT_L2_EDGES = {('sm_100a', 148, 4096): (255, 256, 511, 512, 1024, 1025, 1664, 1665, 2047, 2048, 2049, 2112, 2113, 2176, 2177, 2304, 2305, 2432, 2433, 2496, 2497, 2688, 2689, 2880, 2881, 2944, 2945, 3072, 3073, 3200, 3201, 3520, 3521, 3712, 3713, 5184, 5185, 5248, 5249), ('sm_100a', 148, 5120): (448, 449, 576, 577), ('sm_100a', 148, 7168): (1, 576, 577, 960, 961, 1024, 1025), ('sm_103a', 152, 4096): (1, 384, 385, 448, 449, 768, 769, 1023, 1024, 1152, 1153), ('sm_103a', 152, 5120): (1, 576, 577), ('sm_103a', 152, 7168): (1, 192, 193, 256, 257, 512, 513), ('sm_107a', 212, 4096): (1, 1024, 1025), ('sm_107a', 212, 5120): (1, 1024, 1025), ('sm_107a', 212, 7168): (1, 128, 129)}
SLOT_DROP_EDGES = {('sm_100a', 148, 4096): (3712, 3713, 5184, 5185, 5248, 5249, 16384, 16385), ('sm_100a', 148, 5120): (383, 384, 448, 449, 576, 577, 16384, 16385), ('sm_100a', 148, 7168): (576, 577, 640, 641, 704, 705, 768, 769, 832, 833, 960, 961, 1024, 1025, 4032, 4033, 4096, 4097, 16384, 16385), ('sm_103a', 152, 4096): (1152, 1153, 1344, 1345, 1536, 1537, 1792, 1793, 1920, 1921, 12288, 12289), ('sm_103a', 152, 5120): (1023, 1024, 10240, 10241), ('sm_103a', 152, 7168): (512, 513, 16384, 16385), ('sm_107a', 212, 4096): (1535, 1536, 16384, 16385), ('sm_107a', 212, 5120): (2047, 2048, 8192, 8193), ('sm_107a', 212, 7168): (1023, 1024, 12288, 12289)}
# The token-count spans (first, last, both included) where the fn split of a backward call is the "_srs" copy of its
# chain (fn_split_bwd_program: where the call's column slab carries "_srs"), keyed as DRAW_CELLS: GB300 runs dep_srs
# at 7168 from 257 to 512 tokens and at 5120 from 449 to 576 (each a "dep" band of its chain cell,
# or no chain cell); every other board, size and token count runs its chain alone.
SPLIT_PAIRS = {('sm_103a', 152, 5120): ((129, 576),), ('sm_103a', 152, 7168): ((385, 512),)}
# The column-slab programs whose every token count of record a later form took over (program -> that form), each
# record still shipped on its route beside the form: the unit-end copy, run as its EVICT_NORMAL form in every
# "stg_first" span (and by name with the slot-store-hint table emptied), the warp-3 dX-store copy, run as its
# slot-drop copy in every "w3" span outside the "box" and "split" spans (and by name with the slot-drop table emptied),
# the per-box X-stage copy, run as its slot-drop copy in every "box" span outside "split" (and by name with the
# slot-drop table emptied), and B200's warp-3 arrival copy at 5120, run as its EVICT_NORMAL form in its whole "w3"
# span on bwd_finish.
KEPT_PROGRAMS = {
    "dynr_dxw_xrb_xfb_ues_srs_sd0": "dynr_en_dxw_xrb_xfb_ues_srs_sd0",
    "dynr_dxw_sd0": "dynr_dl_dxw_sd0",
    "dynr_dxw_xrb_xfb_sd0": "dynr_dl_dxw_xrb_xfb_sd0",
    "dynr_os_late_cf_w3": "dynr_os_en_late_cf_w3",
    "dynr_os_dl": "dynr_os_dl_dxw_xrb_xfb_sd0",
    "dynr_os_late": "dynr_os_en_late_cf_w3_sd0",
    "dynr_os_late_sd0": "dynr_os_en_late_cf_w3_sd0",
    "dynr_sd0": "dynr_dl_dxw_xrb_xfb_sd0",
    "dynr_late_cf_sd0": "dynr_en_late_cf_fs_sd0",
    "dynr_en_late_cf_sd0": "dynr_en_late_cf_fs_sd0",
}
# The board cells of record of the fold's dX-store delay (BWD_SLAB_STORE_DELAY_OVERRIDES), keyed as DRAW_CELLS: B200
# (sm_100a with 148 SMs) at 7168 stores dX without a delay (0 ns: the records dynr_late_cf_sd0 and dynr_sd0) and GB300
# (sm_103a with 152 SMs) at 7168 too (0 ns in the "w3" spans of its dX-store cell: the records dynr_dxw_sd0, its
# slot-drop copy dynr_dl_dxw_sd0, dynr_dxw_xrb_xfb_sd0, its slot-drop copy dynr_dl_dxw_xrb_xfb_sd0,
# dynr_dxw_xrb_xfb_ues_srs_sd0 and its EVICT_NORMAL form dynr_en_dxw_xrb_xfb_ues_srs_sd0; on B200 also the EVICT_NORMAL
# form dynr_en_late_cf_sd0) in the token-count spans of STORE_DELAY_SPANS (first, last
# token count, both included; each span's delay in ns), and with each record's own delay (None) at every other token
# count.
STORE_DELAY_CELLS = {('sm_100a', 148, 4096): ((2047, None), (2048, 0), (2112, None), (2176, 0), (2304, None), (2432, 0), (2496, None), (2688, 0), (2880, None), (2944, 0), (3072, None), (3200, 0), (3520, None), (16384, 0), (None, None)), ('sm_100a', 148, 5120): ((383, None), (448, 0), (576, None), (16384, 0), (None, None)), ('sm_100a', 148, 7168): ((640, 0), (704, None), (768, 0), (832, None), (960, 0), (1024, None), (4032, 0), (4096, None), (16384, 0), (None, None)), ('sm_103a', 152, 4096): ((1152, None), (1344, 0), (1536, None), (1792, 0), (1920, None), (12288, 0), (None, None)), ('sm_103a', 152, 5120): ((128, None), (448, 0), (1023, None), (8192, 0), (None, None)), ('sm_103a', 152, 7168): ((192, 0), (256, None), (16384, 0), (None, None)), ('sm_107a', 212, 4096): ((1024, 0), (1535, None), (16384, 0), (None, None)), ('sm_107a', 212, 5120): ((1024, 0), (2047, None), (8192, 0), (None, None)), ('sm_107a', 212, 7168): ((128, 0), (1023, None), (12288, 0), (None, None))}
STORE_DELAY_SPANS = {('sm_100a', 148, 4096): ((2048, 2048, 0), (2113, 2176, 0), (2305, 2432, 0), (2497, 2688, 0), (2881, 2944, 0), (3073, 3200, 0), (3521, 16384, 0)), ('sm_100a', 148, 5120): ((384, 448, 0), (577, 16384, 0)), ('sm_100a', 148, 7168): ((1, 640, 0), (705, 768, 0), (833, 960, 0), (1025, 4032, 0), (4097, 16384, 0)), ('sm_103a', 152, 4096): ((1153, 1344, 0), (1537, 1792, 0), (1921, 12288, 0)), ('sm_103a', 152, 5120): ((129, 448, 0), (1024, 8192, 0)), ('sm_103a', 152, 7168): ((1, 192, 0), (257, 16384, 0)), ('sm_107a', 212, 4096): ((1, 1024, 0), (1536, 16384, 0)), ('sm_107a', 212, 5120): ((1, 1024, 0), (2048, 8192, 0)), ('sm_107a', 212, 7168): ((1, 128, 0), (1024, 12288, 0))}
# The band edges of the store-delay cells and their outside neighbours (the token counts the edge tests read).
STORE_DELAY_EDGES = {('sm_100a', 148, 4096): (2047, 2048, 2049, 2112, 2113, 2176, 2177, 2304, 2305, 2432, 2433, 2496, 2497, 2688, 2689, 2880, 2881, 2944, 2945, 3072, 3073, 3200, 3201, 3520, 3521, 16384, 16385), ('sm_100a', 148, 5120): (383, 384, 448, 449, 576, 577, 16384, 16385), ('sm_100a', 148, 7168): (1, 640, 641, 704, 705, 768, 769, 832, 833, 960, 961, 1024, 1025, 4032, 4033, 4096, 4097, 16384, 16385), ('sm_103a', 152, 4096): (1152, 1153, 1344, 1345, 1536, 1537, 1792, 1793, 1920, 1921, 12288, 12289), ('sm_103a', 152, 5120): (128, 129, 448, 449, 1023, 1024, 8192, 8193), ('sm_103a', 152, 7168): (1, 192, 193, 256, 257, 16384, 16385), ('sm_107a', 212, 4096): (1, 1024, 1025, 1535, 1536, 16384, 16385), ('sm_107a', 212, 5120): (1, 1024, 1025, 2047, 2048, 8192, 8193), ('sm_107a', 212, 7168): (1, 128, 129, 1023, 1024, 12288, 12289)}
# The token counts the draw-cell tests read: every 64-token tile to 262144 tokens, both ends.
DRAW_SPAN = 262144
SLAB = "cake_mhc_train_bwd_slab_fold__dynr"
LPT = "cake_mhc_train_bwd_slab_fold__lpt"
# The slab-fastest copies of the column slab's two forms (the units drawn slab-fastest; program key ``<form>_os``); the
# two-size names (LPT, LPT_OS) name no record of record but LPT's at 7168 (``lpt__h7168``, B200's two-size cell).
SLAB_OS = "cake_mhc_train_bwd_slab_fold__dynr_os"
LPT_OS = "cake_mhc_train_bwd_slab_fold__lpt_os"
# The reduction forms of dynr / dynr_os (program keys ``dynr_red`` / ``dynr_os_red``; no two-size reduction record).
RED = "cake_mhc_train_bwd_slab_red__dynr"
RED_OS = "cake_mhc_train_bwd_slab_red__dynr_os"
# The column slab's dfn form of record per architecture (``BWD_SLAB_DFN``): "red" (the reduction forms) on sm_107a,
# "fold" elsewhere; a call under torch.use_deterministic_algorithms(True) runs the fold on every architecture.
DFN_FORM = {"sm_100a": "fold", "sm_103a": "fold", "sm_107a": "red"}
DET_DYNR = "cake_mhc_det_train_bwd_slab__dynr"
# The column slab's arguments beyond the deterministic dynr record's (which binds ``dfn_part`` instead), kernel
# parameter -> logical name: the outputs and the parameter rows it folds (``chunks``: the rows of ``param_partial``,
# bound to ``param_rows``), ``accumulate``, the per-chunk ``dfn`` slots, the arrival counts and the row layout.
FOLD_ARGS = {
    "dfn": "dfn",
    "param_partial": "param_partial",
    "dscale": "dscale",
    "dbase": "dbase",
    "chunks": "param_rows",
    "accumulate": "accumulate",
    "dfn_slot": "dfn_slot",
    "slab_cnt": "slab_cnt",
    "prow": "prow",
}
# The fold's arguments after the ticket (dynr) or after the lpt record's p_big / rpc_small, in kernel-parameter order.
FOLD_TAIL = [["buffer", "dfn_slot"], ["buffer", "slab_cnt"], ["parameter", "prow"]]
# The column slab's host-plan values beyond the deterministic plan's: the parameter rows it folds (``prow`` 1: the
# group rows [56, groups] of the ``_trows_dyn`` token owner, 0: the per-CTA rows [G6, 32]; ``param_rows`` their
# count) and the ``dfn`` slots of the workspace (``slot_parts = min(32, ceil(T / 64))``).
FOLD_KEYS = ("prow", "param_rows", "slot_parts")
# The column slab's arrival counts (room for one uint32 per column slab, at most H / 64 = 112: the after-loop folds
# dynr_late_cf (with its copies _fs and _sd0) and dynr_os_late_cf_w3 count each slab on its own word, the grid fold
# uses words 0 and 1, the grid fold without departures (_srs) word 127 alone) and the workspace prefix, zero on first
# use: the ticket region (256 bytes) and the arrival counts (512 bytes).  Every call finds the prefix zero and leaves
# it zero but word 127, which holds the unit count of the latest _srs launch on the buffer until the _srs fn split of
# the next such call stores 0 there; no other program reads the word.
SLAB_CNT_WORDS = 128
ZERO_PREFIX_BYTES = 768
# The column slab's tables of record: the unit order per hidden size and architecture (BWD_SLAB_ORDER: on sm_100a
# "chunk" to 2047 / 5108 tokens at hidden 4096 / 7168 and "slab" above, "slab" at every token count at 5120; on
# sm_103a "chunk" to 13278 / 28825 / 63091 tokens at hidden 4096 / 5120 / 7168 and "slab" above; "chunk" at every size
# on sm_107a, whose board cells hold its slab order) and the two-size calibration at hidden 4096 (BWD_SLAB_LPT: one
# (o_tiles, keep) or None per architecture: None on every one, so every call runs the deterministic one-size chunks of
# k7_chunks and dfn's per-chunk sums are the deterministic column slab's); the board cells of record replace both on
# their board alone (below).
ORDER = {
    4096: {
        "sm_100a": ((2047, "chunk"), (None, "slab")),
        "sm_103a": ((13278, "chunk"), (None, "slab")),
        "sm_107a": ((None, "chunk"),),
    },
    5120: {
        "sm_100a": ((None, "slab"),),
        "sm_103a": ((28825, "chunk"), (None, "slab")),
        "sm_107a": ((None, "chunk"),),
    },
    7168: {
        "sm_100a": ((5108, "chunk"), (None, "slab")),
        "sm_103a": ((63091, "chunk"), (None, "slab")),
        "sm_107a": ((None, "chunk"),),
    },
}
LPT_OF_RECORD = {"sm_100a": None, "sm_103a": None, "sm_107a": None}
# The board cells of record (BWD_SLAB_ORDER_OVERRIDES / BWD_SLAB_LPT_OVERRIDES, keyed (arch, SM count, hidden)): R200
# with 212 SMs at hidden 4096 keeps the chunk order to 1876 tokens, then runs the slab order (no calibration cell: no
# table calibrates the two-size schedule), at 7168 the slab order on 13569..131072 tokens and the chunk order below and
# above, at 5120 the slab order on the 64-token tiles from 8065 up to 262144 tokens whose column-slab chunk count is at
# least 21 (R200_CELL_MIN_P; R200_CELL_KEEP_5120 keeps the chunk order) and the chunk order elsewhere (order cells
# alone: no lpt record of these sizes there); GB300 (sm_103a with 152 SMs) at hidden 7168 has an
# order cell alone (no lpt record of the size there): the chunk order to 33792 tokens, then the slab order on 47 of the
# 48 token-count segments in 33793..63091 whose column-slab chunk count is at least 19 (GB300_CELL_MIN_P; GB300_CELL_TIE
# keeps the chunk order), its last band from 62465 running into the table's slab band from 63092. B200 (sm_100a with 148
# SMs) at hidden 7168 has a two-size cell alone: one geometry (LPT_CELL_GEOMETRY) from 4033 to 4096 tokens (64 tiles at
# every token count of the band), no two-size schedule below and above (its record lpt__h7168; its unit order is the
# table's chunk order there); so has GB300 at hidden 5120 (LPT_CELL_5120, below).
ORDER_OVERRIDES = {
    ("sm_107a", 212, 4096): ((1876, "chunk"), (None, "slab")),
    ("sm_107a", 212, 5120): (
        (9280, "chunk"),
        (9408, "slab"),
        (10880, "chunk"),
        (11136, "slab"),
        (11840, "chunk"),
        (12096, "slab"),
        (12800, "chunk"),
        (12992, "slab"),
        (13312, "chunk"),
        (13440, "slab"),
        (14400, "chunk"),
        (14784, "slab"),
        (15808, "chunk"),
        (16128, "slab"),
        (16640, "chunk"),
        (16704, "slab"),
        (17600, "chunk"),
        (17664, "slab"),
        (18304, "chunk"),
        (18816, "slab"),
        (19968, "chunk"),
        (20416, "slab"),
        (20800, "chunk"),
        (21504, "slab"),
        (21888, "chunk"),
        (22272, "slab"),
        (22464, "chunk"),
        (22848, "slab"),
        (24128, "chunk"),
        (24192, "slab"),
        (24960, "chunk"),
        (25536, "slab"),
        (25792, "chunk"),
        (25984, "slab"),
        (26624, "chunk"),
        (26880, "slab"),
        (27456, "chunk"),
        (28224, "slab"),
        (29120, "chunk"),
        (29696, "slab"),
        (30784, "chunk"),
        (31552, "slab"),
        (31616, "chunk"),
        (32256, "slab"),
        (33280, "chunk"),
        (33600, "slab"),
        (34112, "chunk"),
        (35264, "slab"),
        (35776, "chunk"),
        (36288, "slab"),
        (36608, "chunk"),
        (37120, "slab"),
        (37440, "chunk"),
        (37632, "slab"),
        (38272, "chunk"),
        (38976, "slab"),
        (39936, "chunk"),
        (41664, "slab"),
        (42432, "chunk"),
        (43008, "slab"),
        (44096, "chunk"),
        (44544, "slab"),
        (44928, "chunk"),
        (45696, "slab"),
        (45760, "chunk"),
        (46400, "slab"),
        (46592, "chunk"),
        (47040, "slab"),
        (47424, "chunk"),
        (48384, "slab"),
        (49088, "chunk"),
        (50112, "slab"),
        (50752, "chunk"),
        (51072, "slab"),
        (51584, "chunk"),
        (52416, "slab"),
        (53248, "chunk"),
        (53824, "slab"),
        (54080, "chunk"),
        (55680, "slab"),
        (55744, "chunk"),
        (56448, "slab"),
        (56576, "chunk"),
        (57792, "slab"),
        (58240, "chunk"),
        (59392, "slab"),
        (59904, "chunk"),
        (60480, "slab"),
        (60736, "chunk"),
        (61824, "slab"),
        (62400, "chunk"),
        (63168, "slab"),
        (64064, "chunk"),
        (67200, "slab"),
        (67392, "chunk"),
        (68672, "slab"),
        (69056, "chunk"),
        (70528, "slab"),
        (70720, "chunk"),
        (71232, "slab"),
        (71552, "chunk"),
        (72576, "slab"),
        (73216, "chunk"),
        (77952, "slab"),
        (78208, "chunk"),
        (79808, "slab"),
        (79872, "chunk"),
        (80640, "slab"),
        (80704, "chunk"),
        (81984, "slab"),
        (82368, "chunk"),
        (83520, "slab"),
        (84032, "chunk"),
        (91392, "slab"),
        (91520, "chunk"),
        (92800, "slab"),
        (93184, "chunk"),
        (96768, "slab"),
        (97344, "chunk"),
        (102144, "slab"),
        (102336, "chunk"),
        (103936, "slab"),
        (104000, "chunk"),
        (106176, "slab"),
        (106496, "chunk"),
        (115584, "slab"),
        (115648, "chunk"),
        (116928, "slab"),
        (117312, "chunk"),
        (126336, "slab"),
        (126464, "chunk"),
        (262144, "slab"),
        (None, "chunk"),
    ),
    ("sm_107a", 212, 7168): ((13568, "chunk"), (131072, "slab"), (None, "chunk")),
    ("sm_103a", 152, 7168): (
        (33792, "chunk"),
        (34048, "slab"),
        (35264, "chunk"),
        (35328, "slab"),
        (36096, "chunk"),
        (36480, "slab"),
        (36608, "chunk"),
        (36800, "slab"),
        (37376, "chunk"),
        (37696, "slab"),
        (37888, "chunk"),
        (38016, "slab"),
        (38144, "chunk"),
        (38272, "slab"),
        (38400, "chunk"),
        (38912, "slab"),
        (39424, "chunk"),
        (40128, "slab"),
        (40960, "chunk"),
        (41344, "slab"),
        (41984, "chunk"),
        (42688, "slab"),
        (43008, "chunk"),
        (43200, "slab"),
        (43264, "chunk"),
        (44160, "slab"),
        (44544, "chunk"),
        (44992, "slab"),
        (45312, "chunk"),
        (46208, "slab"),
        (46592, "chunk"),
        (46656, "slab"),
        (46848, "chunk"),
        (47424, "slab"),
        (48128, "chunk"),
        (48640, "slab"),
        (49152, "chunk"),
        (50112, "slab"),
        (50432, "chunk"),
        (51072, "slab"),
        (51200, "chunk"),
        (51584, "slab"),
        (51712, "chunk"),
        (52288, "slab"),
        (52480, "chunk"),
        (53568, "slab"),
        (54016, "chunk"),
        (54720, "slab"),
        (55040, "chunk"),
        (55936, "slab"),
        (56320, "chunk"),
        (57536, "slab"),
        (57600, "chunk"),
        (59584, "slab"),
        (59904, "chunk"),
        (60800, "slab"),
        (61184, "chunk"),
        (62208, "slab"),
        (62464, "chunk"),
        (None, "slab"),
    ),
}
LPT_CELL = ("sm_100a", 148, 7168)
LPT_CELL_GEOMETRY = (7, 768, 5, 128)
# GB300 (sm_103a with 152 SMs) at hidden 5120 has a two-size cell too: (5, 128, 3, 64) from 449 to 512 tokens (8
# tiles: three chunks of 128 tokens, then two of 64) and (3, 192, 3, 192) from 513 to 576 (9 tiles: the one-size chunks
# of k7_chunks there), each the plan of the two-size rule at o_tiles LPT_CELL_5120_O_TILES (_lpt_plan) at every token
# count of its band, no two-size schedule below and above; there the column slab runs lpt_en_srs (the cell's bands are
# "normal" bands of the board's slot-store-hint cell and "split" bands of its reset cell); no plain lpt record of 5120
# ships.
LPT_CELL_5120 = ("sm_103a", 152, 5120)
LPT_CELL_5120_O_TILES = 0.35
LPT_OVERRIDES = {
    LPT_CELL: ((4032, None), (4096, LPT_CELL_GEOMETRY), (None, None)),
    LPT_CELL_5120: ((448, None), (512, (5, 128, 3, 64)), (576, (3, 192, 3, 192)), (None, None)),
}
# The token-count spans of the two-size cells' geometry bands (first, last token count, both included), each span's
# geometry, and the band edges with their outside neighbours (the token counts the edge tests read).
LPT_CELL_SPANS = {LPT_CELL: ((4033, 4096),), LPT_CELL_5120: ((449, 512), (513, 576))}
LPT_CELL_GEOMETRIES = {LPT_CELL: (LPT_CELL_GEOMETRY,), LPT_CELL_5120: ((5, 128, 3, 64), (3, 192, 3, 192))}
LPT_CELL_EDGES = {LPT_CELL: (4032, 4033, 4096, 4097), LPT_CELL_5120: (448, 449, 512, 513, 576, 577)}
# The GB300 order cell and the token counts it changes: BWD_SLAB_ORDER of sm_103a at 7168 runs the chunk order to
# 63091 tokens and the slab order above, so the cell differs from it in its "slab" bands in GB300_CELL_SPAN alone, at
# GB300_CELL_SLAB_T token counts, each with a column-slab chunk count (k7_chunks at 152 SMs and hidden 7168) of at
# least GB300_CELL_MIN_P: the chunk counts at which the slab order was measured faster there.
GB300_CELL = ("sm_103a", 152, 7168)
GB300_CELL_SPAN = (33793, 63091)
GB300_CELL_SLAB_T = 18355
GB300_CELL_MIN_P = 19
# The one segment of chunk count 19 in GB300_CELL_SPAN that keeps the chunk order (it read a tie on the second node).
GB300_CELL_TIE = (34817, 35264)
# The R200 order cells at 5120 and 7168 (sm_107a with 212 SMs; BWD_SLAB_ORDER of sm_107a names "chunk" at every token
# count of these sizes): at 7168 the chunk order to R200_CELL_EDGE_7168 tokens, the slab order to R200_CELL_SPAN_7168
# and the chunk order above; at 5120 the slab order exactly on the token counts up to R200_CELL_SPAN_5120 whose
# column-slab chunk count (k7_chunks at 212 SMs and hidden 5120) is at least R200_CELL_MIN_P but those of
# R200_CELL_KEEP_5120, one band per run of 64-token tiles of one order, and the chunk order above. R200_CELL_SLAB_BOTH
# is a token count in a "slab" band of both cells.
R200_CELL_5120 = ("sm_107a", 212, 5120)
R200_CELL_7168 = ("sm_107a", 212, 7168)
R200_CELL_EDGE_7168 = 13568
R200_CELL_SPAN_7168 = 131072
R200_CELL_SPAN_5120 = 262144
R200_CELL_MIN_P = 21
# The first run of 64-token tiles of chunk count R200_CELL_MIN_P at 5120, which keeps the chunk order (the slab order
# read slower there on one of the two node classes measured).
R200_CELL_KEEP_5120 = (8001, 8064)
R200_CELL_SLAB_BOTH = 40960
# The boards the column slab's board cells are checked on: the boards of record (the deterministic package's
# RULES_BOARDS, shared with it: 208 and 216 SMs on sm_107a; GB300, the board of the order cell at 7168, is one) and
# R200 with 212 SMs, the board of the cells of record at every hidden size.
SLAB_BOARDS = (*det.RULES_BOARDS, ("sm_107a", 212))
# Both sides of every band edge of the board cells of record, and of the table band the GB300 cell runs into.
OVERRIDE_EDGES = tuple(
    sorted(
        {
            t + side
            for cells in (ORDER_OVERRIDES, LPT_OVERRIDES)
            for cell in cells.values()
            for t, _value in cell
            if t is not None
            for side in (0, 1)
        }
        | {GB300_CELL_SPAN[1], GB300_CELL_SPAN[1] + 1}
    )
)
# The lpt record's chunk scalars (cake_jit.slab_plan), in kernel-parameter order (P, rpc, p_big, rpc_small).
LPT_HOST_KEYS = (
    "lpt_parts",
    "lpt_rows_per_chunk",
    "lpt_big_parts",
    "lpt_small_rows_per_chunk",
)
# Token counts the two-size rule is checked at beside those of record: the first and the last token of every 37th
# 64-token tile from the first (tiles 1, 38, ..., 1000: up to 64000 tokens).
LPT_SWEEP = tuple(
    sorted({t for k in range(1, 1025, 37) for t in (64 * k - 63, 64 * k)})
)
# The kernel test's screen calibration (o_tiles, keep), the working value the rule is exercised at on every board.
LPT_SCREEN = (1.0, 0.99)
# The 19 benchmark token counts of the former BWD_SLAB_LPT calibration, and per board the geometries the tables of
# record pick there: none (every one keeps the one-size form: dynr, or dynr_os where the board's unit-order band is
# "slab"). LPT_FORMER_FIRES: the geometries the screen picks there under the former calibrations (sm_100a (0.5, 0.99),
# sm_103a (0.5, 0.98); on sm_107a with 212 SMs (0.5, 0.985), the band of the board's former cell over 1877..33600):
# the rule itself is unchanged, only no table of record calibrates it.
BENCH_T = (1024, 1536, 2048, 2304, 2560, 3072, 3584, 4096, 8192, 14928, 15288, 15566, 15590, 16114, 16132, 16164,
           16263, 32768, 65536)  # fmt: skip
LPT_FIRES = (("sm_100a", 148, {}), ("sm_103a", 152, {}), ("sm_107a", 212, {}))
LPT_FORMER_FIRES = (
    ("sm_100a", 148, (0.5, 0.99), {14928: (12, 1536, 9, 384), 15566: (12, 1600, 9, 448), 16114: (12, 1664, 9, 384)}),
    ("sm_103a", 152, (0.5, 0.98), {14928: (8, 2112, 7, 192), 15288: (10, 2048, 7, 320), 16263: (8, 2304, 7, 192)}),
    ("sm_107a", 212, (0.5, 0.985), {15566: (18, 1152, 13, 128), 16263: (17, 1216, 13, 128),
                                    32768: (14, 2496, 13, 320)}),
)  # fmt: skip
# At hidden 5120 and 7168, the token counts the two-size rule of the size is pinned at (the benchmark token counts and
# 24576), and per board and size the geometries the tables of record (BWD_SLAB_LPT_HIDDEN, and the board's two-size
# cell) pick there: none, but the geometry of B200's cell at 7168 at 4096 tokens (GB300's cell at 5120 holds none of
# these token counts).
# LPT_SCREEN_FIRES_HIDDEN: on B200 the geometries the kernel test's screen (1.0, 0.99) picks at token counts where the
# former calibrations of these sizes fired (H 5120 (1.0, 0.99), H 7168 (1.0, 0.98)).
LPT_HIDDEN_T = tuple(sorted({*BENCH_T, 24576}))
LPT_FIRES_HIDDEN = tuple(
    (arch, sm, hidden, {4096: LPT_CELL_GEOMETRY} if (arch, sm, hidden) == LPT_CELL else {})
    for arch, sm in det.RULES_BOARDS
    for hidden in NEW_HIDDEN_SIZES
)
LPT_SCREEN_FIRES_HIDDEN = (
    ("sm_100a", 148, 5120, {15566: (13, 1408, 11, 64), 16263: (13, 1472, 11, 64), 32768: (13, 2816, 11, 896)}),
    ("sm_100a", 148, 7168, {2048: (7, 384, 5, 64), 15288: (10, 1664, 9, 320), 24576: (11, 2560, 9, 768)}),
)  # fmt: skip
# The deterministic programs this package does not copy: the column slab and the final reduction (the backward fn
# splits, whose libraries the forward does not share, have no copy either).
DROPPED = (DET_PREFIX + "bwd_slab__", DET_PREFIX + "bwd_reduce__")
DROPPED_ROLES = ("bwd_slab", "bwd_reduce")
# The deterministic activation-checkpoint carry, which this package does not copy either (its checkpointed backward
# keeps its atomic fn split): the role of the dual-layout fn split the carry launches, and the carry's table and rules.
CARRY_ROLES = ("fn_split_carry",)
CARRY_RULES = ("FN_SPLIT_CARRY", "fn_split_carry", "carried_modules")
# The deterministic group-row forms, which this package copies (its column slab folds the group rows where the token
# owner writes them): the token-owner records whose program ends in GROUP_ROWS (the reduction's "_trows" forms go with
# the dropped reduction), the per-size table and rule that select them (BWD_ROW_BANDS, bwd_group_rows), the constants
# of the group-row parameter region and the host-plan keys of that region.
GROUP_ROWS = "_trows_dyn"
DET_GROUP_ROWS = frozenset(
    name
    for name, record in det.MODULES.items()
    if (record["select_rule"] or {}).get("program", "").endswith(GROUP_ROWS)
)
GROUP_ROW_RULES = ("BWD_ROW_BANDS", "bwd_group_rows", "PARAM_ROW_COLS", "TOKEN_GROUP")
GROUP_ROW_KEYS = ("groups", "group_rows", "param_dim0", "param_dim1")
# Sinkhorn counts other than the count of record: the token-owner pass runs its run-time-count record.
RUN_TIME_ITERS = (1, 7, 64)
T_VALUES = tuple(T for T in det.RULES_T_VALUES if T > 0)
# The deterministic records, routes and record scalars of this package's (architecture, hidden size) pairs
# (ND_HIDDEN_SIZES): a record keeps the architectures that export its hidden size here (every architecture exports
# every size, so every deterministic record keeps all its architectures).
DET_MODULES = {
    name: {
        **record,
        "arches": [
            arch
            for arch in record["arches"]
            if record["hidden"] in ND_HIDDEN_SIZES.get(arch, ())
        ],
    }
    for name, record in det.MODULES.items()
    if any(
        record["hidden"] in ND_HIDDEN_SIZES.get(arch, ()) for arch in record["arches"]
    )
}
DET_ROUTES = {
    arch: {
        key: route
        for key, route in routes.items()
        if key
        in {
            det.route_key(hidden, kind)
            for hidden in ND_HIDDEN_SIZES.get(arch, ())
            for kind in det.KINDS
        }
        | {
            det.route_key(hidden, kind)
            for hidden in det.handoff_hidden_sizes(arch)
            if hidden in ND_HIDDEN_SIZES.get(arch, ())
            for kind in det.HANDOFF_KINDS
        }
    }
    for arch, routes in det.ROUTES.items()
}
DET_RECORD_SCALARS = {
    name: scalars for name, scalars in det.RECORD_SCALARS.items() if name in DET_MODULES
}
# The public entry points (every compute and workspace entry point, the autograd prepare / finish included).
ENTRIES = (
    "cake_mhc_nondet_train_forward_prepare",
    "cake_mhc_nondet_train_forward_stats",
    "cake_mhc_nondet_train_forward_finish",
    "cake_mhc_nondet_train_backward_prepare",
    "cake_mhc_nondet_train_backward_finish",
    "cake_mhc_nondet_train_prepare",
    "cake_mhc_nondet_train_finish",
    "cake_mhc_nondet_train_forward_workspace_bytes",
    "cake_mhc_nondet_train_backward_workspace_bytes",
    "cake_mhc_nondet_train_forward_workspace",
    "cake_mhc_nondet_train_backward_workspace",
    # the pre handoff and the standalone collapse (hidden 5120)
    "cake_mhc_nondet_train_handoff_forward_prepare",
    "cake_mhc_nondet_train_handoff_backward_finish",
    "cake_mhc_nondet_train_handoff_prepare",
    "cake_mhc_nondet_train_collapse_forward",
    "cake_mhc_nondet_train_collapse_backward",
    "cake_mhc_nondet_train_collapse",
)
# The other public functions.
HELPERS = (
    "is_cake_mhc_nondet_train_supported",
    "is_cake_mhc_nondet_train_handoff_supported",
    "cake_mhc_nondet_train_reset_workspace",
    "cake_mhc_nondet_train_route_key",
    "cake_mhc_nondet_train_route_modules",
)
# The top-level module of the mode (read as source: the suite imports nothing but its package) and its entry points.
FACADE = "cake_pplx/cake_mhc_nondet_train.py"
FACADE_ENTRIES = ("is_cake_mhc_nondet_train_supported", "is_cake_mhc_nondet_train_handoff_supported", *ENTRIES)
# The prefixes of the public entry points of the two modes (the same verbs follow).
NONDET_API, DET_API = "cake_mhc_nondet_train", "cake_mhc_det_train"
# PyTorch's wording of the alert of a non-deterministic operation (no call of this package raises it).
_ALERT = "does not have a deterministic implementation"
# The interpreter's refusal of a ``deterministic`` keyword: no entry point has that parameter.
_NO_MODE_KEYWORD = "unexpected keyword argument 'deterministic'"
# The ``TypeError`` of ``cake_mhc_nondet_train_finish`` for a handle its prepare did not make.
_HANDLE_REFUSAL = (
    "handle must be the handle returned by cake_mhc_nondet_train_prepare (a cake_mhc_det_train_prepare "
    "handle goes to cake_pplx.cake_mhc_det_train.cake_mhc_det_train_finish)"
)


def _mode_tokens(name: str) -> set[str]:
    """The mode words of ``name``: ``det`` / ``nondet`` as ``_``-separated tokens of a snake_case name, ``Det`` /
    ``Nondet`` as words of a CamelCase one (a substring test would read ``nondet`` as ``det`` too)."""
    if name[:1].isupper():
        return {word.lower() for word in re.findall(r"(Nondet|Det)(?=[A-Z]|$)", name)}
    return set(re.findall(r"(?:^|_)(det|nondet)(?=_|$)", name))


def _shape(parameters) -> list:
    """Name, kind and default of each parameter."""
    return [(p.name, p.kind, p.default) for p in parameters]


def _renamed(value):
    """``value`` with the deterministic prefix of every string replaced by this package's (types kept)."""
    if isinstance(value, str):
        return value.replace(DET_PREFIX, ND_PREFIX)
    if isinstance(value, dict):
        return {_renamed(k): _renamed(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_renamed(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_renamed(v) for v in value)
    return value


def _strings(value):
    """Every string inside ``value`` (keys included)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            yield from _strings(v)


def _dropped(name: str) -> bool:
    return name.startswith(DROPPED)


def _suffix(hidden: int) -> str:
    """The library suffix of a hidden size: none at 4096, ``__h<H>`` at the other sizes (the deterministic
    convention)."""
    return "" if hidden == HIDDEN else f"__h{hidden}"


def _atomic_split(arch: str, hidden: int = HIDDEN) -> str:
    """The atomic fn split of ``arch`` at ``hidden``: the form of the deterministic backward split
    (``fn_split_program(arch, 1, hidden)``), launched as the token-owner pass's programmatic dependent (``_dep``; on
    the (architecture, hidden size) pairs of ``SPLIT_CHAIN`` its ``_dep1`` form, whose last CTA alone waits)."""
    return (
        f"{ND_PREFIX}fn_split_atomic__{det.fn_split_program(arch, 1, hidden)}_"
        + SPLIT_CHAIN.get((arch, hidden), "dep")
        + _suffix(hidden)
    )


def _atomic_splits(arch: str, hidden: int = HIDDEN) -> list[str]:
    """The atomic fn splits on the ``bwd_finish`` route of ``arch`` at ``hidden``, in route order:
    :func:`_atomic_split`, then its ``_dep1`` copy where the pair is one of :data:`SPLIT_BOTH`."""
    split = _atomic_split(arch, hidden)
    if (arch, hidden) not in SPLIT_BOTH:
        return [split]
    return [split, split.replace("_dep" + _suffix(hidden), "_dep1" + _suffix(hidden))]


def _chain_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The chain bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call time: the
    cell of ``FN_SPLIT_CHAIN_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"dep"`` everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.FN_SPLIT_CHAIN_OVERRIDES:
        return nd.FN_SPLIT_CHAIN_OVERRIDES[key]
    return ((None, "dep"),)


def _srs_split(arch: str, hidden: int = HIDDEN) -> str | None:
    """The ``_srs`` copy of the ``"dep"`` fn split on the ``bwd_finish`` route of ``arch`` at ``hidden`` (program key
    ``dep_srs``), or ``None`` where the pair is not one of :data:`SPLIT_SRS`."""
    return SPLIT_DEP_SRS + _suffix(hidden) if (arch, hidden) in SPLIT_SRS else None


def _route_splits(arch: str, hidden: int = HIDDEN) -> list[str]:
    """The fn splits on the ``bwd_finish`` route of ``arch`` at ``hidden`` (and on its handoff twin), in route order:
    :func:`_atomic_split`, its ``_srs`` copy where the pair is one of :data:`SPLIT_SRS`, then its ``_dep1`` copy where
    the pair is one of :data:`SPLIT_BOTH`."""
    splits = _atomic_splits(arch, hidden)
    srs = _srs_split(arch, hidden)
    return splits[:1] + ([srs] if srs else []) + splits[1:]


def _split_at(
    T: int,
    sm: int | None,
    arch: str,
    hidden: int = HIDDEN,
    deterministic_algorithms: bool = False,
    kind: str = "bwd_finish",
) -> str:
    """The atomic fn split the ``bwd_finish`` selection holds at ``T``: the ``_dep1`` copy where the pair ships both
    chains and the board's chain band of ``T`` (:func:`_chain_cell`) is ``"dep1"``, else :func:`_atomic_split`; its
    ``_srs`` name (``<chain>_srs``) where the call's column slab (:func:`_program_at` at the same mode and route kind)
    carries ``_srs``."""
    splits = _atomic_splits(arch, hidden)
    split = splits[0]
    if len(splits) == 2 and _band_at(T, _chain_cell(arch, sm, hidden)) == "dep1":
        split = splits[1]
    if sm is not None and "_srs" in _program_at(T, sm, arch, hidden, deterministic_algorithms, kind):
        stem = split.removesuffix(_suffix(hidden))
        return f"{stem}_srs{_suffix(hidden)}"
    return split


def _draw_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The draw bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call time: the
    cell of ``BWD_SLAB_DRAW_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"ahead"`` everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_DRAW_OVERRIDES:
        return nd.BWD_SLAB_DRAW_OVERRIDES[key]
    return ((None, "ahead"),)


def _fold_at_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The fold-placement bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call
    time: the cell of ``BWD_SLAB_FOLD_AT_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"grid"``
    everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_FOLD_AT_OVERRIDES:
        return nd.BWD_SLAB_FOLD_AT_OVERRIDES[key]
    return ((None, "grid"),)


def _fold_at_want(key: tuple, T: int) -> str:
    """The fold placement of the cell ``key`` at ``T`` by :data:`FOLD_AT_SPANS`: ``"cta_end"`` inside a span,
    ``"grid"`` everywhere else (and on every board without a cell)."""
    return "cta_end" if any(lo <= T <= hi for lo, hi in FOLD_AT_SPANS.get(key, ())) else "grid"


def _arrival_cell(
    arch: str, sm: int | None, hidden: int = HIDDEN, kind: str = "bwd_finish"
) -> tuple:
    """The arrival bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` on the route kind
    ``kind`` reads at call time: the cell of ``BWD_SLAB_ARRIVAL_OVERRIDES`` under the exact key ``(arch, sm, hidden)``
    on a kind of ``BWD_SLAB_ARRIVAL_KINDS``, else ``"epi"`` everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_ARRIVAL_OVERRIDES and kind in nd.BWD_SLAB_ARRIVAL_KINDS:
        return nd.BWD_SLAB_ARRIVAL_OVERRIDES[key]
    return ((None, "epi"),)


def _arrival_want(key: tuple, T: int, kind: str = "bwd_finish") -> str:
    """The arrival of the cell ``key`` at ``T`` on the route kind ``kind`` by :data:`ARRIVAL_SPANS`: ``"w3"`` inside a
    span on a kind of :data:`ARRIVAL_KINDS`, ``"epi"`` everywhere else (and on every board without a cell)."""
    inside = any(lo <= T <= hi for lo, hi in ARRIVAL_SPANS.get(key, ()))
    return "w3" if inside and kind in ARRIVAL_KINDS else "epi"


def _first_unit_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The first-unit bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call
    time: the cell of ``BWD_SLAB_FIRST_UNIT_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"ticket"``
    everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_FIRST_UNIT_OVERRIDES:
        return nd.BWD_SLAB_FIRST_UNIT_OVERRIDES[key]
    return ((None, "ticket"),)


def _first_unit_want(key: tuple, T: int) -> str:
    """The first unit of the cell ``key`` at ``T`` by :data:`FIRST_UNIT_SPANS`: ``"static"`` inside a span,
    ``"ticket"`` everywhere else (and on every board without a cell)."""
    return "static" if any(lo <= T <= hi for lo, hi in FIRST_UNIT_SPANS.get(key, ())) else "ticket"


def _dx_store_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The dX-store bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call time:
    the cell of ``BWD_SLAB_DX_STORE_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"epi"``
    everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_DX_STORE_OVERRIDES:
        return nd.BWD_SLAB_DX_STORE_OVERRIDES[key]
    return ((None, "epi"),)


def _dx_store_want(key: tuple, T: int) -> str:
    """The dX store of the cell ``key`` at ``T`` by :data:`DX_STORE_SPANS`: ``"w3"`` inside a span, ``"epi"``
    everywhere else (and on every board without a cell)."""
    return "w3" if any(lo <= T <= hi for lo, hi in DX_STORE_SPANS.get(key, ())) else "epi"


def _x_stage_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The X-stage bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call time:
    the cell of ``BWD_SLAB_X_STAGE_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"tile"``
    everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_X_STAGE_OVERRIDES:
        return nd.BWD_SLAB_X_STAGE_OVERRIDES[key]
    return ((None, "tile"),)


def _x_stage_want(key: tuple, T: int) -> str:
    """The X stage of the cell ``key`` at ``T`` by :data:`X_STAGE_SPANS`: ``"box"`` inside a span, ``"tile"``
    everywhere else (and on every board without a cell)."""
    return "box" if any(lo <= T <= hi for lo, hi in X_STAGE_SPANS.get(key, ())) else "tile"


def _unit_end_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The unit-end bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call
    time: the cell of ``BWD_SLAB_UNIT_END_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"overlap"``
    everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_UNIT_END_OVERRIDES:
        return nd.BWD_SLAB_UNIT_END_OVERRIDES[key]
    return ((None, "overlap"),)


def _unit_end_want(key: tuple, T: int) -> str:
    """The unit end of the cell ``key`` at ``T`` by :data:`UNIT_END_SPANS`: ``"stg_first"`` inside a span,
    ``"overlap"`` everywhere else (and on every board without a cell)."""
    return "stg_first" if any(lo <= T <= hi for lo, hi in UNIT_END_SPANS.get(key, ())) else "overlap"


def _reset_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The count-reset bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call
    time: the cell of ``BWD_SLAB_RESET_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``"last"``
    everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_RESET_OVERRIDES:
        return nd.BWD_SLAB_RESET_OVERRIDES[key]
    return ((None, "last"),)


def _reset_want(key: tuple, T: int) -> str:
    """The count reset of the cell ``key`` at ``T`` by :data:`RESET_SPANS`: ``"split"`` inside a span, ``"last"``
    everywhere else (and on every board without a cell)."""
    return "split" if any(lo <= T <= hi for lo, hi in RESET_SPANS.get(key, ())) else "last"


def _slot_kind(key: tuple, kind: str) -> bool:
    """Whether the slot cells of the board ``key`` apply on the route kind ``kind`` at call time: the kinds of its
    ``BWD_SLAB_SLOT_KINDS`` entry, every kind where it has none."""
    return kind in nd.BWD_SLAB_SLOT_KINDS.get(key, (kind,))


def _slot_l2_cell(arch: str, sm: int | None, hidden: int = HIDDEN, kind: str = "bwd_finish") -> tuple:
    """The slot-store-hint bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` on the route
    kind ``kind`` reads at call time: the cell of ``BWD_SLAB_SLOT_L2_OVERRIDES`` under the exact key ``(arch, sm,
    hidden)`` on a kind it applies on (:func:`_slot_kind`), else ``"evict_last"`` everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_SLOT_L2_OVERRIDES and _slot_kind(key, kind):
        return nd.BWD_SLAB_SLOT_L2_OVERRIDES[key]
    return ((None, "evict_last"),)


def _slot_l2_want(key: tuple, T: int, kind: str = "bwd_finish") -> str:
    """The slot-store hint of the cell ``key`` at ``T`` on the route kind ``kind`` by :data:`SLOT_L2_SPANS`:
    ``"normal"`` inside a span on a kind of the board's :data:`SLOT_KINDS` entry (every kind without one),
    ``"evict_last"`` everywhere else (and on every board without a cell)."""
    inside = any(lo <= T <= hi for lo, hi in SLOT_L2_SPANS.get(key, ()))
    return "normal" if inside and kind in SLOT_KINDS.get(key, (kind,)) else "evict_last"


def _slot_drop_cell(arch: str, sm: int | None, hidden: int = HIDDEN, kind: str = "bwd_finish") -> tuple:
    """The slot-drop bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` on the route kind
    ``kind`` reads at call time: the cell of ``BWD_SLAB_SLOT_DROP_OVERRIDES`` under the exact key ``(arch, sm,
    hidden)`` on a kind it applies on (:func:`_slot_kind`), else ``"none"`` everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_SLOT_DROP_OVERRIDES and _slot_kind(key, kind):
        return nd.BWD_SLAB_SLOT_DROP_OVERRIDES[key]
    return ((None, "none"),)


def _slot_drop_want(key: tuple, T: int, kind: str = "bwd_finish") -> str:
    """The slot drop of the cell ``key`` at ``T`` on the route kind ``kind`` by :data:`SLOT_DROP_SPANS`: ``"discard"``
    inside a span on a kind of the board's :data:`SLOT_KINDS` entry (every kind without one), ``"none"`` everywhere
    else (and on every board without a cell)."""
    inside = any(lo <= T <= hi for lo, hi in SLOT_DROP_SPANS.get(key, ()))
    return "discard" if inside and kind in SLOT_KINDS.get(key, (kind,)) else "none"


def _parts_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The part-count bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call
    time: the cell of ``BWD_SLAB_PARTS_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``None`` (the cost
    screen's count) everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_PARTS_OVERRIDES:
        return nd.BWD_SLAB_PARTS_OVERRIDES[key]
    return ((None, None),)


def _parts_want(key: tuple, T: int) -> int | None:
    """The part count of the cell ``key`` at ``T`` by :data:`PARTS_SPANS`: the span's count inside a span, ``None``
    everywhere else (and on every board without a cell)."""
    return next((parts for lo, hi, parts in PARTS_SPANS.get(key, ()) if lo <= T <= hi), None)


def _chunks_at(T: int, sm: int, arch: str, hidden: int = HIDDEN) -> tuple:
    """The column slab's launched one-size chunks ``(P, units, grid, rows_per_chunk)`` at ``T`` on the board: the
    part count of its parts band (:func:`_parts_cell`) where that names one, else the deterministic chunks of
    ``det.k7_chunks``."""
    parts = _band_at(T, _parts_cell(arch, sm, hidden))
    if parts is None:
        return det.k7_chunks(T, sm, hidden=hidden)
    tiles, units = -(-T // 64), (4 * hidden // 256) * parts
    return parts, units, min(sm, units), 64 * (-(-tiles // parts))


def _store_delay_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The dX-store delay bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call
    time: the cell of ``BWD_SLAB_STORE_DELAY_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else ``None`` (each
    record's own delay) everywhere."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_STORE_DELAY_OVERRIDES:
        return nd.BWD_SLAB_STORE_DELAY_OVERRIDES[key]
    return ((None, None),)


def _store_delay_want(key: tuple, T: int) -> int | None:
    """The dX-store delay of the cell ``key`` at ``T`` by :data:`STORE_DELAY_SPANS`: the span's delay in ns inside a
    span, ``None`` everywhere else (and on every board without a cell)."""
    return next((ns for lo, hi, ns in STORE_DELAY_SPANS.get(key, ()) if lo <= T <= hi), None)


def _lpt_cell_want(key: tuple, T: int) -> tuple | None:
    """The geometry of the two-size cell ``key`` at ``T`` by :data:`LPT_CELL_SPANS`: the span's geometry of
    :data:`LPT_CELL_GEOMETRIES` inside a span, ``None`` everywhere else (and on every board without a cell)."""
    spans = zip(LPT_CELL_SPANS.get(key, ()), LPT_CELL_GEOMETRIES.get(key, ()), strict=True)
    return next((geometry for (lo, hi), geometry in spans if lo <= T <= hi), None)


def _dxw_want(key: tuple, T: int) -> str:
    """The warp-3 dX-store program of the cell ``key`` at ``T`` (inside a ``"w3"`` span of :data:`DX_STORE_SPANS`, 0
    ns) by the spans of record: ``dynr`` with ``_en`` in a ``"normal"`` span, ``_dl`` in a ``"discard"`` span,
    ``_dxw``, ``_xrb_xfb`` in a ``"box"`` span, ``_ues`` in a ``"stg_first"`` span, ``_srs`` in a ``"split"`` span and
    ``_sd0``."""
    return (
        "dynr"
        + ("_en" if _slot_l2_want(key, T) == "normal" else "")
        + ("_dl" if _slot_drop_want(key, T) == "discard" else "")
        + "_dxw"
        + ("_xrb_xfb" if _x_stage_want(key, T) == "box" else "")
        + ("_ues" if _unit_end_want(key, T) == "stg_first" else "")
        + ("_srs" if _reset_want(key, T) == "split" else "")
        + "_sd0"
    )


def _slab(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr`` record of ``hidden``."""
    return SLAB + _suffix(hidden)


def _slab_late(hidden: int = HIDDEN) -> str:
    """The column slab's late-draw ``dynr_late`` record of ``hidden``."""
    return SLAB_LATE + _suffix(hidden)


def _slab_late_cf(hidden: int = HIDDEN) -> str:
    """The column slab's after-loop ``dynr_late_cf`` record of ``hidden``."""
    return SLAB_LATE_CF + _suffix(hidden)


def _slab_os_late(hidden: int = HIDDEN) -> str:
    """The column slab's slab-fastest late-draw ``dynr_os_late`` record of ``hidden``."""
    return SLAB_OS_LATE + _suffix(hidden)


def _slab_os_late_cf_w3(hidden: int = HIDDEN) -> str:
    """The column slab's warp-3 arrival ``dynr_os_late_cf_w3`` record of ``hidden``."""
    return SLAB_OS_LATE_CF_W3 + _suffix(hidden)


def _slab_late_cf_fs(hidden: int = HIDDEN) -> str:
    """The column slab's static-first-unit ``dynr_late_cf_fs`` record of ``hidden``."""
    return SLAB_LATE_CF_FS + _suffix(hidden)


def _slab_sd0(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_sd0`` record (``dynr`` without the dX-store delay) of ``hidden``."""
    return SLAB_SD0 + _suffix(hidden)


def _slab_late_cf_sd0(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_late_cf_sd0`` record (``dynr_late_cf`` without the dX-store delay) of ``hidden``."""
    return SLAB_LATE_CF_SD0 + _suffix(hidden)


def _slab_dxw_sd0(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_dxw_sd0`` record (``dynr`` with the warp-3 dX store, without the dX-store delay) of
    ``hidden``."""
    return SLAB_DXW_SD0 + _suffix(hidden)


def _slab_dxw_xrb_xfb_sd0(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_dxw_xrb_xfb_sd0`` record (``dynr_dxw_sd0`` with the per-box X stage) of ``hidden``."""
    return SLAB_DXW_XRB_XFB_SD0 + _suffix(hidden)


def _slab_dxw_xrb_xfb_ues_srs_sd0(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_dxw_xrb_xfb_ues_srs_sd0`` record (``dynr_dxw_xrb_xfb_sd0`` with the ordered unit end
    and the unit count on arrival-count word 127) of ``hidden``."""
    return SLAB_DXW_XRB_XFB_UES_SRS_SD0 + _suffix(hidden)


def _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` record (``dynr_dxw_xrb_xfb_ues_srs_sd0`` with the dfn slot
    stores hinted EVICT_NORMAL) of ``hidden``."""
    return SLAB_EN_DXW_XRB_XFB_UES_SRS_SD0 + _suffix(hidden)


def _slab_en_late_srs(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_en_late_srs`` record (``dynr_late`` with the EVICT_NORMAL slot stores and the unit
    count on arrival-count word 127) of ``hidden``."""
    return SLAB_EN_LATE_SRS + _suffix(hidden)


def _slab_dl_dxw_sd0(hidden: int = HIDDEN) -> str:
    """The column slab's ``dynr_dl_dxw_sd0`` record (``dynr_dxw_sd0`` with the folded slot lines dropped from the L2)
    of ``hidden``."""
    return SLAB_DL_DXW_SD0 + _suffix(hidden)


def _lpt(hidden: int = HIDDEN) -> str:
    """The column slab's two-size ``lpt`` record of ``hidden``."""
    return LPT + _suffix(hidden)


def _lpt_en_srs(hidden: int = HIDDEN) -> str:
    """The column slab's ``lpt_en_srs`` record (``lpt`` with the EVICT_NORMAL slot stores and the unit count on
    arrival-count word 127) of ``hidden``."""
    return LPT_EN_SRS + _suffix(hidden)


def _slab_os(hidden: int = HIDDEN) -> str:
    """The column slab's slab-fastest ``dynr_os`` record of ``hidden``."""
    return SLAB_OS + _suffix(hidden)


def _red(hidden: int = HIDDEN) -> str:
    """The column slab's reduction form ``dynr_red`` of ``hidden``."""
    return RED + _suffix(hidden)


def _red_os(hidden: int = HIDDEN) -> str:
    """The column slab's slab-fastest reduction form ``dynr_os_red`` of ``hidden``."""
    return RED_OS + _suffix(hidden)


def _lpt_os(hidden: int = HIDDEN) -> str:
    """The column slab's slab-fastest two-size ``lpt_os`` record of ``hidden``."""
    return LPT_OS + _suffix(hidden)


def _slabs(arch: str, hidden: int = HIDDEN, kind: str = "bwd_finish") -> list[str]:
    """The column slab's records on the ``kind`` route of ``arch`` at ``hidden`` (``bwd_finish``, or its handoff twin
    ``bwd_finish_handoff``, which holds no warp-3 arrival copy: :data:`ARRIVAL_KINDS`), in route order: ``dynr``,
    ``dynr_dl``, ``dynr_sd0``, ``dynr_dxw_sd0``, ``dynr_dl_dxw_sd0``, ``dynr_dxw_xrb_xfb_sd0``,
    ``dynr_dl_dxw_xrb_xfb_sd0``, ``dynr_dxw_xrb_xfb_ues_srs_sd0``, ``dynr_en_dxw_xrb_xfb_ues_srs_sd0``, ``dynr_late``,
    ``dynr_en_late_srs``, ``dynr_late_cf``, ``dynr_en_late_cf``, ``dynr_late_cf_sd0``, ``dynr_en_late_cf_sd0``,
    ``dynr_late_cf_fs``, ``dynr_en_late_cf_fs``, ``dynr_red``, ``lpt``, ``lpt_en_srs``, ``dynr_os``, ``dynr_os_dl``,
    ``dynr_os_late_cf_w3``, ``dynr_os_en_late_cf_w3``, ``dynr_os_late``, ``dynr_os_red``, ``lpt_os``, each where the
    architecture
    has the record of the size (a size's ``_os`` record exists only where some architecture's ``BWD_SLAB_ORDER`` of
    the size has a ``"slab"`` band; a reduction form only where the architecture's ``dfn`` form of record is
    ``"red"``; a late-draw copy only where a draw cell routes it, its after-loop copy only where a fold-at cell routes
    it, the warp-3 arrival copy only where an arrival cell routes it, the copies without the dX-store delay only where
    a store-delay cell routes them, the warp-3 dX-store copy only where a dX-store cell routes it, its per-box X-stage
    copy only where an X-stage cell routes it, that copy's unit-end copy only where the unit-end and reset cells route
    it, the EVICT_NORMAL forms only where a slot-store-hint cell routes them, the slot-drop copy only where a
    slot-drop cell routes it, the
    static-first-unit copy only where a first-unit cell routes it, the two-size record only where a two-size cell
    routes it); each slot copy (``_dl`` / ``_en``) right after the record it copies, and on a kind of the board's
    :data:`SLOT_KINDS` entry alone (:func:`_slot_kind_records`)."""
    return [
        name
        for name in (
            _slab(hidden),
            _red(hidden),
            RED_DXW_XRB_XFB_SD0 + _suffix(hidden),
            SLAB_DL + _suffix(hidden),
            _slab_sd0(hidden),
            _slab_dxw_sd0(hidden),
            _slab_dl_dxw_sd0(hidden),
            _slab_dxw_xrb_xfb_sd0(hidden),
            SLAB_DL_DXW_XRB_XFB_SD0 + _suffix(hidden),
            _slab_dxw_xrb_xfb_ues_srs_sd0(hidden),
            _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden),
            _slab_late(hidden),
            _slab_en_late_srs(hidden),
            _slab_late_cf(hidden),
            SLAB_EN_LATE_CF + _suffix(hidden),
            _slab_late_cf_sd0(hidden),
            SLAB_EN_LATE_CF_SD0 + _suffix(hidden),
            SLAB_EN_LATE_CF_FS_SD0 + _suffix(hidden),
            _slab_late_cf_fs(hidden),
            SLAB_EN_LATE_CF_FS + _suffix(hidden),
            _lpt(hidden),
            _lpt_en_srs(hidden),
            _slab_os(hidden),
            SLAB_OS_DL + _suffix(hidden),
            SLAB_OS_DL_DXW_XRB_XFB_SD0 + _suffix(hidden),
            _slab_os_late_cf_w3(hidden),
            SLAB_OS_EN_LATE_CF_W3 + _suffix(hidden),
            _slab_os_late(hidden),
            SLAB_OS_LATE_SD0 + _suffix(hidden),
            SLAB_OS_EN_LATE_CF_W3_SD0 + _suffix(hidden),
            _red_os(hidden),
            RED_OS_DXW_XRB_XFB_SD0 + _suffix(hidden),
            _lpt_os(hidden),
        )
        if arch in OWN.get(name, ())
        and (
            kind in ARRIVAL_KINDS
            or name not in (_slab_os_late_cf_w3(hidden), SLAB_OS_EN_LATE_CF_W3 + _suffix(hidden))
        )
        and (kind == "bwd_finish" or name not in _slot_kind_records(arch, hidden))
    ]


def _slot_kind_records(arch: str, hidden: int = HIDDEN) -> set[str]:
    """The slot copies (``_dl`` / ``_en``) of ``arch`` at ``hidden`` that a slot cell routes on the kinds of its
    board's :data:`SLOT_KINDS` entry alone (B200: on ``bwd_finish``); none on an architecture without such an entry."""
    if not any(key[0] == arch for key in SLOT_KINDS):
        return set()
    return {
        name + _suffix(hidden)
        for name in (
            SLAB_OS_DL, SLAB_OS_DL_DXW_XRB_XFB_SD0, SLAB_EN_LATE_CF_FS, SLAB_EN_LATE_CF_FS_SD0,
            SLAB_OS_EN_LATE_CF_W3, SLAB_OS_EN_LATE_CF_W3_SD0, SLAB_EN_LATE_CF_SD0, SLAB_EN_LATE_CF,
        )
    }


def _slotless(program: str) -> str:
    """The program key ``program`` without its slot copies: its ``_en`` (EVICT_NORMAL slot stores) and ``_dl`` (slot
    drop) parts removed."""
    return "_".join(part for part in program.split("_") if part not in ("en", "dl"))


def _lpt_table(hidden: int = HIDDEN) -> dict:
    """The two-size rule's calibration per architecture at ``hidden``: ``BWD_SLAB_LPT`` at 4096,
    ``BWD_SLAB_LPT_HIDDEN[hidden]`` at 5120 and 7168 (the dictionaries ``lpt_chunks`` reads at call time)."""
    return nd.BWD_SLAB_LPT if hidden == HIDDEN else nd.BWD_SLAB_LPT_HIDDEN[hidden]


def _band_at(T: int, bands: tuple):
    """The value of the first band of ``((t_upper, value), ..., (None, value))`` with ``T <= t_upper`` (``None``:
    every ``T``)."""
    return next(value for t_upper, value in bands if t_upper is None or t_upper >= T)


def _calibration_at(entry, T: int):
    """The ``(o_tiles, keep)`` (or ``None``, or a band's geometry ``(P, rpc, p_big, rpc_small)``) a calibration entry
    gives ``T``: the entry itself when it is ``None`` or one pair, else its token-count band of ``T``."""
    if entry is None or not isinstance(entry[0], tuple):
        return entry
    return _band_at(T, entry)


def _order_cell(arch: str, sm: int | None, hidden: int = HIDDEN) -> tuple:
    """The unit-order bands a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at call
    time: the cell of ``BWD_SLAB_ORDER_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else the size's
    ``BWD_SLAB_ORDER`` entry of the architecture."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_ORDER_OVERRIDES:
        return nd.BWD_SLAB_ORDER_OVERRIDES[key]
    return nd.BWD_SLAB_ORDER[hidden][arch]


def _lpt_cell(arch: str, sm: int | None, hidden: int = HIDDEN):
    """The two-size calibration entry a call on ``arch`` with ``sm`` SMs (``None``: no SM count) at ``hidden`` reads at
    call time: the cell of ``BWD_SLAB_LPT_OVERRIDES`` under the exact key ``(arch, sm, hidden)``, else the size's
    table entry of the architecture (:func:`_lpt_table`)."""
    key = (arch, sm, hidden)
    if sm is not None and key in nd.BWD_SLAB_LPT_OVERRIDES:
        return nd.BWD_SLAB_LPT_OVERRIDES[key]
    return _lpt_table(hidden)[arch]


def _dfn_suffix(arch: str, base: str, deterministic_algorithms: bool = False) -> str:
    """``"_red"`` where the column slab's form ``base`` is ``dynr`` and the ``dfn`` form of ``arch`` read at call
    time (``BWD_SLAB_DFN``) is ``"red"``, unless the call runs under ``torch.use_deterministic_algorithms(True)``
    (``deterministic_algorithms``: the fold); else ``""`` (no two-size reduction record ships)."""
    red = base == "dynr" and nd.BWD_SLAB_DFN.get(arch) == "red"
    return "_red" if red and not deterministic_algorithms else ""


def _program_at(
    T: int,
    sm: int,
    arch: str,
    hidden: int = HIDDEN,
    deterministic_algorithms: bool = False,
    kind: str = "bwd_finish",
) -> str:
    """The column slab's program at ``T`` on the route kind ``kind`` under the tables read at call time: ``lpt`` where
    ``lpt_chunks`` gives a geometry, else ``dynr``; ``_os`` appended where the board's unit-order band of ``T``
    (:func:`_order_cell`) is ``"slab"``; ``_red`` appended where :func:`_dfn_suffix` names it; ``_en`` appended to a
    fold (``dynr`` / ``lpt``, no ``_red``) where the board's slot-store-hint band of ``T`` (:func:`_slot_l2_cell`) is
    ``"normal"``, then ``_dl`` where its slot-drop band of ``T`` (:func:`_slot_drop_cell`) is ``"discard"`` (both on
    ``kind``);
    ``_late_cf_w3`` appended to the fold ``dynr`` / ``dynr_os`` where the board's arrival band of ``T`` on ``kind``
    (:func:`_arrival_cell`) is ``"w3"``, else ``_late`` where its draw band of ``T`` (:func:`_draw_cell`) is
    ``"late"``, then ``_cf`` where its fold-at band of ``T`` (:func:`_fold_at_cell`) is ``"cta_end"``; ``_fs``
    appended to the after-loop fold (not the warp-3 form) where its first-unit band of ``T``
    (:func:`_first_unit_cell`) is ``"static"``; ``_dxw`` appended to the fold ``dynr`` (no late draw) where its
    dX-store band of ``T`` (:func:`_dx_store_cell`) is ``"w3"``; ``_xrb_xfb`` appended to ``dynr_dxw`` where its
    X-stage band of ``T`` (:func:`_x_stage_cell`) is ``"box"``; ``_ues`` appended to ``dynr_dxw`` (after
    ``_xrb_xfb``) where its unit-end band of ``T`` (:func:`_unit_end_cell`) is ``"stg_first"``; ``_srs`` appended to
    a ``dynr`` / ``lpt`` grid fold (no ``_red``, no ``_cf``) where its reset band of ``T`` (:func:`_reset_cell`) is
    ``"split"``; last ``_sd<ns>`` appended to a ``dynr`` fold where its store-delay band of ``T``
    (:func:`_store_delay_cell`) names a delay."""
    base = "lpt" if nd.lpt_chunks(T, sm, arch, hidden=hidden) else "dynr"
    order = _band_at(T, _order_cell(arch, sm, hidden))
    red = _dfn_suffix(arch, base, deterministic_algorithms)
    if red:
        rkey = (arch, sm, hidden)
        r_dxw = rkey in nd.BWD_SLAB_RED_DX_STORE_OVERRIDES and order == ("slab" if hidden == HIDDEN else "chunk") and _band_at(T, nd.BWD_SLAB_RED_DX_STORE_OVERRIDES[rkey]) == "w3"
        return base + ("_os" if order == "slab" else "") + ("_dxw_xrb_xfb_sd0_red" if r_dxw else "_red")
    en = not red and _band_at(T, _slot_l2_cell(arch, sm, hidden, kind)) == "normal"
    dl = not red and _band_at(T, _slot_drop_cell(arch, sm, hidden, kind)) == "discard"
    w3 = base == "dynr" and not red and _band_at(T, _arrival_cell(arch, sm, hidden, kind)) == "w3"
    late = (
        base == "dynr" and not red and (w3 or _band_at(T, _draw_cell(arch, sm, hidden)) == "late")
    )
    cf = late and (w3 or _band_at(T, _fold_at_cell(arch, sm, hidden)) == "cta_end")
    fs = cf and not w3 and _band_at(T, _first_unit_cell(arch, sm, hidden)) == "static"
    dxw = base == "dynr" and not red and not late and ((arch, sm, hidden) != ("sm_100a", 148, 5120) or kind == "bwd_finish") and _band_at(T, _dx_store_cell(arch, sm, hidden)) == "w3"
    xbox = dxw and _band_at(T, _x_stage_cell(arch, sm, hidden)) == "box"
    ues = dxw and _band_at(T, _unit_end_cell(arch, sm, hidden)) == "stg_first"
    srs = not red and not cf and _band_at(T, _reset_cell(arch, sm, hidden)) == "split"
    delay = _band_at(T, _store_delay_cell(arch, sm, hidden)) if base == "dynr" and not red and ((arch, sm, hidden) != ("sm_100a", 148, 5120) or kind == "bwd_finish") else None
    return (
        base
        + ("_os" if order == "slab" else "")
        + red
        + ("_en" if en else "")
        + ("_dl" if dl else "")
        + ("_late" if late else "")
        + ("_cf" if cf else "")
        + ("_w3" if w3 else "")
        + ("_fs" if fs else "")
        + ("_dxw" if dxw else "")
        + ("_xrb_xfb" if xbox else "")
        + ("_ues" if ues else "")
        + ("_srs" if srs else "")
        + ("" if delay is None else f"_sd{delay}")
    )


def _record_of(program: str, hidden: int = HIDDEN) -> str:
    """The column-slab record of ``hidden`` whose program key is ``program``."""
    names = {
        "dynr": SLAB,
        "lpt": LPT,
        "dynr_os": SLAB_OS,
        "lpt_os": LPT_OS,
        "dynr_red": RED,
        "dynr_os_red": RED_OS,
        "dynr_late": SLAB_LATE,
        "dynr_os_late": SLAB_OS_LATE,
        "dynr_late_cf": SLAB_LATE_CF,
        "dynr_os_late_cf_w3": SLAB_OS_LATE_CF_W3,
        "dynr_late_cf_fs": SLAB_LATE_CF_FS,
        "dynr_sd0": SLAB_SD0,
        "dynr_late_cf_sd0": SLAB_LATE_CF_SD0,
        "dynr_dxw_sd0": SLAB_DXW_SD0,
        "dynr_dxw_xrb_xfb_sd0": SLAB_DXW_XRB_XFB_SD0,
        "dynr_dxw_xrb_xfb_ues_srs_sd0": SLAB_DXW_XRB_XFB_UES_SRS_SD0,
        "dynr_en_dxw_xrb_xfb_ues_srs_sd0": SLAB_EN_DXW_XRB_XFB_UES_SRS_SD0,
        "dynr_en_late_srs": SLAB_EN_LATE_SRS,
        "dynr_dl_dxw_sd0": SLAB_DL_DXW_SD0,
        "dynr_dl_dxw_xrb_xfb_sd0": SLAB_DL_DXW_XRB_XFB_SD0,
        "dynr_dl": SLAB_DL,
        "dynr_os_dl": SLAB_OS_DL,
        "dynr_os_dl_dxw_xrb_xfb_sd0": SLAB_OS_DL_DXW_XRB_XFB_SD0,
        "dynr_os_late_sd0": SLAB_OS_LATE_SD0,
        "dynr_os_en_late_cf_w3_sd0": SLAB_OS_EN_LATE_CF_W3_SD0,
        "dynr_en_late_cf_fs_sd0": SLAB_EN_LATE_CF_FS_SD0,
        "dynr_dxw_xrb_xfb_sd0_red": RED_DXW_XRB_XFB_SD0,
        "dynr_os_dxw_xrb_xfb_sd0_red": RED_OS_DXW_XRB_XFB_SD0,
        "dynr_en_late_cf_fs": SLAB_EN_LATE_CF_FS,
        "dynr_os_en_late_cf_w3": SLAB_OS_EN_LATE_CF_W3,
        "dynr_en_late_cf_sd0": SLAB_EN_LATE_CF_SD0,
        "dynr_en_late_cf": SLAB_EN_LATE_CF,
        "lpt_en_srs": LPT_EN_SRS,
    }
    return names[program] + _suffix(hidden)


def _slab_record(
    T: int,
    sm: int,
    arch: str,
    hidden: int = HIDDEN,
    deterministic_algorithms: bool = False,
) -> str:
    """The column-slab record the ``bwd_finish`` selection holds at ``T`` (:func:`_program_at`)."""
    return _record_of(
        _program_at(T, sm, arch, hidden, deterministic_algorithms), hidden
    )


def _route_hidden(key: str) -> int:
    """The hidden size of a route key ``<kind>_h<hidden>``."""
    return int(key.rsplit("_h", 1)[1])


def _arch_sizes(arch: str) -> tuple[int, ...]:
    """The hidden sizes this package exports on ``arch`` (:data:`ND_HIDDEN_SIZES`; none on another architecture)."""
    return ND_HIDDEN_SIZES.get(arch, ())


def _det_role(name: str) -> str:
    return det.MODULES[name]["role"]


def _fold_plan(plan: dict) -> dict:
    """A deterministic host plan with the column slab's values (:data:`FOLD_KEYS`): ``prow`` 1 and ``param_rows`` the
    group count where the plan lays out the group rows (``group_rows``), else ``prow`` 0 and ``param_rows`` the
    token owner's CTA count ``G6`` (``chunks``); ``slot_parts = min(32, ceil(T / 64))``, at least the chunk count of
    the plan (``parts``) and of every two-size geometry."""
    group_rows = bool(plan["group_rows"])
    slot_parts = min(32, -(-plan["rows"] // det.SLAB_TILE_T))
    assert slot_parts >= plan["parts"], plan
    return {
        **plan,
        "prow": int(group_rows),
        "param_rows": plan["groups"] if group_rows else plan["chunks"],
        "slot_parts": slot_parts,
    }


def _board_plan(T: int, sm: int, arch: str, hidden: int = HIDDEN) -> dict:
    """The host plan of record at ``T`` on the board ``(arch, sm)``: the deterministic plan with the column slab's
    values (:func:`_fold_plan`) and the column slab's launched one-size chunks of the board (:func:`_chunks_at`: the
    part count of its :data:`PARTS_CELLS` band where one is named, never more than ``slot_parts``)."""
    plan = _fold_plan(det.host_plan(T, sm, arch, hidden))
    parts, units, grid, rows_per_chunk = _chunks_at(T, sm, arch, hidden)
    assert parts <= plan["slot_parts"], (T, sm, arch, hidden, parts)
    return {**plan, "parts": parts, "k7_units": units, "k7_grid": grid, "rows_per_chunk": rows_per_chunk}


@contextlib.contextmanager
def _torch_deterministic(mode: bool, *, warn_only: bool = False):
    previous = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(mode, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


# ----------------------------------------------------------------------------------------------------------------
# The program set and the records


@pytest.mark.cpu_only
def test_program_set_is_the_deterministic_set_without_slab_reduce_and_backward_split() -> (
    None
):
    """``MODULES`` = every deterministic record of this package's (architecture, hidden size) pairs (``DET_MODULES``)
    but ``bwd_slab__*`` / ``bwd_reduce__*``, the backward fn splits and the checkpoint carry's records
    (``CARRY_ROLES``) under the ``cake_mhc_train_`` prefix
    (the record equal field for field after the rename: arches, hidden size, build knobs, launch, arguments, rules;
    the token owner's group-row forms ``DET_GROUP_ROWS`` included, and every token owner selects by the
    deterministic rule, so none by its ``R`` regimes alone) plus the programs of this package (``OWN``); the dropped
    records are exactly the deterministic column-slab and reduction roles, and the backward fn splits and the carry
    records are the only other records without a copy (no record of this package has a carry role, and the carry's
    table and rules, ``CARRY_RULES``, have no copy)."""
    assert tuple(det.HIDDEN_SIZES) == HIDDEN_SIZES
    assert {record["hidden"] for record in det.MODULES.values()} == set(HIDDEN_SIZES)
    assert {record["hidden"] for record in DET_MODULES.values()} == set(HIDDEN_SIZES)
    # every deterministic record at the architectures that export its size in this package
    for name, record in det.MODULES.items():
        arches = [a for a in record["arches"] if record["hidden"] in _arch_sizes(a)]
        want = {**record, "arches": arches} if arches else None
        assert DET_MODULES.get(name) == want, name
    dropped = {name for name in DET_MODULES if _dropped(name)}
    assert dropped and {_det_role(name) for name in dropped} == set(DROPPED_ROLES)
    assert not [
        name
        for name in DET_MODULES
        if name not in dropped and _det_role(name) in DROPPED_ROLES
    ]
    backward_splits = {
        name for name in DET_MODULES if _det_role(name) == "fn_split_bwd"
    }
    assert backward_splits and not backward_splits & dropped
    carries = {name for name in DET_MODULES if _det_role(name) in CARRY_ROLES}
    assert carries and not carries & dropped
    assert DET_GROUP_ROWS and {_det_role(name) for name in DET_GROUP_ROWS} == {
        "bwd_token"
    }
    copied = {
        _renamed(name): name
        for name in DET_MODULES
        if name not in dropped and name not in backward_splits and name not in carries
    }
    assert {_renamed(name) for name in DET_GROUP_ROWS} <= set(copied)
    assert all(name.startswith(ND_PREFIX) for name in copied)
    assert not set(copied) & set(OWN)
    expected = set(copied) | set(OWN)
    assert set(nd.MODULES) == expected, sorted(set(nd.MODULES) ^ expected)
    assert not [
        name for name, record in nd.MODULES.items() if record["role"] in CARRY_ROLES
    ]
    assert not [
        name
        for name, record in nd.MODULES.items()
        if (record["select_rule"] or {}).get("kind") == "chunk_rows_band"
    ]
    for name in CARRY_RULES:
        assert hasattr(det, name) and not hasattr(nd, name), name
    for name, det_name in copied.items():
        assert nd.MODULES[name] == _renamed(DET_MODULES[det_name]), name
    for name, record in nd.MODULES.items():
        assert record["kernel_symbol"] == f"kernel_{record['kernel']}", name
        assert record["library"] == record["kernel"], name
        assert record["library"].startswith(ND_PREFIX), name
        assert record["library"].endswith(_suffix(record["hidden"])), name


@pytest.mark.cpu_only
def test_own_records_keep_the_deterministic_launch() -> None:
    """The programs of this package, at every hidden size: named after their library and kernel symbol (``__h<H>``
    at 5120 and 7168); the fn splits keep the launch and fixed grid of the deterministic transposed-layout split of
    their form and size but for the static PDL attribute (``use_pdl`` True: they follow the token-owner pass and wait
    for it) and bind ``fn``, ``fnTp``, ``dfn`` and ``accumulate`` (no ``fnp``, no ``want_t``); the column slab keeps
    the launch and grid rule of the deterministic ``dynr`` record of its size (``slabs`` = H / 64), binds its
    arguments without ``dfn_part`` and adds :data:`FOLD_ARGS` (``dfn``, ``param_partial``, ``dscale``, ``dbase``, the
    parameter row count ``chunks`` bound to ``param_rows``, ``accumulate`` and, right after the ticket, the per-chunk
    ``dfn`` slots ``dfn_slot``, the arrival counts ``slab_cnt`` and the row layout ``prow``).  At every hidden size
    the column slab's records select by ``bwd_slab_atomic_program`` (programs ``dynr`` / ``lpt`` / ``dynr_os`` /
    ``lpt_os``: the last ``__`` part of the name without the size suffix; on sm_103a at 5120 and 7168, whose route
    holds the ``dynr`` and ``dynr_os`` records, the rule names one of these at every token count, and on sm_107a the
    ``_os`` ones only on the board of its cell of ``BWD_SLAB_ORDER_OVERRIDES``); the ``lpt`` record of a size is its
    ``dynr`` record with the ``lpt_chunks`` chunk rule, its chunk scalars ``P`` / ``rpc`` bound to the ``lpt_*`` host
    values and ``p_big`` / ``rpc_small`` between the ticket and ``dfn_slot``, on the architectures the size's table
    calibrates (``BWD_SLAB_LPT`` at 4096, ``BWD_SLAB_LPT_HIDDEN`` at 5120 and 7168) or a board cell of
    ``BWD_SLAB_LPT_OVERRIDES`` at the size gives a calibration or a geometry in some band (a calibration without the
    record would select no column slab, a record without one would never run); the ``dynr_os`` / ``lpt_os`` record of a
    size, where the size has one, is its ``dynr`` / ``lpt`` record (the slab-fastest build has the same kernel
    parameters, launch and chunk rule) under its own name and program key, on the architectures of that record whose
    ``BWD_SLAB_ORDER`` of the size, or a board cell of ``BWD_SLAB_ORDER_OVERRIDES`` at the size, has a ``"slab"``
    band.  On sm_107a each ``dynr`` / ``dynr_os`` record of a size has its reduction form (program ``<program>_red``):
    the record without ``dfn_slot``, ``slab_cnt`` and ``prow``, under its own name.  The late-draw copy of a fold
    record (program ``<program>_late``) is that record under its own name and program key, and so is the after-loop
    copy of ``dynr_late`` (program ``dynr_late_cf``) of the late-draw record, and the warp-3 arrival copy of
    ``dynr_os`` (program ``dynr_os_late_cf_w3``: the same kernel parameters, launch, dynamic shared memory and chunk
    rule) of the ``dynr_os`` record; so are the static-first-unit copy of ``dynr_late_cf`` (program
    ``dynr_late_cf_fs``) of the after-loop record, the copies without the dX-store delay (programs ``dynr_sd0`` /
    ``dynr_late_cf_sd0``) of the ``dynr`` / after-loop records and the warp-3 dX-store copy without the dX-store delay
    (program ``dynr_dxw_sd0``: the same kernel parameters, launch, dynamic shared memory and chunk rule) and its
    per-box X-stage copy (program ``dynr_dxw_xrb_xfb_sd0``: likewise) and that copy's unit-end copy (program
    ``dynr_dxw_xrb_xfb_ues_srs_sd0``: likewise), its EVICT_NORMAL form (program
    ``dynr_en_dxw_xrb_xfb_ues_srs_sd0``: likewise) and the slot-drop copy of the warp-3 dX-store copy (program
    ``dynr_dl_dxw_sd0``: likewise) of the ``dynr`` record, and the EVICT_NORMAL form of the late draw (program
    ``dynr_en_late_srs``) of the late-draw record; the ``lpt_en_srs`` record (the EVICT_NORMAL form of ``lpt``) is
    built as the ``lpt`` record, and on the architectures of a size the two-size records of the size together cover
    exactly its calibrated ones; the ``_srs`` copy of the ``"dep"`` fn split
    (program ``dep_srs``) is its ``"dep"`` record under its own name with the arrival counts ``slab_cnt`` bound right
    after ``accumulate``."""
    for name, arches in OWN.items():
        record = nd.MODULES[name]
        hidden = record["hidden"]
        assert tuple(record["arches"]) == arches, name
        assert record["kernel"] == record["library"] == name
        assert record["kernel_symbol"] == f"kernel_{name}"
        assert hidden in HIDDEN_SIZES and name.endswith(_suffix(hidden)), name
        assert record["ffi_entry"] == "run", name
        if record["role"] == "bwd_slab":
            stem, form = name.removesuffix(_suffix(hidden)).rsplit("__", 1)
            assert record["select_rule"] == {
                "kind": "program",
                "program": form + ("_red" if stem.endswith("_slab_red") else ""),
                "rule": "bwd_slab_atomic_program",
            }, name
        elif any(name in _atomic_splits(a, hidden) for a, h in SPLIT_BOTH if h == hidden):
            # a fn split whose form ships in both chains selects its chain
            assert record["select_rule"] == {
                "kind": "program",
                "program": name.removesuffix(_suffix(hidden)).rsplit("_", 1)[1],
                "rule": SPLIT_RULE,
            }, name
        elif any(name == _srs_split(a, hidden) for a, h in SPLIT_SRS if h == hidden):
            # the "_srs" copy of the "dep" fn split selects by the chain and the call's column slab
            assert record["select_rule"] == {
                "kind": "program",
                "program": "dep_srs",
                "rule": SPLIT_RULE,
            }, name
        else:
            assert record["select_rule"] is None, name
        assert record["workspace_rule"] == {"kind": "regions", "workspace": "bwd"}
        assert name not in nd.RECORD_SCALARS, name
    # the "dep1" copy of a fn split: its "dep" record under its own name and chain, on the architectures of the
    # SPLIT_BOTH pairs of its size
    for arch, hidden in SPLIT_BOTH:
        dep, dep1 = _atomic_splits(arch, hidden)
        record, reference = nd.MODULES[dep1], nd.MODULES[dep]
        arches = tuple(a for a in nd.ARCHES if (a, hidden) in SPLIT_BOTH and _atomic_split(a, hidden) == dep)
        assert tuple(record["arches"]) == arches, (dep1, record["arches"])
        assert set(arches) <= set(reference["arches"]), dep1
        assert record == {
            **reference,
            "arches": record["arches"],
            "kernel": dep1,
            "kernel_symbol": f"kernel_{dep1}",
            "library": dep1,
            "select_rule": {**reference["select_rule"], "program": "dep1"},
        }, dep1
    # the "_srs" copy of the "dep" fn split: its "dep" record under its own name and program key ``dep_srs``, on the
    # architectures of the SPLIT_SRS pairs of its size, with the arrival counts ``slab_cnt`` bound right after
    # ``accumulate`` (the word it stores 0 to)
    for arch, hidden in SPLIT_SRS:
        dep, srs = _atomic_split(arch, hidden), _srs_split(arch, hidden)
        record, reference = nd.MODULES[srs], nd.MODULES[dep]
        arches = tuple(a for a in nd.ARCHES if (a, hidden) in SPLIT_SRS)
        assert tuple(record["arches"]) == arches, (srs, record["arches"])
        assert set(arches) <= set(reference["arches"]), srs
        at = reference["arg_plan"].index(["parameter", "accumulate"]) + 1
        assert record == {
            **reference,
            "arches": record["arches"],
            "arg_plan": [*reference["arg_plan"][:at], ["buffer", "slab_cnt"], *reference["arg_plan"][at:]],
            "kernel": srs,
            "kernel_symbol": f"kernel_{srs}",
            "library": srs,
            "logical": {**reference["logical"], "slab_cnt": "slab_cnt"},
            "select_rule": {**reference["select_rule"], "program": "dep_srs"},
        }, srs
    # the late-draw copy of a fold record: the record under its own name and program key ``<program>_late``
    lates = 0
    for hidden in HIDDEN_SIZES:
        for base, name in ((_slab(hidden), _slab_late(hidden)), (_slab_os(hidden), _slab_os_late(hidden))):
            if name not in OWN:
                assert name not in nd.MODULES, name
                continue
            lates += 1
            record, reference = nd.MODULES[name], nd.MODULES[base]
            assert set(record["arches"]) <= set(reference["arches"]), name
            program = reference["select_rule"]["program"] + "_late"
            assert record == {
                **reference,
                "arches": record["arches"],
                "kernel": name,
                "kernel_symbol": f"kernel_{name}",
                "library": name,
                "select_rule": {**reference["select_rule"], "program": program},
            }, name
    assert lates == len([n for n in OWN if n.removesuffix(_suffix(7168)).endswith("_late")]) == 3, lates
    # the after-loop copy of the late-draw dynr_late: that record under its own name and program key ``dynr_late_cf``
    cfs = 0
    for hidden in HIDDEN_SIZES:
        base, name = _slab_late(hidden), _slab_late_cf(hidden)
        if name not in OWN:
            assert name not in nd.MODULES, name
            continue
        cfs += 1
        record, reference = nd.MODULES[name], nd.MODULES[base]
        assert set(record["arches"]) <= set(reference["arches"]), name
        assert record == {
            **reference,
            "arches": record["arches"],
            "kernel": name,
            "kernel_symbol": f"kernel_{name}",
            "library": name,
            "select_rule": {**reference["select_rule"], "program": "dynr_late_cf"},
        }, name
    own_cfs = [n for n in OWN if n.removesuffix(_suffix(7168)).endswith("_cf") and "_en_" not in n]
    assert cfs == len(own_cfs) == 2, cfs
    # the warp-3 arrival copy of dynr_os: that record under its own name and program key ``dynr_os_late_cf_w3``
    w3s = 0
    for hidden in HIDDEN_SIZES:
        base, name = _slab_os(hidden), _slab_os_late_cf_w3(hidden)
        if name not in OWN:
            assert name not in nd.MODULES, name
            continue
        w3s += 1
        record, reference = nd.MODULES[name], nd.MODULES[base]
        assert set(record["arches"]) <= set(reference["arches"]), name
        assert record["launch"]["dynamic_smem_bytes"] == reference["launch"]["dynamic_smem_bytes"], name
        assert record == {
            **reference,
            "arches": record["arches"],
            "kernel": name,
            "kernel_symbol": f"kernel_{name}",
            "library": name,
            "select_rule": {**reference["select_rule"], "program": "dynr_os_late_cf_w3"},
        }, name
    assert w3s == len([n for n in OWN if "_w3" in n and "_en_" not in n]) == 1, w3s
    # the static-first-unit copy of dynr_late_cf, the copies of dynr / dynr_late_cf without the dX-store delay, the
    # warp-3 dX-store copy of dynr without it, its slot-drop copy, its per-box X-stage copy and that copy's slot-drop
    # copy, its unit-end copy and its EVICT_NORMAL form, the EVICT_NORMAL form of the late draw, the slot-drop copies
    # of dynr and dynr_os and the EVICT_NORMAL forms of the after-loop records: each its base record (dynr's,
    # dynr_os's, the after-loop record, its static-first-unit copy, its copy without the dX-store delay, the warp-3
    # arrival copy or the late-draw record) under its own name and program key
    # (``dynr_late_cf_fs``, ``dynr_sd0``, ``dynr_late_cf_sd0``, ``dynr_dxw_sd0``, ``dynr_dl_dxw_sd0``,
    # ``dynr_dxw_xrb_xfb_sd0``, ``dynr_dl_dxw_xrb_xfb_sd0``, ``dynr_dxw_xrb_xfb_ues_srs_sd0``,
    # ``dynr_en_dxw_xrb_xfb_ues_srs_sd0``, ``dynr_en_late_srs``, ``dynr_dl``, ``dynr_os_dl``, ``dynr_en_late_cf_fs``,
    # ``dynr_os_en_late_cf_w3``, ``dynr_en_late_cf_sd0``, ``dynr_en_late_cf``)
    copies = 0
    for hidden in HIDDEN_SIZES:
        for base, name, program in (
            (_slab_late_cf(hidden), _slab_late_cf_fs(hidden), "dynr_late_cf_fs"),
            (_slab(hidden), _slab_sd0(hidden), "dynr_sd0"),
            (_slab_late_cf(hidden), _slab_late_cf_sd0(hidden), "dynr_late_cf_sd0"),
            (_slab(hidden), _slab_dxw_sd0(hidden), "dynr_dxw_sd0"),
            (_slab(hidden), _slab_dl_dxw_sd0(hidden), "dynr_dl_dxw_sd0"),
            (_slab(hidden), _slab_dxw_xrb_xfb_sd0(hidden), "dynr_dxw_xrb_xfb_sd0"),
            (_slab(hidden), _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden), "dynr_dl_dxw_xrb_xfb_sd0"),
            (_slab(hidden), _slab_dxw_xrb_xfb_ues_srs_sd0(hidden), "dynr_dxw_xrb_xfb_ues_srs_sd0"),
            (_slab(hidden), _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden), "dynr_en_dxw_xrb_xfb_ues_srs_sd0"),
            (_slab_late(hidden), _slab_en_late_srs(hidden), "dynr_en_late_srs"),
            (_slab(hidden), _record_of("dynr_dl", hidden), "dynr_dl"),
            (_slab_os(hidden), _record_of("dynr_os_dl", hidden), "dynr_os_dl"),
            (_slab_os(hidden), _record_of("dynr_os_dl_dxw_xrb_xfb_sd0", hidden), "dynr_os_dl_dxw_xrb_xfb_sd0"),
            (_slab_os(hidden), _record_of("dynr_os_late_sd0", hidden), "dynr_os_late_sd0"),
            (_slab_os(hidden), _record_of("dynr_os_en_late_cf_w3_sd0", hidden), "dynr_os_en_late_cf_w3_sd0"),
            (_slab(hidden), _record_of("dynr_en_late_cf_fs_sd0", hidden), "dynr_en_late_cf_fs_sd0"),
            (_slab(hidden), _record_of("dynr_en_late_cf_fs", hidden), "dynr_en_late_cf_fs"),
            (_slab_os_late_cf_w3(hidden), _record_of("dynr_os_en_late_cf_w3", hidden), "dynr_os_en_late_cf_w3"),
            (_slab_late_cf_sd0(hidden), _record_of("dynr_en_late_cf_sd0", hidden), "dynr_en_late_cf_sd0"),
            (_slab(hidden), _record_of("dynr_en_late_cf", hidden), "dynr_en_late_cf"),
        ):
            if name not in OWN:
                assert name not in nd.MODULES, name
                continue
            copies += 1
            record, reference = nd.MODULES[name], nd.MODULES[base]
            assert set(record["arches"]) <= set(reference["arches"]), name
            assert record["launch"]["dynamic_smem_bytes"] == reference["launch"]["dynamic_smem_bytes"], name
            assert record == {
                **reference,
                "arches": record["arches"],
                "kernel": name,
                "kernel_symbol": f"kernel_{name}",
                "library": name,
                "select_rule": {**reference["select_rule"], "program": program},
            }, name
    own_copies = [
        n
        for n in OWN
        if (
            n.startswith(SLAB)
            and (
                n.removesuffix(_suffix(7168)).removesuffix(_suffix(5120)).endswith(("_fs", "_sd0", "_late_srs", "_dl"))
                or "_en_late_cf" in n
            )
        )
    ]
    assert copies == len(own_copies), (copies, len(own_copies))
    for arch in det.ARCHES:
        for hidden in _arch_sizes(arch):
            what = (arch, hidden)
            split = nd.MODULES[_atomic_split(arch, hidden)]
            assert arch in split["arches"] and split["role"] == "fn_split_bwd", what
            assert split["hidden"] == hidden, what
            det_splits = [
                n
                for n in det.route_modules(arch, hidden, "bwd_finish")
                if _det_role(n) == "fn_split_bwd"
            ]
            assert len(det_splits) == 1, what
            reference = det.MODULES[det_splits[0]]
            assert reference["launch"]["use_pdl"] is False, what
            assert split["launch"] == {**reference["launch"], "use_pdl": True}, what
            assert split["grid_rule"] == reference["grid_rule"], what
            assert split["grid_rule"] == {
                "kind": "fixed",
                "ctas": det.fn_split_grid(arch, 1, hidden),
            }, what
            assert set(split["logical"].values()) == {"fn", "fnTp", "dfn", "accumulate"}
            assert [kind for kind, _ in split["arg_plan"]][-3:] == ["grid"] * 3
    for hidden in HIDDEN_SIZES:
        slab, dynr = nd.MODULES[_slab(hidden)], det.MODULES[DET_DYNR + _suffix(hidden)]
        assert slab["role"] == "bwd_slab" and slab["hidden"] == hidden, hidden
        assert slab["launch"] == dynr["launch"], hidden
        assert slab["launch"]["use_pdl"] == "runtime", hidden
        assert slab["launch"]["block"][0] == 384, hidden
        assert slab["grid_rule"] == dynr["grid_rule"], hidden
        assert slab["grid_rule"] == {
            "kind": "slab_chunks",
            "slabs": hidden // det.SLAB_D,
            "chunks_rule": "k7_chunks",
        }, hidden
        assert "dfn_part" in dynr["logical"] and not set(FOLD_ARGS) & set(
            dynr["logical"]
        ), hidden
        assert slab["logical"] == {
            **{k: v for k, v in dynr["logical"].items() if k != "dfn_part"},
            **FOLD_ARGS,
        }, hidden
        kept = [entry for entry in dynr["arg_plan"] if entry != ["buffer", "dfn_part"]]
        assert [
            entry for entry in slab["arg_plan"] if entry[1] not in FOLD_ARGS
        ] == kept
        assert slab["arg_plan"][-8] == ["buffer", "ticket"], hidden
        assert slab["arg_plan"][-7:-4] == FOLD_TAIL, hidden
    for hidden in HIDDEN_SIZES:
        table = _lpt_table(hidden)
        assert set(table) == set(det.ARCHES), hidden
        calibrated = {
            arch for arch, calibration in table.items() if calibration is not None
        } | {
            arch
            for (arch, _sm, size), cell in nd.BWD_SLAB_LPT_OVERRIDES.items()
            if size == hidden and any(value is not None for _t, value in cell)
        }
        twos = [name for name in (_lpt(hidden), _lpt_en_srs(hidden)) if name in nd.MODULES]
        assert twos == [name for name in (_lpt(hidden), _lpt_en_srs(hidden)) if name in OWN], hidden
        if not twos:
            assert not calibrated, hidden
            continue
        slab = nd.MODULES[_slab(hidden)]
        assert set().union(*(nd.MODULES[name]["arches"] for name in twos)) == calibrated, hidden
        for name in twos:
            lpt = nd.MODULES[name]
            assert lpt["role"] == "bwd_slab" and lpt["hidden"] == hidden, name
            assert set(lpt["arches"]) <= set(slab["arches"]), name
            assert lpt["launch"] == slab["launch"], name
            assert lpt["grid_rule"] == {**slab["grid_rule"], "chunks_rule": "lpt_chunks"}
            assert lpt["arg_plan"] == [
                *slab["arg_plan"][:-7],
                ["parameter", "p_big"],
                ["parameter", "rpc_small"],
                *slab["arg_plan"][-7:],
            ], name
            assert lpt["logical"] == {
                **slab["logical"],
                "P": "lpt_parts",
                "rpc": "lpt_rows_per_chunk",
                "p_big": "lpt_big_parts",
                "rpc_small": "lpt_small_rows_per_chunk",
            }, name
            assert lpt["select_rule"]["program"] == name.removesuffix(_suffix(hidden)).rsplit("__", 1)[1], name
    for hidden in HIDDEN_SIZES:
        for base, name in (
            (_slab(hidden), _slab_os(hidden)),
            (_lpt(hidden), _lpt_os(hidden)),
        ):
            if name not in OWN:
                assert name not in nd.MODULES, name
                continue
            record, reference = nd.MODULES[name], nd.MODULES[base]
            assert set(record["arches"]) <= set(reference["arches"]), name
            program = reference["select_rule"]["program"] + "_os"
            assert record == {
                **reference,
                "arches": record["arches"],
                "kernel": name,
                "kernel_symbol": f"kernel_{name}",
                "library": name,
                "select_rule": {**reference["select_rule"], "program": program},
            }, name
    # The reduction forms: the fold record of the same size and order without its slots, arrival counts and row
    # layout (FOLD_TAIL and their logical names), on the architectures whose dfn form of record is "red", under their
    # own names and program keys ``<program>_red``.
    red_arches = tuple(arch for arch in det.ARCHES if DFN_FORM[arch] == "red")
    reds = 0
    for hidden in HIDDEN_SIZES:
        for fold, name in (
            (_slab(hidden), _red(hidden)),
            (_slab_os(hidden), _red_os(hidden)),
        ):
            want = tuple(
                a
                for a in red_arches
                if a in OWN.get(fold, ()) and hidden in _arch_sizes(a)
            )
            if not want:
                assert name not in nd.MODULES and name not in OWN, name
                continue
            reds += 1
            record, reference = nd.MODULES[name], nd.MODULES[fold]
            assert tuple(record["arches"]) == want == OWN[name], name
            program = reference["select_rule"]["program"] + "_red"
            assert record == {
                **reference,
                "arches": record["arches"],
                "kernel": name,
                "kernel_symbol": f"kernel_{name}",
                "library": name,
                "arg_plan": [e for e in reference["arg_plan"] if e not in FOLD_TAIL],
                "logical": {
                    k: v
                    for k, v in reference["logical"].items()
                    if k not in ("dfn_slot", "slab_cnt", "prow")
                },
                "select_rule": {**reference["select_rule"], "program": program},
            }, name
            assert record["arg_plan"][-5] == ["buffer", "ticket"], name
    assert reds == len([n for n in OWN if "_bwd_slab_red__" in n and "_dxw" not in n]) == 6, reds


@pytest.mark.cpu_only
def test_no_record_references_a_deterministic_library() -> None:
    """No string of ``MODULES``, ``ROUTES``, ``RECORD_SCALARS``, ``PDL_EDGES`` or ``PDL_OFF_BANDS`` names the
    deterministic package; every routed name is a record of this package."""
    for table in ("MODULES", "ROUTES", "RECORD_SCALARS", "PDL_EDGES", "PDL_OFF_BANDS"):
        found = [s for s in _strings(getattr(nd, table)) if "det_train" in s]
        assert not found, (table, found[:5])
    for arch, routes in nd.ROUTES.items():
        for key, names in routes.items():
            for name in names:
                assert name in nd.MODULES and name.startswith(ND_PREFIX), (arch, key)
    assert set(nd.RECORD_SCALARS) <= set(nd.MODULES)
    assert all(stem.startswith(ND_PREFIX) for stem in nd.PDL_EDGES)


@pytest.mark.cpu_only
def test_records_speak_the_vocabulary() -> None:
    """Every record binds logical names of this package's vocabulary (``LOGICAL_TENSORS`` = the deterministic one
    without ``dfn_part``, then the column slab's workspace regions ``dfn_slot`` and ``slab_cnt``; ``LOGICAL_SCALARS``
    = the deterministic one, then the lpt record's chunk scalars and the column slab's ``param_rows`` and ``prow``;
    tensors as buffers, scalars as parameters), one logical name per kernel parameter, the per-call PDL argument
    exactly when ``use_pdl`` is ``"runtime"`` (just before the grid).  The host binds every
    argument of every routed record: each logical name is a call value, a workspace region, a host-plan scalar of
    the route's fast plan or a scalar the record fixes (the run-time-count records also take ``sinkhorn_iters``,
    which the full path passes), and every workspace value names a region of the route's workspace."""
    assert list(nd.LOGICAL_TENSORS) == [
        *(t for t in det.LOGICAL_TENSORS if t != "dfn_part"),
        "dfn_slot",
        "slab_cnt",
    ]
    assert "dfn_part" in det.LOGICAL_TENSORS
    assert set(GROUP_ROW_KEYS) & set(det.LOGICAL_SCALARS) == {"groups"}
    assert (
        tuple(det.LOGICAL_SCALARS) + LPT_HOST_KEYS + ("param_rows", "prow")
        == nd.LOGICAL_SCALARS
    )
    assert set(pkg._HOST_VALUES["bwd_finish"]) >= {*LPT_HOST_KEYS, "param_rows", "prow"}
    assert {"dfn_slot", "slab_cnt"} <= {
        value for value, _ in pkg._WORKSPACE_VALUES["bwd_finish"]
    }
    tensors, scalars = set(nd.LOGICAL_TENSORS), set(nd.LOGICAL_SCALARS)
    for name, record in nd.MODULES.items():
        plan, logical = record["arg_plan"], record["logical"]
        kinds = [kind for kind, _ in plan]
        assert set(kinds) <= {"buffer", "parameter", "launch", "grid"}, name
        assert plan[-3:] == [["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]]
        launches = [i for i, kind in enumerate(kinds) if kind == "launch"]
        if record["launch"]["use_pdl"] == "runtime":
            assert launches == [len(plan) - 4], name
            assert plan[-4] == ["launch", "enable_pdl"], name
        else:
            # a static PDL attribute (``True``) or none: no per-call argument
            assert record["launch"]["use_pdl"] in (True, False), name
            assert not launches, name
        bound = [key for kind, key in plan if kind in ("buffer", "parameter")]
        assert len(bound) == len(set(bound)) and set(bound) == set(logical), name
        for kind, key in plan:
            if kind == "buffer":
                assert logical[key] in tensors, (name, key, logical[key])
            elif kind == "parameter":
                assert logical[key] in scalars, (name, key, logical[key])
    for arch, routes in nd.ROUTES.items():
        for key, names in routes.items():
            kind = key.rsplit("_h", 1)[0]
            assert nd.route_key(_route_hidden(key), kind) == key
            workspace = nd.WORKSPACE_OF_KIND.get(kind)
            region_names = (
                {r["name"] for r in nd.WORKSPACE_REGIONS[workspace]} | {"dzp_rows"}
                if workspace
                else set()
            )
            assert {region for _, region in pkg._WORKSPACE_VALUES[kind]} <= region_names
            provided = (
                set(pkg._CALL_VALUES[kind])
                | {value for value, _ in pkg._WORKSPACE_VALUES[kind]}
                | set(pkg._HOST_VALUES[kind])
                | {"rows"}
            )
            for name in names:
                record = nd.MODULES[name]
                need = set(record["logical"].values()) - set(
                    nd.RECORD_SCALARS.get(name, {})
                )
                if (record["select_rule"] or {}).get("kind") == "run_time_iters":
                    need.discard("sinkhorn_iters")
                assert need <= provided, (arch, key, name, need - provided)
                rule = record["workspace_rule"]
                if rule is not None:
                    assert rule == {"kind": "regions", "workspace": workspace}, name


# ----------------------------------------------------------------------------------------------------------------
# Routes, selection, PDL


@pytest.mark.cpu_only
def test_routes_are_the_deterministic_routes_but_bwd_finish() -> None:
    """``ROUTES``: the deterministic architectures and route keys of every hidden size (4096, 5120 and 7168 on every
    architecture), and the deterministic pre-handoff route keys (``HANDOFF_KINDS``) at the deterministic package's
    handoff sizes; every route the renamed deterministic route except ``bwd_finish`` and ``bwd_finish_handoff``, which
    are the deterministic token-owner records (renamed, in route order: the group-row forms ``_trows_dyn`` where the
    deterministic route holds them; the handoff forms ``_ho`` on the handoff route), the atomic fn splits of the
    architecture and size (:func:`_route_splits`: on sm_103a at 5120 and 7168 the ``"dep"`` split followed by its
    ``_srs`` copy, at 5120 on both routes)
    and the column slab's forms of the size (``dynr``, ``lpt``, ``dynr_os``, ``lpt_os``; on
    sm_103a at 5120 ``dynr``, ``lpt_en_srs`` and ``dynr_os``, at 7168 ``dynr``, its copies and forms and ``dynr_os``;
    on sm_107a each ``dynr`` / ``dynr_os`` record followed by its
    reduction form ``_red``; on sm_100a at 5120 ``dynr_os`` followed by its warp-3 arrival copy on ``bwd_finish``
    alone; each slot copy, ``_dl`` / ``_en``, right after the record it copies, B200's on ``bwd_finish`` alone:
    :func:`_slabs`).  Every record is routed, on exactly its architectures, but the
    two-word programs of ``accumulation="fp32x2"``, which the two-word table (``ACC_WORDS_PROGRAMS``) names on exactly
    theirs."""
    assert set(nd.ROUTES) == set(det.ROUTES) == set(det.ARCHES)
    routed: dict[str, set] = {}
    for arch in det.ARCHES:
        sizes = _arch_sizes(arch)
        assert sizes == (HIDDEN_SIZES if arch in NEW_HIDDEN_ARCHES else (HIDDEN,)), arch
        assert set(DET_ROUTES[arch]) == {
            det.route_key(hidden, kind) for hidden in sizes for kind in det.KINDS
        } | {
            det.route_key(hidden, kind)
            for hidden in det.handoff_hidden_sizes(arch)
            for kind in det.HANDOFF_KINDS
        }
        assert nd.handoff_hidden_sizes(arch) == det.handoff_hidden_sizes(arch), arch
        for key, det_route in DET_ROUTES[arch].items():
            assert {det.MODULES[n]["hidden"] for n in det_route} == {
                _route_hidden(key)
            }, (arch, key)
        assert set(nd.ROUTES[arch]) == set(DET_ROUTES[arch]), arch
        for key, det_route in DET_ROUTES[arch].items():
            route = nd.ROUTES[arch][key]
            for name in route:
                routed.setdefault(name, set()).add(arch)
            if not key.startswith(("bwd_finish_h", "bwd_finish_handoff_h")):
                assert route == _renamed(det_route), (arch, key)
                continue
            hidden = _route_hidden(key)
            tokens = [_renamed(n) for n in det_route if _det_role(n) == "bwd_token"]
            assert tokens, (arch, key)
            slabs = _slabs(arch, hidden, key.rsplit("_h", 1)[0])
            prefix = [*tokens, *_route_splits(arch, hidden)]
            assert route[: len(prefix)] == prefix and set(route[len(prefix) :]) == set(slabs), (arch, key)
            assert {nd.MODULES[n]["hidden"] for n in route} == {hidden}, (arch, key)
            assert {_det_role(n) for n in det_route} == {
                "fn_split_bwd",
                "bwd_token",
                *DROPPED_ROLES,
            }, (arch, key)
    two_word: dict[str, set] = {}
    for by_arch in nd.ACC_WORDS_PROGRAMS.values():
        for arch, name in by_arch.items():
            two_word.setdefault(name, set()).add(arch)
    assert not set(two_word) & set(routed), sorted(set(two_word) & set(routed))
    for name, arches in {**routed, **two_word}.items():
        assert arches == set(nd.MODULES[name]["arches"]), name
    assert set(nd.MODULES) == set(routed) | set(two_word), sorted(
        set(nd.MODULES) ^ (set(routed) | set(two_word))
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_selection_is_the_deterministic_selection_but_bwd_finish(
    arch: str, sm: int
) -> None:
    """At every hidden size of the board's architecture, on every token count of record at the count of record and at
    run-time counts: every kind selects the renamed deterministic records, except ``bwd_finish``: (the deterministic
    token-owner record(s) of the call renamed, the atomic fn split of the size, the column slab's form of the call --
    the size's ``lpt`` record where ``lpt_chunks`` gives a geometry of the size under the table of record, else its
    ``dynr`` record, as its ``_os`` copy where the board's unit-order band is ``"slab"``, on sm_107a as its reduction
    form ``_red``: :func:`_program_at`) -- one
    fn split, one column slab, no reduction.  The token owner is the group-row form (``GROUP_ROWS``) of its program
    where ``bwd_group_rows`` holds at the count of record, the run-time-count record at another count, the per-CTA
    form elsewhere."""
    for hidden, T in ((h, T) for h in _arch_sizes(arch) for T in T_VALUES):
        for iters in (det.SINKHORN_ITERS, *RUN_TIME_ITERS):
            for kind in det.KINDS:
                what = (arch, sm, hidden, T, iters, kind)
                det_names = det.selected_modules(
                    arch, hidden, kind, rows=T, sm_count=sm, sinkhorn_iters=iters
                )
                names = nd.selected_modules(
                    arch, hidden, kind, rows=T, sm_count=sm, sinkhorn_iters=iters
                )
                if kind != "bwd_finish":
                    assert names == tuple(_renamed(n) for n in det_names), what
                    continue
                assert sorted(_det_role(n) for n in det_names) == sorted(
                    ("fn_split_bwd", "bwd_token", *DROPPED_ROLES)
                ), (what, det_names)
                tokens = tuple(
                    _renamed(n) for n in det_names if _det_role(n) == "bwd_token"
                )
                slab = _slab_record(T, sm, arch, hidden)
                assert names == (*tokens, _split_at(T, sm, arch, hidden), slab), (
                    what,
                    names,
                )
                rule = nd.MODULES[tokens[0]]["select_rule"] or {}
                assert (rule.get("kind") == "run_time_iters") == (
                    iters != det.SINKHORN_ITERS
                ), what
                group_rows = (
                    det.bwd_group_rows(T, sm, arch, hidden)
                    and iters == det.SINKHORN_ITERS
                )
                assert rule.get("program", "").endswith(GROUP_ROWS) == group_rows, (
                    what,
                    tokens,
                )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("arch", "sm"), (*det.RULES_BOARDS, ("sm_100a", 152), ("sm_103a", 148))
)
def test_x_hint_band_edges_follow_the_deterministic_rule(arch: str, sm: int) -> None:
    """On both sides of every edge of the deterministic ``FWD_MAP_XNRM`` bands (the token counts where the mapping
    pass runs its program's ``_xn`` form, whose X loads carry the L2 hint EVICT_NORMAL: at hidden 4096 on sm_100a,
    sm_103a and sm_107a, none at 5120 / 7168), on the boards of record, GB200 (sm_100a with 152 SMs) and B300
    (sm_103a with 148 SMs), at every hidden size of the architecture: ``fwd_map_program`` is the deterministic
    program, an ``_xn`` form exactly inside a band of the size, and ``fwd_prepare`` / ``fwd_recompute`` select the
    renamed deterministic records, whose mapping-pass record runs an ``_xn`` library exactly there."""
    assert nd.FWD_MAP_XNRM == det.FWD_MAP_XNRM
    edges = {
        t
        for hidden in HIDDEN_SIZES
        for bands in det._tab("FWD_MAP_XNRM", hidden).values()
        for above, at_most in bands
        for t in (above, above + 1, at_most, at_most + 1)
    }
    assert edges
    for hidden in _arch_sizes(arch):
        bands = det._tab("FWD_MAP_XNRM", hidden)[arch]
        for T in sorted(t for t in edges if t > 0):
            what = (arch, sm, hidden, T)
            inside = any(above < T <= at_most for above, at_most in bands)
            program = nd.fwd_map_program(T, sm, arch, hidden)
            assert program == det.fwd_map_program(T, sm, arch, hidden), what
            assert program.endswith("_xn") == inside, (what, program)
            for kind in ("fwd_prepare", "fwd_recompute"):
                names = nd.selected_modules(arch, hidden, kind, rows=T, sm_count=sm)
                det_names = det.selected_modules(
                    arch, hidden, kind, rows=T, sm_count=sm
                )
                assert names == tuple(_renamed(n) for n in det_names), (what, kind)
                maps = [n for n in names if nd.MODULES[n]["role"] == "fwd_map"]
                assert maps and all(
                    nd.MODULES[n]["library"].endswith("_xn") == inside for n in maps
                ), (what, kind, maps)


def _possible_programs(arch: str, hidden: int) -> set[str]:
    """The programs ``bwd_slab_atomic_program`` can name on ``arch`` at ``hidden`` under the tables read at call
    time, on every board: the size's ``BWD_SLAB_ORDER`` and calibration entries (every SM count without a board cell)
    and, per SM count with a board cell of the size in ``BWD_SLAB_ORDER_OVERRIDES`` or ``BWD_SLAB_LPT_OVERRIDES``, the
    pair the board resolves (:func:`_order_cell`, :func:`_lpt_cell`; a board reads its two cells together, never one
    board's order with another's calibration).  Per pair, on each stretch of token counts where every band is
    constant, the fold of ``dynr`` unless the band names a geometry (a calibration may pick none) and ``lpt`` where
    the band is not ``None``, each with ``_os`` where the order is ``"slab"``, then ``_en`` where the board's
    slot-store-hint band is ``"normal"`` and ``_dl`` where its slot-drop band is ``"discard"``; where the
    architecture's ``dfn`` form (``BWD_SLAB_DFN``) is ``"red"`` each ``dynr`` program also with ``_red`` (the fold
    stays possible: a call under ``torch.use_deterministic_algorithms(True)`` runs it); where the board's arrival band
    on ``bwd_finish`` is ``"w3"`` the warp-3 arrival program ``_late_cf_w3``, else where its draw band is ``"late"``
    the late-draw program, with ``_cf`` where its fold-at band is ``"cta_end"``, then ``_fs`` where its first-unit
    band is ``"static"``; else the fold ``dynr`` with ``_dxw`` where its dX-store band is ``"w3"``, then ``_xrb_xfb``
    where its X-stage band is ``"box"``, then ``_ues`` where its unit-end band is ``"stg_first"``; a grid fold (no
    ``_cf``), ``lpt`` too, with ``_srs`` where its reset band is ``"split"``; each fold program of ``dynr`` with
    ``_sd<ns>`` where its store-delay band names a delay."""
    boards = {None} | {
        sm
        for cells in (
            nd.BWD_SLAB_ORDER_OVERRIDES,
            nd.BWD_SLAB_LPT_OVERRIDES,
            nd.BWD_SLAB_DRAW_OVERRIDES,
            nd.BWD_SLAB_FOLD_AT_OVERRIDES,
            nd.BWD_SLAB_ARRIVAL_OVERRIDES,
            nd.BWD_SLAB_FIRST_UNIT_OVERRIDES,
            nd.BWD_SLAB_DX_STORE_OVERRIDES,
            nd.BWD_SLAB_X_STAGE_OVERRIDES,
            nd.BWD_SLAB_UNIT_END_OVERRIDES,
            nd.BWD_SLAB_RESET_OVERRIDES,
            nd.BWD_SLAB_SLOT_L2_OVERRIDES,
            nd.BWD_SLAB_SLOT_DROP_OVERRIDES,
            nd.BWD_SLAB_STORE_DELAY_OVERRIDES,
            nd.BWD_SLAB_RED_DX_STORE_OVERRIDES,
        )
        for a, sm, h in cells
        if (a, h) == (arch, hidden)
    }
    programs = set()
    for sm in boards:
        order, entry = _order_cell(arch, sm, hidden), _lpt_cell(arch, sm, hidden)
        draw, fold = _draw_cell(arch, sm, hidden), _fold_at_cell(arch, sm, hidden)
        arrival = _arrival_cell(arch, sm, hidden)
        first, store = _first_unit_cell(arch, sm, hidden), _store_delay_cell(arch, sm, hidden)
        dx_store, x_stage = _dx_store_cell(arch, sm, hidden), _x_stage_cell(arch, sm, hidden)
        unit_end, reset = _unit_end_cell(arch, sm, hidden), _reset_cell(arch, sm, hidden)
        slot_l2, slot_drop = _slot_l2_cell(arch, sm, hidden), _slot_drop_cell(arch, sm, hidden)
        bands = entry if entry is not None and isinstance(entry[0], tuple) else ()
        red_dx = nd.BWD_SLAB_RED_DX_STORE_OVERRIDES.get((arch, sm, hidden), ((None, "epi"),))
        cells = (
            *order, *bands, *draw, *fold, *arrival, *first, *dx_store, *x_stage, *unit_end, *reset, *slot_l2,
            *slot_drop, *store, *red_dx,
        )  # fmt: skip
        edges = sorted({t for t, _ in cells if t is not None})
        for T in (1, *(t + 1 for t in edges)):
            ord_v = _band_at(T, order)
            suffix = "_os" if ord_v == "slab" else ""
            suffix += "_en" if _band_at(T, slot_l2) == "normal" else ""
            suffix += "_dl" if _band_at(T, slot_drop) == "discard" else ""
            delay = _band_at(T, store)
            sd = "" if delay is None else f"_sd{delay}"
            srs = "_srs" if _band_at(T, reset) == "split" else ""
            calibration = _calibration_at(entry, T)
            dfn_s = _dfn_suffix(arch, "dynr")
            r_dx = "_dxw_xrb_xfb_sd0" if dfn_s and ord_v == ("slab" if hidden == HIDDEN else "chunk") and _band_at(T, red_dx) == "w3" else ""
            programs.add("dynr" + suffix.removesuffix("_dl").removesuffix("_en") + r_dx + dfn_s)
            if calibration is not None:
                programs.add("lpt" + suffix + srs)
            if calibration is not None and len(calibration) == 4:
                continue
            if _band_at(T, arrival) == "w3":
                programs.add("dynr" + suffix + "_late_cf_w3" + sd)
            elif _band_at(T, draw) == "late":
                cf = "_cf" if _band_at(T, fold) == "cta_end" else ""
                fs = "_fs" if cf and _band_at(T, first) == "static" else ""
                programs.add("dynr" + suffix + "_late" + cf + fs + ("" if cf else srs) + sd)
            else:
                dxw = "_dxw" if _band_at(T, dx_store) == "w3" else ""
                dxw += "_xrb_xfb" if dxw and _band_at(T, x_stage) == "box" else ""
                dxw += "_ues" if dxw and _band_at(T, unit_end) == "stg_first" else ""
                programs.add("dynr" + suffix + dxw + srs + sd)
    return programs


@pytest.mark.cpu_only
def test_slab_tables_route_every_program_they_name() -> None:
    """On every architecture and routed hidden size: every program the column slab's tables can name (``BWD_SLAB_LPT`` /
    ``BWD_SLAB_LPT_HIDDEN`` with ``BWD_SLAB_ORDER``, and on each board with a cell of ``BWD_SLAB_ORDER_OVERRIDES`` /
    ``BWD_SLAB_LPT_OVERRIDES`` its two cells: :func:`_possible_programs`) has its record on the ``bwd_finish`` route
    (a program without one would select no column slab), one record per program; and every ``_os`` record on the
    route is one they can name: ``dynr_os`` (and ``dynr_os_red``) needs a ``"slab"`` band of the size, ``lpt_os`` a
    calibration band other than ``None`` that overlaps one on the same board; every reduction form on the route is
    one they can name too (``_red``: the architecture's ``dfn`` form is ``"red"``), and so is every two-size,
    late-draw, after-loop, warp-3 arrival, static-first-unit, warp-3 dX-store (``_dxw``, with or without the per-box X
    stage ``_xrb_xfb``, the unit end ``_ues`` and the count reset ``_srs``), EVICT_NORMAL (``_en``), slot-drop
    (``_dl``), count-reset (``_srs``) or named-delay (``_sd<ns>``)
    record, except that a
    late-draw ``dynr_late`` whose after-loop copy they name stays
    routed as the record that copy is made from (on B200 every chunk-order ``"late"`` band at 4096 and every one at
    7168 is a ``"cta_end"`` band, so its board selects the copy alone), and a program of :data:`KEPT_PROGRAMS` stays
    routed beside the form that took it over.  A size an architecture does not
    route has ``"chunk"`` bands alone (a ``"slab"`` band would name a slab-fastest program that has no record there)."""
    for hidden, by_arch in nd.BWD_SLAB_ORDER.items():
        for arch, bands in by_arch.items():
            if hidden not in _arch_sizes(arch):
                assert {order for _bound, order in bands} == {"chunk"}, (
                    arch,
                    hidden,
                    bands,
                )
    checked = 0
    for arch in det.ARCHES:
        for hidden in _arch_sizes(arch):
            what = (arch, hidden)
            slabs = [
                name
                for name in nd.route_modules(arch, hidden, "bwd_finish")
                if nd.MODULES[name]["role"] == "bwd_slab"
            ]
            routed = {
                nd.MODULES[name]["select_rule"]["program"]: name for name in slabs
            }
            assert len(routed) == len(slabs), (what, slabs)
            possible = _possible_programs(arch, hidden)
            assert possible <= set(routed), (what, sorted(possible - set(routed)))
            for program, name in routed.items():
                assert name == _record_of(program, hidden), (what, name)
                if (
                    program.removesuffix("_red").endswith("_os")
                    or program.startswith("lpt")
                    or program.endswith(("_red", "_late", "_cf", "_w3", "_fs", "_srs"))
                    or "_dxw" in program
                    or "_en_" in program
                    or "_dl_" in program
                    or re.search(r"_sd\d+$", program)
                ):
                    assert (
                        program in possible
                        or f"{program}_cf" in possible
                        or (
                            program in ("dynr_late", "dynr_late_cf", "dynr_en_late_cf", "dynr_en_late_srs")
                            and bool({"dynr_en_late_cf_fs", "dynr_en_late_cf_fs_sd0"} & possible)
                        )
                        or KEPT_PROGRAMS.get(program) in possible
                    ), (what, name, sorted(possible))
                    checked += 1
    assert checked


@pytest.mark.cpu_only
def test_selection_refuses_a_column_slab_the_route_lacks(monkeypatch) -> None:
    """A call whose column-slab program has no record on its route (here ``lpt_os`` on sm_103a at hidden 5120, whose
    route holds ``dynr`` and ``dynr_os``) is a ``ValueError`` of the ``bwd_finish`` selection, never a backward
    without the column slab; the other kinds select as before."""
    arch, sm, hidden, T = "sm_103a", 152, 5120, 2049
    before = {
        kind: nd.selected_modules(arch, hidden, kind, rows=T, sm_count=sm)
        for kind in det.KINDS
    }
    assert _lpt_os(hidden) not in nd.route_modules(arch, hidden, "bwd_finish")
    monkeypatch.setattr(nd, "bwd_slab_atomic_program", lambda *_args, **_kw: "lpt_os")
    with pytest.raises(ValueError, match="selects 0 column-slab records"):
        nd.selected_modules(arch, hidden, "bwd_finish", rows=T, sm_count=sm)
    for kind in det.KINDS:
        if kind != "bwd_finish":
            assert (
                nd.selected_modules(arch, hidden, kind, rows=T, sm_count=sm)
                == before[kind]
            ), kind


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
def test_selection_pairs_the_count_reset(monkeypatch, deterministic_algorithms: bool) -> None:
    """The column slab that counts its units on arrival-count word 127 (``_srs``) runs only with the fn split that
    stores 0 there (``_srs``), and that fn split only with it, in both directions: on GB300 (sm_103a with 152 SMs),
    with and without ``deterministic_algorithms``, the ``bwd_finish`` selection at 7168 holds ``dep_srs`` with
    ``dynr_en_late_srs`` at 257, 320 and 576 tokens and with ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` at 448, and ``dep``
    with ``dynr_dl_dxw_sd0`` at 577 and 640 and with the column slab of :func:`_program_at` (no ``_srs``) at 256; at
    5120 the ``bwd_finish`` and ``bwd_finish_handoff`` selections hold ``dep_srs`` with ``lpt_en_srs`` at 449, 512,
    513 and 576 tokens and ``dep`` with the column slab of :func:`_program_at` (no ``_srs``) at 448 and 577; a fn
    split rule that names the plain ``"dep"`` at a paired token count or
    ``"dep_srs"`` at a plain one makes the selection a ``ValueError``, never a column slab without its reset or a
    reset without its column slab."""
    arch, sm = "sm_103a", 152
    cases = (
        (7168, "bwd_finish", (448,), _slab_en_dxw_xrb_xfb_ues_srs_sd0(7168)),
        (7168, "bwd_finish", (256, 384), None),
        (7168, "bwd_finish", (576, 577, 640), _slab_dl_dxw_sd0(7168)),
        (5120, "bwd_finish", (256, 384, 448), _slab_en_dxw_xrb_xfb_ues_srs_sd0(5120)),
        (5120, "bwd_finish", (449, 512, 513, 576), _lpt_en_srs(5120)),
        (5120, "bwd_finish", (128, 577), None),
        (5120, "bwd_finish_handoff", (256, 448), _slab_en_dxw_xrb_xfb_ues_srs_sd0(5120)),
        (5120, "bwd_finish_handoff", (449, 576), _lpt_en_srs(5120)),
        (5120, "bwd_finish_handoff", (128, 577), None),
    )

    def select(hidden: int, kind: str, T: int) -> tuple:
        return nd.selected_modules(
            arch, hidden, kind, rows=T, sm_count=sm, deterministic_algorithms=deterministic_algorithms
        )

    selected = {}
    for hidden, kind, token_counts, slab in cases:
        for T in token_counts:
            names = select(hidden, kind, T)
            want = _record_of(_program_at(T, sm, arch, hidden, deterministic_algorithms, kind), hidden)
            assert want == (slab or want), (hidden, kind, T, want)
            paired = "_srs" in want
            assert paired == (_reset_want((arch, sm, hidden), T) == "split"), (hidden, kind, T, want)
            split = _srs_split(arch, hidden) if paired else _split_at(T, sm, arch, hidden, deterministic_algorithms)
            assert names[-2:] == (split, want), (hidden, kind, T, names)
            selected[hidden, kind, T] = (names, paired)
    rule = nd.fn_split_bwd_program
    for (hidden, kind, T), (names, paired) in selected.items():
        wrong = "dep" if paired else "dep_srs"
        monkeypatch.setattr(nd, "fn_split_bwd_program", lambda *_args, _wrong=wrong, **_kw: _wrong)
        with pytest.raises(ValueError, match="slab_cnt word 127"):
            select(hidden, kind, T)
        monkeypatch.setattr(nd, "fn_split_bwd_program", rule)
        assert select(hidden, kind, T) == names, (hidden, kind, T)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_pdl_follows_the_deterministic_edges(arch: str, sm: int) -> None:
    """``PDL_EDGES`` = the deterministic edges without ``K7->K8``, the column slab's stems
    ``cake_mhc_train_bwd_slab_fold`` and ``cake_mhc_train_bwd_slab_red`` on ``K6->K7`` (every form and size);
    ``PDL_OFF_BANDS`` = the deterministic bands of every hidden size without ``K7->K8`` (one table: the deterministic
    package's per-size tables differ only
    in their K7->K8 cells; test_host_rules_are_copies_of_the_deterministic_ones).  On every path and
    token count (the counts of record and every band boundary) the ``enable_pdl`` without an SM count of the
    column-slab records of each hidden size reads the bands of :func:`_pdl_cell` without an SM count: every
    deterministic column-slab record's value of the route of that size where no ``(arch, None, hidden)`` cell holds
    the column slab's edge (the bands with an SM count: :func:`test_pdl_band_overrides_by_board`; the sm_107a cell:
    :func:`test_pdl_sm107a_column_slab_keeps_pdl_on`), the fn splits take no per-call argument (their attribute is
    static), and every copied record reads the deterministic value."""
    expected_edges = {
        _renamed(stem): edge
        for stem, edge in det.PDL_EDGES.items()
        if edge != "K7->K8" and not stem.endswith("bwd_slab")
    }
    expected_edges[ND_PREFIX + "bwd_slab_fold"] = "K6->K7"
    expected_edges[ND_PREFIX + "bwd_slab_red"] = "K6->K7"
    assert expected_edges == nd.PDL_EDGES
    assert "K7->K8" in set(det.PDL_EDGES.values())
    assert {
        a: {edge: bands for edge, bands in edges.items() if edge != "K7->K8"}
        for a, edges in det.PDL_OFF_BANDS.items()
    } == nd.PDL_OFF_BANDS
    sizes = _arch_sizes(arch)
    # per hidden size: (this package's column-slab records, its atomic fn split, the deterministic column slabs)
    slabs = {
        hidden: (
            _slabs(arch, hidden),
            _route_splits(arch, hidden),
            [
                n
                for n in det.route_modules(arch, hidden, "bwd_finish")
                if _det_role(n) == "bwd_slab"
            ],
        )
        for hidden in sizes
    }
    for hidden, (names, _splits, det_slabs) in slabs.items():
        assert det_slabs, (arch, hidden)
        for name in names:
            assert nd.pdl_edge(nd.MODULES[name]["library"]) == "K6->K7", name
    boundaries = set()
    for bands in det.PDL_OFF_BANDS.get(arch, {}).get("K6->K7", {}).values():
        for above, at_most in bands:
            boundaries |= {above, above + 1}
            if at_most is not None:
                boundaries |= {at_most, at_most + 1}
    copied = [
        n
        for route in DET_ROUTES[arch].values()
        for n in route
        if not _dropped(n) and _det_role(n) != "fn_split_bwd"
    ]
    for T in sorted(set(T_VALUES) | {t for t in boundaries if t > 0}):
        for path in det.PDL_PATHS:
            det_value = _pdl_value(
                T, det.PDL_OFF_BANDS.get(arch, {}).get("K6->K7", {}).get(path, ())
            )
            for hidden, (names, splits, det_slabs) in slabs.items():
                value = _pdl_value(T, _pdl_cell(arch, None, hidden, "K6->K7", path))
                for name in names:
                    assert nd.enable_pdl(name, T, arch, path) == value, (T, path, name)
                for name in det_slabs:
                    assert det.enable_pdl(name, T, arch, path) == det_value, (
                        T,
                        path,
                        name,
                    )
                own = PDL_OVERRIDES.get((arch, None, hidden), {}).get("K6->K7", {})
                if own.get(path) is None:
                    assert value == det_value, (T, path, hidden)
                for split in splits:
                    assert nd.enable_pdl(split, T, arch, path) == 1, (T, path, split)
            for name in copied:
                assert nd.enable_pdl(_renamed(name), T, arch, path) == det.enable_pdl(
                    name, T, arch, path
                ), (T, path, name)
    with pytest.raises(ValueError):
        nd.enable_pdl(SLAB, 1, arch, "sideways")


# This package's own PDL bands of record (``cake_jit.PDL_BAND_OVERRIDES``, measured on B200 with 148 SMs, on GB200
# with 152 SMs and on GB300 with 152 SMs).  B200: the collapse (``K1->K3``, forward) and the backward prepare
# (``K1->K5``, checkpointed backward) off in (2944, 3456] beside the deterministic (4096, 8192] at every hidden size,
# and the column slab (``K6->K7``, checkpointed backward) per hidden size.  GB200: the collapse and the backward
# prepare off in (2944, 3584] beside the deterministic (4096, 8192] at every hidden size, and the column slab per
# hidden size, open above at 7168.  GB300: the column slab (checkpointed backward) per hidden size, open above at 5120
# and 7168.  sm_107a (every SM count and none, hidden 4096): the column slab (checkpointed backward) without a band
# in place of the deterministic column slab's band.  Every other board (B300: sm_103a with 148 SMs) and every other
# edge of sm_107a keeps the deterministic bands.
PDL_OVERRIDES = {
    ("sm_100a", 148, None): {
        "K1->K3": {"forward": ((2944, 3456), (4096, 8192))},
        "K1->K5": {"checkpoint": ((2944, 3456), (4096, 8192))},
    },
    ("sm_100a", 148, 4096): {"K6->K7": {"checkpoint": ((1024, 2048), (4096, 8192))}},
    ("sm_100a", 148, 5120): {"K6->K7": {"checkpoint": ((1024, 2047),)}},
    ("sm_100a", 148, 7168): {"K6->K7": {"checkpoint": ((896, 8192),)}},
    ("sm_100a", 152, None): {
        "K1->K3": {"forward": ((2944, 3584), (4096, 8192))},
        "K1->K5": {"checkpoint": ((2944, 3584), (4096, 8192))},
    },
    ("sm_100a", 152, 4096): {"K6->K7": {"checkpoint": ((1024, 2159),)}},
    ("sm_100a", 152, 5120): {"K6->K7": {"checkpoint": ((1024, 1984), (7168, 8192))}},
    ("sm_100a", 152, 7168): {"K6->K7": {"checkpoint": ((768, None),)}},
    ("sm_103a", 152, 4096): {"K6->K7": {"checkpoint": ((1151, 2112), (4096, 8192))}},
    ("sm_103a", 152, 5120): {
        "K6->K7": {"checkpoint": ((1087, 1920), (4096, 8192), (24576, None))}
    },
    ("sm_103a", 152, 7168): {"K6->K7": {"checkpoint": ((831, None),)}},
    ("sm_107a", None, 4096): {"K6->K7": {"checkpoint": ()}},
}
# The boards with bands of their own (B200, GB200 and GB300; the sm_107a cell holds no SM count).
PDL_OVERRIDE_BOARDS = {
    (arch, sm) for arch, sm, _hidden in PDL_OVERRIDES if sm is not None
}
# The boards the per-call PDL argument is checked on: the boards of record, GB200 (sm_100a with 152 SMs) and B300
# (sm_103a with 148 SMs).
PDL_BOARDS = (*det.RULES_BOARDS, ("sm_100a", 152), ("sm_103a", 148))
# B200 and GB200 at the band edges and measured token counts: (hidden, or None for every size; edge; path; T; value
# with 148 SMs; value with 152 SMs; deterministic value).
PDL_POINTS = (
    *(
        (None, edge, path, T, b200, gb200, base)
        for edge, path in (("K1->K3", "forward"), ("K1->K5", "checkpoint"))
        for T, b200, gb200, base in ((2944, 1, 1, 1), (2945, 0, 0, 1), (3072, 0, 0, 1), (3456, 0, 0, 1),
                                     (3457, 1, 0, 1), (3584, 1, 0, 1), (3585, 1, 1, 1), (4096, 1, 1, 1),
                                     (4097, 0, 0, 0), (8192, 0, 0, 0), (8193, 1, 1, 1))
    ),
    (4096, "K6->K7", "checkpoint", 1024, 1, 1, 1), (4096, "K6->K7", "checkpoint", 2048, 0, 0, 0),
    (4096, "K6->K7", "checkpoint", 2049, 1, 0, 0), (4096, "K6->K7", "checkpoint", 2144, 1, 0, 0),
    (4096, "K6->K7", "checkpoint", 2159, 1, 0, 0), (4096, "K6->K7", "checkpoint", 2160, 1, 1, 0),
    (4096, "K6->K7", "checkpoint", 4096, 1, 1, 0),
    (4096, "K6->K7", "checkpoint", 4097, 0, 1, 0), (4096, "K6->K7", "checkpoint", 8192, 0, 1, 0),
    (4096, "K6->K7", "checkpoint", 8193, 1, 1, 1),
    (5120, "K6->K7", "checkpoint", 1984, 0, 0, 0), (5120, "K6->K7", "checkpoint", 1985, 0, 1, 0),
    (5120, "K6->K7", "checkpoint", 2047, 0, 1, 0), (5120, "K6->K7", "checkpoint", 2048, 1, 1, 0),
    (5120, "K6->K7", "checkpoint", 7168, 1, 1, 0), (5120, "K6->K7", "checkpoint", 7169, 1, 0, 0),
    (5120, "K6->K7", "checkpoint", 8192, 1, 0, 0), (5120, "K6->K7", "checkpoint", 8193, 1, 1, 1),
    (7168, "K6->K7", "checkpoint", 768, 1, 1, 1), (7168, "K6->K7", "checkpoint", 769, 1, 0, 1),
    (7168, "K6->K7", "checkpoint", 832, 1, 0, 1),
    (7168, "K6->K7", "checkpoint", 896, 1, 0, 1), (7168, "K6->K7", "checkpoint", 897, 0, 0, 1),
    (7168, "K6->K7", "checkpoint", 1024, 0, 0, 1), (7168, "K6->K7", "checkpoint", 8192, 0, 0, 0),
    (7168, "K6->K7", "checkpoint", 8193, 1, 0, 1), (7168, "K6->K7", "checkpoint", 65536, 1, 0, 1),
)  # fmt: skip
# GB300 at the column slab's band edges and measured token counts: (hidden, T, value with 152 SMs, deterministic
# value).
PDL_POINTS_GB300 = (
    (4096, 1025, 1, 1), (4096, 1151, 1, 1), (4096, 1152, 0, 1), (4096, 1536, 0, 1), (4096, 2112, 0, 1),
    (4096, 2113, 1, 1), (4096, 4096, 1, 1), (4096, 4097, 0, 0), (4096, 8192, 0, 0), (4096, 8193, 1, 1),
    (4096, 65536, 1, 1),
    (5120, 1025, 1, 1), (5120, 1087, 1, 1), (5120, 1088, 0, 1), (5120, 1920, 0, 1), (5120, 1921, 1, 1),
    (5120, 4097, 0, 0), (5120, 8193, 1, 1), (5120, 24576, 1, 1), (5120, 24577, 0, 1), (5120, 65536, 0, 1),
    (7168, 768, 1, 1), (7168, 831, 1, 1), (7168, 832, 0, 1), (7168, 4096, 0, 1), (7168, 8192, 0, 0),
    (7168, 8193, 0, 1), (7168, 32768, 0, 1), (7168, 65536, 0, 1),
)  # fmt: skip


def _pdl_cell(arch: str, sm: int | None, hidden: int, edge: str, path: str) -> tuple:
    """The bands of ``edge`` along ``path`` for a launch on ``arch`` with ``sm`` SMs (``None``: no SM count) at
    ``hidden``: the cell of the most specific key of :data:`PDL_OVERRIDES` that holds one (``(arch, sm, hidden)``,
    ``(arch, sm, None)``, ``(arch, None, hidden)``), else the deterministic cell."""
    keys = [(arch, None, hidden)]
    if sm is not None:
        keys = [(arch, sm, hidden), (arch, sm, None), *keys]
    for key in keys:
        cell = PDL_OVERRIDES.get(key, {}).get(edge, {}).get(path)
        if cell is not None:
            return cell
    return det.PDL_OFF_BANDS.get(arch, {}).get(edge, {}).get(path, ())


def _pdl_value(rows: int, bands) -> int:
    """0 when ``rows`` lies inside a band ``(above, at_most]`` of ``bands`` (``at_most`` ``None``: unbounded), 1
    elsewhere."""
    inside = any(
        above < rows and (at_most is None or rows <= at_most)
        for above, at_most in bands
    )
    return 0 if inside else 1


def _runtime_pdl_records(arch: str, hidden: int) -> list[str]:
    """The records of ``arch`` at ``hidden`` whose binding takes the per-call PDL argument."""
    return [
        name
        for name, record in nd.MODULES.items()
        if arch in record["arches"]
        and record["hidden"] == hidden
        and record["launch"]["use_pdl"] == "runtime"
    ]


def _pdl_token_counts(arch: str) -> list[int]:
    """The token counts of record, the benchmark token counts (:data:`LPT_HIDDEN_T`) and every boundary (``above``,
    ``above + 1``, ``at_most``, ``at_most + 1``) of the deterministic bands of ``arch`` and of every override band."""
    boundaries = set()
    for cells in (det.PDL_OFF_BANDS.get(arch, {}), *PDL_OVERRIDES.values()):
        for paths in cells.values():
            for bands in paths.values():
                for above, at_most in bands:
                    boundaries |= {above, above + 1}
                    if at_most is not None:
                        boundaries |= {at_most, at_most + 1}
    return sorted({*T_VALUES, *LPT_HIDDEN_T, *(t for t in boundaries if t > 0)})


@pytest.mark.cpu_only
def test_pdl_band_overrides_are_well_formed() -> None:
    """``PDL_BAND_OVERRIDES`` is the table of record (:data:`PDL_OVERRIDES`) and well formed: each key names a known
    architecture, an SM count (a positive int) or ``None`` and a hidden size the architecture serves or ``None``,
    never both ``None`` (that cell is ``PDL_OFF_BANDS``'s); each cell sits on an edge of ``PDL_EDGES`` and a path of
    ``PDL_PATHS`` and holds sorted, disjoint bands ``(above, at_most]`` of ints with ``0 <= above < at_most``, where
    only the last band may leave ``at_most`` ``None`` (no upper end), or no band where it keeps the attribute on over
    a band of ``PDL_OFF_BANDS``."""
    assert nd.PDL_BAND_OVERRIDES == PDL_OVERRIDES
    assert "PDL_BAND_OVERRIDES" in nd.__all__
    edges = set(nd.PDL_EDGES.values())
    for key, cells in nd.PDL_BAND_OVERRIDES.items():
        arch, sm, hidden = key
        assert arch in nd.ARCHES, key
        assert sm is None or (type(sm) is int and sm > 0), key
        assert hidden is None or hidden in nd.supported_hidden_sizes(arch), key
        assert (sm, hidden) != (None, None), key
        assert cells, key
        for edge, paths in cells.items():
            assert edge in edges and paths, (key, edge)
            for path, bands in paths.items():
                assert path in nd.PDL_PATHS, (key, edge, path)
                assert bands or nd.PDL_OFF_BANDS.get(arch, {}).get(edge, {}).get(
                    path
                ), (key, edge, path)
                last = None
                for i, (above, at_most) in enumerate(bands):
                    assert type(above) is int, (key, edge, bands)
                    if at_most is None:
                        assert i == len(bands) - 1, (key, edge, path, bands)
                    else:
                        assert type(at_most) is int, (key, edge, bands)
                    assert above >= 0, (key, edge, path, bands)
                    assert at_most is None or above < at_most, (key, edge, path, bands)
                    assert last is None or last <= above, (key, edge, path, bands)
                    last = at_most


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), PDL_BOARDS)
def test_pdl_band_overrides_by_board(arch: str, sm: int) -> None:
    """On every board (the boards of record, GB200 and B300), hidden size, path, record that takes the per-call PDL
    argument and token count (:func:`_pdl_token_counts`), ``enable_pdl`` with the board's SM count reads 0 exactly
    inside the bands of :func:`_pdl_cell` and 1 outside, and without an SM count the bands of :func:`_pdl_cell`
    without one: the deterministic bands but under an ``(arch, None, hidden)`` cell (the four-argument value, the
    deterministic record's for the copied records: the collapse and the backward prepare).  Only the boards with bands
    of their own (:data:`PDL_OVERRIDE_BOARDS`: B200 with 148 SMs, GB200 and GB300 with 152) read other values than
    the bands without an SM count; every other board reads the value without an SM count."""
    differs = 0
    for hidden in _arch_sizes(arch):
        names = _runtime_pdl_records(arch, hidden)
        assert names, (arch, hidden)
        for name in names:
            edge = nd.pdl_edge(nd.MODULES[name]["library"])
            assert edge in set(nd.PDL_EDGES.values()), name
            det_name = name.replace(ND_PREFIX, DET_PREFIX)
            copied = det_name in det.MODULES
            for path in nd.PDL_PATHS:
                cell = _pdl_cell(arch, sm, hidden, edge, path)
                base = _pdl_cell(arch, None, hidden, edge, path)
                assert (
                    base == det.PDL_OFF_BANDS.get(arch, {}).get(edge, {}).get(path, ())
                    or (arch, None, hidden) in PDL_OVERRIDES
                ), (hidden, name, path)
                for T in _pdl_token_counts(arch):
                    what = (hidden, name, path, T)
                    value = nd.enable_pdl(name, T, arch, path, sm_count=sm)
                    assert value == _pdl_value(T, cell), what
                    without = nd.enable_pdl(name, T, arch, path)
                    assert without == _pdl_value(T, base), what
                    if copied:
                        assert without == det.enable_pdl(det_name, T, arch, path), what
                    if (arch, sm) not in PDL_OVERRIDE_BOARDS:
                        assert value == without, what
                    differs += value != without
    assert (differs > 0) == ((arch, sm) in PDL_OVERRIDE_BOARDS), differs
    with pytest.raises(ValueError):
        nd.enable_pdl(SLAB, 1, arch, "sideways", sm_count=sm)


@pytest.mark.cpu_only
def test_pdl_band_overrides_at_the_measured_points() -> None:
    """On sm_100a the per-call argument at the band edges and measured token counts (:data:`PDL_POINTS`) of every
    record on the edge, at the point's hidden size (every size for the collapse and the backward prepare): with 148 SMs
    the B200 value, with 152 SMs the GB200 value and without an SM count the deterministic one."""
    arch = "sm_100a"
    for hidden in _arch_sizes(arch):
        by_edge: dict[str, list[str]] = {}
        for name in _runtime_pdl_records(arch, hidden):
            edge = nd.pdl_edge(nd.MODULES[name]["library"])
            by_edge.setdefault(edge, []).append(name)
        edges = {"K1->K3", "K1->K5", "K6->K7"}
        if hidden in nd.handoff_hidden_sizes(arch):
            edges.add("K4->C")  # the pre handoff's standalone collapse: no band, no measured point
        assert set(by_edge) == edges, (hidden, by_edge)
        for size, edge, path, T, b200, gb200, base in PDL_POINTS:
            if size not in (None, hidden):
                continue
            for name in by_edge[edge]:
                what = (hidden, name, path, T)
                assert nd.enable_pdl(name, T, arch, path, sm_count=148) == b200, what
                assert nd.enable_pdl(name, T, arch, path, sm_count=152) == gb200, what
                assert nd.enable_pdl(name, T, arch, path) == base, what


@pytest.mark.cpu_only
def test_pdl_band_overrides_at_the_measured_points_gb300() -> None:
    """On GB300 the per-call argument at the column slab's band edges and measured token counts
    (:data:`PDL_POINTS_GB300`) of every column-slab record at the point's hidden size, on the checkpointed backward:
    with 152 SMs the GB300 value, with 148 SMs (B300) and without an SM count the deterministic one; the forward and
    the backward from saved statistics and the other edges keep the deterministic values."""
    arch = "sm_103a"
    for hidden in _arch_sizes(arch):
        slabs = [
            name
            for name in _runtime_pdl_records(arch, hidden)
            if nd.pdl_edge(nd.MODULES[name]["library"]) == "K6->K7"
        ]
        others = [
            name for name in _runtime_pdl_records(arch, hidden) if name not in slabs
        ]
        assert slabs and others, (hidden, slabs, others)
        points = [p for p in PDL_POINTS_GB300 if p[0] == hidden]
        assert points, hidden
        for _hidden, T, gb300, base in points:
            for name in slabs:
                what = (hidden, name, T)
                assert (
                    nd.enable_pdl(name, T, arch, "checkpoint", sm_count=152) == gb300
                ), what
                assert (
                    nd.enable_pdl(name, T, arch, "checkpoint", sm_count=148) == base
                ), what
                assert nd.enable_pdl(name, T, arch, "checkpoint") == base, what
                for path in ("forward", "backward"):
                    assert nd.enable_pdl(
                        name, T, arch, path, sm_count=152
                    ) == nd.enable_pdl(name, T, arch, path), what
            for name in others:
                for path in nd.PDL_PATHS:
                    assert nd.enable_pdl(
                        name, T, arch, path, sm_count=152
                    ) == nd.enable_pdl(name, T, arch, path), (hidden, name, path, T)


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", (208, 212, 216, None))
def test_pdl_sm107a_column_slab_keeps_pdl_on(sm: int | None) -> None:
    """On sm_107a at hidden 4096 (the size of its cell of ``PDL_BAND_OVERRIDES``; at 5120 and 7168 the column slab
    takes the deterministic bands), with every R200 SM count and without one, every column-slab record of the hidden
    size (the ``bwd_finish`` route's and the two-word one) reads 1 on the checkpointed backward at the edges of the deterministic column slab's
    band (``PDL_OFF_BANDS``, ``K6->K7``, checkpointed backward), inside it, beside it and away from it, where the
    deterministic column slab reads 0 exactly inside that band; on the other paths the column slab, and on every path
    the other records that take the per-call argument (the collapse and the backward prepare), read the deterministic
    values."""
    arch = "sm_107a"
    assert HIDDEN in _arch_sizes(arch)
    band = det.PDL_OFF_BANDS[arch]["K6->K7"]["checkpoint"]
    edges = {
        T for above, at_most in band for T in (above, above + 1, at_most, at_most + 1)
    }
    tokens = sorted(T for T in {1, 2048, 8192, *edges} if T > 0)
    assert any(_pdl_value(T, band) == 0 for T in tokens), band
    slabs = _slabs(arch) + [
        name
        for name in _runtime_pdl_records(arch, HIDDEN)
        if nd.MODULES[name]["role"] == "bwd_slab" and name not in _slabs(arch)
    ]
    det_slabs = [
        n
        for n in det.route_modules(arch, HIDDEN, "bwd_finish")
        if _det_role(n) == "bwd_slab"
    ]
    others = [n for n in _runtime_pdl_records(arch, HIDDEN) if n not in slabs]
    assert slabs and det_slabs and others, (slabs, det_slabs, others)
    for T in tokens:
        det_value = _pdl_value(T, band)
        for name in det_slabs:
            assert det.enable_pdl(name, T, arch, "checkpoint") == det_value, (name, T)
        for name in slabs:
            what = (sm, name, T)
            assert nd.enable_pdl(name, T, arch, "checkpoint", sm_count=sm) == 1, what
            for path in ("forward", "backward"):
                assert nd.enable_pdl(
                    name, T, arch, path, sm_count=sm
                ) == det.enable_pdl(det_slabs[0], T, arch, path), (what, path)
        for name in others:
            det_name = name.replace(ND_PREFIX, DET_PREFIX)
            assert det_name in det.MODULES, name
            for path in nd.PDL_PATHS:
                assert nd.enable_pdl(
                    name, T, arch, path, sm_count=sm
                ) == det.enable_pdl(det_name, T, arch, path), (sm, name, T, path)


# A test table for the order of the keys: one band per key on the column slab's edge of sm_100a.  (sm_100a, 148, 5120)
# holds the forward cell alone, so its checkpoint launches take the next key's cell; no key names 7168 without an SM
# count, so those launches read PDL_OFF_BANDS ((1024, 8192] on the checkpointed backward, no band forward).
PDL_PRECEDENCE_TABLE = {
    ("sm_100a", 148, 4096): {"K6->K7": {"checkpoint": ((100, 200),)}},
    ("sm_100a", 148, None): {"K6->K7": {"checkpoint": ((300, 400),)}},
    ("sm_100a", None, 4096): {"K6->K7": {"checkpoint": ((500, 600),)}},
    ("sm_100a", None, 5120): {"K6->K7": {"checkpoint": ((500, 600),)}},
    ("sm_100a", 148, 5120): {"K6->K7": {"forward": ((700, 800),)}},
}
PDL_PRECEDENCE_T = (150, 350, 550, 750, 2000)
# (SM count, hidden size, path, the per-call argument at each of PDL_PRECEDENCE_T): the key that sets it.
PDL_PRECEDENCE = (
    (148, 4096, "checkpoint", (0, 1, 1, 1, 1)),  # (arch, sm, hidden) before (arch, sm, None) and (arch, None, hidden)
    (148, 5120, "checkpoint", (1, 0, 1, 1, 1)),  # (arch, sm, None) before (arch, None, hidden)
    (148, 5120, "forward", (1, 1, 1, 0, 1)),  # (arch, sm, hidden)
    (148, 7168, "checkpoint", (1, 0, 1, 1, 1)),  # (arch, sm, None)
    (152, 4096, "checkpoint", (1, 1, 0, 1, 1)),  # (arch, None, hidden) with an SM count
    (152, 7168, "checkpoint", (1, 1, 1, 1, 0)),  # PDL_OFF_BANDS
    (None, 4096, "checkpoint", (1, 1, 0, 1, 1)),  # (arch, None, hidden) without an SM count
    (None, 5120, "checkpoint", (1, 1, 0, 1, 1)),  # (arch, None, hidden), not (arch, 148, None)
    (None, 5120, "forward", (1, 1, 1, 1, 1)),  # PDL_OFF_BANDS, not (arch, 148, hidden)
    (None, 7168, "checkpoint", (1, 1, 1, 1, 0)),  # PDL_OFF_BANDS, not (arch, 148, None)
)  # fmt: skip


@pytest.mark.cpu_only
def test_pdl_band_override_precedence(monkeypatch) -> None:
    """The order of the keys of ``PDL_BAND_OVERRIDES`` under a test table (:data:`PDL_PRECEDENCE_TABLE`): per edge and
    path, ``(arch, sm_count, hidden)``, then ``(arch, sm_count, None)``, then ``(arch, None, hidden)``, then
    ``PDL_OFF_BANDS``; a key that holds only another cell of the edge leaves the cell to the next key, and a launch
    without an SM count matches no key with one.  The values of the ``dynr`` column-slab record of each hidden size on
    sm_100a are the literals of :data:`PDL_PRECEDENCE`."""
    arch = "sm_100a"
    names = {4096: SLAB, 5120: f"{SLAB}__h5120", 7168: f"{SLAB}__h7168"}
    monkeypatch.setattr(nd, "PDL_BAND_OVERRIDES", PDL_PRECEDENCE_TABLE)
    for sm, hidden, path, values in PDL_PRECEDENCE:
        name = names[hidden]
        assert nd.MODULES[name]["hidden"] == hidden, name
        got = tuple(
            nd.enable_pdl(name, T, arch, path, sm_count=sm) for T in PDL_PRECEDENCE_T
        )
        assert got == values, (sm, hidden, path, got)


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", (148, 152))
def test_route_plan_passes_the_device_sm_count(monkeypatch, sm: int) -> None:
    """The route plan's per-call PDL argument is ``enable_pdl`` with the device's SM count: on sm_100a with ``sm`` SMs
    (the device's SM count, architecture and module loader replaced: nothing is built or launched), at every hidden
    size, kind, path and token count inside or beside the B200 bands, the launch of every record that takes the
    argument carries ``enable_pdl(name, T, arch, path, sm_count=sm)``, and no other launch carries one; with 148 SMs
    (B200) and with 152 SMs (GB200) some of these values differ from the value without an SM count."""
    arch = "sm_100a"

    class _Module:
        def __getattr__(self, entry: str) -> str:
            return entry

    monkeypatch.setattr(nd, "sm_count", lambda _index: sm)
    monkeypatch.setattr(nd, "device_arch", lambda _index: arch)
    monkeypatch.setattr(nd, "load", lambda _name, _arch: _Module())
    monkeypatch.setattr(pkg, "_PLANS", {})
    checked = differs = 0
    for hidden in _arch_sizes(arch):
        for T in (800, 1500, 3000, 6000):
            for kind in nd.KINDS:
                names = nd.selected_modules(arch, hidden, kind, rows=T, sm_count=sm)
                for path in nd.PDL_PATHS:
                    plan = pkg._route_plan(arch, kind, T, hidden, 0, path)
                    for name, launch in zip(names, plan, strict=True):
                        record = nd.MODULES[name]
                        positions = [
                            i
                            for i, (arg_kind, _) in enumerate(record["arg_plan"])
                            if arg_kind == "launch"
                        ]
                        if record["launch"]["use_pdl"] != "runtime":
                            assert not positions, name
                            continue
                        (position,) = positions
                        value = launch.template[position]
                        what = (hidden, T, kind, path, name)
                        assert value == nd.enable_pdl(
                            name, T, arch, path, sm_count=sm
                        ), what
                        differs += value != nd.enable_pdl(name, T, arch, path)
                        checked += 1
    assert checked
    assert differs > 0, differs


# ----------------------------------------------------------------------------------------------------------------
# Workspaces


def _round256(n: int) -> int:
    return 256 * (-(-n // 256))


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_workspace_holds_the_deterministic_regions_and_the_fold_regions(
    arch: str, sm: int
) -> None:
    """At every hidden size of the board's architecture: ``fwd`` is the deterministic forward workspace; ``bwd`` is the
    ticket region (offset 0), the column slab's arrival counts ``slab_cnt`` (``SLAB_CNT_WORDS`` uint32 at offset 256:
    with the ticket region the zero prefix of ``ZERO_PREFIX_BYTES`` at every token count and hidden size), the
    deterministic regions but the per-chunk partials ``dfn_part`` -- ``fnTp``, ``dzp``, ``tokp`` and the parameter
    region (the per-CTA partials ``[G6, 32]``, the group rows ``[56, ceil(T / 8)]`` inside ``BWD_ROW_BANDS``) -- with
    their deterministic sizes, dtypes and shapes, each ``ZERO_PREFIX_BYTES - 256`` bytes past its deterministic offset,
    and last the per-chunk ``dfn`` slot pairs ``dfn_slot`` (``2 x min(32, ceil(T / 64)) x 24 x 4H`` FP32, two planes of
    at least the deterministic ``P x 24 x 4H`` partials); the total is the deterministic total less the rounded
    ``dfn_part`` bytes plus the two regions, above the deterministic total at every token count; ``T == 0`` has no
    regions."""
    assert set(nd.WORKSPACE_REGIONS) == set(det.WORKSPACE_REGIONS) == {"fwd", "bwd"}
    assert nd.WORKSPACE_REGIONS["fwd"] == det.WORKSPACE_REGIONS["fwd"]
    det_bwd = det.WORKSPACE_REGIONS["bwd"]
    assert det_bwd[0]["name"] == "ticket" and det_bwd[-1]["name"] == "dfn_part"
    assert nd.SLAB_CNT_WORDS == SLAB_CNT_WORDS
    assert 4 * det.TICKET_WORDS + 4 * SLAB_CNT_WORDS == ZERO_PREFIX_BYTES
    assert max(hidden // det.SLAB_D for hidden in HIDDEN_SIZES) <= SLAB_CNT_WORDS
    assert nd.WORKSPACE_REGIONS["bwd"] == [
        det_bwd[0],
        {"dtype": "uint32", "name": "slab_cnt", "shape": [SLAB_CNT_WORDS]},
        *det_bwd[1:-1],
        {"dtype": "float32", "name": "dfn_slot", "shape": ["slot_parts", 24, "n"]},
    ]
    assert nd.WORKSPACE_OF_KIND == det.WORKSPACE_OF_KIND
    shift = ZERO_PREFIX_BYTES - 4 * det.TICKET_WORDS
    for hidden, T in ((h, T) for h in _arch_sizes(arch) for T in det.RULES_T_VALUES):
        what = (hidden, T)
        assert nd.workspace_regions(
            "fwd", T, sm, arch, hidden
        ) == det.workspace_regions("fwd", T, sm, arch, hidden), what
        layout = nd.workspace_regions("bwd", T, sm, arch, hidden)
        reference = det.workspace_regions("bwd", T, sm, arch, hidden)
        assert layout["total_bytes"] == nd.workspace_bytes(
            "bwd", T, sm, arch, hidden
        ), what
        if T == 0:
            assert layout == {"regions": {}, "total_bytes": 0}
            continue
        names = list(reference["regions"])
        assert names[-1] == "dfn_part", what
        assert list(layout["regions"]) == [
            names[0],
            "slab_cnt",
            *names[1:-1],
            "dfn_slot",
        ], what
        assert layout["regions"]["ticket"] == reference["regions"]["ticket"], what
        assert layout["regions"]["ticket"]["offset"] == 0
        assert layout["regions"]["ticket"]["bytes"] == 4 * det.TICKET_WORDS
        assert layout["regions"]["slab_cnt"] == {
            "offset": 4 * det.TICKET_WORDS,
            "bytes": 4 * SLAB_CNT_WORDS,
            "dtype": "uint32",
            "shape": (SLAB_CNT_WORDS,),
        }, what
        for name in names[1:-1]:
            region = reference["regions"][name]
            assert layout["regions"][name] == {
                **region,
                "offset": region["offset"] + shift,
            }, (what, name)
        plan = det.host_plan(T, sm, arch, hidden)
        assert layout["regions"]["param_partial"]["shape"] == (
            (det.PARAM_ROW_COLS, plan["groups"])
            if plan["group_rows"]
            else (plan["chunks"], det.PARAM_COLS)
        ), what
        part = reference["regions"]["dfn_part"]
        parts = det.k7_chunks(T, sm, hidden=hidden)[0]
        assert part["shape"] == (parts, 24, 4 * hidden), what
        slots = layout["regions"]["dfn_slot"]
        slot_parts = min(32, -(-T // det.SLAB_TILE_T))
        assert slot_parts >= parts, what
        assert slots["offset"] == part["offset"] + shift, what
        assert slots["dtype"] == "float32", what
        assert slots["shape"] == (slot_parts, 24, 4 * hidden), what
        assert slots["bytes"] == slot_parts * 24 * 4 * hidden * 4, what
        assert layout["total_bytes"] == (
            reference["total_bytes"]
            - _round256(part["bytes"])
            + shift
            + _round256(slots["bytes"])
        ), what
        assert layout["total_bytes"] > reference["total_bytes"], what
        assert layout["total_bytes"] % 256 == 0, what
    with pytest.raises(ValueError):
        nd.workspace_regions("bwd", -1, sm, arch)
    with pytest.raises(ValueError):
        nd.workspace_regions("dfn", 1, sm, arch)
    with pytest.raises(ValueError):
        nd.workspace_regions("bwd", 1, sm, arch, 6144)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_workspace_envelope_covers_every_smaller_token_count(
    arch: str, sm: int
) -> None:
    """At every hidden size of the board's architecture: ``workspace_bytes_upto("bwd", T)`` is non-decreasing, at
    least the exact size of every token count up to ``T`` and above the deterministic envelope (a buffer of the
    deterministic sizing does not hold this package's layout); 0 at ``T == 0``; the forward envelope is the
    deterministic one.  Every token count below 4200 at hidden 4096, every seventh at 5120 and 7168."""
    for hidden in _arch_sizes(arch):
        previous = 0
        for T in range(1, 4200, 1 if hidden == HIDDEN else 7):
            what = (hidden, T)
            envelope = nd.workspace_bytes_upto("bwd", T, sm, arch, hidden)
            assert envelope >= previous, what
            assert envelope >= nd.workspace_bytes("bwd", T, sm, arch, hidden), what
            assert envelope > det.workspace_bytes_upto("bwd", T, sm, arch, hidden), what
            previous = envelope
        assert nd.workspace_bytes_upto("bwd", 0, sm, arch, hidden) == 0
        for rows in (64, 65, 1000, 2049, 8192, 16263, 20001, 65536):
            what = (hidden, rows)
            envelope = nd.workspace_bytes_upto("bwd", rows, sm, arch, hidden)
            assert envelope > det.workspace_bytes_upto("bwd", rows, sm, arch, hidden), (
                what
            )
            assert nd.workspace_bytes_upto(
                "fwd", rows, sm, arch, hidden
            ) == det.workspace_bytes_upto("fwd", rows, sm, arch, hidden), what
            for T in sorted(
                {t for t in det.RULES_T_VALUES if t <= rows}
                | {rows, rows - 1, (rows + 1) // 2}
            ):
                assert envelope >= nd.workspace_bytes("bwd", T, sm, arch, hidden), (
                    what,
                    T,
                )


# ----------------------------------------------------------------------------------------------------------------
# Host rules and route glue


# The constants and tables of the host rules (the deterministic package's values, copied).
_SHARED_TABLES = (
    "ARCHES", "ARCH_BY_CAPABILITY", "KINDS", "STREAMS", "HIDDEN", "HIDDEN_TOTAL", "MAPPING_ROWS", "N_PAD", "PIECES",
    "SLAB_D", "TILE_T", "SLAB_TILE_T", "RMS_EPS", "HC_EPS", "SINKHORN_ITERS", "SINKHORN_ITERS_MAX", "STATS_COLS",
    "GSTATS_COLS", "TOKP_COLS", "DZP_COLS", "PARAM_COLS", "PARAM_ROW_COLS", "TOKEN_GROUP", "TICKET_WORDS",
    "STATS_LAYOUT", "GSTATS_LAYOUT", "TOKP_LAYOUT", "PARAM_LAYOUT", "RULES_SM_COUNTS", "RULES_BOARDS",
    "RULES_T_VALUES", "PK_BANDS", "FN_SPLIT_PROGRAM", "FN_SPLIT_GRID", "FWD_MAP_PRODUCTION", "FWD_MAP_BANDS",
    "FWD_MAP_FIT", "FWD_MAP_CLAIM", "FWD_MAP_XNRM", "FWD_COEF_REGIMES", "BWD_TOKEN_PROGRAM", "BWD_TOKEN_REGIMES",
    "BWD_TOKEN_BANDS", "BWD_ROW_BANDS", "K5_GRID_BANDS", "K5_FORM_BANDS", "K5_FORM_ROWS", "FWD_FINISH_PROGRAM",
    "FWD_FINISH_ROWS", "FWD_FINISH_COL_SPLIT", "K3_TILING", "K6_CTAS_PER_SM", "PDL_PATHS", "SELECT_RULE_KINDS",
    "RUN_TIME_ITERS_ROLES",
)  # fmt: skip
# The deterministic column-slab and reduction rules, absent here (BWD_DPL_BANDS / BWD_DPL_SLABS: the bands and the
# column-slab programs of their L2-hint forms).
_DROPPED_RULES = (
    "BWD_SLAB_PROGRAM", "BWD_SLAB_BANDS", "BWD_SLAB_FIT", "BWD_REDUCE_PROGRAM", "BWD_REDUCE_REGIMES",
    "BWD_REDUCE_PARTS", "BWD_REDUCE_GRID", "BWD_DPL_BANDS", "BWD_DPL_SLABS", "bwd_slab_program",
    "bwd_reduce_program", "bwd_reduce_grid",
)  # fmt: skip
# This package's own column-slab rule, absent from the deterministic registry.
_OWN_RULES = (
    "BWD_SLAB_LPT",
    "BWD_SLAB_LPT_HIDDEN",
    "BWD_SLAB_ORDER",
    "BWD_SLAB_ORDER_OVERRIDES",
    "BWD_SLAB_LPT_OVERRIDES",
    "BWD_SLAB_DRAW_OVERRIDES",
    "BWD_SLAB_FOLD_AT_OVERRIDES",
    "BWD_SLAB_ARRIVAL_OVERRIDES",
    "BWD_SLAB_ARRIVAL_KINDS",
    "BWD_SLAB_FIRST_UNIT_OVERRIDES",
    "BWD_SLAB_DX_STORE_OVERRIDES",
    "BWD_SLAB_X_STAGE_OVERRIDES",
    "BWD_SLAB_UNIT_END_OVERRIDES",
    "BWD_SLAB_RESET_OVERRIDES",
    "BWD_SLAB_STORE_DELAY_OVERRIDES",
    "FN_SPLIT_CHAIN_OVERRIDES",
    "lpt_chunks",
    "bwd_slab_order",
    "bwd_slab_draw",
    "bwd_slab_fold_at",
    "bwd_slab_arrival",
    "bwd_slab_first_unit",
    "bwd_slab_dx_store",
    "bwd_slab_x_stage",
    "bwd_slab_unit_end",
    "bwd_slab_reset",
    "bwd_slab_store_delay",
    "bwd_slab_atomic_program",
    "fn_split_bwd_program",
    "slab_plan",
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_host_rules_are_copies_of_the_deterministic_ones(arch: str, sm: int) -> None:
    """The constants and tables of the host rules equal the deterministic ones (the group-row table and constants,
    ``GROUP_ROW_RULES``, included); the rule functions are this package's own objects with the deterministic outputs
    on every token count of record (the host plan with the column slab's :data:`FOLD_KEYS` added:
    :func:`_fold_plan`); the deterministic column-slab and reduction rules are absent and ``PROGRAM_RULES`` drops
    them for this package's column-slab rule (``bwd_slab_atomic_program``, with ``BWD_SLAB_LPT``,
    ``BWD_SLAB_LPT_HIDDEN``, ``BWD_SLAB_ORDER``, ``BWD_SLAB_ORDER_OVERRIDES``, ``BWD_SLAB_LPT_OVERRIDES``,
    ``lpt_chunks``, ``bwd_slab_order`` and ``slab_plan``: none of them in the deterministic registry); a rules row is
    the deterministic row without its column-slab and reduction program columns, with this package's backward
    workspace bytes."""
    for name in _SHARED_TABLES:
        assert getattr(nd, name) == getattr(det, name), name
    # The hidden sizes: the deterministic ones; the per-size table names are the deterministic ones without the
    # column-slab and reduction tables (BWD_ROW_BANDS kept) and without PDL_OFF_BANDS, and the tables of each size
    # other than 4096 the deterministic tables of those names (the tables of record above are the H 4096 ones).
    # The deterministic PDL_OFF_BANDS of every size (4096 included) is this package's one table plus the K7->K8
    # cells, an edge this package does not have.
    assert tuple(nd.HIDDEN_SIZES) == tuple(det.HIDDEN_SIZES) == HIDDEN_SIZES
    dropped = (*_DROPPED_RULES, "PDL_OFF_BANDS")
    kept = tuple(name for name in det.H_TABLE_NAMES if name not in dropped)
    for hidden in HIDDEN_SIZES:
        without_k7_k8 = {
            a: {edge: bands for edge, bands in edges.items() if edge != "K7->K8"}
            for a, edges in det._tab("PDL_OFF_BANDS", hidden).items()
        }
        assert without_k7_k8 == nd.PDL_OFF_BANDS, hidden
    assert "BWD_ROW_BANDS" in kept
    assert kept == nd.H_TABLE_NAMES
    assert HIDDEN not in det.H_TABLES and set(det.H_TABLES) == set(NEW_HIDDEN_SIZES)
    assert {
        hidden: {name: det.H_TABLES[hidden][name] for name in nd.H_TABLE_NAMES}
        for hidden in NEW_HIDDEN_SIZES
    } == nd.H_TABLES
    for name in _DROPPED_RULES:
        assert hasattr(det, name) and not hasattr(nd, name), name
    for name in GROUP_ROW_RULES:
        assert hasattr(det, name) and hasattr(nd, name), name
    for name in _OWN_RULES:
        assert hasattr(nd, name) and not hasattr(det, name), name
    own_rules = (
        *(rule for rule in det.PROGRAM_RULES if rule not in _DROPPED_RULES),
        "bwd_slab_atomic_program",
        SPLIT_RULE,
    )
    assert own_rules == nd.PROGRAM_RULES
    for name in (
        "host_plan",
        "k1_units",
        "k7_chunks",
        "k6_grid",
        "t_pad",
        "bwd_group_rows",
        "bwd_token_program",
        "selected_modules",
        "enable_pdl",
    ):
        assert getattr(nd, name) is not getattr(det, name), name
    for layout in (0, 1):
        assert nd.fn_split_program(arch, layout) == det.fn_split_program(arch, layout)
        assert nd.fn_split_grid(arch, layout) == det.fn_split_grid(arch, layout)
    assert nd.fwd_finish_program(arch) == det.fwd_finish_program(arch)
    dropped_columns = {"bwd_slab_program", "bwd_reduce_program", "bwd_reduce_grid"}
    for T in det.RULES_T_VALUES:
        row, reference = nd.rules_row(T, sm, arch), det.rules_row(T, sm, arch)
        assert dropped_columns <= set(reference) and not dropped_columns & set(row), T
        expected = {k: v for k, v in reference.items() if k not in dropped_columns}
        expected["bwd_workspace_bytes"] = nd.workspace_bytes("bwd", T, sm, arch)
        assert row == expected, T
        if T == 0:
            continue
        assert nd.host_plan(T, sm, arch) == _board_plan(T, sm, arch), T
        for rule in (
            "fwd_map_program",
            "fwd_coef_program",
            "bwd_group_rows",
            "bwd_token_program",
            "k5_program",
            "k5_grid",
        ):
            assert getattr(nd, rule)(T, sm, arch) == getattr(det, rule)(T, sm, arch), (
                rule,
                T,
            )
        assert nd.k7_chunks(T, sm) == det.k7_chunks(T, sm), T
        assert nd.k6_grid(T, sm) == det.k6_grid(T, sm), T


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_host_rules_at_the_new_hidden_sizes(arch: str, sm: int) -> None:
    """At hidden 5120 and 7168 on every board (the rules are functions of the size's tables; sm_107a routes neither
    size): a rules row is the deterministic row without its column-slab and reduction program columns, with this
    package's backward workspace bytes and the column slab's chunks of the board (``P``, ``k7_units``, ``k7_grid``,
    ``rows_per_chunk``: :func:`_chunks_at`, the deterministic chunks but in a band of :data:`PARTS_CELLS`), on every
    token count of record and at the edges of :data:`PARTS_EDGES`; the host plan and every copied rule give the
    deterministic outputs (the host plan with the column slab's :data:`FOLD_KEYS` and those chunks:
    :func:`_board_plan`); the per-size
    tables are read through ``_tab`` (a size it does not spell is a ``KeyError``, never the H 4096 value; the column
    slab's ``BWD_SLAB_LPT`` / ``BWD_SLAB_LPT_HIDDEN`` / ``BWD_SLAB_ORDER`` and its board cells
    ``BWD_SLAB_ORDER_OVERRIDES`` / ``BWD_SLAB_LPT_OVERRIDES`` are no per-size tables of ``_tab``).
    ``rules_table()`` holds the H 4096 rows, then each other size's."""
    dropped_columns = {"bwd_slab_program", "bwd_reduce_program", "bwd_reduce_grid"}
    for hidden in NEW_HIDDEN_SIZES:
        for name in nd.H_TABLE_NAMES:
            assert nd._tab(name, hidden) is nd.H_TABLES[hidden][name], (hidden, name)
        for layout in (0, 1):
            assert nd.fn_split_program(arch, layout, hidden) == det.fn_split_program(
                arch, layout, hidden
            )
            assert nd.fn_split_grid(arch, layout, hidden) == det.fn_split_grid(
                arch, layout, hidden
            )
        assert nd.fwd_finish_program(arch, hidden) == det.fwd_finish_program(
            arch, hidden
        )
        for T in (*det.RULES_T_VALUES, *PARTS_EDGES.get((arch, sm, hidden), ())):
            what = (hidden, T)
            row = nd.rules_row(T, sm, arch, hidden)
            reference = det.rules_row(T, sm, arch, hidden)
            expected = {k: v for k, v in reference.items() if k not in dropped_columns}
            expected["bwd_workspace_bytes"] = nd.workspace_bytes(
                "bwd", T, sm, arch, hidden
            )
            if T:
                chunks = _chunks_at(T, sm, arch, hidden)
                expected.update(zip(("P", "k7_units", "k7_grid", "rows_per_chunk"), chunks, strict=True))
                assert (chunks == det.k7_chunks(T, sm, hidden=hidden)) == (
                    _parts_want((arch, sm, hidden), T) is None
                ), what
            assert row == expected, what
            if T == 0:
                continue
            assert nd.host_plan(T, sm, arch, hidden) == _board_plan(T, sm, arch, hidden), what
            for rule in (
                "fwd_map_program",
                "fwd_coef_program",
                "bwd_group_rows",
                "bwd_token_program",
                "k5_program",
                "k5_grid",
            ):
                assert getattr(nd, rule)(T, sm, arch, hidden) == getattr(det, rule)(
                    T, sm, arch, hidden
                ), (rule, what)
            assert nd.k7_chunks(T, sm, hidden=hidden) == det.k7_chunks(
                T, sm, hidden=hidden
            ), what
            assert nd.k6_grid(T, sm, hidden, arch) == det.k6_grid(
                T, sm, hidden, arch
            ), what
            assert nd.k3_grid(T, hidden) == det.k3_grid(T, hidden), what
    for name in nd.H_TABLE_NAMES:
        assert nd._tab(name, HIDDEN) is getattr(nd, name), name
        with pytest.raises(KeyError):
            nd._tab(name, 6144)
    for name in (
        "BWD_SLAB_LPT",
        "BWD_SLAB_LPT_HIDDEN",
        "BWD_SLAB_ORDER",
        "BWD_SLAB_ORDER_OVERRIDES",
        "BWD_SLAB_LPT_OVERRIDES",
    ):
        for hidden in HIDDEN_SIZES:
            with pytest.raises(KeyError):
                nd._tab(name, hidden)
    # the token owner's resident CTAs per SM per architecture (G6 = min(K6_CTAS_PER_SM x SMs, ceil(T / 8))): two at
    # 5120, one at 7168 (two on sm_107a, in its oversized shared-memory mode)
    assert nd._tab("K6_CTAS_PER_SM", 5120) == {"sm_100a": 2, "sm_103a": 2, "sm_107a": 2}
    assert nd._tab("K6_CTAS_PER_SM", 7168) == {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2}
    with pytest.raises(ValueError):
        nd.k6_grid(4096, 212, 7168)  # the count differs by architecture there: name it
    table = nd.rules_table()
    per_size = len(set(det.RULES_T_VALUES)) * len(det.RULES_BOARDS)
    assert [row["hidden"] for row in table] == [
        hidden for hidden in HIDDEN_SIZES for _ in range(per_size)
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("arch", "sm"),
    [board for board in det.RULES_BOARDS if board[0] in NEW_HIDDEN_ARCHES],
)
def test_launch_grids_at_the_new_hidden_sizes(arch: str, sm: int, monkeypatch) -> None:
    """At hidden 5120 and 7168, on every token count of record, every record a call selects launches the grid of the
    deterministic record it copies or replaces: a copy the renamed deterministic record's grid, the atomic fn split
    the deterministic backward split's fixed grid (the rules row's ``fn_split_grid_t``: 320 / 448 CTAs), the column
    slab's ``dynr`` / ``dynr_os`` record ``min(SMs, H / 64 x P)`` CTAs, the deterministic ``dynr`` record's grid (the
    rules row's ``k7_grid``), and its ``lpt`` / ``lpt_os`` record, where the call selects it, ``min(SMs, H / 64 x
    lpt_parts)`` CTAs over the size's slabs (:func:`test_forced_geometry_is_read_at_call_time` checks that
    ``launch_grid`` reads the record's hidden size)."""
    for module in (nd, det):
        monkeypatch.setattr(module, "sm_count", lambda _index: sm)
        monkeypatch.setattr(module, "device_arch", lambda _index: arch)
    checked = 0
    for hidden in NEW_HIDDEN_SIZES:
        for T in T_VALUES:
            row = det.rules_row(T, sm, arch, hidden)
            for kind in det.KINDS:
                what = (hidden, T, kind)
                det_names = det.selected_modules(
                    arch, hidden, kind, rows=T, sm_count=sm
                )
                for name in nd.selected_modules(
                    arch, hidden, kind, rows=T, sm_count=sm
                ):
                    record = nd.MODULES[name]
                    grid = nd.launch_grid(record, T, device_index=0)
                    if record["role"] == "bwd_slab" and name in (
                        _lpt(hidden),
                        _lpt_os(hidden),
                    ):
                        assert nd.lpt_chunks(T, sm, arch, hidden=hidden), (what, name)
                        parts = nd.slab_plan(T, sm, arch, hidden)["lpt_parts"]
                        want = (min(sm, hidden // det.SLAB_D * parts), 1, 1)
                    elif record["role"] == "bwd_slab":
                        assert grid == (
                            min(sm, hidden // det.SLAB_D * row["P"]),
                            1,
                            1,
                        ), (what, name)
                        want = (row["k7_grid"], 1, 1)
                    elif record["role"] == "fn_split_bwd":
                        want = (row["fn_split_grid_t"], 1, 1)
                    else:
                        det_name = name.replace(ND_PREFIX, DET_PREFIX)
                        assert det_name in det_names, (what, name)
                        want = det.launch_grid(det.MODULES[det_name], T, device_index=0)
                    assert grid == want, (what, name)
                    checked += 1
    assert checked


# ----------------------------------------------------------------------------------------------------------------
# The column slab's two-size rule and unit order (this package's own: BWD_SLAB_LPT, BWD_SLAB_LPT_HIDDEN,
# BWD_SLAB_ORDER, BWD_SLAB_ORDER_OVERRIDES, BWD_SLAB_LPT_OVERRIDES, lpt_chunks, bwd_slab_order,
# bwd_slab_atomic_program, slab_plan)


def _clear_plans() -> None:
    """Drop the package's cached route plans (an experiment that edits ``BWD_SLAB_LPT`` / ``BWD_SLAB_LPT_HIDDEN`` /
    ``BWD_SLAB_ORDER`` / ``BWD_SLAB_ORDER_OVERRIDES`` / ``BWD_SLAB_LPT_OVERRIDES`` or replaces ``lpt_chunks`` clears
    them on entry and exit)."""
    pkg._PLANS.clear()
    pkg._FAST_ROUTES.clear()


def _units(T: int, geometry: tuple, hidden: int = HIDDEN) -> list[int]:
    """The tile count of each unit of ``geometry`` at ``hidden`` (``S = H / 64`` slabs) in the kernel's draw order:
    unit ``u < S p_big`` is big chunk ``u % p_big``, unit ``S p_big + v`` small chunk ``v % (P - p_big)``; each chunk
    clipped to the T tokens."""
    P, rpc, p_big, rpc_small = geometry
    tiles, rb, rs, small = -(-T // 64), rpc // 64, rpc_small // 64, P - p_big
    slabs = hidden // det.SLAB_D
    big_tiles = [
        max(0, min(rb, tiles - (u % p_big) * rb)) for u in range(slabs * p_big)
    ]
    small_tiles = [
        max(0, min(rs, tiles - p_big * rb - (v % small) * rs))
        for v in range(slabs * small)
    ]
    return big_tiles + small_tiles


def _makespan(units: list[int], sm: int, o_tiles: float) -> float:
    """List scheduling without a heap: each unit, in order, to the first least loaded SM; the largest load."""
    loads = [0.0] * min(sm, len(units))
    for tiles in units:
        k = loads.index(min(loads))
        loads[k] = loads[k] + o_tiles + tiles
    return max(loads)


# (arch, sm, hidden, calibration): every hidden size of the board's architecture under its table of record, and under
# the kernel test's screen where the architecture has the size's lpt record (elsewhere a screen that fires would
# select no column slab).
_TWO_SIZE_CASES = [
    pytest.param(
        arch, sm, hidden, calibration, id=f"{arch}-{sm}-H{hidden}-{calibration}"
    )
    for arch, sm in det.RULES_BOARDS
    for hidden in _arch_sizes(arch)
    for calibration in (
        ("record", "screen") if arch in OWN.get(_lpt(hidden), ()) else ("record",)
    )
]


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm", "hidden", "calibration"), _TWO_SIZE_CASES)
def test_two_size_rule(arch: str, sm: int, hidden: int, calibration: str) -> None:
    """At every token count of record and of ``LPT_SWEEP``, at every hidden size of the board's architecture, under
    the size's table of record (``BWD_SLAB_LPT`` at 4096, ``BWD_SLAB_LPT_HIDDEN`` at 5120 and 7168; the board's cell
    of ``BWD_SLAB_LPT_OVERRIDES`` where it has one: :func:`_lpt_cell`) and under the kernel test's screen
    ``(1.0, 0.99)`` where the architecture has the size's ``lpt`` record (with the size's unit order set to
    ``"chunk"`` at every token count and no board cell of the order, the two-size schedule, the arrival, the
    slot-store hint or the slot drop: no two-size record of the slab order, the EVICT_NORMAL form without the count
    reset or the slot drop ships):
    ``None`` never fires and a band's geometry is that geometry (also at the edges of the board's two-size cell:
    :data:`LPT_CELL_EDGES`); ``bwd_slab_atomic_program`` is ``lpt`` exactly where
    ``lpt_chunks`` gives a geometry, else ``dynr``, with ``_os``
    where the board's unit-order band (:func:`_order_cell`: the size's ``BWD_SLAB_ORDER``, or the board's cell) is
    ``"slab"`` (``dynr`` with ``_red`` on an architecture whose ``dfn`` form is ``"red"``: :func:`_dfn_suffix`, else
    ``_en`` in a ``"normal"`` band of the board's slot-store-hint cell: :func:`_slot_l2_cell`, then ``_dl`` in a
    ``"discard"`` band of its slot-drop cell: :func:`_slot_drop_cell`; and
    the fold ``dynr`` / ``dynr_os`` with ``_late_cf_w3`` in a ``"w3"`` band of the board's arrival cell:
    :func:`_arrival_cell`, else ``_late`` in a ``"late"`` band of its draw cell: :func:`_draw_cell`, then ``_cf`` in a
    ``"cta_end"`` band of its fold-at cell: :func:`_fold_at_cell`, then ``_fs`` in a ``"static"`` band of its
    first-unit cell: :func:`_first_unit_cell`; the fold ``dynr`` with ``_dxw`` in a ``"w3"`` band of its dX-store
    cell: :func:`_dx_store_cell`, then ``_xrb_xfb`` in a ``"box"`` band of its X-stage cell: :func:`_x_stage_cell`, then
    ``_ues`` in a ``"stg_first"`` band of its unit-end cell: :func:`_unit_end_cell`; a grid fold (``lpt`` too) with
    ``_srs`` in a ``"split"`` band of its reset cell: :func:`_reset_cell`; a
    ``dynr`` fold last with ``_sd<ns>`` in a band of a delay of its store-delay cell:
    :func:`_store_delay_cell`),
    and the selection holds that one column-slab record of the size; ``slab_plan`` is the geometry, else
    the one-size chunks of ``host_plan``.  A geometry is 64-token multiples, ``1 <= p_big <= P <= 32``, big chunks
    within six tiles under the one-size chunks, covering the tokens: two sizes (the big chunks leave tokens, a smaller
    small chunk) or one (``p_big = P``, the last chunk holding tokens); a screened one's list-scheduling makespan over
    the size's ``H / 64`` slabs (a scheduler of this test) is at most ``keep`` times the one-size chunks'.  The firing
    token counts are printed; under the screen the rule fires on B200 (148 SMs) at every size."""
    table = _lpt_table(hidden)
    value = _lpt_cell(arch, sm, hidden) if calibration == "record" else LPT_SCREEN
    fired, counted = [], 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(table, arch, value)
        if calibration == "screen":
            patch.setitem(nd.BWD_SLAB_ORDER[hidden], arch, ((None, "chunk"),))
            patch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_ARRIVAL_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_SLOT_L2_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_SLOT_DROP_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_RED_DX_STORE_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_FIRST_UNIT_OVERRIDES", {})
        _clear_plans()
        try:
            for T in sorted(set(T_VALUES) | set(LPT_SWEEP) | set(LPT_CELL_EDGES.get((arch, sm, hidden), ()))):
                counted += 1
                what = (arch, sm, hidden, calibration, T)
                geometry = nd.lpt_chunks(T, sm, arch, hidden=hidden)
                calibrated = _calibration_at(value, T)
                if calibrated is None:
                    assert geometry is None, what
                elif len(calibrated) == 4:
                    assert tuple(geometry) == calibrated, what
                order = _band_at(T, _order_cell(arch, sm, hidden))
                program = nd.bwd_slab_atomic_program(T, sm, arch, hidden)
                base = "lpt" if geometry else "dynr"
                red = _dfn_suffix(arch, base)
                en = not red and _band_at(T, _slot_l2_cell(arch, sm, hidden)) == "normal"
                dl = not red and _band_at(T, _slot_drop_cell(arch, sm, hidden)) == "discard"
                w3 = base == "dynr" and not red and _band_at(T, _arrival_cell(arch, sm, hidden)) == "w3"
                late = base == "dynr" and not red and (w3 or _band_at(T, _draw_cell(arch, sm, hidden)) == "late")
                cf = late and (w3 or _band_at(T, _fold_at_cell(arch, sm, hidden)) == "cta_end")
                fs = cf and not w3 and _band_at(T, _first_unit_cell(arch, sm, hidden)) == "static"
                dxw = base == "dynr" and not red and not late and _band_at(T, _dx_store_cell(arch, sm, hidden)) == "w3"
                xbox = dxw and _band_at(T, _x_stage_cell(arch, sm, hidden)) == "box"
                ues = dxw and _band_at(T, _unit_end_cell(arch, sm, hidden)) == "stg_first"
                srs = not red and not cf and _band_at(T, _reset_cell(arch, sm, hidden)) == "split"
                delay = _band_at(T, _store_delay_cell(arch, sm, hidden)) if base == "dynr" and not red else None
                assert program == _program_at(T, sm, arch, hidden), what
                names = nd.selected_modules(
                    arch, hidden, "bwd_finish", rows=T, sm_count=sm
                )
                slabs = [n for n in names if nd.MODULES[n]["role"] == "bwd_slab"]
                assert slabs == [_record_of(program, hidden)], (what, names)
                plan = nd.host_plan(T, sm, arch, hidden)
                one = (
                    plan["parts"],
                    plan["rows_per_chunk"],
                    plan["parts"],
                    plan["rows_per_chunk"],
                )
                values = nd.slab_plan(T, sm, arch, hidden)
                assert tuple(values[k] for k in LPT_HOST_KEYS) == (geometry or one), (
                    what
                )
                if geometry is None:
                    continue
                fired.append((T, geometry))
                P, rpc, p_big, rpc_small = geometry
                rt = plan["rows_per_chunk"] // 64
                assert rpc % 64 == 0 and rpc_small % 64 == 0, what
                assert 1 <= p_big <= P <= 32, what
                assert max(1, rt - 6) <= rpc // 64 <= rt, what
                assert p_big * rpc + (P - p_big) * rpc_small >= T, what
                if p_big < P:
                    assert p_big * rpc < T and 0 < rpc_small < rpc, what
                else:
                    assert rpc_small == rpc and (P - 1) * rpc < T, what
                if len(calibrated) == 4:  # a band's own geometry: no screen
                    continue
                o_tiles, keep = calibrated
                assert _makespan(
                    _units(T, geometry, hidden), sm, o_tiles
                ) <= keep * _makespan(_units(T, one, hidden), sm, o_tiles), what
        finally:
            _clear_plans()
    print(
        f"lpt_chunks {arch} / {sm} SMs H {hidden} at {calibration} {value}: fires at {len(fired)} of {counted} token "
        f"counts; at the counts of record {[(T, g) for T, g in fired if T in T_VALUES]}",
        flush=True,
    )
    if value is None:
        assert not fired
    if calibration == "screen" and (arch, sm) == ("sm_100a", 148):
        assert fired, (
            f"the screen fires at no token count on B200 at H {hidden}: the lpt record is never exercised"
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm", "fires"), LPT_FIRES)
def test_two_size_rule_fires_where_calibrated(arch: str, sm: int, fires: dict) -> None:
    """Under the tables of record (the board's cells where it has them) the two-size schedule runs at none of the
    benchmark token counts (``LPT_FIRES``): a table that starts firing would sum other token ranges per chunk than
    the deterministic column slab without a failing test.  The program is ``dynr`` / ``dynr_os``, ``_os`` exactly
    where the board's unit-order band (:func:`_order_cell`) is ``"slab"``, and ``_red`` after it exactly where the
    architecture's ``dfn`` form is ``"red"``: on sm_107a with 212 SMs ``dynr_red`` at 1024 and 1536, ``dynr_os_red``
    from 2048; ``_late_cf_w3`` after the fold exactly in a ``"w3"`` band of the board's arrival cell
    (:func:`_arrival_cell`), else ``_late`` exactly in a ``"late"`` band of its draw cell (:func:`_draw_cell`), then
    ``_cf`` exactly in a ``"cta_end"`` band of its fold-at cell (:func:`_fold_at_cell`), then ``_fs`` exactly in a
    ``"static"`` band of its first-unit cell (:func:`_first_unit_cell`: on B200 ``dynr_late_cf_fs`` at 1024 and
    ``dynr_en_late_cf_fs`` at 1536), ``_en`` after the base exactly in a ``"normal"`` band of its slot-store-hint cell
    (:func:`_slot_l2_cell`)
    and ``_dl`` after it exactly in a ``"discard"`` band of its slot-drop cell (:func:`_slot_drop_cell`: on B200
    ``dynr_os_dl`` at 4096), the fold ``dynr`` with ``_dxw`` exactly in a ``"w3"`` band of its dX-store cell
    (:func:`_dx_store_cell`; none at
    hidden 4096), then ``_xrb_xfb`` exactly in a ``"box"`` band of its X-stage cell (:func:`_x_stage_cell`; none at
    hidden 4096), then ``_ues`` exactly in a ``"stg_first"`` band of its unit-end cell (:func:`_unit_end_cell`; none
    at hidden 4096), a grid fold with ``_srs`` exactly in a ``"split"`` band of its reset cell (:func:`_reset_cell`;
    none at
    hidden 4096), and a ``dynr`` fold last with ``_sd<ns>`` exactly in a band of a delay of its store-delay cell
    (:func:`_store_delay_cell`; none at hidden 4096)."""
    _clear_plans()
    try:
        got = {T: nd.lpt_chunks(T, sm, arch) for T in BENCH_T}
        programs = {T: nd.bwd_slab_atomic_program(T, sm, arch) for T in BENCH_T}
    finally:
        _clear_plans()
    assert {T: tuple(g) for T, g in got.items() if g is not None} == fires
    assert {T for T, p in programs.items() if p.removesuffix("_os") == "lpt"} == set(
        fires
    )
    for T, program in programs.items():
        slab_order = _band_at(T, _order_cell(arch, sm)) == "slab"
        red = program.endswith("_red")
        assert red == (DFN_FORM[arch] == "red"), (T, program)
        w3 = (
            not red
            and not program.startswith("lpt")
            and _band_at(T, _arrival_cell(arch, sm)) == "w3"
        )
        late = (
            not red
            and not program.startswith("lpt")
            and (w3 or _band_at(T, _draw_cell(arch, sm)) == "late")
        )
        cf = late and (w3 or _band_at(T, _fold_at_cell(arch, sm)) == "cta_end")
        fs = cf and not w3 and _band_at(T, _first_unit_cell(arch, sm)) == "static"
        delay = (
            _band_at(T, _store_delay_cell(arch, sm))
            if not red and not program.startswith("lpt")
            else None
        )
        sd = "" if delay is None else f"_sd{delay}"
        assert (re.search(r"_sd\d+$", program) or [""])[0] == sd, (T, program)
        program = program.removesuffix(sd) if sd else program
        dxw = not late and not red and not program.startswith("lpt") and _band_at(T, _dx_store_cell(arch, sm)) == "w3"
        xbox = dxw and _band_at(T, _x_stage_cell(arch, sm)) == "box"
        ues = dxw and _band_at(T, _unit_end_cell(arch, sm)) == "stg_first"
        srs = not cf and not red and not program.startswith("lpt") and _band_at(T, _reset_cell(arch, sm)) == "split"
        assert program.endswith("_srs") == srs, (T, program)
        program = program.removesuffix("_srs")
        assert program.endswith("_ues") == ues, (T, program)
        program = program.removesuffix("_ues")
        assert program.endswith("_xrb_xfb") == xbox, (T, program)
        program = program.removesuffix("_xrb_xfb")
        assert program.endswith("_dxw") == dxw, (T, program)
        program = program.removesuffix("_dxw")
        assert program.endswith("_fs") == fs, (T, program)
        program = program.removesuffix("_fs")
        assert program.endswith("_w3") == w3, (T, program)
        program = program.removesuffix("_w3")
        assert program.removesuffix("_cf").endswith("_late") == late, (T, program)
        assert program.endswith("_cf") == cf, (T, program)
        program = program.removesuffix("_cf").removesuffix("_late")
        dl = not red and _band_at(T, _slot_drop_cell(arch, sm)) == "discard"
        en = not red and _band_at(T, _slot_l2_cell(arch, sm)) == "normal"
        assert program.endswith("_dl") == dl, (T, program)
        program = program.removesuffix("_dl")
        assert program.endswith("_en") == en, (T, program)
        program = program.removesuffix("_en")
        assert program.removesuffix("_red").removesuffix("_dxw_xrb_xfb_sd0").endswith("_os") == slab_order, (T, program)
    if (arch, sm) == ("sm_107a", 212):
        assert {T: programs[T] for T in (1024, 1536, 2048)} == {
            1024: "dynr_red",
            1536: "dynr_red",
            2048: "dynr_os_dxw_xrb_xfb_sd0_red",
        }, programs
    if (arch, sm) == ("sm_100a", 148):
        assert {T: programs[T] for T in (1024, 1536)} == {
            1024: "dynr_late_cf_fs",
            1536: "dynr_en_late_cf_fs",
        }, programs


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm", "calibration", "fires"), LPT_FORMER_FIRES)
def test_two_size_rule_under_the_former_calibrations(
    arch: str, sm: int, calibration: tuple, fires: dict, monkeypatch
) -> None:
    """The rule is unchanged: with the board's former calibration written into ``BWD_SLAB_LPT`` (no board cells)
    ``lpt_chunks`` gives the geometries of ``LPT_FORMER_FIRES`` at their token counts, ``slab_plan`` binds them, and
    ``bwd_slab_atomic_program`` names ``lpt`` there (``lpt_os`` in a ``"slab"`` band of the table's unit order)."""
    monkeypatch.setitem(nd.BWD_SLAB_LPT, arch, calibration)
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_SLOT_DROP_OVERRIDES", {})
    _clear_plans()
    try:
        for T, geometry in fires.items():
            assert tuple(nd.lpt_chunks(T, sm, arch)) == geometry, T
            assert nd.slab_plan(T, sm, arch) == dict(
                zip(LPT_HOST_KEYS, geometry, strict=True)
            ), T
            slab_order = _band_at(T, nd.BWD_SLAB_ORDER[HIDDEN][arch]) == "slab"
            assert nd.bwd_slab_atomic_program(T, sm, arch) == "lpt" + (
                "_os" if slab_order else ""
            ), T
    finally:
        _clear_plans()


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm", "hidden", "fires"), LPT_FIRES_HIDDEN)
def test_two_size_rule_fires_where_calibrated_at_the_new_hidden_sizes(
    arch: str, sm: int, hidden: int, fires: dict
) -> None:
    """At hidden 5120 and 7168 under the table of record (``BWD_SLAB_LPT_HIDDEN``) the two-size schedule runs at none
    of the token counts of ``LPT_HIDDEN_T`` but those inside a geometry band of the board's two-size cell (B200 at
    7168: 4096, :data:`LPT_CELL_SPANS`), where it runs the band's geometry (``LPT_FIRES_HIDDEN``).  Under the kernel
    test's screen on B200 (no board cell of the two-size schedule), it gives the geometries of
    ``LPT_SCREEN_FIRES_HIDDEN``, ``slab_plan`` the geometry there, and the screen's plans are cached per hidden size:
    after the H 4096 plan of the same token count, SM count and ``o_tiles``, the size's plan is its own."""
    _clear_plans()
    try:
        got = {T: nd.lpt_chunks(T, sm, arch, hidden=hidden) for T in LPT_HIDDEN_T}
        programs = {
            T: nd.bwd_slab_atomic_program(T, sm, arch, hidden) for T in LPT_HIDDEN_T
        }
    finally:
        _clear_plans()
    assert {T: tuple(g) for T, g in got.items() if g is not None} == fires
    assert {T for T, p in programs.items() if p.removesuffix("_os") == "lpt"} == set(
        fires
    )
    for T, program in programs.items():
        slab_order = _band_at(T, _order_cell(arch, sm, hidden)) == "slab"
        # the unit order's "_os" right after the base, before every other part (_red, _en, _dl, _late, ...)
        order = re.match(r"^(dynr|lpt)(_os)?(?:_|$)", program)
        assert order is not None and bool(order[2]) == slab_order, (T, program)
    assert fires == {
        T: _lpt_cell_want((arch, sm, hidden), T)
        for T in LPT_HIDDEN_T
        if _lpt_cell_want((arch, sm, hidden), T) is not None
    }, (arch, hidden)
    screened = [
        f for a, s, h, f in LPT_SCREEN_FIRES_HIDDEN if (a, s, h) == (arch, sm, hidden)
    ]
    assert bool(screened) == ((arch, sm) == ("sm_100a", 148)), (arch, sm)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(_lpt_table(hidden), arch, LPT_SCREEN)
        patch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
        _clear_plans()
        try:
            for T, geometry in (screened[0] if screened else {}).items():
                assert nd.slab_plan(T, sm, arch, hidden) == dict(
                    zip(LPT_HOST_KEYS, geometry, strict=True)
                ), T
                at_4096 = nd._lpt_plan(T, sm, LPT_SCREEN[0])
                plan = nd._lpt_plan(T, sm, LPT_SCREEN[0], hidden=hidden)
                assert plan[2] == geometry and plan != at_4096, (T, plan, at_4096)
        finally:
            _clear_plans()


def _heap_makespan(units: list[int], sm: int, o_tiles: float) -> float:
    """The kernel test's list scheduling, unit by unit on a heap of SM loads; the largest load."""
    loads = [(0.0, k) for k in range(min(sm, len(units)))]
    for tiles in units:
        load, k = heapq.heappop(loads)
        heapq.heappush(loads, (load + o_tiles + tiles, k))
    return max(load for load, _ in loads)


@pytest.mark.cpu_only
def test_two_size_makespan_runs_are_the_unit_by_unit_schedule() -> None:
    """``_lpt_makespan`` over the runs of ``_lpt_units`` (the SMs of one load level take a run's units together) is bit
    for bit the unit-by-unit list scheduling of every candidate geometry the screen ranks and of the one-size chunks,
    on 1 to 216 SMs and at integer and non-integer ``o_tiles``, over the ``H / 64`` slabs of every hidden size (fewer
    token and SM counts at 5120 and 7168); the runs hold every unit in the kernel's draw order."""
    checked = 0
    cases = [
        *(
            (HIDDEN, T, sm)
            for T in (64, 2049, 4096, 8192, 14928, 15566, 16114, 16263, 32768, 65536)
            for sm in (1, 7, 148, 216)
        ),
        *(
            (hidden, T, sm)
            for hidden in NEW_HIDDEN_SIZES
            for T in (2049, 15566, 24576)
            for sm in (7, 148)
        ),
    ]
    for hidden, T, sm in cases:
        P0, _, _, rpc0 = nd.k7_chunks(T, sm, hidden=hidden)
        rt = rpc0 // 64
        geometries = [(P0, rpc0, P0, rpc0)]
        for rb in range(max(1, rt - 6), rt + 1):
            for S in range(1, 6):
                geometry = nd._lpt_geometry(T, rb, S)
                if geometry is not None:
                    geometries.append(geometry)
        for geometry in geometries:
            units = _units(T, geometry, hidden)
            runs = nd._lpt_units(T, geometry, hidden=hidden)
            assert [t for count, t in runs for _ in range(count)] == units, (
                hidden,
                T,
                geometry,
            )
            for o_tiles in (1.0, 0.3):
                got = nd._lpt_makespan(runs, sm, o_tiles)
                assert got == _heap_makespan(units, sm, o_tiles), (
                    hidden,
                    T,
                    sm,
                    geometry,
                    o_tiles,
                )
                checked += 1
    assert checked > 1000


@pytest.mark.cpu_only
@pytest.mark.parametrize("hidden", HIDDEN_SIZES, ids=lambda h: f"H{h}")
def test_forced_geometry_is_read_at_call_time(monkeypatch, hidden: int) -> None:
    """``lpt_chunks`` is a module global read at call time, at every hidden size (on B200, the size's order set to
    ``"chunk"`` for every token count and the board's slot-store-hint and slot-drop cells emptied): a replacement
    that forces a geometry at one token count moves ``slab_plan``
    and ``bwd_slab_atomic_program`` (``lpt``) there; where the architecture ships no two-size record of the size (B200
    at 4096 and 5120) the ``bwd_finish`` selection refuses the call (a ``ValueError``, never a backward without the
    column slab), and where it ships one (B200 at 7168: ``lpt__h7168``, :data:`LPT_CELL`) the selection holds that
    record, whose launch grid is ``min(SMs, H / 64 x P)`` over the forced geometry's chunks; the ``dynr`` record's
    launch grid (over the one-size chunks) never moves.  A forced geometry that does not cover the tokens is a
    ``ValueError``; without the replacement the size's table and the board's two-size cell decide (``None`` at this
    token count: ``dynr`` and the one-size chunks, the selection's one column slab).  Each of these asks the rule at
    the size (the replacement records the hidden size it is asked at)."""
    arch, sm, T = "sm_100a", 148, 2049
    monkeypatch.setattr(nd, "sm_count", lambda _index: sm)
    monkeypatch.setattr(nd, "device_arch", lambda _index: arch)
    monkeypatch.setitem(nd.BWD_SLAB_ORDER[hidden], arch, ((None, "chunk"),))
    # the board's slot copies (_en / _dl) are cut for its unit order of record: their cells emptied
    monkeypatch.setattr(nd, "BWD_SLAB_SLOT_L2_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_SLOT_DROP_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
    rule, forced, seen = nd.lpt_chunks, {}, []

    def forcing(t, s, a, hidden=HIDDEN):
        seen.append(hidden)
        return forced[t] if t in forced else rule(t, s, a, hidden=hidden)

    monkeypatch.setattr(nd, "lpt_chunks", forcing)
    slab = _record_of("dynr", hidden)
    shipped = arch in OWN.get(_lpt(hidden), ())
    assert (_lpt(hidden) in nd.MODULES) == shipped == ((arch, sm, hidden) == LPT_CELL), hidden
    slabs = hidden // det.SLAB_D
    plan = nd.host_plan(T, sm, arch, hidden)
    one = (plan["parts"], plan["rows_per_chunk"], plan["parts"], plan["rows_per_chunk"])
    dynr_grid = (min(sm, slabs * plan["parts"]), 1, 1)
    # one small chunk (5 chunks); one round of units below the SM count at H 4096 (2 chunks: grid 128 on 148 SMs)
    for geometry in ((5, 448, 4, 320), (2, 1280, 1, 832)):
        forced[T] = geometry
        seen.clear()
        assert nd.slab_plan(T, sm, arch, hidden) == dict(
            zip(LPT_HOST_KEYS, geometry, strict=True)
        )
        assert nd.bwd_slab_atomic_program(T, sm, arch, hidden) == "lpt"
        if shipped:
            names = nd.selected_modules(arch, hidden, "bwd_finish", rows=T, sm_count=sm)
            assert names[-1] == _lpt(hidden), names
            assert nd.launch_grid(nd.MODULES[_lpt(hidden)], T, device_index=0) == (
                min(sm, slabs * geometry[0]),
                1,
                1,
            )
        else:
            with pytest.raises(ValueError, match="selects 0 column-slab records"):
                nd.selected_modules(arch, hidden, "bwd_finish", rows=T, sm_count=sm)
        assert seen and set(seen) == {hidden}, seen
        assert nd.launch_grid(nd.MODULES[slab], T, device_index=0) == dynr_grid
        assert nd.slab_plan(T + 64, sm, arch, hidden) != dict(
            zip(LPT_HOST_KEYS, geometry, strict=True)
        )
    forced[T] = (2, 512, 1, 64)  # 576 tokens: not a partition of 2049
    with pytest.raises(ValueError, match="not a two-size geometry"):
        nd.slab_plan(T, sm, arch, hidden)
    del forced[T]
    assert _lpt_table(hidden)[arch] is None, hidden
    assert _calibration_at(_lpt_cell(arch, sm, hidden), T) is None, hidden
    assert nd.bwd_slab_atomic_program(T, sm, arch, hidden) == "dynr"
    names = nd.selected_modules(arch, hidden, "bwd_finish", rows=T, sm_count=sm)
    assert names[-1] == slab, names
    assert nd.slab_plan(T, sm, arch, hidden) == dict(
        zip(LPT_HOST_KEYS, one, strict=True)
    )
    assert nd.launch_grid(nd.MODULES[slab], T, device_index=0) == dynr_grid


@pytest.mark.cpu_only
def test_workspace_envelope_never_runs_the_screen(monkeypatch) -> None:
    """The workspace sizes and the rules rows never run the column slab's screen: ``host_plan``, which the envelope
    reads at every 64-token tile, carries no ``lpt`` value (its ``dfn`` slot count ``slot_parts`` is a function of
    the token count alone).  With ``lpt_chunks``, ``_lpt_plan`` and
    ``bwd_slab_order`` replaced by functions that raise and the ``host_plan`` / envelope caches cleared, the backward
    envelope of 16384 tokens on B200 and the rules rows of record, at every hidden size, are their unpatched
    values."""
    arch, sm, rows = "sm_100a", 148, 16384
    want = {
        hidden: nd.workspace_bytes_upto("bwd", rows, sm, arch, hidden)
        for hidden in HIDDEN_SIZES
    }
    rows_of_record = {
        (hidden, T): nd.rules_row(T, sm, arch, hidden)
        for hidden in HIDDEN_SIZES
        for T in det.RULES_T_VALUES
    }

    def screen(*_args, **_kwargs):
        raise AssertionError(
            "the workspace or the rules ran the column slab's lpt screen"
        )

    monkeypatch.setattr(nd, "lpt_chunks", screen)
    monkeypatch.setattr(nd, "_lpt_plan", screen)
    monkeypatch.setattr(nd, "bwd_slab_order", screen)
    nd.workspace_bytes_upto.cache_clear()
    nd.host_plan.cache_clear()
    for hidden, nbytes in want.items():
        assert nd.workspace_bytes_upto("bwd", rows, sm, arch, hidden) == nbytes, hidden
    for (hidden, T), row in rows_of_record.items():
        assert nd.rules_row(T, sm, arch, hidden) == row, (hidden, T)


# (arch, sm, hidden): the boards and sizes other than 4096 whose size's table holds no calibration of the
# architecture (none of these sizes is calibrated yet); the board of a two-size cell (B200 at 7168, GB300 at 5120)
# runs that cell's geometry in its geometry bands.
_ONE_SIZE_CASES = [
    pytest.param(arch, sm, hidden, id=f"{arch}-{sm}-H{hidden}")
    for arch, sm in det.RULES_BOARDS
    for hidden in NEW_HIDDEN_SIZES
    if nd.BWD_SLAB_LPT_HIDDEN[hidden][arch] is None
]


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm", "hidden"), _ONE_SIZE_CASES)
def test_column_slab_rule_without_a_calibration_of_the_size(
    arch: str, sm: int, hidden: int, monkeypatch
) -> None:
    """At hidden 5120 and 7168 the size's table is ``None`` on every architecture and the column slab runs its
    one-size ``dynr`` record (``dynr_os`` where the board's unit-order band, the size's ``BWD_SLAB_ORDER`` or the
    board's cell: :func:`_order_cell`, is ``"slab"``) at every token count but those of a geometry band of the board's
    two-size cell (B200 at 7168, 4033 to 4096 tokens, and GB300 at 5120, 449 to 576 tokens: :data:`LPT_CELL_SPANS`),
    where it runs ``lpt`` over the band's
    geometry.  With ``_lpt_plan`` replaced by a function that raises (the rule never runs the screen there), at the
    token counts of record, of ``LPT_SWEEP``, of ``LPT_HIDDEN_T`` and of the two-size cell's edges: ``lpt_chunks`` is
    ``None`` (the band's geometry inside a geometry band) and ``bwd_slab_atomic_program`` ``dynr`` / ``dynr_os``
    (with ``_red`` where the architecture's ``dfn`` form is ``"red"``, else ``_en`` in a ``"normal"`` band of the
    board's slot-store-hint cell: :func:`_slot_l2_cell`, then ``_dl`` in a ``"discard"`` band of its slot-drop cell:
    :func:`_slot_drop_cell`; ``_late_cf_w3`` in a ``"w3"`` band of the
    board's arrival cell: :func:`_arrival_cell`, else ``_late`` in a ``"late"`` band of its draw cell:
    :func:`_draw_cell`, then ``_cf`` in a ``"cta_end"`` band of its fold-at cell: :func:`_fold_at_cell`, the fold
    ``dynr`` with ``_dxw`` in a ``"w3"`` band of its dX-store cell: :func:`_dx_store_cell`, then ``_xrb_xfb`` in a
    ``"box"`` band of its X-stage cell: :func:`_x_stage_cell`, then ``_ues`` in a ``"stg_first"`` band of its
    unit-end cell: :func:`_unit_end_cell`, a grid fold (``lpt`` too) with ``_srs`` in a ``"split"`` band of its reset
    cell: :func:`_reset_cell`, and a fold last with
    ``_sd<ns>`` in a band of a delay of its store-delay cell: :func:`_store_delay_cell`; ``lpt`` in a geometry band),
    also at the dX-store, X-stage, unit-end, reset, slot-store-hint, slot-drop and part-count cells' edges
    (:data:`DX_STORE_EDGES`, :data:`X_STAGE_EDGES`, :data:`UNIT_END_EDGES`, :data:`RESET_EDGES`,
    :data:`SLOT_L2_EDGES`, :data:`SLOT_DROP_EDGES`, :data:`PARTS_EDGES`, and 528); ``k7_chunks`` without the board is
    the deterministic rule, and ``slab_plan`` is the one-size chunks of ``k7_chunks`` of the board at the size
    (:func:`_chunks_at`: ``P`` and the rows per chunk of the deterministic ``host_plan`` of the size, so that both
    backwards sum the partials of the same chunks, but in a band of the board's part-count cell, GB300 at 7168 from
    513 to 544 tokens, where its five chunks replace the deterministic one), the band's geometry inside a geometry
    band; where the architecture routes the size
    the ``bwd_finish`` selection holds that record of the size.  The order of some of these token counts is the
    board's cell's, not the table's, on GB300 at 7168 (:data:`GB300_CELL`) alone."""

    def screen(*_args, **_kwargs):
        raise AssertionError(
            f"the column-slab rule of hidden {hidden} on {arch} ran the lpt screen"
        )

    assert _lpt_table(hidden)[arch] is None, (arch, hidden)
    monkeypatch.setattr(nd, "_lpt_plan", screen)
    checked = by_cell = in_band = 0
    key = (arch, sm, hidden)
    edges = (
        *LPT_CELL_EDGES.get(key, ()), *DX_STORE_EDGES.get(key, ()), *X_STAGE_EDGES.get(key, ()),
        *UNIT_END_EDGES.get(key, ()), *RESET_EDGES.get(key, ()), *SLOT_L2_EDGES.get(key, ()),
        *SLOT_DROP_EDGES.get(key, ()), *PARTS_EDGES.get(key, ()), 528,
    )  # fmt: skip
    for T in sorted(set(T_VALUES) | set(LPT_SWEEP) | set(LPT_HIDDEN_T) | set(edges)):
        what = (arch, sm, hidden, T)
        geometry = _lpt_cell_want((arch, sm, hidden), T)
        got = nd.lpt_chunks(T, sm, arch, hidden=hidden)
        assert (None if got is None else tuple(got)) == geometry, what
        in_band += geometry is not None
        order = _band_at(T, _order_cell(arch, sm, hidden))
        by_cell += order != _band_at(T, nd.BWD_SLAB_ORDER[hidden][arch])
        base = "dynr" if geometry is None else "lpt"
        red = _dfn_suffix(arch, base)
        en = not red and _band_at(T, _slot_l2_cell(arch, sm, hidden)) == "normal"
        dl = not red and _band_at(T, _slot_drop_cell(arch, sm, hidden)) == "discard"
        w3 = base == "dynr" and not red and _band_at(T, _arrival_cell(arch, sm, hidden)) == "w3"
        late = base == "dynr" and not red and (w3 or _band_at(T, _draw_cell(arch, sm, hidden)) == "late")
        cf = late and (w3 or _band_at(T, _fold_at_cell(arch, sm, hidden)) == "cta_end")
        dxw = base == "dynr" and not red and not late and _band_at(T, _dx_store_cell(arch, sm, hidden)) == "w3"
        xbox = dxw and _band_at(T, _x_stage_cell(arch, sm, hidden)) == "box"
        ues = dxw and _band_at(T, _unit_end_cell(arch, sm, hidden)) == "stg_first"
        srs = not red and not cf and _band_at(T, _reset_cell(arch, sm, hidden)) == "split"
        delay = _band_at(T, _store_delay_cell(arch, sm, hidden)) if base == "dynr" and not red else None
        program = _program_at(T, sm, arch, hidden)
        assert nd.bwd_slab_atomic_program(T, sm, arch, hidden) == program, what
        plan = det.host_plan(T, sm, arch, hidden)
        assert nd.k7_chunks(T, sm, hidden=hidden) == det.k7_chunks(T, sm, hidden=hidden), what
        assert (plan["parts"], plan["rows_per_chunk"]) == det.k7_chunks(T, sm, hidden=hidden)[::3], what
        parts, _units, _grid, rows_per_chunk = _chunks_at(T, sm, arch, hidden)
        assert nd.k7_chunks(T, sm, hidden=hidden, arch=arch) == _chunks_at(T, sm, arch, hidden), what
        assert (parts == plan["parts"]) == (_parts_want(key, T) is None), what
        assert nd.slab_plan(T, sm, arch, hidden) == dict(
            zip(
                LPT_HOST_KEYS,
                geometry or (parts, rows_per_chunk, parts, rows_per_chunk),
                strict=True,
            )
        ), what
        if arch in NEW_HIDDEN_ARCHES:
            names = nd.selected_modules(arch, hidden, "bwd_finish", rows=T, sm_count=sm)
            slabs = [n for n in names if nd.MODULES[n]["role"] == "bwd_slab"]
            assert slabs == [_record_of(program, hidden)], (what, names)
        checked += 1
    assert checked
    assert (by_cell > 0) == ((arch, sm, hidden) == GB300_CELL), by_cell
    assert (in_band > 0) == ((arch, sm, hidden) in LPT_OVERRIDES), in_band


def _valid_calibration(value) -> bool:
    """``None`` or ``(o_tiles, keep)`` with ``o_tiles > 0`` and ``0 < keep <= 1``."""
    return value is None or (len(value) == 2 and value[0] > 0 and 0 < value[1] <= 1)


def _valid_bands(bands: tuple, valid) -> bool:
    """Token-count bands ``((t_upper, value), ..., (None, value))``: positive integer bounds strictly ascending, the
    unbounded band last and only last, every value ``valid``."""
    uppers = [t_upper for t_upper, _ in bands]
    return (
        bool(bands)
        and uppers[-1] is None
        and all(isinstance(t, int) and t > 0 for t in uppers[:-1])
        and uppers[:-1] == sorted(set(uppers[:-1]))
        and all(valid(value) for _, value in bands)
    )


# A banded calibration the rule is checked under (bands are a form of BWD_SLAB_LPT, whose entries of record are not
# banded; the board cell of record of BWD_SLAB_LPT_OVERRIDES is) and the token counts it is checked at: both sides of
# each band edge, below and above them.
_BANDS = ((33600, (0.5, 0.985)), (34368, (0.5, 0.98)), (None, (0.5, 0.97)))
_BAND_T = (1, 2049, 16263, 32768, 33599, 33600, 33601, 34368, 34369, 40000, 65536)


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", (208, 212, 216))
def test_banded_lpt_calibration(sm: int) -> None:
    """``BWD_SLAB_LPT`` is the table of record (``LPT_OF_RECORD``); every entry of it and of ``BWD_SLAB_LPT_HIDDEN``
    is ``None``, one ``(o_tiles, keep)`` with ``o_tiles > 0`` and ``0 < keep <= 1``, or token-count bands of such
    values ending in an unbounded one.  With the board cells emptied (``BWD_SLAB_ORDER_OVERRIDES``,
    ``BWD_SLAB_LPT_OVERRIDES``: the 212-SM board reads the table too) and sm_107a's entry banded (``_BANDS``) at 208,
    212 and 216 SMs the calibration of a token count is ``(0.5, 0.985)`` to 33600 tokens, ``(0.5, 0.98)`` to 34368 and
    ``(0.5, 0.97)`` above (both sides of each edge), and ``lpt_chunks`` is the rule under the scalar table of that
    calibration; bands that leave a token count uncovered are a ``ValueError``."""
    assert nd.BWD_SLAB_LPT == LPT_OF_RECORD
    for hidden in HIDDEN_SIZES:
        for arch, entry in _lpt_table(hidden).items():
            if entry is not None and isinstance(entry[0], tuple):
                assert _valid_bands(entry, _valid_calibration), (hidden, arch, entry)
            else:
                assert _valid_calibration(entry), (hidden, arch, entry)
    arch, bands = "sm_107a", _BANDS
    assert _valid_bands(bands, _valid_calibration)
    want = {}
    with pytest.MonkeyPatch.context() as patch:
        _clear_plans()
        try:
            patch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {})
            patch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
            patch.setitem(nd.BWD_SLAB_LPT, arch, bands)
            assert [
                nd._lpt_calibration(T, arch) for T in (33600, 33601, 34368, 34369)
            ] == [
                (0.5, 0.985),
                (0.5, 0.98),
                (0.5, 0.98),
                (0.5, 0.97),
            ]
            for T in _BAND_T:
                patch.setitem(nd.BWD_SLAB_LPT, arch, _calibration_at(bands, T))
                want[T] = nd.lpt_chunks(T, sm, arch)
            patch.setitem(nd.BWD_SLAB_LPT, arch, bands)
            for T in _BAND_T:
                assert nd._lpt_calibration(T, arch) == _calibration_at(bands, T), T
                assert nd.lpt_chunks(T, sm, arch) == want[T], T
            patch.setitem(nd.BWD_SLAB_LPT, arch, ((33600, (0.5, 0.985)),))
            with pytest.raises(ValueError, match="uncovered"):
                nd.lpt_chunks(33601, sm, arch)
        finally:
            _clear_plans()


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_slab_order_bands(arch: str, sm: int) -> None:
    """``BWD_SLAB_ORDER`` is the table of record (``ORDER``): an entry per hidden size and architecture, token-count
    bands ending in an unbounded one, each order ``"chunk"`` or ``"slab"``; ``bwd_slab_order`` is the band's order on
    both sides of every band edge, and another order or bands that leave a token count uncovered are a
    ``ValueError``.  The table is read at call time: with the bands ``((2049, "slab"), (None, "chunk"))`` at every
    hidden size of the board's architecture (and the slot-store-hint and slot-drop cells, cut for the unit order of
    record, emptied), 2049 tokens select the ``_os`` copy of the form ``lpt_chunks`` picks
    where the architecture has that record of the size (on sm_107a at 208 and 216 SMs too: its H 4096 route holds
    the ``_os`` records for the 212-SM board's cell; where an architecture has none the ``"slab"`` band is a
    ``ValueError`` of the selection, never a backward without the column slab) and 2050 tokens the form itself.  The
    table decides on the boards of record but GB300 at 7168, whose order cell (:data:`GB300_CELL`, the one board cell
    of a board of record) decides there instead: 2049 and 2050 tokens select the form of the cell's first band, the
    chunk order, whatever the table names."""
    assert nd.BWD_SLAB_ORDER == ORDER
    for hidden, per_arch in nd.BWD_SLAB_ORDER.items():
        assert set(per_arch) == set(det.ARCHES), hidden
        for a, bands in per_arch.items():
            assert _valid_bands(bands, lambda order: order in ("chunk", "slab")), (
                hidden,
                a,
                bands,
            )
            for t_upper, _order in bands:
                for T in (1,) if t_upper is None else (t_upper, t_upper + 1):
                    assert nd.bwd_slab_order(T, a, hidden) == _band_at(T, bands), (
                        hidden,
                        a,
                        T,
                    )
    assert set(nd.BWD_SLAB_ORDER) == set(HIDDEN_SIZES)
    cells = {h for a, s, h in nd.BWD_SLAB_ORDER_OVERRIDES if (a, s) == (arch, sm)}
    assert cells == ({GB300_CELL[2]} if (arch, sm) == GB300_CELL[:2] else set()), cells
    with pytest.MonkeyPatch.context() as patch:
        # the slot copies (_en / _dl) are cut for the unit order of record: their cells emptied
        patch.setattr(nd, "BWD_SLAB_SLOT_L2_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_SLOT_DROP_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
        _clear_plans()
        try:
            for hidden in _arch_sizes(arch):
                bands = ((2049, "slab"), (None, "chunk"))
                patch.setitem(nd.BWD_SLAB_ORDER[hidden], arch, bands)
                for T, suffix in ((2049, "_os"), (2050, "")):
                    what = (hidden, T)
                    # the board's cell decides there, not the patched table
                    if hidden in cells:
                        cell = ORDER_OVERRIDES[arch, sm, hidden]
                        assert _band_at(T, cell) == "chunk", (what, cell[0])
                        suffix = ""
                    geometry = nd.lpt_chunks(T, sm, arch, hidden=hidden)
                    program = nd.bwd_slab_atomic_program(T, sm, arch, hidden)
                    base = "lpt" if geometry else "dynr"
                    assert program == base + suffix + _dfn_suffix(arch, base), what
                    if arch not in OWN.get(_record_of(program, hidden), ()):
                        assert suffix, what
                        with pytest.raises(
                            ValueError, match="selects 0 column-slab records"
                        ):
                            nd.selected_modules(
                                arch, hidden, "bwd_finish", rows=T, sm_count=sm
                            )
                        continue
                    names = nd.selected_modules(
                        arch, hidden, "bwd_finish", rows=T, sm_count=sm
                    )
                    slabs = [n for n in names if nd.MODULES[n]["role"] == "bwd_slab"]
                    assert slabs == [_record_of(program, hidden)], (what, names)
            patch.setitem(nd.BWD_SLAB_ORDER[HIDDEN], arch, ((2049, "slab"),))
            with pytest.raises(ValueError, match="uncovered"):
                nd.bwd_slab_order(2050, arch)
            patch.setitem(nd.BWD_SLAB_ORDER[HIDDEN], arch, ((None, "slabs"),))
            with pytest.raises(ValueError, match="unit order"):
                nd.bwd_slab_order(2050, arch)
        finally:
            _clear_plans()


def _valid_geometry(value) -> bool:
    """A two-size geometry ``(P, rpc, p_big, rpc_small)``: four ints, ``1 <= p_big <= P <= 32``, ``rpc`` and
    ``rpc_small`` positive multiples of 64 tokens."""
    return (
        isinstance(value, tuple)
        and len(value) == 4
        and all(type(v) is int for v in value)
        and 1 <= value[2] <= value[0] <= 32
        and all(v > 0 and v % 64 == 0 for v in (value[1], value[3]))
    )


def _valid_lpt_cell(cell) -> bool:
    """A calibration cell: ``None``, one ``(o_tiles, keep)`` or token-count bands of such values or of a two-size
    geometry (:func:`_valid_geometry`), which ``lpt_chunks`` gives as it is."""
    if cell is not None and isinstance(cell[0], tuple):
        return _valid_bands(cell, lambda value: _valid_calibration(value) or _valid_geometry(value))
    return _valid_calibration(cell)


@pytest.mark.cpu_only
def test_slab_overrides_of_record() -> None:
    """``BWD_SLAB_ORDER_OVERRIDES`` / ``BWD_SLAB_LPT_OVERRIDES`` are the board cells of record (:data:`ORDER_OVERRIDES`,
    :data:`LPT_OVERRIDES`), exported and well formed: each key is ``(arch, sm, hidden)`` with a known architecture, an
    SM count that is a positive int (never ``None``: the table itself is the cell of every SM count) and a hidden size
    the architecture routes (an int, never ``None``: a cell of every size would apply a 4096 calibration at 5120 and
    7168); an order cell is token-count bands of ``"chunk"`` / ``"slab"``, a calibration cell ``None``, one
    ``(o_tiles, keep)`` or bands of such values or of a two-size geometry (two calibration cells are of record:
    B200's at 7168, :data:`LPT_CELL`, whose one band other than ``None`` names a geometry, and GB300's at 5120,
    :data:`LPT_CELL_5120`, whose two bands other than ``None`` name one each).  On each board with a cell, on both
    sides of every band edge of its
    two cells: every program they can name has its record on the ``bwd_finish`` route of the size (a ``"slab"`` band
    the ``dynr_os`` record, and ``lpt`` / ``lpt_os`` where the calibration is not ``None``, with ``_en`` and ``_srs``
    where the board's slot-store-hint and count-reset cells name ``"normal"`` and ``"split"``); ``bwd_slab_order`` and
    ``_lpt_calibration`` read the cells with the board's SM count and the tables without one.  On a board with an
    order cell, below the order cell's first ``"slab"`` band the calibration cell has no band of its own (its first
    bound at or above that band's lower edge) and reads the table's calibration: the bands start where the slab order
    does."""
    assert nd.BWD_SLAB_ORDER_OVERRIDES == ORDER_OVERRIDES
    assert nd.BWD_SLAB_LPT_OVERRIDES == LPT_OVERRIDES
    assert {"BWD_SLAB_ORDER_OVERRIDES", "BWD_SLAB_LPT_OVERRIDES"} <= set(nd.__all__)
    for cells, valid in (
        (
            nd.BWD_SLAB_ORDER_OVERRIDES,
            lambda cell: _valid_bands(cell, lambda order: order in ("chunk", "slab")),
        ),
        (nd.BWD_SLAB_LPT_OVERRIDES, _valid_lpt_cell),
    ):
        assert cells or cells is nd.BWD_SLAB_LPT_OVERRIDES
        for key, cell in cells.items():
            arch, sm, hidden = key
            assert arch in nd.ARCHES, key
            assert type(sm) is int and sm > 0, key
            assert type(hidden) is int, key
            assert hidden in nd.supported_hidden_sizes(arch), key
            assert valid(cell), (key, cell)
    boards = sorted({*nd.BWD_SLAB_ORDER_OVERRIDES, *nd.BWD_SLAB_LPT_OVERRIDES})
    for arch, sm, hidden in boards:
        key = (arch, sm, hidden)
        order, entry = _order_cell(arch, sm, hidden), _lpt_cell(arch, sm, hidden)
        table_order = nd.BWD_SLAB_ORDER[hidden][arch]
        table_entry = _lpt_table(hidden)[arch]
        bands = entry if entry is not None and isinstance(entry[0], tuple) else ()
        edges = sorted({t for t, _ in (*order, *bands) if t is not None})
        route = nd.route_modules(arch, hidden, "bwd_finish")
        for T in sorted({1, *edges, *(t + 1 for t in edges)}):
            what = (key, T)
            calibration = _calibration_at(entry, T)
            assert nd.bwd_slab_order(T, arch, hidden, sm_count=sm) == _band_at(
                T, order
            ), what
            assert nd._lpt_calibration(T, arch, hidden, sm_count=sm) == calibration, (
                what
            )
            assert nd.bwd_slab_order(T, arch, hidden) == _band_at(T, table_order), what
            assert nd._lpt_calibration(T, arch, hidden) == _calibration_at(
                table_entry, T
            ), what
            suffix = "_os" if _band_at(T, order) == "slab" else ""
            forms = "_en" if _band_at(T, _slot_l2_cell(arch, sm, hidden)) == "normal" else ""
            forms += "_srs" if _band_at(T, _reset_cell(arch, sm, hidden)) == "split" else ""
            programs = ["dynr" + suffix] + (
                ["lpt" + suffix + forms] if calibration is not None else []
            )
            for program in programs:
                assert _record_of(program, hidden) in route, (what, program)
        first_slab = [i for i, (_t, o) in enumerate(order) if o == "slab"]
        if key in nd.BWD_SLAB_ORDER_OVERRIDES and first_slab and first_slab[0] > 0:
            chunk_to = order[first_slab[0] - 1][0]
            if bands:
                assert bands[0][0] is None or bands[0][0] >= chunk_to, (key, bands)
            for T in (1, chunk_to):
                assert _calibration_at(entry, T) == _calibration_at(table_entry, T), (
                    key,
                    T,
                )


@pytest.mark.cpu_only
def test_gb300_cell_follows_the_chunk_count() -> None:
    """The shipped GB300 order cell (``BWD_SLAB_ORDER_OVERRIDES[GB300_CELL]``) holds where it was measured: its
    ``"slab"`` bands below 63092 are the token-count segments of :data:`GB300_CELL_SPAN` whose column-slab chunk count
    ``P`` (``k7_chunks`` at 152 SMs and hidden 7168: the chunks ``slab_plan`` and the launch grid read) is at least 19
    and where the slab order read faster (all of them but :data:`GB300_CELL_TIE`).  Over every token count of the span:
    each one in a ``"slab"`` band has ``P >= 19`` (18355 of them), so each one with ``P < 19`` lies in a ``"chunk"``
    band, and each one in a ``"chunk"`` band has ``P < 19`` but the segment that keeps the chunk order
    (:data:`GB300_CELL_TIE`, ``P`` 19) -- a change of ``k7_chunks`` or of the cell that moves the chunk count under the
    bands fails here, not on a device.  Outside the span the cell names the table's order: ``"chunk"`` to 33792 (its
    first band; ``P`` 4 at 33792, 19 at 33793 and at 63091) and ``"slab"`` from 63092 (its last band, which starts below
    the span's end)."""
    arch, sm, hidden = GB300_CELL
    cell = nd.BWD_SLAB_ORDER_OVERRIDES[GB300_CELL]
    table = nd.BWD_SLAB_ORDER[hidden][arch]
    (lo, hi), (tie_lo, tie_hi) = GB300_CELL_SPAN, GB300_CELL_TIE
    assert table == ((hi, "chunk"), (None, "slab")), table
    assert cell[0] == (lo - 1, "chunk") and cell[-1] == (None, "slab"), cell
    assert cell[-2][0] < hi, cell
    assert _band_at(tie_lo, cell) == _band_at(tie_hi, cell) == "chunk", cell
    assert [nd.k7_chunks(T, sm, hidden=hidden)[0] for T in (lo - 1, lo, hi)] == [
        4,
        19,
        19,
    ]
    slab_t, previous = 0, 0
    for t_upper, order in cell:
        upper = hi if t_upper is None else min(t_upper, hi)
        for T in range(max(previous + 1, lo), upper + 1):
            P = nd.k7_chunks(T, sm, hidden=hidden)[0]
            if order == "slab":
                assert P >= GB300_CELL_MIN_P, (T, P, t_upper)
                slab_t += 1
            elif tie_lo <= T <= tie_hi:
                assert P == GB300_CELL_MIN_P, (T, P)
            else:
                assert P < GB300_CELL_MIN_P, (T, P, t_upper)
        if t_upper is None or t_upper >= hi:
            break
        previous = t_upper
    assert slab_t == GB300_CELL_SLAB_T, slab_t


@pytest.mark.cpu_only
def test_r200_cells_follow_the_chunk_count() -> None:
    """The shipped R200 order cells at 5120 and 7168 (``BWD_SLAB_ORDER_OVERRIDES`` of sm_107a with 212 SMs) hold the
    rule they were cut by.  The size's ``BWD_SLAB_ORDER`` entry of sm_107a is ``"chunk"`` at every token count, so the
    cells' ``"slab"`` bands are where they change the column slab, and :data:`R200_CELL_SLAB_BOTH` lies in one at both
    sizes.  At 7168 the cell is the chunk order to :data:`R200_CELL_EDGE_7168` tokens, the slab order to
    :data:`R200_CELL_SPAN_7168` and the chunk order above.  At 5120, over every token count to
    :data:`R200_CELL_SPAN_5120` and one above: each band edge is a 64-token tile edge, each token count in a
    ``"slab"`` band has a column-slab chunk count ``P`` (``k7_chunks`` at 212 SMs and hidden 5120: the chunks
    ``slab_plan`` and the launch grid read) of at least :data:`R200_CELL_MIN_P`, each one in a ``"chunk"`` band up to
    the span's end has less but those of :data:`R200_CELL_KEEP_5120` (the whole first run of such chunk counts), and
    the cell names the chunk order above the span -- a change of ``k7_chunks`` or of the cell that moves the chunk
    count under the bands fails here, not on a device."""
    for key in (R200_CELL_5120, R200_CELL_7168):
        arch, sm, hidden = key
        assert nd.BWD_SLAB_ORDER[hidden][arch] == ((None, "chunk"),), key
        cell = nd.BWD_SLAB_ORDER_OVERRIDES[key]
        assert _band_at(R200_CELL_SLAB_BOTH, cell) == "slab", key
    assert nd.BWD_SLAB_ORDER_OVERRIDES[R200_CELL_7168] == (
        (R200_CELL_EDGE_7168, "chunk"),
        (R200_CELL_SPAN_7168, "slab"),
        (None, "chunk"),
    )
    arch, sm, hidden = R200_CELL_5120
    cell = nd.BWD_SLAB_ORDER_OVERRIDES[R200_CELL_5120]
    edges = [t_upper for t_upper, _order in cell[:-1]]
    assert edges == sorted(set(edges)) and all(t % 64 == 0 for t in edges), edges
    assert edges[-1] <= R200_CELL_SPAN_5120 and cell[-1] == (None, "chunk"), cell
    keep_lo, keep_hi = R200_CELL_KEEP_5120
    slab_t, chunk_t, kept_t, previous = 0, 0, 0, 0
    for t_upper, order in cell:
        upper = R200_CELL_SPAN_5120 + 1 if t_upper is None else t_upper
        for T in range(previous + 1, upper + 1):
            P = nd.k7_chunks(T, sm, hidden=hidden)[0]
            kept = keep_lo <= T <= keep_hi
            if order == "slab":
                assert P >= R200_CELL_MIN_P and not kept, (T, P, t_upper)
                slab_t += 1
            elif kept:
                assert P >= R200_CELL_MIN_P, (T, P, t_upper)
                kept_t += 1
            elif T <= R200_CELL_SPAN_5120:
                assert P < R200_CELL_MIN_P, (T, P, t_upper)
                chunk_t += 1
        previous = upper
    assert slab_t and chunk_t and kept_t == keep_hi - keep_lo + 1, (slab_t, kept_t)
    assert slab_t + chunk_t + kept_t == R200_CELL_SPAN_5120, (slab_t, chunk_t, kept_t)


@pytest.mark.cpu_only
def test_draw_and_chain_cells_of_record() -> None:
    """``BWD_SLAB_DRAW_OVERRIDES`` / ``FN_SPLIT_CHAIN_OVERRIDES`` are the board cells of record (:data:`DRAW_CELLS`,
    :data:`CHAIN_CELLS`), exported and well formed: each key ``(arch, sm, hidden)`` has a known architecture, an SM
    count that is a positive int and a hidden size the architecture routes; a draw cell is token-count bands of
    ``"ahead"`` / ``"late"``, a chain cell of ``"dep"`` / ``"dep1"``.  On both sides of every band edge
    ``bwd_slab_draw`` / ``fn_split_bwd_program`` read the cell with its board's SM count, and ``"ahead"`` / ``"dep"``
    without an SM count and with another one; a cell naming another value is a ``ValueError``."""
    assert nd.BWD_SLAB_DRAW_OVERRIDES == DRAW_CELLS
    assert nd.FN_SPLIT_CHAIN_OVERRIDES == CHAIN_CELLS
    assert {
        "BWD_SLAB_DRAW_OVERRIDES",
        "FN_SPLIT_CHAIN_OVERRIDES",
        "bwd_slab_draw",
        "fn_split_bwd_program",
    } <= set(nd.__all__)
    checks = (
        (
            nd.BWD_SLAB_DRAW_OVERRIDES,
            ("ahead", "late"),
            lambda T, arch, sm, hidden: nd.bwd_slab_draw(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.FN_SPLIT_CHAIN_OVERRIDES,
            ("dep", "dep1"),
            lambda T, arch, sm, hidden: nd.fn_split_bwd_program(T, sm, arch, hidden),
        ),
    )
    for cells, values, rule in checks:
        assert cells
        for key, cell in cells.items():
            arch, sm, hidden = key
            assert arch in nd.ARCHES and type(sm) is int and sm > 0, key
            assert type(hidden) is int and hidden in nd.supported_hidden_sizes(arch), key
            assert _valid_bands(cell, lambda value, values=values: value in values), (
                key,
                cell,
            )
            edges = {t + side for t, _ in cell if t is not None for side in (0, 1)}
            for T in sorted({1, *edges}):
                want_v = _band_at(T, cell)
                if values == ("dep", "dep1") and any(lo <= T <= hi for lo, hi in SPLIT_PAIRS.get(key, ())):
                    want_v += "_srs"
                assert rule(T, arch, sm, hidden) == want_v, (key, T)
                for other in (None, sm - 4, sm + 4):
                    assert rule(T, arch, other, hidden) == values[0], (key, other, T)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(nd.BWD_SLAB_DRAW_OVERRIDES, ("sm_100a", 148, HIDDEN), ((None, "first"),))
        with pytest.raises(ValueError, match="names the draw"):
            nd.bwd_slab_draw(1, "sm_100a", HIDDEN, sm_count=148)
        patch.setitem(nd.FN_SPLIT_CHAIN_OVERRIDES, ("sm_100a", 148, HIDDEN), ((None, "dep2"),))
        with pytest.raises(ValueError, match="names the chain"):
            nd.fn_split_bwd_program(1, 148, "sm_100a", HIDDEN)


@pytest.mark.cpu_only
def test_draw_cells_follow_the_unit_count() -> None:
    """Each draw cell of record holds the rule it was cut by: on every 64-token tile up to :data:`DRAW_SPAN` tokens,
    at both ends of the tile, the board draws ``"late"`` exactly where ``k7_chunks`` of the board (its SM count,
    hidden size and architecture: the part count of its cell in :data:`PARTS_CELLS` where one is named) gives at
    most one unit per SM (one unit per CTA) and the tile is not one of the cell's :data:`DRAW_DROPPED` tiles, and
    ``"ahead"`` everywhere else (GB300 at 7168 draws ahead from 513 to 544 tokens, whose five chunks give 560 units,
    and late at 576 tokens, one chunk of 112 units); the cell's last band names ``"ahead"``.  A change of
    ``k7_chunks`` or of a cell that moves the unit count under the bands fails here, not on a device."""
    assert set(nd.BWD_SLAB_DRAW_OVERRIDES) == set(DRAW_CELLS)
    for key, cell in nd.BWD_SLAB_DRAW_OVERRIDES.items():
        if key in {("sm_103a", 152, 5120), ("sm_107a", 212, 4096), ("sm_107a", 212, 5120), ("sm_107a", 212, 7168)}:
            assert cell[-1] == (None, "ahead"), key
            continue
        arch, sm, hidden = key
        dropped = DRAW_DROPPED.get(key, ())
        assert cell[-1] == (None, "ahead"), key
        late = 0
        for tile in range(1, DRAW_SPAN // 64 + 1):
            for T in (64 * tile - 63, 64 * tile):
                units = nd.k7_chunks(T, sm, hidden=hidden, arch=arch)[1]
                assert units == _chunks_at(T, sm, arch, hidden)[1], (key, T)
                kept = any(lo <= T <= hi for lo, hi in dropped)
                want = "late" if units <= sm and not kept else "ahead"
                assert _band_at(T, cell) == want, (key, T, units)
                assert nd.bwd_slab_draw(T, arch, hidden, sm_count=sm) == want, (key, T)
                late += want == "late"
        assert late, key
        # inside a tile: the edges of the board's part-count bands (GB300 at 7168: 512 / 513 and 544 / 545)
        for T in PARTS_EDGES.get(key, ()):
            units = _chunks_at(T, sm, arch, hidden)[1]
            want = "late" if units <= sm and not any(lo <= T <= hi for lo, hi in dropped) else "ahead"
            assert _band_at(T, cell) == want == nd.bwd_slab_draw(T, arch, hidden, sm_count=sm), (key, T, units)


def _relay_want(key: tuple, T: int) -> str:
    """The chain of the cell ``key`` at ``T`` by :data:`RELAY_SPANS`: ``"dep1"`` inside the span but the cell's
    :data:`CHAIN_DROPPED` ranges, ``"dep"`` everywhere else."""
    first, last = RELAY_SPANS[key]
    kept = any(lo <= T <= hi for lo, hi in CHAIN_DROPPED.get(key, ()))
    return "dep1" if first <= T <= last and not kept else "dep"


@pytest.mark.cpu_only
def test_relay_cells() -> None:
    """The chain cells of record hold the relay's bands (:data:`RELAY_SPANS`): ``"dep1"`` on B200 (sm_100a with 148
    SMs) up to 4096 tokens at hidden 4096 and 7168 (at 4096 but the cell's :data:`CHAIN_DROPPED` range, 1665 to 1728
    tokens) and from 2048 to 4096 tokens at 5120, on GB300 (sm_103a with 152 SMs) from 4096 to 8192 tokens at 4096
    and from 1024 to 49152 tokens at 7168; ``"dep"`` at every other token count; no other board or hidden size has a
    cell.  Both ends of every span and kept range, with their outside neighbours, read their chain in the cell and
    from ``fn_split_bwd_program`` at the board's SM count, so a moved edge fails here."""
    assert set(nd.FN_SPLIT_CHAIN_OVERRIDES) == set(RELAY_SPANS)
    assert {
        (arch, hidden) for arch, _sm, hidden in nd.FN_SPLIT_CHAIN_OVERRIDES
    } == set(SPLIT_BOTH)
    for key, cell in nd.FN_SPLIT_CHAIN_OVERRIDES.items():
        arch, sm, hidden = key
        first, last = RELAY_SPANS[key]
        dropped = CHAIN_DROPPED.get(key, ())
        assert all(first < lo <= hi < last for lo, hi in dropped), key
        edges = {t + side for t, _ in cell if t is not None for side in (0, 1)}
        ends = {
            t + side
            for r in ((first, last), *dropped)
            for t in r
            for side in (-1, 0, 1)
        }
        points = {1, 2, 4095, 4096, 4097, 8192, 8193, 49152, 49153, 65536}
        points |= edges | ends
        for T in sorted(t for t in points if t > 0):
            want = _relay_want(key, T)
            assert _band_at(T, cell) == want, (key, T)
            prog_want = want + ("_srs" if any(lo <= T <= hi for lo, hi in SPLIT_PAIRS.get(key, ())) else "")
            assert nd.fn_split_bwd_program(T, sm, arch, hidden) == prog_want, (key, T)
        assert _band_at(first, cell) == _band_at(last, cell) == "dep1", key
        assert _band_at(last + 1, cell) == "dep", key
        assert first == 1 or _band_at(first - 1, cell) == "dep", key
        for lo, hi in dropped:
            assert _band_at(lo - 1, cell) == "dep1", (key, lo)
            assert _band_at(hi + 1, cell) == "dep1", (key, hi)
            assert _band_at(lo, cell) == _band_at(hi, cell) == "dep", (key, lo, hi)


@pytest.mark.cpu_only
def test_late_and_relay_records_ship_where_the_cells_route_them() -> None:
    """A late-draw record of a size ships on exactly the architectures of the size's draw cells whose ``"late"`` bands
    meet the record's unit order on the same board (:func:`_order_cell`: ``dynr_late`` a ``"chunk"`` band,
    ``dynr_os_late`` a ``"slab"`` band), and its route holds it on each of them; a size without such a cell has no
    ``dynr_late`` / ``dynr_os_late`` record (the warp-3 arrival form of 5120, a late-draw build too, ships by its
    arrival cell: :func:`test_arrival_records_ship_where_the_cells_route_them`).  A fn split's ``"dep1"`` copy ships
    on exactly the architectures of its size's chain cells with a ``"dep1"`` band, and the ``bwd_finish`` routes of
    each of them (and its pre-handoff route at 5120) hold it right after its ``"dep"`` split (after that split's
    ``_srs`` copy where the pair is one of :data:`SPLIT_SRS`)."""
    for hidden in HIDDEN_SIZES:
        for name, want_order in (
            (_slab_late(hidden), "chunk"),
            (_slab_os_late(hidden), "slab"),
        ):
            arches = set()
            for (arch, sm, size), draw in nd.BWD_SLAB_DRAW_OVERRIDES.items():
                if size != hidden:
                    continue
                order = _order_cell(arch, sm, hidden)
                edges = sorted({t for t, _ in (*draw, *order) if t is not None})
                if any(
                    _band_at(T, draw) == "late"
                    and _band_at(T, order) == want_order
                    and _band_at(T, _slot_l2_cell(arch, sm, hidden)) != "normal"
                    for T in (1, *(t + 1 for t in edges))
                ):
                    arches.add(arch)
            assert arches <= set(OWN.get(name, ())), (name, sorted(arches))
            assert (name in nd.MODULES) == (name in OWN), name
            for arch in arches:
                assert name in nd.route_modules(arch, hidden, "bwd_finish"), (name, arch)
    relay = {
        (arch, hidden)
        for (arch, _sm, hidden), cell in nd.FN_SPLIT_CHAIN_OVERRIDES.items()
        if any(chain == "dep1" for _t, chain in cell)
    }
    assert relay == set(SPLIT_BOTH)
    for arch, hidden in SPLIT_BOTH:
        dep, dep1 = _atomic_splits(arch, hidden)
        arches = {a for a, h in relay if h == hidden and _atomic_split(a, hidden) == dep}
        assert set(nd.MODULES[dep1]["arches"]) == arches, (dep1, sorted(arches))
        kinds = ["bwd_finish"]
        if hidden in nd.handoff_hidden_sizes(arch):
            kinds.append("bwd_finish_handoff")
        for kind in kinds:
            route = list(nd.route_modules(arch, hidden, kind))
            srs = _srs_split(arch, hidden)
            after = [srs, dep1] if srs else [dep1]
            assert route[route.index(dep) + 1 : route.index(dep) + 1 + len(after)] == after, (arch, hidden, kind)


# The boards the draw / chain cells are checked against: the boards of record, GB200 (sm_100a with 152 SMs), B300
# (sm_103a with 148 SMs) and R200 with 212 SMs.
CELL_BOARDS = (*det.RULES_BOARDS, ("sm_100a", 152), ("sm_103a", 148), ("sm_107a", 212))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("arch", "sm"), (*CELL_BOARDS, *((arch, None) for arch in det.ARCHES))
)
def test_relay_sweep(arch: str, sm: int | None) -> None:
    """On every board of :data:`CELL_BOARDS` and without an SM count, at every hidden size the architecture routes,
    ``fn_split_bwd_program`` names ``"dep1"`` exactly at the token counts of the board's chain cell that
    :func:`_relay_want` gives ``"dep1"`` (:data:`RELAY_SPANS` without :data:`CHAIN_DROPPED`), ``"dep_srs"`` at the
    token counts of the board's :data:`SPLIT_PAIRS` spans (the column slab's count reset, in a ``"dep"`` band), and
    ``"dep"`` at every other token count and on every board without a cell: every token count up to
    :data:`RELAY_SWEEP`, then both ends of every 64-token tile up to :data:`DRAW_SPAN`.  Where the rule names
    ``"dep1"`` (``"dep_srs"``), the ``bwd_finish`` route of the size holds the ``"dep1"`` (``"dep_srs"``) split."""
    tiles = range(RELAY_SWEEP // 64 + 1, DRAW_SPAN // 64 + 1)
    token_counts = (
        *range(1, RELAY_SWEEP + 1),
        *(T for tile in tiles for T in (64 * tile - 63, 64 * tile)),
    )
    for hidden in _arch_sizes(arch):
        key = (arch, sm, hidden)
        relay = paired = 0
        for T in token_counts:
            want = _relay_want(key, T) if key in RELAY_SPANS else "dep"
            if any(lo <= T <= hi for lo, hi in SPLIT_PAIRS.get(key, ())):
                assert want == "dep", (key, T, want)
                want = "dep_srs"
            assert nd.fn_split_bwd_program(T, sm, arch, hidden) == want, (key, T)
            relay += want == "dep1"
            paired += want == "dep_srs"
        assert bool(relay) == (key in RELAY_SPANS), (key, relay)
        assert bool(paired) == (key in SPLIT_PAIRS), (key, paired)
        route = nd.route_modules(arch, hidden, "bwd_finish")
        if relay:
            assert _atomic_splits(arch, hidden)[1] in route, key
        if paired:
            assert _srs_split(arch, hidden) in route, key


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
@pytest.mark.parametrize(("arch", "sm"), CELL_BOARDS)
def test_draw_and_chain_cells_change_only_their_board(
    arch: str, sm: int, deterministic_algorithms: bool, monkeypatch
) -> None:
    """The draw, fold-at, arrival, first-unit, dX-store, X-stage, unit-end, reset, slot-store-hint, slot-drop,
    store-delay, two-size and chain cells
    of record change the ``bwd_finish`` selection of their own board alone: on every board of :data:`CELL_BOARDS`, at
    every hidden size the architecture routes, at the token counts of record and on both sides of every band edge of
    the cells, with ``torch.use_deterministic_algorithms(True)`` and without, the selection equals the one with the
    thirteen tables
    emptied -- except on a cell's board in its bands: in a geometry band of a two-size cell the column slab is the
    ``lpt`` record (``lpt_en_srs`` in a ``"split"`` and ``"normal"`` band) in place of the ``dynr`` record selected
    without the cells; in a ``"w3"`` band it is the warp-3
    arrival copy of the ``dynr_os`` record selected without the cells; elsewhere in a ``"late"`` band it is the
    late-draw copy of the record selected without the cells (``dynr`` / ``dynr_os`` of the size; ``dynr_en_late_srs``
    in a ``"split"`` and ``"normal"`` band) and, in a
    ``"cta_end"`` band too, the after-loop copy of the late-draw ``dynr_late``, and in a ``"static"`` band too its
    static-first-unit copy; in a ``"w3"`` band of a dX-store cell (each of 0 ns in the board's store-delay cell) the
    ``dynr`` record is its warp-3 dX-store copy without the dX-store delay, in a ``"box"`` band of an X-stage cell
    that copy's per-box X-stage copy, in a ``"discard"`` band of a slot-drop cell the slot-drop copy of either
    (:func:`_dxw_want`), and in a ``"stg_first"`` band of a unit-end cell (a ``"split"`` band of a reset cell, a
    ``"normal"`` band of a slot-store-hint cell) the EVICT_NORMAL form of the per-box copy's unit-end copy; each column
    slab with ``_srs`` runs with the ``_srs`` copy of the ``"dep"`` fn split; elsewhere in a band of a delay
    of a
    store-delay cell the ``dynr`` / after-loop record so named is its copy without the dX-store delay; in a
    ``"normal"`` band of the slot-store-hint cell of a board without a reset cell (B200) the after-loop and warp-3
    arrival records are their EVICT_NORMAL forms; outside the ``"w3"`` bands a ``"discard"`` band names the slot-drop
    copy of the ``dynr`` / ``dynr_os`` record; in a ``"dep1"`` band the fn split is the ``"dep1"`` copy of the
    ``"dep"`` split, every other record the same."""
    edges = {
        t + side
        for cells in (
            nd.BWD_SLAB_DRAW_OVERRIDES,
            nd.BWD_SLAB_FOLD_AT_OVERRIDES,
            nd.BWD_SLAB_ARRIVAL_OVERRIDES,
            nd.BWD_SLAB_FIRST_UNIT_OVERRIDES,
            nd.BWD_SLAB_DX_STORE_OVERRIDES,
            nd.BWD_SLAB_X_STAGE_OVERRIDES,
            nd.BWD_SLAB_UNIT_END_OVERRIDES,
            nd.BWD_SLAB_RESET_OVERRIDES,
            nd.BWD_SLAB_SLOT_L2_OVERRIDES,
            nd.BWD_SLAB_SLOT_DROP_OVERRIDES,
            nd.BWD_SLAB_STORE_DELAY_OVERRIDES,
            nd.BWD_SLAB_LPT_OVERRIDES,
            nd.FN_SPLIT_CHAIN_OVERRIDES,
        )
        for cell in cells.values()
        for t, _ in cell
        if t is not None
        for side in (0, 1)
    }
    token_counts = sorted({*T_VALUES, *edges})

    def selection() -> dict:
        return {
            (hidden, T): nd.selected_modules(
                arch,
                hidden,
                "bwd_finish",
                rows=T,
                sm_count=sm,
                deterministic_algorithms=deterministic_algorithms,
            )
            for hidden in _arch_sizes(arch)
            for T in token_counts
        }

    shipped = selection()
    monkeypatch.setattr(nd, "BWD_SLAB_DRAW_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_FOLD_AT_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_ARRIVAL_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_FIRST_UNIT_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_UNIT_END_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_RESET_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_SLOT_L2_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_SLOT_DROP_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
    monkeypatch.setattr(nd, "FN_SPLIT_CHAIN_OVERRIDES", {})
    _clear_plans()
    without = selection()
    _clear_plans()
    changed, expected = set(), set()
    for (hidden, T), names in shipped.items():
        key, base = (arch, sm, hidden), list(without[hidden, T])
        lpt = _lpt_cell_want(key, T) is not None
        en = _slot_l2_want(key, T) == "normal"
        dl = _slot_drop_want(key, T) == "discard"
        w3 = not lpt and key in ARRIVAL_CELLS and _band_at(T, ARRIVAL_CELLS[key]) == "w3"
        late = not lpt and not w3 and key in DRAW_CELLS and _band_at(T, DRAW_CELLS[key]) == "late"
        relay = key in CHAIN_CELLS and _band_at(T, CHAIN_CELLS[key]) == "dep1"
        cf = late and key in FOLD_AT_CELLS and _band_at(T, FOLD_AT_CELLS[key]) == "cta_end"
        fs = cf and _first_unit_want(key, T) == "static"
        dxw = not lpt and not w3 and not late and _dx_store_want(key, T) == "w3"
        xbox = dxw and _x_stage_want(key, T) == "box"
        ues = dxw and _unit_end_want(key, T) == "stg_first"
        srs = not w3 and not cf and _reset_want(key, T) == "split"
        delay = None if lpt else _store_delay_want(key, T)
        # a count reset runs EVICT_NORMAL; the other EVICT_NORMAL forms of record are after-loop folds of a board
        # without a reset cell, and the slot drop runs on a grid fold without the late draw or the count reset
        assert en == srs or (en and (cf or w3)), (hidden, T, en, srs)
        assert not dl or not (en or srs or late or w3 or lpt), (hidden, T, dl)
        if lpt:
            assert base[-1] == _slab(hidden), (hidden, T, base)
            base[-1] = _lpt_en_srs(hidden) if srs else _lpt(hidden)
        if w3:
            assert base[-1] == _slab_os(hidden), (hidden, T, base)
            base[-1] = _record_of("dynr_os" + ("_en" if en else "") + "_late_cf_w3", hidden)
        if arch == "sm_107a" and not deterministic_algorithms:
            if relay:
                dep, dep1 = _atomic_splits(arch, hidden)
                base[base.index(dep)] = dep1
                changed.add((hidden, T))
                expected.add((hidden, T))
            rkey = (arch, sm, hidden)
            if rkey in nd.BWD_SLAB_RED_DX_STORE_OVERRIDES and "_dxw" not in base[-1] and _band_at(T, nd.BWD_SLAB_RED_DX_STORE_OVERRIDES[rkey]) == "w3":
                base[-1] = base[-1].replace("__dynr_os", "__dynr_os_dxw_xrb_xfb_sd0", 1) if "__dynr_os" in base[-1] else base[-1].replace("__dynr", "__dynr_dxw_xrb_xfb_sd0", 1)
                changed.add((hidden, T))
                expected.add((hidden, T))
            assert shipped[hidden, T] == tuple(base), (hidden, T, shipped[hidden, T], base)
            continue
        if late:
            copies = {_slab(hidden): _slab_late(hidden), _slab_os(hidden): _slab_os_late(hidden)}
            assert base[-1] in copies, (hidden, T, base)
            base[-1] = copies[base[-1]]
            if srs:
                assert base[-1] == _slab_late(hidden), (hidden, T, base)
                base[-1] = _slab_en_late_srs(hidden)
        if cf:
            assert base[-1] == _slab_late(hidden), (hidden, T, base)
            base[-1] = _slab_late_cf(hidden)
        if fs:
            base[-1] = _slab_late_cf_fs(hidden)
        if dxw:
            assert delay == 0 and base[-1] in (_slab(hidden), _slab_os(hidden)), (hidden, T, delay, base)
            if ues or srs:
                assert xbox and ues and srs, (hidden, T, xbox, ues, srs)
            os_p = "_os" if base[-1] == _slab_os(hidden) else ""
            base[-1] = _record_of(_dxw_want(key, T).replace("dynr", "dynr" + os_p, 1), hidden)
        elif delay is not None:
            assert delay == 0, (hidden, T, delay)
            copies = {
                _slab(hidden): _slab_sd0(hidden),
                _slab_late_cf(hidden): _slab_late_cf_sd0(hidden),
                _slab_late_cf_fs(hidden): SLAB_EN_LATE_CF_FS_SD0 + _suffix(hidden),
                _slab_os_late(hidden): SLAB_OS_LATE_SD0 + _suffix(hidden),
                _slab_os_late_cf_w3(hidden): SLAB_OS_EN_LATE_CF_W3_SD0 + _suffix(hidden),
                SLAB_OS_EN_LATE_CF_W3 + _suffix(hidden): SLAB_OS_EN_LATE_CF_W3_SD0 + _suffix(hidden),
            }
            assert base[-1] in copies, (hidden, T, base)
            base[-1] = copies[base[-1]]
        if cf and en:
            program = base[-1].split("__", 1)[1].split("__", 1)[0]
            if "_en_" not in program:
                base[-1] = _record_of(program.replace("dynr", "dynr_en", 1), hidden)
        if dl and not dxw:
            # the slot-drop copy of the grid fold (dynr above the dX-store bands on GB300, dynr_os on B200)
            assert base[-1] in (_slab(hidden), _slab_os(hidden)), (hidden, T, base)
            base[-1] = _record_of(nd.MODULES[base[-1]]["select_rule"]["program"] + "_dl", hidden)
        if relay:
            dep, dep1 = _atomic_splits(arch, hidden)
            base[base.index(dep)] = dep1
        if srs:
            assert not relay and (dxw or late or lpt), (hidden, T, base)
            base[base.index(_atomic_split(arch, hidden))] = _srs_split(arch, hidden)
        assert names == tuple(base), (hidden, T, names, without[hidden, T])
        if names != without[hidden, T]:
            changed.add((hidden, T))
        if lpt or w3 or late or relay or dxw or srs or dl or delay is not None:
            expected.add((hidden, T))
    assert changed == expected, sorted(changed ^ expected)[:10]
    boards = {
        (a, s)
        for a, s, _h in (
            *DRAW_CELLS, *FOLD_AT_CELLS, *ARRIVAL_CELLS, *FIRST_UNIT_CELLS, *DX_STORE_CELLS, *X_STAGE_CELLS,
            *UNIT_END_CELLS, *RESET_CELLS, *SLOT_L2_CELLS, *SLOT_DROP_CELLS,
            *STORE_DELAY_CELLS,
            *LPT_OVERRIDES, *CHAIN_CELLS,
        )
    }  # fmt: skip
    assert bool(changed) == ((arch, sm) in boards), (arch, sm)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "key",
    sorted(
        {
            *DRAW_CELLS, *FOLD_AT_CELLS, *ARRIVAL_CELLS, *FIRST_UNIT_CELLS, *DX_STORE_CELLS, *X_STAGE_CELLS,
            *UNIT_END_CELLS, *RESET_CELLS, *SLOT_L2_CELLS, *SLOT_DROP_CELLS,
            *STORE_DELAY_CELLS,
            *LPT_OVERRIDES, *CHAIN_CELLS,
        }
    ),
)  # fmt: skip
def test_cell_edges_select_their_records(key: tuple) -> None:
    """On a cell's board, on both sides of every band edge of its draw, fold-at, arrival, first-unit, dX-store,
    X-stage, unit-end, reset, slot-store-hint, slot-drop, store-delay, two-size and chain cells (and at 1 token), the
    ``bwd_finish`` selection
    holds one fn split and one column slab: the column slab of :func:`_program_at` (the late-draw copy in a ``"late"``
    band, its after-loop copy in a ``"cta_end"`` band, the warp-3 arrival copy in a ``"w3"`` band of an arrival cell,
    the static-first-unit copy in a ``"static"`` band, the warp-3 dX-store copy without the dX-store delay in a
    ``"w3"`` band of a dX-store cell, its slot-drop copy in a ``"discard"`` band of a slot-drop cell, its per-box
    X-stage copy in a ``"box"`` band of an X-stage cell, the EVICT_NORMAL form of that copy's unit-end copy in a
    ``"stg_first"`` band of a unit-end cell, the EVICT_NORMAL form of the late draw or of the ``lpt`` record with the
    count reset in a ``"split"`` band of a reset cell, the slot-drop copies of the per-box X-stage copy, ``dynr`` and
    ``dynr_os`` and the EVICT_NORMAL forms of the after-loop records in the ``"discard"`` / ``"normal"`` bands of the
    board's slot cells, each of them seen, the copies
    without the dX-store delay the board routes in a band of 0 ns, the ``lpt`` record in a geometry band)
    and the fn
    split of :func:`_split_at` (the ``"dep1"`` copy in a ``"dep1"`` band, the ``_srs`` copy of the ``"dep"`` split with
    a column slab that carries ``_srs``), with and without
    ``torch.use_deterministic_algorithms(True)`` (these forms keep the fold, so both select the same records); no
    record of :data:`KEPT_PROGRAMS` is selected."""
    arch, sm, hidden = key
    cells = [
        c[key]
        for c in (
            DRAW_CELLS, FOLD_AT_CELLS, ARRIVAL_CELLS, FIRST_UNIT_CELLS, DX_STORE_CELLS, X_STAGE_CELLS, UNIT_END_CELLS,
            RESET_CELLS, SLOT_L2_CELLS, SLOT_DROP_CELLS,
            STORE_DELAY_CELLS,
            LPT_OVERRIDES, CHAIN_CELLS,
        )
        if key in c
    ]  # fmt: skip
    edges = {t + side for cell in cells for t, _ in cell if t is not None for side in (0, 1)}
    seen = set()
    for T in sorted({1, *edges}):
        for flag in (False, True):
            names = nd.selected_modules(
                arch, hidden, "bwd_finish", rows=T, sm_count=sm, deterministic_algorithms=flag
            )
            slabs = [n for n in names if nd.MODULES[n]["role"] == "bwd_slab"]
            splits = [n for n in names if nd.MODULES[n]["role"] == "fn_split_bwd"]
            assert slabs == [_slab_record(T, sm, arch, hidden, flag)], (T, flag, names)
            assert splits == [_split_at(T, sm, arch, hidden, flag)], (T, flag, names)
            seen |= {*slabs, *splits}
    if key in DRAW_CELLS:
        assert seen & {
            _slab_late(hidden), _slab_os_late(hidden), SLAB_OS_LATE_SD0 + _suffix(hidden),
            _slab_late_cf(hidden), SLAB_EN_LATE_CF + _suffix(hidden),
            SLAB_EN_LATE_CF_FS + _suffix(hidden), SLAB_EN_LATE_CF_FS_SD0 + _suffix(hidden),
        }, seen
    if key in FOLD_AT_CELLS:
        assert {
            _slab_late_cf(hidden), SLAB_EN_LATE_CF + _suffix(hidden),
            SLAB_EN_LATE_CF_FS + _suffix(hidden), SLAB_EN_LATE_CF_FS_SD0 + _suffix(hidden),
        } & seen, seen
    if key in ARRIVAL_CELLS:
        arrivals = {_slab_os_late_cf_w3(hidden), _record_of("dynr_os_en_late_cf_w3", hidden), SLAB_OS_EN_LATE_CF_W3_SD0 + _suffix(hidden)}
        assert arrivals & seen, seen
    if key in FIRST_UNIT_CELLS:
        assert {_slab_late_cf_fs(hidden), SLAB_EN_LATE_CF_FS + _suffix(hidden), SLAB_EN_LATE_CF_FS_SD0 + _suffix(hidden)} & seen, seen
    if key in DX_STORE_CELLS:
        dx_forms = {_slab_dxw_sd0(hidden), _slab_dl_dxw_sd0(hidden), _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden), SLAB_OS_DL_DXW_XRB_XFB_SD0 + _suffix(hidden)}
        assert dx_forms & seen, seen
    if key in X_STAGE_CELLS:
        xs_forms = {_slab_dxw_xrb_xfb_sd0(hidden), _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden), SLAB_OS_DL_DXW_XRB_XFB_SD0 + _suffix(hidden)}
        assert xs_forms & seen, seen
    if key in UNIT_END_CELLS:
        assert {_slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden), _srs_split(arch, hidden)} <= seen, seen
    if key in RESET_CELLS:
        paired = {
            name
            for name in (_slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden), _slab_en_late_srs(hidden), _lpt_en_srs(hidden))
            if arch in OWN.get(name, ())
        }
        assert paired and paired & seen and {_slab(hidden), _atomic_split(arch, hidden), _srs_split(arch, hidden)} <= seen, seen
    if key in SLOT_L2_CELLS:
        forms = {
            name
            for name in (
                _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden), _slab_en_late_srs(hidden), _lpt_en_srs(hidden),
                *(
                    _record_of(program, hidden)
                    for program in (
                        "dynr_en_late_cf_fs", "dynr_en_late_cf_fs_sd0", "dynr_os_en_late_cf_w3",
                        "dynr_os_en_late_cf_w3_sd0", "dynr_en_late_cf_sd0", "dynr_en_late_cf",
                    )
                ),
            )
            if arch in OWN.get(name, ())
        }
        assert forms and forms & seen, seen
    if key in SLOT_DROP_CELLS:
        drops = {
            name
            for name in (
                _slab_dl_dxw_sd0(hidden),
                _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden),
                _record_of("dynr_os_dl_dxw_xrb_xfb_sd0", hidden),
                _record_of("dynr_dl", hidden),
                _record_of("dynr_os_dl", hidden),
            )
            if arch in OWN.get(name, ())
        }
        assert drops and drops & seen, seen
    if key in STORE_DELAY_CELLS:
        copies = {
            name
            for name in (
                _slab_sd0(hidden), _slab_late_cf_sd0(hidden), _record_of("dynr_en_late_cf_sd0", hidden),
                SLAB_EN_LATE_CF_FS_SD0 + _suffix(hidden),
                SLAB_OS_LATE_SD0 + _suffix(hidden),
                SLAB_OS_EN_LATE_CF_W3_SD0 + _suffix(hidden),
                _slab_dl_dxw_sd0(hidden), _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden),
                SLAB_OS_DL_DXW_XRB_XFB_SD0 + _suffix(hidden),
                _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden),
            )
            if arch in OWN.get(name, ())
        }
        assert copies and copies & seen, seen
    if key in LPT_OVERRIDES:
        assert {_slab(hidden), _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden)} & seen and {_lpt(hidden), _lpt_en_srs(hidden)} & seen, seen
    if key in CHAIN_CELLS:
        assert _atomic_splits(arch, hidden)[1] in seen, seen
    # the records no cell routes any more (KEPT_PROGRAMS): never selected
    kept = {_record_of(program, hidden) for program in KEPT_PROGRAMS}
    assert not kept & seen, sorted(kept & seen)


@pytest.mark.cpu_only
def test_fold_at_cells_of_record() -> None:
    """``BWD_SLAB_FOLD_AT_OVERRIDES`` is the fold-at cells of record (:data:`FOLD_AT_CELLS`), exported and well formed:
    each key ``(arch, sm, hidden)`` is a key of a draw cell, each cell token-count bands of ``"grid"`` /
    ``"cta_end"`` closed by ``"grid"``, and its ``"cta_end"`` bands are the spans of :data:`FOLD_AT_SPANS`.  At 1 token,
    at both ends of every span and at their outside neighbours, ``bwd_slab_fold_at`` reads the cell with its board's
    SM count, and ``"grid"`` without an SM count and with another one; a cell naming another value is a
    ``ValueError``."""
    assert nd.BWD_SLAB_FOLD_AT_OVERRIDES == FOLD_AT_CELLS
    assert {"BWD_SLAB_FOLD_AT_OVERRIDES", "bwd_slab_fold_at"} <= set(nd.__all__)
    assert set(FOLD_AT_CELLS) == set(FOLD_AT_SPANS) and set(FOLD_AT_CELLS) <= set(DRAW_CELLS)
    for key, cell in nd.BWD_SLAB_FOLD_AT_OVERRIDES.items():
        arch, sm, hidden = key
        assert arch in nd.ARCHES and type(sm) is int and sm > 0, key
        assert type(hidden) is int and hidden in nd.supported_hidden_sizes(arch), key
        assert _valid_bands(cell, lambda value: value in ("grid", "cta_end")), (key, cell)
        assert cell[-1] == (None, "grid"), key
        spans, lower = [], 1
        for upper, value in cell[:-1]:
            if value == "cta_end":
                spans.append((lower, upper))
            lower = upper + 1
        assert tuple(spans) == FOLD_AT_SPANS[key], (key, spans)
        ends = {T + side for span in spans for T in span for side in (-1, 0, 1)}
        for T in sorted(t for t in {1, *ends} if t > 0):
            want = _fold_at_want(key, T)
            assert _band_at(T, cell) == want, (key, T)
            assert nd.bwd_slab_fold_at(T, arch, hidden, sm_count=sm) == want, (key, T)
            for other in (None, sm - 4, sm + 4):
                assert nd.bwd_slab_fold_at(T, arch, hidden, sm_count=other) == "grid", (key, other, T)
        for lo, hi in spans:
            assert _fold_at_want(key, lo) == _fold_at_want(key, hi) == "cta_end", (key, lo, hi)
            assert _fold_at_want(key, hi + 1) == "grid", (key, hi)
            assert lo == 1 or _fold_at_want(key, lo - 1) == "grid", (key, lo)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(nd.BWD_SLAB_FOLD_AT_OVERRIDES, ("sm_100a", 148, HIDDEN), ((None, "loop"),))
        with pytest.raises(ValueError, match="names the fold placement"):
            nd.bwd_slab_fold_at(1, "sm_100a", HIDDEN, sm_count=148)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
def test_fold_at_bands_hold_late_draw_cells(deterministic_algorithms: bool) -> None:
    """Every token count of every ``"cta_end"`` span of :data:`FOLD_AT_SPANS` is a one-unit cell of the late-draw
    ``dynr_late`` on its board: ``k7_chunks`` at the board's SM count and hidden size gives at most one unit per SM,
    the draw band is ``"late"``, the unit order ``"chunk"`` and no two-size geometry fires, so the column-slab rule
    names ``dynr_late_cf`` there (``dynr_late_cf_fs`` in a ``"static"`` band of the board's first-unit cell, with
    ``_sd<ns>`` in a band of a delay of its store-delay cell, and its EVICT_NORMAL form ``dynr_en_late_cf`` in a
    ``"normal"`` band of its slot-store-hint cell), with and without ``torch.use_deterministic_algorithms(True)``, and
    ``dynr_late`` (with that ``_en`` and ``_sd<ns>``) with the fold-at table emptied; at the outside neighbours of
    every span it names no after-loop program."""
    for key, spans in FOLD_AT_SPANS.items():
        arch, sm, hidden = key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                if key not in {("sm_103a", 152, 5120), ("sm_107a", 212, 5120)}:
                    assert nd.k7_chunks(T, sm, hidden=hidden, arch=arch)[1] <= sm, (key, T)
                assert _band_at(T, _draw_cell(arch, sm, hidden)) == "late", (key, T)
                assert _band_at(T, _order_cell(arch, sm, hidden)) == "chunk", (key, T)
                assert nd.lpt_chunks(T, sm, arch, hidden=hidden) is None, (key, T)
                got = nd.bwd_slab_atomic_program(
                    T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
                )
                en = "_en" if _slot_l2_want(key, T) == "normal" else ""
                fs = "_fs" if _first_unit_want(key, T) == "static" else ""
                if arch == "sm_107a" and not deterministic_algorithms:
                    assert got == "dynr_red", (key, T, got)
                else:
                    delay = _store_delay_want(key, T)
                    want = "dynr" + en + "_late_cf" + fs + ("" if delay is None else f"_sd{delay}")
                    assert got == want, (key, T, got)
            for T in (lo - 1, hi + 1):
                if T > 0 and _fold_at_want(key, T) == "grid":
                    got = nd.bwd_slab_atomic_program(
                        T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
                    )
                    assert "_cf" not in got or "_w3" in got, (key, T, got)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nd, "BWD_SLAB_FOLD_AT_OVERRIDES", {})
        for (arch, sm, hidden), spans in FOLD_AT_SPANS.items():
            for lo, hi in spans:
                for T in (lo, hi):
                    got = nd.bwd_slab_atomic_program(
                        T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
                    )
                    if arch == "sm_107a" and not deterministic_algorithms:
                        assert got == "dynr_red", (arch, sm, hidden, T, got)
                    else:
                        delay = _store_delay_want((arch, sm, hidden), T)
                        sd = "" if delay is None else f"_sd{delay}"
                        en = "_en" if _slot_l2_want((arch, sm, hidden), T) == "normal" else ""
                        assert got == "dynr" + en + "_late" + sd, (arch, sm, hidden, T, got)


@pytest.mark.cpu_only
def test_fold_at_records_ship_where_the_cells_route_them() -> None:
    """The after-loop record ``dynr_late_cf`` of a size ships on exactly the architectures of the size's fold-at
    cells with a ``"cta_end"`` band, and the ``bwd_finish`` route of each of them holds it right after the size's
    late-draw ``dynr_late`` record; a size without such a cell (5120, and sm_103a at 7168) has no ``dynr_late_cf``
    record on its routes (the after-loop record of 5120 is the warp-3 arrival form ``dynr_os_late_cf_w3`` of
    sm_100a's ``bwd_finish``, which its arrival cell routes:
    :func:`test_arrival_records_ship_where_the_cells_route_them`)."""
    for hidden in HIDDEN_SIZES:
        name = _slab_late_cf(hidden)
        arches = {
            arch
            for (arch, sm, size), cell in nd.BWD_SLAB_FOLD_AT_OVERRIDES.items()
            if size == hidden
            and any(
                _band_at(t, cell) == "cta_end"
                and _band_at(t, _slot_l2_cell(arch, sm, size)) != "normal"
                for b, _ in cell
                for t in ([b] if b is not None else [])
            )
        }
        assert arches <= set(OWN.get(name, ())), (name, sorted(arches))
        assert (name in nd.MODULES) == (name in OWN), name
        for arch in det.ARCHES:
            if hidden not in _arch_sizes(arch):
                continue
            route = list(nd.route_modules(arch, hidden, "bwd_finish"))
            if arch in arches:
                assert name in route, (arch, hidden)
            else:
                assert (name in route) == (arch in OWN.get(name, ())), (arch, hidden)
            for kind in nd.HANDOFF_KINDS if hidden in nd.handoff_hidden_sizes(arch) else ():
                assert name not in nd.route_modules(arch, hidden, kind), (arch, hidden, kind)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
@pytest.mark.parametrize(
    ("arch", "sm"), (*CELL_BOARDS, *((arch, None) for arch in det.ARCHES))
)
def test_fold_at_sweep(arch: str, sm: int | None, deterministic_algorithms: bool) -> None:
    """On every board of :data:`CELL_BOARDS` and without an SM count, at every hidden size the architecture routes,
    with ``torch.use_deterministic_algorithms(True)`` and without, ``bwd_slab_atomic_program`` names ``dynr_late_cf``
    exactly at the token counts of the board's ``"cta_end"`` spans (:data:`FOLD_AT_SPANS`) and, at every other token
    count, the program it names with ``BWD_SLAB_FOLD_AT_OVERRIDES`` emptied (inside a span that program is
    ``dynr_late``; both with ``_en`` in a ``"normal"`` band of the board's slot-store-hint cell and ``_sd<ns>`` in a
    band of a delay of its store-delay cell, and the after-loop program with ``_fs`` in a ``"static"`` band of its
    first-unit cell): every token count up to
    :data:`FOLD_AT_SWEEP`, then both ends of every 64-token tile up to :data:`DRAW_SPAN`."""
    tiles = range(FOLD_AT_SWEEP // 64 + 1, DRAW_SPAN // 64 + 1)
    token_counts = (
        *range(1, FOLD_AT_SWEEP + 1),
        *(T for tile in tiles for T in (64 * tile - 63, 64 * tile)),
    )

    def programs() -> dict:
        return {
            (hidden, T): nd.bwd_slab_atomic_program(
                T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
            )
            for hidden in _arch_sizes(arch)
            for T in token_counts
        }

    shipped = programs()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nd, "BWD_SLAB_FOLD_AT_OVERRIDES", {})
        without = programs()
    moved = 0
    for (hidden, T), program in shipped.items():
        key = (arch, sm, hidden)
        if _fold_at_want(key, T) == "cta_end" and (arch != "sm_107a" or deterministic_algorithms):
            fs = "_fs" if _first_unit_want(key, T) == "static" else ""
            delay = _store_delay_want(key, T)
            sd = "" if delay is None else f"_sd{delay}"
            en = "_en" if _slot_l2_want(key, T) == "normal" else ""
            want = ("dynr" + en + "_late_cf" + fs + sd, "dynr" + en + "_late" + sd)
            assert (program, without[hidden, T]) == want, (key, T, program)
            moved += 1
        else:
            assert program == without[hidden, T] and not program.endswith("_cf"), (key, T, program)
    want = 0 if (arch == "sm_107a" and not deterministic_algorithms) else sum(
        hi - lo + 1
        for (a, s, _h), spans in FOLD_AT_SPANS.items()
        if (a, s) == (arch, sm)
        for lo, hi in spans
    )
    assert moved == want, (arch, sm, moved, want)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
@pytest.mark.parametrize("key", sorted(FOLD_AT_CELLS))
def test_fold_at_route_plans_bind_the_after_loop_record(
    monkeypatch, key: tuple, deterministic_algorithms: bool
) -> None:
    """The route plans of the backward on a fold-at cell's board (the device's SM count, architecture and module
    loader replaced: nothing is built or launched), at both ends of every ``"cta_end"`` span and their outside
    neighbours, with ``torch.use_deterministic_algorithms(True)`` and without: the one column-slab launch is an
    after-loop record of the size inside a span and never outside one: ``dynr_late_cf``, or its static-first-unit
    copy in a ``"static"`` band of the board's first-unit cell, or its copy without the dX-store delay in a band of 0
    ns of its store-delay cell, each in its EVICT_NORMAL form (``dynr_en_late_cf...``) in a ``"normal"`` band of its
    slot-store-hint cell (:func:`_route_plan_slabs`: the record ``bwd_slab_atomic_program`` names)."""
    arch, sm, hidden = key
    ends = {T + side for span in FOLD_AT_SPANS[key] for T in span for side in (-1, 0, 1)}
    token_counts = tuple(sorted(T for T in ends if T > 0))
    found = _route_plan_slabs(
        monkeypatch, arch, hidden, sm, token_counts, deterministic_algorithms
    )
    after_loop = {
        _record_of(program, hidden)
        for program in (
            "dynr_late_cf", "dynr_late_cf_fs", "dynr_late_cf_sd0", "dynr_en_late_cf", "dynr_en_late_cf_fs",
            "dynr_en_late_cf_sd0", "dynr_en_late_cf_fs_sd0",
        )
    }  # fmt: skip
    for T, (name, lpt) in found.items():
        assert lpt is None, (key, T)
        cta_end = _fold_at_want(key, T) == "cta_end"
        if not cta_end:
            want = None
        else:
            en = "_en" if _slot_l2_want(key, T) == "normal" else ""
            form = ("_fs" if _first_unit_want(key, T) == "static" else "") + ("_sd0" if _store_delay_want(key, T) == 0 else "")
            want = _record_of("dynr" + en + "_late_cf" + form, hidden)
        if arch == "sm_107a" and not deterministic_algorithms:
            assert name == _red(hidden), (key, T, name)
        else:
            assert (name in after_loop) == cta_end and (want is None or name == want), (key, T, name)


@pytest.mark.cpu_only
def test_arrival_cells_of_record() -> None:
    """``BWD_SLAB_ARRIVAL_OVERRIDES`` is the arrival cells of record (:data:`ARRIVAL_CELLS`) and
    ``BWD_SLAB_ARRIVAL_KINDS`` the route kinds that read them (:data:`ARRIVAL_KINDS`), exported and well formed: each
    key ``(arch, sm, hidden)`` names an architecture, a positive SM count and a hidden size the architecture exports,
    each cell token-count bands of ``"epi"`` / ``"w3"`` closed by ``"epi"``, its ``"w3"`` bands are the spans of
    :data:`ARRIVAL_SPANS` and its band edges with their outside neighbours :data:`ARRIVAL_EDGES` (B200 at 5120: 448
    and 577 ``"epi"``, 449 and 576 ``"w3"``).  At 1 token and at both ends of every span and their outside neighbours,
    ``bwd_slab_arrival`` reads the cell with its board's SM count on ``bwd_finish``, and names ``"epi"`` on every other
    route kind, without an SM count, with another one and at another hidden size; a cell naming another value, an
    unknown route kind or hidden size is a ``ValueError``, and ``sm_count`` is a keyword."""
    assert nd.BWD_SLAB_ARRIVAL_OVERRIDES == ARRIVAL_CELLS
    assert nd.BWD_SLAB_ARRIVAL_KINDS == ARRIVAL_KINDS
    assert {"BWD_SLAB_ARRIVAL_OVERRIDES", "BWD_SLAB_ARRIVAL_KINDS", "bwd_slab_arrival"} <= set(nd.__all__)
    assert set(ARRIVAL_KINDS) <= set(nd.KINDS)
    assert set(ARRIVAL_CELLS) == set(ARRIVAL_SPANS) == set(ARRIVAL_EDGES)
    kinds = (*nd.KINDS, *nd.HANDOFF_KINDS)
    for key, cell in nd.BWD_SLAB_ARRIVAL_OVERRIDES.items():
        arch, sm, hidden = key
        assert arch in nd.ARCHES and type(sm) is int and sm > 0, key
        assert type(hidden) is int and hidden in nd.supported_hidden_sizes(arch), key
        assert _valid_bands(cell, lambda value: value in ("epi", "w3")), (key, cell)
        assert cell[-1] == (None, "epi"), key
        spans, lower = [], 1
        for upper, value in cell[:-1]:
            if value == "w3":
                spans.append((lower, upper))
            lower = upper + 1
        assert tuple(spans) == ARRIVAL_SPANS[key], (key, spans)
        edges = {t + side for t, _ in cell if t is not None for side in (0, 1)}
        assert tuple(sorted(edges)) == ARRIVAL_EDGES[key], (key, sorted(edges))
        ends = {T + side for span in spans for T in span for side in (-1, 0, 1)}
        for T in sorted(t for t in {1, *ends, *edges} if t > 0):
            want = _arrival_want(key, T)
            assert _band_at(T, cell) == want, (key, T)
            assert nd.bwd_slab_arrival(T, arch, hidden, sm_count=sm) == want, (key, T)
            for kind in kinds:
                got = nd.bwd_slab_arrival(T, arch, hidden, sm_count=sm, kind=kind)
                assert got == _arrival_want(key, T, kind), (key, kind, T, got)
            for other in (None, sm - 4, sm + 4):
                assert nd.bwd_slab_arrival(T, arch, hidden, sm_count=other) == "epi", (key, other, T)
            for size in HIDDEN_SIZES:
                if size != hidden:
                    assert nd.bwd_slab_arrival(T, arch, size, sm_count=sm) == "epi", (key, size, T)
        for lo, hi in spans:
            assert _arrival_want(key, lo) == _arrival_want(key, hi) == "w3", (key, lo, hi)
            assert _arrival_want(key, hi + 1) == "epi", (key, hi)
            assert lo == 1 or _arrival_want(key, lo - 1) == "epi", (key, lo)
            for kind in kinds:
                if kind not in ARRIVAL_KINDS:
                    assert _arrival_want(key, lo, kind) == "epi", (key, kind)
    assert {
        T: nd.bwd_slab_arrival(T, "sm_100a", 5120, sm_count=148) for T in ARRIVAL_EDGES["sm_100a", 148, 5120]
    } == {448: "epi", 449: "w3", 576: "w3", 577: "epi"}
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(nd.BWD_SLAB_ARRIVAL_OVERRIDES, ("sm_100a", 148, HIDDEN), ((None, "w2"),))
        with pytest.raises(ValueError, match="names the arrival"):
            nd.bwd_slab_arrival(1, "sm_100a", HIDDEN, sm_count=148)
    with pytest.raises(ValueError, match="kind must be one of"):
        nd.bwd_slab_arrival(449, "sm_100a", 5120, sm_count=148, kind="bwd_slab")
    with pytest.raises(ValueError, match="hidden must be one of"):
        nd.bwd_slab_arrival(449, "sm_100a", 6144, sm_count=148)
    with pytest.raises(TypeError):
        nd.bwd_slab_arrival(449, "sm_100a", 5120, 148)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
def test_arrival_bands_hold_slab_fold_cells(deterministic_algorithms: bool) -> None:
    """Every token count of every ``"w3"`` span of :data:`ARRIVAL_SPANS` is a multi-unit cell of the slab-fastest fold
    ``dynr_os`` on its board: ``k7_chunks`` at the board's SM count and hidden size gives more units than SMs, the unit
    order is ``"slab"``, the draw band ``"ahead"``, the fold-at band ``"grid"``, the architecture's ``dfn`` form the
    fold and no two-size geometry fires, so the column-slab rule names ``dynr_os_late_cf_w3`` there on ``bwd_finish``
    (its EVICT_NORMAL form ``dynr_os_en_late_cf_w3`` in a ``"normal"`` band of the board's slot-store-hint cell), with
    and without ``torch.use_deterministic_algorithms(True)``, ``dynr_os`` on every other route kind
    (``bwd_finish_handoff`` among them: the board's slot cells apply on the kinds of :data:`SLOT_KINDS` alone), and
    ``dynr_os`` (with that ``_en``) with the arrival table emptied; at the outside neighbours of every span it names
    no warp-3 program."""
    others = [kind for kind in (*nd.KINDS, *nd.HANDOFF_KINDS) if kind not in ARRIVAL_KINDS]
    assert "bwd_finish_handoff" in others
    for key, spans in ARRIVAL_SPANS.items():
        arch, sm, hidden = key
        assert DFN_FORM[arch] == "fold", key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                if hidden == 5120:
                    assert nd.k7_chunks(T, sm, hidden=hidden)[1] > sm, (key, T)
                    assert _band_at(T, _draw_cell(arch, sm, hidden)) == "ahead", (key, T)
                assert _band_at(T, _order_cell(arch, sm, hidden)) == "slab", (key, T)
                assert _band_at(T, _fold_at_cell(arch, sm, hidden)) == "grid", (key, T)
                assert nd.lpt_chunks(T, sm, arch, hidden=hidden) is None, (key, T)
                got = nd.bwd_slab_atomic_program(
                    T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
                )
                en = "_en" if _slot_l2_want(key, T) == "normal" else ""
                sd = "" if _store_delay_want(key, T) is None else f"_sd{_store_delay_want(key, T)}"
                assert got == "dynr_os" + en + "_late_cf_w3" + sd, (key, T, got)
                for kind in others:
                    got = nd.bwd_slab_atomic_program(
                        T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms, kind=kind
                    )
                    assert got.startswith("dynr_os") and "_w3" not in got, (key, T, kind, got)
            for T in (lo - 1, hi + 1):
                if T > 0 and _arrival_want(key, T) == "epi":
                    got = nd.bwd_slab_atomic_program(
                        T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
                    )
                    assert not got.endswith("_w3"), (key, T, got)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nd, "BWD_SLAB_ARRIVAL_OVERRIDES", {})
        for (arch, sm, hidden), spans in ARRIVAL_SPANS.items():
            for lo, hi in spans:
                for T in (lo, hi):
                    got = nd.bwd_slab_atomic_program(
                        T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
                    )
                    en = "_en" if _slot_l2_want((arch, sm, hidden), T) == "normal" else ""
                    lt = "_late" if _band_at(T, _draw_cell(arch, sm, hidden)) == "late" else ""
                    sd = "" if _store_delay_want((arch, sm, hidden), T) is None else f"_sd{_store_delay_want((arch, sm, hidden), T)}"
                    assert got == "dynr_os" + en + lt + sd, (arch, sm, hidden, T, got)


@pytest.mark.cpu_only
def test_arrival_records_ship_where_the_cells_route_them() -> None:
    """The warp-3 arrival record of a size ships on exactly the architectures of the size's arrival cells with a
    ``"w3"`` band, and the ``bwd_finish`` route of each of them holds it right after the size's slab-fastest fold
    ``dynr_os`` and that fold's slot-drop copy ``dynr_os_dl`` where it ships, and its EVICT_NORMAL form
    ``dynr_os_en_late_cf_w3`` right after it where it ships; no other route kind holds either (the handoff backward
    ``bwd_finish_handoff`` of such a size holds ``dynr_os`` without them), and a size without such a cell (4096, 7168)
    has no warp-3 arrival record.  The record is
    the size's ``dynr_os`` record under its own name with the program key ``dynr_os_late_cf_w3``, on those
    architectures alone."""
    for hidden in HIDDEN_SIZES:
        name = _slab_os_late_cf_w3(hidden)
        arches = {
            arch
            for (arch, _sm, size), cell in nd.BWD_SLAB_ARRIVAL_OVERRIDES.items()
            if size == hidden and any(value == "w3" for _t, value in cell)
        }
        if name in OWN:
            assert set(OWN[name]) <= arches, (name, sorted(arches))
        assert (name in nd.MODULES) == (name in OWN), name
        if name in OWN:
            record = nd.MODULES[name]
            assert set(record["arches"]) <= arches, (name, record["arches"])
            assert record["select_rule"] == {
                **nd.MODULES[_slab_os(hidden)]["select_rule"],
                "program": "dynr_os_late_cf_w3",
            }, (name, record["select_rule"])
        for arch in det.ARCHES:
            if hidden not in _arch_sizes(arch):
                continue
            route = list(nd.route_modules(arch, hidden, "bwd_finish"))
            en = SLAB_OS_EN_LATE_CF_W3 + _suffix(hidden)
            if arch in OWN.get(name, ()):
                assert name in route, (arch, hidden)
                assert (en in route) == (arch in OWN.get(en, ())), (arch, hidden)
            else:
                assert name not in route and en not in route, (arch, hidden)
            kinds = [kind for kind in nd.KINDS if kind != "bwd_finish"]
            if hidden in nd.handoff_hidden_sizes(arch):
                kinds += [*nd.HANDOFF_KINDS]
                if arch in arches:
                    handoff = nd.route_modules(arch, hidden, "bwd_finish_handoff")
                    assert _slab_os(hidden) in handoff, (arch, hidden)
            for kind in kinds:
                assert name not in nd.route_modules(arch, hidden, kind), (arch, hidden, kind)
                assert en not in nd.route_modules(arch, hidden, kind), (arch, hidden, kind)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
@pytest.mark.parametrize(
    ("arch", "sm"), (*CELL_BOARDS, *((arch, None) for arch in det.ARCHES))
)
def test_arrival_sweep(arch: str, sm: int | None, deterministic_algorithms: bool) -> None:
    """On every board of :data:`CELL_BOARDS` and without an SM count, at every hidden size the architecture routes,
    with ``torch.use_deterministic_algorithms(True)`` and without, on ``bwd_finish`` ``bwd_slab_atomic_program`` names
    ``dynr_os_late_cf_w3`` exactly at the token counts of the board's ``"w3"`` spans (:data:`ARRIVAL_SPANS`) and, at
    every other token count, the program it names with ``BWD_SLAB_ARRIVAL_OVERRIDES`` emptied (inside a span that
    program is ``dynr_os``; both with ``_en`` in a ``"normal"`` band of the board's slot-store-hint cell); on
    ``bwd_finish_handoff`` it names the program of the emptied table at every token count, without the slot copies
    (``_en`` / ``_dl``) of a board whose slot cells apply on ``bwd_finish`` alone (:data:`SLOT_KINDS`): every token
    count up to :data:`FOLD_AT_SWEEP`, then both ends of every 64-token tile up to :data:`DRAW_SPAN`."""
    tiles = range(FOLD_AT_SWEEP // 64 + 1, DRAW_SPAN // 64 + 1)
    token_counts = (
        *range(1, FOLD_AT_SWEEP + 1),
        *(T for tile in tiles for T in (64 * tile - 63, 64 * tile)),
    )
    kinds = ("bwd_finish", "bwd_finish_handoff")

    def programs() -> dict:
        return {
            (kind, hidden, T): nd.bwd_slab_atomic_program(
                T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms, kind=kind
            )
            for kind in kinds
            for hidden in _arch_sizes(arch)
            for T in token_counts
        }

    shipped = programs()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nd, "BWD_SLAB_ARRIVAL_OVERRIDES", {})
        without = programs()
    moved = 0
    for (kind, hidden, T), program in shipped.items():
        key, before = (arch, sm, hidden), without[kind, hidden, T]
        finish = without["bwd_finish", hidden, T]
        exp = finish if _slot_kind(key, kind) else ("_".join(p for p in _slotless(finish).split("_") if p not in ("dxw", "xrb", "xfb", "sd0")) if key == ("sm_100a", 148, 5120) else _slotless(finish))
        assert before == exp, (key, kind, T, before)
        if _arrival_want(key, T, kind) == "w3":
            en = "_en" if _slot_l2_want(key, T, kind) == "normal" else ""
            sd = "" if _store_delay_want(key, T) is None else f"_sd{_store_delay_want(key, T)}"
            lt = "_late" if _band_at(T, _draw_cell(arch, sm, hidden)) == "late" else ""
            want = ("dynr_os" + en + "_late_cf_w3" + sd, "dynr_os" + en + lt + sd)
            assert (program, before) == want, (key, kind, T, program, before)
            moved += 1
        else:
            assert program == before and not program.endswith("_w3"), (key, kind, T, program)
    want = sum(
        hi - lo + 1
        for (a, s, _h), spans in ARRIVAL_SPANS.items()
        if (a, s) == (arch, sm)
        for lo, hi in spans
    )
    assert moved == want, (arch, sm, moved, want)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
@pytest.mark.parametrize("key", sorted(ARRIVAL_CELLS))
def test_arrival_route_plans_bind_the_warp3_record(
    monkeypatch, key: tuple, deterministic_algorithms: bool
) -> None:
    """The route plans of the backward on an arrival cell's board (the device's SM count, architecture and module
    loader replaced: nothing is built or launched), at the band edges of :data:`ARRIVAL_EDGES` and at both ends of
    every ``"w3"`` span and their outside neighbours, with ``torch.use_deterministic_algorithms(True)`` and without:
    on ``bwd_finish`` the one column-slab launch is the warp-3 arrival record ``dynr_os_late_cf_w3`` of the size (its
    EVICT_NORMAL form ``dynr_os_en_late_cf_w3`` in a ``"normal"`` band of the board's slot-store-hint cell) inside a
    span and never outside one; the handoff backward ``bwd_finish_handoff`` launches the size's ``dynr_os`` record
    there (:func:`_route_plan_slabs`: the record ``bwd_slab_atomic_program`` names at the route kind)."""
    arch, sm, hidden = key
    ends = {T + side for span in ARRIVAL_SPANS[key] for T in span for side in (-1, 0, 1)}
    token_counts = tuple(sorted(T for T in {*ends, *ARRIVAL_EDGES[key]} if T > 0))
    found = _route_plan_slabs(
        monkeypatch, arch, hidden, sm, token_counts, deterministic_algorithms
    )
    warp3 = {_slab_os_late_cf_w3(hidden), SLAB_OS_EN_LATE_CF_W3 + _suffix(hidden), SLAB_OS_EN_LATE_CF_W3_SD0 + _suffix(hidden)}
    for T, (name, lpt) in found.items():
        assert lpt is None, (key, T)
        assert (name in warp3) == (_arrival_want(key, T) == "w3"), (key, T, name)
        if name in warp3:
            en = "_en" if _slot_l2_want(key, T) == "normal" else ""
            sd = "" if _store_delay_want(key, T) is None else f"_sd{_store_delay_want(key, T)}"
            assert name == _record_of("dynr_os" + en + "_late_cf_w3" + sd, hidden), (key, T, name)
    if hidden in nd.handoff_hidden_sizes(arch):
        found = _route_plan_slabs(
            monkeypatch, arch, hidden, sm, token_counts, deterministic_algorithms, "bwd_finish_handoff"
        )
        for T, (name, lpt) in found.items():
            assert lpt is None and name not in warp3, (key, T, name)
            if _arrival_want(key, T) == "w3":
                assert name == _slab_os(hidden), (key, T, name)


def _lpt_geometry_at(T: int, arch: str, sm: int | None, hidden: int) -> tuple | None:
    """``lpt_chunks`` at ``T`` on ``arch`` with ``sm`` SMs at ``hidden`` as a tuple, ``None`` without an SM count (no
    board cell applies: every table of record is ``None``)."""
    if sm is None:
        return None
    geometry = nd.lpt_chunks(T, sm, arch, hidden=hidden)
    return None if geometry is None else tuple(geometry)


def _cell_spans(cell: tuple, inside) -> tuple:
    """The token-count spans ``(first, last)`` (both included) of the bands of ``cell`` whose value ``inside`` holds,
    and each span's value: ``((first, last, value), ...)``."""
    spans, lower = [], 1
    for upper, value in cell[:-1]:
        if inside(value):
            spans.append((lower, upper, value))
        lower = upper + 1
    return tuple(spans)


@pytest.mark.cpu_only
def test_first_unit_store_delay_and_two_size_cells_of_record() -> None:
    """``BWD_SLAB_FIRST_UNIT_OVERRIDES`` / ``BWD_SLAB_DX_STORE_OVERRIDES`` / ``BWD_SLAB_X_STAGE_OVERRIDES`` /
    ``BWD_SLAB_UNIT_END_OVERRIDES`` / ``BWD_SLAB_RESET_OVERRIDES`` / ``BWD_SLAB_SLOT_L2_OVERRIDES`` /
    ``BWD_SLAB_SLOT_DROP_OVERRIDES`` / ``BWD_SLAB_PARTS_OVERRIDES`` / ``BWD_SLAB_STORE_DELAY_OVERRIDES`` /
    ``BWD_SLAB_LPT_OVERRIDES`` are the cells of record (:data:`FIRST_UNIT_CELLS`, :data:`DX_STORE_CELLS`,
    :data:`X_STAGE_CELLS`, :data:`UNIT_END_CELLS`, :data:`RESET_CELLS`, :data:`SLOT_L2_CELLS`,
    :data:`SLOT_DROP_CELLS`, :data:`PARTS_CELLS`, :data:`STORE_DELAY_CELLS`, :data:`LPT_OVERRIDES`) and
    ``BWD_SLAB_SLOT_KINDS`` the route kinds of the slot cells of record (:data:`SLOT_KINDS`), exported and well
    formed: each
    key ``(arch, sm, hidden)`` names an architecture, a positive SM count and a hidden size the architecture exports; a
    first-unit cell is token-count bands of ``"ticket"`` / ``"static"`` closed by ``"ticket"``, a dX-store cell bands
    of ``"epi"`` / ``"w3"`` closed by ``"epi"``, an X-stage cell bands of ``"tile"`` / ``"box"`` closed by
    ``"tile"``, a unit-end cell bands of ``"overlap"`` / ``"stg_first"`` closed by ``"overlap"``, a reset cell bands
    of ``"last"`` / ``"split"`` closed by ``"last"``, a slot-store-hint cell bands of ``"evict_last"`` /
    ``"normal"`` closed by ``"evict_last"``, a slot-drop cell bands of ``"none"`` / ``"discard"`` closed by
    ``"none"``, a part-count cell bands of ``None`` / an int part count (1 to 32) closed by ``None``, a store-delay
    cell bands of ``None`` / an int delay in ns (at least 0)
    closed by ``None``, a two-size cell bands of ``None`` / a geometry closed by ``None``; their ``"static"`` bands,
    ``"w3"`` bands, ``"box"`` bands, ``"stg_first"`` bands, ``"split"`` bands, ``"normal"`` bands, ``"discard"``
    bands, part-count bands, bands of a delay and geometry bands are the spans of :data:`FIRST_UNIT_SPANS`,
    :data:`DX_STORE_SPANS`, :data:`X_STAGE_SPANS`, :data:`UNIT_END_SPANS`, :data:`RESET_SPANS`,
    :data:`SLOT_L2_SPANS`, :data:`SLOT_DROP_SPANS`, :data:`PARTS_SPANS`, :data:`STORE_DELAY_SPANS` and
    :data:`LPT_CELL_SPANS` (with :data:`LPT_CELL_GEOMETRIES`), and their
    band edges with the outside neighbours :data:`FIRST_UNIT_EDGES` (B200 at 4096: 127 / 1665 ``"ticket"``, 128 / 1664
    ``"static"``), :data:`DX_STORE_EDGES` (GB300 at 7168: ``"w3"`` at 385 / 544 and 577 / 1600, ``"epi"`` at 384 /
    545 / 576 / 1601), :data:`X_STAGE_EDGES` (GB300 at 7168: ``"box"`` at 385 / 512 and 1024 / 1536, ``"tile"`` at
    384 / 513 / 1023 / 1537), :data:`UNIT_END_EDGES` (GB300 at 7168: ``"stg_first"`` at 385 / 512, ``"overlap"`` at
    384 / 513), :data:`RESET_EDGES` and :data:`SLOT_L2_EDGES` (GB300: ``"split"`` / ``"normal"`` at 7168 at 257 /
    512 and 545 / 576, at 5120 at 449 / 576; ``"last"`` / ``"evict_last"`` at 256 / 513 / 544 / 577 and 448 / 577;
    B200 ``"normal"`` at 4096 at 1025 / 1664, at 5120 at 449 / 576, at 7168 at 512 / 576 and 961 / 1024),
    :data:`SLOT_DROP_EDGES` (GB300 at 7168: ``"discard"`` at 513 / 544, 577 / 1152 and 1408 / 4096, ``"none"`` at
    512 / 545 / 576 / 1153 / 1407 / 4097; B200: ``"discard"`` at 4096 at 3713 / 5184, at 5120 at 577 / 4096),
    :data:`PARTS_EDGES` (GB300 at 7168: 5 at 513 / 544, ``None`` at 512 / 545),
    :data:`STORE_DELAY_EDGES` (B200 at 7168: 0 ns at 128 / 576 and 4097 / 4160, ``None`` at 127 / 577 / 4096 /
    4161; GB300 at 7168: 0 ns at 385 / 544 and 577 / 1600, ``None`` at 384 / 545 / 576 / 1601) and
    :data:`LPT_CELL_EDGES` (B200 at 7168: the geometry at 4033 / 4096, ``None`` at 4032 / 4097; GB300 at 5120: the
    first geometry at 449 / 512, the second at 513 / 576, ``None`` at 448 / 577); every ``"w3"`` span
    of a dX-store cell is a span of 0 ns of its board's store-delay cell, every ``"box"`` span of an X-stage cell
    lies inside a ``"w3"`` span of its board's dX-store cell, every ``"stg_first"`` span of a unit-end cell lies
    inside a ``"split"`` span of its board's reset cell and a ``"box"`` span of its X-stage cell, the ``"split"``
    spans of a board are its ``"normal"`` spans and its :data:`SPLIT_PAIRS` (each record with the count reset is an
    EVICT_NORMAL form), every ``"normal"`` span of a board without a reset cell lies inside a ``"cta_end"`` span of
    its fold-at cell or a ``"w3"`` span of its arrival cell (an after-loop fold), every ``"discard"`` span lies
    outside its board's ``"normal"``, ``"cta_end"`` and arrival ``"w3"`` spans, every part-count span inside a
    ``"discard"`` span and a ``"w3"`` span of its board's dX-store cell, and the geometry bands of the GB300 two-size
    cell at 5120 fill its ``"split"`` span.  At 1 token and at the edges
    ``bwd_slab_first_unit`` / ``bwd_slab_dx_store`` / ``bwd_slab_x_stage`` / ``bwd_slab_unit_end`` /
    ``bwd_slab_reset`` / ``bwd_slab_slot_l2`` / ``bwd_slab_slot_drop`` / ``bwd_slab_parts`` /
    ``bwd_slab_store_delay`` / ``lpt_chunks`` read the cell with its board's SM count, and ``"ticket"`` / ``"epi"`` /
    ``"tile"`` / ``"overlap"`` / ``"last"`` / ``"evict_last"`` / ``"none"`` / ``None`` / ``None`` / ``None`` without
    an SM count, with another one and at another hidden size; ``bwd_slab_slot_l2`` / ``bwd_slab_slot_drop`` read the
    cell of a board of :data:`SLOT_KINDS` on its kinds alone (``"evict_last"`` / ``"none"`` on every other kind) and
    every other board's cell on every kind; a cell naming another value, an unknown route kind or an unknown hidden
    size is a ``ValueError``, and ``sm_count`` is a keyword."""
    assert nd.BWD_SLAB_FIRST_UNIT_OVERRIDES == FIRST_UNIT_CELLS
    assert nd.BWD_SLAB_DX_STORE_OVERRIDES == DX_STORE_CELLS
    assert nd.BWD_SLAB_X_STAGE_OVERRIDES == X_STAGE_CELLS
    assert nd.BWD_SLAB_UNIT_END_OVERRIDES == UNIT_END_CELLS
    assert nd.BWD_SLAB_RESET_OVERRIDES == RESET_CELLS
    assert nd.BWD_SLAB_SLOT_L2_OVERRIDES == SLOT_L2_CELLS
    assert nd.BWD_SLAB_SLOT_DROP_OVERRIDES == SLOT_DROP_CELLS
    assert nd.BWD_SLAB_SLOT_KINDS == SLOT_KINDS
    assert nd.BWD_SLAB_PARTS_OVERRIDES == PARTS_CELLS
    assert nd.BWD_SLAB_STORE_DELAY_OVERRIDES == STORE_DELAY_CELLS
    assert nd.BWD_SLAB_LPT_OVERRIDES == LPT_OVERRIDES
    assert {
        "BWD_SLAB_FIRST_UNIT_OVERRIDES",
        "BWD_SLAB_DX_STORE_OVERRIDES",
        "BWD_SLAB_X_STAGE_OVERRIDES",
        "BWD_SLAB_UNIT_END_OVERRIDES",
        "BWD_SLAB_RESET_OVERRIDES",
        "BWD_SLAB_SLOT_L2_OVERRIDES",
        "BWD_SLAB_SLOT_DROP_OVERRIDES",
        "BWD_SLAB_SLOT_KINDS",
        "BWD_SLAB_PARTS_OVERRIDES",
        "BWD_SLAB_STORE_DELAY_OVERRIDES",
        "BWD_SLAB_LPT_OVERRIDES",
        "bwd_slab_first_unit",
        "bwd_slab_dx_store",
        "bwd_slab_x_stage",
        "bwd_slab_unit_end",
        "bwd_slab_reset",
        "bwd_slab_slot_l2",
        "bwd_slab_slot_drop",
        "bwd_slab_parts",
        "bwd_slab_store_delay",
        "lpt_chunks",
    } <= set(nd.__all__)
    assert set(FIRST_UNIT_CELLS) == set(FIRST_UNIT_SPANS) == set(FIRST_UNIT_EDGES)
    assert set(DX_STORE_CELLS) == set(DX_STORE_SPANS) == set(DX_STORE_EDGES)
    assert set(X_STAGE_CELLS) == set(X_STAGE_SPANS) == set(X_STAGE_EDGES)
    assert set(UNIT_END_CELLS) == set(UNIT_END_SPANS) == set(UNIT_END_EDGES)
    assert set(RESET_CELLS) == set(RESET_SPANS) == set(RESET_EDGES) == set(SPLIT_PAIRS)
    assert set(SLOT_L2_CELLS) == set(SLOT_L2_SPANS) == set(SLOT_L2_EDGES)
    assert set(SLOT_DROP_CELLS) == set(SLOT_DROP_SPANS) == set(SLOT_DROP_EDGES)
    assert set(PARTS_CELLS) == set(PARTS_SPANS) == set(PARTS_EDGES)
    assert set(STORE_DELAY_CELLS) == set(STORE_DELAY_SPANS) == set(STORE_DELAY_EDGES)
    for key, spans in DX_STORE_SPANS.items():
        assert key in STORE_DELAY_SPANS, key
        assert all(any(s_lo <= lo and hi <= s_hi and ns == 0 for s_lo, s_hi, ns in STORE_DELAY_SPANS[key]) for lo, hi in spans), (key, spans)
    for key, spans in X_STAGE_SPANS.items():
        assert key in DX_STORE_SPANS, key
        for lo, hi in spans:
            assert any(w_lo <= lo and hi <= w_hi for w_lo, w_hi in DX_STORE_SPANS[key]), (key, lo, hi)
    for key, spans in UNIT_END_SPANS.items():
        for lo, hi in spans:
            assert any(s_lo <= lo and hi <= s_hi for s_lo, s_hi in RESET_SPANS[key]), (key, lo, hi)
            assert any(b_lo <= lo and hi <= b_hi for b_lo, b_hi in X_STAGE_SPANS[key]), (key, lo, hi)
    assert RESET_SPANS == SPLIT_PAIRS
    for key, spans in RESET_SPANS.items():
        assert all(any(s_lo <= lo and hi <= s_hi for s_lo, s_hi in SLOT_L2_SPANS[key]) for lo, hi in spans), (key, spans, SLOT_L2_SPANS[key])
    for key, spans in SLOT_L2_SPANS.items():
        if key in RESET_SPANS:
            continue
        # an EVICT_NORMAL record without the count reset: an after-loop fold (fold-at "cta_end" or arrival "w3")
        after_loop = (*FOLD_AT_SPANS.get(key, ()), *ARRIVAL_SPANS.get(key, ()))
        for lo, hi in spans:
            assert any(a_lo <= lo and hi <= a_hi for a_lo, a_hi in after_loop), (key, lo, hi)
    assert set(SLOT_KINDS) <= set(SLOT_L2_CELLS) | set(SLOT_DROP_CELLS), sorted(SLOT_KINDS)
    for key, spans in SLOT_DROP_SPANS.items():
        for lo, hi in spans:
            for o_lo, o_hi in (*SLOT_L2_SPANS.get(key, ()), *FOLD_AT_SPANS.get(key, ()), *ARRIVAL_SPANS.get(key, ())):
                assert hi < o_lo or o_hi < lo, (key, lo, hi, o_lo, o_hi)
    for key, spans in PARTS_SPANS.items():
        for lo, hi, _parts in spans:
            assert any(d_lo <= lo and hi <= d_hi for d_lo, d_hi in SLOT_DROP_SPANS[key]), (key, lo, hi)
            assert any(w_lo <= lo and hi <= w_hi for w_lo, w_hi in DX_STORE_SPANS[key]), (key, lo, hi)
    assert set(LPT_OVERRIDES) == set(LPT_CELL_SPANS) == set(LPT_CELL_GEOMETRIES) == set(LPT_CELL_EDGES)
    assert set(LPT_OVERRIDES) == {LPT_CELL, LPT_CELL_5120}
    lpt_spans = LPT_CELL_SPANS[LPT_CELL_5120]
    assert all(lpt_spans[i][1] + 1 == lpt_spans[i + 1][0] for i in range(len(lpt_spans) - 1)), lpt_spans
    assert any(lo <= lpt_spans[0][0] and lpt_spans[-1][1] <= hi for lo, hi in RESET_SPANS[LPT_CELL_5120]), lpt_spans
    checks = (
        (
            nd.BWD_SLAB_FIRST_UNIT_OVERRIDES,
            lambda value: value in ("ticket", "static"),
            "ticket",
            lambda value: value == "static",
            lambda key: tuple((lo, hi, "static") for lo, hi in FIRST_UNIT_SPANS[key]),
            FIRST_UNIT_EDGES,
            lambda key, T: _first_unit_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_first_unit(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_DX_STORE_OVERRIDES,
            lambda value: value in ("epi", "w3"),
            "epi",
            lambda value: value == "w3",
            lambda key: tuple((lo, hi, "w3") for lo, hi in DX_STORE_SPANS[key]),
            DX_STORE_EDGES,
            lambda key, T: _dx_store_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_dx_store(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_X_STAGE_OVERRIDES,
            lambda value: value in ("tile", "box"),
            "tile",
            lambda value: value == "box",
            lambda key: tuple((lo, hi, "box") for lo, hi in X_STAGE_SPANS[key]),
            X_STAGE_EDGES,
            lambda key, T: _x_stage_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_x_stage(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_UNIT_END_OVERRIDES,
            lambda value: value in ("overlap", "stg_first"),
            "overlap",
            lambda value: value == "stg_first",
            lambda key: tuple((lo, hi, "stg_first") for lo, hi in UNIT_END_SPANS[key]),
            UNIT_END_EDGES,
            lambda key, T: _unit_end_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_unit_end(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_RESET_OVERRIDES,
            lambda value: value in ("last", "split"),
            "last",
            lambda value: value == "split",
            lambda key: tuple((lo, hi, "split") for lo, hi in RESET_SPANS[key]),
            RESET_EDGES,
            lambda key, T: _reset_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_reset(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_SLOT_L2_OVERRIDES,
            lambda value: value in ("evict_last", "normal"),
            "evict_last",
            lambda value: value == "normal",
            lambda key: tuple((lo, hi, "normal") for lo, hi in SLOT_L2_SPANS[key]),
            SLOT_L2_EDGES,
            lambda key, T: _slot_l2_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_slot_l2(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_SLOT_DROP_OVERRIDES,
            lambda value: value in ("none", "discard"),
            "none",
            lambda value: value == "discard",
            lambda key: tuple((lo, hi, "discard") for lo, hi in SLOT_DROP_SPANS[key]),
            SLOT_DROP_EDGES,
            lambda key, T: _slot_drop_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_slot_drop(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_PARTS_OVERRIDES,
            lambda value: value is None or (type(value) is int and 1 <= value <= 32),
            None,
            lambda value: value is not None,
            lambda key: PARTS_SPANS[key],
            PARTS_EDGES,
            lambda key, T: _parts_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_parts(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_STORE_DELAY_OVERRIDES,
            lambda value: value is None or (type(value) is int and value >= 0),
            None,
            lambda value: value is not None,
            lambda key: STORE_DELAY_SPANS[key],
            STORE_DELAY_EDGES,
            lambda key, T: _store_delay_want(key, T),
            lambda T, arch, sm, hidden: nd.bwd_slab_store_delay(T, arch, hidden, sm_count=sm),
        ),
        (
            nd.BWD_SLAB_LPT_OVERRIDES,
            lambda value: value is None or _valid_geometry(value),
            None,
            lambda value: value is not None,
            lambda key: tuple(
                (lo, hi, geometry)
                for (lo, hi), geometry in zip(LPT_CELL_SPANS[key], LPT_CELL_GEOMETRIES[key], strict=True)
            ),
            LPT_CELL_EDGES,
            lambda key, T: _lpt_cell_want(key, T),
            lambda T, arch, sm, hidden: _lpt_geometry_at(T, arch, sm, hidden),
        ),
    )
    for cells, valid, default, inside, spans_of, edges_of, want_of, rule in checks:
        assert cells
        for key, cell in cells.items():
            arch, sm, hidden = key
            assert arch in nd.ARCHES and type(sm) is int and sm > 0, key
            assert type(hidden) is int and hidden in nd.supported_hidden_sizes(arch), key
            assert _valid_bands(cell, valid), (key, cell)
            assert cell[-1] == (None, default), key
            spans = _cell_spans(cell, inside)
            assert spans == spans_of(key), (key, spans)
            edges = {t for lo, hi, _value in spans for t in (lo - 1, lo, hi, hi + 1) if t > 0}
            assert tuple(sorted(edges)) == edges_of[key], (key, sorted(edges))
            for T in sorted({1, *edges}):
                want = want_of(key, T)
                assert _band_at(T, cell) == want, (key, T)
                assert rule(T, arch, sm, hidden) == want, (key, T)
                for other in (None, sm - 4, sm + 4):
                    assert rule(T, arch, other, hidden) == default, (key, other, T)
                for size in _arch_sizes(arch):
                    if (arch, sm, size) not in cells:
                        assert rule(T, arch, sm, size) == default, (key, size, T)
            for lo, hi, value in spans:
                # outside a span: the default, or the value of the span it touches (adjacent geometry bands)
                after = next((v for s_lo, _hi, v in spans if s_lo == hi + 1), default)
                before = next((v for _lo, s_hi, v in spans if s_hi == lo - 1), default)
                assert want_of(key, lo) == want_of(key, hi) == value, (key, lo, hi)
                assert want_of(key, hi + 1) == after != value, (key, hi)
                assert lo == 1 or want_of(key, lo - 1) == before != value, (key, lo)
    for T in (1, 128, 4097):
        assert nd.bwd_slab_first_unit(T, "sm_100a", HIDDEN) == "ticket", T
        assert nd.bwd_slab_store_delay(T, "sm_100a", 7168) is None, T
    for T in (1, 257, 385, 448, 449, 512, 513, 544, 545, 576, 577, 641, 1023, 1024, 1153, 1408, 1537, 1601, 3713):
        assert nd.bwd_slab_dx_store(T, "sm_103a", 7168) == "epi", T
        assert nd.bwd_slab_x_stage(T, "sm_103a", 7168) == "tile", T
        assert nd.bwd_slab_unit_end(T, "sm_103a", 7168) == "overlap", T
        assert nd.bwd_slab_store_delay(T, "sm_103a", 7168) is None, T
        assert nd.bwd_slab_slot_drop(T, "sm_103a", 7168) == "none", T
        assert nd.bwd_slab_parts(T, "sm_103a", 7168) is None, T
        assert nd.lpt_chunks(T, 152, "sm_103a", hidden=7168) is None, T
        for hidden in (5120, 7168):
            assert nd.bwd_slab_reset(T, "sm_103a", hidden) == "last", (hidden, T)
            assert nd.bwd_slab_slot_l2(T, "sm_103a", hidden) == "evict_last", (hidden, T)
        for hidden in HIDDEN_SIZES:
            assert nd.bwd_slab_slot_l2(T, "sm_100a", hidden) == "evict_last", (hidden, T)
            assert nd.bwd_slab_slot_drop(T, "sm_100a", hidden) == "none", (hidden, T)
    # the slot cells of a board of SLOT_KINDS on its kinds alone; every other board's on every kind
    kinds = (*nd.KINDS, *nd.HANDOFF_KINDS)
    for cells, edges_of, want_of, default, rule in (
        (SLOT_L2_CELLS, SLOT_L2_EDGES, _slot_l2_want, "evict_last", nd.bwd_slab_slot_l2),
        (SLOT_DROP_CELLS, SLOT_DROP_EDGES, _slot_drop_want, "none", nd.bwd_slab_slot_drop),
    ):
        for key in cells:
            arch, sm, hidden = key
            for T in edges_of[key]:
                for kind in kinds:
                    want = want_of(key, T, kind)
                    assert want == (want_of(key, T) if kind in SLOT_KINDS.get(key, kinds) else default), (key, kind)
                    assert rule(T, arch, hidden, sm_count=sm, kind=kind) == want, (key, kind, T)
        with pytest.raises(ValueError, match="kind must be one of"):
            rule(513, "sm_103a", 7168, sm_count=152, kind="bwd_slab")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(nd.BWD_SLAB_FIRST_UNIT_OVERRIDES, ("sm_100a", 148, HIDDEN), ((None, "first"),))
        with pytest.raises(ValueError, match="names the first unit"):
            nd.bwd_slab_first_unit(1, "sm_100a", HIDDEN, sm_count=148)
        for bad in ("w4", None, 3, True):
            patch.setitem(nd.BWD_SLAB_DX_STORE_OVERRIDES, ("sm_103a", 152, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the dX store"):
                nd.bwd_slab_dx_store(1, "sm_103a", 7168, sm_count=152)
        for bad in ("w3", None, 3, True):
            patch.setitem(nd.BWD_SLAB_X_STAGE_OVERRIDES, ("sm_103a", 152, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the X stage"):
                nd.bwd_slab_x_stage(1, "sm_103a", 7168, sm_count=152)
        for bad in ("box", None, 3, True):
            patch.setitem(nd.BWD_SLAB_UNIT_END_OVERRIDES, ("sm_103a", 152, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the unit end"):
                nd.bwd_slab_unit_end(1, "sm_103a", 7168, sm_count=152)
        for bad in ("first", None, 3, True):
            patch.setitem(nd.BWD_SLAB_RESET_OVERRIDES, ("sm_103a", 152, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the count reset"):
                nd.bwd_slab_reset(1, "sm_103a", 7168, sm_count=152)
        for bad in ("discard", "evict_first", None, 3, True):
            patch.setitem(nd.BWD_SLAB_SLOT_L2_OVERRIDES, ("sm_103a", 152, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the slot-store hint"):
                nd.bwd_slab_slot_l2(1, "sm_103a", 7168, sm_count=152)
        for bad in ("normal", "invalidate", None, 3, True):
            patch.setitem(nd.BWD_SLAB_SLOT_DROP_OVERRIDES, ("sm_103a", 152, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the slot drop"):
                nd.bwd_slab_slot_drop(1, "sm_103a", 7168, sm_count=152)
        for T, bad in ((2048, 0), (2048, 33), (2048, True), (2048, "5"), (2048, 5.0), (512, 9)):
            patch.setitem(nd.BWD_SLAB_PARTS_OVERRIDES, ("sm_103a", 152, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the part count"):
                nd.bwd_slab_parts(T, "sm_103a", 7168, sm_count=152)
        for bad in (-1, 0.5, True, "0"):
            patch.setitem(nd.BWD_SLAB_STORE_DELAY_OVERRIDES, ("sm_100a", 148, 7168), ((None, bad),))
            with pytest.raises(ValueError, match="names the dX-store delay"):
                nd.bwd_slab_store_delay(1, "sm_100a", 7168, sm_count=148)
    for rule in (
        nd.bwd_slab_first_unit,
        nd.bwd_slab_dx_store,
        nd.bwd_slab_x_stage,
        nd.bwd_slab_unit_end,
        nd.bwd_slab_reset,
        nd.bwd_slab_slot_l2,
        nd.bwd_slab_slot_drop,
        nd.bwd_slab_parts,
        nd.bwd_slab_store_delay,
    ):
        with pytest.raises(ValueError, match="hidden must be one of"):
            rule(128, "sm_100a", 6144, sm_count=148)
        with pytest.raises(TypeError):
            rule(128, "sm_100a", HIDDEN, 148)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
def test_first_unit_store_delay_and_two_size_bands_hold_their_cells(deterministic_algorithms: bool) -> None:
    """Every token count of every span of the ten cells holds the column slab its cell is cut for, with and without
    ``torch.use_deterministic_algorithms(True)``: a ``"static"`` span of :data:`FIRST_UNIT_SPANS` one-unit cells of the
    after-loop fold (``k7_chunks`` gives at most one unit per SM, the draw ``"late"``, the fold-at ``"cta_end"``, the
    chunk order, no two-size geometry), where the rule names ``dynr_late_cf_fs`` (``dynr_en_late_cf_fs`` in a
    ``"normal"`` span of the board's slot-store-hint cell) and that program without ``_fs`` with the first-unit table
    emptied; a ``"w3"`` span of :data:`DX_STORE_SPANS` cells of ``dynr`` (the draw ``"ahead"``, the
    arrival ``"epi"``, the chunk order, no two-size geometry, 0 ns in the board's store-delay cell), where it names
    the warp-3 dX-store program of :func:`_dxw_want` (``dynr_dxw_sd0``; ``_dl`` after ``dynr`` in a ``"discard"`` span
    of the board's slot-drop cell, ``dynr_dxw_xrb_xfb_sd0`` in a ``"box"`` span of its X-stage cell,
    ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` where its unit-end, count-reset and slot-store-hint cells name
    ``"stg_first"``, ``"split"`` and ``"normal"`` too) and that program without ``_dxw``, ``_xrb_xfb`` and ``_ues``
    with the dX-store table emptied; a ``"box"`` span of :data:`X_STAGE_SPANS` cells of ``dynr_dxw`` (inside a
    ``"w3"`` span, 0 ns), where it names ``dynr_dxw_xrb_xfb_sd0`` (``dynr_dl_dxw_xrb_xfb_sd0`` in a ``"discard"``
    span, ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` in a ``"stg_first"`` span) and the program without ``_xrb_xfb`` with
    the X-stage table emptied; a ``"stg_first"`` span
    of :data:`UNIT_END_SPANS` cells of the per-box X-stage fold (inside a ``"box"``, a ``"split"`` and a
    ``"normal"`` span, 0 ns), where it names ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` and the program without ``_ues``
    with the unit-end table emptied; a ``"split"`` span of :data:`RESET_SPANS` (a ``"normal"`` span of
    :data:`SLOT_L2_SPANS`), where it names ``lpt_en_srs`` in a geometry band of the board's two-size cell,
    ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` in a ``"stg_first"`` span and ``dynr_en_late_srs`` (the draw ``"late"``, the
    fold-at ``"grid"``) at every other token count, each with the fn split of its chain's ``_srs`` form, the program
    without ``_srs`` with the plain chain with the count-reset table emptied and without ``_en`` with the
    slot-store-hint table emptied; a ``"discard"`` span of :data:`SLOT_DROP_SPANS` cells of a grid fold (the draw
    ``"ahead"``, the fold-at ``"grid"``, the arrival ``"epi"``, outside the ``"split"`` and ``"normal"`` spans, no
    two-size geometry), where it names the warp-3 dX-store program of :func:`_dxw_want` in a ``"w3"`` span (0 ns) and
    ``dynr_dl`` (``dynr_os_dl`` in the slab order) outside one (no delay), with the plain chain, and that program
    without ``_dl`` with the slot-drop table emptied; a part-count span of :data:`PARTS_SPANS` (inside a
    ``"discard"`` and a ``"w3"`` span), where ``k7_chunks`` of the board, :func:`_chunks_at` and ``slab_plan`` give
    the span's part count in place of the deterministic package's (every chunk holds a tile), the program is
    unchanged with the part-count table emptied and ``k7_chunks`` is the deterministic package's at the outside
    neighbours; a span
    of a delay of :data:`STORE_DELAY_SPANS` cells of ``dynr``, ``dynr_late_cf`` (or its EVICT_NORMAL form) or (in a
    ``"w3"`` span) one of the warp-3 dX-store programs (no two-size geometry), where it names that program with
    ``_sd<ns>`` and the program itself with the store-delay table emptied; a geometry span of
    :data:`LPT_CELL_SPANS` cells of ``dynr`` in the chunk order, where it names ``lpt`` (``lpt_en_srs`` in a
    ``"split"`` and ``"normal"`` span), ``slab_plan`` is the band's geometry (64-token tiles: every token count of the
    span covered, no empty chunk), and the program with ``dynr`` in place of ``lpt`` with the two-size table
    emptied.  At the outside neighbours of every span the rule names no copy of that cell."""
    flag = {"deterministic_algorithms": deterministic_algorithms}
    for key, spans in DX_STORE_SPANS.items():
        arch, sm, hidden = key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                assert _band_at(T, _draw_cell(arch, sm, hidden)) == "ahead", (key, T)
                assert _band_at(T, _arrival_cell(arch, sm, hidden)) == "epi", (key, T)
                order_v = _band_at(T, _order_cell(arch, sm, hidden))
                assert order_v in ("chunk", "slab"), (key, T)
                assert nd.lpt_chunks(T, sm, arch, hidden=hidden) is None, (key, T)
                assert _store_delay_want(key, T) == 0, (key, T)
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                if arch == "sm_107a" and not deterministic_algorithms:
                    assert got.endswith("_red"), (key, T, got)
                else:
                    os_p = "_os" if order_v == "slab" else ""
                    assert got == _dxw_want(key, T).replace("dynr", "dynr" + os_p, 1), (key, T, got)
            for T in (lo - 1, hi + 1):
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                assert "_dxw" not in got or got.endswith("_red"), (key, T, got)
    for key, spans in X_STAGE_SPANS.items():
        arch, sm, hidden = key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                assert _dx_store_want(key, T) == "w3", (key, T)
                assert _store_delay_want(key, T) == 0, (key, T)
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                if arch == "sm_107a" and not deterministic_algorithms:
                    assert got.endswith("_red"), (key, T, got)
                else:
                    order_v = _band_at(T, _order_cell(arch, sm, hidden))
                    os_p = "_os" if order_v == "slab" else ""
                    assert got == _dxw_want(key, T).replace("dynr", "dynr" + os_p, 1), (key, T, got)
                    box = ("dynr_dxw_xrb_xfb_sd0", "dynr_dl_dxw_xrb_xfb_sd0", "dynr_os_dl_dxw_xrb_xfb_sd0", "dynr_en_dxw_xrb_xfb_ues_srs_sd0")
                    assert got in box, (key, T, got)
            for T in (lo - 1, hi + 1):
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                assert "_xrb_xfb" not in got or got.endswith("_red"), (key, T, got)
    for key, spans in UNIT_END_SPANS.items():
        arch, sm, hidden = key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                assert (_dx_store_want(key, T), _x_stage_want(key, T)) == ("w3", "box"), (key, T)
                assert (_reset_want(key, T), _slot_l2_want(key, T)) == ("split", "normal"), (key, T)
                assert _store_delay_want(key, T) == 0, (key, T)
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                assert got == "dynr_en_dxw_xrb_xfb_ues_srs_sd0", (key, T, got)
            for T in (lo - 1, hi + 1):
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                assert "_ues" not in got, (key, T, got)
    for key, spans in RESET_SPANS.items():
        arch, sm, hidden = key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                assert (_slot_l2_want(key, T), _slot_drop_want(key, T)) == ("normal", "none"), (key, T)
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                if _lpt_cell_want(key, T) is not None:
                    want = "lpt_en_srs"
                elif _unit_end_want(key, T) == "stg_first":
                    want = "dynr_en_dxw_xrb_xfb_ues_srs_sd0"
                else:
                    assert _band_at(T, _draw_cell(arch, sm, hidden)) == "late", (key, T)
                    assert _band_at(T, _fold_at_cell(arch, sm, hidden)) == "grid", (key, T)
                    want = "dynr_en_late_srs"
                assert got == want, (key, T, got)
                split = nd.fn_split_bwd_program(T, sm, arch, hidden, **flag)
                assert split == _band_at(T, _chain_cell(arch, sm, hidden)) + "_srs", (key, T, split)
            for T in (lo - 1, hi + 1):
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                split = nd.fn_split_bwd_program(T, sm, arch, hidden, **flag)
                assert "_srs" not in got and not split.endswith("_srs"), (key, T, got, split)
                if _slot_l2_want(key, T) != "normal":
                    assert "_en" not in got, (key, T, got)
    for key, spans in SLOT_DROP_SPANS.items():
        arch, sm, hidden = key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                assert (_reset_want(key, T), _slot_l2_want(key, T)) == ("last", "evict_last"), (key, T)
                assert (_fold_at_want(key, T), _arrival_want(key, T)) == ("grid", "epi"), (key, T)
                assert _band_at(T, _draw_cell(arch, sm, hidden)) == "ahead", (key, T)
                assert nd.lpt_chunks(T, sm, arch, hidden=hidden) is None, (key, T)
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                if arch == "sm_107a" and not deterministic_algorithms:
                    assert got.endswith("_red"), (key, T, got)
                else:
                    os_p = "_os" if _band_at(T, _order_cell(arch, sm, hidden)) == "slab" else ""
                    if _dx_store_want(key, T) == "w3":
                        assert _store_delay_want(key, T) == 0, (key, T)
                        want = _dxw_want(key, T).replace("dynr", "dynr" + os_p, 1)
                    else:
                        assert _store_delay_want(key, T) is None, (key, T)
                        want = "dynr" + os_p + "_dl"
                    assert got == want, (key, T, got)
                split = nd.fn_split_bwd_program(T, sm, arch, hidden, **flag)
                assert split == _band_at(T, _chain_cell(arch, sm, hidden)), (key, T, split)
            for T in (lo - 1, hi + 1):
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                assert "_dl" not in got, (key, T, got)
    for key, spans in PARTS_SPANS.items():
        arch, sm, hidden = key
        for lo, hi, parts in spans:
            for T in range(lo, hi + 1):
                assert (_slot_drop_want(key, T), _dx_store_want(key, T)) == ("discard", "w3"), (key, T)
                chunks = nd.k7_chunks(T, sm, hidden=hidden, arch=arch)
                assert chunks == _chunks_at(T, sm, arch, hidden) and chunks[0] == parts, (key, T, chunks)
                assert det.k7_chunks(T, sm, hidden=hidden)[0] != parts, (key, T)
                rows = chunks[3]
                assert (parts - 1) * rows < -(-T // 64) * 64 <= parts * rows, (key, T, chunks)
                geometry = (parts, rows, parts, rows)
                assert nd.slab_plan(T, sm, arch, hidden) == dict(zip(LPT_HOST_KEYS, geometry, strict=True))
                assert nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag) == _dxw_want(key, T), (key, T)
            for T in (lo - 1, hi + 1):
                assert nd.k7_chunks(T, sm, hidden=hidden, arch=arch) == det.k7_chunks(T, sm, hidden=hidden), (key, T)
    for key, spans in FIRST_UNIT_SPANS.items():
        arch, sm, hidden = key
        for lo, hi in spans:
            for T in range(lo, hi + 1):
                if key not in {("sm_103a", 152, 5120), ("sm_107a", 212, 4096), ("sm_107a", 212, 5120), ("sm_107a", 212, 7168), ("sm_103a", 152, 7168), ("sm_100a", 148, 7168), ("sm_103a", 152, 4096)}:
                    assert nd.k7_chunks(T, sm, hidden=hidden, arch=arch)[1] <= sm, (key, T)
                assert _band_at(T, _draw_cell(arch, sm, hidden)) == "late", (key, T)
                assert _band_at(T, _fold_at_cell(arch, sm, hidden)) == "cta_end", (key, T)
                assert _band_at(T, _order_cell(arch, sm, hidden)) == "chunk", (key, T)
                assert nd.lpt_chunks(T, sm, arch, hidden=hidden) is None, (key, T)
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                if arch == "sm_107a" and not deterministic_algorithms:
                    assert got.endswith("_red"), (key, T, got)
                else:
                    en = "_en" if _slot_l2_want(key, T) == "normal" else ""
                    sd = "" if _store_delay_want(key, T) is None else f"_sd{_store_delay_want(key, T)}"
                    assert got == "dynr" + en + "_late_cf_fs" + sd, (key, T, got)
            for T in (lo - 1, hi + 1):
                if T > 0:
                    got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                    assert not got.endswith("_fs"), (key, T, got)
    for key, spans in STORE_DELAY_SPANS.items():
        arch, sm, hidden = key
        for lo, hi, ns in spans:
            for T in range(lo, hi + 1):
                assert nd.lpt_chunks(T, sm, arch, hidden=hidden) is None, (key, T)
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                if arch == "sm_107a" and not deterministic_algorithms:
                    assert got.endswith("_red"), (key, T, got)
                else:
                    assert got in (
                        f"dynr_sd{ns}",
                        f"dynr_os_late_sd{ns}",
                        f"dynr_late_cf_sd{ns}",
                        f"dynr_en_late_cf_sd{ns}",
                        f"dynr_en_late_cf_fs_sd{ns}",
                        f"dynr_os_en_late_cf_w3_sd{ns}",
                        f"dynr_dxw_sd{ns}",
                        f"dynr_dl_dxw_sd{ns}",
                        f"dynr_dxw_xrb_xfb_sd{ns}",
                        f"dynr_dl_dxw_xrb_xfb_sd{ns}",
                        f"dynr_os_dl_dxw_xrb_xfb_sd{ns}",
                        f"dynr_en_dxw_xrb_xfb_ues_srs_sd{ns}",
                    ), (key, T, got)
            for T in (lo - 1, hi + 1):
                if T > 0:
                    got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                    assert not re.search(r"_sd\d+$", got), (key, T, got)
    for key, spans in LPT_CELL_SPANS.items():
        arch, sm, hidden = key
        for (lo, hi), geometry in zip(spans, LPT_CELL_GEOMETRIES[key], strict=True):
            P, rpc, p_big, rpc_small = geometry
            total = p_big * rpc + (P - p_big) * rpc_small
            last = rpc_small if P > p_big else rpc
            for T in range(lo, hi + 1):
                assert _band_at(T, _order_cell(arch, sm, hidden)) == "chunk", (key, T)
                assert _band_at(T, _draw_cell(arch, sm, hidden)) == "ahead", (key, T)
                assert _band_at(T, _arrival_cell(arch, sm, hidden)) == "epi", (key, T)
                assert tuple(nd.lpt_chunks(T, sm, arch, hidden=hidden)) == geometry, (key, T)
                assert total - last < T <= total, (key, T)
                assert nd.slab_plan(T, sm, arch, hidden) == dict(zip(LPT_HOST_KEYS, geometry, strict=True))
                got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
                want = "lpt_en_srs" if _reset_want(key, T) == "split" else "lpt"
                assert _slot_l2_want(key, T) == ("normal" if want == "lpt_en_srs" else "evict_last"), (key, T)
                assert got == want, (key, T, got)
        for T in (spans[0][0] - 1, spans[-1][1] + 1):
            got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
            assert not got.startswith("lpt") and nd.lpt_chunks(T, sm, arch, hidden=hidden) is None, (key, T, got)
    for table, spans_by_key in (
        ("BWD_SLAB_FIRST_UNIT_OVERRIDES", FIRST_UNIT_SPANS),
        ("BWD_SLAB_DX_STORE_OVERRIDES", DX_STORE_SPANS),
        ("BWD_SLAB_X_STAGE_OVERRIDES", X_STAGE_SPANS),
        ("BWD_SLAB_UNIT_END_OVERRIDES", UNIT_END_SPANS),
        ("BWD_SLAB_RESET_OVERRIDES", RESET_SPANS),
        ("BWD_SLAB_SLOT_L2_OVERRIDES", SLOT_L2_SPANS),
        ("BWD_SLAB_SLOT_DROP_OVERRIDES", SLOT_DROP_SPANS),
        ("BWD_SLAB_PARTS_OVERRIDES", PARTS_SPANS),
        ("BWD_SLAB_STORE_DELAY_OVERRIDES", STORE_DELAY_SPANS),
        ("BWD_SLAB_LPT_OVERRIDES", LPT_CELL_SPANS),
    ):
        with pytest.MonkeyPatch.context() as patch:
            shipped = {
                (key, T): nd.bwd_slab_atomic_program(T, key[1], key[0], key[2], **flag)
                for key, spans in spans_by_key.items()
                for span in spans
                for T in span[:2]
            }
            patch.setattr(nd, table, {})
            for (key, T), program in shipped.items():
                before = nd.bwd_slab_atomic_program(T, key[1], key[0], key[2], **flag)
                if key[0] == "sm_107a" and not deterministic_algorithms:
                    assert program == before, (key, T, program, before)
                    continue
                if table == "BWD_SLAB_FIRST_UNIT_OVERRIDES":
                    assert program in ("dynr_late_cf_fs", "dynr_en_late_cf_fs", "dynr_en_late_cf_fs_sd0"), (key, T, program)
                    assert before == program.replace("_fs", ""), (key, T, program, before)
                elif table == "BWD_SLAB_DX_STORE_OVERRIDES":
                    assert program in (
                        "dynr_dxw_sd0",
                        "dynr_dl_dxw_sd0",
                        "dynr_dl_dxw_xrb_xfb_sd0",
                        "dynr_os_dl_dxw_xrb_xfb_sd0",
                        "dynr_en_dxw_xrb_xfb_ues_srs_sd0",
                    ), (key, T, program)
                    stripped = program.replace("_dxw", "").replace("_xrb_xfb", "").replace("_ues", "")
                    assert before == stripped, (key, T, program, before)
                elif table == "BWD_SLAB_X_STAGE_OVERRIDES":
                    assert (program, before) in (
                        ("dynr_dxw_xrb_xfb_sd0", "dynr_dxw_sd0"),
                        ("dynr_dl_dxw_xrb_xfb_sd0", "dynr_dl_dxw_sd0"),
                        ("dynr_os_dl_dxw_xrb_xfb_sd0", "dynr_os_dl_dxw_sd0"),
                        ("dynr_en_dxw_xrb_xfb_ues_srs_sd0", "dynr_en_dxw_ues_srs_sd0"),
                    ), (key, T, program, before)
                elif table == "BWD_SLAB_UNIT_END_OVERRIDES":
                    assert program == "dynr_en_dxw_xrb_xfb_ues_srs_sd0", (key, T, program)
                    assert before == program.replace("_ues", ""), (key, T, program, before)
                elif table == "BWD_SLAB_RESET_OVERRIDES":
                    assert program in ("dynr_en_late_srs", "dynr_en_dxw_xrb_xfb_ues_srs_sd0", "lpt_en_srs"), (
                        key,
                        T,
                        program,
                    )
                    assert before == program.replace("_srs", ""), (key, T, program, before)
                    split = nd.fn_split_bwd_program(T, key[1], key[0], key[2], **flag)
                    assert split == _band_at(T, _chain_cell(key[0], key[1], key[2])), (key, T, split)
                elif table == "BWD_SLAB_SLOT_L2_OVERRIDES":
                    assert program in (
                        "dynr_en_late_srs",
                        "dynr_en_dxw_xrb_xfb_ues_srs_sd0",
                        "lpt_en_srs",
                        "dynr_en_late_cf",
                        "dynr_en_late_cf_sd0",
                        "dynr_en_late_cf_fs",
                        "dynr_en_late_cf_fs_sd0",
                        "dynr_os_en_late_cf_w3",
                        "dynr_os_en_late_cf_w3_sd0",
                    ), (key, T, program)
                    assert before == program.replace("_en", ""), (key, T, program, before)
                elif table == "BWD_SLAB_SLOT_DROP_OVERRIDES":
                    assert program in ("dynr_dl_dxw_sd0", "dynr_dl_dxw_xrb_xfb_sd0", "dynr_os_dl_dxw_xrb_xfb_sd0", "dynr_dl", "dynr_os_dl"), (
                        key,
                        T,
                        program,
                    )
                    assert before == program.replace("_dl", ""), (key, T, program, before)
                elif table == "BWD_SLAB_PARTS_OVERRIDES":
                    assert program == before == "dynr_dl_dxw_sd0", (key, T, program, before)
                    assert nd.k7_chunks(T, key[1], hidden=key[2], arch=key[0]) == det.k7_chunks(
                        T, key[1], hidden=key[2]
                    ), (key, T)
                elif table == "BWD_SLAB_STORE_DELAY_OVERRIDES":
                    ns = _store_delay_want(key, T)
                    folds = (
                        "dynr",
                        "dynr_late_cf",
                        "dynr_en_late_cf",
                        "dynr_dxw",
                        "dynr_dl_dxw",
                        "dynr_dxw_xrb_xfb",
                        "dynr_os_late",
                        "dynr_os_en_late_cf_w3",
                        "dynr_en_late_cf_fs",
                        "dynr_dl_dxw_xrb_xfb",
                        "dynr_os_dl_dxw_xrb_xfb",
                        "dynr_en_dxw_xrb_xfb_ues_srs",
                    )
                    assert before in folds and program == f"{before}_sd{ns}", (
                        key,
                        T,
                        program,
                    )
                else:
                    assert program in ("lpt", "lpt_en_srs"), (key, T, program)
                    assert before == program.replace("lpt", "dynr", 1), (key, T, program, before)


@pytest.mark.cpu_only
def test_first_unit_store_delay_and_two_size_records_ship_where_the_cells_route_them() -> None:
    """The static-first-unit record ``dynr_late_cf_fs`` of a size, the records without the dX-store delay
    (``dynr_sd<ns>``, ``dynr_late_cf_sd<ns>``), the warp-3 dX-store record without it (``dynr_dxw_sd<ns>``), its
    slot-drop copy (``dynr_dl_dxw_sd<ns>``), its per-box X-stage record (``dynr_dxw_xrb_xfb_sd<ns>``), that record's
    ordered-unit-end and count-reset copy (``dynr_dxw_xrb_xfb_ues_srs_sd<ns>``) and its EVICT_NORMAL form
    (``dynr_en_dxw_xrb_xfb_ues_srs_sd<ns>``), the EVICT_NORMAL form of the late draw with the count reset
    (``dynr_en_late_srs``), the two-size record ``lpt`` and its EVICT_NORMAL form with the count reset
    (``lpt_en_srs``), the slot-drop copies (``dynr_dl``, ``dynr_dl_dxw_xrb_xfb_sd0``, ``dynr_os_dl``) and the
    EVICT_NORMAL forms of the after-loop folds (``dynr_en_late_cf``, ``dynr_en_late_cf_sd0``, ``dynr_en_late_cf_fs``,
    ``dynr_os_en_late_cf_w3``) each ship on exactly the architectures whose board cells of the size (first-unit,
    dX-store, X-stage, unit-end, count-reset, slot-store-hint, slot-drop, store-delay and two-size cells) make the rule
    name the record's program (or, for a program of :data:`KEPT_PROGRAMS`, the form that took it over) at some token
    count of their spans (:func:`_program_at`): ``dynr_late_cf_fs`` in a ``"static"`` band, ``dynr_dl_dxw_sd0`` in a
    ``"w3"`` and ``"discard"`` band of 0 ns outside the ``"box"`` bands (in place of ``dynr_dxw_sd0``),
    ``dynr_dxw_xrb_xfb_sd0`` in a ``"box"`` band outside the ``"stg_first"`` and ``"discard"`` bands and
    ``dynr_dl_dxw_xrb_xfb_sd0`` in one inside a ``"discard"`` band, the unit-end copy and its EVICT_NORMAL form in a
    ``"stg_first"``, ``"split"`` and ``"normal"`` band, ``dynr_en_late_srs`` in a ``"split"`` and ``"normal"`` band
    of the late draw, ``dynr_sd0`` / ``dynr_late_cf_sd0`` in another band of 0 ns, ``dynr_dl`` / ``dynr_os_dl`` in a
    ``"discard"`` band outside the ``"w3"`` bands, the ``_en`` after-loop forms in a ``"normal"`` band without a
    count reset, ``lpt`` in a geometry band outside the ``"split"`` bands and ``lpt_en_srs`` in one inside them; each
    column-slab route of the size (``bwd_finish``, and ``bwd_finish_handoff`` at a size with the handoff routes, but
    for the slot copies of a board of :data:`SLOT_KINDS`, on ``bwd_finish`` alone) holds the record (the copies and
    forms after the record they follow and that record's slot copies, ``lpt`` after the after-loop records), and no
    other route kind holds it; the ``_srs`` fn split of a size ships on the same architectures as the ``_srs`` column
    slabs, right after the plain ``dep`` fn split it copies on the same routes; a size without such a cell has no
    such record (4096: no named-delay, warp-3 dX-store, X-stage, unit-end, count-reset or two-size record, and of the
    EVICT_NORMAL and slot-drop forms ``dynr_en_late_cf_fs`` and ``dynr_os_dl`` alone; 5120: ``lpt_en_srs``,
    ``dynr_os_dl`` and ``dynr_os_en_late_cf_w3`` alone; 7168: no static-first-unit record and no ``lpt_en_srs``)."""

    def routed(program: str, hidden: int) -> set[str]:
        names = {program, KEPT_PROGRAMS.get(program)}
        arches = set()
        for spans_by_key in (
            FIRST_UNIT_SPANS,
            DX_STORE_SPANS,
            X_STAGE_SPANS,
            UNIT_END_SPANS,
            RESET_SPANS,
            SLOT_L2_SPANS,
            SLOT_DROP_SPANS,
            STORE_DELAY_SPANS,
            LPT_CELL_SPANS,
        ):
            for (arch, sm, size), spans in spans_by_key.items():
                if size == hidden and any(
                    _program_at(T, sm, arch, size) in names for span in spans for T in range(span[0], span[1] + 1)
                ):
                    arches.add(arch)
        return arches

    def slab_kinds(arch: str, hidden: int) -> tuple[str, ...]:
        return ("bwd_finish", "bwd_finish_handoff") if hidden in nd.handoff_hidden_sizes(arch) else ("bwd_finish",)

    def other_kinds(arch: str, hidden: int) -> list[str]:
        kinds = [*nd.KINDS]
        if hidden in nd.handoff_hidden_sizes(arch):
            kinds += [*nd.HANDOFF_KINDS]
        return [kind for kind in kinds if kind not in slab_kinds(arch, hidden)]

    for hidden in HIDDEN_SIZES:
        copies = [
            (_slab_late_cf_fs(hidden), _slab_late_cf(hidden), "dynr_late_cf_fs"),
            (_slab_sd0(hidden), _slab(hidden), "dynr_sd0"),
            (_slab_dxw_sd0(hidden), _slab(hidden), "dynr_dxw_sd0"),
            (_slab_dl_dxw_sd0(hidden), _slab_dxw_sd0(hidden), "dynr_dl_dxw_sd0"),
            (_slab_dxw_xrb_xfb_sd0(hidden), _slab_dl_dxw_sd0(hidden), "dynr_dxw_xrb_xfb_sd0"),
            (
                _slab_dxw_xrb_xfb_ues_srs_sd0(hidden),
                _slab_dxw_xrb_xfb_sd0(hidden),
                "dynr_dxw_xrb_xfb_ues_srs_sd0",
            ),
            (
                _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden),
                _slab_dxw_xrb_xfb_ues_srs_sd0(hidden),
                "dynr_en_dxw_xrb_xfb_ues_srs_sd0",
            ),
            (_slab_en_late_srs(hidden), _slab_late(hidden), "dynr_en_late_srs"),
            (_slab_late_cf_sd0(hidden), _slab_late_cf(hidden), "dynr_late_cf_sd0"),
            (_lpt(hidden), None, "lpt"),
            (_lpt_en_srs(hidden), _slab(hidden), "lpt_en_srs"),
            (SLAB_DL + _suffix(hidden), _slab(hidden), "dynr_dl"),
            (SLAB_DL_DXW_XRB_XFB_SD0 + _suffix(hidden), _slab_dxw_xrb_xfb_sd0(hidden), "dynr_dl_dxw_xrb_xfb_sd0"),
            (SLAB_OS_DL + _suffix(hidden), _slab_os(hidden), "dynr_os_dl"),
            (SLAB_EN_LATE_CF + _suffix(hidden), _slab_late_cf(hidden), "dynr_en_late_cf"),
            (SLAB_EN_LATE_CF_SD0 + _suffix(hidden), _slab_late_cf_sd0(hidden), "dynr_en_late_cf_sd0"),
            (SLAB_EN_LATE_CF_FS + _suffix(hidden), _slab_late_cf_fs(hidden), "dynr_en_late_cf_fs"),
            (SLAB_OS_EN_LATE_CF_W3 + _suffix(hidden), _slab_os_late_cf_w3(hidden), "dynr_os_en_late_cf_w3"),
        ]
        split = SPLIT_DEP_SRS + _suffix(hidden)
        srs_programs = ("dynr_en_dxw_xrb_xfb_ues_srs_sd0", "dynr_en_late_srs", "lpt_en_srs")
        arches = set().union(*(routed(program, hidden) for program in srs_programs))
        assert {arch for arch, size in SPLIT_SRS if size == hidden} == arches, (hidden, sorted(arches))
        assert set(OWN.get(split, ())) == arches and (split in nd.MODULES) == bool(arches), split
        for arch in det.ARCHES:
            if hidden not in _arch_sizes(arch):
                continue
            for kind in slab_kinds(arch, hidden):
                route = list(nd.route_modules(arch, hidden, kind))
                if arch in arches:
                    assert route[route.index(_atomic_split(arch, hidden)) + 1] == split, (arch, hidden, kind, route)
                else:
                    assert split not in route, (arch, hidden, kind, split)
            for kind in other_kinds(arch, hidden):
                assert split not in nd.route_modules(arch, hidden, kind), (arch, hidden, kind, split)
        for name, base, program in copies:
            arches = routed(program, hidden)
            if name in OWN and program not in KEPT_PROGRAMS:
                assert arches <= set(OWN[name]), (name, sorted(arches), OWN[name])
            assert (name in nd.MODULES) == (name in OWN), name
            for arch in det.ARCHES:
                if hidden not in _arch_sizes(arch):
                    continue
                for kind in slab_kinds(arch, hidden):
                    route = list(nd.route_modules(arch, hidden, kind))
                    if arch in OWN.get(name, ()) and (kind == "bwd_finish" or name not in _slot_kind_records(arch, hidden)):
                        if base is None:
                            assert name in route, (arch, hidden, kind, name)
                            assert route.index(name) > route.index(_slab_late_cf(hidden)), (arch, hidden, route)
                        elif base not in route:
                            assert name in route, (arch, hidden, kind, name)
                        else:
                            # right after the record it copies and that record's slot copies (_en / _dl)
                            at = route.index(base)
                            assert route.index(name) > at, (arch, hidden, kind, name)
                            between = route[at + 1 : route.index(name)]
                            base_program = nd.MODULES[base]["select_rule"]["program"]
                            assert name in route, (arch, hidden, kind, name, between)
                    else:
                        assert name not in route, (arch, hidden, kind, name)
                for kind in other_kinds(arch, hidden):
                    assert name not in nd.route_modules(arch, hidden, kind), (arch, hidden, kind, name)
    assert {
        name
        for name in OWN
        if name.startswith("cake_mhc_train_bwd_slab_fold__")
        and (name.removesuffix(_suffix(7168)).removesuffix(_suffix(5120)).endswith(("_fs", "_sd0", "_late_srs")) or "__lpt" in name)
    } == {
        _slab_late_cf_fs(HIDDEN),
        SLAB_EN_LATE_CF_FS + _suffix(HIDDEN),
        _slab_sd0(7168),
        SLAB_OS_LATE_SD0,
        SLAB_DL_DXW_XRB_XFB_SD0,
        SLAB_DL_DXW_XRB_XFB_SD0 + _suffix(5120),
        SLAB_OS_DL_DXW_XRB_XFB_SD0,
        SLAB_OS_DL_DXW_XRB_XFB_SD0 + _suffix(5120),
        SLAB_OS_DL_DXW_XRB_XFB_SD0 + _suffix(7168),
        SLAB_OS_EN_LATE_CF_W3_SD0,
        SLAB_EN_LATE_CF_FS_SD0,
        SLAB_EN_LATE_CF_FS_SD0 + _suffix(7168),
        SLAB_EN_LATE_CF_FS + _suffix(5120),
        SLAB_EN_LATE_CF_FS_SD0 + _suffix(5120),
        _slab_en_dxw_xrb_xfb_ues_srs_sd0(5120),
        _slab_dxw_sd0(7168),
        _slab_dl_dxw_sd0(7168),
        _slab_dxw_xrb_xfb_sd0(7168),
        SLAB_DL_DXW_XRB_XFB_SD0 + _suffix(7168),
        _slab_dxw_xrb_xfb_ues_srs_sd0(7168),
        _slab_en_dxw_xrb_xfb_ues_srs_sd0(7168),
        _slab_en_late_srs(7168),
        _slab_late_cf_sd0(7168),
        SLAB_EN_LATE_CF_SD0 + _suffix(7168),
        _lpt(7168),
        _lpt_en_srs(5120),
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
@pytest.mark.parametrize(
    ("arch", "sm"), (*CELL_BOARDS, *((arch, None) for arch in det.ARCHES))
)
def test_first_unit_store_delay_and_two_size_sweep(
    arch: str, sm: int | None, deterministic_algorithms: bool
) -> None:
    """On every board of :data:`CELL_BOARDS` and without an SM count, at every hidden size the architecture routes,
    with ``torch.use_deterministic_algorithms(True)`` and without, ``bwd_slab_atomic_program`` differs from the program
    it names with the nine cells' tables (``BWD_SLAB_FIRST_UNIT_OVERRIDES``, ``BWD_SLAB_DX_STORE_OVERRIDES``,
    ``BWD_SLAB_X_STAGE_OVERRIDES``, ``BWD_SLAB_UNIT_END_OVERRIDES``, ``BWD_SLAB_RESET_OVERRIDES``,
    ``BWD_SLAB_SLOT_L2_OVERRIDES``, ``BWD_SLAB_SLOT_DROP_OVERRIDES``, ``BWD_SLAB_STORE_DELAY_OVERRIDES``,
    ``BWD_SLAB_LPT_OVERRIDES``) emptied exactly at the token counts of the board's
    spans: ``dynr_late_cf_fs`` for ``dynr_late_cf`` in a ``"static"`` span (:data:`FIRST_UNIT_SPANS`),
    ``dynr_dxw_sd0`` for ``dynr`` in a ``"w3"`` span (:data:`DX_STORE_SPANS`; GB300 at 7168, 385 to 544 and 577 to
    1600 tokens), ``dynr_dxw_xrb_xfb_sd0`` for ``dynr`` in a ``"box"`` span (:data:`X_STAGE_SPANS`; GB300 at 7168, 385
    to 512 and 1024 to 1536 tokens), ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` for ``dynr`` in a ``"stg_first"`` span
    (:data:`UNIT_END_SPANS`; GB300 at 7168, 385 to 512 tokens), ``_en`` after the base and ``_srs`` last but the delay
    in a ``"split"`` span (:data:`RESET_SPANS`, :data:`SLOT_L2_SPANS`; GB300 at 7168, 257 to 512 and 545 to 576
    tokens: ``dynr_en_late_srs`` for ``dynr_late`` outside the ``"stg_first"`` span; at 5120, 449 to 576 tokens),
    ``_en`` after the base of the after-loop fold ``dynr_late_cf`` / ``dynr_os_late_cf_w3`` in a ``"normal"`` span of
    a board without a reset cell (B200 at 4096, 5120 and 7168), ``_dl`` after the base of ``dynr`` / ``dynr_os`` in a
    ``"discard"`` span (:data:`SLOT_DROP_SPANS`; GB300 at 7168, 513 to 544, 577 to 1152 and 1408 to 4096 tokens; B200
    at 4096, 3713 to 5184, and at 5120, 577 to 4096 tokens), the program
    with ``_sd<ns>`` in a span of a delay (:data:`STORE_DELAY_SPANS`), ``lpt`` for ``dynr`` in a geometry span
    (:data:`LPT_CELL_SPANS`; ``lpt_en_srs`` in a ``"split"`` span), and the same program, without ``_en``, ``_dl``,
    ``_fs``, ``_dxw``, ``_xrb_xfb``, ``_ues``, ``_srs``,
    ``_sd<ns>`` or ``lpt``, at every other token count and on every board without these cells (the other SM counts of
    each architecture and a call without an SM count included): every token count up to :data:`FOLD_AT_SWEEP`, then
    both ends of every 64-token tile up to :data:`DRAW_SPAN`."""
    tiles = range(FOLD_AT_SWEEP // 64 + 1, DRAW_SPAN // 64 + 1)
    token_counts = (
        *range(1, FOLD_AT_SWEEP + 1),
        *(T for tile in tiles for T in (64 * tile - 63, 64 * tile)),
    )

    def programs() -> dict:
        return {
            (hidden, T): nd.bwd_slab_atomic_program(
                T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms
            )
            for hidden in _arch_sizes(arch)
            for T in token_counts
        }

    shipped = programs()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nd, "BWD_SLAB_FIRST_UNIT_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_UNIT_END_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_RESET_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_SLOT_L2_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_SLOT_DROP_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
        patch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
        without = programs()
    moved = 0
    for (hidden, T), program in shipped.items():
        key, before = (arch, sm, hidden), without[hidden, T]
        assert (
            before.endswith("_red")
            or (
                "_en" not in before
                and "_dl" not in before
                and "_fs" not in before
                and "_dxw" not in before
                and "_xrb_xfb" not in before
                and "_ues" not in before
                and "_srs" not in before
                and not re.search(r"_sd\d+$", before)
                and not before.startswith("lpt")
            )
        ), (key, T, before)
        en = _slot_l2_want(key, T) == "normal"
        dl = _slot_drop_want(key, T) == "discard"
        fs = _first_unit_want(key, T) == "static"
        dxw = _dx_store_want(key, T) == "w3"
        xbox = _x_stage_want(key, T) == "box"
        ues = _unit_end_want(key, T) == "stg_first"
        srs = _reset_want(key, T) == "split"
        delay = _store_delay_want(key, T)
        geometry = _lpt_cell_want(key, T)
        # the forms after the base (and its order and reduction parts): "_en", then "_dl"
        head = ("_en" if en else "") + ("_dl" if dl else "")
        # a count reset runs EVICT_NORMAL; an EVICT_NORMAL form without it is an after-loop fold (no reset cell)
        assert en == srs or en, (key, T, en, srs)
        if geometry is not None:
            assert before == "dynr" and not dl, (key, T, before)
            assert program == "lpt" + head + ("_srs" if srs else ""), (key, T, program, before)
        elif (arch == "sm_107a" and not deterministic_algorithms):
            assert program.endswith("_red"), (key, T, program, before)
        elif en or dl or fs or dxw or srs or delay is not None:
            suffixes = (
                ("_fs" if fs else "")
                + ("_dxw" if dxw else "")
                + ("_xrb_xfb" if xbox else "")
                + ("_ues" if ues else "")
                + ("_srs" if srs else "")
                + ("" if delay is None else f"_sd{delay}")
            )
            want = re.sub(r"^(dynr|lpt)(_os)?(_red)?", r"\g<0>" + head, before, count=1) + suffixes
            assert program == want, (key, T, program, before)
            if fs:
                assert before == "dynr_late_cf", (key, T, before)
            if dxw:
                assert before in ("dynr", "dynr_os") and delay == 0, (key, T, before, delay)
            if xbox:
                assert dxw, (key, T, program)
            if ues:
                assert xbox and srs, (key, T, program)
            if srs:
                assert ues or before == "dynr_late", (key, T, program, before)
            if en and not srs:
                assert before in ("dynr_late_cf", "dynr_os_late_cf_w3"), (key, T, program, before)
            if dl:
                assert not en and before in ("dynr", "dynr_os"), (key, T, program, before)
            if delay is not None:
                assert before in ("dynr", "dynr_os", "dynr_late_cf", "dynr_os_late", "dynr_os_late_cf_w3"), (key, T, before)
        else:
            assert program == before, (key, T, program, before)
        moved += program != before
    tiled = set(token_counts)
    want = 0 if (arch == "sm_107a" and not deterministic_algorithms) else len(
        {
            (h, T)
            for spans_by_key in (
                FIRST_UNIT_SPANS,
                DX_STORE_SPANS,
                X_STAGE_SPANS,
                UNIT_END_SPANS,
                RESET_SPANS,
                SLOT_L2_SPANS,
                SLOT_DROP_SPANS,
                STORE_DELAY_SPANS,
                LPT_CELL_SPANS,
            )
            for (a, s, h), spans in spans_by_key.items()
            if (a, s) == (arch, sm)
            for span in spans
            for T in range(span[0], span[1] + 1)
            if T in tiled
        }
    )
    assert moved == want, (arch, sm, moved, want)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
@pytest.mark.parametrize(
    "key",
    sorted(
        {
            *FIRST_UNIT_CELLS,
            *DX_STORE_CELLS,
            *X_STAGE_CELLS,
            *UNIT_END_CELLS,
            *RESET_CELLS,
            *SLOT_L2_CELLS,
            *SLOT_DROP_CELLS,
            *PARTS_CELLS,
            *STORE_DELAY_CELLS,
            *LPT_OVERRIDES,
        }
    ),
)
def test_first_unit_store_delay_and_two_size_route_plans_bind_their_records(
    monkeypatch, key: tuple, deterministic_algorithms: bool
) -> None:
    """The route plans of the backward on the board of a first-unit, dX-store, X-stage, unit-end, count-reset,
    slot-store-hint, slot-drop, store-delay or two-size cell (the device's SM count, architecture and module loader
    replaced: nothing is built or launched), at the edges of the board's cells of the size
    (:data:`FIRST_UNIT_EDGES`, :data:`DX_STORE_EDGES`, :data:`X_STAGE_EDGES`, :data:`UNIT_END_EDGES`,
    :data:`RESET_EDGES`, :data:`SLOT_L2_EDGES`, :data:`SLOT_DROP_EDGES`, :data:`STORE_DELAY_EDGES`,
    :data:`LPT_CELL_EDGES`) and at 1 token, with ``torch.use_deterministic_algorithms(True)`` and without: the one
    column-slab launch is the record of :func:`_program_at` (the static-first-unit copy in a ``"static"`` span, the
    warp-3 dX-store copy without the dX-store delay in a ``"w3"`` span, its slot-drop copy in a ``"discard"`` span,
    its per-box X-stage copy in a ``"box"`` span, the EVICT_NORMAL form of that copy's unit-end and count-reset copy
    in a ``"stg_first"`` span, the EVICT_NORMAL form of the late draw with the count reset elsewhere in a
    ``"split"`` span, the EVICT_NORMAL forms of B200's after-loop folds in a ``"normal"`` span, the slot-drop copy of
    ``dynr`` / ``dynr_os`` in a ``"discard"`` span outside the ``"w3"`` spans, the copy without the dX-store delay in
    another span of 0 ns, the two-size record (its EVICT_NORMAL form with the count reset in a ``"split"`` span) in a
    geometry span, binding the band's geometry as its ``lpt_*`` values; :func:`_route_plan_slabs`; never a record
    of :data:`KEPT_PROGRAMS`), binding the board's one-size chunks (``parts``, ``rows_per_chunk``:
    :func:`_chunks_at`, five chunks in GB300's part-count band at the edges of :data:`PARTS_EDGES`), the one backward
    fn split launch is the record of :func:`_split_at` (its ``_srs`` copy beside an ``_srs`` column slab, the plain
    split with the nine cells' tables emptied), and every other launch is the one with the nine cells' tables
    emptied."""
    arch, sm, hidden = key
    edges = {
        *FIRST_UNIT_EDGES.get(key, ()),
        *DX_STORE_EDGES.get(key, ()),
        *X_STAGE_EDGES.get(key, ()),
        *UNIT_END_EDGES.get(key, ()),
        *RESET_EDGES.get(key, ()),
        *SLOT_L2_EDGES.get(key, ()),
        *SLOT_DROP_EDGES.get(key, ()),
        *PARTS_EDGES.get(key, ()),
        *STORE_DELAY_EDGES.get(key, ()),
        *LPT_CELL_EDGES.get(key, ()),
    }
    token_counts = tuple(sorted({1, *edges}))
    found = _route_plan_slabs(monkeypatch, arch, hidden, sm, token_counts, deterministic_algorithms)
    launches = _route_plan_launches(monkeypatch, arch, hidden, sm, token_counts, deterministic_algorithms)
    seen = set()
    for T, (name, lpt) in found.items():
        assert name == _slab_record(T, sm, arch, hidden, deterministic_algorithms), (key, T, name)
        assert lpt == _lpt_cell_want(key, T), (key, T, lpt)
        seen.add(name)
    split_at = {T: _split_at(T, sm, arch, hidden, deterministic_algorithms) for T in token_counts}
    monkeypatch.setattr(nd, "BWD_SLAB_FIRST_UNIT_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_UNIT_END_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_RESET_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_SLOT_L2_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_SLOT_DROP_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_DX_STORE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_X_STAGE_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_STORE_DELAY_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
    if key in {("sm_100a", 148, 4096), ("sm_103a", 152, 5120), ("sm_103a", 152, 7168), ("sm_107a", 212, 4096), ("sm_107a", 212, 5120), ("sm_107a", 212, 7168)}:
        monkeypatch.setattr(nd, "BWD_SLAB_DRAW_OVERRIDES", {k: v for k, v in nd.BWD_SLAB_DRAW_OVERRIDES.items() if k != key})
        monkeypatch.setattr(nd, "BWD_SLAB_FOLD_AT_OVERRIDES", {k: v for k, v in nd.BWD_SLAB_FOLD_AT_OVERRIDES.items() if k != key})
        monkeypatch.setattr(nd, "BWD_SLAB_ARRIVAL_OVERRIDES", {k: v for k, v in nd.BWD_SLAB_ARRIVAL_OVERRIDES.items() if k != key})
    without = _route_plan_launches(monkeypatch, arch, hidden, sm, token_counts, deterministic_algorithms)
    for T in token_counts:
        own = ("bwd_slab", "fn_split_bwd")
        others = [(n, b) for n, b in launches[T] if nd.MODULES[n]["role"] not in own]
        assert others == [(n, b) for n, b in without[T] if nd.MODULES[n]["role"] not in own], (key, T)
        splits = [n for n, _ in launches[T] if nd.MODULES[n]["role"] == "fn_split_bwd"]
        plain = [n for n, _ in without[T] if nd.MODULES[n]["role"] == "fn_split_bwd"]
        assert splits == [split_at[T]], (key, T, splits)
        assert plain == [name.replace("_srs", "") for name in splits], (key, T, plain)
        seen.update(splits)
    if key in FIRST_UNIT_CELLS and (arch != "sm_107a" or deterministic_algorithms):
        assert {_slab_late_cf_fs(hidden), SLAB_EN_LATE_CF_FS + _suffix(hidden), SLAB_EN_LATE_CF_FS_SD0 + _suffix(hidden)} & seen, seen
    # the records no cell routes any more (KEPT_PROGRAMS): never launched
    if key in DX_STORE_CELLS and (arch != "sm_107a" or deterministic_algorithms):
        dx_any = {_slab_dl_dxw_sd0(hidden), _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden), _record_of("dynr_os_dl_dxw_xrb_xfb_sd0", hidden)}
        assert dx_any & seen, seen
    if key in X_STAGE_CELLS and (arch != "sm_107a" or deterministic_algorithms):
        xs_any = {_slab_dxw_xrb_xfb_sd0(hidden), _record_of("dynr_dl_dxw_xrb_xfb_sd0", hidden), _record_of("dynr_os_dl_dxw_xrb_xfb_sd0", hidden)}
        assert xs_any & seen, seen
    if key in UNIT_END_CELLS:
        assert _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden) in seen, seen
    if key in RESET_CELLS:
        split = _srs_split(arch, hidden)
        slabs = {
            name
            for name in (_slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden), _slab_en_late_srs(hidden), _lpt_en_srs(hidden))
            if arch in OWN.get(name, ())
        }
        assert split and slabs and slabs & seen and {split, _atomic_split(arch, hidden)} <= seen, seen
    if key in SLOT_L2_CELLS and key not in RESET_CELLS and (arch != "sm_107a" or deterministic_algorithms):
        slabs = {
            name + _suffix(hidden)
            for name in (
                SLAB_EN_LATE_CF, SLAB_EN_LATE_CF_SD0, SLAB_EN_LATE_CF_FS, SLAB_EN_LATE_CF_FS_SD0,
                SLAB_OS_EN_LATE_CF_W3, SLAB_OS_EN_LATE_CF_W3_SD0,
            )
            if arch in OWN.get(name + _suffix(hidden), ())
        }
        assert slabs and slabs & seen, seen
    if key in SLOT_DROP_CELLS and (arch != "sm_107a" or deterministic_algorithms):
        slabs = {
            name + _suffix(hidden)
            for name in (SLAB_DL_DXW_SD0, SLAB_DL_DXW_XRB_XFB_SD0, SLAB_OS_DL_DXW_XRB_XFB_SD0, SLAB_DL, SLAB_OS_DL)
            if arch in OWN.get(name + _suffix(hidden), ())
        }
        assert slabs and slabs & seen, seen
    if key in STORE_DELAY_CELLS and (arch != "sm_107a" or deterministic_algorithms):
        copies = {
            name
            for name in (
                _slab_sd0(hidden),
                _slab_late_cf_sd0(hidden),
                SLAB_EN_LATE_CF_SD0 + _suffix(hidden),
                SLAB_OS_LATE_SD0 + _suffix(hidden),
                _slab_dl_dxw_sd0(hidden),
                SLAB_DL_DXW_XRB_XFB_SD0 + _suffix(hidden),
                SLAB_OS_DL_DXW_XRB_XFB_SD0 + _suffix(hidden),
                _slab_en_dxw_xrb_xfb_ues_srs_sd0(hidden),
            )
            if arch in OWN.get(name, ())
        }
        assert copies and copies & seen, seen
    if key in PARTS_CELLS:
        # the column slab binds the board's chunks: P and the rows per chunk of k7_chunks of the board
        for T in token_counts:
            ((slab, bound),) = [(n, b) for n, b in launches[T] if nd.MODULES[n]["role"] == "bwd_slab"]
            parts, _units, _grid, rows_per_chunk = _chunks_at(T, sm, arch, hidden)
            assert (bound["parts"], bound["rows_per_chunk"]) == (parts, rows_per_chunk), (key, T, slab, bound)
        assert any(_parts_want(key, T) is not None for T in token_counts), token_counts
    if key in LPT_OVERRIDES:
        assert {_lpt(hidden), _lpt_en_srs(hidden)} & seen, seen


# The token counts the dX-store, X-stage, unit-end, count-reset, slot-store-hint and slot-drop cells of record are
# read at on their board (GB300: sm_103a with 152 SMs, at 7168): their band edges with their outside neighbours and
# interior points, each with the column slab's program there with the GB300 cells of BWD_SLAB_PARTS_OVERRIDES,
# BWD_SLAB_DX_STORE_OVERRIDES, BWD_SLAB_X_STAGE_OVERRIDES, BWD_SLAB_UNIT_END_OVERRIDES, BWD_SLAB_RESET_OVERRIDES,
# BWD_SLAB_SLOT_L2_OVERRIDES, BWD_SLAB_SLOT_DROP_OVERRIDES and BWD_SLAB_STORE_DELAY_OVERRIDES removed (the program
# before those cells) and with them (the slot-drop copy of the warp-3 dX-store copy without the dX-store delay inside
# the "w3" and "discard" bands 513 to 544, 577 to 1023 and 1537 to 1600, the slot-drop copy of its per-box X-stage
# copy inside the "box" and "discard" bands 1024 to 1152 and 1408 to 1536, that per-box copy from 1153 to 1407, the
# slot-drop copy of dynr inside the "discard" band 1601 to 4096, the EVICT_NORMAL form of the per-box copy's
# ordered-unit-end and count-reset copy inside the "box", "stg_first", "split" and "normal" band 385 to 512, and the
# EVICT_NORMAL form of the late draw with the count reset in place of dynr_late inside the "split" and "normal" bands
# 257 to 384 and 545 to 576).
DX_STORE_POINTS = (
    (256, "dynr", "dynr"),
    (257, "dynr_late", "dynr_en_late_srs"),
    (384, "dynr_late", "dynr_en_late_srs"),
    (385, "dynr", "dynr_en_dxw_xrb_xfb_ues_srs_sd0"),
    (448, "dynr", "dynr_en_dxw_xrb_xfb_ues_srs_sd0"),
    (512, "dynr", "dynr_en_dxw_xrb_xfb_ues_srs_sd0"),
    (513, "dynr", "dynr_dl_dxw_sd0"),
    (528, "dynr", "dynr_dl_dxw_sd0"),
    (544, "dynr", "dynr_dl_dxw_sd0"),
    (545, "dynr", "dynr_dl_dxw_sd0"),
    (576, "dynr", "dynr_dl_dxw_sd0"),
    (577, "dynr", "dynr_dl_dxw_sd0"),
    (640, "dynr", "dynr_dl_dxw_sd0"),
    (641, "dynr", "dynr_dl_dxw_sd0"),
    (800, "dynr", "dynr_dl_dxw_sd0"),
    (1023, "dynr", "dynr_dl_dxw_sd0"),
    (1024, "dynr", "dynr_dl_dxw_xrb_xfb_sd0"),
    (1152, "dynr", "dynr_dl_dxw_xrb_xfb_sd0"),
    (1153, "dynr", "dynr_dl_dxw_xrb_xfb_sd0"),
    (1280, "dynr", "dynr_dl_dxw_xrb_xfb_sd0"),
    (1407, "dynr", "dynr_dl_dxw_xrb_xfb_sd0"),
    (1408, "dynr", "dynr_dl_dxw_xrb_xfb_sd0"),
    (1536, "dynr", "dynr_dl_dxw_xrb_xfb_sd0"),
    (1537, "dynr", "dynr_dl_dxw_sd0"),
    (1600, "dynr", "dynr_dl_dxw_sd0"),
    (1601, "dynr", "dynr_dl"),
    (2048, "dynr", "dynr_dl"),
    (4096, "dynr", "dynr_dl"),
    (4097, "dynr", "dynr_dl"),
    (6144, "dynr", "dynr_dl"),
    (6145, "dynr", "dynr"),
)
# Boards and hidden sizes that read no dX-store cell at those token counts (other SM counts of sm_103a, no SM count,
# the other architectures' boards, the other hidden sizes of the GB300 board).
DX_STORE_OTHERS = (
    ("sm_103a", 148, 7168),
    ("sm_103a", 160, 7168),
    ("sm_103a", None, 7168),
    ("sm_100a", 152, 7168),
    ("sm_107a", 208, 7168),
    ("sm_107a", 212, 7168),
    ("sm_107a", 216, 7168),
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic_algorithms", (False, True))
def test_dx_store_cell_points_of_record(deterministic_algorithms: bool) -> None:
    """On GB300 (sm_103a with 152 SMs) at hidden 7168, with and without ``torch.use_deterministic_algorithms(True)``,
    at the token counts of :data:`DX_STORE_POINTS` (the dX-store cell's band edges 384 / 385, 544 / 545, 576 / 577 and
    1600 / 1601, the X-stage cell's band edges 384 / 385, 512 / 513, 1023 / 1024 and 1536 / 1537, the unit-end
    cell's band edges 384 / 385 and 512 / 513, the count-reset and slot-store-hint cells' band edges 256 / 257,
    512 / 513, 544 / 545 and 576 / 577, the slot-drop cell's band edges 512 / 513, 544 / 545, 576 / 577,
    1152 / 1153, 1407 / 1408 and 4096 / 4097, the former band edges 640 / 641 and 1023 / 1024 and the interior points
    448, 528, 800, 1280 and 2048): ``bwd_slab_atomic_program`` names the slot-drop copy of the warp-3 dX-store copy
    without the dX-store delay ``dynr_dl_dxw_sd0`` inside the ``"discard"`` bands 513 to 544, 577 to 1023 and 1537
    to 1600, the slot-drop copy of its per-box X-stage copy ``dynr_dl_dxw_xrb_xfb_sd0`` inside the ``"discard"``
    bands 1024 to 1152 and 1408 to 1536, that per-box copy ``dynr_dxw_xrb_xfb_sd0`` from 1153 to 1407, the slot-drop
    copy of the column slab ``dynr_dl`` from 1601 to 4096, the EVICT_NORMAL form of the per-box copy's
    ordered-unit-end and count-reset copy ``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` inside the band 385 to 512, the
    EVICT_NORMAL form of the late draw with the count reset ``dynr_en_late_srs`` from 257 to 384 and from 545 to 576
    and ``dynr`` outside them, the ``bwd_finish`` selection holds that one column-slab record and the fn split of
    :func:`_split_at` (``dep_srs`` beside an ``_srs`` column slab), and with the board's part-count, dX-store,
    X-stage, unit-end, count-reset, slot-store-hint, slot-drop and store-delay cells removed the rule names the
    point's program before those cells (``dynr`` / ``dynr_late`` inside the bands, by the draw cell).  At the same
    token counts every board and hidden size of :data:`DX_STORE_OTHERS` names the program it names with those eight
    cells removed, never a ``_dxw`` or ``_dl`` program, and an ``_srs`` program exactly inside a ``"split"`` span of
    its own count-reset cell (GB300 at 5120)."""
    flag = {"deterministic_algorithms": deterministic_algorithms}
    key = ("sm_103a", 152, 7168)
    assert key in DX_STORE_CELLS and key in X_STAGE_CELLS and key in STORE_DELAY_CELLS
    assert key in UNIT_END_CELLS and key in RESET_CELLS and key in SLOT_L2_CELLS and key in SLOT_DROP_CELLS
    others = {}
    for T, _before, _want in DX_STORE_POINTS:
        want = _program_at(T, 152, "sm_103a", 7168, deterministic_algorithms)
        assert nd.bwd_slab_atomic_program(T, 152, "sm_103a", 7168, **flag) == want, T
        names = nd.selected_modules("sm_103a", 7168, "bwd_finish", rows=T, sm_count=152, **flag)
        slabs = [n for n in names if nd.MODULES[n]["role"] == "bwd_slab"]
        assert slabs == [_record_of(want, 7168)], (T, names)
        splits = [n for n in names if nd.MODULES[n]["role"] == "fn_split_bwd"]
        assert splits == [_split_at(T, 152, "sm_103a", 7168, deterministic_algorithms)], (T, names)
        assert ("_srs" in splits[0]) == ("_srs" in want), (T, splits)
        for arch, sm, hidden in DX_STORE_OTHERS:
            got = nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag)
            if arch == "sm_107a" and not deterministic_algorithms:
                assert got.endswith("_red"), (arch, sm, hidden, T, got)
            else:
                assert "_dxw" not in got or (arch, sm, hidden) in DX_STORE_CELLS, (arch, sm, hidden, T, got)
                drop = _slot_drop_want((arch, sm, hidden), T) == "discard"
                assert ("_dl" in got) == drop, (arch, sm, hidden, T, got)
            split = _reset_want((arch, sm, hidden), T) == "split"
            assert ("_srs" in got) == split, (arch, sm, hidden, T, got)
            others[arch, sm, hidden, T] = got
    with pytest.MonkeyPatch.context() as patch:
        patch.delitem(nd.BWD_SLAB_FOLD_AT_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_FIRST_UNIT_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_DX_STORE_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_X_STAGE_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_UNIT_END_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_RESET_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_SLOT_L2_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_SLOT_DROP_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_STORE_DELAY_OVERRIDES, key)
        patch.delitem(nd.BWD_SLAB_PARTS_OVERRIDES, key)
        _clear_plans()
        try:
            for T, before, _want in DX_STORE_POINTS:
                assert nd.bwd_slab_atomic_program(T, 152, "sm_103a", 7168, **flag) == before, T
            for (arch, sm, hidden, T), got in others.items():
                assert nd.bwd_slab_atomic_program(T, sm, arch, hidden, **flag) == got, (arch, sm, hidden, T)
        finally:
            _clear_plans()


# A test table for the lookup of the board cells, which reads the cells of the exact key (arch, SM count, hidden
# size) alone: the cells of sm_107a with 212 SMs at 4096 differ from the tables at every token count of
# SLAB_PRECEDENCE_T, and the keys with None (no SM count; every hidden size) match no call.
SLAB_PRECEDENCE_ORDER = {
    ("sm_107a", 212, 4096): ((2048, "slab"), (None, "chunk")),
    ("sm_107a", None, 4096): ((None, "slab"),),
    ("sm_107a", 216, None): ((None, "slab"),),
    ("sm_100a", 212, 4096): ((None, "chunk"),),
}
SLAB_PRECEDENCE_LPT = {
    ("sm_107a", 212, 4096): ((2048, None), (None, (1.0, 0.99))),
    ("sm_107a", None, 4096): (1.0, 0.95),
    ("sm_107a", 216, None): (1.0, 0.95),
    ("sm_100a", 212, 4096): None,
}
SLAB_PRECEDENCE_T = (1, 2048, 2049, 65536)
# (arch, SM count, the key whose cells the calls read: None for the tables BWD_SLAB_ORDER / BWD_SLAB_LPT).
SLAB_PRECEDENCE = (
    ("sm_107a", 212, ("sm_107a", 212, 4096)),  # (arch, sm, hidden)
    ("sm_107a", 216, None),  # the tables, not (arch, 216, None): a key names its hidden size
    ("sm_107a", 208, None),  # the tables: no key names the board
    ("sm_107a", None, None),  # the tables, not (arch, None, 4096): a call without an SM count
    ("sm_100a", 212, ("sm_100a", 212, 4096)),  # (arch, sm, hidden) of another architecture
    ("sm_100a", 148, None),  # the tables
)  # fmt: skip


@pytest.mark.cpu_only
def test_slab_override_lookup(monkeypatch) -> None:
    """The lookup of the board cells under a test table (:data:`SLAB_PRECEDENCE_ORDER`, :data:`SLAB_PRECEDENCE_LPT`):
    a call with an SM count reads the cells of the exact key ``(arch, sm_count, hidden)``; every other call -- another
    SM count or architecture, no SM count -- reads ``BWD_SLAB_ORDER`` / ``BWD_SLAB_LPT``, and the keys with ``None``
    match nothing (:data:`SLAB_PRECEDENCE`).  ``bwd_slab_atomic_program`` and ``lpt_chunks`` pass the SM count:
    ``_os`` exactly where the order read is ``"slab"``, no geometry where the calibration read is ``None``, ``_en``
    in a ``"normal"`` band of the board's slot-store-hint cell (:func:`_slot_l2_cell`) and ``_dl`` in a ``"discard"``
    band of its slot-drop cell (:func:`_slot_drop_cell`) after a fold,
    ``_late_cf_w3`` after the fold in a ``"w3"`` band of the board's arrival cell (:func:`_arrival_cell`), else
    ``_late`` in a ``"late"`` band of its draw cell (:func:`_draw_cell`), then ``_cf`` in a ``"cta_end"`` band of its
    fold-at cell (:func:`_fold_at_cell`), then ``_fs`` in a ``"static"`` band of its first-unit cell
    (:func:`_first_unit_cell`), the fold ``dynr`` with ``_dxw`` in a ``"w3"`` band of its dX-store cell
    (:func:`_dx_store_cell`), then ``_xrb_xfb`` in a ``"box"`` band of its X-stage cell (:func:`_x_stage_cell`), then
    ``_ues`` in a ``"stg_first"`` band of its unit-end cell (:func:`_unit_end_cell`), a ``dynr`` / ``lpt`` grid fold
    with ``_srs`` in a ``"split"`` band of its count-reset cell (:func:`_reset_cell`), and a ``dynr`` fold last with
    ``_sd<ns>`` in a band of a delay of its store-delay cell (:func:`_store_delay_cell`).  An error
    names what it read (the cell's key, or the table, architecture and size), and ``sm_count`` is a keyword: as a
    fourth positional argument it is a ``TypeError``, never a value bound to another parameter."""
    monkeypatch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", SLAB_PRECEDENCE_ORDER)
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", SLAB_PRECEDENCE_LPT)
    on_212 = []
    for arch, sm, key in SLAB_PRECEDENCE:
        for T in SLAB_PRECEDENCE_T:
            what = (arch, sm, T)
            if key is None:
                order = _band_at(T, ORDER[HIDDEN][arch])
                calibration = _calibration_at(LPT_OF_RECORD[arch], T)
            else:
                order = _band_at(T, SLAB_PRECEDENCE_ORDER[key])
                calibration = _calibration_at(SLAB_PRECEDENCE_LPT[key], T)
            assert nd.bwd_slab_order(T, arch, HIDDEN, sm_count=sm) == order, what
            assert nd._lpt_calibration(T, arch, HIDDEN, sm_count=sm) == calibration, (
                what
            )
            if (arch, sm) == ("sm_107a", 212):
                on_212.append((order, calibration))
            if sm is None:
                continue
            geometry = nd.lpt_chunks(T, sm, arch)
            if calibration is None:
                assert geometry is None, what
            program = nd.bwd_slab_atomic_program(T, sm, arch)
            base = "lpt" if geometry else "dynr"
            red = _dfn_suffix(arch, base)
            w3 = base == "dynr" and not red and _band_at(T, _arrival_cell(arch, sm)) == "w3"
            late = base == "dynr" and not red and (w3 or _band_at(T, _draw_cell(arch, sm)) == "late")
            cf = late and (w3 or _band_at(T, _fold_at_cell(arch, sm)) == "cta_end")
            fs = cf and not w3 and _band_at(T, _first_unit_cell(arch, sm)) == "static"
            dxw = base == "dynr" and not red and not late and _band_at(T, _dx_store_cell(arch, sm)) == "w3"
            xbox = dxw and _band_at(T, _x_stage_cell(arch, sm)) == "box"
            ues = dxw and _band_at(T, _unit_end_cell(arch, sm)) == "stg_first"
            srs = not red and not cf and _band_at(T, _reset_cell(arch, sm)) == "split"
            en = not red and _band_at(T, _slot_l2_cell(arch, sm)) == "normal"
            dl = not red and _band_at(T, _slot_drop_cell(arch, sm)) == "discard"
            delay = _band_at(T, _store_delay_cell(arch, sm)) if base == "dynr" and not red else None
            assert program == _program_at(T, sm, arch, HIDDEN), what
    assert on_212 == [
        ("slab", None),
        ("slab", None),
        ("chunk", (1.0, 0.99)),
        ("chunk", (1.0, 0.99)),
    ]
    key = ("sm_107a", 212, 4096)
    monkeypatch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {key: ((2048, "slab"),)})
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {key: ((2048, (1.0, 0.99)),)})
    with pytest.raises(ValueError) as error:
        nd.bwd_slab_order(2049, "sm_107a", sm_count=212)
    assert str(error.value).startswith(
        f"BWD_SLAB_ORDER_OVERRIDES[{key!r}] leaves T = 2049 uncovered"
    ), error.value
    with pytest.raises(ValueError) as error:
        nd.lpt_chunks(2049, 212, "sm_107a")
    assert str(error.value).startswith(
        f"BWD_SLAB_LPT_OVERRIDES[{key!r}] leaves T = 2049 uncovered"
    ), error.value
    assert nd.bwd_slab_order(2049, "sm_107a", sm_count=216) == "chunk"
    monkeypatch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {key: ((None, "slabs"),)})
    with pytest.raises(ValueError) as error:
        nd.bwd_slab_order(1, "sm_107a", sm_count=212)
    assert str(error.value).startswith(
        f"BWD_SLAB_ORDER_OVERRIDES[{key!r}] names the unit order 'slabs'"
    ), error.value
    monkeypatch.setitem(nd.BWD_SLAB_ORDER[HIDDEN], "sm_107a", ((2048, "chunk"),))
    with pytest.raises(ValueError) as error:
        nd.bwd_slab_order(2049, "sm_107a", sm_count=216)
    assert str(error.value).startswith(
        "BWD_SLAB_ORDER of sm_107a at hidden 4096 leaves T = 2049 uncovered"
    ), error.value
    with pytest.raises(TypeError):
        nd.bwd_slab_order(2049, "sm_107a", HIDDEN, 212)
    with pytest.raises(TypeError):
        nd._lpt_calibration(2049, "sm_107a", HIDDEN, 212)


def _cell_changes(arch: str, sm: int, hidden: int, T: int) -> bool:
    """Whether the board cells of record change the column slab of the board ``(arch, sm)`` at ``hidden`` and ``T``:
    where the board's order cell names another order than the size's ``BWD_SLAB_ORDER`` -- on R200 with 212 SMs at
    4096 from 1877 tokens (its calibration cell differs from the table there alone), at 5120 and 7168 in the cells'
    ``"slab"`` bands, on GB300 at 7168 in the cell's ``"slab"`` bands in :data:`GB300_CELL_SPAN` -- or its two-size
    cell another calibration than the size's table: on B200 at 7168 in the cell's geometry band (4033 to 4096), on
    GB300 at 5120 in the cell's geometry bands (449 to 576).  The
    size's two-size table is the module's at call time: ask before a test writes a cell into it."""
    key = (arch, sm, hidden)
    order = key in ORDER_OVERRIDES and _band_at(T, ORDER_OVERRIDES[key]) != _band_at(
        T, ORDER[hidden][arch]
    )
    lpt = key in LPT_OVERRIDES and _calibration_at(LPT_OVERRIDES[key], T) != _calibration_at(
        _lpt_table(hidden)[arch], T
    )
    return order or lpt


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), sorted({*SLAB_BOARDS, *PDL_BOARDS}))
def test_slab_overrides_change_only_their_board(
    arch: str, sm: int, monkeypatch
) -> None:
    """The board cells of record change the column slab of their own board alone: on every board (the boards of
    record, GB200, B300 and R200 with 212 SMs), at every hidden size the architecture routes, at the token counts of
    record and of ``LPT_SWEEP`` and on both sides of every band edge of the cells and of the table band the GB300 cell
    runs into (:data:`OVERRIDE_EDGES`: 33792 / 33793 and 63091 / 63092 among them), ``bwd_slab_atomic_program``,
    ``slab_plan``, the ``bwd_finish`` selection and its column-slab launch's per-call PDL argument on every path equal
    their values with both tables of board cells emptied -- except on sm_107a with 212 SMs at hidden 4096 from 1877
    tokens and at 5120 and 7168 in the ``"slab"`` bands of its cells, and on sm_103a with 152 SMs at hidden 7168 in
    the ``"slab"`` bands of its cell up to 63091 and at hidden 5120 in the geometry bands of its two-size cell, and on
    sm_100a with 148 SMs at hidden 7168 in the geometry band of
    its two-size cell (:func:`_cell_changes`; the count-reset and slot-store-hint cells of a two-size cell's board and
    size, whose forms run with it, are emptied with it).  There the program is the ``_os`` copy of a form where the
    tables name a chunk-order form (``lpt`` with the band's geometry where they name ``dynr``, in the two-size cell's
    band; ``lpt_en_srs`` in a ``"split"`` band), the
    selection holds its record as its one column slab after the same token owner and fn split (its ``_srs`` copy
    beside an ``_srs`` column slab), and the PDL argument is
    unchanged.  On every board each value is also its value
    with the board's cells (where it has them) written into ``BWD_SLAB_ORDER`` / ``BWD_SLAB_LPT`` instead: a cell is
    the table entry of its board."""
    token_counts = sorted({*T_VALUES, *LPT_SWEEP, *OVERRIDE_EDGES})

    def column_slab() -> dict:
        found = {}
        for hidden in _arch_sizes(arch):
            for T in token_counts:
                names = nd.selected_modules(
                    arch, hidden, "bwd_finish", rows=T, sm_count=sm
                )
                slabs = [n for n in names if nd.MODULES[n]["role"] == "bwd_slab"]
                assert len(slabs) == 1, (hidden, T, names)
                found[hidden, T] = (
                    nd.bwd_slab_atomic_program(T, sm, arch, hidden),
                    nd.slab_plan(T, sm, arch, hidden),
                    names,
                    tuple(
                        nd.enable_pdl(slabs[0], T, arch, path, sm_count=sm)
                        for path in nd.PDL_PATHS
                    ),
                )
        return found

    shipped = column_slab()
    cell_changes = {key: _cell_changes(arch, sm, *key) for key in shipped}
    monkeypatch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
    # the count-reset and slot-store-hint cells of a two-size cell's board and size run their forms with it alone
    paired = {
        key: (nd.BWD_SLAB_RESET_OVERRIDES[key], nd.BWD_SLAB_SLOT_L2_OVERRIDES[key])
        for key in LPT_OVERRIDES
        if key in nd.BWD_SLAB_RESET_OVERRIDES
    }
    saved_draw = {}
    saved_fold = {}
    extra_tbls = (
        "BWD_SLAB_DRAW_OVERRIDES", "BWD_SLAB_FOLD_AT_OVERRIDES", "BWD_SLAB_FIRST_UNIT_OVERRIDES",
        "BWD_SLAB_DX_STORE_OVERRIDES", "BWD_SLAB_X_STAGE_OVERRIDES", "BWD_SLAB_UNIT_END_OVERRIDES",
        "BWD_SLAB_STORE_DELAY_OVERRIDES",
    )
    saved_extra = {}
    for key in paired:
        monkeypatch.delitem(nd.BWD_SLAB_RESET_OVERRIDES, key)
        monkeypatch.delitem(nd.BWD_SLAB_SLOT_L2_OVERRIDES, key)
        for tn in extra_tbls:
            tbl = getattr(nd, tn)
            if key in tbl:
                saved_extra[(tn, key)] = tbl[key]
                monkeypatch.delitem(tbl, key)
    tables = column_slab()
    for key, (reset, slot_l2) in paired.items():
        monkeypatch.setitem(nd.BWD_SLAB_RESET_OVERRIDES, key, reset)
        monkeypatch.setitem(nd.BWD_SLAB_SLOT_L2_OVERRIDES, key, slot_l2)
    for (tn, key), val in saved_extra.items():
        monkeypatch.setitem(getattr(nd, tn), key, val)
    own = [h for h in _arch_sizes(arch) if (arch, sm, h) in ORDER_OVERRIDES or (arch, sm, h) in LPT_OVERRIDES]
    for hidden in own:
        key = (arch, sm, hidden)
        if key in ORDER_OVERRIDES:
            monkeypatch.setitem(nd.BWD_SLAB_ORDER[hidden], arch, ORDER_OVERRIDES[key])
        if key in LPT_OVERRIDES:
            monkeypatch.setitem(_lpt_table(hidden), arch, LPT_OVERRIDES[key])
    cells = column_slab() if own else tables
    changed = set()
    for (hidden, T), (program, plan, names, pdl) in shipped.items():
        what = (hidden, T)
        assert shipped[hidden, T] == cells[hidden, T], what
        if (arch, sm, hidden) == ("sm_103a", 152, 5120) and not cell_changes[hidden, T]:
            continue
        if not cell_changes[hidden, T]:
            assert shipped[hidden, T] == tables[hidden, T], what
            continue
        table_program, _table_plan, table_names, table_pdl = tables[hidden, T]
        geometry = _lpt_cell_want((arch, sm, hidden), T)
        if geometry is not None:
            assert program in ("lpt", "lpt_en_srs") and table_program == "dynr", (what, program, table_program)
            assert tuple(plan[k] for k in LPT_HOST_KEYS) == geometry, (what, plan)
        else:
            assert program.removesuffix("_red").removesuffix("_dxw_xrb_xfb_sd0").endswith(
                "_os"
            ) and not table_program.removesuffix("_red").removesuffix("_dxw_xrb_xfb_sd0").endswith("_os"), (
                what,
                program,
                table_program,
            )
        srs = _srs_split(arch, hidden)
        assert (srs in names) == ("_srs" in program), (what, names)
        plain = [_atomic_split(arch, hidden) if name == srs else name for name in names[:-1]]
        assert plain == list(table_names[:-1]), (what, names, table_names)
        assert names[-1] == _record_of(program, hidden), (what, names)
        assert pdl == table_pdl, what
        changed.add((hidden, T))
    assert bool(changed) == bool(own), (own, changed)
    if (arch, sm) == ("sm_107a", 212):
        assert changed == (
            {(HIDDEN, T) for T in token_counts if T > 1876}
            | {
                (key[2], T)
                for key in (R200_CELL_5120, R200_CELL_7168)
                for T in token_counts
                if _band_at(T, ORDER_OVERRIDES[key]) == "slab"
            }
        ), changed
    if (arch, sm) == LPT_CELL[:2]:
        assert changed == {
            (LPT_CELL[2], T)
            for T in token_counts
            for lo, hi in LPT_CELL_SPANS[LPT_CELL]
            if lo <= T <= hi
        }, changed
    if (arch, sm) == GB300_CELL[:2]:
        (lo, hi), cell = GB300_CELL_SPAN, ORDER_OVERRIDES[GB300_CELL]
        assert changed == {
            (GB300_CELL[2], T)
            for T in token_counts
            if lo <= T <= hi and _band_at(T, cell) == "slab"
        } | {
            (LPT_CELL_5120[2], T)
            for T in token_counts
            for s_lo, s_hi in LPT_CELL_SPANS[LPT_CELL_5120]
            if s_lo <= T <= s_hi
        }, changed


def _route_plan_launches(
    monkeypatch,
    arch: str,
    hidden: int,
    sm: int,
    token_counts: tuple,
    deterministic_algorithms: bool = False,
    kind: str = "bwd_finish",
) -> dict:
    """The backward's launches in the route plans of a device of ``arch`` with ``sm`` SMs at ``hidden``, per token
    count of ``token_counts``: ``[(record, {logical name: bound scalar})]`` in launch order (the device's SM count,
    architecture and module loader replaced: nothing is built or launched; both plan caches emptied first, since
    they are keyed by the device index, not its SM count), for calls under
    ``torch.use_deterministic_algorithms(True)`` where ``deterministic_algorithms``, on the route kind ``kind``
    (``bwd_finish``, or the handoff backward ``bwd_finish_handoff``)."""
    path = "backward"
    values = (
        *pkg._CALL_VALUES[kind],
        *(name for name, _ in pkg._WORKSPACE_VALUES[kind]),
    )
    placeholders = tuple(f"<{name}>" for name in values)

    class _Module:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getattr__(self, entry: str) -> tuple[str, str]:
            return (self.name, entry)

    monkeypatch.setattr(nd, "device_arch", lambda _index: arch)
    monkeypatch.setattr(nd, "load", lambda name, _arch: _Module(name))
    monkeypatch.setattr(nd, "sm_count", lambda _index: sm)
    monkeypatch.setattr(pkg, "_PLANS", {})
    monkeypatch.setattr(pkg, "_FAST_ROUTES", {})
    found = {}
    for T in token_counts:
        route = pkg._fast_route(
            arch, kind, T, hidden, 0, path, deterministic_algorithms
        )
        launches = []
        for (name, _entry), arguments in route.launches:
            record = nd.MODULES[name]
            bound = {
                record["logical"][key]: value
                for (kind, key), value in zip(
                    record["arg_plan"],
                    arguments(placeholders + route.statics),
                    strict=True,
                )
                if kind == "parameter"
            }
            launches.append((name, bound))
        found[T] = launches
    return found


def _route_plan_slabs(
    monkeypatch,
    arch: str,
    hidden: int,
    sm: int,
    token_counts: tuple,
    deterministic_algorithms: bool = False,
    kind: str = "bwd_finish",
) -> dict:
    """The backward's column-slab launch in the route plans of :func:`_route_plan_launches` on the route kind
    ``kind``, per token count of ``token_counts``: ``(record, lpt)``.  Each plan holds one column-slab launch, the
    record ``bwd_slab_atomic_program`` names with the device's SM count at that kind; ``lpt`` is the ``lpt_*`` values
    an ``lpt`` / ``lpt_os`` / ``lpt_en_srs`` launch binds, those of ``slab_plan`` (``None`` for another record, which
    binds none of them)."""
    found = {}
    for T, launches in _route_plan_launches(
        monkeypatch, arch, hidden, sm, token_counts, deterministic_algorithms, kind
    ).items():
        what = (sm, T)
        slabs = [
            (name, bound)
            for name, bound in launches
            if nd.MODULES[name]["role"] == "bwd_slab"
        ]
        assert len(slabs) == 1, (what, [name for name, _ in launches])
        ((name, bound),) = slabs
        program = nd.bwd_slab_atomic_program(
            T, sm, arch, hidden, deterministic_algorithms=deterministic_algorithms, kind=kind
        )
        assert name == _record_of(program, hidden), (what, name, program)
        lpt = None
        if name in (_lpt(hidden), _lpt_os(hidden), _lpt_en_srs(hidden)):
            lpt = tuple(bound[key] for key in LPT_HOST_KEYS)
            plan = nd.slab_plan(T, sm, arch, hidden)
            assert lpt == tuple(plan[key] for key in LPT_HOST_KEYS), (what, lpt)
        else:
            assert not set(LPT_HOST_KEYS) & set(bound), (what, bound)
        found[T] = (name, lpt)
    return found


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), det.RULES_BOARDS)
def test_route_plan_binds_the_parameter_rows(monkeypatch, arch: str, sm: int) -> None:
    """The route plans (the count of record) bind the parameter rows the column slab folds to the rows the token
    owner of the plan writes: at every hidden size of the board's architecture, on both sides of every
    ``BWD_ROW_BANDS`` edge of the size and at 1, 2049 and 65536 tokens, the plan launches the token owner of the
    selection -- its group-row form ``_trows_dyn`` exactly where ``bwd_group_rows`` holds -- and the column slab
    binds ``prow`` 1 and ``param_rows`` = the group count ``ceil(T / 8)`` there, ``prow`` 0 and ``param_rows`` = the
    token owner's CTA count ``G6`` elsewhere (:func:`_fold_plan`).  A reduction form (sm_107a, whose token owner
    writes no group rows) binds no ``prow``: it reads the per-CTA rows alone, ``param_rows`` = ``G6``."""
    checked = set()
    for hidden in _arch_sizes(arch):
        edges = {
            t + side
            for above, at_most in nd._tab("BWD_ROW_BANDS", hidden)[arch]
            for t in (above, at_most)
            if t is not None
            for side in (0, 1)
        }
        token_counts = tuple(sorted(edges | {1, 2049, 65536}))
        launches = _route_plan_launches(monkeypatch, arch, hidden, sm, token_counts)
        for T, plan in launches.items():
            what = (hidden, T)
            group_rows = nd.bwd_group_rows(T, sm, arch, hidden)
            selection = nd.selected_modules(
                arch, hidden, "bwd_finish", rows=T, sm_count=sm
            )
            assert [name for name, _ in plan] == list(selection), (what, plan)
            (token,) = [n for n in selection if nd.MODULES[n]["role"] == "bwd_token"]
            stem = token.removesuffix(f"__h{hidden}")
            assert stem.endswith(GROUP_ROWS) == group_rows, (what, token)
            ((slab, bound),) = [
                (n, b) for n, b in plan if nd.MODULES[n]["role"] == "bwd_slab"
            ]
            want = _fold_plan(det.host_plan(T, sm, arch, hidden))
            if "prow" in nd.MODULES[slab]["logical"]:
                assert bound["prow"] == want["prow"] == int(group_rows), (what, bound)
            else:
                assert slab.startswith(RED) and not group_rows, (what, slab)
                assert want["prow"] == 0 and "prow" not in bound, (what, bound)
            assert bound["param_rows"] == want["param_rows"], (what, bound)
            assert bound["param_rows"] == (
                -(-T // det.TOKEN_GROUP)
                if group_rows
                else det.k6_grid(T, sm, hidden, arch)[0]
            ), (what, bound)
            checked.add(group_rows)
    assert checked == ({False, True} if arch in GROUP_ROW_ARCHES else {False}), checked


@pytest.mark.cpu_only
def test_route_plan_binds_the_board_cells(monkeypatch) -> None:
    """The route plans bind the column slab of the device's board: on sm_107a with 208, 212 and 216 SMs (the device's
    SM count, architecture and module loader replaced: nothing is built or launched; both plan caches emptied for
    every board and table state, since they are keyed by the device index, not its SM count), at 1876, 1877, 4096 and
    15566 tokens, the backward's one column-slab launch is the record ``bwd_slab_atomic_program`` names with the
    device's SM count, and no launch binds the ``lpt_*`` values (no table of record picks the two-size schedule).
    Against the plans with both tables of board cells emptied, only the 212-SM board's differ, and only from 1877
    tokens: ``dynr_os_red`` at 1877, 4096 and 15566 where the tables run ``dynr_red`` (sm_107a runs the reduction
    forms outside ``torch.use_deterministic_algorithms(True)``)."""
    arch, hidden = "sm_107a", HIDDEN
    boards, token_counts = (208, 212, 216), (1876, 1877, 4096, 15566)
    shipped = {
        sm: _route_plan_slabs(monkeypatch, arch, hidden, sm, token_counts)
        for sm in boards
    }
    monkeypatch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
    tables = {
        sm: _route_plan_slabs(monkeypatch, arch, hidden, sm, token_counts)
        for sm in boards
    }
    for sm in boards:
        if sm != 212:
            assert shipped[sm] == tables[sm], (sm, shipped[sm], tables[sm])
    assert shipped[212][1876] == tables[212][1876], shipped[212][1876]
    assert {T: tables[212][T] for T in token_counts[1:]} == {
        1877: (RED, None),
        4096: (RED, None),
        15566: (RED, None),
    }, tables[212]
    assert {T: shipped[212][T] for T in token_counts[1:]} == {
        1877: (RED_OS_DXW_XRB_XFB_SD0, None),
        4096: (RED_OS_DXW_XRB_XFB_SD0, None),
        15566: (RED_OS_DXW_XRB_XFB_SD0, None),
    }, shipped[212]


@pytest.mark.cpu_only
def test_route_plan_binds_the_gb300_cell(monkeypatch) -> None:
    """The route plans bind the GB300 order cell (:data:`GB300_CELL`) on its board alone: on sm_103a at hidden 7168
    with 148 SMs (B300, no cell) and 152 SMs (GB300; :func:`_route_plan_slabs`), at 33920 and 37952 tokens (in
    ``"slab"`` bands of the cell: chunk counts 19 and 27 at 152 SMs), 49152 (in a ``"chunk"`` band: 4) and 63092 (the
    tables' ``"slab"`` band), the backward's one column-slab launch is ``dynr__h7168`` or ``dynr_os__h7168`` (sm_103a
    routes no lpt record of the size).  Against the plans with both tables of board cells emptied only the 152-SM
    board's differ, at 33920 and 37952: ``dynr_os__h7168`` where the tables run ``dynr__h7168``; at 49152 both boards
    run ``dynr__h7168`` and at 63092 ``dynr_os__h7168``."""
    arch, sm, hidden = GB300_CELL
    boards, token_counts = (148, sm), (33920, 37952, 49152, 63092)
    assert [nd.k7_chunks(T, sm, hidden=hidden)[0] for T in token_counts[:3]] == [
        19,
        27,
        4,
    ]
    shipped = {
        board: _route_plan_slabs(monkeypatch, arch, hidden, board, token_counts)
        for board in boards
    }
    monkeypatch.setattr(nd, "BWD_SLAB_ORDER_OVERRIDES", {})
    monkeypatch.setattr(nd, "BWD_SLAB_LPT_OVERRIDES", {})
    tables = {
        board: _route_plan_slabs(monkeypatch, arch, hidden, board, token_counts)
        for board in boards
    }
    dynr, dynr_os = (_slab(hidden), None), (_slab_os(hidden), None)
    assert shipped[148] == tables[148] == tables[sm], (shipped[148], tables)
    assert tables[sm] == {33920: dynr, 37952: dynr, 49152: dynr, 63092: dynr_os}, (
        tables[sm]
    )
    assert shipped[sm] == {
        33920: dynr_os,
        37952: dynr_os,
        49152: dynr,
        63092: dynr_os,
    }, shipped[sm]


# ----------------------------------------------------------------------------------------------------------------
# The column slab's dfn form (BWD_SLAB_DFN): the reduction forms of sm_107a and the fold under PyTorch's deterministic
# algorithms


@pytest.mark.cpu_only
def test_slab_dfn_form_of_record(monkeypatch) -> None:
    """``BWD_SLAB_DFN`` is the table of record (:data:`DFN_FORM`: ``"red"`` on sm_107a, ``"fold"`` elsewhere),
    exported, one form per architecture.  The reduction records ship exactly for the architectures whose form is
    ``"red"``, and on their routes each one follows its fold record (``dynr`` / ``dynr_os`` of the size, on
    ``bwd_finish`` and ``bwd_finish_handoff``): every fold record of the column slab there has its reduction form
    right after it.  The table is read at call time: with sm_107a's form set to ``"fold"`` the ``bwd_finish``
    selections on R200 (208, 212 and 216 SMs) are those under ``torch.use_deterministic_algorithms(True)``, the fold
    records, and a form neither ``"fold"`` nor ``"red"`` names the fold (only ``"red"`` appends ``_red``)."""
    assert nd.BWD_SLAB_DFN == DFN_FORM
    assert "BWD_SLAB_DFN" in nd.__all__
    assert set(nd.BWD_SLAB_DFN) == set(det.ARCHES)
    assert set(nd.BWD_SLAB_DFN.values()) <= {"fold", "red"}
    red_arches = {arch for arch, form in DFN_FORM.items() if form == "red"}
    assert red_arches == {"sm_107a"}
    reds = {name for name in nd.MODULES if name.startswith(RED)}
    assert reds == {name for name in OWN if name.startswith(RED)} and len(reds) == 9
    for name in reds:
        assert set(nd.MODULES[name]["arches"]) == red_arches, name
    pairs = 0
    for arch, routes in nd.ROUTES.items():
        for key, route in routes.items():
            for i, name in enumerate(route):
                if name in (_red(_route_hidden(key)), _red_os(_route_hidden(key))):
                    assert arch in red_arches and i > 0, (arch, key, name)
                    assert route[i - 1] == name.replace(RED, SLAB, 1), (arch, key, name)
                    pairs += 1
                elif name in (_slab(_route_hidden(key)), _slab_os(_route_hidden(key))) and arch in red_arches:
                    assert route[i + 1] == name.replace(SLAB, RED, 1), (arch, key, name)
    # sm_107a: bwd_finish at 4096, 5120 and 7168 and bwd_finish_handoff at 5120, each (dynr, dynr_os)
    assert pairs == 8, pairs
    for form in ("fold", "fifo"):
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(nd.BWD_SLAB_DFN, "sm_107a", form)
            for sm in (208, 212, 216):
                for hidden in _arch_sizes("sm_107a"):
                    for T in (1, 1877, 2049, 16263, 65536):
                        got = nd.selected_modules(
                            "sm_107a", hidden, "bwd_finish", rows=T, sm_count=sm
                        )
                        assert got == nd.selected_modules(
                            "sm_107a",
                            hidden,
                            "bwd_finish",
                            rows=T,
                            sm_count=sm,
                            deterministic_algorithms=True,
                        ), (form, sm, hidden, T)
                        assert got[-1].startswith(SLAB), (form, sm, hidden, T, got)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), SLAB_BOARDS)
def test_deterministic_algorithms_select_the_fold(arch: str, sm: int) -> None:
    """The fallback of a call under ``torch.use_deterministic_algorithms(True)`` (``deterministic_algorithms``), on
    every board of record and R200 with 212 SMs, at every hidden size of the board's architecture, on the token counts
    of record and both sides of every unit-order and arrival band edge of the board: the column-slab rule names the
    fold program (``dynr`` / ``dynr_os`` and their copies, never ``_red``) and the ``bwd_finish`` /
    ``bwd_finish_handoff`` selection holds that fold record in place of the call's reduction form, every other record
    the same; without the flag the rule and the selection are those of record (:func:`_program_at` at the route kind:
    the warp-3 arrival copy on ``bwd_finish`` alone): the reduction form where the architecture's ``dfn`` form is
    ``"red"`` (sm_107a), the same fold record elsewhere.  Every other kind selects the same records either way; at a
    run-time Sinkhorn count the flag moves the column slab alone, and with ``accumulation="fp32x2"`` (hidden 4096)
    nothing (the two-word fold replaces both forms)."""
    edges = {
        t + side
        for hidden in _arch_sizes(arch)
        for t, _value in (*_order_cell(arch, sm, hidden), *_arrival_cell(arch, sm, hidden))
        if t is not None
        for side in (0, 1)
    }
    token_counts = sorted(set(T_VALUES) | edges)
    red = DFN_FORM[arch] == "red"
    changed = 0
    for hidden in _arch_sizes(arch):
        kinds = [*det.KINDS]
        if hidden in nd.handoff_hidden_sizes(arch):
            kinds += [*nd.HANDOFF_KINDS]
        for T in token_counts:
            what = (arch, sm, hidden, T)
            fold = nd.bwd_slab_atomic_program(
                T, sm, arch, hidden, deterministic_algorithms=True
            )
            default = nd.bwd_slab_atomic_program(T, sm, arch, hidden)
            assert fold == _program_at(T, sm, arch, hidden, True), what
            assert default == _program_at(T, sm, arch, hidden), what
            assert not fold.endswith("_red"), what
            assert (default.endswith("_red") if red else default == fold), what
            for iters in (det.SINKHORN_ITERS, RUN_TIME_ITERS[1]):
                for kind in kinds:
                    if iters != det.SINKHORN_ITERS and not kind.startswith(
                        "bwd_finish"
                    ):
                        continue
                    names = nd.selected_modules(
                        arch, hidden, kind, rows=T, sm_count=sm, sinkhorn_iters=iters
                    )
                    under = nd.selected_modules(
                        arch,
                        hidden,
                        kind,
                        rows=T,
                        sm_count=sm,
                        sinkhorn_iters=iters,
                        deterministic_algorithms=True,
                    )
                    slabs = [n for n in names if nd.MODULES[n]["role"] == "bwd_slab"]
                    if not kind.startswith("bwd_finish"):
                        assert names == under and not slabs, (what, kind)
                        continue
                    on_kind = [
                        nd.bwd_slab_atomic_program(
                            T, sm, arch, hidden, deterministic_algorithms=flag, kind=kind
                        )
                        for flag in (False, True)
                    ]
                    assert on_kind == [
                        _program_at(T, sm, arch, hidden, flag, kind) for flag in (False, True)
                    ], (what, kind)
                    assert slabs == [_record_of(on_kind[0], hidden)], (what, kind, names)
                    assert names[:-1] == under[:-1], (what, kind, iters)
                    assert under[-1] == _record_of(on_kind[1], hidden), (what, kind, under)
                    assert (names != under) == red, (what, kind, iters)
                    changed += names != under
            if hidden == HIDDEN:
                two = [
                    nd.selected_modules(
                        arch,
                        hidden,
                        "bwd_finish",
                        rows=T,
                        sm_count=sm,
                        accumulation="fp32x2",
                        deterministic_algorithms=flag,
                    )
                    for flag in (False, True)
                ]
                assert two[0] == two[1], (what, two)
                assert [n for n in two[0] if nd.MODULES[n]["role"] == "bwd_slab"] == [
                    nd.ACC_WORDS_PROGRAMS["bwd_slab"][arch]
                ], (what, two[0])
    assert (changed > 0) == red, changed


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "sm"), (*det.RULES_BOARDS, ("sm_107a", 212)))
def test_route_plans_key_on_the_deterministic_algorithms(
    monkeypatch, arch: str, sm: int
) -> None:
    """The route plans of the backward (the device's SM count, architecture and module loader replaced: nothing is
    built or launched) at every hidden size of the board's architecture, at 1, 1877, 2049, 16263 and
    :data:`R200_CELL_SLAB_BOTH` tokens (on R200 with 212 SMs a ``"slab"`` band of each of its cells): the plan
    of a call under ``torch.use_deterministic_algorithms(True)`` launches the fold record of the column slab, which
    binds ``prow`` (and the workspace's ``dfn_slot`` / ``slab_cnt``) to the rows the token owner writes
    (:func:`_fold_plan`: ``prow`` 1 and ``param_rows`` the group count inside ``BWD_ROW_BANDS``, else ``prow`` 0 and
    ``param_rows`` ``G6``; on sm_107a, which runs no group rows, ``prow`` 0); the plan without it launches the record of
    record (on sm_107a the reduction form, which binds neither), and every other launch binds the same values in both.
    The plans live side by side: ``_FAST_ROUTES`` and ``_PLANS`` hold one entry per flag, and asking again returns the
    cached plan of each flag."""
    token_counts = (1, 1877, 2049, 16263, R200_CELL_SLAB_BOTH)
    for hidden in _arch_sizes(arch):
        default = _route_plan_launches(monkeypatch, arch, hidden, sm, token_counts)
        under = _route_plan_launches(monkeypatch, arch, hidden, sm, token_counts, True)
        slabs = _route_plan_slabs(monkeypatch, arch, hidden, sm, token_counts, True)
        for T in token_counts:
            what = (hidden, T)
            assert default[T][:-1] == under[T][:-1], what
            (fold, bound) = under[T][-1]
            assert (fold, None) == slabs[T] and fold.startswith(SLAB), (what, fold)
            assert "prow" in bound and {"dfn_slot", "slab_cnt"} <= set(
                nd.MODULES[fold]["logical"].values()
            ), (what, bound)
            group_rows = nd.bwd_group_rows(T, sm, arch, hidden)
            want = _fold_plan(det.host_plan(T, sm, arch, hidden))
            assert bound["prow"] == want["prow"] == int(group_rows), (what, bound)
            assert bound["param_rows"] == want["param_rows"], (what, bound)
            if DFN_FORM[arch] == "red":
                # the token owner of sm_107a writes the per-CTA rows: the fold under the mode binds prow 0
                assert not group_rows and bound["prow"] == 0, (what, bound)
            (name, red_bound) = default[T][-1]
            if DFN_FORM[arch] == "red":
                assert name.startswith(RED), (what, name)
                assert "prow" not in red_bound and not {"dfn_slot", "slab_cnt"} & set(
                    nd.MODULES[name]["logical"].values()
                ), (what, red_bound)
                assert red_bound == {k: v for k, v in bound.items() if k != "prow"}, (
                    what
                )
            else:
                assert (name, red_bound) == (fold, bound), what
    # one cache entry per flag, side by side
    hidden, T, path = HIDDEN, 2049, "backward"
    monkeypatch.setattr(nd, "device_arch", lambda _index: arch)
    monkeypatch.setattr(nd, "load", lambda name, _arch: type("M", (), {"run": name})())
    monkeypatch.setattr(nd, "sm_count", lambda _index: sm)
    monkeypatch.setattr(pkg, "_PLANS", {})
    monkeypatch.setattr(pkg, "_FAST_ROUTES", {})
    routes = {
        flag: pkg._fast_route(arch, "bwd_finish", T, hidden, 0, path, flag)
        for flag in (False, True)
    }
    assert set(pkg._FAST_ROUTES) == {
        ("bwd_finish", hidden, T, 0, path, False),
        ("bwd_finish", hidden, T, 0, path, True),
    }
    assert sorted(key[-1] for key in pkg._PLANS) == [False, True], list(pkg._PLANS)
    for flag, route in routes.items():
        assert pkg._fast_route(arch, "bwd_finish", T, hidden, 0, path, flag) is route
        launched = [run for run, _arguments in route.launches]
        want = nd.selected_modules(
            arch,
            hidden,
            "bwd_finish",
            rows=T,
            sm_count=sm,
            deterministic_algorithms=flag,
        )
        assert launched == list(want), (flag, launched)
    assert pkg._fast_route(arch, "bwd_finish", T, hidden, 0, path) is routes[False]


@pytest.mark.cpu_only
def test_exported_hidden_sizes_per_architecture() -> None:
    """The (architecture, hidden size) pairs this package exports, on which the tests of this module compare it with
    the deterministic records and routes: 4096, 5120 and 7168 on every architecture.  The deterministic package
    exports each of them."""
    assert ND_HIDDEN_SIZES == {
        "sm_100a": (4096, 5120, 7168),
        "sm_103a": (4096, 5120, 7168),
        "sm_107a": (4096, 5120, 7168),
    }
    for arch in det.ARCHES:
        assert tuple(nd.supported_hidden_sizes(arch)) == ND_HIDDEN_SIZES[arch], arch
        assert set(ND_HIDDEN_SIZES[arch]) <= set(det.supported_hidden_sizes(arch)), arch


@pytest.mark.cpu_only
def test_route_glue_and_supported_hidden_sizes() -> None:
    """The hidden sizes of each architecture are this package's (``ND_HIDDEN_SIZES``): 4096, 5120 and 7168 on
    every architecture, none on another architecture; a route applies exactly where the deterministic one does at
    those sizes; a size
    or architecture without a route is a ``ValueError`` of the selection, and a size the package does
    not list one of the column slab's rules (``lpt_chunks``, ``bwd_slab_order``, ``bwd_slab_atomic_program``,
    ``slab_plan``; as in ``host_plan``)."""
    for arch in det.ARCHES:
        sizes = nd.supported_hidden_sizes(arch)
        assert sizes == _arch_sizes(arch), arch
        assert sizes == (HIDDEN_SIZES if arch in NEW_HIDDEN_ARCHES else (HIDDEN,)), arch
        # the sizes the architecture does not route
        for hidden in (2048, 6144, *(h for h in HIDDEN_SIZES if h not in sizes)):
            with pytest.raises(ValueError):
                nd.selected_modules(arch, hidden, "bwd_finish", rows=129, sm_count=148)
        for bad in (2048, 6144):
            with pytest.raises(ValueError, match="hidden"):
                nd.lpt_chunks(129, 148, arch, hidden=bad)
            with pytest.raises(ValueError, match="hidden"):
                nd.bwd_slab_order(129, arch, bad)
            with pytest.raises(ValueError, match="hidden"):
                nd.bwd_slab_atomic_program(129, 148, arch, bad)
            with pytest.raises(ValueError, match="hidden"):
                nd.slab_plan(129, 148, arch, bad)
    assert nd.supported_hidden_sizes("sm_90a") == ()
    for kind in det.KINDS:
        for hidden in HIDDEN_SIZES:
            assert nd.route_key(hidden, kind) == det.route_key(hidden, kind)
        for capability in ((10, 0), (10, 3), (10, 7)):
            arch = nd.arch_for_capability(capability)
            for hidden in (2048, 6144, *HIDDEN_SIZES):
                applies = nd.route_applies(
                    device_capability=capability, hidden=hidden, kind=kind
                )
                det_applies = det.route_applies(
                    device_capability=capability, hidden=hidden, kind=kind
                )
                assert applies == (det_applies and hidden in _arch_sizes(arch)), (
                    capability,
                    hidden,
                    kind,
                )
                assert applies == (hidden in _arch_sizes(arch)), (capability, hidden)
        for capability in ((9, 0), (12, 0), (10, 1)):
            for hidden in HIDDEN_SIZES:
                assert not nd.route_applies(
                    device_capability=capability, hidden=hidden, kind=kind
                )
    with pytest.raises(ValueError):
        nd.route_key(HIDDEN, "bwd_reduce")
    with pytest.raises(ValueError):
        nd.selected_modules("sm_90a", HIDDEN, "bwd_finish", rows=129, sm_count=148)
    assert pkg.cake_mhc_nondet_train_route_modules is nd.route_modules
    assert pkg.cake_mhc_nondet_train_route_key is nd.route_key
    assert not hasattr(pkg, "route_key") and not hasattr(pkg, "route_modules")


@pytest.mark.cpu_only
def test_library_names_and_record_scalars() -> None:
    """``library_name`` is ``<library>_<arch>`` on the record's architectures and a ``RuntimeError`` elsewhere;
    ``RECORD_SCALARS`` is the deterministic table of every hidden size renamed without the backward fn splits and the
    checkpoint carry's records, ``CARRY_ROLES`` (the forward fn split of each size ``want_t = 0``; the atomic fn
    splits take no ``want_t``)."""
    for name, record in nd.MODULES.items():
        for arch in det.ARCHES:
            if arch in record["arches"]:
                assert nd.library_name(name, arch) == f"{record['library']}_{arch}"
            else:
                with pytest.raises(RuntimeError, match=f"not delivered for {arch}"):
                    nd.library_name(name, arch)
    assert {
        _renamed(name): scalars
        for name, scalars in DET_RECORD_SCALARS.items()
        if _det_role(name) not in ("fn_split_bwd", *CARRY_ROLES)
    } == nd.RECORD_SCALARS
    assert {
        ND_PREFIX + "fn_split" + _suffix(hidden): {"want_t": 0}
        for hidden in HIDDEN_SIZES
    } == nd.RECORD_SCALARS


# ----------------------------------------------------------------------------------------------------------------
# The package is standalone


def _imports(path: Path) -> list[tuple[ast.AST, bool]]:
    """Every import statement of ``path`` with whether it sits inside a function body."""
    tree = ast.parse(path.read_text(), filename=str(path))
    found: list[tuple[ast.AST, bool]] = []

    def visit(node: ast.AST, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                found.append((child, in_function))
            visit(
                child,
                in_function
                or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)),
            )

    visit(tree, False)
    return found


@pytest.mark.cpu_only
def test_package_imports_nothing_from_other_packages() -> None:
    """No source file of the package imports from a parent package (``from ..``) or another ``cake_pplx``
    module; a relative import names a module of the package itself; nothing imports by string.  The
    shared loader ``cake_build.py`` and the JIT shim ``_cake_pplx_jit.py`` are byte-identical to the deterministic
    package's; the loader's JIT fallback imports the package's own shim inside a function when no prebuilt library
    exists."""
    sources = sorted(PACKAGE_DIR.glob("*.py"))
    assert {p.name for p in sources} == {
        "__init__.py",
        "cake_jit.py",
        "cake_build.py",
        "_cake_pplx_jit.py",
    }
    for name in ("cake_build.py", "_cake_pplx_jit.py"):
        assert (PACKAGE_DIR / name).read_bytes() == (
            Path(det_build.__file__).parent / name
        ).read_bytes(), name
    jit_fallback = []
    for path in sources:
        text = path.read_text()
        assert "import_module(" not in text and "__import__(" not in text, path.name
        for node, in_function in _imports(path):
            if isinstance(node, ast.ImportFrom) and node.level:
                assert node.level == 1, (path.name, node.lineno, node.level)
                target = node.module.split(".")[0] if node.module else None
                names = [target] if target else [alias.name for alias in node.names]
                for name in names:
                    assert (PACKAGE_DIR / f"{name}.py").is_file(), (path.name, name)
                if target == "_cake_pplx_jit":
                    assert path.name == "cake_build.py" and in_function, (
                        path.name,
                        node.lineno,
                    )
                    jit_fallback.append(target)
                continue
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom)
                else [alias.name for alias in node.names]
            )
            for module in modules:
                top = module.split(".")[0]
                assert top != "cake_pplx", (
                    path.name,
                    node.lineno,
                    module,
                )
    assert jit_fallback, "the cake_build JIT fallback import was not found"


_VENDORED_CHILD = r"""
import importlib, json, sys

sys.path.insert(0, sys.argv[1])
import torch

package = importlib.import_module(sys.argv[2])
jit = importlib.import_module(sys.argv[2] + ".cake_jit")
importlib.import_module(sys.argv[2] + ".cake_build")
out = {
    "supported_cpu": package.is_cake_mhc_nondet_train_supported(torch.device("cpu")),
    "selection": {
        f"{arch}/{sm}/{hidden}": list(jit.selected_modules(arch, hidden, "bwd_finish", rows=4096, sm_count=sm))
        for arch, sm in jit.RULES_BOARDS
        for hidden in jit.supported_hidden_sizes(arch)
    },
    "bwd_bytes": jit.workspace_bytes("bwd", 4096, 148, "sm_100a"),
}
try:
    package.cake_mhc_nondet_train_backward_finish(*([None] * 9), deterministic=False)
except TypeError as error:
    out["refusal"] = str(error)
print(json.dumps(out))
"""


@pytest.mark.cpu_only
def test_vendored_copy_imports(tmp_path: Path) -> None:
    """The package directory copied under another top-level name (the vendored gate's first step, without its
    sources) imports, plans its routes (every hidden size of every board) and refuses a ``deterministic`` keyword
    (the interpreter's ``TypeError``)."""
    neutral = "vendored_cake_mhc_nondet_train"
    shutil.copytree(
        PACKAGE_DIR,
        tmp_path / neutral,
        ignore=shutil.ignore_patterns("aot", "__pycache__", "csrc", "build.json"),
    )
    run = subprocess.run(
        [sys.executable, "-c", _VENDORED_CHILD, str(tmp_path), neutral],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    tail = "\n".join((run.stdout + run.stderr).strip().splitlines()[-8:])
    assert run.returncode == 0, tail
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["supported_cpu"] is False
    boards = [
        (arch, sm, hidden)
        for arch, sm in det.RULES_BOARDS
        for hidden in _arch_sizes(arch)
    ]
    assert set(out["selection"]) == {f"{a}/{s}/{h}" for a, s, h in boards}
    for arch, sm, hidden in boards:
        assert out["selection"][f"{arch}/{sm}/{hidden}"] == list(
            nd.selected_modules(arch, hidden, "bwd_finish", rows=4096, sm_count=sm)
        ), (arch, sm, hidden)
    assert out["bwd_bytes"] == nd.workspace_bytes("bwd", 4096, 148, "sm_100a")
    assert _NO_MODE_KEYWORD in out["refusal"], out["refusal"]


# ----------------------------------------------------------------------------------------------------------------
# The mode policy (no device: a keyword the entry points do not take is refused before any operand, device or route
# check; the top-level module is read as source)


@pytest.mark.cpu_only
def test_exports() -> None:
    """Every exported name exists and, but the ALL_CAPS constants, carries the mode token ``nondet`` (``Nondet`` in a
    class name) and no ``det`` token; no head entry point; the former generic route helpers are gone."""
    for name in pkg.__all__:
        assert hasattr(pkg, name), name
        assert "head" not in name.lower(), name
        if not name.isupper():
            assert _mode_tokens(name) == {"nondet"}, name
    assert set(ENTRIES) | set(HELPERS) <= set(pkg.__all__)
    assert {"CakeMHCNondetPrepareFunction", "CakeMHCNondetFinishFunction"} <= set(
        pkg.__all__
    )
    assert not {"route_key", "route_modules"} & set(pkg.__all__)
    assert pkg.SUPPORTED_COMPUTE_CAPABILITIES == ((10, 0), (10, 3), (10, 7))
    assert pkg.__name__ == PACKAGE_NAME


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    """The module-level functions of ``path`` by name."""
    tree = ast.parse(path.read_text(), filename=str(path))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _body(function: ast.FunctionDef) -> list[ast.stmt]:
    """The statements of ``function`` after its docstring."""
    first = function.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
        if isinstance(first.value.value, str):
            return function.body[1:]
    return function.body


def _expression(source: str) -> str:
    """``ast.dump`` of the expression ``source`` (no positions), to compare a statement's expression with."""
    return ast.dump(ast.parse(source, mode="eval").body)


@pytest.mark.cpu_only
def test_no_public_callable_takes_a_deterministic_keyword() -> None:
    """No public callable of the package has a ``deterministic`` parameter (the mode is the package: its names carry
    ``nondet``), the ``forward`` / ``backward`` of its autograd ``Function`` classes included, and the former mode
    check ``_require_nondeterministic`` is gone."""
    checked = []
    for name in pkg.__all__:
        obj = getattr(pkg, name)
        if inspect.isclass(obj):
            functions = {
                f"{name}.forward": obj.forward,
                f"{name}.backward": obj.backward,
            }
        elif callable(obj):
            functions = {name: obj}
        else:
            continue
        for label, function in functions.items():
            assert "deterministic" not in inspect.signature(function).parameters, label
            checked.append(label)
    assert {*ENTRIES, *HELPERS, "CakeMHCNondetPrepareFunction.forward"} <= set(checked)
    assert not hasattr(pkg, "_require_nondeterministic")
    assert "_require_nondeterministic" not in Path(pkg.__file__).read_text()


@pytest.mark.cpu_only
def test_facade_forwards_every_entry_point_to_the_package() -> None:
    """The top-level module ``cake_pplx.cake_mhc_nondet_train`` (read as source, not imported) defines its entry
    points and the private ``_pkg`` / ``__getattr__`` / ``__dir__`` only, each entry point with this package's
    parameters (names, kinds and defaults; the ``hidden`` default is the module's ``_HIDDEN``, this package's
    ``cake_jit.HIDDEN``).  Each body forwards to this package's function of the same name, read off ``_pkg()``, with
    every argument unchanged.  The package is imported only inside a function (no module-level import of
    ``cake_pplx._backends``), no import names the deterministic package, and every name the module resolves on
    first access (``_LAZY``) is an exported name of this package."""
    path = REPO / FACADE
    if not path.is_file():
        pytest.skip(f"{FACADE} is not beside this test (installed package)")
    backend_imports = []
    for node, in_function in _imports(path):
        names = [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
        assert not [n for n in names if "cake_mhc_det_train" in n], (node.lineno, names)
        # The dotted path of each imported object: ``_backends`` as a path component, not as a substring of a
        # name (``from ._cake_pplx_api_mhc import cake_api`` imports nothing of the package).
        if isinstance(node, ast.ImportFrom):
            paths = [f"{node.module or ''}.{alias.name}" for alias in node.names]
        else:
            paths = [alias.name for alias in node.names]
        if [p for p in paths if "_backends" in p.split(".")]:
            assert in_function, (node.lineno, paths)
            backend_imports.append(paths)
    assert backend_imports == [["_backends.cake_mhc_nondet_train"]], backend_imports
    tree = ast.parse(path.read_text(), filename=str(path))
    constants = {
        target.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in ("_HIDDEN", "_LAZY")
    }
    assert constants["_HIDDEN"] == nd.HIDDEN
    assert set(constants["_LAZY"]) <= set(pkg.__all__), constants["_LAZY"]
    functions = _functions(path)
    want = {*FACADE_ENTRIES, "_pkg", "__getattr__", "__dir__"}
    assert set(functions) == want, sorted(set(functions) ^ want)

    def default(node):
        if node is None:
            return inspect.Parameter.empty
        if isinstance(node, ast.Name):
            return constants[node.id]
        return ast.literal_eval(node)

    for name in FACADE_ENTRIES:
        args = functions[name].args
        assert not (args.posonlyargs or args.vararg or args.kwarg), name
        positional_defaults = [None] * (len(args.args) - len(args.defaults))
        parameters = [
            (arg.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, default(node))
            for arg, node in zip(
                args.args, positional_defaults + list(args.defaults), strict=True
            )
        ] + [
            (arg.arg, inspect.Parameter.KEYWORD_ONLY, default(node))
            for arg, node in zip(args.kwonlyargs, args.kw_defaults, strict=True)
        ]
        expected = _shape(inspect.signature(getattr(pkg, name)).parameters.values())
        forwarded = [parameter[0] for parameter in expected]
        body = _body(functions[name])
        assert len(body) == 1, name
        assert parameters == expected, name
        returned = body[-1]
        assert isinstance(returned, ast.Return), name
        call = returned.value
        assert isinstance(call, ast.Call), name
        assert ast.dump(call.func) == _expression(f"_pkg().{name}"), name
        assert all(isinstance(arg, ast.Name) for arg in call.args), name
        for keyword in call.keywords:
            assert isinstance(keyword.value, ast.Name), (name, keyword.arg)
            assert keyword.value.id == keyword.arg, (name, keyword.arg)
        passed = [arg.id for arg in call.args]
        assert passed == forwarded[: len(passed)], name
        passed += [keyword.arg for keyword in call.keywords]
        assert sorted(passed) == sorted(forwarded), name


def _cpu_calls(**keywords) -> dict:
    """One call per entry point on CPU operands of 8 tokens, each with ``keywords`` added."""
    T, cpu = 8, torch.device("cpu")
    X = torch.zeros(T, 4, 4096, dtype=torch.bfloat16)
    fn = torch.zeros(24, 16384)
    scale, base = torch.ones(3), torch.zeros(24)
    B, dU = (
        torch.zeros(T, 4096, dtype=torch.bfloat16),
        torch.zeros(T, 4096, dtype=torch.bfloat16),
    )
    stats, gstats = torch.zeros(T, 64), torch.zeros(T, 32)
    pre = torch.zeros(T, 4)
    return {
        "cake_mhc_nondet_train_forward_prepare": lambda: pkg.cake_mhc_nondet_train_forward_prepare(X, fn, scale, base, **keywords),
        "cake_mhc_nondet_train_forward_stats": lambda: pkg.cake_mhc_nondet_train_forward_stats(X, fn, scale, base, **keywords),
        "cake_mhc_nondet_train_forward_finish": lambda: pkg.cake_mhc_nondet_train_forward_finish(X, B, stats, **keywords),
        "cake_mhc_nondet_train_backward_prepare": lambda: pkg.cake_mhc_nondet_train_backward_prepare(X, B, X, stats, **keywords),
        "cake_mhc_nondet_train_backward_finish": lambda: pkg.cake_mhc_nondet_train_backward_finish(
            X, X, dU, B, fn, scale, base, stats, gstats, **keywords
        ),
        "cake_mhc_nondet_train_prepare": lambda: pkg.cake_mhc_nondet_train_prepare(X, fn, scale, base, **keywords),
        "cake_mhc_nondet_train_finish": lambda: pkg.cake_mhc_nondet_train_finish(X, B, object(), **keywords),
        "cake_mhc_nondet_train_forward_workspace_bytes": lambda: pkg.cake_mhc_nondet_train_forward_workspace_bytes(T, cpu, **keywords),
        "cake_mhc_nondet_train_backward_workspace_bytes": lambda: pkg.cake_mhc_nondet_train_backward_workspace_bytes(T, cpu, **keywords),
        "cake_mhc_nondet_train_forward_workspace": lambda: pkg.cake_mhc_nondet_train_forward_workspace(T, cpu, **keywords),
        "cake_mhc_nondet_train_backward_workspace": lambda: pkg.cake_mhc_nondet_train_backward_workspace(T, cpu, **keywords),
        "cake_mhc_nondet_train_handoff_forward_prepare": lambda: pkg.cake_mhc_nondet_train_handoff_forward_prepare(
            X, pre, fn, scale, base, **keywords
        ),
        "cake_mhc_nondet_train_handoff_backward_finish": lambda: pkg.cake_mhc_nondet_train_handoff_backward_finish(
            X, X, dU, pre, pre, B, fn, scale, base, stats, gstats, **keywords
        ),
        "cake_mhc_nondet_train_handoff_prepare": lambda: pkg.cake_mhc_nondet_train_handoff_prepare(
            X, pre, fn, scale, base, **keywords
        ),
        "cake_mhc_nondet_train_collapse_forward": lambda: pkg.cake_mhc_nondet_train_collapse_forward(
            X, pre, **keywords
        ),
        "cake_mhc_nondet_train_collapse_backward": lambda: pkg.cake_mhc_nondet_train_collapse_backward(
            X, pre, dU, **keywords
        ),
        "cake_mhc_nondet_train_collapse": lambda: pkg.cake_mhc_nondet_train_collapse(X, pre, **keywords),
    }  # fmt: skip


@pytest.mark.cpu_only
@pytest.mark.parametrize("value", (False, True, None), ids=repr)
def test_entry_points_refuse_a_deterministic_keyword_first(value) -> None:
    """A ``deterministic`` keyword, whatever its value, is the interpreter's ``TypeError`` (an unexpected keyword
    argument) on every entry point and helper, before any operand, device, handle or route check -- also with
    PyTorch's deterministic algorithms on, with no alert (warnings are errors)."""
    calls = _cpu_calls(deterministic=value)
    assert set(calls) == set(ENTRIES)
    calls.update(
        is_cake_mhc_nondet_train_supported=lambda: (
            pkg.is_cake_mhc_nondet_train_supported(
                torch.device("cpu"), deterministic=value
            )
        ),
        is_cake_mhc_nondet_train_handoff_supported=lambda: (
            pkg.is_cake_mhc_nondet_train_handoff_supported(torch.device("cpu"), deterministic=value)
        ),
        cake_mhc_nondet_train_reset_workspace=lambda: (
            pkg.cake_mhc_nondet_train_reset_workspace(None, deterministic=value)
        ),
    )
    for torch_mode in ((False, False), (True, False), (True, True)):
        with (
            _torch_deterministic(torch_mode[0], warn_only=torch_mode[1]),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error")
            for call in calls.values():
                with pytest.raises(TypeError, match=_NO_MODE_KEYWORD):
                    call()


@pytest.mark.cpu_only
def test_every_entry_point_has_a_deterministic_counterpart() -> None:
    """The two modes share their verbs: every entry point of this package (``is_..._supported`` included) has the
    deterministic package's entry point of the same verb (``cake_mhc_det_train_<verb>``) with the same parameters."""
    det_package = cake_package("cake.cake_mhc_det_train")
    for entry in FACADE_ENTRIES:
        det_entry = entry.replace(NONDET_API, DET_API, 1)
        assert det_entry != entry and det_entry in det_package.__all__, entry
        assert _shape(
            inspect.signature(getattr(pkg, entry)).parameters.values()
        ) == _shape(
            inspect.signature(getattr(det_package, det_entry)).parameters.values()
        ), entry


def _called_names(path: Path) -> list[tuple[int, str]]:
    """``(line, name)`` of every call in ``path``: the called function's name, or the attribute of a called method."""
    tree = ast.parse(path.read_text(), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                found.append((node.lineno, func.id))
            elif isinstance(func, ast.Attribute):
                found.append((node.lineno, func.attr))
    return found


@pytest.mark.cpu_only
def test_no_call_raises_the_determinism_alert() -> None:
    """Nothing alerts under PyTorch's deterministic algorithms: no source file of the package (nor the top-level module, where it is beside this test) calls an
    alert (a function or method whose name holds ``alert``, as PyTorch's ``_alert_not_deterministic`` and a package
    helper around it would).  The mode is read in one place: ``_deterministic_mode`` of the package's ``__init__.py``
    calls ``are_deterministic_algorithms_enabled`` (never ``is_deterministic_algorithms_warn_only_enabled``: the
    fallback is the same in both modes), and only ``_backward_finish`` and ``_handoff_backward_finish`` call it, once
    on their fast path and once on their full path (one read per call), to run the column slab's fold under the mode
    (``cake_jit.BWD_SLAB_DFN``)."""
    paths = sorted(PACKAGE_DIR.glob("*.py"))
    assert PACKAGE_DIR / "__init__.py" in paths
    if (REPO / FACADE).is_file():
        paths.append(REPO / FACADE)
    reads = (
        "are_deterministic_algorithms_enabled",
        "is_deterministic_algorithms_warn_only_enabled",
    )
    found = []
    for path in paths:
        calls = _called_names(path)
        assert not [(line, name) for line, name in calls if "alert" in name.lower()], (
            path
        )
        found += [(path.name, line, name) for line, name in calls if name in reads]
    functions = _functions(PACKAGE_DIR / "__init__.py")
    mode = functions["_deterministic_mode"]
    assert [(file, name) for file, _line, name in found] == [
        ("__init__.py", "are_deterministic_algorithms_enabled")
    ], found
    assert mode.lineno <= found[0][1] <= mode.end_lineno, (found, mode.lineno)
    callers = {
        name: sum(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_deterministic_mode"
            for node in ast.walk(function)
        )
        for name, function in functions.items()
    }
    assert {name: n for name, n in callers.items() if n} == {
        "_backward_finish": 2,
        "_handoff_backward_finish": 2,
    }, callers


@pytest.mark.cpu_only
def test_no_entry_alerts_under_deterministic_algorithms(monkeypatch) -> None:
    """Under PyTorch's deterministic algorithms (strict and ``warn_only=True``, warnings are errors) every entry
    point, ``backward_finish`` included, refuses the CPU operands here with its operand error, no alert, and
    launches nothing (the GPU suite checks that every entry point runs and judges its outputs with the mode on);
    ``cake_mhc_nondet_train_finish`` refuses the handle its prepare did not make with a ``TypeError`` that names the
    deterministic finish."""
    launched = []
    monkeypatch.setattr(pkg, "_launch_route", lambda *a, **k: launched.append(a))
    monkeypatch.setattr(pkg, "_run_route", lambda *a, **k: launched.append(a))
    calls = _cpu_calls()
    assert "cake_mhc_nondet_train_backward_finish" in calls
    for warn_only in (False, True):
        with _torch_deterministic(True, warn_only=warn_only), warnings.catch_warnings():
            warnings.simplefilter("error")
            for name, call in calls.items():
                with pytest.raises((ValueError, TypeError)) as info:
                    call()
                assert _ALERT not in str(info.value), (name, warn_only)
                if name == "cake_mhc_nondet_train_finish":
                    assert info.type is TypeError, warn_only
                    assert str(info.value) == _HANDLE_REFUSAL, warn_only
    assert launched == []


# ----------------------------------------------------------------------------------------------------------------
# Wiring and the build manifest


@pytest.mark.cpu_only
def test_package_wiring() -> None:
    """The test-helper key, the ``cake_pplx._backends`` namespace (PEP 420: no ``__init__.py``), the package data
    and the ignored ``aot/`` directory; no key or module is left at the former paths
    (``cake_pplx._backends.cake_mhc_train_backend`` and its ``cake_mhc_train`` module, the earlier
    ``cake_mhc_train_backend``)."""
    assert PACKAGES[KEY] == PACKAGE_NAME == pkg.__name__
    for former in FORMER_PACKAGES:
        assert former not in PACKAGES.values(), former
    assert not {"cake_mhc_train", "cake.cake_mhc_train"} & set(PACKAGES)
    for level in ("cake_pplx", "cake_pplx/_backends"):
        assert not (REPO / level / "__init__.py").exists(), level
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        tomllib = pytest.importorskip("tomli")
    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    # the distribution ships every package's build.json and csrc/ tree
    package_data = data["tool"]["setuptools"]["package-data"]["*"]
    assert "build.json" in package_data and "csrc/**/*" in package_data, package_data
    assert "aot/" in (PACKAGE_DIR / ".gitignore").read_text().split()
    assert list((PACKAGE_DIR / "csrc").rglob("*.cu")), PACKAGE_DIR
    assert not list(
        (REPO / "cake_pplx/_backends/cake_mhc_train_backend/csrc").glob("*")
    )
    for former in FORMER_PACKAGES:
        directory = REPO.joinpath(*former.split("."))
        assert not list(directory.glob("*.py")), former
    assert not (REPO / "cake_pplx/_backends/cake_mhc_train.py").exists()


# The token-owner programs whose sm_107a binding ships as that architecture's own unit
# (csrc/<library>_sm_107a_binding.cu): at hidden 7168 sm_107a launches them in its oversized shared-memory mode (two
# CTAs per SM), unlike the program's sm_100a / sm_103a binding.
OWN_BINDING_UNITS = {("cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168", "sm_107a")}


def _binding_source(library: str, arch: str) -> str:
    """The binding unit of ``library`` on ``arch``: the architecture's own unit where it ships one
    (:data:`OWN_BINDING_UNITS`), else the program's ``csrc/<library>_binding.cu``."""
    if (library, arch) in OWN_BINDING_UNITS:
        return f"csrc/{library}_{arch}_binding.cu"
    return f"csrc/{library}_binding.cu"


def _own_binding_units(package) -> set:
    """``(library, arch)`` of every ``csrc/<library>_<arch>_binding.cu`` of the package."""
    units = set()
    for path in (package / "csrc").glob("*_binding.cu"):
        stem = path.name[: -len("_binding.cu")]
        for arch in ("sm_100a", "sm_103a", "sm_107a"):
            if stem.endswith("_" + arch):
                units.add((stem[: -len(arch) - 1], arch))
    return units


@pytest.mark.cpu_only
def test_build_manifest_lists_every_program() -> None:
    """``build.json`` (schema ``cake-build/1``) names this package and carries exactly one entry per (record library,
    architecture), each with its kernel and binding sources under ``csrc/`` and their digests, IEEE division and no
    fast math; the sources are named after the libraries of this package only."""
    assert (PACKAGE_DIR / "build.json").is_file(), (
        "the package is not rendered (no build.json)"
    )
    manifest = cake_build.manifest()
    assert manifest["schema"] == "cake-build/1"
    assert manifest["package"] == PACKAGE_NAME
    libraries = cake_build.libraries_by_name()
    expected = {
        nd.library_name(name, arch)
        for name, record in nd.MODULES.items()
        for arch in record["arches"]
    }
    assert set(libraries) == expected, sorted(set(libraries) ^ expected)
    for name, record in nd.MODULES.items():
        for arch in record["arches"]:
            entry = libraries[nd.library_name(name, arch)]
            assert entry["arch"] == arch and entry["entry"] == "run", (name, arch)
            assert entry["sources"] == [
                f"csrc/{record['library']}_kernel.cu",
                _binding_source(record["library"], arch),
            ]
            assert "--use_fast_math" not in entry["nvcc_flags"]
            assert "--prec-div=true" in entry["nvcc_flags"]
            for source in entry["sources"]:
                assert (PACKAGE_DIR / source).is_file(), source
            assert set(entry["sha256"]) == set(entry["sources"])
    stems = {record["library"] for record in nd.MODULES.values()}
    # an architecture's own binding unit exists exactly where the manifest lists it
    assert _own_binding_units(PACKAGE_DIR) == OWN_BINDING_UNITS, sorted(_own_binding_units(PACKAGE_DIR))
    for path in (PACKAGE_DIR / "csrc").glob("*.cu"):
        stem = path.name.rsplit("_", 1)[0]
        for arch in ("sm_100a", "sm_103a", "sm_107a"):  # an architecture's own unit
            stem = stem.removesuffix("_" + arch)
        assert stem in stems and stem.startswith(ND_PREFIX), path.name


def _manifest_checker():
    """``scripts/check_cake_build_manifests.py`` of this checkout, loaded as a module."""
    path = REPO / "scripts" / "check_cake_build_manifests.py"
    if not path.is_file():
        pytest.skip(
            "scripts/check_cake_build_manifests.py is not beside this test (installed package)"
        )
    spec = importlib.util.spec_from_file_location("check_cake_build_manifests", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules.setdefault("check_cake_build_manifests", module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu_only
def test_manifest_checker_lists_the_package() -> None:
    """The build-manifest checker lists this package once (generic registry walker over ``cake_jit.py``) and no former
    path (``FORMER_PACKAGES``); its vendored gate finds the package's suite key; the in-tree checks report nothing."""
    checker = _manifest_checker()
    try:
        path = str(PACKAGE_DIR.relative_to(REPO.resolve()))
    except ValueError:
        pytest.skip(
            f"the package is imported from {PACKAGE_DIR}, outside this checkout"
        )
    entries = [p for p in checker.PACKAGES if p.name == PACKAGE_NAME]
    assert len(entries) == 1, entries
    (entry,) = entries
    assert (entry.path, entry.loader) == (path, "cake_jit.py")
    assert entry.refs is checker.refs_generic
    assert not [p for p in checker.PACKAGES if p.name in FORMER_PACKAGES]
    assert checker.suite_key(REPO, entry) == KEY
    assert checker.run_in_tree(REPO, [entry]) == []
