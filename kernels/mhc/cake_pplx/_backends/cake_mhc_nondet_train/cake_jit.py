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

Host plan and loader glue of the Cake four-stream mHC training kernels with
the fused-reduction backward (hidden sizes 4096, 5120 and 7168, 4 streams;
SM100 / SM103 / SM107): the column-slab pass sums ``dfn``,
``dscale`` and ``dbase`` itself (folding the ``dfn`` slots, or on SM107 with
``accumulation="fp32"`` outside ``torch.use_deterministic_algorithms(True)``
adding ``dfn`` with relaxed reductions: :data:`BWD_SLAB_DFN`), so no final
reduction kernel runs.

This registry is a self-contained copy of the deterministic package's registry
(``cake_pplx._backends.cake_mhc_det_train.cake_jit``) at its (architecture,
hidden size) pairs, 4096, 5120 and 7168 on every architecture: every record,
route, host rule and table below is that registry's under the
``cake_mhc_train_`` prefix, except what the backward's ``bwd_finish`` route
changes and the opt-in two-word programs (below).
The deterministic column-slab records (``bwd_slab``) and final-reduction records
(``bwd_reduce``) are absent with their selection tables and their PDL edge
(``K7->K8``), and the programs of this package take their place:

* ``cake_mhc_train_fn_split_atomic__tv128_dep`` (sm_100a, sm_103a) and
  ``cake_mhc_train_fn_split_atomic__tv128_t128_dep1`` (sm_107a): the
  deterministic transposed-layout fn split of the architecture (16-byte
  ``fnTp`` stores on 256- / 128-thread CTAs), bit for bit, which with
  ``accumulate == 0`` also zeroes the FP32 ``dfn`` output, launched after the
  token-owner pass as its programmatic dependent (``_dep``): it releases its
  own dependent first and waits for the token-owner pass as its last
  instruction, so it runs beside that pass (it reads only ``fn`` and writes
  only ``fnTp`` and ``dfn``, which the token-owner pass never touches) and
  completes only after it.  On sm_107a (``_dep1``) only its last CTA waits:
  the other CTAs exit after their stores, so the column-slab pass's CTAs, which
  need a whole SM, can become resident while the token-owner pass still runs.
  The grid completes only after its last CTA's wait, so the column-slab pass,
  which waits for this grid, still follows the token-owner pass.  On sm_100a
  and sm_103a the 256-thread split also ships in the ``_dep1`` chain
  (``cake_mhc_train_fn_split_atomic__tv128_dep1``): the records of both chains
  select by :func:`fn_split_bwd_program`, which names ``dep1`` in the
  token-count bands of the board's cell of ``FN_SPLIT_CHAIN_OVERRIDES`` (B200
  with 148 SMs, to 4096 tokens but not from 1665 to 1728; GB300 with 152 SMs,
  from 4096 to 8192 tokens) and ``dep`` elsewhere;
* ``cake_mhc_train_bwd_slab_fold__dynr`` (every architecture): the
  deterministic dynamic-schedule column-slab form ``dynr``, which stores the
  FP32 ``dfn`` sums of every (column slab, token chunk) unit into its chunk's
  slots of the backward workspace (``dfn_slot`` as ``[P, 24, 4H]``; units without
  tokens store nothing).  It draws every unit
  from the ticket, so only a running CTA holds a unit.  Each CTA adds its unit
  count to the first ``slab_cnt`` word once, after its last unit, and waits
  until the grid's count reaches every unit; the second word counts the CTAs
  done with their fold, and the last of them leaves both words zero.  The CTAs
  fold ``dfn`` element ranges in parallel: per element the slots of the chunks
  that hold tokens in ascending chunk order as one FP32 sum from +0.0, the
  entry value last under ``accumulate``.  The order of every addition depends
  on the chunk geometry alone, never on the schedule or the grid.  One warp
  of each of the first 27 CTAs folds the parameter gradients ``dscale`` /
  ``dbase`` from the token-owner pass's rows (``prow``): the per-CTA partials
  in the deterministic reduction's per-CTA sequence, or inside
  ``BWD_ROW_BANDS`` the group rows of the token owner's ``_trows_dyn`` form in
  the deterministic group-row reduction's order; each sum one FP32 word, the
  carried-in value last;
* ``cake_mhc_train_bwd_slab_fold__dynr_os`` (every architecture): the same
  dynamic form with the units drawn slab-fastest (``order="slab"``: unit ``u``
  is column slab ``u % (H / 64)`` of token chunk ``u / (H / 64)``, instead of
  slab ``u / P`` of chunk ``u % P``).  The units and the kernel parameters are
  the same; only the order in which the units run changes, so every output is
  the same bits as ``dynr``'s.  :func:`bwd_slab_atomic_program` appends
  ``_os`` to the form it picks where :func:`bwd_slab_order` (the token-count
  bands of ``BWD_SLAB_ORDER`` per hidden size and architecture, or of the
  board's cell of ``BWD_SLAB_ORDER_OVERRIDES``) names ``"slab"``.
  ``BWD_SLAB_ORDER`` of sm_107a is ``"chunk"`` at every token count; only the
  cell of the 212-SM board names ``"slab"`` (from 1877 tokens), so the sm_107a
  ``_os`` records run on that board alone;
* ``cake_mhc_train_bwd_slab_fold__dynr_late`` (sm_100a, sm_103a) and
  ``cake_mhc_train_bwd_slab_fold__dynr_os_late`` (sm_100a; program keys
  ``dynr_late`` / ``dynr_os_late``): the late draw of the two records above.
  With one unit per CTA (``(H / 64) P <= grid``) each CTA draws its next unit
  after it loads the current unit's last tile (at once for a unit without
  tiles), not right after it publishes the current one, so a CTA that starts
  early takes no unit that a CTA still starting would take; with more units
  than CTAs it draws one unit ahead as the fold does.  The units, their slots
  and the fold order are the fold's, so every output is the same bits.
  :func:`bwd_slab_atomic_program` appends ``_late`` to ``dynr`` / ``dynr_os``
  where :func:`bwd_slab_draw` (the board's cell of ``BWD_SLAB_DRAW_OVERRIDES``:
  B200 with 148 SMs and GB300 with 152 SMs) names ``"late"``, also under
  ``torch.use_deterministic_algorithms(True)``;
* ``cake_mhc_train_bwd_slab_fold__dynr_late_cf`` (sm_100a, sm_103a; program
  key ``dynr_late_cf``): the late-draw record ``dynr_late`` with each column
  slab folded after the unit loop of the CTA that ran the slab's last unit,
  with no grid-wide wait.  Each slab counts its arrived units on its own
  ``slab_cnt`` word (words 0 to H / 64 - 1, each zero on entry and left zero);
  the unit that completes a slab resets its word and marks the slab in its
  CTA, and after its last unit the CTA folds the slabs it marked.  A slab's
  fold adds the slots of the chunks that hold tokens in ascending chunk order
  as one FP32 sum from +0.0, the entry value last under ``accumulate``, as the
  grid fold does, and ``dX``, ``dscale`` and ``dbase`` are ``dynr_late``'s, so
  every output is the same bits.  :func:`bwd_slab_atomic_program` appends
  ``_cf`` to ``dynr_late`` where :func:`bwd_slab_fold_at` (the board's cell of
  ``BWD_SLAB_FOLD_AT_OVERRIDES``: B200 with 148 SMs at hidden 4096 and 7168,
  GB300 with 152 SMs at hidden 4096) names ``"cta_end"``, also under
  ``torch.use_deterministic_algorithms(True)``;
* ``cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120`` (sm_100a;
  program key ``dynr_os_late_cf_w3``): the slab-fastest fold ``dynr_os__h5120``
  built with the late draw (with more units than CTAs it draws ahead as the
  fold does) and the after-loop fold of ``dynr_late_cf``, whose per-unit
  arrival on the slab's ``slab_cnt`` word runs on the CTA's spare warp 3 in
  place of the epilogue.  After a unit's slot stores, the epilogue names the
  unit's slab in a two-entry shared-memory ring; warp 3 reads the entry, every
  one of its 32 lanes frees it, and its first thread adds the unit to the
  slab's word.  Where that unit completes the slab, warp 3 resets the word
  and marks the slab in its CTA; after its last unit the CTA folds the slabs
  it marked.  The units, their slots and the fold order are ``dynr_os``'s, so
  every output is the same bits.  :func:`bwd_slab_atomic_program` names
  ``dynr_os_late_cf_w3`` in place of ``dynr_os`` where :func:`bwd_slab_arrival`
  (the board's cell of ``BWD_SLAB_ARRIVAL_OVERRIDES``: B200 with 148 SMs at
  hidden 5120, from 449 to 576 tokens) names ``"w3"``, also under
  ``torch.use_deterministic_algorithms(True)``, on the ``bwd_finish`` route
  alone (``BWD_SLAB_ARRIVAL_KINDS``): ``bwd_finish_handoff`` keeps
  ``dynr_os__h5120`` there;
* ``cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs`` (sm_100a; program key
  ``dynr_late_cf_fs``): the after-loop record ``dynr_late_cf`` with a static
  first unit.  Each CTA starts on unit ``bid`` (the grid is at most the unit
  count) without a draw; its later units come from the ticket, offset by the
  grid and one unit ahead, so at one unit per CTA (``(H / 64) P <= grid``) no
  CTA draws.  A unit kept for a CTA that has not started holds back no other
  CTA, since the after-loop fold has no grid-wide wait.  The units, their
  slots and every fold are ``dynr_late_cf``'s, so every output is the same
  bits.  :func:`bwd_slab_atomic_program` appends ``_fs`` to ``dynr_late_cf``
  where :func:`bwd_slab_first_unit` (the board's cell of
  ``BWD_SLAB_FIRST_UNIT_OVERRIDES``: B200 with 148 SMs at hidden 4096, from 128
  to 1664 tokens) names ``"static"``, also under
  ``torch.use_deterministic_algorithms(True)``;
* ``cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168`` and
  ``cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168`` (sm_100a; program
  keys ``dynr_sd0`` / ``dynr_late_cf_sd0``): the records ``dynr__h7168`` and
  ``dynr_late_cf__h7168`` built without their dX-store delay.  Each tile's
  ``dX`` bulk store of those records waits 100 ns (``nanosleep``) after the
  tile's FP32 promotion, so that the producer's refill loads of the stage the
  epilogue released reach the bulk-copy engine first; these copies store at
  once.  The delay changes no value, so every output is the same bits.
  :func:`bwd_slab_atomic_program` appends ``_sd0`` to ``dynr`` /
  ``dynr_late_cf`` where :func:`bwd_slab_store_delay` (the board's cell of
  ``BWD_SLAB_STORE_DELAY_OVERRIDES``: B200 with 148 SMs at hidden 7168, from 128
  to 576 and from 4097 to 4160 tokens) names a delay of 0 ns, also under
  ``torch.use_deterministic_algorithms(True)``;
* ``cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168`` (sm_103a; program key
  ``dynr_dxw_sd0``): the record ``dynr__h7168`` with its ``dX`` bulk stores
  issued by the CTA's spare warp 3 and without its dX-store delay (100 ns on
  sm_103a).  Each epilogue warp still writes its rows of a tile's ``dX`` into
  the tile's stage and fences them, then marks the tile ready; warp 3 waits
  until the eight epilogue warps have marked it, issues the tile's 16 bulk
  stores, commits them, waits until they have read the stage and then frees
  the stage for the next load.  The epilogue no longer issues, drains or
  releases the ``dX`` stores.  The stores, their data and their boxes are the
  record's, so every output is the same bits.
  :func:`bwd_slab_atomic_program` appends ``_dxw`` to ``dynr`` where
  :func:`bwd_slab_dx_store` (the board's cell of
  ``BWD_SLAB_DX_STORE_OVERRIDES``: GB300 with 152 SMs at hidden 7168, from 385
  to 544 and from 577 to 1600 tokens) names ``"w3"``, then ``_sd0``, as
  :func:`bwd_slab_store_delay` (that board's cell of
  ``BWD_SLAB_STORE_DELAY_OVERRIDES``) names 0 ns in the same bands, also under
  ``torch.use_deterministic_algorithms(True)``.  The per-box X stage, the
  count reset and the slot drop take every token count of those bands, so no
  cell routes the record (it still ships);
* ``cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168`` (sm_103a;
  program key ``dynr_dxw_xrb_xfb_sd0``): the warp-3 dX-store record
  ``dynr_dxw_sd0__h7168`` with its X stage released and consumed per box.  A
  tile's X stage holds one box of 64 tokens by 64 columns per stream (four
  boxes of 8192 bytes), into which the epilogue writes the tile's ``dX``.
  Warp 3 commits the tile's 16 ``dX`` bulk stores as four groups, one per box
  (its four stores, in the same issue order), waits until each group has read
  its box and frees that box alone, so the load warp loads the next tile's X
  into a box as soon as the stores of that box have read it.  Each box lands
  on its own barrier: the MMA warp waits for boxes 0 and 1 before the ``dfn``
  MMAs that read them and for boxes 2 and 3 before the others (the MMA order
  is the same), and each epilogue warp waits for its own two boxes.  The
  units, their MMAs and MMA order, the ``dX`` stores and every fold are
  ``dynr_dxw_sd0``'s, so every output is the same bits.
  :func:`bwd_slab_atomic_program` appends ``_xrb_xfb`` after ``_dxw`` where
  :func:`bwd_slab_x_stage` (the board's cell of
  ``BWD_SLAB_X_STAGE_OVERRIDES``: GB300 with 152 SMs at hidden 7168, from 385
  to 512 and from 1024 to 1536 tokens) names ``"box"``, also under
  ``torch.use_deterministic_algorithms(True)``;
* ``cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168``
  (sm_103a; program key ``dynr_dxw_xrb_xfb_ues_srs_sd0``): the per-box
  X-stage record ``dynr_dxw_xrb_xfb_sd0__h7168`` with two changes.  First,
  the two store streams of a unit's last tile are ordered: on that
  tile, warp 3 waits on a two-entry ring of shared-memory barriers
  (``ue_ready``, eight arrivals each) before it issues the tile's dX stores;
  each epilogue warp arrives there after it has issued its stores of the
  unit's ``dfn`` slots.  Second, the grid fold no longer counts departures:
  each CTA adds its unit count to ``slab_cnt`` word 127 (a release
  reduction) after its last unit and waits (acquire loads) until the word
  reaches every unit; no CTA counts its fold on word 1 and no CTA resets a
  word, so word 127 holds the launch's unit count when the launch ends.  The
  backward fn split of the same call
  (``cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168``, below) stores 0
  there before the column slab reads it.  The units, their MMAs and MMA
  order, the ``dX`` stores and every fold are ``dynr_dxw_xrb_xfb_sd0``'s, so
  every output is the same bits.  :func:`bwd_slab_atomic_program` appends
  ``_ues`` after ``_xrb_xfb`` where :func:`bwd_slab_unit_end` (the board's
  cell of ``BWD_SLAB_UNIT_END_OVERRIDES``: GB300 with 152 SMs at hidden 7168,
  from 385 to 512 tokens) names ``"stg_first"``, and ``_srs`` after it where
  :func:`bwd_slab_reset` (the board's cell of ``BWD_SLAB_RESET_OVERRIDES``:
  from 257 to 512 and from 545 to 576 tokens) names ``"split"``, also under
  ``torch.use_deterministic_algorithms(True)``.  In that whole band the
  board's cell of ``BWD_SLAB_SLOT_L2_OVERRIDES`` names ``"normal"``, so the
  call runs this record's ``_en`` copy
  (``cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168``,
  below); the record itself stays in the package;
* ``cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168`` (sm_103a; program
  key ``dep_srs``): the fn split ``cake_mhc_train_fn_split_atomic__tv128_dep__h7168``
  with one more store: after it releases its dependent and before its wait
  for the token-owner pass, thread 0 of CTA 0 stores 0 to ``slab_cnt`` word
  127 of the backward workspace (the kernel's added argument ``slab_cnt``).
  It starts only once the token-owner pass of the call, which first waits
  for the kernels before it, releases it, and the column slab reads the
  word only after its own wait for this grid, so the store falls after the
  previous column slab on the stream and before this one's first read.  Its
  other stores are ``dep__h7168``'s, so every output is the same bits.
  :func:`fn_split_bwd_program` appends ``_srs`` to the chain where the call's
  column slab program (:func:`bwd_slab_atomic_program` at the same token
  count, SM count, architecture, hidden size, mode and route kind) carries
  ``_srs``, so the paired fn split runs exactly with that column slab (at
  hidden 7168 the unit-end record's ``_en`` copy and the late-draw record
  ``dynr_en_late_srs__h7168``, below);
* ``cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168``
  (sm_103a; program key ``dynr_en_dxw_xrb_xfb_ues_srs_sd0``): the unit-end
  record ``dynr_dxw_xrb_xfb_ues_srs_sd0__h7168`` with its ``dfn`` slot stores
  hinted EVICT_NORMAL in place of EVICT_LAST, so the slots leave more of the
  L2 to the kernels after it.  The stores, their data and their addresses are
  the record's, so every output is the same bits;
* ``cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168`` (sm_103a; program
  key ``dynr_en_late_srs``): the late-draw record ``dynr_late__h7168`` with
  its ``dfn`` slot stores hinted EVICT_NORMAL and the count of the unit-end
  record: each CTA adds its unit count to ``slab_cnt`` word 127 after its last
  unit and waits until the word reaches every unit, no CTA counts its fold on
  word 1 and no CTA resets a word, and the fn split of the call
  (``cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168``) stores 0 there
  before the column slab reads it.  The units, their draw and every fold are
  ``dynr_late``'s, so every output is the same bits;
* ``cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168`` (sm_103a; program
  key ``dynr_dl_dxw_sd0``): the warp-3 dX-store record ``dynr_dxw_sd0__h7168``
  whose grid fold drops the ``dfn`` slot lines it has folded from the L2.  The
  slot stores keep EVICT_LAST, so the slots are still in the L2 when they are
  folded.  After the fold's loop each epilogue warp meets at a warp barrier,
  so every read of its slot lines is done, and then drops each 128-byte line
  of those slots (``discard.global.L2``, no write-back).  No thread reads a
  slot after that point of the launch, so every value and every store are the
  record's and every output is the same bits; the contents of ``dfn_slot``
  after a launch are indeterminate (the workspace places ``dfn_slot`` at a
  256-byte offset, so its lines are whole 128-byte lines);
* ``cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168`` and
  ``cake_mhc_train_bwd_slab_fold__dynr_dl__h7168`` (sm_103a; program keys
  ``dynr_dl_dxw_xrb_xfb_sd0`` / ``dynr_dl``), and
  ``cake_mhc_train_bwd_slab_fold__dynr_os_dl`` and
  ``cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120`` (sm_100a; program key
  ``dynr_os_dl``): the per-box X-stage record ``dynr_dxw_xrb_xfb_sd0__h7168``,
  the record ``dynr__h7168`` and the slab-fastest folds ``dynr_os`` and
  ``dynr_os__h5120`` with the slot drop of ``dynr_dl_dxw_sd0__h7168``: the
  grid fold drops the ``dfn`` slot lines it has folded from the L2 after the
  same warp barrier.  Every value and every store are the record's, so every
  output is the same bits, and the contents of ``dfn_slot`` after a launch are
  indeterminate;
* ``cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs``,
  ``cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168``,
  ``cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168`` and
  ``cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120`` (sm_100a;
  program keys ``dynr_en_late_cf_fs``, ``dynr_en_late_cf``,
  ``dynr_en_late_cf_sd0`` and ``dynr_os_en_late_cf_w3``): the after-loop
  records ``dynr_late_cf_fs``, ``dynr_late_cf__h7168``,
  ``dynr_late_cf_sd0__h7168`` and the warp-3 arrival form
  ``dynr_os_late_cf_w3__h5120`` with their ``dfn`` slot stores hinted
  EVICT_NORMAL in place of EVICT_LAST.  The stores, their data and their
  addresses, the per-slab arrival counts and every fold are the record's, so
  every output is the same bits;
* ``cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120`` (sm_103a; program key
  ``lpt_en_srs``): the record ``dynr__h5120`` over the two-size chunks of
  :func:`lpt_chunks` (below), with its ``dfn`` slot stores hinted
  EVICT_NORMAL and the count of the unit-end record on ``slab_cnt`` word 127
  (the fn split of the call,
  ``cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120``, stores 0 there
  before the column slab reads it).  Where the geometry has two chunk sizes
  its chunks cover other token ranges than the one-size chunks of
  ``dynr__h5120``, so its ``dfn`` sums run in another order (``dfn`` error
  against FP64 inside the BF16 tier); every other output is the same bits;
* ``cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120`` (sm_103a; program
  key ``dep_srs``): the fn split ``cake_mhc_train_fn_split_atomic__tv128_dep__h5120``
  with the store of ``dep_srs__h7168``: after it releases its dependent and
  before its wait for the token-owner pass, thread 0 of CTA 0 stores 0 to
  ``slab_cnt`` word 127.  Its other stores are ``dep__h5120``'s, so every
  output is the same bits.
  :func:`bwd_slab_atomic_program` appends ``_en`` to the fold ``dynr`` /
  ``lpt`` (after ``_os``) where :func:`bwd_slab_slot_l2` (the board's cell of
  ``BWD_SLAB_SLOT_L2_OVERRIDES``: GB300 with 152 SMs at hidden 7168 from 257
  to 512 and from 545 to 576 tokens and at hidden 5120 from 449 to 576
  tokens; B200 with 148 SMs at hidden 4096 from 1025 to 1664 tokens, at hidden
  5120 from 449 to 576 tokens and at hidden 7168 from 512 to 576 and from 961
  to 1024 tokens) names ``"normal"``, ``_dl`` in the same place where
  :func:`bwd_slab_slot_drop` (the board's cell of
  ``BWD_SLAB_SLOT_DROP_OVERRIDES``: GB300 with 152 SMs at hidden 7168 from 513
  to 544, from 577 to 1152 and from 1408 to 4096 tokens; B200 with 148 SMs at
  hidden 4096 from 3713 to 5184 tokens and at hidden 5120 from 577 to 4096
  tokens) names ``"discard"`` (the B200 cells of both tables on ``bwd_finish``
  alone, ``BWD_SLAB_SLOT_KINDS``: ``bwd_finish_handoff`` keeps its records
  there), and ``_srs`` where :func:`bwd_slab_reset` (the board's cell of
  ``BWD_SLAB_RESET_OVERRIDES``: the ``"normal"`` bands of GB300) names
  ``"split"``; in the hidden-5120 band the board's cell of
  ``BWD_SLAB_LPT_OVERRIDES`` names the geometry, so that band runs
  ``lpt_en_srs__h5120``, on ``bwd_finish`` and on ``bwd_finish_handoff``, and
  :func:`fn_split_bwd_program` pairs it with ``dep_srs__h5120``; each also
  under ``torch.use_deterministic_algorithms(True)``;
* ``cake_mhc_train_bwd_slab_fold__lpt__h7168`` (sm_100a; program key
  ``lpt``): the record ``dynr__h7168`` over the two-size chunks of
  :func:`lpt_chunks` (below), with no dX-store delay.
  :func:`bwd_slab_atomic_program` names ``lpt`` where :func:`lpt_chunks`
  gives a geometry, also under ``torch.use_deterministic_algorithms(True)``:
  on B200 with 148 SMs at hidden 7168 from 4033 to 4096 tokens, and (as
  ``lpt_en_srs__h5120``, above) on GB300 with 152 SMs at hidden 5120 from 449
  to 576 tokens;
* ``cake_mhc_train_bwd_slab_red__dynr`` and ``cake_mhc_train_bwd_slab_red__dynr_os``
  (sm_107a; program keys ``dynr_red`` / ``dynr_os_red``): the reduction forms of
  the two records above (``BWD_SLAB_DFN``).  They run the same units in the
  same orders but take no ``dfn`` slots, no arrival counts and no ``prow`` (the
  token owner of sm_107a writes the per-CTA rows alone): each unit adds its
  FP32 ``dfn`` sums into ``dfn`` with relaxed reductions
  (``red.global.add.f32``) when it ends, so the order of the ``dfn`` additions
  follows the schedule and ``dfn`` may differ in its last bits from run to
  run.  :func:`bwd_slab_atomic_program` appends ``_red`` to ``dynr`` /
  ``dynr_os`` where ``BWD_SLAB_DFN`` names ``"red"`` (sm_107a), except for a
  call made under ``torch.use_deterministic_algorithms(True)``
  (``deterministic_algorithms``), which runs the fold records.

The host rule also holds a two-size tail schedule for the column slab
(:func:`lpt_chunks`: ``p_big`` chunks of ``rpc`` tokens, then smaller chunks of
``rpc_small`` tokens, calibrated per architecture by ``BWD_SLAB_LPT`` at hidden
4096, per size by ``BWD_SLAB_LPT_HIDDEN`` and per board by
``BWD_SLAB_LPT_OVERRIDES``, whose bands may also name one geometry;
:func:`bwd_slab_atomic_program` names ``lpt`` where it returns a geometry).  No
table entry of record calibrates it (every entry is ``None``); two board cells
name geometries.  B200 with 148 SMs at hidden 7168 names ``(7, 768, 5, 128)``
from 4033 to 4096 tokens (64 tiles: five chunks of 768 tokens, then two of
128), where the record ``lpt__h7168`` runs.  Its chunks cover other token
ranges than the deterministic chunks, so its ``dfn`` error against FP64 is
another draw than the deterministic package's: at hidden 4096 the former
calibrations exceeded 1.1x of it on GB300 and R200; at that B200 cell the
median worst-element ``dfn`` error read about 1.03x the deterministic
package's, single and accumulated four times, inside the BF16 tier.  GB300
with 152 SMs at hidden 5120 names ``(5, 128, 3, 64)`` from 449 to 512 tokens
(8 tiles: three chunks of 128 tokens, then two of 64) and ``(3, 192, 3, 192)``
from 513 to 576 tokens (9 tiles: three chunks of 192 tokens, the one-size
chunks of :func:`k7_chunks` there), where the record ``lpt_en_srs__h5120``
runs; both are the plans the two-size rule computes there with ``o_tiles``
0.35 (:func:`_lpt_plan`).  Every other call runs the one-size chunks of
:func:`k7_chunks` of the board: the deterministic chunks, but where the board's
cell of ``BWD_SLAB_PARTS_OVERRIDES`` names a part count (:func:`bwd_slab_parts`).
GB300 with 152 SMs at hidden 7168 names five from 513 to 544 tokens (9 tiles:
five chunks of 128 tokens, the last of them holding 1 to 32 tokens; the
deterministic chunks are one of 576), where the slot-drop record
``dynr_dl_dxw_sd0__h7168`` runs: its ``dfn`` sums run over five slots in
place of one (``dfn`` error against FP64 inside the BF16 tier), and every
other output is the same bits.

At hidden 5120 and 7168 the atomic fn split and the dynamic column slab have
records per size under the deterministic suffix ``__h<H>``: the fn split
``cake_mhc_train_fn_split_atomic__tv128_dep__h<H>`` (sm_100a, sm_103a) and
``cake_mhc_train_fn_split_atomic__tv128_t128_dep__h<H>`` (sm_107a: the
128-thread split of the size, launched as ``_dep`` -- every CTA waits for the
token-owner pass as its last instruction; no ``_dep1`` form of the 128-thread
split is built at these sizes), the column slab
``cake_mhc_train_bwd_slab_fold__dynr__h<H>`` and its slab-fastest copy
``cake_mhc_train_bwd_slab_fold__dynr_os__h<H>`` (every architecture), and
their reduction forms
``cake_mhc_train_bwd_slab_red__dynr__h<H>`` and
``cake_mhc_train_bwd_slab_red__dynr_os__h<H>`` (sm_107a).  The
column slab runs ``dynr`` in the ``"chunk"`` band of
``BWD_SLAB_ORDER`` and ``dynr_os`` in the ``"slab"`` band above it (on the
152-SM board at 7168 in the bands of its cell of ``BWD_SLAB_ORDER_OVERRIDES``:
``"slab"`` also on 47 of the 48 token-count segments in 33793..63091 whose
column-slab chunk count is at least 19; 34817..35264 keeps ``"chunk"``); on
sm_107a ``BWD_SLAB_ORDER`` names ``"chunk"`` at every token count of these
sizes, and only the cells of the 212-SM board in ``BWD_SLAB_ORDER_OVERRIDES``
name ``"slab"``: at 7168 on 13569..131072 tokens, at 5120 on the token-count
bands from 8065 up to 262144 whose column-slab chunk count (:func:`k7_chunks`
at 212 SMs) is at least 21.  There that board runs ``dynr_os__h<H>`` (its
reduction record ``cake_mhc_train_bwd_slab_red__dynr_os__h<H>``, under
``torch.use_deterministic_algorithms(True)`` its fold record); everywhere else
on sm_107a the size's ``dynr`` form runs (its reduction record
``cake_mhc_train_bwd_slab_red__dynr__h<H>``, under
``torch.use_deterministic_algorithms(True)`` its fold record).  At 7168
sm_100a / sm_103a also ship ``cake_mhc_train_fn_split_atomic__tv128_dep1__h7168``
(the ``_dep1`` chain, by ``FN_SPLIT_CHAIN_OVERRIDES``) and
``cake_mhc_train_bwd_slab_fold__dynr_late__h7168`` (the late draw, by
``BWD_SLAB_DRAW_OVERRIDES``), and sm_100a its after-loop fold
``cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168`` (by
``BWD_SLAB_FOLD_AT_OVERRIDES``), the copies without the dX-store delay
``cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168`` and
``cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168`` (by
``BWD_SLAB_STORE_DELAY_OVERRIDES``), the EVICT_NORMAL forms
``cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168`` and
``cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168`` of the after-loop
records (by ``BWD_SLAB_SLOT_L2_OVERRIDES``, on ``bwd_finish``) and the two-size
record ``cake_mhc_train_bwd_slab_fold__lpt__h7168`` (by
``BWD_SLAB_LPT_OVERRIDES``), and sm_103a the warp-3 dX-store record
``cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168`` (by
``BWD_SLAB_DX_STORE_OVERRIDES`` with ``BWD_SLAB_STORE_DELAY_OVERRIDES``), its
slot-drop copy ``cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168`` (by
``BWD_SLAB_SLOT_DROP_OVERRIDES``; from 513 to 544 tokens over the five chunks
of ``BWD_SLAB_PARTS_OVERRIDES``), the slot-drop copy
``cake_mhc_train_bwd_slab_fold__dynr_dl__h7168`` of the record ``dynr__h7168``
(by ``BWD_SLAB_SLOT_DROP_OVERRIDES``) and its per-box X-stage record
``cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168`` (by
``BWD_SLAB_X_STAGE_OVERRIDES``) with its slot-drop copy
``cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168`` (by
``BWD_SLAB_SLOT_DROP_OVERRIDES``) and its unit-end copy
``cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168`` (by
``BWD_SLAB_UNIT_END_OVERRIDES`` with ``BWD_SLAB_RESET_OVERRIDES``) and that
copy's EVICT_NORMAL form
``cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168`` (by
``BWD_SLAB_SLOT_L2_OVERRIDES``), the late draw's EVICT_NORMAL form
``cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168`` (by
``BWD_SLAB_SLOT_L2_OVERRIDES`` with ``BWD_SLAB_RESET_OVERRIDES``) and the fn
split they pair with,
``cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168``; at 5120 sm_100a also ships
``cake_mhc_train_fn_split_atomic__tv128_dep1__h5120`` (the ``_dep1`` chain)
and the warp-3 arrival form
``cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120`` (by
``BWD_SLAB_ARRIVAL_OVERRIDES``, on ``bwd_finish`` alone) with its EVICT_NORMAL
form ``cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120`` (by
``BWD_SLAB_SLOT_L2_OVERRIDES``) and the slot-drop copy
``cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120`` of ``dynr_os__h5120`` (by
``BWD_SLAB_SLOT_DROP_OVERRIDES``), both on ``bwd_finish`` alone
(``BWD_SLAB_SLOT_KINDS``), and sm_103a the
two-size record ``cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120`` (by
``BWD_SLAB_LPT_OVERRIDES`` with ``BWD_SLAB_SLOT_L2_OVERRIDES`` and
``BWD_SLAB_RESET_OVERRIDES``, on ``bwd_finish`` and ``bwd_finish_handoff``)
and the fn split it pairs with,
``cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120``; 5120 has no other
late-draw or after-loop record.

So ``bwd_finish`` is the deterministic token-owner pass (with its group-row
forms ``_trows_dyn`` inside ``BWD_ROW_BANDS``), the fn split and the column
slab: no final reduction.  The ``bwd`` workspace holds the column slab's
arrival counts (``slab_cnt``) right after the ticket region and its per-chunk
``dfn`` slots (``dfn_slot``, FP32 ``[min(32, ceil(T / 64)), 24, 4H]``) in place
of the deterministic per-chunk partials (``dfn_part``); the reduction forms
of sm_107a leave both regions unread (the workspace keeps one layout for both
forms).  Each sum runs in an order fixed by the token count and the device,
but ``dfn`` under the reduction forms of sm_107a, whose additions follow the
schedule; the package makes no run-to-run bit promise.  ``dscale`` and ``dbase`` fold
the token-owner pass's parameter rows in a fixed order.  Under the fold ``dfn`` is the FP32
sum of at most ``P`` per-chunk slots ``x_p`` (``P <= 32``: the chunk count of
:func:`k7_chunks` of the board, the deterministic column slab's chunks but in a
cell of ``BWD_SLAB_PARTS_OVERRIDES``, or of the two-size geometry of the ``lpt``
record) in ascending chunk
order and the entry value ``in`` last under ``accumulate``: within
``gamma_n (|in| + sum |x_p|)`` of ``in + sum x_p`` (``n`` the additions,
``gamma_n = n u / (1 - n u)``, ``u = 2^-24``); no addition flushes a
subnormal.  Under the reduction forms ``dfn`` is ``in`` (zero without
``accumulate``: the fn split clears it) plus each unit's FP32 ``dfn`` sums,
added one at a time in the order the units end, each addition rounded once
in FP32: a run-dependent order (a call under
``torch.use_deterministic_algorithms(True)`` runs the fold and its fixed
order).  The accuracy of ``dfn`` is checked against the FP64 reference like
every other output.  Every sum is one plain FP32 word: no FP64 accumulation or
reduction and no compensation word.
The deterministic package's backward fn splits (``fn_split__tv128__t``,
``fn_split__tv128_t128__t``, ``fn_split__tv128__h<H>__t``) have no copy here:
the atomic fn splits replace them.  The deterministic package's
activation-checkpoint carry (the dual-layout fn split ``fn_split__dual`` of
``FN_SPLIT_CARRY``, role ``fn_split_carry``) has no copy either: the checkpoint
replay here launches the forward fn split, and the checkpointed backward keeps
its atomic fn split.

Every module below is one mechanically exported production build: a CUDA
device translation unit plus a tvm-ffi binding compiled together for exactly
one architecture.  ``MODULES`` and ``ROUTES`` carry the host plan only: the
kernel's ``library`` stem, the architectures it is delivered for, its launch,
grid, selection and workspace rules and the kernel-parameter -> logical-argument
map.  What to compile -- sources, digests, nvcc flags -- is recorded once in
``build.json`` next to this file; :mod:`.cake_build` serves the library
``<library>_<arch>`` from a prebuilt ``aot/`` file when a builder compiled it
and otherwise through the package's JIT shim from the same sources and flags,
verifying every source digest before the first build.

A route is the ordered list of module records one public call launches:
``fwd_prepare`` (fn split, mapping GEMM, coefficients, collapse), ``fwd_recompute``
(the strict prefix of ``fwd_prepare`` that regenerates the per-token statistics
for checkpoint replay), ``fwd_finish`` (residual mixing), ``bwd_prepare``
(``dB`` and the per-token gradient statistics) and ``bwd_finish`` (transposed fn
split, token-owner pass, column-slab pass).  The token count ``T`` is a runtime
scalar: a changed number of rows never recompiles anything, and ``T == 0``
launches nothing.

A module record is one (kernel, launch policy) pair.  A kernel launched under
several policies has one record per policy (``<kernel>__<stage>`` after the
first), all naming the kernel's ``library``, so it is compiled once.

The grid, chunk and workspace rules are pure integer functions of ``(T, SM
count, architecture, hidden size)`` (:func:`k1_units` with the measured P_K band of
``PK_BANDS``, :func:`k7_chunks`, :func:`k6_grid`, :func:`k2_grid`,
:func:`k3_grid`, :func:`k4_grid`, :func:`k5_grid`; :func:`row_grid` is the
persistent row grid of the design table, kept for the rules table), the
deterministic package's rules verbatim, so the work partition is a pure
function of ``(T, device)`` and the same as the deterministic package's.  The
column slab's two-size geometry is this package's own rule
(:func:`lpt_chunks`, with its launch values :func:`slab_plan`), still a
pure function of ``(T, SM count, architecture, hidden size)``; where
it fires, the column slab's chunks differ from the deterministic
chunks (the board cells of record let it fire on B200 at hidden 7168 from 4033 to
4096 tokens and on GB300 at hidden 5120 from 449 to 512 tokens; from 513 to 576
tokens its GB300 geometry is the one-size chunks).  So does the board's one-size
part count (:func:`bwd_slab_parts`, a cell of ``BWD_SLAB_PARTS_OVERRIDES``, which
:func:`k7_chunks` of the board and so :func:`host_plan` take): GB300 with 152 SMs
at hidden 7168 runs five one-size chunks from 513 to 544 tokens, where the
deterministic chunks are one.  Which program a call launches is a rule of the same kind
(rounds 2-7): :func:`fwd_map_program`, :func:`fwd_coef_program` and
:func:`bwd_token_program` name the mapping-pass, coefficient-pass and
token-owner forms of record per token count and board (the mapping pass's
schedule form by its K units per CTA: ``FWD_MAP_CLAIM``; inside the token-count
bands of ``FWD_MAP_XNRM`` the program's ``_xn`` form, whose X loads carry the
L2 hint EVICT_NORMAL), spelled on the records
as ``select_rule`` (``rows_between`` / ``units_fit`` / ``ctas_band`` /
``chunk_rows_band`` / ``program``); :func:`fn_split_program` names the fn
split's form per architecture and route (``FN_SPLIT_PROGRAM[arch] = (fnp,
fnTp)``; the forward operand layout ``want_t = 0`` and the transposed layout of
the backward, whose form the atomic fn split of the architecture keeps) with
its launch grid :func:`fn_split_grid` (``FN_SPLIT_GRID`` per program:
H / 16 CTAs, 256 at hidden 4096, and H / 8 for the 128-thread form);
the column-slab pass's form is :func:`bwd_slab_atomic_program`:
``dynr``, or ``lpt`` where :func:`lpt_chunks` returns a geometry (on B200 at
hidden 7168 from 4033 to 4096 tokens and on GB300 at hidden 5120 from 449 to
576 tokens under the cells of record), with
``_os`` where
:func:`bwd_slab_order` names the slab-fastest unit order (both read the cell
of the device's board in ``BWD_SLAB_LPT_OVERRIDES`` / ``BWD_SLAB_ORDER_OVERRIDES``
where one exists: the SM count picks it), and ``_red`` after ``dynr`` /
``dynr_os`` where ``BWD_SLAB_DFN`` names ``"red"`` outside
``torch.use_deterministic_algorithms(True)``, or else ``_en`` after the fold
``dynr`` / ``lpt`` (and ``_os``) where :func:`bwd_slab_slot_l2` names the slot
stores' L2 hint EVICT_NORMAL (``BWD_SLAB_SLOT_L2_OVERRIDES``, whose
``"normal"`` bands hold the token counts of ``dynr_en_late_srs``,
``dynr_en_dxw_xrb_xfb_ues_srs_sd0`` and ``lpt_en_srs`` on GB300 and of
``dynr_en_late_cf_fs``, ``dynr_os_en_late_cf_w3``, ``dynr_en_late_cf_sd0`` and
``dynr_en_late_cf`` on B200 alone) and ``_dl`` in
its place where :func:`bwd_slab_slot_drop` names the slot drop after the grid
fold (``BWD_SLAB_SLOT_DROP_OVERRIDES``, whose ``"discard"`` bands hold the
token counts of ``dynr_dl_dxw_sd0``, ``dynr_dl_dxw_xrb_xfb_sd0`` and
``dynr_dl`` on GB300 and of ``dynr_os_dl`` on B200 alone; both tables on the
call's route kind: the B200 cells on ``bwd_finish`` alone,
``BWD_SLAB_SLOT_KINDS``), and ``_late`` after them where
:func:`bwd_slab_draw` names the late draw (``BWD_SLAB_DRAW_OVERRIDES``), and
``_cf`` after ``_late`` where :func:`bwd_slab_fold_at` names the after-loop
fold (``BWD_SLAB_FOLD_AT_OVERRIDES``, whose ``"cta_end"`` bands hold
``dynr_late`` and ``dynr_en_late`` token counts alone), and ``_late_cf_w3``
after ``dynr`` / ``dynr_os`` (and ``_en``) where :func:`bwd_slab_arrival` names
the warp-3 arrival on the call's route (``BWD_SLAB_ARRIVAL_OVERRIDES``, whose
``"w3"`` bands hold ``dynr_os`` and ``dynr_os_en`` token counts alone;
``bwd_finish`` reads them, the handoff backward does not), and ``_fs`` after
``_cf`` where :func:`bwd_slab_first_unit` names the static first unit
(``BWD_SLAB_FIRST_UNIT_OVERRIDES``, whose ``"static"`` bands hold
``dynr_late_cf`` and ``dynr_en_late_cf`` token counts alone), and ``_dxw``
after ``dynr`` (and ``_en`` / ``_dl``) where :func:`bwd_slab_dx_store` names the
warp-3 dX store (``BWD_SLAB_DX_STORE_OVERRIDES``, whose ``"w3"`` bands hold
``dynr``, ``dynr_en`` and ``dynr_dl`` token counts alone), and ``_xrb_xfb``
after ``_dxw`` where :func:`bwd_slab_x_stage` names the per-box X stage
(``BWD_SLAB_X_STAGE_OVERRIDES``, whose ``"box"`` bands hold ``dynr_dxw``,
``dynr_en_dxw`` and ``dynr_dl_dxw`` token counts alone), and ``_ues`` after them where
:func:`bwd_slab_unit_end` names the ordered unit end
(``BWD_SLAB_UNIT_END_OVERRIDES``, whose ``"stg_first"`` bands hold
``dynr_dxw_xrb_xfb`` token counts alone), and ``_srs`` after them where
:func:`bwd_slab_reset` names the count reset in the fn split
(``BWD_SLAB_RESET_OVERRIDES``, whose ``"split"`` bands hold
``dynr_en_late``, ``dynr_en_dxw_xrb_xfb_ues`` and ``lpt_en`` token counts
alone), and ``_sd<ns>`` last after a ``dynr``
program where :func:`bwd_slab_store_delay` names a dX-store delay
(``BWD_SLAB_STORE_DELAY_OVERRIDES``, whose bands of 0 ns hold ``dynr``,
``dynr_dxw``, ``dynr_dl_dxw``, ``dynr_dxw_xrb_xfb``, ``dynr_dl_dxw_xrb_xfb``,
``dynr_en_dxw_xrb_xfb_ues_srs``, ``dynr_late_cf`` and ``dynr_en_late_cf``
token counts alone); the
backward fn split's chain is
:func:`fn_split_bwd_program` where a form ships in both chains
(``FN_SPLIT_CHAIN_OVERRIDES``), with ``_srs`` where the call's column-slab
program carries ``_srs``; the residual
mixing's program of record is per architecture
too (``FWD_FINISH_PROGRAM`` / :func:`fwd_finish_program`, its
launch grid :func:`k4_grid_of_record`), and the token-owner band
``BWD_TOKEN_BANDS`` (sm_107a) and group-row band ``BWD_ROW_BANDS``
(:func:`bwd_group_rows`: sm_100a and sm_103a above 14927 tokens at hidden 4096,
5120 and 7168, where :func:`bwd_token_program` appends ``_trows_dyn`` to the
program it names)
are read by the rule itself. The backward prepare's
CTA form is :func:`k5_program` ``(T, SM count, architecture)``
(``K5_FORM_BANDS``: the 128-thread one-token form ``__t128`` on sm_100a ``1024 < T <= 8192``, sm_103a ``T <= 8192``, sm_107a ``T <= 65536``,
the 256-thread two-token record elsewhere) and its launch grid :func:`k5_grid`:
the form's one-trip grid, or the record's persistent 2-CTAs-per-SM grid inside a
band of ``K5_GRID_BANDS`` (sm_100a ``T <= 1024``) -- the band
record's ``grid_per_sm``.

Every record names its hidden size (``hidden``, one of :data:`HIDDEN_SIZES`).
The hidden sizes 5120 and 7168 are the deterministic package's (libraries
``__h<H>`` on the routes ``<kind>_h5120`` / ``<kind>_h7168``), copied on every
architecture under the same rule as hidden 4096: the deterministic ``__h<H>``
records but the backward fn split, the column slab and the reduction, and a
``bwd_finish`` of the deterministic token-owner records, the atomic fn split
``__h<H>`` and the column slab ``dynr__h<H>`` and ``dynr_os__h<H>`` (at 7168
also the ``_dep1`` split and the late draw ``dynr_late__h7168`` on sm_100a /
sm_103a and its after-loop fold ``dynr_late_cf__h7168``, the copies
``dynr_sd0__h7168`` / ``dynr_late_cf_sd0__h7168`` without the dX-store delay,
the EVICT_NORMAL forms ``dynr_en_late_cf__h7168`` /
``dynr_en_late_cf_sd0__h7168`` and the two-size record ``lpt__h7168`` on
sm_100a, the warp-3 dX-store record ``dynr_dxw_sd0__h7168``, its slot-drop
copy ``dynr_dl_dxw_sd0__h7168``, the slot-drop copy ``dynr_dl__h7168`` of
``dynr__h7168``, the per-box X-stage record ``dynr_dxw_xrb_xfb_sd0__h7168``,
its slot-drop copy ``dynr_dl_dxw_xrb_xfb_sd0__h7168``, its unit-end
copy ``dynr_dxw_xrb_xfb_ues_srs_sd0__h7168`` and that copy's EVICT_NORMAL form
``dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168``, the late draw's EVICT_NORMAL form
``dynr_en_late_srs__h7168`` and their paired fn split ``dep_srs__h7168`` on
sm_103a, at 5120 the ``_dep1`` split, the warp-3 arrival form
``dynr_os_late_cf_w3__h5120`` with its EVICT_NORMAL form
``dynr_os_en_late_cf_w3__h5120`` and the slot-drop copy ``dynr_os_dl__h5120``
on sm_100a and the two-size record
``lpt_en_srs__h5120`` with its paired fn split ``dep_srs__h5120`` on sm_103a),
and (sm_107a) the
reduction forms ``dynr__h<H>`` and ``dynr_os__h<H>`` of the
``cake_mhc_train_bwd_slab_red`` records.
Every rule takes the hidden size as its last argument and reads its tables
through ``_tab`` as the deterministic registry's do (``H_TABLES`` spells every
table for 5120 and 7168: a size it does not spell is an error, never the 4096
value; the column slab's screen reads ``BWD_SLAB_LPT_HIDDEN`` and its unit
order ``BWD_SLAB_ORDER`` instead, and a board's cells of
``BWD_SLAB_LPT_OVERRIDES`` / ``BWD_SLAB_ORDER_OVERRIDES`` /
``BWD_SLAB_DRAW_OVERRIDES`` / ``BWD_SLAB_FOLD_AT_OVERRIDES`` /
``BWD_SLAB_ARRIVAL_OVERRIDES`` / ``BWD_SLAB_FIRST_UNIT_OVERRIDES`` /
``BWD_SLAB_DX_STORE_OVERRIDES`` / ``BWD_SLAB_X_STAGE_OVERRIDES`` /
``BWD_SLAB_UNIT_END_OVERRIDES`` / ``BWD_SLAB_RESET_OVERRIDES`` /
``BWD_SLAB_SLOT_L2_OVERRIDES`` / ``BWD_SLAB_SLOT_DROP_OVERRIDES`` /
``BWD_SLAB_STORE_DELAY_OVERRIDES`` / ``BWD_SLAB_PARTS_OVERRIDES`` /
``FN_SPLIT_CHAIN_OVERRIDES`` and the entries of ``BWD_SLAB_SLOT_KINDS``, whose
keys name the hidden size), and
the workspace regions sized by the flattened token (``fnp``, ``fnTp``,
``dfn_slot``) are spelled in ``n = 4 H``.

Programmatic dependent launch is a launch attribute of the generated binding,
recorded per module as ``launch.use_pdl``: ``True`` for the kernels whose device
code waits for the preceding grid (``griddepcontrol.wait``) before reading a
predecessor's output -- the coefficient pass, the row streams, the token-owner
pass and the column-slab pass -- and for the backward fn split, which waits for
the token-owner pass as its last instruction (in a ``_dep1`` record its last
CTA alone); ``False`` for the forward fn
splits and the mapping pass, which carry no such wait.  The dependents of a
kernel that releases its dependents right after its own wait (the collapse and
the backward prepare after the coefficient pass) or at its start (the
column-slab pass after the backward fn split) record ``"runtime"``: their
binding takes ``enable_pdl`` per call, and :func:`enable_pdl` leaves the
attribute off inside the measured token-count bands of ``PDL_OFF_BANDS`` (per
architecture, edge and call path; the deterministic package's bands of those
edges, measured at hidden 4096 and applied at every hidden size), where the
early launch would hold the dependent's CTAs resident while the predecessor
still runs.  The column-slab pass (every form, the fold stem
``cake_mhc_train_bwd_slab_fold`` and the reduction stem
``cake_mhc_train_bwd_slab_red``) sits on the deterministic ``K6->K7`` edge:
the token-owner pass releases the fn split at once and the fn split releases
the column-slab pass at once, so the column-slab pass may
launch before the token-owner pass ends; it waits only for the fn split, whose
last instruction waits for the token-owner pass.
``PDL_BAND_OVERRIDES`` holds this package's own bands, measured on its kernels
per architecture, SM count and hidden size (the route plan passes the device's
SM count): a cell replaces the ``PDL_OFF_BANDS`` cell of its edge and path for
the launches its key matches, the most specific key first.  On B200 with 148
SMs the collapse (forward) and the backward prepare (checkpointed backward) are
off in (2944, 3456] tokens as well, where the mapping pass runs 24 to 27 token
tiles, and the column-slab pass (checkpointed backward) has its own bands per
hidden size; on GB200 (sm_100a with 152 SMs) the collapse and the backward
prepare are off in (2944, 3584] tokens, 24 to 28 token tiles, and the
column-slab pass has its own bands per hidden size; on GB300 with 152 SMs the
column-slab pass (checkpointed backward) has its own bands per hidden size;
on sm_107a the column-slab pass keeps the attribute on at every token count
and SM count (hidden 4096: a cell without a band in place of the
deterministic column slab's checkpointed-backward band); every other board
keeps ``PDL_OFF_BANDS``.

Pre handoff (``HANDOFF_KINDS``, :func:`handoff_hidden_sizes`: hidden 5120 on
sm_100a / sm_103a / sm_107a): ``fwd_prepare_handoff_h5120`` is ``fwd_prepare_h5120``
with ``fwd_collapse__h5120`` replaced by ``fwd_collapse__pi_pn__h5120`` (it
reads ``pre_in`` in place of the coefficient pass's ``pre`` and writes
``pre_next``); ``bwd_finish_handoff_h5120`` is ``bwd_finish_h5120`` with each
``bwd_token__<form>__h5120`` replaced by ``bwd_token__<form>_ho__h5120`` (the
base record with ``pre_in``, ``dpre_next`` and ``dpre_in`` after the parameter
record; same grid, block and selection) and without the warp-3 arrival form
``bwd_slab_fold__dynr_os_late_cf_w3__h5120``, its EVICT_NORMAL form
``bwd_slab_fold__dynr_os_en_late_cf_w3__h5120`` and the slot-drop copy
``bwd_slab_fold__dynr_os_dl__h5120`` (sm_100a): its column slab reads no cell
of ``BWD_SLAB_ARRIVAL_OVERRIDES`` and none of the sm_100a cells of
``BWD_SLAB_SLOT_L2_OVERRIDES`` / ``BWD_SLAB_SLOT_DROP_OVERRIDES``
(``BWD_SLAB_SLOT_KINDS``), and runs ``dynr_os__h5120`` where
``bwd_finish_h5120`` runs those forms (the sm_103a two-size record
``bwd_slab_fold__lpt_en_srs__h5120`` and its fn split
``fn_split_atomic__tv128_dep_srs__h5120`` are on both routes, in the same
band); ``collapse_forward_h5120`` is one
record on sm_100a / sm_103a (``collapse_fwd__h5120``: own library stem, no
workspace; the per-call PDL attribute on its own edge ``K4->C``, no band), and
``collapse_backward_h5120`` there is selected by the token count
(``rows_between``).  On sm_100a it holds six records:
``collapse_bwd__vjpwa_sp4_mb4__h5120__le30`` up to 30 tokens,
``collapse_bwd__vjpwd_sp4_mb4__h5120`` from 31 to 37 tokens,
``collapse_bwd__vjpwa_sp4_mb4__h5120__gt37_le215`` from 38 to 215 tokens
(the ``_vjpwa_sp4_mb4`` and ``_vjpwd_sp4_mb4`` libraries, each band under
its own record name and rule),
``collapse_bwd__vjpwa_sp2_mb4__h5120__le1023`` (the ``_vjpwa_sp2_mb4``
library under its own record name and rule) from 216 to 1023 tokens,
``collapse_bwd__vjpwa_pf0__h5120`` from 1024 to 6143 tokens and
``collapse_bwd__vjpwd__h5120`` from 6144 tokens (own library stems, no
workspace).  On sm_103a it holds eight:
``collapse_bwd__vjpwa_sp4_mb4__h5120__le30`` up to 30 tokens,
``collapse_bwd__vjpwd_sp4_mb4__h5120__gt30_le38`` from 31 to 38 tokens,
``collapse_bwd__vjpwa_sp4_mb4__h5120__gt38_le215`` from 39 to 215 tokens,
the ``_vjpwa_sp2_mb4`` library from 216 to 247 and from 320 to 1023 tokens
under the record names ``collapse_bwd__vjpwa_sp2_mb4__h5120__le247`` and
``collapse_bwd__vjpwa_sp2_mb4__h5120__gt319_le1023``, the
``collapse_bwd__h5120`` library (own library stem, no workspace) from 248 to
319 tokens under the record name ``collapse_bwd__h5120__le319``, the
``collapse_bwd__vjpwa_pf0__h5120`` library from 1024 to 8191 tokens under the
record name ``collapse_bwd__vjpwa_pf0__h5120__gt1023_le8191``, and the
``collapse_bwd__vjpwd__h5120`` library from 8192 tokens under the record name
``collapse_bwd__vjpwd__h5120__gt8191``.  ``_vjpwa_pf0`` is the one-CTA VJP
that prefetches its own token's ``dU`` and ``X`` rows into L2 and then fills
its shared-memory stage by ``cp.async`` (grid T, 51456 bytes of dynamic
shared memory, as ``collapse_bwd__h5120``); ``_vjpwd`` is the one-CTA VJP
without the stage (each warp loads its ``dU`` and ``X`` words from global
memory into registers; 256 bytes of dynamic shared memory hold the partial
sums; grid T).  The split VJPs (grid 4 T / 2 T, 20736 / 30976 bytes of
dynamic shared memory) and ``_vjpwd_sp4_mb4``, the four-CTA split without
the shared-memory stage (256 bytes of dynamic shared memory), give the same
outputs bit for bit as the three one-CTA VJPs.  On sm_107a
the three collapse records are that architecture's own forms, with the same
outputs bit for bit:
``fwd_collapse__m2_pi_pn__h5120`` and ``collapse_fwd__m2__h5120`` take two
sub-tokens per thread group and trip (``rows_per_cta`` 4: half the CTAs of the
sm_100a / sm_103a records), and ``collapse_bwd__vjpwa_pfq2__h5120`` fills the
VJP's shared-memory stage by ``cp.async`` as ``_vjpwa_pf0`` does but
prefetches a later token's rows into L2 (the same grid and dynamic shared
memory).  On sm_107a
``collapse_forward_h5120`` holds three records selected by the token count
(``rows_between``): ``collapse_fwd__m2__h5120`` up to 2047 tokens,
``collapse_fwd__m2_xhnone_rv__h5120`` from 2048 to 6655 tokens and
``collapse_fwd__m2_xhnone__h5120`` from 6656 tokens.  ``_m2_xhnone`` is the
same form reading ``X`` without the L2 evict-first policy, and
``_m2_xhnone_rv`` the ``_m2_xhnone`` form whose CTAs take the trips in reverse
launch order (all three: the same outputs bit for bit, grid and launch facts;
the same PDL edge ``K4->C``).  On sm_107a ``collapse_backward_h5120`` holds
four records selected by the token count (``rows_between``):
``collapse_bwd__vjpwa_sp4_mb4__h5120`` up to 215 tokens,
``collapse_bwd__vjpwa_sp2_mb4__h5120`` from 216 to 383 tokens,
``collapse_bwd__vjpwa__h5120`` from 384 to 640 tokens and
``collapse_bwd__vjpwa_pfq2__h5120`` from 641 tokens.  ``_vjpwa`` is the same
VJP without the L2 prefetch (the same grid, dynamic shared memory and launch
facts), and ``_vjpwa_sp4_mb4`` / ``_vjpwa_sp2_mb4`` the ``_vjpwa`` VJP split
over four / two CTAs a token, each on a quarter / half of the streams (grid
4 T / 2 T, 20736 / 30976 bytes of dynamic shared memory); all four give the
same outputs bit for bit (``_vjpwa_sp4_mb4`` and ``_vjpwa_sp2_mb4`` run on
sm_100a / sm_103a too, above).  At hidden 5120 on sm_107a the token owner's
programs of record are ``ao22_rae7_pd1_ntr_iu`` for
R <= 8 and ``dot_ao8_l2l_iu`` above (``H_TABLES[5120]``), the ``_iu`` forms of
``ao22_rae7_pd1_ntr`` and ``dot_ao8_l2l`` in ``bwd_finish`` and
``bwd_finish_handoff`` (the same outputs bit for bit: the idle lanes of the
coefficient backward divide ``1.0`` in place of ``0``, so their quotients stay
off the division's slow path; the grid and launch facts of the forms they
extend); ``bwd_token__ao22_rae7_pd1_ntr__h5120`` and its handoff twin ship on
sm_100a / sm_103a.
"""

from __future__ import annotations

import functools
import heapq
import math
from typing import Any, Optional, Sequence

# Filled mechanically from the complete verified program bundle (the derived
# leaves ``kernel_symbol``, ``arg_plan``, ``logical`` and the launch leaves
# ``block`` / ``cluster`` / ``cooperative`` / ``dynamic_smem_bytes`` /
# ``use_pdl``); everything else is the host plan.
MODULES: dict[str, dict[str, Any]] = {
    "cake_mhc_train_fn_split": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnp"],
            ["buffer", "fnTp"],
            ["parameter", "want_t"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 256,
            "kind": "fixed",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fn_split",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fn_split",
        "logical": {
            "fn": "fn",
            "fnTp": "fnTp",
            "fnp": "fnp",
            "want_t": "want_t",
        },
        "role": "fn_split_fwd",
        "select_rule": None,
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 256,
            "kind": "fixed",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep1": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 256,
            "kind": "fixed",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep1",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep1",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep1",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep1",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep1": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 512,
            "kind": "fixed",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_t128_dep1",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_t128_dep1",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_t128_dep1",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": None,
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_st5_mb1": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 1,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_st5_mb1",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_st5_mb1",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 144384,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_st5_mb1",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "above": 0,
            "at_most": 64,
            "fit": True,
            "kind": "units_fit",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_st5_mb1_xn": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 1,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 144384,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "above": 64,
            "at_most": 6144,
            "fit": True,
            "kind": "units_fit",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_xn": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx__tk": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "tk_nsx_ct",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_xn__tk": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "tk_nsx_ct_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_ct": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_ct",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_ct",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 114816,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_ct",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_ct",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_ct_xn": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_ct_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_ct_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 114816,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_ct_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_ct_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_g2_ol2l": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_g2_ol2l",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 114944,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "tk_nsx_g2_ol2l_ct",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct_ef_cap": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct_ef_cap",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct_ef_cap",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 114944,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct_ef_cap",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "tk_nsx_g2_ol2l_ct_ef_cap",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_st5_mb1__a3": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 1,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_st5_mb1",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_st5_mb1",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 144384,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_st5_mb1",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "above": 0,
            "at_most": 64,
            "fit": True,
            "kind": "units_fit",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__ns96_g2_ol2l": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__ns96_g2_ol2l",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__ns96_g2_ol2l",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__ns96_g2_ol2l",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "ns96_g2_ol2l",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "ns96_g2_ol2l_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__ns96_g2_ol2l__tk": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__ns96_g2_ol2l",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__ns96_g2_ol2l",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__ns96_g2_ol2l",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "tk_ns96_g2_ol2l_ct",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn__tk": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "tk_ns96_g2_ol2l_ct_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__ns96_g2_ol2l_ct",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 114816,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "ns96_g2_ol2l_ct",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct_xn": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__ns96_g2_ol2l_ct_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 114816,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "ns96_g2_ol2l_ct_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_g2_ol2l__a3": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_g2_ol2l",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_st5_mb1__a7": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 1,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_st5_mb1",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_st5_mb1",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 144384,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_st5_mb1",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_st5_mb1",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_st5_mb1_xn__a7": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 1,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 144384,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_st5_mb1_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_g2_ol2l__a7": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_g2_ol2l",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_g2_ol2l",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_g2_ol2l_xn": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__nsx_g2_ol2l_xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_g2_ol2l_xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_g2_ol2l_xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_g2_ol2l_xn",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__xn__hi": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__xn",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__xn",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__xn",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "above": 32768,
            "at_most": 65536,
            "kind": "rows_between",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__hi": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "above": 65536,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__pair": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_map__pair",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__pair",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__pair",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "above": 65536,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10_tree": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10_tree",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10_tree",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10_tree",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10_tree",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st16_w4_tree": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 4,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__st16_w4_tree",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st16_w4_tree",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st16_w4_tree",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st16_w4_tree",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 12800,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st16_lp2_as_el_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10_pu4": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10_pu4",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10_pu4",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10_pu4",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10_pu4",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__lp2_w8_adj": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__lp2_w8_adj",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__lp2_w8_adj",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__lp2_w8_adj",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "lp2_w8_adj",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2_as_el_qd",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2_as_el_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__pfl2_qmt": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__pfl2_qmt",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__pfl2_qmt",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__pfl2_qmt",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "pfl2_qmt",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__g2_el": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 16,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__g2_el",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__g2_el",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 25600,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__g2_el",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "g2_el",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2_tree_asel_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__lp2_w8_adj_qe": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__lp2_w8_adj_qe",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__lp2_w8_adj_qe",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__lp2_w8_adj_qe",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "lp2_w8_adj_qe",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__rt64": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["parameter", "sinkhorn_iters"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_coef__rt64",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__rt64",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__rt64",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "sinkhorn_iters": "sinkhorn_iters",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "run_time_iters",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_collapse": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "u"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 2,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_collapse",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_collapse",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_fwd_collapse",
        "logical": {
            "T": "rows",
            "stats": "stats",
            "u": "u",
            "x": "x",
        },
        "role": "fwd_collapse",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_fwd_finish": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "b"],
            ["buffer", "stats"],
            ["buffer", "y"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 2,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 4,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_finish",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_finish",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_finish",
        "logical": {
            "T": "rows",
            "b": "b",
            "stats": "stats",
            "x": "x",
            "y": "y",
        },
        "role": "fwd_finish",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_fwd_finish__r2": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "b"],
            ["buffer", "stats"],
            ["buffer", "y"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 2,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_fwd_finish__r2",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_finish__r2",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_finish__r2",
        "logical": {
            "T": "rows",
            "b": "b",
            "stats": "stats",
            "x": "x",
            "y": "y",
        },
        "role": "fwd_finish",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__g2sm_le1024": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 2,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_prepare",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 1280,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": {
            "above": 0,
            "at_most": 1024,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__t128": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_prepare__t128",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare__t128",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 640,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare__t128",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": {
            "above": 0,
            "at_most": 8192,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__t128__a3": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_prepare__t128",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare__t128",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 640,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare__t128",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": {
            "above": 1024,
            "at_most": 8192,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__t128__a7": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_prepare__t128",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare__t128",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 640,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare__t128",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": {
            "above": 0,
            "at_most": 65536,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__gt8192": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_prepare",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 1280,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": {
            "above": 8192,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__gt65536": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_prepare",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 1280,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": {
            "above": 65536,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao15_rae8_tma_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_pair": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_pair",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_pair",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_pair",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__a3": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_tma_ntr": {
        "arches": [
            "sm_100a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_tma_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_tma_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_tma_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_tma_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8__a3": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_trows_dyn": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_trows_dyn",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 93184,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_trows_dyn",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_pair": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_pair",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_trows_dyn_pair",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 93184,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_pair",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_trows_dyn",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr__a3": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao15_rae8_tma_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr_trows_dyn": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr_trows_dyn",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao15_rae8_tma_ntr_trows_dyn",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 93184,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr_trows_dyn",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao15_rae8_tma_ntr_trows_dyn",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao22_rae7_rf3_pd1_l2l_ntr": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_rf3_pd1_l2l_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_rf3_pd1_l2l_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_rf3_pd1_l2l_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_rf3_pd1_l2l_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__a7": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_l2l": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_l2l",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_l2l",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_l2l",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_l2l",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_l2l_pair": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_l2l_pair",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_l2l_pair",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_l2l_pair",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_l2l",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr__a7": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 91136,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao15_rae8_tma_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__rt64": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["parameter", "sinkhorn_iters"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_token__rt64",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__rt64",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 71296,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__rt64",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "sinkhorn_iters": "sinkhorn_iters",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "run_time_iters",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dl": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dl",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dl",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dl",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dl",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0": {
        "arches": [
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dl_dxw_xrb_xfb_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_late": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_late",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_late",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_late",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_late",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_late_cf",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_late_cf",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_late_cf",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_late_cf",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf": {
        "arches": [
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_late_cf_fs",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf_fs",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf_fs_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_pair": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_pair",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_pair",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_pair",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_pair",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_dl",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_dl",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_dl",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_dl",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0": {
        "arches": [
            "sm_100a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_dl_dxw_xrb_xfb_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_late": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_late",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_late",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_late",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_late",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_late_sd0": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_late_sd0",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_late_sd0",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_late_sd0",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_late_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3_sd0": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3_sd0",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3_sd0",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3_sd0",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_en_late_cf_w3_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr_os": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr_os",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr_os",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr_os",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr_os_dxw_xrb_xfb_sd0": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 64,
        },
        "hidden": 4096,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr_os_dxw_xrb_xfb_sd0",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr_os_dxw_xrb_xfb_sd0",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr_os_dxw_xrb_xfb_sd0",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_dxw_xrb_xfb_sd0_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnp"],
            ["buffer", "fnTp"],
            ["parameter", "want_t"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 320,
            "kind": "fixed",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fn_split__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fn_split__h5120",
        "logical": {
            "fn": "fn",
            "fnTp": "fnTp",
            "fnp": "fnp",
            "want_t": "want_t",
        },
        "role": "fn_split_fwd",
        "select_rule": None,
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 320,
            "kind": "fixed",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep__h5120",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["buffer", "slab_cnt"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 320,
            "kind": "fixed",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
            "slab_cnt": "slab_cnt",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep_srs",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 320,
            "kind": "fixed",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep1__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep1",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 640,
            "kind": "fixed",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_t128_dep__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h5120",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 640,
            "kind": "fixed",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h5120",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep1",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 1,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 144384,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_st5_mb1",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_g2_ol2l",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10_tree",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st16_w4_tree__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 4,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st16_w4_tree",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 12800,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st16_lp2_as_el_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10_pu4",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "lp2_w8_adj",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2_as_el_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_collapse__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "u"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_collapse__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_collapse__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_fwd_collapse__h5120",
        "logical": {
            "T": "rows",
            "stats": "stats",
            "u": "u",
            "x": "x",
        },
        "role": "fwd_collapse",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_fwd_finish__w2__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "b"],
            ["buffer", "stats"],
            ["buffer", "y"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_finish__w2__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_finish__w2__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_finish__w2__h5120",
        "logical": {
            "T": "rows",
            "b": "b",
            "stats": "stats",
            "x": "x",
            "y": "y",
        },
        "role": "fwd_finish",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_fwd_finish__w1__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "b"],
            ["buffer", "stats"],
            ["buffer", "y"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 4,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_finish__w1__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_finish__w1__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_finish__w1__h5120",
        "logical": {
            "T": "rows",
            "b": "b",
            "stats": "stats",
            "x": "x",
            "y": "y",
        },
        "role": "fwd_finish",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__t160__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_prepare__t160__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare__t160__h5120",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 896,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare__t160__h5120",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr_iu",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 113664,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_trows_dyn",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dl__h5120": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dl__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dl__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dl__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dl",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120": {
        "arches": [
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf_fs_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs__h5120": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf_fs",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120": {
        "arches": [
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dl_dxw_xrb_xfb_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h5120": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_dxw_xrb_xfb_ues_srs_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["parameter", "p_big"],
            ["parameter", "rpc_small"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "lpt_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120",
        "logical": {
            "P": "lpt_parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "p_big": "lpt_big_parts",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "lpt_rows_per_chunk",
            "rpc_small": "lpt_small_rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "lpt_en_srs",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dxw_xrb_xfb_sd0_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_dl",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_dl_dxw_xrb_xfb_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_late_cf_w3",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_en_late_cf_w3",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr_os__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 80,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr_os__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr_os__h5120",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr_os__h5120",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnp"],
            ["buffer", "fnTp"],
            ["parameter", "want_t"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 448,
            "kind": "fixed",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fn_split__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fn_split__h7168",
        "logical": {
            "fn": "fn",
            "fnTp": "fnTp",
            "fnp": "fnp",
            "want_t": "want_t",
        },
        "role": "fn_split_fwd",
        "select_rule": None,
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 448,
            "kind": "fixed",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep__h7168",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["buffer", "slab_cnt"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 448,
            "kind": "fixed",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
            "slab_cnt": "slab_cnt",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep_srs",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_dep1__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 448,
            "kind": "fixed",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_dep1__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_dep1__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_dep1__h7168",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep1",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 896,
            "kind": "fixed",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_t128_dep__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h7168",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "fn"],
            ["buffer", "fnTp"],
            ["buffer", "dfn"],
            ["parameter", "accumulate"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas": 896,
            "kind": "fixed",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h7168",
        "logical": {
            "accumulate": "accumulate",
            "dfn": "dfn",
            "fn": "fn",
            "fnTp": "fnTp",
        },
        "role": "fn_split_bwd",
        "select_rule": {
            "kind": "program",
            "program": "dep1",
            "rule": "fn_split_bwd_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 1,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 144384,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_st5_mb1",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "FNP"],
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["parameter", "T"],
            ["parameter", "m_tiles"],
            ["parameter", "log2_pk"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "ctas_per_sm": 2,
            "kind": "units_bounded",
            "tile_rows": 128,
            "units_rule": "k1_units",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
        "launch": {
            "block": (192, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 115712,
            "persistent_ctas_per_sm": 2,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
        "logical": {
            "FNP": "fnp",
            "T": "rows",
            "X": "x_flat",
            "log2_pk": "log2_pk",
            "m_tiles": "m_tiles",
            "qpart": "qpart",
            "spart": "spart",
            "ticket": "ticket",
        },
        "role": "fwd_map",
        "select_rule": {
            "kind": "program",
            "program": "nsx_g2_ol2l",
            "rule": "fwd_map_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10_tree",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st16_w4_tree__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 4,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st16_w4_tree",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 12800,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st16_lp2_as_el_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "qe_mb10_pu4",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__lp2_w8_adj__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__lp2_w8_adj__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__lp2_w8_adj__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__lp2_w8_adj__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "lp2_w8_adj",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2_as_el_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_collapse__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "u"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 7,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_collapse__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_collapse__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_fwd_collapse__h7168",
        "logical": {
            "T": "rows",
            "stats": "stats",
            "u": "u",
            "x": "x",
        },
        "role": "fwd_collapse",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_fwd_finish__w2__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "b"],
            ["buffer", "stats"],
            ["buffer", "y"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 7,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_finish__w2__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_finish__w2__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_finish__w2__h7168",
        "logical": {
            "T": "rows",
            "b": "b",
            "stats": "stats",
            "x": "x",
            "y": "y",
        },
        "role": "fwd_finish",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_fwd_finish__w1__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "b"],
            ["buffer", "stats"],
            ["buffer", "y"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 7,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 4,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_finish__w1__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_finish__w1__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_finish__w1__h7168",
        "logical": {
            "T": "rows",
            "b": "b",
            "stats": "stats",
            "x": "x",
            "y": "y",
        },
        "role": "fwd_finish",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_prepare__t224__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "dy"],
            ["buffer", "b"],
            ["buffer", "x"],
            ["buffer", "stats"],
            ["buffer", "db"],
            ["buffer", "gstats"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_prepare__t224__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_prepare__t224__h7168",
        "launch": {
            "block": (224, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 1152,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_prepare__t224__h7168",
        "logical": {
            "T": "rows",
            "b": "b",
            "db": "db",
            "dy": "dy",
            "gstats": "gstats",
            "stats": "stats",
            "x": "x",
        },
        "role": "bwd_prepare",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 1,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 152576,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 1,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 152576,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8__h7168",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 1,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 154624,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h7168",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_trows_dyn",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dl__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dl__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dl__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dl__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dl",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dxw_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dl_dxw_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dxw_xrb_xfb_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dl_dxw_xrb_xfb_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dxw_xrb_xfb_ues_srs_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_dxw_xrb_xfb_ues_srs_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_late__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_late__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_late__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_late__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_late",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_srs",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_late_cf",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_late_cf_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_en_late_cf_fs_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__lpt__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["parameter", "p_big"],
            ["parameter", "rpc_small"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "lpt_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__lpt__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__lpt__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__lpt__h7168",
        "logical": {
            "P": "lpt_parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "p_big": "lpt_big_parts",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "lpt_rows_per_chunk",
            "rpc_small": "lpt_small_rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "lpt",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_dxw_xrb_xfb_sd0_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h7168": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["buffer", "dfn_slot"],
            ["buffer", "slab_cnt"],
            ["parameter", "prow"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dfn_slot": "dfn_slot",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "prow": "prow",
            "rpc": "rows_per_chunk",
            "slab_cnt": "slab_cnt",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_dl_dxw_xrb_xfb_sd0",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_slab_red__dynr_os__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dY"],
            ["buffer", "dU"],
            ["buffer", "dzp"],
            ["buffer", "fnTp"],
            ["buffer", "dX"],
            ["buffer", "tokp"],
            ["buffer", "dfn"],
            ["buffer", "param_partial"],
            ["buffer", "dscale"],
            ["buffer", "dbase"],
            ["parameter", "T"],
            ["parameter", "P"],
            ["parameter", "rpc"],
            ["parameter", "chunks"],
            ["parameter", "accumulate"],
            ["buffer", "ticket"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k7_chunks",
            "kind": "slab_chunks",
            "slabs": 112,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_slab_red__dynr_os__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_slab_red__dynr_os__h7168",
        "launch": {
            "block": (384, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 228480,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_bwd_slab_red__dynr_os__h7168",
        "logical": {
            "P": "parts",
            "T": "rows",
            "X": "x_flat",
            "accumulate": "accumulate",
            "chunks": "param_rows",
            "dU": "du",
            "dX": "dx_flat",
            "dY": "dy_flat",
            "dbase": "dbase",
            "dfn": "dfn",
            "dscale": "dscale",
            "dzp": "dzp_rows",
            "fnTp": "fnTp",
            "param_partial": "param_partial",
            "rpc": "rows_per_chunk",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_slab",
        "select_rule": {
            "kind": "program",
            "program": "dynr_os_red",
            "rule": "bwd_slab_atomic_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fwd_coef__rt64__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["parameter", "sinkhorn_iters"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__rt64__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__rt64__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__rt64__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "sinkhorn_iters": "sinkhorn_iters",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "run_time_iters",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__pfl2_qmt__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__pfl2_qmt__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__pfl2_qmt__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__pfl2_qmt__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "pfl2_qmt",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__g2_el__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 16,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__g2_el__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__g2_el__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 25600,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__g2_el__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "g2_el",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2_tree_asel_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h5120",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h5120",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "lp2_w8_adj_qe",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_bwd_token__rt64__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["parameter", "sinkhorn_iters"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__rt64__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__rt64__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 71296,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__rt64__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "sinkhorn_iters": "sinkhorn_iters",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "run_time_iters",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_l2l_iu__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_l2l_iu__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_l2l_iu__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_l2l_iu__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_l2l_iu",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fwd_coef__rt64__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["parameter", "sinkhorn_iters"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__rt64__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__rt64__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__rt64__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "sinkhorn_iters": "sinkhorn_iters",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "run_time_iters",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__pfl2_qmt__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__pfl2_qmt__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__pfl2_qmt__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__pfl2_qmt__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "pfl2_qmt",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__g2_el__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 16,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__g2_el__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__g2_el__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 25600,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__g2_el__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "g2_el",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 6400,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "st8_lp2_tree_asel_qd",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "spart"],
            ["buffer", "qpart"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "stats"],
            ["parameter", "T"],
            ["parameter", "p_k"],
            ["parameter", "t_pad"],
            ["parameter", "rms_eps"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "kind": "tiles",
            "rows_per_tile": 8,
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h7168",
        "launch": {
            "block": (128, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h7168",
        "logical": {
            "T": "rows",
            "base": "base",
            "hc_eps": "hc_eps",
            "p_k": "p_k",
            "qpart": "qpart",
            "rms_eps": "rms_eps",
            "scale": "scale",
            "spart": "spart",
            "stats": "stats",
            "t_pad": "t_pad",
        },
        "role": "fwd_coef",
        "select_rule": {
            "kind": "program",
            "program": "lp2_w8_adj_qe",
            "rule": "fwd_coef_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "fwd",
        },
    },
    "cake_mhc_train_bwd_token__rt64__h7168": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["parameter", "sinkhorn_iters"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 1,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_token__rt64__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__rt64__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 71296,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__rt64__h7168",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "sinkhorn_iters": "sinkhorn_iters",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "run_time_iters",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_l2l__h7168": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 1,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 7168,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_l2l__h7168",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_l2l__h7168",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 152576,
            "persistent_ctas_per_sm": 1,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_l2l__h7168",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_l2l",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_fwd_collapse__pi_pn__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "stats"],
            ["buffer", "u"],
            ["buffer", "pre_next"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_collapse__pi_pn__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_collapse__pi_pn__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_fwd_collapse__pi_pn__h5120",
        "logical": {
            "T": "rows",
            "pre_in": "pre_in",
            "pre_next": "pre_next",
            "stats": "stats",
            "u": "u",
            "x": "x",
        },
        "role": "fwd_collapse",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_fwd_collapse__m2_pi_pn__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "stats"],
            ["buffer", "u"],
            ["buffer", "pre_next"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 4,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_fwd_collapse__m2_pi_pn__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_fwd_collapse__m2_pi_pn__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_fwd_collapse__m2_pi_pn__h5120",
        "logical": {
            "T": "rows",
            "pre_in": "pre_in",
            "pre_next": "pre_next",
            "stats": "stats",
            "u": "u",
            "x": "x",
        },
        "role": "fwd_collapse",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_fwd__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "u"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 2,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_fwd__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_fwd__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_collapse_fwd__h5120",
        "logical": {
            "T": "rows",
            "pre_in": "pre_in",
            "u": "u",
            "x": "x",
        },
        "role": "collapse_fwd",
        "select_rule": None,
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_fwd__m2__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "u"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 4,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_fwd__m2__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_fwd__m2__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_collapse_fwd__m2__h5120",
        "logical": {
            "T": "rows",
            "pre_in": "pre_in",
            "u": "u",
            "x": "x",
        },
        "role": "collapse_fwd",
        "select_rule": {
            "above": 0,
            "at_most": 2047,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_fwd__m2_xhnone_rv__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "u"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 4,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_fwd__m2_xhnone_rv__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_fwd__m2_xhnone_rv__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_collapse_fwd__m2_xhnone_rv__h5120",
        "logical": {
            "T": "rows",
            "pre_in": "pre_in",
            "u": "u",
            "x": "x",
        },
        "role": "collapse_fwd",
        "select_rule": {
            "above": 2047,
            "at_most": 6655,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_fwd__m2_xhnone__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "u"],
            ["parameter", "T"],
            ["launch", "enable_pdl"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 5,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 4,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_fwd__m2_xhnone__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_fwd__m2_xhnone__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 0,
            "persistent_ctas_per_sm": 1,
            "use_pdl": "runtime",
        },
        "library": "cake_mhc_train_collapse_fwd__m2_xhnone__h5120",
        "logical": {
            "T": "rows",
            "pre_in": "pre_in",
            "u": "u",
            "x": "x",
        },
        "role": "collapse_fwd",
        "select_rule": {
            "above": 6655,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 51456,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 1023,
            "at_most": 6143,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__h5120__le319": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 51456,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 247,
            "at_most": 319,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120__gt1023_le8191": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 51456,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 1023,
            "at_most": 8191,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwd__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwd__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwd__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwd__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 6143,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwd__h5120__gt8191": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwd__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwd__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwd__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 8191,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_pfq2__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_pfq2__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_pfq2__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 51456,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_pfq2__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 640,
            "at_most": None,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 4,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 20736,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 0,
            "at_most": 215,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120__le30": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 4,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 20736,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 0,
            "at_most": 30,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120__gt37_le215": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 4,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 20736,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 37,
            "at_most": 215,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120__gt38_le215": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 4,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 20736,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 38,
            "at_most": 215,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 4,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 30,
            "at_most": 37,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120__gt30_le38": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 4,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 256,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 30,
            "at_most": 38,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 2,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 30976,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 215,
            "at_most": 383,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120__le1023": {
        "arches": [
            "sm_100a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 2,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 30976,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 215,
            "at_most": 1023,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120__le247": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 2,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 30976,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 215,
            "at_most": 247,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120__gt319_le1023": {
        "arches": [
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 2,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 30976,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 319,
            "at_most": 1023,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_collapse_bwd__vjpwa__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "x"],
            ["buffer", "pre_in"],
            ["buffer", "du"],
            ["buffer", "dx"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "col_split": 1,
            "grid_limit": 0,
            "grid_per_sm": 0,
            "kind": "rows_per_cta",
            "rows_per_cta": 1,
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_collapse_bwd__vjpwa__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_collapse_bwd__vjpwa__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 51456,
            "persistent_ctas_per_sm": 1,
            "use_pdl": False,
        },
        "library": "cake_mhc_train_collapse_bwd__vjpwa__h5120",
        "logical": {
            "T": "rows",
            "dpre_in": "dpre_in",
            "du": "du",
            "dx": "dx",
            "pre_in": "pre_in",
            "x": "x",
        },
        "role": "collapse_bwd",
        "select_rule": {
            "above": 383,
            "at_most": 640,
            "kind": "rows_between",
        },
        "workspace_rule": None,
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_ho__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["buffer", "pre_in"],
            ["buffer", "dpre_next"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_ho__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_ho__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_ho__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dpre_in": "dpre_in",
            "dpre_next": "dpre_next",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "pre_in": "pre_in",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_ho__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["buffer", "pre_in"],
            ["buffer", "dpre_next"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_ho__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_ho__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_ho__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dpre_in": "dpre_in",
            "dpre_next": "dpre_next",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "pre_in": "pre_in",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_ho__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["buffer", "pre_in"],
            ["buffer", "dpre_next"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["buffer", "ticket"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_ho__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_trows_dyn_ho__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 113664,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_ho__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dpre_in": "dpre_in",
            "dpre_next": "dpre_next",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "pre_in": "pre_in",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "ticket": "ticket",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_trows_dyn",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__rt64_ho__h5120": {
        "arches": [
            "sm_100a",
            "sm_103a",
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["buffer", "pre_in"],
            ["buffer", "dpre_next"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["parameter", "sinkhorn_iters"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__rt64_ho__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__rt64_ho__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 71296,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__rt64_ho__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dpre_in": "dpre_in",
            "dpre_next": "dpre_next",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "pre_in": "pre_in",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "sinkhorn_iters": "sinkhorn_iters",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "run_time_iters",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu_ho__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["buffer", "pre_in"],
            ["buffer", "dpre_next"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu_ho__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu_ho__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu_ho__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dpre_in": "dpre_in",
            "dpre_next": "dpre_next",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "pre_in": "pre_in",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "ao22_rae7_pd1_ntr_iu",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
    "cake_mhc_train_bwd_token__dot_ao8_l2l_iu_ho__h5120": {
        "arches": [
            "sm_107a",
        ],
        "arg_plan": [
            ["buffer", "X"],
            ["buffer", "dU"],
            ["buffer", "stats"],
            ["buffer", "gstats"],
            ["buffer", "scale"],
            ["buffer", "base"],
            ["buffer", "dzp"],
            ["buffer", "tokp"],
            ["buffer", "param_partial"],
            ["buffer", "pre_in"],
            ["buffer", "dpre_next"],
            ["buffer", "dpre_in"],
            ["parameter", "T"],
            ["parameter", "t_pad"],
            ["parameter", "rows_per_cta"],
            ["parameter", "hc_eps"],
            ["grid", "grid_x"],
            ["grid", "grid_y"],
            ["grid", "grid_z"],
        ],
        "ffi_entry": "run",
        "grid_rule": {
            "chunks_rule": "k6_grid",
            "ctas_per_sm": 2,
            "group_rows": 8,
            "kind": "chunks",
        },
        "hidden": 5120,
        "kernel": "cake_mhc_train_bwd_token__dot_ao8_l2l_iu_ho__h5120",
        "kernel_symbol": "kernel_cake_mhc_train_bwd_token__dot_ao8_l2l_iu_ho__h5120",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 111616,
            "persistent_ctas_per_sm": 2,
            "use_pdl": True,
        },
        "library": "cake_mhc_train_bwd_token__dot_ao8_l2l_iu_ho__h5120",
        "logical": {
            "T": "rows",
            "X": "x",
            "base": "base",
            "dU": "du",
            "dpre_in": "dpre_in",
            "dpre_next": "dpre_next",
            "dzp": "dzp",
            "gstats": "gstats",
            "hc_eps": "hc_eps",
            "param_partial": "param_partial",
            "pre_in": "pre_in",
            "rows_per_cta": "rows_per_cta",
            "scale": "scale",
            "stats": "stats",
            "t_pad": "t_pad",
            "tokp": "tokp",
        },
        "role": "bwd_token",
        "select_rule": {
            "kind": "program",
            "program": "dot_ao8_l2l_iu",
            "rule": "bwd_token_program",
        },
        "workspace_rule": {
            "kind": "regions",
            "workspace": "bwd",
        },
    },
}

# Route key -> ordered module records, per architecture.  Every route lists
# every record it may launch; ``selected_modules`` keeps exactly the records
# whose ``select_rule`` admits the call (one fn-split, one mapping-pass and one
# coefficient-pass record per forward call, one fn-split, one token-owner and
# one column-slab record per backward call: the per-T dispatch of rounds 2-7,
# keyed by the architecture through the routes and by the token count and the
# device's SM count through the rules).  The routes are the deterministic
# package's at this package's (architecture, hidden size) pairs (4096, 5120 and
# 7168 on every architecture), except ``bwd_finish``: the deterministic
# token-owner records
# (their group-row forms ``_trows_dyn`` included, on sm_100a and sm_103a at
# hidden 4096, 5120 and 7168), the atomic fn split of the architecture
# (launched after the token-owner pass, as its programmatic dependent; on
# sm_107a the ``_dep1`` form, whose last CTA alone waits; on sm_100a at every
# hidden size and on sm_103a at 4096 and 7168 the ``_dep`` record followed by its
# ``_dep1`` record, one per call by ``fn_split_bwd_program``) and the column
# slab's fold
# forms (``dynr`` and its slab-fastest copy ``dynr_os``: one per call by
# ``bwd_slab_atomic_program``; no final-reduction record): both at every hidden
# size (``__h<H>`` at 5120 and 7168) on every architecture.  On sm_100a and
# sm_103a at 4096 and 7168 a fold record is followed by its late-draw record
# (``_late``: ``BWD_SLAB_DRAW_OVERRIDES``) where the architecture has one, and the
# ``dynr_late`` record by its after-loop record (``_cf``: ``BWD_SLAB_FOLD_AT_OVERRIDES``)
# where the architecture has one (sm_100a at 4096 and 7168, sm_103a at 4096).  On sm_100a
# at 4096 the after-loop record is followed by its static-first-unit record (``_fs``:
# ``BWD_SLAB_FIRST_UNIT_OVERRIDES``), that by its EVICT_NORMAL form (``_en_late_cf_fs``:
# ``BWD_SLAB_SLOT_L2_OVERRIDES``), and ``dynr_os`` by its slot-drop copy (``_os_dl``:
# ``BWD_SLAB_SLOT_DROP_OVERRIDES``); at 7168 ``dynr`` and the after-loop record are each
# followed by their record without the dX-store delay (``_sd0``:
# ``BWD_SLAB_STORE_DELAY_OVERRIDES``), the after-loop record and its ``_sd0`` copy each by
# its EVICT_NORMAL form (``_en_late_cf`` / ``_en_late_cf_sd0``: ``BWD_SLAB_SLOT_L2_OVERRIDES``),
# then the two-size record ``lpt`` (``BWD_SLAB_LPT_OVERRIDES``).  These sm_100a copies
# (``BWD_SLAB_SLOT_KINDS``) and the 5120 ones below are on ``bwd_finish`` alone.  On sm_103a
# at 7168 ``dynr`` is followed by its slot-drop copy (``_dl``: ``BWD_SLAB_SLOT_DROP_OVERRIDES``)
# and its warp-3
# dX-store record without the dX-store delay (``_dxw_sd0``: ``BWD_SLAB_DX_STORE_OVERRIDES``
# with ``BWD_SLAB_STORE_DELAY_OVERRIDES``), that by its slot-drop copy (``_dl_dxw_sd0``:
# ``BWD_SLAB_SLOT_DROP_OVERRIDES``) and its per-box X-stage record
# (``_dxw_xrb_xfb_sd0``: ``BWD_SLAB_X_STAGE_OVERRIDES``), that by its slot-drop copy
# (``_dl_dxw_xrb_xfb_sd0``: ``BWD_SLAB_SLOT_DROP_OVERRIDES``) and its unit-end
# record (``_dxw_xrb_xfb_ues_srs_sd0``: ``BWD_SLAB_UNIT_END_OVERRIDES`` with
# ``BWD_SLAB_RESET_OVERRIDES``) and that record's EVICT_NORMAL form
# (``_en_dxw_xrb_xfb_ues_srs_sd0``: ``BWD_SLAB_SLOT_L2_OVERRIDES``), the late-draw
# record by its EVICT_NORMAL form with the count reset in the fn split
# (``_en_late_srs``: ``BWD_SLAB_SLOT_L2_OVERRIDES`` with ``BWD_SLAB_RESET_OVERRIDES``),
# and the ``_dep`` fn split by the fn split those records pair with (``_dep_srs``:
# ``fn_split_bwd_program``); at 5120 ``dynr`` is followed by the two-size record
# ``lpt_en_srs`` (``BWD_SLAB_LPT_OVERRIDES`` with ``BWD_SLAB_SLOT_L2_OVERRIDES`` and
# ``BWD_SLAB_RESET_OVERRIDES``) and the ``_dep`` fn split by ``_dep_srs``, on
# ``bwd_finish`` and on ``bwd_finish_handoff``.  On sm_100a
# at 5120 ``bwd_finish`` holds ``dynr_os`` followed by its slot-drop copy (``_os_dl``:
# ``BWD_SLAB_SLOT_DROP_OVERRIDES``) and its warp-3 arrival record (``_late_cf_w3``:
# ``BWD_SLAB_ARRIVAL_OVERRIDES``), that by its EVICT_NORMAL form (``_os_en_late_cf_w3``:
# ``BWD_SLAB_SLOT_L2_OVERRIDES``); ``bwd_finish_handoff`` holds none of the three (the
# handoff backward reads no arrival cell and no sm_100a slot cell).  On sm_107a each
# fold record is followed by its reduction form (``cake_mhc_train_bwd_slab_red__*``:
# ``BWD_SLAB_DFN``), which a call with ``accumulation="fp32"`` (the default)
# selects outside ``torch.use_deterministic_algorithms(True)``.  On
# sm_107a the ``_os`` copies run only on the boards whose cell of
# ``BWD_SLAB_ORDER_OVERRIDES`` names ``"slab"`` (212 SMs, at every hidden size);
# its other boards select ``dynr`` / ``dynr_red`` alone.
# The launch order is the route order.  A record ships for the architectures of
# its ``arches`` (the sm_103a-only forms for sm_103a alone); the device code is
# folded over those architectures.
ROUTES: dict[str, dict[str, list[str]]] = {
    "sm_100a": {
        "bwd_finish_h4096": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__a3",
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_tma_ntr",
            "cake_mhc_train_bwd_token__dot_ao8__a3",
            "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr__a3",
            "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr_trows_dyn",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn",
            "cake_mhc_train_bwd_token__rt64",
            "cake_mhc_train_fn_split_atomic__tv128_dep",
            "cake_mhc_train_fn_split_atomic__tv128_dep1",
            "cake_mhc_train_bwd_slab_fold__dynr",
            "cake_mhc_train_bwd_slab_fold__dynr_late",
            "cake_mhc_train_bwd_slab_fold__dynr_late_cf",
            "cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs",
            "cake_mhc_train_bwd_slab_fold__dynr_os",
            "cake_mhc_train_bwd_slab_fold__dynr_os_dl",
            "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0",
            "cake_mhc_train_bwd_slab_fold__dynr_os_late",
            "cake_mhc_train_bwd_slab_fold__dynr_os_late_sd0",
            "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3_sd0",
        ],
        "bwd_prepare_h4096": [
            "cake_mhc_train_bwd_prepare__g2sm_le1024",
            "cake_mhc_train_bwd_prepare__t128__a3",
            "cake_mhc_train_bwd_prepare__gt8192",
        ],
        "fwd_finish_h4096": [
            "cake_mhc_train_fwd_finish",
        ],
        "fwd_prepare_h4096": [
            "cake_mhc_train_fn_split",
            "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__a3",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct_xn",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn__tk",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l__tk",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__a3",
            "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct",
            "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct_ef_cap",
            "cake_mhc_train_fwd_coef__st16_w4_tree",
            "cake_mhc_train_fwd_coef__qe_mb10_tree",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4",
            "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__st8_lp2",
            "cake_mhc_train_fwd_coef__lp2_w8_adj",
            "cake_mhc_train_fwd_coef__rt64",
            "cake_mhc_train_fwd_collapse",
        ],
        "fwd_recompute_h4096": [
            "cake_mhc_train_fn_split",
            "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__a3",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct_xn",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_ct",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l_xn__tk",
            "cake_mhc_train_fwd_map__ns96_g2_ol2l__tk",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__a3",
            "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct",
            "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct_ef_cap",
            "cake_mhc_train_fwd_coef__st16_w4_tree",
            "cake_mhc_train_fwd_coef__qe_mb10_tree",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4",
            "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__st8_lp2",
            "cake_mhc_train_fwd_coef__lp2_w8_adj",
            "cake_mhc_train_fwd_coef__rt64",
        ],
        "bwd_finish_h5120": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h5120",
            "cake_mhc_train_bwd_token__dot_ao8__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h5120",
            "cake_mhc_train_bwd_token__rt64__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os_dl__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os_en_late_cf_w3__h5120",
        ],
        "bwd_prepare_h5120": [
            "cake_mhc_train_bwd_prepare__t160__h5120",
        ],
        "fwd_finish_h5120": [
            "cake_mhc_train_fwd_finish__w2__h5120",
        ],
        "fwd_prepare_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
            "cake_mhc_train_fwd_collapse__h5120",
        ],
        "fwd_recompute_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
        ],
        "bwd_finish_h7168": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168",
            "cake_mhc_train_bwd_token__dot_ao8__h7168",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h7168",
            "cake_mhc_train_bwd_token__rt64__h7168",
            "cake_mhc_train_fn_split_atomic__tv128_dep__h7168",
            "cake_mhc_train_fn_split_atomic__tv128_dep1__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_late__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_late_cf__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_late_cf_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__lpt__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0__h7168",
        ],
        "bwd_prepare_h7168": [
            "cake_mhc_train_bwd_prepare__t224__h7168",
        ],
        "fwd_finish_h7168": [
            "cake_mhc_train_fwd_finish__w2__h7168",
        ],
        "fwd_prepare_h7168": [
            "cake_mhc_train_fn_split__h7168",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__rt64__h7168",
            "cake_mhc_train_fwd_collapse__h7168",
        ],
        "fwd_recompute_h7168": [
            "cake_mhc_train_fn_split__h7168",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__rt64__h7168",
        ],
        "bwd_finish_handoff_h5120": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_ho__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_ho__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_ho__h5120",
            "cake_mhc_train_bwd_token__rt64_ho__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
        ],
        "collapse_backward_h5120": [
            "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120__le30",
            "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120",
            "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120__gt37_le215",
            "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120__le1023",
            "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120",
            "cake_mhc_train_collapse_bwd__vjpwd__h5120",
        ],
        "collapse_forward_h5120": [
            "cake_mhc_train_collapse_fwd__h5120",
        ],
        "fwd_prepare_handoff_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
            "cake_mhc_train_fwd_collapse__pi_pn__h5120",
        ],
    },
    "sm_103a": {
        "bwd_finish_h4096": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr",
            "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr",
            "cake_mhc_train_bwd_token__dot_ao8",
            "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr_trows_dyn",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn",
            "cake_mhc_train_bwd_token__rt64",
            "cake_mhc_train_fn_split_atomic__tv128_dep",
            "cake_mhc_train_fn_split_atomic__tv128_dep1",
            "cake_mhc_train_bwd_slab_fold__dynr",
            "cake_mhc_train_bwd_slab_fold__dynr_dl",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0",
            "cake_mhc_train_bwd_slab_fold__dynr_late",
            "cake_mhc_train_bwd_slab_fold__dynr_late_cf",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs",
            "cake_mhc_train_bwd_slab_fold__dynr_os",
        ],
        "bwd_prepare_h4096": [
            "cake_mhc_train_bwd_prepare__t128",
            "cake_mhc_train_bwd_prepare__gt8192",
        ],
        "fwd_finish_h4096": [
            "cake_mhc_train_fwd_finish",
        ],
        "fwd_prepare_h4096": [
            "cake_mhc_train_fn_split",
            "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
            "cake_mhc_train_fwd_map__nsx_st5_mb1",
            "cake_mhc_train_fwd_map__nsx_ct_xn",
            "cake_mhc_train_fwd_map__nsx_ct",
            "cake_mhc_train_fwd_map__nsx_xn",
            "cake_mhc_train_fwd_map__nsx",
            "cake_mhc_train_fwd_map__nsx_xn__tk",
            "cake_mhc_train_fwd_map__nsx__tk",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l",
            "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct",
            "cake_mhc_train_fwd_coef__qe_mb10_tree",
            "cake_mhc_train_fwd_coef__st16_w4_tree",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__qe_mb10",
            "cake_mhc_train_fwd_coef__st8_lp2",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4",
            "cake_mhc_train_fwd_coef__lp2_w8_adj",
            "cake_mhc_train_fwd_coef__rt64",
            "cake_mhc_train_fwd_collapse",
        ],
        "fwd_recompute_h4096": [
            "cake_mhc_train_fn_split",
            "cake_mhc_train_fwd_map__nsx_st5_mb1_xn",
            "cake_mhc_train_fwd_map__nsx_st5_mb1",
            "cake_mhc_train_fwd_map__nsx_ct_xn",
            "cake_mhc_train_fwd_map__nsx_ct",
            "cake_mhc_train_fwd_map__nsx_xn",
            "cake_mhc_train_fwd_map__nsx",
            "cake_mhc_train_fwd_map__nsx_xn__tk",
            "cake_mhc_train_fwd_map__nsx__tk",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l",
            "cake_mhc_train_fwd_map__tk_nsx_g2_ol2l_ct",
            "cake_mhc_train_fwd_coef__qe_mb10_tree",
            "cake_mhc_train_fwd_coef__st16_w4_tree",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__qe_mb10",
            "cake_mhc_train_fwd_coef__st8_lp2",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4",
            "cake_mhc_train_fwd_coef__lp2_w8_adj",
            "cake_mhc_train_fwd_coef__rt64",
        ],
        "bwd_finish_h5120": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h5120",
            "cake_mhc_train_bwd_token__dot_ao8__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h5120",
            "cake_mhc_train_bwd_token__rt64__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_dl__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
        ],
        "bwd_prepare_h5120": [
            "cake_mhc_train_bwd_prepare__t160__h5120",
        ],
        "fwd_finish_h5120": [
            "cake_mhc_train_fwd_finish__w2__h5120",
        ],
        "fwd_prepare_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
            "cake_mhc_train_fwd_collapse__h5120",
        ],
        "fwd_recompute_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
        ],
        "bwd_finish_h7168": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168",
            "cake_mhc_train_bwd_token__dot_ao8__h7168",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn__h7168",
            "cake_mhc_train_bwd_token__rt64__h7168",
            "cake_mhc_train_fn_split_atomic__tv128_dep__h7168",
            "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168",
            "cake_mhc_train_fn_split_atomic__tv128_dep1__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dl__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_late__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_srs__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h7168",
        ],
        "bwd_prepare_h7168": [
            "cake_mhc_train_bwd_prepare__t224__h7168",
        ],
        "fwd_finish_h7168": [
            "cake_mhc_train_fwd_finish__w2__h7168",
        ],
        "fwd_prepare_h7168": [
            "cake_mhc_train_fn_split__h7168",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h7168",
            "cake_mhc_train_fwd_coef__rt64__h7168",
            "cake_mhc_train_fwd_collapse__h7168",
        ],
        "fwd_recompute_h7168": [
            "cake_mhc_train_fn_split__h7168",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h7168",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h7168",
            "cake_mhc_train_fwd_coef__rt64__h7168",
        ],
        "bwd_finish_handoff_h5120": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_ho__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_ho__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_ho__h5120",
            "cake_mhc_train_bwd_token__rt64_ho__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep_srs__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_dep1__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_dl__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
        ],
        "collapse_backward_h5120": [
            "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120__le30",
            "cake_mhc_train_collapse_bwd__vjpwd_sp4_mb4__h5120__gt30_le38",
            "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120__gt38_le215",
            "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120__le247",
            "cake_mhc_train_collapse_bwd__h5120__le319",
            "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120__gt319_le1023",
            "cake_mhc_train_collapse_bwd__vjpwa_pf0__h5120__gt1023_le8191",
            "cake_mhc_train_collapse_bwd__vjpwd__h5120__gt8191",
        ],
        "collapse_forward_h5120": [
            "cake_mhc_train_collapse_fwd__h5120",
        ],
        "fwd_prepare_handoff_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_pu4__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
            "cake_mhc_train_fwd_collapse__pi_pn__h5120",
        ],
    },
    "sm_107a": {
        "bwd_finish_h4096": [
            "cake_mhc_train_bwd_token__ao22_rae7_rf3_pd1_l2l_ntr",
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_tma_ntr",
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__a7",
            "cake_mhc_train_bwd_token__dot_ao8_l2l",
            "cake_mhc_train_bwd_token__ao15_rae8_tma_ntr__a7",
            "cake_mhc_train_bwd_token__rt64",
            "cake_mhc_train_fn_split_atomic__tv128_t128_dep1",
            "cake_mhc_train_bwd_slab_fold__dynr",
            "cake_mhc_train_bwd_slab_red__dynr",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0",
            "cake_mhc_train_bwd_slab_fold__dynr_os",
            "cake_mhc_train_bwd_slab_red__dynr_os",
            "cake_mhc_train_bwd_slab_fold__dynr_os_dl_dxw_xrb_xfb_sd0",
            "cake_mhc_train_bwd_slab_red__dynr_os_dxw_xrb_xfb_sd0",
        ],
        "bwd_prepare_h4096": [
            "cake_mhc_train_bwd_prepare__t128__a7",
            "cake_mhc_train_bwd_prepare__gt65536",
        ],
        "fwd_finish_h4096": [
            "cake_mhc_train_fwd_finish__r2",
        ],
        "fwd_prepare_h4096": [
            "cake_mhc_train_fn_split",
            "cake_mhc_train_fwd_map__nsx_st5_mb1_xn__a7",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__a7",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l_xn",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__a7",
            "cake_mhc_train_fwd_map__xn__hi",
            "cake_mhc_train_fwd_map__hi",
            "cake_mhc_train_fwd_coef__st16_w4_tree",
            "cake_mhc_train_fwd_coef__pfl2_qmt",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__g2_el",
            "cake_mhc_train_fwd_coef__qe_mb10_tree",
            "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd",
            "cake_mhc_train_fwd_coef__lp2_w8_adj_qe",
            "cake_mhc_train_fwd_coef__rt64",
            "cake_mhc_train_fwd_collapse",
        ],
        "fwd_recompute_h4096": [
            "cake_mhc_train_fn_split",
            "cake_mhc_train_fwd_map__nsx_st5_mb1_xn__a7",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__a7",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l_xn",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__a7",
            "cake_mhc_train_fwd_map__xn__hi",
            "cake_mhc_train_fwd_map__hi",
            "cake_mhc_train_fwd_coef__st16_w4_tree",
            "cake_mhc_train_fwd_coef__pfl2_qmt",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd",
            "cake_mhc_train_fwd_coef__g2_el",
            "cake_mhc_train_fwd_coef__qe_mb10_tree",
            "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd",
            "cake_mhc_train_fwd_coef__lp2_w8_adj_qe",
            "cake_mhc_train_fwd_coef__rt64",
        ],
        "bwd_finish_h5120": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_l2l_iu__h5120",
            "cake_mhc_train_bwd_token__rt64__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr__h5120",
            "cake_mhc_train_bwd_slab_red__dynr__h5120",
            "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
            "cake_mhc_train_bwd_slab_red__dynr_os__h5120",
        ],
        "bwd_prepare_h5120": [
            "cake_mhc_train_bwd_prepare__t160__h5120",
        ],
        "fwd_finish_h5120": [
            "cake_mhc_train_fwd_finish__w1__h5120",
        ],
        "fwd_prepare_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__pfl2_qmt__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__g2_el__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
            "cake_mhc_train_fwd_collapse__h5120",
        ],
        "fwd_recompute_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__pfl2_qmt__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__g2_el__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
        ],
        "bwd_finish_h7168": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr__h7168",
            "cake_mhc_train_bwd_token__dot_ao8_l2l__h7168",
            "cake_mhc_train_bwd_token__rt64__h7168",
            "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h7168",
            "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr__h7168",
            "cake_mhc_train_bwd_slab_red__dynr__h7168",
            "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h7168",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h7168",
            "cake_mhc_train_bwd_slab_red__dynr_os__h7168",
        ],
        "bwd_prepare_h7168": [
            "cake_mhc_train_bwd_prepare__t224__h7168",
        ],
        "fwd_finish_h7168": [
            "cake_mhc_train_fwd_finish__w1__h7168",
        ],
        "fwd_prepare_h7168": [
            "cake_mhc_train_fn_split__h7168",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
            "cake_mhc_train_fwd_coef__pfl2_qmt__h7168",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__g2_el__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h7168",
            "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h7168",
            "cake_mhc_train_fwd_coef__rt64__h7168",
            "cake_mhc_train_fwd_collapse__h7168",
        ],
        "fwd_recompute_h7168": [
            "cake_mhc_train_fn_split__h7168",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h7168",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h7168",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h7168",
            "cake_mhc_train_fwd_coef__pfl2_qmt__h7168",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h7168",
            "cake_mhc_train_fwd_coef__g2_el__h7168",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h7168",
            "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h7168",
            "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h7168",
            "cake_mhc_train_fwd_coef__rt64__h7168",
        ],
        "bwd_finish_handoff_h5120": [
            "cake_mhc_train_bwd_token__ao22_rae7_pd1_ntr_iu_ho__h5120",
            "cake_mhc_train_bwd_token__dot_ao8_l2l_iu_ho__h5120",
            "cake_mhc_train_bwd_token__rt64_ho__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_t128_dep__h5120",
            "cake_mhc_train_fn_split_atomic__tv128_t128_dep1__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr__h5120",
            "cake_mhc_train_bwd_slab_red__dynr__h5120",
            "cake_mhc_train_bwd_slab_red__dynr_dxw_xrb_xfb_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_xrb_xfb_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_en_late_cf_fs_sd0__h5120",
            "cake_mhc_train_bwd_slab_fold__dynr_os__h5120",
            "cake_mhc_train_bwd_slab_red__dynr_os__h5120",
        ],
        "collapse_backward_h5120": [
            "cake_mhc_train_collapse_bwd__vjpwa_sp4_mb4__h5120",
            "cake_mhc_train_collapse_bwd__vjpwa_sp2_mb4__h5120",
            "cake_mhc_train_collapse_bwd__vjpwa__h5120",
            "cake_mhc_train_collapse_bwd__vjpwa_pfq2__h5120",
        ],
        "collapse_forward_h5120": [
            "cake_mhc_train_collapse_fwd__m2__h5120",
            "cake_mhc_train_collapse_fwd__m2_xhnone_rv__h5120",
            "cake_mhc_train_collapse_fwd__m2_xhnone__h5120",
        ],
        "fwd_prepare_handoff_h5120": [
            "cake_mhc_train_fn_split__h5120",
            "cake_mhc_train_fwd_map__nsx_st5_mb1__h5120",
            "cake_mhc_train_fwd_map__nsx_g2_ol2l__h5120",
            "cake_mhc_train_fwd_coef__st16_w4_tree__h5120",
            "cake_mhc_train_fwd_coef__pfl2_qmt__h5120",
            "cake_mhc_train_fwd_coef__st16_lp2_as_el_qd__h5120",
            "cake_mhc_train_fwd_coef__g2_el__h5120",
            "cake_mhc_train_fwd_coef__qe_mb10_tree__h5120",
            "cake_mhc_train_fwd_coef__st8_lp2_tree_asel_qd__h5120",
            "cake_mhc_train_fwd_coef__lp2_w8_adj_qe__h5120",
            "cake_mhc_train_fwd_coef__rt64__h5120",
            "cake_mhc_train_fwd_collapse__m2_pi_pn__h5120",
        ],
    },
}
# Every hidden size the registry holds records for.  An architecture serves a
# size when all five routes of that size exist (``supported_hidden_sizes``):
# every architecture serves all three.
HIDDEN_SIZES: tuple[int, ...] = (4096, 5120, 7168)

# One verified build per architecture: B200 (``sm_100a``), B300 (``sm_103a``)
# and R200 (``sm_107a``).  Every architecture is compiled with its exact
# ``-gencode`` flag set (``build.json`` ``arch_flags``); there is no family
# fallback.
ARCHES = ("sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY: dict[tuple[int, int], str] = {
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (10, 7): "sm_107a",
}
KINDS = ("fwd_prepare", "fwd_recompute", "fwd_finish", "bwd_prepare", "bwd_finish")
# The routes of the pre handoff (a sublayer collapses its streams with the ``pre``
# of the previous sublayer, ``pre_in``, and hands its own ``pre`` on as
# ``pre_next``), served at the hidden sizes of :func:`handoff_hidden_sizes`:
# ``fwd_prepare_handoff`` (``fwd_prepare`` with the collapse that reads ``pre_in``
# and writes ``pre_next``), ``bwd_finish_handoff`` (``bwd_finish`` with the
# token-owner forms that take ``pre_in`` and the incoming ``dpre_next`` and store
# ``dpre_in``, and without the column slab's warp-3 arrival record:
# ``BWD_SLAB_ARRIVAL_KINDS``) and the standalone collapse ``collapse_forward`` /
# ``collapse_backward`` (no parameters, no workspace).  ``fwd_recompute``,
# ``fwd_finish`` and ``bwd_prepare`` serve both contracts.
HANDOFF_KINDS = (
    "fwd_prepare_handoff",
    "bwd_finish_handoff",
    "collapse_forward",
    "collapse_backward",
)
# The routes that hold a caller-owned workspace, by the ``workspace`` name of
# their records' ``workspace_rule``.
WORKSPACE_OF_KIND: dict[str, str] = {
    "fwd_prepare": "fwd",
    "fwd_recompute": "fwd",
    "bwd_finish": "bwd",
    "fwd_prepare_handoff": "fwd",
    "bwd_finish_handoff": "bwd",
}

# Model constants the kernels are built for (``_static_`` dimensions).
STREAMS = 4
# The hidden size of record and its flattened token; every record names its own
# hidden size (``record["hidden"]``, one of ``HIDDEN_SIZES``) and the rules take
# it as their last argument (default ``HIDDEN``).
HIDDEN = 4096
HIDDEN_TOTAL = 16384  # the flattened token: 4 streams x 4096
MAPPING_ROWS = 24  # 4 pre logits + 4 post logits + 16 Sinkhorn logits
N_PAD = 32  # mapping rows padded to the tensor-core N of the mapping GEMMs
PIECES = 3  # BF16 pieces of an FP32 operand (exact three-way split)
SLAB_D = 64  # columns per stream of one column-slab unit of the backward
TILE_T = 128  # token tile of the forward mapping pass (``T_pad`` granularity)
SLAB_TILE_T = 64  # token tile of the column-slab pass
RMS_EPS = 1e-5
HC_EPS = 1e-6
SINKHORN_ITERS = 20
# The Sinkhorn iteration counts a call may ask for: 1 .. SINKHORN_ITERS_MAX.  The count of record
# (SINKHORN_ITERS) runs the compiled programs, whose chain is unrolled; every other count runs the
# run-time-count records (``select_rule`` kind ``run_time_iters``), which take the count as their
# ``sinkhorn_iters`` kernel argument and were built for at most SINKHORN_ITERS_MAX (the token-owner
# pass keeps the 2 x count - 1 normalisation steps of its forward replay in shared memory).
SINKHORN_ITERS_MAX = 64

# Per-token records (FP32 columns).  ``stats`` is retained between the forward
# and the backward (256 bytes per token); ``gstats`` is written by
# ``bwd_prepare`` (128 bytes per token).
STATS_COLS = 64
GSTATS_COLS = 32
TOKP_COLS = 24
DZP_COLS = 96  # three BF16 pieces of dz' = dz * r, 32 columns each
PARAM_COLS = 32
PARAM_ROW_COLS = PARAM_COLS  # a group row: one FP32 word per parameter column, as a per-CTA row
TOKEN_GROUP = 8  # tokens per group row
# TICKET_WORDS: one 256-byte region of uint32 per workspace, zero on first use; the opt-in ticket schedule of the
# mapping pass (forward) and the column-slab forms (backward) draw their units from word 0 (the static-first-unit
# folds dynr_late_cf_fs and dynr_en_late_cf_fs all but each CTA's first), the group-row token owner (backward) its
# groups after the first wave
# from word 32, and each leaves its word 0 again; the static forms leave them unread
TICKET_WORDS = 64
# SLAB_CNT_WORDS: the column slab's arrival counts, zero on first use.  The grid fold counts the grid's finished units
# on word 0 and the CTAs past the wait for them on word 1, and the last CTA of each such launch leaves both 0
# again; the after-loop folds (``dynr_late_cf`` with its copies ``_fs`` and ``_sd0``, and ``dynr_os_late_cf_w3``,
# whose spare warp 3 makes each unit's arrival, and their EVICT_NORMAL forms ``_en`` on sm_100a) count each column
# slab's arrived units on its own word (0 to
# H / 64 - 1), and the slab's last unit leaves it 0 again (the reduction forms of sm_107a leave every word unread).
# The grid fold without departures (``_srs``, sm_103a: ``dynr_dxw_xrb_xfb_ues_srs_sd0__h7168``, its ``_en`` form and
# ``dynr_en_late_srs__h7168`` at hidden 7168, ``lpt_en_srs__h5120`` at hidden 5120) counts the grid's finished units
# on word 127 alone and resets no word: word 127 keeps the unit count of the last such launch, the fn split paired
# with it (``dep_srs__h7168`` / ``dep_srs__h5120``) stores 0 there before the next such launch reads it, and no other
# program reads word 127 (the after-loop folds use words 0 to H / 64 - 1, at most 111).
SLAB_CNT_WORDS = 128
STATS_LAYOUT: dict[str, tuple[int, int]] = {
    "r": (0, 1),
    "z": (1, 25),
    "pre": (25, 29),
    "post": (29, 33),
    "C": (33, 49),
    "pad": (49, 64),
}
GSTATS_LAYOUT: dict[str, tuple[int, int]] = {
    "dpost": (0, 4),
    "dC": (4, 20),
    "pad": (20, 32),
}
TOKP_LAYOUT: dict[str, tuple[int, int]] = {
    "r": (0, 1),
    "c_t": (1, 2),
    "pre": (2, 6),
    "C": (6, 22),
    "pad": (22, 24),
}
PARAM_LAYOUT: dict[str, tuple[int, int]] = {
    "da_sum": (0, 24),
    "dscale_terms": (24, 27),
    "pad": (27, 32),
}

# The caller-owned workspaces (``workspace_rule`` kind ``regions``): ordered
# regions, each rounded up to 256 bytes; a shape entry that is a string names
# a host-plan quantity of ``host_plan`` (``t_pad``, ``p_k``, ``param_dim0``,
# ``param_dim1``, ``slot_parts``, ``n`` = 4 H, the flattened token of the
# call's hidden size H).
# The ticket region comes first: its offset is 0 for every token count, so a
# buffer that serves several token counts (a caller buffer sized by
# ``workspace_bytes_upto``, a default workspace of a token-count bucket, a CUDA
# Graph captured at a smaller T) keeps its ticket words where the previous call
# left them -- zero -- instead of reading them from bytes another token count's
# layout used for partials or records.  ``fwd`` is the deterministic package's.
# ``bwd`` puts the column slab's arrival counts (``slab_cnt``, SLAB_CNT_WORDS
# uint32, of which the grid fold uses two, the grid fold without departures
# (``_srs``) word 127 alone and the after-loop folds
# ``dynr_late_cf`` (with its copies ``_fs`` and ``_sd0``) and ``dynr_os_late_cf_w3``
# (and their ``_en`` forms) one per column slab, H / 64) right after the ticket region, at offset
# 256 for every token count and hidden size, so the first 768 bytes of a
# backward buffer hold every word a call must find zero.  A call leaves them
# zero but ``slab_cnt`` word 127 (byte 764): a grid fold without departures
# leaves there the unit count of its launch, which no other program reads, and
# the fn split paired with it (``_srs``) stores 0 there before the next such
# fold reads it.  The
# deterministic package's regions follow (``fnTp``, ``dzp``, ``tokp`` and the
# parameter region ``param_partial``: the per-CTA partials ``[G6, 32]``, or the
# group rows ``[32, ceil(T / 8)]`` inside ``BWD_ROW_BANDS``), each 512 bytes
# past its deterministic offset; the last region is the column slab's per-chunk
# FP32 ``dfn`` slots (``dfn_slot``, ``slot_parts x 24 x n`` with ``slot_parts =
# min(32, ceil(T / 64))``, at least the token-holding chunks of either
# column-slab geometry; a launch of ``P`` chunks uses its first ``P x 24 x n``
# values as ``[P, 24, n]``: the units' FP32 sums), which a fold record folds
# into ``dfn`` (the grid fold once every unit has stored its slots; the
# after-loop folds ``dynr_late_cf`` (with its copies ``_fs`` and ``_sd0``) and
# ``dynr_os_late_cf_w3`` (and their ``_en`` forms) each column slab in the CTA that ran the
# slab's last unit, once the slab's units have stored theirs; the reduction
# forms of sm_107a add each unit's sums into ``dfn`` and leave ``dfn_slot`` and
# ``slab_cnt`` unread; the slot-drop records (``_dl``: ``dynr_dl_dxw_sd0__h7168``,
# ``dynr_dl_dxw_xrb_xfb_sd0__h7168`` and ``dynr_dl__h7168`` on sm_103a,
# ``dynr_os_dl`` and ``dynr_os_dl__h5120`` on sm_100a) drop the
# slot lines they have folded from the L2, so their contents after such a launch are
# indeterminate: every launch writes its slots before it reads them, and the
# region's 256-byte offset keeps every 128-byte line whole).  The slot region depends on
# the token count alone, never on the two-size screen, so the workspace envelope
# never runs that screen.  A deterministic backward workspace does not serve
# this package.
WORKSPACE_REGIONS: dict[str, list[dict[str, Any]]] = {
    "fwd": [
        {"dtype": "uint32", "name": "ticket", "shape": [64]},
        {"dtype": "bfloat16", "name": "fnp", "shape": [3, 32, "n"]},
        {"dtype": "float32", "name": "spart", "shape": ["p_k", "t_pad", 24]},
        {"dtype": "float32", "name": "qpart", "shape": ["p_k", "t_pad"]},
    ],
    "bwd": [
        {"dtype": "uint32", "name": "ticket", "shape": [64]},
        {"dtype": "uint32", "name": "slab_cnt", "shape": [128]},
        {"dtype": "bfloat16", "name": "fnTp", "shape": [3, "n", 32]},
        {"dtype": "bfloat16", "name": "dzp", "shape": ["t_pad", 96]},
        {"dtype": "float32", "name": "tokp", "shape": ["t_pad", 24]},
        {
            "dtype": "float32",
            "name": "param_partial",
            "shape": ["param_dim0", "param_dim1"],
        },
        {"dtype": "float32", "name": "dfn_slot", "shape": ["slot_parts", 24, "n"]},
    ],
}
# Scalar values a record fixes itself (the launch policy of a stage record):
# the forward fn split of each hidden size writes the forward operand layout
# (``want_t = 0``).  The atomic fn splits take no ``want_t``: they write the
# transposed layout of the backward only.
RECORD_SCALARS: dict[str, dict[str, int]] = {
    "cake_mhc_train_fn_split": {
        "want_t": 0,
    },
    "cake_mhc_train_fn_split__h5120": {
        "want_t": 0,
    },
    "cake_mhc_train_fn_split__h7168": {
        "want_t": 0,
    },
}
# Logical argument names the public API binds; every module record maps its
# kernel parameter names onto this vocabulary (``record["logical"]``).  The
# ``*_flat`` names are the ``[T, 4 H]`` views of the ``[T, 4, H]`` tensors
# (the tensor-core kernels describe them as two-dimensional); ``dzp_rows`` is
# the first ``T`` rows of the padded ``dzp`` region.  The deterministic
# vocabulary without ``dfn_part``, then the column slab's own names: the
# workspace regions ``dfn_slot`` and ``slab_cnt``, the scalars of the two-size
# geometry (``lpt_*``), the parameter rows the slab folds (``param_rows``:
# ``chunks``, or ``groups`` for the group rows) and their layout (``prow``).
LOGICAL_TENSORS = (
    "x",
    "x_flat",
    "fn",
    "fnp",
    "fnTp",
    "scale",
    "base",
    "u",
    "stats",
    "b",
    "y",
    "dy",
    "dy_flat",
    "db",
    "gstats",
    "du",
    "dx_flat",
    "dzp",
    "dzp_rows",
    "tokp",
    "param_partial",
    "spart",
    "qpart",
    "ticket",
    "dfn",
    "dscale",
    "dbase",
    "pre_in",
    "pre_next",
    "dpre_next",
    "dpre_in",
    "dx",
    "dfn_slot",
    "slab_cnt",
)
LOGICAL_SCALARS = (
    "rows",
    "t_pad",
    "m_tiles",
    "log2_pk",
    "p_k",
    "parts",
    "rows_per_chunk",
    "chunks",
    "rows_per_cta",
    "groups",
    "rms_eps",
    "hc_eps",
    "sinkhorn_iters",
    "want_t",
    "accumulate",
    "lpt_parts",
    "lpt_rows_per_chunk",
    "lpt_big_parts",
    "lpt_small_rows_per_chunk",
    "param_rows",
    "prow",
)
# The host-rule table the kernels' test references and this registry are
# checked against (the same rows, in the same column order).
RULES_SM_COUNTS = (148, 152, 208, 216)
# The (architecture, SM count) boards of record: B200, GB300, the two R200 boards.
RULES_BOARDS = (("sm_100a", 148), ("sm_103a", 152), ("sm_107a", 208), ("sm_107a", 216))
RULES_T_VALUES = (
    0, 1, 2, 3, 7, 63, 64, 65, 127, 128, 129, 255, 1000, 1024, 2049, 4096, 8192,
    14928, 15288, 15566, 15590, 16114, 16132, 16164, 16263, 20001, 32768, 65536,
)  # fmt: skip


# ----------------------------------------------------------------------------
# Host rules (integer arithmetic only; valid for T >= 1).  These are the
# deterministic package's rules verbatim (the text of record shared with the
# kernels' test references): a change here is a change of the work partition.
# The exception is :data:`BWD_SLAB_LPT`, :data:`BWD_SLAB_LPT_HIDDEN`,
# :data:`BWD_SLAB_ORDER`, :data:`BWD_SLAB_ORDER_OVERRIDES`,
# :data:`BWD_SLAB_LPT_OVERRIDES`, :func:`lpt_chunks`, :func:`bwd_slab_order`,
# :func:`bwd_slab_atomic_program` and :func:`slab_plan`, this package's own
# column-slab rule: a list-scheduling screen in floating point with the result
# of the column slab's kernel-test screen (not its text: _lpt_makespan takes
# runs of equal units, the unit-by-unit schedule bit for bit), calibrated per
# architecture by BWD_SLAB_LPT at hidden 4096 and per architecture and hidden
# size by BWD_SLAB_LPT_HIDDEN at 5120 and 7168, and the unit order of
# BWD_SLAB_ORDER per hidden size and architecture; a board (architecture, SM
# count, hidden size) with a cell of BWD_SLAB_LPT_OVERRIDES or
# BWD_SLAB_ORDER_OVERRIDES reads that cell instead (a band of the former may
# name one geometry, which lpt_chunks takes without the screen).  So is
# :data:`BWD_SLAB_PARTS_OVERRIDES` with :func:`bwd_slab_parts`: k7_chunks with
# an architecture (the board; host_plan and slab_plan pass it) takes the part
# count its cell names in place of the screen, and without one it is the
# deterministic package's rule.


# Rounds 2-7: the per-architecture dispatch of record. sm_103a (GB300) carries the forms paired on GB300 in
# two sessions; sm_100a (B200) carries the forms the cross-architecture pairs kept on B200 (the "last paired-and-kept
# form"); sm_107a (R200, the 3186-MHz HBM class of record) carries the forms its class-of-record sessions kept there.
# Every table below is keyed by the architecture so that the nine copies of this text, the registry and the
# rules table branch in one place; a missing architecture is an error, never a default.
#
# PK_BANDS: (above, at_most, P_K) overrides of the cost model's P_K; on sm_103a P_K = 16 for 8192 < T <= 16384 (the
# model's P_K = 8 leaves 6-7 units per SM, fill 0.88-0.96; 12-13 half units fill 0.95-0.98: K2 0.917-0.959 of
# production, forward kernel-row sum with the kept K1 form 0.906-0.939 of cake_r1 on the eight rows). P_K = 32 at
# T <= 1216 and P_K = 16 at T = 4096 were measured and dropped (the K1 partial fold costs more than K2 gains); the
# P_K-16 reading of the ld_group form at 32768 (one session) is information for a later round.
# On sm_100a the band is REVERT-ON-ARCH (the st3ts @ P_K 16 band rows 14928-15590 slower beyond
# spread in both sessions) and on sm_107a the P_K rule stays cake_r1's (st3ts / pk16 REVERT) -> the cost
# model's P_K everywhere there.
PK_BANDS = {"sm_100a": (), "sm_103a": ((8192, 16384, 16),), "sm_107a": ()}
# FN_SPLIT_PROGRAM: the fn split's program per architecture AND route (T-independent; the pair is indexed by the
# kernel's ``want_t``: [0] = the forward operand layout "fnp" of fwd_prepare / fwd_recompute, [1] = the transposed
# layout "fnTp" of bwd_finish). "b16" = the cake_r1 production store path (one 2-byte store per k of the transposed
# layout), "tv128" = t_store="v128" (16-byte coalesced fnTp stores; bitwise). The two layouts run the same binary, and
# the gain is the fnTp route's alone: on GB300 fnTp 1.077-1.096 of production in two sessions (13 / 13 rows) while the
# fnp rows read <= 1.000 in both (0 / 13 > 1.000); on B200 fnTp 1.072-1.086 (13 / 13 in s1, the four anchor T
# in s2) while the fnp rows read <= 1.000: sm_100a and sm_103a dispatch tv128 on the fnTp route and retain
# cake_r1's production on the fnp route (the fallback per route). sm_107a: the same split
# (a5d, two class-of-record sessions: fnTp tv128 / production 0.9242-0.9431 and 0.9244-0.9390 on 13 / 13 rows,
# every control valid, beyond spread; fnp: no valid row faster in either session, 1.0000-1.0200 / 1.0000-1.0238 ->
# tv128 on both routes is forbidden; the KEEP on the fnp route was one session), refined on the fnTp route to
# "tv128_t128" = t_store="v128" on 128-thread CTAs (threads=128: the tv128 map in twice as many, half-sized CTAs,
# grid 512; bitwise): ON tv128 it reads 0.9507-0.9630 / 0.9512-0.9634 at the 13 T in two R200 class-of-record sessions
# on two nodes, entirely below tv128's paired spread at every T, controls 1.000-1.003 (64-thread CTAs and 4-row lanes
# win too, 32-thread CTAs lose). The fnp route of sm_107a keeps the production program; sm_100a / sm_103a keep tv128
# (the 128-thread form is no entry there).
FN_SPLIT_PROGRAM = {
    "sm_100a": ("b16", "tv128"),
    "sm_103a": ("b16", "tv128"),
    "sm_107a": ("b16", "tv128_t128"),
}
# FN_SPLIT_GRID: the launch grid per fn-split program (both layouts launch the same count; T-independent): 256 CTAs of
# 256 threads for "b16" / "tv128", 512 CTAs of 128 threads for "tv128_t128" -- what mhc_det_fn_split.grid_for_symbol
# returns for the entry's symbol and the kernel-tests launch passes.
FN_SPLIT_GRID = {"b16": 256, "tv128": 256, "tv128_t128": 512}
# FWD_MAP_BANDS: (above, at_most, program) of the mapping pass by token count (at_most None = unbounded); outside every
# band the production form FWD_MAP_PRODUCTION ("ss_st4": a_path="ss", 4 stages). Every form below is EXACT: the
# chunk's second stage issues [b1; b3] as ONE N64 MMA into the adjacent TMEM pair of the layout [big_0 | small | big_1]
# (n_stack="exact"); production's accumulator chains, promotion and Kahan order, hence BITWISE production at the same
# P_K on all 13 T and every gate T. On sm_103a: "nsx" for 1 <= T <= 8191 at the host rule's
# P_K (faster than production on every row in two 13-row sessions on two nodes: 0.9623 / 0.9604 at 1024, 0.9806 /
# 0.9825 at 4096; 4096 keeps nsx: the ld_group / out_l2 forms read 1.0040 / 1.0098 and 0.9945 /
# 1.0003 of nsx there) and "nsx_g2_ol2l" (ld_group=2: the load warp frees and issues two adjacent 64-k stages
# together; out_l2="evict_last" on the spart / qpart stores the coefficient pass reads next) for every T >= 8192: vs
# production 0.9510 / 0.9449 at 32768 and 0.9466 / 0.9395 at 65536 on two nodes, nsx16 / g2_ol2l 1.022-1.087 on 8192
# and the eight P_K-16 band rows -- production and the "production at 32768 /
# 65536" leave the sm_103a table. The ns96 family (n_stack="all", incl. the early_tma forms) is a changed FP32
# grouping, gate-passing but not bitwise vs production, FAILS G1 T = 2433 cancel_delta dscale on 152 SMs
# and is out of every table; every early_tma form (fenced or not) is EXCLUDED from every table: racecheck
# does not complete on it (cfg 49: not completed in 3600 s at T = 129 while the knob-off forms complete in 5 s);
# st3ts (a_path="st", stages=3; exact) is no longer routed. sm_100a ADOPTS the same three-form rule
# (two valid sessions on two B200 nodes, vs production: nsx_st5_mb1 (45) 0.9454 / 0.9426 at 1024
# and 0.9495 / 0.9542 at 1152, nsx (39) 0.9829 / 0.9835 at 4096, nsx_g2_ol2l (54) 0.9292 / 0.9345 at 8192,
# 0.9032-0.9611 on the band rows 14928-16263, 0.8947 / 0.9014 at 32768, 0.9031 / 0.9094 at 65536 -- every row >= 1 %
# in both sessions; the 8191 boundary rests on 4096 -> 39 and 8192 -> 54 on both architectures). sm_107a ADOPTS the
# three-form rule in its own reading (two class-of-record sessions, bitwise vs production
# at the same P_K, controls 0.9962-1.0039): "nsx_st5_mb1" (47) where the K units fit the SM count (8 / 8 fit rows
# >= 1 % in both sessions, 0.9143-0.9535 / 0.9103-0.9608; 1024 0.9309 / 0.9311), "nsx_g2_ol2l" (56) on every other
# row up to 32768 tokens (4096 0.9451 / 0.9482 -- the 4096 -> nsx reading of sm_100a / sm_103a does not transfer:
# nsx reads 0.9911 / 0.9935 there --, 8192 0.9600 / 0.9672, the band rows 0.9293-0.9861 / 0.9432-0.9881, 32768
# 0.9723 / 0.9589) and cake_r1's production "ss_st4" above 32768 (65536: 56 reads 0.9911 / 0.9710 and nsx 0.9946 /
# 0.9954 -> no adoption, the threshold); 12 changed rows (every T of record but 65536).
FWD_MAP_PRODUCTION = "ss_st4"
FWD_MAP_BANDS = {
    # sm_100a routes the wider-N stacked form "ns96_g2_ol2l" (CONFIGS 57: [b1; b2; b3] as ONE N96 operand, 4 MMAs per stage,
    # ld_group 2, out_l2 evict_last; gate-passing, not bitwise: the FP32 grouping of z changes; G1-G7 / G11 and the T 2433 seed
    # sets PASS on sm_100a) on every row to 8192 tokens whose K units do not fit the SM count; where they fit, FWD_MAP_FIT keeps
    # "nsx_st5_mb1" (1024 / 1152 and the P_K-8 fit segment, where the stacked form reads 1.04-1.06 of it). It reads 0.93-0.97 of
    # "nsx" on the non-fit rows below 8192 and 0.95 of "nsx_g2_ol2l" at 8192 on B200; above 8192 the exact "nsx_g2_ol2l" form (on
    # the 14928-16263 rows the wider-N form's gain is inside the pairing spread of the checkpoint recompute, so the package path
    # rows do not qualify it there). sm_103a keeps the exact forms (its seed-set
    # gate fails); sm_107a gains < 1 % and is not routed.
    "sm_100a": ((0, 8192, "ns96_g2_ol2l"), (8192, None, "nsx_g2_ol2l")),
    "sm_103a": ((0, 8191, "nsx"), (8191, None, "nsx_g2_ol2l")),
    "sm_107a": ((0, 32768, "nsx_g2_ol2l"),),
}
# FWD_MAP_FIT: (program, replacement) per architecture -- where the band names `program` and the K units of the call
# fit the SM count (k1_units(T, sm_count, arch).units <= sm_count: every CTA runs alone on its SM), `replacement` is
# launched instead. On sm_103a: "nsx_st5_mb1" (stages=5, min_blocks=1: the 5-stage ring at one CTA per SM
# on the exact stacked form, 5 x 28 KiB + control; racecheck completes: 129 / 2049 / 16263 in 5.3 / 9.0 / 33.7 s;
# >= 1 % faster than nsx at EVERY fit-regime T in both sessions: nsx / nsx_st5_mb1 1.0299 / 1.0362 at 1024, 1.0289 /
# 1.0323 at 1152, 1.0109 / 1.0122 at 1793, 1.0371 / 1.0309 at 2049, 1.0307 / 1.0348 at 2432; vs production 0.9357 /
# 0.9310 at 1024) replaces "nsx" where the units fit: T <= 1152 (P_K 16 / 32) and the cost model's P_K = 8 segment
# 1793..2432 on 152 SMs. The same pair on sm_100a (45 vs production 0.9454 / 0.9426 at 1024 and 0.9495 /
# 0.9542 at 1152 on 148 SMs, evaluated at the cost model's P_K of that board). On sm_107a the pair is
# ("nsx_g2_ol2l", "nsx_st5_mb1") inside its one band (every fit T on 208 SMs lies inside the band; the P_K
# rule stays cake_r1's there).
FWD_MAP_FIT = {
    "sm_100a": (
        "ns96_g2_ol2l",
        "nsx_st5_mb1",
    ),  # the fit replacement follows the band program of the non-fit rows
    "sm_103a": ("nsx", "nsx_st5_mb1"),
    "sm_107a": ("nsx_g2_ol2l", "nsx_st5_mb1"),
}
# FWD_MAP_CLAIM: (program, ticket form, tail form, cap form) per architecture -- the schedule of the routed program by
# the K units per CTA, u = units / grid of k1_units. The ticket form (schedule="ticket" with the control records at the
# tail of the ring; bitwise the program) claims each next K unit from the self-resetting ticket word, so when a
# concurrent kernel holds SMs the CTAs that start late take only the units left. It runs where u >= 4: unloaded
# 0.9937-1.0031 of the program in two sessions on two nodes per board (GB300, GB200, B200), and the forward path at
# 1.003-1.073 x its unloaded time with SMs held by a side kernel or an NCCL replica, where the program reads
# 1.158-1.291 x. Where 3 <= u < 4 the static schedule already gives every CTA 3 or 4 units and the claim costs up to
# 1.8 %; where u <= 1 every CTA owns one unit and the claim balances nothing (1.0057-1.0102). There the program runs, or
# at u <= 1 its tail form where one exists (the static schedule with the control records at the tail, bitwise; sm_103a T
# 4096: 1.0011 / 0.9988 of the program, 1.11 x vs 1.29 x its unloaded time with one side CTA per SM; sm_100a
# ns96_g2_ol2l_ct, T 4096 on 148 SMs: 1.0000 / 0.9993 of the program, the mapping pass 1.01 x vs 1.43 x its unloaded
# time with one side CTA per SM; on 152 SMs at T 3585-4864 (u <= 1) 0.9967-1.0021 of the program in four GB200 sessions
# and within +0.0051 of it with SMs held, except one session's +0.0118 at 4864 with 16 SMs held, which two more sessions
# at 4736-4864 with 8 repeats did not reproduce; nsx_g2_ol2l has no tail form: no sm_100a row with u <= 1 was measured
# on it). The cap form of sm_100a nsx_g2_ol2l (the ticket form with the first draw issued at kernel entry,
# first_draw="early", and a per-SM cap, claim="cap": while every CTA of the grid has started, an SM claims a next unit
# only below ceil(units / SMs), the static schedule's most per SM; once a CTA has not started the cap lifts and the last
# CTA to exit takes what is left; bitwise the program) runs where P_K = 8, 3 <= u < 4 and the cap leaves at least
# ceil(SMs / 8) claim seats free (slack = SMs x ceil(units / SMs) - units): GB200 (152 SMs) T 14928 / 15288 / 16263
# unloaded 0.9982 / 0.9987 / 1.0008 of the program, and forward_prepare with 16 x 640 side CTAs 1.004-1.007 x its
# unloaded time where the program reads 1.163-1.172 x. With less slack fewer than one SM in eight can take a unit beyond
# the static share and the claim cost buys no placement (14592 on 152 SMs, slack 0: 1.0121): the program. At P_K = 16
# (8193-8448 on 152 SMs) the pass is about 113 us with half-size units, so the cap's fixed per-claim cost weighs twice
# as much (8193 / 8320 / 8448: 1.0114 / 1.0064 / 1.0131): the program. sm_107a has no 216-SM timing session and is not
# routed.
FWD_MAP_CLAIM = {
    "sm_100a": (
        ("ns96_g2_ol2l", "tk_ns96_g2_ol2l_ct", "ns96_g2_ol2l_ct", None),
        ("nsx_g2_ol2l", "tk_nsx_g2_ol2l_ct", None, "tk_nsx_g2_ol2l_ct_ef_cap"),
    ),
    "sm_103a": (
        ("nsx", "tk_nsx_ct", "nsx_ct", None),
        ("nsx_g2_ol2l", "tk_nsx_g2_ol2l_ct", None, None),
    ),
    "sm_107a": (),
}
# FWD_MAP_XNRM: (above, at_most) token-count bands per architecture where the mapping pass loads X with the L2 priority
# EVICT_NORMAL instead of EVICT_FIRST: the routed program's "_xn" form (x_l2="evict_normal"; bitwise the program, only
# the cache-policy operand of the X TMA loads differs). X then stays in L2 for the collapse of the forward and for the
# backward prepare after the forward recompute of the checkpoint path (T = 1024: the collapse reads 31.8 MB less from
# DRAM on B200 and GB300). Path time against main (CUPTI active, L2 flushed before every call and between the forward's
# prepare and finish, two sessions per board): B200 forward 0.958 / 0.958 at 4096, 0.974 / 0.974 at 5120, 0.976 / 0.973
# at 6144, 0.986 / 0.985 at 7168, checkpoint 0.961 / 0.961, 0.973 / 0.973, 0.978 / 0.974, 0.994 / 0.991; GB300 forward
# 0.964 / 0.965, 0.973 / 0.968, 0.975 / 0.970, 0.981 / 0.986, checkpoint 0.963 / 0.963, 0.974 / 0.976, 0.979 / 0.981,
# 0.989 / 0.991; 0.998-1.002 at 8192, where X no longer fits L2 and the mapping pass writes back the dirty lines the
# kept X displaces. A band keeps the rows where every path reads at least 1 % faster in both sessions: to 6144 tokens on
# sm_100a and sm_103a. Below the band the form itself: to 64 tokens X is at most 2 MiB and the hint gains nothing
# measurable (checkpoint path time against main at 64 tokens: B200 1.000 / 0.997, GB300 1.000 / 1.001; at 128: B200
# 0.990 / 0.993, GB300 0.997 / 0.989). On sm_107a (216-SM R200, two sessions) forward reads 0.981 / 0.980 at 65 tokens,
# 0.936 / 0.929 at 1024, 0.979 / 0.975 at 4096, 0.989 / 0.985 at 8192, 0.994 / 0.995 at 32768 and 0.997 / 0.997 at
# 65536, checkpoint 0.996 / 0.995, 0.980 / 0.988, 0.973 / 0.975, 0.991 / 0.986, 0.995 / 0.995 and 0.995 / 0.995: every
# path reads faster with the hint from 65 to 65536 tokens except 14929-15288, where the checkpoint path reads 0.9997 /
# 1.0001 at 15288 (forward 0.990 / 0.991) and the form itself runs.
# On sm_100a the band runs on to 7168 tokens: against the 6144-token band (B200, two sessions, CUPTI active) every
# path reads faster in both sessions -- forward 0.979 / 0.978 at 6656 and 0.986 / 0.987 at 7168, forward_pf 0.983 /
# 0.982 and 0.983 / 0.985, checkpoint 0.983 / 0.983 and 0.989 / 0.990 (identical-program control 0.999-1.000); at
# 7680 forward reads 0.998 / 0.998 there but 1.000 / 1.002 against main in two record sessions, so the band stops
# at 7168.
# On sm_103a the band runs on to 6656 tokens: against the 6144-token band (GB300, two sessions, CUPTI active) every
# path reads faster in both sessions -- forward 0.979 / 0.978 at 6145, 0.977 / 0.975 at 6400 and 0.976 / 0.978 at
# 6656, forward_pf 0.976 / 0.977, 0.977 / 0.979 and 0.978 / 0.978, checkpoint 0.980 / 0.982, 0.981 / 0.980 and
# 0.982 / 0.982 (identical-program control 0.999-1.001).
FWD_MAP_XNRM = {
    "sm_100a": ((64, 7168),),
    "sm_103a": ((64, 6656),),
    "sm_107a": ((64, 14928), (15288, 65536)),
}
# FWD_COEF_REGIMES: the coefficient pass's dispatch per architecture, in grid units of the 8-token CTA (grid =
# ceil(T / 8) = mhc_det_fwd_coef.grid_rule(T, tokens_per_cta=8); every form bitwise the production chain). "round5" =
# the `form_overrides(T, sm_count, P_K)` of record on sm_103a (P_K = the host rule's K-unit
# count k1_units(T, sm_count, arch).P_K incl. PK_BANDS): "st16_w4_tree" (tokens_per_cta=4, stage=16, sum_tree;
# 0.9424-0.9601 of st16_w4 at 1024-1208) while grid < sm_count and P_K <= 16, "qe_mb10_tree" (tokens_per_cta=8,
# lane_pack=2, pair="adjacent", min_blocks=10, q_early, sum_tree) there at P_K > 16 (1153-1208 on 152 SMs: the
# 16-plane slab does not hold P_K = 32) and while 2 grid <= 9 sm_count (0.9367-0.9812 of qe_mb10 at 1216-5120);
# "lp2_w8_adj" (register fold) beyond 32768 tokens; at P_K > 8 (the P_K = 16 band of sm_103a plus the cost model's
# P_K = 16 rows below it) "st16_lp2_as_el_qd" (tokens_per_cta=8, lane_pack=2, pair="adjacent", stage=16, stage_async,
# stage_l2="evict_last", q_direct: the q partials loaded per lane straight from global memory before the slab copies;
# 0.9595 / 0.9598 of st16_lp2_as_el at 8192, 0.9663-0.9912 of qe_mb10_tree at 16114-16263, bitwise 861 / 861,
# sanitizer 9 / 9) while 2 grid <= 27 sm_count (5473..16416 on 152 SMs: one merged clause replacing round 4's
# st16_lp2_as_el up to 13 sm_count and qe_mb10_tree up to 2 grid <= 27 sm_count) and "qe_mb10" above (unmeasured at
# P_K > 8 there: the round-3 form); at P_K <= 8 the round-3 table: "qe_mb10" while grid <= 10 sm_count, "qe_mb10_pu4"
# (plane_unroll=4) while grid <= 12 sm_count, "st8_lp2" (stage=8) up to 32768 tokens. "round4" = the same rule with
# the round-4 P_K > 8 clauses -- "st16_lp2_as_el" (the hinted one-wave cp.async slab) while grid <= 13 sm_count,
# "qe_mb10_tree" while 2 grid <= 27 sm_count, "qe_mb10" above -- which is sm_107a's rule of record (FINAL for the rows
# the class-of-record second sessions cover: the round-3 dispatch and the round-4
# forms st16_w4_tree / qe_mb10_tree / st16_lp2_as_el; evaluated with cake_r1's P_K on 208 / 216 SMs; the round-5
# q_direct form is unpaired there). "round7" = sm_100a's rule of record (the round-3 dispatch
# at the cost model's P_K that the pairs kept on B200 (KEEP 13 / 13, Gate R max 0.8399), with the GB300 round-4 /
# round-5 forms A10 beta read ARCH-SPECIFIC CANDIDATE on B200 in two valid sessions adopted as existing CONFIGS
# entries): "st16_w4_tree" while grid < sm_count (1024: 0.9469 / 0.9457 of st16_w4), in the qe_mb10 regime (grid <=
# 10 sm_count) "qe_mb10_tree" (4096: 0.9642 / 0.9704 of qe_mb10) at P_K <= 8 and "st16_lp2_as_el_qd" at P_K = 16 (8192
# at the cost model's P_K 16 on 148 SMs: 0.9605 / 0.9637 of qe_mb10; the P_K = 32 rows 1177-1208 keep the tree form:
# the 16-plane slab does not hold P_K = 32), "qe_mb10_pu4" while grid <= 12 sm_count (the band 11841-14208 holds no
# record row on 148 SMs: information), in the band regime 12 sm_count < grid <= 14 sm_count (the rows
# 14928-16263 on 148 SMs; 14 = the smallest integer CTAs-per-SM bound holding the eight rows there, 16576 tokens:
# the reading of the "band regime", which names the rows and no bound) "st8_lp2_as_el_qd" (st8_lp2 +
# stage_async + stage_l2 evict_last + q_direct; a_el / as_qd 0.9770-0.9976 on the eight band
# rows in both sessions, never slower, >= 1 % in both at 15590 / 16164, 0.955-0.976 of production on every row,
# bitwise; CONFIGS 39 = the bytes of the `a_el` arm) where the rule's P_K is 8, "st8_lp2"
# beyond it up to 32768 tokens (as_qd 1.0025 / 1.0022 at 32768 = no gain; qe_mb10 where the P_K is 16: never
# on sm_100a, whose P_K rule is the cost model's), "lp2_w8_adj" beyond.
# "round3" = that dispatch without
# the adoptions (the sm_100a rule of rounds 3-6): "st16_w4" while grid < sm_count, "qe_mb10" while grid <= 10
# sm_count, "qe_mb10_pu4" while grid <= 12 sm_count, "st8_lp2" up to 32768 tokens at P_K 8 (qe_mb10 at 16),
# "lp2_w8_adj" beyond. "round2" = the round-2 dispatch (superseded on sm_100a): "st16_w4"
# while T < 4096; "mb10_lp2" while grid <= 12 sm_count; "st8_lp2" up to 32768; "lp2_w8_adj" beyond. "production" =
# the 16-token production chain "w16" at every T (no architecture). "round9" = sm_107a's rule of record
# (two class-of-record sessions on 208 SMs, bitwise vs production, valid controls; bands by measured T): "st16_w4_tree" (the form that closed the 1024 row) up to
# 1024 tokens, "pfl2_qmt" (qe_mb10_tree + prefetch_l2; ON qe_mb10_tree 0.9496 / 0.9346 at 4096) up to 4096,
# "st16_lp2_as_el_qd" (st16_lp2_as_el + q_direct -- qd ON st16_lp2_as_el 0.9598 / 0.9615 at 8192 in two
# sessions, bitwise, valid controls; CONFIGS 38 on both branches; st16_lp2_as_el 35 = information) up to
# 8192, "g2_el" (st16_lp2_as_el + groups_per_cta 2;
# ON st16_lp2_as_el 0.9337 / 0.9371 at 14928) up to 14928, "qe_mb10_tree" (ON qe_mb10 0.9550-0.9638 on 7 / 7 rows
# 15288-16263) up to 16263, "st8_lp2_tree_asel_qd" (st8_lp2 + sum_tree + stage_async + stage_l2 evict_last + q_direct
# -- qd ON st8_lp2_tree_asel 0.9689 / 0.9690 at 32768 in two sessions; before it asel ON st8_lp2_tree
# 0.9869 / 0.9897, tree ON st8_lp2 0.9764 / 0.9750 there) up to 32768, "lp2_w8_adj_qe"
# (lp2_w8_adj + q_early; ON lp2_w8_adj 0.9100 / 0.9178 at 65536; qe_tree = information: no same-process pair,
# the issue comment on the K1 65536 pair) beyond. The round-4 rule's P_K and CTA-per-SM clauses do not survive: every band
# holds its form at every P_K of the cost model, on 208 and 216 SMs alike (CONFIGS 26 / 42 / 38 / 43 / 29 / 48 /
# 45; st8_lp2_tree_asel 47 and st16_lp2_as_el 35 = information).
FWD_COEF_REGIMES = {"sm_100a": "round7", "sm_103a": "round5", "sm_107a": "round9"}
# The backward programs of record per architecture: K6 "paring" (production) / "dot_ao8" (ring_dot=True, act_offset=8;
# KEEP 13 / 13 on B200 and on R200, FINAL) with the per-R regimes of BWD_TOKEN_REGIMES and the group-row forms of
# BWD_ROW_BANDS -- the deterministic package's token-owner rules, verbatim.  K7 is this package's column slab: the dynr
# record (``cake_mhc_train_bwd_slab_fold__dynr``, the deterministic "dynr" form with the dfn slot fold and the parameter
# fold) on every architecture, as its slab-fastest ``_os`` record where BWD_SLAB_ORDER names "slab"
# (``bwd_slab_atomic_program``; the two-size tail schedule ``lpt`` of BWD_SLAB_LPT / BWD_SLAB_LPT_HIDDEN fires nowhere
# under the tables of record: its one record, lpt__h7168, runs the one geometry of B200's cell of BWD_SLAB_LPT_OVERRIDES
# at hidden 7168, from 4033 to 4096 tokens), and on sm_107a their reduction forms
# (``cake_mhc_train_bwd_slab_red__*``, BWD_SLAB_DFN) with accumulation="fp32" (the default) outside
# torch.use_deterministic_algorithms(True): the
# deterministic package's per-architecture column-slab and final-reduction (K8) rules do not apply here.
# BWD_TOKEN_PROGRAM: the token-owner program per architecture outside every regime of BWD_TOKEN_REGIMES and every band
# of BWD_TOKEN_BANDS. sm_107a: "dot_ao8_l2l" (dot_ao8 +
# ring_l2=evict_last; CONFIGS 23) -- vs dot_ao8 s1 0.9506..0.9804 / s2 0.9531..0.9750 on the ten rows
# 14928-65536, two class-of-record sessions on 208 SMs, bitwise, valid controls. On 208 / 216 SMs every record row
# above 8192 lies outside the R regimes (14928-16263 -> R 40; 32768 / 65536 -> R >= 80), so the program is the form of
# those rows; the regimes below keep F_A (R <= 32) and the TMA-ring F_B (48 < R <= 56: no record row).
BWD_TOKEN_PROGRAM = {
    "sm_100a": "dot_ao8",
    "sm_103a": "dot_ao8",
    "sm_107a": "dot_ao8_l2l",
}
# BWD_TOKEN_REGIMES: ((program, R_min, R_max), ...) per architecture over R = k6_grid(T, sm_count).R, the tokens per
# CTA (a multiple of 8; sm_count-aware, never a baked T constant): F_A "ao22_rae7_pd1_ntr" (ring_dot=True,
# ring_act_every=7, act_offset=22, pro_defer=1, tail_refill=False; 0.958-0.984 of dot_ao8 at 1024 / 4096 / 8192 on
# GB300; KEEP in its regime on B200 and on R200, FINAL there) for R <= 32 on every architecture; for 48 <
# R <= 56 the TMA-ring form "ao15_rae8_tma_ntr" (F_B "ao15_rae8_ntr" = ring_dot=True, ring_act_every=8, act_offset=15,
# tail_refill=False -- 0.993-0.998 of dot_ao8 at 14928-16263, KEEP 8 / 8 on B200 -- plus ring_tma=True: X / dU as
# tensor-map descriptors) on every architecture: on sm_103a (0.9832-0.9926 of F_B on the eight regime-B rows
# in two sessions, bitwise, sanitizer 9 / 9); on sm_107a FINAL (regime B holds no record row on 208 / 216
# SMs: T in 19969..23296 / 20737..24192); on sm_100a ADOPTED (two valid sessions: TMA-B / F_B
# 0.9805-0.9897 on the eight rows 14928-16263, 8 / 8 >= 1 % in both; the A10 s2 PM-error session is replaced; F_B
# leaves the sm_100a table); BWD_TOKEN_PROGRAM elsewhere (R 40 / 48 and R >= 64: F_A +2.9..+3.5 % at R 40 / 48,
# +0.9..+1.7 % at 16114-65536; F_B +0.1..+0.4 % there). Lane k6 spells the symbols `_dot_ao22_rae7_pd1_ntr` /
# `_dot_ao15_rae8_ntr` / `_dot_ao15_rae8_tma_ntr` (CONFIGS 7-9 / 10-12 / 13-15, 1-based).
BWD_TOKEN_REGIMES = {
    "sm_100a": (("ao22_rae7_pd1_ntr", 0, 32), ("ao15_rae8_tma_ntr", 49, 56)),
    "sm_103a": (("ao22_rae7_pd1_ntr", 0, 32), ("ao15_rae8_tma_ntr", 49, 56)),
    "sm_107a": (("ao22_rae7_pd1_ntr", 0, 32), ("ao15_rae8_tma_ntr", 49, 56)),
}
# BWD_TOKEN_BANDS: (above, at_most, program) by token count per architecture, consulted before the R regimes
# (at_most None = unbounded): on sm_107a the F_A derivative "ao22_rae7_rf3_pd1_l2l_ntr" (F_A + ring_l2=evict_last
# + refill_sub=3; CONFIGS 21) for T <= 1024 -- the adoption-pair winner ON F_A, 0.9730 / 0.9685
# at 1024 in two class-of-record sessions, bitwise, valid controls; 1.0034 / 1.0039 at 4096 -> 4096 stays F_A. A
# token-count band because k6_grid routes R = 8 for every T <= 16 x SMs: the R regimes cannot single 1024 out.
# "ao22_rae7_pd1_tma_ntr" (F_A + ring_tma; CONFIGS 22) for 1024 < T <=
# 4096 -- F_A + ring_tma vs F_A 0.9838 / 0.9869 at 4096 in two class-of-record sessions, bitwise, valid controls; 8192
# stays F_A (the R regimes): the pairs ON F_A at 8192 read ring_l2=evict_last 0.9904 / 0.9930,
# fold_sync=token 0.9901 / 0.9835, both 0.9944 / 0.9911 (not >= 1 % in both sessions); those candidates stay
# CONFIGS entries routed nowhere (24 / 25 / 26).
# sm_100a: "ao22_rae7_pd1_tma_ntr" (F_A with the TMA-filled ring; the sm_100a CONFIGS entry appended with this band) for
# 1024 < T <= 8192 -- the token-count band covers the F_A regime's rows of record 4096 / 8192 (R <= 32; at 1024 the ring-filled
# form is inside the pairing spread, so F_A keeps that row; 8193..9472 stay
# F_A: no row of record there). The band rows 14928-16263 keep TMA-B, which the TMA-filled F_A does not beat there.
BWD_TOKEN_BANDS = {
    "sm_100a": ((1024, 8192, "ao22_rae7_pd1_tma_ntr"),),
    "sm_103a": (),
    "sm_107a": (
        (0, 1024, "ao22_rae7_rf3_pd1_l2l_ntr"),
        (1024, 4096, "ao22_rae7_pd1_tma_ntr"),
    ),
}
# BWD_ROW_BANDS: the token-count bands per architecture ((above, at_most), at_most None = unbounded) in which the token
# owner runs the "_trows_dyn" form of its program (one 32-float parameter row per 8-token group, the groups after the
# first wave claimed first-come from the backward workspace's self-resetting ticket word 32) and the column slab folds
# those group rows (``prow = 1``): the parameter region of the backward workspace then holds the group rows
# [32, ceil(T / 8)] instead of the per-CTA partials [G6, 32], and the column slab sums them in the deterministic
# reduction's group-row order (8-token groups, one FP32 word per column). dX, dfn, dzp and tokp are the per-CTA
# forms' bits. The deterministic package's
# bands verbatim: sm_100a and sm_103a above 14927 tokens; sm_107a runs none. A call at a run-time Sinkhorn count runs
# the per-CTA run-time-count token owner, so its column slab folds per-CTA rows (``prow = 0``).
BWD_ROW_BANDS = {
    "sm_100a": ((14927, None),),
    "sm_103a": ((14927, None),),
    "sm_107a": (),
}
# K5_GRID_BANDS: (above, at_most, grid_per_sm) per architecture -- the backward prepare's launch grid by token count
# inside a band the design's persistent M1 grid min(ceil(T / 2), grid_per_sm x sm_count) (grid-stride
# trips of the same binary: a host rule only, the program bytes are unchanged), outside every band the one-trip
# production grid ceil(T / 2) (mhc_det_bwd_prepare.grid_rule(T, sm_count, rows_per_cta=2)). On sm_103a 2 x SMs = 304
# CTAs for T <= 4096: g304 / production 0.9879 / 0.9865 / 0.9888 / 0.9865 at 1024 and 0.9868 / 0.9884 / 0.9872 /
# 0.9863 at 4096 in four sessions on two nodes (bitwise, repeat 0; sanitizer PASS at grids 256 / 304 in both g2
# sessions; g256 no gain at 4096, g456 a regression), slower on all eleven rows above 4096 in both sessions
# (1.0067-1.0204) -> the band ends at 4096. On sm_100a 2 x SMs = 296 CTAs for T <= 1024 (g296
# / production 0.9863 / 0.9755 at 1024, controls 1.0018 / 1.0013, bitwise, repeat 0, sanitizer 9 / 9 PASS at grid 296;
# 4096 0.9889 / 0.9926 = no adoption; above 4096 <= 0.99 in 0 / 11 rows -> production) -> the band ends at
# 1024. sm_107a keeps the production grid (the K5 grid verdict of record
# reads g416 = 2 x 208 vs production <= 0.99 in neither session -- s1 1024 0.9902 / 4096 0.9934, s2
# 1024 0.9953 / 4096 1.0093, sanitizer 9 / 9 in both -> no band, K5 retained).
K5_GRID_BANDS = {"sm_100a": ((0, 1024, 2),), "sm_103a": ((0, 4096, 2),), "sm_107a": ()}
# K5_FORM_BANDS: (above, at_most, form) per architecture -- the backward prepare's CTA form by token count, read before
# K5_GRID_BANDS: "t128" = the production knobs on 128-thread CTAs of one token (the CONFIGS entries with threads 128,
# rows_per_cta 1, min_blocks 4: the record's 128-thread token group, so the per-token tree and the bits are the
# record's) on the one-trip grid T; outside every band the 256-thread two-token record ("production": ceil(T / 2) CTAs,
# or the persistent grid of a K5_GRID_BANDS band). On sm_100a the t128 form for 1024 < T <= 8192; on sm_103a the t128
# form to 8192 tokens; on sm_107a the t128 form to 65536 tokens (the form's one-trip grid is faster than the record's
# grid of record at the rows of record inside the band; the persistent 4 x SMs t128 grid ties the one-trip grid at 1024
# tokens and loses above it, so the form has no persistent band).
K5_FORM_BANDS = {
    "sm_100a": ((1024, 8192, "t128"),),
    "sm_103a": ((0, 8192, "t128"),),
    "sm_107a": ((0, 65536, "t128"),),
}
K5_FORM_ROWS = {
    "production": 2,
    "t128": 1,
}  # tokens per CTA trip of each form (its one-trip grid is ceil(T / rows))
# FWD_FINISH_PROGRAM: the residual mixing's program per architecture: "production"
# = cake_r1's binary (rows_per_cta 4, col_split 2, coef_first; the one-trip grid ceil(T / 2)); on sm_107a "r2" = the
# production knobs with min_blocks 2 and two rows per CTA (CONFIGS 7; grid T): the sets ON mb2 read r2
# <= 0.99 in both class-of-record sessions on 13 / 13 rows (0.9569-0.9843 / 0.9577-0.9872), mb2 itself the
# candidate of record ON production (12 / 13 rows 0.7874-0.8854). k4_grid(T) stays the production grid;
# k4_grid_of_record(T, arch) is the launch grid of the program of record (FWD_FINISH_ROWS: its rows per CTA, col_split
# 2 in both) and the rules table's k4_grid column.
FWD_FINISH_PROGRAM = {"sm_100a": "production", "sm_103a": "production", "sm_107a": "r2"}
FWD_FINISH_ROWS = {"production": 4, "r2": 2}
# BWD_SLAB_LPT: the column slab's two-size tail schedule per architecture -- None (the one-size form at every token
# count: "dynr", or "dynr_os" in a "slab" band of BWD_SLAB_ORDER), (o_tiles, keep), or ascending token-count bands
# ((t_upper, (o_tiles, keep) or None), ..., (None, (o_tiles, keep) or None)) whose first band with T <= t_upper (None:
# every T) gives the calibration (_lpt_calibration; no entry below is banded: the 212-SM sm_107a board's banded cell is
# BWD_SLAB_LPT_OVERRIDES's):
# lpt_chunks ranks the two-size geometries of T tokens (big chunks of rb tiles, rb within six tiles of the one-size
# k7_chunks chunks and leaving tokens after them, then S = 1..5 small chunks sharing the rest; at most 32 chunks) by
# the list-scheduling makespan of their units in draw order on the device's SMs (a unit costs o_tiles plus its
# 64-token tiles, each to the least loaded SM, the big units first; the fewest chunks, then the biggest, among equal
# makespans) and runs the best on an "lpt" record where its makespan is at most keep times the one-size chunks'.
# Every entry of this table and of BWD_SLAB_LPT_HIDDEN is None, so every call off the one board cell of
# BWD_SLAB_LPT_OVERRIDES (B200 at hidden 7168, one geometry from 4033 to 4096 tokens) runs the one-size chunks of
# k7_chunks, the deterministic column slab's: each dfn slot of the fold records is the deterministic unit's partial of
# the same tokens, bit for bit (the reduction forms of sm_107a store no slots: each unit adds its FP32 dfn sums into
# dfn when it ends). A two-size
# geometry sums other token ranges per chunk, so its dfn error against FP64 is another draw than the deterministic
# package's: under the former calibrations below (and the 212-SM board's cell (1876, (0.5, 0.97)), (33600, (0.5,
# 0.985)), (34368, (0.5, 0.98)), (None, (0.5, 0.97))) the worst-element dfn error of the four-times-accumulated case at
# H 4096, T 16263 read 1.105x the deterministic package's median on GB300 and 1.161x on R200 with 212 SMs, over the
# 1.1x bound, where the one-size chunks read 1.000x. The former calibrations, measured on the chunk-order records by
# package-level A/B: the rule's geometry against
# dynr and a null-control rerun of dynr in one process, paired per replay group, on the finish / backward /
# checkpointed-step graphs; the deltas below are against the faster dynr arm. sm_100a (0.5, 0.99): on 148 SMs it
# fires at 1536 / 2048 / 2560 / 3584 / 14928 / 15566 / 15590 / 16114 of the 19 benchmark token counts (finish
# -1.2 / -2.1 / -3.5 / -6.7 / -5.4 / -14.0 / -12.9 / -6.6 us), and over 67 firing token counts in 1024..65536 finish
# -6.4 us (-1.1 %) on average, the seven slower ones at most +2.0 % (22155, whose groups span -52..+137 us). sm_107a
# (0.5, 0.97): on 212 SMs it fires at 1024 / 2048 / 2560 / 3072 / 3584 of the benchmark token counts (finish
# -0.6 / -1.5 / -1.7 / -1.2 / -0.6 us) and at 21 of 160 token counts in 1024..65536, every one faster (finish -2.7 %,
# checkpointed step -1.2 % on average); keep 0.98 adds token counts that read up to +15 us (34721..37194, 53378,
# 61944..65181). sm_103a (0.5, 0.98): on 152 SMs it fires at
# 1024 / 1536 / 2048 / 8192 / 14928 / 15288 / 16132 / 16164 / 16263 of the benchmark token counts (finish
# -0.7 / -0.9 / -1.9 / -3.7 / -0.8 / -7.4 / -5.8 / -6.0 / -2.2 us) and at 27 of 160 token counts in 1024..65536, none
# slower by more than 0.2 us (finish -1.1 %, checkpointed step -0.45 % on average); keep 0.985 adds a token count
# whose checkpointed step reads +0.6 us in every group (26216), keep 0.99 one whose finish reads +1.6 us (16444).
# Experiments that edit this table, BWD_SLAB_LPT_HIDDEN, BWD_SLAB_ORDER, BWD_SLAB_ORDER_OVERRIDES or
# BWD_SLAB_LPT_OVERRIDES or replace lpt_chunks clear the package's _PLANS / _FAST_ROUTES: the selection and slab_plan
# read them at call time, the route plans bind them per token count, and host_plan carries none of them. The table is
# calibrated at H 4096; lpt_chunks reads BWD_SLAB_LPT_HIDDEN at the other sizes, and a board's cell of
# BWD_SLAB_LPT_OVERRIDES before either.
BWD_SLAB_LPT = {"sm_100a": None, "sm_103a": None, "sm_107a": None}
# BWD_SLAB_LPT_HIDDEN: BWD_SLAB_LPT per hidden size other than 4096 -- the same screen over the size's H / 64 slabs and
# its k7_chunks chunks, calibrated per (architecture, hidden size); a size it does not list is a ValueError, never the
# H 4096 value. None at every architecture, as BWD_SLAB_LPT (the column slab runs the deterministic one-size chunks
# but in the band of B200's cell of BWD_SLAB_LPT_OVERRIDES at 7168);
# sm_103a and sm_107a had no calibration of these sizes (sm_107a routed hidden 4096 only then), and sm_100a's former one,
# by the package-level A/B of BWD_SLAB_LPT on 148 SMs over 80 token counts in 1024..65536
# (the ones that fire at keep 0.995, 8 replay groups): H 5120 (1.0, 0.99) fires at 28 of them, backward -188.5 us and
# checkpointed step -113.4 us in sum, none slower in a 16-group rerun (20656 reads +0.1 / -0.1 us); keep 0.995 fires at
# 46 but adds 25534 and 34557, whose backward reads +7.6 / +12.9 us in every one of 16 groups. H 7168 (1.0, 0.98) fires
# at 6, backward -38.6 us and checkpointed step -21.3 us in sum, none slower; keep 0.99 / 0.995 are slower in sum
# (backward +1.0 / +93.7 us). Both losing sets are geometries whose makespan gain is under 1.5 % or whose big chunks
# outnumber the one-size chunks. Of the 19 benchmark token counts it fires at H 5120 T 1024 / 8192 / 15566 / 15590 /
# 16263 / 32768 (backward -1.3 / -2.9 / -9.6 / -11.4 / -11.7 / -3.1 us, 16 replay groups) and H 7168 T 1024 / 2048 /
# 3072 / 15288 (-3.8 / -4.8 / -4.8 / -10.1 us), and at H 7168 also at 512 (-1.8 us) and 24576 (+2.2 us within its 4 us
# null, checkpointed step -21 us).
BWD_SLAB_LPT_HIDDEN = {
    5120: {"sm_100a": None, "sm_103a": None, "sm_107a": None},
    7168: {"sm_100a": None, "sm_103a": None, "sm_107a": None},
}
# BWD_SLAB_ORDER: the column slab's unit order per hidden size and architecture -- ascending token-count bands
# ((t_upper, order), ..., (None, order)) whose first band with T <= t_upper (None: every T) gives "chunk" (the "dynr" /
# "lpt" records: unit u is column slab u / P of chunk u % P) or "slab" (the "dynr_os" record: slab
# u % (H / 64) of chunk u / (H / 64); the measurements below also name the former "lpt_os" record, the two-size
# schedule in this order); bwd_slab_order reads it and bwd_slab_atomic_program appends "_os" to the form
# lpt_chunks picks. Both orders run the same units. The fold records fold the dfn slots in the same chunk order, so
# both orders give the same bits in every output; the reduction forms of sm_107a ("dynr_red" / "dynr_os_red") give the
# same bits in every output except dfn, whose additions follow the schedule. Package-level A/B: the slab order against
# the chunk order (the same two-size calibration) and a
# null-control rerun of the chunk order in one process, fresh CUDA graphs of every arm per replay group, the arm order
# rotated and mirrored per group, 16 replay groups x 30 replays, each after a 512 MiB L2 flush, on the backward and
# checkpointed-step graphs, at 103 token counts in 256..65592 (the 19 benchmark token counts, 256 / 512 / 1151 / 1152 /
# 1535 and an 80-count sweep of 1024..65592) and at 73728 / 98304 / 122880. sm_103a (152 SMs): at 4096 no token count
# from 13279 (75 measured counts) is slower in both of 2 runs and only 45166 in one (backward +2.7 us), backward /
# checkpointed step -905..-1015 us in sum per run; below it 256 / 1152 / 3523 / 12486 read slower in both runs. At 5120
# from 28826 (48 counts) no count is slower in either of 2 runs, -557..-859 us in sum; between 16132 and 27973 six
# counts read +1.3..+3.9 us slower in one run. At 7168 from 63092 (5 counts) none is slower in any of 3 runs, -142..-182
# us in sum; below it slower and faster counts interleave by geometry (44 of 103 counts slower in all 3 runs, 59 in at
# least one): the 152-SM board's bands in 33793..63091 are BWD_SLAB_ORDER_OVERRIDES's, by the chunk count. At 73728 /
# 98304 / 122880 (4096) and 73728 / 98304 (5120, 7168) the slab order is faster in 16 of 16 groups (-19..-61 us).
# sm_107a: "chunk" at every size. At 4096 a 212-SM A/B (2 runs) reads the slab order faster at 84 of the 96 token counts
# from 1877 and slower at none, -853..-935 us in sum per run; its slab arm also ran a banded two-size calibration, which
# picks another geometry at 9 counts, where the slab order under the chunk arm's (0.5, 0.97) reads faster in both runs
# as well. The 208- and 216-SM boards are not measured, so they keep the chunk order; the 212-SM board's slab order from
# 1877 tokens is BWD_SLAB_ORDER_OVERRIDES's. At 5120 / 7168 the entry of sm_107a is "chunk" too: the slab order there
# runs on the 212-SM board alone, by its cells of BWD_SLAB_ORDER_OVERRIDES.
# sm_100a (GB200, 152 SMs): at 4096 from 2048 (95 counts) no count is slower in both of 2 runs and only 2670 in one
# (backward +0.6 us), backward / checkpointed step -1381..-1820 us in sum per run; below it no count is faster in either
# run (backward +1.7..+1.8 us, checkpointed step -0.4..-0.9 us in sum). At 5120 the slab order is faster at 96 of the
# 103 counts in both runs and slower at one, 9194 (+0.8..+1.5 us); a third run of 14 counts in 8448..9984 reads 9194 /
# 9216 within noise, 9728 +1.2..+1.6 us slower and 11 counts faster. At 9194 / 9216 the cost is the two-size geometry
# under the slab order (lpt_os slower than dynr_os there), not the order. One "slab" band keeps -1990..-2414 us in sum
# per run, -22..-26 us of it from the 24 counts below 10047, where a threshold would start. At 7168 from 5109 (86
# counts) none is slower in either of 2 runs, -1624..-1815 us in sum per run; below it 10 counts in 1535..4316 read
# slower in both runs (+0.5..+2.0 us) and 4 (1024, 1151, 1152, 2670) faster (-0.8..-1.6 us), +3.0..+4.7 us in sum.
# At 73728 / 98304 / 122880 (4096) and 73728 / 98304 (5120, 7168) the slab order is faster in 14..16 of 16 groups
# (-18..-147 us). The 148-SM B200 runs the same bands; it has kernel-level pairs only (dynr_os / dynr 0.973..1.000,
# lpt_os / lpt 0.983 / 0.995 / 0.985 geometric mean at 4096 / 5120 / 7168).
# The lpt screen models the chunk-fastest draw in both orders. Pure literal, outside H_TABLES (as BWD_SLAB_LPT_HIDDEN).
BWD_SLAB_ORDER = {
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
# BWD_SLAB_ORDER_OVERRIDES / BWD_SLAB_LPT_OVERRIDES: the column slab's unit order and two-size calibration per board --
# (architecture, SM count, hidden size), the SM count and the hidden size ints, never None -> a cell of the form of the
# entry it replaces (BWD_SLAB_ORDER[hidden][arch]; BWD_SLAB_LPT[arch] at 4096, BWD_SLAB_LPT_HIDDEN[hidden][arch] at
# 5120 and 7168) for the calls on a device with that SM count at that hidden size; a band of a two-size cell may also
# name one geometry (P, rpc, p_big, rpc_small), which lpt_chunks returns as it is, with no makespan screen.
# bwd_slab_order and _lpt_calibration read the cell of that exact key when they are given the SM count
# (bwd_slab_atomic_program, lpt_chunks and slab_plan pass the device's, so the selection, the launch grid and the route
# plans follow it); every other board and a call without an SM count read the tables above. A key names its hidden
# size: a cell of every size would apply a 4096 calibration at 5120 and 7168, where None routes no lpt__h<H> record
# (B200's cell at 7168 routes lpt__h7168 on its own band, GB300's cell at 5120 lpt_en_srs__h5120 on its own band). The
# SM count stands for the board: every sm_107a device with 212 SMs reads the cells of ("sm_107a", 212, <hidden>) below,
# every sm_103a device with 152 SMs the order cell of ("sm_103a", 152, 7168) and the two-size cell of ("sm_103a", 152,
# 5120), every sm_100a device with 148 SMs the two-size cell of ("sm_100a", 148, 7168).
# sm_107a with 212 SMs (R200) at hidden 4096, by the package-level A/B of BWD_SLAB_ORDER (2 runs, 16 replay groups x 30
# replays, each after a 512 MiB L2 flush, backward and checkpointed-step graphs, 103 token counts in 256..65592): the
# slab arm (the slab order, with (0.5, 0.985) to 33600 tokens, (0.5, 0.98) to 34368 and (0.5, 0.97) above, at every
# token count) against the chunk arm (the chunk order and (0.5, 0.97)) reads faster at 84 of the 96 token counts from
# 1877 and slower at none, -853..-935 us in sum per run and path, and faster in 16 of 16 groups at every token count of
# an edge run on the same board (33402..33920, 34367..34369, 40960, 49152, 73728 / 98304 / 122880; -5.1..-100.3 us).
# Below 1877 the slab arm's bands pick the form (0.5, 0.97) picks at each of the 7 measured token counts (lpt at 1024,
# dynr at the others), so there the arms differ in the order only: 1536 reads slower in both runs (+0.9..+1.1 us) and
# 1151 on the checkpointed step in one (+0.8 us), 1535 faster on the checkpointed step in both (-1.4..-1.5 us), the
# others neutral; no token count in 1537..1876 is measured. So both cells keep the chunk arm's order and (0.5, 0.97) to
# 1876 tokens, where the board launches what the tables above launch, and from 1877 tokens they are the slab arm's rule.
# At the 9 token counts where the bands pick another geometry than (0.5, 0.97) (8401, 15566, 15590, 16263, 29619, 30472,
# 31265, 32768, 32911) the slab arm reads -104.9..-110.6 us in sum per run and path, a third arm (the slab order and
# (0.5, 0.97)) -52.9..-58.1 us, faster at each of its 36 rows, and a fourth (the chunk order and the bands) faster at 32
# of its 36 rows and slower at the other 4, 30472 in both runs and paths (+2.2..+4.0 us): the bands start where the slab
# order does. The bands, measured on the chunk-order records on 212 SMs: (0.5, 0.98) to 34368, at 13 of its firing token
# counts in 8383..34339 (16 replay groups), is faster in every group on the finish, backward and checkpointed-step
# graphs at 12 of them (24567 neutral); the bands (0.5, 0.985) to 33200 and (0.5, 0.98) to 34368 fire at 35 of 80 token
# counts in 1024..40000 (12 groups): finish / backward / checkpointed step -173.6 / -171.3 / -177.8 us in sum, the
# backward and the checkpointed step faster in 12 of 12 groups at each. At keep 0.985 over 40 token counts in
# 32768..34400 (16 groups) one geometry is slower in every group, (14, 2560, 13, 640) at 33903 / 33920 (+3.7..+4.0 us),
# and (27, 1408, 23, 256) at 33287..33401 faster in every group (-7.1..-10.6 us): the 0.985 band ends at 33600, between
# the two (no firing token count in 33402..33902 is measured); above 34368 (0.5, 0.97) stays (keep 0.98 adds token
# counts that read up to +15 us: BWD_SLAB_LPT). The 208- and 216-SM boards are not measured and keep the tables above.
# sm_103a with 152 SMs (GB300) at hidden 7168: an order cell alone (BWD_SLAB_LPT_HIDDEN routes no lpt__h7168 record
# there, so the cell moves dynr__h7168 to dynr_os__h7168 and nothing else). In 33793..63091, where BWD_SLAB_ORDER runs
# the chunk order, the faster order follows the column slab's chunk count P (k7_chunks at 152 SMs). By a package-level
# A/B of the two orders (the plan otherwise the same; 4 fresh concurrent 1-GPU processes on each of two nodes, eager
# calls timed with CUDA events and CUDA-graph replays, each after a 512 MiB L2 flush, on the backward and
# checkpointed-step graphs; a token count is faster where the slab order is faster by at least 0.15 % and beyond its
# null controls in 3 of 4 processes in both timing modes on both graphs, slower where it is slower beyond them in 2 of 4
# in either timing mode on either graph), the cell runs the slab order on each segment of one P >= 19 in 33793..63091
# (48 segments, P 19 / 23 / 27 / 31) whose token count measured on both nodes is faster on both and where neither that
# token count nor the segment's lowest is slower on the second node: 47 segments, 18355 token counts, the lowest token
# count of each faster but 33793 (a tie); 34817..35264 (P 19) reads a tie on the second node and keeps the chunk order.
# At the 47 token counts measured on both nodes the slab order is -0.34..-2.12 % on the backward and -0.21..-1.15 % on
# the checkpointed step (eager, the second node's median), -1591.4 / -1548.9 us in sum. Below 33793 the P 19 token
# counts 13344 and 21824 read slower on both nodes, 24192 faster and 32768 a tie, so the bands start at 33793. The
# segments of P 4 keep the chunk order (at none of the 5 P 4 token counts measured, 33312 / 47605 / 49152 / 52384 /
# 56128, is the slab order faster on both graphs; it reads beyond its null controls on one graph alone at 49152, the
# backward on the second node, and at 47605, the checkpointed step on the first). From 63092 the cell's last band is the
# table's "slab" band. The 148-SM sm_103a board (B300) is not measured and keeps BWD_SLAB_ORDER.
# sm_107a with 212 SMs (R200) at hidden 5120 and 7168: order cells alone (BWD_SLAB_LPT_HIDDEN routes no lpt__h<H> record
# there, so the cells move dynr__h<H> to dynr_os__h<H>: the reduction record dynr_os_red by default, the fold record
# dynr_os under torch.use_deterministic_algorithms(True), and nothing else). At 7168 the cell runs the slab order on
# 13569..131072 tokens and the chunk order below and above. At 5120 it runs the slab order on each 64-token tile from
# 8065 whose column-slab chunk count (k7_chunks at 212 SMs and hidden 5120; constant inside a tile) is at least 21, up
# to 262144 tokens, and the chunk order on the other tiles and above 262144 tokens: one band per run of tiles of one
# order. By a package-level A/B of these cells against the chunk order (the package otherwise the same; CUPTI GPU-busy
# time of eager calls, the median of 8 groups of 32, and of CUDA-graph replays over 12 captures; 4 ABBA rounds per GPU
# with an in-process null control) on two node classes, HBM at 4752 and at 3186 MHz, the time ratio chunk / slab of the
# step is 1.0114..1.0212 at 7168 and 16384 tokens, 1.0234..1.0302 at 7168 and 65536 and 1.0060..1.0178 at 5120 and 65536
# (checkpointed step 1.0060..1.0155, 1.0153..1.0216 and 1.0041..1.0120; every measured run, both classes); under
# torch.use_deterministic_algorithms(True) (the fold records) every measured row reads faster too. The slower class cuts
# the cells. On the 3186-MHz class the slab order reads slower on the first tile of chunk count 21 at 5120, 8001..8064
# (backward 0.9902..0.9974 at 8001 on each of 4 GPUs; step / checkpointed step down to 0.9984 / 0.9986 in graphs), and
# on the first slab tile at 7168 (backward 0.9971..0.9983 at 13441; step / checkpointed step down to 0.9981 on
# 13441..13505, eager); it reads 0.9980..1.0012 at 13568 and faster from 13569 (backward 1.0132..1.0256 at 13569). The
# 4752-MHz class reads both tiles faster (backward 1.0085 at 8001, 1.0109 at 13441). Above 131072 tokens the 7168 cell
# keeps the chunk order: there the package's accuracy judge (FP64 oracle, 32 draws) runs out of the 278.5 GiB of one
# device at 147456 tokens, while at 5120 it passes at 196608. The 208- and 216-SM boards are not measured and keep the
# chunk order at both sizes.
# Pure literals, outside H_TABLES (as BWD_SLAB_ORDER).
BWD_SLAB_ORDER_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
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
# BWD_SLAB_LPT_OVERRIDES holds two cells. B200 (sm_100a with 148 SMs) at hidden 7168: from 4033 to 4096 tokens (64
# tiles at every token count of the band) the column slab runs the two-size schedule of the one geometry (P 7, rpc 768,
# p_big 5, rpc_small 128): five chunks of 12 tiles, then two of 2 tiles, which end the kernel on the SMs the big chunks
# leave free (the record cake_mhc_train_bwd_slab_fold__lpt__h7168, program key "lpt", in the chunk order of the band;
# without the dX-store delay of the one-size fold). Its dfn chunk sums group the tokens in other chunks than the
# one-size fold's, so dfn may differ from dynr's in its last bits there; dX keeps dynr's bits. The ends of the band are
# measured token counts at which the two-size fold ran no slower than dynr. GB300 (sm_103a with 152 SMs) at hidden
# 5120: from 449 to 576 tokens the column slab runs the two-size record cake_mhc_train_bwd_slab_fold__lpt_en_srs__h5120
# (program key "lpt_en_srs", with the slot-store hint of BWD_SLAB_SLOT_L2_OVERRIDES and the count reset of
# BWD_SLAB_RESET_OVERRIDES) over the geometry of each band, the best geometry of _lpt_plan at o_tiles 0.35 there: from
# 449 to 512 tokens (8 tiles) P 5, rpc 128, p_big 3, rpc_small 64 (three chunks of 2 tiles, then two of 1 tile), whose
# dfn chunk sums group the tokens in other chunks than dynr's (P 3, rpc 192), so dfn may differ from dynr's in its last
# bits there; from 513 to 576 tokens (9 tiles) P 3, rpc 192, p_big 3, rpc_small 192, the one-size chunks of k7_chunks,
# so dfn keeps dynr's bits there. dX, dscale and dbase keep dynr's bits in both bands. The ends of the band are
# measured token counts at which the record ran no slower than dynr__h5120 (measured at 449, 512 and 576; 448 and 577
# run dynr__h5120). The 212-SM board's bands above were its cell of ("sm_107a", 212, 4096) until the tables of record
# stopped calibrating the two-size schedule (BWD_SLAB_LPT); that board keeps its order cell.
BWD_SLAB_LPT_OVERRIDES: dict[tuple[str, int, int], Any] = {
    ("sm_100a", 148, 7168): (
        (4032, None),
        (4096, (7, 768, 5, 128)),
        (None, None),
    ),
    ("sm_103a", 152, 5120): (
        (448, None),
        (512, (5, 128, 3, 64)),
        (576, (3, 192, 3, 192)),
        (None, None),
    ),
}
# BWD_SLAB_PARTS_OVERRIDES: the column slab's one-size chunk count per board (keys as BWD_SLAB_DRAW_OVERRIDES) ->
# token-count bands of None or a chunk count P (1 <= P <= min(32, the 64-token tiles)), read by bwd_slab_parts at the
# device's SM count. None runs the chunk count of the deterministic rule (k7_chunks' makespan model). A count names the
# one-size chunks of P parts in its place: rows_per_chunk 64 ceil(tiles / P), (H / 64) P units and a grid of
# min(SMs, units), the values k7_chunks returns for that board (given the architecture) and host_plan, slab_plan and the
# launch grid read. The fold adds the slots of the chunks that hold tokens in ascending chunk order, as everywhere, so
# dX, dscale and dbase keep their bits; dfn sums its tokens in other chunks, so it may differ from the deterministic
# chunks' dfn in its last bits there (dfn error against FP64 inside the BF16 tier). A cell names no board with a
# two-size calibration (BWD_SLAB_LPT_OVERRIDES), whose screen _lpt_plan reads the deterministic chunk count. The one
# cell holds
# GB300 (sm_103a with 152 SMs) at hidden 7168: five chunks of 128 tokens (560 units) from 513 to 544 tokens, where
# k7_chunks' model gives one chunk of 576 (112 units), with the slot-drop form of the warp-3 dX store
# (__dynr_dl_dxw_sd0__h7168: BWD_SLAB_DX_STORE_OVERRIDES, BWD_SLAB_SLOT_DROP_OVERRIDES) in place of the late draw's
# EVICT_NORMAL form with the count reset (measured at 513 and 544, none slower beyond noise than that form, dfn inside
# the BF16 tier at both; 512 and 545 keep their records). Other token counts, every other board and hidden
# size and a call without an SM count run the deterministic chunk count.
BWD_SLAB_PARTS_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, int | None], ...]
] = {
    ("sm_103a", 152, 7168): (
        (512, None),
        (576, 5),
        (None, None),
    ),
}
# BWD_SLAB_DFN: the column slab's dfn form per architecture, read by bwd_slab_atomic_program for the dynamic form
# "dynr" (and its slab-fastest copy). "fold" (the records cake_mhc_train_bwd_slab_fold__*) stores the FP32 dfn sums of
# every unit in its chunk's slots and, once the units have stored them, folds the slots in ascending chunk order: an
# order fixed by the chunk geometry (the grid fold once every unit has stored them; the after-loop folds
# "dynr_late_cf", BWD_SLAB_FOLD_AT_OVERRIDES, with its copies "_fs" and "_sd0", and "dynr_os_late_cf_w3",
# BWD_SLAB_ARRIVAL_OVERRIDES, and their "_en" forms, each column slab in the CTA that ran the slab's last unit, once the
# slab's units have).
# "red" (the records cake_mhc_train_bwd_slab_red__*, program keys "dynr_red" /
# "dynr_os_red", sm_107a only) adds the FP32 dfn sums of every unit into dfn with relaxed reductions
# (red.global.add.f32) when the unit ends, with no slots, no arrival counts and no grid-wide fold: the order of the
# dfn additions follows the schedule, so dfn may differ in its last bits from run to run. sm_107a runs "red" under
# accumulation="fp32" (the default; "fp32x2" runs its two-word fold, ACC_WORDS_PROGRAMS, everywhere). A call
# made under torch.use_deterministic_algorithms(True) runs the fold on every architecture (bwd_slab_atomic_program's
# ``deterministic_algorithms``): the package reads the mode once per backward_finish / handoff_backward_finish call
# and keys its route plans on it.
BWD_SLAB_DFN: dict[str, str] = {"sm_100a": "fold", "sm_103a": "fold", "sm_107a": "red"}
# BWD_SLAB_DRAW_OVERRIDES: the column slab fold's unit draw per board -- (architecture, SM count, hidden size), the SM
# count and the hidden size ints, never None -> token-count bands ((t_upper, draw), ..., (None, draw)) of "ahead" or
# "late", read by bwd_slab_draw at the device's SM count. The dynamic fold (dynr, dynr_os) has every CTA draw its next
# unit from the ticket right after it publishes the current one ("ahead"). The late draw (the records
# cake_mhc_train_bwd_slab_fold__dynr_late, __dynr_os_late and __dynr_late__h7168, program keys "dynr_late" /
# "dynr_os_late") draws it after it loads the current unit's last tile when the launch has one unit per CTA
# ((H / 64) P <= grid, k7_chunks), and at once for a unit without tiles; with more units than CTAs it draws ahead as
# the fold does. A CTA that starts early then takes no unit that a CTA still starting would take. The units, their
# slots and the fold order are the fold's, so the outputs are the fold's bits; a launch still makes n_units + grid
# draws. bwd_slab_atomic_program appends "_late" to "dynr" / "dynr_os" (after "_en" where BWD_SLAB_SLOT_L2_OVERRIDES
# names "normal": the record __dynr_en_late_srs__h7168 of GB300 at hidden 7168 and the after-loop records
# __dynr_en_late_cf_fs, __dynr_en_late_cf_sd0__h7168 and __dynr_en_late_cf__h7168 of B200) in a "late" band (never to
# an lpt or a reduction program), with or without torch.use_deterministic_algorithms(True). The "late" bands of a cell
# are the token counts where k7_chunks of the board (its chunk count of BWD_SLAB_PARTS_OVERRIDES where that names one)
# gives at most one unit per SM: whole 64-token tiles, but on GB300 at hidden 7168 the tile from 513 to 576 tokens,
# whose token counts from 513 to 544 run the five chunks of BWD_SLAB_PARTS_OVERRIDES (560 units) and draw ahead; on
# every other tile the fold draws ahead.
# The cells hold B200 (sm_100a with 148 SMs) and GB300 (sm_103a with 152 SMs) at hidden 4096 and 7168. Every other
# board, hidden 5120 and a call without an SM count draw ahead everywhere (the warp-3 arrival form of B200 at 5120,
# BWD_SLAB_ARRIVAL_OVERRIDES, is a late-draw build too, but its band has more units than SMs: it draws ahead there).
BWD_SLAB_DRAW_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): (
        (1664, "late"), (1728, "ahead"), (2048, "late"), (2112, "ahead"), (2176, "late"), (2304, "ahead"),
        (2432, "late"), (2496, "ahead"), (2688, "late"), (2880, "ahead"), (2944, "late"), (3072, "ahead"),
        (3200, "late"), (3520, "ahead"), (3712, "late"), (5184, "ahead"), (5248, "late"), (None, "ahead"),
    ),
    ("sm_100a", 148, 7168): (
        (576, "late"), (640, "ahead"), (704, "late"), (768, "ahead"), (832, "late"), (960, "ahead"), (1024, "late"),
        (None, "ahead"),
    ),
    ("sm_103a", 152, 4096): (
        (384, "late"), (448, "ahead"), (768, "late"), (896, "ahead"), (1152, "late"), (1344, "ahead"), (1536, "late"),
        (1792, "ahead"), (1920, "late"), (None, "ahead"),
    ),
    ("sm_103a", 152, 5120): ((128, "late"), (None, "ahead")),
    ("sm_103a", 152, 7168): ((192, "late"), (256, "ahead"), (384, "late"), (None, "ahead")),
    ("sm_107a", 212, 4096): ((1024, "late"), (None, "ahead")),
    ("sm_107a", 212, 5120): ((1024, "late"), (None, "ahead")),
    ("sm_107a", 212, 7168): ((128, "late"), (None, "ahead")),
}
# FN_SPLIT_CHAIN_OVERRIDES: the backward fn split's chain per board (keys as BWD_SLAB_DRAW_OVERRIDES) -> token-count
# bands of "dep" or "dep1", read by fn_split_bwd_program at the device's SM count for the fn split records that
# ship in both chains (select rule program "dep" / "dep1"). Every CTA of the "dep" split waits for the token-owner
# pass as its last statement. In the "dep1" split (cake_mhc_train_fn_split_atomic__tv128_dep1, __tv128_dep1__h5120,
# __tv128_dep1__h7168) the last CTA alone waits, so the other CTAs leave their SMs while the token-owner pass runs and
# the column slab's CTAs can become resident there sooner. The grid still completes after the token-owner pass, and
# both splits store the same values, so the outputs are the same bits. The cells hold B200 (sm_100a with 148 SMs) at
# hidden 4096 and 7168: "dep1" up to 4096 tokens, but "dep" from 1665 to 1728 tokens at 4096. Those token counts are
# the one band up to 4096 tokens at 4096 where the column slab is the fold "dynr" with its own draw ("ahead"); there
# "dep1" showed no measured gain over "dep" on B200, so they select the same records as a board without a cell. B200
# at hidden 5120 runs "dep1" from 2048 to 4096 tokens, and GB300 (sm_103a with 152 SMs) from 4096 to 8192 tokens at
# hidden 4096 and from 1024 to 49152 tokens at hidden 7168; the ends of these bands are measured token counts at which
# "dep1" read no slower than "dep". Other token counts, GB300 at hidden 5120, every other board and a call without
# an SM count run "dep" (sm_107a's fn split at 4096 is "dep1" by its record alone).
FN_SPLIT_CHAIN_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): ((1664, "dep1"), (1728, "dep"), (4096, "dep1"), (None, "dep")),
    ("sm_100a", 148, 5120): ((2047, "dep"), (4096, "dep1"), (None, "dep")),
    ("sm_100a", 148, 7168): ((4096, "dep1"), (None, "dep")),
    ("sm_103a", 152, 4096): ((4095, "dep"), (8192, "dep1"), (None, "dep")),
    ("sm_103a", 152, 5120): ((128, "dep1"), (2047, "dep"), (12288, "dep1"), (None, "dep")),
    ("sm_103a", 152, 7168): ((1023, "dep"), (49152, "dep1"), (None, "dep")),
    ("sm_107a", 212, 5120): ((512, "dep"), (4096, "dep1"), (None, "dep")),
    ("sm_107a", 212, 7168): ((448, "dep1"), (576, "dep"), (1536, "dep1"), (2559, "dep"), (8192, "dep1"), (None, "dep")),
}
# BWD_SLAB_FOLD_AT_OVERRIDES: where the late-draw fold folds its column slabs, per board (keys as
# BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "grid" or "cta_end", read by bwd_slab_fold_at at the device's SM
# count. In the late-draw fold ("grid"; dynr_late, dynr_os_late, dynr_late__h7168) every CTA adds its unit count to
# the first slab_cnt word after its last unit and waits until the grid's count reaches every unit; then the CTAs fold
# dfn element ranges in parallel. The after-loop fold ("cta_end"; the records cake_mhc_train_bwd_slab_fold__dynr_late_cf
# and __dynr_late_cf__h7168, program key "dynr_late_cf") counts each slab's arrived units on its own slab_cnt word: the
# unit that completes a slab marks it in its CTA, and after its last unit the CTA folds the slabs it marked, with no
# grid-wide wait. Both forms add the same slots in the same order, so the outputs are the same bits.
# bwd_slab_atomic_program appends "_cf" to a late-draw program in a "cta_end" band, with or without
# torch.use_deterministic_algorithms(True); every "cta_end" band holds token counts where the program is "dynr_late"
# (one unit per CTA, the chunk order; "dynr_en_late" in a "normal" band of B200's cells of
# BWD_SLAB_SLOT_L2_OVERRIDES) alone. The cells hold B200 (sm_100a with 148 SMs) at hidden 4096 and 7168 and
# GB300 (sm_103a with 152 SMs) at hidden 4096. B200 folds after the loop from 1 to 1664 and from 1729 to 2047 tokens
# at 4096 (2048 runs the slab-fastest order), and in the four "late" bands of its draw cell at 7168; GB300 from 1 to
# 384, from 449 to 768 and from 1024 to 1152 tokens. The ends of these bands are measured token counts at which the
# after-loop fold ran no slower than the late-draw fold. Other token counts, sm_103a at 7168, hidden 5120, every
# other board and a call without an SM count fold on the grid (but the warp-3 arrival form of B200 at 5120,
# BWD_SLAB_ARRIVAL_OVERRIDES, which folds after the loop by its own cell).
BWD_SLAB_FOLD_AT_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): ((1664, "cta_end"), (1728, "grid"), (2047, "cta_end"), (None, "grid")),
    ("sm_100a", 148, 7168): (
        (576, "cta_end"), (640, "grid"), (704, "cta_end"), (768, "grid"), (832, "cta_end"), (960, "grid"),
        (1024, "cta_end"), (None, "grid"),
    ),
    ("sm_103a", 152, 4096): ((384, "cta_end"), (448, "grid"), (768, "cta_end"), (1023, "grid"), (1152, "cta_end"), (None, "grid")),
    ("sm_103a", 152, 5120): ((128, "cta_end"), (None, "grid")),
    ("sm_103a", 152, 7168): ((192, "cta_end"), (256, "grid"), (384, "cta_end"), (None, "grid")),
    ("sm_107a", 212, 4096): ((1024, "cta_end"), (None, "grid")),
    ("sm_107a", 212, 5120): ((1024, "cta_end"), (None, "grid")),
    ("sm_107a", 212, 7168): ((128, "cta_end"), (None, "grid")),
}
# BWD_SLAB_ARRIVAL_OVERRIDES: which warp makes the column slab fold's arrivals on the slab_cnt words, per board (keys as
# BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "epi" or "w3", read by bwd_slab_arrival at the device's SM count on
# the route kinds of BWD_SLAB_ARRIVAL_KINDS. Every record but one makes them in its epilogue ("epi": the grid fold its
# unit count after the CTA's last unit, the after-loop fold dynr_late_cf each unit's arrival on its slab's own word
# after the unit's slot stores). The warp-3 form ("w3"; the record
# cake_mhc_train_bwd_slab_fold__dynr_os_late_cf_w3__h5120, program key "dynr_os_late_cf_w3") is the slab-fastest fold
# dynr_os built with the late draw and the after-loop fold, and hands each unit's arrival to the CTA's spare warp 3: the
# epilogue names the unit's slab in a two-entry shared-memory ring, warp 3 reads the entry, every one of its 32 lanes
# frees it, and its first thread adds the unit to the slab's word while the epilogue goes on to the CTA's next unit. Its
# units, slots and fold order are dynr_os's, so the outputs are the same bits. bwd_slab_atomic_program appends
# "_late_cf_w3" to the fold "dynr" / "dynr_os" (after "_en" where BWD_SLAB_SLOT_L2_OVERRIDES names "normal") in a "w3"
# band, with or without torch.use_deterministic_algorithms(True); every "w3" band holds token counts where the program
# is "dynr_os" (more units than SMs, so the late draw draws ahead; "dynr_os_en" in the "normal" band of B200's cell of
# BWD_SLAB_SLOT_L2_OVERRIDES at 5120, which runs the record __dynr_os_en_late_cf_w3__h5120) alone. The one cell holds
# B200 (sm_100a with 148 SMs) at hidden 5120: the warp-3 form from 449 to 576 tokens. The ends of the band are measured
# token counts at which the warp-3 form ran no slower than dynr_os. Since B200's "normal" band of
# BWD_SLAB_SLOT_L2_OVERRIDES at 5120 is this band, no cell routes the record __dynr_os_late_cf_w3__h5120 (it still
# ships). The pre-handoff backward (bwd_finish_handoff) reads
# no cell, and its route holds no warp-3 record: it runs dynr_os there. Other token counts,
# every other board and hidden size and a call without an SM count make the arrivals in the epilogue.
BWD_SLAB_ARRIVAL_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): (
        (2047, "epi"), (2048, "w3"), (2112, "epi"), (2176, "w3"), (2304, "epi"), (2432, "w3"),
        (2496, "epi"), (2688, "w3"), (2880, "epi"), (2944, "w3"), (3072, "epi"), (3200, "w3"),
        (3520, "epi"), (3712, "w3"), (5184, "epi"), (5248, "w3"), (None, "epi"),
    ),
    ("sm_100a", 148, 5120): ((448, "epi"), (576, "w3"), (None, "epi")),
}
# BWD_SLAB_ARRIVAL_KINDS: the route kinds whose column slab reads BWD_SLAB_ARRIVAL_OVERRIDES (bwd_slab_arrival names
# "epi" on every other kind).
BWD_SLAB_ARRIVAL_KINDS = ("bwd_finish",)
# BWD_SLAB_FIRST_UNIT_OVERRIDES: how the after-loop fold takes each CTA's first unit, per board (keys as
# BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "ticket" or "static", read by bwd_slab_first_unit at the device's SM
# count. Every record but one draws each CTA's first unit from the ticket ("ticket"). The static first unit ("static";
# the record cake_mhc_train_bwd_slab_fold__dynr_late_cf_fs, program key "dynr_late_cf_fs") is the after-loop fold
# dynr_late_cf with each CTA starting on unit bid without a draw (the grid is at most the unit count): its later units
# come from the ticket offset by the grid, one unit ahead, so at one unit per CTA no CTA draws. A unit kept for a CTA
# that has not started holds back no other CTA, since the after-loop fold has no grid-wide wait. Its units, slots and
# folds are dynr_late_cf's, so the outputs are the same bits. bwd_slab_atomic_program appends "_fs" to "dynr_late_cf" in
# a "static" band, with or without torch.use_deterministic_algorithms(True); every "static" band holds token counts
# where the program is "dynr_late_cf" ("dynr_en_late_cf" in the "normal" band of B200's cell of
# BWD_SLAB_SLOT_L2_OVERRIDES at 4096, which runs the record __dynr_en_late_cf_fs) alone. The one cell holds B200
# (sm_100a with 148 SMs) at hidden 4096: the static
# first unit from 128 to 1664 tokens (measured at 128, 1024 and 1664, each no slower than dynr_late_cf; below 128 is not
# measured). Other token counts, every other board and hidden size and a call without an SM count draw the first unit.
BWD_SLAB_FIRST_UNIT_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): ((127, "ticket"), (1664, "static"), (None, "ticket")),
    ("sm_100a", 148, 7168): ((576, "static"), (None, "ticket")),
    ("sm_103a", 152, 4096): ((384, "static"), (448, "ticket"), (768, "static"), (1023, "ticket"), (1152, "static"), (None, "ticket")),
    ("sm_103a", 152, 5120): ((128, "static"), (None, "ticket")),
    ("sm_103a", 152, 7168): ((192, "static"), (256, "ticket"), (384, "static"), (None, "ticket")),
    ("sm_107a", 212, 4096): ((1024, "static"), (None, "ticket")),
    ("sm_107a", 212, 5120): ((1024, "static"), (None, "ticket")),
    ("sm_107a", 212, 7168): ((128, "static"), (None, "ticket")),
}
# BWD_SLAB_DX_STORE_OVERRIDES: which warps issue the column slab fold's dX bulk stores per board (keys as
# BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "epi" or "w3", read by bwd_slab_dx_store at the device's SM count.
# Every record but one issues them from the epilogue ("epi"): each epilogue warp writes its rows of a tile's dX into
# the tile's stage, fences them, issues their bulk stores, waits until the stores have read the stage and releases it.
# The warp-3 dX store ("w3"; the record cake_mhc_train_bwd_slab_fold__dynr_dxw_sd0__h7168, program key "dynr_dxw_sd0")
# is dynr__h7168 with those stores moved to the CTA's spare warp 3: each epilogue warp still writes and fences its rows,
# then marks the tile ready; warp 3 waits until the eight epilogue warps have marked it, issues the tile's 16 bulk
# stores, commits them, waits until they have read the stage and frees the stage for the next load. It is built
# without the dX-store delay (BWD_SLAB_STORE_DELAY_OVERRIDES names 0 ns in each of its bands). The stores, their data
# and their boxes are the epilogue's, so the outputs are the same bits. bwd_slab_atomic_program appends "_dxw" to the
# fold "dynr" (after "_en" / "_dl") in a "w3" band, before the delay's "_sd<ns>", with or without
# torch.use_deterministic_algorithms(True); every "w3" band holds token counts where the program is "dynr", "dynr_en"
# or "dynr_dl" alone. The one cell holds GB300 (sm_103a with 152 SMs) at hidden 7168: the warp-3 dX store from 385 to
# 544 tokens and from 577 to 1600 (from 385 to 512 and from 577 to 1600 each band measured at both ends, from 577 to
# 1600 also at 640 and 641, none slower than dynr beyond noise; from 513 to 544 the slot-drop form with the five chunks
# of BWD_SLAB_PARTS_OVERRIDES, measured at 513 and 544, none slower beyond noise than the late draw's EVICT_NORMAL form
# it replaces; 384, 545 and 576 run the late draw, 1601 the dynamic fold), from 385 to 512 and from 1024 to 1536 with
# the per-box X stage of BWD_SLAB_X_STAGE_OVERRIDES and from 513 to 544, from 577 to 1152 and from 1408 to 1600 with
# the slot drop of BWD_SLAB_SLOT_DROP_OVERRIDES. Other token counts, every other board and hidden size and a call
# without an SM count issue the dX stores from the epilogue.
BWD_SLAB_DX_STORE_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): ((3712, "epi"), (5184, "w3"), (5248, "epi"), (16384, "w3"), (None, "epi")),
    ("sm_100a", 148, 5120): ((383, "epi"), (448, "w3"), (576, "epi"), (16384, "w3"), (None, "epi")),
    ("sm_100a", 148, 7168): (
        (576, "epi"), (640, "w3"), (704, "epi"), (768, "w3"), (832, "epi"), (960, "w3"),
        (1024, "epi"), (4032, "w3"), (4096, "epi"), (16384, "w3"), (None, "epi"),
    ),
    ("sm_103a", 152, 4096): ((1152, "epi"), (1344, "w3"), (1536, "epi"), (1792, "w3"), (1920, "epi"), (12288, "w3"), (None, "epi")),
    ("sm_103a", 152, 5120): ((128, "epi"), (448, "w3"), (1023, "epi"), (8192, "w3"), (None, "epi")),
    ("sm_103a", 152, 7168): ((384, "epi"), (16384, "w3"), (None, "epi")),
    ("sm_107a", 212, 4096): ((1535, "epi"), (16384, "w3"), (None, "epi")),
    ("sm_107a", 212, 5120): ((2047, "epi"), (8192, "w3"), (None, "epi")),
    ("sm_107a", 212, 7168): ((1023, "epi"), (12288, "w3"), (None, "epi")),
}
# BWD_SLAB_X_STAGE_OVERRIDES: how the warp-3 dX-store fold hands on each tile's X stage per board (keys as
# BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "tile" or "box", read by bwd_slab_x_stage at the device's SM count.
# Every record but one hands on the X stage whole ("tile"): the tile's X lands on one barrier, and the stage is freed
# once all of the tile's 16 dX stores have read it. The per-box X stage ("box"; the record
# cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_sd0__h7168, program key "dynr_dxw_xrb_xfb_sd0") is
# dynr_dxw_sd0__h7168 with the stage's four X boxes (one per stream, 64 tokens by 64 columns) handed on one by one:
# warp 3 commits the tile's dX stores as four groups, one per box, and frees each box once its own group has read it,
# so the load warp refills a box without waiting for the others; each box lands on its own barrier, and the MMA warp
# and each epilogue warp wait only for the boxes they read. The units, the MMAs and their order, the stores and every
# fold are dynr_dxw_sd0's, so the outputs are the same bits. bwd_slab_atomic_program appends "_xrb_xfb" to the fold
# "dynr_dxw" (or "dynr_en_dxw" / "dynr_dl_dxw") in a "box" band, before the delay's "_sd<ns>", with or without
# torch.use_deterministic_algorithms(True); every "box" band holds token counts where the program is "dynr_dxw",
# "dynr_en_dxw" or "dynr_dl_dxw" alone. The one cell holds GB300 (sm_103a with 152 SMs) at hidden 7168: the per-box X
# stage from 385 to 512 tokens, with the ordered unit end of BWD_SLAB_UNIT_END_OVERRIDES, the count reset of
# BWD_SLAB_RESET_OVERRIDES and the slot-store hint of BWD_SLAB_SLOT_L2_OVERRIDES (measured at 385, 448 and 512, none
# slower than dynr_dxw_sd0 beyond noise; 384 runs the late draw, 513 the warp-3 dX store without the per-box X stage),
# and from 1024 to 1536 tokens (measured at 1024, 1280 and 1536, none slower than dynr_dxw_sd0 beyond noise; 1023 and
# 1537 run the slot-drop form of dynr_dxw_sd0), from 1024 to 1152 and from 1408 to 1536 with the slot drop of
# BWD_SLAB_SLOT_DROP_OVERRIDES (the record __dynr_dl_dxw_xrb_xfb_sd0__h7168). Other token counts, every other board and
# hidden size and a call without an SM count hand on the X stage whole.
BWD_SLAB_X_STAGE_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): ((3712, "tile"), (5184, "box"), (5248, "tile"), (16384, "box"), (None, "tile")),
    ("sm_100a", 148, 5120): ((383, "tile"), (448, "box"), (576, "tile"), (16384, "box"), (None, "tile")),
    ("sm_100a", 148, 7168): (
        (576, "tile"), (640, "box"), (704, "tile"), (768, "box"), (832, "tile"), (960, "box"),
        (1024, "tile"), (4032, "box"), (4096, "tile"), (16384, "box"), (None, "tile"),
    ),
    ("sm_103a", 152, 4096): ((1152, "tile"), (1344, "box"), (1536, "tile"), (1792, "box"), (1920, "tile"), (12288, "box"), (None, "tile")),
    ("sm_103a", 152, 5120): ((128, "tile"), (448, "box"), (1023, "tile"), (8192, "box"), (None, "tile")),
    ("sm_103a", 152, 7168): ((384, "tile"), (512, "box"), (1023, "tile"), (1536, "box"), (1600, "tile"), (16384, "box"), (None, "tile")),
    ("sm_107a", 212, 4096): ((1535, "tile"), (16384, "box"), (None, "tile")),
    ("sm_107a", 212, 5120): ((2047, "tile"), (8192, "box"), (None, "tile")),
    ("sm_107a", 212, 7168): ((1023, "tile"), (12288, "box"), (None, "tile")),
}
# BWD_SLAB_UNIT_END_OVERRIDES: how the per-box X-stage fold orders the two store streams of a unit's last tile per
# board (keys as BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "overlap" or "stg_first", read by bwd_slab_unit_end
# at the device's SM count. Every record but one lets warp 3 issue the dX stores of a unit's last tile while the
# epilogue warps still store the unit's dfn slots ("overlap"). The ordered unit end ("stg_first"; the record
# cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168, program key "dynr_dxw_xrb_xfb_ues_srs_sd0", and its
# form with the slot-store hint of BWD_SLAB_SLOT_L2_OVERRIDES __dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168) adds
# a two-entry ring of shared-memory barriers (ue_ready, eight arrivals each): each epilogue warp arrives there after it
# has issued its stores of the unit's dfn slots, and warp 3 waits on it at the unit's last tile before it issues that
# tile's dX stores. No value changes, so the outputs are the same bits. bwd_slab_atomic_program appends "_ues" to the
# fold "dynr_dxw_xrb_xfb" (or "dynr_en_dxw_xrb_xfb") in a "stg_first" band, before the reset's "_srs" and the delay's
# "_sd<ns>", with or without torch.use_deterministic_algorithms(True); every "stg_first" band holds token counts where
# the program is "dynr_dxw_xrb_xfb" or "dynr_en_dxw_xrb_xfb" alone, and lies inside a "split" band of
# BWD_SLAB_RESET_OVERRIDES (both records carry both). The one cell holds GB300 (sm_103a with 152 SMs) at hidden 7168:
# from 385 to 512 tokens (see BWD_SLAB_X_STAGE_OVERRIDES), where the slot-store hint names "normal". Other token
# counts, every other board and hidden size and a call without an SM count run "overlap".
BWD_SLAB_UNIT_END_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_103a", 152, 5120): ((128, "overlap"), (448, "stg_first"), (None, "overlap")),
    ("sm_103a", 152, 7168): ((384, "overlap"), (512, "stg_first"), (None, "overlap")),
}
# BWD_SLAB_RESET_OVERRIDES: where the grid fold's unit count is reset per board (keys as BWD_SLAB_DRAW_OVERRIDES) ->
# token-count bands of "last" or "split", read by bwd_slab_reset at the device's SM count. Every grid-fold record but
# the "_srs" ones counts the grid's finished units on slab_cnt word 0 and the CTAs past the wait on word 1, and the
# last CTA to leave resets both ("last"). The count reset in the fn split ("split"; the records whose program key
# carries "_srs": cake_mhc_train_bwd_slab_fold__dynr_dxw_xrb_xfb_ues_srs_sd0__h7168, its copy with the slot-store hint
# of BWD_SLAB_SLOT_L2_OVERRIDES __dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168, the late-draw fold __dynr_en_late_srs__h7168
# and the two-size fold __lpt_en_srs__h5120) counts the grid's finished units on slab_cnt word 127 (a release reduction
# per CTA after its last unit; acquire loads until the word reaches every unit), counts no departures and resets no
# word, so word 127 holds the launch's unit count when it ends. The backward fn split of the same call stores 0 to word
# 127 before the column slab reads it: fn_split_bwd_program appends "_srs" to the chain where the call's column-slab
# program carries "_srs" (the records cake_mhc_train_fn_split_atomic__tv128_dep_srs__h7168 and
# __tv128_dep_srs__h5120), and selected_modules refuses a selection holding one "_srs" record without the other. The
# fold, its order and every output are the grid fold's bits. bwd_slab_atomic_program appends "_srs" to a grid fold of
# the dynamic form "dynr" or of the two-size form "lpt" (no "_red", no "_cf") in a "split" band, after "_ues" and
# before the delay's "_sd<ns>", with or without torch.use_deterministic_algorithms(True); every "split" band holds
# token counts where the program is "dynr_en_late", "dynr_en_dxw_xrb_xfb_ues" or "lpt_en" alone. The cells hold GB300
# (sm_103a with 152 SMs) at hidden 7168 from 257 to 512 and from 545 to 576 tokens (the late-draw fold from 257 to 384
# and from 545 to 576, measured at 257, 320, 384 and 576, none slower than dynr_late; 256 runs dynr, 513 to 544 the
# slot-drop form of the dX-store issuer fold of BWD_SLAB_DX_STORE_OVERRIDES with the five chunks of
# BWD_SLAB_PARTS_OVERRIDES, and 577 the slot-drop form of the dX-store issuer fold; from 385 to 512 the per-box X-stage
# fold, see BWD_SLAB_X_STAGE_OVERRIDES) and at hidden 5120 from 449 to 576 tokens (the two-size fold, see
# BWD_SLAB_LPT_OVERRIDES). Since the slot-store hint of BWD_SLAB_SLOT_L2_OVERRIDES covers the same bands, no cell routes
# the record __dynr_dxw_xrb_xfb_ues_srs_sd0__h7168 (it still ships). Other token counts, every other board and hidden
# size and a call without an SM count run "last".
BWD_SLAB_RESET_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_103a", 152, 5120): ((128, "last"), (576, "split"), (None, "last")),
    ("sm_103a", 152, 7168): ((384, "last"), (512, "split"), (None, "last")),
}
# BWD_SLAB_SLOT_L2_OVERRIDES: the L2 hint of the column slab fold's dfn slot stores per board (keys as
# BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "evict_last" or "normal", read by bwd_slab_slot_l2 at the device's
# SM count. Every fold record but the "_en" ones stores each unit's dfn slots with the hint EVICT_LAST ("evict_last"),
# which keeps the slots in L2 until the fold reads them but also holds those lines against the kernels that run after
# the column slab and rely on L2 reuse (the backward prepare and, in a checkpointed step, the next forward). The
# "normal" form (the records cake_mhc_train_bwd_slab_fold__dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168,
# __dynr_en_late_srs__h7168 and __lpt_en_srs__h5120 of sm_103a and __dynr_en_late_cf_fs,
# __dynr_os_en_late_cf_w3__h5120, __dynr_en_late_cf_sd0__h7168 and __dynr_en_late_cf__h7168 of sm_100a, program-key
# suffix "_en") stores them with the hint EVICT_NORMAL: the store's cache policy alone changes, so every value, every
# store and the fold order are the base record's. bwd_slab_atomic_program appends "_en" to a fold of the dynamic form
# "dynr" or of the two-size form "lpt" (no "_red") right after the unit order's "_os" in a "normal" band, with or
# without torch.use_deterministic_algorithms(True), on the route kinds of the board's entry of BWD_SLAB_SLOT_KINDS.
# The cells hold GB300 (sm_103a with 152 SMs) at hidden 7168 from 257 to 512 and from 545 to 576 tokens (with the
# count reset of BWD_SLAB_RESET_OVERRIDES; measured at 257, 320, 384, 385, 448, 512 and 576, none slower than the
# programs they replace, dynr_late and dynr_dxw_xrb_xfb_ues_srs_sd0) and at hidden 5120 from 449 to 576 tokens (with the
# two-size schedule of BWD_SLAB_LPT_OVERRIDES and the count reset; measured at 449, 512 and 576, none slower than
# dynr__h5120), and B200 (sm_100a with 148 SMs) on the bwd_finish route: at hidden 4096 from 1025 to 1664 tokens (the
# static-first-unit after-loop fold dynr_late_cf_fs; measured at 1025 and 1664), at hidden 5120 from 449 to 576
# tokens (the warp-3 arrival form dynr_os_late_cf_w3; measured at 449, 512 and 576) and at hidden 7168 from 512 to 576
# tokens (dynr_late_cf_sd0; measured at 512 and 576) and from 961 to 1024 tokens (dynr_late_cf; measured at 961 and
# 1024), each none slower beyond noise than the program it replaces. Other token counts, every other board and hidden
# size, a call without an SM count and the route kinds a board's entry of BWD_SLAB_SLOT_KINDS leaves out store with
# EVICT_LAST.
BWD_SLAB_SLOT_L2_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): (
        (255, "evict_last"), (511, "normal"), (1024, "evict_last"), (1664, "normal"),
        (2047, "evict_last"), (2048, "normal"), (2112, "evict_last"), (2176, "normal"),
        (2304, "evict_last"), (2432, "normal"), (2496, "evict_last"), (2688, "normal"),
        (2880, "evict_last"), (2944, "normal"), (3072, "evict_last"), (3200, "normal"),
        (3520, "evict_last"), (3712, "normal"), (5184, "evict_last"), (5248, "normal"),
        (None, "evict_last"),
    ),
    ("sm_100a", 148, 5120): ((448, "evict_last"), (576, "normal"), (None, "evict_last")),
    ("sm_100a", 148, 7168): ((576, "normal"), (960, "evict_last"), (1024, "normal"), (None, "evict_last")),
    ("sm_103a", 152, 4096): ((384, "normal"), (448, "evict_last"), (768, "normal"), (1023, "evict_last"), (1152, "normal"), (None, "evict_last")),
    ("sm_103a", 152, 5120): ((576, "normal"), (None, "evict_last")),
    ("sm_103a", 152, 7168): ((192, "normal"), (256, "evict_last"), (512, "normal"), (None, "evict_last")),
    ("sm_107a", 212, 4096): ((1024, "normal"), (None, "evict_last")),
    ("sm_107a", 212, 5120): ((1024, "normal"), (None, "evict_last")),
    ("sm_107a", 212, 7168): ((128, "normal"), (None, "evict_last")),
}
# BWD_SLAB_SLOT_DROP_OVERRIDES: what the column slab grid fold does with its dfn slot lines after it has folded them,
# per board (keys as BWD_SLAB_DRAW_OVERRIDES) -> token-count bands of "none" or "discard", read by bwd_slab_slot_drop at
# the device's SM count. Every fold record but the "_dl" ones leaves the folded lines in L2 ("none"), where their
# EVICT_LAST hint holds them against the kernels that run after the column slab. The "discard" form (the records
# cake_mhc_train_bwd_slab_fold__dynr_dl_dxw_sd0__h7168, __dynr_dl_dxw_xrb_xfb_sd0__h7168 and __dynr_dl__h7168 of sm_103a
# and __dynr_os_dl and __dynr_os_dl__h5120 of sm_100a, program-key suffix "_dl") keeps the EVICT_LAST slot stores, so
# the slots stay in L2 until the fold reads them; after the grid fold's loop each epilogue warp meets at a warp barrier
# (the eight lanes that read a 128-byte slot line, 16 bytes each, belong to one warp, so past that barrier every read
# of the warp's lines is done), and then its lanes drop the slot lines the warp folded from L2 without a write-back
# (discard.global.L2). No thread reads a slot after that point, and each call writes every slot it folds before its
# grid-wide wait, so every value, every store and the fold order are the base record's (the slots' contents after a
# call are not specified). The
# records' dfn_slot base must be 128-byte aligned (their bindings check it): the backward workspace is 256-byte aligned
# and dfn_slot starts at a 256-byte offset. bwd_slab_atomic_program appends "_dl" to a fold of the dynamic form "dynr"
# or of the two-size form "lpt" (no "_red") right after the unit order's "_os" in a "discard" band, with or without
# torch.use_deterministic_algorithms(True), on the route kinds of the board's entry of BWD_SLAB_SLOT_KINDS; no band
# names "discard" where BWD_SLAB_SLOT_L2_OVERRIDES names "normal". The cells hold GB300 (sm_103a with 152 SMs) at hidden
# 7168: from 513 to 544 tokens the dX-store issuer fold of BWD_SLAB_DX_STORE_OVERRIDES with the five chunks of
# BWD_SLAB_PARTS_OVERRIDES (measured at 513 and 544, none slower beyond noise than the late draw's EVICT_NORMAL form
# with the count reset that 512 and 545 run), from 577 to 1023 tokens that fold (measured at 577, 640, 641 and 1023,
# none slower than dynr_dxw_sd0), from 1024 to 1152 and from 1408 to 1536 tokens its per-box X-stage fold (measured
# at 1024, 1152, 1408 and 1536, none slower beyond noise than dynr_dxw_xrb_xfb_sd0, which 1153 to 1407 run), from 1537
# to 1600 tokens the dX-store issuer fold again (measured at 1537, 1568 and 1600, none slower beyond noise than
# dynr_dxw_sd0) and from 1601 to 4096 tokens the dynamic fold (measured at 1601, 2048 and 4096, none slower beyond
# noise than dynr, which 4097 runs); and B200 (sm_100a with 148 SMs) on the bwd_finish route: at hidden 4096 from 3713
# to 5184 tokens and at hidden 5120 from 577 to 4096 tokens the slab-fastest fold dynr_os (measured at 3713, 4096 and
# 5184 and at 577, 1024 and 4096, none slower beyond noise than dynr_os). Since the GB300 "discard" bands cover every
# "w3" band of BWD_SLAB_DX_STORE_OVERRIDES outside its "box" bands, no cell routes the record __dynr_dxw_sd0__h7168
# (it still ships). Other token counts, every other board and hidden size, a call without an SM count and the route
# kinds a board's entry of BWD_SLAB_SLOT_KINDS leaves out leave the folded lines in L2.
BWD_SLAB_SLOT_DROP_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_100a", 148, 4096): ((3712, "none"), (5184, "discard"), (5248, "none"), (16384, "discard"), (None, "none")),
    ("sm_100a", 148, 5120): ((383, "none"), (448, "discard"), (576, "none"), (16384, "discard"), (None, "none")),
    ("sm_100a", 148, 7168): (
        (576, "none"), (640, "discard"), (704, "none"), (768, "discard"), (832, "none"), (960, "discard"),
        (1024, "none"), (4032, "discard"), (4096, "none"), (16384, "discard"), (None, "none"),
    ),
    ("sm_103a", 152, 4096): ((1152, "none"), (1344, "discard"), (1536, "none"), (1792, "discard"), (1920, "none"), (12288, "discard"), (None, "none")),
    ("sm_103a", 152, 5120): ((1023, "none"), (10240, "discard"), (None, "none")),
    ("sm_103a", 152, 7168): ((512, "none"), (16384, "discard"), (None, "none")),
    ("sm_107a", 212, 4096): ((1535, "none"), (16384, "discard"), (None, "none")),
    ("sm_107a", 212, 5120): ((2047, "none"), (8192, "discard"), (None, "none")),
    ("sm_107a", 212, 7168): ((1023, "none"), (12288, "discard"), (None, "none")),
}
# BWD_SLAB_SLOT_KINDS: the route kinds whose column slab reads a board's cells of BWD_SLAB_SLOT_L2_OVERRIDES and
# BWD_SLAB_SLOT_DROP_OVERRIDES, per board (keys as BWD_SLAB_DRAW_OVERRIDES); a board it does not name reads them on
# every route kind (GB300's cells: bwd_finish and, at hidden 5120, bwd_finish_handoff). B200's cells (sm_100a with 148
# SMs) are read on bwd_finish alone: the pre-handoff backward (bwd_finish_handoff, hidden 5120) keeps dynr_os__h5120 at
# every token count, and its route holds none of the sm_100a "_en" / "_dl" records.
BWD_SLAB_SLOT_KINDS: dict[tuple[str, int, int], tuple[str, ...]] = {
    ("sm_100a", 148, 4096): ("bwd_finish",),
    ("sm_100a", 148, 5120): ("bwd_finish",),
    ("sm_100a", 148, 7168): ("bwd_finish",),
}
# BWD_SLAB_STORE_DELAY_OVERRIDES: the column slab fold's dX-store delay per board (keys as BWD_SLAB_DRAW_OVERRIDES) ->
# token-count bands of None or a delay in ns, read by bwd_slab_store_delay at the device's SM count. None runs the
# program's record, whose dX bulk store of each tile waits the delay its form measured fastest (100 ns for dynr__h7168
# and dynr_late_cf__h7168 on sm_100a and for dynr__h7168 on sm_103a) after the tile's FP32 promotion, so that the
# producer's refill loads of the stage the epilogue released reach the bulk-copy engine first. A delay names the
# record's copy built with that delay (0 ns: the records cake_mhc_train_bwd_slab_fold__dynr_sd0__h7168 and
# __dynr_late_cf_sd0__h7168, program keys "dynr_sd0" / "dynr_late_cf_sd0", the warp-3 dX-store record
# __dynr_dxw_sd0__h7168, program key "dynr_dxw_sd0", its per-box X-stage record __dynr_dxw_xrb_xfb_sd0__h7168,
# program key "dynr_dxw_xrb_xfb_sd0", that record's unit-end copy __dynr_dxw_xrb_xfb_ues_srs_sd0__h7168, program
# key "dynr_dxw_xrb_xfb_ues_srs_sd0", with its EVICT_NORMAL form __dynr_en_dxw_xrb_xfb_ues_srs_sd0__h7168, the
# warp-3 dX-store record's slot-drop copy __dynr_dl_dxw_sd0__h7168, the per-box X-stage record's slot-drop copy
# __dynr_dl_dxw_xrb_xfb_sd0__h7168 and the EVICT_NORMAL form of the after-loop copy __dynr_en_late_cf_sd0__h7168, which
# store at once). The delay changes no value, so the outputs are the same bits. bwd_slab_atomic_program appends
# "_sd<ns>" as the last suffix to a fold of the dynamic form "dynr" (never to an lpt or a reduction program) in a band
# of a delay, with or without torch.use_deterministic_algorithms(True); every such band holds token counts where the
# program is "dynr", "dynr_late_cf", "dynr_en_late_cf", "dynr_dxw", "dynr_dl_dxw", "dynr_dxw_xrb_xfb",
# "dynr_dl_dxw_xrb_xfb" or "dynr_en_dxw_xrb_xfb_ues_srs" alone.
# The B200 cell (sm_100a with
# 148 SMs) at hidden 7168: 0 ns from 128 to 576 tokens (dynr_late_cf, from 512 to 576 its EVICT_NORMAL form of
# BWD_SLAB_SLOT_L2_OVERRIDES; measured at 128, 512 and 576, each no slower than the record; below 128 is not measured)
# and from 4097 to 4160 (dynr; the copy measured no slower at 4033, 4096 and 4160, and from 4033 to 4096 the two-size
# record of BWD_SLAB_LPT_OVERRIDES runs). The GB300 cell (sm_103a with 152 SMs) at hidden 7168: 0 ns in the two "w3"
# bands of its BWD_SLAB_DX_STORE_OVERRIDES cell, 385 to 544 and 577 to 1600 tokens (dynr_en_dxw_xrb_xfb_ues_srs_sd0
# from 385 to 512, dynr_dl_dxw_sd0 from 513 to 544, from 577 to 1023 and from 1537 to 1600, dynr_dl_dxw_xrb_xfb_sd0
# from 1024 to 1152 and from 1408 to 1536, dynr_dxw_xrb_xfb_sd0 from 1153 to 1407; sm_103a carries no dynr_sd0
# record). Other token counts, every other board and hidden size and a call without an SM count run the records' own
# delay.
BWD_SLAB_RED_DX_STORE_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, str], ...]
] = {
    ("sm_107a", 212, 4096): ((1876, "epi"), (16384, "w3"), (None, "epi")),
    ("sm_107a", 212, 5120): ((1535, "epi"), (4096, "w3"), (None, "epi")),
    ("sm_107a", 212, 7168): ((3071, "epi"), (12288, "w3"), (None, "epi")),
}

BWD_SLAB_STORE_DELAY_OVERRIDES: dict[
    tuple[str, int, int], tuple[tuple[int | None, int | None], ...]
] = {
    ("sm_100a", 148, 4096): (
        (2047, None), (2048, 0), (2112, None), (2176, 0), (2304, None), (2432, 0),
        (2496, None), (2688, 0), (2880, None), (2944, 0), (3072, None), (3200, 0),
        (3520, None), (16384, 0), (None, None),
    ),
    ("sm_100a", 148, 5120): ((383, None), (448, 0), (576, None), (16384, 0), (None, None)),
    ("sm_100a", 148, 7168): (
        (640, 0), (704, None), (768, 0), (832, None), (960, 0), (1024, None),
        (4032, 0), (4096, None), (16384, 0), (None, None),
    ),
    ("sm_103a", 152, 4096): ((1152, None), (1344, 0), (1536, None), (1792, 0), (1920, None), (12288, 0), (None, None)),
    ("sm_103a", 152, 5120): ((128, None), (448, 0), (1023, None), (8192, 0), (None, None)),
    ("sm_103a", 152, 7168): ((192, 0), (256, None), (16384, 0), (None, None)),
    ("sm_107a", 212, 4096): ((1024, 0), (1535, None), (16384, 0), (None, None)),
    ("sm_107a", 212, 5120): ((1024, 0), (2047, None), (8192, 0), (None, None)),
    ("sm_107a", 212, 7168): ((128, 0), (1023, None), (12288, 0), (None, None)),
}

# FWD_FINISH_COL_SPLIT: the residual mixing's sub-tokens per token (half tokens of 2048 columns at H 4096).
FWD_FINISH_COL_SPLIT = 2
# K3_TILING: the collapse's (rows_per_cta, col_split) of record (k3_grid): one half token per CTA at H 4096.
K3_TILING = (1, 2)
# K6_CTAS_PER_SM: the token owner's resident CTAs per SM per architecture, the factor of k6_grid's G6 (two 90112-B
# rings at H 4096).
K6_CTAS_PER_SM = {"sm_100a": 2, "sm_103a": 2, "sm_107a": 2}

# H_TABLES: the tables of each hidden size other than 4096, read through ``_tab(name, hidden)`` as in the
# deterministic registry (the tables above are those of record at H 4096). H_TABLE_NAMES is the deterministic list
# without the column-slab and final-reduction tables, and H_TABLES[H] is the deterministic H_TABLES[H] of those names
# for H 5120 and 7168 (the forms of record of those sizes and their rationale are the deterministic registry's); a size
# it does not spell is an error, never the H 4096 value. The column slab's calibration of those sizes is no H_TABLES
# entry: lpt_chunks reads BWD_SLAB_LPT_HIDDEN (BWD_SLAB_LPT is the H 4096 table), and bwd_slab_order reads
# BWD_SLAB_ORDER at every size; the board cells of BWD_SLAB_LPT_OVERRIDES / BWD_SLAB_ORDER_OVERRIDES name their hidden
# size in the key. BWD_DPL_BANDS (the bands of the deterministic column slab's and reduction's L2-hint forms) goes
# with the dropped column-slab and final-reduction tables.
H_TABLE_NAMES = (
    "PK_BANDS", "FN_SPLIT_PROGRAM", "FN_SPLIT_GRID", "FWD_MAP_PRODUCTION", "FWD_MAP_BANDS", "FWD_MAP_FIT",
    "FWD_MAP_CLAIM", "FWD_COEF_REGIMES", "BWD_TOKEN_PROGRAM", "BWD_TOKEN_REGIMES", "BWD_TOKEN_BANDS", "BWD_ROW_BANDS",
    "K5_GRID_BANDS", "K5_FORM_BANDS", "K5_FORM_ROWS", "FWD_FINISH_PROGRAM", "FWD_FINISH_ROWS",
    "FWD_FINISH_COL_SPLIT", "K3_TILING", "K6_CTAS_PER_SM", "FWD_MAP_XNRM",
)  # fmt: skip
H_TABLES: dict[int, dict[str, Any]] = {
    5120: {
        "PK_BANDS": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "FN_SPLIT_PROGRAM": {
            "sm_100a": ("b16", "tv128"),
            "sm_103a": ("b16", "tv128"),
            "sm_107a": ("b16", "tv128_t128"),
        },
        "FN_SPLIT_GRID": {"b16": 320, "tv128": 320, "tv128_t128": 640},
        "FWD_MAP_PRODUCTION": "nsx_g2_ol2l",
        "FWD_MAP_BANDS": {
            "sm_100a": ((0, None, "nsx_g2_ol2l"),),
            "sm_103a": ((0, None, "nsx_g2_ol2l"),),
            "sm_107a": ((0, None, "nsx_g2_ol2l"),),
        },
        "FWD_MAP_FIT": {
            "sm_100a": ("nsx_g2_ol2l", "nsx_st5_mb1"),
            "sm_103a": ("nsx_g2_ol2l", "nsx_st5_mb1"),
            "sm_107a": ("nsx_g2_ol2l", "nsx_st5_mb1"),
        },
        "FWD_MAP_CLAIM": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "FWD_MAP_XNRM": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "FWD_COEF_REGIMES": {
            "sm_100a": "round7",
            "sm_103a": "round5",
            "sm_107a": "round9",
        },
        # sm_107a: the idle-lane unit quotient forms (idle_unit, "_iu"; bitwise the forms they extend),
        # F_A for R <= 8 and dot_ao8_l2l above: in route the time F_A_iu / l2l_iu is 1.0007-1.0130 at R 16..32 and
        # 0.994-1.002 at R 8 (hbwd / hckpt / sbwd, CUDA graph, VR200 212 SMs, two nodes)
        "BWD_TOKEN_PROGRAM": {
            "sm_100a": "dot_ao8",
            "sm_103a": "dot_ao8",
            "sm_107a": "dot_ao8_l2l_iu",
        },
        "BWD_TOKEN_REGIMES": {
            "sm_100a": (("ao22_rae7_pd1_ntr", 0, 32),),
            "sm_103a": (("ao22_rae7_pd1_ntr", 0, 32),),
            "sm_107a": (("ao22_rae7_pd1_ntr_iu", 0, 8),),
        },
        "BWD_TOKEN_BANDS": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "BWD_ROW_BANDS": {
            "sm_100a": ((14927, None),),
            "sm_103a": ((14927, None),),
            "sm_107a": (),
        },
        "K5_GRID_BANDS": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "K5_FORM_BANDS": {
            "sm_100a": ((0, None, "t160"),),
            "sm_103a": ((0, None, "t160"),),
            "sm_107a": ((0, None, "t160"),),
        },
        "K5_FORM_ROWS": {"production": 2, "t160": 1},
        "FWD_FINISH_PROGRAM": {"sm_100a": "w2", "sm_103a": "w2", "sm_107a": "w1"},
        "FWD_FINISH_ROWS": {"w2": 8, "w1": 4},
        "FWD_FINISH_COL_SPLIT": 5,
        "K3_TILING": (2, 5),
        "K6_CTAS_PER_SM": {"sm_100a": 2, "sm_103a": 2, "sm_107a": 2},
    },
    7168: {
        "PK_BANDS": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "FN_SPLIT_PROGRAM": {
            "sm_100a": ("b16", "tv128"),
            "sm_103a": ("b16", "tv128"),
            "sm_107a": ("b16", "tv128_t128"),
        },
        "FN_SPLIT_GRID": {"b16": 448, "tv128": 448, "tv128_t128": 896},
        "FWD_MAP_PRODUCTION": "nsx_g2_ol2l",
        "FWD_MAP_BANDS": {
            "sm_100a": ((0, None, "nsx_g2_ol2l"),),
            "sm_103a": ((0, None, "nsx_g2_ol2l"),),
            "sm_107a": ((0, None, "nsx_g2_ol2l"),),
        },
        "FWD_MAP_FIT": {
            "sm_100a": ("nsx_g2_ol2l", "nsx_st5_mb1"),
            "sm_103a": ("nsx_g2_ol2l", "nsx_st5_mb1"),
            "sm_107a": ("nsx_g2_ol2l", "nsx_st5_mb1"),
        },
        "FWD_MAP_CLAIM": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "FWD_MAP_XNRM": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "FWD_COEF_REGIMES": {
            "sm_100a": "round7",
            "sm_103a": "round5",
            "sm_107a": "round9",
        },
        "BWD_TOKEN_PROGRAM": {
            "sm_100a": "dot_ao8",
            "sm_103a": "dot_ao8",
            "sm_107a": "dot_ao8_l2l",
        },
        "BWD_TOKEN_REGIMES": {
            "sm_100a": (("ao22_rae7_pd1_ntr", 0, 32),),
            "sm_103a": (("ao22_rae7_pd1_ntr", 0, 32),),
            "sm_107a": (("ao22_rae7_pd1_ntr", 0, 32),),
        },
        "BWD_TOKEN_BANDS": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "BWD_ROW_BANDS": {
            "sm_100a": ((14927, None),),
            "sm_103a": ((14927, None),),
            "sm_107a": (),
        },
        "K5_GRID_BANDS": {"sm_100a": (), "sm_103a": (), "sm_107a": ()},
        "K5_FORM_BANDS": {
            "sm_100a": ((0, None, "t224"),),
            "sm_103a": ((0, None, "t224"),),
            "sm_107a": ((0, None, "t224"),),
        },
        "K5_FORM_ROWS": {"production": 2, "t224": 1},
        "FWD_FINISH_PROGRAM": {"sm_100a": "w2", "sm_103a": "w2", "sm_107a": "w1"},
        "FWD_FINISH_ROWS": {"w2": 8, "w1": 4},
        "FWD_FINISH_COL_SPLIT": 7,
        "K3_TILING": (2, 7),
        # one 151552-B ring CTA per SM; two on sm_107a, whose oversized shared-memory mode holds two (the
        # sm_107a token-owner forms at 7168 are built for two CTAs per SM and launched in that mode)
        "K6_CTAS_PER_SM": {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    },
}


def _tab(name: str, hidden: int) -> Any:
    """The table ``name`` of hidden size ``hidden``: the module-level table of
    record at H 4096, ``H_TABLES[hidden]`` otherwise (``KeyError`` for a size or a
    table it does not spell: never the H 4096 value)."""
    if name not in H_TABLE_NAMES:
        raise KeyError(f"{name} is not a per-hidden-size table")
    if hidden == HIDDEN:
        return globals()[name]
    return H_TABLES[hidden][name]


def k1_units(T, sm_count, arch, hidden=HIDDEN):  # -> (P_K, units, grid)
    mb = -(-T // 128)
    best = None
    for pk in (8, 16, 32):
        units = mb * pk
        rounds = -(-units // sm_count)
        grid = min(
            2 * sm_count, units
        )  # SM-level rounds: both CTAs of an SM share its bandwidth and the ticket queue
        cost = (
            rounds * sm_count * 128 * (STREAMS * hidden // pk + 100) + 100 * pk * T
        )  # bytes-equivalent makespan + K2 partial reads
        if best is None or (cost, pk) < best[0]:
            best = ((cost, pk), pk, units, grid)
    pk = best[1]
    for above, at_most, band_pk in _tab("PK_BANDS", hidden)[arch]:
        if above < T <= at_most:
            pk = band_pk
    units = mb * pk
    return pk, units, min(2 * sm_count, units)


def fn_split_program(
    arch, want_t, hidden=HIDDEN
):  # -> the route's program (a FN_SPLIT_GRID key); want_t 0 fnp, 1 fnTp
    return _tab("FN_SPLIT_PROGRAM", hidden)[arch][want_t]


def fn_split_grid(
    arch, want_t, hidden=HIDDEN
):  # -> the route's launch grid (H / 16; H / 8 for tv128_t128)
    return _tab("FN_SPLIT_GRID", hidden)[fn_split_program(arch, want_t, hidden)]


def fwd_map_program(
    T, sm_count, arch, hidden=HIDDEN
):  # -> the mapping-pass program of record for T tokens
    program = _tab("FWD_MAP_PRODUCTION", hidden)
    for above, at_most, band in _tab("FWD_MAP_BANDS", hidden)[arch]:
        if above < T and (at_most is None or at_most >= T):
            program = band
    pk, units, grid = k1_units(T, sm_count, arch, hidden)
    fit = _tab("FWD_MAP_FIT", hidden)[arch]
    if fit is not None and program == fit[0] and units <= sm_count:
        program = fit[1]
    for base, ticket, tail, cap in _tab("FWD_MAP_CLAIM", hidden)[
        arch
    ]:  # the schedule by u = units / grid
        if program == base:
            if ticket is not None and units >= 4 * grid:
                program = ticket
            elif (
                cap is not None
                and pk == 8
                and units >= 3 * grid
                and -units % sm_count >= -(-sm_count // 8)
            ):
                program = cap
            elif tail is not None and units <= grid:
                program = tail
    for above, at_most in _tab("FWD_MAP_XNRM", hidden)[arch]:  # the X loads hinted
        if above < T <= at_most:
            program += "_xn"
    return program


def fwd_coef_program(
    T, sm_count, arch, hidden=HIDDEN
):  # -> the coefficient-pass program of record for T tokens
    regime = _tab("FWD_COEF_REGIMES", hidden)[arch]
    if regime == "production":
        return "w16"
    grid = -(-T // 8)  # mhc_det_fwd_coef.grid_rule(T, tokens_per_cta=8)
    if regime == "round2":
        if T < 4096:
            return "st16_w4"
        if grid <= 12 * sm_count:
            return "mb10_lp2"
        return "st8_lp2" if T <= 32768 else "lp2_w8_adj"
    P_K = k1_units(T, sm_count, arch, hidden)[
        0
    ]  # the host rule's K-unit count of the launch (PK_BANDS included)
    if regime in (
        "round4",
        "round5",
    ):  # the form_overrides(T, sm_count, P_K) of record
        if grid < sm_count:
            return "qe_mb10_tree" if P_K > 16 else "st16_w4_tree"
        if 2 * grid <= 9 * sm_count:
            return "qe_mb10_tree"
        if T > 32768:
            return "lp2_w8_adj"
        if P_K > 8:
            if regime == "round5":  # one merged clause, the q_direct cp.async slab
                return "st16_lp2_as_el_qd" if 2 * grid <= 27 * sm_count else "qe_mb10"
            if grid <= 13 * sm_count:
                return "st16_lp2_as_el"
            return "qe_mb10_tree" if 2 * grid <= 27 * sm_count else "qe_mb10"
        if grid <= 10 * sm_count:
            return "qe_mb10"
        return "qe_mb10_pu4" if grid <= 12 * sm_count else "st8_lp2"
    if regime == "round9":  # sm_107a's forms of record by measured-T band
        if T <= 1024:
            return "st16_w4_tree"
        if T <= 4096:
            return "pfl2_qmt"
        if T <= 8192:
            return "st16_lp2_as_el_qd"
        if T <= 14928:
            return "g2_el"
        if T <= 16263:
            return "qe_mb10_tree"
        if T <= 32768:
            return "st8_lp2_tree_asel_qd"
        return "lp2_w8_adj_qe"
    if (
        regime == "round7"
    ):  # sm_100a's round-3 regimes with its adoptions (tree forms, q_direct slab)
        if grid < sm_count:
            return "st16_w4_tree"
        if grid <= 10 * sm_count:
            return "st16_lp2_as_el_qd" if 8 < P_K <= 16 else "qe_mb10_tree"
        if grid <= 12 * sm_count:
            return "qe_mb10_pu4"
        if grid <= 14 * sm_count:  # the band regime (the rows 14928-16263 on 148 SMs)
            return "st8_lp2_as_el_qd" if P_K <= 8 else "qe_mb10"
        if T <= 32768:
            return "st8_lp2" if P_K <= 8 else "qe_mb10"
        return "lp2_w8_adj"
    if grid < sm_count:
        return "st16_w4"
    if grid <= 10 * sm_count:
        return "qe_mb10"
    if grid <= 12 * sm_count:
        return "qe_mb10_pu4"
    if T <= 32768:
        return "st8_lp2" if P_K <= 8 else "qe_mb10"
    return "lp2_w8_adj"


def bwd_group_rows(
    T, sm_count, arch, hidden=HIDDEN
):  # -> whether the token owner and the reduction run group rows
    bands = _tab("BWD_ROW_BANDS", hidden)[arch]
    return any(
        above < T and (at_most is None or at_most >= T) for above, at_most in bands
    )


def bwd_token_program(
    T, sm_count, arch, hidden=HIDDEN
):  # -> the token-owner pass's program of record for T tokens
    form = (
        "_trows_dyn" if bwd_group_rows(T, sm_count, arch, hidden) else ""
    )  # the program's group-row dynamic form
    for above, at_most, program in _tab("BWD_TOKEN_BANDS", hidden)[
        arch
    ]:  # the token-count bands come first
        if above < T and (at_most is None or at_most >= T):
            return program + form
    R = k6_grid(T, sm_count, hidden, arch)[1]
    for program, r_min, r_max in _tab("BWD_TOKEN_REGIMES", hidden)[arch]:
        if r_min <= R <= r_max:
            return program + form
    return _tab("BWD_TOKEN_PROGRAM", hidden)[arch] + form


def k5_program(
    T, sm_count, arch, hidden=HIDDEN
):  # -> the backward prepare's CTA form of record for T tokens
    for above, at_most, form in _tab("K5_FORM_BANDS", hidden)[arch]:
        if above < T and (at_most is None or at_most >= T):
            return form
    return "production"


def k5_grid(
    T, sm_count, arch, hidden=HIDDEN
):  # -> the backward prepare's launch grid for T tokens on sm_count SMs
    form = k5_program(T, sm_count, arch, hidden)
    grid = -(
        -T // _tab("K5_FORM_ROWS", hidden)[form]
    )  # the form's one-trip grid: grid_rule(T, sm_count, rows_per_cta=rows)
    if form == "production":  # the persistent bands belong to the record's form
        for above, at_most, grid_per_sm in _tab("K5_GRID_BANDS", hidden)[arch]:
            if above < T and (at_most is None or at_most >= T):
                grid = min(grid, grid_per_sm * sm_count)
    return grid


def fwd_finish_program(
    arch, hidden=HIDDEN
):  # -> the residual mixing's program of record per architecture
    return _tab("FWD_FINISH_PROGRAM", hidden)[arch]


def k4_grid_of_record(
    T, arch, hidden=HIDDEN
):  # -> the residual mixing's launch grid: ceil(col_split T / rows_per_cta)
    rows = _tab("FWD_FINISH_ROWS", hidden)[fwd_finish_program(arch, hidden)]
    return -(-(T * _tab("FWD_FINISH_COL_SPLIT", hidden)) // rows)


def k7_chunks(
    T, sm_count, slab_d=64, hidden=HIDDEN, *, arch=None
):  # -> (P, units, grid, rows_per_chunk): the deterministic column slab's one-size chunks (the cost screen below);
    # with ``arch``, the column slab's launched chunks of the board (arch, sm_count): the part count bwd_slab_parts
    # names there (its BWD_SLAB_PARTS_OVERRIDES cell), else the screen's
    S = STREAMS * hidden // (4 * slab_d)
    tiles = -(-T // 64)
    if arch is not None:
        parts = bwd_slab_parts(T, arch, hidden, sm_count=sm_count)
        if parts is not None:
            units = S * parts
            return parts, units, min(sm_count, units), 64 * (-(-tiles // parts))
    b_unit = 3 * 4 * slab_d * 2 + slab_d * 2 + 192 + 96
    best = None
    for p in range(1, min(32, tiles) + 1):
        rpc = 64 * (-(-tiles // p))
        units = S * p
        grid = min(sm_count, units)
        cost = (
            sm_count * (-(-units // sm_count)) * rpc * b_unit
            + 2 * p * 4 * MAPPING_ROWS * STREAMS * hidden
        )  # makespan bytes + partial write+read (1_572_864 B per chunk at H 4096)
        if best is None or (cost, p) < best[0]:
            best = ((cost, p), p, units, grid, rpc)
    return best[1:]


def _lpt_units(
    T, geometry, hidden=HIDDEN
):  # -> the units in draw order (every slab's big chunks, then the small ones) as [count, tiles] runs; H / 64 slabs
    P, rpc, p_big, rpc_small = geometry
    tiles, rb, rs, slabs = -(-T // 64), rpc // 64, rpc_small // 64, hidden // SLAB_D
    big = [max(0, min(rb, tiles - p * rb)) for p in range(p_big)]
    small = [max(0, min(rs, tiles - p_big * rb - q * rs)) for q in range(P - p_big)]
    runs = []
    for chunks in (big, small):
        pattern = []  # one slab's chunks as runs
        for t in chunks:
            if pattern and pattern[-1][1] == t:
                pattern[-1][0] += 1
            else:
                pattern.append([1, t])
        repeats = slabs
        if len(pattern) == 1:  # one tile count: every slab's units are one run
            pattern, repeats = [[pattern[0][0] * slabs, pattern[0][1]]], 1
        for _ in range(repeats):
            for count, t in pattern:
                if runs and runs[-1][1] == t:
                    runs[-1][0] += count
                else:
                    runs.append([count, t])
    return runs


def _lpt_makespan(
    runs, sm_count, o_tiles
):  # -> list scheduling: each unit to the least loaded SM; the largest load
    # The SMs of one load level take a run's units together: every SM's load is the same sum, in the same order, as
    # unit by unit, so the makespan is bit for bit the unit-by-unit one (the levels are few: the screen stays cheap).
    level = {0.0: min(sm_count, sum(count for count, _ in runs))}
    heap = [0.0]
    for count, tiles in runs:
        while count:
            load = heap[0]
            sms = level[load]
            moved = min(sms, count)
            if moved == sms:
                heapq.heappop(heap)
                del level[load]
            else:
                level[load] = sms - moved
            load = load + o_tiles + tiles
            if load in level:
                level[load] += moved
            else:
                level[load] = moved
                heapq.heappush(heap, load)
            count -= moved
    return max(level)


def _lpt_geometry(
    T, rb, S
):  # -> (P, rpc, p_big, rpc_small) of rb-tile big chunks and S small ones, or None
    tiles = -(-T // 64)
    if rb < 1 or S < 1:
        return None
    p_big = (tiles - 1) // rb
    rs = -(-(tiles - p_big * rb) // S)
    if p_big < 1 or p_big + S > 32:
        return None
    if S == 1 and rs == rb:
        return (p_big + 1, 64 * rb, p_big + 1, 64 * rb)
    if not 1 <= rs < rb:
        return None
    return (p_big + S, 64 * rb, p_big, 64 * rs)


@functools.lru_cache(maxsize=4096)
def _lpt_plan(
    T, sm_count, o_tiles, hidden=HIDDEN
):  # -> (one-size makespan, best makespan, best geometry) at hidden size hidden (its slabs and chunks), or None
    if T <= 0:
        return None
    P0, _, _, rpc0 = k7_chunks(T, sm_count, hidden=hidden)
    rt = rpc0 // 64
    baseline = _lpt_makespan(
        _lpt_units(T, (P0, rpc0, P0, rpc0), hidden=hidden), sm_count, o_tiles
    )
    best = None
    for rb in range(max(1, rt - 6), rt + 1):
        for S in range(1, 6):
            geometry = _lpt_geometry(T, rb, S)
            if geometry is None:
                continue
            key = (
                _lpt_makespan(
                    _lpt_units(T, geometry, hidden=hidden), sm_count, o_tiles
                ),
                geometry[0],
                -rb,
            )
            if best is None or key < best[0]:
                best = (key, geometry)
    return None if best is None else (baseline, best[0][0], best[1])


def _band(
    T, bands, table
):  # -> the value of the first band of ((t_upper, value), ..., (None, value)) with T <= t_upper
    for t_upper, value in bands:
        if t_upper is None or t_upper >= T:
            return value
    raise ValueError(f"{table} leaves T = {T} uncovered: {bands!r}")


def _board_cell(
    overrides, arch, sm_count, hidden
):  # -> (key, cell) of the board (arch, sm_count, hidden) in a table of board cells, or None (also without an SM count)
    if sm_count is None:
        return None
    key = (arch, int(sm_count), int(hidden))
    return (key, overrides[key]) if key in overrides else None


def _lpt_calibration(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> the (o_tiles, keep) at T tokens of the board's BWD_SLAB_LPT_OVERRIDES cell (or the geometry (P, rpc, p_big,
    # rpc_small) its band names), else of BWD_SLAB_LPT (H 4096) or BWD_SLAB_LPT_HIDDEN, or None
    if hidden == HIDDEN:
        entry, table = BWD_SLAB_LPT[arch], "BWD_SLAB_LPT"
    elif hidden in BWD_SLAB_LPT_HIDDEN:
        entry, table = BWD_SLAB_LPT_HIDDEN[hidden][arch], "BWD_SLAB_LPT_HIDDEN"
    else:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    table = f"{table} of {arch} at hidden {hidden}"
    board = _board_cell(BWD_SLAB_LPT_OVERRIDES, arch, sm_count, hidden)
    if board is not None:
        key, entry = board
        table = f"BWD_SLAB_LPT_OVERRIDES[{key!r}]"
    if entry is None or not isinstance(entry[0], tuple):
        return entry
    return _band(T, entry, table)


def lpt_chunks(
    T, sm_count, arch, hidden=HIDDEN
):  # -> the column slab's two-size geometry (P, rpc, p_big, rpc_small) at hidden size hidden, or None
    calibration = _lpt_calibration(T, arch, hidden, sm_count=sm_count)
    if calibration is None:
        return None
    if len(calibration) == 4:  # a band's own geometry: no screen (slab_plan checks it covers the tokens)
        return tuple(calibration)
    o_tiles, keep = calibration
    plan = _lpt_plan(T, sm_count, float(o_tiles), hidden=hidden)
    if plan is None:
        return None
    baseline, makespan, geometry = plan
    return geometry if makespan <= keep * baseline else None


def bwd_slab_order(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> the column slab's unit order at T tokens: "chunk" or "slab" (the board's BWD_SLAB_ORDER_OVERRIDES cell, else
    # BWD_SLAB_ORDER)
    if hidden not in BWD_SLAB_ORDER:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    bands = BWD_SLAB_ORDER[hidden][arch]
    table = f"BWD_SLAB_ORDER of {arch} at hidden {hidden}"
    board = _board_cell(BWD_SLAB_ORDER_OVERRIDES, arch, sm_count, hidden)
    if board is not None:
        key, bands = board
        table = f"BWD_SLAB_ORDER_OVERRIDES[{key!r}]"
    order = _band(T, bands, table)
    if order not in ("chunk", "slab"):
        raise ValueError(f"{table} names the unit order {order!r}: 'chunk' or 'slab'")
    return order


def bwd_slab_draw(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> the column slab fold's unit draw at T tokens: "ahead" or "late" (the board's BWD_SLAB_DRAW_OVERRIDES cell;
    # "ahead" on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_DRAW_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return "ahead"
    key, bands = board
    table = f"BWD_SLAB_DRAW_OVERRIDES[{key!r}]"
    draw = _band(T, bands, table)
    if draw not in ("ahead", "late"):
        raise ValueError(f"{table} names the draw {draw!r}: 'ahead' or 'late'")
    return draw


def bwd_slab_fold_at(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> where the late-draw fold folds its column slabs at T tokens: "grid" or "cta_end" (the board's
    # BWD_SLAB_FOLD_AT_OVERRIDES cell; "grid" on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_FOLD_AT_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return "grid"
    key, bands = board
    table = f"BWD_SLAB_FOLD_AT_OVERRIDES[{key!r}]"
    fold_at = _band(T, bands, table)
    if fold_at not in ("grid", "cta_end"):
        raise ValueError(
            f"{table} names the fold placement {fold_at!r}: 'grid' or 'cta_end'"
        )
    return fold_at


def bwd_slab_arrival(
    T, arch, hidden=HIDDEN, *, sm_count=None, kind="bwd_finish"
):  # -> which warp makes the column slab fold's arrivals at T tokens on the route kind ``kind``: "epi" or "w3"
    # (the board's BWD_SLAB_ARRIVAL_OVERRIDES cell on a kind of BWD_SLAB_ARRIVAL_KINDS; "epi" on every other board and
    # kind and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    if kind not in KINDS and kind not in HANDOFF_KINDS:
        raise ValueError(f"kind must be one of {KINDS + HANDOFF_KINDS}, got {kind!r}")
    board = _board_cell(BWD_SLAB_ARRIVAL_OVERRIDES, arch, sm_count, hidden)
    if board is None or kind not in BWD_SLAB_ARRIVAL_KINDS:
        return "epi"
    key, bands = board
    table = f"BWD_SLAB_ARRIVAL_OVERRIDES[{key!r}]"
    arrival = _band(T, bands, table)
    if arrival not in ("epi", "w3"):
        raise ValueError(f"{table} names the arrival {arrival!r}: 'epi' or 'w3'")
    return arrival


def bwd_slab_first_unit(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> how the after-loop fold takes each CTA's first unit at T tokens: "ticket" or "static" (the board's
    # BWD_SLAB_FIRST_UNIT_OVERRIDES cell; "ticket" on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_FIRST_UNIT_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return "ticket"
    key, bands = board
    table = f"BWD_SLAB_FIRST_UNIT_OVERRIDES[{key!r}]"
    first_unit = _band(T, bands, table)
    if first_unit not in ("ticket", "static"):
        raise ValueError(
            f"{table} names the first unit {first_unit!r}: 'ticket' or 'static'"
        )
    return first_unit


def bwd_slab_dx_store(
    T, arch, hidden=HIDDEN, *, sm_count=None, kind="bwd_finish"
):  # -> which warps issue the column slab fold's dX bulk stores at T tokens: "epi" or "w3" (the board's
    # BWD_SLAB_DX_STORE_OVERRIDES cell; "epi" on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_DX_STORE_OVERRIDES, arch, sm_count, hidden)
    if board is None or (board[0] == ("sm_100a", 148, 5120) and not _slot_kind_applies(board[0], kind)):
        return "epi"
    key, bands = board
    table = f"BWD_SLAB_DX_STORE_OVERRIDES[{key!r}]"
    dx_store = _band(T, bands, table)
    if dx_store not in ("epi", "w3"):
        raise ValueError(f"{table} names the dX store {dx_store!r}: 'epi' or 'w3'")
    return dx_store


def bwd_slab_x_stage(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> how the warp-3 dX-store fold hands on each tile's X stage at T tokens: "tile" or "box" (the board's
    # BWD_SLAB_X_STAGE_OVERRIDES cell; "tile" on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_X_STAGE_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return "tile"
    key, bands = board
    table = f"BWD_SLAB_X_STAGE_OVERRIDES[{key!r}]"
    x_stage = _band(T, bands, table)
    if x_stage not in ("tile", "box"):
        raise ValueError(f"{table} names the X stage {x_stage!r}: 'tile' or 'box'")
    return x_stage


def bwd_slab_unit_end(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> how the per-box X-stage fold orders the two store streams of a unit's last tile at T tokens: "overlap" or
    # "stg_first" (the board's BWD_SLAB_UNIT_END_OVERRIDES cell; "overlap" on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_UNIT_END_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return "overlap"
    key, bands = board
    table = f"BWD_SLAB_UNIT_END_OVERRIDES[{key!r}]"
    unit_end = _band(T, bands, table)
    if unit_end not in ("overlap", "stg_first"):
        raise ValueError(
            f"{table} names the unit end {unit_end!r}: 'overlap' or 'stg_first'"
        )
    return unit_end


def bwd_slab_reset(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> where the grid fold's unit count is reset at T tokens: "last" or "split" (the board's BWD_SLAB_RESET_OVERRIDES
    # cell; "last" on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_RESET_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return "last"
    key, bands = board
    table = f"BWD_SLAB_RESET_OVERRIDES[{key!r}]"
    reset = _band(T, bands, table)
    if reset not in ("last", "split"):
        raise ValueError(f"{table} names the count reset {reset!r}: 'last' or 'split'")
    return reset


def _slot_kind_applies(
    key, kind
):  # -> whether a slot cell of the board ``key`` applies on the route kind ``kind`` (BWD_SLAB_SLOT_KINDS; every kind
    # where the board is not listed)
    if kind not in KINDS and kind not in HANDOFF_KINDS:
        raise ValueError(f"kind must be one of {KINDS + HANDOFF_KINDS}, got {kind!r}")
    return kind in BWD_SLAB_SLOT_KINDS.get(key, (kind,))


def bwd_slab_slot_l2(
    T, arch, hidden=HIDDEN, *, sm_count=None, kind="bwd_finish"
):  # -> the L2 hint of the column slab fold's dfn slot stores at T tokens on the route kind ``kind``: "evict_last" or
    # "normal" (the board's BWD_SLAB_SLOT_L2_OVERRIDES cell on a kind its BWD_SLAB_SLOT_KINDS entry lists, every kind
    # where it has none; "evict_last" on every other board and kind and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_SLOT_L2_OVERRIDES, arch, sm_count, hidden)
    if board is None or not _slot_kind_applies(board[0], kind):
        return "evict_last"
    key, bands = board
    table = f"BWD_SLAB_SLOT_L2_OVERRIDES[{key!r}]"
    slot_l2 = _band(T, bands, table)
    if slot_l2 not in ("evict_last", "normal"):
        raise ValueError(
            f"{table} names the slot-store hint {slot_l2!r}: 'evict_last' or 'normal'"
        )
    return slot_l2


def bwd_slab_slot_drop(
    T, arch, hidden=HIDDEN, *, sm_count=None, kind="bwd_finish"
):  # -> what the column slab grid fold does with its folded dfn slot lines at T tokens on the route kind ``kind``:
    # "none" or "discard" (the board's BWD_SLAB_SLOT_DROP_OVERRIDES cell on a kind its BWD_SLAB_SLOT_KINDS entry
    # lists, every kind where it has none; "none" on every other board and kind and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_SLOT_DROP_OVERRIDES, arch, sm_count, hidden)
    if board is None or not _slot_kind_applies(board[0], kind):
        return "none"
    key, bands = board
    table = f"BWD_SLAB_SLOT_DROP_OVERRIDES[{key!r}]"
    slot_drop = _band(T, bands, table)
    if slot_drop not in ("none", "discard"):
        raise ValueError(
            f"{table} names the slot drop {slot_drop!r}: 'none' or 'discard'"
        )
    return slot_drop


def bwd_slab_store_delay(
    T, arch, hidden=HIDDEN, *, sm_count=None, kind="bwd_finish"
):  # -> the column slab fold's dX-store delay at T tokens: None (the record's own) or a delay in ns (the board's
    # BWD_SLAB_STORE_DELAY_OVERRIDES cell; None on every other board and without an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_STORE_DELAY_OVERRIDES, arch, sm_count, hidden)
    if board is None or (board[0] == ("sm_100a", 148, 5120) and not _slot_kind_applies(board[0], kind)):
        return None
    key, bands = board
    table = f"BWD_SLAB_STORE_DELAY_OVERRIDES[{key!r}]"
    delay = _band(T, bands, table)
    if delay is not None and (
        isinstance(delay, bool) or not isinstance(delay, int) or delay < 0
    ):
        raise ValueError(
            f"{table} names the dX-store delay {delay!r}: None or an int >= 0 (ns)"
        )
    return delay


def bwd_slab_parts(
    T, arch, hidden=HIDDEN, *, sm_count=None
):  # -> the column slab's one-size part count at T tokens: None (k7_chunks's cost screen) or a part count P with
    # 1 <= P <= min(32, ceil(T / 64)) (the board's BWD_SLAB_PARTS_OVERRIDES cell; None on every other board and without
    # an SM count)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    board = _board_cell(BWD_SLAB_PARTS_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return None
    key, bands = board
    table = f"BWD_SLAB_PARTS_OVERRIDES[{key!r}]"
    parts = _band(T, bands, table)
    tiles = -(-int(T) // SLAB_TILE_T)
    if parts is not None and (
        isinstance(parts, bool)
        or not isinstance(parts, int)
        or not 1 <= parts <= min(32, tiles)
    ):
        raise ValueError(
            f"{table} names the part count {parts!r} at T = {T}: None or 1 <= P <= min(32, {tiles}) "
            "(the 64-token tiles)"
        )
    return parts


def bwd_slab_atomic_program(
    T,
    sm_count,
    arch,
    hidden=HIDDEN,
    *,
    deterministic_algorithms=False,
    kind="bwd_finish",
):  # -> "lpt" where lpt_chunks gives a geometry, else "dynr"; "_os" appended where bwd_slab_order is "slab" (both at
    # the device's SM count: its board's cells); "_red" appended to "dynr" where BWD_SLAB_DFN names "red", unless
    # ``deterministic_algorithms`` (a call under torch.use_deterministic_algorithms(True)), which keeps the fold;
    # "_en" appended to a fold ("dynr" / "lpt", no "_red") where bwd_slab_slot_l2 is "normal" (the EVICT_NORMAL slot
    # stores) and "_dl" where bwd_slab_slot_drop is "discard" (the folded slot lines dropped from L2), both on the route
    # kind ``kind`` (BWD_SLAB_SLOT_KINDS); "_late_cf_w3" appended to the fold "dynr" / "dynr_os" (after "_en") where
    # bwd_slab_arrival is "w3" on the route kind ``kind`` (the warp-3 arrival form; its bands hold "dynr_os" and
    # "dynr_os_en" token counts alone), else "_late" where bwd_slab_draw is "late" (at the device's SM count), then
    # "_cf" where bwd_slab_fold_at is "cta_end" (the after-loop fold; its bands hold "dynr_late" and "dynr_en_late"
    # token counts alone); "_fs" appended to the after-loop fold "dynr_late_cf" / "dynr_en_late_cf" where
    # bwd_slab_first_unit is "static", "_dxw" to the fold "dynr" (after "_en" / "_dl") where bwd_slab_dx_store is "w3"
    # (the warp-3 dX store; its bands hold "dynr", "dynr_en" and "dynr_dl" token counts alone), "_xrb_xfb" after "_dxw"
    # where bwd_slab_x_stage is "box" (the per-box X stage; its bands hold "dynr_dxw", "dynr_en_dxw" and "dynr_dl_dxw"
    # token counts alone),
    # "_ues" after "_xrb_xfb" where bwd_slab_unit_end is "stg_first" (the ordered unit end; its bands hold
    # "dynr_en_dxw_xrb_xfb" token counts alone), "_srs" to a "dynr" /
    # "lpt" grid fold (no "_red", no "_cf") where bwd_slab_reset is "split" (the count reset in the fn split; its bands
    # hold "dynr_en_late", "dynr_en_dxw_xrb_xfb_ues" and "lpt_en" token counts alone), and last "_sd<ns>" to a "dynr"
    # fold where bwd_slab_store_delay names a delay (each at the device's SM count, with or without
    # ``deterministic_algorithms``)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    base = "dynr" if lpt_chunks(T, sm_count, arch, hidden=hidden) is None else "lpt"
    order = bwd_slab_order(T, arch, hidden, sm_count=sm_count)
    red = (
        base == "dynr"
        and BWD_SLAB_DFN.get(arch) == "red"
        and not deterministic_algorithms
    )
    if red:
        rboard = _board_cell(BWD_SLAB_RED_DX_STORE_OVERRIDES, arch, sm_count, hidden)
        if (
            rboard is not None
            and order == ("slab" if hidden == HIDDEN else "chunk")
            and _band(T, rboard[1], f"BWD_SLAB_RED_DX_STORE_OVERRIDES[{rboard[0]!r}]") == "w3"
        ):
            return base + ("_os" if order == "slab" else "") + "_dxw_xrb_xfb_sd0_red"
        return base + ("_os" if order == "slab" else "") + "_red"
    en = (
        not red
        and bwd_slab_slot_l2(T, arch, hidden, sm_count=sm_count, kind=kind) == "normal"
    )
    dl = (
        not red
        and bwd_slab_slot_drop(T, arch, hidden, sm_count=sm_count, kind=kind)
        == "discard"
    )
    w3 = (
        base == "dynr"
        and not red
        and bwd_slab_arrival(T, arch, hidden, sm_count=sm_count, kind=kind) == "w3"
    )
    late = (
        base == "dynr"
        and not red
        and (w3 or bwd_slab_draw(T, arch, hidden, sm_count=sm_count) == "late")
    )
    cf = late and (
        w3 or bwd_slab_fold_at(T, arch, hidden, sm_count=sm_count) == "cta_end"
    )
    fs = (
        cf
        and not w3
        and bwd_slab_first_unit(T, arch, hidden, sm_count=sm_count) == "static"
    )
    dxw = (
        base == "dynr"
        and not red
        and not late
        and bwd_slab_dx_store(T, arch, hidden, sm_count=sm_count, kind=kind) == "w3"
    )
    xbox = dxw and bwd_slab_x_stage(T, arch, hidden, sm_count=sm_count) == "box"
    ues = dxw and bwd_slab_unit_end(T, arch, hidden, sm_count=sm_count) == "stg_first"
    srs = (
        not red
        and not cf
        and bwd_slab_reset(T, arch, hidden, sm_count=sm_count) == "split"
    )
    delay = (
        bwd_slab_store_delay(T, arch, hidden, sm_count=sm_count, kind=kind)
        if base == "dynr" and not red
        else None
    )
    return (
        base
        + ("_os" if order == "slab" else "")
        + ("_red" if red else "")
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


def fn_split_bwd_program(
    T,
    sm_count,
    arch,
    hidden=HIDDEN,
    *,
    deterministic_algorithms=False,
    kind="bwd_finish",
):  # -> the backward fn split's chain at T tokens: "dep" or "dep1" (the board's FN_SPLIT_CHAIN_OVERRIDES cell; "dep"
    # on every other board and without an SM count), the program key of the fn split records that ship in both chains,
    # with "_srs" appended where the column slab of the same call (bwd_slab_atomic_program at the same token count, SM
    # count, architecture, hidden size, ``deterministic_algorithms`` and route kind ``kind``) carries "_srs": the fn
    # split that stores 0 to slab_cnt word 127 runs exactly with the column slab that counts its units there
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    srs = bwd_slab_reset(
        T, arch, hidden, sm_count=sm_count
    ) == "split" and "_srs" in bwd_slab_atomic_program(
        T,
        sm_count,
        arch,
        hidden,
        deterministic_algorithms=deterministic_algorithms,
        kind=kind,
    )
    suffix = "_srs" if srs else ""
    board = _board_cell(FN_SPLIT_CHAIN_OVERRIDES, arch, sm_count, hidden)
    if board is None:
        return "dep" + suffix
    key, bands = board
    table = f"FN_SPLIT_CHAIN_OVERRIDES[{key!r}]"
    chain = _band(T, bands, table)
    if chain not in ("dep", "dep1"):
        raise ValueError(f"{table} names the chain {chain!r}: 'dep' or 'dep1'")
    return chain + suffix


def k6_ctas_per_sm(hidden=HIDDEN, arch=None):  # -> the token owner's ring CTAs per SM (K6_CTAS_PER_SM)
    """``K6_CTAS_PER_SM`` of ``arch`` at ``hidden``; without an architecture, the one count every
    architecture shares there (``ValueError`` where they differ: H 7168, two on sm_107a)."""
    counts = _tab("K6_CTAS_PER_SM", hidden)
    if arch is not None:
        return counts[arch]
    if len(set(counts.values())) != 1:
        raise ValueError(
            f"K6_CTAS_PER_SM at H {hidden} differs by architecture: name the architecture"
        )
    return next(iter(counts.values()))


def k6_grid(
    T, sm_count, hidden=HIDDEN, arch=None
):  # static token chunks for the parameter partials -> (G6, R)
    groups = -(-T // 8)
    G6 = min(k6_ctas_per_sm(hidden, arch) * sm_count, groups)
    R = 8 * (-(-groups // G6))
    return G6, R


def row_grid(
    T, sm_count, grid_per_sm
):  # K3, K4, K5: the design's persistent grid (M1 form; a GRID_PER_SM > 0 entry)
    return min(T, grid_per_sm * sm_count)


def k2_grid(T):
    return -(-T // 16)


# The M2 production forms of the row streams launch one trip per CTA (the modules' ``grid_rule`` with
# ``GRID_PER_SM = 0``): ``ceil(T col_split / rows_per_cta)`` CTAs of 256 threads, the grid of ``module.grid_for``.
def row_cta_grid(
    T, rows_per_cta=1, col_split=1
):  # one (sub-)token per thread group and trip
    return -(-(T * col_split) // rows_per_cta)


def k3_grid(
    T, hidden=HIDDEN
):  # fwd_collapse (rows_per_cta=1, col_split=2 at H 4096): 2 T CTAs; ceil(T H / 2048)
    return row_cta_grid(T, *_tab("K3_TILING", hidden))


def k4_grid(T):  # fwd_finish production (rows_per_cta=4, col_split=2): ceil(T / 2) CTAs
    return row_cta_grid(T, 4, 2)


def t_pad(T: int) -> int:
    """``T_pad = 128 ceil(T / 128)``, the row count of the padded records."""
    return TILE_T * (-(-T // TILE_T))


def _round256(n: int) -> int:
    return 256 * (-(-n // 256))


@functools.lru_cache(maxsize=4096)
def host_plan(
    rows: int, sm_count: int, arch: str, hidden: int = HIDDEN
) -> dict[str, Any]:
    """Every host-rule output of one ``(T, SM count, architecture, hidden size)``:
    the token padding, the P_K band of the architecture, the
    K-unit count and grid of the mapping pass, the coefficient grid, the chunk
    count, grid and rows per chunk of the column-slab pass, the token-owner
    chunking and the flattened token ``n = 4 hidden``: the deterministic
    package's plan (but the column-slab chunks: :func:`k7_chunks` of the board,
    which takes the part count of its :data:`BWD_SLAB_PARTS_OVERRIDES` cell where
    one is named: GB300 with 152 SMs at hidden 7168 runs five chunks from 513 to
    544 tokens), then the column slab's launch values of the parameter rows
    (``prow``: 1 for the group rows, 0 for the per-CTA rows; ``param_rows``: the
    row count) and its slot count ``slot_parts``.  ``rows`` must be positive."""

    rows = int(rows)
    sm_count = int(sm_count)
    if rows <= 0:
        raise ValueError("rows must be positive")
    if sm_count <= 0:
        raise ValueError("sm_count must be positive")
    hidden = int(hidden)
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    p_k, units1, grid1 = k1_units(rows, sm_count, arch, hidden)
    parts, units7, grid7, rpc = k7_chunks(rows, sm_count, hidden=hidden, arch=arch)
    g6, r6 = k6_grid(rows, sm_count, hidden, arch)
    padded = t_pad(rows)
    groups = _ceil_div(rows, TOKEN_GROUP)
    group_rows = bwd_group_rows(rows, sm_count, arch, hidden)
    return {
        "rows": rows,
        "sm_count": sm_count,
        "arch": arch,
        "hidden": hidden,
        "n": STREAMS * hidden,
        "t_pad": padded,
        "m_tiles": padded // TILE_T,
        "p_k": p_k,
        "log2_pk": int(math.log2(p_k)),
        "k1_units": units1,
        "k1_grid": grid1,
        "k2_grid": k2_grid(rows),
        "k3_grid": k3_grid(rows, hidden),
        "k4_grid": k4_grid(rows),
        "k5_grid": k5_grid(rows, sm_count, arch, hidden),
        "parts": parts,
        "k7_units": units7,
        "k7_grid": grid7,
        "rows_per_chunk": rpc,
        "chunks": g6,
        "rows_per_cta": r6,
        "groups": groups,
        "group_rows": group_rows,
        # the parameter region: the group rows [32, ceil(T / 8)] (column g = group g) inside BWD_ROW_BANDS, else the
        # per-CTA partials [G6, 32]
        "param_dim0": PARAM_ROW_COLS if group_rows else g6,
        "param_dim1": groups if group_rows else PARAM_COLS,
        # the column slab's parameter fold: the layout of the rows the token owner wrote and their count
        "prow": int(group_rows),
        "param_rows": groups if group_rows else g6,
        # the column slab's dfn slots: one per chunk up to the 32 chunks of either geometry, and
        # never more than the 64-token tiles (a chunk without tokens writes no slot)
        "slot_parts": min(32, _ceil_div(rows, SLAB_TILE_T)),
    }


def slab_plan(
    rows: int, sm_count: int, arch: str, hidden: int = HIDDEN
) -> dict[str, int]:
    """The chunks of the column slab's ``lpt`` records of hidden size ``hidden`` for ``rows`` tokens:
    :func:`lpt_chunks`'s two-size geometry of the size, else the one-size chunks of :func:`k7_chunks` of the board at
    the size (``lpt_big_parts == lpt_parts``; always these where the size's calibration is ``None``, as at every size
    and architecture under the tables of record, and off the bands of the two board cells of
    :data:`BWD_SLAB_LPT_OVERRIDES`: B200 with 148 SMs at hidden 7168, whose geometry ``(7, 768, 5, 128)`` from 4033 to
    4096 tokens is taken as it is, and GB300 with 152 SMs at hidden 5120, whose geometries ``(5, 128, 3, 64)`` from 449
    to 512 tokens and ``(3, 192, 3, 192)`` from 513 to 576 are).  A size :data:`HIDDEN_SIZES` does not list is a
    ``ValueError`` (as in
    :func:`host_plan`).  Read at call time (not cached: :func:`_lpt_plan` caches the screen) and kept out of
    :func:`host_plan`, which the workspace envelope reads at every 64-token tile.  A geometry that is not a two-size
    partition of the rows is a ``ValueError``."""

    rows, sm_count, hidden = int(rows), int(sm_count), int(hidden)
    if rows <= 0:
        raise ValueError("rows must be positive")
    if sm_count <= 0:
        raise ValueError("sm_count must be positive")
    if hidden not in HIDDEN_SIZES:
        raise ValueError(f"hidden must be one of {HIDDEN_SIZES}, got {hidden}")
    parts, _, _, rows_per_chunk = k7_chunks(rows, sm_count, hidden=hidden, arch=arch)
    geometry = lpt_chunks(rows, sm_count, arch, hidden=hidden) or (
        parts,
        rows_per_chunk,
        parts,
        rows_per_chunk,
    )
    P, rpc, p_big, rpc_small = (int(value) for value in geometry)
    if not (
        1 <= p_big <= P <= 32
        and rpc > 0
        and rpc % SLAB_TILE_T == 0
        and rpc_small > 0
        and rpc_small % SLAB_TILE_T == 0
        and p_big * rpc + (P - p_big) * rpc_small >= rows
    ):
        raise ValueError(
            f"lpt_chunks gave {tuple(geometry)} for {rows} rows: not a two-size geometry "
            "(1 <= p_big <= P <= 32, positive multiples of 64 tokens covering the rows)"
        )
    return {
        "lpt_parts": P,
        "lpt_rows_per_chunk": rpc,
        "lpt_big_parts": p_big,
        "lpt_small_rows_per_chunk": rpc_small,
    }


_DTYPE_BYTES = {"bfloat16": 2, "float32": 4, "uint32": 4}


def workspace_regions(
    kind: str, rows: int, sm_count: int, arch: str, hidden: int = HIDDEN
) -> dict[str, Any]:
    """Byte layout of the caller-owned workspace of ``kind`` (``"fwd"`` or
    ``"bwd"``) for exactly ``rows`` tokens of hidden size ``hidden`` on a device of
    ``sm_count`` SMs and architecture ``arch`` (its P_K rule):
    ``{"regions": {name: {"offset", "bytes", "dtype", "shape"}}, "total_bytes"}``
    with every region at a 256-byte aligned offset.  ``rows == 0`` has no
    regions (nothing is launched)."""

    if kind not in WORKSPACE_REGIONS:
        raise ValueError(
            f"unknown workspace {kind!r}; the workspaces are {sorted(WORKSPACE_REGIONS)}"
        )
    rows = int(rows)
    if rows < 0:
        raise ValueError("rows must be non-negative")
    regions: dict[str, dict[str, Any]] = {}
    if rows == 0:
        return {"regions": regions, "total_bytes": 0}
    plan = host_plan(rows, sm_count, arch, hidden)
    offset = 0
    for region in WORKSPACE_REGIONS[kind]:
        shape = tuple(
            int(plan[dim]) if isinstance(dim, str) else int(dim)
            for dim in region["shape"]
        )
        nbytes = _DTYPE_BYTES[region["dtype"]] * math.prod(shape)
        regions[region["name"]] = {
            "offset": offset,
            "bytes": nbytes,
            "dtype": region["dtype"],
            "shape": shape,
        }
        offset += _round256(nbytes)
    return {"regions": regions, "total_bytes": offset}


def workspace_bytes(
    kind: str, rows: int, sm_count: int, arch: str, hidden: int = HIDDEN
) -> int:
    """Bytes of the ``kind`` workspace for exactly ``rows`` tokens of hidden size
    ``hidden`` (0 for ``rows == 0``)."""

    return int(workspace_regions(kind, rows, sm_count, arch, hidden)["total_bytes"])


@functools.lru_cache(maxsize=4096)
def workspace_bytes_upto(
    kind: str, rows: int, sm_count: int, arch: str, hidden: int = HIDDEN
) -> int:
    """Bytes of a ``kind`` workspace that serves every token count ``1..rows`` of
    hidden size ``hidden``.

    The exact size is not monotone in the token count: the K-unit count of the
    mapping pass and the chunk count of the column-slab pass step down as the
    token count grows.  Within one token tile the unit rule can only step down
    as ``T`` grows (its cost term ``100 * P_K * T`` penalises larger ``P_K``), so
    the forward maximum over a tile is at the tile's first token count; the
    backward regions are functions of the 64-token tile count and of
    ``ceil(T / 8)`` only, non-decreasing within a tile, so its maximum over a
    tile is at the tile's last token count.  The envelope is the maximum over
    the tiles up to ``rows``; a buffer of this size therefore serves any
    ``T <= rows`` and CUDA Graph replays at smaller ``T``.  The argument holds at
    every hidden size: ``hidden`` scales the N-sized regions and the column-slab
    pass's slab count, not the structure of either cost model.
    """

    rows = int(rows)
    if rows <= 0:
        return 0
    if kind == "fwd":
        probes = [(k - 1) * TILE_T + 1 for k in range(1, -(-rows // TILE_T) + 1)]
    else:
        probes = [
            min(k * SLAB_TILE_T, rows) for k in range(1, -(-rows // SLAB_TILE_T) + 1)
        ]
    return max(workspace_bytes(kind, probe, sm_count, arch, hidden) for probe in probes)


def rules_row(T: int, sm_count: int, arch: str, hidden: int = HIDDEN) -> dict[str, Any]:
    """Every host-rule output for one ``(T, sm_count, arch, hidden)`` in the column
    vocabulary of the kernels' test references (their rules table), the program
    columns included (``fn_split_program`` / ``fn_split_grid`` ... ``k5_program``,
    ``fwd_finish_program``; ``k4_grid`` is the residual mixing's grid of
    record): the deterministic package's row without its column-slab and
    reduction program columns (this package's column-slab selection is its own,
    :func:`bwd_slab_atomic_program`; no reduction), with this package's
    ``bwd_workspace_bytes`` and the column slab's chunks of the board
    (``P``, ``k7_units``, ``k7_grid``, ``rows_per_chunk``: :func:`host_plan`'s,
    the deterministic chunks but in a band of ``BWD_SLAB_PARTS_OVERRIDES``).
    ``T == 0`` is the no-launch row (its T-dependent program columns are
    empty)."""

    row: dict[str, Any] = {
        "T": T,
        "sm_count": sm_count,
        "arch": arch,
        "hidden": hidden,
        "T_pad": t_pad(T),
    }
    programs = dict(
        fn_split_program=fn_split_program(
            arch, 0, hidden
        ),  # the fnp route (fwd_prepare / fwd_recompute)
        fn_split_program_t=fn_split_program(
            arch, 1, hidden
        ),  # the fnTp route (bwd_finish)
        fn_split_grid=fn_split_grid(
            arch, 0, hidden
        ),  # the fnp route's launch grid (one grid per program in both layouts)
        fn_split_grid_t=fn_split_grid(arch, 1, hidden),  # the fnTp route's launch grid
        fwd_coef_program=fwd_coef_program(T, sm_count, arch, hidden) if T else "",
        fwd_map_program=fwd_map_program(T, sm_count, arch, hidden) if T else "",
        bwd_token_program=bwd_token_program(T, sm_count, arch, hidden) if T else "",
        k5_program=k5_program(T, sm_count, arch, hidden)
        if T
        else "",  # the backward prepare's CTA form of record
        fwd_finish_program=fwd_finish_program(arch, hidden),
    )
    if T == 0:
        row.update(
            launch=False,
            P_K=0,
            k1_units=0,
            k1_grid=0,
            P=0,
            k7_units=0,
            k7_grid=0,
            rows_per_chunk=0,
            G6=0,
            R6=0,
        )
        row.update(
            k2_grid=0,
            row_grid4=0,
            k3_grid=0,
            k4_grid=0,
            k5_grid=0,
            fwd_workspace_bytes=0,
            bwd_workspace_bytes=0,
        )
        row.update(programs)
        return row
    plan = host_plan(T, sm_count, arch, hidden)
    row.update(
        launch=True,
        P_K=plan["p_k"],
        k1_units=plan["k1_units"],
        k1_grid=plan["k1_grid"],
        P=plan["parts"],
        k7_units=plan["k7_units"],
        k7_grid=plan["k7_grid"],
        rows_per_chunk=plan["rows_per_chunk"],
        G6=plan["chunks"],
        R6=plan["rows_per_cta"],
        k2_grid=plan["k2_grid"],
        row_grid4=row_grid(T, sm_count, 4),
        k3_grid=k3_grid(T, hidden),
        k4_grid=k4_grid_of_record(T, arch, hidden),
        k5_grid=k5_grid(T, sm_count, arch, hidden),
        fwd_workspace_bytes=workspace_bytes("fwd", T, sm_count, arch, hidden),
        bwd_workspace_bytes=workspace_bytes("bwd", T, sm_count, arch, hidden),
    )
    row.update(programs)
    return row


def rules_table(
    T_values: Sequence[int] = RULES_T_VALUES,
    boards: Sequence[tuple[str, int]] = RULES_BOARDS,
    hiddens: Sequence[int] = HIDDEN_SIZES,
) -> list[dict]:
    """The rows of :func:`rules_row` for every hidden size of ``hiddens`` (in that
    order), every ``T`` (ascending, duplicates dropped) and every
    ``(architecture, SM count)`` board: the table the rule copies are checked
    against."""

    return [
        rules_row(T, sm, arch, h)
        for h in hiddens
        for T in sorted(set(T_values))
        for arch, sm in boards
    ]


# ----------------------------------------------------------------------------
# Routes


def route_key(hidden: int, kind: str) -> str:
    """Name the route of one public call: ``<kind>_h<hidden>`` (``kind`` one of
    :data:`KINDS` or :data:`HANDOFF_KINDS`)."""

    if kind not in KINDS and kind not in HANDOFF_KINDS:
        raise ValueError(f"kind must be one of {KINDS + HANDOFF_KINDS}, got {kind!r}")
    return f"{kind}_h{int(hidden)}"


def arch_for_capability(device_capability: Sequence[int]) -> str | None:
    """Name the exported architecture for one device capability, if any."""

    values = [int(value) for value in device_capability]
    if len(values) != 2:
        return None
    return ARCH_BY_CAPABILITY.get((values[0], values[1]))


def supported_hidden_sizes(arch: str) -> tuple[int, ...]:
    """Hidden sizes with every route of :data:`KINDS` on ``arch``."""

    routes = ROUTES.get(arch, {})
    return tuple(
        hidden
        for hidden in HIDDEN_SIZES
        if all(route_key(hidden, kind) in routes for kind in KINDS)
    )


def handoff_hidden_sizes(arch: str) -> tuple[int, ...]:
    """Hidden sizes with every route of :data:`KINDS` and :data:`HANDOFF_KINDS` on ``arch``: the
    sizes the pre-handoff entry points and the standalone collapse serve there."""

    routes = ROUTES.get(arch, {})
    return tuple(
        hidden
        for hidden in supported_hidden_sizes(arch)
        if all(route_key(hidden, kind) in routes for kind in HANDOFF_KINDS)
    )


def route_applies(*, device_capability: Sequence[int], hidden: int, kind: str) -> bool:
    """Whether the verified export owns one training call."""

    arch = arch_for_capability(device_capability)
    if arch is None:
        return False
    return route_key(hidden, kind) in ROUTES.get(arch, {})


def route_modules(arch: str, hidden: int, kind: str) -> tuple[str, ...]:
    """Ordered module names of one route on ``arch`` (every program the route may launch)."""

    key = route_key(hidden, kind)
    names = ROUTES.get(arch, {}).get(key)
    if not names:
        raise ValueError(
            f"unsupported Cake mHC training route {key!r} on {arch!r}; exported "
            f"hidden sizes on this architecture: {supported_hidden_sizes(arch)}"
        )
    return tuple(names)


SELECT_RULE_KINDS = (
    "rows_between",
    "ctas_band",
    "units_fit",
    "chunk_rows_band",
    "program",
    "run_time_iters",
)
# The roles whose compiled programs unroll the Sinkhorn chain for the count of
# record: a call at another count needs the role's run-time-count record.
RUN_TIME_ITERS_ROLES = ("fwd_coef", "bwd_token")
# ----------------------------------------------------------------------------
# Opt-in two-word accumulation
#
# Every kernel of record keeps each of its sums in one plain FP32 word (``accumulation="fp32"``, the default).  The
# opt-in mode ``accumulation="fp32x2"`` runs, in place of the one-word programs a call selects for a role of
# ``ACC_WORDS_ROLES``, one two-word program per architecture, role and parameter-row layout
# (``ACC_WORDS_PROGRAMS``; the key ``"<role>/rows"`` where the token owner writes the group rows of
# :func:`bwd_group_rows`): each sum of that kernel is kept as a pair of FP32 words, the running sum and its rounding
# error (Kahan-compensated promotions in the mapping pass and the column slab, compensated partials and folds in the
# token owner, TwoSum pairs in the column slab's parameter and ``dfn`` folds), and stored as one FP32 word.  It is a
# compensated FP32 sum, not FP64.  The buffers between the kernels keep their one-word layouts, so the workspaces
# and the host plan are the same, and the column slab's folds add in fixed orders: each ``dfn`` element's chunk
# slots in ascending chunk order, ``dscale`` / ``dbase`` from the parameter rows in a fixed order (the mode, like the
# default, makes no bit promise).  The other passes (the fn split, the coefficients, the collapse, the
# residual mixing, the backward prepare) run their one-word programs in both modes: no two-word form of them is
# built.  The two-word programs are built at hidden ``ACC_WORDS_HIDDEN`` and for the Sinkhorn count of record only:
# another hidden size or count is a ``NotImplementedError`` (:func:`check_accumulation`).  A two-word program runs at
# every token count of its role (the token-count bands of the one-word programs do not apply); the mode exists for
# accuracy experiments and its speed is not part of the record.  The two-word fold's record names the program key
# ``dynr_pair``, which :func:`bwd_slab_atomic_program` never returns: only this mode selects it.
ACCUMULATIONS = ("fp32", "fp32x2")
ACCUMULATION = "fp32"
ACC_WORDS_HIDDEN = 4096
ACC_WORDS_ROLES = ("fwd_map", "bwd_token", "bwd_slab")
ACC_WORDS_PROGRAMS: dict[str, dict[str, str]] = {
    "fwd_map": {
        "sm_100a": "cake_mhc_train_fwd_map__pair",
        "sm_103a": "cake_mhc_train_fwd_map__pair",
        "sm_107a": "cake_mhc_train_fwd_map__pair",
    },
    "bwd_token": {
        "sm_100a": "cake_mhc_train_bwd_token__dot_ao8_pair",
        "sm_103a": "cake_mhc_train_bwd_token__dot_ao8_pair",
        "sm_107a": "cake_mhc_train_bwd_token__dot_ao8_l2l_pair",
    },
    "bwd_token/rows": {
        "sm_100a": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_pair",
        "sm_103a": "cake_mhc_train_bwd_token__dot_ao8_trows_dyn_pair",
    },
    "bwd_slab": {
        "sm_100a": "cake_mhc_train_bwd_slab_fold__dynr_pair",
        "sm_103a": "cake_mhc_train_bwd_slab_fold__dynr_pair",
        "sm_107a": "cake_mhc_train_bwd_slab_fold__dynr_pair",
    },
}


def check_accumulation(
    accumulation: Any,
    hidden: Optional[int] = None,
    sinkhorn_iters: Optional[int] = None,
) -> str:
    """``accumulation`` when it is one of :data:`ACCUMULATIONS` (else ``ValueError``); for ``"fp32x2"`` a
    ``hidden`` other than :data:`ACC_WORDS_HIDDEN` or a ``sinkhorn_iters`` other than :data:`SINKHORN_ITERS`
    (each checked when given) is a ``NotImplementedError``: no two-word program is built for them."""

    if type(accumulation) is not str or accumulation not in ACCUMULATIONS:
        raise ValueError(
            f"accumulation must be one of {ACCUMULATIONS}, got {accumulation!r}"
        )
    if accumulation != ACCUMULATION:
        if hidden is not None and int(hidden) != ACC_WORDS_HIDDEN:
            raise NotImplementedError(
                f"accumulation={accumulation!r} runs hidden {ACC_WORDS_HIDDEN} only (the two-word programs are "
                f"built for that size alone); got hidden {hidden}"
            )
        if sinkhorn_iters is not None and int(sinkhorn_iters) != SINKHORN_ITERS:
            raise NotImplementedError(
                f"accumulation={accumulation!r} runs sinkhorn_iters={SINKHORN_ITERS} only (the two-word programs "
                f"have no run-time-count form); got sinkhorn_iters={sinkhorn_iters}"
            )
    return accumulation


def two_word_modules(
    names: Sequence[str], arch: str, hidden: int, *, rows: int, sm_count: int
) -> tuple[str, ...]:
    """``names`` (a selection of one call) with each record of a role of :data:`ACC_WORDS_ROLES` replaced by the
    two-word program of its architecture, role and parameter-row layout (:data:`ACC_WORDS_PROGRAMS`; the group-row
    form where :func:`bwd_group_rows` holds for ``rows`` tokens); every other record is kept.  A role whose table has
    no program of ``arch`` is a ``NotImplementedError``."""

    check_accumulation("fp32x2", hidden)
    group_rows = bwd_group_rows(int(rows), int(sm_count), arch, int(hidden))
    out = []
    for name in names:
        role = MODULES[name]["role"]
        if role not in ACC_WORDS_ROLES:
            out.append(name)
            continue
        key = f"{role}/rows" if group_rows and f"{role}/rows" in ACC_WORDS_PROGRAMS else role
        program = ACC_WORDS_PROGRAMS[key].get(arch)
        if program is None:
            raise NotImplementedError(
                f"accumulation='fp32x2' has no two-word {key!r} program on {arch!r}"
            )
        out.append(program)
    return tuple(out)


# The host rules a ``program`` selection rule may name (the record's program key must equal the rule's value).
PROGRAM_RULES = (
    "fwd_map_program",
    "fwd_coef_program",
    "bwd_token_program",
    "bwd_slab_atomic_program",
    "fn_split_bwd_program",
)


def _selects(
    rule: Optional[dict[str, Any]],
    rows: int,
    sm_count: int,
    arch: str,
    sinkhorn_iters: int = SINKHORN_ITERS,
    hidden: int = HIDDEN,
    deterministic_algorithms: bool = False,
    route_kind: str = "bwd_finish",
) -> bool:
    if rule is None:
        return True
    kind = rule["kind"]
    if kind not in SELECT_RULE_KINDS:
        raise ValueError(f"unknown Cake mHC training selection rule: {kind!r}")
    if kind == "run_time_iters":
        return int(sinkhorn_iters) != SINKHORN_ITERS
    if kind == "program":
        if rule["rule"] not in PROGRAM_RULES:
            raise ValueError(
                f"unknown Cake mHC training program rule: {rule['rule']!r}"
            )
        host_rule = globals()[rule["rule"]]
        if rule["rule"] in ("bwd_slab_atomic_program", "fn_split_bwd_program"):
            program = host_rule(
                rows,
                sm_count,
                arch,
                hidden,
                deterministic_algorithms=deterministic_algorithms,
                kind=route_kind,
            )
        else:
            program = host_rule(rows, sm_count, arch, hidden)
        return program == rule["program"]
    if kind == "chunk_rows_band":
        rows_per_cta = k6_grid(rows, sm_count, hidden, arch)[1]
        return any(
            int(lo) <= rows_per_cta and (hi is None or rows_per_cta <= int(hi))
            for lo, hi in rule["ranges"]
        )
    at_most = rule["at_most"]
    if not (rows > int(rule["above"]) and (at_most is None or rows <= int(at_most))):
        return False
    if kind == "rows_between":
        return True
    if kind == "units_fit":
        return (k1_units(rows, sm_count, arch, hidden)[1] <= sm_count) == bool(
            rule["fit"]
        )
    grid = _ceil_div(rows, int(rule["tile_rows"]))
    lo, hi = rule["lo_ctas_per_sm"], rule["hi_ctas_per_sm"]
    if lo is not None:
        bound = int(lo) * int(sm_count)
        if not (grid >= bound if rule["lo_inclusive"] else grid > bound):
            return False
    if hi is not None:
        bound = int(hi) * int(sm_count)
        if not (grid <= bound if rule["hi_inclusive"] else grid < bound):
            return False
    return True


def _program_key(name: str) -> str:  # -> the record's select-rule program key ("" for a record without one)
    return (MODULES[name]["select_rule"] or {}).get("program", "")


def selected_modules(
    arch: str,
    hidden: int,
    kind: str,
    *,
    rows: int,
    sm_count: int,
    sinkhorn_iters: int = SINKHORN_ITERS,
    accumulation: str = ACCUMULATION,
    deterministic_algorithms: bool = False,
) -> tuple[str, ...]:
    """Ordered module names one public call launches on ``arch`` for ``rows`` tokens
    on a device of ``sm_count`` SMs (``deterministic_algorithms``: the call runs under
    ``torch.use_deterministic_algorithms(True)``, which selects the column slab's
    fold where :data:`BWD_SLAB_DFN` names ``"red"``: :func:`bwd_slab_atomic_program`).

    Each module's recorded ``select_rule`` names the calls it owns
    (``rows_between``: ``above < rows <= at_most``, ``at_most`` ``None`` =
    unbounded; ``units_fit``: the same row range when ``k1_units(rows, sm_count,
    arch).units <= sm_count`` equals its ``fit`` -- the mapping pass's
    one-CTA-per-SM regime; ``ctas_band``: the same row range when ``ceil(rows /
    tile_rows)`` lies in the band ``lo_ctas_per_sm x sm_count .. hi_ctas_per_sm
    x sm_count`` with the recorded end inclusivity (``None`` = unbounded) -- the
    round-3 coefficient-pass regimes keyed on the device's SM count; ``chunk_rows_band``:
    ``k6_grid(rows, sm_count, hidden, arch).R`` lies in one of ``ranges`` -- the token-owner
    pass's regimes; ``program``: the named host rule (``fwd_map_program``,
    ``fwd_coef_program``, ``bwd_token_program``, ``bwd_slab_atomic_program`` or
    ``fn_split_bwd_program``)
    at ``(rows, sm_count, arch, hidden)`` (the column slab's rule also at the
    route kind ``kind``) equals the record's program key --
    the mapping-pass forms of sm_103a and
    sm_100a outside the fit regime (the ``nsx`` record ``__tk`` also where the
    rule names the ticket form ``tk_nsx_ct``, which is not exported and is
    bitwise ``nsx``; the ``ns96_g2_ol2l`` record ``__tk`` likewise for
    ``tk_ns96_g2_ol2l_ct``) and of sm_107a to 32768 tokens, the
    coefficient-pass forms of record, the token-owner forms of record (their
    group-row forms ``_trows_dyn`` inside ``BWD_ROW_BANDS``) and the column
    slab's forms and the backward fn splits of the forms that ship in both
    chains;
    ``run_time_iters``: every call whose
    ``sinkhorn_iters`` is not :data:`SINKHORN_ITERS` -- the run-time-count forms
    of the coefficient pass and the token-owner pass, which then stand in for
    every other record of their ``role``; ``None`` = every call); exactly the
    modules whose rule admits the call are launched, in route order.  Every
    rule reads the record's own hidden size.  A route without a run-time-count
    record for a role of :data:`RUN_TIME_ITERS_ROLES` runs the count of record
    only: another count is a ``NotImplementedError``.  The rules of record are
    :func:`fn_split_program`, :func:`fwd_map_program`, :func:`fwd_coef_program`,
    :func:`bwd_token_program`, :func:`bwd_slab_atomic_program` and
    :func:`fn_split_bwd_program` (the
    deterministic package's selection on every route but the column slab's,
    this package's column-slab rule at every hidden size, at the call's SM
    count: on sm_103a at 5120 / 7168, whose route holds the ``dynr__h<H>`` and
    ``dynr_os__h<H>`` records (at 5120 also the two-size record below, at 7168
    also the late-draw, warp-3 dX-store and per-box X-stage records below), the
    rule names one of these at every token count, and on sm_107a, whose route holds each fold record beside its
    reduction record (``dynr`` / ``dynr_red`` and ``dynr_os`` / ``dynr_os_red``
    at every hidden size), it names the reduction form unless ``deterministic_algorithms``
    and ``dynr_os`` / ``dynr_os_red`` only on the boards whose cell of
    ``BWD_SLAB_ORDER_OVERRIDES`` names ``"slab"``; on sm_100a / sm_103a at 4096
    and 7168 the route holds each fold record beside its late-draw record
    where the architecture has one, and the rule names it in the ``"late"``
    bands of ``BWD_SLAB_DRAW_OVERRIDES``, and the after-loop record of
    ``dynr_late`` (sm_100a at 4096 and 7168, sm_103a at 4096) in the
    ``"cta_end"`` bands of ``BWD_SLAB_FOLD_AT_OVERRIDES``; on sm_100a at 5120
    ``bwd_finish`` holds ``dynr_os`` beside its warp-3 arrival record
    ``dynr_os_late_cf_w3``, which the rule names in the ``"w3"`` bands of
    ``BWD_SLAB_ARRIVAL_OVERRIDES`` on that kind alone (``bwd_finish_handoff``
    holds no such record, and the rule names ``dynr_os`` there); on sm_100a at
    4096 the route holds ``dynr_late_cf`` beside its static-first-unit record
    ``dynr_late_cf_fs``, which the rule names in the ``"static"`` bands of
    ``BWD_SLAB_FIRST_UNIT_OVERRIDES``, and at 7168 ``dynr`` and ``dynr_late_cf``
    beside their records without the dX-store delay (``dynr_sd0``,
    ``dynr_late_cf_sd0``), which it names in the 0-ns bands of
    ``BWD_SLAB_STORE_DELAY_OVERRIDES``, and ``dynr`` beside the two-size record
    ``lpt``, which it names in the geometry band of ``BWD_SLAB_LPT_OVERRIDES``;
    on sm_100a ``bwd_finish`` also holds the EVICT_NORMAL forms
    ``dynr_en_late_cf_fs`` (4096), ``dynr_os_en_late_cf_w3`` (5120),
    ``dynr_en_late_cf`` and ``dynr_en_late_cf_sd0`` (7168), which the rule
    names in the ``"normal"`` bands of ``BWD_SLAB_SLOT_L2_OVERRIDES``, and the
    slot-drop copy ``dynr_os_dl`` (4096 and 5120), which it names in the
    ``"discard"`` bands of ``BWD_SLAB_SLOT_DROP_OVERRIDES``, both on that kind
    alone (``BWD_SLAB_SLOT_KINDS``; ``bwd_finish_handoff`` holds none of them);
    on sm_103a at 7168 the route holds ``dynr`` beside its warp-3 dX-store
    record without the dX-store delay (``dynr_dxw_sd0``), which the rule names
    in the ``"w3"`` bands of ``BWD_SLAB_DX_STORE_OVERRIDES`` (the 0-ns bands of
    that board's ``BWD_SLAB_STORE_DELAY_OVERRIDES`` cell), and that beside its
    per-box X-stage record (``dynr_dxw_xrb_xfb_sd0``), which the rule names in
    the ``"box"`` bands of ``BWD_SLAB_X_STAGE_OVERRIDES``, and that beside its
    unit-end record (``dynr_dxw_xrb_xfb_ues_srs_sd0``, which no cell names) and
    that record's copy with the EVICT_NORMAL slot stores
    (``dynr_en_dxw_xrb_xfb_ues_srs_sd0``), which the rule names in the
    ``"stg_first"`` bands of ``BWD_SLAB_UNIT_END_OVERRIDES`` with the
    ``"split"`` bands of ``BWD_SLAB_RESET_OVERRIDES`` and the ``"normal"``
    bands of ``BWD_SLAB_SLOT_L2_OVERRIDES``, ``dynr``, ``dynr_dxw_sd0`` and
    ``dynr_dxw_xrb_xfb_sd0`` each beside its record that drops the folded slot
    lines from L2 (``dynr_dl``, ``dynr_dl_dxw_sd0``, ``dynr_dl_dxw_xrb_xfb_sd0``),
    which the rule names in the ``"discard"`` bands of
    ``BWD_SLAB_SLOT_DROP_OVERRIDES`` (from 513 to 544 tokens over the five
    chunks of ``BWD_SLAB_PARTS_OVERRIDES``),
    and ``dynr_late`` beside its departure-free copy with the EVICT_NORMAL slot
    stores (``dynr_en_late_srs``), which the rule names in the ``"split"`` and
    ``"normal"`` bands; on sm_103a at 5120 (``bwd_finish`` and
    ``bwd_finish_handoff``) the route holds ``dynr`` beside the two-size record
    ``lpt_en_srs``, which the rule names in the geometry bands of
    ``BWD_SLAB_LPT_OVERRIDES`` (with the ``"split"`` and ``"normal"`` bands);
    the fn split of ``bwd_finish`` is one
    record per architecture and hidden size, except on sm_100a at every hidden
    size and on sm_103a at 4096 and 7168, where the route holds the ``_dep`` and
    ``_dep1`` records (on sm_103a at 7168 also the ``_dep_srs`` record), and on
    sm_103a at 5120, where both route kinds hold the ``_dep`` and ``_dep_srs``
    records; there :func:`fn_split_bwd_program` (at the call's mode and route
    kind) picks one at every token count).  A route
    with column-slab records selects exactly one of them: a call whose
    column-slab program (``BWD_SLAB_LPT``, ``BWD_SLAB_LPT_HIDDEN``,
    ``BWD_SLAB_ORDER``, ``BWD_SLAB_LPT_OVERRIDES``,
    ``BWD_SLAB_ORDER_OVERRIDES``, ``BWD_SLAB_DRAW_OVERRIDES``,
    ``BWD_SLAB_FOLD_AT_OVERRIDES``, ``BWD_SLAB_ARRIVAL_OVERRIDES``,
    ``BWD_SLAB_FIRST_UNIT_OVERRIDES``, ``BWD_SLAB_DX_STORE_OVERRIDES``,
    ``BWD_SLAB_X_STAGE_OVERRIDES``, ``BWD_SLAB_UNIT_END_OVERRIDES``,
    ``BWD_SLAB_RESET_OVERRIDES``, ``BWD_SLAB_SLOT_L2_OVERRIDES``,
    ``BWD_SLAB_SLOT_DROP_OVERRIDES``, ``BWD_SLAB_SLOT_KINDS``,
    ``BWD_SLAB_STORE_DELAY_OVERRIDES``) has no record on the route is a
    ``ValueError``, never a backward without the column slab.  A selection
    that holds a column slab counting its units on ``slab_cnt`` word 127
    (``_srs``) without the fn split that stores 0 there (``_srs``), or that fn
    split without that column slab, is a ``ValueError`` too.  With
    ``accumulation="fp32x2"`` (:func:`check_accumulation`) the records of the
    roles of :data:`ACC_WORDS_ROLES` are then replaced by their two-word
    programs (:func:`two_word_modules`).
    """

    check_accumulation(accumulation, hidden, sinkhorn_iters)
    rows, sinkhorn_iters = int(rows), int(sinkhorn_iters)
    route = route_modules(arch, hidden, kind)
    # At a count other than the count of record, the run-time-count record of a role replaces the role's
    # compiled records (whose chain is unrolled for SINKHORN_ITERS).
    run_time_roles = (
        {
            MODULES[name]["role"]
            for name in route
            if (MODULES[name]["select_rule"] or {}).get("kind") == "run_time_iters"
        }
        if sinkhorn_iters != SINKHORN_ITERS
        else set()
    )
    if sinkhorn_iters != SINKHORN_ITERS:
        compiled_only = sorted(
            {
                MODULES[name]["role"]
                for name in route
                if MODULES[name]["role"] in RUN_TIME_ITERS_ROLES
            }
            - run_time_roles
        )
        if compiled_only:
            raise NotImplementedError(
                f"the {route_key(hidden, kind)!r} route on {arch!r} runs "
                f"sinkhorn_iters={SINKHORN_ITERS} only (no run-time-count program of "
                f"{compiled_only}); got sinkhorn_iters={sinkhorn_iters}"
            )
    names = tuple(
        name
        for name in route
        if (
            (MODULES[name]["select_rule"] or {}).get("kind") == "run_time_iters"
            or MODULES[name]["role"] not in run_time_roles
        )
        and _selects(
            MODULES[name]["select_rule"],
            rows,
            int(sm_count),
            arch,
            sinkhorn_iters,
            MODULES[name]["hidden"],
            deterministic_algorithms,
            kind,
        )
    )
    if not names:
        raise ValueError(
            f"no exported module of the {route_key(hidden, kind)!r} route on {arch!r} admits {rows} rows"
        )
    slabs = [name for name in names if MODULES[name]["role"] == "bwd_slab"]
    if len(slabs) != 1 and any(MODULES[name]["role"] == "bwd_slab" for name in route):
        raise ValueError(
            f"the {route_key(hidden, kind)!r} route on {arch!r} selects {len(slabs)} column-slab records for "
            f"{rows} rows on {sm_count} SMs ({slabs}): the column-slab program of the call needs exactly one"
        )
    srs_slabs = [name for name in slabs if "_srs" in _program_key(name)]
    splits = [name for name in names if MODULES[name]["role"] == "fn_split_bwd"]
    srs_splits = [name for name in splits if "_srs" in _program_key(name)]
    if bool(srs_slabs) != bool(srs_splits):
        raise ValueError(
            f"the {route_key(hidden, kind)!r} route on {arch!r} selects the column slab {slabs} with the fn split "
            f"{splits} for {rows} rows on {sm_count} SMs: a column slab that counts its units on slab_cnt word 127 "
            "('_srs') runs only with the fn split that stores 0 there ('_srs'), and that fn split only with it"
        )
    if accumulation != ACCUMULATION:
        names = two_word_modules(names, arch, hidden, rows=rows, sm_count=sm_count)
    return names


# ----------------------------------------------------------------------------
# Programmatic dependent launch per call
#
# The binding of a ``use_pdl == "runtime"`` record takes ``enable_pdl`` (0 / 1) as
# its last host argument before the grid.  ``PDL_OFF_BANDS[arch][edge][path]``
# lists the token-count bands ``(above, at_most]`` where the attribute is off on
# one edge (the dependent kernel after its predecessor) of one call path
# (``"forward"``: the forward prepare; ``"checkpoint"``: the backward after a
# replayed forward prefix; ``"backward"``: the backward from saved statistics);
# elsewhere, and on every edge without a band, the attribute is on.
# ``PDL_BAND_OVERRIDES[(arch, sm_count, hidden)][edge][path]`` replaces that
# cell for the launches on ``arch`` with ``sm_count`` SMs at hidden size
# ``hidden`` (``None``: any).  The most specific key that holds the cell wins:
# ``(arch, sm_count, hidden)``, then ``(arch, sm_count, None)``, then
# ``(arch, None, hidden)``, then ``PDL_OFF_BANDS``.  A launch without an SM
# count matches only the keys without one.  An override band ``(above, None)``
# has no upper end.

PDL_PATHS = ("forward", "backward", "checkpoint")
# Library stem -> the edge its records sit on (predecessor -> dependent).  The
# bands of PDL_OFF_BANDS are the deterministic package's on the edges this
# package has (the column slab (every form), launched behind the fn
# split that the token-owner pass releases at once, takes the deterministic
# column slab's K6->K7 bands, except on sm_107a, where its own cell of
# PDL_BAND_OVERRIDES keeps the attribute on; there is no K7->K8 edge).  ``K4->C``: the standalone
# collapse (``collapse_fwd``, the pre handoff's final collapse) after the last sublayer's residual mixing; no band (on).
PDL_EDGES = {
    "cake_mhc_train_bwd_prepare": "K1->K5",
    "cake_mhc_train_bwd_slab_fold": "K6->K7",
    "cake_mhc_train_bwd_slab_red": "K6->K7",
    "cake_mhc_train_collapse_fwd": "K4->C",
    "cake_mhc_train_fwd_collapse": "K1->K3",
}
PDL_OFF_BANDS: dict[str, dict[str, dict[str, tuple[tuple[int, int], ...]]]] = {
    "sm_100a": {
        "K1->K3": {
            "forward": ((4096, 8192),),
        },
        "K1->K5": {
            "checkpoint": ((4096, 8192),),
        },
        "K6->K7": {
            "checkpoint": ((1024, 8192),),
        },
    },
    "sm_103a": {
        "K1->K3": {
            "forward": ((4096, 16263),),
        },
        "K1->K5": {
            "checkpoint": ((4096, 16263),),
        },
        "K6->K7": {
            "checkpoint": ((4096, 8192),),
        },
    },
    "sm_107a": {
        "K6->K7": {
            "checkpoint": ((3583, 4096),),
        },
    },
}
# This package's own bands, measured on its kernels on B200 (sm_100a, 148 SMs):
# package-level A/B of these bands against PDL_OFF_BANDS on the forward and
# checkpointed-step CUDA graphs, 16 replay groups x 30 replays, paired, at 22
# token counts per hidden size, with checkpointed-step sweeps at the edges of
# the new band (2952..3000, 3464..3512).  The collapse (K1->K3, forward) and the
# backward prepare (K1->K5, checkpoint) stall with the attribute on in
# (2944, 3456] tokens, where the mapping pass runs ceil(T / TILE_T) = 24..27
# token tiles (the deterministic checkpointed step shows the same step on B200,
# none on GB200 or GB300); off there, the forward is 3.1..6.5 us and the
# checkpointed step 13.3..27.5 us faster (16 of 16 groups at hidden 4096, 5120
# and 7168).  The column slab (K6->K7, checkpoint) is on in (2048, 4096] at
# hidden 4096 (the checkpointed step 0.80 us faster at 2304, 16 of 16; 0.25 us
# at 2560, 15 of 16) and from 2048 tokens at 5120 (1.13 us at 2048 and 0.86 us
# at 2304, 16 of 16; 3.51 us at 8192, 12 of 16), and off from 897 tokens at
# 7168 (0.68..2.86 us faster from 913 to 1024 tokens, 15 or 16 of 16; from 705
# to 897 tokens off gained nothing and lost up to 0.52 us); at 7168 the band
# stops at 8192 because the gains above it did not repeat.
# On GB300 (sm_103a, 152 SMs), the same A/B at 22 to 34 token counts per hidden
# size: the column slab (K6->K7, checkpoint) is off from 832 tokens on at hidden
# 7168 (the checkpointed step 0.53..6.29 us faster from 832 to 4096 tokens and
# 2.16..42.17 us from 9216 to 65536, 13 to 16 of 16 groups), in (1087, 1920] at
# 5120 (2.43..6.81 us, 15 or 16 of 16; at 1025 tokens off was faster in one run
# and slower in the next) and above 24576 (0.50..12.68 us, 13 to 15 of 16), and
# in (1151, 2112] at 4096 (0.47..2.37 us faster at 1536, 2048 and 2112 in every
# run; from 1025 to 1151 tokens off was faster in one run and slower in
# another); at 4096 and 5120 the deterministic (4096, 8192] band stays, and the
# other edges keep PDL_OFF_BANDS.
# On GB200 (sm_100a, 152 SMs), per-edge scans of the same graphs at 22 to 44
# token counts per hidden size: the collapse (K1->K3, forward) and the backward
# prepare (K1->K5, checkpoint) stall with the attribute on in (2944, 3584]
# tokens, 24 to 28 token tiles (off there, the forward is 3.3..6.5 us and the
# checkpointed step 9.6..20.5 us faster per edge, 16 of 16 groups at hidden
# 4096, 5120 and 7168; at 2944 and from 3648 tokens off gained nothing).  The
# column slab (K6->K7, checkpoint) is off in (1024, 2159] at hidden 4096 (on was
# 0.66..1.50 us slower at 2113 to 2144 tokens and 0.55..0.63 us faster from
# 2160) and on above, off in (1024, 1984] and (7168, 8192] at 5120 (on was
# 0.67..1.39 us faster from 1985 to 2046 tokens, 16 of 16 groups, and 0.39 us
# slower at 8192) and on between, and off from 769 tokens on at 7168.
# On sm_107a (R200) the column slab (K6->K7, checkpoint) keeps the attribute on at every token count and SM count
# (hidden 4096): the deterministic band (3583, 4096] is the deterministic column slab's, measured on its own kernel,
# and this package's column slab launches behind the atomic fn split. On R200 with 212 SMs (HBM at 3186 MHz), the
# checkpointed step with the attribute off at every token count against on (4 processes, one per GPU; events with a
# 512 MiB L2 flush before every call, and CUDA graphs): off is slower beyond the identical-arm control in both
# timings at 2048, 2880, 2944, 3072, 3456, 3584, 3840 and 4096 tokens (events: 0.79..2.14 us per call, 4 of 4
# processes; CUDA graphs: 3 or 4 of 4) and not faster at 8192.
# B300 (sm_103a, 148 SMs) is not measured and keeps PDL_OFF_BANDS.
PDL_BAND_OVERRIDES: dict[
    tuple[str, int | None, int | None],
    dict[str, dict[str, tuple[tuple[int, int | None], ...]]],
] = {
    ("sm_100a", 148, None): {
        "K1->K3": {
            "forward": ((2944, 3456), (4096, 8192)),
        },
        "K1->K5": {
            "checkpoint": ((2944, 3456), (4096, 8192)),
        },
    },
    ("sm_100a", 148, 4096): {
        "K6->K7": {
            "checkpoint": ((1024, 2048), (4096, 8192)),
        },
    },
    ("sm_100a", 148, 5120): {
        "K6->K7": {
            "checkpoint": ((1024, 2047),),
        },
    },
    ("sm_100a", 148, 7168): {
        "K6->K7": {
            "checkpoint": ((896, 8192),),
        },
    },
    ("sm_100a", 152, None): {
        "K1->K3": {
            "forward": ((2944, 3584), (4096, 8192)),
        },
        "K1->K5": {
            "checkpoint": ((2944, 3584), (4096, 8192)),
        },
    },
    ("sm_100a", 152, 4096): {
        "K6->K7": {
            "checkpoint": ((1024, 2159),),
        },
    },
    ("sm_100a", 152, 5120): {
        "K6->K7": {
            "checkpoint": ((1024, 1984), (7168, 8192)),
        },
    },
    ("sm_100a", 152, 7168): {
        "K6->K7": {
            "checkpoint": ((768, None),),
        },
    },
    ("sm_103a", 152, 4096): {
        "K6->K7": {
            "checkpoint": ((1151, 2112), (4096, 8192)),
        },
    },
    ("sm_103a", 152, 5120): {
        "K6->K7": {
            "checkpoint": ((1087, 1920), (4096, 8192), (24576, None)),
        },
    },
    ("sm_103a", 152, 7168): {
        "K6->K7": {
            "checkpoint": ((831, None),),
        },
    },
    ("sm_107a", None, 4096): {
        "K6->K7": {
            "checkpoint": (),
        },
    },
}


def pdl_edge(library: str) -> str | None:
    """The edge of one library's records (``None`` for a kernel outside :data:`PDL_EDGES`)."""

    return PDL_EDGES.get(library.split("__", 1)[0])


def enable_pdl(
    name: str, rows: int, arch: str, path: str, sm_count: int | None = None
) -> int:
    """The ``enable_pdl`` argument of one launch of record ``name`` for ``rows`` tokens
    on ``arch`` with ``sm_count`` SMs (``None``: no SM count) along ``path``: 0
    inside a band of the record's edge, 1 elsewhere (a record whose ``use_pdl`` is
    not ``"runtime"`` takes no such argument and reads 1).  The bands are the cell
    of :data:`PDL_BAND_OVERRIDES` under the most specific key that holds one --
    ``(arch, sm_count, hidden)``, ``(arch, sm_count, None)``, ``(arch, None,
    hidden)``, with the record's hidden size -- else the cell of
    :data:`PDL_OFF_BANDS`.  An override cell without a band still counts as one:
    it keeps the attribute on at every token count."""

    if path not in PDL_PATHS:
        raise ValueError(f"unknown Cake mHC training call path: {path!r}")
    record = MODULES[name]
    if record["launch"]["use_pdl"] != "runtime":
        return 1
    edge = pdl_edge(record["library"])
    if edge is None:
        raise ValueError(
            f"record {name!r} takes the per-call attribute but its library sits on no edge of PDL_EDGES"
        )
    hidden = int(record["hidden"])
    keys: list[tuple[str, int | None, int | None]] = [(arch, None, hidden)]
    if sm_count is not None:
        sm = int(sm_count)
        keys = [(arch, sm, hidden), (arch, sm, None), *keys]
    bands = PDL_OFF_BANDS.get(arch, {}).get(edge, {}).get(path, ())
    for key in keys:
        cell = PDL_BAND_OVERRIDES.get(key, {}).get(edge, {}).get(path)
        if cell is not None:
            bands = cell
            break
    rows = int(rows)
    for above, at_most in bands:
        if int(above) < rows and (at_most is None or rows <= int(at_most)):
            return 0
    return 1


def workspace_kind(kind: str) -> str | None:
    """The workspace a route holds (``"fwd"`` / ``"bwd"``), or ``None``."""

    if kind not in KINDS and kind not in HANDOFF_KINDS:
        raise ValueError(f"kind must be one of {KINDS + HANDOFF_KINDS}, got {kind!r}")
    return WORKSPACE_OF_KIND.get(kind)


# ----------------------------------------------------------------------------
# Launch


def _ceil_div(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    return -(-int(numerator) // int(denominator))


@functools.cache
def sm_count(device_index: int) -> int:
    """Streaming multiprocessor count of one CUDA device (immutable per process)."""

    import torch

    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def launch_grid(
    record: dict[str, Any], rows: int, *, device_index: int
) -> tuple[int, int, int]:
    """Launch grid of one module for ``rows`` tokens under its recorded grid rule.

    ``fixed`` modules launch exactly ``ctas`` CTAs (the fn splits).  ``tiles``
    modules launch ``ceil(rows / rows_per_tile)`` CTAs
    (the coefficient pass).  ``rows_per_cta`` modules launch
    ``ceil(rows * col_split / rows_per_cta)`` CTAs, capped at ``grid_limit``
    when positive, else at ``grid_per_sm * SM count`` when positive (the row
    streams, one (sub-)token per thread group and trip: :func:`k3_grid` =
    ``2 rows`` for the collapse, :func:`k4_grid` = ``ceil(rows / 2)`` for the
    residual mixing, :func:`k5_grid` for the backward prepare: ``ceil(rows / 2)``,
    capped at ``grid_per_sm x SM count`` inside a band of ``K5_GRID_BANDS`` --
    2 x SMs for ``rows <= 4096`` on sm_103a and for
    ``rows <= 1024`` on sm_100a, the band record's ``grid_per_sm``; no cap on
    the other records).  ``units_bounded`` modules launch
    ``min(ctas_per_sm * SM count, ceil(rows / tile_rows) * P_K)`` persistent
    CTAs over the (token tile, K unit) work units by static grid-stride (the
    mapping pass; ``P_K`` from :func:`k1_units`; the ticket region is bound for
    the opt-in ticket schedule and left unread by the static form).  ``chunks`` modules
    launch ``min(ctas_per_sm * SM count, ceil(rows / group_rows))`` CTAs, each
    owning a static run of token groups (the token-owner pass; ``ctas_per_sm`` of a
    ``k6_grid`` rule is :func:`k6_ctas_per_sm` of the device's architecture, the G6 of
    :func:`k6_grid`: two on sm_107a at hidden 7168).  ``slab_chunks``
    modules launch ``min(SM count, slabs * P)`` CTAs over (column slab, token
    chunk) units (the column-slab pass; ``P`` from :func:`host_plan`, the
    :func:`k7_chunks` of the board, or
    :func:`slab_plan`'s ``lpt_parts`` for the ``lpt_chunks`` rule; every form
    draws the units from the backward workspace's self-resetting ticket word,
    but ``dynr_late_cf_fs`` and ``dynr_en_late_cf_fs`` start each CTA on unit
    ``bid`` without a draw).
    Every rule reads the record's hidden size (``record["hidden"]``): ``P_K``,
    ``P`` and the fixed grids and slab counts of the records follow it.
    ``rows`` must be positive; the public API returns empty outputs for zero
    rows without launching.
    """

    rows = int(rows)
    if rows <= 0:
        raise ValueError("rows must be positive")
    rule = record["grid_rule"]
    kind = rule["kind"]
    if kind == "fixed":
        grid_x = int(rule["ctas"])
    elif kind == "tiles":
        grid_x = _ceil_div(rows, int(rule["rows_per_tile"]))
    elif kind == "rows_per_cta":
        grid_x = _ceil_div(
            rows * int(rule.get("col_split", 1)), int(rule["rows_per_cta"])
        )
        limit = int(rule.get("grid_limit", 0))
        per_sm = int(rule.get("grid_per_sm", 0))
        if limit <= 0 and per_sm > 0:
            limit = per_sm * sm_count(device_index)
        if limit > 0:
            grid_x = min(grid_x, limit)
    elif kind == "units_bounded":
        plan = host_plan(
            rows, sm_count(device_index), device_arch(device_index), record["hidden"]
        )
        units = _ceil_div(rows, int(rule["tile_rows"])) * plan["p_k"]
        grid_x = min(int(rule["ctas_per_sm"]) * sm_count(device_index), units)
    elif kind == "chunks":
        ctas_per_sm = int(rule["ctas_per_sm"])
        if rule.get("chunks_rule") == "k6_grid":
            # k6_grid's G6 on the device's architecture: the record's ctas_per_sm is the count of
            # sm_100a / sm_103a; at hidden 7168 sm_107a holds two token-owner CTAs per SM
            ctas_per_sm = k6_ctas_per_sm(record["hidden"], device_arch(device_index))
        grid_x = min(
            ctas_per_sm * sm_count(device_index),
            _ceil_div(rows, int(rule["group_rows"])),
        )
    elif kind == "slab_chunks":
        sms, arch = sm_count(device_index), device_arch(device_index)
        if rule["chunks_rule"] == "lpt_chunks":
            parts = slab_plan(rows, sms, arch, hidden=record["hidden"])["lpt_parts"]
        else:
            parts = host_plan(rows, sms, arch, record["hidden"])["parts"]
        grid_x = min(sms, int(rule["slabs"]) * parts)
    else:
        raise ValueError(f"unknown Cake mHC training grid rule: {kind!r}")
    return (max(grid_x, 1), 1, 1)


def workspace_layout(
    kind: str, rows: int, *, device_index: int, hidden: int = HIDDEN
) -> dict[str, Any]:
    """:func:`workspace_regions` of ``kind`` for ``rows`` tokens of hidden size
    ``hidden`` on ``device_index``."""

    return workspace_regions(
        kind, rows, sm_count(device_index), device_arch(device_index), hidden
    )


def device_arch(device_index: int) -> str:
    """Exported architecture of one CUDA device (``RuntimeError`` when it is not an exported target)."""

    import torch

    capability = tuple(torch.cuda.get_device_capability(device_index))
    arch = arch_for_capability(capability)
    if arch is None:
        raise RuntimeError(
            f"device {device_index} (capability {capability}) is not an exported Cake mHC training target"
        )
    return arch


def library_name(name: str, arch: str) -> str:
    """``build.json`` library of module record ``name`` built for ``arch``: ``<library>_<arch>``."""

    record = MODULES[name]
    if arch not in record["arches"]:
        raise RuntimeError(
            f"Cake mHC training module {name} is not delivered for {arch}; its architectures: {record['arches']}"
        )
    return f"{record['library']}_{arch}"


@functools.cache
def load(name: str, arch: str) -> Any:
    """The loaded tvm-ffi module of record ``name`` built for ``arch``.

    The prebuilt ``aot/`` library when a builder compiled it, else the JIT
    build of the same sources and flags (``cake_build.load_library``).
    """

    from . import cake_build

    return cake_build.load_library(library_name(name, arch))


def specs_for_arch(arch: str) -> list[Any]:
    """JIT specifications of every ``arch`` library without a prebuilt file (for
    ahead-of-time warm-up)."""

    from . import cake_build

    return cake_build.jit_specs(arch)


def run_module(
    name: str, values: dict[str, Any], *, rows: int, device_index: int
) -> None:
    """Launch one exported module with logical argument ``values``.

    ``values`` maps the logical names in ``LOGICAL_TENSORS`` / ``LOGICAL_SCALARS``
    to tensors and Python scalars; the module record maps its kernel parameter
    names onto that vocabulary, and a scalar the record fixes itself
    (:data:`RECORD_SCALARS`) overrides the caller's value.  The launch grid
    follows the module's recorded grid rule for ``rows`` tokens and the kernel
    runs on the current torch stream.  A record whose binding takes the
    per-call PDL argument reads ``values["enable_pdl"]`` (default 1, the
    attribute on; the public API decides it per call with :func:`enable_pdl`).
    """

    import tvm_ffi

    record = MODULES[name]
    logical = record["logical"]
    fixed = RECORD_SCALARS.get(name, {})
    grid = launch_grid(record, rows, device_index=device_index)
    grid_values = {"grid_x": grid[0], "grid_y": grid[1], "grid_z": grid[2]}
    args = []
    for kind, key in record["arg_plan"]:
        if kind == "grid":
            args.append(grid_values[key])
            continue
        if kind == "launch":
            args.append(int(values.get("enable_pdl", 1)))
            continue
        logical_name = logical[key]
        if logical_name in fixed:
            args.append(fixed[logical_name])
            continue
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
    "DZP_COLS",
    "GSTATS_COLS",
    "GSTATS_LAYOUT",
    "HC_EPS",
    "HIDDEN",
    "HIDDEN_SIZES",
    "HIDDEN_TOTAL",
    "H_TABLES",
    "H_TABLE_NAMES",
    "KINDS",
    "HANDOFF_KINDS",
    "LOGICAL_SCALARS",
    "LOGICAL_TENSORS",
    "MAPPING_ROWS",
    "MODULES",
    "N_PAD",
    "PDL_BAND_OVERRIDES",
    "PDL_EDGES",
    "PDL_OFF_BANDS",
    "PDL_PATHS",
    "PARAM_COLS",
    "PARAM_LAYOUT",
    "PIECES",
    "RECORD_SCALARS",
    "RMS_EPS",
    "ROUTES",
    "PROGRAM_RULES",
    "RULES_BOARDS",
    "RULES_SM_COUNTS",
    "RULES_T_VALUES",
    "SELECT_RULE_KINDS",
    "SINKHORN_ITERS",
    "SLAB_D",
    "SLAB_TILE_T",
    "STATS_COLS",
    "STATS_LAYOUT",
    "STREAMS",
    "TICKET_WORDS",
    "SLAB_CNT_WORDS",
    "TILE_T",
    "TOKP_COLS",
    "TOKP_LAYOUT",
    "WORKSPACE_OF_KIND",
    "WORKSPACE_REGIONS",
    "BWD_SLAB_LPT",
    "BWD_SLAB_LPT_HIDDEN",
    "BWD_SLAB_LPT_OVERRIDES",
    "BWD_SLAB_ORDER",
    "BWD_SLAB_ORDER_OVERRIDES",
    "BWD_SLAB_DFN",
    "BWD_SLAB_DRAW_OVERRIDES",
    "BWD_SLAB_FOLD_AT_OVERRIDES",
    "BWD_SLAB_ARRIVAL_OVERRIDES",
    "BWD_SLAB_ARRIVAL_KINDS",
    "BWD_SLAB_FIRST_UNIT_OVERRIDES",
    "BWD_SLAB_DX_STORE_OVERRIDES",
    "BWD_SLAB_X_STAGE_OVERRIDES",
    "BWD_SLAB_UNIT_END_OVERRIDES",
    "BWD_SLAB_RESET_OVERRIDES",
    "BWD_SLAB_SLOT_L2_OVERRIDES",
    "BWD_SLAB_SLOT_DROP_OVERRIDES",
    "BWD_SLAB_SLOT_KINDS",
    "BWD_SLAB_STORE_DELAY_OVERRIDES",
    "BWD_SLAB_PARTS_OVERRIDES",
    "FN_SPLIT_CHAIN_OVERRIDES",
    "BWD_TOKEN_BANDS",
    "BWD_TOKEN_PROGRAM",
    "BWD_TOKEN_REGIMES",
    "FN_SPLIT_GRID",
    "FN_SPLIT_PROGRAM",
    "FWD_COEF_REGIMES",
    "FWD_FINISH_PROGRAM",
    "FWD_FINISH_ROWS",
    "FWD_MAP_BANDS",
    "FWD_MAP_CLAIM",
    "FWD_MAP_FIT",
    "FWD_MAP_PRODUCTION",
    "FWD_MAP_XNRM",
    "K5_FORM_BANDS",
    "K5_FORM_ROWS",
    "K5_GRID_BANDS",
    "PK_BANDS",
    "FWD_FINISH_COL_SPLIT",
    "K3_TILING",
    "K6_CTAS_PER_SM",
    "RUN_TIME_ITERS_ROLES",
    "ACCUMULATIONS",
    "ACCUMULATION",
    "ACC_WORDS_HIDDEN",
    "ACC_WORDS_ROLES",
    "ACC_WORDS_PROGRAMS",
    "check_accumulation",
    "two_word_modules",
    "arch_for_capability",
    "bwd_slab_arrival",
    "bwd_slab_atomic_program",
    "bwd_slab_draw",
    "bwd_slab_dx_store",
    "bwd_slab_first_unit",
    "bwd_slab_fold_at",
    "bwd_slab_order",
    "bwd_slab_parts",
    "bwd_slab_reset",
    "bwd_slab_slot_drop",
    "bwd_slab_slot_l2",
    "bwd_slab_store_delay",
    "bwd_slab_unit_end",
    "bwd_slab_x_stage",
    "bwd_token_program",
    "device_arch",
    "enable_pdl",
    "fn_split_bwd_program",
    "fn_split_grid",
    "fn_split_program",
    "fwd_coef_program",
    "fwd_finish_program",
    "fwd_map_program",
    "host_plan",
    "k1_units",
    "k4_grid_of_record",
    "k2_grid",
    "k3_grid",
    "k4_grid",
    "k5_grid",
    "k5_program",
    "k6_ctas_per_sm",
    "k6_grid",
    "k7_chunks",
    "launch_grid",
    "library_name",
    "load",
    "lpt_chunks",
    "pdl_edge",
    "route_applies",
    "route_key",
    "route_modules",
    "row_cta_grid",
    "row_grid",
    "rules_row",
    "rules_table",
    "run_module",
    "selected_modules",
    "slab_plan",
    "sm_count",
    "specs_for_arch",
    "supported_hidden_sizes",
    "handoff_hidden_sizes",
    "t_pad",
    "workspace_bytes",
    "workspace_bytes_upto",
    "workspace_kind",
    "workspace_layout",
    "workspace_regions",
]
