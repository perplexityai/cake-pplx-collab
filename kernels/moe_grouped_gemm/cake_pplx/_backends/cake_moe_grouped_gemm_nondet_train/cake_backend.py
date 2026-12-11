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

Cake backend: non-deterministic ragged BF16 MoE grouped GEMM (SM100 / SM103 / SM107).

The three operations of the deterministic module
``cake_pplx.cake_moe_grouped_gemm_det_train``, over ``E`` groups of rows
described by an int32 **device** row table (never read on the host):
``offs[E]``, the cumulative end offsets, or ``m_indptr[E + 1]``, the first row
of every group and the end of the last.  Group ``e`` is the rows
``[lo[e], hi[e])`` of the row operands, in absolute row numbers:
``hi[e] = offs[e]``, ``lo[0] = 0`` and ``lo[e] = offs[e-1]`` for ``offs``;
``lo[e] = m_indptr[e]`` and ``hi[e] = m_indptr[e + 1]`` for ``m_indptr``,
whose first entry may be above 0 (a device slice of the rows, row tables
below):

* ``fwd``:   ``Y[lo[e]:hi[e]]  = X[lo[e]:hi[e]] @ W[e].T``
* ``dgrad``: ``dX[lo[e]:hi[e]] = G[lo[e]:hi[e]] @ W[e]``
* ``wgrad``: ``dW[e] = G[lo[e]:hi[e]].T @ X[lo[e]:hi[e]]`` (bf16 or fp32 output)

Rows outside ``[lo[0], hi[E - 1])`` do not affect the results and are not
written.  The entries are nondecreasing row numbers of the operands, at most
``sum_m``.

Row tables.  The host tells the two forms apart by the shape alone: an int32
vector of ``E + 1`` entries is an ``m_indptr`` (``E = w.shape[0]`` for the
forward and the data gradient; the weight gradient reads one only when
``num_groups=E`` is given, and without it reads ``E + 1`` entries as ``E + 1``
end offsets).  An ``m_indptr`` binds the lead twin of the route
(``cake_jit.lead_route``): the same stages, built to read ``m_begin =
m_indptr[:1]``, a view that the kernels read on the device at every launch, so
a prepared launch and a CUDA graph that captured it follow a new first entry
as they follow new ends.  ``offs`` binds the route itself.  Either way the
stages and the plan are the route's, and the plan comes from host-known
shapes: ``sum_m`` is ``x.shape[0]``, every row, not the rows of the slice.  So
a device-slice call (the whole ``x``, a slice ``m_indptr[e0:e1 + 1]`` of a
larger table) gives the bits of the host-offset call over its rows (the rows
``[m_indptr[e0], m_indptr[e1])`` of ``x``, the ends less ``m_indptr[e0]``) when
the two calls plan the same; where they do not (the rows per group cross a
threshold of the plan, such as ``k512_min_rows_per_group``, or the split tail
differs), it gives the bits of that host-offset call with its rows padded by
rows of no group to the same ``sum_m``, which plans the same.  Both repeat bit
for bit.  An ``m_indptr`` whose first entry is 0 gives the bits of the ``[E]``
form ``m_indptr[1:]``, which binds the route itself at no extra cost: the
twins read ``m_begin`` once per role and can be slightly slower, so a caller
whose table starts at 0 can pass ``m_indptr[1:]``.  A process JIT-compiles a
twin at its first call where the package ships no prebuilt build of it, as for
any program.  A weight gradient with ``accumulate=True`` whose slice has no row
(``m_indptr[0] == m_indptr[E]``) still launches, as the host does not read the
rows: on the composed route its add of the scratch's exact zeros turns a
``-0.0`` of ``out`` into ``+0.0`` (an equal value), which the host-offset call,
with no row, leaves as it is.

Numerical mode.  This package is the non-deterministic implementation and
runs nothing else: the module is the mode, so no entry point
(``cake_moe_grouped_gemm_nondet_train_prepare_*`` here, the one-shot functions
and ``cake_moe_grouped_gemm_nondet`` of the package, and the module
``cake_pplx.cake_moe_grouped_gemm_nondet_train``) takes a ``deterministic``
argument.  The deterministic entries are those of the module
``cake_pplx.cake_moe_grouped_gemm_det_train``; nothing here routes to them.
``fwd``, ``dgrad`` and the weight gradient with the 256-wide k tile run this
package's copies of the deterministic programs and give their bits.  The
weight gradient with the 512-wide k tile runs the builds of the deterministic
package's k512 forms whose split tail (the tiles of the last partial wave, cut
into ``tail_splits`` k-step units over the clusters) is finished in the same
launch by an ordered one-launch tail: unit ``s`` of split tail tile ``j``
stores its fp32 accumulator into slot ``j * tail_splits + s`` of the fp32
slots (``tail_sums``), and the last unit to arrive at the tile sums the tile's
slots from 0.0 in slot order, rounds the sum once and stores it (an accumulate
build adds it into C once).  Every whole tile is still reduced by one CTA pair
in a fixed order, and the slot order does not depend on the order in which the
units arrive, so every output of this package repeats bit for bit for the same
inputs, shapes, device SM count and configuration.  The k512 weight gradient's
bits depend on the SM count and the tail split; a split tail tile can differ
from the deterministic package's bits, whose tail plan and group order differ.
An accumulate that binds the deterministic copies (accumulate mode) runs the
deterministic package's programs with its plan and two-launch tail, so it
gives the deterministic package's bits.
The operands (bf16), the accumulation (fp32), the one round-to-nearest
rounding to bf16 (or the fp32 store), the layouts, the ``offs`` contract and
the exact zeros of empty groups are the deterministic package's; the tests
judge every output against a naive BF16 implementation, with the float64
product of the BF16 operands as the oracle (see the README's Accuracy
section).  No launch of the shipped registry and constants
alerts under ``torch.use_deterministic_algorithms(True)``.  The alert stays as
an extension point for an order-varying launch
(``CakeMoEGroupedGemmNondetLaunch.order_varying``: a weight gradient with a
split tail planned with ``plan["unordered_tail"]``, which only an architecture
listed in ``unordered_tail_archs`` -- empty in the shipped constants -- can
produce): it raises PyTorch's non-determinism alert immediately before such a
launch (``_alert_not_deterministic``: a ``RuntimeError``, and nothing
launches; or under ``warn_only=True`` a ``UserWarning``, and the launch runs),
at every ``launch()`` and in ``cake_moe_grouped_gemm_nondet_train_wgrad`` and
the backward of ``CakeMoEGroupedGemmNondetFunction``; it never falls back to
the deterministic package.  Preparation never alerts.  The
``grouped_mm_bf16`` handoff (``grouped_det_mm_bf16_cake``) stays in the
deterministic package: this package has no handoff.

Every program launch is one persistent cluster kernel (one CTA pair per SM
pair); the 256-wide k tile's weight gradient adds one ordered fp32 tail-reduce
kernel when the tiles of its last partial wave are split over the clusters, the
512-wide k tile's finishes its split tail in the same launch (one kernel; the
deterministic copies of accumulate mode add the tail reduce as the 256-wide k
tile does), and
a wide forward or data gradient (wide outputs) launches its program once per
row chunk, each right after the small row-table kernels of its chunk (one for
the first chunk, two for each later one: 2n - 1 for n chunks).
Nothing in the plan depends on the group sizes: the grid, the k tile, the tail
split and the raster follow from host-known scalars (tensor shapes, the SM
count, the architecture) so a prepared launch is CUDA-graph capturable and
stays valid for any ``offs`` written later.  The host planner below makes the
deterministic package's decisions from ``HOST_PLAN_CONSTANTS`` with its rules;
the constants are the deterministic package's but for the keys of the
one-launch tail (``unordered_tail_archs``, empty; ``ordered_tail_archs``; and
``atomic_tail_plan``, which its split follows: ``wgrad_atomic_tail_plan``).

Wide outputs.  The forward and data-gradient programs address ``out`` with
32-bit element offsets (``row * ldc + column``, ``ldc = out.stride(0)``), so
one launch covers at most ``R = int32_elems // ldc`` rows.  A call whose
output span passes that (``sum_m * ldc > int32_elems``) launches its stage
once per row chunk on the architectures of ``wide_rows_archs`` and is refused
(``ValueError``) on the others: ``n = ceil(sum_m / R)`` chunks of ``ceil(sum_m
/ n)`` consecutive rows (:func:`row_chunks`, ``plan["row_chunks"]``, the last
chunk holds the rest).  The stage and the output tile are selected once on the
whole call (its ``sum_m``), as for one launch; each chunk launches it over the
rows ``[start, start + rows)`` of the row operand and of ``out``
(``sum_m = rows``, the grid of ``rows``) with its own row table: the caller's
table less ``start``, clamped to ``[0, rows]`` (an ``[E]`` table as ``offs``
of the route; an ``m_indptr`` as ``m_begin`` and the ends of the lead twin).
``launch()`` writes each chunk's table on the device from the caller's table
right before that chunk launches (one clamp per chunk and a subtraction from
the second on, into buffers the preparation allocates; no host read), after it
has resolved the stream workspaces of every chunk: only the first chunk's
launch separates its table from its kernel, and the later chunks' tables and
launches queue while that kernel runs, so an eager chunked call keeps the
device busy as a CUDA graph that captured it does.  A prepared chunked launch
and such a graph follow new ``offs`` as one launch does.  Every output element is the same ordered k-step sum of its row
whichever chunk holds it (a row shift changes no bit: the lead twins, row
tables above), so the chunks give the bits of one launch of the stage over the
whole call (the tests force chunks where one launch fits and compare the
bits).  A call within the span launches and binds as before.

Where the route serves it, a wide call launches the 64-bit row twin of its
stage once over the whole call instead (:func:`rows64_stage`): the same build
with 64-bit row offsets into ``out`` (``row * ldc`` in 64 bits), which gives
the bits of the stage, so the call has no row chunk, no row-table kernel and
one launch, bound as a call within the span (``sum_m``, its grid, the caller's
table).  ``rows64_stages`` names the twin of each stage by architecture
(``main_r64`` of ``main``, which also stages its stores through shared memory
and writes them in coalesced 16-byte lines, on sm_100a and sm_103a); ``main``'s
twin serves a reduction (the forward ``K``, the data gradient's ``N``) of at
most ``rows64_main_max_reduction``.  The routes also serve
``main_wide_ts22_r64``, the twin of ``main_wide_ts22`` on sm_100a, but
``rows64_stages`` names it for no stage: a wide call that selects
``main_wide_ts22`` keeps its row chunks.  A wide call whose reduction lies in
a band of
``rows64_main_bands`` for its architecture and op takes ``main`` and its twin
in place of the stage it selects (both tiles give the same bits).  Every other
wide call keeps its row chunks, and an ``out`` whose row stride alone passes the
span is refused as before (a twin takes the row stride as a 32-bit value).

A call within the span launches ``main_r64`` with the 256-column tile, in
place of the stage it selects, where a band of ``main_r64_bands`` for its
architecture and op holds it (:func:`main_r64_band`: a range of reductions, at
least ``min_rows`` rows and at least ``min_rows_per_group`` rows per group) and
the route serves the stage: the staged stores serve the long row runs of a
short reduction.  Every element accumulates its k steps in the same order in
``main_r64``, ``main`` and the wide tiles, so the band changes no output bit.

Posted wide builds.  A forward or data gradient whose reduction (the forward
``K``, the data gradient's ``N``) is at least ``wide_posted_min_reduction``
(513: longer than 512) launches, in place of the wide stage it binds (after the
64-bit row twin above), the posted twin of that stage that
``wide_posted_stages`` names for the architecture where the route serves it
(:func:`wide_posted_stage`): the same build whose leader load thread decodes
each claimed ticket once and posts the item (column tile, group, first row,
group end) to a shared work ring the other roles read, in place of every role
decoding the ticket and walking the group table.  The twin gives the bits of
the stage; it binds and plans as the stage does, in row chunks where the stage
would.  A reduction of at most 512 keeps the stage, and so does a call that a box
of ``wide_posted_skip_boxes`` holds (:func:`wide_posted_skip`: on sm_100a, three
calls where the twin was slower than the stage in CUDA graphs).

Output alignment.  A program stores ``out`` in vectors of up to 32 bytes
(``st.global.v8.b32``; ``float4`` stores, ``red.global.v4.f32`` and the TMA
stores: 16 bytes), which need the base of ``out`` and each of its pitches (the
row pitch; the expert pitch of a weight gradient) aligned to the vector's
bytes.  :func:`build_store_bytes` reads, from each build's kernel source as
``build.json`` compiles it (its ``-D`` flags and its architecture), the widest
store that may write ``out`` (the kernel's ``OUT_PARAM`` buffer; a store into a
workspace, such as the split-tail slots, does not count) and that a plan with
tail splits, or one without, reaches (an fp32 ``main_halves`` build stores an
empty group's exact zeros in vectors of 32 bytes only on a plan with tail
splits); ``C_STORE_MAX`` when it cannot tell.  An overwrite whose ``out`` is
less aligned than one of its bound stages needs on its plan
(:func:`stage_store_bytes`, :func:`_out_aligned`) is prepared into a contiguous scratch of the shape and
dtype of ``out`` (its stage, plan and bits are those of a contiguous ``out``;
the launch's ``copy_from``), and the launch then copies the scratch into
``out`` on the same stream: a weight gradient whole with ``out.copy_``, a
forward or data gradient by the rows of its row table only (``_RowCopy``: two
atomic integer reductions that leave every other element of ``out`` as it is,
so slices of disjoint rows may still share an ``out``).  The accumulate builds
need ``ACC_ALIGN`` (accumulate mode).  An fp32 overwrite on ``main_halves``
with tail splits whose ``out`` is 16-byte aligned binds instead
``F32_OFF32_STAGES`` or the queue walk (``_off32_fits``), into ``out`` where
their stores fit it, else through the scratch.  A forward pass or data gradient
(one launch or row-chunked) into an ``out`` 16-byte but not 32-byte aligned binds
instead the 16-byte output twin of its stage where the route serves it
(:func:`y16_stage`: the stage of the stage's name with ``Y16_SUFFIX``), into
``out``: the twin stores the stage's values to the same addresses, with the
stage's plan and bits, in vectors that a 16-byte aligned ``out`` takes (a
32-byte vector only from a 32-byte boundary of ``out``), so it needs ``out``
``Y16_ALIGN``-byte aligned.  An ``out`` aligned to the stores
of its stages binds as before.

Program choice.  ``fwd`` and ``dgrad`` launch the 512-column output tile (the
route's ``main_wide`` stage) when the output columns are a multiple of
``wide_block_n`` and the architecture is listed in ``wide_fwd_archs`` /
``wide_dgrad_archs``, else the 256-column tile (``main``).  On the
architectures of ``dgrad_evict_first_archs`` (sm_100a and sm_107a) the data
gradient launches the twin of its wide tile that loads G and stores dX with the
L2 evict-first policy (``main_wide_ef``: on sm_100a the domain-scheduled wide
tile's, on sm_107a the A-collector one's) when the groups average at least the
architecture's ``dgrad_evict_first_min_rows`` rows (``sum_m // E``) and dX has at least
``dgrad_evict_first_min_k`` columns (``K``), unless its reduction ``N`` is at
most the architecture's ``dgrad_evict_first_skip_max_n`` (it keeps
``main_wide``); on the architectures of ``dgrad_evict_first_band`` it also
launches that twin in the band's range of rows per group, ``N``, ``K`` and
group counts.  On the architectures of
``dgrad_wide_ts33_archs`` the data gradient launches the twin of its wide tile
that splits three head and three tail k steps of an item around the release
of the accumulator's halves instead of four and three (``main_wide_ts33``)
when the groups average at least the architecture's
``dgrad_wide_ts33_min_rows`` rows (``dgrad_wide_ts33_short_n_min_rows`` when
its reduction ``N`` is from the architecture's ``dgrad_wide_ts33_short_n_min``
to its ``dgrad_wide_ts33_short_n``) and dX has at least
``dgrad_wide_ts33_min_k`` columns; on those of ``fwd_wide_ts33_archs`` the
forward pass launches its twin when its reduction ``K`` is at most
``fwd_wide_ts33_max_k`` and the groups average at most
``fwd_wide_ts33_max_rows`` rows, or ``K`` is from the architecture's
``fwd_wide_ts33_short_k_min`` to its ``fwd_wide_ts33_short_k`` (any rows per
group).  Ahead of those twins, ``fwd`` and ``dgrad`` launch the twin of their
wide tile that splits two head and two tail k steps of an item around that
release (``main_wide_ts22``) where ``wide_ts22`` holds: a rectangle of
``wide_ts22_regions`` for the architecture and op holds the reduction (``K``
of ``fwd``, ``N`` of ``dgrad``) and the output width (``N`` of ``fwd``, ``K``
of ``dgrad``), and the call lies in ``wide_ts22_envelope`` (group count, rows
per group, output elements, one launch: :func:`row_chunked` does not hold), or
where one box of ``wide_ts22_boxes`` for the architecture and op holds the call
and none of its skip boxes does (:func:`wide_ts22_box`: ranges of the reduction,
the output width, the group count and the rows per group; any row stride, row
chunks included).  A wide
program needs a reduction of at least its head and tail k steps
(``wide_min_reduction`` of the architecture and stage, ``wide_takes_reduction``); a
shorter one takes the 256-column tile.  So does a call in a band of
``wide_main_bands`` for the architecture and op (:func:`wide_main_band`: a range of
reductions and, where the band names them, at most ``max_rows_per_group`` rows per
group, the wide stages it replaces and one launch), checked once the wide stage is
chosen.  A call that takes the 256-column tile launches the posted build with staged
stores (``main_stg``) in place of ``main`` where a band of ``staged_main_bands`` for
the architecture and op holds the reduction, the call launches in one piece and the
route serves that stage (:func:`staged_main`); it gives the bits of ``main``.  Else a
data gradient launches the swapped-tail build (``main_sw``) in place of ``main`` where a
band of ``swap_tail_bands`` for the architecture holds its reduction, output width,
rows per group and, where the band names them, rows, the call launches in one piece and
the route serves that stage, and in
place of its wide stage where such a band says so (:func:`swapped_tails`); it gives the
bits of ``main``.  On the
architectures of
``fwd_lwh_ef_archs`` the forward pass launches the twin of its wide tile that
releases the last wave of tiles in halves and stores Y with the L2 evict-first
policy (``main_wide_ef``) when its reduction ``K`` (the columns of x) is at most
``fwd_lwh_ef_max_k``, the down projection of an MoE layer; on those of
``fwd_evict_first_archs`` it launches the twin of its wide tile that loads X and
stores Y with that policy (``main_wide_ef`` too) when ``K`` is at least
``fwd_evict_first_min_k``, the gate/up projection.  The eviction priority moves
lines in L2 and nothing else, so each twin gives the bits of the wide tile it
stands in for.  The weight gradient takes the
512-wide k tile when ``K`` is a multiple of 512, the architecture is listed in
``k512_archs`` and the groups average at least the architecture's
``k512_min_rows_per_group`` rows, or a rule of ``k512_tile_rules`` names the
call (``wgrad_k512_rule``: the device's architecture and SM count, the output
-- ``"bfloat16"`` / ``"float32"`` overwrite, ``"accumulate"`` for any call with
``accumulate=True`` -- a range of group counts and the rule's optional bounds on
``sum_m``, the mean rows per group, ``N`` and ``K``, read as a ``queue_walk``
rule's, and its optional storage class of ``out``, ``"align"``: ``ACC_ALIGN``
where the accumulate builds can add into ``out``, ``F32_OUT_ALIGN`` where its
base and pitches are 16-byte aligned only), else the 256-wide tile; a float32
output (the overwrite and the FP32
accumulate) of the small-M class (``wgrad_small_m``, on its ``archs``: fewer
rows per group than that threshold but at least its ``min_rows_per_group``,
``K`` a multiple of 512 from ``min_k`` to ``max_k``, ``N`` from ``min_n`` to
``max_n`` and a group count in ``groups``) takes the 512-wide k tile too.  It
launches the wave-synchronised build (``main_wave``) from ``wave_sync_min_k`` on
the architectures ``wave_sync_archs`` lists for its k tile, with the
architecture's ``wave_sync_mode``, except for a small-M class call on the
512-wide k tile, or on the 256-wide k tile with at most the rule's
``k256_max_out_elems`` output elements (``E * N * K``); with the 512-wide k tile on the
architectures listed in ``k512_release_archs`` it launches the twin of that
build that releases the accumulator in two halves (``main_halves`` /
``main_wave_halves``).  On the architectures of ``k256_tail_archs``
``main_halves`` gives way to its twin that runs the tiles left after the full
waves of the 512-wide k tile as 256-column half tiles, with the split tail of
the 256-wide k tiling (``main_halves_k256t``), when ``K`` (the
columns of ``dW[e]`` and of x) is at most ``k256_tail_max_k`` and the groups
average at least ``k256_tail_min_rows`` rows (``sum_m // E``), the down
projection of an MoE layer over few groups.  On the architectures of
``split_all_archs``, on a device of an SM count of ``split_all_sm_counts``
(212-SM VR200 GPUs), a weight gradient of one group of at least ``split_all_min_rows``
and at most ``split_all_max_rows`` rows that takes the 256-wide
k tile and ``main`` with fewer tiles than SM pairs launches on every SM pair
instead of one pair per tile: every tile is the split tail, cut into the ``tail_splits``
k-step units that the launch's cost model (``split_all_tail_plan``, the form of
``tail_plan``) picks for that grid, and the route's whole-line f32 build
(``main_linef``) runs in place of ``main``, storing each f32 row it writes (a
unit's partial, an FP32 ``dW`` tile) in 128-byte row segments
(:func:`wgrad_split_all`, where that model splits the tiles and the route
serves ``main_linef``).  The ordered tail reduce sums the units, so the bits
are those of that split, run to run.  Its kernels write C only into an
``out`` whose base and row pitch are ``ACC_ALIGN``-byte aligned (the bf16
builds store C in 32-byte vectors): an overwrite into a less aligned ``out``
is written into a contiguous scratch and copied into ``out`` (``copy_from``),
an accumulate there takes the composed route; the plan and the bits are the
same.  Every choice falls back to the plain stage where the route serves no
such stage on the architecture.  The
512-wide k tile binds the ordered one-launch tail builds on the architectures
of ``ordered_tail_archs`` (``wgrad_ordered_tail``), which lists every
architecture of the k512 routes; ``unordered_tail_archs``
(``wgrad_unordered_tail``) is empty, since the registry holds no unordered k512
build.  Both lists are extension points: an architecture listed in both is an
error, and an architecture listed in neither needs the deterministic k512
builds and a ``tail_reduce`` stage on those routes in the registry (a new
render), which the host's two-launch path (``partials`` and the tail reduce,
as for the 256-wide k tile) then binds.  The preparation raises ``ValueError``
for an architecture in both lists, and for one in neither whose route serves
no ``tail_reduce`` stage there or whose bound build takes the one-launch tail.

The queue walk.  On sm_100a and sm_103a the 512-wide k tile routes also serve
``main_halves_queue`` and its accumulate build ``main_halves_queue_acc``:
the wave-free half-release build with the planned split tail whose tiles
before the tail are claimed from one global counter in tile order, so the
tiles in flight are consecutive tile indices and tiles that read the same G
or X strip run at nearly the same time.  Every tile keeps its k-step order,
so it gives the bits of the same build on the strided walk.  Where a rule of
``queue_walk`` names the call (``wgrad_queue_walk``: the device's
architecture and SM count, the selected ``main_halves`` /
``main_wave_halves`` stage, the output -- ``"bfloat16"`` / ``"float32"``,
or ``"accumulate"`` for a fused FP32 accumulate (a fused BF16 accumulate is
``"bfloat16"``) -- and a range of group counts;
where the rule has them, also optional ``[min, max]`` bounds, both ends
included and a None end leaving that side open, on the rows ``sum_m``
(``"rows"``), the mean rows per group (``"rows_per_group"``, compared
exactly as ``min * E <= sum_m <= max * E``) and the ``N`` and ``K`` of
``dW[e]`` (``"n"``, ``"k"``); a rule without such a key does not constrain
that value) and the route serves that stage (for a fused accumulate: its
accumulate build, loadable), the host binds the queue stage in place of the
selected one, with the selected stage's plan (grid, tail split, raster; the
queue program takes no wave arguments, so ``plan["wave_mode"]`` goes unused),
except that a rule with a ``"raster_rows"`` key (``QUEUE_RULE_RASTER``) sets
the tile order of the launch it binds (``plan["raster_rows"]``, 0: k blocks
fastest, 1: n blocks fastest); ``stages`` names the bound stage.  The queue build places its tail as the
host plans it: unlike the slack tail placement of ``main_halves``, a planned
split tail is always split, so on skewed groups its split tail tiles can
differ in bits from ``main_halves``'s (both are ordered and repeat bit for
bit).  Every other call keeps its stage.  The bounds read host-known values
only: ``sum_m`` is every row of ``g`` and ``x``, and ``N`` and ``K`` are
the columns of ``g`` and of ``x``.  For an ``m_indptr`` row table ``sum_m``
is the rows of the operands, not the rows of the slice, which the host does
not read (row tables above), so a device-slice call binds the queue walk
exactly where the ``[E]`` call over the same operands does.

Stream workspaces.  The forward and data-gradient programs take a scheduler
workspace (``sched``: ``sched_words`` u32 words whose first three rest at
``sched_rest``) and the split of their clusters over the two claim queues
(``c0 = clusters // 2``, ``c1 = clusters - c0``).  A cluster claims first from
the queue of the locality domain (die) whose memory homes the probe chunk of
``sched`` (the 4 KB chunk at the first 8 KB boundary 128 bytes past it): queue
0 when it is nearer than the next 4 KB chunk, else queue 1, and which die homes
a chunk of default memory depends on its physical page.  On the architectures
of ``domain_split_archs``, a launch of an op in ``domain_split_ops`` (the data
gradient) whose group weight has at most ``domain_split_max_weight_elems``
elements (``N * K``: the down projection of an MoE layer) splits the queues by
the SM pairs nearer each chunk of its own ``sched`` instead
(``plan["queue_split"] == "probed"``); the forward keeps the even split, except
that a forward pass with the 512-column tile over at least
``one_queue_fwd_min_rows`` rows of its architecture (sm_100a) passes every cluster
to queue 0 (``c0 = clusters``, ``c1 = 0``; :func:`one_queue_fwd`): one
row-block-major walk that the clusters of both domains share, so each X row block
is read from DRAM once (with the even split the two domains' walks drift apart
over a long launch and a row block read late by one domain has left L2).  The
first such launch on a kept workspace enqueues its probe on the stream (five
rounds of one CTA per SM timing an add-zero atomic on a line of each chunk; an
SM pair takes the chunk most of its rounds found nearer) and copies the pair
counts to pinned host memory behind an event; a later launch passes them once
the event has completed.  Nothing waits for the probe: until it completes, and
where it cannot run (its kernel is compiled once per compute capability at
preparation with ``tvm_ffi.cpp.load_inline``, which needs a CUDA compiler) or
does not see every SM and both domains, a launch passes the even split.  The
split only divides the tiles between the queues; every tile is still computed
once with its k steps in order, so the output bits do not depend on it.  The
weight-gradient wave
programs take two wave counters (``wave_sync``, resting at zero) and their wave
mode.  Every launch leaves a workspace that has a rest state at that state
(the kernels re-arm it at the end; the split tail's slots, ``tail_sums``, have
no rest state: below), so one buffer serves every launch of one CUDA stream:
the buffers are kept per (device, stream), allocated and set to their rest
state by the first launch on a stream and reused by every later one, never
shared by two streams (launches on one stream are ordered, so a buffer is
never live in two launches at once).  A launch captured into a CUDA graph, or
issued for a device other than the current one, takes buffers of its own at
their rest state, set at the launch (a capture records that set with the
launch and allocates the buffers from the graph's pool; ``tail_sums`` is
allocated without a set, so no fill of it is recorded) and the plan's split (the
even split, or queue 0 alone where :func:`one_queue_fwd` holds), except that a
captured launch takes its scheduler workspace from the capture reserve (below)
when one is ready, and with it the split the reserve gives (below).  The static
sm_107a forward and data-gradient programs take ``sched``, ``c0`` and ``c1`` and
ignore them.  The weight gradient's queue-walk programs name their two tile
counters (the next tile and the clusters retired) ``sched`` too; the host
binds that argument to a stream workspace kind of its own, ``queue_sched``
(``queue_sched_words`` u32 words at zero, ``BINDING_WORKSPACE_KINDS``), kept
and allocated like the others.  A queue launch needs the counters zero at its
start and leaves them zero (its last cluster to retire sets both back to
zero), so launches on one stream reuse one pair of words with no fill per
launch, and no two launches in flight share a pair: another stream, a capture
and a launch for another device take words of their own (a capture records
their zero fill with the launch).

Capture reserve.  A set recorded into a CUDA graph runs at every replay: for
``sched`` a zero fill and a fill of its second rest word, two kernels ahead of
the program.  So the eager launches that take ``sched`` keep, per device, a
reserve of scheduler workspaces at their rest state, set outside any capture:
``_CAPTURE_RESERVE_SIZE`` at a time from one allocation, each ready once a later
eager launch has seen its set complete (``Event.query``; ``fill_capture_reserve``
sets them and waits).  The first launch of a capture on a capture stream that
takes ``sched`` takes a ready workspace for good and records no set: the first
replay finds it at rest, every launch leaves it at rest (the last cluster of a
queue program to retire writes the three rest words back, and the static
programs never write it), CUDA orders each launch of a graph behind the
previous launch of the same graph, and no other graph or eager launch gets it.
Later launches of the same capture on the same capture stream (the row chunks
of a wide output, the launches of a captured step) run after it in the graph and
share it (capture ids from cuda-python; without it each captured launch takes
its own).  No graph tells this package when it is destroyed, so the reserve's
memory is kept for the process: at most ``_CAPTURE_RESERVE_LIMIT`` workspaces
per device (``sched_words`` u32 words each).  With none ready (the reserve not
yet set, still being set or used up), a captured launch sets a workspace of its
own in the graph, as a launch for another device does.  With
``_CAPTURE_PROBED_SPLIT`` the reserve also runs the queue probe on each
workspace it sets, on the architectures of ``domain_split_archs``, and a
captured launch whose plan has ``queue_split == "probed"`` passes the split
probed for its reserved workspace.  A captured forward pass whose plan has
``capture_queue_split == "die_gated"`` (:func:`one_queue_fwd_capture`: the
512-column tile over at least ``one_queue_fwd_capture_min_rows`` rows of its
architecture (sm_103a) per launch, a group weight of at most
``one_queue_fwd_capture_max_weight_elems`` elements) passes every cluster to
queue 0 (``c0 = clusters``, ``c1 = 0``) where the split probed for its reserved
workspace differs by at least ``one_queue_fwd_capture_min_pair_gap`` SM pairs:
two dies of unequal size (80 and 72 SMs of a 152-SM GPU: 40 and 36 pairs),
where the even split's two walks drift apart and read X from DRAM again, as
for :func:`one_queue_fwd` (stream workspaces).  Every other captured launch
passes the plan's split, and so does every eager launch and every launch for
another device: neither takes a reserved workspace, and an eager launch
enqueues no probe for this rule.  The output bits depend on none of these
splits.  ``capture_reserve_stats(device)`` returns the reserve's counts.

The 512-wide k tile's weight-gradient programs take the fp32 slots of the
split tail tiles (``tail_sums``: ``num_tail * tail_splits * cluster_m *
tail_tile_k`` floats, one ``cluster_m x tail_tile_k`` slot per unit) and their
arrival tickets (``tail_tickets``: ``num_tail * cta_group *
TAIL_TICKETS_PER_CTA`` u32 words, one per epilogue warp of a CTA).  Only the
tickets rest at zero: a launch needs them zero at its start and leaves them
zero (the tickets wrap).  The slots need no value between launches: every unit
of a tile stores its slot before the tile's last unit reads them, so they are
allocated with ``torch.empty`` and never cleared.  Both are stream workspaces
too: kept per (device, stream), allocated by the first launch on a stream that
splits its tail (the tickets zeroed) and replaced by a larger buffer when a
later launch needs more (launches on one stream are ordered, so the replaced
buffer is idle); a captured launch, or one for another device, takes buffers
of its own of the size it needs.  The slot buffer holds ``tail_splits`` slots
per tail tile, so it is ``tail_splits`` times the size of one sum per tile; its
size is ``plan["tail_sum_elems"]`` and is at most ``(clusters - 1) *
max_splits * 256 * 512`` floats (the tail tiles of one partial wave, at most
``atomic_tail_plan["max_splits"]`` = 16 units each): about 600 MiB per stream
at 76 clusters and about 840 MiB at 106.  A launch whose tail is not split
(``tail_splits == 1``) passes one-element placeholders that the kernel does
not touch.  The weight gradient keeps no per-preparation partials on the
512-wide k tile, but for the deterministic copies (accumulate mode), whose
two-launch tail takes the deterministic package's ``partials``.

Accumulate mode.  ``cake_moe_grouped_gemm_nondet_train_prepare_wgrad(..., out=out, accumulate=True)``
(also ``cake_moe_grouped_gemm_nondet_train_wgrad`` and the autograd wrapper's
``fuse_wgrad_accumulation``) adds the weight gradient into ``out``:
``out[e] <- out[e] + G_e^T X_e``, Megatron's gradient-accumulation fusion.  The
host selects the route, the k tile, the stage and the plan exactly as for the
overwrite of ``out.dtype`` (the twin); ``plan["accumulate"]`` records how the
launch adds.  ``"fused"``: the 512-wide k tile with its one-launch split tail
(ordered, or unordered under ``unordered_tail_archs``; no overwriting
tail-reduce stage), where the route serves the twin's
accumulate build (the stage of the twin's name with ``ACC_SUFFIX``: the same
argument plan, launch shape and host plan, an epilogue that adds into C) on the
device's architecture, that build's library can load by the loader's static
rule (its prebuilt file under ``aot/``, else the JIT shim's toolkit with
``nvcc``, JIT not disabled, at its ``build.json`` ``min_cuda``:
:func:`acc_library_loadable`, nothing built or probed), and C is 32-byte aligned (its base, row pitch and expert pitch); one
launch, which leaves an empty group's ``out[e]`` and the padding untouched.  An f32
``out`` that is not 32-byte aligned but whose base is 4-byte and whose row and
expert pitch are 16-byte aligned (``ACC_C4_ALIGN``) binds the unaligned-C build
instead (the accumulate stage's name with ``ACC_C4_SUFFIX``, its library loadable
too): it reads C's alignment from the pointer and adds each element once in
scalar, v2 and v4 pieces, the same bits.  A bf16
build adds the bf16 overwrite's result: it rounds the fp32 accumulator to
bf16, then adds that into C in fp32 and rounds once more.
The deterministic copies are ``"fused"`` too, and the host checks them first
(:func:`wgrad_det_copy`): where a ``det_copy_accumulate_rules`` rule names the
call (:func:`wgrad_det_copy_rule`: the architecture, the SM count, the dtype of
``out``, the selected stage, the group count and optional shape bounds; the
shipped rules name the bf16 accumulate on 212-SM sm_107a whose stage is
``main_halves``, single shapes on 148-SM sm_100a
and 152-SM sm_103a, each by its group count, rows, N and K, for a bf16 or an
fp32 ``out``, three single shapes on 212-SM sm_107a whose stage is
``main_halves_k256t``, for a bf16 ``out``, and one single shape on 212-SM
sm_107a whose stage is ``main_halves``, for an fp32 ``out``), the route serves
this package's copy of the deterministic package's accumulate build that the
rule names (:func:`wgrad_det_copy_stage`: ``stage + ACC_SUFFIX +
DET_COPY_SUFFIX``, or the queue walk's, ``QUEUE_STAGE + ACC_SUFFIX +
DET_COPY_SUFFIX``, for a rule whose ``"queue"`` key is true) and the route of
the split tail (the 256-wide k tile's for ``main_halves_k256t``) the copy of its
tail reduce's accumulate build (``TAIL_REDUCE_ACC``), both libraries can load
and C is 32-byte aligned, the host plans the deterministic package's two-launch
tail (``tail_plan``; ``plan["ordered_tail"]`` is False) and binds the copies.
As the deterministic package's builds, the copies add an empty group's exact
zeros (``out.add_``'s bits: a ``-0.0`` becomes ``+0.0``, a NaN the canonical
NaN), where this package's own fused builds leave ``out[e]`` untouched.
The rule alone decides the queue walk of a copy: no ``queue_walk`` rule is read
for it.  The main launch adds the whole tiles into C and stores the split
tail's fp32 partials into a ``partials`` buffer the preparation allocates; when
the tail is split (``tail_splits > 1``) the tail reduce sums them in their
fixed order and adds the sum into C once.  The stages are
``(wgrad_det_copy_stage(stage, rule), TAIL_REDUCE_ACC)`` (the first alone when
the tail is not split), and ``out`` gets the deterministic package's bits.
Overwrite copies: an overwriting weight gradient (``plan["accumulate"]``
``"off"``) binds this package's copies of the deterministic package's overwrite
builds where a ``det_copy_overwrite_rules`` rule names the call
(:func:`wgrad_det_copy_overwrite`: the architecture, the SM count, the dtype of
``out``, the stage the host selects, the group count, the storage class of
``out`` (``"align"``: 32 where its base and pitches are ``ACC_ALIGN``-byte
aligned, 16 where they are ``F32_OUT_ALIGN``-byte aligned only, :func:`_out_class`)
and the shape bounds; the shipped rules name single shapes, each by its group
count, rows, N, K and storage class), the 512-wide k tile, the route serves the
copy the rule names (``rule["copy"] + DET_COPY_SUFFIX``: the deterministic
package's stage of the call, which may differ from the selected stage: the
same stage, its queue walk, its wave-sync form or its off-32 stage) and this
package's tail reduce at the 512-wide k tile
(``TAIL_REDUCE_ST``), and both libraries can load.  The host plans the
deterministic package's two-launch tail (``plan["ordered_tail"]`` is False), with
the selected stage's wave mode (the off-32 stage's own) and the rule's
``QUEUE_RULE_RASTER`` where it has one; no ``queue_walk`` rule is read and no
off-32 stage is chosen for it.  The copy writes into ``out`` where its stores fit
it, else through the scratch (output alignment).  The stages are
``(rule["copy"] + DET_COPY_SUFFIX, TAIL_REDUCE_ST)`` (the first alone when the tail
is not split), and ``out`` gets the deterministic package's bits.
A composed accumulate of the ``"alignment"`` reason (below) binds the same copies
for the overwrite into its scratch where a rule with a true
``OVERWRITE_RULE_COMPOSED`` key names that overwrite (the scratch's storage class,
``ACC_ALIGN``), then adds the scratch with ``out.add_``: the deterministic
package's composed route, with its bits.  Such an accumulate reads the rules only
where a rule with that key names the architecture, the SM count and the output and
holds the group count, the rows, ``N`` and ``K`` (an index of those rules, built
once per rule list); any other accumulate reads no ``det_copy_overwrite_rules``
rule.
``"composed"`` (``plan["accumulate_reason"]``, checked in this order:
``"tile_k"`` the 256-wide k tile, ``"tail"`` a two-launch tail (a
``tail_reduce`` stage after the main launch), ``"stage"`` a
stage without an accumulate build, ``"min_cuda"`` a build that cannot load,
``"alignment"``, an ``out`` neither aligned nor taken by an unaligned-C build, the
last two with one ``UserWarning`` per process each;
``"rule"`` a call that would be fused but a ``composed_accumulate_rules`` rule
names, :func:`wgrad_composed_rule`): the
twin writes into a contiguous scratch of ``out.dtype`` that the preparation
allocates and the launch owns, and the launch adds it with ``out.add_`` on the
same stream.  Both routes check before any launch that ``out`` cannot overlap
itself (row pitch at least ``K``, expert pitch at least ``N`` row pitches) nor
``g``, ``x`` or ``offs``.  ``plan["accumulate"]`` is ``"off"`` for an
overwrite.  A launch adds once more at every ``launch()`` and every CUDA graph
replay.

The route memo: the weight-gradient preparation reads its
route (the tile, the route and its stages, the copy rules, the tail form, the
plan and an overwrite's widest store; :func:`_wgrad_route`) once per call
signature and keeps it (:func:`_wgrad_route_memo`, at most 256 signatures, the
oldest dropped first).  The signature is the architecture and SM count, the
shape, the output dtype, ``accumulate``, the alignment classes of ``out`` (the
storage class a ``k512_tile_rules`` rule reads, an accumulate's alignment and
unaligned-C class, an overwrite's storage class), the
row-table form, the identity of every value of the host plan constants and of
each module function the route reads, and the sizes of the program and route
registries.  A caller that changes the constants in place (a nested dict or
list), the program registry or a loader rule after a preparation calls
:func:`clear_prepare_memo`.  The checks of the call, the warnings, whether
``out`` holds the widest store, the workspaces and the bindings are read at
every call, and every launch gets its own plan.
"""

from __future__ import annotations

import ast
import bisect
import functools
import inspect
import math
import operator
import os
import re
import sys
import threading
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import tvm_ffi

from .cake_build import (
    _jit_toolchain,
    _local_cuda_version,
    _version,
    libraries_by_name,
    manifest,
    prebuilt_path,
)
from .cake_jit import (
    HOST_PLAN_CONSTANTS,
    PROGRAMS,
    ROUTES,
    lead_route,
    lead_route_served,
    library_name,
    load_module,
    program_registered,
    record_name,
    select_module,
    stage_binding,
    stage_served,
)

SUPPORTED_COMPUTE_CAPABILITIES = {
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (10, 7): "sm_107a",
}
DESCRIPTOR_ALIGN = 128  # bytes; CUtensorMap slots of the caller-owned workspaces
# The k width of the half tiles the weight gradient's ``main_halves_k256t`` stage runs
# after the full waves of its 512-wide k tile: its split tail is the 256-wide k tile's,
# summed by the tail-reduce stage of that tile's route.
K256_TAIL_TILE_K = 256
# The stage a weight gradient of the 256-wide k tile binds in place of ``main`` where it launches on every SM
# pair (:func:`wgrad_split_all`): the whole-line f32 build, the bits of ``main`` on the same plan.
LINEF_STAGE = "main_linef"
# The tickets of one split tail tile per CTA of its pair: one per epilogue warp of the widest
# (half-release, eight epilogue warps) build; the four-warp builds use the first four.
TAIL_TICKETS_PER_CTA = 8
_DTYPE_NAMES = {torch.bfloat16: "bfloat16", torch.float32: "float32"}
# Accumulate mode (module docstring): the stage that adds into C is the overwrite stage's name with this
# suffix, on the same weight-gradient route.
ACC_SUFFIX = "_acc"
# The byte alignment of C's base, row pitch and expert pitch the accumulate builds need (their C accesses
# are 32-byte vectors); a less aligned ``out`` takes the composed route.
ACC_ALIGN = 32
# The two-launch tail reduce's stage, and the stage of its accumulate build: on sm_107a's bf16 routes the
# deterministic copy of the tail reduce (module docstring, accumulate mode).
TAIL_REDUCE = "tail_reduce"
TAIL_REDUCE_ACC = TAIL_REDUCE + ACC_SUFFIX
# A deterministic copy's main stage (module docstring, accumulate mode) is the accumulate stage's name
# (``stage + ACC_SUFFIX``) with this suffix, on the same weight-gradient route.
DET_COPY_SUFFIX = "_st"
# The stage of this package's tail reduce at the 512-wide k tile: it sums the split tail of the deterministic
# copies of the overwrite builds (module docstring, overwrite copies).
TAIL_REDUCE_ST = TAIL_REDUCE + DET_COPY_SUFFIX
# The byte alignment of C's base and pitches of the 16-byte vector stores (the TMA stores of the 512-wide k
# tile's fp32 builds, the register drains of the 256-wide one's): an fp32 overwrite on ``F32_OFF32_FROM``
# with tail splits whose ``out`` has it binds ``F32_OFF32_STAGES`` or the queue walk (into ``out`` where
# their stores fit it; module docstring, output alignment); the pitch of a single expert is never read
# (``_expert_pitch``).
F32_OUT_ALIGN = 16
# The storage classes a ``det_copy_overwrite_rules`` rule names (``"align"``): ``out`` ``ACC_ALIGN``-byte
# aligned (base, row pitch and expert pitch), or ``F32_OUT_ALIGN``-byte aligned only (``_out_class``).
OVERWRITE_CLASSES = (ACC_ALIGN, F32_OUT_ALIGN)
# The optional key of a ``det_copy_overwrite_rules`` rule that also names the composed accumulate of the call
# (module docstring, overwrite copies): true on a rule of the ``ACC_ALIGN`` class, the class of the contiguous
# scratch the composed route's overwrite writes before ``out.add_``.
OVERWRITE_RULE_COMPOSED = "composed"
# The stage whose fp32 builds store an empty group's exact zeros in vectors of 32 bytes on a plan with tail
# splits (``plan["tail_splits"] > 1``), every other store of C in vectors of 16 bytes.
F32_OFF32_FROM = "main_halves"
# Per architecture, the stage an fp32 overwrite binds in place of ``F32_OFF32_FROM`` on a plan with tail splits
# when ``out`` is 16-byte but not ``ACC_ALIGN``-byte aligned (``_off32_fits``; its own plan and bits);
# elsewhere the route's queue walk where it serves it, else the scratch.
F32_OFF32_STAGES = {
    "sm_100a": "main_wave_halves",
    "sm_103a": "main_wave_halves",
    "sm_107a": "main_halves_k256t",
}
# Per architecture, the most groups a call may have to bind its ``F32_OFF32_STAGES`` stage (an
# architecture not listed: any count); a call with more groups takes the queue walk.
# On 152-SM sm_103a (GB300) ``main_wave_halves`` binds a call of at most four groups
# (``F32_OFF32_MAX_GROUPS``): at N 6144, K 2048, four groups and 131072 skewed rows, with ``out``
# 16 bytes off (base, or a row pitch of K + 4), it ran 2019.7 against 2078.1 us per call in a CUDA
# graph (deterministic) and 2074.0 against 2078.5 us (2034.3 against 2056.5 us eager, non-deterministic)
# against the queue walk; at six groups and 131072 rows the queue walk was faster (1996.4 against 2018.2
# us in a CUDA graph), so a call with more groups keeps it.
F32_OFF32_MAX_GROUPS = {"sm_103a": 4}
# An f32 ``out`` the accumulate builds cannot take (not ``ACC_ALIGN``-byte aligned) binds the unaligned-C
# build of the accumulate stage where the route serves it: the stage of the accumulate stage's name with
# this suffix, whose build needs C's base ``ACC_C4_ALIGN[0]``-byte and its row and expert pitch
# ``ACC_C4_ALIGN[1]``-byte aligned (module docstring, accumulate mode).
ACC_C4_SUFFIX = "_c4"
ACC_C4_ALIGN = (4, 16)
# A forward pass or data gradient (one launch or row-chunked) into an ``out`` 16-byte but
# not 32-byte aligned binds the 16-byte output twin of its stage where the route
# serves it: the stage of the stage's name with this suffix (``y16_stage``), which
# stores the stage's values to the same addresses with its plan and bits and needs
# ``out`` ``Y16_ALIGN``-byte aligned: its 32-byte vectors start on 32-byte
# boundaries of ``out``, its other stores are at most 16 bytes wide (module
# docstring, output alignment).
Y16_SUFFIX = "_y16"
Y16_ALIGN = 16
# ``plan["accumulate"]``: an overwrite, one launch that adds into C, or the overwrite into a scratch and an add.
ACCUMULATE_MODES = ("off", "fused", "composed")
# The once-per-process warnings of this module that were issued (the composed route taken because an
# accumulate build cannot load, or for the alignment).
_WARNED: set[str] = set()
# Output alignment (module docstring): the widest global store PTX has (``st.global.v8.b32``,
# ``st.global.v4.b64``), the store width taken for a build whose kernel source cannot be read or holds no store.
C_STORE_MAX = 32
# Bytes of one element of a PTX type qualifier (``.b32``, ``.f16x2``, ...).
_PTX_TYPE_BYTES = {
    **dict.fromkeys(("b8", "u8", "s8"), 1),
    **dict.fromkeys(("b16", "u16", "s16", "f16", "bf16"), 2),
    **dict.fromkeys(("b32", "u32", "s32", "f32", "f16x2", "bf16x2"), 4),
    **dict.fromkeys(("b64", "u64", "s64", "f64"), 8),
    "b128": 16,
}
# Bytes of the C++ types a kernel stores through a cast pointer (``*reinterpret_cast<float4*>(p) = v``); a
# type not listed counts as ``C_STORE_MAX``.
_CXX_TYPE_BYTES = {
    **dict.fromkeys(("char", "signed char", "unsigned char", "int8_t", "uint8_t"), 1),
    **dict.fromkeys(
        ("short", "unsigned short", "int16_t", "uint16_t", "__half", "__nv_bfloat16"), 2
    ),
    **dict.fromkeys(
        (
            "int",
            "unsigned",
            "unsigned int",
            "int32_t",
            "uint32_t",
            "float",
            "__half2",
            "__nv_bfloat162",
        ),
        4,
    ),
    **dict.fromkeys(
        (
            "long long",
            "unsigned long long",
            "int64_t",
            "uint64_t",
            "double",
            "int2",
            "uint2",
        ),
        8,
    ),
    **dict.fromkeys(("float2",), 8),
    **dict.fromkeys(
        ("int4", "uint4", "float4", "double2", "longlong2", "ulonglong2"), 16
    ),
}
# The PTX state spaces; a write to one other than global (or to the generic space) never writes C.
_PTX_SPACES = ("global", "shared", "local", "param", "const")
# The names the package's builds never define (the device pass of nvcc on Linux).
_UNDEFINED_MACROS = frozenset({"__CUDACC_RTC__", "_MSC_VER"})
# The prefix of the package's own macros (``CAKE_WGRAD_OUT``, ...): defined only by a build's flags or its source.
_PACKAGE_MACRO_PREFIX = "CAKE_"
# Output alignment (module docstring): the kernel parameter a stage's ``out`` binds to (``C=`` of every
# launch's arguments), whose writes the reader counts, and the parameter of a plan's tail-split count
# (``tail_splits=``).
OUT_PARAM = "C"
TAIL_SPLITS_PARAM = "tail_splits"
# The reader's C tokens (:func:`_source_stores`): literals and comments; literals and the punctuation of the
# block and statement structure; literals and parentheses; literals and the separators of a list.
_C_COMMENT = re.compile(
    r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|//[^\n]*|/\*.*?\*/', re.DOTALL
)
_C_STRUCTURE = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|[{}();]')
_C_PARENS = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|[()]')
_C_SPLIT = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|[()\[\]{},:]')
_C_TOKEN = re.compile(
    r"\s*(0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*|[A-Za-z_]\w*(?:\s*\[\s*\d+\s*\])?|&&|\|\||==|!=|<=|>=|<<|>>|->"
    r"|[-+*/%()!<>~&|^?:,.\[\]])"
)
# The integer type words of a cast or a declaration, the words of a pointer cast, the keywords before a
# parenthesis that is not a call.
_C_TYPE_WORDS = frozenset(
    (
        "const",
        "unsigned",
        "signed",
        "int",
        "long",
        "short",
        "char",
        "bool",
        "size_t",
        *(f"{s}int{b}_t" for s in ("", "u") for b in (8, 16, 32, 64)),
    )
)
_C_CAST_WORDS = _C_TYPE_WORDS | {"void", "float", "double", "volatile", "uintptr_t"}
_C_KEYWORDS = frozenset(
    ("if", "while", "for", "switch", "return", "sizeof", "do", "else", "case")
)
# The binary operators of a C expression, loosest first, and their values.
_C_BINARY = (
    ("||",),
    ("&&",),
    ("|",),
    ("^",),
    ("&",),
    ("==", "!="),
    ("<", "<=", ">", ">="),
    ("<<", ">>"),
    ("+", "-"),
    ("*", "/", "%"),
)
_C_OPERATIONS = {
    "|": operator.or_,
    "^": operator.xor,
    "&": operator.and_,
    "==": lambda a, b: int(a == b),
    "!=": lambda a, b: int(a != b),
    "<": lambda a, b: int(a < b),
    "<=": lambda a, b: int(a <= b),
    ">": lambda a, b: int(a > b),
    ">=": lambda a, b: int(a >= b),
    "<<": operator.lshift,
    ">>": operator.rshift,
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.floordiv,
    "%": operator.mod,
}
# An inline-PTX statement; a plain assignment ``[type] name[k] = value`` (type words, name, value); a write
# of a name in any other way (``++``, ``--``, a compound or nested assignment); a name whose address is taken;
# a call; a declaration with a constructor's parentheses.
_ASM_HEAD = re.compile(r"\s*(?:asm|__asm__)\s*(?:volatile|__volatile__)?\s*\(")
_C_ASSIGN = re.compile(
    r"\s*((?:[A-Za-z_]\w*\b\s*(?:\*+\s*)?)*?)\b([A-Za-z_]\w*(?:\s*\[\s*\d+\s*\])?)\s*=(?!=)(.*)$",
    re.DOTALL,
)
_C_WRITE = re.compile(
    r"(?:\+\+|--)\s*([A-Za-z_]\w*)|([A-Za-z_]\w*)\s*(?:\[[^\[\]]*\]\s*)?(?:\+\+|--|(?:<<|>>|[-+*/%&|^])?=(?!=))"
)
_C_ADDRESS = re.compile(r"(?<!&)&(?!&)\s*([A-Za-z_]\w*)")
_C_CALL = re.compile(r"([A-Za-z_]\w*)\s*\(")
_C_CONSTRUCT = re.compile(
    r"^\s*(?:(?:" + "|".join(sorted(_C_TYPE_WORDS)) + r")\s+)+([A-Za-z_]\w*)\s*\("
)
_PTX_STRING = re.compile(r'"((?:[^"\\\n]|\\.)*)"')
_PTX_WRITE = re.compile(
    r"(?<![\w.])(st|red|atom|multimem\.st|multimem\.red|cp\.async\.bulk|cp\.reduce\.async\.bulk)((?:\.[\w:]+)+)"
)
_CXX_CAST = re.compile(
    r"reinterpret_cast<\s*([A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)*)\s*\*\s*>\s*\("
)
_CXX_STORE_AFTER = re.compile(r"\s*(?:\[[^\[\]]*\]\s*)?=(?!=)")
_DIRECTIVE = re.compile(r"^\s*#\s*(\w+)\s*(.*?)\s*$")
_DEFINE_FLAG = re.compile(r"^-D([A-Za-z_]\w*)(?:=(.*))?$")
_CONDITION_TOKEN = re.compile(
    r"\s*(\|\||&&|==|!=|<=|>=|0[xX][0-9a-fA-F]+|\d+|[A-Za-z_]\w*|[()!<>+\-*/%])"
)
# The package directory, whose ``csrc`` holds the kernel sources ``build.json`` lists.
_PACKAGE_DIR = Path(__file__).parent
# The words of a forward or data gradient's row copy (``_RowCopy``), widest first: the first whose bytes
# divide the base, the row pitch and the row bytes of ``out`` (``_row_word``).
_ROW_WORDS = (torch.int64, torch.int32, torch.int16)


# ---------------------------------------------------------------------------
# Registry access
# ---------------------------------------------------------------------------


def host_plan_constants() -> dict[str, Any]:
    """The production planner constants delivered with the generated programs."""
    return HOST_PLAN_CONSTANTS


def _device_index(device: torch.device) -> int:
    index = device.index
    return torch.cuda.current_device() if index is None else int(index)


@functools.cache
def _device_facts(index: int) -> tuple[Optional[str], int]:
    """(exact architecture or None, SM count) of CUDA device ``index``: queried once per process."""
    capability = torch.cuda.get_device_capability(index)
    properties = torch.cuda.get_device_properties(index)
    return SUPPORTED_COMPUTE_CAPABILITIES.get(capability), int(
        properties.multi_processor_count
    )


def arch_for(device: torch.device) -> Optional[str]:
    """Exact architecture name of ``device`` or ``None`` when unsupported."""
    return _device_facts(_device_index(device))[0]


def sm_count(device: torch.device) -> int:
    return _device_facts(_device_index(device))[1]


# This package's module prefix (the vendored name of a vendored copy).
_PACKAGE = __name__.rpartition(".")[0]


def _caller_stacklevel() -> int:
    """The ``stacklevel`` of the nearest frame outside this package and ``cake_pplx``, for a warning issued by
    the function that calls this one: the caller of the entry point, also through the facade and its
    decorators."""
    frame = inspect.currentframe()
    level = 0
    while frame is not None:
        parent = frame.f_back
        level += 1
        if parent is not None:
            name = str(parent.f_globals.get("__name__", ""))
            if not (
                name == _PACKAGE
                or name.startswith(_PACKAGE + ".")
                or name == "cake_pplx"
                or name.startswith("cake_pplx.")
            ):
                return level
        frame = parent
    return 2


# The deterministic counterpart of each entry that can launch an order-varying weight gradient (the
# ``entry`` of ``CakeMoEGroupedGemmNondetLaunch._run``): named by the alert.  The shipped constants plan
# no order-varying launch (``unordered_tail_archs`` is empty), so the alert is dormant: it serves an
# architecture a constants override lists there.
_ALERT_DET_ENTRIES: dict[str, str] = {
    "CakeMoEGroupedGemmNondetFunction.backward": "CakeMoEGroupedGemmDetFunction",
    "CakeMoEGroupedGemmNondetLaunch.launch": "CakeMoEGroupedGemmDetLaunch.launch",
    "cake_moe_grouped_gemm_nondet_train_wgrad": "cake_moe_grouped_gemm_det_train_wgrad",
}


def _alert_not_deterministic(entry: str) -> None:
    """PyTorch's alert for an operation without a deterministic implementation, when torch's deterministic
    algorithms are enabled: a ``RuntimeError``, or a ``UserWarning`` under
    ``torch.use_deterministic_algorithms(True, warn_only=True)``; nothing otherwise.  Both name the
    deterministic entry (``_ALERT_DET_ENTRIES``).  The warning names the nearest frame outside ``cake_pplx``:
    the caller's line for a direct call (``cake_moe_grouped_gemm_nondet_train_wgrad``, ``launch()``), a frame of PyTorch's autograd
    for a backward (the engine calls it).  Called by :meth:`CakeMoEGroupedGemmNondetLaunch.launch` (and ``_run``) immediately before an
    order-varying launch (``order_varying``); there is no fallback.  No launch of the shipped constants is
    order-varying, so only an architecture listed in ``unordered_tail_archs`` reaches it.  The alert is raised
    here because PyTorch exposes no public Python entry for it."""
    if not torch.are_deterministic_algorithms_enabled():
        return
    det = "cake_pplx.cake_moe_grouped_gemm_det_train"
    if entry in _ALERT_DET_ENTRIES:
        det = f"{det}.{_ALERT_DET_ENTRIES[entry]}"
    if torch.is_deterministic_algorithms_warn_only_enabled():
        warnings.warn(
            f"{entry} does not have a deterministic implementation, but you set "
            "'torch.use_deterministic_algorithms(True, warn_only=True)'; "
            f"the deterministic entry is {det}",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
        return
    raise RuntimeError(
        f"{entry} does not have a deterministic implementation, but you set "
        f"'torch.use_deterministic_algorithms(True)'; the deterministic entry is {det}, or use the "
        "'warn_only=True' option if that is acceptable for your application"
    )


def _require_flag(value: object, keyword: str, entry: str) -> None:
    """Refuse a non-bool value of the switch ``keyword`` of ``entry`` (``ValueError``)."""
    if not isinstance(value, bool):
        raise ValueError(f"{entry}: {keyword} must be a bool, got {value!r}")


def _acc_stages(out_dtype: str, arch: str) -> tuple[str, tuple[str, ...]]:
    """``(route, stages)``: the 512-wide k tile weight-gradient route of ``out_dtype`` (``"bfloat16"`` /
    ``"float32"``) and the accumulate stages (``<twin>`` + ``ACC_SUFFIX``) it serves on ``arch``: the builds
    of its main stages, not the deterministic copy of the tail reduce's (``TAIL_REDUCE_ACC``)."""
    name = record_name("wgrad", out_dtype=out_dtype, tile_k=512)
    route = ROUTES.get(name)
    if route is None or arch not in route["arches"]:
        return name, ()
    return name, tuple(
        item["name"]
        for item in route["stages"]
        if item["name"].endswith(ACC_SUFFIX)
        and item["name"] != TAIL_REDUCE_ACC
        and stage_served(name, item["name"], arch)
    )


def acc_stage_served(out_dtype: str, arch: str) -> bool:
    """True when the 512-wide k tile route of ``out_dtype`` (``"bfloat16"`` / ``"float32"``) serves an
    accumulate stage (a stage named ``<twin>`` + ``ACC_SUFFIX``) on ``arch`` (the registry alone; whether
    its library can load is :func:`acc_library_loadable`)."""
    return bool(_acc_stages(out_dtype, arch)[1])


@functools.cache
def _jit_cuda_version() -> Optional[tuple[int, int]]:
    """``(major, minor)`` of the toolkit the package's JIT shim builds with, the version ``cake_build.jit_spec``
    holds an entry's ``min_cuda`` against; None when the loader cannot build: the JIT shim is not
    importable, ``CAKE_PPLX_DISABLE_JIT`` is set, or the CUDA path has no ``bin/nvcc`` or cannot be
    resolved.
    Asked once per process."""
    # The package's JIT shim refuses to build under this variable; so does this query.
    if os.environ.get("CAKE_PPLX_DISABLE_JIT"):
        return None
    try:
        # Any manifest library: the name only labels the error when the JIT is not importable.
        _gen_jit_spec, get_cuda_version = _jit_toolchain(
            next(iter(libraries_by_name()))
        )
        # _jit_toolchain imported the package's JIT shim; read its CUDA path from the loaded module.
        cpp_ext = sys.modules[__package__ + "._cake_pplx_jit"]
        if not Path(cpp_ext.get_cuda_path(), "bin", "nvcc").is_file():
            return None
        return _local_cuda_version(get_cuda_version)
    except (RuntimeError, OSError):
        return None


def acc_library_loadable(name: str, stage: str, arch: str) -> bool:
    """Whether the library of ``stage`` of route ``name`` on ``arch`` can load, by the loader's own static rule
    (``cake_build.load_library``): its prebuilt file under ``aot/`` exists, or the JIT shim's toolkit
    (``nvcc`` present, JIT not disabled: :func:`_jit_cuda_version`) reaches the entry's ``build.json``
    ``min_cuda`` (``cake_build.jit_spec`` refuses a lower one).  Nothing is
    built, loaded or probed: an ahead-of-time build below an entry's floor ships no file for it, and a JIT
    toolkit below it would raise at the preparation, so such an accumulate build is not bound (the composed
    route, ``plan["accumulate_reason"] == "min_cuda"``)."""
    binding = stage_binding(name, stage, arch)
    library = library_name(binding["program"], arch, binding["specializations"])
    if prebuilt_path(library).is_file():
        return True
    toolkit = _jit_cuda_version()
    return toolkit is not None and toolkit >= _version(
        libraries_by_name()[library]["min_cuda"]
    )


def generated_program_available(
    device: torch.device,
    op: str = "fwd",
    out_dtype: Optional[torch.dtype] = None,
    *,
    accumulate: bool = False,
) -> bool:
    """True when this checkout registers the program of ``op`` for ``device``: a route of ``op``
    and its lead twin (``cake_jit.lead_route``), so that both row-table forms run, ``offs[E]`` and
    ``m_indptr[E + 1]`` (module docstring, row tables).

    With ``accumulate=True`` (weight gradient only): True when the 512-wide k tile route of
    ``out_dtype`` (either output dtype when None; False for a dtype the weight gradient does not
    write) serves an accumulate stage on the device's architecture whose library can load
    (:func:`acc_library_loadable`), on the route and on its lead twin, that is when some weight
    gradient into an ``out`` of that dtype can take the fused route (``plan["accumulate"] ==
    "fused"``); the composed route needs only the overwrite programs."""
    _require_flag(accumulate, "accumulate", "generated_program_available")
    if accumulate and op != "wgrad":
        raise ValueError(
            f"generated_program_available: accumulate=True applies to the weight gradient, got op={op!r}"
        )
    arch = arch_for(device)
    if arch is None:
        return False
    name = _DTYPE_NAMES.get(out_dtype) if out_dtype is not None else None
    if not accumulate:
        return program_registered(op, arch, out_dtype=name, lead=True)
    if out_dtype is not None and name is None:
        return False
    for dtype in (name,) if name else ("bfloat16", "float32"):
        route, stages = _acc_stages(dtype, arch)
        if not lead_route_served(route, arch):
            continue
        twin = lead_route(route)
        if any(
            stage_served(twin, stage, arch)
            and acc_library_loadable(route, stage, arch)
            and acc_library_loadable(twin, stage, arch)
            for stage in stages
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Host plan (pure functions; every value comes from HOST_PLAN_CONSTANTS)
# ---------------------------------------------------------------------------


def persistent_grid(sm_count: int, max_cluster_tiles: int, *, cta_group: int) -> int:
    """Even CTA count: one cluster per SM pair, capped by the tile count."""
    pairs = max(1, min(sm_count // cta_group, max(1, max_cluster_tiles)))
    return pairs * cta_group


def max_cluster_tiles_upper_bound(
    sum_m: int, num_groups: int, cols: int, *, cluster_m: int, block_n: int
) -> int:
    """fwd / dgrad: every group can add one partial cluster-row tile."""
    return (sum_m // cluster_m + num_groups) * (cols // block_n)


def fwd_dgrad_tile_n(
    op: str,
    n: int,
    k: int,
    arch: str,
    constants: Optional[dict[str, Any]] = None,
) -> int:
    """Output-column tile of ``fwd`` / ``dgrad``: ``wide_block_n`` when the output columns are a
    multiple of it on the architectures of the operation's ``wide_fwd_archs`` /
    ``wide_dgrad_archs``, else ``block_n``."""
    c = constants or host_plan_constants()
    cols = n if op == "fwd" else k
    wide = int(c["wide_block_n"])
    if cols % wide == 0 and arch in c[f"wide_{op}_archs"]:
        return wide
    return int(c["block_n"])


def wgrad_tile_k(
    k: int,
    arch: str,
    avg_rows: float,
    *,
    k512_archs: tuple[str, ...],
    k512_min_rows_per_group: int,
) -> int:
    """Weight-gradient k tile: 512 for long, 512-aligned reductions on the listed architectures, else 256."""
    prefer_512 = (
        k % 512 == 0 and arch in k512_archs and avg_rows >= k512_min_rows_per_group
    )
    return 512 if prefer_512 else 256


def wgrad_tail_tiles(
    num_groups: int, n: int, k: int, tile_k: int, num_clusters: int, *, block_n: int
) -> int:
    """Tiles left after the last full wave (0 = no tail phase, no reduce launch)."""
    return (num_groups * (n // block_n) * (k // tile_k)) % num_clusters


def wgrad_tail_plan(
    num_tail: int,
    num_clusters: int,
    sum_m: int,
    num_groups: int,
    tile_k: int,
    *,
    block_k: int,
    cluster_m: int,
    max_splits: int,
    sm_clock_ghz: float,
    dram_tbps: float,
    launch_us: float,
    cycles_per_step: dict,
) -> int:
    """Chunks per tail tile: minimise rounds(S) * steps(S) + partial traffic + one launch over S."""
    if num_tail == 0:
        return 1
    kb = max(1, math.ceil(sum_m / max(num_groups, 1) / block_k))
    cyc_step = _cycles_per_step(cycles_per_step, tile_k)
    tile_bytes = cluster_m * tile_k * 4
    best_s, best_t = 1, kb * cyc_step / (sm_clock_ghz * 1e3)
    for s in range(2, max_splits + 1):
        rounds = math.ceil(num_tail * s / num_clusters)
        t = rounds * math.ceil(kb / s) * cyc_step / (sm_clock_ghz * 1e3)
        t += 2 * num_tail * s * tile_bytes / (dram_tbps * 1e6) + launch_us
        if t < best_t:
            best_s, best_t = s, t
    return best_s


def wgrad_atomic_tail_plan(
    num_tail: int,
    num_clusters: int,
    sum_m: int,
    num_groups: int,
    tile_k: int,
    *,
    block_k: int,
    cluster_m: int,
    max_splits: int,
    sm_clock_ghz: float,
    dram_tbps: float,
    launch_us: float,
    cycles_per_step: dict,
) -> int:
    """Units per tail tile of the one-launch split tail (``atomic_tail_plan`` constants).

    The cost model of :func:`wgrad_tail_plan`: rounds(S) * steps(S), plus the
    fp32 traffic of the units' partials in ``tail_sums`` and the finisher's
    read (``dram_tbps``), plus a fixed cost of splitting at all (``launch_us``:
    for this form the ticket count and the finishing pass; there is no second
    launch).  The constants are this package's, so the split of the one-launch
    tail can follow its own measurements without moving the two-launch tail
    reduce's (``tail_plan``); today both hold the same values."""
    return wgrad_tail_plan(
        num_tail,
        num_clusters,
        sum_m,
        num_groups,
        tile_k,
        block_k=block_k,
        cluster_m=cluster_m,
        max_splits=max_splits,
        sm_clock_ghz=sm_clock_ghz,
        dram_tbps=dram_tbps,
        launch_us=launch_us,
        cycles_per_step=cycles_per_step,
    )


def _cycles_per_step(cycles_per_step: dict, tile_k: int) -> int:
    if tile_k in cycles_per_step:
        return int(cycles_per_step[tile_k])
    raise KeyError(f"tail cost model has no cycles_per_step entry for tile_k={tile_k}")


def wgrad_raster_rows(
    grid_n: int, grid_k: int, clusters: int, tile_k: int, *, block_n: int, block_k: int
) -> int:
    """Tile order inside a group by the per-wave operand footprint (1 = n blocks fastest)."""
    a_slab, b_slab = block_n * block_k * 2, tile_k * block_k * 2
    cols = math.ceil(clusters / grid_k) * a_slab + min(clusters, grid_k) * b_slab
    rows = min(clusters, grid_n) * a_slab + math.ceil(clusters / grid_n) * b_slab
    return 1 if rows < cols else 0


def wgrad_reduce_grid(
    num_tail: int, tile_k: int, *, reduce_threads: int, epi_chunk: int, cluster_m: int
) -> int:
    """CTAs of the tail-reduce launch: one per tail tile and row block."""
    rows_per_cta = reduce_threads // (tile_k // epi_chunk)
    return num_tail * (cluster_m // rows_per_cta)


def wgrad_small_m(
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether a weight gradient ``dW[e]`` (``N`` x ``K``) over ``sum_m`` rows in ``num_groups`` groups is
    in the small-M class of ``wgrad_small_m`` (module docstring, program choice): its architecture is one of
    the rule's ``archs`` (and of ``k512_archs``), ``K`` is a multiple of 512 from ``min_k`` to ``max_k``,
    ``N`` is from ``min_n`` to ``max_n``, the group count lies in ``groups`` and the groups average at
    least ``min_rows_per_group`` rows (``min_rows_per_group * E <= sum_m``) but fewer than the
    architecture's ``k512_min_rows_per_group`` (``sum_m / E``, the rows where the production tile rule
    keeps the 256-wide k tile); every end is included.  Its float32 output takes the 512-wide k tile
    (:func:`select_wgrad_tile`); it launches without wave synchronisation where
    :func:`wgrad_small_m_wave_free` holds (:func:`select_wgrad_stage`)."""
    c = constants or host_plan_constants()
    rule = c.get("wgrad_small_m")
    if not rule or arch not in rule["archs"] or arch not in c["k512_archs"]:
        return False
    e = int(num_groups)
    low, high = (int(v) for v in rule["groups"])
    return (
        1 <= e
        and low <= e <= high
        and k % 512 == 0
        and int(rule["min_k"]) <= k <= int(rule["max_k"])
        and int(rule["min_n"]) <= n <= int(rule["max_n"])
        and int(rule["min_rows_per_group"]) * e <= sum_m
        and sum_m / e < int(c["k512_min_rows_per_group"][arch])
    )


def wgrad_small_m_wave_free(
    n: int,
    k: int,
    tile_k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether a weight gradient of the small-M class (:func:`wgrad_small_m`) on the k tile ``tile_k``
    launches without wave synchronisation: on the 512-wide k tile (its float32 output) always, on the
    256-wide k tile (its bfloat16 output) when ``dW`` has at most the rule's ``k256_max_out_elems``
    elements (``num_groups * n * k``)."""
    c = constants or host_plan_constants()
    if not wgrad_small_m(n, k, arch, sum_m, num_groups, c):
        return False
    if tile_k == 512:
        return True
    return int(num_groups) * n * k <= int(c["wgrad_small_m"]["k256_max_out_elems"])


def select_wgrad_tile(
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: Optional[dict[str, Any]] = None,
    *,
    n: int,
    out_dtype: str,
    output: str | None = None,
    sm_count: int | None = None,
    align: int | None = None,
    c4: bool = False,
) -> int:
    """The production k-tile rule for a weight gradient ``dW[e]`` (``n`` x ``k``) of shape
    ``(sum_m, num_groups, k)`` into an output of ``out_dtype`` (``"bfloat16"`` / ``"float32"``; the FP32
    accumulate plans as the float32 overwrite): the row threshold is the architecture's
    ``k512_min_rows_per_group``; a float32 output of the small-M class (:func:`wgrad_small_m`) takes the
    512-wide k tile below it, and so does a call a ``k512_tile_rules`` rule names
    (:func:`wgrad_k512_rule`; it needs ``output`` and ``sm_count``, and a rule with a storage class
    ``align``, which the preparation passes), where ``K`` is a multiple of 512 and the architecture is in
    ``k512_archs``."""
    if out_dtype not in ("bfloat16", "float32"):
        raise ValueError(
            f"select_wgrad_tile: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}"
        )
    c = constants or host_plan_constants()
    if out_dtype == "float32" and wgrad_small_m(n, k, arch, sum_m, num_groups, c):
        return 512
    k512_archs = tuple(c["k512_archs"])
    min_rows = c["k512_min_rows_per_group"]
    rule = wgrad_k512_rule(
        arch, sm_count, num_groups, output, c, total_rows=sum_m, n=n, k=k, align=align
    )
    if k % 512 == 0 and arch in k512_archs and rule is not None:
        return 512
    if output == "accumulate" and k % 512 == 0 and arch in k512_archs:
        if out_dtype == "float32" and num_groups >= 4 and (
            align == ACC_ALIGN or (c4 and arch in ("sm_100a", "sm_103a"))
        ):
            return 512
        if out_dtype == "bfloat16" and align == ACC_ALIGN:
            if arch == "sm_107a" and num_groups >= 4:
                return 512
            if arch == "sm_103a" and num_groups >= 32 and sum_m >= 512 * num_groups:
                return 512
            if arch == "sm_100a" and (
                (num_groups >= 32 and sum_m >= 1024 * num_groups)
                or (num_groups >= 16 and sum_m >= 2048 * num_groups)
            ):
                return 512
    return wgrad_tile_k(
        k,
        arch,
        sum_m / max(num_groups, 1),
        k512_archs=k512_archs,
        k512_min_rows_per_group=int(min_rows[arch]) if arch in k512_archs else 0,
    )


def plan_fwd_dgrad(
    op: str,
    *,
    sum_m: int,
    num_groups: int,
    n: int,
    k: int,
    sm_count: int,
    tile_n: Optional[int] = None,
    constants: Optional[dict[str, Any]] = None,
    arch: Optional[str] = None,
) -> dict[str, Any]:
    """Launch plan of ``fwd`` / ``dgrad``: one persistent launch over output tiles ``tile_n``
    columns wide (``block_n`` by default).  ``c0`` / ``c1`` are the even split of the
    clusters over the claim queues, or all of them in queue 0 where :func:`one_queue_fwd` holds
    the launch; ``queue_split`` is ``"probed"`` where a launch of
    ``op`` on ``arch`` passes the probed split of its scheduler workspace instead
    (module docstring), else ``"even"``.  Where :func:`one_queue_fwd_capture` holds the
    launch, the plan has ``capture_queue_split == "die_gated"`` (captured on a reserved
    workspace whose probed split differs by at least ``one_queue_fwd_capture_min_pair_gap``
    SM pairs, it passes every cluster to queue 0; module docstring, capture reserve);
    no other plan has that key."""
    c = constants or host_plan_constants()
    cols = n if op == "fwd" else k
    tile_n = int(c["block_n"]) if tile_n is None else int(tile_n)
    tiles = max_cluster_tiles_upper_bound(
        sum_m,
        num_groups,
        cols,
        cluster_m=int(c["cluster_m"]),
        block_n=tile_n,
    )
    cta_group = int(c["cta_group"])
    grid_x = persistent_grid(sm_count, tiles, cta_group=cta_group)
    clusters = grid_x // cta_group
    c0 = clusters // 2
    c1 = clusters - c0
    probed = (
        op in c["domain_split_ops"]
        and arch in c["domain_split_archs"]
        and n * k <= int(c["domain_split_max_weight_elems"])
    )
    if one_queue_fwd(op, arch, sum_m, tile_n, c):
        # A long forward pass with the wide tile: one claim queue for every cluster (module
        # docstring, stream workspaces); the output bits are the even split's.
        c0, c1 = clusters, 0
    plan = dict(
        grid=[grid_x, 1, 1],
        clusters=clusters,
        c0=c0,
        c1=c1,
        queue_split="probed" if probed else "even",
        launches=1,
        tile_n=tile_n,
        tile_k=None,
    )
    if one_queue_fwd_capture(op, arch, sum_m, tile_n, n, k, c):
        # A long captured forward pass with the wide tile: one claim queue on a GPU
        # whose dies differ in size (module docstring, capture reserve).
        plan["capture_queue_split"] = "die_gated"
    return plan


def one_queue_fwd(
    op: str,
    arch: str | None,
    sum_m: int,
    tile_n: int,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether a launch of ``op`` on ``arch`` over ``sum_m`` rows with the ``tile_n``-column tile
    passes every cluster to claim queue 0 (``c0 = clusters``, ``c1 = 0``; module docstring, stream
    workspaces): a forward pass (``op == "fwd"``) with the 512-column tile (``wide_block_n``) over
    at least ``one_queue_fwd_min_rows[arch]`` rows.  The split only orders the claims, so the
    output bits do not depend on it."""
    c = constants or host_plan_constants()
    floor = c["one_queue_fwd_min_rows"].get(arch) if arch is not None else None
    return (
        op == "fwd"
        and floor is not None
        and int(tile_n) == int(c["wide_block_n"])
        and int(sum_m) >= int(floor)
    )


def one_queue_fwd_capture(
    op: str,
    arch: str | None,
    sum_m: int,
    tile_n: int,
    n: int,
    k: int,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether a launch of ``op`` on ``arch`` over ``sum_m`` rows with the ``tile_n``-column tile and
    group weights ``[N, K]`` plans ``capture_queue_split == "die_gated"``: a forward pass (``op ==
    "fwd"``) with the 512-column tile (``wide_block_n``) over at least
    ``one_queue_fwd_capture_min_rows[arch]`` rows whose weight has at most
    ``one_queue_fwd_capture_max_weight_elems[arch]`` elements (``N * K``).  Captured into a CUDA graph
    on a reserved scheduler workspace whose probed split differs by at least
    ``one_queue_fwd_capture_min_pair_gap[arch]`` SM pairs, such a launch passes every cluster to claim
    queue 0 (``c0 = clusters``, ``c1 = 0``; module docstring, capture reserve); every other launch of
    it passes the plan's split.  The split only orders the claims, so the output bits do not depend
    on it."""
    c = constants or host_plan_constants()
    floor = c["one_queue_fwd_capture_min_rows"].get(arch) if arch else None
    return (
        op == "fwd"
        and floor is not None
        and int(tile_n) == int(c["wide_block_n"])
        and int(sum_m) >= int(floor)
        and n * k <= int(c["one_queue_fwd_capture_max_weight_elems"][arch])
    )


def row_chunks(sum_m: int, ldc: int, span_elems: int) -> tuple[tuple[int, int], ...]:
    """The row chunks ``(start, rows)`` of a ``fwd`` / ``dgrad`` output of ``sum_m`` rows at the row
    pitch ``ldc`` (module docstring, wide outputs): ``n = ceil(sum_m / R)`` chunks of ``r = ceil(sum_m /
    n)`` consecutive rows from row 0 (the last one holds the rest), ``R = span_elems // ldc`` the most
    rows whose span ``rows * ldc`` is at most ``span_elems`` (``int32_elems``).  ``((0, sum_m),)`` when
    the whole output fits.  ``ValueError`` when the row pitch alone passes ``span_elems``."""
    most = span_elems // ldc if ldc > 0 else span_elems
    if most < 1:
        raise ValueError(
            "the output row stride exceeds the 32-bit element addressing of the kernel"
        )
    count = -(-sum_m // most)
    if count <= 1:
        return ((0, sum_m),)
    rows = -(-sum_m // count)
    return tuple((start, min(rows, sum_m - start)) for start in range(0, sum_m, rows))


def row_chunked(sum_m: int, ldc: int, constants: dict[str, Any] | None = None) -> bool:
    """Whether a ``fwd`` / ``dgrad`` output of ``sum_m`` rows at the row pitch ``ldc``
    (``out.stride(0)``) launches in row chunks (module docstring, wide outputs): its span
    ``sum_m * ldc`` passes ``int32_elems``."""
    c = constants or host_plan_constants()
    return sum_m * ldc > int(c["int32_elems"])


def plan_wgrad(
    *,
    sum_m: int,
    num_groups: int,
    n: int,
    k: int,
    tile_k: int,
    sm_count: int,
    reduce_threads: int,
    k256_tail: bool = False,
    split_all: bool = False,
    split_tail: dict[str, Any] | None = None,
    unordered_tail: bool = False,
    ordered_tail: bool = False,
    constants: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Launch plan of ``wgrad`` for the selected ``tile_k``.

    ``split_all`` (:func:`wgrad_split_all`) plans the launch on every SM pair:
    the grid is not capped by the tile count, so a call with fewer tiles than
    pairs has every tile in its tail, split as the cost model picks on that
    grid.  ``split_tail`` is the cost model of that split in place of the
    constants' (the split-all launch's, :func:`split_all_tail`).

    ``reduce_threads`` is the thread count of the tail-reduce program (its
    launch block); it sizes the reduce grid.  ``k256_tail`` plans the 512-wide
    k tile's ``main_halves_k256t`` stage: the grid of the 512-wide tile, whose
    full waves cover ``[0, total // clusters * clusters)`` of its tiles; the
    tiles left run n-major (``raster_rows`` 0) as the ``K256_TAIL_TILE_K``-wide
    half tiles of the 256-wide tiling, and the last partial wave of that tiling
    is the tail (``tail_tile_k``), split as the 256-wide k tile's.

    ``ordered_tail`` (the 512-wide k tile's builds, :func:`wgrad_ordered_tail`)
    and ``unordered_tail`` (:func:`wgrad_unordered_tail`; no such build ships)
    plan a program that finishes its split tail in the same launch (a
    one-launch tail; at most one of the two, ``ValueError`` otherwise): the
    split comes from ``atomic_tail_plan`` (:func:`wgrad_atomic_tail_plan`),
    there is no reduce launch (``tail_reduce_grid`` None, one launch) and, when
    the tail is split, ``tail_sum_elems`` / ``tail_ticket_words`` size its
    ``tail_sums`` / ``tail_tickets`` stream workspaces (0 otherwise).
    ``tail_sums`` holds ``num_tail * tail_splits`` slots of ``cluster_m x
    tail_tile_k`` floats: an ordered unit stores its partial to slot
    ``j * tail_splits + s``.  Otherwise the split comes from ``tail_plan`` and a
    split tail is summed by the two-launch tail reduce, as in the deterministic
    package.  ``plan["ordered_tail"]`` and ``plan["unordered_tail"]`` record
    the form.
    """
    if unordered_tail and ordered_tail:
        raise ValueError(
            "plan_wgrad: a weight gradient takes the ordered or the unordered one-launch tail, "
            "not both (an architecture is listed in both ordered_tail_archs and "
            "unordered_tail_archs)"
        )
    one_launch = bool(unordered_tail or ordered_tail)
    c = constants or host_plan_constants()
    block_n, block_k = int(c["block_n"]), int(c["block_k"])
    cluster_m, cta_group = int(c["cluster_m"]), int(c["cta_group"])
    tiles = num_groups * (n // block_n) * (k // tile_k)
    # split_all (wgrad_split_all): one cluster per SM pair, not capped by the tiles, so a call with fewer
    # tiles than pairs has every tile in its tail.
    grid_x = (
        max(1, sm_count // cta_group) * cta_group
        if split_all
        else persistent_grid(sm_count, tiles, cta_group=cta_group)
    )
    clusters = grid_x // cta_group
    tail_tile_k = K256_TAIL_TILE_K if k256_tail else tile_k
    num_tail = 0
    if int(c["wgrad_tail_split"]):
        num_tail = wgrad_tail_tiles(
            num_groups, n, k, tail_tile_k, clusters, block_n=block_n
        )
    splits = 1
    if num_tail:
        tail = split_tail or c["atomic_tail_plan" if one_launch else "tail_plan"]
        tail_plan = wgrad_atomic_tail_plan if one_launch else wgrad_tail_plan
        splits = tail_plan(
            num_tail,
            clusters,
            sum_m,
            num_groups,
            tail_tile_k,
            block_k=block_k,
            cluster_m=cluster_m,
            max_splits=int(tail["max_splits"]),
            sm_clock_ghz=float(tail["sm_clock_ghz"]),
            dram_tbps=float(tail["dram_tbps"]),
            launch_us=float(tail["launch_us"]),
            cycles_per_step=tail["cycles_per_step"],
        )
    raster_rows = (
        0
        if k256_tail
        else wgrad_raster_rows(
            n // block_n,
            k // tile_k,
            clusters,
            tile_k,
            block_n=block_n,
            block_k=block_k,
        )
    )
    reduce_grid = None
    if splits > 1 and not one_launch:
        reduce_grid = [
            wgrad_reduce_grid(
                num_tail,
                tail_tile_k,
                reduce_threads=reduce_threads,
                epi_chunk=int(c["epi_chunk"]),
                cluster_m=cluster_m,
            ),
            1,
            1,
        ]
    split = splits > 1 and one_launch
    return dict(
        grid=[grid_x, 1, 1],
        clusters=clusters,
        tile_k=tile_k,
        tail_tile_k=tail_tile_k,
        num_tail=num_tail,
        tail_splits=splits,
        raster_rows=raster_rows,
        tail_reduce_grid=reduce_grid,
        unordered_tail=bool(unordered_tail),
        ordered_tail=bool(ordered_tail),
        # One slot per (tail tile, split) for any one-launch form: the registry binds only
        # ordered k512 builds, which store slot ``j * tail_splits + s``.
        tail_sum_elems=num_tail * splits * cluster_m * tail_tile_k if split else 0,
        tail_ticket_words=num_tail * cta_group * TAIL_TICKETS_PER_CTA if split else 0,
        launches=1 + int(reduce_grid is not None),
    )


def dgrad_evict_first(
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: Optional[dict[str, Any]] = None,
    *,
    n: int | None = None,
) -> bool:
    """Whether the data gradient's wide tile takes its L2 evict-first twin.

    ``k`` is the dgrad ``K``, the columns of ``dX`` (``w.shape[2]``); the reduction runs
    over ``N`` (``w.shape[1]``).  The twin keeps each group's weights resident in L2 when a
    group spans many 256-row blocks: on the architectures of ``dgrad_evict_first_archs``,
    the groups average at least the architecture's ``dgrad_evict_first_min_rows`` rows
    (``sum_m // num_groups``) and every 256-row block has at least
    ``dgrad_evict_first_min_k / wide_block_n`` column tiles (the gate/up projection).
    A short reduction (``n``, the dgrad ``N``, at most the architecture's
    ``dgrad_evict_first_skip_max_n``) keeps the plain wide tile.  ``n=None`` leaves
    that bound out.  On an architecture of ``dgrad_evict_first_band`` the twin also
    serves a band below ``dgrad_evict_first_min_rows``: the groups average from the
    band's ``min_rows`` to its ``max_rows`` rows, ``n`` is from its ``min_n`` to its
    ``max_n``, ``k`` from its ``min_k`` to its ``max_k`` and the group count from its
    ``min_groups`` to its ``max_groups`` (every end included); ``n=None`` leaves the
    band out."""
    c = constants or host_plan_constants()
    if arch not in c["dgrad_evict_first_archs"]:
        return False
    skip = c["dgrad_evict_first_skip_max_n"].get(arch)
    rows = sum_m // max(num_groups, 1)
    if (
        rows >= int(c["dgrad_evict_first_min_rows"][arch])
        and k >= int(c["dgrad_evict_first_min_k"])
        and not (n is not None and skip is not None and n <= int(skip))
    ):
        return True
    band = c["dgrad_evict_first_band"].get(arch)
    return (
        band is not None
        and n is not None
        and int(band["min_rows"]) <= rows <= int(band["max_rows"])
        and int(band["min_n"]) <= n <= int(band["max_n"])
        and int(band["min_k"]) <= k <= int(band["max_k"])
        and int(band["min_groups"]) <= num_groups <= int(band["max_groups"])
    )


def dgrad_wide_ts33(
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: Optional[dict[str, Any]] = None,
    *,
    n: int | None = None,
) -> bool:
    """Whether the data gradient's wide tile takes its twin with three head and three
    tail k steps around the release of the accumulator's halves (``main_wide_ts33``).

    ``k`` is the dgrad ``K``, the columns of ``dX`` (``w.shape[2]``).  The twin serves
    the gate/up projection's data gradient over few groups: the groups average at least
    the architecture's ``dgrad_wide_ts33_min_rows`` rows (``sum_m // num_groups``) and
    ``K >= dgrad_wide_ts33_min_k``, on the architectures of ``dgrad_wide_ts33_archs``.
    Every element accumulates its k steps in the same order, so the twin gives the bits
    of ``main_wide``.  A short reduction (``n``, the dgrad ``N``, from the
    architecture's ``dgrad_wide_ts33_short_n_min`` to its ``dgrad_wide_ts33_short_n``)
    takes the twin from the architecture's ``dgrad_wide_ts33_short_n_min_rows`` rows
    per group instead.  ``n=None`` leaves that bound out."""
    c = constants or host_plan_constants()
    if arch not in c["dgrad_wide_ts33_archs"] or k < int(c["dgrad_wide_ts33_min_k"]):
        return False
    short = c["dgrad_wide_ts33_short_n"].get(arch)
    low = c["dgrad_wide_ts33_short_n_min"].get(arch)
    if n is not None and short is not None and int(low) <= n <= int(short):
        min_rows = c["dgrad_wide_ts33_short_n_min_rows"][arch]
    else:
        min_rows = c["dgrad_wide_ts33_min_rows"][arch]
    return sum_m // max(num_groups, 1) >= int(min_rows)


def fwd_wide_ts33(
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether the forward pass's wide tile takes its twin with three head and three
    tail k steps around the release of the accumulator's halves (``main_wide_ts33``).

    ``k`` is the forward ``K``, the reduction dimension (``w.shape[2]``).  On the
    architectures of ``fwd_wide_ts33_archs`` the twin serves the short reductions of
    the down projection over many groups (``K <= fwd_wide_ts33_max_k`` and at most
    ``fwd_wide_ts33_max_rows`` rows per group, ``sum_m // num_groups``).  It gives
    the bits of ``main_wide``.  A reduction from the architecture's
    ``fwd_wide_ts33_short_k_min`` to its ``fwd_wide_ts33_short_k`` takes the twin at
    any rows per group."""
    c = constants or host_plan_constants()
    if arch not in c["fwd_wide_ts33_archs"]:
        return False
    short = c["fwd_wide_ts33_short_k"].get(arch)
    low = c["fwd_wide_ts33_short_k_min"].get(arch)
    if short is not None and int(low) <= k <= int(short):
        return True
    rows = sum_m // max(num_groups, 1)
    max_k, max_rows = int(c["fwd_wide_ts33_max_k"]), int(c["fwd_wide_ts33_max_rows"])
    return k <= max_k and rows <= max_rows


def fwd_lwh_ef(
    k: int,
    arch: str,
    constants: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether the forward pass's wide tile takes its twin with the half-release last
    wave and evict-first Y stores.

    ``k`` is the forward ``K``, the reduction dimension: the columns of ``x``
    (``x.shape[1]``, equal to ``w.shape[2]``); the output columns are ``N``
    (``w.shape[1]``).  The twin serves the short reductions of the down projection,
    ``K <= fwd_lwh_ef_max_k``, on the architectures of ``fwd_lwh_ef_archs``; a longer
    reduction (the gate/up projection) keeps the plain wide tile."""
    c = constants or host_plan_constants()
    return arch in c["fwd_lwh_ef_archs"] and k <= int(c["fwd_lwh_ef_max_k"])


def fwd_evict_first(
    k: int,
    arch: str,
    constants: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether the forward pass's wide tile takes its twin that loads X and stores Y
    with the L2 evict-first policy.

    ``k`` is the forward ``K``, the reduction dimension (``x.shape[1]``, equal to
    ``w.shape[2]``).  The twin serves the long reductions of the gate/up projection,
    ``K >= fwd_evict_first_min_k``, on the architectures of ``fwd_evict_first_archs``,
    whatever the group sizes; a shorter reduction (the down projection) keeps the
    plain wide tile."""
    c = constants or host_plan_constants()
    return arch in c["fwd_evict_first_archs"] and k >= int(c["fwd_evict_first_min_k"])


def wide_main_band(
    op: str,
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
    *,
    stage: str | None = None,
    ldc: int | None = None,
) -> bool:
    """Whether a forward pass or data gradient whose wide stage is ``stage`` lies in a
    band of ``wide_main_bands`` for ``arch`` and ``op``, so that it takes the 256-column
    tile (``main``) in place of that stage.

    The reduction is ``k`` for ``fwd`` (the forward ``K``) and ``n`` for ``dgrad`` (the
    dgrad ``N``, ``w.shape[1]``); the output width is ``n`` for ``fwd`` and ``k`` for
    ``dgrad``.  A band holds a call whose reduction lies from its ``min_reduction`` to
    its ``max_reduction`` and, where the band has ``max_rows_per_group``, whose groups
    average at most that many rows (``sum_m // num_groups``), every end included;
    where the band has ``stages``, whose wide stage is one of them (a band with
    ``stages`` never holds for ``stage`` None); and, where the band has
    ``one_launch``, that launches in one piece: :func:`row_chunked` does not hold for
    ``sum_m`` and the row pitch ``ldc`` of ``out`` (the output width when ``ldc`` is
    None, a dense ``out``).  Every element accumulates its k steps in the same order
    in both tiles, so the band changes no output bit."""
    c = constants or host_plan_constants()
    reduction, width = (k, n) if op == "fwd" else (n, k)
    rows = sum_m // max(num_groups, 1)
    pitch = width if ldc is None else int(ldc)
    return any(
        int(band["min_reduction"]) <= reduction <= int(band["max_reduction"])
        and rows <= int(band.get("max_rows_per_group", rows))
        and ("stages" not in band or stage in band["stages"])
        and not (band.get("one_launch") and row_chunked(sum_m, pitch, c))
        for band in c["wide_main_bands"].get(arch, {}).get(op, ())
    )


def staged_main(
    name: str,
    op: str,
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    constants: dict[str, Any] | None = None,
    *,
    ldc: int | None = None,
) -> bool:
    """Whether a forward pass or data gradient of route ``name`` that takes the 256-column
    tile launches the posted build with staged stores (``main_stg``) in place of ``main``.

    It does where a band ``[lo, hi]`` of ``staged_main_bands`` for ``arch`` and ``op`` holds
    the reduction (``k`` of ``fwd``, ``n`` of ``dgrad``; both ends included), the call
    launches in one piece (:func:`row_chunked` does not hold for ``sum_m`` and the row pitch
    ``ldc`` of ``out``, the output width when ``ldc`` is None) and the route serves
    ``main_stg`` on ``arch``.  The build claims its tiles from the scheduler workspace's
    queues and writes each Y tile through shared memory in coalesced 16-byte lines; every
    tile accumulates its k steps in the order of ``main``, so it gives the bits of
    ``main``."""
    c = constants or host_plan_constants()
    reduction, width = (k, n) if op == "fwd" else (n, k)
    pitch = width if ldc is None else int(ldc)
    return (
        any(
            int(band[0]) <= reduction <= int(band[1])
            for band in c["staged_main_bands"].get(arch, {}).get(op, ())
        )
        and not row_chunked(sum_m, pitch, c)
        and stage_served(name, "main_stg", arch)
    )


def swapped_tails(
    name: str,
    op: str,
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
    *,
    ldc: int | None = None,
    stage: str = "main",
) -> bool:
    """Whether a data gradient of route ``name`` launches the swapped-tail build (``main_sw``)
    with the 256-column tile in place of ``stage``, the stage it takes without the bands:
    ``main``, or the wide stage it selects.

    It does where a band of ``swap_tail_bands`` for ``arch`` and ``op`` holds the call: the
    reduction (``n`` of ``dgrad``) from ``min_reduction`` to ``max_reduction``, the output
    width (``k``) from ``min_width`` to ``max_width``, the rows per group (``sum_m //
    num_groups``) from ``min_rows_per_group`` to ``max_rows_per_group`` and the rows
    (``sum_m``) at most ``max_rows`` where the band names them (every end included) and,
    for a wide ``stage``, a band whose ``stages`` name it;
    the call launches in one piece (:func:`row_chunked` does not hold for
    ``sum_m`` and the row pitch ``ldc`` of ``out``, the output width when ``ldc`` is None)
    and the route serves ``main_sw`` on ``arch``.  The build is ``main`` whose clusters
    compute the last 256-row tile of a group, when it holds fewer than 256 rows, with the
    operands swapped: the weight's 256 columns are the MMA's M side and the tile's rows,
    rounded up to 16, its N side, on the same pair of CTAs.  Every element accumulates its
    k steps in the order of ``main``, so it gives the bits of ``main``."""
    c = constants or host_plan_constants()
    reduction, width = (k, n) if op == "fwd" else (n, k)
    rows = sum_m // max(num_groups, 1)
    pitch = width if ldc is None else int(ldc)
    return (
        any(
            int(band["min_reduction"]) <= reduction <= int(band["max_reduction"])
            and int(band["min_width"]) <= width <= int(band["max_width"])
            and int(band.get("min_rows_per_group", 0)) <= rows
            and rows <= int(band.get("max_rows_per_group", rows))
            and sum_m <= int(band.get("max_rows", sum_m))
            and (stage == "main" or stage in band.get("stages", ()))
            for band in c["swap_tail_bands"].get(arch, {}).get(op, ())
        )
        and not row_chunked(sum_m, pitch, c)
        and stage_served(name, "main_sw", arch)
    )


def wide_ts22(
    op: str,
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
    *,
    ldc: int | None = None,
) -> bool:
    """Whether the forward pass's or data gradient's wide tile takes its twin with two
    head and two tail k steps around the release of the accumulator's halves
    (``main_wide_ts22``).

    The reduction is ``k`` for ``fwd`` (the forward ``K``) and ``n`` for ``dgrad`` (the
    dgrad ``N``, ``w.shape[1]``); the output width is ``n`` for ``fwd`` and ``k`` for
    ``dgrad`` (the columns of ``dX``).  The call takes the twin when one rectangle
    ``[min reduction, max reduction, min width, max width]`` of the architecture's
    ``wide_ts22_regions`` for ``op`` holds its reduction and output width (every end
    included) and the call lies in ``wide_ts22_envelope`` (:func:`wide_ts22_fits`; ``ldc``
    the row pitch of ``out``, None for a dense ``out``).  Every element accumulates its k
    steps in the same order, so the twin gives the bits of ``main_wide``."""
    c = constants or host_plan_constants()
    regions = c["wide_ts22_regions"].get(arch, {}).get(op, ())
    red, width = (k, n) if op == "fwd" else (n, k)
    if not any(
        int(r_lo) <= red <= int(r_hi) and int(w_lo) <= width <= int(w_hi)
        for r_lo, r_hi, w_lo, w_hi in regions
    ):
        return False
    return wide_ts22_fits(width, sum_m, num_groups, c, ldc=ldc)


def wide_ts22_fits(
    width: int,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
    *,
    ldc: int | None = None,
) -> bool:
    """Whether a forward pass or data gradient with ``width`` output columns over ``sum_m``
    rows in ``num_groups`` groups lies in ``wide_ts22_envelope``: its ``groups`` range holds
    ``num_groups``, its ``rows_per_group`` range holds ``sum_m // num_groups``, the output
    has at most ``max_out_elems`` elements (``sum_m`` times ``width``) and, with
    ``one_launch``, the call launches in one piece: :func:`row_chunked` does not hold for
    ``sum_m`` and the row pitch ``ldc`` of ``out`` (``width`` when ``ldc`` is None, a dense
    ``out``), so a row-padded ``out`` whose span passes ``int32_elems`` keeps the stage
    it takes without the rule."""
    c = constants or host_plan_constants()
    env = c["wide_ts22_envelope"]
    g_lo, g_hi = (int(v) for v in env["groups"])
    rows_lo, rows_hi = (int(v) for v in env["rows_per_group"])
    pitch = width if ldc is None else int(ldc)
    return (
        g_lo <= num_groups <= g_hi
        and rows_lo <= sum_m // max(num_groups, 1) <= rows_hi
        and sum_m * width <= int(env["max_out_elems"])
        and not (env["one_launch"] and row_chunked(sum_m, pitch, c))
    )


def wide_ts22_box(
    op: str,
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether a forward pass or data gradient lies in the boxes of ``wide_ts22_boxes`` for
    ``arch`` and ``op``: a box of its ``take`` list holds the call and no box of its
    ``skip`` list does.  A box gives ``[min, max]`` ranges, both ends included, of some
    of: the ``reduction`` (``k`` of ``fwd``, the forward ``K``; ``n`` of ``dgrad``, the
    dgrad ``N``, ``w.shape[1]``), the output ``width`` (``n`` of ``fwd``, ``k`` of
    ``dgrad``), the ``groups`` (``num_groups``) and the ``rows_per_group``
    (``sum_m // num_groups``); a field the box leaves out holds any value.  Such a call
    takes the 2 / 2 head / tail twin of its wide tile (``main_wide_ts22``) at any row
    stride of ``out``, in row chunks too: ``wide_ts22_envelope`` does not apply
    (:func:`wide_ts22` holds the rectangles and the envelope).  The twin gives the bits
    of ``main_wide``."""
    c = constants or host_plan_constants()
    rule = c["wide_ts22_boxes"].get(arch, {}).get(op)
    if not rule:
        return False
    red, width = (k, n) if op == "fwd" else (n, k)
    value = {
        "reduction": red,
        "width": width,
        "groups": num_groups,
        "rows_per_group": sum_m // max(num_groups, 1),
    }

    def holds(box: dict[str, Any]) -> bool:
        return all(int(lo) <= value[f] <= int(hi) for f, (lo, hi) in box.items())

    return any(holds(box) for box in rule["take"]) and not any(
        holds(box) for box in rule.get("skip", ())
    )


def wgrad_k256_tail(
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether the weight gradient's half-release 512-wide k tile takes its twin that
    runs the tiles left after its full waves as 256-column half tiles
    (``main_halves_k256t``).

    ``k`` is the weight-gradient ``K``: the columns of ``dW[e]`` and of ``x``
    (``x.shape[1]``), the dimension the k tile cuts.  ``N``, the rows of ``dW[e]``
    (the columns of ``g``), does not enter the choice, and the reduction runs over
    the ``sum_m`` routed rows.  The twin serves the short outputs of the down
    projection, ``K <= k256_tail_max_k``, when the groups average at least
    ``k256_tail_min_rows`` rows (``sum_m // num_groups``), on the architectures of
    ``k256_tail_archs``; a longer ``K`` (the gate/up projection) or fewer rows per
    group (more groups) keeps ``main_halves``."""
    c = constants or host_plan_constants()
    return (
        arch in c["k256_tail_archs"]
        and k <= int(c["k256_tail_max_k"])
        and sum_m // max(num_groups, 1) >= int(c["k256_tail_min_rows"])
    )


def split_all_tail(
    arch: str, constants: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The cost model of the split-all launch on ``arch`` (``split_all_tail_plan``, the form of
    ``tail_plan``; :func:`wgrad_split_all`), or ``tail_plan`` where it lists no model."""
    c = constants or host_plan_constants()
    return c.get("split_all_tail_plan", {}).get(arch, c["tail_plan"])


def wgrad_split_all(
    name: str,
    n: int,
    k: int,
    tile_k: int,
    stage: str,
    arch: str,
    sm_count: int,
    constants: dict[str, Any] | None = None,
    *,
    sum_m: int,
    num_groups: int,
) -> bool:
    """Whether a weight gradient of route ``name`` launches on every SM pair, every tile split, in the
    whole-line f32 build (``LINEF_STAGE``, ``main_linef``) in place of ``stage`` (module docstring,
    program choice).

    It does on the architectures of ``split_all_archs`` on a device of an SM count that
    ``split_all_sm_counts`` lists for the architecture (the launch was timed on 212-SM VR200 GPUs; a
    device of another SM count keeps its plan) for one group (``num_groups`` 1: the launch
    was timed on one group; more groups keep their plan) of at least ``split_all_min_rows`` and at most
    ``split_all_max_rows`` rows for the architecture (``sum_m``: the launch was timed slower than
    ``main`` below the first and above the second; a call of fewer or more rows keeps its plan), the
    256-wide k tile and ``main`` when the
    call has fewer tiles than the device has SM pairs (``N / block_n * K / tile_k`` below
    ``sm_count // cta_group``: the persistent grid would hold one pair per tile), the cost model of
    that launch (:func:`wgrad_tail_plan` with :func:`split_all_tail`, every tile in the tail of a grid
    of every SM pair) cuts each tile into more than one unit, and the route serves ``main_linef`` on
    ``arch``.  :func:`plan_wgrad` with ``split_all`` and that model plans the launch.  Its kernels write
    C only into an ``out`` whose base and row pitch are ``ACC_ALIGN``-byte aligned (``_out_aligned``; the
    one group's expert pitch is never read); the preparation binds a contiguous scratch for a less
    aligned ``out`` (an overwrite's ``copy_from``, the composed accumulate's), with the same plan."""
    c = constants or host_plan_constants()
    counts = c.get("split_all_sm_counts", {}).get(arch, ())
    max_rows = c.get("split_all_max_rows", {}).get(arch)
    min_rows = c.get("split_all_min_rows", {}).get(arch, 0)
    if (
        num_groups != 1
        or tile_k != 256
        or stage != "main"
        or arch not in c.get("split_all_archs", ())
        or int(sm_count) not in {int(v) for v in counts}
        or max_rows is None
        or int(sum_m) > int(max_rows)
        or int(sum_m) < int(min_rows)
        or not int(c["wgrad_tail_split"])
    ):
        return False
    block_n, cta_group = int(c["block_n"]), int(c["cta_group"])
    tiles = num_groups * (n // block_n) * (k // tile_k)
    pairs = int(sm_count) // cta_group
    if not 0 < tiles < pairs:
        return False
    tail = split_all_tail(arch, c)
    splits = wgrad_tail_plan(
        tiles,
        pairs,
        sum_m,
        num_groups,
        tile_k,
        block_k=int(c["block_k"]),
        cluster_m=int(c["cluster_m"]),
        max_splits=int(tail["max_splits"]),
        sm_clock_ghz=float(tail["sm_clock_ghz"]),
        dram_tbps=float(tail["dram_tbps"]),
        launch_us=float(tail["launch_us"]),
        cycles_per_step=tail["cycles_per_step"],
    )
    return splits > 1 and stage_served(name, LINEF_STAGE, arch)


def select_row_stage(
    name: str,
    op: str,
    n: int,
    k: int,
    arch: str,
    constants: Optional[dict[str, Any]] = None,
    *,
    sum_m: int,
    num_groups: int,
    ldc: int | None = None,
) -> tuple[str, int]:
    """``(stage, tile_n)`` of route ``name`` for ``fwd`` / ``dgrad``: ``main_wide`` with the wide
    tile (``fwd_dgrad_tile_n``) where the route serves it on ``arch``, else ``main`` with
    ``block_n``; in place of ``main_wide``, first ``main_wide_ts22`` where ``wide_ts22``
    holds (``ldc``: the row pitch of ``out``, None for a dense ``out``) or
    ``wide_ts22_box`` holds, and the route serves it on ``arch``; else a data
    gradient takes ``main_wide_ef``
    where ``dgrad_evict_first`` holds, and a forward pass where ``fwd_lwh_ef`` or
    ``fwd_evict_first`` holds, when the route serves that stage on ``arch``; else
    ``main_wide_ts33`` where ``dgrad_wide_ts33`` (a data gradient) or ``fwd_wide_ts33``
    (a forward pass) holds and the route serves it on ``arch``.  A call in a band of
    ``wide_main_bands`` for the wide stage so chosen (``wide_main_band``, ``ldc`` as
    above) takes ``main`` with ``block_n``, and so does a call whose wide stage's floor
    (``wide_min_reduction``) passes the reduction.  Where
    ``staged_main`` holds, ``main_stg`` takes the place of ``main``; else where
    ``swapped_tails`` holds, ``main_sw`` does.  A call whose wide stage is chosen, outside
    the bands of ``wide_main_bands``, takes ``main_sw`` with ``block_n`` where
    ``swapped_tails`` holds for it and that stage."""
    c = constants or host_plan_constants()
    main = "main"
    if staged_main(name, op, n, k, arch, sum_m, c, ldc=ldc):
        main = "main_stg"
    elif swapped_tails(name, op, n, k, arch, sum_m, num_groups, c, ldc=ldc):
        main = "main_sw"
    tile_n = fwd_dgrad_tile_n(op, n, k, arch, c)
    if tile_n != int(c["block_n"]) and stage_served(name, "main_wide", arch):
        stage = "main_wide"
        if (
            wide_ts22(op, n, k, arch, sum_m, num_groups, c, ldc=ldc)
            or wide_ts22_box(op, n, k, arch, sum_m, num_groups, c)
        ) and stage_served(name, "main_wide_ts22", arch):
            stage = "main_wide_ts22"
        elif (
            (op == "dgrad" and dgrad_evict_first(k, arch, sum_m, num_groups, c, n=n))
            or (op == "fwd" and (fwd_lwh_ef(k, arch, c) or fwd_evict_first(k, arch, c)))
        ) and stage_served(name, "main_wide_ef", arch):
            stage = "main_wide_ef"
        elif (
            (op == "dgrad" and dgrad_wide_ts33(k, arch, sum_m, num_groups, c, n=n))
            or (op == "fwd" and fwd_wide_ts33(k, arch, sum_m, num_groups, c))
        ) and stage_served(name, "main_wide_ts33", arch):
            stage = "main_wide_ts33"
        if wide_main_band(op, n, k, arch, sum_m, num_groups, c, stage=stage, ldc=ldc):
            return main, int(c["block_n"])
        if swapped_tails(
            name, op, n, k, arch, sum_m, num_groups, c, ldc=ldc, stage=stage
        ):
            return "main_sw", int(c["block_n"])
        if wide_takes_reduction(op, n, k, arch, stage, c):
            return stage, tile_n
    return main, int(c["block_n"])


def wide_takes_reduction(
    op: str,
    n: int,
    k: int,
    arch: str,
    stage: str,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether the wide-tile program of ``stage`` takes the reduction of ``op`` on ``arch``.

    A wide program issues its first head steps and last tail steps of 64 around the
    release of the accumulator's halves and requires at least that many k steps: the
    reduction (the forward ``K``, the data gradient's ``N``) is at least the
    architecture's ``wide_min_reduction`` of the stage.  A shorter reduction takes the
    256-column tile (``main``)."""
    c = constants or host_plan_constants()
    floor = c["wide_min_reduction"].get(arch, {}).get(stage)
    reduction = k if op == "fwd" else n
    return floor is None or reduction >= int(floor)


def rows64_stage(
    name: str,
    op: str,
    n: int,
    k: int,
    arch: str,
    stage: str,
    tile_n: int,
    constants: dict[str, Any] | None = None,
) -> tuple[str, int] | None:
    """``(stage, tile_n)`` of the 64-bit row twin that launches a wide ``fwd`` / ``dgrad`` of route
    ``name`` (its output span passes ``int32_elems``, :func:`row_chunked`) in one launch, in place of
    ``stage`` with ``tile_n`` (:func:`select_row_stage`) in row chunks; None when the call keeps its row
    chunks (module docstring, wide outputs).  Where a band of ``rows64_main_bands`` for ``arch`` and
    ``op`` holds the reduction (``k`` of ``fwd``, ``n`` of ``dgrad``; both ends included), the call
    takes ``main`` with ``block_n`` first.  The twin is ``rows64_stages[arch][stage]`` where the route
    serves it on ``arch``, ``main``'s for a reduction of at most ``rows64_main_max_reduction`` alone."""
    c = constants or host_plan_constants()
    reduction = k if op == "fwd" else n
    band = c["rows64_main_bands"].get(arch, {}).get(op)
    if band is not None and int(band[0]) <= reduction <= int(band[1]):
        stage, tile_n = "main", int(c["block_n"])
    twin = c["rows64_stages"].get(arch, {}).get(stage)
    if twin is None or not stage_served(name, twin, arch):
        return None
    if stage == "main" and reduction > int(c["rows64_main_max_reduction"]):
        return None
    return twin, tile_n


def main_r64_band(
    op: str,
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether a forward pass or data gradient lies in a band of ``main_r64_bands`` for ``arch``
    and ``op``, so that a call whose output span fits ``int32_elems`` launches ``main_r64`` (the
    64-bit row twin of ``main``, which stages its stores through shared memory and writes them in
    coalesced 16-byte lines) with the 256-column tile in place of the stage it selects (module
    docstring, wide outputs).

    The reduction is ``k`` for ``fwd`` (the forward ``K``) and ``n`` for ``dgrad`` (the dgrad
    ``N``, ``w.shape[1]``).  A band holds a call whose reduction lies from its ``min_reduction``
    to its ``max_reduction``, with at least ``min_rows`` rows (``sum_m``) and groups that average
    at least ``min_rows_per_group`` rows (``sum_m // num_groups``), every end included.  Every
    element accumulates its k steps in the same order in ``main_r64``, ``main`` and the wide tiles,
    so the band changes no output bit."""
    c = constants or host_plan_constants()
    reduction = k if op == "fwd" else n
    rows = sum_m // max(num_groups, 1)
    return any(
        int(band["min_reduction"]) <= reduction <= int(band["max_reduction"])
        and sum_m >= int(band["min_rows"])
        and rows >= int(band["min_rows_per_group"])
        for band in c["main_r64_bands"].get(arch, {}).get(op, ())
    )


def wide_posted_stage(
    name: str,
    op: str,
    n: int,
    k: int,
    arch: str,
    stage: str,
    constants: dict[str, Any] | None = None,
    *,
    sum_m: int | None = None,
    num_groups: int | None = None,
) -> str:
    """The stage a ``fwd`` / ``dgrad`` of route ``name`` binds in place of ``stage`` (module
    docstring, posted wide builds): ``wide_posted_stages[arch][stage]``, the posted twin of the wide
    stage, where the reduction (``k`` of ``fwd``, ``n`` of ``dgrad``) is at least
    ``wide_posted_min_reduction`` and the route serves the twin on ``arch``; else ``stage``.  With
    ``sum_m`` and ``num_groups`` given, a call that a box of ``wide_posted_skip_boxes`` holds
    (:func:`wide_posted_skip`) keeps ``stage`` too.  The twin gives the bits of ``stage``."""
    c = constants or host_plan_constants()
    twin = c["wide_posted_stages"].get(arch, {}).get(stage)
    reduction = k if op == "fwd" else n
    if twin is None or reduction < int(c["wide_posted_min_reduction"]):
        return stage
    if (
        sum_m is not None
        and num_groups is not None
        and wide_posted_skip(op, n, k, arch, sum_m, num_groups, c)
    ):
        return stage
    return twin if stage_served(name, twin, arch) else stage


def y16_stage(name: str, stage: str, arch: str) -> str | None:
    """The 16-byte output twin of ``stage`` that route ``name`` serves on ``arch`` (the stage of
    the stage's name with ``Y16_SUFFIX``), else None (module docstring, output alignment).  The
    twin gives the bits and the plan of ``stage`` and needs ``out`` ``Y16_ALIGN``-byte aligned."""
    twin = stage + Y16_SUFFIX
    return twin if stage_served(name, twin, arch) else None


def wide_posted_skip(
    op: str,
    n: int,
    k: int,
    arch: str,
    sum_m: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
) -> bool:
    """Whether a forward pass or data gradient lies in a box of ``wide_posted_skip_boxes`` for
    ``arch`` and ``op``, so that it keeps its wide stage in place of the posted twin
    (:func:`wide_posted_stage`).  A box gives ``[min, max]`` ranges, both ends included, of some
    of: the ``reduction`` (``k`` of ``fwd``, the forward ``K``; ``n`` of ``dgrad``, the dgrad
    ``N``), the output ``width`` (``n`` of ``fwd``, ``k`` of ``dgrad``), the ``groups``
    (``num_groups``) and the ``rows_per_group`` (``sum_m // num_groups``); a field the box leaves
    out holds any value.  The stage and its twin give the same bits and the same plan."""
    c = constants or host_plan_constants()
    boxes = c["wide_posted_skip_boxes"].get(arch, {}).get(op, ())
    red, width = (k, n) if op == "fwd" else (n, k)
    value = {
        "reduction": red,
        "width": width,
        "groups": num_groups,
        "rows_per_group": sum_m // max(num_groups, 1),
    }
    return any(
        all(int(lo) <= value[f] <= int(hi) for f, (lo, hi) in box.items())
        for box in boxes
    )


def wgrad_unordered_tail(
    tile_k: int,
    arch: str,
    constants: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether the host plans the weight gradient as a one-launch split tail added in place with
    unordered reductions: the 512-wide k tile on the architectures of ``unordered_tail_archs``.
    The list is empty: the registry holds no such build (module docstring).  An architecture listed
    there makes its split-tail launches order-varying (they alert under torch's deterministic mode);
    it must not also be listed in ``ordered_tail_archs``."""
    c = constants or host_plan_constants()
    return tile_k == 512 and arch in c["unordered_tail_archs"]


def wgrad_ordered_tail(
    tile_k: int,
    arch: str,
    constants: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether the weight gradient binds the builds that finish their split tail in the same launch in
    a fixed order (the ordered one-launch tail): the 512-wide k tile on the architectures of
    ``ordered_tail_archs``, which lists every architecture of the k512 routes.  A weight gradient
    that takes neither this nor :func:`wgrad_unordered_tail` binds the deterministic programs, whose
    split tail the two-launch ``tail_reduce`` stage sums; the registry has those for the 256-wide k
    tile only (module docstring)."""
    c = constants or host_plan_constants()
    return tile_k == 512 and arch in c.get("ordered_tail_archs", ())


def select_wgrad_stage(
    name: str,
    k: int,
    tile_k: int,
    arch: str,
    constants: Optional[dict[str, Any]] = None,
    *,
    sum_m: int,
    num_groups: int,
    n: int,
) -> tuple[str, bool]:
    """``(main stage, wave)`` of weight-gradient route ``name`` (module docstring, program choice).

    ``k`` is the weight-gradient ``K``, the columns of ``dW[e]`` and of ``x``; ``n`` is ``N``, the
    rows of ``dW[e]`` (the columns of ``g``); ``sum_m`` and ``num_groups`` are the routed rows and
    the groups they are split over.  A call of the small-M class launches without wave synchronisation
    where :func:`wgrad_small_m_wave_free` holds."""
    c = constants or host_plan_constants()
    wave = (
        k >= int(c["wave_sync_min_k"])
        and arch in c["wave_sync_archs"][tile_k]
        and not wgrad_small_m_wave_free(n, k, tile_k, arch, sum_m, num_groups, c)
        and stage_served(name, "main_wave", arch)
    )
    stage = "main_wave" if wave else "main"
    if tile_k == 512 and arch in c["k512_release_archs"]:
        halves = f"{stage}_halves"
        if stage_served(name, halves, arch):
            stage = halves
    if (
        stage == "main_halves"
        and wgrad_k256_tail(k, arch, sum_m, num_groups, c)
        and stage_served(name, "main_halves_k256t", arch)
    ):
        stage = "main_halves_k256t"
    return stage, wave


# Per rule list of the host plan constants (its key, whether its rules are read by their ``"stage"`` and the key a
# rule must hold true to be indexed, if any): the list the index was built from, held, so that an identity match is
# the same list (a caller that changes the rules replaces the list), and the index (:func:`_rule_bucket`).
_rule_indexes: dict[tuple[str, bool, str | None], tuple[Any, dict[Any, list[Any]]]] = {}


def _rule_bucket(
    c: dict[str, Any],
    key: str,
    staged: bool,
    arch: str,
    sm_count: int,
    stage: str | None,
    output: str,
    only: str | None = None,
) -> Any:
    """The rules of the list ``c[key]`` that name ``arch``, the SM count ``sm_count`` (``"sm_counts"``), the output
    ``output`` (``"outputs"``) and, for a list read by stage (``staged``), the main stage ``stage`` (``"stage"``), in
    list order; with ``only``, just the rules whose ``only`` key is true.  A lookup that tests its other conditions
    on these rules alone finds the first rule of the list that a test of every rule finds: any other rule fails one
    of these tests.  The index is built once per list object and ``only`` (a rule's ``"arch"``, ``"sm_counts"``,
    ``"outputs"`` and, read by stage, ``"stage"``; with ``only``, those of the rules whose ``only`` key is true, the
    key of every rule read with ``rule.get``), so a call reads no rule that names another architecture, SM count,
    stage or output, and with ``only`` no rule whose ``only`` key is not true."""
    rules = c.get(key, ())
    held = _rule_indexes.get((key, staged, only))
    if held is None or held[0] is not rules:
        index: dict[Any, list[Any]] = {}
        for rule in rules:
            if only is not None and not rule.get(only):
                continue
            named = {
                (rule["arch"], int(sms), rule["stage"] if staged else None, name)
                for sms in rule["sm_counts"]
                for name in rule["outputs"]
            }
            for entry in named:
                index.setdefault(entry, []).append(rule)
        held = (rules, index)
        _rule_indexes[(key, staged, only)] = held
    return held[1].get((arch, int(sm_count), stage if staged else None, output), ())


def wgrad_queue_walk(
    stage: str,
    output: str,
    arch: str,
    sm_count: int,
    num_groups: int,
    constants: Optional[dict[str, Any]] = None,
    *,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
) -> bool:
    """Whether a 512-wide k tile weight gradient binds the queue walk (``QUEUE_STAGE``, or its accumulate
    stage for a fused accumulate) in place of the main stage ``stage`` the host selected
    (:func:`select_wgrad_stage`, one of ``QUEUE_SELECTED_STAGES``): some rule of ``queue_walk`` names ``arch``,
    the device's ``sm_count``, ``stage``, the ``output`` (``"bfloat16"`` / ``"float32"`` for the overwrite of
    that dtype, the bound programs of a composed accumulate and a fused BF16 accumulate included;
    ``"accumulate"`` for a fused FP32 accumulate) and a group range ``[min, max]`` that holds
    ``num_groups``, and the call meets every optional bound of that rule (``QUEUE_RULE_BOUNDS``; module
    docstring, the queue walk).

    Each optional bound is a ``[min, max]`` pair, both ends included and a None end leaving that side
    open, that constrains the call only where the rule has its key: ``"rows"`` holds ``total_rows``;
    ``"rows_per_group"`` holds the mean rows per group, compared exactly in integers
    (``min * num_groups <= total_rows <= max * num_groups``); ``"n"`` and ``"k"`` hold ``n`` and ``k``.
    A rule with such a key never matches a call that leaves the argument it reads as None
    (``total_rows`` for ``"rows"`` and ``"rows_per_group"``, ``n`` for ``"n"``, ``k`` for ``"k"``).
    The host passes ``total_rows = sum_m``, the rows of ``g`` and ``x`` (for an ``m_indptr`` row table
    every row of the operands, not the rows of the slice: module docstring, row tables), and ``n`` and
    ``k``, the columns of ``g`` and of ``x`` (``dW[e]`` is ``N x K``).
    The caller also needs the route to serve the queue stage on ``arch``."""
    return (
        wgrad_queue_rule(
            stage,
            output,
            arch,
            sm_count,
            num_groups,
            constants,
            total_rows=total_rows,
            n=n,
            k=k,
        )
        is not None
    )


def wgrad_queue_rule(
    stage: str,
    output: str,
    arch: str,
    sm_count: int,
    num_groups: int,
    constants: dict[str, Any] | None = None,
    *,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
) -> dict[str, Any] | None:
    """The first rule of ``queue_walk`` that names the call (:func:`wgrad_queue_walk`, the same arguments
    and the same test), or None where none does.  The host reads its ``QUEUE_RULE_RASTER`` key: a rule
    with it sets the tile order of the launches it binds (``plan["raster_rows"]``)."""
    c = constants or host_plan_constants()
    if stage not in QUEUE_SELECTED_STAGES:
        return None
    # The rules that name arch, sm_count, stage and output (_rule_bucket), in list order.
    for rule in _rule_bucket(c, "queue_walk", True, arch, sm_count, stage, output):
        low, high = (int(v) for v in rule["groups"])
        if low <= int(num_groups) <= high and _queue_bounds_hold(
            rule, int(num_groups), total_rows, n, k
        ):
            return rule
    return None


def _queue_bounds_hold(
    rule: dict[str, Any],
    num_groups: int,
    total_rows: int | None,
    n: int | None,
    k: int | None,
) -> bool:
    """Whether a call meets every optional bound ``rule`` has (:func:`wgrad_queue_walk`): the value each
    bound reads lies in its ``[min, max]``, each end scaled by ``num_groups`` for ``"rows_per_group"``
    and a None end not checked; a bound whose value is None fails."""
    values = {
        "rows": (total_rows, 1),
        "rows_per_group": (total_rows, num_groups),
        "n": (n, 1),
        "k": (k, 1),
    }
    for key in QUEUE_RULE_BOUNDS:
        if key not in rule:
            continue
        value, scale = values[key]
        if value is None:
            return False
        low, high = rule[key]
        if low is not None and int(value) < int(low) * scale:
            return False
        if high is not None and int(value) > int(high) * scale:
            return False
    return True


def wgrad_k512_rule(
    arch: str,
    sm_count: int | None,
    num_groups: int,
    output: str | None,
    constants: dict[str, Any] | None = None,
    *,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
    align: int | None = None,
) -> dict[str, Any] | None:
    """The first rule of ``k512_tile_rules`` that names a weight-gradient call, or None where none does
    (module docstring, program choice): the rule names ``arch``, the device's ``sm_count``, the ``output``
    (``"bfloat16"`` / ``"float32"`` for an overwrite of that dtype, ``"accumulate"`` for any call with
    ``accumulate=True``) and a group range ``[min, max]`` that holds ``num_groups``, and the call meets every
    optional bound of the rule (``QUEUE_RULE_BOUNDS``, read as for a ``queue_walk`` rule: ``"rows"`` on
    ``total_rows``, ``"rows_per_group"`` on ``total_rows / num_groups`` compared exactly, ``"n"`` and ``"k"``
    on ``N`` and ``K`` of ``dW[e]``) and its optional storage class: a rule with an ``"align"`` key names
    only a call whose ``align`` (the storage class of ``out``, :func:`_storage_class`) is that value.  A
    call that leaves ``sm_count`` or ``output`` as None matches no rule, and a bound or storage class whose
    value is None fails."""
    c = constants or host_plan_constants()
    if sm_count is None or output is None:
        return None
    # The rules that name arch, sm_count and output (_rule_bucket), in list order.
    for rule in _rule_bucket(c, "k512_tile_rules", False, arch, sm_count, None, output):
        low, high = (int(v) for v in rule["groups"])
        if (
            low <= int(num_groups) <= high
            and _queue_bounds_hold(rule, int(num_groups), total_rows, n, k)
            and _storage_class_holds(rule, align)
        ):
            return rule
    return None


def _storage_class_holds(rule: dict[str, Any], align: int | None) -> bool:
    """Whether a call whose ``out`` has the storage class ``align`` (:func:`_storage_class`) meets the
    optional ``"align"`` key of a ``k512_tile_rules`` ``rule``: no such key, or ``align`` equal to it (a
    None ``align`` fails)."""
    if "align" not in rule:
        return True
    return align is not None and int(align) == int(rule["align"])


def wgrad_composed_rule(
    stage: str,
    output: str | None,
    arch: str,
    sm_count: int | None,
    num_groups: int | None,
    constants: dict[str, Any] | None = None,
    *,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
) -> dict[str, Any] | None:
    """The first rule of ``composed_accumulate_rules`` that names an accumulating weight gradient, or None
    where none does (module docstring, accumulate mode): the rule names ``arch``, the device's
    ``sm_count``, the ``output`` (``"bfloat16"`` / ``"float32"``, the dtype of ``out``) and a group range
    ``[min, max]`` that holds ``num_groups`` (a None ``max`` leaves it open above); a rule with a ``"stage"``
    key also names the main stage
    ``stage`` the host selected (before the queue walk), and one without it names every stage; and the
    call meets every optional bound of the rule (``QUEUE_RULE_BOUNDS``, read as for a ``queue_walk`` rule:
    ``"rows"`` on ``total_rows``, ``"rows_per_group"`` on ``total_rows / num_groups`` compared exactly,
    ``"n"`` and ``"k"`` on ``N`` and ``K`` of ``dW[e]``).  A call that leaves ``output``, ``sm_count`` or
    ``num_groups`` as None matches no rule, and a bound whose value is None fails."""
    c = constants or host_plan_constants()
    if output is None or sm_count is None or num_groups is None:
        return None
    # The rules that name arch, sm_count and output (_rule_bucket), in list order; a rule's "stage" is tested here.
    bucket = _rule_bucket(
        c, "composed_accumulate_rules", False, arch, sm_count, None, output
    )
    for rule in bucket:
        low, high = rule["groups"]
        if (
            rule.get("stage", stage) == stage
            and int(low) <= int(num_groups)
            and (high is None or int(num_groups) <= int(high))
            and _queue_bounds_hold(rule, int(num_groups), total_rows, n, k)
        ):
            return rule
    return None


def wgrad_det_copy_rule(
    stage: str,
    output: str | None,
    arch: str,
    sm_count: int | None,
    num_groups: int | None,
    constants: dict[str, Any] | None = None,
    *,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
) -> dict[str, Any] | None:
    """The first rule of ``det_copy_accumulate_rules`` that names an accumulating weight gradient, or None
    where none does (module docstring, accumulate mode): the rule names ``arch``, the device's ``sm_count``,
    the ``output`` (``"bfloat16"`` / ``"float32"``, the dtype of ``out``), the main stage ``stage`` the host
    selected (before the queue walk) and a group range ``[min, max]`` that holds ``num_groups`` (a None
    ``max`` leaves it open above), and the call meets every optional bound of the rule
    (``QUEUE_RULE_BOUNDS``, read as for a ``queue_walk`` rule).  A call that leaves ``output``, ``sm_count``
    or ``num_groups`` as None matches no rule, and a bound whose value is None fails."""
    c = constants or host_plan_constants()
    if output is None or sm_count is None or num_groups is None:
        return None
    # The rules that name arch, sm_count, stage and output (_rule_bucket), in list order.
    bucket = _rule_bucket(
        c, "det_copy_accumulate_rules", True, arch, sm_count, stage, output
    )
    for rule in bucket:
        low, high = rule["groups"]
        if (
            int(low) <= int(num_groups)
            and (high is None or int(num_groups) <= int(high))
            and _queue_bounds_hold(rule, int(num_groups), total_rows, n, k)
        ):
            return rule
    return None


def _bf16_det_copy_rule(
    stage: str,
    output: str | None,
    arch: str,
    sm_count: int | None,
    num_groups: int | None,
    constants: dict[str, Any] | None = None,
    *,
    total_rows: int | None = None,
) -> dict[str, Any] | None:
    c = constants or host_plan_constants()
    if (
        not c.get("det_copy_accumulate_rules")
        or output != "bfloat16"
        or stage not in ("main_halves", "main_wave_halves")
        or sm_count is None
        or num_groups is None
        or total_rows is None
        or arch not in ("sm_100a", "sm_103a")
    ):
        return None
    thresh = int(c["k512_min_rows_per_group"].get(arch, 0))
    if total_rows < thresh * int(num_groups) and (
        (arch == "sm_103a" and int(num_groups) >= 32 and total_rows >= 512 * int(num_groups))
        or (
            arch == "sm_100a"
            and (
                (int(num_groups) >= 32 and total_rows >= 1024 * int(num_groups))
                or (int(num_groups) >= 16 and total_rows >= 2048 * int(num_groups))
            )
        )
    ):
        return {
            "arch": arch,
            "sm_counts": [int(sm_count)],
            "stage": stage,
            "outputs": ["bfloat16"],
            "groups": [1, None],
        }
    return None


def wgrad_det_copy_stage(stage: str, rule: dict[str, Any]) -> str:
    """The stage of the deterministic copy that a ``det_copy_accumulate_rules`` ``rule`` binds for the
    selected main stage ``stage`` (module docstring, accumulate mode): the queue walk's copy
    (``QUEUE_STAGE + ACC_SUFFIX + DET_COPY_SUFFIX``) where the rule's ``"queue"`` key is true, else the
    stage's (``stage + ACC_SUFFIX + DET_COPY_SUFFIX``)."""
    copied = QUEUE_STAGE if rule.get("queue") else stage
    return copied + ACC_SUFFIX + DET_COPY_SUFFIX


def _out_class(out: torch.Tensor) -> int | None:
    """The storage class of an overwrite's ``out`` (``OVERWRITE_CLASSES``): ``ACC_ALIGN`` where its base and
    pitches are ``ACC_ALIGN``-byte aligned (``_out_aligned``), else ``F32_OUT_ALIGN`` where they are
    ``F32_OUT_ALIGN``-byte aligned, else None (no ``det_copy_overwrite_rules`` rule names the call)."""
    for align in OVERWRITE_CLASSES:
        if _out_aligned(out, align):
            return align
    return None


def wgrad_det_copy_overwrite_rule(
    stage: str,
    output: str | None,
    arch: str,
    sm_count: int | None,
    num_groups: int | None,
    align: int | None,
    constants: dict[str, Any] | None = None,
    *,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
    composed: bool = False,
) -> dict[str, Any] | None:
    """The first rule of ``det_copy_overwrite_rules`` that names an overwriting weight gradient, or None where
    none does (module docstring, overwrite copies): the rule names ``arch``, the device's ``sm_count``, the
    ``output`` (``"bfloat16"`` / ``"float32"``, the dtype of ``out``), the main stage ``stage`` the host
    selected (before the queue walk and the off-32 stage), a group range ``[min, max]`` that holds
    ``num_groups`` (a None ``max`` leaves it open above) and the storage class ``align`` of ``out``
    (``"align"``, :func:`_out_class`), and the call meets every optional bound of the rule
    (``QUEUE_RULE_BOUNDS``, read as for a ``queue_walk`` rule).  For the overwrite of a composed accumulate
    (``composed``; ``align`` is then the class of its scratch) only the rules with a true
    ``OVERWRITE_RULE_COMPOSED`` key are read.  A call that leaves ``output``, ``sm_count``, ``num_groups`` or
    ``align`` as None matches no rule, and a bound whose value is None fails."""
    c = constants or host_plan_constants()
    if output is None or sm_count is None or num_groups is None or align is None:
        return None
    # The rules that name arch, sm_count, stage and output (_rule_bucket), in list order; for the overwrite of a
    # composed accumulate only those with a true OVERWRITE_RULE_COMPOSED key, so no other rule is read.
    bucket = _rule_bucket(
        c,
        "det_copy_overwrite_rules",
        True,
        arch,
        sm_count,
        stage,
        output,
        OVERWRITE_RULE_COMPOSED if composed else None,
    )
    for rule in bucket:
        low, high = rule["groups"]
        if (
            int(rule["align"]) == int(align)
            and int(low) <= int(num_groups)
            and (high is None or int(num_groups) <= int(high))
            and _queue_bounds_hold(rule, int(num_groups), total_rows, n, k)
        ):
            return rule
    return None


# The ``det_copy_overwrite_rules`` list that :func:`_composed_overwrite_named` read last, and its index: per
# (arch, SM count, output), the group range and the ``"rows"``, ``"n"`` and ``"k"`` bounds of each rule with a
# true ``OVERWRITE_RULE_COMPOSED`` key.  The list is held, so an identity match is the same list (a caller that
# changes the rules replaces it).
_composed_overwrite_index: list[Any] = [None, {}]


def _index_bound(bound: Any) -> tuple[float, float]:
    """A rule's ``[min, max]`` as numbers for :func:`_composed_overwrite_named`: a None end is unbounded."""
    low, high = bound
    return (
        -math.inf if low is None else int(low),
        math.inf if high is None else int(high),
    )


def _composed_overwrite_named(
    c: dict[str, Any],
    arch: str,
    sm_count: int | None,
    output: str | None,
    num_groups: int,
    total_rows: int,
    n: int,
    k: int,
) -> bool:
    """Whether a ``det_copy_overwrite_rules`` rule with a true ``OVERWRITE_RULE_COMPOSED`` key names ``arch``,
    ``sm_count`` and ``output``, its group range holds ``num_groups`` and its ``"rows"``, ``"n"`` and ``"k"``
    bounds hold ``total_rows``, ``n`` and ``k`` (an absent bound or a None end is not checked): only then can the
    overwrite of a composed accumulate bind a copy (the full match is :func:`wgrad_det_copy_overwrite_rule`'s),
    so any other composed accumulate reads no rule (module docstring, overwrite copies).  The ranges are read
    from an index built once per rule list."""
    rules = c.get("det_copy_overwrite_rules", ())
    held, index = _composed_overwrite_index
    if held is not rules:
        index = {}
        for rule in rules:
            if not rule.get(OVERWRITE_RULE_COMPOSED):
                continue
            bounds = tuple(
                _index_bound(rule.get(key, (None, None)))
                for key in ("groups", "rows", "n", "k")
            )
            for sms in rule["sm_counts"]:
                for name in rule["outputs"]:
                    index.setdefault((rule["arch"], int(sms), name), []).append(bounds)
        _composed_overwrite_index[:] = [rules, index]
    for groups, rows, n_bound, k_bound in index.get((arch, sm_count, output), ()):
        if (
            groups[0] <= num_groups <= groups[1]
            and rows[0] <= total_rows <= rows[1]
            and n_bound[0] <= n <= n_bound[1]
            and k_bound[0] <= k <= k_bound[1]
        ):
            return True
    return False


def wgrad_det_copy_overwrite_stage(rule: dict[str, Any]) -> str:
    """The stage of the deterministic copy that a ``det_copy_overwrite_rules`` ``rule`` binds: the
    deterministic package's stage of the call (``rule["copy"]``: the selected stage, the queue walk or the
    off-32 stage) with ``DET_COPY_SUFFIX``."""
    return str(rule["copy"]) + DET_COPY_SUFFIX


def wgrad_det_copy_overwrite(
    name: str,
    stage: str,
    tile_k: int,
    arch: str,
    *,
    align: int | None,
    constants: dict[str, Any] | None = None,
    output: str | None = None,
    sm_count: int | None = None,
    num_groups: int | None = None,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
    composed: bool = False,
) -> dict[str, Any] | None:
    """The ``det_copy_overwrite_rules`` rule an overwriting weight gradient binds the deterministic copies by
    (module docstring, overwrite copies), or None: for the route ``name`` (the route the launch binds: its lead
    twin for an ``m_indptr`` row table, whose builds must load), the main stage ``stage`` and the k tile
    ``tile_k`` the host selected on ``arch``.  A rule when every condition holds: the 512-wide k tile and a
    stage other than ``main_halves_k256t`` (whose split tail is the 256-wide tile's); a rule names the call
    (:func:`wgrad_det_copy_overwrite_rule`, ``align`` the storage class of ``out``, or for the overwrite of
    a composed accumulate, ``composed``, the class of its scratch); ``name`` serves the copy the rule binds
    (:func:`wgrad_det_copy_overwrite_stage`) and this package's tail reduce at the 512-wide tile
    (``TAIL_REDUCE_ST``) on ``arch``, whether the plan splits the tail or not; and both libraries can load
    (:func:`acc_library_loadable`, the loader's static rule)."""
    if tile_k != 512 or stage == "main_halves_k256t":
        return None
    rule = wgrad_det_copy_overwrite_rule(
        stage,
        output,
        arch,
        sm_count,
        num_groups,
        align,
        constants,
        total_rows=total_rows,
        n=n,
        k=k,
        composed=composed,
    )
    if rule is None:
        return None
    builds = (wgrad_det_copy_overwrite_stage(rule), TAIL_REDUCE_ST)
    served = all(
        stage_served(name, build, arch) and acc_library_loadable(name, build, arch)
        for build in builds
    )
    return rule if served else None


def wgrad_det_copy(
    name: str,
    reduce_name: str,
    stage: str,
    tile_k: int,
    arch: str,
    *,
    aligned: bool = True,
    constants: dict[str, Any] | None = None,
    output: str | None = None,
    sm_count: int | None = None,
    num_groups: int | None = None,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
) -> bool:
    """Whether a weight gradient that adds into its output binds the deterministic copies (module docstring,
    accumulate mode), for the route ``name``, main stage ``stage`` and k tile ``tile_k`` the overwrite of the
    same output dtype selects on ``arch``.  ``reduce_name`` is the route whose tail reduce sums the split
    tail (the 256-wide k tile's for ``main_halves_k256t``).  Both are the routes the launch binds: their lead
    twins for an ``m_indptr`` row table, whose builds must load.

    True when every condition holds: the 512-wide k tile; a ``det_copy_accumulate_rules`` rule names the
    call (:func:`wgrad_det_copy_rule`, with the arguments :func:`wgrad_composed_rule` takes); ``name``
    serves the copy the rule binds (:func:`wgrad_det_copy_stage`) and ``reduce_name`` the copy of the tail
    reduce's accumulate build (``TAIL_REDUCE_ACC``) on ``arch``, whether the plan splits the tail or not;
    both libraries can load (:func:`acc_library_loadable`); and ``out`` is ``ACC_ALIGN``-byte aligned
    (``aligned``)."""
    if tile_k != 512 or not aligned:
        return False
    rule = wgrad_det_copy_rule(
        stage,
        output,
        arch,
        sm_count,
        num_groups,
        constants,
        total_rows=total_rows,
        n=n,
        k=k,
    )
    if rule is None:
        rule = _bf16_det_copy_rule(
            stage, output, arch, sm_count, num_groups, constants, total_rows=total_rows
        )
    if rule is None:
        return False
    builds = (
        (name, wgrad_det_copy_stage(stage, rule)),
        (reduce_name, TAIL_REDUCE_ACC),
    )
    return all(
        stage_served(route, build, arch) and acc_library_loadable(route, build, arch)
        for route, build in builds
    )


def wgrad_accumulate_mode(
    name: str,
    stage: str,
    tile_k: int,
    arch: str,
    *,
    reduce_name: str | None = None,
    aligned: bool = True,
    c4: bool = False,
    constants: Optional[dict[str, Any]] = None,
    output: str | None = None,
    sm_count: int | None = None,
    num_groups: int | None = None,
    total_rows: int | None = None,
    n: int | None = None,
    k: int | None = None,
) -> tuple[str, Optional[str]]:
    """``(plan["accumulate"], plan["accumulate_reason"])`` of a weight gradient that adds into its output,
    for the route ``name``, main stage ``stage`` and k tile ``tile_k`` the overwrite of the same output dtype
    selects on ``arch`` (module docstring, accumulate mode).  ``name`` is the route the launch binds: its
    lead twin for an ``m_indptr`` row table (module docstring, row tables), whose build must load.
    ``reduce_name``, the route the launch binds for the tail reduce of a two-launch split tail (the 256-wide
    k tile's for ``main_halves_k256t``), asks for the deterministic copies too; None leaves them out.

    ``("fused", None)`` when the call binds the deterministic copies (``reduce_name`` given and
    :func:`wgrad_det_copy` with the same arguments, checked after ``"tile_k"``: their two-launch tail adds
    the split tiles into C), or when every condition holds; else ``("composed", reason)`` with the first
    that fails:
    ``"tile_k"`` (not the 512-wide k tile), ``"tail"`` (the tile's split tail is not finished in the same
    launch, neither :func:`wgrad_ordered_tail` nor :func:`wgrad_unordered_tail`: a two-launch tail-reduce
    stage would overwrite the split tiles of C), ``"stage"`` (the route serves no ``stage + ACC_SUFFIX`` on
    ``arch``), ``"min_cuda"`` (that build's library cannot load, :func:`acc_library_loadable`),
    ``"alignment"`` (``out`` is not ``ACC_ALIGN``-byte aligned, ``aligned``) or ``"rule"`` (a
    ``composed_accumulate_rules`` rule names the call, :func:`wgrad_composed_rule` with the dtype name of
    ``out`` as ``output``, the device's ``sm_count``, ``num_groups`` and the shape keywords the host passes
    to :func:`wgrad_queue_walk`; a call that leaves ``output``, ``sm_count`` or ``num_groups`` as None
    matches no rule).  An ``out`` that is not aligned is fused where ``c4`` holds (an f32 ``out`` of
    ``ACC_C4_ALIGN``, :func:`_accumulate_c4`) and the route serves the unaligned-C build
    ``stage + ACC_SUFFIX + ACC_C4_SUFFIX`` on ``arch`` (else ``"alignment"``), whose library must load
    too (else ``"min_cuda"``)."""
    if tile_k != 512:
        return "composed", "tile_k"
    if reduce_name is not None and wgrad_det_copy(
        name,
        reduce_name,
        stage,
        tile_k,
        arch,
        aligned=aligned,
        constants=constants,
        output=output,
        sm_count=sm_count,
        num_groups=num_groups,
        total_rows=total_rows,
        n=n,
        k=k,
    ):
        return "fused", None
    if not (
        wgrad_ordered_tail(tile_k, arch, constants)
        or wgrad_unordered_tail(tile_k, arch, constants)
    ):
        return "composed", "tail"
    acc_stage = (
        stage.removesuffix("_gaddr") + ACC_SUFFIX + "_gaddr"
        if stage.endswith("_gaddr")
        else stage + ACC_SUFFIX
    )
    if not stage_served(name, acc_stage, arch):
        return "composed", "stage"
    if not acc_library_loadable(name, acc_stage, arch):
        return "composed", "min_cuda"
    if not aligned:
        c4_stage = acc_stage + ACC_C4_SUFFIX
        if not (c4 and stage_served(name, c4_stage, arch)):
            return "composed", "alignment"
        if not acc_library_loadable(name, c4_stage, arch):
            return "composed", "min_cuda"
    rule = wgrad_composed_rule(
        stage,
        output,
        arch,
        sm_count,
        num_groups,
        constants,
        total_rows=total_rows,
        n=n,
        k=k,
    )
    if rule is not None:
        return "composed", "rule"
    return "fused", None


# ---------------------------------------------------------------------------
# Prepared launches
# ---------------------------------------------------------------------------


# The CUDA state queries of the per-launch path, bound to their C entries
# (``torch.cuda.current_stream`` constructs a ``Stream`` object per call), with
# the ``torch.cuda`` forms on a torch build without them.
try:
    _current_raw_stream = torch._C._cuda_getCurrentRawStream
except AttributeError:  # pragma: no cover - older torch

    def _current_raw_stream(device_index: int) -> int:
        return torch.cuda.current_stream(device_index).cuda_stream


try:
    _current_stream_capturing = torch._C._cuda_isCurrentStreamCapturing
except AttributeError:  # pragma: no cover - older torch
    _current_stream_capturing = torch.cuda.is_current_stream_capturing
try:
    _current_device = torch._C._cuda_getDevice
except AttributeError:  # pragma: no cover - older torch
    _current_device = torch.cuda.current_device
# The version-counter bump of a tensor written in place outside torch (a fused accumulate launch).
try:
    _increment_version = torch.autograd.graph.increment_version
except AttributeError:  # pragma: no cover - older torch
    _increment_version = torch._C._increment_version

# The workspace kinds a program's argument plan may name, by argument name.
STREAM_WORKSPACES = ("sched", "wave_sync", "tail_sums", "tail_tickets")
# The weight gradient's queue-walk programs name their tile counters ``sched`` too; the host binds that
# argument to a kind of its own, ``queue_sched`` (``queue_sched_words`` u32 words resting at zero), not to the
# row programs' scheduler workspace, whose words rest at ``sched_rest``.
QUEUE_SCHED = "queue_sched"
# The stream workspace kind each host binding binds an argument name to where it is not the name itself.
BINDING_WORKSPACE_KINDS: dict[str, dict[str, str]] = {"wgrad": {"sched": QUEUE_SCHED}}
# Every stream workspace kind.
WORKSPACE_KINDS = STREAM_WORKSPACES + (QUEUE_SCHED,)
# The queue walk's stage of the 512-wide k tile routes (``wgrad_queue_walk``); its fused accumulate stage is
# this name with ``ACC_SUFFIX``.
QUEUE_STAGE = "main_halves_queue"
# The stages the queue walk may stand in for.
QUEUE_SELECTED_STAGES = ("main_halves", "main_wave_halves")
# The optional bounds a ``queue_walk`` rule may add, each a ``[min, max]`` of the call (``wgrad_queue_walk``):
# the rows ``sum_m``, the mean rows per group, and ``N`` and ``K`` of ``dW[e]``.
QUEUE_RULE_BOUNDS = ("rows", "rows_per_group", "n", "k")
# The optional key of a ``queue_walk`` rule that sets the tile order of the launches it binds (``plan["raster_rows"]``:
# 0 or 1, ``wgrad_raster_rows``'s values) instead of the order ``plan_wgrad`` picks (``wgrad_queue_rule``).
QUEUE_RULE_RASTER = "raster_rows"
# The kinds whose size is the launch's (the split tail's slots and tickets); the others have a fixed size.
SIZED_STREAM_WORKSPACES = ("tail_sums", "tail_tickets")
# The kinds with no rest state (each launch overwrites what it reads); the others rest at fixed values.
UNRESTED_STREAM_WORKSPACES = ("tail_sums",)
# The argument a lead twin takes after ``offs`` (module docstring, row tables): the first entry of an
# ``m_indptr[E + 1]`` row table, a one-element view of it.
M_BEGIN = "m_begin"
# The arguments each host binding passes to ``_bind`` (besides ``grid``): the forward pass and the data
# gradient (``_prepare_row_op``), the weight gradient's main stage and its ordered tail reduce
# (``_prepare_wgrad``).  ``_bind`` refuses any other, and passes ``m_begin`` only to a program whose
# argument plan names it (a lead twin).  A generated program's argument plan may name these, the stream
# workspaces (bound per launch), the row bases of ``ROW_BASES`` whose operand the binding passes, and
# ``GRID_ARGUMENTS`` (``bindable_arguments``).
HOST_ARGUMENTS: dict[str, frozenset[str]] = {
    "row_op": frozenset(
        (
            "A",
            "B",
            "C",
            "offs",
            M_BEGIN,
            "num_groups",
            "sum_m",
            "N",
            "K",
            "ldc",
            "c0",
            "c1",
        )
    ),
    "wgrad": frozenset(
        (
            "A",
            "B",
            "C",
            "offs",
            M_BEGIN,
            "tensormap_workspace",
            "partials",
            "tail_sums",
            "tail_tickets",
            "tail_splits",
            "raster_rows",
            "num_groups",
            "sum_m",
            "N",
            "K",
            "ldc",
            "stride_e",
            "lda",
            "ldb",
            "wave_mode",
        )
    ),
    "tail_reduce": frozenset(
        (
            "partials",
            "C",
            "offs",
            M_BEGIN,
            "num_groups",
            "N",
            "K",
            "ldc",
            "stride_e",
            "num_clusters",
            "tail_splits",
            "raster_rows",
        )
    ),
}
# Row-base buffers: a program may take the base of an operand again under this name, besides its TMA
# descriptor.  The kernel build reads rows through it only in its sm_107a override (``ROW_BASE_READ_ARCHS``),
# at the row pitches ``lda`` / ``ldb`` (the operands' row strides, which the weight-gradient binding passes):
# the host binds the operand itself when its rows are dense, else the flat span of its rows.  On another
# architecture the build never reads it, and the host binds a one-element view of the operand.  Either way: no
# copy, any row stride, safe under CUDA graph capture.  (The 256-wide k tile's ``main`` and ``main_wave``
# programs take row bases; only the ``main`` build for sm_107a reads them.)
ROW_BASES = {"A_rows": "A", "B_rows": "B"}
ROW_BASE_READ_ARCHS = ("sm_107a",)
GRID_ARGUMENTS = ("grid_x", "grid_y", "grid_z")


def host_binding(op: str, stage: str) -> str:
    """The host binding (a key of ``HOST_ARGUMENTS``) that binds ``stage`` of a route of ``op``: the tail
    reduce's for ``TAIL_REDUCE``, its accumulate build and its 512-wide build for the overwrite copies
    (``TAIL_REDUCE_ST``), else the weight gradient's or the row op's."""
    if stage in (TAIL_REDUCE, TAIL_REDUCE_ACC, TAIL_REDUCE_ST):
        return "tail_reduce"
    return "wgrad" if op == "wgrad" else "row_op"


def bindable_arguments(op: str, stage: str) -> frozenset[str]:
    """Every argument name the host can give a program bound as ``stage`` of a route of ``op``: the binding's
    arguments, the stream workspaces, the row bases of the operands it passes and the grid."""
    host = HOST_ARGUMENTS[host_binding(op, stage)]
    rows = {name for name, operand in ROW_BASES.items() if operand in host}
    return host | set(STREAM_WORKSPACES) | rows | set(GRID_ARGUMENTS)


def _row_base(t: torch.Tensor, arch: str) -> torch.Tensor:
    """The row-base argument of an operand ``t`` (two or more dimensions) for a launch on ``arch``.  Where the
    build reads rows through it (``ROW_BASE_READ_ARCHS``): ``t`` itself when its rows are dense (row stride =
    row width; a single row has any stride), else the flat span of its rows (``(rows - 1) * row stride + row
    width`` elements from ``t``'s first element), which the build addresses at the row pitch the binding passes
    with it (``lda`` / ``ldb``; the binding refuses a pitch the build cannot take, as the TMA descriptor of the
    operand does).  Elsewhere a one-element view at ``t``'s first element."""
    if arch not in ROW_BASE_READ_ARCHS:
        return t.as_strided((1,), (1,))
    if t.size(-2) <= 1 or t.stride(-2) == t.size(-1):
        return t
    return t.as_strided(((t.size(-2) - 1) * t.stride(-2) + t.size(-1),), (1,))


# Stream workspaces (module docstring): one buffer per (kind, device index,
# CUDA stream handle), created on the first launch on that stream that takes
# it (a sized kind: replaced by a larger one when a launch needs more).
_stream_workspaces: dict[tuple[str, int, int], torch.Tensor] = {}
_STREAM_WORKSPACES_LOCK = threading.Lock()


def _rest_workspace(kind: str, device: torch.device, size: int = 0) -> torch.Tensor:
    """A new ``kind`` workspace on ``device`` at its rest state (contiguous; u32 words, or fp32 for
    ``tail_sums``), set on the current stream.  ``size`` is the element count of a sized kind.
    ``tail_sums`` has no rest state: the ordered builds overwrite every slot before they read it, so
    it is allocated uninitialized (no fill, also none recorded into a CUDA graph that captures the
    launch); the registry binds no build that needs it zeroed (module docstring)."""
    c = host_plan_constants()
    if kind == "tail_sums":
        return torch.empty(int(size), dtype=torch.float32, device=device)
    if kind == "tail_tickets":
        return torch.zeros(int(size), dtype=torch.int32, device=device).view(
            torch.uint32
        )
    if kind == "sched":
        words = torch.zeros(int(c["sched_words"]), dtype=torch.int32, device=device)
        for index, value in enumerate(c["sched_rest"]):
            if value:
                # Two's-complement spelling of the u32 rest word in the int32 view,
                # written by a device fill so the set-up is legal under graph capture.
                words.narrow(0, index, 1).fill_(
                    int(value) - (1 << 32) if value >= 1 << 31 else int(value)
                )
        return words.view(torch.uint32)
    if kind == "wave_sync":
        return torch.zeros(
            int(c["wave_sync_words"]), dtype=torch.int32, device=device
        ).view(torch.uint32)
    if kind == QUEUE_SCHED:
        return torch.zeros(
            int(c["queue_sched_words"]), dtype=torch.int32, device=device
        ).view(torch.uint32)
    raise KeyError(
        f"unknown stream workspace {kind!r}; expected one of {WORKSPACE_KINDS}"
    )


def _keeps_workspaces(device_index: int) -> bool:
    """Whether a launch for device ``device_index`` on the current stream takes the kept
    stream workspaces: a capture records no buffer the host keeps, and the capture state
    is readable for the current device's stream only, so a launch for another device
    takes buffers of its own too."""
    return device_index == _current_device() and not _current_stream_capturing()


def _launch_workspace(
    kind: str, device: torch.device, device_index: int, kept: bool, size: int = 0
) -> torch.Tensor:
    """The ``kind`` workspace of a launch on the current stream of ``device`` (module docstring);
    ``kept`` is ``_keeps_workspaces(device_index)`` and ``size`` the element count a sized kind
    needs (the kept buffer may be larger; its prefix is used).  A captured launch takes its
    ``sched`` from the capture reserve when one is ready; an eager launch that takes ``sched``
    keeps the reserve filled (module docstring, capture reserve)."""
    if not kept:
        if kind == "sched":
            reserved = _capture_sched(device_index)
            if reserved is not None:
                return reserved
        return _rest_workspace(kind, device, size)
    if kind == "sched":
        _refill_capture_reserve(device, device_index)
    key = (kind, device_index, _current_raw_stream(device_index))
    buffer = _stream_workspaces.get(key)
    # An unsized kind (``size`` 0) keeps its first buffer: its size is not read per launch.
    if buffer is None or (size and buffer.numel() < size):
        with _STREAM_WORKSPACES_LOCK:
            buffer = _stream_workspaces.get(key)
            if buffer is None or (size and buffer.numel() < size):
                # A replaced buffer was last used by a launch on this stream; the caching
                # allocator hands its memory to later work of this stream only, in order.
                buffer = _stream_workspaces[key] = _rest_workspace(kind, device, size)
    return buffer


def stream_workspace(
    kind: str, device: torch.device, stream: Optional[torch.cuda.Stream] = None
) -> Optional[torch.Tensor]:
    """The ``kind`` (``"sched"`` / ``"wave_sync"`` / ``"tail_sums"`` / ``"tail_tickets"`` /
    ``"queue_sched"``) workspace kept for ``stream`` (the current stream of ``device`` by default), or ``None``
    before a launch on that stream needed one."""
    if kind not in WORKSPACE_KINDS:
        raise KeyError(
            f"unknown stream workspace {kind!r}; expected one of {WORKSPACE_KINDS}"
        )
    index = _device_index(device)
    handle = _current_raw_stream(index) if stream is None else int(stream.cuda_stream)
    return _stream_workspaces.get((kind, index, handle))


# Probed queue split (module docstring).  Per (device index, data pointer) of a kept
# scheduler workspace: the probe in flight, then the (c0, c1) it measured, or None where
# it could not run or did not see every SM and both domains.  Kept workspaces live as long
# as the process, so a data pointer never names two of them.
_queue_splits: dict[tuple[int, int], Any] = {}
_QUEUE_PROBE_ROUNDS = 5
_QUEUE_PROBE_SMS = 1024  # %smid values the probe records
_QUEUE_PROBE_SOURCE = r"""
// One 32-thread CTA per SM (the launch asks for an SM's whole shared memory): lane 0
// times an add-zero atomic on a line of the 4 KB chunk at the first 8 KB boundary 128 B
// past sched (the programs' probe chunk) and on the same line of the next chunk, the
// minimum of two rounds each, and stores both under its %smid.
__global__ void __launch_bounds__(32, 1) cake_queue_probe_kernel(unsigned* sched, long long* lat) {
  extern __shared__ unsigned cell[];
  unsigned smid, s = (unsigned)__cvta_generic_to_shared(cell);
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  if (threadIdx.x != 0 || smid >= 1024) return;
  unsigned long long base = (unsigned long long)sched;
  unsigned word = (unsigned)((((base + 8319ull) & ~8191ull) - base) >> 2) + (smid / 2u) % 32u * 32u;
  long long lat_a = 0x7fffffffffffffffll, lat_b = 0x7fffffffffffffffll;
  for (int round = 0; round < 2; ++round) {
    long long t0, t1, t2;
    unsigned v;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) : : "memory");
    asm volatile("atom.global.add.u32 %0, [%1], 0;" : "=r"(v) : "l"(sched + word) : "memory");
    asm volatile("st.volatile.shared.u32 [%2], %1; mov.u64 %0, %%clock64;"
                 : "=l"(t1) : "r"(v), "r"(s) : "memory");
    asm volatile("atom.global.add.u32 %0, [%1], 0;" : "=r"(v) : "l"(sched + word + 1024) : "memory");
    asm volatile("st.volatile.shared.u32 [%2], %1; mov.u64 %0, %%clock64;"
                 : "=l"(t2) : "r"(v), "r"(s) : "memory");
    lat_a = t1 - t0 < lat_a ? t1 - t0 : lat_a;
    lat_b = t2 - t1 < lat_b ? t2 - t1 : lat_b;
  }
  lat[2 * smid] = lat_a;
  lat[2 * smid + 1] = lat_b;
}

void cake_queue_probe(tvm::ffi::TensorView sched, tvm::ffi::TensorView lat, int64_t ctas,
                      int64_t smem) {
  cudaStream_t stream = static_cast<cudaStream_t>(
      TVMFFIEnvGetStream(sched.device().device_type, sched.device().device_id));
  TVM_FFI_ICHECK(cudaFuncSetAttribute(cake_queue_probe_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(smem)) == cudaSuccess);
  cake_queue_probe_kernel<<<static_cast<unsigned>(ctas), 32, static_cast<size_t>(smem),
                            stream>>>(static_cast<unsigned*>(sched.data_ptr()),
                                      static_cast<long long*>(lat.data_ptr()));
  TVM_FFI_ICHECK(cudaGetLastError() == cudaSuccess);
}
"""
_UNPROBED = object()


@functools.cache
def _queue_probe_module(capability: tuple[int, int]) -> Optional[Any]:
    """The queue probe built for compute capability ``capability`` (``tvm_ffi.cpp.load_inline``,
    nvcc), or None when it cannot be built here."""
    try:
        import tvm_ffi.cpp

        major, minor = capability
        return tvm_ffi.cpp.load_inline(
            name=f"cake_moe_queue_probe_sm{major}{minor}",
            cuda_sources=_QUEUE_PROBE_SOURCE,
            functions=["cake_queue_probe"],
            extra_cuda_cflags=[
                f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
            ],
        )
    except Exception:  # noqa: BLE001 - no CUDA compiler here: the even split serves
        return None


@dataclass(frozen=True)
class _QueueProbe:
    """A queue probe in flight: ``counts`` (pinned host memory) holds the SM pairs nearer
    the probe chunk, the pairs nearer the next chunk and the SMs seen once ``done`` has
    completed."""

    counts: torch.Tensor
    done: torch.cuda.Event
    sms: int

    def split(self) -> Optional[tuple[int, int]]:
        near_a, near_b, seen = (int(v) for v in self.counts.tolist())
        if seen != self.sms or min(near_a, near_b) == 0:
            return None
        return near_a, near_b


def _start_queue_probe(sched: torch.Tensor, index: int) -> Optional[_QueueProbe]:
    """Enqueue the probe of the kept scheduler workspace ``sched`` of device ``index`` on
    the current stream (module docstring); None when it cannot run."""
    module = _queue_probe_module(torch.cuda.get_device_capability(index))
    sms = sm_count(sched.device)
    if module is None or sms > _QUEUE_PROBE_SMS:
        return None
    smem = int(torch.cuda.get_device_properties(index).shared_memory_per_block_optin)
    try:
        lat = torch.full(
            (_QUEUE_PROBE_ROUNDS, 2 * _QUEUE_PROBE_SMS),
            -1,
            dtype=torch.int64,
            device=sched.device,
        )
        for row in lat:
            module.cake_queue_probe(sched, row, sms, smem)
        near, far = lat[:, 0::2], lat[:, 1::2]
        seen = (near >= 0).all(0)
        # Rounds in which the next chunk was nearer, per SM pair (2i, 2i + 1: one die),
        # over its seen members; a pair takes the next chunk's queue when most did.
        votes = ((far < near) & seen).sum(0).view(-1, 2).sum(1)
        members = seen.view(-1, 2).sum(1)
        queue_1 = 2 * votes > _QUEUE_PROBE_ROUNDS * members
        counts = torch.empty(3, dtype=torch.int64, pin_memory=True)
        counts.copy_(
            torch.stack(
                (
                    ((members > 0) & ~queue_1).sum(),
                    ((members > 0) & queue_1).sum(),
                    seen.sum(),
                )
            ),
            non_blocking=True,
        )
        done = torch.cuda.Event()
        done.record()
    except Exception:  # noqa: BLE001 - the even split serves when the probe cannot run
        return None
    return _QueueProbe(counts=counts, done=done, sms=sms)


def _probed_queue_split(sched: torch.Tensor, index: int) -> Optional[tuple[int, int]]:
    """``(c0, c1)`` of a launch on the kept scheduler workspace ``sched`` of device
    ``index``: the probed pair counts once its probe has completed, else None (the even
    split).  The first call for ``sched`` enqueues its probe; none waits for it."""
    key = (index, sched.data_ptr())
    state: Any = _queue_splits.get(key, _UNPROBED)
    if state is _UNPROBED:
        with _STREAM_WORKSPACES_LOCK:
            if key not in _queue_splits:
                _queue_splits[key] = _start_queue_probe(sched, index)
        return None
    if isinstance(state, _QueueProbe):
        if not state.done.query():
            return None
        state = _queue_splits[key] = state.split()
    return state


def stream_queue_split(
    device: torch.device, stream: Optional[torch.cuda.Stream] = None
) -> Optional[tuple[int, int]]:
    """The probed ``(c0, c1)`` that launches on ``stream`` (the current stream of
    ``device`` by default) pass where ``plan["queue_split"]`` is ``"probed"``, or ``None``
    while they pass the even split: before a probed launch on that stream, while its
    probe runs, or where the probe could not run (module docstring)."""
    sched = stream_workspace("sched", device, stream)
    if sched is None:
        return None
    state = _queue_splits.get((_device_index(device), sched.data_ptr()))
    if isinstance(state, _QueueProbe):
        return state.split() if state.done.query() else None
    return state


# Capture reserve (module docstring): scheduler workspaces at their rest state for the
# launches captured into a CUDA graph, set outside any capture and kept for the process.
_CAPTURE_RESERVE_SIZE = 64
_CAPTURE_RESERVE_LIMIT = 1024
# Whether the reserve probes the queue split of each workspace it sets (on the
# architectures of ``domain_split_archs``) and a captured probed launch passes it.
_CAPTURE_PROBED_SPLIT = True
# device index -> {"ready": [workspace, ...], "pending": [(event recorded after the set,
# [(workspace, queue probe or None), ...]), ...], "splits": {data pointer: (c0, c1)},
# "blocks": [allocation, ...], "carved": int, "taken": int, "shared": int, "fallback": int}
_capture_reserves: dict[int, dict[str, Any]] = {}
# (device index, capture stream handle) -> (capture id, the reserved workspace of that capture)
_capture_scheds: dict[tuple[int, int], tuple[int, torch.Tensor]] = {}
# Serializes the reserve's bookkeeping between threads, so a workspace moves to ready once,
# after its set was seen complete, and is taken by one capture.
_CAPTURE_LOCK = threading.Lock()


def _capture_reserve(index: int) -> dict[str, Any]:
    """The capture reserve of device ``index``, created empty; ``_CAPTURE_LOCK`` is held."""
    reserve = _capture_reserves.get(index)
    if reserve is None:
        reserve = _capture_reserves[index] = {
            "ready": [],
            "pending": [],
            "splits": {},
            "blocks": [],
            "carved": 0,
            "taken": 0,
            "shared": 0,
            "fallback": 0,
        }
    return reserve


def _refill_capture_reserve(device: torch.device, index: int) -> None:
    """An eager launch that takes ``sched`` on device ``index`` (the current device, not
    capturing): move the reserved workspaces whose set has completed to ready and, below
    half the reserve and under the limit, set ``_CAPTURE_RESERVE_SIZE`` more on the current
    stream (and, with ``_CAPTURE_PROBED_SPLIT``, enqueue their queue probes); no host
    synchronization."""
    reserve = _capture_reserves.get(index)
    if (
        reserve is not None
        and not reserve["pending"]
        and 2 * len(reserve["ready"]) >= _CAPTURE_RESERVE_SIZE
    ):
        # The common case, read without the lock: no set pending and at least half the
        # reserve ready, where the locked path returns as well.
        return
    with _CAPTURE_LOCK:
        reserve = _capture_reserve(index)
        pending = reserve["pending"]
        while pending and pending[0][0].query():
            for workspace, probe in pending.pop(0)[1]:
                split = None if probe is None else probe.split()
                if split is not None:
                    reserve["splits"][workspace.data_ptr()] = split
                reserve["ready"].append(workspace)
        waiting = sum(len(entries) for _, entries in pending)
        count = min(_CAPTURE_RESERVE_SIZE, _CAPTURE_RESERVE_LIMIT - reserve["carved"])
        if 2 * (len(reserve["ready"]) + waiting) >= _CAPTURE_RESERVE_SIZE or count <= 0:
            return
        _cudart()  # imported outside any capture
        c = host_plan_constants()
        words = int(c["sched_words"])
        stride = -(-words // 64) * 64  # 256-byte aligned workspaces
        block = torch.zeros((count, stride), dtype=torch.int32, device=device)
        for word, value in enumerate(c["sched_rest"]):
            if value:
                # Two's-complement spelling of the u32 rest word in the int32 view.
                block[:, word].fill_(
                    int(value) - (1 << 32) if value >= 1 << 31 else int(value)
                )
        workspaces = [block[i, :words].view(torch.uint32) for i in range(count)]
        probed = (
            _CAPTURE_PROBED_SPLIT and _device_facts(index)[0] in c["domain_split_archs"]
        )
        entries = [
            (workspace, _start_queue_probe(workspace, index) if probed else None)
            for workspace in workspaces
        ]
        filled = torch.cuda.Event()
        filled.record()
        reserve["blocks"].append(block)
        reserve["carved"] += count
        pending.append((filled, entries))


@functools.cache
def _cudart() -> Any:
    """cuda-python's runtime module, or None when it is not installed."""
    try:
        from cuda.bindings import runtime
    except ImportError:
        return None
    return runtime


def _capture_id(cudart: Any, stream: int) -> int | None:
    """The id of the capture in progress on the CUDA stream handle ``stream``, or None."""
    result = cudart.cudaStreamGetCaptureInfo(cudart.cudaStream_t(stream))
    if (
        result[0] != cudart.cudaError_t.cudaSuccess
        or result[1] != cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
    ):
        return None
    return int(result[2])


def _capture_sched(index: int) -> torch.Tensor | None:
    """The reserved scheduler workspace of a launch captured on the current stream of
    device ``index``, or None (not capturing on the current device, or none ready: the
    launch sets a workspace of its own in the graph)."""
    if index != _current_device() or not _current_stream_capturing():
        return None
    stream = _current_raw_stream(index)
    cudart = _cudart()
    capture = None if cudart is None else _capture_id(cudart, stream)
    key = (index, stream)
    with _CAPTURE_LOCK:
        reserve = _capture_reserve(index)
        held = _capture_scheds.get(key)
        if capture is not None and held is not None and held[0] == capture:
            reserve["shared"] += 1
            return held[1]
        workspace = reserve["ready"].pop() if reserve["ready"] else None
        reserve["taken" if workspace is not None else "fallback"] += 1
        if workspace is not None and capture is not None:
            _capture_scheds[key] = (capture, workspace)
    return workspace


def _capture_split(sched: torch.Tensor, index: int) -> tuple[int, int] | None:
    """The probed ``(c0, c1)`` of the reserved scheduler workspace ``sched`` of device
    ``index``, or None (the even split): no probe of it (``_CAPTURE_PROBED_SPLIT`` off, an
    architecture outside ``domain_split_archs``, a probe that could not run or did not see
    every SM and both domains) or a workspace that is not reserved."""
    reserve = _capture_reserves.get(index)
    return None if reserve is None else reserve["splits"].get(sched.data_ptr())


def fill_capture_reserve(device: torch.device | None = None) -> dict[str, int]:
    """Set the capture reserve of ``device`` (the current device by default) outside any
    capture and wait for the set (module docstring): afterwards at least half of
    ``_CAPTURE_RESERVE_SIZE`` workspaces are ready, fewer only where
    ``_CAPTURE_RESERVE_LIMIT`` is reached.  Returns ``capture_reserve_stats(device)``."""
    index = _device_index(
        torch.device("cuda") if device is None else torch.device(device)
    )
    target = torch.device("cuda", index)
    with torch.cuda.device(index):
        if _current_stream_capturing():
            raise RuntimeError(
                "fill_capture_reserve() runs outside a CUDA graph capture"
            )
        with tvm_ffi.use_torch_stream():
            _refill_capture_reserve(target, index)
            torch.cuda.current_stream(index).synchronize()
            _refill_capture_reserve(target, index)
    return capture_reserve_stats(target)


def capture_reserve_stats(device: torch.device | None = None) -> dict[str, int]:
    """The counts of the capture reserve of ``device`` (the current device by default):
    ``ready``; ``pending`` (set, completion not yet seen); ``carved`` (set in total, at most
    ``_CAPTURE_RESERVE_LIMIT``); ``taken`` (captures that took a workspace); ``shared``
    (captured launches that shared the workspace of their capture); ``fallback`` (captured
    launches that found none ready and set their own in the graph); ``probed`` (workspaces
    with a probed split)."""
    index = _device_index(
        torch.device("cuda") if device is None else torch.device(device)
    )
    with _CAPTURE_LOCK:
        reserve = _capture_reserves.get(index)
        if reserve is None:
            return dict.fromkeys(
                ("ready", "pending", "carved", "taken", "shared", "fallback", "probed"),
                0,
            )
        return {
            "ready": len(reserve["ready"]),
            "pending": sum(len(entries) for _, entries in reserve["pending"]),
            "carved": reserve["carved"],
            "taken": reserve["taken"],
            "shared": reserve["shared"],
            "fallback": reserve["fallback"],
            "probed": len(reserve["splits"]),
        }


@dataclass(frozen=True)
class _Launch:
    entry: Callable[..., Any] = field(repr=False)
    arguments: tuple = field(repr=False)
    # (argument position, workspace kind, elements) of the stream workspaces the
    # program takes (elements: the size a sized kind needs, else 0); their
    # placeholders in ``arguments`` are filled per launch.
    workspace_slots: tuple[tuple[int, str, int], ...] = ()
    # (sched, c0, c1) argument positions of a launch that passes the probed queue
    # split of its kept scheduler workspace (module docstring), else empty.
    split_slots: tuple[int, ...] = ()
    # (sched, c0, c1) argument positions, the cluster count and the least SM-pair
    # gap of a launch whose plan has capture_queue_split "die_gated": captured on a
    # reserved workspace whose probed split differs by at least that gap, it passes
    # every cluster to queue 0 (module docstring, capture reserve); else empty.
    capture_slots: tuple[int, ...] = ()
    # The route and the program ``_bind`` bound (the lead twin route and program for
    # an ``m_indptr`` row table).
    route: str = ""
    program: str = ""


@dataclass(frozen=True)
class _RowChunkTable:
    """The row table of one row chunk of a wide ``fwd`` / ``dgrad`` output (module docstring, wide
    outputs): the caller's ``table`` (``offs[E]`` or ``m_indptr[E + 1]``) less the chunk's first row
    ``start``, clamped to ``[0, rows]``, written into ``buffer`` (int32, the shape of ``table``) on the
    current stream by :meth:`fill`: no host read."""

    table: torch.Tensor = field(repr=False)
    start: int
    rows: int
    buffer: torch.Tensor = field(repr=False)

    def fill(self) -> None:
        # An inference buffer (prepared under inference mode) is written in inference mode.
        mode = torch.inference_mode if self.buffer.is_inference() else torch.no_grad
        with mode():
            torch.clamp(self.table, self.start, self.start + self.rows, out=self.buffer)
            if self.start:
                self.buffer.sub_(self.start)


@dataclass(frozen=True)
class _RowCopy:
    """The row copy of a forward or data gradient whose ``out`` its stage cannot store to (module docstring,
    output alignment).  The bound program wrote ``scratch`` (contiguous, the shape of ``out``); :meth:`copy`
    writes the rows of the caller's row table (``[0, offs[E - 1])`` of an ``[E]`` table, ``[m_indptr[0],
    m_indptr[E])`` of an ``m_indptr``, ``lead``) of ``scratch`` into ``out`` on the current stream and leaves
    every other element of ``out`` as it is, as the stage does: no host read.  Two atomic reductions
    over the rows of ``out`` viewed as integer words (``scatter_reduce_``; the widest word ``out`` is
    aligned to, ``_row_word``) do it: the least word into the rows of the table and the largest word
    (no change) into the others, then the scratch's words into the rows of the table and the least
    word (no change) into the others.  An element outside
    the table's rows is only reduced with a word that leaves it, so slices of disjoint rows may write one
    ``out``, also from different streams (module docstring, row tables)."""

    table: torch.Tensor = field(repr=False)
    lead: bool
    scratch: torch.Tensor = field(repr=False)
    # [rows, 1]: each row's index (int64), whether a row is outside the table's rows and a scratch of
    # that test (bool), the word of the first reduction (``_row_word`` of ``out``).
    rows: torch.Tensor = field(repr=False)
    outside: torch.Tensor = field(repr=False)
    above: torch.Tensor = field(repr=False)
    words: torch.Tensor = field(repr=False)

    def copy(self, out: torch.Tensor) -> None:
        # Buffers prepared under inference mode are written in inference mode, ``out`` as the composed add
        # writes it (CakeMoE*Launch.launch).
        mode = torch.inference_mode if self.rows.is_inference() else torch.no_grad
        with mode():
            end = self.table[-1:]
            if self.lead:
                torch.lt(self.rows, self.table[:1], out=self.outside)
                torch.ge(self.rows, end, out=self.above)
                self.outside.logical_or_(self.above)
            else:
                torch.ge(self.rows, end, out=self.outside)
            word = torch.iinfo(self.words.dtype)
            self.words.fill_(word.min)
            self.words.masked_fill_(self.outside, word.max)
            scratch = self.scratch.view(self.words.dtype)
            scratch.masked_fill_(self.outside, word.min)
        mode = torch.inference_mode if out.is_inference() else torch.no_grad
        with mode():
            target = out.view(self.words.dtype)
            index = self.rows.expand(target.shape)
            target.scatter_reduce_(0, index, self.words.expand(target.shape), "amin")
            target.scatter_reduce_(0, index, scratch, "amax")


_LAUNCH_ENTRY = "CakeMoEGroupedGemmNondetLaunch.launch"


def _launch_method(
    entry: str,
) -> Callable[[CakeMoEGroupedGemmNondetLaunch], torch.Tensor]:
    """The ``launch()`` of :class:`CakeMoEGroupedGemmNondetLaunch` whose deterministic-mode alert (an
    order-varying launch only, ``order_varying``) names ``entry``, the entry point the caller called.  One
    function per entry point, so that ``launch()`` runs the bound programs itself: per call, its host work is
    the deterministic package's ``launch()``, which reads one flag (``zero_fill``) before the programs too."""

    def launch(self: CakeMoEGroupedGemmNondetLaunch) -> torch.Tensor:
        if self._pre_launch:
            # The alert of an order-varying launch, then the zero fill.
            if self._order_varying:
                _alert_not_deterministic(entry)
            if self.zero_fill:
                self.out.zero_()
        with tvm_ffi.use_torch_stream():
            # Every launch's arguments first (host work; a stream's first launch also sets its
            # workspaces and enqueues its queue probe, an eager launch keeps the capture reserve
            # filled), then each row chunk's table right before its launch (module docstring,
            # wide outputs).
            arguments = [self._arguments(item) for item in self.launches]
            for index, item in enumerate(self.launches):
                if self.row_tables:
                    self.row_tables[index].fill()
                item.entry(*arguments[index])
        if self.add_from is not None:
            # Outside autograd, as the fused route's in-place write: ``out`` may be a leaf that requires
            # grad, or an inference tensor (updated in place only in inference mode).
            mode = torch.inference_mode if self.out.is_inference() else torch.no_grad
            with mode():
                self.out.add_(self.add_from)
        elif self.row_copy is not None:
            self.row_copy.copy(self.out)
        elif self.copy_from is not None:
            mode = torch.inference_mode if self.out.is_inference() else torch.no_grad
            with mode():
                self.out.copy_(self.copy_from)
        elif self.bump_version and not self.out.is_inference():
            _increment_version(self.out)
        return self.out

    return launch


@dataclass(frozen=True)
class CakeMoEGroupedGemmNondetLaunch:
    """One prepared ragged grouped GEMM of the non-deterministic package.

    ``launch()`` runs the bound programs on the current torch stream into the
    caller-owned ``out`` with no host synchronisation and returns ``out``.  It
    allocates only the stream workspaces and the capture reserve (module
    docstring): a launch allocates
    the current stream's buffer of a kind when the stream has none yet or a
    smaller one than the launch needs (the split-tail sums and tickets), later
    launches on that stream allocate nothing, and a launch under capture or for
    another device allocates a set of its own (a captured launch takes its
    scheduler workspace from the capture reserve when one is ready); an eager
    launch that takes ``sched`` sets more reserved workspaces when fewer than
    half of ``_CAPTURE_RESERVE_SIZE`` are ready or being set.  Each launch passes the operands' TMA descriptors by
    value (encoded by the binding from the bound tensors' metadata), and the
    kernels read ``offs`` on device at every launch, so the same prepared
    launch (or a CUDA Graph capturing it) stays valid when the caller writes
    new group boundaries into ``offs`` or new values into the operands.
    Prepare a new launch when a shape, dtype or tensor binding changes.
    ``plan`` records the host decisions (grid, queue split, k tile, tail
    split, the form of a one-launch split tail -- ``ordered_tail`` /
    ``unordered_tail`` -- and the sizes of its slots and tickets, raster,
    wave mode, launch count); ``stages`` names the bound stages of the route in
    launch order.  ``record_name`` is the route the host planned on;
    ``bound_routes`` and ``bound_programs`` name the route and the program each
    launch binds: that route (the 256-wide k tile's for a two-launch split
    tail of ``main_halves_k256t``) for ``offs[E]``, its lead twin and the twins
    of its programs for ``m_indptr[E + 1]`` (module docstring, row tables).
    The scheduler, wave, tail-slot and tail-ticket workspaces
    are the current stream's (module docstring), resolved at every launch, as
    is the probed queue split where ``plan["queue_split"]`` is ``"probed"`` and,
    for a captured launch, the one claim queue where
    ``plan["capture_queue_split"]`` is ``"die_gated"`` (module docstring, capture
    reserve).

    Every launch of the shipped registry and constants has a fixed order, so
    its output repeats bit for bit for the same inputs, shapes, device SM
    count and configuration, and none alerts under torch's deterministic mode.
    The alert remains for an order-varying launch (``order_varying``: a weight
    gradient planned with ``unordered_tail`` and a split tail, reachable only
    through ``unordered_tail_archs``): it checks torch's deterministic mode at
    every ``launch()`` (a host flag read, no synchronisation) and raises the
    non-determinism alert immediately before it launches when the mode is on: a
    ``RuntimeError`` (nothing launches), or under ``warn_only=True`` a
    ``UserWarning``, after which it launches.  Under CUDA graph capture the
    check runs when the launch is captured; a replay of the graph does not
    check again.

    A weight gradient prepared with ``accumulate=True`` adds into ``out`` at
    every ``launch()`` and every replay of a graph that captured it (it is not
    idempotent).  On the composed route (``plan["accumulate"] ==
    "composed"``) ``add_from`` is the scratch the bound programs write and the
    launch adds it into ``out`` with ``out.add_`` on the same stream (which
    bumps ``out._version``); the scratch is owned by the prepared launch (as
    its descriptor slots are), so one prepared composed launch must not be in
    flight on two streams at once, and the launch must be kept alive while any
    graph that captured it may replay (a graph does not keep the scratch
    alive).  A launch prepared inside a captured backward allocates the
    scratch from, and returns it to, the graph's pool within that backward.
    An ``out`` that a bound stage cannot store to (module docstring, output
    alignment), or the ``out`` of a split-all weight gradient written without
    ``accumulate`` that is not ``ACC_ALIGN``-byte aligned (``wgrad_split_all``),
    is written through ``copy_from``, a contiguous scratch of its
    shape and dtype that the bound programs write, as a contiguous ``out``
    would be: the launch then copies the scratch into ``out`` on the same
    stream, outside autograd, with ``out.copy_`` (a weight gradient) or with
    ``row_copy`` (a forward or data gradient: the rows of the row table only).
    The scratch and the row copy's buffers are owned by the prepared launch
    (``workspaces``), with the rules of the composed scratch above.
    On the fused route (``bump_version``) the kernel adds in place and the
    launch bumps ``out._version`` with
    ``torch.autograd.graph.increment_version`` (not for an inference tensor),
    when it is launched or captured, not at a graph replay.

    A forward or data gradient whose output span passes the kernels' 32-bit
    element addressing launches its stage once per row chunk
    (``plan["row_chunks"]``, module docstring, wide outputs): ``launch()``
    resolves the stream workspaces of every chunk first, then launches the
    chunks in order, each right after it writes that chunk's row table from the
    caller's row table on the current stream (``row_tables``: device ops, no
    host read).  The row-table buffers are owned by the prepared
    launch (``workspaces``) as the composed scratch is, with the same rules:
    one prepared chunked launch must not be in flight on two streams at once,
    it must be kept alive while any graph that captured it may replay, and
    after a launch on another stream it must be kept alive until that launch
    completes (the buffers are allocated on the stream current at the
    preparation, with no ``record_stream``).
    """

    op: str
    record_name: str
    stages: tuple[str, ...]
    plan: dict[str, Any]
    out: torch.Tensor
    launches: tuple[_Launch, ...] = field(repr=False)
    zero_fill: bool = False
    # Caller-owned buffers of this launch: the per-CTA descriptor slots and, on the 256-wide k tile,
    # the fp32 tail partials (on the 512-wide one without a split tail, the one-element tail
    # placeholders) of a weight gradient; the row tables of the row chunks of a wide forward or data
    # gradient.  Kept alive with the launch.
    workspaces: tuple[torch.Tensor, ...] = field(default=(), repr=False)
    device_index: int = -1
    # Composed accumulate: the contiguous scratch of ``out.dtype`` the bound programs write, added into
    # ``out`` after them; None otherwise.
    add_from: Optional[torch.Tensor] = field(default=None, repr=False)
    # An ``out`` a bound stage cannot store to (module docstring, output alignment), or a split-all overwrite
    # into an ``out`` not ``ACC_ALIGN``-byte aligned (``wgrad_split_all``): the contiguous scratch the bound
    # programs write, copied into ``out`` after them (by ``row_copy`` for a forward or data gradient, else
    # with ``out.copy_``); None otherwise.
    copy_from: torch.Tensor | None = field(default=None, repr=False)
    row_copy: _RowCopy | None = field(default=None, repr=False)
    # Fused accumulate: the kernel wrote ``out`` in place; bump its version counter after the launch.
    bump_version: bool = False
    # A wide forward or data gradient: the row table of each row chunk, written right before its launch.
    row_tables: tuple[_RowChunkTable, ...] = field(default=(), repr=False)
    # Read once when the launch is made (its op, launches, plan and out are fixed then): ``order_varying``;
    # ``order_varying or zero_fill``, the one flag a launch reads before its programs; and the device of
    # ``out``, which a launch passes for each stream workspace.
    _order_varying: bool = field(init=False, repr=False, compare=False)
    _pre_launch: bool = field(init=False, repr=False, compare=False)
    _out_device: torch.device = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        varying = self._plan_varies()
        object.__setattr__(self, "_order_varying", varying)
        object.__setattr__(self, "_pre_launch", varying or self.zero_fill)
        object.__setattr__(self, "_out_device", self.out.device)

    @property
    def bound_routes(self) -> tuple[str, ...]:
        """The route each launch binds, in launch order (empty when nothing launches)."""
        return tuple(item.route for item in self.launches)

    @property
    def bound_programs(self) -> tuple[str, ...]:
        """The program each launch binds, in launch order (empty when nothing launches)."""
        return tuple(item.program for item in self.launches)

    @property
    def order_varying(self) -> bool:
        """Whether the launch adds a split tail with unordered fp32 reductions, so its result can vary run
        to run: a weight gradient with a program to launch whose plan has ``unordered_tail`` and
        ``tail_splits > 1`` (overwrite or accumulate).  Only such a launch alerts under torch's
        deterministic mode.  No plan of the shipped constants has ``unordered_tail`` (the 512-wide k
        tile takes the ordered one-launch tail, ``plan["ordered_tail"]``), so every launch of this
        package is False here and repeats bit for bit; the property and the alert stay for an
        architecture listed in ``unordered_tail_archs``.  It is computed once, when the launch is made
        (``_plan_varies``)."""
        return self._order_varying

    def _plan_varies(self) -> bool:
        """:attr:`order_varying` from the op, launches and plan."""
        return (
            self.op == "wgrad"
            and bool(self.launches)
            and bool(self.plan.get("unordered_tail"))
            and int(self.plan.get("tail_splits", 1)) > 1
        )

    # Runs the bound programs on the current stream (class docstring); the alert of an order-varying
    # launch names ``launch()`` (``_launch_method``).
    launch = _launch_method(_LAUNCH_ENTRY)

    def _run(self, entry: str = _LAUNCH_ENTRY) -> torch.Tensor:
        """``launch()``, with the deterministic-mode alert of an order-varying launch naming ``entry`` (the
        entry point the caller called)."""
        run = _ENTRY_LAUNCHES.get(entry)
        if run is None:
            run = _launch_method(entry)
        return run(self)

    __call__ = launch

    def _arguments(self, item: _Launch) -> tuple | list[Any]:
        """The arguments of ``item`` for a launch on the current stream: its bound arguments with the
        stream workspaces and, where it passes one, the queue split filled in (the split probed for
        its scheduler workspace; captured, the one probed for its reserved workspace) (module
        docstring); captured with ``plan["capture_queue_split"] == "die_gated"``, every cluster in
        queue 0 where the probed split of its reserved workspace differs by the gap of
        ``one_queue_fwd_capture_min_pair_gap`` (module docstring, capture reserve)."""
        if not item.workspace_slots:
            return item.arguments
        bound = list(item.arguments)
        kept = _keeps_workspaces(self.device_index)
        for position, kind, size in item.workspace_slots:
            bound[position] = _launch_workspace(
                kind, self._out_device, self.device_index, kept, size
            )
        if item.split_slots:
            sched, c0, c1 = item.split_slots
            if kept:
                split = _probed_queue_split(bound[sched], self.device_index)
            else:
                split = _capture_split(bound[sched], self.device_index)
            if split is not None:
                bound[c0], bound[c1] = split
        elif item.capture_slots and not kept:
            # Captured: one claim queue where the probed split of the reserved workspace
            # shows dies that differ by the gap (module docstring, capture reserve).  A
            # workspace that is not reserved (a launch for another device, a capture
            # that found none ready) has no probed split: the plan's split.
            sched, c0, c1, clusters, gap = item.capture_slots
            split = _capture_split(bound[sched], self.device_index)
            if split is not None and abs(split[0] - split[1]) >= gap:
                bound[c0], bound[c1] = clusters, 0
        return bound


# The ``launch()`` of each entry point the alert names (``_run``).
_ENTRY_LAUNCHES = {entry: _launch_method(entry) for entry in _ALERT_DET_ENTRIES}
_ENTRY_LAUNCHES[_LAUNCH_ENTRY] = CakeMoEGroupedGemmNondetLaunch.launch


def _span_view(t: torch.Tensor) -> torch.Tensor:
    """Contiguous 1-D view over the memory span of a (possibly row-padded) output.

    The kernels address the output through ``ldc`` / ``stride_e``; the binding
    accepts contiguous pointer arguments, so it receives the flat span starting
    at the tensor's first element.
    """
    if t.is_contiguous():
        return t
    span = 1 + sum(
        (size - 1) * stride
        for size, stride in zip(t.shape, t.stride(), strict=True)
        if size > 0
    )
    return t.as_strided((span,), (1,))


def _row_table(
    offs: torch.Tensor, num_groups: int
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(ends, m_begin)`` of a row table (module docstring, row tables): ``(offs, None)`` for
    ``offs[E]`` (cumulative end offsets) and ``(m_indptr[1:], m_indptr[:1])`` for an int32
    ``m_indptr[E + 1]``, two views (no copy, no host read; the kernels read both on the device at
    every launch).  The shape alone decides; any other tensor is returned as is for
    ``_check_offs`` to refuse."""
    if offs.dtype == torch.int32 and offs.ndim == 1 and offs.numel() == num_groups + 1:
        return offs[1:], offs[:1]
    return offs, None


def _bound_route(name: str, m_begin: Optional[torch.Tensor], arch: str) -> str:
    """The route a preparation binds: ``name`` for ``offs[E]``, its lead twin for an ``m_indptr`` row
    table (``m_begin`` given).  An ``m_indptr`` on a registry without the twin for ``arch`` is refused
    (``NotImplementedError``): the route's programs would read group 0 from row 0."""
    if m_begin is None:
        return name
    if not lead_route_served(name, arch):
        raise NotImplementedError(
            f"an m_indptr row table binds the lead twin of route {name!r} ({lead_route(name)!r}), which "
            f"this checkout does not register for {arch}; pass the [E] end offsets m_indptr[1:] when "
            "m_indptr[0] is 0"
        )
    return lead_route(name)


def _check_offs(offs: torch.Tensor, num_groups: int) -> None:
    if offs.dtype != torch.int32 or offs.ndim != 1 or offs.numel() != num_groups:
        raise ValueError(
            f"offs must be a one-dimensional int32 tensor of {num_groups} cumulative "
            f"end offsets, or an m_indptr of {num_groups + 1} entries "
            f"(got {offs.dtype}, shape {tuple(offs.shape)})"
        )


def _check_device(tensors: dict[str, torch.Tensor]) -> torch.device:
    device = next(iter(tensors.values())).device
    for name, t in tensors.items():
        if not t.is_cuda or t.device != device:
            raise ValueError(
                f"{name} must be on the CUDA device of the first operand ({device})"
            )
    arch = arch_for(device)
    if arch is None:
        cc = torch.cuda.get_device_capability(device)
        raise ValueError(
            "the ragged grouped GEMM programs require compute capability 10.0, 10.3 "
            f"or 10.7 (got {cc[0]}.{cc[1]})"
        )
    return device


def _aligned_bytes(nbytes: int, device: torch.device, what: str) -> torch.Tensor:
    ws = torch.empty(nbytes, dtype=torch.uint8, device=device)
    if ws.data_ptr() % DESCRIPTOR_ALIGN:
        raise RuntimeError(f"{what} must be {DESCRIPTOR_ALIGN}-byte aligned")
    return ws


def _bind(
    name: str,
    stage: str,
    kwargs: dict[str, Any],
    arch: str,
    *,
    split: bool = False,
    sizes: Optional[dict[str, int]] = None,
) -> _Launch:
    """Order ``kwargs`` by the generated argument plan of ``stage`` of route ``name`` on ``arch`` and load
    its entry (the binding encodes the operands' TMA descriptors by value at every launch).  A buffer the
    plan names after a stream workspace kind and ``kwargs`` does not bind is left to
    ``CakeMoEGroupedGemmNondetLaunch.launch`` (a sized kind with its element count from ``sizes``; the kind
    of ``BINDING_WORKSPACE_KINDS`` where the host binding renames the argument); with ``split`` so
    are ``c0`` / ``c1``, which a launch replaces by the probed split of its ``sched`` once known, and the
    queue probe is built here.  ``m_begin`` given to a program that does not take it, or missing for one
    that does, is refused with ``KeyError`` (an ``m_indptr`` row table binds the lead twins, ``offs[E]``
    the route's programs)."""
    binding = stage_binding(name, stage, arch)
    program = PROGRAMS[binding["program"]]
    op = ROUTES[name]["op"]
    unlisted = set(kwargs) - {"grid"} - HOST_ARGUMENTS[host_binding(op, stage)]
    if unlisted:
        raise KeyError(
            f"the host binding of route {name!r}, stage {stage!r} passes {sorted(unlisted)}, which "
            f"HOST_ARGUMENTS[{host_binding(op, stage)!r}] does not list"
        )
    takes_m_begin = any(arg == M_BEGIN for _kind, arg in program["arg_plan"])
    if takes_m_begin != (M_BEGIN in kwargs):
        raise KeyError(
            f"generated program {binding['program']!r} (route {name!r}, stage {stage!r}) "
            f"{'takes' if takes_m_begin else 'does not take'} {M_BEGIN!r}, but the host binding "
            f"{'does not pass' if takes_m_begin else 'passes'} it: an m_indptr row table binds the "
            "lead twin of a route, an [E] row table the route itself"
        )
    grid = dict(zip(GRID_ARGUMENTS, kwargs["grid"], strict=True))
    kinds = BINDING_WORKSPACE_KINDS.get(host_binding(op, stage), {})
    arguments: list[Any] = []
    slots: list[tuple[int, str, int]] = []
    for kind, arg in program["arg_plan"]:
        if kind == "grid":
            arguments.append(int(grid[arg]))
        elif kind == "buffer" and arg in STREAM_WORKSPACES and arg not in kwargs:
            size = int((sizes or {}).get(arg, 0))
            if arg in SIZED_STREAM_WORKSPACES and size <= 0:
                raise KeyError(
                    f"generated program {binding['program']!r} (route {name!r}, stage {stage!r}) "
                    f"takes the stream workspace {arg!r}; the host binding gives neither a buffer nor its size"
                )
            slots.append((len(arguments), kinds.get(arg, arg), size))
            arguments.append(None)
        elif kind == "buffer" and arg in ROW_BASES and ROW_BASES[arg] in kwargs:
            arguments.append(_row_base(kwargs[ROW_BASES[arg]], arch))
        elif arg in kwargs:
            arguments.append(kwargs[arg])
        else:
            raise KeyError(
                f"generated program {binding['program']!r} (route {name!r}, stage {stage!r}) "
                f"expects argument {arg!r} ({kind}); the host binding provides {sorted(kwargs)}"
            )
    module = load_module(binding["program"], arch, binding["specializations"])
    split_slots: tuple[int, ...] = ()
    if split:
        names = [arg for _kind, arg in program["arg_plan"]]
        split_slots = (names.index("sched"), names.index("c0"), names.index("c1"))
        _queue_probe_module(torch.cuda.get_device_capability(kwargs["A"].device))
    return _Launch(
        entry=getattr(module, program["ffi_entry"]),
        arguments=tuple(arguments),
        workspace_slots=tuple(slots),
        split_slots=split_slots,
        route=name,
        program=binding["program"],
    )


def _capture_gated(item: _Launch, plan: dict, arch: str) -> _Launch:
    """``item`` (bound for ``plan`` on ``arch``) with its capture slots where
    ``plan["capture_queue_split"]`` is ``"die_gated"`` (:func:`one_queue_fwd_capture`): the
    positions of ``sched``, ``c0`` and ``c1`` in its arguments, the plan's cluster count and the
    least SM-pair gap ``one_queue_fwd_capture_min_pair_gap[arch]`` (module docstring, capture
    reserve); else ``item``."""
    if plan.get("capture_queue_split") != "die_gated":
        return item
    names = [arg for _kind, arg in PROGRAMS[item.program]["arg_plan"]]
    slots = tuple(names.index(arg) for arg in ("sched", "c0", "c1"))
    c = host_plan_constants()
    gap = int(c["one_queue_fwd_capture_min_pair_gap"][arch])
    clusters = int(plan["clusters"])
    return replace(item, capture_slots=(*slots, clusters, gap))


def _finish(
    op: str,
    name: str,
    plan: dict[str, Any],
    out: torch.Tensor,
    stages: tuple[str, ...],
    launches: list[_Launch],
    workspaces: list,
    *,
    zero_fill: bool = False,
    add_from: Optional[torch.Tensor] = None,
    copy_from: torch.Tensor | None = None,
    bump_version: bool = False,
    row_tables: tuple[_RowChunkTable, ...] = (),
) -> CakeMoEGroupedGemmNondetLaunch:
    return CakeMoEGroupedGemmNondetLaunch(
        op=op,
        record_name=name,
        stages=stages,
        plan=plan,
        out=out,
        launches=tuple(launches),
        zero_fill=zero_fill,
        workspaces=tuple(workspaces),
        device_index=_device_index(out.device),
        add_from=add_from,
        copy_from=copy_from,
        bump_version=bump_version,
        row_tables=row_tables,
    )


def _row_word(out: torch.Tensor) -> torch.dtype:
    """The widest word of ``_ROW_WORDS`` whose bytes divide the base, the row pitch, the row bytes and the
    storage offset of ``out``: the word its row copy reduces (``_RowCopy``; fewer, wider atomics)."""
    size = out.element_size()
    for word in _ROW_WORDS:
        width = word.itemsize
        fits = int(out.shape[1]) * size % width == 0
        fits = fits and int(out.storage_offset()) * size % width == 0
        if fits and _out_aligned(out, width):
            return word
    return torch.int16


def _row_copied(
    launch: CakeMoEGroupedGemmNondetLaunch,
    out: torch.Tensor,
    table: torch.Tensor,
    lead: bool,
) -> CakeMoEGroupedGemmNondetLaunch:
    """``launch``, prepared into a contiguous scratch (its ``out``), with the caller's ``out`` and the row
    copy of the scratch into it (module docstring, output alignment; ``_RowCopy``)."""
    scratch = launch.out
    rows = int(scratch.shape[0])
    copy = _RowCopy(
        table=table,
        lead=lead,
        scratch=scratch,
        rows=torch.arange(rows, dtype=torch.int64, device=out.device).unsqueeze(1),
        outside=torch.empty(rows, 1, dtype=torch.bool, device=out.device),
        above=torch.empty(rows, 1, dtype=torch.bool, device=out.device),
        words=torch.empty(rows, 1, dtype=_row_word(out), device=out.device),
    )
    buffers = (scratch, copy.rows, copy.outside, copy.above, copy.words)
    return replace(
        launch,
        out=out,
        workspaces=(*launch.workspaces, *buffers),
        copy_from=scratch,
        row_copy=copy,
    )


def _prepare_row_op(
    op: str,
    a: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    out: Optional[torch.Tensor],
) -> CakeMoEGroupedGemmNondetLaunch:
    c = host_plan_constants()
    block_n, block_k = int(c["block_n"]), int(c["block_k"])
    a_name = "x" if op == "fwd" else "g"
    if a.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError(f"{a_name} and w must be bfloat16")
    if a.dim() != 2 or w.dim() != 3 or a.stride(1) != 1 or w.stride(2) != 1:
        raise ValueError(
            f"{a_name} must be a [sum_m, cols] tensor and w an [E, N, K] tensor, both "
            "with unit stride along the last dimension"
        )
    num_groups = int(w.shape[0])
    if op == "fwd":
        sum_m, k = (int(v) for v in a.shape)
        n = int(w.shape[1])
        if int(w.shape[2]) != k:
            raise ValueError(
                f"x has K={k} columns but w is [E, N, K] with K={int(w.shape[2])}"
            )
        if n % block_n or k % block_k:
            raise ValueError(
                f"fwd needs N % {block_n} == 0 and K % {block_k} == 0 (got N={n}, K={k})"
            )
        out_cols = n
    else:
        sum_m, n = (int(v) for v in a.shape)
        k = int(w.shape[2])
        if int(w.shape[1]) != n:
            raise ValueError(
                f"g has N={n} columns but w is [E, N, K] with N={int(w.shape[1])}"
            )
        if k % block_n or n % block_k:
            raise ValueError(
                f"dgrad needs K % {block_n} == 0 and N % {block_k} == 0 (got N={n}, K={k})"
            )
        out_cols = k
    table = offs
    offs, m_begin = _row_table(offs, num_groups)
    _check_offs(offs, num_groups)
    device = _check_device({a_name: a, "w": w, "offs": offs})
    if out is None:
        out = torch.empty(sum_m, out_cols, dtype=torch.bfloat16, device=device)
    if (
        tuple(out.shape) != (sum_m, out_cols)
        or out.dtype != torch.bfloat16
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be a bfloat16 [{sum_m}, {out_cols}] tensor with unit column stride"
        )
    if out.device != device:
        raise ValueError("out must be on the device of the operands")
    arch = arch_for(device)
    # A span past the kernels' 32-bit element addressing launches in row chunks (module docstring,
    # wide outputs) on the architectures of ``wide_rows_archs``.
    ldc = int(out.stride(0))
    wide = row_chunked(sum_m, ldc, c)
    if wide and arch not in c["wide_rows_archs"]:
        raise ValueError(
            "the output span exceeds the 32-bit element addressing of the kernel; its row "
            f"chunks are not yet validated on {arch}"
        )
    name = select_module(op, arch)
    # The stage and the plan are the route's; an m_indptr row table binds its lead twin.
    bound = _bound_route(name, m_begin, arch)
    stage, tile_n = select_row_stage(
        name, op, n, k, arch, c, sum_m=sum_m, num_groups=num_groups, ldc=ldc
    )
    if wide and ldc <= int(c["int32_elems"]):
        # The 64-bit row twin of the stage covers a wide call in one launch where the route
        # serves it (module docstring, wide outputs).  It takes the row stride as a 32-bit
        # value, so a row stride past int32_elems keeps the refusal of row_chunks.
        twin = rows64_stage(bound, op, n, k, arch, stage, tile_n, c)
        if twin is not None:
            (stage, tile_n), wide = twin, False
    elif (
        not wide
        and main_r64_band(op, n, k, arch, sum_m, num_groups, c)
        and stage_served(bound, "main_r64", arch)
    ):
        # A call within the span in a band of main_r64_bands launches main's 64-bit row twin
        # with the 256-column tile (module docstring, wide outputs): the same bits as its stage.
        stage, tile_n = "main_r64", int(c["block_n"])
    # A long reduction binds the posted twin of a wide stage where the route serves it, but in a
    # box of wide_posted_skip_boxes (module docstring, posted wide builds); it gives the stage's
    # bits and plans as the stage.
    stage = wide_posted_stage(
        bound, op, n, k, arch, stage, c, sum_m=sum_m, num_groups=num_groups
    )
    plan = plan_fwd_dgrad(
        op,
        sum_m=sum_m,
        num_groups=num_groups,
        n=n,
        k=k,
        sm_count=sm_count(device),
        tile_n=tile_n,
        constants=c,
        arch=arch,
    )
    if sum_m == 0:
        return _finish(op, name, plan, out, (), [], [])
    need = stage_store_bytes(bound, stage, arch)
    y16 = None
    if not _out_aligned(out, need):
        y16 = y16_stage(bound, stage, arch)
    if y16 is not None and _out_aligned(out, Y16_ALIGN):
        # A call into an out 16-byte but not 32-byte aligned binds
        # the 16-byte output twin of its stage (module docstring, output
        # alignment): the stage's plan and bits.
        stage, need = y16, Y16_ALIGN
    if not _out_aligned(out, need):
        # An out the stage cannot store to (module docstring, output alignment): the call into a
        # contiguous scratch (its stage, plan and bits), whose launch copies the rows of the row table
        # into out.
        scratch = torch.empty(sum_m, out_cols, dtype=torch.bfloat16, device=device)
        launch = _prepare_row_op(op, a, w, table, scratch)
        return _row_copied(launch, out, table, m_begin is not None)
    if wide:
        return _prepare_row_chunks(
            op,
            name,
            bound,
            stage,
            plan,
            a=a,
            w=w,
            table=table,
            lead=m_begin is not None,
            out=out,
            arch=arch,
            constants=c,
        )
    kwargs = dict(
        A=a,
        B=w,
        C=_span_view(out),
        offs=offs,
        num_groups=num_groups,
        sum_m=sum_m,
        N=n,
        K=k,
        ldc=int(out.stride(0)),
        c0=plan["c0"],
        c1=plan["c1"],
        grid=plan["grid"],
    )
    if m_begin is not None:
        kwargs[M_BEGIN] = m_begin
    launch = _bind(bound, stage, kwargs, arch, split=plan["queue_split"] == "probed")
    launch = _capture_gated(launch, plan, arch)
    return _finish(op, name, plan, out, (stage,), [launch], [])


def _prepare_row_chunks(
    op: str,
    name: str,
    bound: str,
    stage: str,
    plan: dict[str, Any],
    *,
    a: torch.Tensor,
    w: torch.Tensor,
    table: torch.Tensor,
    lead: bool,
    out: torch.Tensor,
    arch: str,
    constants: dict[str, Any],
) -> CakeMoEGroupedGemmNondetLaunch:
    """A wide ``fwd`` / ``dgrad`` (module docstring, wide outputs): ``stage`` of route ``bound``, selected on
    the whole call, once per row chunk of :func:`row_chunks`.  Chunk ``(start, rows)`` binds the rows
    ``[start, start + rows)`` of ``a`` and of ``out``, ``sum_m = rows``, the grid and queue split that
    :func:`plan_fwd_dgrad` plans for ``rows`` and its row table (``table`` less ``start``, clamped to
    ``[0, rows]``: ``offs`` of an ``[E]`` table, ``m_begin`` and the ends of an ``m_indptr`` (``lead``) for
    the lead twin).  ``plan`` is the whole call's, with ``launches`` (the chunk count), ``row_chunks`` and
    ``grids`` (each chunk's grid); it keeps ``capture_queue_split`` only where every chunk's plan has it
    (each chunk's launch is die-gated by its own plan)."""
    c = constants
    sum_m, num_groups = int(a.shape[0]), int(w.shape[0])
    n, k = (int(w.shape[1]), int(w.shape[2]))
    ldc = int(out.stride(0))
    chunks = row_chunks(sum_m, ldc, int(c["int32_elems"]))
    sms = sm_count(out.device)
    launches: list[_Launch] = []
    tables: list[_RowChunkTable] = []
    grids: list[list[int]] = []
    for start, rows in chunks:
        chunk_plan = plan_fwd_dgrad(
            op,
            sum_m=rows,
            num_groups=num_groups,
            n=n,
            k=k,
            sm_count=sms,
            tile_n=plan["tile_n"],
            constants=c,
            arch=arch,
        )
        buffer = torch.empty(tuple(table.shape), dtype=torch.int32, device=out.device)
        tables.append(_RowChunkTable(table, start, rows, buffer))
        kwargs = {
            "A": a[start : start + rows],
            "B": w,
            "C": _span_view(out[start : start + rows]),
            "offs": buffer[1:] if lead else buffer,
            "num_groups": num_groups,
            "sum_m": rows,
            "N": n,
            "K": k,
            "ldc": ldc,
            "c0": chunk_plan["c0"],
            "c1": chunk_plan["c1"],
            "grid": chunk_plan["grid"],
        }
        if lead:
            kwargs[M_BEGIN] = buffer[:1]
        item = _bind(
            bound, stage, kwargs, arch, split=chunk_plan["queue_split"] == "probed"
        )
        launches.append(_capture_gated(item, chunk_plan, arch))
        grids.append(chunk_plan["grid"])
    plan = dict(plan, launches=len(chunks), row_chunks=chunks, grids=tuple(grids))
    if not all(item.capture_slots for item in launches):
        # The whole call's key only where every chunk's launch is die-gated.
        plan.pop("capture_queue_split", None)
    return _finish(
        op,
        name,
        plan,
        out,
        (stage,) * len(chunks),
        launches,
        [item.buffer for item in tables],
        row_tables=tuple(tables),
    )


def cake_moe_grouped_gemm_nondet_train_prepare_forward(
    x: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> CakeMoEGroupedGemmNondetLaunch:
    """Prepare ``Y[sum_m, N] = grouped X @ W[e].T`` (bf16 in, bf16 out).

    ``x``: ``[sum_m, K]`` bf16; ``w``: ``[E, N, K]`` bf16; ``offs``: int32
    ``[E]`` device end offsets or ``m_indptr`` ``[E + 1]`` (module docstring,
    row tables); ``N % 256 == 0``, ``K % 64 == 0`` (the
    512-column tile when ``N % 512 == 0`` on the architectures of
    ``wide_fwd_archs``, its L2 evict-first twin where ``fwd_lwh_ef`` or
    ``fwd_evict_first`` holds for ``K``, its 3 / 3 head / tail twin where
    ``fwd_wide_ts33`` holds; ahead of these, its 2 / 2 head / tail twin where
    ``wide_ts22`` or ``wide_ts22_box`` holds; a reduction below the stage's
    ``wide_min_reduction`` takes the 256-column tile, and so does a call in a band
    of ``wide_main_bands``; the 256-column tile is the posted build with staged
    stores, ``main_stg``, where ``staged_main`` holds for ``K``, ``sum_m`` and the
    row stride of ``out``).
    ``out`` may be row-padded (any row stride, unit column
    stride).  The programs are copies of the deterministic package's and give
    its bits.
    """
    return _prepare_row_op("fwd", x, w, offs, out)


def cake_moe_grouped_gemm_nondet_train_prepare_dgrad(
    g: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> CakeMoEGroupedGemmNondetLaunch:
    """Prepare ``dX[sum_m, K] = grouped G @ W[e]`` (W read in place; bf16 in, bf16 out).

    ``g``: ``[sum_m, N]`` bf16; ``w``: ``[E, N, K]`` bf16; ``offs``: int32
    ``[E]`` device end offsets or ``m_indptr`` ``[E + 1]`` (module docstring,
    row tables); ``K % 256 == 0``, ``N % 64 == 0`` (the
    512-column tile when ``K % 512 == 0`` on the architectures of
    ``wide_dgrad_archs``, its L2 evict-first twin where ``dgrad_evict_first``
    holds for ``N``, ``K``, ``sum_m`` and ``E``, its 3 / 3 head / tail twin where
    ``dgrad_wide_ts33`` holds; ahead of these, its
    2 / 2 head / tail twin where ``wide_ts22`` holds for ``N``, ``K``, ``sum_m``,
    ``E`` and the row stride of ``out``, or ``wide_ts22_box`` holds for ``N``, ``K``,
    ``sum_m`` and ``E``; a reduction below the stage's
    ``wide_min_reduction`` takes the 256-column tile, and so does a call in a band
    of ``wide_main_bands``; the 256-column tile is the swapped-tail build,
    ``main_sw``, where ``swapped_tails`` holds for ``N``, ``K``, ``sum_m``, ``E``
    and the row stride of ``out``).  The programs are copies of the deterministic
    package's and give its bits.
    """
    return _prepare_row_op("dgrad", g, w, offs, out)


def _byte_span(t: torch.Tensor) -> tuple[int, int]:
    """The device bytes ``[start, end)`` the elements of ``t`` lie in (an empty range when it has none)."""
    if t.numel() == 0:
        return 0, 0
    extent = 1 + sum(
        (size - 1) * stride for size, stride in zip(t.shape, t.stride(), strict=True)
    )
    start = int(t.data_ptr())
    return start, start + extent * t.element_size()


def _check_accumulate_out(
    out: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    operands: dict[str, torch.Tensor],
    entry: str,
) -> None:
    """The checks of a weight gradient that adds into ``out`` (module docstring, accumulate mode), made before
    any launch whatever route it takes: ``out`` given, ``out_dtype`` None or ``out``'s dtype, bfloat16 or
    float32, three dimensions with unit stride along ``K``, rows and experts that cannot overlap (row stride
    at least ``K``, expert stride at least ``N`` row strides: an expanded ``out`` is refused), on the device of
    ``operands`` (name -> tensor) and sharing no byte with any of them."""
    if out is None:
        raise ValueError(
            f"{entry}: accumulate=True adds the weight gradient into out; pass the [E, N, K] tensor "
            "to add into as out"
        )
    if out_dtype is not None and out_dtype != out.dtype:
        raise ValueError(
            f"{entry}: accumulate=True adds in the dtype of out ({out.dtype}); out_dtype must be None or "
            f"that dtype, got {out_dtype}"
        )
    if out.dtype not in _DTYPE_NAMES:
        raise ValueError(
            f"{entry}: accumulate=True needs a bfloat16 or float32 out, got {out.dtype}"
        )
    if out.dim() != 3 or out.stride(2) != 1:
        raise ValueError(
            f"{entry}: out must be an [E, N, K] tensor with unit stride along K"
        )
    groups, n, k = (int(v) for v in out.shape)
    ldc, stride_e = int(out.stride(1)), int(out.stride(0))
    if n > 1 and ldc < k:
        raise ValueError(
            f"{entry}: accumulate=True reads and writes every row of out, so its rows must not overlap: "
            f"the row stride {ldc} is below K={k}"
        )
    if groups > 1 and stride_e < n * ldc:
        raise ValueError(
            f"{entry}: accumulate=True reads and writes every expert of out, so its experts must not "
            f"overlap: the expert stride {stride_e} is below N * row stride = {n * ldc} (an expanded "
            "out has expert stride 0)"
        )
    lo, hi = _byte_span(out)
    for name, t in operands.items():
        if t.device != out.device:
            raise ValueError(f"{entry}: out must be on the device of {name}")
        start, end = _byte_span(t)
        if lo < end and start < hi:
            raise ValueError(
                f"{entry}: out shares memory with {name}; accumulate=True writes out while the "
                f"kernel reads {name}"
            )


# ---------------------------------------------------------------------------
# Output alignment: the store width of a build (module docstring)
# ---------------------------------------------------------------------------


def _condition(expression: str, defines: dict[str, str]) -> bool | None:
    """The value of a preprocessor condition (integers, names of ``defines``, ``defined``, ``!``, ``&&``,
    ``||``, comparisons and arithmetic), or None when it reads a name whose value is not known."""
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        match = _CONDITION_TOKEN.match(expression, position)
        if match is None:
            if expression[position:].strip():
                return None
            break
        tokens.append(match.group(1))
        position = match.end()
    words: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "defined":
            name_at = (
                index + 2
                if index + 1 < len(tokens) and tokens[index + 1] == "("
                else index + 1
            )
            if name_at >= len(tokens):
                return None
            name = tokens[name_at]
            if name in defines:
                words.append("1")
            elif name in _UNDEFINED_MACROS or name.startswith(_PACKAGE_MACRO_PREFIX):
                words.append("0")
            else:
                return None
            index = name_at + (2 if name_at == index + 2 else 1)
            continue
        if token[0].isalpha() or token[0] == "_":
            if token in defines:
                value = defines[token].strip().rstrip("uUlL")
                try:
                    words.append(str(int(value, 0)))
                except ValueError:
                    return None
            elif token in _UNDEFINED_MACROS or token.startswith(_PACKAGE_MACRO_PREFIX):
                words.append("0")
            else:
                return None
        elif token[0].isdigit():
            words.append(str(int(token.rstrip("uUlL"), 0)))
        else:
            words.append(
                {"&&": " and ", "||": " or ", "!": " not ", "/": "//"}.get(token, token)
            )
        index += 1
    try:
        value = _integer_expression(ast.parse("".join(words).strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None
    return None if value is None else bool(value)


def _integer_expression(node: ast.AST) -> int | None:
    """The value of an integer expression of ``ast`` nodes (constants, ``not`` / ``and`` / ``or``, unary minus,
    ``+ - * // %`` and comparisons); None for any other node."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
        value = _integer_expression(node.operand)
        if value is None:
            return None
        return int(not value) if isinstance(node.op, ast.Not) else -value
    if isinstance(node, ast.BoolOp):
        values = [_integer_expression(item) for item in node.values]
        if any(value is None for value in values):
            return None
        return int(all(values) if isinstance(node.op, ast.And) else any(values))
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
    }
    if isinstance(node, ast.BinOp) and type(node.op) in operations:
        left, right = _integer_expression(node.left), _integer_expression(node.right)
        if left is None or right is None:
            return None
        return operations[type(node.op)](left, right)
    comparisons = {
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
    }
    if isinstance(node, ast.Compare) and all(
        type(op) in comparisons for op in node.ops
    ):
        values = [_integer_expression(node.left)] + [
            _integer_expression(item) for item in node.comparators
        ]
        if any(value is None for value in values):
            return None
        return int(
            all(
                comparisons[type(op)](a, b)
                for op, a, b in zip(node.ops, values, values[1:])
            )
        )
    return None


def _live_source(text: str, defines: dict[str, str]) -> str:
    """The lines of a translation unit the preprocessor keeps under ``defines`` (``#if`` / ``#ifdef`` /
    ``#ifndef`` / ``#elif`` / ``#else`` / ``#endif``; the object-like ``#define`` / ``#undef`` of the kept
    lines update ``defines``), every other line and each directive blank, so a line keeps its number.  Every
    branch of a condition :func:`_condition` cannot evaluate is kept."""
    kept: list[str] = []
    # One entry per open conditional: whether its enclosing region is kept, and whether one of its branches
    # was taken so far (True / False; None when that is not known).
    stack: list[list[Any]] = []
    live = True
    for line in text.splitlines():
        match = _DIRECTIVE.match(line)
        if match is None:
            kept.append(line if live else "")
            continue
        kept.append("")
        word, rest = match.group(1), match.group(2)
        if word in ("if", "ifdef", "ifndef"):
            if word == "if":
                value = _condition(rest, defines)
            else:
                name = rest.split()[0] if rest.split() else ""
                known = (
                    name in defines
                    or name in _UNDEFINED_MACROS
                    or name.startswith(_PACKAGE_MACRO_PREFIX)
                )
                value = None if not known else (name in defines) == (word == "ifdef")
            stack.append([live, value])
            live = live and value is not False
        elif word in ("elif", "else") and stack:
            outer, taken = stack[-1]
            value = _condition(rest, defines) if word == "elif" else True
            if taken is True:
                value = False
            elif taken is None or value is None:
                value = None
            stack[-1][1] = (
                True
                if taken is True
                else None
                if taken is None or value is None
                else value
            )
            live = outer and value is not False
        elif word == "endif" and stack:
            live = stack.pop()[0]
        elif live and word == "define":
            name, _, value = rest.partition(" ")
            if name and "(" not in name:
                defines[name] = value.strip() or "1"
        elif live and word == "undef":
            defines.pop(rest.strip(), None)
    return "\n".join(kept)


def _ptx_write_bytes(operation: str, qualifiers: list[str]) -> int:
    """Bytes one PTX instruction writes to global memory at a time: a store, reduction or atomic of the
    global (or generic) space (its vector lanes times its type's bytes), a bulk or TMA copy into global
    memory (16, the alignment it needs); 0 for every other space, a load or a wait."""
    spaces = [q.split("::")[0] for q in qualifiers if q.split("::")[0] in _PTX_SPACES]
    if operation.endswith("bulk"):
        # cp.async.bulk / cp.reduce.async.bulk: the first space named is the destination.
        return (
            16
            if spaces and spaces[0] == "global" and "prefetch" not in qualifiers
            else 0
        )
    if "async" in qualifiers or any(space != "global" for space in spaces):
        return 0
    lanes = next((int(q[1:]) for q in qualifiers if re.fullmatch(r"v\d+", q)), 1)
    size = next(
        (_PTX_TYPE_BYTES[q] for q in reversed(qualifiers) if q in _PTX_TYPE_BYTES), None
    )
    return C_STORE_MAX if size is None else lanes * size


def _cxx_write_bytes(text: str) -> int:
    """The widest C++ store through a cast pointer in ``text`` (``*reinterpret_cast<T*>(p) = v`` or
    ``reinterpret_cast<T*>(p)[i] = v``): the bytes of ``T``."""
    return max((nbytes for nbytes, _ in _cxx_writes(text)), default=0)


def _cxx_writes(text: str) -> list[tuple[int, str]]:
    """``(bytes of T, the pointer expression p)`` of each C++ store through a cast pointer in ``text``
    (``*reinterpret_cast<T*>(p) = v`` or ``reinterpret_cast<T*>(p)[i] = v``)."""
    writes = []
    for match in _CXX_CAST.finditer(text):
        end = _closing(text, match.end() - 1)
        if end < 0:
            continue
        after = _CXX_STORE_AFTER.match(text, end + 1)
        if after is None:
            continue
        deref = text[max(0, match.start() - 8) : match.start()].rstrip().endswith("*")
        if deref or "[" in after.group(0):
            name = " ".join(match.group(1).split())
            writes.append(
                (_CXX_TYPE_BYTES.get(name, C_STORE_MAX), text[match.end() : end])
            )
    return writes


def _closing(text: str, start: int) -> int:
    """The index of the parenthesis that closes the one at ``start`` (literals skipped), or -1."""
    depth = 0
    for match in _C_PARENS.finditer(text, start):
        token = match.group(0)
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth == 0:
                return match.start()
    return -1


def _top_level_split(text: str, separator: str) -> list[str]:
    """``text`` split at each ``separator`` outside parentheses, brackets, braces and literals."""
    parts, depth, start = [], 0, 0
    for match in _C_SPLIT.finditer(text):
        token = match.group(0)
        if token in "([{":
            depth += 1
        elif token in ")]}":
            depth -= 1
        elif token == separator and depth == 0:
            parts.append(text[start : match.start()])
            start = match.end()
    parts.append(text[start:])
    return parts


def _call_arguments(text: str) -> set[str]:
    """The names passed whole (``name`` or ``name[k]``) to a call in ``text`` (a call may write them)."""
    names = set()
    for call in _C_CALL.finditer(text):
        if call.group(1) in _C_KEYWORDS:
            continue
        close = _closing(text, call.end() - 1)
        for item in _top_level_split(text[call.end() : close], ","):
            whole = re.fullmatch(r"\s*&?\s*([A-Za-z_]\w*)\s*(?:\[[^\[\]]*\])?\s*", item)
            if whole is not None:
                names.add(whole.group(1))
    return names


@functools.cache
def _c_tokens(expression: str) -> tuple[str, ...] | None:
    """The tokens of a C expression (:func:`_c_value`; ``name [ k ]`` one token ``name[k]``), or None."""
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        match = _C_TOKEN.match(expression, position)
        if match is None:
            return None if expression[position:].strip() else tuple(tokens)
        tokens.append(re.sub(r"\s+", "", match.group(1)))
        position = match.end()
    return tuple(tokens)


def _c_value(expression: str, env: dict[str, int]) -> int | None:
    """The value of a C integer expression whose names (and ``name[k]`` slots) have the values of ``env``:
    literals, ``! - +``, casts to integer types, ``* / % + - << >>``, comparisons, ``& ^ |``, ``&& ||``
    (a known false operand of ``&&``, a known true one of ``||`` decides) and ``?:``; None when the value
    depends on anything else (another name, a call, a member, an index, a negative value)."""
    tokens = _c_tokens(expression)
    if not tokens:
        return None
    at = 0

    def peek() -> str:
        return tokens[at] if at < len(tokens) else ""

    def take() -> str:
        nonlocal at
        at += 1
        return tokens[at - 1] if at <= len(tokens) else ""

    def known(value: int | None) -> int | None:
        return None if value is None or value < 0 else value

    def primary() -> int | None:
        nonlocal at
        token = take()
        if token == "(":
            close = at
            while close < len(tokens) and tokens[close] in _C_TYPE_WORDS:
                close += 1
            if at < close < len(tokens) and tokens[close] == ")":
                at = close + 1
                return known(unary())
            value = ternary()
            return value if take() == ")" else None
        if token[:1].isdigit():
            return int(token.rstrip("uUlL"), 0)
        if token[:1].isalpha() or token[:1] == "_":
            if peek() in ("(", ".", "->", "["):
                return None
            return env.get(token)
        return None

    def unary() -> int | None:
        if peek() in ("!", "-", "+"):
            op = take()
            value = known(unary())
            if value is None:
                return None
            return {"!": int(not value), "-": -value, "+": value}[op]
        return primary()

    def level(index: int) -> int | None:
        if index == len(_C_BINARY):
            return unary()
        left = level(index + 1)
        while peek() in _C_BINARY[index]:
            op = take()
            right = level(index + 1)
            a, b = known(left), known(right)
            if op == "&&":
                left = 0 if 0 in (a, b) else (1 if None not in (a, b) else None)
            elif op == "||":
                true = (a is not None and a != 0) or (b is not None and b != 0)
                left = 1 if true else (0 if None not in (a, b) else None)
            elif a is None or b is None or (op in ("/", "%") and b == 0):
                left = None
            else:
                left = known(_C_OPERATIONS[op](a, b))
        return left

    def ternary() -> int | None:
        condition = level(0)
        if peek() != "?":
            return condition
        take()
        first = ternary()
        if take() != ":":
            return None
        second = ternary()
        condition = known(condition)
        if condition is None:
            return first if first is not None and first == second else None
        return first if condition else second

    value = ternary()
    return known(value) if at == len(tokens) else None


@dataclass(frozen=True)
class _Store:
    """A global write of a kernel source (:func:`_source_stores`): the first and last line of its
    statement (1-based), its bytes, whether it may write the ``OUT_PARAM`` buffer, and whether only a plan
    with tail splits reaches it."""

    first: int
    last: int
    nbytes: int
    out: bool
    split_only: bool


def _kernel_params(code: str) -> dict[str, str] | None:
    """The parameters (name: type words) of the ``__global__`` function of ``code``, or None."""
    at = code.find("__global__")
    while at >= 0:
        match = re.compile(r"[A-Za-z_]\w*\s*\(").search(code, at)
        if match is None:
            return None
        close = _closing(code, match.end() - 1)
        if close < 0:
            return None
        if code[close + 1 :].lstrip().startswith("{"):
            params = {}
            for item in _top_level_split(code[match.end() : close], ","):
                words = re.findall(r"[A-Za-z_]\w*|\*", item)
                if words and words[-1] != "*":
                    params[words[-1]] = " ".join(words[:-1])
            return params
        at = close + 1
    return None


def _source_stores(text: str) -> list[_Store]:
    """The global writes of a kernel source as the preprocessor keeps it (``text``, from
    :func:`_live_source`): each inline-PTX store, reduction, atomic and bulk or TMA copy into global memory
    (with the operand of its address) and each C++ store through a cast pointer.

    A write may write ``out`` unless its address is formed from another pointer parameter of the
    ``__global__`` function (a workspace: ``partials``, ``tail_sums``, ``tensormap_workspace``, ...) or from
    a local pointer whose every definition is; every write may when the function has no ``OUT_PARAM``.

    Tail splits: when the function takes ``TAIL_SPLITS_PARAM`` and never writes it, only a plan with tail
    splits reaches a write in a braced ``if`` / ``else`` block whose condition is false for
    ``tail_splits == 1``, given the names and slots (``name[k]``) that are 0 on such a plan: a greatest
    fixed point of the names whose every write is a plain ``name = value`` that is 0 where a plan without
    tail splits runs it (a name written in any other way, by an ``asm`` output, through its address, at a
    non-constant index, passed whole to a call, or a parameter, is not one).  The source's own protocol is
    taken as given: a variable or slot is read after one of its writes, and distinct names do not alias."""
    code = _C_COMMENT.sub(
        lambda m: (
            m.group(0) if m.group(0)[0] in "\"'" else re.sub(r"[^\n]", " ", m.group(0))
        ),
        text,
    )
    starts = [0] + [m.end() for m in re.finditer(r"\n", code)]
    # Blocks (parent, guard: (condition, truth it needs) pairs), statements and block headers.
    blocks: list[tuple[int, tuple[tuple[str, bool], ...]]] = [(-1, ())]
    statements: list[tuple[int, int, int]] = []
    headers: list[tuple[int, int]] = []
    chains: dict[int, list[str] | None] = {}
    follows: dict[int, list[str] | None] = {}
    stack, start, depth = [0], 0, 0
    for match in _C_STRUCTURE.finditer(code):
        token, at = match.group(0), match.start()
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth != 0 or token[0] in "\"'":
            continue
        elif token == "{":
            header = code[start:at].strip()
            headers.append((start, at))
            parent, chain = stack[-1], chains.get(stack[-1])
            guard: tuple[tuple[str, bool], ...] = ()
            follow = None
            head = re.match(r"(else\s+)?if\s*(?:constexpr\s*)?\(", header)
            if head is not None and _closing(header, head.end() - 1) == len(header) - 1:
                condition = header[head.end() : -1]
                if head.group(1) is None:
                    guard, follow = ((condition, True),), [condition]
                elif chain is not None:
                    guard = tuple((c, False) for c in chain) + ((condition, True),)
                    follow = [*chain, condition]
            elif header == "else" and chain is not None:
                guard = tuple((c, False) for c in chain)
            blocks.append((parent, guard))
            chains[parent] = None
            follows[len(blocks) - 1] = follow
            stack.append(len(blocks) - 1)
            start = at + 1
        elif token == "}" and len(stack) > 1:
            if code[start:at].strip():
                statements.append((start, at, stack[-1]))
            closed = stack.pop()
            chains[stack[-1]] = follows.get(closed)
            start = at + 1
        elif token == ";":
            statements.append((start, at, stack[-1]))
            chains[stack[-1]] = None
            start = at + 1
    params = _kernel_params(code)
    pointer_params = {n for n, kind in (params or {}).items() if "*" in kind}
    # Every plain assignment (value, block), the names written any other way, local pointers' definitions.
    assigned: dict[str, list[tuple[str, int]]] = {}
    tainted: set[str] = set(params or ())
    pointers: dict[str, list[str]] = {}
    pieces = [(code[s:e], b, False) for s, e, b in statements]
    pieces += [(code[s:e], -1, True) for s, e in headers]
    owns: list[int] = []
    for piece, block, header in pieces:
        asm = None if header else _ASM_HEAD.match(piece)
        if asm is not None:
            parts = _top_level_split(
                piece[asm.end() : _closing(piece, asm.end() - 1)], ":"
            )
            tainted.update(
                re.findall(r"[A-Za-z_]\w*", parts[1] if len(parts) > 1 else "")
            )
            owns.append(-1)
            continue
        simple = None if header else _C_ASSIGN.match(piece)
        own = -1
        if simple is not None:
            target = re.sub(r"\s+", "", simple.group(2))
            assigned.setdefault(target, []).append((simple.group(3), block))
            if "*" in simple.group(1):
                pointers.setdefault(target, []).append(simple.group(3))
            own = simple.start(2)
        for write in _C_WRITE.finditer(piece):
            if write.group(2) is None or write.start(2) != own:
                tainted.add(write.group(1) or write.group(2))
        tainted.update(m.group(1) for m in _C_ADDRESS.finditer(piece))
        tainted.update(_call_arguments(piece))
        if not header:
            tainted.update(m.group(1) for m in _C_CONSTRUCT.finditer(piece))
        owns.append(own)
    # A slot (name[k]) counts only while its name is used at constant indices alone (but its definition).
    slots = {name.split("[")[0] for name in assigned if "[" in name}
    if slots:
        use = re.compile(
            r"\b(" + "|".join(map(re.escape, sorted(slots))) + r")\b(\s*\[\s*\d+\s*\])?"
        )
        for (piece, _, _), own in zip(pieces, owns):
            for match in use.finditer(piece):
                if match.group(2) is None and match.start() != own:
                    tainted.add(match.group(1))
        tainted.update(name for name in slots if len(assigned.get(name, ())) > 1)

    def base(expression: str, seen: frozenset = frozenset()) -> str | None:
        """The pointer parameter ``expression`` is formed from, or None when not known."""
        rest = expression.strip()
        while rest:
            cast = re.match(
                r"(?:reinterpret_cast|static_cast|const_cast)\s*<[^<>]*>\s*\(", rest
            )
            if cast is not None:
                rest = rest[cast.end() : _closing(rest, cast.end() - 1)].strip()
                continue
            paren = re.match(r"\(\s*([A-Za-z_][\w\s]*?)\s*(\**)\s*\)", rest)
            if paren is not None and (
                paren.group(2) or set(paren.group(1).split()) <= _C_CAST_WORDS
            ):
                rest = rest[paren.end() :].strip()
                continue
            if rest[0] in "&*":
                rest = rest[1:].strip()
                continue
            if rest[0] == "(":
                rest = rest[1 : _closing(rest, 0)].strip()
                continue
            break
        word = re.match(r"[A-Za-z_]\w*", rest)
        if word is None:
            return None
        name = word.group(0)
        if params is not None and name in params:
            return name if name in pointer_params else None
        definitions = pointers.get(name)
        if name in seen or not definitions or len(definitions) != len(assigned[name]):
            return None
        found = {base(d, seen | {name}) for d in definitions}
        return found.pop() if len(found) == 1 else None

    def may_write_out(expression: str | None) -> bool:
        if params is None or OUT_PARAM not in params or expression is None:
            return True
        return base(expression) in (None, OUT_PARAM)

    # The names that are 0 on a plan without tail splits (greatest fixed point), and the blocks it skips.
    dead: set[int] = set()
    if (
        params is not None
        and TAIL_SPLITS_PARAM in params
        and TAIL_SPLITS_PARAM not in assigned
        and not any(
            TAIL_SPLITS_PARAM in (w.group(1), w.group(2))
            for piece, _, _ in pieces
            for w in _C_WRITE.finditer(piece)
        )
    ):
        zero = {
            n for n in assigned if n not in tainted and n.split("[")[0] not in tainted
        }
        while True:
            env = dict.fromkeys(zero, 0)
            env[TAIL_SPLITS_PARAM] = 1
            dead = set()
            for index, (parent, guard) in enumerate(blocks):
                if parent in dead or any(
                    _c_value(c, env) == int(not truth) for c, truth in guard
                ):
                    dead.add(index)
            keep = {
                n
                for n in zero
                if all(b in dead or _c_value(v, env) == 0 for v, b in assigned[n])
            }
            if keep == zero:
                break
            zero = keep

    stores: list[_Store] = []
    for first, end, block in statements:
        piece = code[first:end]
        lead = first + len(piece) - len(piece.lstrip())
        lines = (bisect.bisect_right(starts, lead), bisect.bisect_right(starts, end))
        split_only = block in dead
        asm = _ASM_HEAD.match(piece)
        if asm is not None:
            parts = _top_level_split(
                piece[asm.end() : _closing(piece, asm.end() - 1)], ":"
            )
            template = "".join(m.group(1) for m in _PTX_STRING.finditer(parts[0]))
            operands: list[str | None] = []
            for part in parts[1:3]:
                for item in _top_level_split(part, ","):
                    if not item.strip():
                        continue
                    open_ = item.find("(")
                    close = _closing(item, open_) if open_ >= 0 else -1
                    operands.append(item[open_ + 1 : close] if close > open_ else None)
            for write in _PTX_WRITE.finditer(template):
                nbytes = _ptx_write_bytes(write.group(1), write.group(2).split(".")[1:])
                if nbytes == 0:
                    continue
                address = re.match(r"[^\[;]*\[\s*%(\d+)", template[write.end() :])
                index = int(address.group(1)) if address is not None else -1
                expression = operands[index] if 0 <= index < len(operands) else None
                stores.append(
                    _Store(*lines, nbytes, may_write_out(expression), split_only)
                )
            continue
        for nbytes, expression in _cxx_writes(piece):
            stores.append(_Store(*lines, nbytes, may_write_out(expression), split_only))
    return stores


@functools.cache
def _build_stores(name: str) -> tuple[_Store, ...] | None:
    """The global writes (:func:`_source_stores`) of the kernel sources of the build ``name`` (a
    ``build.json`` entry: its ``*_kernel.cu`` sources) as it compiles them (the ``-D`` defines of the
    architecture's and the entry's nvcc flags, ``__CUDA_ARCH__`` of its architecture; a condition the
    reader cannot evaluate keeps every branch); None when the entry or a source cannot be read."""
    entry = libraries_by_name().get(name)
    if entry is None:
        return None
    arch = entry["arch"]
    defines = {
        "__CUDACC__": "1",
        "__NVCC__": "1",
        "__CUDA_ARCH__": str(int(arch[3:6]) * 10),
    }
    for flag in [*manifest()["arch_flags"].get(arch, []), *entry["nvcc_flags"]]:
        match = _DEFINE_FLAG.match(flag)
        if match:
            defines[match.group(1)] = "1" if match.group(2) is None else match.group(2)
    sources = [s for s in entry["sources"] if s.endswith("_kernel.cu")] or list(
        entry["sources"]
    )
    stores: list[_Store] = []
    for relative in sources:
        try:
            text = (_PACKAGE_DIR / relative).read_text(encoding="utf-8")
        except OSError:
            return None
        stores += _source_stores(_live_source(text, dict(defines)))
    return tuple(stores)


@functools.cache
def build_store_bytes(name: str, tail_splits: bool = False) -> int:
    """The bytes the build ``name`` (a ``build.json`` entry) writes to ``out`` at a time: the widest global
    store, reduction or atomic, or bulk / TMA copy into global memory (16, the alignment it needs), of its
    kernel sources (:func:`_build_stores`) that may write ``out`` (the ``OUT_PARAM`` buffer, not a
    workspace) and that a plan reaches: with tail splits (``tail_splits``, ``plan["tail_splits"] > 1``)
    or without.  ``C_STORE_MAX`` when the entry or a source cannot be read, or no such store is found.
    The base and the pitches of an ``out`` the build writes must be aligned to it (module docstring,
    output alignment)."""
    widths = [
        store.nbytes
        for store in _build_stores(name) or ()
        if store.out and (tail_splits or not store.split_only)
    ]
    return max(widths, default=0) or C_STORE_MAX


def stage_store_bytes(
    name: str, stage: str, arch: str, tail_splits: bool = False
) -> int:
    """:func:`build_store_bytes` of the build that ``stage`` of route ``name`` binds on ``arch``, on a plan
    with tail splits (``tail_splits``) or without."""
    binding = stage_binding(name, stage, arch)
    return build_store_bytes(
        library_name(binding["program"], arch, binding["specializations"]), tail_splits
    )


def _wgrad_store_bytes(
    route: str,
    stage: str,
    reduce_route: str,
    plan: dict[str, Any],
    arch: str,
    reduce_stage: str = TAIL_REDUCE,
) -> int:
    """The widest store that may write the ``out`` of a weight-gradient overwrite on ``plan``: of ``stage``
    of ``route`` and, on a plan with a tail reduce, of the tail reduce ``reduce_stage`` of ``reduce_route``
    (module docstring, output alignment)."""
    widest = stage_store_bytes(route, stage, arch, tail_splits=plan["tail_splits"] > 1)
    if plan["tail_reduce_grid"] is not None:
        widest = max(
            widest,
            stage_store_bytes(reduce_route, reduce_stage, arch, tail_splits=True),
        )
    return widest


def _accumulate_aligned(out: torch.Tensor) -> bool:
    """Whether the base, the row pitch and (more than one expert) the expert pitch of ``out`` are
    ``ACC_ALIGN``-byte aligned, as the accumulate builds need."""
    size = out.element_size()
    if int(out.data_ptr()) % ACC_ALIGN or int(out.stride(1)) * size % ACC_ALIGN:
        return False
    return out.shape[0] <= 1 or int(out.stride(0)) * size % ACC_ALIGN == 0


def _out_aligned(out: torch.Tensor, align: int) -> bool:
    """Whether the base of ``out`` and the pitch of each of its dimensions but the last (the row pitch; the
    expert pitch of a weight gradient of more than one expert: no launch reads a single expert's,
    ``_expert_pitch``) are ``align``-byte aligned: what a build that writes ``align`` bytes at a time needs
    of ``out`` (module docstring, output alignment).  A meta tensor has no address: its storage counts as
    aligned, its storage offset as the base."""
    size = out.element_size()
    base = int(out.storage_offset()) * size if out.is_meta else int(out.data_ptr())
    pitches = out.stride()[:-1]
    if out.dim() == 3 and out.shape[0] <= 1:
        pitches = pitches[1:]
    return base % align == 0 and all(
        int(stride) * size % align == 0 for stride in pitches
    )


def _storage_class(out: torch.Tensor) -> int | None:
    """The storage class of a weight gradient's ``out`` that a ``k512_tile_rules`` rule's ``"align"`` key
    names (:func:`wgrad_k512_rule`): ``ACC_ALIGN`` where the accumulate builds can add into it
    (:func:`_accumulate_aligned`: its base, row pitch and expert pitch ``ACC_ALIGN``-byte aligned, as a
    dense ``out`` or a view 32 bytes in), else ``F32_OUT_ALIGN`` where they are ``F32_OUT_ALIGN``-byte
    aligned (:func:`_out_aligned`: a view 16 bytes in, a row pitch 16 bytes over ``K``), else None."""
    if _accumulate_aligned(out):
        return ACC_ALIGN
    if _out_aligned(out, F32_OUT_ALIGN):
        return F32_OUT_ALIGN
    return None


def _expert_pitch(t: torch.Tensor) -> int:
    """The expert pitch the programs take for ``t`` (``[E, N, K]``): ``t.stride(0)``, or 0 for a single fp32
    expert whose pitch is not a multiple of 16 bytes.  No launch reads the pitch of a single expert (expert
    0 starts at the base), and the TMA descriptor of C that the 512-wide k tile's fp32 builds take needs
    every stride on a multiple of 16 bytes."""
    pitch = int(t.stride(0))
    if t.shape[0] == 1 and t.dtype == torch.float32 and pitch * t.element_size() % 16:
        return 0
    return pitch


def _off32_fits(route: str, stage: str, alt: str, arch: str) -> bool:
    """Whether route ``route`` serves stage ``alt`` on ``arch`` with a program that takes the split-tail
    buffers of ``stage``'s program (``F32_OFF32_STAGES``).  Whether its stores fit ``out`` is read after
    (:func:`stage_store_bytes`): where they do not, it writes through the scratch."""
    if not stage_served(route, alt, arch):
        return False
    keys = {("buffer", "tail_sums"), ("buffer", "tail_tickets"), ("buffer", "partials")}
    progs = [stage_binding(route, s, arch)["program"] for s in (stage, alt)]
    tails = [{tuple(item) for item in PROGRAMS[p]["arg_plan"]} & keys for p in progs]
    return tails[0] == tails[1]


def _accumulate_c4(out: torch.Tensor) -> bool:
    """Whether ``out`` is an f32 tensor whose base is ``ACC_C4_ALIGN[0]``-byte and whose row pitch and (more
    than one expert) expert pitch are ``ACC_C4_ALIGN[1]``-byte aligned, as the unaligned-C accumulate builds
    need."""
    if out.dtype != torch.float32:
        return False
    base, pitch = ACC_C4_ALIGN
    size = out.element_size()
    if int(out.data_ptr()) % base or int(out.stride(1)) * size % pitch:
        return False
    return out.shape[0] <= 1 or int(out.stride(0)) * size % pitch == 0


def _warn_once(key: str, message: str) -> None:
    """A ``UserWarning`` naming the caller's frame, the first time ``key`` warns in this process."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, UserWarning, stacklevel=_caller_stacklevel())


# The route of a weight-gradient preparation, read once per call signature (module docstring, the route memo):
# :func:`_wgrad_route` reads host-known values only, and :func:`_wgrad_route_memo` keeps its record for the
# signature.
_WGRAD_ROUTE_MEMO_MAX = 256
_wgrad_route_memo_entries: dict[tuple[Any, ...], Any] = {}
_wgrad_route_memo_lock = threading.Lock()
# The module names the route reads that a caller (a test) may replace: a replaced function is another signature.
_WGRAD_ROUTE_READS = (
    "select_wgrad_tile",
    "select_module",
    "select_wgrad_stage",
    "wgrad_split_all",
    "split_all_tail",
    "_bound_route",
    "wgrad_det_copy_rule",
    "wgrad_det_copy",
    "wgrad_det_copy_stage",
    "wgrad_accumulate_mode",
    "_composed_overwrite_named",
    "wgrad_det_copy_overwrite",
    "wgrad_det_copy_overwrite_stage",
    "wgrad_unordered_tail",
    "wgrad_ordered_tail",
    "wgrad_queue_rule",
    "stage_served",
    "stage_binding",
    "acc_library_loadable",
    "prebuilt_path",
    "_jit_cuda_version",
    "plan_wgrad",
    "_wgrad_store_bytes",
)


def clear_prepare_memo() -> None:
    """Forget every route the weight-gradient preparation keeps (module docstring, the route memo).  A caller that
    changes the host plan constants in place (a nested dict or list), the program registry or a loader rule after a
    preparation calls this; a caller that replaces a value of the constants or a module function need not."""
    with _wgrad_route_memo_lock:
        _wgrad_route_memo_entries.clear()


def _wgrad_route(
    c: dict[str, Any],
    arch: str,
    sms: int,
    sum_m: int,
    num_groups: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    accumulate: bool,
    acc_aligned: bool,
    acc_c4: bool,
    out_cls: int | None,
    store_cls: int | None,
    m_begin: torch.Tensor | None,
) -> tuple[Any, ...]:
    """The route of :func:`_prepare_wgrad` for a call: its tile, route, stages, copy rules, tail form, plan and (an
    overwrite of at least one row) the widest store its stages make into ``out``.  It reads host-known values only:
    the host plan constants ``c``, the architecture and SM count, the shape, the output dtype, ``accumulate``,
    whether an accumulate's ``out`` is ``ACC_ALIGN``-byte aligned (``acc_aligned``) or else of ``ACC_C4_ALIGN``
    (``acc_c4``, :func:`_accumulate_c4`), an overwrite's storage class (``out_cls``, :func:`_out_class`), the storage
    class of ``out`` that a ``k512_tile_rules`` rule reads (``store_cls``, :func:`_storage_class`) and whether an
    ``m_indptr`` row table is given (``m_begin``)."""
    block_n = int(c["block_n"])
    # A k512_tile_rules rule reads host-known values only (module docstring): the shape, the device and the
    # storage class of out (its base and pitches, store_cls).
    tile_k = select_wgrad_tile(
        k,
        arch,
        sum_m,
        num_groups,
        c,
        n=n,
        out_dtype=_DTYPE_NAMES[out_dtype],
        output="accumulate" if accumulate else _DTYPE_NAMES[out_dtype],
        sm_count=sms,
        align=store_cls,
        c4=acc_c4,
    )
    if n % block_n or k % tile_k:
        raise ValueError(
            f"wgrad needs N % {block_n} == 0 and K % {tile_k} == 0 (got N={n}, K={k})"
        )
    name = select_module(
        "wgrad", arch, out_dtype=_DTYPE_NAMES[out_dtype], tile_k=tile_k
    )
    main_stage, wave = select_wgrad_stage(
        name, k, tile_k, arch, c, sum_m=sum_m, num_groups=num_groups, n=n
    )
    # Fewer tiles than SM pairs on split_all_archs: every SM pair, every tile split, main_linef
    # (wgrad_split_all, as in the deterministic package).
    split_all = wgrad_split_all(
        name,
        n,
        k,
        tile_k,
        main_stage,
        arch,
        sms,
        c,
        sum_m=sum_m,
        num_groups=num_groups,
    )
    if split_all:
        main_stage = LINEF_STAGE
    k256_tail = main_stage == "main_halves_k256t"
    # The route whose tail-reduce stage sums a two-launch split tail: a k256-tail stage's split tail is
    # the 256-wide k tile's, summed by the tail-reduce stage of that tile's route.
    tail_name = (
        select_module(
            "wgrad",
            arch,
            out_dtype=_DTYPE_NAMES[out_dtype],
            tile_k=K256_TAIL_TILE_K,
        )
        if k256_tail
        else name
    )
    # The stages and the plan are the routes'; an m_indptr row table binds their lead twins, the
    # main stage's and a two-launch tail reduce's alike (module docstring, row tables).
    bound_route = _bound_route(name, m_begin, arch)
    # An accumulate that a det_copy_accumulate_rules rule names binds the deterministic copies, with the
    # deterministic package's two-launch split tail (module docstring, accumulate mode).  The builds that
    # must load are those of the routes the launch binds.  The rule names the copy (the queue walk's or
    # the selected stage's): no queue_walk rule is read for it.  Only an accumulate reads the rules, and
    # only an accumulate that a rule names asks whether its copies load (wgrad_det_copy reads the same
    # rule).
    copy_rule = (
        wgrad_det_copy_rule(
            main_stage,
            _DTYPE_NAMES[out_dtype],
            arch,
            sms,
            num_groups,
            c,
            total_rows=sum_m,
            n=n,
            k=k,
        )
        or _bf16_det_copy_rule(
            main_stage,
            _DTYPE_NAMES[out_dtype],
            arch,
            sms,
            num_groups,
            c,
            total_rows=sum_m,
        )
        if accumulate
        else None
    )
    det_copy = copy_rule is not None and wgrad_det_copy(
        bound_route,
        _bound_route(tail_name, m_begin, arch),
        main_stage,
        tile_k,
        arch,
        aligned=acc_aligned,
        constants=c,
        output=_DTYPE_NAMES[out_dtype],
        sm_count=sms,
        num_groups=num_groups,
        total_rows=sum_m,
        n=n,
        k=k,
    )
    # An overwrite that a det_copy_overwrite_rules rule names binds the deterministic copies of the
    # overwrite builds, with the deterministic package's two-launch split tail summed by this package's
    # tail reduce at the 512-wide k tile (module docstring, overwrite copies).  The rule names the copy
    # (the deterministic package's stage of the call): no queue_walk rule and no off-32 stage is read.
    # A composed accumulate of the "alignment" reason writes its overwrite into a contiguous scratch
    # (storage class ACC_ALIGN) and binds the same copies where a rule with a true OVERWRITE_RULE_COMPOSED
    # key names that overwrite; it reads the rules only where such a rule names the arch, the SM count and
    # the output and holds the group count, the rows, N and K (_composed_overwrite_named).  Any other
    # accumulate reads no overwrite rule.
    # The route, the tile, the stage and the plan of an accumulate that binds no copy are the overwrite's
    # (the twin's); only the binding differs (module docstring, accumulate mode).  The builds that must load
    # are those of the route the launch binds (its lead twin for an m_indptr row table).  A
    # composed_accumulate_rules rule reads the host-known shape, as a queue_walk rule does.  An out the
    # accumulate builds cannot take binds the unaligned-C build where it can (an f32 out of ACC_C4_ALIGN,
    # acc_c4).  Read once here; the plan records it below.
    mode, reason = "off", None
    acc_suffix = ACC_SUFFIX
    if det_copy:
        mode = "fused"
    elif accumulate:
        mode, reason = wgrad_accumulate_mode(
            bound_route,
            main_stage,
            tile_k,
            arch,
            aligned=acc_aligned,
            c4=acc_c4,
            constants=c,
            output=_DTYPE_NAMES[out_dtype],
            sm_count=sms,
            num_groups=num_groups,
            total_rows=sum_m,
            n=n,
            k=k,
        )
        if not acc_aligned:
            acc_suffix = ACC_SUFFIX + ACC_C4_SUFFIX
    composed = reason == "alignment" and _composed_overwrite_named(
        c, arch, sms, _DTYPE_NAMES[out_dtype], num_groups, sum_m, n, k
    )
    ovw_rule = (
        None
        if accumulate and not composed
        else wgrad_det_copy_overwrite(
            bound_route,
            main_stage,
            tile_k,
            arch,
            align=ACC_ALIGN if composed else out_cls,
            constants=c,
            output=_DTYPE_NAMES[out_dtype],
            sm_count=sms,
            num_groups=num_groups,
            total_rows=sum_m,
            n=n,
            k=k,
            composed=composed,
        )
    )
    ovw_copy = ovw_rule is not None
    # The 512-wide k tile's programs finish their split tail in the same launch (they
    # take ``tail_sums`` and ``tail_tickets``): in slot order (``ordered_tail_archs``,
    # the shipped builds) or with unordered reductions (``unordered_tail_archs``, an
    # empty list).  The deterministic programs' split tail (and the deterministic
    # copies') is summed in order by the tail-reduce stage, a second launch.
    unordered = wgrad_unordered_tail(tile_k, arch, c)
    ordered = wgrad_ordered_tail(tile_k, arch, c)
    if unordered and ordered:
        raise ValueError(
            f"cake_moe_grouped_gemm_nondet_train_prepare_wgrad: {arch} is listed in both "
            "ordered_tail_archs and unordered_tail_archs of the host plan constants; a weight "
            "gradient takes one tail form"
        )
    if det_copy or ovw_copy:
        unordered = ordered = False
    one_launch = unordered or ordered
    reduce_name = None
    reduce_stage = (
        TAIL_REDUCE_ACC if det_copy else TAIL_REDUCE_ST if ovw_copy else TAIL_REDUCE
    )
    reduce_threads = 0
    if not one_launch:
        reduce_name = tail_name
        if not stage_served(reduce_name, reduce_stage, arch):
            raise ValueError(
                f"cake_moe_grouped_gemm_nondet_train_prepare_wgrad: the {tile_k}-wide k tile on "
                f"{arch} takes the two-launch split tail (the architecture is in neither "
                "ordered_tail_archs nor unordered_tail_archs), but route "
                f"{reduce_name!r} serves no tail_reduce stage there; list {arch} in "
                "ordered_tail_archs"
            )
        reduce_program = PROGRAMS[
            stage_binding(reduce_name, reduce_stage, arch)["program"]
        ]
        reduce_threads = int(reduce_program["launch"]["block"][0])
    bound_reduce = (
        None if reduce_name is None else _bound_route(reduce_name, m_begin, arch)
    )
    # The bound main build must take the split tail the host plans: slots and tickets for a
    # one-launch tail, fp32 partials for the two-launch tail reduce.  (A constants override
    # can list an architecture in neither list while its route binds a one-launch build
    # whose reduce route serves a ``tail_reduce`` stage: sm_107a's ``main_halves_k256t``.)
    copy_stage = wgrad_det_copy_stage(main_stage, copy_rule) if det_copy else None
    if ovw_copy:
        copy_stage = wgrad_det_copy_overwrite_stage(ovw_rule)
    checked = copy_stage if det_copy or ovw_copy else main_stage
    main_args = PROGRAMS[stage_binding(name, checked, arch)["program"]]["arg_plan"]
    takes_slots = any(tuple(item) == ("buffer", "tail_sums") for item in main_args)
    if takes_slots != one_launch:
        raise ValueError(
            f"cake_moe_grouped_gemm_nondet_train_prepare_wgrad: route {name!r} binds a "
            f"{'one-launch' if takes_slots else 'two-launch'} split-tail build for stage "
            f"{checked!r} on {arch}, but the host plan constants give it the "
            f"{'one-launch' if one_launch else 'two-launch'} tail (ordered_tail_archs / "
            "unordered_tail_archs)"
        )
    plan = plan_wgrad(
        sum_m=sum_m,
        num_groups=num_groups,
        n=n,
        k=k,
        tile_k=tile_k,
        sm_count=sms,
        reduce_threads=reduce_threads,
        k256_tail=k256_tail,
        split_all=split_all,
        split_tail=split_all_tail(arch, c) if split_all else None,
        unordered_tail=unordered,
        ordered_tail=ordered,
        constants=c,
    )
    if ovw_copy and ovw_rule["copy"] not in (main_stage, QUEUE_STAGE):
        # The off-32 stage of the deterministic package: its own wave mode (the queue walk keeps the
        # selected stage's, as the deterministic package binds it with the same plan).
        wave = str(ovw_rule["copy"]).startswith("main_wave")
    plan["wave_mode"] = int(c["wave_sync_mode"][arch]) if wave else 0
    if ovw_copy and ovw_rule.get(QUEUE_RULE_RASTER) is not None:
        # The deterministic package's queue rule's tile order for the call (module docstring, overwrite
        # copies).
        plan["raster_rows"] = int(ovw_rule[QUEUE_RULE_RASTER])
    plan["accumulate"] = mode
    if reason is not None:
        plan["accumulate_reason"] = reason
    # The queue walk (module docstring, the queue walk): the route's queue stage in place of the selected
    # one, with the same plan (the queue programs take no wave arguments).  A rule's optional bounds read
    # the host-known shape: sum_m (every row of g and x, for an m_indptr row table too) and N and K of
    # dW[e].
    fused = mode == "fused"
    queue_stage = QUEUE_STAGE + (acc_suffix if fused else "")
    # A deterministic copy's rule sets its queue walk (wgrad_det_copy_stage, wgrad_det_copy_overwrite_stage):
    # a call that binds a copy reads no queue_walk rule.
    queue_rule = (
        None
        if det_copy or ovw_copy
        else wgrad_queue_rule(
            main_stage,
            "accumulate"
            if fused and out_dtype == torch.float32
            else _DTYPE_NAMES[out_dtype],
            arch,
            sms,
            num_groups,
            c,
            total_rows=sum_m,
            n=n,
            k=k,
        )
    )
    queue = (
        not det_copy
        and not ovw_copy
        and queue_rule is not None
        and stage_served(name, queue_stage, arch)
        and (not fused or acc_library_loadable(bound_route, queue_stage, arch))
    )
    if queue and queue_rule.get(QUEUE_RULE_RASTER) is not None:
        # The rule's tile order (QUEUE_RULE_RASTER): the queue walk runs adjacent tile indices together.
        plan["raster_rows"] = int(queue_rule[QUEUE_RULE_RASTER])
    need = None
    if sum_m and not accumulate:
        # The widest store the bound stages make into out (module docstring, output alignment); whether out
        # holds it is read per call.
        if ovw_copy:
            need = _wgrad_store_bytes(
                bound_route, copy_stage, bound_reduce, plan, arch, reduce_stage
            )
        else:
            first = queue_stage if queue else main_stage
            need = _wgrad_store_bytes(bound_route, first, bound_reduce, plan, arch)
    return (
        tile_k,
        name,
        main_stage,
        wave,
        bound_route,
        det_copy,
        ovw_copy,
        mode,
        reason,
        unordered,
        ordered,
        one_launch,
        reduce_stage,
        reduce_threads,
        bound_reduce,
        copy_stage,
        plan,
        fused,
        queue_stage,
        queue,
        need,
        split_all,
        acc_suffix,
    )


def _wgrad_route_memo(
    c: dict[str, Any],
    arch: str,
    sms: int,
    sum_m: int,
    num_groups: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    accumulate: bool,
    acc_aligned: bool,
    acc_c4: bool,
    out_cls: int | None,
    store_cls: int | None,
    m_begin: torch.Tensor | None,
) -> tuple[Any, ...]:
    """:func:`_wgrad_route` for the call, read once per signature and kept (at most ``_WGRAD_ROUTE_MEMO_MAX``
    signatures, the oldest dropped first).  The signature is the call's values, the identity of every value of
    ``c`` and of each module function the route reads (``_WGRAD_ROUTE_READS``), and the sizes of ``PROGRAMS`` and
    ``ROUTES``; the entry holds those objects, so an identity it names is not reused while it is kept.  A call that
    raises keeps nothing.  Each call gets its own plan (its lists copied)."""
    held = tuple(c.values())
    reads = tuple(map(globals().__getitem__, _WGRAD_ROUTE_READS))
    key = (
        arch,
        sms,
        sum_m,
        num_groups,
        n,
        k,
        out_dtype,
        accumulate,
        acc_aligned,
        acc_c4,
        out_cls,
        store_cls,
        m_begin is not None,
        id(c),
        tuple(map(id, held)),
        tuple(map(id, reads)),
        len(PROGRAMS),
        len(ROUTES),
    )
    entry = _wgrad_route_memo_entries.get(key)
    if entry is None:
        route = _wgrad_route(
            c,
            arch,
            sms,
            sum_m,
            num_groups,
            n,
            k,
            out_dtype,
            accumulate,
            acc_aligned,
            acc_c4,
            out_cls,
            store_cls,
            m_begin,
        )
        with _wgrad_route_memo_lock:
            while len(_wgrad_route_memo_entries) >= _WGRAD_ROUTE_MEMO_MAX:
                del _wgrad_route_memo_entries[next(iter(_wgrad_route_memo_entries))]
            _wgrad_route_memo_entries[key] = (route, (c, held, reads))
    else:
        route = entry[0]
    plan = {
        name: list(value) if isinstance(value, list) else value
        for name, value in route[16].items()
    }
    return route[:16] + (plan,) + route[17:]


def _prepare_wgrad(
    g: torch.Tensor,
    x: torch.Tensor,
    offs: torch.Tensor,
    out: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    num_groups: Optional[int],
    *,
    accumulate: bool = False,
) -> CakeMoEGroupedGemmNondetLaunch:
    """The weight-gradient preparation of :func:`cake_moe_grouped_gemm_nondet_train_prepare_wgrad`."""
    _require_flag(
        accumulate, "accumulate", "cake_moe_grouped_gemm_nondet_train_prepare_wgrad"
    )
    if accumulate:
        _check_accumulate_out(
            out,
            out_dtype,
            {"g": g, "x": x, "offs": offs},
            "cake_moe_grouped_gemm_nondet_train_prepare_wgrad",
        )
    c = host_plan_constants()
    if g.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        raise ValueError("g and x must be bfloat16")
    if g.dim() != 2 or x.dim() != 2 or g.stride(1) != 1 or x.stride(1) != 1:
        raise ValueError(
            "g must be a [sum_m, N] tensor and x a [sum_m, K] tensor, both with unit "
            "stride along the last dimension"
        )
    sum_m, n = (int(v) for v in g.shape)
    sum_mx, k = (int(v) for v in x.shape)
    if sum_mx != sum_m:
        raise ValueError(f"g has {sum_m} rows but x has {sum_mx}")
    m_begin = None
    if num_groups is None:
        num_groups = int(offs.numel())
    else:
        offs, m_begin = _row_table(offs, int(num_groups))
    _check_offs(offs, num_groups)
    device = _check_device({"g": g, "x": x, "offs": offs})
    out_dtype = out_dtype or (out.dtype if out is not None else torch.bfloat16)
    if out_dtype not in _DTYPE_NAMES:
        raise ValueError(
            f"wgrad output dtype must be bfloat16 or float32, got {out_dtype}"
        )
    if out is None:
        out = torch.empty(num_groups, n, k, dtype=out_dtype, device=device)
    if (
        tuple(out.shape) != (num_groups, n, k)
        or out.dtype != out_dtype
        or out.stride(2) != 1
    ):
        raise ValueError(
            f"out must be a {_DTYPE_NAMES[out_dtype]} [{num_groups}, {n}, {k}] tensor "
            "with unit stride along K"
        )
    if out.device != device:
        raise ValueError("out must be on the device of the operands")
    # The kernels address C with 32-bit offsets over its whole span (an expert stride of 0 or a row
    # pitch above K included), so bound the span, not E times the expert stride; the binding also
    # takes each stride as a 32-bit value (a one-group out's expert stride adds nothing to the span).
    out_span = 1 + sum(
        (size - 1) * stride
        for size, stride in zip(out.shape, out.stride(), strict=True)
        if size > 0
    )
    if out_span > int(c["int32_elems"]) or max(out.stride()) > int(c["int32_elems"]):
        raise ValueError(
            "the output span exceeds the 32-bit element addressing of the kernel"
        )
    arch = arch_for(device)
    sms = sm_count(device)
    # The route (_wgrad_route): read once per call signature and kept (_wgrad_route_memo; module docstring, the
    # route memo).  Whether out is aligned for the accumulate builds (or of ACC_C4_ALIGN), an overwrite's storage
    # class and the storage class a k512_tile_rules rule reads are read here per call.
    acc_aligned = accumulate and _accumulate_aligned(out)
    (
        tile_k,
        name,
        main_stage,
        wave,
        bound_route,
        det_copy,
        ovw_copy,
        mode,
        reason,
        unordered,
        ordered,
        one_launch,
        reduce_stage,
        reduce_threads,
        bound_reduce,
        copy_stage,
        plan,
        fused,
        queue_stage,
        queue,
        need,
        split_all,
        acc_suffix,
    ) = _wgrad_route_memo(
        c,
        arch,
        sms,
        sum_m,
        num_groups,
        n,
        k,
        out_dtype,
        accumulate,
        acc_aligned,
        accumulate and not acc_aligned and _accumulate_c4(out),
        None if accumulate else _out_class(out),
        _storage_class(out),
        m_begin,
    )
    # The accumulate route read above (``mode``, ``reason``; module docstring, accumulate mode).
    if reason == "min_cuda":
        _warn_once(
            "accumulate_min_cuda",
            "cake_moe_grouped_gemm_nondet_train_prepare_wgrad(accumulate=True): the accumulate build of the "
            f"{main_stage} stage on {arch} is neither prebuilt nor buildable by the JIT shim's "
            "toolkit (not importable, CAKE_PPLX_DISABLE_JIT set, no nvcc, or below its build.json "
            "min_cuda), so the "
            "weight gradient is written to a "
            "scratch and added with out.add_ (the composed route, "
            'plan["accumulate"] == "composed"); this warning is issued once per process',
        )
    elif reason == "alignment":
        _warn_once(
            "accumulate_alignment",
            "cake_moe_grouped_gemm_nondet_train_prepare_wgrad(accumulate=True): out is not "
            f"{ACC_ALIGN}-byte aligned (base, row pitch or expert pitch) and no unaligned-C build "
            f"takes it (a float32 out with a {ACC_C4_ALIGN[0]}-byte base and {ACC_C4_ALIGN[1]}-byte "
            "row and expert pitch), so the weight "
            "gradient is written to a scratch and added with out.add_ (the composed route, "
            'plan["accumulate"] == "composed"); this warning is issued once per process',
        )
    if sum_m == 0:
        # No row: an overwrite stores exact zeros, an accumulate leaves out as it is (no launch, no add).
        return _finish("wgrad", name, plan, out, (), [], [], zero_fill=not accumulate)
    # An overwrite into an out its stages cannot store to (module docstring, output alignment): the
    # weight gradient is written into a contiguous scratch (as for a contiguous out) and copied into out.
    copied = False
    if ovw_copy and not accumulate:
        # The copy's own stores (the deterministic program's): into out where they fit it, else through the
        # scratch, as the deterministic package decides for the same program.  The route read ``need``, the
        # widest of them (_wgrad_route).
        copied = not _out_aligned(out, need)
    elif not accumulate:
        # The route read ``need``, the widest store of the first bound stage and the tail reduce
        # (_wgrad_route).
        first = queue_stage if queue else main_stage
        copied = not _out_aligned(out, need)
        tail = first == F32_OFF32_FROM and plan["tail_splits"] > 1
        tail = tail and out.dtype == torch.float32
        if copied and tail and _out_aligned(out, F32_OUT_ALIGN):
            # Off 32 bytes only, for main_halves' zeros: the architecture's F32_OFF32_STAGES stage
            # (16-byte stores of C, the same split tail, its own plan) for at most
            # F32_OFF32_MAX_GROUPS groups, else the route's queue walk (the bits of main_halves),
            # binds instead: into out where its stores fit it, else through the scratch.
            alt = F32_OFF32_STAGES.get(arch)
            fits = alt is not None
            fits = fits and num_groups <= F32_OFF32_MAX_GROUPS.get(arch, num_groups)
            if fits and _off32_fits(bound_route, first, alt, arch):
                main_stage, wave = alt, alt.startswith("main_wave")
                plan = plan_wgrad(
                    sum_m=sum_m,
                    num_groups=num_groups,
                    n=n,
                    k=k,
                    tile_k=tile_k,
                    sm_count=sms,
                    reduce_threads=reduce_threads,
                    k256_tail=alt == "main_halves_k256t",
                    unordered_tail=unordered,
                    ordered_tail=ordered,
                    constants=c,
                )
                plan["wave_mode"] = int(c["wave_sync_mode"][arch]) if wave else 0
                plan["accumulate"] = mode
            else:
                queue = stage_served(name, queue_stage, arch)
            first = queue_stage if queue else main_stage
            need = _wgrad_store_bytes(bound_route, first, bound_reduce, plan, arch)
            copied = not _out_aligned(out, need)
    # A split-all launch (wgrad_split_all) writes C only into an out ACC_ALIGN-byte aligned (base and row
    # pitch; the bf16 builds store C in 32-byte vectors): an overwrite into a less aligned out is written into
    # a contiguous scratch and copied into out, the same plan and bits; an accumulate there is composed.
    if split_all and not accumulate and not _out_aligned(out, ACC_ALIGN):
        copied = True
    grid_x, clusters, splits = plan["grid"][0], plan["clusters"], plan["tail_splits"]
    slots = _aligned_bytes(
        grid_x * int(c["tmap_slots_per_cta"]) * int(c["tmap_slot_bytes"]),
        device,
        "per-CTA descriptor slots",
    )
    workspaces: list = [slots]
    # The tensor the bound programs write: out, or on the composed route and for a copied overwrite
    # a contiguous scratch of its dtype (allocated here; from the graph's pool when the preparation runs
    # under capture).
    add_from = copy_from = None
    target = out
    if mode == "composed":
        add_from = target = torch.empty(
            num_groups, n, k, dtype=out.dtype, device=device
        )
    elif copied:
        copy_from = target = torch.empty(
            num_groups, n, k, dtype=out.dtype, device=device
        )
    c_view = _span_view(target)
    main_kwargs = dict(
        A=g,
        B=x,
        C=c_view,
        offs=offs,
        tensormap_workspace=slots,
        tail_splits=splits,
        raster_rows=plan["raster_rows"],
        num_groups=num_groups,
        sum_m=sum_m,
        N=n,
        K=k,
        ldc=int(target.stride(1)),
        stride_e=_expert_pitch(target),
        lda=int(g.stride(0)),
        ldb=int(x.stride(0)),
        wave_mode=plan["wave_mode"],
        grid=plan["grid"],
    )
    sizes: dict[str, int] = {}
    partials: Optional[torch.Tensor] = None
    if one_launch and splits > 1:
        # The split tail's slots and tickets: the current stream's, resolved per launch.
        sizes = {
            "tail_sums": plan["tail_sum_elems"],
            "tail_tickets": plan["tail_ticket_words"],
        }
    elif one_launch:
        # No split tail: one-element placeholders the kernel never touches.
        tail_sums = torch.zeros(1, dtype=torch.float32, device=device)
        tail_tickets = torch.zeros(1, dtype=torch.int32, device=device).view(
            torch.uint32
        )
        main_kwargs.update(tail_sums=tail_sums, tail_tickets=tail_tickets)
        workspaces += [tail_sums, tail_tickets]
    else:
        units = plan["num_tail"] * splits if splits > 1 else 0
        partials = torch.empty(
            max(units, 1) * int(c["cluster_m"]) * plan["tail_tile_k"],
            dtype=torch.float32,
            device=device,
        )
        main_kwargs["partials"] = partials
        workspaces.append(partials)
    if det_copy or ovw_copy:
        bound = copy_stage
    elif queue:
        bound = queue_stage
    else:
        bound = main_stage + acc_suffix if fused else main_stage
    if m_begin is not None:
        main_kwargs[M_BEGIN] = m_begin
    if arch == "sm_107a":
        gaddr_cand = (
            bound.removesuffix("_st") + "_gaddr_st"
            if bound.endswith("_st")
            else bound + "_gaddr"
        )
        if stage_served(bound_route, gaddr_cand, arch):
            bound = gaddr_cand
    stages = [bound]
    launches = [_bind(bound_route, bound, main_kwargs, arch, sizes=sizes)]
    if plan["tail_reduce_grid"] is not None:
        reduce_kwargs = dict(
            partials=partials,
            C=c_view,
            offs=offs,
            num_groups=num_groups,
            N=n,
            K=k,
            ldc=int(target.stride(1)),
            stride_e=_expert_pitch(target),
            num_clusters=clusters,
            tail_splits=splits,
            raster_rows=plan["raster_rows"],
            grid=plan["tail_reduce_grid"],
        )
        if m_begin is not None:
            reduce_kwargs[M_BEGIN] = m_begin
        stages.append(reduce_stage)
        launches.append(_bind(bound_reduce, reduce_stage, reduce_kwargs, arch))
    return _finish(
        "wgrad",
        name,
        plan,
        out,
        tuple(stages),
        launches,
        workspaces,
        add_from=add_from,
        copy_from=copy_from,
        bump_version=mode == "fused",
    )


def cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
    g: torch.Tensor,
    x: torch.Tensor,
    offs: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    num_groups: Optional[int] = None,
    *,
    accumulate: bool = False,
) -> CakeMoEGroupedGemmNondetLaunch:
    """Prepare ``dW[E, N, K] = grouped G[e].T @ X[e]`` (bf16 in; bf16 or fp32 out) with this package's programs.

    ``g``: ``[sum_m, N]`` bf16; ``x``: ``[sum_m, K]`` bf16; ``offs``: int32
    ``[E]`` device end offsets (``E = offs.numel()`` unless ``num_groups`` is
    given, in which case an ``m_indptr`` of ``E + 1`` entries is accepted too,
    whose first entry may be above 0: module docstring, row tables);
    ``N % 256 == 0`` and ``K`` a multiple of the selected k tile (256, or 512
    when it is chosen).  Empty groups produce exact zeros.  ``out_dtype``
    defaults to the dtype of ``out`` (bf16 when neither is given).

    With the 512-wide k tile a split tail is finished in the same launch by the
    ordered one-launch tail (``plan["ordered_tail"]`` and
    ``plan["tail_splits"] > 1``: each unit stores its fp32 partial to a slot of
    ``tail_sums`` and the tile's last unit sums the slots in slot order), but
    for a call a ``det_copy_overwrite_rules`` rule names, which runs this
    package's copy of the deterministic program and the ordered tail reduce
    (module docstring, overwrite copies); with the 256-wide k tile the
    deterministic program and its ordered tail reduce run.  Either way ``dW`` repeats bit for bit for the same inputs, shapes,
    device SM count and configuration, and no launch alerts under
    ``torch.use_deterministic_algorithms(True)`` (the alert serves only an
    architecture listed in ``unordered_tail_archs``: module docstring).

    ``accumulate=True`` adds instead: every launch computes
    ``out[e] <- out[e] + G[e].T @ X[e]`` into the caller's ``out`` (required, bf16
    or fp32; ``out_dtype`` None or ``out.dtype``; rows and experts that do not
    overlap, no memory shared with ``g``, ``x`` or ``offs``; ``ValueError``
    otherwise).  Empty groups are not written by this package's own fused builds
    (the deterministic copies add their exact zeros, as the composed route does),
    and no row (``sum_m == 0``) launches nothing and leaves ``out`` unchanged; an
    ``m_indptr`` slice with no row launches (on the composed route its add of
    zeros turns a ``-0.0`` of ``out`` into ``+0.0``: module docstring, row
    tables).
    ``plan["accumulate"]`` is ``"fused"`` (one launch of the stage's accumulate
    build, ``stages == (stage + ACC_SUFFIX,)``) or ``"composed"`` (the overwrite
    into a scratch of ``out.dtype`` owned by the launch, then ``out.add_``;
    ``plan["accumulate_reason"]`` says why; keep the launch alive while a graph
    that captured it may replay); every other plan key is the overwrite's
    (module docstring, accumulate mode).  Each ``launch()`` and each replay of a
    graph that captured it adds again.
    """
    return _prepare_wgrad(g, x, offs, out, out_dtype, num_groups, accumulate=accumulate)
