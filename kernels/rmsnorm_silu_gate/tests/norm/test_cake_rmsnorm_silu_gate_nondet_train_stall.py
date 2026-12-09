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

Stall regression of the Cake SiLU-gated RMSNorm training forward and the
non-deterministic (``nondet``) backward beside a kernel resident
on another stream (the concurrent-launch contract).

The forward runs the program of its architecture's band of rows per SM in
the table of the rows' class (``forward_class``, since version 0.2.21):
packed rows (row ``n`` at element ``128 n``, fewer than ``PACKED_ROWS``
rows) the table of their class (``PACKED_LAYOUT_FORWARD_BANDS``) where the
architecture has one, else ``FORWARD_BANDS``; other rows the table of their
refined class (``LAYOUT_FORWARD_BANDS``) where the architecture has one,
else the table of its parent class (``LAYOUT_PARENT``):
``PROJECTION_FORWARD_BANDS`` where ``x`` holds packed rows of more than one
head and ``z`` the gate columns of a wider projection,
``HEAD_MAJOR_FORWARD_BANDS`` for head-major rows on SM103 and SM107,
``SLICED_HEADS_FORWARD_BANDS`` for whole-token rows of more than one head
(``x`` and ``z`` both sliced from wider projections of at least 4 heads),
else ``STRIDED_FORWARD_BANDS`` (head-major rows on SM100, and a broadcast
over tokens that its band of packed rows does not run, below).  The rows of
this file's layouts have 16 heads or more (``REFINE_MIN_HEADS``), so a gate
sliced from a projection and ``x`` and ``z`` both sliced are of their
``_hi`` classes (``FORWARD_LAYOUT_CLASSES``); the other class tables of the
package run no layout of this file.
The plain forward
launches a grid of independent
CTAs, one 64-thread CTA per block of 8 rows.  Packed rows up to 4 rows per SM
on SM100 and 12 on SM103 run the 32-lane tiny forward, one 128-thread CTA per
block of 4 rows; packed rows from there up to 36 rows per SM on SM100 and
SM103, and up to 65 on SM107, run the tiny forward, one 128-thread CTA per
block of 8 rows.  Other layouts up to 12 rows per SM on SM100 and SM103
(59 on SM107) run the short forward, one 256-thread CTA per block of 16 rows
(with 64 SMs or more on SM100 and SM103, as with 148 or 152, fewer CTAs than
the SMs less 16; on SM107 with 205 SMs or more, as with 212 or 216, at most 4
CTAs per SM on all SMs but 16; fewer SMs do not keep these bounds at the end
of the band).  The pipelined forwards (the deterministic package's forward
programs with a gate that does not flush: ``fwd_pipe``, ``fwd_pipe_packed``
of packed rows on SM107, ``fwd_keep_pipe`` on SM100 and
``fwd_keep_pipe_packed`` on SM107 with ``x`` and ``z`` loaded with the L2's
default policy, ``fwd_layout_pipe`` with the per-layout L2 prefetch walk,
``fwd_layout_keep_pipe`` with both, on SM100 and SM107, since version
0.2.21 ``fwd_layout_xef_pipe`` and ``fwd_layout_znp2_pipe`` on SM100 and
SM103, ``fwd_layout_pipe`` with ``z`` loaded with the L2's default policy in
every row block or in the row blocks of the first half of the rows, and the
deterministic package's own forward builds, ``fwd_flush_pipe`` of packed
rows on SM100 and SM103, ``fwd_flush_pipe_packed`` of packed rows on SM107
and ``fwd_layout_flush_pipe`` on SM103 and SM107, with the grid rules of
``fwd_pipe``, ``fwd_pipe_packed`` and ``fwd_layout_pipe``) launch one
128-thread CTA per block of 16 rows below the deterministic package's cut of
rows per SM and from there whole waves of 6 CTAs per SM that each walk at
most 2 blocks (the cut of the architecture: on rows the kernel reads as
packed 5600 on SM103 and 8192 on SM100 and SM107; on other rows of a
pipelined forward of rows of any layout, ``x`` or ``z`` broadcast over
tokens, one token, projection or head-major rows, 500 on SM100 and 400 on
SM103 and SM107); the mid
forward launches whole waves of 6 CTAs per SM that each walk at most 2 blocks
of 16 rows; the long and the
extra-long forward launch whole waves of 3 CTAs per SM that each walk at most
6 blocks of 32 rows.  Their bands past the tiny forwards' or the short
forward's: packed rows on SM100 run ``fwd_keep_pipe`` up to 85 rows per SM,
the mid forward up to 160, the long forward up to 400, the extra-long
forward up to 520 and ``fwd_pipe`` past it (until version 0.2.17 up to 6500,
and the mid forward past it); on SM103 the mid forward up to 240, the
extra-long forward up to 600, ``fwd_pipe`` up to 6000, the mid forward up to
8192 and ``fwd_pipe`` past it; on SM107 the mid forward up to 175, the
extra-long forward up to 280, ``fwd_pipe_packed`` up to 8192 and
``fwd_keep_pipe_packed`` past it.  A call of ``x`` or ``z`` broadcast over
more than one token runs ``fwd_pipe`` where its band runs ``fwd_keep_pipe``,
and the band of ``STRIDED_FORWARD_BANDS`` where its band runs a forward of
packed rows at their linear offsets (a tiny forward, ``fwd_pipe_packed`` or
``fwd_keep_pipe_packed``).  Projection rows (of more than one head) on SM100
run the mid forward up to 140 rows per SM, the long forward up to 400, the
extra-long forward up to 599, ``fwd_layout_pipe`` up to 2000,
``fwd_layout_keep_pipe`` up to 3000 and the plain forward past it; on SM103
the mid forward up to 250, the extra-long forward up to 623,
``fwd_layout_pipe`` up to 2000 and the plain forward past it; on SM107
``fwd_layout_keep_pipe`` up to 300, the mid forward up to 442,
``fwd_layout_pipe`` up to 2999 and ``fwd_layout_keep_pipe`` past it.
Head-major rows on SM107 run ``fwd_layout_keep_pipe`` up to 100 rows per SM,
the mid forward up to 480 and the plain forward past it.  The rows of
``STRIDED_FORWARD_BANDS`` on SM100 run the mid
forward up to 140 rows per SM, the long forward up to 400, the extra-long
forward up to 700 and the plain forward past it; on SM103 the mid forward up
to 250, the extra-long forward up to 700 and the plain forward past it; on
SM107 the mid forward up to 480 and the plain forward past it.  Whole-token
rows of more than one head (``SLICED_HEADS_FORWARD_BANDS``, version 0.2.20)
run those bands but on SM100 the extra-long forward up to 600 and
``fwd_layout_pipe`` from 601 to 2000 rows per SM, on SM103 the extra-long
forward up to 630 and ``fwd_layout_pipe`` from 631 to 1850, and on SM107
``fwd_layout_pipe`` from 481 to 1001.  These are version 0.2.20's bands.
Since version 0.2.21 the tables of the classes of this file's layouts move
some of them on SM100 and SM103 to ``fwd_flush_pipe``,
``fwd_layout_flush_pipe``, ``fwd_layout_xef_pipe``, ``fwd_layout_znp2_pipe``
or ``fwd_layout_pipe``, and on SM107 to ``fwd_flush_pipe_packed``,
``fwd_layout_flush_pipe``, ``fwd_layout_keep_pipe`` or ``fwd_layout_pipe``
(the README's "What moved").  The tests read every band from the registry's
tables.

The backward runs the program of its architecture's ``BACKWARD_BANDS`` band
of the weight gradient's dtype (a call without a weight gradient takes the
BF16 bands).  A small-row backward, up to a count of rows, is one cluster of
16 CTAs, scheduled together on the SMs of one GPC, whose CTAs each wait for
the other CTAs' FP32 partials of their columns and finish them in a fixed
order, with no workspace: the short backward of a BF16 weight gradient
(256-thread CTAs of 16-row blocks, 6144 bytes of dynamic
shared memory each) and the exact tiny backward (512-thread CTAs of 4 teams
of 8-row blocks, 19584 bytes each).  The chunked backwards (the static
backward of an FP32 weight gradient on SM100 and SM103, which since version
0.2.21 no band runs, and in version 0.2.20 ran past 64 and up to 128 rows per
SM; the static and the claimed backward of a BF16 weight gradient, which no
band runs) cut the rows into
blocks of 8 rows and the blocks into ``C = ceil(blocks / B)`` chunks of
``B = max(1, ceil(blocks / 8192))`` consecutive blocks, and launch
``G = min(C, 8 * SMs)`` CTAs of 128 threads, at most one wave (8 CTAs per
SM).  A static backward (the call role) runs the rows up to a few row blocks
a CTA of that grid; its CTA ``b`` runs the chunks ``b``, ``b + G``, ...  The
claimed backward's CTAs claim runs of consecutive chunks from the workspace's
claim counter, in halving rounds
and then single chunks, each CTA its next run as the last block of its
current run starts, so a CTA that starts late takes fewer chunks (one that
becomes resident after every run was claimed takes none).  Each CTA of a
chunked backward adds the FP32 weight-gradient partials of its chunks exactly
into 64-bit integer windows of the workspace and takes a ticket on the
arrival word; whichever CTA arrives last rounds the exact sum once into
``dw``, and no CTA waits for another.  The row-claims backwards of a BF16
weight gradient cut the rows into blocks of 16 rows and launch
``G = min(blocks, ctas_per_sm * SMs)`` CTAs of 256 threads; past one wave the
CTAs claim the blocks from the workspace's claim counter, so a CTA that
starts late takes fewer blocks; each CTA adds its FP32 column sums into 4
FP32 replicas of the workspace with FP32 atomic adds and takes a ticket, and
the CTA that arrives last sums the replicas in FP32 and rounds the sum into
``dw``.  The fused backward (``bwd_bf16_fused``, a BF16
weight gradient in a band of rows per SM on every architecture, on sm_107a
past a first repeatable band; grid kind ``row_claims``: the row arithmetic and the
block schedule of the deterministic package's BF16 backward program) cuts
the rows into blocks of 16 rows and launches ``G = min(blocks, 4 * SMs)``
CTAs of 256 threads; where the rows have more blocks than the grid has CTAs,
the CTAs claim runs of blocks from the workspace's claim counter, in halving
rounds and then single blocks, so a CTA that starts late takes fewer blocks;
each CTA adds its FP32 column sums into 8 FP32 replicas of the workspace
with FP32 atomic adds and takes a ticket, and the CTA that arrives last sums
the replicas in FP32 and rounds the sum once into ``dw``; so does the fused
backward of an FP32 weight gradient (``bwd_f32_fused``, since version 0.2.21
on SM100 and SM103 past 64 and up to 1500 rows per SM, and since version
0.2.22 on SM107 past 64 and up to 2000 rows per SM, its packed rows below
1536: that build with an FP32 ``dw``).  The repeatable
backward (``bwd_bf16_rep``, a BF16 weight gradient past the fused band on
every architecture and on sm_107a also before it; grid kind
``claimed_row_blocks``: the deterministic package's BF16 backward program) has
the fused backward's grid and block
schedule, and adds each thread's FP32 runs of rows of a claimed chunk into
plain FP32 words and each CTA's FP32 column words exactly into fixed-point
digits of the workspace, so its ``dw`` depends on the rows and
the SM count only.  The repeatable backward of an FP32 weight gradient
(``bwd_f32_rep``, past its small-row band on every architecture: from 513
rows, but past 64 and up to 1500 rows per SM on SM100 and SM103 (since
version 0.2.21; version 0.2.20 ran the static backward up to 128 there) and
up to 2000 on SM107 (since version 0.2.22; packed rows below 1536), where
the fused backward of an FP32 weight gradient runs; the deterministic
package's FP32 backward program)
has the same grid,
block schedule and workspace, adding each thread's FP32 runs of at most 16
rows into plain FP32 words of its chunk and each CTA's FP32 column words
exactly into fixed-point digits, so its ``dw`` too depends on the rows and
the SM count only.  Packed rows of the last repeatable band of either
weight gradient from ``LONG_BACKWARD_ROWS_PER_SM`` rows per SM on (2560 on
SM100 and SM103, 1536 on SM107) run its long role (``bwd_bf16_rep_long`` or
``bwd_f32_rep_long``: the deterministic package's look-ahead program of the
same build, the same grid, block schedule and bits), and so do packed rows of
the fused band of a BF16 weight gradient from the same cut (since version
0.2.20 the fused band runs up to 6000 rows per SM on SM100 and SM103 and up
to 2000 on SM107; a call without the weight gradient takes it on SM107 only
up to 256 rows per SM, as in 0.2.19, and the repeatable band past it).  A
call with ``compute_grad_weight=False`` (stage ``backward_nodw``) runs on
SM100 and
SM103 on packed rows up to 128 rows per SM the repeatable band's build of
packed rows only, in any band's place (``min(row blocks, 8 * SMs)``
128-thread CTAs over 8-row blocks, each walking its blocks with no claim and
no ticket), and else its band's
program without the weight gradient: one cluster in a small-row band; on
SM100 and SM103 in the fused band up to its cut of rows per SM a strided
program of the band's grid, each CTA walking its 16-row blocks with no claim
and no ticket, past it the claimed program, and in the repeatable band the
claimed program at every row count; on SM107, which routes no claimed
program, the strided program in the fused and the repeatable bands (the
repeatable band's on the packed rows of these calls ``min(row blocks, 8 *
SMs)`` 128-thread CTAs over 8-row blocks); and on
packed rows of the repeatable band's long role the long program without the
weight gradient.  Beside a long-resident
one-thread kernel on another stream each call must keep its speed: per token
count, the median of seven event-timed calls with the side kernel resident is
at most ``MAX_RATIO`` times the median of seven calls alone, or at most
``MAX_EXTRA_MS`` above it.  The alone and busy calls alternate in pairs, so
host launch gaps and clock drift hit both arms alike.

The backward beside a kernel resident on every SM: each
CTA of the chunked backwards needs 15616 bytes of dynamic shared memory (the
launch record's ``dynamic_smem_bytes``: the two halves of the 8 x 128 FP32
fold buffer, 8192 bytes, the 7 64-bit windows of each of the 128 columns,
7168 bytes, and the run cell, the arrival flag and the 8-entry claim table,
160 bytes, 15520 bytes rounded up), each CTA of the row-claims backwards
12544 bytes, each CTA of the fused backwards 12544 bytes and each CTA of the
repeatable backwards and of their long roles (of either weight gradient)
18176 bytes, so a side kernel
holding every SM with a
small carveout can
delay its start until the side kernel exits (no test here asserts that delay;
documented in :mod:`cake_pplx.cake_rmsnorm_silu_gate_nondet_train`).  The
documented remedy is checked here: with the side kernel's preferred carveout
set to the maximum shared memory, the backward (BF16 and FP32 weight
gradients, and without one) and the forward start beside it and cost at most
``MAX_ALL_SM_EXTRA_MS`` more than alone, far below the side kernel's
``ALL_SM_SPIN_MS`` lifetime; so do the small-row backwards of a BF16 and an
FP32 weight gradient at 1 and 5 tokens (48 and 240 rows, where a small-row
band of the role holds them) and at the first whole tokens of the second of
the role's small-row bands that hold whole tokens (the exact tiny backward
of a BF16 weight gradient on SM100 and SM107, past the short backward's
band; the solo band, up to 16 rows, holds none), which on SM100 and SM103 also start
beside it with the default and the maximum-L1 carveout, and the backward that
takes the rows past the role's small-row bands, at its first whole tokens
(``SHORT_BACKWARD_PROBES``).  On SM107 they do not start beside the side
kernel with such a small carveout until that kernel exits (observed on R200
for the small-row backwards): there each must end at most
``MAX_ALL_SM_EXTRA_MS`` after the backward it replaces (the module of the
role's first band past its small-row bands, at the same rows).

The backward beside a side kernel that holds ``k`` of the ``N`` SMs: busy /
alone is at most the proportional ``N / (N - k)``, plus
the share in the call of one row block of each CTA of the module's grid (its
CTAs, ``backward_ctas``, over its row blocks), plus ``PROPORTIONAL_SLACK``.
The token counts give each CTA of a module's one-wave grid (``ctas_per_sm *
N`` CTAs; blocks of 8 rows of a chunked backward, of 16 rows of a row-claims
backward) 16, 32 and 160 row blocks, in the first band of a BF16 weight
gradient whose module ``BACKWARD_BANDS`` routes at those rows (about 1024,
2048 and 10240 rows per SM; on SM100 and SM103 the fused backward at 16 and 32
and the repeatable backward's long role at 160, on SM107 the fused backward at
16 and the long role at 32 and 160, which runs packed rows from
``LONG_BACKWARD_ROWS_PER_SM``, in the fused band too, ``PACKED_LONG_BANDS``);
their rows have
more chunks or blocks than the grid has CTAs.  So does the long role at the
first whole tokens one row block past its first rows.  The same bound holds at the
edges of the bands, every size derived from
``BACKWARD_BANDS`` and the device's SM count: in each static multi-chunk
band (a static backward's band that holds rows with more chunks than its
grid has CTAs) of either weight-gradient dtype, at its first such whole
tokens and at the most tokens whose rows give each CTA the band end's whole
row blocks a CTA (the band's last whole tokens where that is not past the
first; a weight-gradient dtype with no such band skips: since version 0.2.21
both, whose static backwards no band runs); in each row-claims
band (where a band runs a row-claims backward), in each fused band (of a
BF16 weight gradient on every architecture, of an FP32 one on SM100 and
SM103) and in each
repeatable band (of a BF16 weight gradient on every architecture, two on
sm_107a, and of an FP32 one, two on sm_100a and sm_103a; their CTAs claim
16-row blocks at run time where the rows have more blocks than the grid has
CTAs), at its first
and its last whole tokens, or, in a band without an end, at its first whole
tokens and the first whole tokens whose rows have more blocks than one wave
of its grid has CTAs, where the band's first tokens are below them (the last
repeatable band's are not, so its "last" edge skips, but for that of an
FP32 weight gradient on sm_107a, from 513 rows).  The
persistent forwards beside the same side kernels: busy / alone is at most
``N / (N - k)``, plus the share of one CTA's blocks in the call (a CTA whose
slot the side kernel
holds walks all of its blocks once it starts), plus ``PROPORTIONAL_SLACK``,
in each band of the module, of packed rows (``FORWARD_BANDS``, or the
table of their packed class where it has the architecture,
``PACKED_CONT_FORWARD_BANDS`` on SM103 and SM107), of
projection rows (``PROJECTION_FORWARD_BANDS``), of head-major rows
(``HEAD_MAJOR_FORWARD_BANDS`` on SM107 and, since version 0.2.21, on SM103,
whose bands up to 700 rows per SM there are those of
``STRIDED_FORWARD_BANDS``; ``STRIDED_FORWARD_BANDS`` on SM100) and of ``x``
and ``z`` both sliced from wider projections (``SLICED_HEADS_FORWARD_BANDS``,
since version 0.2.21 the table of their refined class,
``SLICED_HEADS_BOTH_HI_FORWARD_BANDS``, whose bands up to 400 rows per SM on SM100,
250 on SM103 and 59 on SM107 are those of ``STRIDED_FORWARD_BANDS``, so the
probes of the rows of ``STRIDED_FORWARD_BANDS`` below, and whose extra-long
forward ends at 594 rows per SM on SM100 and 605 on SM103; 600 and 630 in
version 0.2.20), at the
band's first and last rows
per SM and at the token counts that give the module's CTA slots the fewest
whole row blocks each past the previous band's end and the most up to its
band's end, or four times the fewest in the last band, which has no end: the
mid forward 1 block of 16 rows on SM100 (packed rows, projection rows and
the rows of ``STRIDED_FORWARD_BANDS``), on SM103 1 and 2 (in its first band
of packed rows, projection rows and the rows of ``STRIDED_FORWARD_BANDS``)
and 63 and 85 (in its second band of packed rows), on SM107 1 (packed rows),
1 and 5 (the rows of ``STRIDED_FORWARD_BANDS``), 4 (projection rows) and 2
and 5 (head-major rows); the long forward 2 and 4 blocks of 32 rows on SM100
(every layout); the extra-long forward on SM100 5 (packed rows), 5 and 6
(projection rows and both-sliced rows) and 5 and 7 (the rows of
``STRIDED_FORWARD_BANDS``), on SM103 3 and 6 (packed rows, projection rows
and both-sliced rows) and 3 and 7 (the rows of ``STRIDED_FORWARD_BANDS``),
on SM107 2 (packed rows).  The pipelined
forwards (``fwd_pipe``, ``fwd_keep_pipe``, ``fwd_layout_pipe``,
``fwd_layout_keep_pipe``, ``fwd_pipe_packed`` and ``fwd_keep_pipe_packed``,
and since version 0.2.21 ``fwd_layout_xef_pipe``, ``fwd_layout_znp2_pipe``,
``fwd_flush_pipe``, ``fwd_flush_pipe_packed`` and ``fwd_layout_flush_pipe``,
each with the grid rule of the deterministic package's program it is built
from) by the same bound,
in each of their bands, on packed rows, on projection rows, on head-major
rows (SM107, and since version 0.2.21 SM103), on ``x`` and ``z`` both
sliced (``fwd_layout_pipe`` of
``SLICED_HEADS_FORWARD_BANDS``, from 601 to
2000 rows per SM on SM100, from 631 to 1850 on SM103 and from 481 to 1001
on SM107, version 0.2.20) and, on SM100 and SM103, broadcast over
tokens, at its first and last rows per
SM, at the deterministic package's probes the band holds (the most whole
blocks of
16 rows per slot below the cut of such rows, where a CTA runs one block, the
fewest whole waves from there and four times that: on packed rows 85, 86
and 344 on SM100 and SM107 and 58, 60 and 240 on SM103; on rows not read as
packed 5, 6 and 24 on SM100 and 4, 6 and 24 on SM103 and SM107) and at the
cut itself, tokens of one head (of 16 heads for projection, head-major and
both-sliced rows) whose rows are exactly the cut times the SMs (the first
row count of whole waves).  On packed rows the probes around the cut run in
the band of
``fwd_pipe`` on SM100 (from 521 rows per SM, with no end since version
0.2.17; until then it ended at 6500, past which the mid forward ran and no
probe around the cut ran on SM100), in the first and the second band of
``fwd_pipe`` on SM103 (601 to 6000 and from 8193), and on SM107 in the bands
of ``fwd_pipe_packed`` (up to 8192) and ``fwd_keep_pipe_packed`` (past it);
the band of ``fwd_keep_pipe`` (37 to 85 rows per SM on SM100, its most rows
of one CTA a block) is probed at its first and last rows only.  The cut of
broadcast rows (500 rows per SM on SM100, 400 on SM103) lies in the
extra-long forward's band, so no pipelined forward runs such rows at it: on
SM100 ``fwd_pipe`` runs them one CTA a block in its first band (37 to 85
rows per SM, where packed rows run ``fwd_keep_pipe``) and whole waves in its
second (from 521), on SM103 whole waves in each of its bands (601 to 6000
and from 8193).  Of the probes around that cut only the fewest whole waves
(on SM100) and four times that run; the bands' first and last rows hold the
pipelined forward's calls nearest the cut (on SM100 its most rows of one CTA
a block, 85 rows per SM, and its fewest of whole waves, 521; on SM103 its
fewest of whole waves, 601).  The cut of projection rows lies below the
bands of the pipelined forwards of SM100 and SM103; four times the fewest
whole waves (2304 rows per SM) runs in the band of ``fwd_layout_keep_pipe``
on SM100 (on SM103 past the band of ``fwd_layout_pipe``, which holds its
first and last rows only); the bands of ``fwd_layout_pipe`` of both-sliced
rows lie past the fewest whole waves (576 rows per SM) and below four times
that, and hold their first and last rows only; on SM107 the most whole
blocks below the cut and
the cut run in the mid forward's band (301 to 442 rows per SM), so the first
band of ``fwd_layout_keep_pipe`` (60 to 300) holds its first and last rows
only, and the fewest whole waves and four times that run in the band of
``fwd_layout_pipe`` (443 to 2999); the band of ``fwd_layout_keep_pipe`` of
head-major rows (60 to 100) holds its first and last rows only.  The rows per
SM of the pipelined forwards' bands above are version 0.2.20's; since version
0.2.21 the rows run the tables of their refined classes (``_forward_bands``),
which move some of these bands on every architecture (the README's "What
moved"), and an edge outside its band skips.  On broadcast
rows busy and alone are each ``_held_mean`` of ``HELD_RUNS`` samples, not a
median of seven (``HELD_MEAN_FORWARD_LAYOUTS``): such a call reads one token
and writes only ``y``, a few microseconds near its cut, where beside one
held SM the bound is less than one step of the event timer (about 1
microsecond on SM100 and SM103) above the ratio of the extra round of CTAs.
The forwards of the first bands, the 32-lane tiny forward of packed rows (at 1
and 4 rows per SM on SM100, 1 and 12 on SM103), the tiny forward of packed
rows (at 5, 12, 24, 25, 31 and 36 rows per SM on SM100, 13, 24, 32, 33 and 36
on SM103, 1, 10, 30, 43 and 65 on SM107) and
the short forward of projection rows (``z`` the gate columns of a wider
projection; at 1 and 12 rows per SM on SM100 and SM103, at 1, 10, 30 and 59
on SM107, where it ends in ``STRIDED_FORWARD_BANDS`` too), each up to the
end of its band, keep
their speed beside the one-thread kernel, start beside the all-SM kernel with
the max-shared carveout, and beside a side kernel that holds ``k`` SMs (the
item 1 side kernels and 16 CTAs of 1024 threads with the max-shared carveout)
end no later than the deterministic forward (the deterministic package's
forward as it routes the rows, ``cake_jit.forward_module``) beside the same
side kernel: the busy
mean is at most the deterministic forward's busy mean times ``1 +
PROPORTIONAL_SLACK``, or at most ``SHORT_EXTRA_MS`` above it: one step of the
event timer (about 1 microsecond on SM100 and SM103) and a half, the calls
taking a few microseconds.  Each mean is ``_held_mean`` of ``HELD_RUNS``
samples (without the ``HELD_TRIM`` share of the fastest and of the slowest,
rounded down to whole samples): on SM100 and SM103 the event timer reads a
call of a few microseconds on steps about 1 microsecond apart, the step
changing from sample to sample (an empty kernel reads the same steps; a
longer call reads the higher steps more often), so a median of a few samples
lands on one step or another for each call, two steps apart at times; a mean
weighs the steps as often as they occur, for both calls alike.  The two forwards' alone / busy pairs alternate
round by round over the same stretch of time, which does not make a slow
stretch of the host or the GPU fall on both alike: a measurement counts only
when each forward's alone mean is at most ``SHORT_MAX_ALONE_SPREAD`` times its
fastest alone sample of that measurement, else it is taken again, at most
``SHORT_EXTRA_ATTEMPTS`` more times, and the bound applies to the first
measurement that counts (to the last one when none does).  The small-row
backwards (``SHORT_BACKWARD_PROBES``, BF16 and FP32 weight gradients) keep
their speed beside the one-thread kernel and, beside the short forward's side
kernels, end no later than the backward they replace (the module of the
role's first band past its small-row bands, at the same rows: for a BF16
weight gradient the fused backward (on sm_107a the repeatable backward), for
an FP32 one the repeatable backward) by
the short
forward's bound and measurement rule: there a measurement
counts only when the small-row backward's and the replaced backward's alone
means are each at most ``SHORT_MAX_ALONE_SPREAD`` times their fastest alone
sample of that measurement.

In the item 1 and item 2 tests every side CTA records its SM and its start
time, and a run counts only when the side kernel held the intended SMs before
the call started.  In every test ``y``, ``dx`` and ``dz`` are bitwise those of
the first call alone of the same entry point and module, and so is ``dw`` of
every module but the fused and the row-claims backwards (a chunk's partial
does not depend on the grid or on the CTA that claimed it, the sum of the
partials is exact, and a small-row backward sums in a fixed order: the
repeatable backwards' ``dw`` among them, the same bits for the same rows and
SM count); every
``dw`` holds its contract against a float64 oracle (finite where the oracle
is), the fused and the row-claims backwards' ``dw`` (the order of its FP32
atomic adds follows the blocks each CTA claimed, so it is not compared bit for
bit) is held on every call, alone and busy, to the PyTorch BF16 naive
implementation's error against that oracle (at most ``NEAR_TIE`` times it in
the L2 and in the max norm, and 0 where it is 0), and the workspace is zero
after every call.  The
small-row backward's ``dx`` and ``dz`` are not compared with another
program's: each backward program sums a row's squares and dot on the FMA
chains its kernel takes on the architecture, so two programs' last bits may
differ (the backend suite judges every band's ``dx`` and ``dz`` against the
PyTorch BF16 naive implementation).  PyTorch's deterministic algorithms are
off in every test (the fused and the row-claims backwards raise PyTorch's
alert under them).
"""

from __future__ import annotations

import ctypes
import functools
import math
import statistics

import pytest
import torch

from tests.cake.test_helpers.cake_naive import NEAR_TIE, contract, norm_errors
from tests.cake.test_helpers.cake_package import cake_package
from tests.cake.test_helpers.silu_reference import naive, oracle

pkg = cake_package("cake_rmsnorm_silu_gate_nondet_train")
loader = cake_package("cake_rmsnorm_silu_gate_nondet_train", "cake_jit")
det_pkg = cake_package("cake_rmsnorm_silu_gate_det_train")
det_loader = cake_package("cake_rmsnorm_silu_gate_det_train", "cake_jit")
forward = pkg.cake_rmsnorm_silu_gate_nondet_train_forward
backward = pkg.cake_rmsnorm_silu_gate_nondet_train_backward
workspace_for = pkg.cake_rmsnorm_silu_gate_nondet_train_backward_workspace

D = 128
H = 48
EPS = 1e-6
# The issue's token counts and a small and a large one.
TOKENS = (256, 4096, 30193, 32737, 32388, 65536)
# Side kernel: one thread resident for about 5 ms; the main stream sleeps first
# so the side kernel is resident when the call starts.
SIDE_SLEEP_CYCLES = 10_000_000
PRE_SLEEP_CYCLES = 1_000_000
WARMUP = 3
RUNS = 7
# A row passes on either bound: the busy median over the alone median, or the
# busy median minus the alone median in ms.
MAX_RATIO = 1.5
MAX_EXTRA_MS = 0.020
SEED = 8067

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not pkg.is_cake_rmsnorm_silu_gate_nondet_train_supported(torch.device("cuda")),
    reason="Cake SiLU-gated RMSNorm training needs an SM100 / SM103 / SM107 GPU",
)


@pytest.fixture(autouse=True)
def nondeterministic_allowed():
    """PyTorch's deterministic algorithms off in every test: a backward that
    runs the fused or a row-claims module raises PyTorch's alert under them,
    and these tests time the calls."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _inputs(tokens: int, layout: str = "packed", heads: int = H):
    """``(x, z, w, dy)`` of ``tokens`` tokens of ``heads`` heads, packed rows;
    with ``layout="projection"`` ``z`` the gate columns of a wider projection
    (the class ``PROJECTION_LAYOUT`` with more than one head); with
    ``layout="both_sliced"`` ``x`` and ``z`` the first and the second
    ``heads * 128`` columns of one wider projection (whole-token rows, the
    class ``SLICED_HEADS_LAYOUT``, from ``SLICED_MIN_HEADS`` heads; of 2
    heads ``SLICED_FEW_LAYOUT``, of 3 ``SLICED_FEW3_LAYOUT``, of one head no
    class); with
    ``layout="head_major"`` ``x`` and ``z`` of
    ``[heads, tokens, 128]`` tensors viewed as ``[tokens, heads, 128]`` (the
    class ``HEAD_MAJOR_LAYOUT``), whose rows are not packed (with more than one
    token, and head-major with more than one head); with ``layout="broadcast"``
    ``x`` and ``z`` one token broadcast over the others (token stride 0)."""
    generator = torch.Generator(device="cuda").manual_seed(SEED + tokens)
    kwargs = dict(dtype=torch.float32, device="cuda", generator=generator)
    if layout == "broadcast":
        x = torch.randn(1, heads, D, **kwargs).to(torch.bfloat16)
        z = torch.randn(1, heads, D, **kwargs).to(torch.bfloat16)
        x, z = x.expand(tokens, heads, D), z.expand(tokens, heads, D)
        dy = torch.randn(tokens, heads, D, **kwargs).to(torch.bfloat16)
        w = (1 + 0.5 * torch.randn(D, **kwargs)).to(torch.bfloat16)
        return x, z, w, dy
    row = heads * D
    if layout == "head_major":
        x = torch.randn(heads, tokens, D, **kwargs).to(torch.bfloat16)
        z = torch.randn(heads, tokens, D, **kwargs).to(torch.bfloat16)
        x, z = x.permute(1, 0, 2), z.permute(1, 0, 2)
    elif layout == "both_sliced":
        wide = torch.randn(tokens, 2 * row + 16, **kwargs).to(torch.bfloat16)
        x = wide[:, :row].view(tokens, heads, D)
        z = wide[:, row : 2 * row].view(tokens, heads, D)
    else:
        x = torch.randn(tokens, heads, D, **kwargs).to(torch.bfloat16)
        if layout == "packed":
            z = torch.randn(tokens, heads, D, **kwargs).to(torch.bfloat16)
        else:
            assert layout == "projection", layout
            wide = torch.randn(tokens, 2 * row + 16, **kwargs).to(torch.bfloat16)
            z = wide[:, row : 2 * row].view(tokens, heads, D)
    dy = torch.randn(tokens, heads, D, **kwargs).to(torch.bfloat16)
    w = (1 + 0.5 * torch.randn(D, **kwargs)).to(torch.bfloat16)
    return x, z, w, dy


def _timed(call, *, side: torch.cuda.Stream | None):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    if side is not None:
        with torch.cuda.stream(side):
            torch.cuda._sleep(SIDE_SLEEP_CYCLES)
    torch.cuda._sleep(PRE_SLEEP_CYCLES)
    start.record()
    out = call()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end), tuple(t.clone() for t in out)


def _launched(call, registry=None) -> list[str]:
    """The modules one ``call`` alone launches through ``registry`` (this
    package's ``cake_jit`` unless another package's is given)."""
    registry = loader if registry is None else registry
    names: list[str] = []
    run = registry.run_module

    def spy(name, *args, **kwargs):
        names.append(name)
        return run(name, *args, **kwargs)

    registry.run_module = spy
    try:
        call()
        torch.cuda.synchronize()
    finally:
        registry.run_module = run
    return names


def _keeps_its_speed(alone_ms: float, busy_ms: float) -> bool:
    return busy_ms / alone_ms <= MAX_RATIO or busy_ms - alone_ms <= MAX_EXTRA_MS


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("stage", ["forward", "backward", "backward_nodw"])
def test_keeps_its_speed_beside_a_resident_kernel(stage: str, tokens: int) -> None:
    x, z, w, dy = _inputs(tokens)
    workspace = workspace_for(tokens * H, x.device)
    if stage == "forward":
        y = torch.empty_like(x)

        def call():
            return (forward(x, z, w, EPS, out=y),)

    elif stage == "backward":

        def call():
            return backward(dy, x, z, w, EPS, workspace=workspace)

    else:
        # the program without the weight gradient: dx and dz

        def call():
            return backward(
                dy, x, z, w, EPS, compute_grad_weight=False, workspace=workspace
            )[:2]

    side = torch.cuda.Stream()
    for _ in range(WARMUP):
        _timed(call, side=None)
    alone, busy = [], []
    for _ in range(RUNS):
        alone.append(_timed(call, side=None))
        busy.append(_timed(call, side=side))
    alone_ms = statistics.median(t for t, _ in alone)
    busy_ms = statistics.median(t for t, _ in busy)
    print(
        f"STALL stage={stage} tokens={tokens} heads={H} alone_ms={alone_ms:.4f} "
        f"busy_ms={busy_ms:.4f} ratio={busy_ms / alone_ms:.3f} extra_ms={busy_ms - alone_ms:.4f}"
    )
    if stage == "backward":
        _check_outputs(
            stage,
            tokens,
            alone,
            busy,
            _dw_reference(dy, x, z),
            module=_backward_module(tokens * H),
        )
    else:
        _check_outputs(stage, tokens, alone, busy)
    assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
    assert _keeps_its_speed(alone_ms, busy_ms), (
        f"{stage} tokens={tokens}: {busy_ms:.4f} ms beside a resident kernel vs "
        f"{alone_ms:.4f} ms alone"
    )


# A side kernel whose CTAs each record their SM and start time
# and spin ``ALL_SM_SPIN_MS`` of wall time (``%globaltimer``).  A call that
# waits for it takes the rest of that lifetime; one that starts beside it costs
# at most ``MAX_ALL_SM_EXTRA_MS`` more than alone.
ALL_SM_SPIN_MS = 50.0
ALL_SM_THREADS = 128
ALL_SM_PRE_SLEEP_CYCLES = 2_000_000
ALL_SM_TOKENS = (256, 4096, 32737)
ALL_SM_RUNS = 5
ALL_SM_TRIES = 4
MAX_ALL_SM_EXTRA_MS = 1.0
# cudaSharedmemCarveoutMaxShared
CARVEOUT_MAX_SHARED = 100
# Item 1: (CTAs, threads) of side kernels that hold some SMs, the issue's
# 1 x 128, 16 x 640 and 32 x 640, beside the backward at the token counts that
# give each CTA of the one-wave grid of the module that runs them
# (``ctas_per_sm`` CTAs per SM) this many of its row blocks.
PROPORTIONAL_SIDES = ((1, 128), (16, 640), (32, 640))
PROPORTIONAL_BLOCKS_PER_CTA = (16, 32, 160)
PROPORTIONAL_RUNS = 7
# The margin for timing noise of busy / alone over N / (N - k) plus one row
# block's share, and of the tiny forwards', the short forward's and the short
# backward's busy means (_held_mean) over those of the calls they are compared
# with.
PROPORTIONAL_SLACK = 0.02

_SPIN_KERNEL = "cake_rmsnorm_silu_gate_train_stall_spin"
_STAMP_KERNEL = "cake_rmsnorm_silu_gate_train_stall_stamp"
_SPIN_SOURCE = r"""
extern "C" __global__ void cake_rmsnorm_silu_gate_train_stall_spin(
    unsigned long long ns, int* smids, unsigned long long* starts) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    if (threadIdx.x == 0) {
        unsigned int smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smids[blockIdx.x] = (int)smid;
        starts[blockIdx.x] = t0;
    }
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}

extern "C" __global__ void cake_rmsnorm_silu_gate_train_stall_stamp(
    unsigned long long* stamp) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *stamp = t;
}
"""


def _checked(result):
    error, *values = result
    if int(error):
        raise RuntimeError(f"CUDA error {error}")
    return values[0] if values else None


@functools.cache
def _spin_image(major: int, minor: int) -> bytes:
    """The side kernels compiled once per architecture (NVRTC): a cubin for
    ``sm_<major><minor>`` when the loaded NVRTC supports it, else PTX for the
    highest ``compute_XY`` it supports below the device's, which the driver
    compiles for the device when it loads the module (an NVRTC older than the
    device, such as the pip NVRTC 13.0 on SM107).  Skips when the NVRTC
    supports no architecture at or below the device's."""
    from cuda.bindings import nvrtc

    device_arch = 10 * major + minor
    supported = [int(arch) for arch in _checked(nvrtc.nvrtcGetSupportedArchs())]
    if device_arch in supported:
        target = f"sm_{device_arch}"
    else:
        lower = [arch for arch in supported if arch <= device_arch]
        if not lower:
            _, nvrtc_major, nvrtc_minor = nvrtc.nvrtcVersion()
            pytest.skip(
                f"NVRTC {nvrtc_major}.{nvrtc_minor} compiles for no architecture "
                f"at or below sm_{device_arch} (it supports {supported}), so "
                "the side kernels cannot be built"
            )
        target = f"compute_{max(lower)}"
    prog = _checked(
        nvrtc.nvrtcCreateProgram(_SPIN_SOURCE.encode(), b"spin.cu", 0, [], [])
    )
    opts = [f"--gpu-architecture={target}".encode()]
    _checked(nvrtc.nvrtcCompileProgram(prog, len(opts), opts))
    if target.startswith("sm_"):
        size = _checked(nvrtc.nvrtcGetCUBINSize(prog))
        image = b" " * size
        _checked(nvrtc.nvrtcGetCUBIN(prog, image))
    else:
        size = _checked(nvrtc.nvrtcGetPTXSize(prog))
        image = b" " * size
        _checked(nvrtc.nvrtcGetPTX(prog, image))
    _checked(nvrtc.nvrtcDestroyProgram(prog))
    return image


class _Spin:
    """A side kernel of ``ctas`` CTAs (default: one per SM) of ``threads``
    threads (driver API, so the preferred shared-memory carveout can be set on
    it; ``None`` keeps the default), and a one-thread kernel that stamps the
    time on the main stream right before a timed call."""

    def __init__(
        self,
        carveout: int | None,
        *,
        ctas: int | None = None,
        threads: int = ALL_SM_THREADS,
    ) -> None:
        from cuda.bindings import driver

        self._driver = driver
        device = torch.device("cuda", torch.cuda.current_device())
        torch.empty(1, device=device)  # primary context
        image = _spin_image(*torch.cuda.get_device_capability(device))
        ctx = _checked(driver.cuDevicePrimaryCtxRetain(device.index))
        _checked(driver.cuCtxSetCurrent(ctx))
        self._module = _checked(driver.cuModuleLoadData(image))
        self._func = _checked(
            driver.cuModuleGetFunction(self._module, _SPIN_KERNEL.encode())
        )
        self._stamp_func = _checked(
            driver.cuModuleGetFunction(self._module, _STAMP_KERNEL.encode())
        )
        if carveout is not None:
            _checked(
                driver.cuFuncSetAttribute(
                    self._func,
                    driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    carveout,
                )
            )
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.ctas = self.sms if ctas is None else ctas
        self.threads = threads
        self.smids = torch.full((self.ctas,), -1, dtype=torch.int32, device=device)
        self.starts = torch.zeros(self.ctas, dtype=torch.int64, device=device)
        self.stamp_ns = torch.zeros(1, dtype=torch.int64, device=device)

    def _launch(self, func, ctas, threads, stream, args, types) -> None:
        _checked(
            self._driver.cuLaunchKernel(
                func,
                ctas,
                1,
                1,
                threads,
                1,
                1,
                0,
                self._driver.CUstream(stream.cuda_stream),
                (args, types),
                0,
            )
        )

    def launch(self, stream: torch.cuda.Stream) -> None:
        self.smids.fill_(-1)
        self.starts.fill_(torch.iinfo(torch.int64).max)
        self._launch(
            self._func,
            self.ctas,
            self.threads,
            stream,
            (
                int(ALL_SM_SPIN_MS * 1e6),
                self.smids.data_ptr(),
                self.starts.data_ptr(),
            ),
            (ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_void_p),
        )

    def stamp(self, stream: torch.cuda.Stream) -> None:
        """Record the time on ``stream`` (enqueued right before the call)."""
        self.stamp_ns.zero_()
        self._launch(
            self._stamp_func,
            1,
            1,
            stream,
            (self.stamp_ns.data_ptr(),),
            (ctypes.c_void_p,),
        )

    def held(self) -> bool:
        """The last launch's CTAs ran on ``ctas`` distinct SMs and had all
        started before the last stamp (read after a synchronize)."""
        coverage = int(torch.unique(self.smids[self.smids >= 0]).numel())
        return coverage == self.ctas and int(self.starts.max()) < int(self.stamp_ns)


# One side kernel per (device, carveout, CTAs, threads), loaded once per process.
_SPINS: dict[tuple[int, int | None, int | None, int], _Spin] = {}


def _spin(
    carveout: int | None, *, ctas: int | None = None, threads: int = ALL_SM_THREADS
) -> _Spin:
    key = (torch.cuda.current_device(), carveout, ctas, threads)
    if key not in _SPINS:
        _SPINS[key] = _Spin(carveout, ctas=ctas, threads=threads)
    return _SPINS[key]


def _spin_timed(call, spin: _Spin | None = None, side=None):
    """``(ms, cloned outputs)`` of ``call`` event-timed on the current stream,
    launched after ``spin`` started on ``side`` when given."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    if spin is not None:
        with torch.cuda.stream(side):
            spin.launch(side)
    torch.cuda._sleep(ALL_SM_PRE_SLEEP_CYCLES)
    if spin is not None:
        spin.stamp(torch.cuda.current_stream())
    start.record()
    out = call()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end), tuple(t.clone() for t in out)


def _beside(call, spin: _Spin, side: torch.cuda.Stream):
    """``call`` timed while ``spin`` holds its ``ctas`` distinct SMs from
    before the call; ``None`` when the side kernel did not in
    ``ALL_SM_TRIES`` launches."""
    for _ in range(ALL_SM_TRIES):
        timed = _spin_timed(call, spin, side)
        if spin.held():
            return timed
    return None


def _paired_medians(call, spin: _Spin, runs: int):
    """Medians of ``runs`` alone / beside-``spin`` pairs, and the pairs."""
    side = torch.cuda.Stream()
    for _ in range(WARMUP):
        _spin_timed(call)
    alone, busy = [], []
    for _ in range(runs):
        alone.append(_spin_timed(call))
        timed = _beside(call, spin, side)
        if timed is None:
            pytest.skip(
                f"the side kernel did not hold {spin.ctas} distinct SMs before "
                f"the call in {ALL_SM_TRIES} launches"
            )
        busy.append(timed)
    return (
        statistics.median(t for t, _ in alone),
        statistics.median(t for t, _ in busy),
        alone,
        busy,
    )


def _held_mean(times) -> float:
    """The mean of ``times`` without the ``HELD_TRIM`` share of the fastest
    and of the slowest (rounded down to whole samples).  On SM100 and SM103
    the event timer reads a call of a few microseconds on steps about 1
    microsecond apart, the step changing from sample to sample (a longer call
    reads the higher steps more often); a median lands on one step or
    another, this mean weighs the steps as often as they occur."""
    ordered = sorted(times)
    cut = int(len(ordered) * HELD_TRIM)
    kept = ordered[cut : len(ordered) - cut]
    return sum(kept) / len(kept)


def _interleaved_held_means(calls, spin: _Spin, runs: int):
    """Per call of ``calls``, the ``_held_mean`` of ``runs`` alone and of
    ``runs`` beside-``spin`` samples and the pairs, the calls' pairs taken
    round by round (their order alternating)."""
    side = torch.cuda.Stream()
    for call in calls:
        for _ in range(WARMUP):
            _spin_timed(call)
    alone = [[] for _ in calls]
    busy = [[] for _ in calls]
    for r in range(runs):
        order = range(len(calls)) if r % 2 == 0 else reversed(range(len(calls)))
        for i in order:
            alone[i].append(_spin_timed(calls[i]))
            timed = _beside(calls[i], spin, side)
            if timed is None:
                pytest.skip(
                    f"the side kernel did not hold {spin.ctas} distinct SMs "
                    f"before the call in {ALL_SM_TRIES} launches"
                )
            busy[i].append(timed)
    return [
        (
            _held_mean([t for t, _ in alone[i]]),
            _held_mean([t for t, _ in busy[i]]),
            alone[i],
            busy[i],
        )
        for i in range(len(calls))
    ]


def _dw_reference(dy, x, z):
    """``(oracle, naive)``: the float64 oracle and the PyTorch BF16 naive
    implementation's weight gradient of the BF16 inputs
    (:func:`tests.cake.test_helpers.silu_reference.oracle` and
    :func:`~tests.cake.test_helpers.silu_reference.naive`; the weight gradient
    does not depend on the weight, taken as ones)."""
    ones = torch.ones(D, dtype=x.dtype, device=x.device)
    return (
        oracle(x, z, ones, dy, EPS, ("dw",))["dw"],
        naive(x, z, ones, dy, EPS, ("dw",))["dw"],
    )


def _naive_tier_message(name: str, actual, reference) -> str | None:
    """``None`` when ``actual``'s error against the float64 oracle is at most
    ``NEAR_TIE`` times the PyTorch BF16 naive implementation's in the L2 and in
    the max norm, and 0 where the naive implementation's is 0 (``reference`` =
    ``(oracle, naive)``, :func:`_dw_reference`); else what missed."""
    expected, naive_value = reference
    for norm in ("l2", "max"):
        (ours, theirs), _ = norm_errors(expected, [actual, naive_value], norm)
        if ours > NEAR_TIE * theirs or (theirs == 0 and ours != 0):
            return f"{name}: {norm} error {ours:.6g} > {NEAR_TIE} x naive {theirs:.6g}"
    return None


def _device() -> tuple[str, int]:
    """``(arch, SMs)`` of the current CUDA device."""
    device_index = torch.cuda.current_device()
    return (
        loader.device_arch(device_index),
        torch.cuda.get_device_properties(device_index).multi_processor_count,
    )


def _backward_role(dw_dtype: torch.dtype) -> str:
    """The backward role of a ``dw_dtype`` weight gradient."""
    return "bwd_f32" if dw_dtype == torch.float32 else "bwd_bf16"


def _backward_module(rows: int, dw_dtype: torch.dtype = torch.bfloat16) -> str:
    """The module that runs a backward of ``rows`` rows into a ``dw_dtype``
    weight gradient on the current device (``module_for_rows``)."""
    arch, sms = _device()
    return loader.module_for_rows(arch, _backward_role(dw_dtype), rows, sms)


def _dw_repeats(name: str) -> bool:
    """Whether the backward module ``name`` repeats its weight gradient bit for
    bit: every module but the fused and the row-claims backwards (grid kind
    ``row_claims``), whose CTAs claim row blocks at run time and add their
    sums into FP32 replicas with FP32 atomic adds."""
    return loader.MODULES[name]["grid_rule"]["kind"] != "row_claims"


def _rep(name: str) -> bool:
    """Whether the backward module ``name`` is a repeatable backward
    (``bwd_bf16_rep``, ``bwd_f32_rep``) or its long role
    (``bwd_bf16_rep_long``, ``bwd_f32_rep_long``, packed rows from
    ``LONG_BACKWARD_ROWS_PER_SM`` rows per SM on): the deterministic
    package's BF16 or FP32 backward program or its look-ahead program of the
    same bits."""
    return loader.MODULES[name]["role"] in (
        "bwd_bf16_rep",
        "bwd_bf16_rep_long",
        "bwd_f32_rep",
        "bwd_f32_rep_long",
    )


def _fused(name: str) -> bool:
    """Whether the backward module ``name`` is a fused backward
    (``bwd_bf16_fused``, and since version 0.2.21 ``bwd_f32_fused`` of an
    FP32 weight gradient), the deterministic package's fused backward's
    schedule and row arithmetic."""
    return loader.MODULES[name]["role"] in ("bwd_bf16_fused", "bwd_f32_fused")


def _backward_with(module: str, dy, x, z, w, dw, workspace):
    """One backward into ``dw`` that runs the module ``module`` whatever its
    rows and layout (``module_for_rows`` replaced for the call)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pkg, "module_for_rows", lambda *_args, **_kwargs: module)
        return backward(dy, x, z, w, EPS, grad_weight=dw, workspace=workspace)


def _check_outputs(
    stage: str,
    tokens: int,
    alone,
    busy,
    dw_reference=None,
    *,
    module: str | None = None,
) -> None:
    """``y`` (forward) or ``dx`` and ``dz`` (backward, ``backward_nodw``: no
    ``dw``) of every call of one entry point and module bitwise those of its
    first call alone, and so its ``dw`` where the backward ``module`` repeats
    it (``_dw_repeats``); every backward ``dw`` holds its contract against the
    float64 oracle of ``dw_reference`` (finite where it is, :func:`contract`),
    and where it does not repeat, the naive tier
    (:func:`_naive_tier_message`)."""
    assert stage != "backward" or module is not None, "the backward's module"
    first = alone[0][1]
    for _t, out in alone + busy:
        if stage == "forward":
            assert torch.equal(out[0], first[0]), f"y tokens={tokens}"
            continue
        assert torch.equal(out[0], first[0]), f"dx tokens={tokens}"
        assert torch.equal(out[1], first[1]), f"dz tokens={tokens}"
        if stage == "backward_nodw":
            continue
        name = f"dw tokens={tokens} {out[2].dtype}"
        if _dw_repeats(module):
            assert torch.equal(out[2], first[2]), name
        message = contract(name, out[2], dw_reference[0])
        assert message is None, message
        if not _dw_repeats(module):
            message = _naive_tier_message(name, out[2], dw_reference)
            assert message is None, message


@pytest.mark.parametrize("tokens", ALL_SM_TOKENS)
@pytest.mark.parametrize(
    "dw_dtype", [torch.bfloat16, torch.float32, None], ids=["bf16", "f32", "nodw"]
)
def test_backward_starts_beside_an_all_sm_kernel_with_the_max_shared_carveout(
    dw_dtype: torch.dtype | None, tokens: int
) -> None:
    x, z, w, dy = _inputs(tokens)
    workspace = workspace_for(tokens * H, x.device)
    if dw_dtype is None:
        # compute_grad_weight=False: the program without the weight gradient

        def call():
            return backward(
                dy, x, z, w, EPS, compute_grad_weight=False, workspace=workspace
            )[:2]

    else:
        dw = torch.empty(D, dtype=dw_dtype, device=x.device)

        def call():
            return backward(dy, x, z, w, EPS, grad_weight=dw, workspace=workspace)

    alone_ms, busy_ms, alone, busy = _paired_medians(
        call, _spin(CARVEOUT_MAX_SHARED), ALL_SM_RUNS
    )
    print(
        f"ALL_SM stage=backward tokens={tokens} heads={H} dw={dw_dtype} "
        f"carveout=max_shared alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
        f"extra_ms={busy_ms - alone_ms:.4f}"
    )
    if dw_dtype is None:
        _check_outputs("backward_nodw", tokens, alone, busy)
    else:
        _check_outputs(
            "backward",
            tokens,
            alone,
            busy,
            _dw_reference(dy, x, z),
            module=_backward_module(tokens * H, dw_dtype),
        )
    assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
    assert busy_ms - alone_ms <= MAX_ALL_SM_EXTRA_MS, (
        f"tokens={tokens} dw={dw_dtype}: backward alone {alone_ms:.4f} ms, beside an "
        f"all-SM kernel with the max-shared carveout {busy_ms:.4f} ms (at most "
        f"{MAX_ALL_SM_EXTRA_MS} ms more; the side kernel lives {ALL_SM_SPIN_MS} ms)"
    )


@pytest.mark.parametrize("tokens", ALL_SM_TOKENS)
def test_forward_starts_beside_an_all_sm_kernel_with_the_max_shared_carveout(
    tokens: int,
) -> None:
    x, z, w, _dy = _inputs(tokens)
    y = torch.empty_like(x)

    def call():
        return (forward(x, z, w, EPS, out=y),)

    alone_ms, busy_ms, alone, busy = _paired_medians(
        call, _spin(CARVEOUT_MAX_SHARED), ALL_SM_RUNS
    )
    print(
        f"ALL_SM stage=forward tokens={tokens} heads={H} carveout=max_shared "
        f"alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
        f"extra_ms={busy_ms - alone_ms:.4f}"
    )
    _check_outputs("forward", tokens, alone, busy)
    assert busy_ms - alone_ms <= MAX_ALL_SM_EXTRA_MS, (
        f"tokens={tokens}: forward alone {alone_ms:.4f} ms, beside an all-SM kernel "
        f"with the max-shared carveout {busy_ms:.4f} ms (at most "
        f"{MAX_ALL_SM_EXTRA_MS} ms more)"
    )


def _band_rows(arch: str, role: str, sms: int) -> list[tuple[int, int | None, str]]:
    """``(first, last, module)`` of each ``BACKWARD_BANDS`` band of ``role`` on
    ``arch`` with ``sms`` SMs, in order: its rows from one past the previous
    band's last row (1 in the first band) to its last row (``(ROWS, n)``:
    ``n``; ``r`` rows per SM: ``floor(r * sms)``; ``None``: no end).  A band
    whose last row is below its first holds no rows."""
    bands = []
    first = 1
    for last, band in loader.BACKWARD_BANDS[arch][role]:
        if last is None:
            end = None
        elif isinstance(last, tuple):
            assert last[0] == loader.ROWS, (arch, role, last)
            end = int(last[1])
        else:
            end = math.floor(last * sms)
        bands.append((first, end, loader.route_module(arch, band)))
        if end is None:
            break
        first = max(first, end + 1)
    return bands


def _band_kind(name: str) -> str:
    """The schedule of the backward module ``name``: ``"cluster"`` (a
    small-row backward), ``"static"`` (a chunked backward of a call role: CTA
    ``b`` runs the chunks ``b``, ``b + grid``, ...), ``"claimed"`` (another
    chunked backward: its CTAs claim runs of chunks), ``"row_claims"``,
    ``"fused"`` (``bwd_bf16_fused`` and ``bwd_f32_fused``, of grid kind
    ``row_claims`` too: the
    deterministic package's row arithmetic and block schedule, whose CTAs
    claim runs of 16-row blocks where the rows have more blocks than the grid
    has CTAs) or ``"repeatable"`` (``bwd_bf16_rep`` and ``bwd_f32_rep`` and
    their long roles ``bwd_bf16_rep_long`` and ``bwd_f32_rep_long``, grid
    kind ``claimed_row_blocks``: the deterministic package's programs and
    their look-ahead programs, the same schedule)."""
    record = loader.MODULES[name]
    kind = record["grid_rule"]["kind"]
    if _fused(name):
        return "fused"
    if _rep(name):
        return "repeatable"
    if kind != "chunks":
        return kind
    return "static" if record["role"] in loader.ROLES else "claimed"


def _rows_per_block(name: str) -> int:
    """Rows of a row block of the chunked, row-claims, fused or repeatable
    backward module ``name``: ``rows_per_block`` of a chunked or the
    repeatable one, ``rows_per_cta`` of a row-claims or the fused one."""
    rule = loader.MODULES[name]["grid_rule"]
    return int(
        rule["rows_per_cta" if rule["kind"] == "row_claims" else "rows_per_block"]
    )


def _work_units(name: str, rows: int) -> int:
    """What the CTAs of the backward module ``name`` share out at ``rows``
    rows: the chunks of a chunked backward (``backward_chunks``), the row
    blocks of a row-claims, the fused or the repeatable backward."""
    if loader.MODULES[name]["grid_rule"]["kind"] == "chunks":
        return loader.backward_chunks(name, rows)[1]
    return -(-rows // _rows_per_block(name))


def _block_share(name: str, rows: int, sms: int) -> float:
    """The share in a call alone of one row block of each CTA of the backward
    module ``name`` at ``rows`` rows: its CTAs (``backward_ctas``) over its
    row blocks."""
    return loader.backward_ctas(name, rows, sms) / -(-rows // _rows_per_block(name))


def _claim_tokens(blocks_per_cta: int) -> tuple[int, str, float]:
    """``(T, module, block_share)``: the module of the first
    ``BACKWARD_BANDS`` band of a BF16 weight gradient (past the small-row
    bands) that runs the most tokens ``T`` whose ``T * H`` rows give each CTA
    of its own one-wave grid (``backward_ctas``: ``ctas_per_sm`` CTAs per SM)
    at most ``blocks_per_cta`` of its row blocks, rows with more chunks or
    blocks than that grid has CTAs (or of its long role, which runs these
    packed rows in its place from ``LONG_BACKWARD_ROWS_PER_SM`` rows per SM
    on with the same grid), and the share of one row block of each of its
    CTAs in the call alone (``_block_share``); skips where no band's module
    runs its own such rows."""
    arch, sms = _device()
    for _first, _last, name in _band_rows(arch, "bwd_bf16", sms):
        if _band_kind(name) == "cluster":
            continue
        wave = loader.backward_ctas(name, loader.INT32_MAX, sms)
        tokens = blocks_per_cta * wave * _rows_per_block(name) // H
        long = loader.ROUTES[arch].get(loader.MODULES[name]["role"] + loader.LONG)
        got = loader.module_for_rows(arch, "bwd_bf16", tokens * H, sms)
        if got in (name, long):
            name = got
            break
    else:
        pytest.skip(
            f"{arch} ({sms} SMs): no BF16 backward band's module runs "
            f"{blocks_per_cta} row blocks a CTA of its own grid"
        )
    rows = tokens * H
    ctas = loader.backward_ctas(name, rows, sms)
    assert ctas == wave, (arch, rows, name, ctas, wave)
    assert _work_units(name, rows) > ctas, (arch, rows, name, ctas)
    return tokens, name, _block_share(name, rows, sms)


def _backward_slows_in_proportion(
    case: str,
    tokens: int,
    name: str,
    block_share: float,
    ctas: int,
    threads: int,
    dw_dtype: torch.dtype | None = None,
    layout: str = "packed",
) -> None:
    """Busy / alone of the backward of ``tokens`` tokens (``dw_dtype`` weight
    gradient; ``None``: the default BF16 one; ``layout`` of :func:`_inputs`)
    beside ``ctas`` side CTAs of ``threads`` threads, at most ``N / (N -
    ctas) + block_share + PROPORTIONAL_SLACK``; the call runs the module
    ``name``."""
    x, z, w, dy = _inputs(tokens, layout)
    rows = tokens * H
    workspace = workspace_for(rows, x.device)
    dw = None if dw_dtype is None else torch.empty(D, dtype=dw_dtype, device=x.device)

    def call():
        return backward(dy, x, z, w, EPS, grad_weight=dw, workspace=workspace)

    assert _launched(call) == [name], (case, tokens, name)
    spin = _spin(None, ctas=ctas, threads=threads)
    alone_ms, busy_ms, alone, busy = _paired_medians(call, spin, PROPORTIONAL_RUNS)
    ideal = spin.sms / (spin.sms - ctas)
    bound = ideal + block_share + PROPORTIONAL_SLACK
    ratio = busy_ms / alone_ms
    role = loader.MODULES[name]["role"]
    grid = loader.backward_ctas(name, rows, spin.sms)
    blocks = -(-rows // _rows_per_block(name))
    print(
        f"HELD stage=backward case={case} role={role} kind={_band_kind(name)} "
        f"tokens={tokens} heads={H} rows={rows} dw={dw_dtype} ctas={grid} "
        f"units={_work_units(name, rows)} blocks_per_cta={blocks / grid:.2f} "
        f"side={ctas}x{threads} alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
        f"ratio={ratio:.3f} ideal={ideal:.3f} block_share={block_share:.4f} "
        f"excess={ratio - ideal - block_share:.4f}"
    )
    _check_outputs(
        "backward", tokens, alone, busy, _dw_reference(dy, x, z), module=name
    )
    assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
    assert ratio <= bound, (
        f"tokens={tokens} ({case}): {role} alone {alone_ms:.4f} ms, beside "
        f"{ctas} x {threads} side CTAs on {ctas} SMs {busy_ms:.4f} ms: ratio "
        f"{ratio:.3f} > {bound:.3f} (proportional {ideal:.3f} + one row block "
        f"{block_share:.4f} + {PROPORTIONAL_SLACK})"
    )


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("blocks_per_cta", PROPORTIONAL_BLOCKS_PER_CTA)
def test_backward_slows_in_proportion_to_the_sms_held(
    blocks_per_cta: int, ctas: int, threads: int
) -> None:
    tokens, name, block_share = _claim_tokens(blocks_per_cta)
    _backward_slows_in_proportion(
        f"{blocks_per_cta}_blocks_per_cta", tokens, name, block_share, ctas, threads
    )


# The band edges of the backward beside the item 1 side kernels, by the same
# bound.  A static multi-chunk band: the band of a static backward
# (``_band_kind``) that holds rows with more chunks than its one-wave grid has
# CTAs (so a CTA runs more than one chunk); "first" is its first whole tokens
# of H heads with more chunks than CTAs, "last" the most tokens whose rows
# give each CTA of that grid the band end's whole row blocks a CTA
# (``floor(band end / (wave * rows_per_block))``), or the band's last whole
# tokens where those are not past "first" (a band that ends below 2 whole row
# blocks a CTA).  Since version 0.2.21 no band runs a static backward, so
# there is no static multi-chunk band and those cases skip (version
# 0.2.20's one was the static band of an FP32 weight gradient on sm_100a and
# sm_103a, past 64 and up to 128 rows per SM, where one wave of one-block
# chunks is 64 rows per SM, so its CTAs ended at 2 row blocks each; the
# fused backward of an FP32 weight gradient runs those rows since 0.2.21).
# A row-claims band, the fused band and a repeatable
# band of either weight gradient (whose CTAs claim 16-row blocks at run time
# where the rows have more blocks than its grid has CTAs): "first" and "last"
# are its first and its last whole tokens; in a band without an end (the last
# repeatable band of either weight gradient) "last" is the first whole tokens
# whose rows have more blocks than one wave of its grid has CTAs, where the
# band's first tokens are below them.  A band whose packed rows all run a
# long role (since version 0.2.20 the repeatable band of a BF16 weight
# gradient past the fused band) is timed on rows that are not packed (``z``
# the gate columns of a wider projection).  Every size comes from
# BACKWARD_BANDS and the device's SM count; the ``nth`` such band of the
# weight gradient's role, where the architecture has one.
BACKWARD_EDGES = ("first", "last")


def _edge_band(arch: str, last, band: str, kind: str) -> bool:
    """Whether the ``BACKWARD_BANDS`` band ``(last, band)`` of ``arch`` is a
    band of ``kind`` (``_band_kind`` of its module) the edge tests probe: any
    row-claims, fused or repeatable band; a static band without an end, of a
    count of rows, or
    whose end in rows per SM passes one wave of one-block chunks
    (``ctas_per_sm * rows_per_block``: only past it does a static backward
    run more chunks than CTAs)."""
    name = loader.route_module(arch, band)
    if _band_kind(name) != kind:
        return False
    if kind != "static" or last is None or isinstance(last, tuple):
        return True
    rule = loader.MODULES[name]["grid_rule"]
    return last > int(rule["ctas_per_sm"]) * int(rule["rows_per_block"])


def _backward_band_probes(kind: str) -> list:
    """``(dw_dtype, nth)`` parameters: for each weight-gradient dtype, ``1 ..
    n`` for the most ``BACKWARD_BANDS`` bands of its role that any
    architecture has of ``kind`` (``_edge_band``); for ``"static"`` at least
    ``1``, so a dtype without a static multi-chunk band skips with the
    reason."""
    params = []
    for dw_dtype, label in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        role = _backward_role(dw_dtype)
        count = max(
            sum(_edge_band(arch, last, band, kind) for last, band in bands[role])
            for arch, bands in loader.BACKWARD_BANDS.items()
        )
        if kind == "static":
            count = max(count, 1)
        params += [
            pytest.param(dw_dtype, nth, id=f"{label}-band{nth}")
            for nth in range(1, count + 1)
        ]
    return params


def _band_edge(
    dw_dtype: torch.dtype, kind: str, nth: int, edge: str
) -> tuple[int, str, float, str]:
    """``(T, module, block_share, layout)`` of ``edge`` of the ``nth`` static
    multi-chunk band (``kind`` "static"), row-claims band (``kind``
    "row_claims"), fused band (``kind`` "fused") or repeatable band (``kind``
    "repeatable") of a ``dw_dtype`` weight
    gradient on the current device
    (``BACKWARD_EDGES``), its module, the share of one row block of each
    of its CTAs in the call alone (``_block_share``) and the layout of
    :func:`_inputs`; the band's rows are
    the packed rows that run its own module (below its long role's first
    rows, ``LONG_BACKWARD_ROWS_PER_SM``; of the fused band below the
    repeatable band's, ``PACKED_LONG_BANDS``), or of a band whose first rows
    reach that cut (since version 0.2.20 the repeatable band of a BF16 weight
    gradient past the fused band) its rows that are not packed
    (``"projection"``: ``z`` the gate columns of a wider projection; its first
    rows lie below ``LONG_BACKWARD_STRIDED_ROWS_PER_SM``); skips where the
    architecture has fewer such bands, or where "last" is not past "first"
    ("last" of a band without an end: the first whole tokens past one wave of
    its grid's row blocks)."""
    arch, sms = _device()
    role = _backward_role(dw_dtype)
    bands = []
    for first, last, name in _band_rows(arch, role, sms):
        if _band_kind(name) != kind:
            continue
        # these calls' packed rows from a long cut run the long role: a band
        # whose first rows reach its cut holds none of its own (since version
        # 0.2.20 the repeatable band of a BF16 weight gradient past the fused
        # band; its rows that are not packed run its module), and the fused
        # band's packed rows end below the repeatable band's cut
        # (PACKED_LONG_BANDS)
        band = loader.MODULES[name]["role"]
        owner = loader.PACKED_LONG_BANDS.get(band, band)
        cut = loader.LONG_BACKWARD_ROWS_PER_SM.get(arch, {}).get(owner)
        layout = "packed"
        if cut is not None and cut * sms <= first:
            layout = "projection"
        elif cut is not None and owner != band and (last is None or cut * sms <= last):
            last = cut * sms - 1
        if kind == "static":
            # the first rows with more chunks than the one-wave grid has CTAs
            wave = loader.backward_ctas(name, loader.INT32_MAX, sms)
            first = max(first, wave * _rows_per_block(name) + 1)
        lowest = -(-first // H)
        if last is None or lowest * H <= last:
            bands.append((lowest, last, name, layout))
    if len(bands) < nth:
        holds = " with more chunks than CTAs" if kind == "static" else ""
        pytest.skip(
            f"{arch} ({sms} SMs) has {len(bands)} {kind} backward band(s) of "
            f"{role} holding whole tokens of {H} heads{holds}, not {nth}"
        )
    lowest, last, name, layout = bands[nth - 1]
    tokens = lowest
    if edge == "last" and last is None:
        assert kind != "static", f"{arch} {role}: the static band of {name} has no end"
        # past one wave of the grid's row blocks: the CTAs claim blocks
        wave = loader.backward_ctas(name, loader.INT32_MAX, sms)
        tokens = wave * _rows_per_block(name) // H + 1
        if tokens <= lowest:
            pytest.skip(
                f"{arch} {role} {kind} band {nth}: its first tokens ({lowest}) "
                f"are past one wave of its grid ({tokens} tokens)"
            )
    elif edge == "last":
        tokens = last // H
        if kind == "static":
            # the band end's whole row blocks a CTA, where past "first"
            wave = loader.backward_ctas(name, loader.INT32_MAX, sms)
            per_block = wave * _rows_per_block(name)
            whole = last // per_block * per_block // H
            if whole > lowest:
                tokens = whole
        if tokens <= lowest:
            pytest.skip(
                f"{arch} {role} {kind} band {nth}: its last edge ({tokens} "
                f"tokens) is not past its first ({lowest} tokens)"
            )
    rows = tokens * H
    got = loader.module_for_rows(arch, role, rows, sms, packed=layout == "packed")
    assert got == name, (arch, role, rows, layout)
    if kind == "static":
        ctas = loader.backward_ctas(name, rows, sms)
        assert _work_units(name, rows) > ctas, (arch, rows, name, ctas)
    return tokens, name, _block_share(name, rows, sms), layout


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", BACKWARD_EDGES)
@pytest.mark.parametrize(("dw_dtype", "nth"), _backward_band_probes("static"))
def test_static_backward_band_edges_slow_in_proportion_to_the_sms_held(
    dw_dtype: torch.dtype, nth: int, edge: str, ctas: int, threads: int
) -> None:
    tokens, name, block_share, _ = _band_edge(dw_dtype, "static", nth, edge)
    _backward_slows_in_proportion(
        f"static_band{nth}_{edge}", tokens, name, block_share, ctas, threads, dw_dtype
    )


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", BACKWARD_EDGES)
@pytest.mark.parametrize(("dw_dtype", "nth"), _backward_band_probes("row_claims"))
def test_row_claims_backward_band_edges_slow_in_proportion_to_the_sms_held(
    dw_dtype: torch.dtype, nth: int, edge: str, ctas: int, threads: int
) -> None:
    tokens, name, block_share, _ = _band_edge(dw_dtype, "row_claims", nth, edge)
    _backward_slows_in_proportion(
        f"row_claims_band{nth}_{edge}",
        tokens,
        name,
        block_share,
        ctas,
        threads,
        dw_dtype,
    )


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", BACKWARD_EDGES)
@pytest.mark.parametrize(("dw_dtype", "nth"), _backward_band_probes("fused"))
def test_fused_backward_band_edges_slow_in_proportion_to_the_sms_held(
    dw_dtype: torch.dtype, nth: int, edge: str, ctas: int, threads: int
) -> None:
    tokens, name, block_share, _ = _band_edge(dw_dtype, "fused", nth, edge)
    _backward_slows_in_proportion(
        f"fused_band{nth}_{edge}", tokens, name, block_share, ctas, threads, dw_dtype
    )


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", BACKWARD_EDGES)
@pytest.mark.parametrize(("dw_dtype", "nth"), _backward_band_probes("repeatable"))
def test_repeatable_backward_band_edges_slow_in_proportion_to_the_sms_held(
    dw_dtype: torch.dtype, nth: int, edge: str, ctas: int, threads: int
) -> None:
    tokens, name, block_share, layout = _band_edge(dw_dtype, "repeatable", nth, edge)
    _backward_slows_in_proportion(
        f"repeatable_band{nth}_{edge}",
        tokens,
        name,
        block_share,
        ctas,
        threads,
        dw_dtype,
        layout,
    )


# The repeatable backward's long role of a BF16 and of an FP32 weight gradient
# (``bwd_bf16_rep_long``, ``bwd_f32_rep_long``) beside the item 1 side
# kernels, by the same bound: packed rows one row block past its first rows
# (``LONG_BACKWARD_ROWS_PER_SM * SMs``), as whole tokens of H heads; its CTAs
# claim 16-row blocks at run time, many a CTA of its one-wave grid.
@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize(
    "dw_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"]
)
def test_repeatable_backward_long_role_slows_in_proportion_to_the_sms_held(
    dw_dtype: torch.dtype, ctas: int, threads: int
) -> None:
    arch, sms = _device()
    role = _backward_role(dw_dtype)
    name = loader.ROUTES[arch][role + "_rep_long"]
    start = loader.LONG_BACKWARD_ROWS_PER_SM[arch][role + "_rep"] * sms
    tokens = -(-(start + _rows_per_block(name)) // H)
    rows = tokens * H
    assert loader.module_for_rows(arch, role, rows, sms) == name, rows
    wave = loader.backward_ctas(name, rows, sms)
    assert wave == loader.backward_ctas(name, loader.INT32_MAX, sms), (rows, wave)
    assert _work_units(name, rows) > wave, (arch, rows, name, wave)
    _backward_slows_in_proportion(
        "repeatable_long" + ("_f32" if dw_dtype == torch.float32 else ""),
        tokens,
        name,
        _block_share(name, rows, sms),
        ctas,
        threads,
        dw_dtype,
    )


# The persistent forwards beside the item 1 side kernels: the CTA slots of the
# long and the extra-long forward (3 per SM) get row blocks of 32 rows, the mid
# forward's (6 per SM) row blocks of 16 rows, in the module's ``nth`` band of
# the forward bands of ``layout`` (``_forward_bands``: "packed", packed rows,
# the table of their packed class where it has the architecture
# (PACKED_CONT_FORWARD_BANDS on sm_103a and sm_107a), else
# FORWARD_BANDS; "projection", ``z`` the gate columns of a wider projection,
# PROJECTION_FORWARD_BANDS; "head_major", HEAD_MAJOR_FORWARD_BANDS on
# sm_107a and, since version 0.2.21, on sm_103a, whose bands up to 700 rows
# per SM there are those of STRIDED_FORWARD_BANDS, STRIDED_FORWARD_BANDS on
# sm_100a; "both_sliced", ``x`` and ``z`` both sliced from wider projections,
# whole-token rows of more than one head, SLICED_HEADS_FORWARD_BANDS, since
# version 0.2.21 the table of their refined class,
# SLICED_HEADS_BOTH_HI_FORWARD_BANDS, whose bands up to 400 rows per SM on
# sm_100a, 250 on sm_103a and 59 on sm_107a are those of
# STRIDED_FORWARD_BANDS, so the probes below of the rows of
# STRIDED_FORWARD_BANDS, and whose extra-long forward ends at 594 rows per SM
# on sm_100a and 605 on sm_103a; 600 and 630 in version 0.2.20), at the
# band's first and last row per SM ("band_first", "band_last"; the last band
# has no last), at the fewest whole blocks per slot past the previous band's
# end ("first") and at the most up to the band's end, or four times "first"
# in the last band, which has no end ("last"): the mid forward 1 block per
# slot on SM100 (its fewest and most; packed rows, projection rows and the
# rows of STRIDED_FORWARD_BANDS), on SM103 1 and 2 (in its first band of
# packed rows and in its band of projection rows and of the rows of
# STRIDED_FORWARD_BANDS) and 63 and 85 (in its second band of packed rows),
# on SM107 1 (packed rows), 1 and 5 (the rows of STRIDED_FORWARD_BANDS), 4
# (projection rows) and 2 and 5 (head-major rows); the long forward 2 and 4 on
# SM100 (every layout); the extra-long forward on SM100 5 (packed rows), 5 and
# 6 (projection rows and both-sliced rows) and 5 and 7 (the rows of
# STRIDED_FORWARD_BANDS), on SM103 3 and 6 (packed rows, projection rows and
# both-sliced rows) and 3 and 7 (the rows of STRIDED_FORWARD_BANDS), and on
# SM107 2 (packed rows).  A probe outside the
# band skips, and so does a last probe that is the band's first.
FORWARD_EDGES = ("band_first", "first", "last", "band_last")
FORWARD_LAYOUTS = ("packed", "both_sliced", "projection", "head_major")
# The class of the rows of each layout of ``_inputs`` (with more than one
# token, of ``H`` heads, or 16 at "cut") as the host routes them
# (``forward_class``, since version 0.2.21): packed rows PACKED_CONT_LAYOUT,
# ``x`` and ``z`` broadcast over tokens PACKED_BCAST_LAYOUT, ``x`` and ``z``
# both sliced and a gate sliced from a projection twice the row wide their
# ``_hi`` classes (from REFINE_MIN_HEADS heads), head-major rows
# HEAD_MAJOR_LAYOUT.
FORWARD_LAYOUT_CLASSES = {
    "packed": loader.PACKED_CONT_LAYOUT,
    "broadcast": loader.PACKED_BCAST_LAYOUT,
    "both_sliced": loader.SLICED_HEADS_BOTH_HI_LAYOUT,
    "projection": loader.PROJECTION_W2_HI_LAYOUT,
    "head_major": loader.HEAD_MAJOR_LAYOUT,
}


def _rows_class(x: torch.Tensor, z: torch.Tensor) -> str | None:
    """The class of a forward's rows as the host routes them
    (``loader.forward_class``), from the token and head strides of
    ``[T, H, 128]`` ``x`` and ``z`` as the kernels get them (a single token's
    passed as 0, a single head's as 128): packed rows where both head strides
    are 128 and both token strides 0 or ``H * 128``."""
    tokens, heads, _ = x.shape

    def strides(t):
        return (
            int(t.stride(0)) if tokens > 1 else 0,
            int(t.stride(1)) if heads > 1 else D,
        )

    (x_tok, x_head), (z_tok, z_head) = strides(x), strides(z)
    row = heads * D
    packed = x_head == D and z_head == D and x_tok in (0, row) and z_tok in (0, row)
    return loader.forward_class(tokens, heads, x_tok, x_head, z_tok, z_head, packed)


def _broadcast_bands(
    bands: tuple[tuple[int | None, str], ...],
) -> tuple[tuple[int | None, str], ...]:
    """The bands of packed rows of one architecture (the table of their
    packed class, ``PACKED_LAYOUT_FORWARD_BANDS``, where it has the
    architecture, else ``FORWARD_BANDS``: :func:`_forward_bands`) as a call
    of ``x`` and ``z`` broadcast over tokens runs them for the pipelined
    forwards:
    ``fwd_pipe`` in the place of ``fwd_keep_pipe`` (measured on packed rows
    only; the program of 0.2.16 there, the same bits), neighbouring bands of
    one role joined."""
    merged: list[tuple[int | None, str]] = []
    for last, band in bands:
        band = "fwd_pipe" if band == "fwd_keep_pipe" else band
        if merged and merged[-1][1] == band:
            merged[-1] = (last, band)
        else:
            merged.append((last, band))
    return tuple(merged)


def _forward_bands(layout: str) -> dict:
    """The forward bands the rows of ``layout`` run by, by architecture:
    for packed rows the table of their class (``FORWARD_LAYOUT_CLASSES``,
    ``PACKED_LAYOUT_FORWARD_BANDS``) where the architecture has one, else
    ``FORWARD_BANDS``, and for rows broadcast over tokens as such a call runs
    them (``_broadcast_bands``; its pipelined forward reads the token
    stride); else the table of the layout's class (``LAYOUT_FORWARD_BANDS``)
    where the architecture has one, else its parent class's
    (``LAYOUT_PARENT``), else ``STRIDED_FORWARD_BANDS``."""
    layout_class = FORWARD_LAYOUT_CLASSES[layout]
    if layout in ("packed", "broadcast"):
        packed = loader.PACKED_LAYOUT_FORWARD_BANDS.get(layout_class, {})
        tables = {
            arch: packed.get(arch) or bands
            for arch, bands in loader.FORWARD_BANDS.items()
        }
        if layout == "packed":
            return tables
        return {arch: _broadcast_bands(bands) for arch, bands in tables.items()}
    tables = loader.LAYOUT_FORWARD_BANDS.get(layout_class, {})
    parent = loader.LAYOUT_FORWARD_BANDS.get(loader.LAYOUT_PARENT.get(layout_class), {})
    return {
        arch: tables.get(arch) or parent.get(arch) or bands
        for arch, bands in loader.STRIDED_FORWARD_BANDS.items()
    }


def _forward_module(arch: str, rows: int, sms: int, layout: str) -> str:
    """The forward module that runs ``rows`` rows of ``layout`` on ``arch``
    with ``sms`` SMs: ``module_for_rows``' module of packed rows, of a
    broadcast over tokens that module but ``fwd_pipe`` in the place of
    ``fwd_keep_pipe`` and the module of other rows (``packed=False``, no
    layout) in the place of a forward of packed rows at their linear offsets
    (a tiny forward, ``fwd_pipe_packed``, ``fwd_keep_pipe_packed``,
    ``fwd_flush_pipe_packed``), else
    ``module_for_rows``' module with ``layout`` the layout's class
    (``FORWARD_LAYOUT_CLASSES``, packed rows' too)."""
    layout_class = FORWARD_LAYOUT_CLASSES[layout]
    if layout not in ("packed", "broadcast"):
        return loader.module_for_rows(
            arch, "fwd", rows, sms, packed=False, layout=layout_class
        )
    name = loader.module_for_rows(arch, "fwd", rows, sms, layout=layout_class)
    if layout == "packed":
        return name
    role = loader.MODULES[name]["role"]
    if role == "fwd_keep_pipe":
        return loader.ROUTES[arch]["fwd_pipe"]
    if role.endswith(("_tiny", "_packed")):
        return loader.module_for_rows(arch, "fwd", rows, sms, packed=False)
    return name


def _band_ordinals(role: str) -> tuple[int, ...]:
    """``1 .. n`` for the most bands of ``role`` in the forward bands of any
    of ``FORWARD_LAYOUTS`` any architecture routes (so no ordinal is a band
    no architecture has)."""
    count = max(
        sum(band == role for _last, band in bands)
        for layout in FORWARD_LAYOUTS
        for bands in _forward_bands(layout).values()
    )
    return tuple(range(1, count + 1))


def _forward_band(
    arch: str, role: str, nth: int, layout: str
) -> tuple[int, int | None]:
    """``(first, last)`` rows per SM of the ``nth`` band (from 1) of ``role``
    in the architecture's forward bands of ``layout``: one more than the
    previous band's end, and the band's end (``None``: no end); skips where
    the architecture has fewer bands of ``role``."""
    first, seen = 1, 0
    for last, band in _forward_bands(layout)[arch]:
        if band == role:
            seen += 1
            if seen == nth:
                return first, last
        if last is not None:
            first = int(last) + 1
    pytest.skip(f"{arch} has {seen} {layout} forward band(s) of {role}, not {nth}")


def _persistent_forward_tokens(
    role: str, edge: str, nth: int, layout: str
) -> tuple[int, int, float]:
    """``(blocks_per_slot, T, cta_share)``: the row blocks per CTA slot of the
    forward module of ``role`` (``fwd_xlong``, ``fwd_long`` or ``fwd_mid``)
    at ``edge`` of its ``nth`` band of ``layout``, the fewest tokens ``T``
    whose ``T * H`` rows give each slot that many (at "band_first" and
    "band_last" the tokens of the band's first and last row per SM and their
    blocks per slot), and the share of one CTA's blocks in the call alone
    (blocks a CTA walks over blocks a slot runs); skips where the
    architecture routes no such module or band, or the probe is outside the
    band."""
    device_index = torch.cuda.current_device()
    arch = loader.device_arch(device_index)
    name = loader.ROUTES[arch].get(role)
    if name is None:
        pytest.skip(f"{arch} routes no {role} module")
    first, last = _forward_band(arch, role, nth, layout)
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    rule = loader.MODULES[name]["grid_rule"]
    slots = int(rule["ctas_per_sm"]) * sms
    rows_per_block = int(rule["rows_per_block"])
    # rows per SM that give each slot of the SM one more row block
    step = int(rule["ctas_per_sm"]) * rows_per_block
    if edge == "band_first":
        tokens = -(-(first * sms) // H)
    elif edge == "band_last":
        if last is None:
            pytest.skip(f"{arch} {layout} {role} band {nth} has no end")
        tokens = last * sms // H
    else:
        blocks_per_slot = -(-first // step)
        if edge == "last":
            fewest = blocks_per_slot
            blocks_per_slot = 4 * blocks_per_slot if last is None else last // step
            if blocks_per_slot == fewest:
                pytest.skip(
                    f"{arch} {layout} {role} band {nth}: its last edge is its "
                    f"first ({fewest} block(s) per slot)"
                )
        assert blocks_per_slot >= 1, (arch, role, nth, edge)
        tokens = -(-(blocks_per_slot * slots * rows_per_block) // H)
    rows = tokens * H
    if not first * sms <= rows or (last is not None and rows > last * sms):
        pytest.skip(
            f"{arch}: {edge} ({rows} rows) is outside the {layout} band {nth} of "
            f"{role} ({first} to {last} rows per SM)"
        )
    assert _forward_module(arch, rows, sms, layout) == name, (layout, rows)
    (ctas, _, _) = loader.launch_grid(
        loader.MODULES[name], rows=rows, sm_count=sms, arch=arch
    )
    blocks = -(-rows // rows_per_block)
    return blocks / slots, tokens, -(-blocks // ctas) * slots / blocks


def _forward_slows_in_proportion(
    role: str,
    edge: str,
    nth: int,
    ctas: int,
    threads: int,
    layout: str,
    probe: tuple[float, int, float] | None = None,
    heads: int = H,
) -> None:
    blocks_per_slot, tokens, cta_share = (
        _persistent_forward_tokens(role, edge, nth, layout) if probe is None else probe
    )
    x, z, w, _dy = _inputs(tokens, layout, heads)
    y = torch.empty_like(x)
    want_class = FORWARD_LAYOUT_CLASSES[layout]
    assert _rows_class(x, z) == want_class, (layout, tokens, heads)

    def call():
        return (forward(x, z, w, EPS, out=y),)

    name = loader.ROUTES[loader.device_arch(x.device.index)][role]
    assert _launched(call) == [name], (role, layout, tokens)

    spin = _spin(None, ctas=ctas, threads=threads)
    if layout in HELD_MEAN_FORWARD_LAYOUTS:
        ((alone_ms, busy_ms, alone, busy),) = _interleaved_held_means(
            (call,), spin, HELD_RUNS
        )
        stat = f"held_mean runs={HELD_RUNS} trim={HELD_TRIM}"
    else:
        alone_ms, busy_ms, alone, busy = _paired_medians(call, spin, PROPORTIONAL_RUNS)
        stat = f"median runs={PROPORTIONAL_RUNS}"
    ideal = spin.sms / (spin.sms - ctas)
    bound = ideal + cta_share + PROPORTIONAL_SLACK
    ratio = busy_ms / alone_ms
    alone_min_ms = min(t for t, _ in alone)
    alone_max_ms = max(t for t, _ in alone)
    print(
        f"HELD stage=forward tokens={tokens} heads={heads} "
        f"blocks_per_slot={blocks_per_slot:g} side={ctas}x{threads} "
        f"alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} ratio={ratio:.3f} "
        f"ideal={ideal:.3f} cta_share={cta_share:.4f} "
        f"excess={ratio - ideal - cta_share:.4f} role={role} layout={layout} "
        f"edge={edge} alone_min_ms={alone_min_ms:.4f} "
        f"alone_max_ms={alone_max_ms:.4f} stat={stat}"
    )
    _check_outputs("forward", tokens, alone, busy)
    assert ratio <= bound, (
        f"tokens={tokens} ({blocks_per_slot:g} row blocks per CTA slot): {role} "
        f"alone {alone_ms:.4f} ms, beside {ctas} x {threads} side CTAs "
        f"on {ctas} SMs {busy_ms:.4f} ms ({stat}): ratio {ratio:.3f} > "
        f"{bound:.3f} (proportional {ideal:.3f} + one CTA's blocks "
        f"{cta_share:.4f} + {PROPORTIONAL_SLACK})"
    )


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", FORWARD_EDGES)
@pytest.mark.parametrize("nth", _band_ordinals("fwd_long"), ids=lambda n: f"band{n}")
@pytest.mark.parametrize("layout", FORWARD_LAYOUTS)
def test_long_forward_slows_in_proportion_to_the_sms_held(
    layout: str, nth: int, edge: str, ctas: int, threads: int
) -> None:
    _forward_slows_in_proportion("fwd_long", edge, nth, ctas, threads, layout)


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", FORWARD_EDGES)
@pytest.mark.parametrize("nth", _band_ordinals("fwd_xlong"), ids=lambda n: f"band{n}")
@pytest.mark.parametrize("layout", FORWARD_LAYOUTS)
def test_extra_long_forward_slows_in_proportion_to_the_sms_held(
    layout: str, nth: int, edge: str, ctas: int, threads: int
) -> None:
    _forward_slows_in_proportion("fwd_xlong", edge, nth, ctas, threads, layout)


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", FORWARD_EDGES)
@pytest.mark.parametrize("nth", _band_ordinals("fwd_mid"), ids=lambda n: f"band{n}")
@pytest.mark.parametrize("layout", FORWARD_LAYOUTS)
def test_mid_forward_slows_in_proportion_to_the_sms_held(
    layout: str, nth: int, edge: str, ctas: int, threads: int
) -> None:
    _forward_slows_in_proportion("fwd_mid", edge, nth, ctas, threads, layout)


# The pipelined forwards (the deterministic package's forward programs with
# a gate that does not flush and, since version 0.2.21, builds of that
# package's forward with its own gate, ``fwd_flush_pipe``,
# ``fwd_layout_flush_pipe`` and ``fwd_flush_pipe_packed``: CTA slots of 6 per
# SM, row blocks of 16 rows,
# one CTA a block below their cut of rows per SM, then whole waves whose CTAs
# walk at most 2 blocks; each role's grid rule is that of the deterministic
# program it is built from, ``_PIPELINED_COUNTERPARTS``) in their ``nth``
# band of ``layout``: at the band's first and last row per SM ("band_first",
# "band_last"; the last band has no last), at the probes of the
# deterministic package's own test, the most whole blocks per slot below the
# cut ("below"), the fewest whole waves at or above it ("first") and four times
# that ("last"), and at the cut itself ("cut": tokens of one head, of 16 heads
# of projection, head-major and both-sliced rows, so that the rows are exactly
# the cut times the SMs, the first row count of whole waves).  The cut is the
# record's
# ``persistent_from_rows_per_sm`` of the architecture on packed rows and, on
# rows the kernel does not read as packed (``broadcast``: ``x`` and ``z`` one
# token broadcast over the others, in the bands of packed rows as such a call
# runs them, ``_broadcast_bands``; ``projection`` and ``head_major`` rows),
# its ``persistent_from_rows_per_sm_strided`` (500 rows per SM on sm_100a, 400
# on sm_103a and sm_107a); ``both_sliced`` rows (whole-token rows of more
# than one head, ``SLICED_HEADS_FORWARD_BANDS``) run ``fwd_layout_pipe`` from
# 601 to 2000 rows per SM on sm_100a, from 631 to 1850 on sm_103a and from 481
# to 1001 on sm_107a (version 0.2.20); broadcast rows run no pipelined forward
# on sm_107a.  The
# probes on packed rows, as blocks per slot (a slot's block is 96 rows per
# SM): below, first and last 85, 86 and 344 on sm_100a (8160, 8256 and 33024
# rows per SM, and "cut", 8192: all in the band of ``fwd_pipe`` from 521,
# which has no end since version 0.2.17), 58, 60 and 240 on sm_103a (5568,
# 5760 and 23040: "below", "first" and "cut", 5600, in the first band of
# ``fwd_pipe``, 601 to 6000, "last" in its second, from 8193) and 85, 86 and
# 344 on sm_107a ("below" and "cut", 8192, in the band of ``fwd_pipe_packed``,
# 281 to 8192, "first" and "last" in the band of ``fwd_keep_pipe_packed``,
# from 8193); the band of ``fwd_keep_pipe`` (sm_100a 37 to 85 rows per SM,
# its most rows of one CTA a block) holds no probe but its first and last
# rows.  The probes on rows not read as packed: 5, 6 and 24 on sm_100a
# (480, 576 and 2304 rows per SM; the cut 500) and 4, 6 and 24 on sm_103a and
# sm_107a (384, 576 and 2304; the cut 400).  On broadcast rows that cut lies
# in the extra-long forward's band (sm_100a: 401 to 520 rows per SM; sm_103a:
# 241 to 600), so the pipelined forward does not run broadcast rows at it, and
# "below" and "cut" skip on both and "first" on sm_103a: on sm_100a "first"
# and "last" run in the second band of ``fwd_pipe`` (from 521), whose first
# row is the fewest of whole waves, and its first band (37 to 85, where packed
# rows run ``fwd_keep_pipe``) runs one CTA a block up to its last row; on
# sm_103a "last" runs in its first band (601 to 6000), whose rows are all
# whole waves.  On projection rows "last" runs in the band of
# ``fwd_layout_keep_pipe`` on sm_100a (2001 to 3000); the bands of
# ``fwd_layout_pipe`` (sm_100a 600 to 2000, sm_103a 624 to 2000) lie past the
# cut and hold their first and last rows only, and so does its band of
# ``both_sliced`` rows on sm_100a and sm_103a (601 to 2000 and 631 to 1850:
# past "first", 576 rows per SM, and below "last", 2304), while on sm_107a
# that band (481 to 1001) holds "first" too; on sm_107a
# "below"
# and "cut" lie in the mid forward's band (301 to 442), so the first band of
# ``fwd_layout_keep_pipe`` (60 to 300) holds its first and last rows only,
# "first" and "last" run in the band of ``fwd_layout_pipe`` (443 to 2999), and
# the second band of ``fwd_layout_keep_pipe`` (from 3000) holds its first rows
# only.  On head-major rows (sm_107a) the band of ``fwd_layout_keep_pipe`` (60
# to 100) holds its first and last rows only, and no band runs
# ``fwd_layout_pipe``.  A probe outside the band skips.
# The rows per SM above are version 0.2.20's bands; since version 0.2.21
# the rows run the tables of their refined classes (``_forward_bands``), and
# an edge outside its band skips.
PIPELINED_FORWARD_EDGES = ("band_first", "band_last", "below", "first", "last", "cut")
PIPELINED_FORWARD_LAYOUTS = (*FORWARD_LAYOUTS, "broadcast")
# The pipelined forwards and the role of the deterministic package's program
# each is built from, whose grid rule it takes: ``fwd_pipe``,
# ``fwd_layout_pipe`` and, since version 0.2.21, ``fwd_layout_xef_pipe`` and
# ``fwd_layout_znp2_pipe`` on sm_100a and sm_103a and ``fwd_keep_pipe`` and
# ``fwd_layout_keep_pipe`` on sm_100a that package's forward of rows of any
# layout (``fwd``), on sm_107a ``fwd_layout_pipe`` and ``fwd_layout_keep_pipe``
# its sm_107a forward of rows of any layout (``fwd``) and ``fwd_pipe_packed``
# and ``fwd_keep_pipe_packed`` its sm_107a forward of packed rows
# (``fwd_packed``), and, since version 0.2.21, ``fwd_flush_pipe`` (sm_100a,
# sm_103a) and ``fwd_layout_flush_pipe`` (sm_103a, sm_107a), builds of that
# package's forward with its own gate, its forward of rows of any layout
# (``fwd``, with the cuts of the architectures each build is routed on), and
# ``fwd_flush_pipe_packed`` (sm_107a), its sm_107a forward of packed rows with
# its own gate (``fwd_packed``).
_PIPELINED_COUNTERPARTS = {
    "fwd_pipe": "fwd",
    "fwd_keep_pipe": "fwd",
    "fwd_layout_pipe": "fwd",
    "fwd_layout_keep_pipe": "fwd",
    "fwd_layout_xef_pipe": "fwd",
    "fwd_layout_znp2_pipe": "fwd",
    "fwd_flush_pipe": "fwd",
    "fwd_layout_flush_pipe": "fwd",
    "fwd_pipe_packed": "fwd_packed",
    "fwd_keep_pipe_packed": "fwd_packed",
    "fwd_flush_pipe_packed": "fwd_packed",
}
# Heads of the tokens of the "cut" edge: one, but 16 (REFINE_MIN_HEADS) for
# head-major rows, whose one-head rows are packed, for projection rows, whose
# one-head rows are whole-token rows of one head, and for ``x`` and ``z``
# both sliced, whose rows of fewer heads are of other classes: 16 heads keep
# the class of the rows of ``H`` heads (``FORWARD_LAYOUT_CLASSES``; every cut
# is a multiple of 4 rows per SM, and 4 divides 148, 152, 212 and 216 SMs).
_CUT_HEADS = {"head_major": 16, "projection": 16, "both_sliced": 16}


def _pipelined_cases() -> list:
    """``(role, layout, nth)`` of every band ordinal of each pipelined role
    (``_PIPELINED_COUNTERPARTS``) up to its most bands of ``layout`` on any
    architecture; a role of packed rows only, which a broadcast over tokens
    never runs, takes no broadcast case."""
    cases = []
    for role in _PIPELINED_COUNTERPARTS:
        for layout in PIPELINED_FORWARD_LAYOUTS:
            if layout == "broadcast" and role.endswith("_packed"):
                continue
            count = max(
                sum(band == role for _last, band in bands)
                for bands in _forward_bands(layout).values()
            )
            cases += [
                pytest.param(role, layout, nth, id=f"{role}-{layout}-band{nth}")
                for nth in range(1, count + 1)
            ]
    return cases


# The layouts whose probes compare ``_held_mean`` of ``HELD_RUNS`` alone and
# busy samples (as the first-band tests do), not the medians of
# ``PROPORTIONAL_RUNS`` pairs, with the same bound.  A call on rows broadcast
# over tokens reads one token and writes only ``y``, so in the first band of
# sm_100a and near the cut of such rows (the first rows of the bands past it,
# "band_first", and "first") it takes a few microseconds, and on SM100 and
# SM103 the event timer reads a call that short on steps about 1 microsecond
# apart.  There one CTA's share of the blocks is small, and beside one held SM
# the bound is only a few percent above the ratio of the extra round of CTAs:
# for such a call less than one step of the timer.  A median of seven samples
# lands on one step or another; the mean weighs the steps as often as they
# occur.
HELD_MEAN_FORWARD_LAYOUTS = ("broadcast",)


def _pipelined_forward_tokens(
    role: str, nth: int, edge: str, layout: str
) -> tuple[float, int, float, int]:
    """``(blocks_per_slot, T, cta_share, heads)`` of
    :func:`_persistent_forward_tokens` for the pipelined forward ``role``
    (one of ``_PIPELINED_COUNTERPARTS``) at ``edge`` of its ``nth`` band of
    ``layout``, and the heads of its tokens (at "cut" one, or
    ``_CUT_HEADS``, else ``H``); skips where the architecture routes no such
    module or band, or the probe is outside the band.  The pipelined
    forward's grid rule is that of the deterministic package's program of
    its ``_PIPELINED_COUNTERPARTS`` role on the architecture, with the cuts
    of the architectures the record is built for."""
    device_index = torch.cuda.current_device()
    arch = loader.device_arch(device_index)
    name = loader.ROUTES[arch].get(role)
    if name is None:
        pytest.skip(f"{arch} routes no {role} module")
    if layout == "broadcast" and role.endswith("_packed"):
        pytest.skip(f"{arch}: rows broadcast over tokens run no {role}")
    first, last = _forward_band(arch, role, nth, layout)
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    rule = loader.MODULES[name]["grid_rule"]
    det_role = _PIPELINED_COUNTERPARTS[role]
    det_rule = det_loader.MODULES[det_loader.route_module(arch, det_role)]["grid_rule"]
    # that rule's cuts of the architectures the record is built for (a build
    # routed on fewer architectures than its counterpart keys fewer)
    arches = loader.MODULES[name]["arches"]
    det_rule = {
        key: (
            {a: cut for a, cut in value.items() if a in arches}
            if isinstance(value, dict)
            else value
        )
        for key, value in det_rule.items()
    }
    assert rule == det_rule, (arch, role, rule, det_rule)
    slots = int(rule["ctas_per_sm"]) * sms
    rows_per_block = int(rule["rows_per_block"])
    most = int(rule["max_blocks_per_cta"])
    # rows the kernel reads as packed; a broadcast is not
    packed = layout == "packed"
    key = "persistent_from_rows_per_sm"
    if not packed and key + "_strided" in rule:
        key += "_strided"
    start = int(rule[key][arch])
    # rows per SM that give each slot of the SM one more row block
    step = int(rule["ctas_per_sm"]) * rows_per_block
    heads = H
    if edge == "band_first":
        tokens = -(-(first * sms) // H)
    elif edge == "band_last":
        if last is None:
            pytest.skip(f"{arch} {layout} {role} band {nth} has no end")
        tokens = last * sms // H
    elif edge == "cut":
        heads = _CUT_HEADS.get(layout, 1)
        if start * sms % heads:
            pytest.skip(f"{arch}: {start * sms} rows are not whole tokens")
        tokens = start * sms // heads
    else:
        if edge == "below":
            blocks_per_slot = (start - 1) // step
        else:
            blocks_per_slot = -(-start // (step * most)) * most
            if edge == "last":
                blocks_per_slot *= 4
        tokens = -(-(blocks_per_slot * slots * rows_per_block) // H)
    rows = tokens * heads
    if not first * sms <= rows or (last is not None and rows > last * sms):
        pytest.skip(
            f"{arch}: {edge} ({rows} rows) is outside the {layout} band {nth} of "
            f"{role} ({first} to {last} rows per SM)"
        )
    if edge in ("below", "first", "last", "cut"):
        assert (rows >= start * sms) == (edge != "below"), (edge, rows, start)
    assert _forward_module(arch, rows, sms, layout) == name, (layout, rows)
    (ctas, _, _) = loader.launch_grid(
        loader.MODULES[name], rows=rows, sm_count=sms, arch=arch, packed=packed
    )
    blocks = -(-rows // rows_per_block)
    return blocks / slots, tokens, -(-blocks // ctas) * slots / blocks, heads


@pytest.mark.parametrize(
    "ctas,threads", PROPORTIONAL_SIDES, ids=["1x128", "16x640", "32x640"]
)
@pytest.mark.parametrize("edge", PIPELINED_FORWARD_EDGES)
@pytest.mark.parametrize(("role", "layout", "nth"), _pipelined_cases())
def test_pipelined_forward_slows_in_proportion_to_the_sms_held(
    role: str, layout: str, nth: int, edge: str, ctas: int, threads: int
) -> None:
    *probe, heads = _pipelined_forward_tokens(role, nth, edge, layout)
    _forward_slows_in_proportion(
        role, edge, nth, ctas, threads, layout, tuple(probe), heads
    )


# The forwards of the first forward bands: the tiny forwards (packed rows:
# on sm_100a and sm_103a the 32-lane tiny forward, then the tiny forward; on
# sm_107a the tiny forward) and the short forward (other layouts, here ``z``
# the gate columns of a wider projection).  The rows per SM of their token
# counts on each architecture (rows in the band, its first ones past the
# previous band's end, and the end of the band, the largest, up to which the
# architecture runs the module: the 32-lane tiny forward 4 on sm_100a and 12
# on sm_103a; the tiny forward 36 on sm_100a and sm_103a, past the deterministic
# package's cut of its own tiny forward, 24 on sm_100a and 32 on sm_103a, up
# to which that package runs its 32-lane tiny forward (probed at that cut and
# past it), and 65 on sm_107a; the short forward 12 on sm_100a and sm_103a
# and 59 on sm_107a; every probe in its band on 148 and 152 SMs), and the
# side kernels of the item 1 test beside them, the issue's three with the
# default carveout and 16 CTAs of 1024 threads with the max-shared carveout.
FIRST_FORWARD_ROWS_PER_SM = {
    "fwd_l32_tiny": {
        "sm_100a": (1, 4),
        "sm_103a": (1, 12),
    },
    "fwd_tiny": {
        "sm_100a": (5, 12, 24, 25, 31, 36),
        "sm_103a": (13, 24, 32, 33, 36),
        "sm_107a": (1, 10, 30, 43, 65),
    },
    "fwd_short": {
        "sm_100a": (1, 12),
        "sm_103a": (1, 12),
        "sm_107a": (1, 10, 30, 59),
    },
}
FIRST_FORWARD_PROBES = [
    pytest.param(role, rows_per_sm, id=f"{role}-{rows_per_sm}")
    for role, by_arch in FIRST_FORWARD_ROWS_PER_SM.items()
    for rows_per_sm in sorted(set().union(*by_arch.values()))
]
SHORT_FORWARD_SIDES = ((1, 128, None), (16, 640, None), (32, 640, None)) + (
    (16, 1024, CARVEOUT_MAX_SHARED),
)
SHORT_EXTRA_MS = 0.0015
# Samples per call of a held measurement (alone and beside the side kernel,
# the compared calls interleaved round by round, an even count so that each
# call goes first as often; the pipelined forwards' probes of
# HELD_MEAN_FORWARD_LAYOUTS take one call's), and the share of the fastest and
# of the slowest that _held_mean leaves out at each end (2 of 20).
HELD_RUNS = 20
HELD_TRIM = 0.1
# A held measurement counts when each compared call's alone mean is at most
# this many times its fastest alone sample in that measurement (a slow stretch
# of the host or the GPU moves the mean of calls of a few microseconds);
# otherwise it is taken again, at most SHORT_EXTRA_ATTEMPTS more times.
SHORT_MAX_ALONE_SPREAD = 1.7
SHORT_EXTRA_ATTEMPTS = 2


def _first_forward(role: str, rows_per_sm: int) -> tuple[int, str, str]:
    """``(T, layout, module)``: the most tokens ``T`` whose ``T * H`` rows stay
    within ``rows_per_sm`` rows per SM, one of the architecture's
    ``FIRST_FORWARD_ROWS_PER_SM`` of ``role`` (the largest the end of its
    band, the role's one band of the layout), at least one token of packed
    rows for the tiny forwards and two of the projection layout for the short
    forward (a single token's rows are packed whatever the layout; the short
    forward ends where it ends in ``STRIDED_FORWARD_BANDS``), the layout and
    ``role``'s module, where the architecture routes it (skips elsewhere)."""
    device_index = torch.cuda.current_device()
    arch = loader.device_arch(device_index)
    name = loader.ROUTES[arch].get(role)
    if name is None:
        pytest.skip(f"{arch} routes no {role} module")
    probes = FIRST_FORWARD_ROWS_PER_SM[role].get(arch, ())
    if rows_per_sm not in probes:
        pytest.skip(f"{arch} does not probe {rows_per_sm} rows per SM of {role}")
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    layout = "packed" if role.endswith("_tiny") else "projection"
    bands = _forward_bands(layout)[arch]
    assert sum(band == role for _last, band in bands) == 1, (arch, role, bands)
    first, last = _forward_band(arch, role, 1, layout)
    assert last == max(probes) and first <= min(probes), (arch, role, first, last)
    if layout != "packed":
        other = _forward_band(arch, role, 1, "both_sliced")
        assert other == (first, last), (arch, role, other, first, last)
    tokens = max(1 if layout == "packed" else 2, rows_per_sm * sms // H)
    assert _forward_module(arch, tokens * H, sms, layout) == name, (layout, tokens)
    return tokens, layout, name


@pytest.mark.parametrize(("role", "rows_per_sm"), FIRST_FORWARD_PROBES)
def test_first_band_forward_keeps_its_speed_beside_a_resident_kernel(
    role: str, rows_per_sm: int
) -> None:
    tokens, layout, name = _first_forward(role, rows_per_sm)
    x, z, w, _dy = _inputs(tokens, layout)
    y = torch.empty_like(x)

    def call():
        return (forward(x, z, w, EPS, out=y),)

    assert _launched(call) == [name], (role, layout, tokens)
    side = torch.cuda.Stream()
    for _ in range(WARMUP):
        _timed(call, side=None)
    alone, busy = [], []
    for _ in range(RUNS):
        alone.append(_timed(call, side=None))
        busy.append(_timed(call, side=side))
    alone_ms = statistics.median(t for t, _ in alone)
    busy_ms = statistics.median(t for t, _ in busy)
    print(
        f"STALL stage={role} layout={layout} tokens={tokens} heads={H} "
        f"alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
        f"ratio={busy_ms / alone_ms:.3f} extra_ms={busy_ms - alone_ms:.4f}"
    )
    _check_outputs("forward", tokens, alone, busy)
    assert _keeps_its_speed(alone_ms, busy_ms), (
        f"{role} tokens={tokens}: {busy_ms:.4f} ms beside a resident "
        f"kernel vs {alone_ms:.4f} ms alone"
    )


@pytest.mark.parametrize(("role", "rows_per_sm"), FIRST_FORWARD_PROBES)
def test_first_band_forward_starts_beside_an_all_sm_kernel_with_the_max_shared_carveout(
    role: str, rows_per_sm: int
) -> None:
    tokens, layout, name = _first_forward(role, rows_per_sm)
    x, z, w, _dy = _inputs(tokens, layout)
    y = torch.empty_like(x)

    def call():
        return (forward(x, z, w, EPS, out=y),)

    assert _launched(call) == [name], (role, layout, tokens)
    alone_ms, busy_ms, alone, busy = _paired_medians(
        call, _spin(CARVEOUT_MAX_SHARED), ALL_SM_RUNS
    )
    print(
        f"ALL_SM stage={role} layout={layout} tokens={tokens} heads={H} "
        f"carveout=max_shared alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
        f"extra_ms={busy_ms - alone_ms:.4f}"
    )
    _check_outputs("forward", tokens, alone, busy)
    assert busy_ms - alone_ms <= MAX_ALL_SM_EXTRA_MS, (
        f"tokens={tokens}: {role} alone {alone_ms:.4f} ms, beside an "
        f"all-SM kernel with the max-shared carveout {busy_ms:.4f} ms (at most "
        f"{MAX_ALL_SM_EXTRA_MS} ms more)"
    )


@pytest.mark.parametrize(
    "ctas,threads,carveout",
    SHORT_FORWARD_SIDES,
    ids=["1x128", "16x640", "32x640", "16x1024-max_shared"],
)
@pytest.mark.parametrize(("role", "rows_per_sm"), FIRST_FORWARD_PROBES)
def test_first_band_forward_ends_no_later_than_the_forward_beside_held_sms(
    role: str, rows_per_sm: int, ctas: int, threads: int, carveout: int | None
) -> None:
    tokens, layout, name = _first_forward(role, rows_per_sm)
    x, z, w, _dy = _inputs(tokens, layout)
    y = torch.empty_like(x)
    y_det = torch.empty_like(x)

    def call():
        return (forward(x, z, w, EPS, out=y),)

    def call_det():
        # the deterministic package's forward as it routes these rows
        # (cake_jit.forward_module)
        return (
            det_pkg.cake_rmsnorm_silu_gate_det_train_forward(x, z, w, EPS, out=y_det),
        )

    assert _launched(call) == [name], (role, layout, tokens)
    arch, sms = _device()

    def strides(t):
        # as the deterministic package passes them: a single token's stride
        # as 0, a single head's as 128
        return (t.stride(0) if tokens > 1 else 0, t.stride(1) if H > 1 else D)

    det_name = det_loader.forward_module(
        arch, tokens * H, H, sms, *strides(x), *strides(z)
    )
    assert _launched(call_det, det_loader) == [det_name], (role, layout, tokens)
    spin = _spin(carveout, ctas=ctas, threads=threads)
    side = f"{ctas}x{threads}" + ("s" if carveout is not None else "")
    attempts = 1 + SHORT_EXTRA_ATTEMPTS
    for attempt in range(1, attempts + 1):
        short_means, det_means = _interleaved_held_means(
            (call, call_det), spin, HELD_RUNS
        )
        alone_ms, busy_ms, alone, busy = short_means
        det_alone_ms, det_busy_ms, det_alone, det_busy = det_means
        alone_min_ms = min(t for t, _ in alone)
        det_alone_min_ms = min(t for t, _ in det_alone)
        spread = max(alone_ms / alone_min_ms, det_alone_ms / det_alone_min_ms)
        counts = spread <= SHORT_MAX_ALONE_SPREAD
        print(
            f"HELD stage={role} layout={layout} tokens={tokens} heads={H} side={side} "
            f"alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
            f"det_alone_ms={det_alone_ms:.4f} det_busy_ms={det_busy_ms:.4f} "
            f"busy_vs_det={busy_ms / det_busy_ms:.3f} "
            f"alone_min_ms={alone_min_ms:.4f} det_alone_min_ms={det_alone_min_ms:.4f} "
            f"alone_spread={spread:.3f} attempt={attempt}/{attempts} "
            f"counts={int(counts)} runs={HELD_RUNS} trim={HELD_TRIM}"
        )
        # each module's and each package's y repeats its own bits: two programs
        # may associate a row's sum of squares differently, and the
        # deterministic forward's approximate gate and rstd need not give this
        # package's bits
        _check_outputs("forward", tokens, alone, busy)
        _check_outputs("forward", tokens, det_alone, det_busy)
        if counts:
            break
    assert (
        busy_ms <= det_busy_ms * (1 + PROPORTIONAL_SLACK)
        or busy_ms - det_busy_ms <= SHORT_EXTRA_MS
    ), (
        f"tokens={tokens}: beside {ctas} x {threads} side CTAs ({side}) the "
        f"{role} took {busy_ms:.4f} ms, the deterministic forward "
        f"{det_busy_ms:.4f} ms (at most {1 + PROPORTIONAL_SLACK:.2f} times or "
        f"{SHORT_EXTRA_MS} ms more; measurement {attempt} of at most {attempts}, "
        f"alone spread {spread:.3f}, "
        + ("counted)" if counts else f"none counted: above {SHORT_MAX_ALONE_SPREAD})")
    )


# The small-row backwards of a BF16 and an FP32 weight gradient: one token and
# five tokens of H heads (48 and 240 rows, in the role's first small-row
# BACKWARD_BANDS band that holds whole tokens of H heads on every
# architecture: for a BF16 weight gradient the short backward, past the solo
# band, up to 16 rows, which holds none), and "second_band": the first whole
# tokens of H heads in the second of the role's small-row bands that hold
# such tokens (the exact tiny backward of a BF16 weight
# gradient on SM100 and SM107, past the short backward's band; skipped where the role has one such band), beside the short
# forward's side kernels; their held test takes the short forward's bound,
# slack and SHORT_MAX_ALONE_SPREAD.  And "past": the first whole tokens of H
# heads past the role's last small-row band (by the band ends of
# BACKWARD_BANDS: 6 tokens past 256 rows, 11 tokens past 512), where the
# module of the role's next band takes over from the small-row backward (for
# a BF16 weight gradient the fused backward, on SM107 the repeatable backward,
# for an FP32 one the repeatable backward); it runs in the keeps-speed and the
# max-shared start tests only.
SHORT_BACKWARD_PROBES = ("1x48", "5x48", "second_band", "past")
SHORT_BACKWARD_DW_DTYPES = pytest.mark.parametrize(
    "dw_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"]
)
SHORT_BACKWARD_SIDES = SHORT_FORWARD_SIDES
# cudaSharedmemCarveoutMaxL1.  The test below checks that the small-row backward
# starts beside a side kernel holding every SM without
# shared memory with this or the default carveout (at most
# MAX_ALL_SM_EXTRA_MS more than alone), or on the architectures of
# SHORT_BACKWARD_WAITS_FOR_SMALL_CARVEOUT that it ends at most
# MAX_ALL_SM_EXTRA_MS after the backward it replaces (the module of the role's
# first band past its small-row bands) beside that side kernel.
CARVEOUT_MAX_L1 = 0


# Why the small-carveout and held tests skip the "past" probe: the backward it
# runs is the backward a small-row backward replaces (a held test would
# compare it with itself), and this file asserts no start of the chunked, the
# row-claims, the fused or the repeatable backwards beside a side kernel
# holding every SM with
# a small carveout ("a side kernel holding every SM with a small carveout can delay
# its start until the side kernel exits (no test here asserts that delay;
# documented in cake_pplx.cake_rmsnorm_silu_gate_nondet_train)").
PAST_PROBE_SKIP = (
    "the backward past the small-row band: it is the backward a small-row "
    "backward replaces, and a side kernel holding every SM with a small "
    "carveout can delay its start until the side kernel exits (no test here "
    "asserts that delay; documented in "
    "cake_pplx.cake_rmsnorm_silu_gate_nondet_train)"
)


def _small_row_bands(arch: str, role: str, sms: int) -> list[tuple[int, int, str]]:
    """``(first, last, module)`` of each small-row ``BACKWARD_BANDS`` band of
    ``role`` on ``arch`` with ``sms`` SMs (``BAND_ROLES``: a count of rows
    each) that holds rows, in order (``_band_rows``)."""
    return [
        (first, last, name)
        for first, last, name in _band_rows(arch, role, sms)
        if loader.MODULES[name]["role"] in loader.BAND_ROLES
        and last is not None
        and first <= last
    ]


def _past_small_row_bands(arch: str, role: str, sms: int) -> tuple[int, str]:
    """``(first row, module)`` of the first ``BACKWARD_BANDS`` band of
    ``role`` on ``arch`` with ``sms`` SMs past its small-row bands
    (``BAND_ROLES``) that holds rows: the backward a small-row backward
    replaces."""
    for first, last, name in _band_rows(arch, role, sms):
        if loader.MODULES[name]["role"] in loader.BAND_ROLES:
            continue
        if last is None or first <= last:
            return first, name
    raise AssertionError(f"{arch} {role}: no band past the small-row bands")


def _short_backward(
    probe: str, dw_dtype: torch.dtype, *, past: bool = False
) -> tuple[int, str, str]:
    """``(tokens, the probed backward, the backward it replaces)`` of the
    ``SHORT_BACKWARD_PROBES`` entry ``probe`` for a ``dw_dtype`` weight
    gradient: the tokens of H heads (for ``second_band`` the first whole
    tokens in the second of the role's small-row ``BACKWARD_BANDS`` bands
    that hold whole tokens of H heads, for
    ``past`` the first whole tokens past the role's small-row bands), the
    module that runs their rows and the module of the role's first band past
    its small-row bands (``_past_small_row_bands``).  ``past`` probes run that
    module and skip unless ``past`` is set; ``second_band`` probes skip where
    the role has no second small-row band holding whole tokens; the others
    skip where no small-row band holds their rows."""
    arch, sms = _device()
    role = _backward_role(dw_dtype)
    first, replaced = _past_small_row_bands(arch, role, sms)
    if probe == "past":
        if not past:
            pytest.skip(PAST_PROBE_SKIP)
        tokens = -(-first // H)
        name = loader.module_for_rows(arch, role, tokens * H, sms)
        assert name == replaced, (arch, role, tokens, name)
        return tokens, name, replaced
    if probe == "second_band":
        # the small-row bands that hold whole tokens of H heads (the solo band
        # of a BF16 weight gradient, up to 16 rows, holds none)
        bands = [
            (band_first, band_last, name)
            for band_first, band_last, name in _small_row_bands(arch, role, sms)
            if -(-band_first // H) * H <= band_last
        ]
        if len(bands) < 2:
            pytest.skip(
                f"{arch} has {len(bands)} small-row band(s) of {role} holding "
                f"whole tokens of {H} heads"
            )
        band_first, band_last, name = bands[1]
        tokens = -(-band_first // H)
        if tokens * H > band_last:
            pytest.skip(
                f"{arch} {role}: the second small-row band ({band_first}-"
                f"{band_last} rows) holds no whole tokens of {H} heads"
            )
        got = loader.module_for_rows(arch, role, tokens * H, sms)
        assert got == name, (arch, role, tokens, got)
        return tokens, name, replaced
    tokens = int(probe.split("x")[0])
    name = loader.module_for_rows(arch, role, tokens * H, sms)
    if loader.MODULES[name]["role"] not in loader.BAND_ROLES:
        pytest.skip(f"{arch} runs no small-row backward for {tokens * H} rows")
    return tokens, name, replaced


@pytest.mark.parametrize("probe", SHORT_BACKWARD_PROBES)
@SHORT_BACKWARD_DW_DTYPES
def test_short_backward_keeps_its_speed_beside_a_resident_kernel(
    dw_dtype: torch.dtype, probe: str
) -> None:
    tokens, name, _replaced = _short_backward(probe, dw_dtype, past=True)
    x, z, w, dy = _inputs(tokens)
    workspace = workspace_for(tokens * H, x.device)
    dw = torch.empty(D, dtype=dw_dtype, device=x.device)

    def call():
        return backward(dy, x, z, w, EPS, grad_weight=dw, workspace=workspace)

    side = torch.cuda.Stream()
    for _ in range(WARMUP):
        _timed(call, side=None)
    alone, busy = [], []
    for _ in range(RUNS):
        alone.append(_timed(call, side=None))
        busy.append(_timed(call, side=side))
    alone_ms = statistics.median(t for t, _ in alone)
    busy_ms = statistics.median(t for t, _ in busy)
    print(
        f"STALL stage=short_backward tokens={tokens} heads={H} dw={dw_dtype} "
        f"alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
        f"ratio={busy_ms / alone_ms:.3f} extra_ms={busy_ms - alone_ms:.4f}"
    )
    _check_outputs(
        "backward", tokens, alone, busy, _dw_reference(dy, x, z), module=name
    )
    assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
    assert _keeps_its_speed(alone_ms, busy_ms), (
        f"short backward tokens={tokens}: {busy_ms:.4f} ms beside a resident "
        f"kernel vs {alone_ms:.4f} ms alone"
    )


@pytest.mark.parametrize("probe", SHORT_BACKWARD_PROBES)
@SHORT_BACKWARD_DW_DTYPES
def test_short_backward_starts_beside_an_all_sm_kernel_with_the_max_shared_carveout(
    dw_dtype: torch.dtype, probe: str
) -> None:
    tokens, name, _replaced = _short_backward(probe, dw_dtype, past=True)
    x, z, w, dy = _inputs(tokens)
    workspace = workspace_for(tokens * H, x.device)
    dw = torch.empty(D, dtype=dw_dtype, device=x.device)

    def call():
        return backward(dy, x, z, w, EPS, grad_weight=dw, workspace=workspace)

    alone_ms, busy_ms, alone, busy = _paired_medians(
        call, _spin(CARVEOUT_MAX_SHARED), ALL_SM_RUNS
    )
    print(
        f"ALL_SM stage=short_backward tokens={tokens} heads={H} dw={dw_dtype} "
        f"carveout=max_shared alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
        f"extra_ms={busy_ms - alone_ms:.4f}"
    )
    _check_outputs(
        "backward", tokens, alone, busy, _dw_reference(dy, x, z), module=name
    )
    assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
    assert busy_ms - alone_ms <= MAX_ALL_SM_EXTRA_MS, (
        f"tokens={tokens}: short backward alone {alone_ms:.4f} ms, beside an "
        f"all-SM kernel with the max-shared carveout {busy_ms:.4f} ms (at most "
        f"{MAX_ALL_SM_EXTRA_MS} ms more; the side kernel lives {ALL_SM_SPIN_MS} ms)"
    )


# Architectures on which the small-row backward (the exact tiny backward,
# 19584 bytes a CTA at 4 teams) does not start beside a side kernel holding
# every SM with a small carveout (the default or the maximum-L1 one) until that
# kernel exits (observed on R200): there it
# must end at most MAX_ALL_SM_EXTRA_MS after the backward it replaces (the
# module of the role's first band past its small-row bands, on SM107 the
# repeatable backward, 18176 bytes a CTA, for a BF16 and for an FP32 weight
# gradient) beside it.
SHORT_BACKWARD_WAITS_FOR_SMALL_CARVEOUT = ("sm_107a",)


@pytest.mark.parametrize("probe", SHORT_BACKWARD_PROBES)
@SHORT_BACKWARD_DW_DTYPES
@pytest.mark.parametrize("carveout", [None, CARVEOUT_MAX_L1], ids=["default", "max_l1"])
def test_short_backward_beside_an_all_sm_kernel_with_a_small_carveout(
    carveout: int | None, dw_dtype: torch.dtype, probe: str
) -> None:
    tokens, name, replaced = _short_backward(probe, dw_dtype)
    x, z, w, dy = _inputs(tokens)
    workspace = workspace_for(tokens * H, x.device)
    dw = torch.empty(D, dtype=dw_dtype, device=x.device)

    def call():
        return backward(dy, x, z, w, EPS, grad_weight=dw, workspace=workspace)

    alone_ms, busy_ms, alone, busy = _paired_medians(call, _spin(carveout), ALL_SM_RUNS)
    label = "default" if carveout is None else "max_l1"
    print(
        f"ALL_SM stage=short_backward tokens={tokens} heads={H} "
        f"dw={dw_dtype} carveout={label} alone_ms={alone_ms:.4f} "
        f"busy_ms={busy_ms:.4f} extra_ms={busy_ms - alone_ms:.4f}"
    )
    _check_outputs(
        "backward", tokens, alone, busy, _dw_reference(dy, x, z), module=name
    )
    assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
    if loader.device_arch(x.device.index) in SHORT_BACKWARD_WAITS_FOR_SMALL_CARVEOUT:

        def call_replaced():
            # the module the short backward replaces at these rows
            return _backward_with(replaced, dy, x, z, w, dw, workspace)

        rep_alone_ms, rep_busy_ms, rep_alone, rep_busy = _paired_medians(
            call_replaced, _spin(carveout), ALL_SM_RUNS
        )
        print(
            f"ALL_SM stage=replaced_backward tokens={tokens} heads={H} "
            f"dw={dw_dtype} carveout={label} alone_ms={rep_alone_ms:.4f} "
            f"busy_ms={rep_busy_ms:.4f} extra_ms={rep_busy_ms - rep_alone_ms:.4f}"
        )
        _check_outputs(
            "backward",
            tokens,
            rep_alone,
            rep_busy,
            _dw_reference(dy, x, z),
            module=replaced,
        )
        assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
        assert busy_ms - rep_busy_ms <= MAX_ALL_SM_EXTRA_MS, (
            f"tokens={tokens}: beside an all-SM kernel with the {label} carveout "
            f"the short backward took {busy_ms:.4f} ms, the backward it replaces "
            f"{rep_busy_ms:.4f} ms (at most {MAX_ALL_SM_EXTRA_MS} ms more)"
        )
        return
    assert busy_ms - alone_ms <= MAX_ALL_SM_EXTRA_MS, (
        f"tokens={tokens}: short backward alone {alone_ms:.4f} ms, beside an "
        f"all-SM kernel with the {label} carveout {busy_ms:.4f} ms (at most "
        f"{MAX_ALL_SM_EXTRA_MS} ms more; the side kernel lives {ALL_SM_SPIN_MS} ms)"
    )


@pytest.mark.parametrize(
    "ctas,threads,carveout",
    SHORT_BACKWARD_SIDES,
    ids=["1x128", "16x640", "32x640", "16x1024-max_shared"],
)
@pytest.mark.parametrize("probe", SHORT_BACKWARD_PROBES)
@SHORT_BACKWARD_DW_DTYPES
def test_short_backward_ends_no_later_than_the_backward_beside_held_sms(
    dw_dtype: torch.dtype, probe: str, ctas: int, threads: int, carveout: int | None
) -> None:
    tokens, name, replaced = _short_backward(probe, dw_dtype)
    x, z, w, dy = _inputs(tokens)
    workspace = workspace_for(tokens * H, x.device)
    dw = torch.empty(D, dtype=dw_dtype, device=x.device)

    def call():
        return backward(dy, x, z, w, EPS, grad_weight=dw, workspace=workspace)

    def call_replaced():
        # the module the short backward replaces at these rows
        return _backward_with(replaced, dy, x, z, w, dw, workspace)

    dw_reference = _dw_reference(dy, x, z)
    spin = _spin(carveout, ctas=ctas, threads=threads)
    side = f"{ctas}x{threads}" + ("s" if carveout is not None else "")
    attempts = 1 + SHORT_EXTRA_ATTEMPTS
    for attempt in range(1, attempts + 1):
        short_means, replaced_means = _interleaved_held_means(
            (call, call_replaced), spin, HELD_RUNS
        )
        alone_ms, busy_ms, alone, busy = short_means
        rep_alone_ms, rep_busy_ms, rep_alone, rep_busy = replaced_means
        alone_min_ms = min(t for t, _ in alone)
        rep_alone_min_ms = min(t for t, _ in rep_alone)
        spread = max(alone_ms / alone_min_ms, rep_alone_ms / rep_alone_min_ms)
        counts = spread <= SHORT_MAX_ALONE_SPREAD
        print(
            f"HELD stage=short_backward tokens={tokens} heads={H} dw={dw_dtype} "
            f"side={side} "
            f"alone_ms={alone_ms:.4f} busy_ms={busy_ms:.4f} "
            f"replaced_alone_ms={rep_alone_ms:.4f} replaced_busy_ms={rep_busy_ms:.4f} "
            f"busy_vs_replaced={busy_ms / rep_busy_ms:.3f} "
            f"alone_min_ms={alone_min_ms:.4f} replaced_alone_min_ms={rep_alone_min_ms:.4f} "
            f"alone_spread={spread:.3f} attempt={attempt}/{attempts} "
            f"counts={int(counts)} runs={HELD_RUNS} trim={HELD_TRIM}"
        )
        # each module's outputs repeat their own bits
        _check_outputs("backward", tokens, alone, busy, dw_reference, module=name)
        _check_outputs(
            "backward", tokens, rep_alone, rep_busy, dw_reference, module=replaced
        )
        assert not bool(workspace.any()), f"tokens={tokens}: the workspace is not zero"
        if counts:
            break
    assert (
        busy_ms <= rep_busy_ms * (1 + PROPORTIONAL_SLACK)
        or busy_ms - rep_busy_ms <= SHORT_EXTRA_MS
    ), (
        f"tokens={tokens}: beside {ctas} x {threads} side CTAs ({side}) the short "
        f"backward took {busy_ms:.4f} ms, the backward it replaces "
        f"{rep_busy_ms:.4f} ms (at most {1 + PROPORTIONAL_SLACK:.2f} times or "
        f"{SHORT_EXTRA_MS} ms more; measurement {attempt} of at most {attempts}, "
        f"alone spread {spread:.3f}, "
        + ("counted)" if counts else f"none counted: above {SHORT_MAX_ALONE_SPREAD})")
    )
