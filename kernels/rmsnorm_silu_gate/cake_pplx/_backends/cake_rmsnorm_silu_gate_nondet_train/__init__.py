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

Backend of :mod:`cake_pplx.cake_rmsnorm_silu_gate_nondet_train`: the
Cake SiLU-gated RMSNorm training forward / backward (SM100 / SM103 / SM107) of
the non-deterministic family, as one self-contained package (host API bodies,
the ``cake_jit`` registry, the pinned ``cake_build`` loader and the generated
CUDA sources under ``csrc/``).  It imports nothing from other ``cake_pplx``
packages and ships its own copy of every program it launches.  The
``@cake_api`` decorations and the user-facing documentation live in
:mod:`cake_pplx.cake_rmsnorm_silu_gate_nondet_train`; import that module.  The
deterministic package is ``cake_pplx.cake_rmsnorm_silu_gate_det_train``: no
call of this package runs it.

Numerical contract.  ``y``, ``dx`` and ``dz`` repeat bit for bit: the same
inputs on the same device give the same bits on every call, whatever the
order in which CTAs run and the work beside the call on other streams.  The
weight gradient repeats bit for bit too, except in the fused bands of
``cake_jit.BACKWARD_BANDS``, where its last bits may vary from run to run:
of a BF16 weight gradient the role ``bwd_bf16_fused``, on every architecture
(not on its packed rows from the repeatable band's long cut,
``cake_jit.PACKED_LONG_BANDS``), and since version 0.2.21 of an FP32 weight
gradient the role ``bwd_f32_fused``, on sm_100a and sm_103a past 64 and up
to 1500 rows per SM and since version 0.2.22 on sm_107a up to 2000, its
packed rows there below 1536 (as
would those of the row-claims backwards ``bwd_bf16_rc`` and
``bwd_bf16_rc_mid``, sm_100a and sm_103a, which no band runs).  ``y``,
``dx`` and ``dz`` are the same bits whatever the grid, and so is the weight
gradient but in the repeatable bands (``bwd_bf16_rep``, and ``bwd_f32_rep``,
which runs an FP32 weight gradient past 512 rows but in its fused band),
whose grid, and so whose weight-gradient bits, the
rows and the SM count fix: the same bits for the same rows and SM count,
possibly other bits on a device with another SM count.  From version 0.2.2
to 0.2.3 a call with an FP32 weight gradient of more than 512 rows changed
its ``dx``, ``dz`` and weight-gradient bits (to the deterministic package's
FP32 backward's bits in this tree), except on sm_100a and sm_103a past 64
and up to 128 rows per SM, where 0.2.3 runs 0.2.2's static backward (0.2.2
ran it up to 256 rows per SM there).  Version 0.2.4 changes no bits: a call
with ``compute_grad_weight=False`` runs a program built without the weight
gradient, whose ``dx`` and ``dz`` are those of 0.2.3.  Version 0.2.5
changes no bits: in the repeatable band (sm_107a) packed rows run a
128-thread build of the strided program without the weight gradient (8-row
blocks: twice the CTAs of 16-row blocks at a small row count), other
layouts the 0.2.4 256-thread one; this build and the fused band's strided
program read packed rows at their linear offsets, and a CTA of theirs with
one block takes no integer division before its loads.
Version 0.2.6 changes no kernel and no bits: it lowers the host time of a
call (each module's launch arguments and tvm-ffi function are looked up
once, the launch reads the handle of torch's current stream without making a
stream object, and a caller's workspace is checked and viewed once per
tensor); a launch still runs on torch's current stream of its tensors'
device, as in 0.2.5.
Version 0.2.7 changes nothing in this package and no bits: the deterministic
package's backward without the weight gradient runs its 128-thread strided
build on rows of any layout up to 32 rows per SM, and on packed rows up to
128 rows per SM a build of packed rows only (sm_100a and sm_103a), with the
same ``dx`` and ``dz`` bits.
Version 0.2.8 changes nothing in this package and no bits: on sm_107a the
deterministic package's backward without the weight gradient runs its
128-thread strided build on rows of any layout up to 96 rows per SM, and on
packed rows (and one token) up to 192 rows per SM a build of packed rows
only, with the same ``dx`` and ``dz`` bits.
Version 0.2.9 changes the ``dx`` and ``dz`` bits of some calls with
``compute_grad_weight=False`` (no other call): on sm_100a and sm_103a packed
rows (and one token of head stride 128, which such a call passes as packed
rows) up to 128 rows per SM run this package's copy of the deterministic
package's build of packed rows only (``cake_jit.PACKED_SMALL_ROLE``) in the
place of the band's program without the weight gradient, so their ``dx``
and ``dz`` are the repeatable backward's bits; they were the bits of the
call that computes a BF16 weight gradient, from which they now differ in
their last bits in the one-cluster bands and, on sm_103a, in the fused
band.  Every other call, and every call on sm_107a, runs the program and
gives the bits of 0.2.8.
Version 0.2.10 changes nothing in this package and no bits: the
deterministic package's backward that computes the weight gradient runs, up
to 16 rows, a program of one CTA and, from 17 to 256 rows on a device of at
least 16 SMs that is not a MIG instance, a program of one cluster of 16
CTAs, neither of which uses a workspace, with the same ``dx``, ``dz`` and
``dw`` bits on a device of at least 4 SMs.
Version 0.2.11 changes nothing in this package and no bits: the
deterministic package's forward runs, on short inputs whose rows are
packed (contiguous ``x`` and ``z``, or one token of head stride 128) up to a
cut of rows per SM (on SM107 not from 17 to 32 rows), a program of one row
block per CTA with no loop, with the same ``y`` bits.
Version 0.2.12 keeps the ``y`` bits of every call that 0.2.11 ran
correctly: on sm_100a and sm_103a the forward of packed rows (contiguous
``x`` and ``z``, or one token of head stride 128) up to 4 rows per SM on
sm_100a and 12 on sm_103a runs a 32-lane build of the tiny forward
(``fwd_l32_tiny``: two lanes to each group of 8 elements, one 4-row block
per 128-thread CTA) with the tiny forward's sum of squares, so its ``y``
bits; the tiny forward runs from there up to 36 rows per SM (past these
cuts, with the rows in L2, the 32-lane build's twice as many CTAs make it
slower than the tiny forward), and sm_107a runs the forward of 0.2.11.
A forward of ``x`` or ``z``
broadcast over more than one token (token stride 0) runs the band of other
layouts (``cake_jit.STRIDED_FORWARD_BANDS``) where the band of packed rows
runs a program that reads packed rows at their linear offsets: 0.2.11
refused such a call in the tiny forward's band (up to 36 rows per SM on
sm_100a and sm_103a and 65 on sm_107a: the tiny forward takes contiguous
``x`` and ``z`` only, so a ``ValueError``), and on sm_107a past 280 rows
per SM its pipelined forward of packed rows read rows past the broadcast
token.  At every other row count such a call runs, as in 0.2.11, the
program of packed rows, which reads the token stride.
Version 0.2.14 changes no program and no bits, only a grid: the
deterministic package's forward and this package's pipelined forwards,
which keep that forward's grid rule, launch whole waves of CTAs from a cut
of rows per SM of each architecture instead of from 8192 rows per SM
everywhere, one CTA per 16-row block below it.  On rows the kernel reads as
packed (``x`` and ``z`` of head stride 128 and token stride ``H * 128``, the
rows that get its L2 prefetches; the records'
``persistent_from_rows_per_sm``, now keyed by architecture) the cut is 5600
on sm_103a and, unchanged, 8192 on sm_100a and sm_107a (on B200 the whole
waves of packed rows were up to about 1 % slower per call with a cold L2
from 6500 to 8000 rows per SM; the pipelined forward of sm_100a, whose
bands of packed rows ended at 6500 rows per SM until version 0.2.17, ran
them one CTA a block as in 0.2.13); on other rows of a program that reads
any layout (strided, broadcast over tokens or one token; a new
``persistent_from_rows_per_sm_strided``: the deterministic forward of rows
of any layout, and the pipelined forward of sm_100a and sm_103a), which run
without the prefetches and gain from whole waves from far fewer rows per
SM, it is 500 on sm_100a and 400 on sm_103a and sm_107a.  ``y`` is the same
bits on either grid, and every band is unchanged.
``cake_jit.launch_grid`` of both packages takes the architecture (keyword
``arch``), which the records of those forwards need (without it, a
``ValueError``), and whether the kernel reads the rows as packed (keyword
``packed``, ``cake_jit.forward_packed``); ``run_module`` computes the same
grid for the device's architecture and the call's own test, with the fewest
host operations.
Version 0.2.15 changes no bits.  The deterministic package's forward warms
in L2 the CTA's next block and the first block of the CTA a wave later,
``x`` and ``z`` each by its own layout: packed rows as one byte range, rows
of head stride 128 and another token stride (a gate sliced from a
projection, a broadcast over tokens, one token) as one range a token, and
rows of other layouts (head-major) as one 256-byte range a row on sm_103a
and sm_107a and none on sm_100a; 0.2.14 warmed ``x`` and ``z`` only where
both held packed rows.  Its program names and grids are those of 0.2.14.
This package's pipelined forwards keep the programs of 0.2.14, which warm
``x`` and ``z`` only where both hold packed rows.  Rows of other layouts of
a BF16 weight gradient run
the repeatable backward's long program (``bwd_bf16_rep_long``) in its place
from ``cake_jit.LONG_BACKWARD_STRIDED_ROWS_PER_SM`` rows per SM (6145 on
sm_100a and sm_103a, 4097 on sm_107a), with the same bits; an FP32 weight
gradient and a call with ``compute_grad_weight=False`` run the long programs
on packed rows only, as in 0.2.14.  ``cake_jit.module_for_rows`` of both
packages and the deterministic package's ``cake_jit.backward_module`` take
``compute_grad_weight`` (default true).
Version 0.2.16 changes no bits.  On sm_100a and sm_103a the deterministic
package runs packed rows (``x`` and ``z`` both contiguous ``[T, H, 128]``,
fewer than 2^24 rows) outside its tiny forward's rows
(``cake_jit.FWD_TINY_ROWS_PER_SM``) on a second forward program
(``fwd_packed``), the forward of 0.2.14, which warms in L2 only rows packed
in both ``x`` and ``z``, up to ``cake_jit.FWD_PACKED_ROWS_PER_SM`` rows per
SM; its ``fwd`` program, which warms each tensor by its own layout, runs the
other rows outside the tiny forward's.  This package's
programs, routes and grids are those of 0.2.15.
Version 0.2.17 changes bits only where it changes a program.  A BF16 weight
gradient of up to 16 rows runs the solo backward (``bwd_bf16_solo``, every
architecture): the repeatable backward built for one CTA, the deterministic
package's solo program under this package's name, so ``dx``, ``dz`` and
``dw`` are the repeatable backward's bits there (0.2.16 ran the short
backward); a call with ``compute_grad_weight=False`` keeps the programs and
bits of 0.2.16.  On sm_100a packed rows past 6500 rows per SM run the
pipelined forward (0.2.16 ran the mid forward), whose ``y`` can differ in its
last bits (the programs associate a row's sum of squares differently).  On
sm_107a packed rows of 17 to 32 rows run the short forward
(``cake_jit.FORWARD_TINY_GAP``; 0.2.16 ran the tiny forward), with the same
bits.  Four forward roles are new (six programs), builds of the pipelined
forwards that change no value (each gives the bits of ``fwd_pipe`` on sm_100a and sm_103a,
of ``fwd_pipe_packed`` on sm_107a): ``fwd_keep_pipe`` and
``fwd_keep_pipe_packed`` load ``x`` and ``z`` with the L2's default policy in
place of ``evict_first``, ``fwd_layout_pipe`` warms rows of any layout in L2
by their layout (the deterministic package's per-layout prefetch walk), and
``fwd_layout_keep_pipe`` does both (``fwd_keep_pipe`` on sm_100a only,
``fwd_keep_pipe_packed`` on sm_107a only, ``fwd_layout_keep_pipe`` on sm_100a
and sm_107a only).  Packed rows run
``fwd_keep_pipe`` on sm_100a from 37 to 85 rows per SM (an ``x`` or ``z``
broadcast over more than one token keeps ``fwd_pipe``) and
``fwd_keep_pipe_packed`` on sm_107a past 8192, where 0.2.16 ran ``fwd_pipe``
and ``fwd_pipe_packed``, the same bits.  Rows that are not packed are classed
(``cake_jit.forward_layout``): a gate of more than one head sliced from a
wider projection with packed ``x`` runs ``cake_jit.PROJECTION_FORWARD_BANDS``
and head-major ``x`` and ``z`` on sm_107a ``cake_jit.HEAD_MAJOR_FORWARD_BANDS``,
whose bands run ``fwd_layout_pipe`` and ``fwd_layout_keep_pipe`` (head-major
rows ``fwd_layout_keep_pipe`` only, up to 100 rows per SM) where 0.2.16 ran
the forwards of ``cake_jit.STRIDED_FORWARD_BANDS``, so ``y`` can differ there
in its last bits; other layouts, such a gate of one head among them,
keep the programs of 0.2.16.  ``cake_jit.module_for_rows``
takes the class (keyword ``layout``).  The deterministic package is that of
0.2.16.
Version 0.2.18 changed no program, only forward tables on sm_100a and
sm_103a (the bands of packed rows, every sm_107a table and the backward's
were those of 0.2.17).  A gate of more than one head sliced from a wider
projection ran ``fwd_layout_pipe`` from 600 rows per SM on sm_100a and
from 630 on sm_103a (``cake_jit.PROJECTION_FORWARD_BANDS``; 0.2.17 ran the
extra-long forward up to 650 and 699).  Rows that are whole tokens of wider
tensors were a class of their own (in 0.2.18 ``cake_jit.SLICED_LAYOUT`` at
any number of heads: head strides 128, both token strides at least
``H * 128`` and one past it, and either packed ``z`` at any number of heads,
such as ``x`` sliced beside packed ``z``, or packed ``x`` at one head, such
as a gate of one head sliced from a projection (gates of more than one head
are ``cake_jit.PROJECTION_LAYOUT``, above), or both inputs past the row from
``cake_jit.SLICED_MIN_HEADS`` (4) heads, such as ``x`` and ``z`` both sliced
or padded rows), whose table (in 0.2.18 ``cake_jit.SLICED_FORWARD_BANDS``)
ran ``fwd_layout_pipe`` from 701 to 1500 rows per SM on sm_100a and
sm_103a, where 0.2.17 ran the plain forward; on sm_107a they ran
``cake_jit.STRIDED_FORWARD_BANDS`` as in 0.2.17.  Rows of 1 to 3 heads with
both inputs past the row (``x`` and ``z`` both sliced, padded rows) kept
0.2.17's programs (measured slower at 1 and 2 heads: ``x`` and ``z`` both
sliced of one head, padded rows of one and of two).  Other layouts (``x`` or
``z`` broadcast over tokens or heads, a head stride other than 128, padded
head-major planes, a mixed layout) and head-major rows kept 0.2.17's
programs (the pipelined forward was measured slower on B200 and GB300 with
``x`` broadcast over tokens beside ``z`` sliced from a projection and with
padded head-major planes, and on B200 with ``x`` broadcast over heads, head
stride 144 and ``x`` head-major beside ``z`` sliced from a projection).
Where ``fwd_layout_pipe`` runs in the place of 0.2.17's program, ``y`` can differ
from 0.2.17's in its last bits on a few elements (the programs associate a
row's sum of squares differently; where measured, by at most one BF16 ulp
for a gate sliced from a projection, and the same bits on whole-token
rows).  ``dx``, ``dz`` and the weight gradient do not change.  Measured
against 0.2.17 on the same GPU (B200, GB300; a gate of 1, 16, 48 or 64
heads sliced from a projection, ``x`` and ``z`` of 16 and 48 heads both
sliced), neither the forward nor the
checkpointed training step was slower beyond noise in the moved bands (the
comments of ``cake_jit.PROJECTION_FORWARD_BANDS`` and
``cake_jit.SLICED_FORWARD_BANDS`` give the measurement).
Version 0.2.19 changed no program, only forward tables and the classes of
rows that are not packed (the bands of packed rows, of head-major rows, of
whole-token rows of one head, of ``cake_jit.STRIDED_FORWARD_BANDS`` and the
backward's were those of 0.2.18).
``cake_jit.forward_layout`` gave whole-token rows of more than one head a
class of their own (``cake_jit.SLICED_HEADS_LAYOUT``;
``cake_jit.SLICED_LAYOUT`` keeps the rows of one head) and four layouts of
no class in 0.2.18 classes of their own: ``x`` and ``z`` both sliced from
wider tensors of 2 or 3 heads (``cake_jit.SLICED_FEW_LAYOUT`` in 0.2.19: both
token strides at least twice ``H * 128``; padded rows of 2 or 3 heads keep no
class), ``x`` of one head broadcast over the heads beside packed ``z``
(``cake_jit.BCASTH_LAYOUT``), head-major ``x`` beside ``z`` sliced from a
wider tensor (``cake_jit.MIXED_LAYOUT``) and ``x`` and ``z`` of one padded
head stride with the heads of a token adjacent (``cake_jit.PADH_LAYOUT``).
Each class runs its table of ``cake_jit.LAYOUT_FORWARD_BANDS`` where it has
one for the architecture, else ``cake_jit.STRIDED_FORWARD_BANDS``.
``fwd_layout_pipe`` ran in 0.2.19, in rows per SM: on sm_100a whole-token rows of
more than one head from 601 to 2000 and ``x`` broadcast over the heads from
1250 to 1500; on sm_103a a gate of more than one head sliced from a
projection from 625 (0.2.18: from 630), whole-token rows of more than one
head from 650 to 1750, ``x`` and ``z`` both sliced of 2 or 3 heads, ``x``
broadcast over the heads and padded heads from 701 to 1500, and head-major
``x`` beside a sliced ``z`` from 701 to 1250; on sm_107a whole-token rows of
more than one head from 650 to 1000 and ``x`` broadcast over the heads from
650 to 1500.  In the moved parts of these bands 0.2.18 ran the extra-long
forward (up to 700 rows per SM on sm_100a and sm_103a, up to 629 for the
sm_103a gate) or the plain forward (the rest); whole-token rows from 701 to
1500 rows per SM on sm_100a and sm_103a and the sm_103a gate from 630
already ran ``fwd_layout_pipe`` in 0.2.18.  Every other call ran the
program of 0.2.18, whole-token rows of one head and, on sm_100a and sm_107a,
head-major ``x`` beside a sliced ``z`` among them.
A first measurement against 0.2.18 on the same GPU (B200, GB300, and VR200
on two nodes with drivers 620.70.06 and 620.43; CUDA Graph replays, CUPTI,
cold L2, two runs) chose the bands: a band moved only where at every
measured point, in both runs, the forward was faster than 0.2.18's, no op
(the forward, the backward and the checkpointed step of either weight
gradient) was slower beyond noise and the forward was no slower than the
deterministic package's.  The release measurement against 0.2.18 on the same
GPUs (more forms and head counts; CUDA Graph replays, CUPTI, cold L2, four
processes) then found an op whose programs differ from 0.2.18's slower than
0.2.18's beyond noise at some points of the moved bands, and 0.2.19 ran
0.2.18's programs there for every form of the class: whole-token rows of one
head with ``z`` and ``dy`` sliced from a tensor four times the row width and
packed ``x`` at 599.01, 600, 650 and 700 rows per SM on B200 and GB300,
padded rows of 4 heads at 599.03 on B200, ``x`` broadcast over 16 heads at
999.03 and 1000 on B200, and head-major ``x`` beside a sliced ``z`` of 2
heads at 1500 on GB300 and at 649.01, 650 and 1000 on the VR200 node with
driver 620.70.06 (the comments of the tables of ``cake_jit`` give the
points, the forms and the times).  A second release measurement (the same
protocol, with every band as in 0.2.19 but ``fwd_layout_pipe`` above 619
rows per SM for a gate of more than one head sliced from a projection on
sm_103a) found the checkpointed step of such a gate of 64 heads at 619.79
rows per SM on GB300 1.0049 of 0.2.18's time with a BF16 weight gradient, so
that gate ran ``fwd_layout_pipe`` above 624 rows per SM in 0.2.19; every form
passed from 624.84 (64 heads) and 624.95 (16 and 48 heads) to 628.95 in both
release measurements.  Where ``fwd_layout_pipe`` runs in the
place of the plain forward on sm_100a and sm_103a, ``y`` was the same bits
where compared; in the place of the extra-long forward ``y`` can differ in
the last bits of a few elements (the programs associate a row's sum of
squares differently); on sm_107a, where ``fwd_layout_pipe`` runs in the
place of the plain forward, ``y`` differed from the plain forward's bits in
every compared case, its accuracy against a float64 reference passed, and
``dx``, ``dz`` and the weight gradient were the same bits.  ``dx``, ``dz``
and the weight gradient did not change.
Version 0.2.20 changed no program, only host tables, one class of rows that
are not packed and two rules of the backward's plan (the forward bands of
packed rows, of head-major rows, of whole-token rows of one head and of
``cake_jit.STRIDED_FORWARD_BANDS``, and the bands of an FP32 weight
gradient, were those of 0.2.19).  A BF16 weight gradient ran the fused
backward (``bwd_bf16_fused``) up to 6000 rows per SM on sm_100a and sm_103a
(0.2.19: up to 1000) and up to 2000 on sm_107a
(``cake_jit.SM107A_BF16_FUSED_LAST``; 0.2.19: up to 256), where 0.2.19 ran
the repeatable backward; on packed rows from the repeatable backward's long
cut (``cake_jit.LONG_BACKWARD_ROWS_PER_SM``: 2560 rows per SM on sm_100a and
sm_103a, 1536 on sm_107a) the fused band ran the repeatable backward's long
role ``bwd_bf16_rep_long``, as 0.2.19 did there
(``cake_jit.PACKED_LONG_BANDS``).  A call with ``compute_grad_weight=False``
followed 0.2.20's band through ``cake_jit.nodw_module`` (whose own cuts
were 0.2.19's), but on sm_107a took the fused band only up to 256 rows per
SM, as 0.2.19,
and the repeatable band past it (``cake_jit.NODW_BAND_LAST``): such a call
ran 0.2.19's programs there.
``cake_jit.forward_layout`` gave ``x`` and ``z`` both sliced from wider
tensors of 3 heads a class of their own (``cake_jit.SLICED_FEW3_LAYOUT``,
whose table is ``cake_jit.SLICED_FEW3_FORWARD_BANDS``;
``cake_jit.SLICED_FEW_LAYOUT`` kept 2 heads).  ``fwd_layout_pipe`` ran in
0.2.20, in rows per SM: on sm_100a ``x`` broadcast over the heads from 1200
to 1600 (0.2.19: from 1250 to 1500) and ``x`` and ``z`` both sliced of 3
heads from 701 to 1500 (0.2.19: the plain forward); on sm_103a a gate of
more than one head sliced from a projection from 624 (0.2.19: from 625),
whole-token
rows of more than one head from 631 to 1850 (0.2.19: from 650 to 1750),
``x`` and ``z`` both sliced of 2 heads and padded heads from 640 to 1500
(0.2.19: from 701), of 3 heads from 640 to 1600 (0.2.19: from 701 to 1500),
``x`` broadcast over the heads from 701 to 1750 (0.2.19: to 1500) and
head-major ``x`` beside a sliced ``z`` from 681 to 1400 (0.2.19: from 701 to
1250); on sm_107a whole-token rows of more than one head from 481 to 1001
(0.2.19: from 650 to 1000) and ``x`` broadcast over the heads from 481 to
2000 (0.2.19: from 650 to 1500).  Every other call ran the program of
0.2.19.  A measurement against 0.2.19 on the same GPU (B200, GB300 and
VR200; CUDA Graph replays, CUPTI, cold L2, two runs on each GPU) chose the
bands: a band moved only over points where, in both runs, the changed op
(the forward, or the backward for the fused band) was faster than 0.2.19's
beyond noise and no op whose programs differ from 0.2.19's (the forward, the
backward and the checkpointed step of either weight gradient) was slower
than 0.2.19's beyond noise.  It measured the forward bands and the fused
backward apart, each beside 0.2.19's programs of the other part, and timed
no call without the weight gradient: the checkpointed step at rows where
both a forward band and the fused band moved, and the backward without the
weight gradient, were timed by the release measurement (below).  A forward
band also kept a point where every
op passed so but the forward of one form stayed slower than the
deterministic package's in a run (partial rows: ``x`` and ``z`` both sliced of
4 heads at 1750.03 rows per SM on GB300, padded rows of 4 heads at 600 on
VR200).  On packed rows from the
long cut the fused backward was slower than the long role at the cut on
B200 and GB300 (and faster at no point measured past it) and no faster at
the cut on VR200 (though at 2000 rows per SM it took 0.9755 to 0.9805 of
0.2.19's time there), so those rows kept the long role on every
architecture.  The comments of
``cake_jit.BACKWARD_BANDS``, ``cake_jit.PACKED_LONG_BANDS`` and the forward
tables give the points, the forms and the times.
Release measurements against 0.2.19 on the same GPUs (CUDA Graph replays,
CUPTI, cold L2; two runs on each GPU with different seeds and memory
offsets, a point kept only where both runs passed; the forward, the backward
and the checkpointed step of either weight gradient and the backward without
the weight gradient), run at earlier commits of 0.2.20 with wider
bands, shrank four bands where an op whose programs differ from 0.2.19's was
slower than 0.2.19's beyond noise: ``fwd_layout_pipe`` of whole-token rows
of more heads on sm_100a ends at 2000 rows per SM, not 2001 (``x`` sliced of
2 heads at 2001.00 rows per SM: the checkpointed step with an FP32 weight
gradient took 1.0030 and 1.0026 of 0.2.19's time in the two runs); on
sm_103a the extra-long forward ran those rows up to 630 rows per SM, not
619 or 620 (padded rows of 48 heads at 619.26 rows per SM: the checkpointed
step with a BF16 weight gradient 1.0052 of 0.2.19's time in a run; padded
rows of 4 heads at 620.03: 1.0049 and 1.0091 in the two runs), and
head-major ``x`` beside a sliced ``z`` up to 680, not 639 (2 heads at 640.00
rows per SM: the checkpointed step 1.0039 of 0.2.19's time with an FP32
weight gradient in one run and 1.0052 with a BF16 one in the other); on
sm_107a a call without the weight gradient took the fused band only up to
256 rows per SM, not 2000 (the fused band's program without the weight
gradient was slower than 0.2.19's beyond noise at 290 and 297 of the 422
points measured from 256.98 to 2000.00 rows per SM, 1.0026 to 1.0342 of
0.2.19's time).  The last release measurement on each GPU (the same
protocol; on GB300 at 0.2.20's host routes and programs, on B200 and
VR200 at an earlier commit of 0.2.20 whose host routes and programs on
those GPUs were 0.2.20's) found no op whose programs differ from
0.2.19's slower than 0.2.19's beyond noise in either run.
Where ``fwd_layout_pipe`` ran in the place of the plain
or the extra-long forward, ``y`` can differ from 0.2.19's in its last bits
(the release record, 0.2.20 and 0.2.19 each run twice on the same
inputs: on sm_100a, in the place of the plain forward, the same bits in all
16 compared cases; on sm_103a the same bits in all 34 in the place of the
plain forward and other bits in 42 of 44 in the place of the extra-long
forward; on sm_107a, in the place of the plain forward, other bits in 52 of
53; the accuracy against the float64 reference passed in every case where
the forward changed).
Where the fused backward ran in the place of the
repeatable backward, the weight gradient was no longer the deterministic
package's bits (its last bits may vary from run to run, and the call alerts
under ``torch.use_deterministic_algorithms(True)``), and ``dx`` and ``dz``
are the fused backward's bits: on sm_100a the repeatable backward's bits, on
sm_103a a row's sums run on other FMA chains, so their last bits can differ
from the repeatable backward's (in the release record, where the forward is
0.2.19's, ``dx`` differed in all 157 compared cases and ``dz`` in 125 of
157; on sm_100a they were the same bits in all 98), and on sm_107a they
differed in the release record too (``dx`` in all 139 compared cases, ``dz``
in 109 of 139; a call without the weight gradient, which ran 0.2.19's
programs there, gave 0.2.19's ``dx`` and ``dz`` in all 18).  The fused
band's weight gradient was the same bits in the two runs of 0.2.20 in
140 of 150 compared cases on sm_100a, 282 of 297 on sm_103a and 180 of 192
on sm_107a, and every output of a call in the fused band passed its accuracy
against the float64 reference (52, 52 and 54 cases).  Every other call kept
0.2.19's bits.
Version 0.2.21 adds seven programs and changes host tables of every
architecture (the backward tables of sm_107a, the bands of a BF16 weight
gradient and those of a call without the weight gradient are 0.2.20's, and
the deterministic package is that of 0.2.20).  On sm_100a and sm_103a an FP32
weight gradient of more than 512 rows runs, past 64 and up to 1500 rows per
SM (``cake_jit.F32_REP_LAST``, ``cake_jit.F32_FUSED_LAST``), the fused
backward of an FP32 weight gradient (``bwd_f32_fused``: the fused
backward's build with an FP32 weight gradient, whose CTA that arrives last
sums the FP32 replicas in FP32 and stores the sum as FP32), where 0.2.20 ran
the static backward (``bwd_f32``) up to 128 rows per SM and the repeatable
backward (``bwd_f32_rep``) past it.  There the FP32 weight gradient no
longer repeats bit for bit: its last bits may vary from run to run, and the
call alerts under ``torch.use_deterministic_algorithms(True)``; ``dx`` and
``dz`` are the fused backward's bits, which can differ in their last bits
from 0.2.20's.  The static backward stays routed on sm_100a and sm_103a,
and no band runs it.  The forward routes rows by a refined class
(``cake_jit.forward_class``: packed rows by whether ``x`` or ``z`` is
broadcast over more than one token, other rows by the class of
``cake_jit.forward_layout`` refined by form and heads), whose tables
(``cake_jit.PACKED_LAYOUT_FORWARD_BANDS``, ``cake_jit.LAYOUT_FORWARD_BANDS``;
a class without an entry runs its parent's, ``cake_jit.LAYOUT_PARENT``) move
forward bands on every architecture (the README's "What moved") to
``fwd_layout_xef_pipe`` and ``fwd_layout_znp2_pipe`` (sm_100a, sm_103a:
``fwd_layout_pipe``'s builds with ``z`` loaded with the L2's default policy,
in every row block or in those of the first half of the rows; ``x`` keeps
``evict_first``), which change no value, so they give ``fwd_pipe``'s bits,
to ``fwd_layout_pipe``, to ``fwd_layout_keep_pipe`` (sm_107a; the same bits
as ``fwd_layout_pipe``), and to ``fwd_flush_pipe`` (sm_100a, sm_103a),
``fwd_flush_pipe_packed`` (sm_107a) and ``fwd_layout_flush_pipe`` (sm_103a,
sm_107a), builds of the deterministic package's forward of packed rows and
of rows of any layout with that package's gate, which give its bits: ``y``
is +-0 there where ``z`` is about -87.34 or below.  Where a moved band runs,
``y`` can differ from 0.2.20's in its last bits (the programs associate a
row's sum of squares differently).  Every other call runs the program of
0.2.20.  A measurement against 0.2.19 on the same GPU (B200 and GB300, two
runs) chose the fused band of an FP32 weight gradient (the comment of
``cake_jit.BACKWARD_BANDS``); every moved forward band was chosen by a
measurement against 0.2.20 on the same GPU (B200, GB300, and for sm_107a
VR200; two runs) where no op whose programs differ from 0.2.20's was slower
than 0.2.20's beyond noise, closing calls where 0.2.20 was slower than the
deterministic package (the comments of the forward tables of ``cake_jit``).
The release measurement of 0.2.21 against 0.2.20 on B200 and GB300 (the
same protocol, two runs) then put 0.2.20's program back in the rows per SM where such an op (the
forward, or the checkpointed step with either weight gradient) was slower
than 0.2.20's beyond noise in both runs; a second release measurement, which
also measured the rows per SM next to those, put it back in more rows per SM
the same way, each range reaching the next measured rows per SM that keep the
band (the rows per SM between were not measured), or taking the whole band
where no measured rows per SM keep it (padded rows of 16 heads or more on
sm_103a from 617 to 618 rows per SM); a third release measurement, which also
measured the rows per SM next to the second's ranges, put it back the same way
in two more whole bands, where no measured rows per SM keep them (``x`` of one
head broadcast over fewer than 16 heads on sm_100a at 1000 rows per SM and
gates of 16 heads or more sliced from a projection under three rows wide on
sm_103a at 6000 rows per SM); the release measurement of 0.2.21 against 0.2.20
on VR200 (the same protocol, two runs) and a second one, which also measured
the rows per SM next to the first one's ranges, put it back the same way on
sm_107a in 17 ranges of 11 tables (``x`` of one head broadcast over the heads
from 376 to 479 rows per SM, head-major ``x`` beside a sliced ``z`` of fewer
than 16 heads from 376 to 410 rows per SM, head-major ``x`` beside a sliced
``z`` of 16 heads or more from 376 to 409 rows per SM, ``x`` and ``z`` both
sliced of 3 heads from 951 to 999 rows per SM, ``x`` and ``z`` both sliced of
2 heads from 376 to 479 rows per SM, ``x`` and ``z`` both sliced of 16 heads
or more from 258 to 278 rows per SM and from 376 to 409 rows per SM, ``x`` and
``z`` both sliced of fewer than 16 heads from 376 to 409 rows per SM, from
1101 to 1113 rows per SM and from 1520 to 1642 rows per SM, padded rows of 16
heads or more from 258 to 278 rows per SM and from 376 to 409 rows per SM,
padded rows of fewer than 16 heads from 376 to 409 rows per SM, ``x`` sliced
beside packed ``z`` of 16 heads or more from 268 to 278 rows per SM and from
376 to 409 rows per SM and ``x`` sliced beside packed ``z`` of fewer than 16
heads from 376 to 409 rows per SM and from 482 to 500 rows per SM); a band
keeps its program where such an op was slower in one run only.
Version 0.2.22 adds no program; it builds three programs for one more
architecture each and changes host tables.  On sm_107a an FP32 weight
gradient runs ``bwd_f32_fused`` past 64 and up to 2000 rows per SM
(``cake_jit.F32_REP_LAST``, ``cake_jit.SM107A_F32_FUSED_LAST``), where
0.2.21 ran ``bwd_f32_rep``; packed rows from 1536 rows per SM run
``bwd_f32_rep_long``, as before (``cake_jit.PACKED_LONG_BANDS``).  On
sm_100a a call with ``compute_grad_weight=False`` in the fused band past its
strided cut and up to ``cake_jit.NODW_REP_STRIDED_ROWS_PER_SM`` (560 rows per
SM) runs ``bwd_bf16_rep_nodw_strided`` (packed rows
``bwd_bf16_rep_nodw_strided_packed``), where 0.2.21 ran
``bwd_bf16_fused_nodw``, but not where ``x`` or ``z`` is one token broadcast
over more than one token with fewer heads than
``cake_jit.NODW_REP_BROADCAST_MIN_HEADS`` (16); sm_103a keeps 0.2.21's
rule.  The forward tables move bands to ``fwd_flush_pipe`` (sm_100a packed
rows past 700 up to 775 and past 2125 up to 2375 rows per SM),
``fwd_flush_pipe_packed`` (sm_107a packed rows of contiguous tokens past 825
up to 950, past 1536 up to 1643 and past 1875 up to 2000), ``fwd_layout_pipe``,
``fwd_layout_keep_pipe`` and ``fwd`` (the package README's "What moved").
Where ``bwd_f32_fused`` runs on sm_107a the FP32 weight gradient's last bits
may vary from run to run and ``dx`` and ``dz`` are the fused backward's
bits; where a repeatable strided program runs for a call without the weight
gradient on sm_100a ``dx`` and ``dz`` are the repeatable backward's bits;
where ``fwd_flush_pipe`` or ``fwd_flush_pipe_packed`` runs ``y`` is the
deterministic package's forward bits, +-0 where ``z`` is about -87.34 or
below; where ``fwd_layout_pipe``, ``fwd_layout_keep_pipe`` or ``fwd`` runs
in the place of another program ``y`` is the new program's bits (the
programs associate a row's sum of squares differently); each can differ in
its last bits from 0.2.21's.  Every other call keeps 0.2.21's bits.  Every
change passed the release measurement against 0.2.21 on the same GPU (B200,
GB300 and VR200; four GPUs in each of two runs, on two nodes), where no op
whose programs differ from 0.2.21's was slower beyond noise.  The
kernel sources changed only by alignment specifiers (and, for the three
programs built for one more architecture, by that architecture's branches);
the machine code of every library 0.2.21 shipped, and of the deterministic
package, is unchanged.
A band runs a backward whose weight gradient may vary only where a
measurement found it faster: until version 0.2.19 where the band-selection
measurement found the checkpointed training step (2 x forward + backward)
about 3 % or more faster than with the repeatable backward (near a band's
edges the gain can be smaller), from 0.2.20 also where the measurement
against 0.2.19 (above) found the backward faster than with 0.2.19's
programs and no op slower, and from 0.2.21, for an FP32 weight gradient on
sm_100a and sm_103a, where the measurement that chose its fused band
(above) passed every point it measured, and from 0.2.22 on sm_107a, where
the release measurement against 0.2.21 (above) found the backward faster
at every point it measured.
The forward computes ``rstd`` with ``rsqrt.approx`` and the SiLU gate with
``ex2.approx`` and ``rcp.approx`` (the deterministic forward's split gate:
the reciprocal of a scaled ``1 + e``, a nonzero sigmoid down to where
``ex2.approx`` overflows, ``z`` about -88.72; since version 0.2.21 but in
``fwd_flush_pipe``, ``fwd_flush_pipe_packed`` and ``fwd_layout_flush_pipe``,
which take that package's own gate, -0 where ``z`` is about -87.34 or
below), rounding ``y`` to BF16 once; its bits are the deterministic
package's only from the pipelined forwards where that package's gate does
not flush, and from ``fwd_flush_pipe``, ``fwd_flush_pipe_packed`` and
``fwd_layout_flush_pipe``.  Each forward program's arithmetic is fixed,
but the programs may associate a row's sum of squares differently (the row
count and the SM count pick the program), so ``y`` repeats bit for bit for the
same inputs on the same device.  Each backward program repeats ``dx`` and
``dz`` bit for bit for the same inputs on the same device; the programs'
``.f32x2`` FMA chains for a row's sums differ by program and by
architecture, so the last bits of ``dx`` and ``dz`` can differ between bands
(the deterministic package's backward need not give these bits; in the
solo and the repeatable bands they are the deterministic package's bits).  The chunked
backwards (the static backward of an FP32 weight gradient on sm_100a and
sm_103a, ``bwd_f32``, which version 0.2.20 ran past 64 and up to 128 rows per
SM, and the static and the claimed backward of a BF16 weight gradient; no band
runs them) compute the
FP32 partial of each chunk of rows (the chunks of the deterministic
backward at ``2e989556``); they add the partials exactly, as signed 64-bit
integer windows of the FP32 values (an addition of integers does not depend
on its order), and round the exact sum once into ``dw`` in integer
arithmetic (FP32, then BF16 for a BF16 ``dw``; no FP64), so ``dw`` is the
same bits at any grid.
An infinite or ``NaN`` partial makes its column's
``dw`` infinite or ``NaN`` with the class the exact sum of the partials gives
it (a ``NaN``'s sign and payload need not be its).  A call of few rows runs a small-row
backward instead (``cake_jit.BACKWARD_BANDS``, by architecture and
weight-gradient dtype; ``compute_grad_weight=False`` takes the BF16 bands but
the solo band): up to 16 rows of a BF16 weight gradient the solo backward
(``bwd_bf16_solo``: the repeatable backward below built for one CTA, which
adds the call's FP32 column words exactly into its own fixed-point digits
and rounds each column's sum once, with no workspace, so its ``dx``, ``dz``
and ``dw`` are the repeatable backward's bits), else
one thread-block cluster of 16 CTAs that sums the weight gradient on chip in
a fixed order and rounds it once, the same bits on every call.  The exact
tiny backward (4 teams of the 128-thread CTA of the deterministic backward
at ``2e989556`` a CTA) sums its FP32 weight-gradient terms in plain FP32
words in an order of its own; the short backward
of a BF16 weight gradient (256-thread CTAs) has each
CTA finish 8 columns from every CTA's FP32 partials in rank order in FP32.
Past its small-row bands, in a band of rows per SM, a call with a BF16
weight gradient runs the fused backward (``bwd_bf16_fused``, on every
architecture: up to 6000 rows per SM on sm_100a and sm_103a, past 64 up to
2000 rows per SM on sm_107a, but not on packed rows from the repeatable
band's long cut; an FP32 weight gradient runs its own, below): the
deterministic package's fused backward's schedule and row arithmetic,
256-thread CTAs of 16-row blocks, 16 lanes a row, at most 4 CTAs per SM,
which claim the blocks from the workspace's claim counter in chunks, with
that backward's approximate gate and ``rstd``, so ``dx`` and ``dz`` are the
same bits at any grid (a row's sums run on FMA chains of its own, set per
architecture, so their last bits may differ from that package's).  Its
weight gradient adds each thread's FP32 runs of at
most 16 rows into FP32 words and each CTA's FP32 column sums into 8 FP32
replicas in the workspace with FP32 atomic adds, and the CTA that arrives
last sums the replicas in FP32 and rounds the sum to BF16 (no FP64), so the
sum's order, and the last bits of ``dw``, depend on scheduling.  On sm_100a
and sm_103a a call with an FP32 weight gradient runs, past 64 and up to 1500
rows per SM, the fused backward of an FP32 weight gradient
(``bwd_f32_fused``): that build with the weight gradient's type FP32 (the
weight gradient it accumulates into read as FP32 and the FP32 sum of the
replicas stored without a rounding to BF16), so the last bits of its ``dw``
depend on scheduling too.  Past the
fused band (on sm_107a also before it,
up to 64 rows per SM) a call with a BF16 weight gradient runs the
repeatable backward (``bwd_bf16_rep``, on every architecture; its long role
on packed rows from the long cut, also in the fused band), this
package's copy of the deterministic package's BF16
backward: the fused backward's schedule and row arithmetic, the CTAs
claiming the blocks in chunks whose rows are fixed by the row count and the
grid, each thread's FP32 runs of at most 16 rows of a chunk added into
plain FP32 words, each CTA adding a column's FP32 word exactly into 64-bit
fixed-point digits in the workspace and the sum rounded once by the CTA that
arrives last.  Its ``dx``, ``dz`` and ``dw`` are the deterministic package's bits,
the same for the rows and the SM count.  Past its small-row band (512
rows) a call with an FP32 weight gradient runs the repeatable backward of
an FP32 weight gradient (``bwd_f32_rep``, on every architecture; on sm_100a
and sm_103a past 64 and up to 1500 rows per SM the fused backward, above),
this package's copy of the deterministic package's FP32 backward: the same
schedule, chunks, runs and digits, the sum rounded once to FP32, so its
``dx``, ``dz`` and ``dw`` are the deterministic package's FP32 bits, the
same for the rows and the SM count.  The flag word of a column records an
infinite or ``NaN`` FP32 word of either repeatable backward: ``dw`` is
``NaN`` where a word is ``NaN`` or both infinities occur, else that
infinity, so a column whose terms are finite but whose FP32 run or chunk
word overflows gets an infinity (or a ``NaN``) where the exact sum stays
finite.
On sm_100a and sm_103a the row-claims backwards (``bwd_bf16_rc``,
``bwd_bf16_rc_mid``: 256-thread CTAs of 16-row blocks, the CTAs past one
wave claiming blocks from the workspace's claim counter) give ``dx`` and
``dz`` as above, each thread's FP32 runs of rows added into FP32 words and
each CTA's FP32 column sums added into 4 FP32 replicas in the workspace with
FP32 atomic adds, which the CTA that arrives last sums in FP32 (no FP64), so
the sum's order, and the last bits of ``dw``, depend on scheduling.
A call with ``compute_grad_weight=False`` takes the BF16 bands (but the solo
band: no solo program without the weight gradient ships, so the short
backward's band starts at 1 row; and on sm_107a the fused band only up to
256 rows per SM, ``cake_jit.NODW_BAND_LAST``, past which it takes the
repeatable band, as in 0.2.19) and runs, in
its band module's place, that program built without the weight gradient
where the architecture routes one (``cake_jit.nodw_module``; all of its
weight-gradient work removed at build time), so ``dx`` and ``dz`` are the
bits of the BF16 call that computes the weight gradient, at every grid
(but on the packed rows of the build of packed rows only, below, on
sm_107a from 257 to 2000 rows per SM, where that call runs the fused band,
and on sm_100a where the fused band runs the repeatable band's strided
program, below: there they are the repeatable backward's bits, which may
differ in their last bits from the fused backward's): in
a small-row band its one-cluster program without the weight gradient; on
sm_100a and sm_103a in the fused band up to
``cake_jit.NODW_STRIDED_ROWS_PER_SM`` rows per SM (measured: 512 on
sm_100a, 448 on sm_103a) the strided program, 256-thread CTAs walking
16-row blocks with no claim, no ticket and no workspace word, past it the
claimed program (the band's claims and ticket on its workspace), but on
sm_100a, since version 0.2.22, up to
``cake_jit.NODW_REP_STRIDED_ROWS_PER_SM`` (560) rows per SM the repeatable
band's strided program (on packed rows its 128-thread build, below; not
where ``x`` or ``z`` is one token broadcast over more than one token with
fewer heads than ``cake_jit.NODW_REP_BROADCAST_MIN_HEADS``), and in the
repeatable band the claimed program; on sm_107a, which routes no claimed
program, the strided program at every row count of the fused band (up to
256 rows per SM) and of the repeatable bands (the repeatable band's on
packed rows its 128-thread
build, CTAs walking 8-row blocks, a row to each 16 lanes as in the
repeatable backward); a strided program reads packed rows at their linear
offsets; on packed rows where the repeatable or the fused
band runs the repeatable band's long role, the long
program without the weight gradient (or, where none is routed, the long
role with ``weight_grad`` 0; such a call runs the long role on packed rows
only).  On sm_100a and sm_103a, on packed rows (and
one token of head stride 128, whose token stride is never read: the call
passes it as ``H * 128``) up to ``cake_jit.PACKED_SMALL_ROWS_PER_SM`` rows
per SM (128), every band but the long role runs instead the repeatable
band's build of packed rows only (``cake_jit.PACKED_SMALL_ROLE``: the
deterministic package's 128-thread strided build with no stride test, every
row read at its linear offset and a row's two reductions across its lanes
overlapped, CTAs walking 8-row blocks with no claim, no ticket and no
workspace word), whose ``dx`` and ``dz`` are the repeatable backward's bits
at any grid: in the one-cluster bands, and on sm_103a in the fused band,
their last bits can differ from those of the call that computes the weight
gradient (sm_107a has no such cut).

Accuracy: the tests hold every floating output (``y``, ``dx``, ``dz`` and
either weight gradient, accumulated or not) to the PyTorch BF16 naive
implementation of the same operation (every op in BF16, the gradients from
PyTorch autograd), each against a float64 reference computed from the BF16
inputs: over 32 random inputs of a case, in the L2 and in the max norm of the
error, the median and the largest error of the output are each at most
1.005 times the naive implementation's, and 0 on every input where the
naive implementation's is 0 (``tests/cake/test_helpers/cake_naive.py``).
No output has an error budget of its own.

Mode: the mode is part of the name (``nondet``).  No entry point takes a
``deterministic`` keyword (passing one is a ``TypeError``), and no call of this
package runs the deterministic package.  With
``torch.use_deterministic_algorithms(True)`` a backward that computes the
weight gradient raises PyTorch's alert for an operation without a
deterministic implementation (a ``RuntimeError``, or a ``UserWarning`` under
``warn_only=True``, after which the backward runs) immediately before it
launches a fused or a row-claims backward, after the argument checks, and
never falls back.  Every other call (another band, ``compute_grad_weight=False``,
no rows, the forward, the workspace entry points and the support query)
repeats its bits and does not alert.  The check runs on the host, so a CUDA
Graph checks it when it is captured and not when it is replayed.

Host design (the input layout rules are the deterministic package's):

- ``x``, ``z`` and the upstream gradient are BF16 tensors of one shape
  ``[..., 128]`` (``[T, H, 128]``, the flattened ``[T * H, 128]`` or any other
  leading shape), each with its own token and head strides; a layout the
  kernels cannot read is materialized once as a contiguous copy.
- The backward's workspace is a zero-filled ``torch.uint8`` buffer of
  :func:`cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes` bytes
  (whatever the rows: 29192 on sm_100a and sm_103a, 36360 on sm_107a, the
  largest layout among the architecture's backward modules) holding, for a
  chunked backward, three buffers (``cake_jit.workspace_layout`` of the
  module, from the start of the workspace): the 64-bit integer windows of the
  exact weight-gradient sum (``slots`` copies of 7 x 128, 4 or 5 by module;
  on sm_107a the static modules' last copy holds occupancy words instead),
  128 FP32 class words and the two 32-bit words of the arrival ticket and the
  claim counter; for a row-claims or a fused backward two: its FP32
  replicas (one FP32 sum for each of 128 columns, 4 replicas for a
  row-claims backward, 8 for a fused one) and the same two words (2056 and
  4104 bytes); for a repeatable
  backward (either weight gradient) three: its 2304 64-bit fixed-point
  digits, a 32-bit flag word a column and the same two words (18952
  bytes).  Every launch of the static,
  the claimed, the row-claims, the fused and the repeatable backwards takes a
  ticket (and all but the static one claim their chunks or blocks from the
  counter), and so does a claimed or long program without the weight
  gradient (on its band program's layout), so it uses a workspace.  The
  small-row backwards (the solo backward among them) and the strided and
  small-row programs without the
  weight gradient take none: they read no workspace, and a caller workspace
  passed to one is checked as for any backward and left as it is.  The
  workspace size does not depend on ``compute_grad_weight``.  The kernel
  leaves all of it zero, so a workspace zeroed once serves
  every later call on its stream, of any shape, either weight-gradient
  dtype and any backward module of its architecture, and every CUDA Graph
  replay, with no host write.  A caller workspace
  must come from :func:`cake_rmsnorm_silu_gate_nondet_train_backward_workspace`
  (zero-filled), or be zeroed with
  :func:`cake_rmsnorm_silu_gate_nondet_train_reset_workspace` after anything
  else wrote into it (a launch that did not complete, another use of the
  buffer); the kernel never needs a reset between its own calls.
- Saved state: the autograd function saves only
  ``x``, ``z`` and ``weight``, by reference, through ``save_for_backward``
  (``T * H * 256`` bytes each for ``x`` and ``z``, 256 bytes for ``weight``,
  all the caller's tensors) and ``eps`` as a Python float; no ``rstd`` or
  other intermediate, so a non-reentrant checkpointed forward keeps nothing
  but its output.  No workspace is saved state.
- Workspaces the package keeps: a backward without a caller workspace that
  runs a module taking one (every module but the small-row backwards and the
  strided and small-row programs without the weight gradient) uses the
  zero-filled workspace of its (device, stream, backward
  module), allocated on first use and kept in ``_STREAM_WORKSPACES`` for later
  calls: 29192 bytes each on sm_100a and sm_103a and 36360 on sm_107a, at
  most one per backward module that takes one (the static, the fused
  ``_fused``, the repeatable ``_rep`` and ``_rep_long``, the row-claims
  ``_rc`` and ``_rc_mid`` and the claimed ``_mid`` backwards, and the claimed
  and long programs without the weight gradient ``_fused_nodw``,
  ``_rep_nodw`` and ``_rep_nodw_long``, an architecture routes) for every
  stream that ran such a backward.  A call that runs a module taking none
  makes no workspace and uses no reserve: its unread workspace and
  weight-gradient parameters get empty tensors made once per device.  Such
  eager calls with a workspace also keep a reserve of
  64 zero-filled workspaces per device (in one allocation, 29440 bytes each,
  about 1.8 MiB, on sm_100a and sm_103a and 36608 bytes each, about 2.2 MiB,
  on sm_107a, filled outside any capture, at most 1024 per device), from
  which a call during CUDA Graph capture takes a workspace for good, so a
  replay launches no fill kernel: one per capture and capture stream when
  cuda-python (an optional import) gives the capture ids, else one per
  captured call (see ``_RESERVES``; with none ready, the graph zero-fills one
  of its own).
- A call with no rows checks the last dimension, ``weight``, the given
  outputs and, in the backward, ``grad_weight`` and the refusal of an FP32
  workspace, then returns without a launch (the deterministic package's
  order).
- Grids (``cake_jit.module_for_rows`` picks the module from the rows and the
  device's SM count, the forward's by the bands of rows per SM of
  ``cake_jit.FORWARD_BANDS`` where ``x`` and ``z`` hold packed rows, row ``n``
  at element ``128 n`` (since version 0.2.21 the table of their packed class,
  ``cake_jit.PACKED_LAYOUT_FORWARD_BANDS``, where it has the architecture),
  else of the table of the rows' class (``cake_jit.forward_layout``; since
  version 0.2.21 the table of its refined class, ``cake_jit.forward_class``,
  where it has the architecture, else its parent's,
  ``cake_jit.LAYOUT_PARENT``): ``cake_jit.PROJECTION_FORWARD_BANDS`` where
  ``x`` holds packed rows of more than one head and ``z`` the gate columns of
  a wider projection, and on an architecture with a table of the class
  (``cake_jit.LAYOUT_FORWARD_BANDS``) ``cake_jit.HEAD_MAJOR_FORWARD_BANDS``
  where ``x`` and ``z`` are head-major (sm_103a, sm_107a),
  ``cake_jit.SLICED_FORWARD_BANDS`` where the rows are whole tokens of wider
  tensors of one head (packed ``z`` or packed ``x``; sm_100a, sm_103a),
  ``cake_jit.SLICED_HEADS_FORWARD_BANDS`` where they are of more heads
  (packed ``z``, or both past the row from 4 heads; every architecture),
  ``cake_jit.SLICED_FEW_FORWARD_BANDS`` where ``x`` and ``z`` of 2 heads
  are both sliced from tensors at least twice the row wide (sm_103a, and
  since version 0.2.21 sm_107a),
  ``cake_jit.SLICED_FEW3_FORWARD_BANDS`` where they are of 3 heads (sm_100a,
  sm_103a, and since version 0.2.21 sm_107a),
  ``cake_jit.BCASTH_FORWARD_BANDS`` where ``x`` of one head is broadcast over
  the heads beside packed ``z`` (every architecture),
  ``cake_jit.MIXED_FORWARD_BANDS`` where head-major ``x`` lies beside ``z``
  sliced from a wider tensor (sm_103a, and since version 0.2.21 sm_107a) and
  ``cake_jit.PADH_FORWARD_BANDS`` where ``x`` and ``z`` have one padded head
  stride (sm_103a), else ``cake_jit.STRIDED_FORWARD_BANDS``; an ``x`` or
  ``z`` broadcast over more
  than one token counts as packed rows, but runs the band of other layouts
  where its band of packed rows runs a program that reads them at their linear
  offsets, and ``fwd_pipe`` where it runs ``fwd_keep_pipe``): a call runs a
  tiny, the short, the plain, the mid, the long, the extra-long or a pipelined
  forward.  The 32-lane tiny forward (packed rows
  up to 4 rows per SM on sm_100a and 12 on sm_103a) launches one 128-thread
  CTA per block of 4 rows, two lanes to each group of 8 elements, and the tiny
  forward (packed rows, from there up to 36 rows per SM on sm_100a and
  sm_103a, up to 65 on sm_107a but from 17 to 32 rows,
  ``cake_jit.FORWARD_TINY_GAP``) one 128-thread CTA per block of 8 rows, both
  with the short forward's arithmetic, so the same ``y`` bits; the short
  forward (other layouts, up to 12 rows per SM on sm_100a and sm_103a, 59 on
  sm_107a, and packed rows of 17 to 32 rows on sm_107a) launches one
  256-thread CTA per block of 16 rows; the plain
  forward (the call role ``fwd``; other
  layouts past 700 rows per SM on sm_100a and sm_103a and past 480 on
  sm_107a, and the bands of the class tables below that name it) one
  64-thread CTA per block of 8 rows; the other forwards a grid
  whose CTA ``b`` walks the blocks ``b``, ``b + grid``, ...,
  loading each next block while it computes the current one, in the fewest
  whole waves that give no CTA more than a few blocks (past one wave the
  CTAs are not persistent): the mid forward (6 CTAs per SM, at most 2 blocks
  of 16 rows each, thread 0 warming the CTA's next block and the first block
  of the CTA one wave later in L2 where x and z hold their rows packed: head
  stride 128 and token stride ``H * 128``, which a ``[T, 1, 128]`` or
  ``[T, 128]`` input whose rows follow one another meets, see
  ``_kernel_view``), the long forward (3 CTAs per SM, at most 6 blocks of 32
  rows each; sm_100a), the extra-long forward (the long forward whose thread
  0 also warms the CTA's next block in L2) and the pipelined forwards (the
  deterministic package's forward programs with a gate that does not flush,
  and since version 0.2.21 ``fwd_flush_pipe``, ``fwd_flush_pipe_packed`` and
  ``fwd_layout_flush_pipe`` with that package's own gate:
  the mid forward's schedule and L2 prefetches with the L2 ``evict_first``
  policy on the loads of x and z, or the L2's default policy in
  ``fwd_keep_pipe``, ``fwd_keep_pipe_packed`` and ``fwd_layout_keep_pipe``
  and on the loads of z alone in ``fwd_layout_xef_pipe`` and, in the row
  blocks of the first half of the rows, ``fwd_layout_znp2_pipe`` (sm_100a,
  sm_103a), and in ``fwd_layout_pipe``, ``fwd_layout_keep_pipe``,
  ``fwd_layout_xef_pipe``, ``fwd_layout_znp2_pipe`` and
  ``fwd_layout_flush_pipe`` the L2 prefetches of rows of any layout by their
  layout; one CTA per block
  below that package's
  cut of rows per SM of the architecture and whole waves from there, their
  records' ``persistent_from_rows_per_sm``, and in a program of rows of any
  layout, for rows the kernel does not read as packed (x or z broadcast over
  tokens, one token, or not packed: ``cake_jit.forward_packed``),
  ``persistent_from_rows_per_sm_strided``; on sm_107a ``fwd_pipe_packed``,
  ``fwd_keep_pipe_packed`` and ``fwd_flush_pipe_packed`` read packed rows
  only).  The bands past the tiny
  forwards' (packed rows; measured with the pipelined forwards' grid of
  0.2.13, one CTA per block below 8192 rows per SM, but those of version
  0.2.17, measured with its grids; these and the bands below are version
  0.2.20's, of which version 0.2.21 moves some on every architecture, the
  README's "What moved"): on sm_100a ``fwd_keep_pipe`` up to 85 rows
  per SM, the mid forward up to 160, the long forward up to 400, the
  extra-long forward up to 520 and the pipelined forward past it (to version
  0.2.16 up to 6500, and the mid forward past it); on sm_103a the mid forward
  up to 240, the extra-long forward up to 600, the pipelined forward up to
  6000, the mid forward up to 8192 and the pipelined forward past it; on sm_107a the mid
  forward up to 175, the extra-long forward up to 280, the pipelined forward
  up to 8192 and ``fwd_keep_pipe_packed`` past it.  Past the short forward's,
  for a gate of more than one head sliced from a projection: on sm_100a the
  mid forward up to 140, the long forward up to 400, the extra-long forward up
  to 599, ``fwd_layout_pipe`` up to 2000,
  ``fwd_layout_keep_pipe`` up to 3000
  and the plain forward past it; on sm_103a the mid forward up to 250, the
  extra-long forward up to 623, ``fwd_layout_pipe`` up to 2000 and the plain
  forward past it; on sm_107a ``fwd_layout_keep_pipe`` up to 300, the mid
  forward up to 442, ``fwd_layout_pipe`` up to 2999 and
  ``fwd_layout_keep_pipe`` past it.  For head-major rows on sm_107a:
  ``fwd_layout_keep_pipe`` up to 100, the mid forward up to 480 and the plain
  forward past it.  For whole-token rows of one head (such as a gate of one
  head) on sm_100a: the mid forward up to 140, the long forward up to 400, the
  extra-long forward up to 700, ``fwd_layout_pipe`` up to 1500 and the plain
  forward past it; on sm_103a the mid forward up to 250, the extra-long
  forward up to 700, ``fwd_layout_pipe`` up to 1500 and the plain forward past
  it.  For whole-token rows of more heads: on sm_100a the bands of one head
  but the extra-long forward up to 600 and ``fwd_layout_pipe`` up to 2000; on
  sm_103a the mid forward up to 250, the extra-long forward up to 630,
  ``fwd_layout_pipe`` up to 1850 and the plain forward past it; on sm_107a the
  mid forward up to 480, ``fwd_layout_pipe`` up to 1001 and the plain forward
  past it.  For ``x`` of one head broadcast over the heads: on sm_100a the
  bands of other layouts but ``fwd_layout_pipe`` from 1200 to 1600; on
  sm_103a the bands of other
  layouts but ``fwd_layout_pipe`` from 701 to 1750; on sm_107a the mid
  forward up to 480, ``fwd_layout_pipe`` up to 2000 and the plain forward past
  it.  For ``x`` and ``z`` both sliced of 2 heads and padded heads on sm_103a:
  the bands of other layouts but the extra-long forward up to 639 and
  ``fwd_layout_pipe`` from 640 to 1500; for such rows of 3 heads: on sm_100a
  the bands of other layouts but ``fwd_layout_pipe`` from 701 to 1500, on
  sm_103a the bands of other layouts but the extra-long forward up to 639 and
  ``fwd_layout_pipe`` from 640 to 1600; for head-major ``x`` beside a sliced
  ``z`` on sm_103a: the bands of other layouts but the extra-long forward up
  to 680 and ``fwd_layout_pipe`` from 681 to 1400.  For
  other layouts (and a class on an architecture its table has no entry for:
  head-major rows on sm_100a and sm_103a, whole-token rows of one head on
  sm_107a, the last three classes above where none is listed): on sm_100a
  the mid
  forward up to 140, the long forward up to 400, the extra-long forward up to
  700 and the plain forward past it; on sm_103a the mid forward up to 250, the
  extra-long forward up to 700 and the plain forward past it; on sm_107a the
  mid forward up to 480 and the plain forward past it.  The forward programs
  associate a row's sum of squares differently, on FP32 FMA chains (the
  lanes of ``.f32x2`` FMA chains where a program runs two or four): the tiny
  and the short forward four 2-term chains of 16 lanes added in pairs, then
  folded by XOR shuffles 1, 2, 4, 8, and the 32-lane tiny forward the same
  chains on its 16 lane pairs, then folded by XOR shuffles 2, 4, 8, 16 (the
  same additions); the mid forward, the extra-long forward
  but on sm_100a and the sm_107a pipelined forwards four 4-term chains of 8
  lanes added in pairs, then folded by 1, 2, 4; the plain forward and the
  pipelined forwards on sm_100a and sm_103a two 8-term chains of 8 lanes (the
  even and the odd elements) added, then folded by 1, 2, 4; the long forward,
  and the extra-long forward on sm_100a, 16-term chains of 8 lanes folded by
  1, 2, 4.  So ``y``'s bits can differ between bands while each program
  repeats them.  The static and the claimed
  backward (the static backward of an FP32 weight gradient on sm_100a and
  sm_103a, with no prefetch, its CTA that arrives last reading each window
  by an atomic exchange with 0; of either weight gradient routed, which no
  band runs) run 128-thread CTAs of 8-row blocks in the deterministic
  backward's chunks (``cake_jit.backward_chunks``) and launch
  ``cake_jit.backward_ctas`` ``G = min(chunks, ctas_per_sm * SMs)`` CTAs (8
  CTAs per SM), each with the same bits at any grid: a static backward, CTA
  ``b`` running the chunks ``b``, ``b + G``, ..., or the claimed backward,
  thread 0 of every CTA claiming runs of chunks with a relaxed atomic
  increment on the workspace's claim counter, so a CTA that starts late
  takes fewer chunks.  The row-claims backwards (BF16 weight gradient;
  sm_100a and sm_103a) run
  256-thread CTAs of 16-row blocks and launch ``G = min(blocks, ctas_per_sm
  * SMs)`` CTAs (4 per SM; 5 for ``_rc_mid``), those past one wave claiming
  blocks from the claim counter.  The fused backwards (a BF16 weight
  gradient's and an FP32 one's, on every architecture; the FP32 one on
  sm_107a since version 0.2.22)
  run 256-thread CTAs of 16-row blocks and launch ``G = min(blocks, 4 *
  SMs)`` CTAs, which claim the blocks in chunks when there are more blocks
  than CTAs; so do the repeatable backwards and their long programs (both
  weight-gradient dtypes, every architecture), whose chunks' rows the row
  count and ``G`` fix.
  ``cake_jit.BACKWARD_BANDS`` routes the
  backward modules of a role by the rows (``T * H``), the first band that
  holds (small-row bands by a count of rows, the others by rows per SM): the
  small-row backwards, then for a BF16 weight gradient the fused backward
  past them up to a count of rows per SM and the repeatable backward past
  it (on sm_107a the repeatable backward up to 64 rows per SM, the fused
  backward up to 2000 and the repeatable backward past it), and in the
  repeatable backward's place (and, on packed rows from the same cut, in the
  fused backward's, ``cake_jit.PACKED_LONG_BANDS``), where ``grad_out``,
  ``x`` and ``z`` hold
  packed rows (all three head strides 128 and token strides ``H * 128``,
  the kernels' own test; a single token's stride, passed as 0, is not) from
  ``cake_jit.LONG_BACKWARD_ROWS_PER_SM`` rows per SM (2560 on sm_100a and
  sm_103a, 1536 on sm_107a) and on rows of other layouts from
  ``cake_jit.LONG_BACKWARD_STRIDED_ROWS_PER_SM`` rows per SM (6145 on
  sm_100a and sm_103a, 4097 on sm_107a; not for a call with
  ``compute_grad_weight=False``), its long program (``bwd_bf16_rep_long``,
  its look-ahead loop: the same bits, grid and workspace); for an FP32
  weight gradient the repeatable backward (``bwd_f32_rep``) past the
  small-row band (512 rows), on sm_100a and sm_103a up to 64 rows per SM,
  the fused backward (``bwd_f32_fused``) up to 1500 and the repeatable
  backward past it (``cake_jit.F32_REP_LAST``, ``cake_jit.F32_FUSED_LAST``;
  the static backward ``bwd_f32`` is routed, and no band runs it), and,
  in the last repeatable band's place on packed rows from the same
  ``cake_jit.LONG_BACKWARD_ROWS_PER_SM`` cuts, its long program
  (``bwd_f32_rep_long``);
  on sm_100a and sm_103a the claimed backward and ``_rc_mid`` warm the CTA's
  next block in L2 with one bulk prefetch per tensor where ``dy``, ``x`` and
  ``z`` hold packed rows (head stride 128 and token stride ``H * 128``; other
  layouts keep the per-thread prefetches); on sm_107a the claimed backward
  warms the block two ahead.  A small-row backward but the solo backward is
  one cluster of 16 CTAs (``cake_jit.backward_ctas`` 16) scheduled together
  on the SMs of one GPC (the solo backward is one CTA of 256 threads,
  ``cake_jit.backward_ctas`` 1),
  team ``q`` of the exact tiny backward's CTA ``r`` running the 8-row block
  ``r + 16 q``, CTA ``r`` of the short backward the 16-row blocks ``r``,
  ``r + 16``, ....  A strided program without the weight gradient
  launches ``G = min(blocks, 4 * SMs)`` 256-thread CTAs over 16-row blocks,
  the repeatable band's (sm_107a) on packed rows ``G = min(blocks, 8 *
  SMs)`` 128-thread CTAs over 8-row blocks (``cake_jit.backward_ctas``), CTA
  ``b`` running the blocks ``b``, ``b + G``, ...; a claimed or long one
  launches its band program's grid.
  No kernel is cooperative; no
  call synchronizes the host or the device, and every kernel runs on torch's
  current stream of its tensors' device.
- Beside kernels resident on other streams: a kernel
  holding every SM with a small shared-memory carveout delays the start of a
  kernel whose CTAs need more shared memory than is left, until it exits;
  :mod:`cake_pplx.cake_rmsnorm_silu_gate_nondet_train` documents the remedy.
"""

from __future__ import annotations

import functools
import threading
import weakref
import warnings
from typing import Any, Optional

import torch
import torch.utils.dlpack
import tvm_ffi

from . import cake_jit as _loader
from .cake_jit import (
    ALIGNMENT_ELEMENTS,
    ARCH_BY_CAPABILITY,
    ARCHES,
    HEAD_DIM,
    INT32_MAX,
    PACKED_SMALL_ROWS_PER_SM,
    ROLES,
    ROUTES,
    arch_for_capability,
    backward_chunks,
    backward_ctas,
    current_raw_stream,
    device_sm_count,
    forward_class,
    module_for_rows,
    nodw_module,
    workspace_bytes,
    workspace_layout,
)

SUPPORTED_COMPUTE_CAPABILITIES: tuple[tuple[int, int], ...] = tuple(
    sorted(ARCH_BY_CAPABILITY)
)
_ALIGNMENT_BYTES = ALIGNMENT_ELEMENTS * 2
# Whether this torch build has dimension names (named tensors; torch 2.14 has
# none): without them no tensor carries names, and the short paths of
# ``_kernel_view`` and ``_output`` skip the test.
_NAMED_TENSORS = hasattr(torch.Tensor, "has_names")
# The architectures on which a backward without the weight gradient passes
# one token of head stride 128 as packed rows (token stride ``H * 128``):
# those with a cut of the build of packed rows only
# (``cake_jit.PACKED_SMALL_ROWS_PER_SM``; sm_100a and sm_103a).  Elsewhere
# (sm_107a, where this package has no such cut) one token keeps the token
# stride 0 and runs the programs of other layouts, as in 0.2.8.
_ONE_TOKEN_PACKED_ARCHES = frozenset(
    arch for arch, cuts in PACKED_SMALL_ROWS_PER_SM.items() if cuts.get("bwd_bf16")
)


# The deterministic package, named when a caller passes its workspace and, for
# each entry point of this package that can alert, the deterministic entry point
# that does the same work, named by the alert (this package imports nothing from
# the deterministic package).
_DETERMINISTIC_PACKAGE = "cake_pplx.cake_rmsnorm_silu_gate_det_train"
_DETERMINISTIC_ENTRIES = {
    "cake_rmsnorm_silu_gate_nondet_train_backward": "cake_rmsnorm_silu_gate_det_train_backward",
    "CakeRMSNormSiLUGateNondetFunction.backward": "CakeRMSNormSiLUGateDetFunction",
}
# The torch dtype of each workspace buffer (``cake_jit.WORKSPACE_BUFFERS``).
_WORKSPACE_DTYPES = {
    "dw_win": torch.uint64,
    "dw_sums": torch.float32,
    "dw_spec": torch.float32,
    "dw_done": torch.uint32,
    "acc": torch.uint64,
    "flags": torch.uint32,
    "done": torch.uint32,
}
# A caller workspace starts at a multiple of this many bytes, so each buffer's
# view is aligned for its 64-bit atomics.
_WORKSPACE_ALIGNMENT_BYTES = 16


def _alert_nondeterministic(entry: str) -> None:
    """PyTorch's alert for an operation without a deterministic implementation,
    raised by ``entry`` of this package immediately before it launches a
    weight-gradient sum whose order depends on scheduling (a fused or a
    row-claims backward) while PyTorch's deterministic algorithms are enabled: a
    ``RuntimeError``, or a ``UserWarning`` under
    ``torch.use_deterministic_algorithms(True, warn_only=True)`` (after which
    the launch runs).  Launches whose outputs repeat their bits do not alert."""

    if not torch.are_deterministic_algorithms_enabled():
        return
    name = f"{__name__}.{entry}"
    deterministic = f"{_DETERMINISTIC_PACKAGE}.{_DETERMINISTIC_ENTRIES[entry]}"
    if torch.is_deterministic_algorithms_warn_only_enabled():
        warnings.warn(
            f"{name} does not have a deterministic implementation, but you set "
            "'torch.use_deterministic_algorithms(True, warn_only=True)'; the "
            f"non-deterministic kernels run. {deterministic} is the deterministic "
            "one.",
            UserWarning,
            stacklevel=4,
        )
        return
    raise RuntimeError(
        f"{name} does not have a deterministic implementation, but you set "
        f"'torch.use_deterministic_algorithms(True)'. You can call {deterministic} "
        "instead, or use the 'warn_only=True' option, if that's acceptable for "
        "your application."
    )


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.cache
def _arch_of_index(device_index: int) -> Optional[str]:
    return arch_for_capability(tuple(torch.cuda.get_device_capability(device_index)))


def _device_arch(device: torch.device) -> str:
    if device.type != "cuda":
        raise ValueError(
            f"Cake SiLU-gated RMSNorm training requires CUDA tensors, got {device}"
        )
    arch = _arch_of_index(_device_index(device))
    if arch is None:
        raise ValueError(
            "Cake SiLU-gated RMSNorm training supports compute capability "
            f"{sorted(ARCH_BY_CAPABILITY)} only, got "
            f"{tuple(torch.cuda.get_device_capability(device))}"
        )
    return arch


def is_cake_rmsnorm_silu_gate_nondet_train_supported(device: torch.device) -> bool:
    """Whether ``device`` is a CUDA device whose architecture routes a module
    for every call of this package (``cake_jit.routes_every_call``).

    A capability probe that launches nothing; it does not depend on
    ``torch.use_deterministic_algorithms``.
    """

    device = torch.device(device)
    if device.type != "cuda":
        return False
    arch = _arch_of_index(_device_index(device))
    return arch is not None and _loader.routes_every_call(arch)


def _rows_shape(shape: torch.Size) -> tuple[int, int]:
    """``(T, H)`` of a ``[..., 128]`` shape: ``[T, H, 128]`` as given, a 2-D
    ``[N, 128]`` as ``(N, 1)``, deeper leading dimensions folded into ``T``."""

    if len(shape) < 1 or shape[-1] != HEAD_DIM:
        raise ValueError(f"expected a [..., {HEAD_DIM}] tensor, got {tuple(shape)}")
    if len(shape) == 1:
        return 1, 1
    if len(shape) == 2:
        return int(shape[0]), 1
    heads = int(shape[-2])
    tokens = 1
    for size in shape[:-2]:
        tokens *= int(size)
    return tokens, heads


def _aligned(value: int) -> bool:
    return value % ALIGNMENT_ELEMENTS == 0


def _kernel_view(
    tensor: torch.Tensor, name: str, *, shape: torch.Size, device: torch.device
) -> tuple[torch.Tensor, int, int]:
    """``(view, token stride, head stride)`` the kernels read for one input.

    The tensor is viewed as ``[T, H, 128]``; it is read in place when its last
    stride is 1, its storage offset and both strides are multiples of 16
    elements (32 bytes) and its storage is 32-byte aligned, else copied once.
    A stride of a size-1 dimension is never dereferenced: a single token's
    stride is passed as 0 and a single head's as 128, the stride of rows that
    follow one another, so a ``[T, 1, 128]`` or ``[T, 128]`` input whose token
    stride is 128 passes the kernels' packed-rows test (head stride 128 and
    token stride ``H * 128``) as a ``[T, H, 128]`` input with packed rows does.

    A plain BF16 ``[T, H, 128]`` CUDA tensor on ``device`` takes a shorter
    path to the same result (fewer tensor calls per launch): read in place,
    or copied once unless it has dimension names; every other input goes
    through :func:`_kernel_view_checked`.
    """

    if (
        type(tensor) is torch.Tensor
        and tensor.is_cuda
        and tensor.get_device() == device.index
        and tensor.dtype is torch.bfloat16
        and len(shape) == 3
        and shape[2] == HEAD_DIM
        and tensor.shape == shape
    ):
        tokens, heads, _ = shape
        token_stride, head_stride, last_stride = tensor.stride()
        tok = token_stride if tokens > 1 else 0
        head = head_stride if heads > 1 else HEAD_DIM
        if (
            last_stride == 1
            and tok % ALIGNMENT_ELEMENTS == 0
            and head % ALIGNMENT_ELEMENTS == 0
            and tensor.data_ptr() % _ALIGNMENT_BYTES == 0
        ):
            return tensor, tok, head
        if not (_NAMED_TENSORS and tensor.has_names()):
            return (
                tensor.clone(memory_format=torch.contiguous_format),
                heads * HEAD_DIM if tokens > 1 else 0,
                HEAD_DIM,
            )
    return _kernel_view_checked(tensor, name, shape=shape, device=device)


def _kernel_view_checked(
    tensor: torch.Tensor, name: str, *, shape: torch.Size, device: torch.device
) -> tuple[torch.Tensor, int, int]:
    """:func:`_kernel_view` of any input: every check, then the view read in
    place or the copy."""

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device:
        raise ValueError(f"{name} must live on {device}, got {tensor.device}")
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be torch.bfloat16, got {tensor.dtype}")
    if tensor.shape != shape:
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}"
        )
    tokens, heads = _rows_shape(shape)
    view = None
    if len(shape) == 3:
        view = tensor  # already [T, H, 128]
    else:
        try:
            view = tensor.view(tokens, heads, HEAD_DIM)
        except RuntimeError:
            view = None
    if view is not None:
        tok = int(view.stride(0)) if tokens > 1 else 0
        head = int(view.stride(1)) if heads > 1 else HEAD_DIM
        if (
            view.stride(2) == 1
            and _aligned(tok)
            and _aligned(head)
            and view.data_ptr() % _ALIGNMENT_BYTES == 0
        ):
            return view, tok, head
    copy = tensor.reshape(tokens, heads, HEAD_DIM).clone(
        memory_format=torch.contiguous_format
    )
    return (
        copy,
        heads * HEAD_DIM if tokens > 1 else 0,
        HEAD_DIM,
    )


def _weight(weight: torch.Tensor, device: torch.device) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.device != device:
        raise ValueError(f"weight must live on {device}, got {weight.device}")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must be torch.bfloat16, got {weight.dtype}")
    if tuple(weight.shape) != (HEAD_DIM,):
        raise ValueError(
            f"weight must have shape ({HEAD_DIM},), got {tuple(weight.shape)}"
        )
    if weight.is_contiguous() and weight.data_ptr() % _ALIGNMENT_BYTES == 0:
        return weight
    return weight.clone(memory_format=torch.contiguous_format)


def _output(
    tensor: Optional[torch.Tensor],
    name: str,
    *,
    shape: torch.Size,
    device: torch.device,
    like: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(kernel buffer, caller's tensor to copy into or None)``: the kernels
    write contiguous 32-byte aligned rows; a caller's tensor of another layout
    receives a copy after the launch.  ``like``: an input of ``shape`` on
    ``device``; when it is a plain strided ``dtype`` tensor without dimension
    names, a new buffer is ``torch.empty_like(like)`` in the contiguous format
    (the buffer of ``torch.empty(shape, dtype=dtype, device=device)`` with
    less host work)."""

    if tensor is None:
        if (
            type(like) is torch.Tensor
            and like.dtype is dtype
            and like.layout is torch.strided
            and not (_NAMED_TENSORS and like.has_names())
        ):
            return torch.empty_like(like, memory_format=torch.contiguous_format), None
        return torch.empty(shape, dtype=dtype, device=device), None
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device or tensor.dtype != dtype or tensor.shape != shape:
        raise ValueError(
            f"{name} must be a {dtype} tensor of shape {tuple(shape)} on {device}, "
            f"got {tensor.dtype} {tuple(tensor.shape)} on {tensor.device}"
        )
    if tensor.is_contiguous() and tensor.data_ptr() % _ALIGNMENT_BYTES == 0:
        return tensor, None
    return torch.empty(shape, dtype=dtype, device=device), tensor


def _check_rows(tokens: int, heads: int) -> int:
    rows = tokens * heads
    if rows > INT32_MAX:
        raise ValueError(
            f"T * H = {rows} rows exceeds the kernels' 32-bit row index ({INT32_MAX})"
        )
    return rows


def _forward(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """The forward of this package's program."""

    device = x.device
    arch = _device_arch(device)
    shape = x.shape
    tokens, heads = _rows_shape(shape)
    rows = _check_rows(tokens, heads)
    w = _weight(weight, device)
    y, y_user = _output(out, "out", shape=shape, device=device, like=x)
    if rows == 0:
        return y if y_user is None else y_user
    xv, x_tok, x_head = _kernel_view(x, "x", shape=shape, device=device)
    zv, z_tok, z_head = _kernel_view(z, "z", shape=shape, device=device)
    values = {
        "x": xv,
        "z": zv,
        "w": w,
        "y": y,
        "rows": rows,
        "heads": heads,
        "x_tok": x_tok,
        "x_head": x_head,
        "z_tok": z_tok,
        "z_head": z_head,
        "eps": float(eps),
    }
    index = _device_index(device)
    # packed rows: row n of x and z at element 128 n (the tiny forwards read
    # no other layout): head stride 128 and token stride H * 128, or token
    # stride 0 (one token, whose token stride is never read, or x or z
    # broadcast over tokens); plain comparisons, not a generator, keep the
    # host work of each call small
    packed_tok = heads * HEAD_DIM
    packed = (
        x_head == HEAD_DIM
        and z_head == HEAD_DIM
        and (x_tok == 0 or x_tok == packed_tok)
        and (z_tok == 0 or z_tok == packed_tok)
    )
    sms = device_sm_count(index)
    # the rows run the table of their refined class (forward_class): packed
    # rows by a broadcast over tokens, other rows by the class of their
    # layout (the gate columns of a wider projection of more than one head,
    # head-major rows, whole-token rows of wider tensors, the other classes
    # of forward_layout, or another layout) refined by form and heads
    layout = forward_class(tokens, heads, x_tok, x_head, z_tok, z_head, packed)
    name = module_for_rows(arch, "fwd", rows, sms, packed=packed, layout=layout)
    if packed and (x_tok == 0 or z_tok == 0) and rows != heads:
        # x or z broadcast over more than one token
        if name in _linear_forwards(arch):
            # a program that reads packed rows at their linear offsets (the
            # tiny forwards take contiguous x and z only; the pipelined
            # forwards of packed rows are passed the token stride H * 128)
            # cannot read it, so the band of other layouts runs, which reads
            # the token stride
            name = module_for_rows(arch, "fwd", rows, sms, packed=False)
        elif name == ROUTES[arch].get("fwd_keep_pipe"):
            # measured on contiguous rows only: the program of 0.2.16 there,
            # fwd_pipe (the same bits), runs
            name = ROUTES[arch]["fwd_pipe"]
    if name in _packed_only_forwards(arch):
        # these programs require the token stride H * 128 of packed rows; a
        # single token's stride (passed as 0) is never read
        values["x_tok"] = values["z_tok"] = heads * HEAD_DIM
    _loader.run_module(name, values, rows=rows, device_index=index)
    if y_user is not None:
        y_user.copy_(y)
        return y_user
    return y


def cake_rmsnorm_silu_gate_nondet_train_forward(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""SiLU-gated RMSNorm forward of this package:
    ``y = BF16(((x * rstd) * weight) * silu(z))``.

    ``rstd`` from ``rsqrt.approx`` and the gate from ``ex2.approx`` and
    ``rcp.approx``, ``y`` rounded to BF16 once: the same bits on every call
    (which need not be the deterministic package's) for the same inputs on
    the same device.  ``cake_jit.module_for_rows`` picks the program from
    the rows and the SM count (``cake_jit.ROUTES``); each program's
    arithmetic is fixed, but the programs may associate a row's sum of
    squares differently.  The arguments are those of
    :func:`cake_pplx.cake_rmsnorm_silu_gate_nondet_train.cake_rmsnorm_silu_gate_nondet_train_forward`.
    """

    return _forward(x, z, weight, eps, out=out)


@functools.cache
def _workspace_bytes(arch: str) -> int:
    """Bytes of a workspace that serves every backward module of ``arch``
    (both weight-gradient dtypes, any row count).  Cached: the module tables
    are constant, and a backward call with a workspace checks it against this
    size, which would otherwise lay out every backward module's workspace on
    every call."""

    return max(
        workspace_bytes(name)
        for role, name in ROUTES[arch].items()
        if role.startswith("bwd")
    )


@functools.cache
def _linear_forwards(arch: str) -> frozenset[str]:
    """The forward modules of ``arch`` that read packed rows at their linear
    offsets (the tiny forwards, of 16 and of 32 lanes a row, and the
    pipelined forwards of packed rows, ``fwd_pipe_packed``,
    ``fwd_keep_pipe_packed`` and ``fwd_flush_pipe_packed``): a broadcast ``x``
    or ``z`` runs the band of other layouts instead."""

    return frozenset(
        name
        for role, name in ROUTES[arch].items()
        if role.startswith("fwd") and role.endswith(("_tiny", "_packed"))
    )


@functools.cache
def _packed_only_forwards(arch: str) -> frozenset[str]:
    """The pipelined forward modules of ``arch`` of packed rows only
    (``fwd_pipe_packed``, ``fwd_keep_pipe_packed`` and ``fwd_flush_pipe_packed``
    on sm_107a), which require the token stride ``H * 128`` of packed rows."""

    return frozenset(
        name
        for role, name in ROUTES[arch].items()
        if role.startswith("fwd") and role.endswith("_pipe_packed")
    )


@functools.cache
def _module_workspace_bytes(name: str) -> int:
    """``cake_jit.workspace_bytes`` of backward module ``name`` (0 for a
    module that takes no workspace).  Cached: the module records are
    constant, and every backward call reads it, which would otherwise lay
    out the module's workspace on every call."""

    return workspace_bytes(name)


# Caller workspaces of earlier calls: id(workspace) -> (weak reference to the
# workspace, the device of the call, its data pointer and bytes then, a flat
# tensor on its storage, {backward module name: its buffers}).  A call with
# the same tensor, still uint8 and contiguous with as many bytes, on the same
# device, whose address is still the flat tensor's, takes the buffers checked
# and made by an earlier call; any other call drops the entry, checks the
# workspace again (``_check_workspace``) and makes a new one.  The flat tensor
# shares the workspace's storage (``Tensor.set_``) but is no view of the
# caller's tensor, so the entry does not keep that tensor alive: the weak
# reference's callback drops the entry with the tensor.  A tensor rebound to
# other memory (``set_``, ``.data``) keeps its entry, and so its former
# storage, until its next call or its end; and ``torch.utils.swap_tensors``
# refuses a tensor with a weak reference.
_CALLER_WORKSPACES: dict[int, tuple[Any, ...]] = {}


def _forget_caller_workspace(key: int, ref: Any) -> None:
    held = _CALLER_WORKSPACES.get(key)
    if held is not None and held[0] is ref:
        _CALLER_WORKSPACES.pop(key, None)


def _caller_workspace(
    workspace: torch.Tensor, device: torch.device, arch: str
) -> tuple[Any, ...]:
    """The entry of a caller's workspace (see ``_CALLER_WORKSPACES``), checked
    against every backward module of ``arch`` when it is new or changed."""

    key = id(workspace)
    held = _CALLER_WORKSPACES.get(key)
    if held is not None and held[0]() is workspace and held[1] == device:
        try:
            # where the entry's buffers are now: a storage freed in place, or
            # another at the old address, is a new workspace
            address = held[2] if held[4] is None else held[4].data_ptr()
            if (
                address == workspace.data_ptr()
                and held[3] == workspace.numel()
                and workspace.dtype == torch.uint8
                and workspace.is_contiguous()
            ):
                return held
        except RuntimeError:  # a storage without memory
            pass
    _CALLER_WORKSPACES.pop(key, None)  # a refused workspace keeps no entry
    _check_workspace(workspace, device, _workspace_bytes(arch))
    try:
        flat = torch.empty((0,), dtype=torch.uint8, device=device).set_(
            workspace.untyped_storage(),
            workspace.storage_offset(),
            (workspace.numel(),),
            (1,),
        )
    except RuntimeError:
        flat = None  # no entry views: every call views the workspace itself
    held = (
        weakref.ref(workspace, functools.partial(_forget_caller_workspace, key)),
        device,
        workspace.data_ptr(),
        workspace.numel(),
        flat,
        {},
    )
    _CALLER_WORKSPACES[key] = held
    return held


def _caller_workspace_views(
    held: tuple[Any, ...], workspace: torch.Tensor, name: str, device: torch.device
) -> dict[str, torch.Tensor]:
    """``_workspace_views`` of backward module ``name`` on a caller's
    workspace, made once per entry and module."""

    if held[4] is None:
        return _workspace_views(workspace, name, device)
    views = held[5].get(name)
    if views is None:
        views = held[5][name] = _workspace_views(held[4], name, device)
    return views


@functools.cache
def _placeholder(device_index: int, dtype: torch.dtype) -> torch.Tensor:
    """An empty ``dtype`` tensor on CUDA device ``device_index``, made once:
    the argument of a kernel parameter the launch does not read (the weight
    gradient of a call without it, the workspace buffers of a program
    without the weight gradient that takes no workspace).  The bindings
    check only its device, dtype and contiguity; a launch passes it as
    :func:`_launch_placeholder`."""

    return torch.empty((0,), dtype=dtype, device=torch.device("cuda", device_index))


@functools.cache
def _launch_placeholder(device_index: int, dtype: torch.dtype) -> Any:
    """:func:`_placeholder` converted once to a ``tvm_ffi.Tensor`` (the same
    empty tensor) through a legacy DLPack capsule, with no stream exchange in
    any torch version: a launch passes it as it is, without converting a torch
    tensor on every call."""

    return tvm_ffi.from_dlpack(
        torch.utils.dlpack.to_dlpack(_placeholder(device_index, dtype))
    )


@functools.cache
def _no_workspace(device_index: int) -> dict[str, Any]:
    """Every workspace buffer (``cake_jit.WORKSPACE_BUFFERS``) as an empty
    tensor of its dtype (``_WORKSPACE_DTYPES``, the dtypes the bindings
    check) on CUDA device ``device_index`` (:func:`_launch_placeholder`): the
    workspace parameters of a launch that reads no workspace (a strided
    program without the weight gradient, the solo backward).  Never
    modified."""

    return {
        buffer: _launch_placeholder(device_index, dtype)
        for buffer, dtype in _WORKSPACE_DTYPES.items()
    }


def cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes(
    rows: int, device: torch.device
) -> int:
    """Bytes of the caller-owned backward workspace for ``rows`` rows
    (``T * H``) on ``device``: the largest workspace of the architecture's
    backward modules (the integer windows of the exact weight-gradient sum, the
    FP32 class words and the arrival ticket and claim counter; the row-claims
    and the fused modules' FP32 replicas and the repeatable modules'
    fixed-point digits and flag words fit within it), whatever ``rows``: 29192
    bytes
    (about 29 KiB) on sm_100a and sm_103a, 36360 (about 36 KiB) on sm_107a.
    """

    if int(rows) < 0:
        raise ValueError(f"rows must be non-negative, got {rows}")
    return _workspace_bytes(_device_arch(torch.device(device)))


def cake_rmsnorm_silu_gate_nondet_train_backward_workspace(
    rows: int, device: torch.device
) -> torch.Tensor:
    """A caller-owned backward workspace for ``rows`` rows (``T * H``): a
    zero-filled ``torch.uint8`` tensor of
    :func:`cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes` bytes.

    The backward leaves it zero after every call, so it serves every later call
    on its stream (any ``T`` and ``H``, BF16 or FP32 weight gradient) and every
    CUDA Graph replay without a reset.  A backward that may run at the same time
    on another stream needs its own workspace.  The deterministic package's
    FP32 buffer is not a workspace of this package (and this one not of that
    package's backward).
    """

    device = torch.device(device)
    if int(rows) < 0:
        raise ValueError(f"rows must be non-negative, got {rows}")
    return torch.zeros(
        _workspace_bytes(_device_arch(device)), dtype=torch.uint8, device=device
    )


def cake_rmsnorm_silu_gate_nondet_train_reset_workspace(
    workspace: torch.Tensor,
) -> None:
    """Return a caller-owned backward workspace to its first-use state: zero
    all of it (the integer windows, the class words, the FP32 replicas,
    the fixed-point digits, the flag words, the arrival ticket and the claim
    counter).

    Every backward leaves its workspace zero, so reuse across calls, shapes,
    weight-gradient dtypes and CUDA Graph replays needs no reset.  A workspace
    that did not come from :func:`cake_rmsnorm_silu_gate_nondet_train_backward_workspace`,
    or that something else wrote into (a launch that did not complete, another
    use of the buffer), must be reset before its next backward.  The fill runs
    on the current stream of the workspace's device, without a host
    synchronization (it can be captured in a CUDA Graph).  The workspace must be
    a contiguous ``torch.uint8`` CUDA tensor of at least
    :func:`cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes` bytes
    starting at a 16-byte aligned address; all of it is zeroed (the
    deterministic package's FP32 buffer is refused with a ``ValueError``).
    """

    if not isinstance(workspace, torch.Tensor):
        raise TypeError("workspace must be a torch.Tensor")
    device = workspace.device
    _check_workspace(workspace, device, _workspace_bytes(_device_arch(device)))
    workspace.zero_()


# The workspaces of calls without a caller workspace (every launch of the
# static, the claimed, the row-claims, the fused and the repeatable backwards
# and of the claimed and long programs without the weight gradient needs one:
# it takes the arrival ticket, and the claimed, the row-claims and the fused
# ones claim their chunks or blocks; the small-row backwards and the strided
# and small-row programs without the weight gradient need none): one per
# (device, stream, backward module), zero-filled once and kept for the process
# (``_workspace_bytes(arch)`` bytes each, 29192 on sm_100a and sm_103a and
# 36360 on sm_107a, one per backward module a stream ran).  Every backward
# leaves its workspace zero and the calls of one stream run in order, so they
# share it (no allocation and no fill per call).  A call during CUDA Graph
# capture uses a workspace of its capture instead (``_capture_workspace``), so
# a graph replayed on another stream never shares a buffer with eager calls or
# other graphs.
_STREAM_WORKSPACES: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}

# The workspaces of captured calls without a caller workspace.  A replay must
# find its workspace zero when the backward kernel starts and no other launch
# may use it, yet a fill inside the graph adds a kernel to every replay (and an
# event wait between two kernels costs more).  So eager calls without a caller
# workspace keep a reserve of zero-filled workspaces per device, filled outside
# any capture: ``_RESERVE_SIZE`` at a time from one allocation, each ready once
# a later eager call has seen its fill complete (``Event.query``).  The first
# such call of a capture on a capture stream takes a ready one for good and
# adds no node to the graph: the first replay finds it zero, every launch
# leaves it zero, launches of one graph never overlap, and no other launch gets
# it.  Later calls of the same capture on the same capture stream run after it
# in the graph and reuse it (capture ids from cuda-python; without it, each
# captured call takes its own).  No graph can tell this package when it is
# destroyed, so the reserve's memory is kept for the process: at most
# ``_GRAPH_WORKSPACE_LIMIT`` workspaces per device.  With none ready (the
# reserve still filling or used up), a captured call zero-fills a workspace from
# the graph's pool inside the graph (one fill kernel per call and replay).
# ``_RESERVE_LOCK`` serializes the reserve's bookkeeping between threads, so a
# workspace moves to ready once, after its fill was seen complete.
_RESERVE_SIZE = 64
_GRAPH_WORKSPACE_LIMIT = 1024
# device index -> {"ready": [workspace, ...], "pending": [(event recorded after
# the fill, [workspace, ...]), ...], "blocks": [allocation, ...], "carved": int}
_RESERVES: dict[int, dict[str, Any]] = {}
# (device index, capture stream) -> (capture id, the workspace of that capture)
_CAPTURE_WORKSPACES: dict[tuple[int, int], tuple[int, torch.Tensor]] = {}
_RESERVE_LOCK = threading.Lock()


def _refill_reserve(arch: str, device: torch.device) -> None:
    """Eager calls: move filled reserve workspaces to ready and, below half the
    reserve and under the limit, zero-fill ``_RESERVE_SIZE`` more on the
    current stream (no host synchronization)."""

    index = _device_index(device)
    reserve = _RESERVES.get(index)
    if (
        reserve is not None
        and not reserve["pending"]
        and 2 * len(reserve["ready"]) >= _RESERVE_SIZE
    ):
        # The common case, read without the lock: no fill pending and at least
        # half the reserve ready, where the locked path returns as well.
        return
    with _RESERVE_LOCK:
        reserve = _RESERVES.get(index)
        if reserve is None:
            reserve = _RESERVES[index] = {
                "ready": [],
                "pending": [],
                "blocks": [],
                "carved": 0,
            }
        pending = reserve["pending"]
        while pending and pending[0][0].query():
            reserve["ready"].extend(pending.pop(0)[1])
        waiting = sum(len(workspaces) for _, workspaces in pending)
        count = min(_RESERVE_SIZE, _GRAPH_WORKSPACE_LIMIT - reserve["carved"])
        if 2 * (len(reserve["ready"]) + waiting) >= _RESERVE_SIZE or count <= 0:
            return
        nbytes = _workspace_bytes(arch)
        stride = -(-nbytes // 256) * 256  # 256-byte aligned workspaces
        block = torch.zeros(count * stride, dtype=torch.uint8, device=device)
        filled = torch.cuda.Event()
        filled.record(torch.cuda.current_stream(device))
        reserve["blocks"].append(block)
        reserve["carved"] += count
        pending.append(
            (filled, [block[i * stride : i * stride + nbytes] for i in range(count)])
        )


@functools.cache
def _cudart() -> Any:
    """cuda-python's runtime module, or None when it is not installed."""

    try:
        from cuda.bindings import runtime
    except ImportError:
        return None
    return runtime


def _capture_id(cudart: Any, stream: Any) -> Optional[int]:
    """The id of the capture in progress on ``stream``, or None."""

    result = cudart.cudaStreamGetCaptureInfo(cudart.cudaStream_t(stream.cuda_stream))
    if (
        result[0] != cudart.cudaError_t.cudaSuccess
        or result[1] != cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
    ):
        return None
    return int(result[2])


def _capture_workspace(arch: str, device: torch.device) -> torch.Tensor:
    """The byte workspace of a call without a caller workspace during CUDA
    Graph capture on the current stream of ``device``."""

    index = _device_index(device)
    stream = torch.cuda.current_stream(device)
    cudart = _cudart()
    capture = None if cudart is None else _capture_id(cudart, stream)
    key = (index, stream.cuda_stream)
    if capture is not None:
        held = _CAPTURE_WORKSPACES.get(key)
        if held is not None and held[0] == capture:
            return held[1]
    with _RESERVE_LOCK:
        reserve = _RESERVES.get(index)
        workspace = reserve["ready"].pop() if reserve and reserve["ready"] else None
    if workspace is None:
        # Inside the graph: from its pool, zero-filled at every replay.
        return torch.zeros(_workspace_bytes(arch), dtype=torch.uint8, device=device)
    if capture is not None:
        _CAPTURE_WORKSPACES[key] = (capture, workspace)
    return workspace


def _stream_workspace_views(
    name: str, arch: str, device: torch.device
) -> dict[str, torch.Tensor]:
    """The workspace buffers (``dw_win``, ``dw_spec``, ``dw_done``; a
    row-claims or a fused backward's ``dw_sums``, ``dw_done``; a repeatable
    backward's ``acc``, ``flags``, ``done``) of backward module ``name`` for a
    call without a caller workspace."""

    if torch.cuda.is_current_stream_capturing():
        return _workspace_views(_capture_workspace(arch, device), name, device)
    _refill_reserve(arch, device)
    index = _device_index(device)
    key = (index, current_raw_stream()(index), name)
    views = _STREAM_WORKSPACES.get(key)
    if views is None:
        views = _workspace_views(
            torch.zeros(_workspace_bytes(arch), dtype=torch.uint8, device=device),
            name,
            device,
        )
        _STREAM_WORKSPACES[key] = views
    return views


def _refuse_deterministic_workspace(workspace: Optional[torch.Tensor]) -> None:
    """Refuse an FP32 tensor (the deterministic package's workspace), naming
    both modes' workspaces."""

    if isinstance(workspace, torch.Tensor) and workspace.dtype == torch.float32:
        raise ValueError(
            "workspace is FP32, a workspace of the deterministic mode "
            f"({_DETERMINISTIC_PACKAGE}.cake_rmsnorm_silu_gate_det_train_backward_workspace); "
            "the non-deterministic backward needs its own zero-filled uint8 "
            f"workspace ({__name__}.cake_rmsnorm_silu_gate_nondet_train_backward_workspace)"
        )


def _check_workspace(
    workspace: torch.Tensor, device: torch.device, nbytes: int
) -> torch.Tensor:
    """The flat view of a caller's workspace of at least ``nbytes`` bytes on
    ``device``; an FP32 tensor (the deterministic package's workspace) is
    refused naming both modes' workspaces."""

    _refuse_deterministic_workspace(workspace)
    if (
        not isinstance(workspace, torch.Tensor)
        or workspace.device != device
        or workspace.dtype != torch.uint8
        or not workspace.is_contiguous()
        or workspace.numel() < nbytes
        or workspace.data_ptr() % _WORKSPACE_ALIGNMENT_BYTES != 0
    ):
        raise ValueError(
            f"workspace must be a contiguous torch.uint8 tensor on {device} with at "
            f"least {nbytes} bytes starting at a {_WORKSPACE_ALIGNMENT_BYTES}-byte "
            "aligned address, zero before its first use "
            "(cake_rmsnorm_silu_gate_nondet_train_backward_workspace(rows, device), "
            "or cake_rmsnorm_silu_gate_nondet_train_reset_workspace(workspace))"
        )
    return workspace.view(-1)


def _workspace_views(
    workspace: torch.Tensor, name: str, device: torch.device
) -> dict[str, torch.Tensor]:
    """The buffers of backward module ``name`` on a workspace
    (``cake_jit.workspace_layout``): ``dw_win`` (uint64) or ``dw_sums`` (FP32
    replicas, a row-claims or a fused backward), ``dw_spec`` (FP32) and ``dw_done``
    (uint32: ``[0]`` the arrival ticket, ``[1]`` the claim counter), or, for
    the repeatable backward, ``acc`` (uint64 fixed-point digits), ``flags``
    (uint32, a word a column) and ``done`` (uint32: the arrival ticket and the
    claim counter), each a view of its bytes."""

    flat = _check_workspace(workspace, device, _module_workspace_bytes(name))
    views = {}
    for buffer, offset, elements in workspace_layout(name):
        dtype = _WORKSPACE_DTYPES[buffer]
        size = elements * dtype.itemsize
        views[buffer] = flat[offset : offset + size].view(dtype)
    return views


def _backward_packed(
    heads: int,
    dy_tok: int,
    dy_head: int,
    x_tok: int,
    x_head: int,
    z_tok: int,
    z_head: int,
) -> bool:
    """Whether the backward kernels read ``grad_out``, ``x`` and ``z`` (their
    token and head strides as ``_kernel_view`` passes them) as packed rows:
    all three head strides 128 and all three token strides ``heads * 128``,
    the kernels' own test (a single token's stride, passed as 0, is not)."""

    row = heads * HEAD_DIM
    return dy_head == x_head == z_head == HEAD_DIM and dy_tok == x_tok == z_tok == row


def _backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    grad_x: Optional[torch.Tensor],
    grad_z: Optional[torch.Tensor],
    grad_weight: Optional[torch.Tensor],
    accumulate_grad_weight: bool,
    compute_grad_weight: bool,
    workspace: Optional[torch.Tensor],
    entry: str,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """The backward of this package's program; ``entry`` is the entry point
    the alert names."""

    device = x.device
    arch = _device_arch(device)
    shape = x.shape
    tokens, heads = _rows_shape(shape)
    rows = _check_rows(tokens, heads)
    w = _weight(weight, device)
    if accumulate_grad_weight and grad_weight is None:
        raise ValueError("accumulate_grad_weight=True needs grad_weight")
    dw = None
    if compute_grad_weight:
        if grad_weight is None:
            dw = torch.empty((HEAD_DIM,), dtype=torch.bfloat16, device=device)
        else:
            if (
                not isinstance(grad_weight, torch.Tensor)
                or grad_weight.device != device
                or grad_weight.dtype not in (torch.bfloat16, torch.float32)
                or tuple(grad_weight.shape) != (HEAD_DIM,)
                or not grad_weight.is_contiguous()
            ):
                raise ValueError(
                    f"grad_weight must be a contiguous BF16 or FP32 ({HEAD_DIM},) "
                    f"tensor on {device}"
                )
            dw = grad_weight
    dx, dx_user = _output(grad_x, "grad_x", shape=shape, device=device, like=x)
    dz, dz_user = _output(grad_z, "grad_z", shape=shape, device=device, like=x)
    # The other mode's workspace is refused for any row count, so before the
    # return of a call with no rows; the size checks below depend on the
    # backward module that the row count selects.
    _refuse_deterministic_workspace(workspace)
    if rows == 0:
        if dw is not None and not accumulate_grad_weight:
            dw.zero_()
        return (
            dx if dx_user is None else dx_user,
            dz if dz_user is None else dz_user,
            dw,
        )
    gv, dy_tok, dy_head = _kernel_view(grad_out, "grad_out", shape=shape, device=device)
    xv, x_tok, x_head = _kernel_view(x, "x", shape=shape, device=device)
    zv, z_tok, z_head = _kernel_view(z, "z", shape=shape, device=device)
    index = _device_index(device)
    sm_count = device_sm_count(index)
    role = "bwd_f32" if dw is not None and dw.dtype == torch.float32 else "bwd_bf16"
    packed = _backward_packed(heads, dy_tok, dy_head, x_tok, x_head, z_tok, z_head)
    name = module_for_rows(
        arch, role, rows, sm_count, packed=packed, compute_grad_weight=dw is not None
    )
    if dw is None:
        # The band's program built without the weight gradient (the same dx
        # and dz bits): strided up to its cut (or at every row count where
        # the band routes no claimed one; on packed rows its 128-thread build
        # where routed), else claimed, or the long (module_for_rows names the
        # long role for this call on packed rows only) or the one-cluster
        # one; on packed rows up to the cut of the build of packed rows only,
        # that build (the repeatable backward's dx and dz bits).  A call whose
        # x or z is one token broadcast over more than one token (token
        # stride 0 from _kernel_view) passes its heads, every other call 0
        # (cake_jit.NODW_REP_BROADCAST_MIN_HEADS).
        broadcast_heads = heads if tokens > 1 and (x_tok == 0 or z_tok == 0) else 0
        if (
            tokens == 1
            and arch in _ONE_TOKEN_PACKED_ARCHES
            and dy_head == HEAD_DIM
            and x_head == HEAD_DIM
            and z_head == HEAD_DIM
        ):
            # One token: its token index is 0 in every row, so its token
            # stride (0 from _kernel_view) is never read, and its rows of
            # head stride 128 lie at the linear offsets of packed rows.  This
            # call alone passes them as packed rows (token stride heads * 128:
            # the same addresses in every program), on an architecture with a
            # cut of the build of packed rows only; the forward, the call that
            # computes the weight gradient and the band's choice above keep 0.
            dy_tok = x_tok = z_tok = heads * HEAD_DIM
            packed = True
        name = nodw_module(arch, name, rows, sm_count, packed, broadcast_heads)
    ctas = backward_ctas(name, rows, sm_count)
    buffers: dict[str, Any] = {
        "dw_win": None,
        "dw_sums": None,
        "dw_spec": None,
        "dw_done": None,
        "acc": None,
        "flags": None,
        "done": None,
    }
    blocks_per_chunk = 0
    nbytes = _module_workspace_bytes(name)
    if not nbytes:
        # A small-row backward sums the weight gradient on chip, and a strided
        # or small-row program without the weight gradient reads and writes no
        # workspace word: no workspace and no reserve (a caller's is checked
        # and left as it is).
        if workspace is not None:
            _caller_workspace(workspace, device, arch)
        # empty tensors of the binding's dtypes for the unread buffers (the
        # solo backward's, which computes the weight gradient, among them)
        buffers = _no_workspace(index)
    else:
        # Every launch of the others, weight_grad=0 included, takes the arrival
        # ticket (and the claimed, the row-claims, the fused and the repeatable
        # backwards and the claimed programs without the weight gradient claim
        # their chunks or blocks from the claim counter), and leaves the whole
        # workspace zero.
        if _loader.MODULES[name]["grid_rule"]["kind"] == "chunks":
            blocks_per_chunk = backward_chunks(name, rows)[0]
        if workspace is not None:
            # A caller's workspace holds the documented bytes in every band,
            # whatever part of them this module uses.
            held = _caller_workspace(workspace, device, arch)
            buffers.update(_caller_workspace_views(held, workspace, name, device))
    if dw is not None and _loader.MODULES[name]["grid_rule"]["kind"] == "row_claims":
        # The CTAs of a row-claims or a fused backward add their weight-gradient
        # sums in an order that depends on scheduling: PyTorch's alert, after
        # the argument checks and immediately before that launch.  Every other
        # module (the repeatable backward among them) and a launch without the
        # weight gradient repeat their bits and do not alert.
        _alert_nondeterministic(entry)
    if workspace is None and nbytes:
        buffers.update(_stream_workspace_views(name, arch, device))
    values = {
        "dy": gv,
        "x": xv,
        "z": zv,
        "w": w,
        "dx": dx,
        "dz": dz,
        **buffers,
        "dw": dw if dw is not None else _launch_placeholder(index, torch.bfloat16),
        "rows": rows,
        "heads": heads,
        "dy_tok": dy_tok,
        "dy_head": dy_head,
        "x_tok": x_tok,
        "x_head": x_head,
        "z_tok": z_tok,
        "z_head": z_head,
        "eps": float(eps),
        "ctas": ctas,
        "accumulate": 1 if accumulate_grad_weight else 0,
        "weight_grad": 1 if dw is not None else 0,
        "blocks_per_chunk": blocks_per_chunk,
    }
    _loader.run_module(name, values, rows=rows, device_index=index)
    for kernel_buffer, user_buffer in ((dx, dx_user), (dz, dz_user)):
        if user_buffer is not None:
            user_buffer.copy_(kernel_buffer)
    return (
        dx if dx_user is None else dx_user,
        dz if dz_user is None else dz_user,
        dw,
    )


def cake_rmsnorm_silu_gate_nondet_train_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    grad_x: Optional[torch.Tensor] = None,
    grad_z: Optional[torch.Tensor] = None,
    grad_weight: Optional[torch.Tensor] = None,
    accumulate_grad_weight: bool = False,
    compute_grad_weight: bool = True,
    workspace: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    r"""SiLU-gated RMSNorm backward of this package: ``dx``, ``dz`` and the
    weight gradient.

    One kernel (``cake_jit.BACKWARD_BANDS`` picks the module by
    architecture, weight-gradient dtype and rows).  On sm_100a and sm_103a
    the FP32 band past 64 and up to 1500 rows per SM runs the fused backward
    of an FP32 weight gradient (``bwd_f32_fused``): ``dx`` and ``dz`` the
    same bits at any grid, its weight gradient FP32 runs of rows added into
    FP32 words and the CTAs' FP32 column sums added into FP32 replicas with
    FP32 atomic adds, summed in FP32 and stored as FP32 (added to
    ``grad_weight``'s value when accumulating), so the last bits of ``dw``
    may vary from run to run (the static backward ``bwd_f32``, which ran
    past 64 and up to 128 rows per SM until version 0.2.20, is routed and no
    band runs it).  The other FP32 bands past the
    small-row one (512 rows) run the repeatable backward of an FP32 weight
    gradient (``bwd_f32_rep``; on packed rows from
    ``cake_jit.LONG_BACKWARD_ROWS_PER_SM`` rows per SM its long program),
    this package's copy of the deterministic package's FP32 backward, at
    most 4 CTAs per SM claiming 16-row blocks in chunks that the rows and
    the grid fix: each thread's FP32 runs of rows are added into plain FP32
    words and each CTA's FP32 column words exactly into 64-bit fixed-point
    digits in the workspace; the CTA that arrives last rounds the exact sum
    once into ``dw`` (adding ``grad_weight``'s value first when
    accumulating) and zeroes the workspace: ``dx``, ``dz`` and ``dw`` the
    deterministic package's FP32 bits, the same for the rows and the SM
    count (a column whose terms are finite but whose FP32 run or chunk word
    overflows gets an infinity or a ``NaN``).  The BF16 bands past the
    small-row ones run the fused backward
    (``bwd_bf16_fused``) in a band of rows per SM (up to 6000 on sm_100a and
    sm_103a; on sm_107a past 64 up to 2000, the repeatable backward runs
    below it there; on packed rows from the repeatable backward's long cut,
    ``cake_jit.PACKED_LONG_BANDS``, the repeatable backward's long program
    runs instead): ``dx`` and ``dz`` the
    same bits at any grid, its
    weight gradient FP32 runs of rows added into FP32 words and the CTAs'
    FP32 column sums added into FP32 replicas with FP32 atomic adds, so the
    last bits of ``dw`` may vary from run to run (as would those of the
    row-claims backwards ``bwd_bf16_rc`` and ``bwd_bf16_rc_mid``, which no
    band runs).  Past the fused band the repeatable backward
    (``bwd_bf16_rep``), this package's copy of the deterministic package's
    backward, adds each thread's FP32 runs of rows into plain FP32 words and
    each CTA's FP32 column words exactly into 64-bit fixed-point digits in the
    workspace: ``dx``, ``dz`` and ``dw`` the
    deterministic package's bits, the same for the rows and the SM count.
    Every other output repeats bit for bit; the modules' ``.f32x2`` FMA
    chains for a row's sums differ by module and by architecture, so the
    last bits of ``dx`` and ``dz`` can differ between bands.  Every
    call with rows uses a workspace but one of few rows (by architecture and
    weight-gradient dtype): there one cluster of 16 CTAs runs (summing a
    weight gradient on chip in a fixed order), or up to 16 rows of a BF16
    weight gradient the solo backward (``bwd_bf16_solo``: one CTA, the
    repeatable backward's ``dx``, ``dz`` and ``dw`` bits), and uses none.  A
    call with ``compute_grad_weight=False`` takes the BF16 bands (but the
    solo band, and on sm_107a the fused band only up to 256 rows per SM,
    ``cake_jit.NODW_BAND_LAST``) and runs the band's
    program built without the weight gradient (``cake_jit.nodw_module``):
    ``dx`` and ``dz`` the bits of the call that computes it, but on sm_100a
    and sm_103a on packed rows (and one token of head stride 128) up to
    ``cake_jit.PACKED_SMALL_ROWS_PER_SM`` rows per SM, where the
    repeatable band's build of packed rows only runs instead, on sm_107a
    from 257 to 2000 rows per SM, where it takes the repeatable band and the
    call that computes it the fused band, and on sm_100a (since version
    0.2.22) in the fused band past ``cake_jit.NODW_STRIDED_ROWS_PER_SM`` and
    up to ``cake_jit.NODW_REP_STRIDED_ROWS_PER_SM`` rows per SM, where the
    repeatable band's strided program runs (not where ``x`` or ``z`` is one
    token broadcast over more than one token with fewer heads than
    ``cake_jit.NODW_REP_BROADCAST_MIN_HEADS``): there ``dx``
    and ``dz`` are the repeatable backward's bits, which in the one-cluster
    bands, and on sm_103a in the fused band, can differ in their last bits
    from those of the call that computes the weight gradient (on sm_107a and
    sm_100a they may differ from the fused backward's).  It uses no
    workspace in the small-row bands, on sm_100a and sm_103a in the fused
    band up to ``cake_jit.NODW_STRIDED_ROWS_PER_SM`` rows per SM (on sm_100a
    also where the repeatable band's strided program runs), and on
    sm_107a in every band short of the long program; the claimed and long
    programs use one.  The arguments are those of
    :func:`cake_pplx.cake_rmsnorm_silu_gate_nondet_train.cake_rmsnorm_silu_gate_nondet_train_backward`;
    ``workspace`` is this package's uint8 buffer
    (:func:`cake_rmsnorm_silu_gate_nondet_train_backward_workspace`) or ``None`` (the
    buffer of the current device and stream; during CUDA Graph capture, a
    zero-filled buffer of the capture and capture stream).  Under
    ``torch.use_deterministic_algorithms(True)`` a call that computes the
    weight gradient where a fused backward runs (a BF16 weight gradient's
    or an FP32 one's, the FP32 one on sm_107a since version 0.2.22) raises
    PyTorch's alert
    (``RuntimeError``; a ``UserWarning`` under ``warn_only=True``, then it
    runs) after the argument checks, immediately before the launch; no other
    call alerts.
    """

    return _backward(
        grad_out,
        x,
        z,
        weight,
        eps,
        grad_x=grad_x,
        grad_z=grad_z,
        grad_weight=grad_weight,
        accumulate_grad_weight=accumulate_grad_weight,
        compute_grad_weight=compute_grad_weight,
        workspace=workspace,
        entry="cake_rmsnorm_silu_gate_nondet_train_backward",
    )


class CakeRMSNormSiLUGateNondetFunction(torch.autograd.Function):
    """Autograd of :func:`cake_rmsnorm_silu_gate_nondet` in this package: saves ``x``,
    ``z`` and ``weight`` (no FP32 intermediate) and recomputes the rest in the
    backward, so ``torch.utils.checkpoint(..., use_reentrant=False)`` sees only
    the inputs as saved state.

    ``forward(x, z, weight, eps)``: both directions run this package's
    kernels; every output repeats bit for bit but a BF16 weight gradient
    where the fused backward runs (whose backward alerts under
    ``torch.use_deterministic_algorithms(True)``); a checkpoint replay reruns
    the forward (the same ``y``).
    """

    @staticmethod
    def forward(ctx, x, z, weight, eps):
        y = _forward(x, z, weight, eps, out=None)
        ctx.save_for_backward(x, z, weight)
        ctx.eps = float(eps)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, z, weight = ctx.saved_tensors
        dx, dz, dw = _backward(
            grad_y,
            x,
            z,
            weight,
            ctx.eps,
            grad_x=None,
            grad_z=None,
            grad_weight=None,
            accumulate_grad_weight=False,
            compute_grad_weight=ctx.needs_input_grad[2],
            workspace=None,
            entry="CakeRMSNormSiLUGateNondetFunction.backward",
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            dz if ctx.needs_input_grad[1] else None,
            dw,
            None,
        )


def cake_rmsnorm_silu_gate_nondet(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable ``RMSNorm(x) * weight * SiLU(z)`` over the last dimension
    (128) on this package's kernels: :class:`CakeRMSNormSiLUGateNondetFunction`
    applied to the arguments.
    """

    return CakeRMSNormSiLUGateNondetFunction.apply(x, z, weight, eps)


__all__ = [
    "ARCHES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "CakeRMSNormSiLUGateNondetFunction",
    "cake_rmsnorm_silu_gate_nondet",
    "cake_rmsnorm_silu_gate_nondet_train_backward",
    "cake_rmsnorm_silu_gate_nondet_train_backward_workspace",
    "cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes",
    "cake_rmsnorm_silu_gate_nondet_train_forward",
    "cake_rmsnorm_silu_gate_nondet_train_reset_workspace",
    "is_cake_rmsnorm_silu_gate_nondet_train_supported",
]
