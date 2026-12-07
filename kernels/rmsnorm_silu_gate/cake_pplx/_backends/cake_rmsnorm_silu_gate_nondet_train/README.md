# `cake_rmsnorm_silu_gate_nondet_train`: Cake SiLU-gated RMSNorm training backend, non-deterministic family (SM100 / SM103 / SM107)

Experimental backend of `RMSNorm(x) * weight * SiLU(z)` for training, on BF16
rows of 128 (`[T, H, 128]` or `[T * H, 128]`) with a weight shared by every
token and head.  It is the backend of the public module
`cake_pplx.cake_rmsnorm_silu_gate_nondet_train`
(`cake_pplx/cake_rmsnorm_silu_gate_nondet_train.py`); the deterministic
counterpart is `cake_pplx.cake_rmsnorm_silu_gate_det_train`, with the backend
`cake_pplx._backends.cake_rmsnorm_silu_gate_det_train`.

The public module is a stable API; this backend package is experimental (its
own names carry no compatibility guarantee).  It ships programs for `sm_100a`
(B200 / GB200), `sm_103a` (B300 / GB300) and `sm_107a` (R200), one
`-gencode=arch=compute_<arch>,code=sm_<arch>` build per program, minimum CUDA
12.8 (12.9 for some libraries) / 12.9 / 13.5 (`min_cuda` in `build.json`; on an
older toolkit `cake_build.jit_spec` raises and `cake_build.jit_specs` leaves
the library out).  The feature
does not take part in automatic backend selection, autotuning or trace-apply.
Its libraries are JIT-built by the package's JIT shim from `build.json`.

## What each output promises

`y`, `dx` and `dz` repeat bit for bit everywhere: the same inputs on the
same device give the same bits on every call, whatever the order in which
CTAs run and the work beside the call on other streams.  `dw` repeats bit for
bit too, except where a fused backward runs, where its last bits may vary
from run to run: a BF16 `dw`'s (`bwd_bf16_fused`: the fused band but its
packed rows from the repeatable backward's long cut) and, since version
0.2.21, an FP32 `dw`'s (`bwd_f32_fused`: past 512 rows, past 64 and up to
1500 rows per SM on `sm_100a` and `sm_103a`, and since version 0.2.22 up to
2000 on `sm_107a`, its packed rows below 1536); see "Programs and routes".
`y`, `dx` and `dz` are the same bits whatever the grid; `dw` is too but in
the repeatable bands (`bwd_bf16_rep` of a BF16 `dw`,
`bwd_f32_rep` of an FP32 `dw`, and their long programs), whose grid, and so
whose chunks of the `dw` sum, the rows and the SM count fix: there `dw` is
the same bits for the same rows and SM count, and a device with another SM
count may give other bits.  An FP32 `dw` of more than 512 rows runs a
repeatable band on every architecture, but past 64 and up to 1500 rows per
SM on `sm_100a` and `sm_103a` and up to 2000 on `sm_107a` (since version
0.2.22; packed rows below 1536) the fused band (`bwd_f32_fused`); version
0.2.20 ran the static backward (`bwd_f32`, whose `dw` is the same bits
whatever the grid) past 64 and up to 128 rows per SM there.  In version 0.2.3
a call in an FP32 repeatable band changed bits from 0.2.2 (`dx`, `dz` and `dw`: they are now
the deterministic package's FP32 backward's bits in this tree), and its
`dw` is no longer the same bits whatever the grid, as it was in 0.2.2; in
the static band 0.2.3 runs 0.2.2's static program, with its bits (0.2.2 ran
it up to 256 rows per SM there).  Version 0.2.4 changes no bits: a call with
`compute_grad_weight=False` runs a program built without the weight
gradient, whose `dx` and `dz` are those of 0.2.3.  Version 0.2.5 changes no
bits: in the repeatable band (`sm_107a`) packed rows run a 128-thread build
of the strided program without the weight gradient (8-row blocks: twice the
CTAs of 16-row blocks at a small row count), other layouts the 0.2.4
256-thread one; this build and the fused band's strided program read packed
rows at their linear offsets, and a CTA of theirs with one block takes no
integer division before its loads.
Version 0.2.6 changes no kernel and no bits: it lowers the host time of a
call (each module's launch arguments and tvm-ffi function are looked up
once, the launch reads the handle of torch's current stream without making a
stream object, and a caller's workspace is checked and viewed once per
tensor); a launch still runs on torch's current stream of its tensors'
device, as in 0.2.5.
Version 0.2.7 changes nothing in this package and no bits: the deterministic
package's backward without the weight gradient runs its 128-thread strided
build on rows of any layout up to 32 rows per SM, and on packed rows up to
128 rows per SM a build of packed rows only (`sm_100a` and `sm_103a`), with
the same `dx` and `dz` bits.
Version 0.2.8 changes nothing in this package and no bits: on `sm_107a` the
deterministic package's backward without the weight gradient runs its
128-thread strided build on rows of any layout up to 96 rows per SM, and on
packed rows (and one token) up to 192 rows per SM a build of packed rows
only, with the same `dx` and `dz` bits.
Version 0.2.9 changes the `dx` and `dz` bits of some calls with
`compute_grad_weight=False` (no other call): on `sm_100a` and `sm_103a`
packed rows (and one token of head stride 128, which such a call passes as
packed rows) up to 128 rows per SM run this package's copy of the
deterministic package's build of packed rows only
(`bwd_bf16_rep_nodw_strided_packed_small`) in the place of the band's
program without the weight gradient, so their `dx` and `dz` are the
repeatable backward's bits; they were the bits of the call that computes a
BF16 `dw`, from which they now differ in their last bits in the one-cluster
bands and, on `sm_103a`, in the fused band.  Every other call, and every
call on `sm_107a`, runs the program and gives the bits of 0.2.8.
Version 0.2.10 changes nothing in this package and no bits: the
deterministic package's backward that computes the weight gradient runs, up
to 16 rows, a program of one CTA and, from 17 to 256 rows on a device of at
least 16 SMs that is not a MIG instance, a program of one cluster of 16
CTAs, neither of which uses a workspace, with the same `dx`, `dz` and `dw`
bits on a device of at least 4 SMs.
Version 0.2.11 changes nothing in this package and no bits: the
deterministic package's forward runs, on short inputs whose rows are
packed (contiguous `x` and `z`, or one token of head stride 128) up to a cut
of rows per SM (on SM107 not from 17 to 32 rows), a program of one row block
per CTA with no loop, with the same `y` bits.
Version 0.2.12 keeps the `y` bits of every call that 0.2.11 ran correctly:
on `sm_100a` and `sm_103a` the forward of packed rows (contiguous `x` and
`z`, or one token of head stride 128) up to 4 rows per SM on `sm_100a` and
12 on `sm_103a` runs a 32-lane build of the tiny forward (`fwd_l32_tiny`:
two lanes to each group of 8 elements, one 4-row block per 128-thread CTA)
with the tiny forward's sum of squares, so its `y` bits; the tiny forward
runs from there up to 36 rows per SM (past these cuts, with the rows in L2,
the 32-lane build's twice as many CTAs make it slower than the tiny
forward), and `sm_107a` runs the forward of 0.2.11.
A forward of `x` or `z` broadcast over more than one
token (token stride 0) runs the band of other layouts
(`STRIDED_FORWARD_BANDS`) where the band of packed rows runs a program that
reads packed rows at their linear offsets: 0.2.11 refused such a call in
the tiny forward's band (up to 36 rows per SM on `sm_100a` and `sm_103a` and
65 on `sm_107a`: the tiny forward takes contiguous `x` and `z` only, so a
`ValueError`), and on `sm_107a` past 280 rows per SM its pipelined forward
of packed rows read rows past the broadcast token.  At every other row
count such a call runs, as in 0.2.11, the program of packed rows, which
reads the token stride.
Version 0.2.14 changes no program and no bits, only a grid: the
deterministic package's forward and this package's pipelined forwards
(`fwd_pipe`, `fwd_pipe_packed`), which keep that forward's grid rule, launch
whole waves of CTAs from a cut of rows per SM of each architecture instead
of from 8192 rows per SM everywhere, one CTA per 16-row block below it.  On
rows the kernel reads as packed (`x` and `z` of head stride 128 and token
stride `H * 128`, the rows that get its L2 prefetches; the records'
`persistent_from_rows_per_sm`, now keyed by architecture) the cut is 5600
on `sm_103a` and, unchanged, 8192 on `sm_100a` and `sm_107a` (on B200 the
whole waves of packed rows were up to about 1 % slower per call with a cold
L2 from 6500 to 8000 rows per SM; `fwd_pipe` on `sm_100a`, whose bands of
packed rows ended at 6500 rows per SM until version 0.2.17, ran them one
CTA a block as in 0.2.13); on other rows of a program that reads any layout (strided,
broadcast over tokens or one token; a new
`persistent_from_rows_per_sm_strided`: the deterministic forward of rows of
any layout, and `fwd_pipe`), which run without the prefetches and gain from
whole waves from far fewer rows per SM, it is 500 on `sm_100a` and 400 on
`sm_103a` and `sm_107a`.  `y` is the same bits on either grid, and every
band is unchanged.
`cake_jit.launch_grid` of both packages takes the architecture (keyword
`arch`), which the records of those forwards need (without it, a
`ValueError`), and whether the kernel reads the rows as packed (keyword
`packed`, `cake_jit.forward_packed`); `run_module` computes the same grid
for the device's architecture and the call's own test, with the fewest host
operations.
Version 0.2.15 changes no bits.  The deterministic package's forward warms
in L2 the CTA's next block and the first block of the CTA a wave later, `x`
and `z` each by its own layout: packed rows as one byte range, rows of head
stride 128 and another token stride (a gate sliced from a projection, a
broadcast over tokens, one token) as one range a token, and rows of other
layouts (head-major) as one 256-byte range a row on `sm_103a` and `sm_107a`
and none on `sm_100a`; 0.2.14 warmed `x` and `z` only where both held packed
rows.  Its program names and grids are those of 0.2.14.  This package's
pipelined forwards (`fwd_pipe`, `fwd_pipe_packed`) keep the programs of
0.2.14, which warm `x` and `z` only where both hold packed rows.  Rows of other
layouts of a BF16 `dw` run the repeatable backward's long program
`bwd_bf16_rep_long` in its place from
`cake_jit.LONG_BACKWARD_STRIDED_ROWS_PER_SM` rows per SM (6145 on `sm_100a`
and `sm_103a`, 4097 on `sm_107a`), with the same bits; an FP32 `dw` and a
call with `compute_grad_weight=False` run the long programs on packed rows
only, as in 0.2.14.  `cake_jit.module_for_rows` of both packages and the
deterministic package's `cake_jit.backward_module` take
`compute_grad_weight` (default true).
Version 0.2.16 changes no bits.  On `sm_100a` and `sm_103a` the
deterministic package runs packed rows (`x` and `z` both contiguous
`[T, H, 128]`, fewer than 2^24 rows) outside its tiny forward's rows
(`cake_jit.FWD_TINY_ROWS_PER_SM`) on a second forward program
(`fwd_packed`), the forward of 0.2.14, which warms in L2 only rows packed in
both `x` and `z`, up to `cake_jit.FWD_PACKED_ROWS_PER_SM` rows per SM; its
`fwd` program, which warms each tensor by its own layout, runs the other rows
outside the tiny forward's.  This package's
programs, routes and grids are those of 0.2.15.
Version 0.2.17 changes bits only where it changes a program.  A BF16 `dw` of
up to 16 rows runs the solo backward `bwd_bf16_solo` (every architecture):
the repeatable backward built for one CTA, the deterministic package's solo
program under this package's name, so `dx`, `dz` and `dw` are the
repeatable backward's bits there (0.2.16 ran the short backward); a call with
`compute_grad_weight=False` keeps the programs and bits of 0.2.16.  On
`sm_100a` packed rows past 6500 rows per SM run the pipelined forward
`fwd_pipe` (0.2.16 ran the mid forward), whose `y` can differ in its last
bits (the programs associate a row's sum of squares differently).  On
`sm_107a` packed rows of 17 to 32 rows run the short forward `fwd_short`
(`cake_jit.FORWARD_TINY_GAP`; 0.2.16 ran the tiny forward), with the same
bits.  Four forward roles are new (six programs), builds of the pipelined
forwards that change no value (each gives the bits of `fwd_pipe` on
`sm_100a` and `sm_103a`, of `fwd_pipe_packed` on `sm_107a`):
`fwd_keep_pipe` and `fwd_keep_pipe_packed` load `x` and `z` with the L2's
default policy in place of `evict_first`, `fwd_layout_pipe` warms rows of any
layout in L2 by their layout (the deterministic package's per-layout prefetch
walk), and `fwd_layout_keep_pipe` does both (`fwd_keep_pipe` on `sm_100a`
only, `fwd_keep_pipe_packed` on `sm_107a` only, `fwd_layout_keep_pipe` on
`sm_100a` and `sm_107a` only).  Packed rows run
`fwd_keep_pipe` on `sm_100a` from 37 to 85 rows per SM (an `x` or `z`
broadcast over more than one token keeps `fwd_pipe`) and
`fwd_keep_pipe_packed` on `sm_107a` past 8192, where 0.2.16 ran `fwd_pipe`
and `fwd_pipe_packed`, the same bits.  Rows that are not packed are classed
(`cake_jit.forward_layout`): a gate of more than one head sliced from a wider
projection with packed `x` runs `cake_jit.PROJECTION_FORWARD_BANDS` and
head-major `x` and `z` on `sm_107a` `cake_jit.HEAD_MAJOR_FORWARD_BANDS`,
whose bands run `fwd_layout_pipe` and `fwd_layout_keep_pipe` (head-major rows
`fwd_layout_keep_pipe` only, up to 100 rows per SM) where 0.2.16 ran the
forwards of `cake_jit.STRIDED_FORWARD_BANDS`, so `y` can differ there in its
last bits; other layouts, such a gate of one head among them, keep the
programs of 0.2.16.
`cake_jit.module_for_rows` takes the class (keyword `layout`).  The
deterministic package is that of 0.2.16.
Version 0.2.18 changed no program, only forward tables on `sm_100a` and
`sm_103a` (the bands of packed rows, every `sm_107a` table and the backward's
were those of 0.2.17).  A gate of more than one head sliced from a wider
projection ran `fwd_layout_pipe` from 600 rows per SM on `sm_100a` and from
630 on `sm_103a` (`cake_jit.PROJECTION_FORWARD_BANDS`; 0.2.17 ran the
extra-long forward up to 650 and 699).  Rows that are whole tokens of wider
tensors were a class of their own (in 0.2.18 `cake_jit.SLICED_LAYOUT` at any
number of heads: head strides 128, both token strides at least `H * 128` and
one past it, and either packed `z` at any number of heads, such as `x` sliced
beside packed `z`, or packed `x` at one head, such as a gate of one head
sliced from a projection (gates of more than one head are
`cake_jit.PROJECTION_LAYOUT`, above), or both inputs past the row from
`cake_jit.SLICED_MIN_HEADS` (4) heads, such as `x` and `z` both sliced or
padded rows), whose table (in 0.2.18 `cake_jit.SLICED_FORWARD_BANDS`) ran
`fwd_layout_pipe` from 701 to 1500 rows per SM on `sm_100a` and `sm_103a`,
where 0.2.17 ran the plain forward; on `sm_107a` they ran
`cake_jit.STRIDED_FORWARD_BANDS` as in 0.2.17.  Rows of 1 to 3 heads with both
inputs past the row (`x` and `z` both sliced, padded rows) kept 0.2.17's
programs (measured slower at 1 and 2 heads: `x` and `z` both sliced of one
head, padded rows of one and of two).  Other layouts (`x` or `z`
broadcast over tokens or heads, a head stride other than 128, padded
head-major planes, a mixed layout) and head-major rows kept 0.2.17's programs
(the pipelined forward was measured slower on B200 and GB300 with `x`
broadcast over tokens beside `z` sliced from a projection and with padded
head-major planes, and on B200 with `x` broadcast over heads, head stride 144
and `x` head-major beside `z` sliced from a projection).  Where
`fwd_layout_pipe` runs in the place of 0.2.17's program,
`y` can differ from 0.2.17's in its last bits on a few elements (the programs
associate a row's sum of squares differently; where measured, by at most one
BF16 ulp for a gate sliced from a projection, and the same bits on whole-token
rows).  `dx`, `dz` and `dw` do not change.  The measurement behind the new
bands is under "Programs and routes".
Version 0.2.19 changed no program, only forward tables and the classes of
rows that are not packed (the bands of packed rows, of head-major rows, of
whole-token rows of one head, of `cake_jit.STRIDED_FORWARD_BANDS` and the
backward's were those of 0.2.18).
`cake_jit.forward_layout` gave whole-token rows of more than one head a class
of their own (`cake_jit.SLICED_HEADS_LAYOUT`; `cake_jit.SLICED_LAYOUT` keeps
the rows of one head) and four layouts of no class in 0.2.18 classes of their
own: `x` and `z` both sliced from wider tensors of 2 or 3 heads
(`cake_jit.SLICED_FEW_LAYOUT` in 0.2.19: both token strides at least twice
`H * 128`; padded rows of 2 or 3 heads keep no class), `x` of one head
broadcast over the heads beside packed `z` (`cake_jit.BCASTH_LAYOUT`),
head-major `x` beside `z` sliced from a wider tensor (`cake_jit.MIXED_LAYOUT`)
and `x` and `z` of one padded head stride with the heads of a token adjacent
(`cake_jit.PADH_LAYOUT`).  Each class runs its table of
`cake_jit.LAYOUT_FORWARD_BANDS` where it has one for the architecture, else
`cake_jit.STRIDED_FORWARD_BANDS`.  What moved, in rows per SM (every other
call ran the program of 0.2.18):

| architecture | class | 0.2.18 | 0.2.19 |
| --- | --- | --- | --- |
| `sm_100a` | whole-token rows of more heads (`SLICED_HEADS_LAYOUT`) | `xlong` up to 700, `layout_pipe` 701-1500, `fwd` past it | `xlong` up to 600, `layout_pipe` 601-2000, `fwd` past it |
| `sm_100a` | `x` broadcast over the heads (`BCASTH_LAYOUT`) | `fwd` past 700 | `fwd` 701-1249, `layout_pipe` 1250-1500, `fwd` past it |
| `sm_103a` | gate of more than one head sliced from a projection (`PROJECTION_LAYOUT`) | `xlong` up to 629, `layout_pipe` 630-2000 | `xlong` up to 624, `layout_pipe` 625-2000 |
| `sm_103a` | whole-token rows of more heads | `xlong` up to 700, `layout_pipe` 701-1500, `fwd` past it | `xlong` up to 649, `layout_pipe` 650-1750, `fwd` past it |
| `sm_103a` | `x` and `z` both sliced, 2 or 3 heads (`SLICED_FEW_LAYOUT`); `x` broadcast over the heads; padded heads (`PADH_LAYOUT`) | `fwd` past 700 | `layout_pipe` 701-1500, `fwd` past it |
| `sm_103a` | head-major `x` beside a sliced `z` (`MIXED_LAYOUT`) | `fwd` past 700 | `layout_pipe` 701-1250, `fwd` past it |
| `sm_107a` | whole-token rows of more heads | `fwd` past 480 | `fwd` 481-649, `layout_pipe` 650-1000, `fwd` past it |
| `sm_107a` | `x` broadcast over the heads | `fwd` past 480 | `fwd` 481-649, `layout_pipe` 650-1500, `fwd` past it |

Why: a first measurement against 0.2.18 on the same GPU (B200, GB300, and
VR200 on two nodes with drivers 620.70.06 and 620.43; CUDA Graph replays,
CUPTI, cold L2, two runs) moved a band only where at every measured point, in
both runs, the forward was faster than 0.2.18's, no op (the forward, the
backward and the checkpointed step of either weight gradient) was slower
beyond noise and the forward was no slower than the deterministic package's.
The release measurement against 0.2.18 on the same GPUs (more forms and head
counts; CUDA Graph replays, CUPTI, cold L2, four processes) then found an op
whose programs differ from 0.2.18's slower than 0.2.18's beyond noise at some
points of the moved bands, and 0.2.19 ran 0.2.18's programs there for every
form of the class: whole-token rows of one head with `z` and `dy` sliced from
a tensor four times the row width and packed `x` at 599.01, 600, 650 and 700
rows per SM on B200 and GB300, padded rows of 4 heads at 599.03 on B200, `x`
broadcast over 16 heads at 999.03 and 1000 on B200, and head-major `x` beside
a sliced `z` of 2 heads at 1500 on GB300 and at 649.01, 650 and 1000 on the
VR200 node with driver 620.70.06.  A second release measurement (the same
protocol, with every band as in 0.2.19 but `fwd_layout_pipe` above 619 rows per SM
for a gate of more than one head sliced from a projection on `sm_103a`) found
the checkpointed step of such a gate of 64 heads at 619.79 rows per SM on
GB300 1.0049 of 0.2.18's time with a BF16 `dw`, so that gate ran
`fwd_layout_pipe` above 624 rows per SM in 0.2.19; every form passed from
624.84 (64 heads) and 624.95 (16 and 48 heads) to 628.95 in both release
measurements.
The points, forms and times are under
"Programs and routes".  `y` bits: where `fwd_layout_pipe` runs in the place
of the plain forward on `sm_100a` and `sm_103a`, `y` was the same bits where
compared; in the place of the extra-long forward `y` can differ in the last
bits of a few elements (the programs associate a row's sum of squares
differently); on `sm_107a`, where `fwd_layout_pipe` runs in the place of the
plain forward, `y` differed from the plain forward's bits in every compared
case, its accuracy against a float64 reference passed, and `dx`, `dz` and
`dw` were the same bits.  `dx`, `dz` and `dw` did not change (no backward
changed).
Version 0.2.20 changed no program, only host tables, one class of rows that
are not packed and two rules of the backward's plan (the forward bands of
packed rows, of head-major rows, of whole-token rows of one head and of
`cake_jit.STRIDED_FORWARD_BANDS`, and the bands of an FP32 `dw`, were those
of 0.2.19).  A BF16 `dw` ran the fused backward `bwd_bf16_fused` up to 6000
rows per SM on `sm_100a` and `sm_103a` (0.2.19: up to 1000) and up to 2000
on `sm_107a` (`cake_jit.SM107A_BF16_FUSED_LAST`; 0.2.19: up to 256), where
0.2.19 ran the repeatable backward `bwd_bf16_rep`.  On packed rows from the
repeatable backward's long cut (`cake_jit.LONG_BACKWARD_ROWS_PER_SM`: 2560
rows per SM on `sm_100a` and `sm_103a`, 1536 on `sm_107a`) the fused band
ran the repeatable backward's long program `bwd_bf16_rep_long`, as 0.2.19
did there (`cake_jit.PACKED_LONG_BANDS`).  A call with
`compute_grad_weight=False` followed 0.2.20's band through
`cake_jit.nodw_module` (whose own cuts were 0.2.19's), but on `sm_107a` took
the fused band only up to 256
rows per SM and the repeatable band past it (`cake_jit.NODW_BAND_LAST`), as
0.2.19: the fused backward's programs without the weight gradient where such
a call takes the fused band, the long program without it on those packed
rows.  `cake_jit.forward_layout` gave `x` and `z` both sliced from
wider tensors of 3 heads a class of their own (`cake_jit.SLICED_FEW3_LAYOUT`,
whose table is `cake_jit.SLICED_FEW3_FORWARD_BANDS`;
`cake_jit.SLICED_FEW_LAYOUT` kept 2 heads, and padded rows of 2 or 3 heads
kept no class).  What moved, in rows per SM (every other call ran the
program of 0.2.19; packed rows from the long cut run `rep_long` in both):

| architecture | class or weight gradient | 0.2.19 | 0.2.20 |
| --- | --- | --- | --- |
| `sm_100a` | BF16 `dw` (`BACKWARD_BANDS`) | `fused` past 512 rows up to 1000, `rep` past it | `fused` past 512 rows up to 6000 (packed rows: below 2560), `rep` past it |
| `sm_103a` | BF16 `dw` | `fused` past 256 rows up to 1000, `rep` past it | `fused` past 256 rows up to 6000 (packed rows: below 2560), `rep` past it |
| `sm_107a` | BF16 `dw` (not a call without it: `NODW_BAND_LAST`, `fused` 65-256 in both) | `rep` up to 64, `fused` 65-256, `rep` past it | `rep` up to 64, `fused` 65-2000 (packed rows: below 1536), `rep` past it |
| `sm_100a` | `x` and `z` both sliced, 3 heads (`SLICED_FEW3_LAYOUT`) | `fwd` past 700 (other layouts) | `layout_pipe` 701-1500, `fwd` past it |
| `sm_100a` | `x` broadcast over the heads (`BCASTH_LAYOUT`) | `fwd` 701-1249, `layout_pipe` 1250-1500, `fwd` past it | `fwd` 701-1199, `layout_pipe` 1200-1600, `fwd` past it |
| `sm_103a` | gate of more than one head sliced from a projection (`PROJECTION_LAYOUT`) | `xlong` up to 624, `layout_pipe` 625-2000 | `xlong` up to 623, `layout_pipe` 624-2000 |
| `sm_103a` | whole-token rows of more heads (`SLICED_HEADS_LAYOUT`) | `xlong` up to 649, `layout_pipe` 650-1750, `fwd` past it | `xlong` up to 630, `layout_pipe` 631-1850, `fwd` past it |
| `sm_103a` | `x` and `z` both sliced, 2 heads (`SLICED_FEW_LAYOUT`); padded heads (`PADH_LAYOUT`) | `xlong` up to 700, `layout_pipe` 701-1500 | `xlong` up to 639, `layout_pipe` 640-1500 |
| `sm_103a` | `x` and `z` both sliced, 3 heads | `xlong` up to 700, `layout_pipe` 701-1500, `fwd` past it | `xlong` up to 639, `layout_pipe` 640-1600, `fwd` past it |
| `sm_103a` | `x` broadcast over the heads | `layout_pipe` 701-1500, `fwd` past it | `layout_pipe` 701-1750, `fwd` past it |
| `sm_103a` | head-major `x` beside a sliced `z` (`MIXED_LAYOUT`) | `xlong` up to 700, `layout_pipe` 701-1250, `fwd` past it | `xlong` up to 680, `layout_pipe` 681-1400, `fwd` past it |
| `sm_107a` | whole-token rows of more heads | `fwd` 481-649, `layout_pipe` 650-1000, `fwd` past it | `layout_pipe` 481-1001, `fwd` past it |
| `sm_107a` | `x` broadcast over the heads | `fwd` 481-649, `layout_pipe` 650-1500, `fwd` past it | `layout_pipe` 481-2000, `fwd` past it |

Why: a measurement against 0.2.19 on the same GPU (B200, GB300 and VR200;
CUDA Graph replays, CUPTI, cold L2, two runs on each GPU) moved a band only
over points where, in both runs, the changed op (the forward, or the
backward for the fused band) was faster than 0.2.19's beyond noise and no
op whose programs differ from 0.2.19's (the forward, the backward and the
checkpointed step of either weight gradient) was slower than 0.2.19's beyond
noise.  It measured the forward bands and the fused backward apart, each
beside 0.2.19's programs of the other part, and it timed no call without the
weight gradient: the checkpointed step at rows where both a forward band and
the fused band moved, and the backward without the weight gradient, were
timed by the release measurement (below).  A forward band also kept a point
where every op passed so but the
forward of one form stayed slower than the deterministic package's in a run.
These rows are partial: their forward is faster than 0.2.19's but not yet as
fast as the deterministic package's (`x` and `z` both sliced of 4 heads at
1750.03 rows per SM on GB300, padded rows of 4 heads at 600 on VR200).  The
fused backward was faster than 0.2.19's
programs at every measured point of its new range (15 layouts of rows that
are not packed and packed rows, 1 to 48 heads): on rows that are not packed
to 6000 rows per SM on B200 and GB300 and to 2000 on VR200 (no point past
6000 rows per SM, 2000 on VR200, compared the fused backward), and on packed
rows to 2000 on B200 and GB300 and to 1500 on VR200.  On packed rows from the
long cut the fused backward was slower than the long program at the cut on
B200 and GB300 (and faster at no point measured past it) and no faster at the
cut on VR200 (though at 2000 rows per SM it took 0.9755 to 0.9805 of 0.2.19's
time there), so those rows kept the long program on every architecture.  The
points, forms and times are under "Programs and routes".
Release measurements against 0.2.19 on the same GPUs (CUDA Graph replays,
CUPTI, cold L2; two runs on each GPU with different seeds and memory
offsets, a point kept only where both runs passed; the forward, the backward
and the checkpointed step of either weight gradient and the backward without
the weight gradient), run at earlier commits of 0.2.20 with wider
bands, then shrank four bands where an op whose programs differ from
0.2.19's was slower than 0.2.19's beyond noise (their points are under
"Programs and routes" too): `fwd_layout_pipe` of whole-token rows of more
heads on `sm_100a` ended at 2000 rows per SM, not 2001; on `sm_103a` the
extra-long forward ran those rows up to 630 rows per SM, not 619 or 620,
and head-major `x` beside a sliced `z` up to 680, not 639; and on `sm_107a`
a call without the weight gradient took the fused band only up to 256 rows
per SM, not 2000.  The last release measurement on each GPU (the same
protocol; on GB300 at 0.2.20's host routes and programs, on B200 and
VR200 at an earlier commit of 0.2.20 whose host routes and programs on
those GPUs were 0.2.20's) found no op whose programs differ from
0.2.19's slower than 0.2.19's beyond noise in either run.
Bits: no program changed, so every call that ran the program of 0.2.19
kept 0.2.19's bits.  Where `fwd_layout_pipe` ran in the place of the
plain or the extra-long forward, `y` can differ from 0.2.19's in its last
bits (0.2.19's note above gives what was found where those programs met
before).
The release record of the bits (0.2.20, at its own host routes and
programs, and 0.2.19, each run twice on the same inputs on B200, GB300 and
VR200) compared `y` with 0.2.19's at points of the moved forward bands: on
`sm_100a`, where `fwd_layout_pipe` runs in the place of the plain forward,
`y` was 0.2.19's bits in all 16 compared cases; on `sm_103a` it was 0.2.19's
bits in all 34 where `fwd_layout_pipe` runs in the place of the plain
forward and differed in 42 of 44 where it runs in the place of the
extra-long forward; on `sm_107a`, in the place of the plain forward, it
differed in 52 of 53.  Its accuracy against the float64 reference passed
(the bound under "Accuracy", below) in every case of these bands where the
forward changed: 16 on `sm_100a`, 78 on `sm_103a` and 53 on `sm_107a`.
Where the fused backward ran in the place of the
repeatable backward, `dw` was no longer the deterministic package's bits: its
last bits may vary from run to run (the fused backward's FP32 replicas), and
under `torch.use_deterministic_algorithms(True)` such a call raises PyTorch's
alert (below).  `dx` and `dz` there are the fused backward's bits, the same
at any grid: on `sm_100a` the repeatable backward's bits (as below); on
`sm_103a` a row's sums run on other FMA chains, so their last bits can differ
from the repeatable backward's; on `sm_107a` the release record below gives
them.  A call with
`compute_grad_weight=False` gives the fused backward's `dx` and `dz` where it
takes the fused band (on `sm_107a` up to 256 rows per SM; past it the
repeatable backward's; on `sm_100a`, since version 0.2.22, the repeatable
backward's where the repeatable band's strided program runs in the fused
band, `cake_jit.NODW_REP_STRIDED_ROWS_PER_SM`).
Where the fused backward runs in the place of 0.2.19's repeatable backward
and the forward is 0.2.19's, the release record found `dx` and `dz` 0.2.19's
bits on `sm_100a` in all 98 compared cases with a BF16 `dw` and in all 16
without the weight gradient; on `sm_103a` `dx` differed from 0.2.19's in all
157 compared cases with a BF16 `dw` and `dz` in 125 of 157, and without the
weight gradient `dx` in all 16 and `dz` in 11 of 16; on `sm_107a` `dx`
differed in all 139 and `dz` in 109 of 139, while a call without the weight
gradient, which runs 0.2.19's programs there, gave 0.2.19's `dx` and `dz` in
all 18 compared cases.  The fused band's `dw` was the same bits in the two
runs of 0.2.20 in 140 of 150 compared cases on `sm_100a`, 282 of 297
on `sm_103a` and 180 of 192 on `sm_107a`, and every output of a call in the
fused band (`y`, `dx`, `dz` and `dw`) passed its accuracy against the
float64 reference in every case: 52 on `sm_100a`, 52 on `sm_103a` and 54 on
`sm_107a`.
Version 0.2.21 adds seven programs and changes host tables of every
architecture (the backward tables of `sm_107a`, the bands of a BF16 `dw` and
those of a call with `compute_grad_weight=False` are 0.2.20's, and the
deterministic package is that of 0.2.20).  An FP32 `dw` runs a fused backward of its own,
`bwd_f32_fused` (`sm_100a`, `sm_103a`: the build of `bwd_bf16_fused` with
`"out": "f32"`), past 64 and up to 1500 rows per SM
(`cake_jit.F32_REP_LAST`, `cake_jit.F32_FUSED_LAST`), where 0.2.20 ran the
static backward `bwd_f32` up to 128 rows per SM (`cake_jit.F32_STATIC_LAST`)
and the repeatable backward `bwd_f32_rep` past it; `bwd_f32` stays routed,
and no band runs it.  The forward routes rows by a refined class
(`cake_jit.forward_class`): packed rows are `packed_cont`, or `packed_bcast`
where `x` or `z` is broadcast over more than one token; other rows take the
class of `cake_jit.forward_layout` refined by heads (`_hi` from
`cake_jit.REFINE_MIN_HEADS`, 16, heads), by the width of a projection (`_w4`
where `z`'s token stride is `cake_jit.REFINE_W4_ROWS`, 3, rows or more) and
by form (`xs`: `x` sliced beside packed `z`; `pad`: padded rows; `both`: `x`
and `z` both sliced), and rows of no class are `strided_btok` (`x` or `z`
broadcast over tokens), `strided_hi` or `strided_lo`.  A class runs its own
table (`cake_jit.PACKED_LAYOUT_FORWARD_BANDS`,
`cake_jit.LAYOUT_FORWARD_BANDS`) where it has the architecture, else its
parent's (`cake_jit.LAYOUT_PARENT`; packed rows `cake_jit.FORWARD_BANDS`,
rows of no class `cake_jit.STRIDED_FORWARD_BANDS`).  The new forward
programs (`sm_100a`, `sm_103a`): `fwd_layout_xef_pipe`, the build of
`fwd_layout_pipe` with `z` loaded with the L2's default policy
(`"z_evict_normal": 1`; `x` keeps `evict_first`); `fwd_layout_znp2_pipe`,
the build of `fwd_layout_pipe` with `z` at the L2's `evict_normal` policy in
the row blocks that start in the first half of the rows and at
`evict_first` in the others (`"z_normal_prefix": 2`); and two builds of the
deterministic package's forward under this package's names with that
package's gate (`"split_gate": 0`), `fwd_flush_pipe` of packed rows
(`fwd_pipe`'s record and grid rule) and `fwd_layout_flush_pipe` of rows of
any layout (`sm_103a`; `fwd_layout_pipe`'s record and grid rule).  On
`sm_107a` two more builds of the deterministic package's forward with its
gate: its `sm_107a` program of rows of any layout for `fwd_layout_flush_pipe`
(`{"rsqrt_ftz": 1, "sum_pairs": 1, "w_late": 1}`; `fwd_layout_pipe`'s
`sm_107a` record and grid rule) and its `sm_107a` program of packed rows for
the new role `fwd_flush_pipe_packed` (`{"packed_rows": 1, "rsqrt_ftz": 1,
"store_width": 256, "sum_pairs": 1, "w_late": 1}`; `fwd_pipe_packed`'s
record and grid rule, packed rows only).  The `sm_107a` forward tables move
bands to these two, to `fwd_layout_pipe` and to `fwd_layout_keep_pipe`, and
give `SLICED_FEW_FORWARD_BANDS`, `SLICED_FEW3_FORWARD_BANDS`,
`MIXED_FORWARD_BANDS` and seven refined classes (`packed_cont`, `mixed_hi`,
and `sliced_heads_xs_lo`, `_xs_hi`, `_pad_lo`, `_pad_hi` and `_both_hi`) an
`sm_107a` entry; `mixed_lo` and `sliced_heads_both_lo` run their parent's
table there.
What moved, in rows per SM (every other call runs the program of 0.2.20;
an FP32 `dw` of more than 512 rows only):

| architecture | class or weight gradient | rows per SM | 0.2.20 | 0.2.21 |
| --- | --- | --- | --- | --- |
| `sm_100a` | FP32 `dw` (`BACKWARD_BANDS`) | (64, 128] | `bwd_f32` | `bwd_f32_fused` |
| `sm_100a` | FP32 `dw` | (128, 1500] | `bwd_f32_rep` | `bwd_f32_fused` |
| `sm_103a` | FP32 `dw` | (64, 128] | `bwd_f32` | `bwd_f32_fused` |
| `sm_103a` | FP32 `dw` | (128, 1500] | `bwd_f32_rep` | `bwd_f32_fused` |
| `sm_100a` | `packed_cont` | (520, 700] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_cont` | (775, 2125] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_cont` | (2375, 3500] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_bcast` | (520, 700] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_bcast` | (775, 2125] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_bcast` | (2375, 3500] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `projection_w2_lo` | (579, 599] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `projection_w2_lo` | (2000, 2375] | `fwd_layout_keep_pipe` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `projection_w2_lo` | (2530, 3000] | `fwd_layout_keep_pipe` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `projection_w2_hi` | (550, 565] | `fwd_xlong` | `fwd_layout_xef_pipe` |
| `sm_100a` | `projection_w2_hi` | (579, 599] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `projection_w2_hi` | (2000, 2375] | `fwd_layout_keep_pipe` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `projection_w2_hi` | (2780, 3000] | `fwd_layout_keep_pipe` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `projection_w4_lo` | (579, 599] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `projection_w4_hi` | (579, 599] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `projection_w4_hi` | (2000, 2375] | `fwd_layout_keep_pipe` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `projection_w4_hi` | (2530, 3000] | `fwd_layout_keep_pipe` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `sliced_w4` | (675, 700] | `fwd_xlong` | `fwd_layout_xef_pipe` |
| `sm_100a` | `sliced_rest` | (599, 675] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_rest` | (675, 700] | `fwd_xlong` | `fwd_layout_xef_pipe` |
| `sm_100a` | `sliced_heads_xs_lo` | (594, 600] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_xs_lo` | (2000, 2375] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `sliced_heads_xs_hi` | (594, 600] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_xs_hi` | (2000, 2051] | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_xs_hi` | (2051, 2375] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `sliced_heads_xs_hi` | (2530, 3499] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `sliced_heads_pad_lo` | (594, 600] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_pad_lo` | (2000, 2001] | `fwd` | `fwd_layout_xef_pipe` |
| `sm_100a` | `sliced_heads_pad_lo` | (2001, 2530] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `sliced_heads_pad_hi` | (594, 600] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_pad_hi` | (2000, 2051] | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_pad_hi` | (2051, 3500] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `sliced_heads_both_lo` | (594, 600] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_both_lo` | (2000, 2530] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `sliced_heads_both_hi` | (594, 600] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_both_hi` | (2000, 2050] | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_heads_both_hi` | (2051, 3999] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_100a` | `bcasth_lo` | (1050, 1199] | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `bcasth_hi` | (1050, 1199] | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `bcasth_hi` | (1600, 2075] | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `bcasth_hi` | (2200, 3400] | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `bcasth_hi` | past 3900 | `fwd` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_few3` | (699, 700] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | `sliced_few3` | (1500, 1501] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `packed_cont` | (2560, 2780] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_103a` | `projection_w2_lo` | (605, 615] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w2_lo` | (615, 623] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `projection_w2_lo` | (623, 624] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w2_lo` | (627, 2000] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w2_lo` | (2000, 2250] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `projection_w2_lo` | (2780, 3500] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `projection_w2_hi` | (605, 615] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w2_hi` | (615, 623] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `projection_w2_hi` | (623, 624] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w2_hi` | (627, 2000] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w2_hi` | (2000, 2125] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `projection_w2_hi` | (2780, 3000] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `projection_w4_lo` | (605, 615] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w4_lo` | (615, 623] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `projection_w4_lo` | (623, 624] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w4_lo` | (627, 2000] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w4_hi` | (599, 604] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `projection_w4_hi` | (606, 615] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w4_hi` | (615, 623] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `projection_w4_hi` | (623, 624] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w4_hi` | (627, 2000] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `projection_w4_hi` | (2000, 2001] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_rest` | (590, 619] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_rest` | (619, 675] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_rest` | (675, 700] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_rest` | (1500, 1781] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_xs_lo` | (591, 620] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_xs_lo` | (620, 623] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_xs_lo` | (623, 630] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_xs_lo` | (630, 900] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_xs_lo` | (1170, 1850] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_xs_lo` | (1850, 1925] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_xs_lo` | (1925, 2309] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_xs_hi` | (599, 620] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_xs_hi` | (620, 623] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_xs_hi` | (623, 630] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_xs_hi` | (630, 900] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_xs_hi` | (1170, 1850] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_xs_hi` | (1850, 1925] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_xs_hi` | (1925, 2125] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_pad_lo` | (616, 619] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_pad_lo` | (619, 623] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_pad_lo` | (623, 630] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_pad_lo` | (630, 900] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_pad_lo` | (1170, 1850] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_pad_lo` | (1850, 1925] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_pad_lo` | (1925, 2125] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (620, 623] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (623, 630] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (630, 900] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (1170, 1850] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (1850, 1851] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (1925, 2125] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (2530, 2560] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | (2999, 3462] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_pad_hi` | past 6000 | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_both_lo` | (590, 620] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_both_lo` | (620, 623] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_both_lo` | (623, 630] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_both_lo` | (630, 900] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_both_lo` | (1170, 1850] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_both_lo` | (1850, 1925] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_both_lo` | (1925, 2309] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (605, 619] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (619, 623] | `fwd_xlong` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (623, 630] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (630, 900] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (1170, 1850] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (1850, 1851] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (1925, 2125] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | (2780, 3462] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `sliced_heads_both_hi` | past 5500 | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `bcasth_lo` | (700, 1487] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `bcasth_lo` | past 1750 | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `bcasth_hi` | (700, 1487] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `bcasth_hi` | past 1750 | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `mixed_lo` | (619, 680] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `mixed_lo` | (681, 699] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `mixed_lo` | (700, 1000] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `mixed_lo` | (1400, 1425] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `mixed_hi` | (619, 680] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `mixed_hi` | (680, 1001] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `mixed_hi` | (1100, 1220] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `mixed_hi` | (1400, 1425] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `mixed_hi` | (1475, 1737] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `mixed_hi` | (1987, 2000] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `mixed_hi` | (5500, 6000] | `fwd` | `fwd_layout_znp2_pipe` |
| `sm_103a` | `mixed_hi` | past 6000 | `fwd` | `fwd_layout_xef_pipe` |
| `sm_103a` | `strided_hi` | (950, 1100] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `head_major` | (725, 1100] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `padh` | (619, 639] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `padh` | (1500, 1501] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_few` | (590, 639] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_few` | (639, 1500] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_103a` | `sliced_few` | (1500, 1750] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_few3` | (638, 639] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_few3` | (1600, 1675] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `packed_cont` | (280, 825] | `fwd_pipe_packed` | `fwd_flush_pipe_packed` |
| `sm_107a` | `packed_cont` | (950, 1536] | `fwd_pipe_packed` | `fwd_flush_pipe_packed` |
| `sm_107a` | `packed_cont` | (1643, 1875] | `fwd_pipe_packed` | `fwd_flush_pipe_packed` |
| `sm_107a` | `packed_cont` | (2000, 8192] | `fwd_pipe_packed` | `fwd_flush_pipe_packed` |
| `sm_107a` | `sliced_heads_xs_lo` | (409, 410] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_lo` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_xs_lo` | (480, 481] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_107a` | `sliced_heads_xs_lo` | (1001, 1113] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_xs_lo` | (1313, 1500] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_lo` | (1519, 1643] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (255, 267] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (409, 410] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (480, 500] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (1001, 1113] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (1313, 1500] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | past 1519 | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_pad_lo` | (409, 410] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_pad_lo` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_pad_lo` | (480, 500] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_107a` | `sliced_heads_pad_lo` | (1001, 1113] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_pad_lo` | (1313, 1500] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_pad_lo` | (1519, 1643] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (255, 257] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (409, 410] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (480, 500] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (1001, 1113] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (1313, 1500] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | past 1519 | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_both_lo` | (409, 410] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_both_lo` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_both_lo` | (480, 500] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_107a` | `sliced_heads_both_lo` | (1001, 1100] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_both_lo` | (1642, 1643] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (256, 257] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (409, 410] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (480, 500] | `fwd_layout_pipe` | `fwd_layout_flush_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (1001, 1113] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (1313, 1500] | `fwd` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | past 1519 | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `bcasth_lo` | (255, 256] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `bcasth_lo` | (479, 480] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `bcasth_lo` | past 2000 | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `bcasth_hi` | (255, 256] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `bcasth_hi` | (479, 480] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `bcasth_hi` | past 2000 | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `mixed_lo` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `mixed_lo` | (480, 565] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `mixed_hi` | (409, 410] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `mixed_hi` | (410, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `mixed_hi` | (480, 565] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `mixed_hi` | (565, 660] | `fwd` | `fwd_layout_flush_pipe` |
| `sm_107a` | `mixed_hi` | (950, 1050] | `fwd` | `fwd_layout_flush_pipe` |
| `sm_107a` | `sliced_few` | (479, 480] | `fwd_mid` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_few` | (480, 565] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_few3` | (999, 1050] | `fwd` | `fwd_layout_keep_pipe` |

Why: a measurement against 0.2.19 on the same GPU (B200 and GB300, two runs)
passed the fused backward of an FP32 `dw` at every point it measured in its
band (the comment of `cake_jit.BACKWARD_BANDS`); every moved forward band
was chosen by a measurement against 0.2.20 on the same GPU (B200, GB300, and
for `sm_107a` VR200 with driver 620.70.06; two runs) where no op whose
programs differ from 0.2.20's was slower than 0.2.20's beyond noise, closing
calls where 0.2.20 was slower than the deterministic package (the comments
of the forward tables of `cake_jit`).  The release measurement of 0.2.21
against 0.2.20 on B200 and GB300 (the same protocol, two runs) then put
0.2.20's program back in the rows per SM where
such an op (the forward, or the checkpointed step with either weight
gradient) was slower than 0.2.20's beyond noise in both runs, and a second
release measurement, which also measured the rows per SM next to those, put
it back in more rows per SM the same way, each range reaching the next
measured rows per SM that keep the band (the rows per SM between were not
measured), or taking the whole band where no measured rows per SM keep it
(`sliced_heads_pad_hi` on `sm_103a` in (616, 618]); a third release
measurement, which also measured the rows per SM next to the second's
ranges, put it back the same way in two more whole bands, where no measured
rows per SM keep them (`bcasth_lo` on `sm_100a` in (999, 1000] and
`projection_w2_hi` on `sm_103a` in (5999, 6000]); the release measurement of
0.2.21 against 0.2.20 on VR200 (the same protocol, two runs) and a second
one, which also measured the rows per SM next to the first one's ranges, put
it back the same way on `sm_107a` in 17 ranges of 11 tables (`bcasth_hi` and
`bcasth_lo` in (375, 479], `mixed_lo` in (375, 410], `mixed_hi` in (375,
409], `sliced_few3` in (950, 999], `sliced_few` in (375, 479],
`sliced_heads_both_hi` in (257, 278] and (375, 409], `sliced_heads_both_lo`
in (375, 409], (1100, 1113] and (1519, 1642], `sliced_heads_pad_hi` in (257,
278] and (375, 409], `sliced_heads_pad_lo` in (375, 409],
`sliced_heads_xs_hi` in (267, 278] and (375, 409] and `sliced_heads_xs_lo`
in (375, 409] and (481, 500]); in all, on `sm_100a` 6 ranges of 4 tables, on
`sm_103a` 22 ranges of 14 tables, on `sm_107a` 17 ranges of 11 tables (the
table above gives the bands after it; the comment of each `cake_jit` table
that runs those rows names them and the ops).  A band keeps its program
where such an op was slower in one run only.
Bits: where `bwd_f32_fused` runs, the FP32 `dw` no longer repeats bit for
bit: its last bits may vary from run to run (the fused backward's FP32
replicas), and under `torch.use_deterministic_algorithms(True)` such a call
raises PyTorch's alert (below); `dx` and `dz` there are the fused backward's
bits, which can differ in their last bits from 0.2.20's.  Where
`fwd_layout_xef_pipe`, `fwd_layout_znp2_pipe` or `fwd_layout_pipe` runs in
the place of another program, `y` is the bits of `fwd_pipe` (the builds
change no value; on `sm_107a` `fwd_layout_pipe` and `fwd_layout_keep_pipe`
give the bits of `fwd_pipe_packed`), which can differ in their last bits
from those of the program 0.2.20 ran.  Where `fwd_flush_pipe`,
`fwd_flush_pipe_packed` or `fwd_layout_flush_pipe` runs,
`y` is the deterministic package's forward bits: its gate is -0 where `z` is
about -87.34 or below, so `y` is +-0 there (0.2.20's gate is a nonzero
sigmoid down to about -88.72), and elsewhere `y` can differ in its last bits
from 0.2.20's.  Every other call keeps 0.2.20's bits.
Version 0.2.22 adds no program; it ships three programs on one more
architecture each and changes host tables.  An FP32 `dw` on `sm_107a` runs
the fused backward `bwd_f32_fused` (the build of `sm_100a` and `sm_103a`,
now also built for `sm_107a`) past 64 and up to 2000 rows per SM
(`cake_jit.F32_REP_LAST`, `cake_jit.SM107A_F32_FUSED_LAST`), where 0.2.21
ran the repeatable backward `bwd_f32_rep`; packed rows from 1536 rows per
SM keep running the FP32 repeatable backward's long program
(`bwd_f32_rep_long`, `cake_jit.PACKED_LONG_BANDS`, as the repeatable band
did there).  On `sm_100a` a call with `compute_grad_weight=False` in the
fused band past its strided cut (512 rows per SM) and up to 560 rows per SM
(`cake_jit.NODW_REP_STRIDED_ROWS_PER_SM`) runs the repeatable band's strided
program without the weight gradient, `bwd_bf16_rep_nodw_strided` (on packed
rows its packed build, `bwd_bf16_rep_nodw_strided_packed`; both now also
built for `sm_100a`), where 0.2.21 ran the fused band's claimed program
`bwd_bf16_fused_nodw`, but a call whose `x` or `z` is one token broadcast
over the tokens keeps 0.2.21's program below 16 heads
(`cake_jit.NODW_REP_BROADCAST_MIN_HEADS`); `sm_103a` keeps 0.2.21's rule.
The forward tables move bands to the deterministic package's forward
builds with its gate (`fwd_flush_pipe` on `sm_100a` packed rows,
`fwd_flush_pipe_packed` on `sm_107a` packed rows of contiguous tokens), to
`fwd_layout_pipe`, to `fwd_layout_keep_pipe` and to `fwd`.
What moved, in rows per SM (every other call runs the program of 0.2.21):

| architecture | class or weight gradient | rows per SM | 0.2.21 | 0.2.22 |
| --- | --- | --- | --- | --- |
| `sm_100a` | `packed_cont` | (700, 775] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_cont` | (2125, 2375] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_bcast` | (700, 775] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `packed_bcast` | (2125, 2375] | `fwd_pipe` | `fwd_flush_pipe` |
| `sm_100a` | `sliced_w4` | (578, 675] | `fwd_xlong` | `fwd` |
| `sm_100a` | `sliced_few3` | (576, 699] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_100a` | no `dw` (`compute_grad_weight=False`), fused band | (512, 560] | `bwd_bf16_fused_nodw` | `bwd_bf16_rep_nodw_strided` (packed rows: `bwd_bf16_rep_nodw_strided_packed`) |
| `sm_103a` | `padh` | (1501, 1625] | `fwd` | `fwd_layout_pipe` |
| `sm_103a` | `sliced_few3` | (601, 638] | `fwd_xlong` | `fwd_layout_pipe` |
| `sm_107a` | FP32 `dw` (`BACKWARD_BANDS`) | (64, 2000] | `bwd_f32_rep` | `bwd_f32_fused` (packed rows: below 1536) |
| `sm_107a` | `packed_cont` | (825, 950] | `fwd_pipe_packed` | `fwd_flush_pipe_packed` |
| `sm_107a` | `packed_cont` | (1536, 1643] | `fwd_pipe_packed` | `fwd_flush_pipe_packed` |
| `sm_107a` | `packed_cont` | (1875, 2000] | `fwd_pipe_packed` | `fwd_flush_pipe_packed` |
| `sm_107a` | `sliced_heads_xs_hi` | (267, 272] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (391, 409] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (1113, 1313] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_xs_hi` | (1500, 1519] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (257, 267] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_pad_hi` | (391, 409] | `fwd_mid` | `fwd_layout_keep_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (1113, 1313] | `fwd` | `fwd_layout_pipe` |
| `sm_107a` | `sliced_heads_both_hi` | (1500, 1519] | `fwd` | `fwd_layout_pipe` |

Why: each change was chosen by a screening measurement against 0.2.21 on
the same GPU (B200 for `sm_100a`, GB300 for `sm_103a`, VR200 for `sm_107a`;
one GPU in each of two runs, on two nodes) in which no op whose programs
differ from 0.2.21's was slower than 0.2.21's beyond noise in both runs:
the FP32 fused band of `sm_107a` was faster than 0.2.21's repeatable
backward in its rows (the backward 0.766 to 0.944 of 0.2.21's time, the
checkpointed step 0.854 to 0.972; the comment of
`cake_jit.SM107A_F32_FUSED_LAST`), the no-weight-gradient step of `sm_100a`
up to 560 rows per SM (the comment of
`cake_jit.NODW_REP_STRIDED_ROWS_PER_SM`), and each moved forward band of
the table above.  On GB300 the no-weight-gradient step measured slower at
504 and 560 rows per SM, so `sm_103a` keeps its program.
Bits: where `bwd_f32_fused` runs on `sm_107a` the FP32 `dw` no longer repeats
bit for bit: its last bits may vary from run to run (the fused backward's
FP32 replicas), and under `torch.use_deterministic_algorithms(True)` such a
call raises PyTorch's alert (below); `dx` and `dz` there are the fused
backward's bits, which can differ in their last bits from 0.2.21's.  Where
`bwd_bf16_rep_nodw_strided` or `bwd_bf16_rep_nodw_strided_packed` runs on
`sm_100a`, `dx` and `dz` are the repeatable backward's bits, which can differ
in their last bits from 0.2.21's.  Where `fwd_flush_pipe` or
`fwd_flush_pipe_packed` now runs, `y` is the deterministic package's forward
bits: its gate is -0 where `z` is about -87.34 or below, so `y` is +-0 there
(0.2.21's `fwd_pipe` and `fwd_pipe_packed` give a nonzero sigmoid down to
about -88.72), and elsewhere `y` can differ in its last bits from 0.2.21's;
with this version those programs run all packed rows past 520 up to 3500
rows per SM on `sm_100a` and all packed rows of contiguous tokens past 280
up to 8192 rows per SM on `sm_107a` (and, as in 0.2.21, packed rows of
contiguous tokens past 2560 up to 2780 rows per SM on `sm_103a`, and
`fwd_layout_flush_pipe` in the rows its tables give it).  Where
`fwd_layout_pipe` or `fwd_layout_keep_pipe` runs in the place of another
program, `y` is the bits of `fwd_pipe` (on `sm_107a` of `fwd_pipe_packed`),
and where `fwd` runs in the place of `fwd_xlong` (`sm_100a`), `y` is the
plain forward's bits (two 8-term chains, where `fwd_xlong` on `sm_100a`
runs 16-term chains); each can differ in its last bits from those of the
program 0.2.21 ran.  Every other call keeps 0.2.21's bits.  The
deterministic package's kernel sources changed only by alignment
specifiers; its machine code is unchanged.  This package's kernel sources
changed the same way (the three programs built for one more architecture
also by that architecture's branches), and the machine code of every
library 0.2.21 shipped is unchanged.
A band runs a program whose `dw` may vary only where a measurement found it
faster: until version 0.2.19 where the band-selection measurement found the
checkpointed training step (2 x forward + backward) about 3 % or more faster
than with the repeatable program (near a band's edges the gain can be
smaller), from 0.2.20 also where the measurement against 0.2.19 (above)
found the backward faster than with 0.2.19's programs and no op slower, and
from 0.2.21, for an FP32 `dw` on `sm_100a` and `sm_103a`, where the
measurement that chose its fused band (above) passed every point it
measured, and from 0.2.22 on `sm_107a`, where its screening measurement
against 0.2.21 (above) found the backward faster at every point it
measured; every other band, and the BF16 fused band's packed rows from the
long cut, repeat their bits:

| architecture | fused backward of a BF16 `dw` (may vary) | repeatable backward of a BF16 `dw` (repeats) |
| --- | --- | --- |
| `sm_100a` | past 512 rows, up to 6000 rows per SM (packed rows: below 2560 rows per SM) | past 6000 rows per SM (packed rows: from 2560 rows per SM) |
| `sm_103a` | past 256 rows, up to 6000 rows per SM (packed rows: below 2560 rows per SM) | past 6000 rows per SM (packed rows: from 2560 rows per SM) |
| `sm_107a` | past 64 rows per SM, up to 2000 rows per SM (packed rows: below 1536 rows per SM) | past 512 rows, up to 64 rows per SM; past 2000 rows per SM (packed rows: from 1536 rows per SM) |

| architecture | fused backward of an FP32 `dw` (may vary) | repeatable backward of an FP32 `dw` (repeats) |
| --- | --- | --- |
| `sm_100a` | past 512 rows, past 64 and up to 1500 rows per SM | past 512 rows, up to 64 rows per SM; past 1500 rows per SM (packed rows: its long program from 2560 rows per SM) |
| `sm_103a` | past 512 rows, past 64 and up to 1500 rows per SM | past 512 rows, up to 64 rows per SM; past 1500 rows per SM (packed rows: its long program from 2560 rows per SM) |
| `sm_107a` | past 512 rows, past 64 and up to 2000 rows per SM (packed rows: below 1536 rows per SM) | past 512 rows, up to 64 rows per SM; past 2000 rows per SM (packed rows: its long program from 1536 rows per SM) |

The fused band runs the fused backward (its build `{"math": "ax",
"min_blocks": 4, "prefetch_share": None, "slots": 8}`) for a BF16 `dw` (a
call with `compute_grad_weight=False` runs its programs built without the
weight gradient, below): the deterministic package's fused backward's
schedule and row arithmetic (the approximate gate and `rstd`, the
next-block prefetch up to the architecture's share), so its `dx` and `dz`
are the same bits at any grid (a row's sums run on FMA chains of its own,
set per architecture, so their last bits may differ from that package's),
with the row-claims
backward's kind of weight gradient: FP32 runs of rows added into plain FP32
words, each CTA's FP32 column sums added into 8 FP32 replicas with FP32
atomic adds and the replicas summed in FP32 by the CTA that arrives last (no
FP64), so the order of the sum, and the last bits of `dw`, depend on
scheduling.  The fused band's packed rows from the long cut
(`cake_jit.PACKED_LONG_BANDS`) run `bwd_bf16_rep_long` instead.  The fused
band of an FP32 `dw` (every architecture; `sm_107a` since version 0.2.22)
runs `bwd_f32_fused`, the same
build with an FP32 `dw` (its build `{"math": "ax", "min_blocks": 4, "out":
"f32", "prefetch_share": None, "slots": 8}`): the same grid, workspace and
replicas, the CTA that arrives last storing the FP32 sum of the replicas (an
FP32 `dw` it accumulates into read as FP32), so the last bits of that `dw`
depend on scheduling too.  The repeatable band of
a BF16 `dw` runs the repeatable backward, the deterministic package's BF16
backward program under this package's name (its build `{"math": "ax",
"min_blocks": 4, "out": "bf16", "prefetch_share": None, "threads": 256}`):
the fused backward's schedule and row arithmetic, the CTAs claiming the
blocks in chunks whose rows the row count and the grid fix, each thread's
FP32 runs of at most 16 rows of a chunk added into plain FP32 words and each
CTA adding a column's FP32 word exactly into 64-bit fixed-point digits, so its `dx`,
`dz` and `dw` are the deterministic package's bits in this tree, the same
for the rows and the SM count.  An FP32 `dw` past its small-row band (512
rows, every architecture) runs the repeatable backward of an FP32 weight
gradient, `bwd_f32_rep`, the deterministic package's FP32 backward program
under this package's name (its build `{"math": "ax", "min_blocks": 4,
"out": "f32", "prefetch_share": None, "threads": 256}`): the same schedule,
chunks, FP32 runs and fixed-point digits, the exact sum rounded once to
FP32, so its `dx`, `dz` and `dw` are the deterministic package's FP32 bits
in this tree, the same for the rows and the SM count; on `sm_100a` and
`sm_103a` past 64 and up to 1500 rows per SM the fused backward
`bwd_f32_fused` runs instead (above), where version 0.2.20 ran the static
backward `bwd_f32` up to 128 rows per SM, whose CTA `b` runs the chunks `b`,
`b + grid`, ... of the deterministic backward at commit 2e989556 and whose
`dw` is the chunks' FP32 partials summed exactly in integer windows and
rounded once to FP32, the same bits at any grid (0.2.2's program and bits
there); since 0.2.21 no band runs it.  In either
repeatable band a column whose terms are finite but whose FP32 run or chunk
word overflows gets an infinity (or a NaN) in `dw` where the exact sum stays
finite.  Packed rows of a repeatable band (`dy`, `x` and `z` each with head
stride 128 and token stride `H * 128`), and from version 0.2.20 packed rows
of the fused band of a BF16 `dw` (`cake_jit.PACKED_LONG_BANDS`), run the
repeatable backward's long program instead,
`bwd_bf16_rep_long` or `bwd_f32_rep_long`, from 2560
rows per SM on `sm_100a` and `sm_103a` and from 1536 on `sm_107a`, and rows
of other layouts of a BF16 `dw` run `bwd_bf16_rep_long` from 6145 rows per
SM on `sm_100a` and `sm_103a` and from 4097 on `sm_107a` (one row per SM
past the default loop's L2 prefetch share of blocks per CTA times 64, up to
which the default loop warms each next block in L2; on a gate and `dy`
sliced from projections the long program is 4.2 % .. 5.3 % faster from 7000
rows per SM on B200 and GB300 and 3.5 % .. 4.0 % from 4500 on VR200, and not
faster at the share or below it, 0.1 % .. 0.5 % slower at 6144 on GB300):
the deterministic package's look-ahead program (its build
`{"lookahead": True, "math": "ax", "min_blocks": 4, "out": "bf16",
"prefetch_share": None, "threads": 256}`, with `"out": "f32"` for an FP32
`dw`), the same grid, workspace and bits.  The cuts live in one place,
`cake_jit.BACKWARD_BANDS` (the long programs' in
`cake_jit.LONG_BACKWARD_ROWS_PER_SM` and
`cake_jit.LONG_BACKWARD_STRIDED_ROWS_PER_SM`, the fused band's long role in
`cake_jit.PACKED_LONG_BANDS`).  The row-claims programs
(`bwd_bf16_rc`, `bwd_bf16_rc_mid`; `sm_100a`, `sm_103a`), whose `dw` may vary
from run to run as well, the static programs of either `dw` and the BF16
claimed programs ship routed, but no band runs them (the FP32 static
program since version 0.2.21); no claimed program of an FP32 `dw` ships,
nor a static or a fused one on `sm_107a`.

The BF16 bands up to 512 rows follow measurements of a checkpointed training
step (a CUPTI kernel timer, cold L2), taken on version 0.1.0 of this package,
whose row-claims, fused and small-row backwards summed the weight gradient in
FP64.  On GB300 (`sm_103a`) the step
with the short backward (`bwd_bf16_short`) is 7.8 % .. 14.8 % faster than
with the faster of the exact tiny backward and the row-claims backward at
48 .. 256 rows (13.1 % .. 18.7 % faster than with the exact tiny backward),
and in version 0.1.0 the row-claims backward (which no band runs in this
version) saved 6.9 % .. 13.1 % of the step against the exact tiny backward
at 336 .. 512 rows, so `sm_103a` runs no BF16 exact tiny backward and its
next band starts at 257 rows.  That band now runs the fused backward, which
has not been measured against the exact tiny backward at 257 .. 512 rows.  On
B200 (`sm_100a`) the steps with the short and with the exact tiny backward
are within 3 % of each other at up to 256 rows, and under that
benchmark timer the short backward alone is the faster of the two at every
row count up to 256.  On R200 (`sm_107a`) the step with the exact tiny
backward takes 2.9 % .. 6.4 % longer than with the short backward at
96 .. 256 rows (the mean of 4 passes; longer in every pass) and 1.1 % less
at 48 rows, within that row count's pass-to-pass spread; at 336 .. 512 rows
the step with the row-claims backward takes 18.7 % .. 24.5 % longer than
with the exact tiny backward, so `sm_107a` runs the exact tiny backward
from 257 to 512 rows.

Every forward program but `fwd_flush_pipe`, `fwd_flush_pipe_packed` and
`fwd_layout_flush_pipe` takes the deterministic forward's split gate (the reciprocal of a scaled
`1 + e`: a nonzero sigmoid down to `z` about -88.72, where `ex2.approx`
overflows).  `y` is the deterministic package's bits only from the pipelined
forwards: they are the deterministic package's forward programs with that
gate, which does not flush to 0 where that package's gate does (`z` from
about -87.34 down), and they give that package's bits elsewhere; since
version 0.2.21 `fwd_flush_pipe`, `fwd_flush_pipe_packed` and
`fwd_layout_flush_pipe` are that package's forward programs with its own gate, so they give its bits, and
`y` is +-0 where `z` is about -87.34 or below.  Each backward program repeats `dx` and `dz` bit for bit for the
same inputs on the same device; the programs' `.f32x2` FMA chains for a
row's sums differ by program and by architecture, so the last bits of `dx`
and `dz` can differ between the backward bands.  The deterministic package's
backward need not give these bits, but in the solo and the repeatable bands
`dx` and `dz` are its bits (of its BF16 or its FP32 program).  In the
small-row bands but the solo band `dw` is that program's own fixed-order FP32
sum: the same bits on every call, which need not be the deterministic
package's; in the solo band it is the deterministic package's bits in this
tree.  In the
fused bands `dw` is that program's own FP32 sum of FP32 replicas, in an order
that depends on scheduling; in the repeatable bands it is the deterministic
package's bits in this tree.  In the static program of an FP32 `dw`
(`sm_100a`, `sm_103a`; version 0.2.20's band past 64 and up to 128 rows per
SM) `dw` is the exact sum of each chunk's FP32 partial (the chunks of rows
of the deterministic backward at commit 2e989556), rounded once in integer
arithmetic, and so it is in the static and the claimed programs of a BF16
`dw`; since version 0.2.21 no band runs any of them.  No program sums in
FP64.

| output | how it is computed | run to run |
| --- | --- | --- |
| `y` | `rstd` with `rsqrt.approx`, the sigmoid with `ex2.approx` and `rcp.approx` (the split gate), FP32 products, one rounding to BF16 | bit for bit |
| `dx` | each backward program's FP32 row arithmetic, its `.f32x2` FMA chains for a row's sums set per program and per architecture (the last bits can differ between bands); the fused and the repeatable band run the deterministic package's row arithmetic (the fused band on FMA chains of its own) | bit for bit |
| `dz` | each backward program's FP32 row arithmetic, its `.f32x2` FMA chains for a row's sums set per program and per architecture (the last bits can differ between bands); the fused and the repeatable band run the deterministic package's row arithmetic (the fused band on FMA chains of its own) | bit for bit |
| `dw` (the static and the claimed backwards, which no band runs: an FP32 `dw` on `sm_100a` and `sm_103a`, version 0.2.20's static band) | each chunk's FP32 partial (the chunks of rows of the deterministic backward at 2e989556), summed exactly in 64-bit integer windows, the exact sum rounded once to FP32 in integer arithmetic (then to BF16 for a BF16 `dw`); a column with an infinite or NaN term has the class of the exact sum (`+inf`, `-inf` or `NaN`), also when the row count is not a multiple of the row block | bit for bit |
| `dw` (the exact tiny backward's bands) | the program's FP32 weight-gradient terms, summed on chip in plain FP32 words in an order of its own, rounded once to the output dtype | bit for bit |
| `dw` (BF16 in the solo backward's band: up to 16 rows) | the deterministic package's solo program (its BF16 backward in one CTA): each thread's FP32 runs of the call's rows added into plain FP32 words, the CTA adding a column's FP32 word exactly into its own 64-bit fixed-point digits and rounding each column's exact sum once to FP32, then to BF16, so the repeatable backward's bits | bit for bit |
| `dw` (BF16 in the short backward's band) | each CTA's FP32 partial of its 16-row blocks (the row-claims backward's row arithmetic); CTA `r` adds every CTA's partials of the columns `8r` .. `8r + 7` in rank order in FP32 and rounds the sum to BF16 | bit for bit |
| `dw` (BF16 in the fused band, but its packed rows from the long cut) | each thread's FP32 runs of at most 16 rows added into plain FP32 words; each CTA adds its FP32 column sums into 8 FP32 replicas with FP32 atomic adds in an order that depends on scheduling; the CTA that arrives last sums the replicas in FP32 and rounds the sum to BF16 | its last bits may vary |
| `dw` (FP32 in the fused band of `sm_100a` and `sm_103a`) | the same as the BF16 fused band's, the FP32 sum of the replicas stored as FP32 | its last bits may vary |
| `dw` (the repeatable bands: BF16 past the fused band, on `sm_107a` also before it, and the fused band's packed rows from the long cut; FP32 past 512 rows but in the fused band of `sm_100a` and `sm_103a`) | the deterministic package's backward in this tree (its BF16 or its FP32 program): each thread's FP32 runs of at most 16 rows of a chunk added into plain FP32 words of the chunk, each CTA adding a column's FP32 word exactly into 64-bit fixed-point digits in the workspace; the CTA that arrives last rounds each column's exact sum once to FP32 (then to BF16 for a BF16 `dw`); an infinite or NaN FP32 word sets a flag of its column instead, and the column is `NaN` where a word is `NaN` or both infinities occur, else that infinity, so a column whose terms are finite but whose FP32 run or chunk word overflows gets an infinity (or a `NaN`) where the exact sum stays finite | bit for bit (the rows and the SM count fix the chunks) |

Accuracy: the tests hold every floating output of a training call to the PyTorch BF16
naive implementation of the same operation (every op in BF16, the gradients
from PyTorch autograd; a weight gradient accumulated onto a starting value is
the BF16 sum of the two), each against a float64 reference computed from the
BF16 inputs.  Over 32 random inputs of each case, in the L2 and in the max
norm of the error over the elements where the reference is finite, the
median and the largest error of the output are each at most 1.005 times the
naive implementation's, and the output's error is 0 on every input where the
naive implementation's is 0 (`tests/cake/test_helpers/cake_naive.py`, the
same file in every family that uses it).  An FP32 output is held to the BF16
naive value widened to FP32.  Every output is also finite where the reference
is finite and holds the reference's infinity or a NaN where it holds one.
No output has an error budget of its own, and the tests compare no output of
this package with the deterministic package's.

Under `torch.use_deterministic_algorithms(True)` a backward call that
computes `dw` in a fused band (a BF16 `dw`, but not on its packed rows from
the long cut, which run the repeatable backward's long program, and an FP32
`dw` on `sm_100a` and `sm_103a`; not in a repeatable band; through
`cake_rmsnorm_silu_gate_nondet_train_backward` or the autograd node's
backward) raises PyTorch's alert for an operation without a deterministic
implementation, which names the deterministic package's entry point: a
`RuntimeError`, or with `warn_only=True` a `UserWarning`, after which the call
runs.  The alert comes after the argument checks, immediately before the
launch; the call never falls back to another program.  Nothing else alerts:
the other bands, a call with `compute_grad_weight=False` (it takes the BF16
bands), a call with no rows, the forward, the workspace entry points and the
support query.  The check runs on the host, so a CUDA Graph checks it when it
is captured, not when it is replayed.

## Public entry points (`cake_pplx/cake_rmsnorm_silu_gate_nondet_train.py`)

```python
from cake_pplx.cake_rmsnorm_silu_gate_nondet_train import (
    cake_rmsnorm_silu_gate_nondet,                                  # autograd
    cake_rmsnorm_silu_gate_nondet_train_forward,
    cake_rmsnorm_silu_gate_nondet_train_backward,
    cake_rmsnorm_silu_gate_nondet_train_backward_workspace,
    cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes,
    cake_rmsnorm_silu_gate_nondet_train_reset_workspace,
)

y = cake_rmsnorm_silu_gate_nondet(x, z, weight, eps)
dx, dz, dw = cake_rmsnorm_silu_gate_nondet_train_backward(dy, x, z, weight, eps)
ws = cake_rmsnorm_silu_gate_nondet_train_backward_workspace(T * H, x.device)
cake_rmsnorm_silu_gate_nondet_train_backward(
    dy, x, z, weight, eps, grad_weight=main_grad, accumulate_grad_weight=True,
    workspace=ws,
)
```

The mode is part of every name: no entry point takes a `deterministic`
keyword (passing one is a `TypeError`), and no call runs the deterministic
package.  This package exports the same names.

A call with no rows (`T * H == 0`) checks the last dimension (128), `weight`,
the given outputs and, in the backward, `grad_weight` and the refusal of an
FP32 workspace, then returns without a launch; it does not check the dtype,
device or layout of `x`, `z` and the upstream gradient or the size of a
`torch.uint8` workspace (the deterministic package checks a call with no
rows the same way).

## Programs and routes

`cake_jit.py` routes each call by its row count `rows = T * H`, the device's
SM count and, for the forward, whether `x` and `z` hold packed rows and the
class of the rows (`forward_class`: the class of their layout,
`forward_layout`, refined by form and heads since version 0.2.21).  Each
program's arithmetic is fixed; every forward program but `fwd_flush_pipe`,
`fwd_flush_pipe_packed` and `fwd_layout_flush_pipe` takes the deterministic
forward's split gate.  The backward
programs' `.f32x2` FMA chains for a row's sums differ by program and by
architecture, so `dx`'s and `dz`'s last bits can differ between the backward
bands; each program repeats them bit for bit for the same inputs on the same
device.
The forward programs associate a row's sum of squares differently, on FP32
FMA chains (the lanes of `.f32x2` FMA chains where a program runs two or
four): the tiny and the short forward run four 2-term chains of 16 lanes
added in pairs, then folded by XOR shuffles 1, 2, 4, 8, and the 32-lane tiny
forward the same chains on its 16 lane pairs (both lanes of a pair sum the
same 8 elements), then folds them by XOR shuffles 2, 4, 8, 16: the same
additions, so the tiny forward's bits; the mid forward, the
extra-long forward but on `sm_100a` and the pipelined forwards on `sm_107a`
four 4-term chains of 8 lanes added in pairs, then folded by 1, 2, 4; the
plain forward and the pipelined forwards on `sm_100a` and `sm_103a` two
8-term chains of 8 lanes (the even and the odd elements) added, then folded
by 1, 2, 4; the long forward, and the extra-long forward on `sm_100a`,
16-term chains of 8 lanes folded by 1, 2, 4.  So `y`'s bits can differ
between the programs, and so between the forward bands of one architecture;
each program repeats `y` bit for bit for the same inputs on the same device.

| role | program | runs |
| --- | --- | --- |
| `fwd_tiny` | forward of packed rows, 128 threads, 16 lanes a row, one CTA per 8-row block (not persistent), the short forward's arithmetic and bits | its bands of `FORWARD_BANDS` and of the packed classes' tables of `PACKED_LAYOUT_FORWARD_BANDS` (packed rows), but not the rows of `FORWARD_TINY_GAP` |
| `fwd_l32_tiny` (`sm_100a`, `sm_103a`) | the tiny forward with 32 lanes a row (two lanes to each group of 8 elements, each lane the outputs of its 4), 128 threads, one CTA per 4-row block (not persistent), the tiny forward's sum of squares, so the short forward's bits | its bands of `FORWARD_BANDS` and of the packed classes' tables of `PACKED_LAYOUT_FORWARD_BANDS` (packed rows) |
| `fwd_short` | forward, 256 threads, 16 lanes a row, one CTA per 16-row block (not persistent) | its bands of `STRIDED_FORWARD_BANDS` and of the class tables of `LAYOUT_FORWARD_BANDS` (rows that are not packed); on `sm_107a` packed rows of 17 to 32 rows (`FORWARD_TINY_GAP`) |
| `fwd` | plain forward, 64 threads, 8 lanes a row, one CTA per 8-row block (not persistent) | the call role; its bands of `STRIDED_FORWARD_BANDS` and of the class tables of `LAYOUT_FORWARD_BANDS` (rows that are not packed: past the persistent forwards' bands, and on every architecture some bands below a pipelined one, on `sm_103a` and `sm_107a` since version 0.2.21) |
| `fwd_mid` | whole waves of 6 CTAs per SM (as many waves as the rows need), each CTA at most 2 blocks of 16 rows | its forward bands |
| `fwd_long` | whole waves of 3 CTAs per SM (as many waves as the rows need), each CTA at most 6 blocks of 32 rows | its forward bands (`sm_100a`) |
| `fwd_xlong` | the long forward's grid, also prefetching the next block with one bulk prefetch | its forward bands |
| `fwd_pipe` (`sm_100a`, `sm_103a`) | pipelined forward, the program of 0.2.14: a build of the deterministic package's forward kernel (the same grid) with a gate that does not flush (`split_gate`), which warms in L2 only rows packed in both `x` and `z`: 128 threads, 8 lanes a row, one CTA per 16-row block below a cut of rows per SM (the deterministic package's): on rows the kernel reads as packed (`x` and `z` of head stride 128 and token stride `H * 128`, which get its L2 prefetches; `persistent_from_rows_per_sm`) 8192 on `sm_100a` and 5600 on `sm_103a`, on other rows (`x` or `z` broadcast over tokens, or one token; `persistent_from_rows_per_sm_strided`) 500 on `sm_100a` and 400 on `sm_103a`; from there whole waves of 6 CTAs per SM, each CTA at most 2 blocks, a thread loading its row of the CTA's next block while it computes the current one, `x` and `z` loaded with the L2 `evict_first` policy | its forward bands |
| `fwd_pipe_packed` (`sm_107a`) | the pipelined forward of packed rows (the deterministic package's packed-rows program on `sm_107a` with a gate that does not flush: the pipelined forward's schedule with four sum chains, `rsqrt.approx.ftz` and one 32-byte store a lane; one CTA per 16-row block below 8192 rows per SM, whole waves from there) | its bands of `FORWARD_BANDS` and `PACKED_CONT_FORWARD_BANDS` (packed rows, fewer than `PACKED_ROWS`) |
| `fwd_keep_pipe` (`sm_100a`) | `fwd_pipe` with `x` and `z` loaded with the L2's default policy in place of `evict_first` (its build and `"xz_evict_first": 0`): its grid, cuts and L2 prefetches, so its bits | its band of `FORWARD_BANDS` (packed rows; an `x` or `z` broadcast over more than one token runs `fwd_pipe` there) |
| `fwd_keep_pipe_packed` (`sm_107a`) | `fwd_pipe_packed` with `x` and `z` loaded with the L2's default policy in place of `evict_first` (its build and `"xz_evict_first": 0`): its grid, so its bits | its band of `FORWARD_BANDS` and of `PACKED_CONT_FORWARD_BANDS` (packed rows past 8192 rows per SM, fewer than `PACKED_ROWS`) |
| `fwd_layout_pipe` | the pipelined forward of rows of any layout with the deterministic package's per-layout L2 prefetch walk (`"split_layout_prefetch": 1`): on `sm_100a` and `sm_103a` `fwd_pipe`'s build, on `sm_107a` the deterministic package's forward of rows of any layout (four sum chains, `rsqrt.approx.ftz`), each with the gate that does not flush; it warms the CTA's next block and the first block of the CTA a wave later in L2, `x` and `z` each by its own layout (as the deterministic package's forward of 0.2.15), `x` and `z` loaded with the L2 `evict_first` policy; `fwd_pipe`'s cuts (on rows the kernel reads as packed 8192 on `sm_100a` and `sm_107a` and 5600 on `sm_103a`, on other rows 500 on `sm_100a` and 400 on `sm_103a` and `sm_107a`); the bits of `fwd_pipe`, on `sm_107a` of `fwd_pipe_packed` | its bands of `PROJECTION_FORWARD_BANDS`, `HEAD_MAJOR_FORWARD_BANDS`, `SLICED_FORWARD_BANDS`, `SLICED_HEADS_FORWARD_BANDS`, `SLICED_FEW_FORWARD_BANDS`, `SLICED_FEW3_FORWARD_BANDS`, `BCASTH_FORWARD_BANDS`, `MIXED_FORWARD_BANDS`, `PADH_FORWARD_BANDS` and of refined classes' tables |
| `fwd_layout_keep_pipe` (`sm_100a`, `sm_107a`) | `fwd_layout_pipe` with `x` and `z` loaded with the L2's default policy in place of `evict_first` (its build and `"xz_evict_first": 0`): its grid, cuts and L2 prefetches, so its bits | its bands of `PROJECTION_FORWARD_BANDS` and `HEAD_MAJOR_FORWARD_BANDS`, on `sm_107a` of `SLICED_HEADS_FORWARD_BANDS`, `SLICED_FEW3_FORWARD_BANDS` and `BCASTH_FORWARD_BANDS` too, and of refined classes' tables |
| `fwd_layout_xef_pipe` (`sm_100a`, `sm_103a`) | `fwd_layout_pipe` with `z` loaded with the L2's default policy in place of `evict_first`, `x` still `evict_first` (its build and `"z_evict_normal": 1`): its grid, cuts and L2 prefetches, so its bits | its bands of `SLICED_FORWARD_BANDS` and of the refined classes' tables (rows that are not packed) |
| `fwd_layout_znp2_pipe` (`sm_100a`, `sm_103a`) | `fwd_layout_pipe` with `z` loaded at the L2's `evict_normal` policy in the row blocks that start in the first half of the rows and at `evict_first` in the others, `x` still `evict_first` (its build and `"z_normal_prefix": 2`): its grid, cuts and L2 prefetches, so its bits | its bands of the refined classes' tables (rows that are not packed) |
| `fwd_flush_pipe` (`sm_100a`, `sm_103a`) | the deterministic package's forward of packed rows under this package's name, with that package's gate (`"layout_prefetch": 0, "split_gate": 0`: `y` is +-0 where `z` is about -87.34 or below): `fwd_pipe`'s record, grid and cuts; that package's bits | its bands of `FORWARD_BANDS` (`sm_100a`) and `PACKED_CONT_FORWARD_BANDS` (`sm_103a`) (packed rows) |
| `fwd_flush_pipe_packed` (`sm_107a`) | the deterministic package's `sm_107a` forward of packed rows under this package's name, with that package's gate (`{"packed_rows": 1, "rsqrt_ftz": 1, "store_width": 256, "sum_pairs": 1, "w_late": 1}`, `"split_gate": 0`: `y` is +-0 where `z` is about -87.34 or below): `fwd_pipe_packed`'s record and grid, packed rows only; that package's bits | its bands of `PACKED_CONT_FORWARD_BANDS` (packed rows) |
| `fwd_layout_flush_pipe` (`sm_103a`, `sm_107a`) | the deterministic package's forward of rows of any layout under this package's name, with that package's gate (`"split_gate": 0`; on `sm_107a` its `sm_107a` program of any layout, `{"rsqrt_ftz": 1, "sum_pairs": 1, "w_late": 1}`): `fwd_layout_pipe`'s record, grid and cuts; that package's bits | its bands of the class tables of `LAYOUT_FORWARD_BANDS` (rows that are not packed) |
| `bwd_bf16_solo` | solo backward (a BF16 weight gradient; every architecture): the repeatable backward `bwd_bf16_rep` built for one CTA (its build with `"cluster": 1`), the deterministic package's solo program under this package's name: one CTA of 256 threads, 16 lanes a row, that runs the call's one 16-row block as the repeatable backward runs a block and adds its FP32 column words exactly into its own fixed-point digits, rounding each column's sum once; no ticket, no claim and no workspace word (its workspace parameters unread); `bwd_bf16_rep`'s `dx`, `dz` and `dw` bits | the rows of its band (at most 16) of a call that computes the weight gradient |
| `bwd_bf16_short` | short backward (a BF16 weight gradient; every architecture): one cluster of 16 CTAs of 256 threads, 16 lanes a row, CTA `r` running the 16-row blocks `r`, `r + 16`, ... with the row-claims backward's row arithmetic; CTA `r` adds every CTA's FP32 partials of the columns `8r` .. `8r + 7` in rank order in FP32 (a fixed order), no workspace | the rows of its band (at most 256) |
| `bwd_bf16_t512` (`sm_100a`, `sm_107a`), `bwd_f32_t512` | exact tiny backward: one cluster of 16 CTAs of 4 teams of 128 threads, its FP32 weight-gradient terms summed on chip in plain FP32 words in an order of its own, no workspace | the rows of its band (at most 512) |
| `bwd_bf16_fused` | fused backward (a BF16 weight gradient; every architecture): the deterministic package's fused backward's schedule and row arithmetic (the approximate gate and `rstd`, the next-block L2 prefetch up to the architecture's share of blocks a CTA): 256 threads, 16 lanes a row, 16-row blocks, at most 4 CTAs per SM, which claim the blocks in chunks when there are more blocks than CTAs (`dx` and `dz` the same bits at any grid); each thread's FP32 runs of at most 16 rows added into plain FP32 words, each CTA's FP32 column sums added into 8 FP32 replicas with FP32 atomic adds, the CTA that arrives last summing the replicas in FP32 and rounding the sum once | its backward band, up to 6000 rows per SM (`sm_107a`: past 64, up to 2000 rows per SM), but its packed rows from `LONG_BACKWARD_ROWS_PER_SM` rows per SM |
| `bwd_f32_fused` | fused backward of an FP32 weight gradient: `bwd_bf16_fused`'s build with `"out": "f32"` (the `dw` pointer, the read of the `dw` it accumulates into and the final store FP32): its grid, claims, workspace and 8 FP32 replicas, the CTA that arrives last summing the replicas in FP32 and storing the sum as FP32 | its backward band, past 64 and up to 1500 rows per SM (`F32_REP_LAST`, `F32_FUSED_LAST`), on `sm_107a` (since version 0.2.22) up to 2000 (`SM107A_F32_FUSED_LAST`; packed rows below 1536, `PACKED_LONG_BANDS`) |
| `bwd_bf16_rep` | repeatable backward (a BF16 weight gradient; every architecture): the deterministic package's backward program (its build `{"math": "ax", "min_blocks": 4, "out": "bf16", "prefetch_share": None, "threads": 256}`) under this package's name: 256 threads, 16 lanes a row, 16-row blocks, at most 4 CTAs per SM claiming the blocks in chunks whose rows are fixed by the row count and the grid; each thread's FP32 runs of at most 16 rows of a chunk added into plain FP32 words, each CTA adding a column's FP32 word exactly into 64-bit fixed-point digits in the workspace, the CTA that arrives last rounding the sum once (the deterministic package's `dx`, `dz` and `dw` bits, the same for the rows and the SM count) | its backward bands, past 6000 rows per SM (`sm_107a`: past 512 rows, up to 64 rows per SM, and past 2000 rows per SM), but packed rows from `LONG_BACKWARD_ROWS_PER_SM` rows per SM, which run `bwd_bf16_rep_long` |
| `bwd_bf16_rep_long` | the repeatable backward's long program (every architecture): the deterministic package's look-ahead program (its build `{"lookahead": True, "math": "ax", "min_blocks": 4, "out": "bf16", "prefetch_share": None, "threads": 256}`) under this package's name: the repeatable backward in a loop that loads a block's rows while the previous block's row math runs, with its grid, block schedule, FP32 operations in the same order and workspace, so its bits | packed rows of the last repeatable band and of the fused band (`PACKED_LONG_BANDS`) from `LONG_BACKWARD_ROWS_PER_SM` rows per SM (2560 on `sm_100a` and `sm_103a`, 1536 on `sm_107a`); rows of other layouts of a call that computes the weight gradient from `LONG_BACKWARD_STRIDED_ROWS_PER_SM` rows per SM (6145 on `sm_100a` and `sm_103a`, 4097 on `sm_107a`) |
| `bwd_f32_rep` | repeatable backward of an FP32 weight gradient (every architecture): the deterministic package's FP32 backward program (its build `{"math": "ax", "min_blocks": 4, "out": "f32", "prefetch_share": None, "threads": 256}`) under this package's name: the schedule, grid, chunks, FP32 runs, fixed-point digits and workspace of `bwd_bf16_rep`, the CTA that arrives last rounding the sum once to FP32 (the deterministic package's FP32 `dx`, `dz` and `dw` bits, the same for the rows and the SM count) | its backward bands, past 512 rows (`sm_100a`, `sm_103a`: up to 64 rows per SM and past 1500 rows per SM) |
| `bwd_f32_rep_long` | the FP32 repeatable backward's long program (every architecture): the deterministic package's FP32 look-ahead program (its build `{"lookahead": True, "math": "ax", "min_blocks": 4, "out": "f32", "prefetch_share": None, "threads": 256}`) under this package's name, so `bwd_f32_rep`'s grid, workspace and bits | packed rows only, of its last band from `LONG_BACKWARD_ROWS_PER_SM` rows per SM (2560 on `sm_100a` and `sm_103a`, 1536 on `sm_107a`) |
| `bwd_f32` (`sm_100a`, `sm_103a`) | static backward (an FP32 weight gradient): 128 threads, 8-row blocks, CTA `b` runs chunks `b`, `b + grid`, ... (the same bits at any grid), 4 copies of the weight-gradient windows and no prefetch, the CTA that arrives last reading each window by an atomic exchange with 0 (its build `{"bulk": 0, "chunks_per_step": 0, "finish": "exch", "min_blocks": 8, "out": "f32", "prefetch_ahead": 0, "schedule": "static", "slots": 4, "sparse": 0}`) | no band since version 0.2.21 (0.2.20 ran it past 64 and up to 128 rows per SM; the call role `bwd_f32` has no program on `sm_107a`) |
| `bwd_bf16` (`sm_107a`) | static backward (a BF16 weight gradient): 128 threads, 8-row blocks, CTA `b` runs chunks `b`, `b + grid`, ... (the same bits at any grid), 4 copies of the weight-gradient windows plus occupancy words (the last CTA reads only the windows some CTA added into) | no band (the call role `bwd_bf16` has no program on `sm_100a` and `sm_103a`) |
| `bwd_bf16_rc` | row-claims backward (a BF16 weight gradient; `sm_100a`, `sm_103a`): 256 threads, 16 lanes a row, 16-row blocks, the CTAs past one wave claiming blocks from the claim counter; each thread's FP32 runs of rows added into plain FP32 words, each CTA's FP32 column sums added into 4 FP32 replicas with FP32 atomic adds, the CTA that arrives last summing the replicas in FP32 and rounding the sum | no band |
| `bwd_bf16_rc_mid` | row-claims mid backward (`sm_100a`, `sm_103a`): the row-claims backward with 5 CTAs per SM, thread 0 warming the next block of packed `dy`, `x` and `z` in L2 with one bulk prefetch per tensor; the row-claims backward's FP32 words and 4 FP32 replicas | no band |
| `bwd_bf16_mid` | claimed backward (a BF16 weight gradient): CTAs claim runs of chunks at run time; on `sm_100a` and `sm_103a` thread 0 warms the CTA's next block in L2 with one bulk prefetch per tensor where `dy`, `x` and `z` hold packed rows (head stride 128 and token stride `H * 128`; other layouts keep the per-thread prefetches), on `sm_107a` it warms the block two ahead | no band |
| `bwd_bf16_short_nodw` | the short backward built without the weight gradient (its build and `"dw": False`): one cluster of 16 CTAs, no column sums and no cluster synchronization, no workspace; `bwd_bf16_short`'s `dx` and `dz` bits | `compute_grad_weight=False` in `bwd_bf16_short`'s band |
| `bwd_bf16_t512_nodw` (`sm_100a`, `sm_107a`) | the exact tiny backward of a BF16 weight gradient built without it: one cluster of 16 CTAs of 4 teams, no column sums and no cluster synchronization, no workspace; `bwd_bf16_t512`'s `dx` and `dz` bits | `compute_grad_weight=False` in `bwd_bf16_t512`'s band |
| `bwd_bf16_fused_nodw_strided` | the fused backward built without the weight gradient, strided (its build and `"dw": False, "strided": True`): CTA `b` runs the 16-row blocks `b`, `b + grid`, ... with no claim, no ticket and no workspace word; `bwd_bf16_fused`'s `dx` and `dz` bits at any grid | `compute_grad_weight=False` in the fused band up to `NODW_STRIDED_ROWS_PER_SM` (`sm_100a`, `sm_103a`; `sm_107a`: every row count of the band such a call takes, up to `NODW_BAND_LAST`), but on packed rows where `bwd_bf16_rep_long` runs |
| `bwd_bf16_fused_nodw` (`sm_100a`, `sm_103a`) | the fused backward built without the weight gradient (its build and `"dw": False`): its claims, ticket, grid and workspace; `bwd_bf16_fused`'s `dx` and `dz` bits | `compute_grad_weight=False` in the fused band past `NODW_STRIDED_ROWS_PER_SM`, but on packed rows where `bwd_bf16_rep_long` runs |
| `bwd_bf16_rep_nodw_strided` (`sm_100a`, `sm_107a`) | the repeatable backward built without the weight gradient, strided (its build and `"dw": False, "strided": True`): as `bwd_bf16_fused_nodw_strided`; `bwd_bf16_rep`'s `dx` and `dz` bits at any grid | `compute_grad_weight=False` in a repeatable band on rows that are not packed; on `sm_100a` (since version 0.2.22) in the fused band past its `NODW_STRIDED_ROWS_PER_SM` cut up to `NODW_REP_STRIDED_ROWS_PER_SM`, on rows that are not packed |
| `bwd_bf16_rep_nodw_strided_packed` (`sm_100a`, `sm_107a`) | the repeatable backward built without the weight gradient, strided, in 128-thread CTAs (its build with `"threads": 128, "min_blocks": 8, "dw": False, "strided": True`): 16 lanes a row as in `bwd_bf16_rep`, CTA `b` runs the 8-row blocks `b`, `b + grid`, ... with no claim, no ticket and no workspace word, at most 8 CTAs per SM; `bwd_bf16_rep`'s `dx` and `dz` bits at any grid | `compute_grad_weight=False` in a repeatable band on packed rows (`dy`, `x` and `z` of head stride 128 and token stride `H * 128`, more than one token), except past the long cut of packed rows; on `sm_100a` (since version 0.2.22) in the fused band past its `NODW_STRIDED_ROWS_PER_SM` cut up to `NODW_REP_STRIDED_ROWS_PER_SM`, on packed rows |
| `bwd_bf16_rep_nodw_strided_packed_small` (`sm_100a`, `sm_103a`) | the repeatable backward built without the weight gradient, strided, in 128-thread CTAs of packed rows only (its build with `"threads": 128, "min_blocks": 8, "dw": False, "strided": True, "packed_rows": 1, "schedule": "joint"`: the deterministic package's build of packed rows only): 16 lanes a row as in `bwd_bf16_rep`, CTA `b` runs the 8-row blocks `b`, `b + grid`, ... with no claim, no ticket and no workspace word, no stride test, every row read at its linear offset, a row's sum of squares and dot product reduced across its lanes together, at most 8 CTAs per SM; `bwd_bf16_rep`'s `dx` and `dz` bits at any grid | `compute_grad_weight=False` on packed rows (and one token of head stride 128) up to `PACKED_SMALL_ROWS_PER_SM` (128 rows per SM), in the place of the program without the weight gradient of the band that runs the rows |
| `bwd_bf16_rep_nodw` (`sm_100a`, `sm_103a`) | the repeatable backward built without the weight gradient (its build and `"dw": False`): its claims, ticket, grid and workspace; `bwd_bf16_rep`'s `dx` and `dz` bits | `compute_grad_weight=False` in a repeatable band, except on packed rows past the long cut |
| `bwd_bf16_rep_nodw_long` | the repeatable backward's long program built without the weight gradient (its build and `"dw": False`): its look-ahead loop, claims, ticket, grid and workspace; `bwd_bf16_rep`'s `dx` and `dz` bits | `compute_grad_weight=False` on packed rows where `bwd_bf16_rep_long` runs (such a call runs no long program on other layouts) |

The programs (`ROUTES`; each name is `cake_rmsnorm_silu_gate_train_` and
the 20 hex digits shown):

| role | `sm_100a` | `sm_103a` | `sm_107a` |
| --- | --- | --- | --- |
| `fwd` | `786ee0cda6a87f643bf8` | `786ee0cda6a87f643bf8` | `786ee0cda6a87f643bf8` |
| `fwd_tiny` | `242b29d118997473fc3e` | `242b29d118997473fc3e` | `242b29d118997473fc3e` |
| `fwd_l32_tiny` | `b9af069174152aae5f62` | `b9af069174152aae5f62` | (none) |
| `fwd_short` | `7b542c846911aca66512` | `7b542c846911aca66512` | `7b542c846911aca66512` |
| `fwd_mid` | `33ef19a28735b3e470b3` | `33ef19a28735b3e470b3` | `33ef19a28735b3e470b3` |
| `fwd_long` | `0dc2a8df1f94d878ccbb` | (not routed) | (not routed) |
| `fwd_xlong` | `ff8010718cbdf7cfa830` | `ff8010718cbdf7cfa830` | `ff8010718cbdf7cfa830` |
| `fwd_pipe` | `e6e0bf4c758851cabc99` | `e6e0bf4c758851cabc99` | (none) |
| `fwd_pipe_packed` | (none) | (none) | `9cb071b2dfe75474aaa7` |
| `fwd_layout_pipe` | `f99efa1083ef8ff2189a` | `f99efa1083ef8ff2189a` | `0a7f917d9c7922f9c2d2` |
| `fwd_layout_keep_pipe` | `92eca43778aed20f8f96` | (none) | `db508dc3390bc479f749` |
| `fwd_layout_xef_pipe` | `3c196442cf99dd186875` | `3c196442cf99dd186875` | (none) |
| `fwd_layout_znp2_pipe` | `81697922cd4dadda790e` | `81697922cd4dadda790e` | (none) |
| `fwd_flush_pipe` | `0e6868892e44b84984d7` | `0e6868892e44b84984d7` | (none) |
| `fwd_flush_pipe_packed` | (none) | (none) | `2411402eb2e8e830cbc0` |
| `fwd_layout_flush_pipe` | (none) | `5abfafc9f29816b26d33` | `d8b61f80046d1039b891` |
| `fwd_keep_pipe` | `978d2fa31ffda703d8bd` | (none) | (none) |
| `fwd_keep_pipe_packed` | (none) | (none) | `0e472c8f137ccde90b25` |
| `bwd_bf16_solo` | `36a3f270afc1a27290b7` | `36a3f270afc1a27290b7` | `36a3f270afc1a27290b7` |
| `bwd_bf16_short` | `cb597a0bebd6145e2024` | `cb597a0bebd6145e2024` | `cb597a0bebd6145e2024` |
| `bwd_bf16_t512` | `f6a3420d9aaa20a99e8d` | (none) | `f6a3420d9aaa20a99e8d` |
| `bwd_bf16_fused` | `2ce27f38a52585400ca0` | `2ce27f38a52585400ca0` | `2ce27f38a52585400ca0` |
| `bwd_bf16_rep` | `8a6cb16beff15b6ffbfe` | `8a6cb16beff15b6ffbfe` | `8a6cb16beff15b6ffbfe` |
| `bwd_bf16_rep_long` | `fef9d1cc2cc267219992` | `fef9d1cc2cc267219992` | `fef9d1cc2cc267219992` |
| `bwd_bf16` | (none) | (none) | `6d7cf79fb3d679d07410` |
| `bwd_bf16_rc` | `58f1ac96c476c73ec5c8` | `58f1ac96c476c73ec5c8` | (none) |
| `bwd_bf16_rc_mid` | `9f2f4d1f2b85a7469a7d` | `9f2f4d1f2b85a7469a7d` | (none) |
| `bwd_bf16_mid` | `2a3bbf332a501a11ca31` | `2a3bbf332a501a11ca31` | `51408d05160a7056aad8` |
| `bwd_f32_t512` | `348a297be36a61e8f015` | `348a297be36a61e8f015` | `348a297be36a61e8f015` |
| `bwd_f32_fused` | `2b5997051e722f263af2` | `2b5997051e722f263af2` | `2b5997051e722f263af2` |
| `bwd_f32` | `421e73578399336342e3` | `421e73578399336342e3` | (none) |
| `bwd_f32_rep` | `ae2073f31d0923e61736` | `ae2073f31d0923e61736` | `ae2073f31d0923e61736` |
| `bwd_f32_rep_long` | `be861a132bbc76cb6433` | `be861a132bbc76cb6433` | `be861a132bbc76cb6433` |
| `bwd_bf16_short_nodw` | `44693c0bd2ecbeaa207b` | `44693c0bd2ecbeaa207b` | `44693c0bd2ecbeaa207b` |
| `bwd_bf16_t512_nodw` | `a374cf1736d501ae6d3f` | (none) | `a374cf1736d501ae6d3f` |
| `bwd_bf16_fused_nodw_strided` | `1b2751f09a6c95f35605` | `1b2751f09a6c95f35605` | `1b2751f09a6c95f35605` |
| `bwd_bf16_fused_nodw` | `20a7c07ccc0866350d49` | `20a7c07ccc0866350d49` | (none) |
| `bwd_bf16_rep_nodw_strided` | `cfe88bc164eeaa58821d` | (none) | `cfe88bc164eeaa58821d` |
| `bwd_bf16_rep_nodw_strided_packed` | `07de4b4c9a438a52ff79` | (none) | `07de4b4c9a438a52ff79` |
| `bwd_bf16_rep_nodw_strided_packed_small` | `38d04fbfa79b1461bc0c` | `38d04fbfa79b1461bc0c` | (none) |
| `bwd_bf16_rep_nodw` | `cefc51faec88b7212f3c` | `cefc51faec88b7212f3c` | (none) |
| `bwd_bf16_rep_nodw_long` | `d8dd2e7dae0ca8233241` | `d8dd2e7dae0ca8233241` | `d8dd2e7dae0ca8233241` |

The forward bands (rows per SM: a call of `rows` rows on a device of `SMs` SMs
runs the first band with `rows <= last * SMs`): `FORWARD_BANDS` where `x` and
`z` hold packed rows (row `n` at element `128 n`, as contiguous `[T, H, 128]`
and `[T * H, 128]` inputs do) and there are fewer than `PACKED_ROWS` (2^24)
rows (since version 0.2.21 the table of their packed class,
`PACKED_LAYOUT_FORWARD_BANDS`, where it has one for the architecture);
otherwise the table of the rows' class (`forward_layout`; since version
0.2.21 the table of its refined class, below, where it has one):
`PROJECTION_FORWARD_BANDS` where `x` holds packed rows of more than one head
and `z` the gate columns of a wider projection (head stride 128, a token
stride past `H * 128`), `HEAD_MAJOR_FORWARD_BANDS` where `x` and `z` are
head-major (token stride 128, head stride `T * 128`: a `[H, T, 128]` tensor
viewed as `[T, H, 128]`) on `sm_103a` (since version 0.2.21) and `sm_107a`;
where the rows are whole tokens of
wider tensors (head stride 128, both token strides at least `H * 128` and one
past it; at any number of heads where `z`'s is `H * 128` (packed `z`): `x`
sliced beside packed `z`; at one head where `x`'s is `H * 128` (packed `x`;
more heads take `PROJECTION_FORWARD_BANDS`, above): a gate of one head; from
`SLICED_MIN_HEADS` (4) heads where both are past it: `x` and `z` both sliced,
padded rows) `SLICED_FORWARD_BANDS` for one head on `sm_100a` and `sm_103a`
and `SLICED_HEADS_FORWARD_BANDS` for more heads on every architecture;
`SLICED_FEW_FORWARD_BANDS` where `x` and `z` of 2 heads are both sliced
from tensors at least twice the row wide (both token strides at least
`2 * H * 128`) on `sm_103a` and (since version 0.2.21) `sm_107a` and
`SLICED_FEW3_FORWARD_BANDS` where they are of 3 heads on `sm_100a` and
`sm_103a` and (since version 0.2.21) `sm_107a`; `BCASTH_FORWARD_BANDS` where `x` of one head is
broadcast over more heads (head stride 0, token stride 128) beside packed `z`
on every architecture; `MIXED_FORWARD_BANDS` where head-major `x` (token
stride 128, head stride `T * 128`) lies beside `z` of head stride 128 and a
token stride past `H * 128` on `sm_103a` and (since version 0.2.21)
`sm_107a`; `PADH_FORWARD_BANDS`
where `x` and `z` of more than one head have one head stride past 128 and token
strides `H` times it (padded heads) on `sm_103a`; and `STRIDED_FORWARD_BANDS`
for every other layout (a broadcast over tokens beside rows that are not
packed, another head stride, padded head-major planes, both token strides past
the row of one head or of padded rows of 2 or 3 heads) and for a class on an
architecture its table has no entry for (head-major rows on `sm_100a`, and
on `sm_103a` up to version 0.2.20, whole-token rows of one head on `sm_107a`,
`SLICED_FEW_LAYOUT` and `MIXED_LAYOUT` on `sm_100a`, and on `sm_107a` up to
version 0.2.20, `PADH_LAYOUT` on `sm_100a` and `sm_107a`, and
`SLICED_FEW3_LAYOUT` on `sm_107a` up to version 0.2.20) and for packed rows from
`PACKED_ROWS` on.  An `x` or `z` broadcast over more than one token (token
stride 0) counts as packed rows, but where its band of packed rows runs a
program that reads the rows at their linear offsets (a tiny forward, or on
`sm_107a` a pipelined forward of packed rows) it runs the band of
`STRIDED_FORWARD_BANDS`, and where it runs `fwd_keep_pipe` it runs `fwd_pipe`
(the program of 0.2.16 there, the same bits; `fwd_keep_pipe` was measured on
contiguous rows only).  The cuts follow the checkpointed training step (two
forwards and the backward) on every architecture, measured with the
one-CTA-per-block pipelined grid of 0.2.13 (one CTA per block below 8192 rows
per SM; from 0.2.14 the pipelined forwards launch whole waves from their cuts
of each architecture, and the bands are unchanged): the pipelined forward
loads `x` and `z` with the L2 `evict_first` policy, so where the rows fit in
L2 it is faster alone but makes the step slower.  On `sm_103a` the mid forward
up to 240 rows per SM and the extra-long forward up to 600 made the step 4 %
.. 10 % faster than the pipelined forward, which alone was at most 4.5 %
faster.  On `sm_107a` the pipelined forward runs packed rows past 280 rows per
SM, where alone it was about 10 % faster than the extra-long forward and made
the step at most about 3.5 % slower (past 8192 rows per SM
`fwd_keep_pipe_packed`, below).  On `sm_100a` the pipelined forward runs
packed rows past 520 rows per SM with no end: up to 0.2.16 the mid forward ran
them past 6500, but with 0.2.17's grids the pipelined forward alone was 1 % ..
3.4 % faster there and the step 0.2 % .. 0.9 % faster (7000 to 21255 rows per
SM, CUDA Graph replays, CUPTI, cold L2).  On `sm_107a` packed rows of 17 to 32
rows run the short forward (`FORWARD_TINY_GAP`, whatever the SMs): its two
16-row blocks took 0.87 .. 0.94 of the time of the tiny forward's three or
four 8-row blocks (cold L2), the same bits.  Rows of `STRIDED_FORWARD_BANDS`
run the plain forward (`fwd`) past the persistent forwards' bands: where
measured there (from 1000 rows per SM on `sm_100a` and `sm_103a`, from 520 on
`sm_107a`; with the pipelined forward's grid of 0.2.13) it was the fastest
forward alone and made the step 1 % .. 6 % faster; no band of
`STRIDED_FORWARD_BANDS` runs a pipelined forward.
Whole-token rows (`SLICED_FORWARD_BANDS` in version 0.2.18, of any number of
heads; 0.2.17 ran them in `STRIDED_FORWARD_BANDS`) ran `fwd_layout_pipe` from
701 to 1500 rows per SM on `sm_100a` and `sm_103a` in 0.2.18, where 0.2.17 ran
the plain forward: measured against
0.2.17 (CUDA Graph replays, CUPTI, cold L2, two runs; `x` and `z` both sliced
from projections `2 * H * 128 + 16` elements wide, 16 and 48 heads, and a gate
of one head sliced from such a projection) at 701, 800, 1000, 1250 and 1500
rows per SM, it took 0.9427 .. 0.9885 of the plain forward's time alone on
B200 and 0.9320 .. 0.9646 on GB300, and 0.9536 .. 0.9985 of the checkpointed
step's (either weight gradient) on B200 and 0.9514 .. 0.9857 on GB300; at 2000
rows per SM the step of a gate of one head took 1.0132 .. 1.0147 of 0.2.17's
time on B200 and 1.0047 .. 1.0051 on GB300, so the band ends at 1500.  Both
inputs past the row take the class from 4 heads (`SLICED_MIN_HEADS`): measured
against 0.2.17 on the same GPU (B200, GB300; two runs) at 701, 1000 and 1500
rows per SM, the forward or the checkpointed step with `fwd_layout_pipe` was
slower for `x` and `z` both sliced of one head and for padded rows of one and
of two heads, and neither was slower for either form of 4, 8 and 16 heads, so
0.2.18 kept the plain forward there for such rows of 1 to 3 heads.  Measured
against 0.2.17 on the same GPU (B200, GB300), the forward or the checkpointed
step of other rows of `STRIDED_FORWARD_BANDS` was slower with
`fwd_layout_pipe` there (on B200 and GB300: `x` broadcast over tokens beside
`z` sliced from a projection, padded head-major planes; on B200: `x`
broadcast over heads, head stride 144, `x` head-major beside `z` sliced from a
projection), so 0.2.18 kept the plain forward for them.
Version 0.2.19 moved the bands of these rows by two measurements against
0.2.18 on the same GPU (B200, GB300, and VR200 on two nodes with drivers
620.70.06 and 620.43).  In the first (CUDA Graph replays, CUPTI, cold L2, two
runs) a point passes where, in both runs, `fwd_layout_pipe` made the forward
faster than 0.2.18's, no op (the forward, the backward and the checkpointed
step of either weight gradient) slower than 0.2.18's beyond noise, and the
forward no slower than the deterministic package's.  The release measurement
(CUDA Graph replays, CUPTI, cold L2, four processes; more forms and head
counts) then checked the moved bands: a point passes where no op whose
programs differ from 0.2.18's is slower than 0.2.18's beyond noise.  A band
moves only over points that pass both.

* Whole-token rows of one head (`SLICED_FORWARD_BANDS`): a gate of one head
  sliced from a projection and `x` of one head sliced beside packed `z` passed
  in the first measurement at 600, 650 and 700 rows per SM on B200 and GB300,
  and in the release measurement at 599.01, 600, 650 and 700 (also a
  head-major `x` of one head beside such a gate), but there the checkpointed
  step of `z` and `dy` sliced from a tensor four times the row width, packed
  `x`, was slower at every point: on B200 1.0065 to 1.0335 of 0.2.18's time
  with a BF16 `dw` and 1.0057 to 1.0263 with an FP32 one, on GB300 1.0057 to
  1.0375 with a BF16 `dw` and 1.0174 to 1.0244 with an FP32 one (at 599.01,
  600 and 650).  So `sm_100a` and `sm_103a` keep 0.2.18's bands
  (`fwd_layout_pipe` from 701 to 1500).
* Whole-token rows of more heads (`SLICED_HEADS_FORWARD_BANDS`; in the first
  measurement `x` and `z` both sliced of 16 and 48 heads, padded rows of 16
  heads and `x` sliced beside packed `z` of 16 heads, and past 700 rows per SM
  and on `sm_107a` also 4 heads of the first two forms and 2 heads of the
  last; in the release measurement `x` and `z` both sliced and padded rows of
  4, 16 and 48 heads and `x` sliced beside packed `z` of 2, 4, 16 and 48
  heads): on B200 every form passed in the first at 600, 650, 700, 1600, 1750
  and 2000 rows per SM, and the release measurement found the checkpointed
  step of padded rows of 4 heads at 599.03 rows per SM 1.0067 of 0.2.18's time
  with a BF16 `dw` and every form passing at 600 and from 649.95 to 2000, so
  0.2.19 ran the extra-long forward up to 600 (no whole number of rows per SM
  lies between 599.03 and 600) and `fwd_layout_pipe` from 601 to 2000
  (0.2.18's measurement found the step of `x` and `z` both sliced slower at
  2500); on GB300 every form passed in the first at 650, 700, 1600 and 1750,
  and padded rows of 16 heads failed at 600 in both runs, so 0.2.19 ran it
  from 650 to 1750 (0.2.18's measurement found the step slower at 2000), and
  the release measurement found every form passing from 649.01 to 1750; on
  VR200 every form passed in the first at 650 and 1000 on both nodes, and at
  1500 `x` and `z` both sliced of 4 heads, padded rows of 4 heads and `x`
  sliced of 2 heads failed on at least one node, so 0.2.19 ran it from 650 to
  1000, and the release measurement found every form passing from 649.01 to
  1000 on both nodes.
* `x` and `z` both sliced from projections `2 * H * 128 + 16` elements wide, 2
  and 3 heads (`SLICED_FEW_FORWARD_BANDS` in 0.2.19): both passed on GB300 in
  the first measurement at 701, 1000 and 1500 rows per SM and in the release
  measurement from 700.01 to 1500, so 0.2.19 ran `fwd_layout_pipe` on
  `sm_103a` from 701 to 1500; on B200 2 heads failed at 1000 and 1500 in the
  first, so `sm_100a` kept 0.2.18's programs; VR200 was not measured.
* `x` of one head broadcast over the heads beside packed `z`
  (`BCASTH_FORWARD_BANDS`; 16 heads in the first measurement, 2, 16 and 48
  heads in the release measurement): on B200 it passed in the first at 1000,
  1250 and 1500 rows per SM, and at 850, 900 and 950 the checkpointed step of
  either weight gradient was slower than 0.2.18's in both runs; the release
  measurement found the checkpointed step of 16 heads at 999.03 and 1000 rows
  per SM 1.0083 and 1.0048 of 0.2.18's time with a BF16 `dw` and 1.0058 and
  1.0036 with an FP32 one, and every form passing at each point from 1249.95
  (16 and 48 heads) or 1250 (2 heads) up to 1500, so 0.2.19 ran
  `fwd_layout_pipe` from 1250 to 1500; on GB300 it passed in the first at 701,
  850, 1000, 1250 and 1500 and in the release measurement from 700.01 to 1500,
  so 0.2.19 ran it from 701 to 1500; on VR200 it passed in the first at 650,
  1000 and 1500 on both nodes and in the release measurement from 649.01 to
  1500 on both, so 0.2.19 ran it from 650 to 1500.
* Head-major `x` beside `z` sliced from a wider projection
  (`MIXED_FORWARD_BANDS`; 16 heads in the first measurement, 2, 16 and 48
  heads in the release measurement): on GB300 it passed in the first at 701,
  850, 1000, 1250 and 1500 rows per SM, and the release measurement found the
  checkpointed step of 2 heads at 1500 rows per SM 1.0038 of 0.2.18's time
  with a BF16 `dw` and 1.0038 with an FP32 one, and every form passing at each
  point from 700.01 up to 1249.89 (48 heads) or 1250 (2 and 16 heads), so
  0.2.19 ran `fwd_layout_pipe` from 701 to 1250; on VR200 it passed in the first at
  650 and 1000 on both nodes, and at 1500 an op was slower than 0.2.18's on
  the 620.70.06 node, but the release measurement on that node found 2 heads
  slower than 0.2.18 at every point it measured (649.01, 650 and 1000 rows per
  SM: the forward 1.0145 to 1.0317 of 0.2.18's time, the checkpointed step
  1.0077 to 1.0238 with a BF16 `dw` and 1.0062 to 1.0233 with an FP32 one),
  where 16 and 48 heads passed (on the 620.43 node every point passed), so
  `sm_107a` ran `STRIDED_FORWARD_BANDS` for these rows up to version 0.2.20,
  as in 0.2.18 (version 0.2.21 gives them a table there, "What moved" above);
  `sm_100a` keeps 0.2.18's programs (0.2.18's measurement found it slower
  there).
* Padded heads, head stride 144 (`PADH_FORWARD_BANDS`; 16 heads in the first
  measurement, 2, 16 and 48 heads in the release measurement): on GB300 it
  passed in the first at 701, 850, 1000, 1250 and 1500 rows per SM and in the
  release measurement from 700.01 to 1500, so 0.2.19 ran `fwd_layout_pipe`
  from 701 to 1500; `sm_100a` keeps 0.2.18's programs (0.2.18's measurement
  found it slower there) and `sm_107a` was not measured.
* On `sm_107a` rows per SM from 481 to 649 were not measured in 0.2.19: the
  classes that ran `fwd_layout_pipe` there kept 0.2.18's plain forward below
  650 (0.2.20 measured them, below).

Version 0.2.20 moves bands of these rows by a measurement against 0.2.19 on
the same GPU (B200, GB300 and VR200; CUDA Graph replays, CUPTI, cold L2, two
runs on each GPU): a point passes where, in both runs, the forward was faster
than 0.2.19's beyond noise and no op whose programs differ from 0.2.19's (the
forward, the backward and the checkpointed step of either weight gradient)
was slower than 0.2.19's beyond noise; a band also keeps a point where every
op passed so but the forward of one form stayed slower than the deterministic
package's in a run (a partial row, named below).  A band moves only over
points that pass.  The measurement ran 0.2.19's backward beside these
forwards (the fused band's move was measured apart, beside 0.2.19's
forwards), so where both moved the checkpointed step that runs both is
timed by the release measurement.  Release measurements against 0.2.19
(above) shrank three of these bands where an op whose programs differ from
0.2.19's was slower than 0.2.19's beyond noise: whole-token rows of more
heads on B200 and on GB300 and head-major `x` beside a sliced `z` on GB300
(below).

* Whole-token rows of more heads (`SLICED_HEADS_FORWARD_BANDS`; `x` and `z`
  both sliced and padded rows of 4, 16 and 48 heads, and `x` sliced beside
  packed `z` of 2, 4, 16 and 48 heads): on B200 every form passed at 2000.01 to
  2000.11 rows per SM (the forward 0.9359 to 0.9640 of 0.2.19's time), and at
  2100 `x` and `z` both sliced of 4 heads, `x` sliced of 2 heads and padded
  rows of 4 heads failed; with the band to 2001 the release measurement against
  0.2.19 found the checkpointed step of `x` sliced of 2 heads with an FP32 `dw`
  at 2001.00 rows per SM 1.0030 and 1.0026 of 0.2.19's time in its two runs, so
  the band ends at 2000, as in 0.2.19.  On GB300 every form passed from 619.89
  to 649.00 (the forward 0.8853 to 0.9235) and padded rows of 4, 16 and 48
  heads failed at 610; with the band from 620 the release measurement against
  0.2.19 found the checkpointed step of padded rows of 48 heads with a BF16
  `dw` at 619.26 rows per SM 1.0048 and 1.0042 of 0.2.19's time in its two runs
  and a second release measurement (the same protocol, the same band) 1.0048
  and 1.0052, slower than 0.2.19 beyond noise in its second run (the forward
  0.9037 to 0.9058 in all four), and with the band from 621 a third found the
  checkpointed step of padded rows of 4 heads with a BF16 `dw` at 620.03 rows
  per SM 1.0049 and 1.0091 of 0.2.19's time, slower beyond noise in both runs
  (the forward 0.8939 and 0.9019), and that of padded rows of 4, 16 and 48
  heads from 620.03 to 621.00 rows per SM 1.0000 to 1.0091 (of the other forms
  at most 0.9952), while in the three measurements the checkpointed step of
  every form (a BF16 or an FP32 `dw`) took at most 1.0002 of 0.2.19's time at
  630.00 rows per SM and at most 0.9955 from 639.01 to 640.00, so the band
  starts at 631 and up to 630 rows per SM the extra-long forward runs, as in
  0.2.19; every form passed from 1750.01 to 1850.00 (the forward 0.9433 to
  0.9669), and at 2000 `x` and `z` both sliced of 4, 16 and 48 heads and padded
  rows of 4 heads failed, so it ends at 1850.  On VR200 every form passed from
  480.91 to 649.00 (the forward 0.9184 to 0.9746) and at 1000.01 to 1000.08
  (0.9222 to 0.9779), and at 1100 `x` and `z` both sliced of 4 heads failed, so
  it runs from 481 to 1001.  Partial rows (the forward of one form slower than
  the deterministic package's in one run): `x` and `z` both sliced of 4 heads
  at 1750.03 on GB300 and padded rows of 4 heads at 600 on VR200 (and `x`
  sliced of 2 heads at 620.00 on GB300, where this measurement ran
  `fwd_layout_pipe` and 0.2.20 now runs 0.2.19's extra-long forward).
* `x` and `z` both sliced from projections `2 * H * 128 + 16` elements wide, 3
  heads (`SLICED_FEW3_FORWARD_BANDS`, a class of its own from 0.2.20): on B200
  `fwd_layout_pipe` passed at 700.99, 999.99 and 1500.00 rows per SM (the
  forward 0.9750 to 0.9839 of 0.2.19's time), so it runs from 701 to 1500
  where 0.2.19 ran the plain forward (2 heads failed at 1000 and 1500 in
  0.2.19's measurement and keep `STRIDED_FORWARD_BANDS`); on GB300 it passed
  from 640.01 to 699.99 (the forward 0.9248 to 0.9395) and at 1500.02 and
  1599.99 (0.9717 to 0.9735), and at 1749.99 the checkpointed step took 1.0051
  to 1.0060 of 0.2.19's time, so it runs from 640 to 1600.  On VR200 version
  0.2.20 ran `STRIDED_FORWARD_BANDS` for these rows, as 0.2.19 did; version
  0.2.21 gives them a table on `sm_107a` ("What moved" above).
* The same rows of 2 heads (`SLICED_FEW_FORWARD_BANDS`): on GB300
  `fwd_layout_pipe` passed from 640.00 to 700.00 rows per SM (the forward
  0.9287 to 0.9484 of 0.2.19's time; no point below 640 compared
  `fwd_layout_pipe`), so the
  band starts at 640, and at 1500.01 the forward was not faster than 0.2.19's
  beyond noise in a run, so it still ends at 1500.
* `x` of one head broadcast over the heads beside packed `z`
  (`BCASTH_FORWARD_BANDS`; 2, 16 and 48 heads, and 4 and 8 heads on B200
  below 1250): on B200 every form passed at 1200.00 and from 1248.97 to
  1249.00 rows per SM (the forward 0.9599 to 0.9920 of 0.2.19's time), and at
  1150 the forward of 2 heads was not faster than 0.2.19's beyond noise in a
  run, so the band starts at 1200; every form passed from 1500.01 to 1600.00
  (the forward 0.9504 to 0.9893), and at 1750 the checkpointed step of 2 heads
  took 1.0020 to 1.0025 of 0.2.19's time with a BF16 `dw` and 1.0020 to 1.0026
  with an FP32 one, so it ends at 1600.  On GB300 every
  form passed from 1500.01 to 1750.00 (the forward 0.9011 to 0.9203), so it
  ends at 1750 (no point past it was measured; from 640 to 700, 16 and 48
  heads failed, so it still starts at 701).  On VR200 every form passed from
  480.91 to 649.00 (the forward 0.8079 to 0.8780) and from 1500.01 to 2000.00
  (0.8130 to 0.9034), so it runs from 481 to 2000 (no point past 2000 was
  measured).
* Head-major `x` beside `z` sliced from a wider projection
  (`MIXED_FORWARD_BANDS`; 2, 16 and 48 heads, and 3, 4 and 8 heads from 1300):
  on GB300 every form passed from 640.00 to 700.00 rows per SM (the forward
  0.8945 to 0.9514 of 0.2.19's time; no point below 640 compared
  `fwd_layout_pipe`) and from 1250.01 to 1400.00 (0.9339 to 0.9920), and at
  1500 the checkpointed step of 2 heads took 1.0046 to 1.0047 of 0.2.19's time
  with a BF16 `dw` and 1.0041 to 1.0055 with an FP32 one, so it ends at 1400;
  with the band from 640 three release measurements against 0.2.19 found the
  checkpointed step of 2 heads at 639.01 and 640.00 rows per SM above 0.2.19's
  time in 11 of 12 (the two cells in 6 runs) with a BF16 `dw` (at most 1.0029)
  and in 9 of 12 with an FP32 one (at most 1.0050) and at 660.00 up to 1.0042
  with a BF16 one, while that of 16 and 48 heads took at most 0.9924 from
  639.05 to 660.00 and that of every form (a BF16 or an FP32 `dw`) at most
  0.9954 at 679.89 and 680.00 rows per SM (the forward at most 0.9355); a
  fourth found the step of 2 heads at 640.00 1.0032 and 1.0052 of 0.2.19's time
  with a BF16 `dw` and 1.0039 and 1.0030 with an FP32 one in its two runs,
  slower beyond noise in each run (the forward 0.9253 and 0.9248), so the band
  starts at 681 and up to 680 rows per SM the extra-long forward runs, as in
  0.2.19.
* Padded heads, head stride 144 (`PADH_FORWARD_BANDS`; 2, 16 and 48 heads): on
  GB300 every form passed from 640.00 to 700.00 rows per SM (the forward
  0.9141 to 0.9388 of 0.2.19's time; no point below 640 compared
  `fwd_layout_pipe`), so the
  band starts at 640, and at 1500.32 the forward of 48 heads was not faster
  than 0.2.19's beyond noise in a run, so it still ends at 1500.

Version 0.2.17's pipelined
forwards with `x` and `z` loaded with the L2's default policy
(`fwd_keep_pipe`, `fwd_keep_pipe_packed`), measured with its grids (CUDA Graph
replays, CUPTI, cold L2) on packed rows of 1, 16 and 48 heads against the
pipelined forward, made the checkpointed step of either weight gradient faster
and were no slower alone on `sm_100a` at 59 rows per SM (the step 0.960 ..
0.980 of its time) and on `sm_107a` at 9000 and 15000 (the forward and the
step about 0.987 .. 0.990).  On `sm_103a`, where that measurement found the
step at 2000 and 3000 rows per SM 0.991 .. 0.997 of its time, the release
measurement of 0.2.17 found the forward 0.35 % .. 0.55 % slower than 0.2.16's
at 2500 (1 and 16 heads), so `sm_103a` routes no `fwd_keep_pipe`.
A gate sliced from a projection ran the bands of other layouts up to 0.2.16;
measured in 0.2.17 (16 and 48 heads, `z` sliced from a projection
`2 * H * 128 + 16` elements wide) against those forwards, on `sm_100a`
`fwd_layout_pipe` from 700 to 2000 rows per SM made the forward alone 4.5 % ..
8 % faster and `fwd_layout_keep_pipe` at 3000 the forward 3 % and the step
0.3 % .. 0.4 % faster; on `sm_103a` `fwd_layout_pipe` from 700 to 2000 the
forward 4 % .. 8 % faster; on `sm_107a` `fwd_layout_keep_pipe` from 100 to
332 rows per SM the forward 2.5 % .. 10 % faster and from 3000 the forward and
the step faster than the deterministic package's, and `fwd_layout_pipe` from
443 to 2000 every op at the deterministic package's time.  The release
measurement of 0.2.17 against 0.2.16 found `fwd_layout_keep_pipe`'s step
0.2 % .. 0.5 % slower on `sm_100a` from 4000 rows per SM and 0.2 % .. 0.7 %
slower on `sm_103a` from 2500 to 6445 (16 and 48 heads), so its `sm_100a`
band ends at 3000 and `sm_103a` runs the plain forward past 2000; on `sm_107a`
(driver 620.70) it found its step 1.1 % .. 1.9 % slower from 309 to 332 rows
per SM, so its first `sm_107a` band ends at 300 and the mid forward runs from
301 to 442, as in 0.2.16; it found a gate of one head up to 2.2 % slower with
these bands (the forward on `sm_100a` at 3000 and 4000 rows per SM, the step
on `sm_107a` at 300 and 2000), so such a gate runs the bands of other layouts
(from 0.2.18 on `sm_100a` and `sm_103a` those of whole-token rows, above).
Version 0.2.18 ends the extra-long forward's band of a gate of more than one
head sliced from a projection (`PROJECTION_FORWARD_BANDS`) at 599 rows per SM
on `sm_100a` (650 in 0.2.17) and at 629 on `sm_103a` (699), and
`fwd_layout_pipe` runs from there: measured against 0.2.17 (CUDA Graph
replays, CUPTI, cold L2, two runs; 16, 48 and 64 heads with `z` sliced from
a projection `2 * H * 128 + 16` elements wide, and 48 heads with `z` sliced
from one `4 * H * 128` wide), it took at 600 to 650 rows per SM on B200
0.9047 .. 0.9237 of the extra-long forward's time alone and 0.9690 .. 0.9948
of the checkpointed step's (either weight gradient), and at 630 to 699 on
GB300 0.8989 .. 0.9208 and 0.9702 .. 0.9937; below those points the step was
slower (B200: 1.0190 .. 1.0297 of 0.2.17's time at 560 rows per SM, 1.0041
for 64 heads in one run at 580; GB300: 1.0081 .. 1.0085 for 48 and 64 heads
at 600, more below), so each cut lies just below the first point where every
form passed (whose 64 heads, 599.78 rows per SM on 148 SMs and 629.89 on 152,
run `fwd_layout_pipe`).  Version 0.2.19 ended that band at 624 rows per SM on
`sm_103a` (629 in 0.2.18): measured against 0.2.18 on GB300 as above (the same
forms), every form passed from 619.79 to 628.95 rows per SM, while 64 heads
failed at 609.68 and 16 and 48 heads at 600; the release measurement against
0.2.18 (the same forms) found every form passing from 619.05 to 628.95 rows
per SM, and a second release measurement (the same protocol, with
`fwd_layout_pipe` above 619 rows per SM there and every other table as in
0.2.19) found the checkpointed step of 64 heads at 619.79 rows per SM 1.0049 of
0.2.18's time with a BF16 `dw`; both found every form passing from 624.84 (64
heads) and 624.95 (16 and 48 heads) to 628.95 rows per SM, so the cut lies
just below 624.84, the first point of 64 heads past 619.79 (all other points
from 619.05 passed in both).  Version 0.2.20 ends it at 623 rows per SM: its
measurement against 0.2.19 (above) passed every form at 624.00 rows per SM
(16, 48 and 64 heads, and 48 heads of `z` sliced from a tensor four times the
row width; the forward 0.8971 to 0.9134 of 0.2.19's time), and passed them at
619.68 to 620.00 too, but the cut stays above 619.79, where the release
measurement of 0.2.19 found 64 heads slower.  Version 0.2.21 ends the
extra-long forward's band at 579 rows per SM on `sm_100a`, which runs
`fwd_layout_pipe` past it up to 2000, and at 605 on `sm_103a`, which runs
`fwd_layout_flush_pipe` and `fwd_layout_pipe` past it up to 2000 (the table
below); the refined classes of these rows run tables
of their own where they have one ("What moved" above).
On `sm_107a` head-major rows ran `fwd_layout_keep_pipe` at 100 rows per SM
9 % .. 10 % faster alone than the mid forward and made the step 3 % .. 4 %
faster; the release measurement of 0.2.17 against 0.2.16 (driver 620.70)
found their step with it 0.9 % .. 1.3 % slower at 120 rows per SM and with
`fwd_layout_pipe` 0.6 % .. 3.9 % slower from 442 to 1000, so
`fwd_layout_keep_pipe` runs up to 100 rows per SM and past it head-major rows
run the bands of other layouts (the mid forward up to 480, the plain forward
past it).  On `sm_100a` and `sm_103a` neither made the step of head-major rows
faster in that measurement (version 0.2.21 runs `fwd_layout_pipe` for them on
`sm_103a` from 726 to 1100 rows per SM).  The tiny forwards and the short
forward end where beside a kernel holding 16 SMs they still end no later than the deterministic package's
forward as it routes the rows.  The 32-lane tiny forward (`sm_100a` and
`sm_103a`), which has that package's tiny row blocks and so twice as many
CTAs as the tiny forward, ends at 4 rows per SM on `sm_100a`, past which CUDA
Graph replays of back-to-back calls run it up to about 1.5 % slower than the
tiny forward, and at 12 on `sm_103a`, past which, with the rows in L2, it is
slower.  The bands (version 0.2.21; a refined class without an entry for an
architecture runs its parent class's table there, a packed class the table
of packed rows):

| class (rows per SM) | `sm_100a` | `sm_103a` | `sm_107a` |
| --- | --- | --- | --- |
| packed rows (`FORWARD_BANDS`) | 1-4 `l32_tiny`, 5-36 `tiny`, 37-85 `keep_pipe`, 86-160 `mid`, 161-400 `long`, 401-520 `xlong`, 521-700 `flush_pipe`, 701-775 `pipe`, 776-2125 `flush_pipe`, 2126-2375 `pipe`, 2376-3500 `flush_pipe`, past 3500 `pipe` | 1-12 `l32_tiny`, 13-36 `tiny`, 37-240 `mid`, 241-600 `xlong`, 601-6000 `pipe`, 6001-8192 `mid`, past 8192 `pipe` | 1-65 `tiny` (but 17-32 rows `short`), 66-175 `mid`, 176-280 `xlong`, 281-8192 `pipe_packed`, past 8192 `keep_pipe_packed` |
| gate of more than one head sliced from a projection (`PROJECTION_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-579 `xlong`, 580-2000 `layout_pipe`, 2001-3000 `layout_keep_pipe`, past 3000 `fwd` | 1-12 `short`, 13-250 `mid`, 251-605 `xlong`, 606-615 `layout_flush_pipe`, 616-623 `layout_pipe`, 624 `layout_flush_pipe`, 625-627 `layout_pipe`, 628-2000 `layout_flush_pipe`, past 2000 `fwd` | 1-59 `short`, 60-300 `layout_keep_pipe`, 301-442 `mid`, 443-2999 `layout_pipe`, past 2999 `layout_keep_pipe` |
| head-major rows (`HEAD_MAJOR_FORWARD_BANDS`) | as other layouts | 1-12 `short`, 13-250 `mid`, 251-700 `xlong`, 701-725 `fwd`, 726-1100 `layout_pipe`, past 1100 `fwd` | 1-59 `short`, 60-100 `layout_keep_pipe`, 101-480 `mid`, past 480 `fwd` |
| whole-token rows of one head (`SLICED_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-675 `xlong`, 676-700 `layout_xef_pipe`, 701-1500 `layout_pipe`, past 1500 `fwd` | 1-12 `short`, 13-250 `mid`, 251-700 `xlong`, 701-1500 `layout_pipe`, past 1500 `fwd` | as other layouts |
| whole-token rows of more heads (`SLICED_HEADS_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-594 `xlong`, 595-2000 `layout_pipe`, past 2000 `fwd` (no call runs these bands: each refined class `sliced_heads_*` below has its own table here) | 1-12 `short`, 13-250 `mid`, 251-615 `xlong`, 616-619 `layout_pipe`, 620 `xlong`, 621-623 `layout_flush_pipe`, 624-630 `layout_pipe`, 631-900 `layout_flush_pipe`, 901-1170 `layout_pipe`, 1171-1850 `layout_flush_pipe`, 1851-1925 `layout_pipe`, past 1925 `fwd` (no call runs these bands: each refined class `sliced_heads_*` below has its own table here) | 1-59 `short`, 60-409 `mid`, 410 `layout_keep_pipe`, 411-480 `layout_pipe`, 481-500 `layout_flush_pipe`, 501-1100 `layout_pipe`, 1101-1642 `fwd`, 1643 `layout_keep_pipe`, past 1643 `fwd` |
| `x` and `z` both sliced, 2 heads (`SLICED_FEW_FORWARD_BANDS`) | as other layouts | 1-12 `short`, 13-250 `mid`, 251-590 `xlong`, 591-639 `layout_pipe`, 640-1500 `layout_flush_pipe`, 1501-1750 `layout_pipe`, past 1750 `fwd` | 1-59 `short`, 60-479 `mid`, 480-565 `layout_pipe`, past 565 `fwd` |
| `x` and `z` both sliced, 3 heads (`SLICED_FEW3_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-699 `xlong`, 700-1501 `layout_pipe`, past 1501 `fwd` | 1-12 `short`, 13-250 `mid`, 251-638 `xlong`, 639-1675 `layout_pipe`, past 1675 `fwd` | 1-59 `short`, 60-480 `mid`, 481-999 `fwd`, 1000-1050 `layout_keep_pipe`, past 1050 `fwd` |
| `x` broadcast over the heads (`BCASTH_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-700 `xlong`, 701-1050 `fwd`, 1051-1600 `layout_pipe`, past 1600 `fwd` (no call runs these bands: `bcasth_lo` and `bcasth_hi` below have their own tables here) | 1-12 `short`, 13-250 `mid`, 251-700 `xlong`, 701-1487 `layout_flush_pipe`, past 1487 `layout_pipe` | 1-59 `short`, 60-255 `mid`, 256 `layout_keep_pipe`, 257-479 `mid`, 480 `layout_keep_pipe`, past 480 `layout_pipe` |
| head-major `x` beside a sliced `z` (`MIXED_FORWARD_BANDS`) | as other layouts | 1-12 `short`, 13-250 `mid`, 251-619 `xlong`, 620-681 `layout_pipe`, 682-699 `layout_flush_pipe`, 700 `layout_pipe`, 701-1000 `layout_flush_pipe`, 1001-1425 `layout_pipe`, past 1425 `fwd` | 1-59 `short`, 60-410 `mid`, 411-565 `layout_pipe`, past 565 `fwd` |
| padded heads (`PADH_FORWARD_BANDS`) | as other layouts | 1-12 `short`, 13-250 `mid`, 251-619 `xlong`, 620-1501 `layout_pipe`, past 1501 `fwd` | as other layouts |
| other layouts (`STRIDED_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-700 `xlong`, past 700 `fwd` | 1-12 `short`, 13-250 `mid`, 251-700 `xlong`, past 700 `fwd` | 1-59 `short`, 60-480 `mid`, past 480 `fwd` |
| refined class `packed_cont` (`PACKED_CONT_FORWARD_BANDS`) | as packed rows | 1-12 `l32_tiny`, 13-36 `tiny`, 37-240 `mid`, 241-600 `xlong`, 601-2560 `pipe`, 2561-2780 `flush_pipe`, 2781-6000 `pipe`, 6001-8192 `mid`, past 8192 `pipe` | 1-65 `tiny`, 66-175 `mid`, 176-280 `xlong`, 281-825 `flush_pipe_packed`, 826-950 `pipe_packed`, 951-1536 `flush_pipe_packed`, 1537-1643 `pipe_packed`, 1644-1875 `flush_pipe_packed`, 1876-2000 `pipe_packed`, 2001-8192 `flush_pipe_packed`, past 8192 `keep_pipe_packed` |
| refined class `packed_bcast` (`PACKED_BCAST_FORWARD_BANDS`) | as packed rows | as packed rows | as packed rows |
| refined class `projection_w2_lo` (`PROJECTION_W2_LO_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-579 `xlong`, 580-2000 `layout_pipe`, 2001-2375 `layout_znp2_pipe`, 2376-2530 `layout_keep_pipe`, 2531-3000 `layout_znp2_pipe`, past 3000 `fwd` | 1-12 `short`, 13-250 `mid`, 251-605 `xlong`, 606-615 `layout_flush_pipe`, 616-623 `layout_pipe`, 624 `layout_flush_pipe`, 625-627 `layout_pipe`, 628-2000 `layout_flush_pipe`, 2001-2250 `layout_znp2_pipe`, 2251-2780 `fwd`, 2781-3500 `layout_znp2_pipe`, past 3500 `fwd` | as `projection` |
| refined class `projection_w2_hi` (`PROJECTION_W2_HI_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-550 `xlong`, 551-565 `layout_xef_pipe`, 566-579 `xlong`, 580-2000 `layout_pipe`, 2001-2375 `layout_znp2_pipe`, 2376-2780 `layout_keep_pipe`, 2781-3000 `layout_znp2_pipe`, past 3000 `fwd` | 1-12 `short`, 13-250 `mid`, 251-605 `xlong`, 606-615 `layout_flush_pipe`, 616-623 `layout_pipe`, 624 `layout_flush_pipe`, 625-627 `layout_pipe`, 628-2000 `layout_flush_pipe`, 2001-2125 `layout_znp2_pipe`, 2126-2780 `fwd`, 2781-3000 `layout_znp2_pipe`, past 3000 `fwd` | as `projection` |
| refined class `projection_w4_lo` (`PROJECTION_W4_LO_FORWARD_BANDS`) | as `projection` | as `projection` | as `projection` |
| refined class `projection_w4_hi` (`PROJECTION_W4_HI_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-579 `xlong`, 580-2000 `layout_pipe`, 2001-2375 `layout_znp2_pipe`, 2376-2530 `layout_keep_pipe`, 2531-3000 `layout_znp2_pipe`, past 3000 `fwd` | 1-12 `short`, 13-250 `mid`, 251-599 `xlong`, 600-604 `layout_pipe`, 605-606 `xlong`, 607-615 `layout_flush_pipe`, 616-623 `layout_pipe`, 624 `layout_flush_pipe`, 625-627 `layout_pipe`, 628-2000 `layout_flush_pipe`, 2001 `layout_pipe`, past 2001 `fwd` | as `projection` |
| refined class `sliced_w4` (`SLICED_W4_FORWARD_BANDS`) | as `sliced` | as `sliced` | as `sliced` |
| refined class `sliced_rest` (`SLICED_REST_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-599 `xlong`, 600-675 `layout_pipe`, 676-700 `layout_xef_pipe`, 701-1500 `layout_pipe`, past 1500 `fwd` | 1-12 `short`, 13-250 `mid`, 251-590 `xlong`, 591-619 `layout_pipe`, 620-675 `layout_flush_pipe`, 676-1781 `layout_pipe`, past 1781 `fwd` | as `sliced` |
| refined class `sliced_heads_xs_lo` (`SLICED_HEADS_XS_LO_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-594 `xlong`, 595-2000 `layout_pipe`, 2001-2375 `layout_znp2_pipe`, past 2375 `fwd` | 1-12 `short`, 13-250 `mid`, 251-591 `xlong`, 592-620 `layout_pipe`, 621-623 `layout_flush_pipe`, 624-630 `layout_pipe`, 631-900 `layout_flush_pipe`, 901-1170 `layout_pipe`, 1171-1850 `layout_flush_pipe`, 1851-1925 `layout_pipe`, 1926-2309 `layout_znp2_pipe`, past 2309 `fwd` | 1-59 `short`, 60-409 `mid`, 410 `layout_keep_pipe`, 411-480 `layout_pipe`, 481 `layout_flush_pipe`, 482-1113 `layout_pipe`, 1114-1313 `fwd`, 1314-1500 `layout_keep_pipe`, 1501-1519 `fwd`, 1520-1643 `layout_keep_pipe`, past 1643 `fwd` |
| refined class `sliced_heads_xs_hi` (`SLICED_HEADS_XS_HI_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-594 `xlong`, 595-2051 `layout_pipe`, 2052-2375 `layout_znp2_pipe`, 2376-2530 `fwd`, 2531-3499 `layout_znp2_pipe`, past 3499 `fwd` | 1-12 `short`, 13-250 `mid`, 251-599 `xlong`, 600-620 `layout_pipe`, 621-623 `layout_flush_pipe`, 624-630 `layout_pipe`, 631-900 `layout_flush_pipe`, 901-1170 `layout_pipe`, 1171-1850 `layout_flush_pipe`, 1851-1925 `layout_pipe`, 1926-2125 `layout_znp2_pipe`, past 2125 `fwd` | 1-59 `short`, 60-255 `mid`, 256-267 `layout_keep_pipe`, 268-409 `mid`, 410 `layout_keep_pipe`, 411-480 `layout_pipe`, 481-500 `layout_flush_pipe`, 501-1113 `layout_pipe`, 1114-1313 `fwd`, 1314-1500 `layout_keep_pipe`, 1501-1519 `fwd`, past 1519 `layout_pipe` |
| refined class `sliced_heads_pad_lo` (`SLICED_HEADS_PAD_LO_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-594 `xlong`, 595-2000 `layout_pipe`, 2001 `layout_xef_pipe`, 2002-2530 `layout_znp2_pipe`, past 2530 `fwd` | 1-12 `short`, 13-250 `mid`, 251-616 `xlong`, 617-619 `layout_pipe`, 620-623 `layout_flush_pipe`, 624-630 `layout_pipe`, 631-900 `layout_flush_pipe`, 901-1170 `layout_pipe`, 1171-1850 `layout_flush_pipe`, 1851-1925 `layout_pipe`, 1926-2125 `layout_znp2_pipe`, past 2125 `fwd` | 1-59 `short`, 60-409 `mid`, 410 `layout_keep_pipe`, 411-480 `layout_pipe`, 481-500 `layout_flush_pipe`, 501-1113 `layout_pipe`, 1114-1313 `fwd`, 1314-1500 `layout_keep_pipe`, 1501-1519 `fwd`, 1520-1643 `layout_keep_pipe`, past 1643 `fwd` |
| refined class `sliced_heads_pad_hi` (`SLICED_HEADS_PAD_HI_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-594 `xlong`, 595-2051 `layout_pipe`, 2052-3500 `layout_znp2_pipe`, past 3500 `fwd` | 1-12 `short`, 13-250 `mid`, 251-620 `xlong`, 621-623 `layout_flush_pipe`, 624-630 `layout_pipe`, 631-900 `layout_flush_pipe`, 901-1170 `layout_pipe`, 1171-1850 `layout_flush_pipe`, 1851 `layout_pipe`, 1852-1925 `fwd`, 1926-2125 `layout_znp2_pipe`, 2126-2530 `fwd`, 2531-2560 `layout_znp2_pipe`, 2561-2999 `fwd`, 3000-3462 `layout_znp2_pipe`, 3463-6000 `fwd`, past 6000 `layout_znp2_pipe` | 1-59 `short`, 60-255 `mid`, 256-257 `layout_keep_pipe`, 258-409 `mid`, 410 `layout_keep_pipe`, 411-480 `layout_pipe`, 481-500 `layout_flush_pipe`, 501-1113 `layout_pipe`, 1114-1313 `fwd`, 1314-1500 `layout_keep_pipe`, 1501-1519 `fwd`, past 1519 `layout_pipe` |
| refined class `sliced_heads_both_lo` (`SLICED_HEADS_BOTH_LO_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-594 `xlong`, 595-2000 `layout_pipe`, 2001-2530 `layout_znp2_pipe`, past 2530 `fwd` | 1-12 `short`, 13-250 `mid`, 251-590 `xlong`, 591-620 `layout_pipe`, 621-623 `layout_flush_pipe`, 624-630 `layout_pipe`, 631-900 `layout_flush_pipe`, 901-1170 `layout_pipe`, 1171-1850 `layout_flush_pipe`, 1851-1925 `layout_pipe`, 1926-2309 `layout_znp2_pipe`, past 2309 `fwd` | as `sliced_heads` |
| refined class `sliced_heads_both_hi` (`SLICED_HEADS_BOTH_HI_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-594 `xlong`, 595-2050 `layout_pipe`, 2051 `fwd`, 2052-3999 `layout_znp2_pipe`, past 3999 `fwd` | 1-12 `short`, 13-250 `mid`, 251-605 `xlong`, 606-619 `layout_pipe`, 620-623 `layout_flush_pipe`, 624-630 `layout_pipe`, 631-900 `layout_flush_pipe`, 901-1170 `layout_pipe`, 1171-1850 `layout_flush_pipe`, 1851 `layout_pipe`, 1852-1925 `fwd`, 1926-2125 `layout_znp2_pipe`, 2126-2780 `fwd`, 2781-3462 `layout_znp2_pipe`, 3463-5500 `fwd`, past 5500 `layout_znp2_pipe` | 1-59 `short`, 60-256 `mid`, 257 `layout_keep_pipe`, 258-409 `mid`, 410 `layout_keep_pipe`, 411-480 `layout_pipe`, 481-500 `layout_flush_pipe`, 501-1113 `layout_pipe`, 1114-1313 `fwd`, 1314-1500 `layout_keep_pipe`, 1501-1519 `fwd`, past 1519 `layout_pipe` |
| refined class `bcasth_lo` (`BCASTH_LO_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-700 `xlong`, 701-1050 `fwd`, 1051-1600 `layout_pipe`, past 1600 `fwd` | as `bcasth` | as `bcasth` |
| refined class `bcasth_hi` (`BCASTH_HI_FORWARD_BANDS`) | 1-12 `short`, 13-140 `mid`, 141-400 `long`, 401-700 `xlong`, 701-1050 `fwd`, 1051-2075 `layout_pipe`, 2076-2200 `fwd`, 2201-3400 `layout_pipe`, 3401-3900 `fwd`, past 3900 `layout_pipe` | as `bcasth` | as `bcasth` |
| refined class `mixed_lo` (`MIXED_LO_FORWARD_BANDS`) | as `mixed` | as `mixed` | as `mixed` |
| refined class `mixed_hi` (`MIXED_HI_FORWARD_BANDS`) | as `mixed` | 1-12 `short`, 13-250 `mid`, 251-619 `xlong`, 620-680 `layout_pipe`, 681-1001 `layout_flush_pipe`, 1002-1100 `layout_pipe`, 1101-1220 `layout_flush_pipe`, 1221-1425 `layout_pipe`, 1426-1475 `fwd`, 1476-1737 `layout_pipe`, 1738-1987 `fwd`, 1988-2000 `layout_pipe`, 2001-5500 `fwd`, 5501-6000 `layout_znp2_pipe`, past 6000 `layout_xef_pipe` | 1-59 `short`, 60-409 `mid`, 410 `layout_keep_pipe`, 411-565 `layout_pipe`, 566-660 `layout_flush_pipe`, 661-950 `fwd`, 951-1050 `layout_flush_pipe`, past 1050 `fwd` |
| refined class `strided_btok` (`STRIDED_BTOK_FORWARD_BANDS`) | as other layouts | as other layouts | as other layouts |
| refined class `strided_lo` (`STRIDED_LO_FORWARD_BANDS`) | as other layouts | as other layouts | as other layouts |
| refined class `strided_hi` (`STRIDED_HI_FORWARD_BANDS`) | as other layouts | 1-12 `short`, 13-250 `mid`, 251-700 `xlong`, 701-950 `fwd`, 951-1100 `layout_pipe`, past 1100 `fwd` | as other layouts |

The backward bands (`BACKWARD_BANDS`, in order: a call of `rows` rows on a
device of `SMs` SMs runs the first band it fits, a small-row band while
`rows` is at most its count of rows (16 for `bwd_bf16_solo`, 256 for
`bwd_bf16_short`, 512 for the exact tiny backwards), another band while
`rows <= last * SMs` (rows per SM), the last band always; a call with
`compute_grad_weight=False` takes the BF16 bands but the solo band, and on
`sm_107a` the fused band only up to `NODW_BAND_LAST`, 256 rows per SM).
A BF16 weight gradient runs the fused backward past its small-row bands up
to 6000 rows per SM and the repeatable backward past it on `sm_100a` and
`sm_103a` (up to version 0.2.19 the fused backward up to 1000, where the
band-selection measurement found it saving about 3 % or more of the step);
on `sm_107a` the repeatable backward runs past the small-row bands up to 64
rows per SM, the fused backward up to 2000 and the repeatable backward past
it (`SM107A_BF16_REP_LAST`, `SM107A_BF16_FUSED_LAST`; up to version 0.2.19
the fused backward up to 256, where the band-selection measurement found it
saving about 3 % or more of the step, both cuts on the repeatable backward's
waves of 64 rows per SM).  Version 0.2.20 moved the fused band's end by its
measurement against 0.2.19 (CUDA Graph replays, CUPTI, cold L2, two runs on
each GPU; 15 layouts of rows that are not packed and packed rows, 1 to 48
heads): on rows that are not packed from 1100.00 to 6000.00 rows per SM on
B200 the fused backward took 0.9437 to 0.9931 of 0.2.19's time and the
checkpointed step 0.9720 to 0.9976, from 1099.89 to 6000.00 on GB300 0.9382
to 0.9928 and 0.9655 to 0.9974, from 300.00 to 2000.00 on VR200 0.8277 to
0.9778 and 0.9033 to 0.9880; on packed rows below the long cut (up to
2000.11 rows per SM on B200 and 2000.00 on GB300, 1500.00 on VR200) the
backward 0.9564 to 0.9739, 0.9587 to 0.9753 and 0.8250 to 0.9403 and the
step 0.9766 to 0.9885, 0.9777 to 0.9888 and 0.8997 to 0.9716 (no point past
6000 rows per SM, 2000 on VR200, compared the fused backward).  On packed
rows from the long cut it was slower than the long program on B200 and
GB300: at 2560.86 to
2561.00 rows per SM the backward took 1.0152 to 1.0180 of 0.2.19's time on
B200 and the checkpointed step 1.0076 to 1.0096, at 2560.74 to 2561.00 on
GB300 1.0092 to 1.0140 and 1.0054 to 1.0078, and up to 6000 rows per SM it
was faster at no point measured; on VR200 it was no faster at the cut (at
1536.91 to 1537.00 rows per SM the backward took 0.9999 to 1.0051 and the
checkpointed step 1.0013 to 1.0024), though at 1999.92 to 2000.00 the
backward took 0.9755 to 0.9805 and the checkpointed step 0.9902 to 0.9922;
one rule serves every architecture, so on VR200 too the long program keeps
packed rows from the cut.  So packed rows of the last band, and from 0.2.20 of the fused band
(`PACKED_LONG_BANDS`), from `LONG_BACKWARD_ROWS_PER_SM` rows per SM (2560 on
`sm_100a` and `sm_103a`, 1536 on `sm_107a`), and the last band's rows of
other layouts from
`LONG_BACKWARD_STRIDED_ROWS_PER_SM` rows per SM (6145 on `sm_100a` and
`sm_103a`, 4097 on `sm_107a`; not in a call with
`compute_grad_weight=False`), run the repeatable backward's long program
`bwd_bf16_rep_long` in its place.  An FP32 weight gradient runs the repeatable backward `bwd_f32_rep`
past the exact tiny backward's 512 rows on every architecture, but on
`sm_100a` and `sm_103a` since version 0.2.21 the fused backward
`bwd_f32_fused` past 64 and up to 1500 rows per SM (`F32_REP_LAST`,
`F32_FUSED_LAST`), and packed rows of its last band from the same
`LONG_BACKWARD_ROWS_PER_SM` cuts run its long program `bwd_f32_rep_long`.
The fused band follows a measurement against 0.2.19 on the same GPU (B200
and GB300, two runs), which passed it at every point it measured in the band.
Until version 0.2.20 the static backward `bwd_f32` ran past 64 and up to 128
rows per SM there (`F32_REP_LAST`, `F32_STATIC_LAST`), by the band-selection
measurement of the checkpointed training step (a CUPTI kernel timer, cold
L2): the static backward saved about 2 % .. 7 % (B200, `sm_100a`) and 5 % .. 8 % (GB300,
`sm_103a`) of the step past one and up to two of the repeatable backward's
waves of 64 rows per SM (at most 4 CTAs per SM claiming 16-row blocks,
which past one wave take a second round of blocks, where the static
backward's 8 CTAs per SM of 8-row blocks split the rows more evenly); and,
elsewhere where it measured, the repeatable backward made the step as fast
or faster and was faster alone:

| architecture | BF16 weight gradient | FP32 weight gradient |
| --- | --- | --- |
| `sm_100a` | 1-16 rows `bwd_bf16_solo`, 17-256 rows `bwd_bf16_short`, 257-512 rows `bwd_bf16_t512`, up to 6000 rows per SM `bwd_bf16_fused`, past that `bwd_bf16_rep` | 1-512 rows `bwd_f32_t512`, up to 64 rows per SM `bwd_f32_rep`, up to 1500 rows per SM `bwd_f32_fused`, past that `bwd_f32_rep` |
| `sm_103a` | 1-16 rows `bwd_bf16_solo`, 17-256 rows `bwd_bf16_short`, up to 6000 rows per SM `bwd_bf16_fused`, past that `bwd_bf16_rep` | 1-512 rows `bwd_f32_t512`, up to 64 rows per SM `bwd_f32_rep`, up to 1500 rows per SM `bwd_f32_fused`, past that `bwd_f32_rep` |
| `sm_107a` | 1-16 rows `bwd_bf16_solo`, 17-256 rows `bwd_bf16_short`, 257-512 rows `bwd_bf16_t512`, up to 64 rows per SM `bwd_bf16_rep`, up to 2000 rows per SM `bwd_bf16_fused` (a call without the weight gradient up to 256, `NODW_BAND_LAST`), past that `bwd_bf16_rep` | 1-512 rows `bwd_f32_t512`, past that `bwd_f32_rep` |

For example, the FP32 fused band holds 9473 to 222000 rows on a 148-SM
B200 and 9729 to 228000 rows on a 152-SM GB300; the FP32 repeatable bands
hold 513 to 9472 rows and the rows from 222001 on a 148-SM B200 and the rows
from 513 on a 212-SM R200, and packed rows run the FP32 long program from
378880 rows on a 148-SM B200 and from 325632 rows on a 212-SM R200 (as the
BF16 long program does), and other layouts of a BF16 `dw` run the BF16 long
program from 909460 rows on a 148-SM B200 and from 868564 rows on a 212-SM
R200; the BF16 fused band holds 513 to 888000 rows on a
148-SM B200 and 13569 to 424000 rows on a 212-SM R200, where the fused
backward runs packed rows up to 378879 and 325631 rows (the BF16 long
program from 378880 and 325632).

A call with `compute_grad_weight=False` takes the BF16 bands (the short
backward's band from 1 row: no solo program without the weight gradient
ships; on `sm_107a` the fused band only up to `NODW_BAND_LAST`, 256 rows per
SM, and the repeatable band past it, as in 0.2.19) and runs, in
its band module's place, that program built without the weight gradient
(`nodw_module`; `NODW_ROLES`), whose `dx` and `dz` are the bits of the BF16
call that computes the weight gradient at every grid (but in steps 2 and 4,
and on `sm_107a` from 257 to 2000 rows per SM, where that call runs the
fused band: there the repeatable backward's bits, which may differ in their
last bits from the fused backward's):

1. packed rows past the long cut (where `bwd_bf16_rep_long` runs):
   `bwd_bf16_rep_nodw_long`, or, where none is routed, `bwd_bf16_rep_long`
   with `weight_grad` 0;
2. else, on packed rows (`dy`, `x` and `z` of head stride 128 and token
   stride `H * 128`; the call also passes one token of head stride 128 as
   packed rows where this cut is) up to
   `PACKED_SMALL_ROWS_PER_SM[arch]["bwd_bf16"] * SMs` rows (128 rows per SM
   on `sm_100a` and `sm_103a`, no cut on `sm_107a`),
   `bwd_bf16_rep_nodw_strided_packed_small` where routed, in any band that
   routes a program without the weight gradient: its `dx` and `dz` are the
   repeatable backward's bits, which in the one-cluster bands, and on
   `sm_103a` in the fused band, can differ in their last bits from those of
   the call that computes the weight gradient (on `sm_100a` the fused
   band's are the repeatable backward's bits);
3. else `<band>_nodw_strided` where routed and `rows <=
   NODW_STRIDED_ROWS_PER_SM[arch][band] * SMs`;
4. else, on `sm_100a` (since version 0.2.22), `bwd_bf16_rep_nodw_strided`
   (on packed rows `bwd_bf16_rep_nodw_strided_packed`) where routed, for a band
   of `NODW_REP_STRIDED_ROWS_PER_SM` (the fused band) and `rows <=
   NODW_REP_STRIDED_ROWS_PER_SM[arch][band] * SMs`, but not for a call whose
   `x` or `z` is one token broadcast over more than one token with fewer heads
   than `NODW_REP_BROADCAST_MIN_HEADS[arch][band]` (16): the repeatable
   backward's `dx` and `dz` bits;
5. else `<band>_nodw` where routed (the claimed program, or the
   one-cluster program of a small-row band);
6. else `<band>_nodw_strided` where routed;
7. else the band's module with `weight_grad` 0.

Version 0.2.20 runs the fused band of a BF16 `dw` on `sm_107a` up to 2000 rows
per SM, but that of a call without the weight gradient only up to 256, as
0.2.19: with the fused band to 2000 for both calls, the release measurement
against 0.2.19 on VR200 found the fused band's program without the weight
gradient slower than 0.2.19's beyond noise at 290 and 297 of the 422 points it
measured from 256.98 to 2000.00 rows per SM (1.0026 to 1.0342 of 0.2.19's time;
faster at 2 and 8).

In steps 3 and 6 packed rows (`dy`, `x` and `z` of head stride 128 and
token stride `H * 128`, more than one token) run
`<band>_nodw_strided_packed` in the strided
program's place where it is routed: the repeatable band's 128-thread build
on `sm_107a`; in step 4 (`sm_100a`, since version 0.2.22) they run that
build, `bwd_bf16_rep_nodw_strided_packed`.  Other layouts run the
256-thread strided program.

A band has a strided cut where its architecture routes both its strided and
its claimed program for its own rows.  The cuts were measured per
architecture (CUDA Graph replays, cold L2): up to them the strided program
is the faster.  The repeatable band runs only its claimed program in its
own rows on `sm_100a` and `sm_103a` (`sm_100a` routes its strided programs
for the fused band's rows of step 4 only, since version 0.2.22), and
`sm_107a` routes no claimed program, so there the fused and the repeatable
bands run their strided programs at every row count (step 6):

| architecture | `bwd_bf16_fused` | `bwd_bf16_rep` |
| --- | --- | --- |
| `sm_100a` | strided up to 512 rows per SM; past it, since version 0.2.22, the repeatable band's strided program up to 560 rows per SM (but for `x` or `z` one token broadcast over the tokens with fewer than 16 heads); claimed past those | claimed |
| `sm_103a` | strided up to 448 rows per SM, claimed past it | claimed |
| `sm_107a` | strided | strided |

The chunked backwards (the static backward of an FP32 weight gradient on
`sm_100a` and `sm_103a` and the static and the claimed backward of a BF16
weight gradient, which no band runs) cut the rows into 8-row blocks and
the blocks into the chunks of the deterministic backward at 2e989556: `blocks_per_chunk =
max(1, ceil(blocks / 8192))`, `chunks = ceil(blocks / blocks_per_chunk)`, and
launch `min(chunks, 8 * SMs)` CTAs of 128 threads (15616 bytes of dynamic
shared memory each).  The claimed backward lets a CTA slowed by a kernel on
another stream take fewer chunks; the bits do not depend on which CTA runs a
chunk.  The row-claims backwards cut the rows into 16-row blocks and launch
`min(blocks, 4 * SMs)` CTAs (`5 * SMs` for `bwd_bf16_rc_mid`) of 256 threads
(12544 bytes of dynamic shared memory each); past one wave the CTAs claim
blocks from the claim counter, so a CTA that starts late takes fewer blocks.
The fused backward cuts the rows into 16-row blocks and launches
`min(blocks, 4 * SMs)` CTAs of 256 threads (12544 bytes of dynamic shared
memory each), which claim the blocks in chunks when there are more blocks
than CTAs; the bits of `dx` and `dz` do not depend on which CTA runs a block.
The repeatable backwards (BF16 and FP32) and their long programs launch the
same grid of 256-thread CTAs (18176 bytes of dynamic shared memory each),
which claim the blocks in chunks whose rows are fixed by the row count and
the grid, so their bits do not depend on which CTA runs a chunk.
A small-row backward launches one cluster of 16 CTAs whatever the rows: 512
threads each for the exact tiny backward (19584 bytes of dynamic shared
memory each), 256 threads each for the short backward (6144 bytes each); the
solo backward one CTA of 256 threads (18176 bytes), launched without a
cluster.
A strided program without the weight gradient launches `min(blocks,
ctas_per_sm * SMs)` CTAs of its own rule (`backward_ctas`), CTA `b` running
the blocks `b`, `b + grid`, ...: 256-thread CTAs over 16-row blocks, 4 per
SM, and on the repeatable band's packed rows (`sm_107a`; and the build of
packed rows only, `sm_100a` and `sm_103a`) 128-thread CTAs over 8-row
blocks, 8 per SM.  Where `dy`, `x` and `z` hold packed rows
the fused band's strided program and the 128-thread one read each row at
its linear offset, and a CTA of theirs with one block takes no integer
division before its loads; the build of packed rows only takes no stride
test at all.  The claimed, long and
one-cluster programs without the weight gradient launch their band
programs' grids.

## Saved state

The autograd function (`cake_rmsnorm_silu_gate_nondet`) saves `x`, `z` and
`weight` by reference through `save_for_backward`, and `eps` as a Python
float.  It saves no `rstd` and no other intermediate, so beyond its inputs it
keeps 0 bytes, and a non-reentrant checkpointed forward keeps nothing but its
output.  The saved tensors are the caller's own: `x`
and `z` hold `T * H * 128` BF16 values (`T * H * 256` bytes each) and
`weight` 128 BF16 values (256 bytes).  A backward's workspace (below) is not
saved state: no tensor of it is kept by the autograd node.

## Workspace

The static, the fused, the repeatable, the row-claims and the claimed
backwards need a workspace, and so do the claimed and long programs
without the weight gradient (on their band programs' layouts); the
small-row backwards (the solo backward among them) and the strided and
one-cluster programs without the
weight gradient read none, so a call in a small-row band, or with
`compute_grad_weight=False` where its band runs the strided program, uses
no workspace (a workspace passed is checked and left as it is).  The size
does not depend on `compute_grad_weight`.  A workspace is a zero-filled,
contiguous `torch.uint8` CUDA tensor of
`cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes` bytes whatever
`T * H`: 29192 bytes on `sm_100a` and `sm_103a` and 36360 on `sm_107a` (the
largest layout among the architecture's routed backward programs), starting
at a 16-byte aligned address.  These sizes are separate from the saved state
above.  Each program lays its buffers from the start of it
(`workspace_layout`).  A chunked backward (static or claimed) lays three, with
`slots` copies of the integer windows:

| buffer | dtype | elements | byte offset |
| --- | --- | --- | --- |
| `dw_win` (integer windows: `slots` x 7 windows x 128 columns) | u64 | `slots * 896` | 0 |
| `dw_spec` (class words of infinite and NaN partials) | FP32 | 128 | `slots * 7168` |
| `dw_done` (arrival ticket, claim counter) | u32 | 2 | `slots * 7168 + 512` |

A row-claims backward lays two, 2056 bytes in all, and the fused backward
two, 4104 bytes in all (`replicas` 4 and 8):

| buffer | dtype | elements | byte offset |
| --- | --- | --- | --- |
| `dw_sums` (FP32 replicas: `replicas` x 128 columns) | FP32 | `replicas * 128` | 0 |
| `dw_done` (arrival ticket, claim counter) | u32 | 2 | `replicas * 512` |

The repeatable backwards (BF16 and FP32) and their long programs lay three,
18952 bytes in all (the deterministic package's layout):

| buffer | dtype | elements | byte offset |
| --- | --- | --- | --- |
| `acc` (fixed-point digits: 2 x 9 x 128) | u64 | 2304 | 0 |
| `flags` (a flag word a column) | u32 | 128 | 18432 |
| `done` (arrival ticket, claim counter) | u32 | 2 | 18944 |

| program | `sm_100a`, `sm_103a` | `sm_107a` |
| --- | --- | --- |
| `bwd_bf16_short` | none | none |
| `bwd_bf16_t512` | none (`sm_100a`; no program on `sm_103a`) | none |
| `bwd_f32_t512` | none | none |
| `bwd_bf16_fused` | `dw_sums` and `dw_done`, 4104 bytes | `dw_sums` and `dw_done`, 4104 bytes |
| `bwd_f32_fused` | `dw_sums` and `dw_done`, 4104 bytes | `dw_sums` and `dw_done`, 4104 bytes |
| `bwd_bf16_rep`, `bwd_bf16_rep_long`, `bwd_f32_rep`, `bwd_f32_rep_long` | `acc`, `flags` and `done`, 18952 bytes | `acc`, `flags` and `done`, 18952 bytes |
| `bwd_f32` | 4 slots, 29192 bytes | (no program) |
| `bwd_bf16` | (no program) | 5 slots (4 window copies, then the occupancy words), 36360 bytes |
| `bwd_bf16_rc` | `dw_sums` and `dw_done`, 2056 bytes | (no program) |
| `bwd_bf16_rc_mid` | `dw_sums` and `dw_done`, 2056 bytes | (no program) |
| `bwd_bf16_mid` | 4 slots, 29192 bytes | 4 slots, 29192 bytes |
| `bwd_bf16_short_nodw`, `bwd_bf16_fused_nodw_strided` | none | none |
| `bwd_bf16_t512_nodw` | none (`sm_100a`; no program on `sm_103a`) | none |
| `bwd_bf16_rep_nodw_strided`, `bwd_bf16_rep_nodw_strided_packed` | none (`sm_100a`; no program on `sm_103a`) | none |
| `bwd_bf16_fused_nodw` | `dw_sums` and `dw_done`, 4104 bytes | (no program) |
| `bwd_bf16_rep_nodw` | `acc`, `flags` and `done`, 18952 bytes | (no program) |
| `bwd_bf16_rep_nodw_long` | `acc`, `flags` and `done`, 18952 bytes | `acc`, `flags` and `done`, 18952 bytes |

Every launch leaves the whole workspace zero, so one workspace serves every
later call on its stream (any shape, both weight-gradient dtypes, every
backward program of its architecture, CUDA Graph replays) without a reset.
Give each stream that may run a backward at the same time its own workspace.
A buffer that did not come from
`cake_rmsnorm_silu_gate_nondet_train_backward_workspace`, or that anything
else wrote into, must be zeroed with
`cake_rmsnorm_silu_gate_nondet_train_reset_workspace` before its next
backward.  The deterministic package's FP32 workspace is refused with a
`ValueError` that names both workspaces.

Calls without a workspace use one per device, stream and backward program
that takes one (of the size above: 29192 bytes on `sm_100a` and `sm_103a`,
36360 on `sm_107a`; on each stream at most one per such program the
architecture routes: the static, the fused `_fused`, the repeatable `_rep` and `_rep_long`, the row-claims `_rc` and
`_rc_mid` and the claimed `_mid` backwards, and the claimed and long
programs without the weight gradient `_fused_nodw`, `_rep_nodw` and
`_rep_nodw_long`, so a stream that runs calls with and without the weight
gradient in one band keeps one more), kept for the process.  A call that
runs a program without a workspace makes none and uses no reserve: its
unread workspace and weight-gradient parameters get empty tensors made
once per device.  Eager calls with a workspace but without a caller
workspace also keep a reserve per device for CUDA Graph captures: 64
zero-filled workspaces in one allocation (with 256-byte alignment, 29440 bytes
each, about 1.8 MiB, on `sm_100a` and `sm_103a`, and 36608 bytes each, about
2.2 MiB, on `sm_107a`), refilled outside any capture, at most 1024 per device.
A captured call without a workspace takes one from the reserve and keeps it,
so a replay launches no fill kernel: one for its capture and capture stream
when cuda-python is installed (it gives the capture ids), otherwise one per
captured call.  With none ready, the graph zero-fills a workspace of its own.

## Layout of this package

* `__init__.py` -- validation, the workspace views, the stream workspaces and
  the capture reserve, the launches, the autograd `Function` and the entry
  points.
* `cake_jit.py` -- the `MODULES` registry (one record per program; the
  exporter writes the derived fields), `ROUTES`, the row-count routing
  (`FORWARD_BANDS`, `PROJECTION_FORWARD_BANDS`, `HEAD_MAJOR_FORWARD_BANDS`,
  `SLICED_FORWARD_BANDS`, `SLICED_HEADS_FORWARD_BANDS`,
  `SLICED_FEW_FORWARD_BANDS`, `SLICED_FEW3_FORWARD_BANDS`,
  `BCASTH_FORWARD_BANDS`, `MIXED_FORWARD_BANDS`,
  `PADH_FORWARD_BANDS`, the refined classes' tables,
  `PACKED_LAYOUT_FORWARD_BANDS`, `LAYOUT_FORWARD_BANDS`, `LAYOUT_PARENT`,
  `STRIDED_FORWARD_BANDS`, `forward_layout`, `forward_class`,
  `SLICED_MIN_HEADS`, `REFINE_MIN_HEADS`, `REFINE_W4_ROWS`, `BACKWARD_BANDS`,
  `PACKED_LONG_BANDS`,
  `module_for_rows`; without the weight gradient `NODW_STRIDED_ROWS_PER_SM`,
  `PACKED_SMALL_ROWS_PER_SM`, `nodw_module` and the plans it reads,
  `_NODW_PLANS`, read once at import), the backward's chunks and grid (`backward_chunks`,
  `backward_ctas`, `launch_grid`), the workspace layout
  (`workspace_layout`, `workspace_bytes`) and the loader glue.
* `cake_build.py` + `build.json` -- the loader shared by every Cake-exported
  package and this package's build manifest (schema `cake-build/1`).
* `csrc/` -- generated translation units (kernel and tvm-ffi binding per
  program) and `cake_ffi_checks.h`.

The package imports only itself, `torch` and `tvm_ffi`, and, when installed,
cuda-python's `cuda.bindings.runtime` for CUDA Graph capture ids (without it,
each captured call takes its own reserve workspace); the JIT fallback of
`cake_build.py` imports the package's own JIT shim (`_cake_pplx_jit.py`).

## Tests

* `tests/norm/test_cake_rmsnorm_silu_gate_nondet_train.py` -- the package
  alone: every output judged against the PyTorch BF16 naive implementation
  over 32 inputs (see "Accuracy") and the reference's classes in every band,
  run-to-run bits on every path (a `dw` where a fused backward runs, BF16
  or, since 0.2.21 on `sm_100a` and `sm_103a`, FP32: judged on every launch
  instead, and varying; the FP32 fused backward's `dx` and `dz` the same
  bits on every launch), workspaces, CUDA Graphs, routing and
  grids (the pipelined forwards' `y` bits on both of their grids, packed
  and broadcast rows; the classes of `forward_layout` and the refined
  classes of `forward_class`, also as the host gives them to every input
  form; the pipelined forwards of 0.2.17 give the `y` bits of `fwd_pipe`, on
  `sm_107a` of `fwd_pipe_packed`, and `fwd_layout_xef_pipe` and
  `fwd_layout_znp2_pipe` of 0.2.21 those of `fwd_layout_pipe`, on packed,
  projection, head-major, one-token and
  broadcast rows; the FP32 backward's modules on both sides of every cut
  of 0.2.21), the programs without the weight gradient (the `dx`
  and `dz` bits of
  the BF16 call around their strided cut, on packed rows and other layouts
  and at small grids, no workspace for the strided and one-cluster ones,
  CUDA Graph capture included; the build of packed rows only at its cut,
  on one token and at small grids, with the repeatable backward's `dx` and
  `dz` bits and within the naive tier), the solo backward (1 to 16 rows of
  a BF16 weight gradient: the repeatable backward's `dx`, `dz` and `dw`
  bits, fresh and accumulated, in every layout, with no workspace, CUDA
  Graph capture included; a call without the weight gradient runs the
  programs of 0.2.16 at every row count, checked against the bands without
  the solo band), `torch.use_deterministic_algorithms` (the alert where a
  fused backward runs, of either weight-gradient dtype, no alert
  elsewhere).
* `tests/norm/test_cake_rmsnorm_silu_gate_nondet_train_api.py` -- the public
  module: no mode keyword, the alerts, the facade and the backend, the
  workspace refusals, the forward's host plan against 0.2.20's tables, by
  class and by input form, and the backward's host plan against 0.2.20's
  bands, by input form too (the module differs only in the bands 0.2.21
  moved; no device needed), the forward's module on both sides of every cut
  of 0.2.21's tables on every form of every refined class, the gate's tail
  in every forward band (+-0 where a build of the deterministic forward
  runs), and each output judged against the
  PyTorch BF16 naive
  implementation around the forward's bands (packed rows, a gate sliced from
  a projection, head-major rows, whole-token rows of one head and of 4 heads)
  and the backward's bands
  and on the paths of the public module; no comparison with the deterministic
  package.
* `tests/norm/test_cake_rmsnorm_silu_gate_nondet_train_stall.py` -- the speed
  beside kernels resident on other streams (packed rows, a gate sliced from a
  projection, head-major rows and `x` and `z` both sliced of 48 heads).
* `benchmarks/bench_cake_rmsnorm_silu_gate_nondet_train.py` -- timing.
