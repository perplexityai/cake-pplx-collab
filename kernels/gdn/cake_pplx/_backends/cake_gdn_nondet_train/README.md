# Cake non-deterministic GDN chunked training backend (SM100 / SM103 / SM107)

Experimental backend for the forward and backward of packed GDN (scalar-gated
DeltaNet) layers in training: head dimension 128, chunk 64, grouped Q/K heads
(`HV` a multiple of `H`), no context parallelism.  The public entry point is
`cake_gdn_nondet` in `cake_pplx.cake_gdn_nondet_train`.  Every launch is
fixed-order, so every output repeats bit for bit (see Outputs).  The
results are not bitwise equal to those of the deterministic package
`cake_pplx._backends.cake_gdn_det_train`.  The tails this package selects
(the package tail, `tail_g2_f32x` and `tail_g3_f32x`, see Chain) round
`dq` and `dk` to BF16 once, after the FP32 sum of the value heads' partials.
The deterministic package rounds each partial at a value-head group of two,
and at a group of four or more below `PACKAGE_TAIL_MIN_TOKENS_PER_SEQ`,
its threshold of mean tokens per sequence; at a group of three, and at four
or more from that threshold on, it rounds once, as this package does.  The
output and the final state have the deterministic package's bits where the
forward runs that package's kernels (the prep forward, see Chain); where it
runs a forward of its own, on the WY stage's `A` from `wy_a` (the split
forward or the serial A form; a `prep` pin turns both off), they can differ
from its bits.  `dv`, `dg`, `dbeta` and the initial-state gradient have the
deterministic package's bits too after the prep forward, except where the
backward runs the tcgen05 adjoint scan, which rounds `dv2` once on `sm_100a`,
`sm_103a` and `sm_107a`, or takes the adjoint table priced for `dhu_tc2` or
the one-wave split of the adjoint walk (see Chain); after a forward on `A`,
or with such a backward, they can differ from its bits.
In 0.2.13 a backward with a final-state gradient on a route with the
`pv_tf32` walk runs `dhu_tc2_dvl32_pv_tf32_vtape` (the vtape walk), except
at a group of two on a tape that keeps `u` in FP32.  The vtape walk is the
walk program that the deterministic package runs at value-head groups other
than two.  At a group other than two the call also takes, on a host-built
table, that package's adjoint table and form where that table runs the
tcgen05 walk (see Chain).
In 0.2.14 one layout at `H = 8`, `HV = 24` leaves that package's table on
`sm_100a` and `sm_103a`: it takes a split table priced with this package's
warm-up price (see Chain).  Its gradients can differ from that package's
bits.
In 0.2.15 a call with a BF16 `beta` at a value-head group of three on
`sm_100a` and `sm_103a` takes the split forward with its waves on
`fwd_ho_a` where the same call with an FP32 `beta` takes it, except at
`H = 8`, `HV = 24` on GPUs with 152 SMs (see Chain); its outputs then take
that route's bits, with or without a final-state gradient.  In 0.2.16 those
calls at `H = 8`, `HV = 24` on GPUs with 152 SMs take that route too, and
the route issues less host work per call with the same package kernels,
grids, scalar arguments and output bits (one aten fill fewer per call; see
Chain).
On `sm_107a` a call may also take a deeper split table (see Chain); the
outputs that depend on that table can then differ from its bits too.
Accuracy: the tests record each output's error against an FP64 reference
beside the BF16 naive implementation's (`kernels/gdn/tests/cake_naive.py`);
a miss is recorded and does not fail a test.

The facade `cake_pplx.cake_gdn_nondet_train` is a stable API: its entry points
are `@cake_api` functions.  This package, under `cake_pplx._backends`, is its
backend.
SM100 (B200 / GB200), SM103 (B300 / GB300) and SM107 (R200) are the supported
architectures; another device raises `RuntimeError`.  The SM107 libraries need
CUDA 13.5 or newer.  The feature does not
participate in automatic backend selection, autotuning or trace-apply.  Its
libraries are loaded prebuilt from `aot/` when a builder compiled them and
JIT-built by the package's JIT shim (`_cake_pplx_jit.py`) from the sources and
flags `build.json` records otherwise.  The package reads no environment variable.

## Outputs

Every output repeats bit for bit: two identical calls on one device (the same
inputs, arguments, layout and route, plain or under activation checkpointing)
give the same bits, and a second backward into the same leaves adds exactly
the first one's gradients.  No output of this version may vary.  The outputs
need not be bitwise equal to the deterministic package's (see above).  The
tables give the error of each output against an FP64 reference next to the
error of the deterministic package at an earlier development revision
(entry `chunk_gated_delta_rule_det`) on the same inputs.

| output | run to run | FP64 error at the `(2, 6)` pack of 131,071 + 87,531 + 43,385 tokens on B200 (`sm_100a`, 148 SMs), this package / the deterministic package: rel-L2; worst | largest ratio to the deterministic package over 66 cases on B200: rel-L2; worst |
|---|---|---|---|
| `o` | repeats bit for bit | 5.149e-3 / 5.095e-3; 5.706e-3 / 5.783e-3 | 1.012; 1.042 |
| final state | repeats bit for bit | 4.278e-3 / 4.211e-3; 4.599e-3 / 4.591e-3 | 1.018; 1.052 |
| `dq` | repeats bit for bit | 4.879e-3 / 5.100e-3; 5.238e-3 / 5.800e-3 | 1.003; 1.040 |
| `dk` | repeats bit for bit | 5.939e-3 / 6.201e-3; 6.124e-3 / 6.745e-3 | 1.000; 1.028 |
| `dv` | repeats bit for bit | 4.789e-3 / 4.826e-3; 6.202e-3 / 6.272e-3 | 1.009; 1.061 |
| `dg` | repeats bit for bit | 5.954e-3 / 5.888e-3; 6.105e-3 / 5.924e-3 | 1.029; 1.059 |
| `dbeta` | repeats bit for bit | 5.162e-3 / 5.182e-3; 5.439e-3 / 5.375e-3 | 1.015; 1.069 |
| initial-state gradient | repeats bit for bit | 3.531e-3 / 3.518e-3; 3.780e-3 / 3.798e-3 (the pack from a nonzero initial state) | 1.009; 1.036 (over the 15 cases with a nonzero initial state) |

The same measurement on GB300 (`sm_103a`, 152 SMs), GB200 (`sm_100a`, 152 SMs)
and R200 (`sm_107a`, 212 SMs).  GB300 and GB200 give the same figures in every
cell of their columns:

| output | GB300 and GB200: the pack, this package / the deterministic package: rel-L2; worst | GB300 and GB200: largest ratio over 66 cases | R200: the pack | R200: largest ratio over 66 cases |
|---|---|---|---|---|
| `o` | 5.148e-3 / 5.095e-3; 5.847e-3 / 5.969e-3 | 1.012; 1.080 | 5.095e-3 / 5.095e-3; 5.796e-3 / 5.796e-3 | 1.010; 1.080 |
| final state | 4.276e-3 / 4.212e-3; 4.751e-3 / 4.541e-3 | 1.018; 1.086 | 4.212e-3 / 4.212e-3; 4.460e-3 / 4.460e-3 | 1.016; 1.066 |
| `dq` | 4.879e-3 / 5.100e-3; 5.256e-3 / 5.938e-3 | 1.003; 1.014 | 4.823e-3 / 5.101e-3; 5.084e-3 / 5.874e-3 | 1.000; 1.000 |
| `dk` | 5.939e-3 / 6.200e-3; 6.205e-3 / 6.816e-3 | 1.000; 1.067 | 5.904e-3 / 6.200e-3; 6.246e-3 / 6.768e-3 | 0.999; 1.017 |
| `dv` | 4.789e-3 / 4.826e-3; 6.203e-3 / 6.194e-3 | 1.009; 1.078 | 4.731e-3 / 4.825e-3; 5.873e-3 / 6.280e-3 | 1.009; 1.044 |
| `dg` | 5.973e-3 / 5.897e-3; 5.975e-3 / 5.926e-3 | 1.043; 1.188 (see below) | 5.886e-3 / 5.893e-3; 5.759e-3 / 6.199e-3 | 1.043; 1.188 (see below) |
| `dbeta` | 5.164e-3 / 5.181e-3; 5.458e-3 / 5.422e-3 | 1.012; 1.066 | 5.098e-3 / 5.182e-3; 5.428e-3 / 5.587e-3 | 1.012; 1.041 |
| initial-state gradient | 3.533e-3 / 3.516e-3; 3.798e-3 / 3.849e-3 | 1.008; 1.043 (15 cases) | 3.485e-3 / 3.517e-3; 3.782e-3 / 3.782e-3 | 1.008; 1.020 (15 cases) |

rel-L2 is `||out - ref|| / ||ref||` and worst is `max |out - ref| / max |ref|`;
`ref` is an FP64 token-by-token recurrence (FP64 Q/K L2 norm; the gradients
from a hand-written FP64 adjoint, and from autograd on the small layouts,
where the two agree to at most `5.0e-15`), not chunked.  Each figure is the
median over 25 input seeds on the GPU of its column (packed q / k / v head
views of one row, the host-table route, in-kernel L2 norm, scale
`1 / sqrt(128)`, zero initial state except in the initial-state row).  The pack
columns use decays log-spaced per value head from `1e-4` to `1` per token
(times `U[0.5, 1.5)`) and `beta = sigmoid(N(0, 1))`.  The 66 cases are the
three `(2, 6)` packs of the source issue, a 64 x 4,096-token pack and the head
pairs `(16, 48)`, `(8, 24)`, `(4, 12)`, `(2, 6)` and `(1, 3)` at 32,768 tokens
in three sequences, each under three gate regimes (FLA's GatedDeltaNet
initialization, the log-spaced decays, and `logsigmoid(N(0, 1))`); five small
layouts with chunk tails and one-token sequences; adversarial inputs: a
131,072-token sum without decay, slow decay, near-cancellation (repeated and
teacher-forced keys and values with `beta` near 1), heavy-tailed inputs and
concentrated keys, large-norm and zero keys, `beta` near 0, near 1 and near 2
with near-parallel keys, every chunk tail, one-token, empty and 1,500 short
sequences, value bursts, mirrored heads whose `dq` / `dk` are a small
difference, and the unnormalized path; and thirteen of these adversarial
inputs again on the sequence lengths of the pack columns, which B200, GB200
and GB300 run on the split forward (see Chain).  The initial-state row takes
15 more cases that start every sequence from an FP32 state of `0.1 N(0, 1)`:
the three `(2, 6)` packs and the `(8, 24)` pair under the three gate regimes,
and three of the small layouts; its pack figures are the pack columns' layout
and decays from that state.  A ratio is the median of this package's error
over the seeds divided by the median of the deterministic package's error over
the same seeds.  Every case was measured plain and under activation
checkpointing (`torch.utils.checkpoint`, non-reentrant), with the same
figures.  R200 runs the prep forward on the pack (see Chain), so its `o` and
final-state errors there are the deterministic package's.  The split forward
adds no measurable error to the serial one: on B200, over the `(8, 24)` pair
and two of the `(2, 6)` packs (2 to 15 pieces per sequence) under the
log-spaced decays, `logsigmoid(N(0, 1))` and no decay, from a nonzero initial
state (forward only, one seed per case), the split forward's rel-L2 error is
1.000 x that of the serial A form on `o` and 0.998-1.003 x on the final state.
On GB200 and GB300 this version runs some of the 66 cases on other routes
than the build measured here, with other bits: the backward of the `(2, 6)`
pair on GB200 and GB300 and of the `(1, 3)` pair on GB300 on the longer pieces
of `bwd_one_wave_table` (see Chain).  On GB300 this version also runs the
split forward on `fwd_ho_a` where its pieces are 63 to 95 chunks long, which
the build measured here ran on `wy_tc2` (see Chain), with other bits in the
cases that cut such pieces.  The largest-ratio columns and the ratio figures
below were measured on the earlier routes; the pack columns keep their routes.
Every figure of this section was measured with a `fwd_ho_a` that rounded `u`
to BF16; since 0.2.4 it keeps `u` in FP32 (see Chain), so every case that
runs the serial A form or the split forward on `A` has other bits in this
version.

On B200 every ratio is at most 1.069.  On GB300, GB200 and R200 every ratio is
at most 1.1 but one: the ratio of the worst `dg` element on the small `(1, 3)`
layout (seven sequences of 1 to 700 tokens, log-spaced decays), 1.188 over
seeds 0-24.  Over 100 seeds that ratio is 0.981 on GB300 and on GB200, which
give the same bits there (bootstrap 95 % interval 0.88-1.07).  The inputs are
drawn on the host CPU, and the aarch64 hosts of GB300, GB200 and R200 round
the drawn values differently from the x86_64 host of B200, so the same seed
draws other inputs on B200; on the same inputs B200, GB200, GB300 and R200
give the same bits on this layout, and on B200's inputs the ratio is 0.884.
The layout runs the serial A form (see Chain); a `prep` pin, which runs the
prep forward, gives it the deterministic package's `dg` bits.  From a nonzero
initial state every ratio is at most 1.081 on B200.  On GB300, GB200 and R200
one is above 1.1: the rel-L2 of `dg` on the same small layout, 1.130 over
seeds 0-24.  It follows the input draw as the 1.188 does: B200 gives 1.130 on
the aarch64-drawn inputs, and B200, GB300 and R200 give 1.060 on the
x86_64-drawn ones.  Over 100 seeds on GB300 it is 1.011 (bootstrap 95 %
interval 0.93-1.10).

On the `(8, 24)` pair under FLA's initialization (FP32
`beta = sigmoid(N(0, 1))`, an initial state of `0.1 N(0, 1)` and a
final-state gradient, the split forward on 63-chunk pieces), `dg` can miss
the BF16 naive tier, the bar of the tests (`kernels/gdn/tests/cake_naive.py`:
over 32 random draws, the median and the largest of an output's L2 error
against an FP64 reference at most 1.005 times those of PyTorch on the same
BF16 inputs with the same operations in BF16, and its max-norm error at most
1.005 times PyTorch's on at least half of the draws).  It misses by the
median: on the 32 draws from seed 23031 the median of its L2 errors is 1.0175
times the tier's in 0.2.3 on GB300 and on GB200, which give the same bits
there.  GB200 runs this route in 0.2.2 too, so 0.2.2 has the same miss on
GB200 (earlier versions were not measured).  Over 160 draws (five seeds), the
split forward on `fwd_ho_a` and the `wy_tc2` form (0.2.2's route on GB300)
show no systematic difference in the `dg` error per draw (geometric mean of
the per-draw ratio 1.0007, 95 % interval 0.9966-1.0047), and each misses the
tier on about half of the sets of 32 draws (48.9 % and 47.9 % of 20,000
random sets of the 160 draws; at the five seeds `fwd_ho_a` misses on one, the
`wy_tc2` form on two).  Its largest L2 error and its max-norm error meet the
tier at each of the five seeds, and so does every other output.  B200 was not
measured.  These figures are 0.2.3's, whose `fwd_ho_a` rounded `u` to BF16.
In 0.2.13 the backward of this call (a value-head group of three with a
final-state gradient) walks the deterministic package's program on that
package's adjoint table and form (see Chain).  Its verdict on the draws from
seed 23031 under FLA's initialization was not measured.  On the 32 draws from
seed 401 of the tests' accuracy run, on the same pair over 11,000 + 12,000 +
9,768 tokens with an initial state and a final-state gradient, `dg` meets the
tier on B200, GB300 and R200.  Its median L2 error is 1.107 times that of
0.2.12 on B200 and GB300 and 0.999 times on R200.

## Mode rules

The mode is in the name.  No entry takes a `deterministic` keyword: passing
one raises `TypeError`.

| call | runs | under `torch.use_deterministic_algorithms(True)` (strict or `warn_only=True`) |
|---|---|---|
| `cake_pplx.cake_gdn_nondet_train.cake_gdn_nondet` and this package's `cake_gdn_nondet`, `CakeGDNNondetFunction.apply`, `cake_gdn_nondet_train_forward`, `cake_gdn_nondet_train_backward` | this package | runs unchanged: no alert, no warning, no fallback (every launch is fixed-order today) |
| `cake_pplx.cake_gdn_det_train.cake_gdn_det` | the deterministic package | unchanged |

* This package is the non-deterministic route only.  Nothing routes a call
  to the deterministic package and nothing falls back to it: a caller who
  wants the deterministic route calls `cake_pplx.cake_gdn_det_train`.
* PyTorch's deterministic algorithms do not change the route.  Every launch
  of this version is fixed-order, so no call raises PyTorch's alert or warns.
  A later version may add an unordered launch for an output that then may
  vary (see Outputs); that launch raises PyTorch's alert before it runs
  (`RuntimeError`; a `UserWarning` and then the launch under
  `warn_only=True`).
* While `torch.utils.deterministic.fill_uninitialized_memory` is on (its
  default), `torch.use_deterministic_algorithms(True)` makes PyTorch fill
  each new uninitialized tensor (NaN for floating point).  Since 0.2.13 the
  slots of the package tail's workspace take no fill (see Chain), under
  these algorithms too (in this package only; the context-parallel packages
  are those of 0.2.12): the package turns `fill_uninitialized_memory` off
  around their allocation alone and restores it.  Each launch reads only
  slot rows that it has written, so every output keeps its bits.  The
  route does not change, and no call raises an alert.
* The forward tape carries the tag `"mode": "nondet"`.
  `cake_gdn_nondet_train_backward` refuses (`ValueError`) a tape without it,
  such as a tape of the deterministic package.
* The context-parallel packages follow the same rules
  (`cake_pplx.cake_gdn_nondet_train_kcp` and
  `cake_pplx.cake_gdn_det_train_kcp`).

## Opt-in

Import the entry point explicitly; nothing else in `cake_pplx` imports this
package.

```python
from cake_pplx.cake_gdn_nondet_train import cake_gdn_nondet

o, final_state = cake_gdn_nondet(
    q, k, v, g, beta,                    # [B, T, H, 128] / [B, T, HV, 128] bf16; g, beta [B, T, HV]
    scale=None,                          # 1 / sqrt(128) when None
    initial_state=None,                  # [N, HV, 128, 128] fp32 or None
    output_final_state=False,
    cu_seqlens=cu_seqlens,               # packed batch (B == 1): int32 / int64 offsets on the device
    cu_seqlens_cpu=cu_seqlens_cpu,       # the same offsets on the host: host-table route; None: device route
    use_qk_l2norm_in_kernel=True,
)
```

`is_cake_gdn_nondet_train_supported(device=None)` in the same module returns
`True` when the device is an exported target.

Without `cu_seqlens` the `B` sequences have length `T` each.  `g` is
computed in FP32; `beta` is FP32 or BF16 and its gradient comes back in its
dtype.  For a packed batch, `cu_seqlens_cpu` selects the route that builds the
chunk and segment tables on the host; without it the `meta` kernel builds
them on the device.  The device route plans its scans for a bound layout, so
the two routes can pick different plans and agree to rounding, not bitwise.
Under saved-tensor hooks (non-reentrant activation checkpointing, offload)
the device route saves its tables with the forward's other tensors, so
checkpointing drops them with the rest and its replayed forward builds them
again; a plain call keeps them for its backward.

The entry point checks its inputs before the first launch and raises
`ValueError`: every tensor on the device of `q`, `k` of the shape of `q`,
`v`, `g` and `beta` over the tokens of `q`, `HV` a positive multiple of `H`,
`initial_state` of shape `[N, HV, 128, 128]`, `cu_seqlens` a 1-D int32 / int64
tensor with a batch of 1, and `cu_seqlens_cpu` with as many offsets, starting
at 0, not decreasing and ending at the tokens of `q` (an empty sequence is
allowed).  These checks read tensor metadata only; the host offsets are
checked when their layout is first planned.  The device route trusts the values
of `cu_seqlens`, since reading them would synchronize the device.

## Deterministic and non-deterministic routes

Packed GDN training has four Cake modules, one per (mode, parallelism).  Each
facade sits at the top level of `cake_pplx`; its backend package sits under
`cake_pplx._backends`:

| mode | one rank (this API, FLA signature) | context parallel (KCP) |
|---|---|---|
| `det` (deterministic) | `cake_pplx.cake_gdn_det_train` (`cake_gdn_det`) | `cake_pplx.cake_gdn_det_train_kcp` (`cake_gdn_det_kcp`) |
| `nondet` (not bitwise det) | `cake_pplx.cake_gdn_nondet_train` (`cake_gdn_nondet`) | `cake_pplx.cake_gdn_nondet_train_kcp` (`cake_gdn_nondet_kcp`) |

Each backend package is standalone: it imports no other `cake_pplx` package
and ships its own copy of every kernel it shares with another.  Nothing
selects a package implicitly.

This package exports four names at its root:

| name | what it is |
|---|---|
| `cake_gdn_nondet` | the autograd entry point (FLA signature) |
| `CakeGDNNondetFunction` | its autograd Function |
| `cake_gdn_nondet_train_forward` | the forward chain over flattened inputs and one chunk table; returns the tape |
| `cake_gdn_nondet_train_backward` | the backward chain over one forward tape |

The planner and its helpers (`make_options`, `scan_plans`,
`build_chunk_meta`, ...) and the packed-row Function
(`CakeGDNNondetPackedFunction`, see Chain) stay in `cake_chain`.

## Migration

The old names fail at import; there are no aliases.

| old | new |
|---|---|
| `cake_pplx._backends.cake_gdn_train` | `cake_pplx.cake_gdn_nondet_train` (facade), `cake_pplx._backends.cake_gdn_nondet_train` (backend) |
| `chunk_gated_delta_rule(..., deterministic=False)` | `cake_gdn_nondet(...)` |
| `ChunkGatedDeltaRuleFunction` | `CakeGDNNondetFunction` |
| `gdn_chunk_forward(..., deterministic=False)` | `cake_gdn_nondet_train_forward(...)` |
| `gdn_chunk_backward(..., deterministic=False)` | `cake_gdn_nondet_train_backward(...)` |
| package-root re-exports of `cake_chain` internals: `CHUNK`, `FINALIZE_STAGES`, `FULL`, `HEAD_DIM`, `PRESCAN_CONFIGS`, `REG_SCAN_CONFIGS`, `ChainOptions`, `ChunkMeta`, `ScanPlan`, `SegmentTable`, `StageSet`, `StreamGroups`, `build_chunk_meta`, `build_chunk_meta_from_cu_seqlens`, `choose_scan_plan`, `dhu_tc_pricing`, `finalize_stage`, `lpt_sequence_order`, `lpt_walk`, `make_options`, `scan_plans`, `sdt_pricing`, `sequence_groups`, `stage_set`, `two_stream_split`, `use_prep_tma` | `cake_chain.<name>` (same name) |
| `benchmarks/bench_cake_gdn_train.py` | `benchmarks/bench_cake_gdn_nondet_train.py` |

## Chain

The forward takes one of three routes, chosen on the host from the call's
layout, dtypes and alignment, never from tensor contents.  A call on a
host-built table (the host-table route or an equal-length call) with
normalized Q/K at 16-byte aligned bases, FP32 `beta` (the split forward with
its waves on `fwd_ho_a` also a BF16 one at a value-head group of three,
below), a value-head group of at
most three (`WY_A_MAX_GROUP`) and no `prep` pin can take one of the first two,
both on the WY stage's `A` from `wy_a`: one persistent CTA per SM computes
`A = bf16(X)`, `X = (I + L)^-1` of every chunk and value head (a tcgen05
product and TF32x3 merges, within half a BF16 ulp of the FP64 `X`), beside
the prep's bits of the Q/K norms, the gate cumsum and the normalized Q/K.  A
call that neither of the two takes runs the third, the prep forward (below).

* The split forward (`FWD_SPLIT_ARCHS`: `sm_100a`, `sm_103a`), where the
  forward table splits a sequence, no `scan_config` / `segment_chunks` pin
  fixes it and the pieces of the host piece table are at least 48 chunks long
  (`cake_plan.FORWARD_SPLIT_MIN_PIECE`).  The piece table (`cake_plan.pieces`)
  cuts every long sequence into pieces of at most `L` chunks, the smallest `L`
  whose first wave fits one CTA per SM; the one-wave split of the adjoint walk
  (below) reads the same table, except where it takes the longer pieces of
  `bwd_one_wave_table`.  Wave 1 runs the first piece of every split
  sequence from its initial state beside the affine maps `[B | M]` of the
  middle pieces (on a side stream; `streams=1` keeps one stream), the stitch
  gives every piece its start state, and wave 2 runs every other piece.  On
  `sm_100a`, and on `sm_103a` for pieces of at least 63 chunks
  (`FWD_SPLIT_A_MIN_PIECE`), the waves run `fwd_ho_a` and the maps
  `fwd_summary_a`, which form `u` and `w` in the CTA (`fwd_ho_a` keeps `u`
  in FP32, `fwd_summary_a` rounds it to BF16); on shorter `sm_103a`
  pieces (48 to 62 chunks, not measured) `wy_tc2` forms `w` and `u` from `A`,
  and the waves run `fwd_fused` and the maps `fwd_summary`.  Since 0.2.15
  the split forward on `fwd_ho_a` also takes a call with a BF16 `beta` at
  a value-head group of three on `sm_100a` and `sm_103a`
  (`FWD_SPLIT_A_BF16_BETA_ARCHS`, `FWD_SPLIT_A_BF16_BETA_GROUPS`): the
  forward writes an exact FP32 copy of `beta` right before `wy_a`, and the
  launches and the tape read that copy (see the 0.2.15 paragraphs below).
  With a BF16 `beta` the waves on `wy_tc2`'s `w` / `u`, the serial A form
  and value-head groups of one and two are not taken: the prep forward
  runs (0.2.15 also kept it at `H = 8`, `HV = 24` on GPUs with 152 SMs,
  `FWD_SPLIT_A_BF16_BETA_KEEP`, empty since 0.2.16).  Wave 1 stores each
  first piece's end state as its sequence's final state, which is copied
  into the `B` half of the segment state; the first pieces' flags read 0
  from a flag buffer per layout, zeroed once (`SPLIT_A_FLAGS`, see the
  0.2.16 paragraphs below).  Where the
  backward splits its adjoint walk on the same pieces and the device has a
  cost entry that prices it
  (`cake_plan.M_SHARE_COSTS`: B200) at a priced saving of at least
  `cake_plan.M_SHARE_MIN_SAVING` (15 us), the taped forward also keeps the middle
  pieces' maps for the backward's first wave (M-share, `M_SHARE_ARCHS`; see
  below).  The backward of a call with a BF16 `beta` whose final state
  receives a gradient on a kept state (`save_state=True`) does not read
  them (`FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE`).
* The serial A form (`FWD_A_ARCHS`: `sm_100a`, `sm_103a`, `sm_107a`), where
  the forward table splits no sequence: `fwd_ho_a` runs the scan and the
  output on `A`, `qn` and `kn` with one CTA per (segment, value head), forming
  `u = A bf16(beta v)` in FP32 (since 0.2.4; earlier versions rounded it to
  BF16 before the state term joined it) and `w = bf16(A bf16(beta 2^g kn))`
  in the CTA: two launches where the prep forward runs three.  With
  `save_state=False` a backward with a final-state gradient (`PV_TF32` on)
  rebuilds `w`, `h` and `v_new` with `fwd_ho_a` itself, so every output has
  the bits of `save_state=True` (see the 0.2.12 paragraphs below); a backward
  without one, or under `PV_TF32 = False`, rebuilds them with the WY stage,
  which rounds `u` to BF16, so `o` and the final state come from the FP32 `u`
  and the gradients from the BF16 one.  The recomputed forward of a
  non-reentrant checkpoint keeps the tape.  On `sm_107a` (`FWD_A_SERIAL_KEEP`)
  a host table without plan pins keeps the planner's cheapest serial forward
  table where the planner takes a split one, if that serial table prices at
  most 1.10 x the split one and its sequences x `HV` CTAs fill at least 0.65
  of the SMs; this route then runs it.

In 0.2.10 a backward whose final state receives a gradient (a `dht` given to
the backward; under autograd, a gradient that autograd gives the final state)
runs the `pv_tf32` builds of `dhu_tc2_dvl32` and of its tail (the package
tail, `tail_g2_f32x` and `tail_g3_f32x`, each in both `dbeta` forms) on
`sm_100a`, `sm_103a` and `sm_107a` (`PV_TF32`, on by default).  `P_v` reads
one TF32-rounded FP32 copy of `dh`, the scan writes the state terms of `dg`
in FP32 beside `dh`, and the tail reads them in place of its BF16 ones, so
`dv` and `dg` of most such calls meet the BF16 naive tier where 0.2.8 misses
it; the calls listed below miss it, as the 0.2.8 programs do.  Such a call
costs more time.  A call planned on the one-wave split runs its table's split
route on the tcgen05 pass 2 instead (the pre-scan, the stitch, then the
`pv_tf32` walk) where that route serves the table.  0.2.13 then applies its
own rule to the walk, table and form of such a call (see the 0.2.13
paragraphs below).  Every call without a final-state gradient keeps the 0.2.8
programs and launches, and only such calls record or replay a backward plan.
A register scan, the unfused tail, a pinned tail form or a one-wave table
that the split route cannot take keeps the 0.2.8 programs: the fix does not
reach those routes.  A zero gradient that the caller gives counts as a
gradient.  `PV_TF32 = False` turns the rule off.

In 0.2.11 the `pv_tf32` scan also writes the low BF16 word of its FP32 `dv2`
beside the BF16 tape (`dv2_lo`), and the tail adds it on the diagonal before
the `beta` scale, so `dv` and `dbeta` of these calls take other bits than in
0.2.10 and every other output keeps its 0.2.10 bits.  A one-wave table that
the split route cannot take now runs the one-wave walk and its package,
`tail_g2_f32x` or `tail_g3_f32x` tail in the builds that write and add that
word (`dhu_tc2_dvl32_modes_dvlo` and the `_dvlo` tails, `MODES_DV_LO`), with
the same effect on the bits.  `PV_TF32 = False` keeps the 0.2.8 programs on
every call, this route included.

In 0.2.12 the `pv_tf32` walk `dhu_tc2_dvl32_pv_tf32` (the tcgen05 serial
adjoint and the tcgen05 pass 2 of a split table) forms the `k` operand of
`P_v` from the input `k`, as the deterministic package's `pv_tf32` scans do:
each word is the TF32 rounding of `float(k) * rstd_k`, an FP32 product whose
denormals are not flushed, rounded with integer operations that give the bits
of `cvt.rna.tf32.f32` for every FP32 input, NaN included.  The walk reads `k`
in place where its rows are whole heads at a 16-byte aligned base; otherwise
the backward first copies `k` into a contiguous buffer at such a base.  Its
`e` term reads `vn32` where 0.2.11 read the BF16 `v_new` of the tape: before
the walk a new stage, `vn32`, forms `u - w hs^T` (`hs` the chunk's start
state, from `h`) in FP32 per (chunk, value head) from `A`, `v`, `beta`, `w`
and `h`, with `u` in FP32 where the forward kept it so (`fwd_ho_a`: the
serial A form, and the split forward where its waves run `fwd_ho_a`) and
rounded to BF16 elsewhere (the split forward on `fwd_fused` among them), as
the WY stage rounds it.  The walk is a new program under the same stage name.
In 0.2.13 the walk reads `vn32` only at a value-head group of two on a tape
that keeps `u` in FP32 (the serial A form, and the split forward where its
waves run `fwd_ho_a`).  Only such a call runs the `vn32` stage, and the
text on `vn32` below holds in 0.2.13 for such calls alone.  Every other call
on this route walks `dhu_tc2_dvl32_pv_tf32_vtape` (the vtape walk) instead,
the `pv_tf32` walk program that the deterministic package runs at value-head
groups other than two.  Its `e` term reads the tape's BF16 `v_new` (see the
0.2.13 paragraphs below).

Where it runs, `vn32` is a fresh FP32 tensor of 512 B per token and value
head, freed with the backward's other temporaries.  In 0.2.12 it took 128 MiB
over four 4,096-token sequences at `HV = 16`, 96 MiB over 32,768 tokens at
`HV = 6`, and 805,306,368 B (768 MiB) over the `(16, 48)` pair at 32,768
tokens and over the 64 x 4,096-token pack at `HV = 6`.  In 0.2.13 none of the
timed layouts runs `vn32` (Speed against the deterministic package gives the
memory).  Where a backward that runs `vn32` also runs a segmented pre-scan,
`vn32` runs on the caller's stream while the pre-scan and the stitch run on
the side stream, from `VN32_OV_MIN_TILES` (2048) (chunk, value head) tiles
inside a CUDA graph capture and from `VN32_OV_MIN_TILES_EAGER` (4096) outside
one; below those, and without a pre-scan, `vn32` runs first on the caller's
stream.

On the one-wave split of the adjoint walk (`MODES_DV_LO`), every split route
but M-share now walks `dhu_tc2_dvl32_modes_dvlo_slo` in place of
`dhu_tc2_dvl32_modes_dvlo`: a seeded entry (`dht`, or an end adjoint, which
the stitch composes by default and `piece_chain` where a caller selects it
through `ADJOINT_CHAIN_STAGES`) also reads the low BF16 word of its FP32 seed
in its first step and adds its product to `P_v` in FP32.  The rule depends on a
piece's seed alone, so the one-wave and the two-wave forms keep equal bits.
M-share keeps `dhu_tc2_dvl32_modes_dvlo`, its time and its 0.2.11 bits.  This
route reads neither the input `k` nor `vn32`.

In 0.2.12, on the walk and on the one-wave route, `o`, `dq` and the final
state kept their 0.2.11 bits, and `dk`, `dv`, `dg`, `dbeta` and the
initial-state gradient could take other bits than in 0.2.11.  Every call
without a final-state gradient and every call under `PV_TF32 = False` kept
the 0.2.11 programs and bits (the 0.2.8 programs), and `MODES_DV_LO = False`
kept the 0.2.8 programs on the one-wave route.  No other program of this
package changed.  `sm_107a` has neither M-share nor the split forward
(`M_SHARE_ARCHS` and `FWD_SPLIT_ARCHS` hold `sm_100a` and `sm_103a`), so in
0.2.12 the large timed layouts on R200 took `vn32` and the walk.  In 0.2.13
they walk the deterministic package's program on that package's table and
form, without `vn32` (see below).

In 0.2.12 a backward with a final-state gradient (`PV_TF32` on) on a tape
without the state (`save_state=False`) rebuilds `w`, `h` and `v_new` with the
state-producing launches of the forward's own route, on the tape's `A`, `qn`,
`kn`, `g_cs` and `beta32`: the WY stage and `fwd_ho` after the prep forward,
`fwd_ho_a` after the serial A form (with `u` in FP32, which `vn32` reads
where it runs; in 0.2.13 the vtape walk reads the rebuilt `v_new` instead),
and the waves, the summary and the stitch of the split forward.  The
output and the final state that these launches also compute go to scratch
buffers.  Every output of such a call has the bits of the same call under
`save_state=True`.  0.2.11 rebuilt the state with the WY stage and the
register forward scan, where `dq`, `dk`, `dg` and `dbeta` could take other
bits than under `save_state=True`; so against 0.2.11 with `save_state=False`,
`dq` of such a call changes too, to the `dq` of `save_state=True`.  A call
without a final-state gradient, a call under `PV_TF32 = False` and a tape
that does not name its forward route keep the 0.2.11 rebuild and its bits;
`SAME_ROUTE_REBUILD = False` keeps it for every call.  `save_state=False`
still retains less memory than `save_state=True`.  In 0.2.12 the backward
peak of such a call was higher than under 0.2.11's `save_state=False`: on
GB300, over the `(16, 48)` pair at 32,768 tokens and the 64 x 4,096-token
pack, by 384 MiB with packed `q`, `k`, `v` and by 512 MiB with separate
ones.  0.2.13 lowers that peak on these two layouts by 768 MiB on B200 and
GB300 (see Speed against the deterministic package).  It was not measured
against 0.2.11.

`cake_gdn_nondet_train_forward` of a call that outputs the final state
(`tape` and `PV_TF32` on) puts `"k"`, a reference to `k`, in the tape; a tape
without `"k"`, such as one the caller built, runs the walk with `kn` and a
unit `rstd_k` as the operand of `P_v`, as 0.2.11 did.
`cake_gdn_nondet_train_backward` treats a placeholder state entry (every
stride 0: `save_state` off, or no `u` after a forward on the A of `wy_a`) as
absent and rebuilds that state, as the autograd backward does; 0.2.11 read it
as the state.  The autograd forward also saves `k`: a reference to the
caller's `k` (no copy) when the call outputs the final state, records a
backward and `PV_TF32` is on, and a placeholder otherwise, by the
deterministic package's rule (the first pass of a non-reentrant checkpoint
saves it too).  With separate `q`, `k` and `v` the reference keeps `k` alive
until the backward, 256 B per token and key head; with the head views of one
packed row no increase was measured.

A call with a final-state gradient costs more time in 0.2.12 than in 0.2.11.
The timed rows are 13 layouts with an FP32 `beta` and 4 of them with a BF16
`beta`, each with decays log-spaced per value head, an initial state and a
final-state gradient, under the backward, the forward + backward and the
checkpointed step, eager and in a CUDA graph: 102 rows per package (CUPTI GPU
time with a cold L2, both versions interleaved in each of 12 fresh processes
per row; a CUDA graph row is the slowest of the medians of 12 captures).  A
row counts as slower or faster only when both halves of its processes clear
the noise band of a second 0.2.11 install timed in the same processes.  Of
this package's 102 rows, the table counts those that ran slower than 0.2.11
(none ran faster) and gives the median and the largest ratio of the 0.2.12
time to the 0.2.11 time over all 102.  R200 was timed on two nodes.  The
example is this package's backward in a CUDA graph over 131,071 + 87,531 +
43,385 tokens at `H = 2`, `HV = 6` with an FP32 `beta`.  In 0.2.12 it took
another route on each GPU: M-share on B200 (the 0.2.11 programs), the
`dhu_tc2_dvl32_modes_dvlo_slo` walk on GB300, and `vn32` and the walk on
R200.  In 0.2.13 B200 and GB300 keep these routes.  On R200 it runs the
vtape walk on the deterministic package's split table and segment maps (see
the 0.2.13 paragraphs below), without `vn32`.

| GPU | rows slower | median ratio | largest ratio | example: 0.2.11 / 0.2.12 |
|---|---|---|---|---|
| B200 (`sm_100a`) | 72 of 102 | 1.0966 | 1.2222 | 2.6128 / 2.6124 ms |
| GB300 (`sm_103a`) | 77 of 102 | 1.0819 | 1.2257 | 2.3705 / 2.3758 ms |
| R200 (`sm_107a`), node 1 | 100 of 102 | 1.0798 | 1.1895 | 2.4251 / 2.5930 ms |
| R200 (`sm_107a`), node 2 | 102 of 102 | 1.0884 | 1.1993 | 2.4243 / 2.5906 ms |

The largest ratios were on FP32 layouts that run the serial A form, where
`vn32` and the walk ran in series (no pre-scan to overlap): the backward in a
CUDA graph of the `(16, 48)` pair over 11,000 + 12,000 + 9,768 tokens took
2.6556 / 3.2457 ms (0.2.11 / 0.2.12) on B200, and that of the 64 x
4,096-token pack at `H = 2`, `HV = 6` took 2.3907 / 2.9304 ms on GB300,
1.7430 / 2.0733 ms on R200 node 1 and 1.7144 / 2.0560 ms on node 2.  On the
layouts measured (CUPTI, the backward in a CUDA graph), `vn32` took 62.1 to
414.2 us on B200, 29.5 to 390.7 us on GB300 and 17.4 to 238.8 us on R200
node 1, and the walk took 9.2 to 349.9 us more than in 0.2.11.  None of these
layouts runs `vn32` in 0.2.13 (Speed against the deterministic package times
0.2.13 against 0.2.12).  Calls without a final-state gradient ran within the
noise band on all 102 rows on every GPU, and so did calls with one under
`PV_TF32 = False` on both versions, but for one row on R200 node 2: the eager
checkpointed step of the `(16, 16)` pack of four 4,096-token sequences with
an FP32 `beta` ran 13.57 us slower than 0.2.11 (a 16-process re-run:
13.66 us, 95 % interval 7.91 to 19.41 us) with the same kernel time; the
difference is host time between the launches.

With `save_state=False` on both versions the same rows give the table below
(the lowest and the largest ratio over all 102).  On B200 and GB300 the
rebuild after the split forward takes less time than 0.2.11's WY stage and
register scan (the example).

| GPU | rows slower | rows faster | median ratio | lowest / largest ratio | example: 0.2.11 / 0.2.12 |
|---|---|---|---|---|---|
| B200 (`sm_100a`) | 62 of 102 | 24 | 1.0576 | 0.8832 / 1.1573 | 3.8633 / 3.4805 ms |
| GB300 (`sm_103a`) | 65 of 102 | 23 | 1.0522 | 0.8853 / 1.2043 | 3.5215 / 3.1869 ms |
| R200 (`sm_107a`), node 1 | 98 of 102 | 0 | 1.0604 | 1.0122 / 1.1058 | 3.1116 / 3.2237 ms |
| R200 (`sm_107a`), node 2 | 101 of 102 | 0 | 1.0620 | 1.0093 / 1.1097 | 3.1101 / 3.2211 ms |

In 0.2.12 these calls met the BF16 naive tier where 0.2.11 missed it, on
B200, GB300 and R200, with or without an initial state (0.2.13 changes the
first item; see below):

- the prep forward at `G = 2` under a `(64, 1)` `scan_config` pin, with the
  split tcgen05 adjoint (the pin keeps the call off the split forward): the
  largest L2 error of `dg` is 0.9620 to 0.9633 times the tier's (0.2.11:
  1.0068 to 1.0082 times);
- the serial tcgen05 adjoint on two streams at `G = 2`: the largest L2 error
  of `dg` is 0.9700 to 0.9703 times the tier's (0.2.11: 1.2295 to 1.2300
  times), and the same under `save_state=False` (0.2.11 on GB300 and R200:
  1.3762 to 1.3765 times);
- the `MODES_DV_LO` route with an FP32 `beta` at `G = 1` (the package tail):
  the largest L2 error of `dv` is 0.8502 to 0.8504 times the tier's (0.2.11:
  1.0279 to 1.0285 times);
- the `MODES_DV_LO` route with an FP32 `beta` at `G = 4`: the median L2 error
  of `dg` is 0.9992 to 1.0006 times the tier's (0.2.11: 1.0108 to 1.0111
  times).

Some calls on the `pv_tf32` programs or on the `MODES_DV_LO` route still miss
the tier, as they do in 0.2.11.  On B200, GB300 and R200 these are:

- the `MODES_DV_LO` route with an FP32 `beta` at `G = 2` and `G = 3`: `dg`,
  with other bits than in 0.2.11.  Its largest L2 error is 1.0175 to 1.0184
  times the tier's at `G = 2` (0.2.11: 1.0329 to 1.0337 times) and 1.0864 to
  1.0877 times at `G = 3` (0.2.11: 1.0944 to 1.0949 times);
- on B200 and GB300, the `MODES_DV_LO` route under M-share with an FP32
  `beta`: `dg`, with its 0.2.11 bits (those of 0.2.10).  At `G = 2` its
  largest L2 error is 1.070 (B200) and 1.132 (GB300) times the tier's, and on
  GB300 its median L2 error is 1.015 times the tier's and its max-norm error
  meets the tier on 15 of 32 draws; at `G = 3` its largest L2 error is 1.177
  (B200) and 1.196 (GB300) times the tier's.

All hold with or without an initial state.  On the small layout of the
`MODES_DV_LO` items (700, 1,500 and 230 tokens) with an FP32 `beta` and a
final-state gradient, the max-norm error of the forward output `o` meets the
tier on 15 of 32 draws at `G = 2` without an initial state and on 14 of 32
at `G = 4` with or without one; 0.2.11 gives the same bits.  The tests reach
these routes with plan pins or a patched planner on small layouts.  A call
that the fix does not reach keeps the 0.2.8 programs, bits and accuracy,
including the misses of 0.2.8.

0.2.13 adds five switches to `cake_chain`.  Four of them choose the walk,
the table and the form of a backward with a final-state gradient on a route
with the `pv_tf32` walk (the serial tcgen05 adjoint, or the tcgen05 pass 2
of a split table; not the forms of the one-wave split).  The fifth,
`TAIL_WS_ZERO`, sets whether the package tail's slots take a zero fill, for
every call that runs that tail.  The walk depends on the value-head group
`G = HV / H` and on whether the tape keeps `u` in FP32:

* A group other than two runs the vtape walk (`dhu_tc2_dvl32_pv_tf32_vtape`),
  the `pv_tf32` walk program that the deterministic package runs at groups
  other than two.  Its `e` term reads the BF16 `v_new` of the tape, so the
  call runs no `vn32` stage and allocates no `vn32` buffer.  On a host-built
  table the call also takes the deterministic package's adjoint table and
  form for its layout.  That form is that package's serial tcgen05 scan, or
  its split form: the segment maps (below) or the fused pre-scan, the stitch,
  then a pass 2 on the tcgen05 scan.  The call keeps this package's
  two-stream groups of that table and this package's tails.  Plan pins and
  a `dhu_scan` pin act on that table as they act in the deterministic
  package.  A device-built table, and a layout whose table there would not
  run the tcgen05 walk, keep the call's own route, with the vtape walk.
* A group of two on a tape whose `u` the forward rounded to BF16 (a BF16-`u`
  tape: the prep forward, and the split forward where `wy_tc2` forms `w` and
  `u`) runs the vtape walk on its own table and form, with the `pv_tf32`
  build of its tail (`tail_g2_f32x_pv_tf32` by default;
  `tail_g2_f32x_bf16_pv_tf32` with a BF16 `dbeta`).
* A group of two on a tape that keeps `u` in FP32 (an FP32-`u` tape: the
  serial A form, and the split forward where its waves run `fwd_ho_a`) keeps
  the 0.2.12 route: `vn32` and `dhu_tc2_dvl32_pv_tf32`, with their 0.2.12
  bits.

A call planned on the one-wave split that the split route serves leaves the
split first, as in 0.2.12, and then follows this rule.  A one-wave table that
the split route cannot take keeps the `MODES_DV_LO` route.  The forward,
every call without a final-state gradient and every backward whose route has
no `pv_tf32` walk keep their 0.2.12 tables and programs.  Such a route is a
register scan, the forms of the one-wave split, M-share, or a pinned
`tail_g2`, `tail_g3` or `"unfused"` tail.

The deterministic package's table for a layout is the one `dht_plans` gives.
It starts from the planner's tables and the serial-scan rule's adjoint plan
(`SERIAL_SCAN_ARCHS`: `sm_107a`, for a group of two only, so the shipped
switches never reach it).  It then takes the table priced for `dhu_tc2` and,
on `sm_107a`, the deeper tables of `CHAIN_PLAN`.  On `sm_100a` and `sm_103a`
(`TC_PLAN_PRESCAN`) that pricing uses the deterministic package's price of
the pre-scan, except on the layouts of `DHT_WARMUP_FORMS` (0.2.14, below).
In microseconds the price is `fixed` + the longest
pre-scanned segment x `step` x `w`, with (`fixed`, `step`, `co_resident`) =
(10.0, 2.95, 1.55) on `sm_100a` and (25.0, 2.5, 1.55) on `sm_103a`.  `w` is
1 while the pre-scan's CTAs fit one per SM, else `co_resident` x their
rounds at two per SM.  A split table is admitted there only if its
`dhu_tc2` CTAs (segments x `HV`) fit one per SM.  These prices were measured
on B200 and GB300 with per-head decay rates of 1e-4 to 1 per token; they
price the pre-scan of the head that decays most slowly.  Fast decay in every
head ends the pre-scan within a few chunks, so these prices then over-state
the split tables.  `sm_107a` keeps this package's price of the pre-scan
(the pre-scan term of the `dhu_tc2` pricing below), summed as the
deterministic package sums it.  A serial table that the two-stream rule
groups keeps its form, and so does a split table of a group of three whose
segments that rule groups beside the cluster tail (the deterministic
package's rule).  The table is planned at a layout's first such call and
then cached (see the caches of the host-table route below).  The forward
and every call without the gradient keep their tables and their host time.

On the deterministic package's form, a split table of a group of three
whose pass 2 runs on `dhu_tc2_dvl32` forms with `dhu_tc2_dvl32_gm`,
instead of the fused pre-scan, the segment maps that the stitch composes.
`dhu_tc2_dvl32_gm` runs one CTA per (segment, value head) over every segment
but each sequence's first, under the pre-scans' warm-up threshold
(`warmup_log2`).  The maps add the FP32 `dv_local` values where the pre-scan
rounds its tiles to BF16.  Where two CTAs per (segment, value head) fit one
wave of the SMs, `sm_100a` and `sm_103a` run `dhu_tc2_dvl32_gm2`, which
forms each map on two CTAs with the same bits, and `sm_107a` keeps the
fused pre-scan.  Other groups keep the fused pre-scan.  On the timed layouts
(named in Speed against the deterministic package), B200 and GB300 run the
serial walk on `G1h16`, `G4h4`, `P1x16`, `M8`, `M16a` and `U64` in 0.2.13
(0.2.14 changes `M8`, below).  They run
the maps of `dhu_tc2_dvl32_gm2` on `M1` and those of `dhu_tc2_dvl32_gm` on
`M2` and `M4`.  `L2`, `L3` and `L6` take a route without the `pv_tf32` walk
there.  R200 runs `U64` serial; `L2`, `L3`, `L6`, `M16a`, `M8`, `M2` and
`M4` on the maps of `dhu_tc2_dvl32_gm`; and `M1`, `G1h16`, `G4h4` and
`P1x16` on the fused pre-scan.  `R01h8`, the one group of two, runs the
vtape walk on its own split table with the pre-scan.

The vtape walk and `dhu_tc2_dvl32_gm2` are new in this package and run the
deterministic package's programs.  The SASS and resource usage of each equal
that package's build on `sm_100a`, `sm_103a` and `sm_107a`.  Neither
launches with programmatic dependent launch, which the other `dhu_tc2_dvl32`
programs of this package use.  The vtape walk uses no stack and does not
spill.  `dhu_tc2_dvl32_gm2` uses 168 registers, a 16 B stack and 12 B of
spill stores and of spill loads on all three architectures, as the
deterministic package's build of it does.  The package tail's slots no
longer take a zero fill (`TAIL_WS_ZERO`; see the workspace of `"tail"`
below).

All five switches are new in 0.2.13.  The second column gives the value of
each that keeps the 0.2.12 route, the third its shipped value:

| switch | 0.2.12 route | shipped in 0.2.13 | effect |
|---|---|---|---|
| `PV_VN32_GROUPS` | `None` | `(2,)` | the value-head groups whose `pv_tf32` walk reads `vn32` (`None`: every group); a call of any other group runs the vtape walk |
| `PV_VN32_U_FP32_GROUPS` | `()` | `(2,)` | the groups of `PV_VN32_GROUPS` that read `vn32` only on an FP32-`u` tape; on a BF16-`u` tape they run the vtape walk on their own table and form (`()`: `vn32` on every tape) |
| `PV_DHT_FORMS` | `False` | `True` | a call of a group outside `PV_VN32_GROUPS` on a host-built table also takes the deterministic package's adjoint table and form; `False` keeps its own |
| `PV_DHT_KEEP` | `frozenset()` | `frozenset()` | layouts that keep their own route, with the vtape walk, under `PV_DHT_FORMS`; key `pv_dht_key`: (architecture, SMs, `H`, `HV`, sequences, the most chunks of a sequence, chunks) |
| `TAIL_WS_ZERO` | `True` | `False` | `True` creates the package tail's slots with `torch.zeros`; `False` allocates them without a fill |

Together the values of the second column keep every call on the 0.2.12
route, with zeroed slots.  Set the switches before the first backward of a
process.

On the 102 timed rows per GPU with a final-state gradient (decays log-spaced
per value head), no layout ran slower than 0.2.12 beyond the noise band on
the deterministic package's table and form, so `PV_DHT_KEEP` is empty on
every GPU.  Under fast-decaying gates (`logsigmoid(N(0, 1))`) a probe found
four rows slower than 0.2.12 beyond the noise band; Speed against the
deterministic package lists them.

Against 0.2.12 the forward keeps its programs, and `o` and the final state
keep their bits.  The following keep their 0.2.12 programs and bits
(measured on B200, GB300 and R200): every call without a final-state
gradient, every call under `PV_TF32 = False`, every backward with one whose
route has no `pv_tf32` walk, and every group of two on an FP32-`u` tape.
A group of two on a BF16-`u` tape changes `dg` only.  Each such call
repeats bit for bit, across processes too, and `save_state=False` gives it
the bits of `save_state=True`.  A group other than two can take other bits
in its gradients.  No output-by-output comparison with 0.2.12 was recorded
for these calls.  After the prep forward, the measured calls of such groups
have the deterministic package's bits on every output compared, against both
its 0.2.12 and its 0.2.13: 20 of 20 calls on B200 and on GB300 and 36 of 36
on R200.  With `save_state=False` every measured call that takes the
deterministic package's table keeps the bits of `save_state=True` (56 of 56
on B200 and GB300, 68 of 68 on R200).

The tests' accuracy run (the BF16 naive tier against FP64 of Outputs, 32
draws from seed 401) passes for 0.2.13 on B200 (155 calls of the two
packages), GB300 (155) and R200 (147).  No call that meets the tier in
0.2.12 misses it in 0.2.13, and no call that misses it in both is worse than
0.2.12 by more than 1.005 times.  Every miss of 0.2.13 has the same values
in 0.2.12.  These are calls of the deterministic package and calls of this
package whose route has no `pv_tf32` walk, the misses listed above among
them; no call of this package on the vtape walk or on `vn32` misses.  On the
calls that take the deterministic package's table, the median L2 error of
`dg` rises to at most 1.414 times that of 0.2.12, on a serial tcgen05
adjoint at `G = 3` of the tests.  The ratio is 1.209 on the 64 x 4,096-token
pack and 1.110 on the `(16, 48)` pair.  On the `(8, 24)` pair over 11,000 +
12,000 + 9,768 tokens it is 1.107 on B200 and GB300 and 0.999 on R200, which
runs that pair on the maps.  On R200's `L2` and `L6` it is 1.006 and 1.008.
Every other output keeps the error of 0.2.12, and every output of these
calls stays within the tier.  The margin is thinnest on a group of two on a
BF16-`u` tape: the prep forward at `G = 2` under a `(64, 1)` `scan_config`
pin, with the split tcgen05 adjoint.  The largest L2 error of its `dg` is
1.0024 times the tier's on B200 and 1.0011 times on GB300 and R200, against
the limit of 1.005 (0.2.12: 0.9633 and 0.9620 times).  Over the calls of a
group of two on a BF16-`u` tape, the max-norm error of `dg` meets the tier
on at least 23 of 32 draws (0.2.12: 24), and every other output keeps the
error of 0.2.12.

Speed against the deterministic package gives the time and the backward
memory of 0.2.13 against 0.2.12.

0.2.14 changes the table of a backward with a final-state gradient on one
layout of the deterministic package's table and form (a group other than
two on a host-built table, no plan pin), and adds one switch to
`cake_chain`.  The layout is `H = 8`, `HV = 24` over 11,000 + 12,000 +
9,768 tokens in that order (172, 188 and 153 chunks), on `sm_100a` with 148
or 152 SMs (B200, GB200) and `sm_103a` with 152 (GB300)
(`DHT_WARMUP_FORMS`, keyed on architecture, SMs, `H`, `HV` and chunks per
sequence).  There the table priced for `dhu_tc2` takes this package's
warm-up price of the pre-scan in place of `TC_PLAN_PRESCAN` and keeps the
one-round admission: a split table of 128-chunk pieces, two per sequence,
run on the segment maps of `dhu_tc2_dvl32_gm2`, the stitch and the vtape
walk, where 0.2.13 ran the serial walk.  On B200 and GB300, with FP32
`beta` and the state kept, it was faster on every measured row: the
backward, the forward + backward and the checkpointed step, eager and in a
CUDA graph, under fast-decay, initial-training and slow gates, and the
backward under four more regimes up to every pre-scan running its exact
form (B200 166-359 us, GB300 154-320 us).  Of the pinned piece lengths 16,
32, 64 and 128, the backward in a CUDA graph was fastest at 128.  GB200
plans this table as GB300 does (the same SM count) and was not timed.
Every other layout at `H = 8`, `HV = 24`, B300, R200, the direct entry
points on a caller's `ChunkMeta` and device-built tables keep their 0.2.13
routes.

| switch | 0.2.13 route | shipped in 0.2.14 | effect |
|---|---|---|---|
| `DHT_WARMUP_FORMS` | `frozenset()` | `(sm_100a, 148, 8, 24, (172, 188, 153))`, `(sm_103a, 152, 8, 24, (172, 188, 153))`, `(sm_100a, 152, 8, 24, (172, 188, 153))` | (architecture, SMs, `H`, `HV`, chunks per sequence) whose final-state gradient's table takes the warm-up price with the one-round admission |

`frozenset()` keeps every call on the 0.2.13 route.  Set the switch before
the first call of a process.

0.2.15 lets the split forward on `fwd_ho_a` take a call with a BF16 `beta`
at a value-head group of three on `sm_100a` and `sm_103a`, and adds four
switches to `cake_chain` (`FWD_SPLIT_A_BF16_BETA_ARCHS`,
`FWD_SPLIT_A_BF16_BETA_GROUPS`, `FWD_SPLIT_A_BF16_BETA_KEEP`,
`FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE`).  In 0.2.14 every call with a BF16
`beta` ran the prep forward.  Now, at `HV = 3 H`, where the same call with
an FP32 `beta` runs the split forward with its waves on `fwd_ho_a` (pieces
of at least 48 chunks, on `sm_103a` at least 63), the call with a BF16
`beta` runs it too, except at the device forms of
`FWD_SPLIT_A_BF16_BETA_KEEP` (below).  The forward writes an FP32 copy of
`beta` (exact) into its allocation right before `wy_a`, and every launch
and the tape read that copy.  So `o` and the final state have the bits of the same call with that
`beta` in FP32.  The backward runs on that tape as it does after the FP32
call: `u` in FP32, M-share where the call plans it (B200), and under
`save_state=False` with a final-state gradient the state rebuilt on the
split forward's route.  One exception: the backward of a call with a BF16
`beta` whose final state receives a gradient on a kept state
(`save_state=True`) does not read M-share's maps.  It walks the adjoint's
own maps (`dhu_tc2_dvl32_gm`, the plain stitch and the walks of 0.2.14's
backward there).  The forward and its tape are the same either way.  With
a final-state gradient on that kept state, M-share's backward was not
faster on B200: on `L3` it was 17.7 us slower than 0.2.14's, eager, beyond
the noise band (within it in a CUDA graph and in a second run).  Under
`save_state=False` and without states it was faster, and those backwards
keep it.  The backward of a call that outputs the final
state but gives it no gradient keeps M-share too (not timed on its own).
The backward's tails write `dbeta` in BF16 on all these calls, as after the
prep forward.  So programs and bits change on these calls
with and without a final-state gradient.  On the tests' small layouts at `G = 3` with a BF16
`beta` (B200 and GB300, 32 draws), every output of such a call meets the
BF16 naive tier: on the split forward with and without states, in a CUDA
graph, and with M-share on the routes the tests force (the M-share walks
with `PV_TF32` off, the `MODES_DV_LO` walk and tail, the `pv_tf32` split
route).  So does the backward of the exception above on the same forced
plan: the adjoint's own maps with `PV_TF32` off and on the `MODES_DV_LO`
route (its seed_lo walks and tail), eager and checkpointed.  The largest L2
error is at most 0.87 times the tier's (`dg` on that `MODES_DV_LO` route
without M-share).  The serial A
form, the waves on `wy_tc2`'s `w` / `u` (`sm_103a` pieces of 48 to 62
chunks), value-head groups of one and two, `sm_107a`, every call with an
FP32 `beta`, and the deterministic and context-parallel packages keep their
0.2.14 routes.  Of the timed
layouts (Speed against the deterministic package) one changes, on B200,
GB200 and GB300: `L3` (131,071 + 87,531 + 43,385 tokens at `H = 2`,
`HV = 6`) with a BF16 `beta`, in all three states.  Calls with a BF16
`beta` on the layouts of `L2` and `L6`, which are timed with an FP32 `beta`
only, take the route there too, and so do those of the `(8, 24)` pair on
B200 and B300 (148 SMs).  On GB200 and GB300 (152 SMs) every call with a
BF16 `beta` at `H = 8`, `HV = 24` keeps the prep forward
(`FWD_SPLIT_A_BF16_BETA_KEEP`): there the eager checkpointed step of the
`(8, 24)` pair with a final-state gradient on a kept state was slower on
the split forward than on the prep forward beyond the noise band, by 183.6
us on GB300 and 131.5 us on GB200.  The split forward issues more host work per
forward (the copy of `beta`, the fill of the first pieces' flags and the
copy of their end states), and the eager step on those Grace hosts is bound by the host's
issue.  The forward, the forward + backward and the step in a CUDA graph
were faster or within noise there.  0.2.16 removes the fill, keeps the
end-state view in the forward's plan and takes the split forward there
(see the 0.2.16 paragraphs below).

0.2.15 was timed against 0.2.14 with a BF16 `beta` on `L2`, `L3`, `L6`
and `M8` (the `(8, 24)` pair; Both packages at 0.2.12 gives the layouts),
with a final-state gradient (`save_state` on and off) and without states,
eager and in a CUDA graph: decays log-spaced per value head, 12 fresh
processes per row, CUPTI span, cold L2, every arm on one GPU, and a noise
band from a second install of 0.2.14 in the same processes.  B200 ran this
version.  GB300 and GB200 ran the three `(2, 6)` packs on an earlier build
of 0.2.15 whose launches there are this version's; GB200 did not time the
forward alone on `L2` and `L6`.  Every changed row is faster or within
noise: 86 of 96 rows are faster on B200, 60 of 72 on GB300 and 48 of 60 on
GB200.  A cell gives 0.2.15's time over 0.2.14's, from the lowest to the
highest row, and in parentheses the time saved per call; the first three
columns cover all three states.

| GPU, layouts | forward | forward + backward | checkpointed step | backward, final-state gradient, `save_state=True` | backward, final-state gradient, `save_state=False` | backward without states |
|---|---|---|---|---|---|---|
| B200 (`sm_100a`, 148 SMs), `L2` / `L3` / `L6` | 0.571-0.769 (343-605 us) | 0.817-0.917 (342-884 us) | 0.760-0.833 (892-1,482 us) | within noise (-2.3 to +1.5 us) | 0.915-0.962 (143-295 us) | 0.981-0.987 (30-48 us) |
| B200, `M8` | 0.545-0.671 (250-350 us) | 0.812-0.934 (158-564 us) | 0.756-0.949 (162-918 us) | within noise (-1.4 to +0.2 us) | 0.907-0.959 (92-209 us) | within noise (-1.2 to +0.1 us) |
| GB300 (`sm_103a`, 152 SMs), `L2` / `L3` / `L6` | 0.558-0.779 (297-588 us) | 0.813-0.920 (292-840 us) | 0.757-0.872 (538-1,423 us) | within noise (-3.0 to +0.5 us) | 0.916-0.975 (84-265 us) | within noise (-0.6 to +0.4 us) |
| GB200 (`sm_100a`, 152 SMs), `L2` / `L3` / `L6` | 0.583-0.769 (322-582 us; `L3` only) | 0.813-0.921 (293-850 us) | 0.759-0.854 (716-1,428 us) | within noise (-0.5 to +0.2 us) | 0.915-0.975 (88-272 us) | within noise (-0.5 to +0.5 us) |

The backward with a final-state gradient on a kept state runs 0.2.14's
programs on these layouts (on B200's three packs by
`FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE`) and is within noise.  The backward without states is faster on B200's
three packs only, by M-share; B200 plans no M-share on `M8`.  On GB300 and
GB200 every call at `H = 8`, `HV = 24` with a BF16 `beta` keeps 0.2.14's
launches and bits (`FWD_SPLIT_A_BF16_BETA_KEEP`), and its 24 rows are
within noise of 0.2.14 on each (GB300 -0.8 to +11.8 us, GB200 -7.0 to +9.4
us).  On R200 the launches of these four layouts with a BF16 `beta` and
their bits are 0.2.14's, and every timed row is within noise of 0.2.14.
Against the deterministic package, timed in the same processes, no row
above is newly slower beyond the noise band.  0.2.14 was slower on 14 of
B200's changed rows, 10 of GB300's and 6 of GB200's, and 0.2.15 is not.
Slower in both versions are, on GB300 and GB200, the backward without
states of `L3` (eager) and of `L2` (eager and in a CUDA graph), at 1.011 to
1.024 times the deterministic package's time, and the eager forward of `M8`
that outputs the final state (1.044 to 1.047 times), which keeps 0.2.14's
forward there.  On the changed calls the 32-draw BF16 naive tier against
FP64 held on every output on B200 and GB300.  Under compute-sanitizer on
`L3` and `M8`, racecheck and memcheck report nothing on these calls,
initcheck reports the records of 0.2.14's call in its count (the tail, and
on `M8` the vtape walk), and synccheck reports the `fwd_ho_a` class of
Limitations under `save_state=False`.
B300 (`sm_103a`, 148 SMs) was not timed.

| switch | 0.2.14 route | shipped in 0.2.15 | effect |
|---|---|---|---|
| `FWD_SPLIT_A_BF16_BETA_ARCHS` | `()` | `("sm_100a", "sm_103a")` | architectures whose split forward on `fwd_ho_a` also takes a BF16 `beta` |
| `FWD_SPLIT_A_BF16_BETA_GROUPS` | `()` | `(3,)` | value-head groups `HV / H` at which it takes one |
| `FWD_SPLIT_A_BF16_BETA_KEEP` | - | `(sm_103a, 152, 8, 24)`, `(sm_100a, 152, 8, 24)` | (architecture, SMs, `H`, `HV`) at which a BF16 `beta` keeps the prep forward |
| `FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE` | - | `False` | `True` lets the backward of a BF16-`beta` call with a final-state gradient on a kept state read M-share's maps |

`()` in either of the first two switches keeps every call with a BF16
`beta` on the prep forward of 0.2.14.  `frozenset()` in
`FWD_SPLIT_A_BF16_BETA_KEEP` lets every call the first two admit take the
split forward.  Set the switches before the first call of a process.

0.2.16 cuts the host work that the split forward on `fwd_ho_a` issues per
call, and the calls with a BF16 `beta` at `H = 8`, `HV = 24` on GPUs with
152 SMs take that forward too (`FWD_SPLIT_A_BF16_BETA_KEEP` is empty).  No
kernel changes.  On every call that 0.2.15 runs on this route the
package's kernels, their order, grids and scalar arguments, and the output
bits are 0.2.15's; the flag pointer that `fwd_summary_a` and the stitch
take is the new buffer's.  The aten work changes: the fill of the first
pieces' flags (`index_fill_`, one aten launch) leaves each forward and
each state rebuild, and the first call of a layout on a stream adds one
`torch.zeros` launch for its buffer.  The forward and its state rebuild
(`save_state=False` with a final-state gradient) read a flag buffer per
layout, value-head count and caller stream, zeroed once when made
(`SPLIT_A_FLAGS`).  0.2.15 read the pooled buffer of every layout and
filled the first pieces' flags with 0 on each call.  `fwd_summary_a`
writes the flags of the middle pieces only, and the stitch reads those of
the first and middle pieces, so a first piece's flag stays 0.  The saving
is for a layout that repeats: a call whose layout is new makes its buffer.
A recorded forward plan holds that buffer, the view of the pooled
segment state's `B` halves (except under M-share, where the segment state
is the call's own) and the placeholders of the state it does not keep, and
the saved list reuses the forward's placeholders.  The state rebuild forks
and joins its side stream on two events kept per caller stream.  A CUDA
graph capture and a call with `host_cache=False` take fresh workspaces and
keep 0.2.15's steps: the pooled buffer and the fill.
`SPLIT_A_FLAGS = False` restores the pooled buffer, the fill and the view
per call; the plan's placeholders and the rebuild's events stay.  The
tests hold the eager calls (the recording and two replays of the forward's
plan) and the replays of a CUDA graph to the bits of the calls with the
switch off: `o`, the final state and every gradient, with an FP32 and a
BF16 `beta`, without states and with a final-state gradient (`save_state`
on and off), on the side stream and on one stream.  They also hold two
layouts called in turn on one stream with room for one buffer (a replayed
plan reads a buffer that has left the cache, and the state rebuild makes
a new one) and calls with `host_cache=False` to those bits, and check that
the stitch reads only the first and middle pieces' flags on random
layouts.  B200, GB200 and GB300 ran them; R200 does not run the split
forward.

Host time, CUDA events, in the same process: 0.2.15 and 0.2.16 called in
turn, 96 calls each, the median per call.  On GB300 and GB200 (`L3` and
`M8`, FP32 and BF16 `beta`, three states) a forward on this route issues
in 34 to 68 us less.  A checkpointed step (two forwards and a backward)
issues in 80 to 203 us less.  A backward that rebuilds the state
(`save_state=False` with a final-state gradient) issues in 23 to 32 us
less, and the other backwards are unchanged.  The event span of a forward
moves by at most 9 us.  The eager checkpointed step of `M8` waits on the
host, and its event span drops by 45 to 188 us.  On B200 (x86 host, the
same cells) a forward issues in 11 to 35 us less, a checkpointed step in
37 to 97 us less (one of 15 cells read +86 us; the CUPTI phase of the
same cell read -99 us) and a backward that rebuilds the state in 12 to
28 us less.

The `(8, 24)` pair of `M8` with a BF16 `beta` was timed against 0.2.15's
prep forward on GB300 and GB200: decays log-spaced per value head, 12 fresh
processes per row, CUPTI span, cold L2, every arm on one GPU, and a noise
band from a second install of 0.2.15 in the same processes.  No row is
slower beyond the band: 17 of 24 rows are faster on GB300 and 18 of 24 on
GB200.  The eight rows with a final-state gradient on a kept state were
timed again on three more GB300 nodes and on a second GB200 node: each run
found 5 faster, 3 within noise and none slower.  A cell gives 0.2.16's time
over 0.2.15's, from the lowest to the highest row, over the three states.

| GPU | forward | forward + backward | checkpointed step, CUDA graph | checkpointed step, eager | backward, `save_state=False` | other backwards |
|---|---|---|---|---|---|---|
| GB300 (`sm_103a`, 152 SMs) | 0.526-0.707 | 0.807-0.937 | 0.750-0.803 | within noise (-88.3 to +117.0 us) | 0.905-0.956 | within noise (-0.1 to +0.5 us) |
| GB200 (`sm_100a`, 152 SMs) | 0.536-0.698 | 0.807-0.922 | 0.752-0.804 | 0.936 without states; within noise otherwise (-113.2 to +14.2 us) | 0.906-0.954 | within noise (-1.2 to +0.5 us) |

The eager checkpointed step with a final-state gradient on a kept state is
the row 0.2.15 kept the prep forward for.  On GB300 it is within noise at
+117.0 us (95 % interval +49.4 to +184.7 us; the two halves of the 12
processes disagree), and at +36.6 us (-7.1 to +80.3 us), +72.9 us (+35.2
to +110.5 us) and +123.3 us (+15.0 to +231.7 us) on the three more nodes:
within noise in every run, but above 0.2.15 at the median in every run.
On GB200 it is within noise at +14.2 us (-12.9 to +41.2 us) and +12.2 us
(-27.7 to +52.2 us).  On every run it is faster than the deterministic
package or within noise of it.  0.2.15's split forward was
+183.6 us (+160.8 to +206.4 us) on GB300 and +131.5 us on GB200 there.
The gap of this row depends on the node: in other runs 0.2.15's split
forward took +125 to +301 us more than the prep forward there on the
GB300 nodes timed and +131 to +171 us on GB200, and 0.2.16 cuts about
110 us of it, so the row stays near the noise band.
Against the deterministic package, timed in the same processes, every row
of the pair is faster or within noise; the eager forward that outputs the
final state, 1.048 to 1.056 times that package's time under 0.2.15 in
those processes (1.044 to 1.047 in the 0.2.15 timings above), is 0.607 to
0.738 times.

| switch | 0.2.15 route | shipped in 0.2.16 | effect |
|---|---|---|---|
| `SPLIT_A_FLAGS` | - | `True` | the split forward on `fwd_ho_a` and its state rebuild read a flag buffer per layout, zeroed once, in place of the first pieces' fill per call |
| `FWD_SPLIT_A_BF16_BETA_KEEP` | `(sm_103a, 152, 8, 24)`, `(sm_100a, 152, 8, 24)` | `frozenset()` | (architecture, SMs, `H`, `HV`) at which a BF16 `beta` keeps the prep forward |

Set the switches before the first call of a process.

In 0.2.17 a CUDA graph capture on `sm_100a` and `sm_103a` takes the split
forward on shorter host-plan pieces down to 10 chunks
(`cake_plan.FORWARD_SPLIT_GRAPH_MIN_PIECE = {"sm_100a": 10, "sm_103a": 10}`,
where eager calls keep `cake_plan.FORWARD_SPLIT_MIN_PIECE = {"sm_100a": 48,
"sm_103a": 48}` because eager forward + backward and checkpointed steps on
short pieces are host-issue bound).  Inside a capture, host issue leaves the
replay, so `sm_103a` also runs the split forward on `wy_a`'s `A` across
short pieces (`FWD_SPLIT_A_GRAPH_MIN_PIECE = {}`), which admits BF16 `beta`
at `HV = 3 H` (`M4`, `M2`, `M1`) as well as FP32 `beta` (`M4`, `M2`, `M1`,
`G1h16`).  In the graph-only short-piece band (`length < FORWARD_SPLIT_MIN_PIECE`),
value-head groups in `PV_VN32_U_FP32_GROUPS` (`G = 2`, e.g., `R01h8`) keep
the W form (`u` in BF16) so a backward with a final-state gradient stays on
`pv_tf32` instead of walking `vn32`.  The split tables for captured graphs
are prepared alongside the host table cache (`ChunkMeta.fwd_split_graph` in
`_FORWARD_SPLITS`) so a capture preceded by warm-up copies no host tables
into the graph; eager calls, `sm_107a`, deterministic and KCP routes are
unchanged.  Because captured calls on `10..47`-chunk pieces run the split
forward while eager calls on the same inputs run the prep forward, graph
and eager outputs differ in floating-point rounding on those cells (within
the BF16 naive tier vs FP64).

| switch | 0.2.16 route | shipped in 0.2.17 | effect |
|---|---|---|---|
| `cake_plan.FORWARD_SPLIT_GRAPH_MIN_PIECE` | - (48) | `{"sm_100a": 10, "sm_103a": 10}` | shortest piece (chunks) that runs the split forward inside a CUDA graph capture; `{}` restores 0.2.16 |
| `FWD_SPLIT_A_GRAPH_MIN_PIECE` | - (`sm_103a`: 63) | `{}` | shortest piece (chunks) that runs the A-form split forward inside a CUDA graph capture (`G` in `PV_VN32_U_FP32_GROUPS` keeps the W form below `FORWARD_SPLIT_MIN_PIECE`) |

Set the switches before the first call of a process.

In 0.2.5 `wy_a` is built from newer kernel source under the same program
name: each compute warp owns the ring slots of its parity.  Routes, launch
records and output bits are those of 0.2.4.

In 0.2.11 `wy_a`, `fwd_ho`, `fwd_ho_vh2` (on every architecture), `fwd_fused`
and `dhu_tc2_dvl32_gm` are built from newer kernel source under the same
program names: the first four add memory-ordering fences
(`fence.proxy.async.shared::cta`), and `dhu_tc2_dvl32_gm` reworks its warp
vote.  Routes, launch records and output bits are those of 0.2.10.

In 0.2.13 the other programs of this package are built again from their
kernel source under the same program names.  Where that source changes, the
SASS and resource usage on `sm_100a`, `sm_103a` and `sm_107a` are those of
0.2.12.  Their routes, launch records and output bits are those of 0.2.12,
except for the calls that the 0.2.13 paragraphs above move.

On the shapes of the speed table below, `sm_100a` (B200, GB200) and `sm_103a`
(GB300) run the split forward on `fwd_ho_a` on the three `(2, 6)` packs and
the `(8, 24)` pair (63-chunk pieces); on all four GPUs the 64 x 4,096-token
pack and the `(16, 48)` pair run the serial A form.  The pairs `(4, 12)`,
`(2, 6)` and `(1, 3)`, whose pieces are shorter than 48 chunks, every other
timed shape on R200, and every call outside the two routes above run the prep
forward: the prep (Q/K L2 norm, gate cumsum), the tcgen05 WY stage and the
forward scan fused with the output (`fwd_ho`).  The prep stages the Q/K
tiles by TMA with one CTA per (chunk, key head) (`prep_tma`), except where that
grid needs a second, short wave: with `slots = 6 x SMs` and
`CTAs = chunks x H`, the plain prep runs for `slots < CTAs <= 2.5 x slots`
(`sm_100a`, `sm_103a`; `sm_107a` has no plain-prep band and runs `prep_tma`
for every grid), and
for Q or K not 16-byte aligned.  Both preps give the same bits.  The WY stage
runs `wy_tc2`: the chains and outputs of `wy_tc` (the same bits) with a
64-column TMEM accumulator and packed shared-memory operands, so five CTAs fit
on an SM where `wy_tc` fits four.  A long sequence can be
split into segments: a pre-scan and a stitch then give every segment its start
state.  On `sm_107a`, a forward scan of one launch whose `segments x HV` CTAs
take at most half the SMs runs `fwd_ho_vh2`: two CTAs per segment and value
head, each the scan and output of one half of the value columns (the same
bits).  The backward runs the adjoint scan, either `dv_local` plus a register
scan or, on a serial plan, the tcgen05 scan with `dv_local` fused (`dhu_tc2`),
which a host-side cost rule selects on the host-table route.  A host-built
table can instead take the one-wave split of the adjoint walk (below), and a
backward with a final-state gradient can take the deterministic package's
table and form (the 0.2.13 paragraphs above).  On
`sm_100a`, `sm_103a` and `sm_107a` (`DVL32_ARCHS`) the tcgen05 scan runs as
`dhu_tc2_dvl32`: it adds the FP32 `dv_local` values to `dv2`, so `dv2` rounds
to BF16 once, where `dhu_tc2` rounds `dv_local` first (B200: 0.990-0.995 x
`dhu_tc2`).  On that route a
split `(64, 1)` plan runs the second pass of its adjoint scan on `dhu_tc2`,
from the stitched segment states, where a second cost rule prices it at most
0.95 of `dv_local` plus the register pass and, on `sm_100a`, at least 40 us
cheaper; its pre-scan then computes the `dv_local` tiles of its chunks itself,
so no `dv_local` stage runs.  That pre-scan (`dhu_pre_dvl_r64k1`) keeps its
`dv_local` tile in BF16 in the segment map: an operand rounding, not a rounded
partial sum of an output.  Its FP32-tile form `dhu_pre_dvl32_r64k1` ships but
is not routed (`PRE_DVL32_ARCHS` is empty): on B200 it cost up to 1.2 % of the
backward on the split plans of slow-decay gates.  The two pass-2 forms give the
same bits on `dhu_tc2` and can give other bits on `dhu_tc2_dvl32`.  In
0.2.13 the split pass 2 of a backward with a final-state gradient at a group
of three on the deterministic package's form follows the segment maps of
`dhu_tc2_dvl32_gm` or `dhu_tc2_dvl32_gm2`, which add the FP32 `dv_local`
values, except where `sm_107a` keeps the fused pre-scan (above).  On a
host-built table without plan pins, this package may also replace the
planner's adjoint table (priced for the register scans) by the table priced
for `dhu_tc2` itself: the serial table or a `(64, 1)` split table of any
segment length.  That table is priced as the makespan of one CTA per
(segment, value head) times the `dhu_tc2` step time plus the pre-scan and
stitch terms.  The table of a backward with a final-state gradient at a
group other than two prices its pre-scan as the deterministic package does
(above).  It takes that table
when it saves at least 10 us and 5 % of the priced adjoint pass (on `sm_107a`
at least 2 us, with no percentage floor, `TC_PLAN_SELECT`), and runs it on
`dhu_tc2`; a serial table that the two-stream rule groups keeps its form.
On `sm_107a` (`CHAIN_PLAN`) each direction may then take a deeper `(64, 1)`
split table (more segments than the chosen table), priced for the chain that
runs it (`fwd_ho` for the forward, `dhu_tc2` for the adjoint) with R200 step
times and fitted split costs, when it saves at least 2 us and prices at most
0.95 of the chosen table; a forward table that runs `fwd_ho_vh2` is priced at
0.75 of its `fwd_ho` chain time (measured on R200), so such a table can keep
its form; a serial table that
the two-stream rule groups keeps its form, and `sm_100a` / `sm_103a` keep their
tables.  On `sm_100a`, `sm_103a` and `sm_107a` (`SPLIT_R_FORM`) a value-head
group of three with its cluster tail also keeps the planner's `(64, 1)` split
adjoint table when the `dhu_tc2` pricing runs its pass 2 and the two-stream rule
groups its segments (the R form below; the deterministic package's table and
groups).
Elsewhere the forward table is the planner's, except the split forward's
piece table and the serial table of `FWD_A_SERIAL_KEEP` (see above).  A
different table changes the bits of the outputs that depend on it (other
segment boundaries), and a forward on `wy_a`'s `A` changes the bits of every
output, so the deterministic package's bits need its tables and its forward:
pin `scan_config` / `segment_chunks` and `prep`.  In 0.2.13 a backward with
a final-state gradient at a value-head group other than two, on a route with
the `pv_tf32` walk, takes that package's adjoint table, form and walk on a
host-built table, with or without plan pins (pins act on that table as they
act in that package), where that table runs the tcgen05 walk.  After the
prep forward the measured calls of this kind have its bits (see the 0.2.13
paragraphs above).  Then one of six tails computes `dq`, `dk`, `dv`, `dg`
and `dbeta`.  The device's architecture, and the call's value-head group
`G = HV / H` select one that rounds `dq` / `dk` once (the cluster tail of
`G = 2` and `G = 3`, the package tail of every other group, at every size),
and the `tail` keyword pins any of them:

| tail | selected for | `dq` / `dk` rounding | run to run |
|---|---|---|---|
| `"tail"`: one tcgen05 kernel per (chunk, value head), a workspace slot per value head, the last CTA of a (chunk, key head) sums the slots | `G` other than 2 and 3 | the value heads' FP32 partials summed in value-head order, one BF16 rounding after the FP32 L2-norm pullback | bitwise |
| `"tail_g2_f32x"`: one two-CTA cluster kernel per (chunk, key head), the CTAs exchange their FP32 partials over distributed shared memory | `G = 2` | as `"tail"` (the same bits) | bitwise |
| `"tail_g3_f32x"`: as `"tail_g2_f32x"` with three-CTA clusters | `G = 3` | as `"tail"` (the same bits) | bitwise |
| `"tail_g2"`: the deterministic package's two-CTA cluster kernel | a pin at `G = 2` | each value head's partial rounded to BF16, summed in a fixed order (the deterministic package's bits) | bitwise |
| `"tail_g3"`: the deterministic package's three-CTA cluster kernel (at `G = 3` that package runs `tail_g3_f32x`) | a pin at `G = 3` | each value head's partial rounded to BF16, summed in a fixed order | bitwise |
| `"unfused"`: `dqkwg`, the WY pullback and the finalize | a pin | as `"tail_g3"` | bitwise |

The cluster tails are the same on `sm_100a`, `sm_103a` and `sm_107a`
(`CLUSTER_TAILS` holds them per architecture; `sm_103a` and `sm_107a` take
those of `sm_100a` until they are measured there).  On B200 (the tail kernels
alone) `tail_g3_f32x` is 1.024-1.034 x `tail_g3` on the `(2, 6)` production
rows and 1.034-1.051 x on the smaller head pairs, where `"tail"` is
1.073-1.081 x `tail_g3` from 3,782 (chunk, value head) CTAs on and 0.99-1.006 x
at 1,539-3,078 CTAs; `tail_g2_f32x` is 1.014-1.036 x `tail_g2`, which measured
16-19 % faster than `"tail"` at `G = 2` (B200 and GB300).

The cluster tails `tail_g2_f32x` and `tail_g3_f32x` read `v` and write `dq`,
`dk` and `dv` through token-row strides.  When `q`, `k` and `v` are the head
views of one packed BF16 row that requires grad (`row.split((H * 128, H * 128,
HV * 128), -1)`, each viewed as `[B, T, heads, 128]`) and the call's tail is
one of them, the row is the autograd input (`CakeGDNNondetPackedFunction`):
the backward allocates one gradient row and the tail writes `dq`, `dk` and
`dv` into its head views, so no concatenation runs.  Any other layout, another
tail, or a row that records no gradient takes `CakeGDNNondetFunction`, with
the same bits.  The forward reads `v` in place there too: `wy_tc2` and
`fwd_ho_a` take its token pitch (`_v_rows`, the deterministic package's
rule); a `v` whose pitch they cannot take is copied once into contiguous rows.

The package tail runs at every size, so `dq` / `dk` round once on small
calls too.  There it can be slower than `"unfused"` in the backward: the two
tie at 2048 (chunk, value head) CTAs on B200; on GB300 the backward time ratio
`"tail"` / `"unfused"` is 1.02 at 1024 CTAs (`G = 1`) and at 512 (`G = 4`); on
an R200 board with 216 SMs (not the 212-SM R200 of the tables in this file)
`"tail"` is faster from 1024 CTAs on.

The tests judge every tail like the other forms (FP64 reference, BF16 naive
implementation beside it).  `dv`, `dg` and `dbeta` have one writer each and
the same bits in every tail of a call without a final-state gradient.  With
one, a pinned `tail_g2`, `tail_g3` or `"unfused"` has no `pv_tf32` build and
keeps the 0.2.8 programs on this package's table.  `dv`, `dg` and `dbeta`
are the deterministic package's bits where the forward and the adjoint run
as that package's do (see above).  In 0.2.13 the adjoint of a backward with
a final-state gradient at a value-head group other than two does so by
default on a host-built table, on a route with the `pv_tf32` walk (see the
0.2.13 paragraphs above).

The workspace of `"tail"` holds one 64 KiB FP32 slot per (chunk, value head)
of a launch, written before it is read, and one 32-bit arrival counter per
(chunk, key head).  The counters are created zero (`torch.zeros` on the
launching stream) and every launch leaves them zero, so a later launch needs
no memset.  Since 0.2.13 the slots take no fill (`TAIL_WS_ZERO = False`).
They are allocated with `torch.empty`, also under
`torch.use_deterministic_algorithms(True)` (see Mode rules).  The last CTA
of a (chunk, key head) reads only the slot rows that each CTA of that tile
writes in the same launch before it takes its ticket, so every output keeps
its bits.  0.2.12 created the slots with `torch.zeros`, as
`TAIL_WS_ZERO = True` does, and a captured backward ran that fill on every
replay of its graph.  The chain keeps one workspace per (device, stream of
the launch) with `host_cache=True` (a fresh one per call otherwise), and
launches the chunk table in segments of at most
`TAIL_WORKSPACE_TILES // HV` chunks (4096 slots, 256 MiB; at least one
chunk), in stream order.  Calls on different streams take different
workspaces.  A CUDA graph capture takes its own workspace instead of the
pooled one of its stream: fresh buffers from the graph's memory pool, with
the slots unfilled and the counters zeroed inside the capture.  Replay one
captured graph at a time, not concurrently with itself.  A value-head group
of one uses no workspace.

The autograd backward of a host-table or equal-length call with
`host_cache=True` and the kept tape is planned before it launches.  Its first
call for a layout, stream and set of arguments (the q / k and value head
counts among them) records its launches, the gradients it allocates and its
stream switches.  Later calls replay that record: the saved tensors, `do` and
the new gradients fill its slots, and every other argument is a pooled
workspace of the stream, a chunk table of the layout or a scalar.  The record
holds no tensor of a call.  A replay needs the same stream, saved tensors and
a `do` of the recorded shapes, strides, dtypes and 16-byte base alignment (a
saved-tensor hook such as `torch.autograd.graph.save_on_cpu` can change them;
a strided or unaligned `do` is first copied, as the general path copies it),
no final-state gradient, the stream's pool tables and the module tables the
record was made with; otherwise the call runs the general path and records
again.  A replay makes the same launches as the general path, so the bits
are the same.  A backward inside a CUDA graph capture neither replays nor
records a plan (a plan's launches read the pooled workspaces of its stream):
it runs the general path on the capture's own workspaces.
`cake_chain.BWD_PLAN = False` keeps every call on the general path.

The autograd forward of a host-table or equal-length call with
`host_cache=True` is planned the same way, with or without the kept tape
(`cake_gdn_nondet_train_forward` always runs the general path).  Its first
call for a layout, stream, tape mode and set of arguments records its
allocations and views, the PyTorch operations it runs between its launches
(input copies and casts, the split forward's index fills, selects and
copies), its launches, its stream switches and the event records and waits
between its streams.  A checkpoint's first pass, which keeps no tape, and its
recompute have separate records.  Later calls replay that record: their `q`,
`k`, `v`, `g`, `beta` and `initial_state` and the tensors they allocate fill
its slots, and every other argument is a pooled workspace of the stream, a
chunk table of the layout, the cached identity walk or a scalar.  The record
holds no tensor of a call.  A replay needs inputs of the recorded shapes,
strides, dtypes and 16-byte base alignment, the same inputs given as one
tensor (such as `k` given as `q`), and the stream's pool tables and side
stream, the cached tables and the module tables and settings the record was
made with; otherwise the call runs the general path and records again.  A
replay makes the general path's allocations, PyTorch operations, launches and
event records and waits in the same order on the same streams, and it leaves
the caller's current device and stream as the general path does.
A call whose steps the record cannot hold runs the general path, and so do
the later calls of its key.  A forward inside a CUDA graph capture neither
replays nor records a plan: it runs the general path on the capture's own
workspaces.  A call with a host `q` (its first launch refuses it) runs the
general path too.
`cake_chain.FWD_PLAN = False` keeps every forward on the general path.

On the host-table route the long sequences start first.  The tables list the
sequences by chunk count, longest first (ties in the caller's order); every
chunk keeps its token offset, the initial-state rows are gathered into that
order and the final state and the initial-state gradient come back in the
caller's order.  The forward scan also walks its segments longest first.  Each
CTA computes what it computes in the caller's order, so `lpt=False` changes
the order of the work, not the results.  The device route keeps the caller's order.

A serial scan runs one CTA per (sequence, value head) with one CTA per SM, so
its last round can leave SMs idle.  On the host-table route such a scan can
run as two contiguous groups of sequences.  With `n` sequences, `HV` value
heads and `SMs` multiprocessors, `idle(c) = ceil(c / SMs) x SMs - c` counts the
idle slots of `c` CTAs; `k` in `[1, n)` minimizes `idle(k x HV)` (ties to the
larger `k`).  The scan is split only if `idle(k x HV) < idle(n x HV)`; a scan
with `n < 2` or `n x HV <= SMs` is never split.  The groups follow the table
order (longest first unless `lpt=False`).  The adjoint `dhu_tc2` scan of a
value-head group of two runs the first `k` sequences on the caller's stream,
then their fused tail while a side stream scans the rest; so does the scan
beside the cluster tail of a group of three on `sm_100a` and `sm_103a`
(`TWO_STREAM_SERIAL_G3_ARCHS`, the deterministic package's rule).  The prep
forward runs `wy_tc` and `fwd_ho` of the first `n - k` sequences on the side
stream; once that `wy_tc` is done, the caller's stream runs those of the last
`k`.  The serial A form does not group: it runs its two launches on the
caller's stream.  On
`sm_100a`, `sm_103a` and `sm_107a` (`SPLIT_R_FORM`) the `dhu_tc2` pass 2 of a
split adjoint table beside that tail runs the same way over its segments (`n`
segments, the first `k` on the caller's stream).  On B200
(`ONE_ROUND_TAIL_DEVICES`: `sm_100a` with 148 SMs) a serial adjoint scan of
one round that fills more than half of the SMs, whose sequences end at
different steps, can also fork before the walks: the shortest sequences walk
on the side stream and run their tail there, on the SMs that the longer walks
leave idle (the same CTAs and bits).  The side
stream is a stream of PyTorch's pool with the device's greatest priority, one
per caller stream; it is forked from the caller's stream with events and joined
before the stage returns (also when a launch raises), so the call can be
captured in a CUDA graph (warm it up first, like any captured call).  Every
other tail runs on the caller's stream.
`streams=1` keeps every launch on the caller's stream.

The host-table route caches device tables between calls: a layout's chunk and
segment tables, its split tables (the split forward's and the adjoint walk's)
and the identity walk of the forward scan.  Since 0.2.13 it also caches the
device tables of the deterministic package's adjoint table of a backward with
a final-state gradient, with its segment-map entries, under a key of their
own.  The plan of that table, with its two-stream groups, is kept for at most
256 layouts, least recently used out first, with `host_cache=True` and
outside a CUDA graph capture.  With `host_cache=False` each such call plans
the table again and takes its device tables from the cache.  A table is
written on the stream of the call that builds it, and an eager call on
another stream waits for that write (an event recorded after it) before its
launches read the table; a hit on a layout's tables covers its adjoint split
tables too, which only the backward (and its replayed plan) reads.  A CUDA
graph capture does not cache the tables it builds, since they are written
only when the graph replays.  It reads the cached tables without waiting, so
their writes must be done when the capture starts (`torch.cuda.graph`
synchronizes the device first), and keeps them for the life of the process,
since every replay reads them.  The device synchronization covers only work
queued before the capture: while one thread captures calls of this package,
another thread's call on the same device that builds a table must have its
stream synchronized before the capture reads that layout.  A capture also
takes its own workspaces instead of the pooled per-stream ones, and neither
its forward nor its backward replays or records a plan.

The one-wave split of the adjoint walk runs on `sm_100a`, `sm_103a` and
`sm_107a` (`ADJOINT_SPLIT_ARCHS`), on a host-built table without plan or
`dhu_scan` pins:

* Its pieces are those of the split forward's piece table
  (`cake_plan.pieces`), except where wave 1 runs on the caller's stream on a
  device of `ONE_WAVE_TABLE_DEVICES`: there the backward may take the longer
  pieces of `bwd_one_wave_table`, at which every piece fits one wave (the
  streams below).  It runs where `adjoint_split_pricing` prices it below
  the serial table, both at their full cost with the cost entry of the device
  (`adjoint_split_costs`: the entry of `ADJOINT_SPLIT_DEVICE_COSTS` for the
  architecture and SM count, else that of `ADJOINT_SPLIT_COSTS`); the price
  does not depend on the gates.  `cake_plan.ADJOINT_FORMS` fixes the backward
  form of a device and head shape where a measurement decided it: `nosplit`
  keeps the planner's tables without the split, whose pre-scans skip the
  steps the warm-up cut allows (GB200, H 1 / HV 3).  A backward with a
  final-state gradient at a value-head group other than two whose route
  there reaches the tcgen05 walk takes the deterministic package's table
  instead (Chain).
* Wave 1 walks the last piece of every sequence from the final-state gradient
  (`dhu_tc2_dvl32_modes`) beside the affine maps `[B | M]` of every piece but
  each sequence's first (`dhu_tc2_dvl32_gm`, under the pre-scans' warm-up
  threshold: where a piece's decay from its start falls below it, the map
  keeps the chunks up to there and its `B` alone).  The stitch then composes
  the end adjoint of every other piece, and wave 2 walks those pieces from
  them, the first piece of each sequence storing the initial-state gradient.
  Every chunk's walk is the serial walk's from its end adjoint, which the
  split computes up to the stitch's rounding (3xBF16 split products, about 16
  mantissa bits per step)
  and the warm-up bound.
* M-share: where the taped split forward kept the middle pieces' maps
  (`M_SHARE_ARCHS`, priced by `cake_plan.M_SHARE_COSTS`, which has an entry
  for B200 only), wave 1 computes no maps: it walks the middle pieces from
  zero for their start adjoints on the side stream beside the last pieces'
  walks, which store theirs; after the join the stitch composes the end
  adjoints with the forward's `M^T` (`stitch_mt`) and wave 2 runs, both on the
  caller's stream.  The backward of a call with a BF16 `beta` whose final
  state receives a gradient on a kept state does not read those maps
  (`FWD_SPLIT_A_BF16_BETA_DHT_M_SHARE`): its wave 1 computes the maps
  (above).
* Streams without M-share: the maps, the stitch and wave 2 run on the side
  stream beside the last pieces' walks, every launch bound before the fork.
  Where the shorter of wave 1's two launches costs at most the entry's `fork`
  (the host's fork and join: 65 us on GB200, `sm_100a` with 152 SMs, and on
  every `sm_103a` device, measured on GB300; 0 elsewhere), or with
  `streams=1`, every launch runs on the caller's stream, maps first.  Where
  every piece fits one wave beside the others (pieces x `HV` at most the SMs,
  `ONE_WAVE_SPLIT_ARCHS`), the maps, the stitch and one walk of every piece
  run on the caller's stream.  The three stream forms give the same bits.
  Where the `fork` rule puts wave 1 on the caller's stream (`streams=1` does
  not enter this rule) and the pieces do not fit one wave, the maps, the last
  pieces' walks, the stitch and the other walks run in series, two walks of
  about a piece each.  There a device of `ONE_WAVE_TABLE_DEVICES` (`sm_100a`
  and `sm_103a` with 152 SMs: GB200 and GB300, where it was measured)
  lengthens the pieces to the smallest length at which every piece of every
  value head fits one wave (`bwd_one_wave_table`, an empty sequence counting
  one piece) and runs the one-wave form on them, where `adjoint_split_pricing`
  prices it no higher than the series (`one_wave_len`).  The longer pieces
  change the bits (other piece bounds).  B300 (`sm_103a` with 148 SMs, not
  measured) keeps the piece table.

## Speed against the deterministic package

`benchmarks/bench_cake_gdn_nondet_train.py` times this package against
`cake_pplx._backends.cake_gdn_det_train` (both package entries, no
facade) on its rows, packs, head pairs
and group shapes (ABBA order, CUDA events, the L2 flushed before every call),
prints the stages each backward launched, and lists at the end every shape and
boundary where this package is slower than the other arm by more than the sum
of the two spreads.

The table gives the time of the deterministic package over this package's
(above 1: this package is faster), from a separate measurement: CUPTI GPU time
with a cold L2, the median of each process's samples, the mean over four fresh
processes in ABBA order (on R200 the four processes ran at once, one on each of
four GPUs of one node), PyTorch 2.14.1 on its CUDA 13.0 runtime inside a CUDA
13.4 development container, every arm on the same GPU (on GB200 every process
bound to the GPU-local Grace socket).  B200, GB200 and GB300 ran a build with
this version's kernels, routes and bits, except the backward of the `(2, 6)`
pair on GB200 and GB300 and of the `(1, 3)` pair on GB300, which this version
runs on the longer pieces of `bwd_one_wave_table` (see Chain), and the split
forward of the `(8, 24)` pair on GB300, which this version runs on `fwd_ho_a`
instead of the `wy_tc2` form (see Chain), with other bits; R200 ran an
earlier build whose
routes and plans on these rows, and bits under two of the three gate regimes,
are this version's.  Every build of the table ran a `fwd_ho_a` that rounded
`u` to BF16, which this version keeps in FP32 (see Chain).  The deterministic
package is that of one development revision (on R200 another revision with
the same package).  It is not the accuracy baseline of Outputs: it
carries that package's later kernel and table changes, and the deterministic
package that ships beside this version differs from it in host code only.  A
cell gives the geometric mean over 30 rows, the lowest and the highest row,
and the rows below 1.  The rows are the three `(2, 6)` packs and the 64 x
4,096-token pack of Outputs, the `(16, 48)` pair (twice, in two rows) and the
pairs `(8, 24)`, `(4, 12)`, `(2, 6)` and `(1, 3)` at 32,768 tokens, each under
the three gate regimes of Outputs.

| boundary | B200 (`sm_100a`, 148 SMs) | GB200 (`sm_100a`, 152 SMs) | GB300 (`sm_103a`, 152 SMs) | R200 (`sm_107a`, 212 SMs) |
|---|---|---|---|---|
| forward | 1.237 (0.998-1.480; 1 row below 1) | 1.340 (1.000-1.795; none) | 1.320 (0.986-1.807; 3 rows) | 1.116 (1.002-1.465; none) |
| backward | 1.076 (0.955-1.218; 8 rows) | 1.079 (0.987-1.201; 5 rows) | 1.068 (0.979-1.191; 5 rows) | 1.129 (0.977-1.383; 2 rows) |
| forward + backward | 1.132 (0.959-1.271; 5 rows) | 1.172 (0.978-1.332; 3 rows) | 1.158 (0.966-1.327; 3 rows) | 1.140 (0.995-1.353; 2 rows) |
| checkpointed step (two forwards and the backward) | 1.138 (1.005-1.336; none) | 1.171 (0.982-1.301; 1 row) | 1.166 (1.011-1.290; none) | 1.088 (0.978-1.252; 6 rows) |

Every row below 1 is under the `logsigmoid(N(0, 1))` gate or FLA's
initialization, on the three `(2, 6)` packs or the pairs `(8, 24)`, `(4, 12)`
and `(2, 6)`; the lowest, 0.955, is the backward of the two-sequence pack
(128,147 + 131,027 tokens) on B200 under both of them.  Under these
fast-decaying gates the deterministic package's pre-scans, in its forward and
in its backward, skip the steps whose decay has fallen below the warm-up
threshold.  This package's split forward and the walks of its one-wave adjoint
split run every step, so the deterministic package gains more there: on B200
the backward of the 261,987-token pack takes 2.948 / 2.390 / 2.399 ms in the
deterministic package and 2.488 / 2.491 / 2.495 ms in this one, and the
forward of the two-sequence pack 1.465 / 1.122 / 1.135 ms and 1.126 / 1.124 /
1.125 ms, under the log-spaced decays / `logsigmoid(N(0, 1))` / FLA's
initialization.  The forward rows below 1 (B200, GB300) run the split
forward.  At the `(8, 24)` pair the checkpointed step costs more than the
forward and the forward + backward measured alone: 0.25-0.45 ms more in this
package and at most 0.14 ms more in the deterministic package, so the row of GB200
under `logsigmoid(N(0, 1))` measures 0.982 although its forward and its
backward measure 1.101 and 1.150.  The checkpointed rows below 1 on R200
(0.978-0.999) are its packs under the two gates, where it runs the prep
forward (1.002-1.005) and its backward alone is below 1 on two of them; there
the checkpointed step's extra cost over the forward and the forward + backward
is 0.05-0.06 ms larger in this package than in the deterministic package.

On GB300 this version runs the split forward's pieces of 63 to 95 chunks on
`fwd_ho_a`, where 0.2.2 ran the `wy_tc2` form, as did the build of the table
(see Chain).  On the 63-chunk pieces of the `(8, 24)` pair, the `fwd_ho_a`
form takes 0.84-0.85 of the `wy_tc2` form's time per forward, 0.95 per
forward + backward and 0.91 per checkpointed step in a CUDA graph (CUPTI,
cold L2, six fresh processes per form in ABBA order, the three gate regimes),
but 1.009-1.044 per eager checkpointed step under FLA's initialization and
`logsigmoid(N(0, 1))` (12 readings of six runs; 1.00-1.01 under the log-spaced
decays); each of its forwards also launches once more (19 launches per
checkpointed step instead of 17), and the eager step's idle time within its
span rises by 0.17-0.21 ms.

### Both packages at 0.2.12

Both packages at 0.2.12 ran the 102 rows per GPU of the timing against
0.2.11 in Chain (13 layouts with an FP32 `beta` and 4 of them with a BF16
`beta`, each with decays log-spaced per value head and an initial state,
under the backward, the forward + backward and the checkpointed step, eager
and in a CUDA graph), without a final-state gradient and with one under each
`save_state`.  A value is det / nondet, the time of the deterministic package
over this package's (above 1: this package is faster; below 1: slower).
With a final-state gradient this package was slower than the deterministic
package on more rows in 0.2.12 than in 0.2.11.  The table gives, per GPU and
`save_state`, the rows where this package is slower, of 102 (the 0.2.11
count in parentheses), how many of them were not slower in 0.2.11, and the
lowest, the median and the largest det / nondet and the geometric mean over
all 102.

| GPU | `save_state` | rows slower (0.2.11) | of them new | lowest / median / largest | geometric mean |
|---|---|---|---|---|---|
| B200 (`sm_100a`) | `True` | 78 of 102 (66) | 12 | 0.7205 / 0.8946 / 1.2447 | 0.9201 |
| GB300 (`sm_103a`) | `True` | 58 of 102 (45) | 13 | 0.7560 / 0.9724 / 1.2447 | 0.9839 |
| R200 (`sm_107a`), node 1 | `True` | 102 of 102 (89) | 13 | 0.7304 / 0.8762 / 0.9872 | 0.8668 |
| R200 (`sm_107a`), node 2 | `True` | 102 of 102 (92) | 10 | 0.7255 / 0.8717 / 0.9887 | 0.8648 |
| B200 (`sm_100a`) | `False` | 78 of 102 (65) | 13 | 0.7855 / 0.9112 / 1.1886 | 0.9401 |
| GB300 (`sm_103a`) | `False` | 60 of 102 (45) | 15 | 0.8273 / 0.9721 / 1.1841 | 0.9884 |
| R200 (`sm_107a`), node 1 | `False` | 101 of 102 (93) | 8 | 0.7789 / 0.8913 / 1.0002 | 0.8902 |
| R200 (`sm_107a`), node 2 | `False` | 102 of 102 (95) | 7 | 0.7789 / 0.8914 / 0.9777 | 0.8885 |

Each value is the median over 12 fresh processes from the same timing runs
as the comparison with 0.2.11 (CUPTI GPU time with a cold L2).  The two
packages ran in separate processes, mostly on different GPUs of the same
node, so a ratio has no paired interval, the spread from GPU to GPU was not
measured and ratios near 1 are not resolved; a row counts as slower when
its ratio is below 1.  The 0.2.11 counts come from the 0.2.11 arms of both
packages, timed in the same processes and on the same GPUs.  In 0.2.12 a
backward with a final-state gradient on the `pv_tf32` walk of this package
ran the `vn32` stage, new in 0.2.12, and a walk that took longer than
0.2.11's (see Chain).  The deterministic package's own 0.2.12 change cost
less: the largest ratio of its 0.2.12 time to its 0.2.11 time is 1.0776,
against 1.2257 for this package (`save_state=True`).  On B200 the backward
in a CUDA graph of the `(16, 48)` pair over 11,000 + 12,000 + 9,768 tokens
with an FP32 `beta` and `save_state=True` measured 1.0455 in 0.2.11 and
0.9007 in 0.2.12: it took 2.9233 ms in the deterministic package and
3.2457 ms in this one, 322.4 us more.  Without a final-state gradient this
package was slower in 0.2.12 on 21 of 102 rows on B200 (0.2.11: 21), 36 on
GB300 (37), 11 on R200 node 1 (12) and 6 on node 2 (8); 1 row was new, on
node 2.

The matrices give every row with a final-state gradient.  The first column
is the dtype of `beta` and the layout: `L3` is 131,071 + 87,531 + 43,385
tokens, `L2` 128,147 + 131,027, `L6` 126,565 + 32,714 + 33,696 + 15,081 +
22,979 + 10,782 and `U64` 64 x 4,096 tokens, all at `H = 2`, `HV = 6`;
`M16a`, `M8`, `M4`, `M2` and `M1` are 11,000 + 12,000 + 9,768 tokens at
(`H`, `HV`) = (16, 48), (8, 24), (4, 12), (2, 6) and (1, 3); `R01h8`,
`G1h16`, `G4h4` and `P1x16` are four 4,096-token sequences at `HV = 16` and
`H` = 8, 16, 4 and 1.  A cell is det / nondet.  The (T) columns are
`save_state=True` and the (F) columns `save_state=False`; bwd is the
backward, fwd+bwd the forward + backward and ckpt the checkpointed step (two
forwards and the backward), eager or graph (in a CUDA graph).  A bold cell
is below 1 in 0.2.12 but not in 0.2.11.

B200 (`sm_100a`):

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 1.2064 | 1.2040 | 1.1537 | 1.1499 | 1.1395 | 1.1300 | 1.1608 | 1.1591 | 1.1476 | 1.1388 | 1.1365 | 1.1238 |
| fp32, `L2` | 1.1647 | 1.2022 | 1.1429 | 1.1418 | 1.1294 | 1.1142 | 1.1444 | 1.1467 | 1.1356 | 1.1194 | 1.1255 | 1.0969 |
| fp32, `L6` | 1.2102 | 1.2447 | 1.1741 | 1.1775 | 1.1418 | 1.1574 | 1.1777 | 1.1886 | 1.1643 | 1.1686 | 1.1394 | 1.1493 |
| fp32, `U64` | 0.8654 | 0.8627 | **0.8914** | **0.8916** | **0.9046** | **0.9155** | 0.8849 | **0.8842** | **0.9091** | **0.9076** | **0.9177** | **0.9279** |
| fp32, `M16a` | **0.9022** | **0.9007** | **0.9222** | **0.9232** | **0.9384** | **0.9425** | **0.9142** | **0.9230** | **0.9413** | **0.9408** | **0.9491** | **0.9419** |
| fp32, `M8` | 0.8949 | 0.9251 | 0.9197 | 0.9435 | 0.9530 | **0.9595** | 0.9301 | 0.9405 | 0.9479 | **0.9566** | 0.9563 | **0.9687** |
| fp32, `M4` | 0.7658 | 0.7905 | 0.8493 | 0.8476 | 0.8994 | 0.8800 | 0.8218 | 0.8376 | 0.8774 | 0.8727 | 0.9088 | 0.8955 |
| fp32, `M2` | 0.7205 | 0.7237 | 0.8414 | 0.8092 | 0.9031 | 0.8533 | 0.7855 | 0.7991 | 0.8706 | 0.8470 | 0.9070 | 0.8778 |
| fp32, `M1` | 0.8117 | 0.7945 | 0.9557 | 0.8626 | **0.9843** | 0.8949 | 0.8538 | 0.8569 | 0.9517 | 0.8929 | 0.9649 | 0.9132 |
| fp32, `R01h8` | 0.8390 | 0.8356 | 0.8766 | 0.8849 | 0.9222 | 0.9105 | 0.8748 | 0.8742 | 0.9227 | 0.9033 | 0.9347 | 0.9218 |
| fp32, `G1h16` | 0.7889 | 0.7625 | 0.8352 | 0.8272 | 0.8951 | 0.8627 | 0.8305 | 0.8119 | 0.8909 | 0.8520 | 0.9105 | 0.8793 |
| fp32, `G4h4` | 0.7933 | 0.7521 | 0.8481 | 0.8142 | 0.9005 | 0.8500 | 0.8337 | 0.8037 | 0.8939 | 0.8438 | 0.9238 | 0.8708 |
| fp32, `P1x16` | 0.7937 | 0.7529 | 0.8443 | 0.8143 | 0.9030 | 0.8498 | 0.8347 | 0.8055 | 0.8919 | 0.8438 | 0.9191 | 0.8693 |
| bf16, `L3` | 1.2092 | 1.2032 | 1.1293 | 1.1283 | 1.0945 | 1.0771 | 1.1455 | 1.1395 | 1.1020 | 1.0980 | 1.0800 | 1.0671 |
| bf16, `M2` | 0.7334 | 0.7363 | 0.7854 | 0.8189 | 0.9179 | 0.8657 | 0.7957 | 0.8089 | 0.8746 | 0.8584 | 0.9143 | 0.8878 |
| bf16, `G1h16` | 0.8266 | 0.8159 | 0.8709 | 0.8643 | 0.9116 | 0.8944 | 0.8631 | 0.8541 | 0.9118 | 0.8863 | 0.9318 | 0.9100 |
| bf16, `G4h4` | 0.8408 | 0.8027 | 0.8774 | 0.8547 | 0.9239 | 0.8831 | 0.8752 | 0.8459 | 0.9252 | 0.8780 | 0.9425 | 0.8997 |

GB300 (`sm_103a`):

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 1.2169 | 1.2121 | 1.1558 | 1.1542 | 1.1381 | 1.1400 | 1.1582 | 1.1634 | 1.1473 | 1.1511 | 1.1181 | 1.1408 |
| fp32, `L2` | 1.1685 | 1.1968 | 1.1349 | 1.1383 | 1.1110 | 1.1302 | 1.1260 | 1.1477 | 1.1227 | 1.1371 | 1.0992 | 1.1297 |
| fp32, `L6` | 1.2074 | 1.2447 | 1.1691 | 1.1747 | 1.1311 | 1.1586 | 1.1522 | 1.1841 | 1.1391 | 1.1672 | 1.1013 | 1.1531 |
| fp32, `U64` | 0.8602 | 0.8572 | **0.8899** | 0.8886 | **0.9151** | **0.9146** | 0.8829 | 0.8816 | **0.9110** | **0.9104** | **0.9369** | **0.9319** |
| fp32, `M16a` | 0.8642 | 0.8636 | 0.8863 | 0.8915 | 0.9067 | **0.9117** | 0.8769 | 0.8861 | 0.9030 | **0.9079** | 0.9191 | **0.9254** |
| fp32, `M8` | 0.8753 | 0.9005 | 0.9028 | **0.9623** | **0.9318** | 1.0202 | 0.8974 | 0.9601 | 0.9228 | 1.0199 | 0.9508 | 1.0666 |
| fp32, `M4` | 0.7560 | 0.7835 | 0.8639 | 0.8425 | 0.9313 | 0.8760 | 0.8273 | 0.8328 | 0.9161 | 0.8723 | 0.9405 | 0.8947 |
| fp32, `M2` | 0.8120 | 0.8466 | **0.9794** | 0.9007 | 1.0254 | 0.9257 | 0.8736 | 0.8951 | **0.9831** | 0.9237 | 1.0183 | 0.9399 |
| fp32, `M1` | 0.8176 | 0.7993 | 1.0219 | 0.8675 | 1.0383 | 0.8998 | 0.8494 | 0.8607 | **0.9813** | 0.8938 | **0.9561** | 0.9155 |
| fp32, `R01h8` | 1.0135 | 1.0101 | 1.0492 | 1.0085 | 1.0496 | 1.0073 | **0.9694** | 1.0081 | 1.0517 | 1.0076 | 1.0269 | 1.0061 |
| fp32, `G1h16` | 0.9654 | 0.9673 | 1.0063 | 0.9784 | 1.0147 | 0.9830 | 0.9318 | 0.9755 | 1.0260 | 0.9818 | **0.9919** | 0.9874 |
| fp32, `G4h4` | **0.9615** | 0.9094 | 1.0187 | 0.9356 | 1.0497 | 0.9504 | **0.9305** | 0.9329 | 1.0161 | 0.9484 | 1.0243 | 0.9579 |
| fp32, `P1x16` | **0.9602** | 0.9102 | **0.9988** | 0.9353 | 1.0399 | 0.9476 | **0.9334** | 0.9325 | 1.0420 | 0.9479 | 1.0418 | 0.9563 |
| bf16, `L3` | 1.2141 | 1.2081 | 1.1363 | 1.1331 | 1.1009 | 1.0975 | 1.1479 | 1.1452 | 1.1065 | 1.1038 | 1.0826 | 1.0801 |
| bf16, `M2` | 0.8203 | 0.8452 | **0.9914** | 0.9010 | 1.0331 | 0.9279 | 0.8801 | 0.8956 | **0.9667** | 0.9244 | 1.0320 | 0.9413 |
| bf16, `G1h16` | **0.9619** | 0.9656 | 1.0011 | 0.9775 | 1.0282 | 0.9821 | 0.9285 | 0.9747 | 1.0160 | 0.9815 | 1.0120 | 0.9856 |
| bf16, `G4h4` | **0.9645** | 0.9124 | 1.0225 | 0.9388 | 1.0207 | 0.9520 | **0.9387** | 0.9340 | 1.0169 | 0.9494 | 1.0119 | 0.9588 |

R200 (`sm_107a`), node 1:

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 0.8095 | 0.8080 | 0.8522 | 0.8553 | 0.8816 | 0.8832 | 0.8428 | 0.8460 | 0.8758 | 0.8778 | 0.8980 | 0.8979 |
| fp32, `L2` | 0.7918 | 0.7973 | 0.8420 | 0.8481 | 0.8739 | 0.8791 | 0.8311 | 0.8388 | 0.8682 | 0.8742 | 0.8914 | 0.8947 |
| fp32, `L6` | 0.8356 | 0.8324 | 0.8772 | 0.8775 | 0.8993 | 0.8975 | 0.8678 | 0.8663 | 0.8953 | 0.8922 | 0.9116 | 0.9103 |
| fp32, `U64` | 0.8779 | 0.8839 | **0.9176** | **0.9255** | **0.9476** | **0.9520** | 0.9114 | 0.9178 | **0.9439** | **0.9508** | **0.9687** | **0.9737** |
| fp32, `M16a` | **0.8957** | 0.8745 | **0.9381** | **0.9243** | **0.9720** | **0.9625** | **0.9326** | 0.9201 | **0.9716** | **0.9594** | 1.0002 | **0.9905** |
| fp32, `M8` | 0.7988 | 0.8071 | 0.8511 | 0.8569 | 0.8807 | 0.8852 | 0.8383 | 0.8462 | 0.8747 | 0.8779 | 0.8956 | 0.8982 |
| fp32, `M4` | 0.7798 | 0.8018 | 0.8339 | 0.8501 | 0.8855 | 0.8754 | 0.8205 | 0.8397 | 0.8578 | 0.8711 | 0.8828 | 0.8891 |
| fp32, `M2` | 0.7304 | 0.7382 | 0.8196 | 0.8060 | 0.9215 | 0.8455 | 0.7789 | 0.7970 | 0.8402 | 0.8389 | 0.8950 | 0.8649 |
| fp32, `M1` | 0.8434 | 0.8443 | 0.9504 | 0.8851 | **0.9872** | 0.9158 | 0.8757 | 0.8806 | 0.9413 | 0.9011 | 0.9619 | 0.9153 |
| fp32, `R01h8` | 0.8595 | 0.8547 | 0.8875 | 0.8907 | **0.9340** | 0.9123 | 0.8797 | 0.8840 | 0.9038 | 0.9076 | 0.9393 | 0.9289 |
| fp32, `G1h16` | 0.8730 | 0.8682 | 0.8920 | 0.8990 | 0.9237 | 0.9137 | 0.8859 | 0.8891 | 0.9041 | 0.9078 | 0.9214 | 0.9281 |
| fp32, `G4h4` | 0.8806 | 0.8355 | 0.9234 | 0.8841 | **0.9390** | 0.9067 | 0.9081 | 0.8776 | 0.9418 | 0.9082 | 0.9450 | 0.9293 |
| fp32, `P1x16` | 0.8853 | 0.8397 | 0.9351 | 0.8821 | **0.9395** | 0.9097 | 0.9101 | 0.8823 | 0.9455 | 0.9133 | 0.9513 | 0.9320 |
| bf16, `L3` | 0.7972 | 0.7954 | 0.8458 | 0.8488 | 0.8790 | 0.8806 | 0.8349 | 0.8383 | 0.8718 | 0.8743 | 0.8965 | 0.8967 |
| bf16, `M2` | 0.7549 | 0.7631 | 0.8362 | 0.8313 | 0.9278 | 0.8770 | 0.8046 | 0.8231 | 0.8636 | 0.8645 | 0.9176 | 0.8906 |
| bf16, `G1h16` | 0.8335 | 0.8294 | 0.8704 | 0.8727 | 0.9075 | 0.8938 | 0.8583 | 0.8630 | 0.8900 | 0.8913 | 0.9134 | 0.9090 |
| bf16, `G4h4` | 0.8195 | 0.7821 | 0.8605 | 0.8284 | 0.9018 | 0.8572 | 0.8462 | 0.8227 | 0.8711 | 0.8513 | 0.9100 | 0.8731 |

R200 (`sm_107a`), node 2:

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 0.8106 | 0.8088 | 0.8534 | 0.8562 | 0.8831 | 0.8844 | 0.8441 | 0.8474 | 0.8776 | 0.8797 | 0.8993 | 0.8990 |
| fp32, `L2` | 0.8134 | 0.8190 | 0.8586 | 0.8646 | 0.8875 | 0.8919 | 0.8479 | 0.8563 | 0.8821 | 0.8878 | 0.9033 | 0.9069 |
| fp32, `L6` | 0.8395 | 0.8357 | 0.8804 | 0.8778 | 0.9031 | 0.9025 | 0.8700 | 0.8718 | 0.8985 | 0.8987 | 0.9161 | 0.9147 |
| fp32, `U64` | 0.8893 | 0.8837 | **0.9172** | **0.9181** | **0.9464** | **0.9453** | 0.9079 | 0.9084 | **0.9402** | **0.9421** | **0.9647** | **0.9649** |
| fp32, `M16a` | 0.8715 | 0.8513 | 0.8983 | 0.8886 | **0.9284** | **0.9210** | 0.8918 | 0.8819 | **0.9259** | 0.9172 | **0.9503** | **0.9428** |
| fp32, `M8` | 0.7840 | 0.7929 | 0.8405 | 0.8464 | 0.8718 | 0.8769 | 0.8248 | 0.8351 | 0.8648 | 0.8684 | 0.8874 | 0.8910 |
| fp32, `M4` | 0.7816 | 0.8044 | 0.8368 | 0.8523 | 0.8892 | 0.8805 | 0.8234 | 0.8426 | 0.8618 | 0.8738 | 0.8899 | 0.8933 |
| fp32, `M2` | 0.7588 | 0.7700 | 0.8407 | 0.8315 | 0.9358 | 0.8648 | 0.8022 | 0.8226 | 0.8620 | 0.8600 | 0.9231 | 0.8828 |
| fp32, `M1` | 0.8680 | 0.8689 | **0.9564** | 0.9104 | **0.9887** | 0.9401 | 0.9010 | 0.9073 | 0.9642 | 0.9273 | 0.9777 | 0.9408 |
| fp32, `R01h8` | 0.8734 | 0.8579 | 0.8966 | 0.8944 | **0.9285** | 0.9155 | 0.8891 | 0.8880 | 0.9103 | 0.9108 | 0.9447 | 0.9335 |
| fp32, `G1h16` | 0.8760 | 0.8730 | 0.8972 | 0.9043 | 0.9294 | 0.9217 | 0.8915 | 0.8949 | 0.9126 | 0.9154 | 0.9280 | 0.9357 |
| fp32, `G4h4` | 0.8667 | 0.8198 | 0.9059 | 0.8657 | **0.9194** | 0.8884 | 0.8923 | 0.8598 | 0.9228 | 0.8892 | 0.9294 | 0.9088 |
| fp32, `P1x16` | 0.8672 | 0.8223 | 0.9142 | 0.8645 | 0.9187 | 0.8901 | 0.8927 | 0.8621 | 0.9256 | 0.8914 | 0.9370 | 0.9124 |
| bf16, `L3` | 0.7873 | 0.7861 | 0.8376 | 0.8407 | 0.8715 | 0.8734 | 0.8263 | 0.8307 | 0.8649 | 0.8663 | 0.8902 | 0.8896 |
| bf16, `M2` | 0.7255 | 0.7309 | 0.8172 | 0.8028 | 0.9122 | 0.8490 | 0.7789 | 0.7919 | 0.8452 | 0.8362 | 0.9001 | 0.8649 |
| bf16, `G1h16` | 0.8335 | 0.8290 | 0.8723 | 0.8745 | 0.9031 | 0.8964 | 0.8613 | 0.8661 | 0.8935 | 0.8959 | 0.9167 | 0.9146 |
| bf16, `G4h4` | 0.8279 | 0.7819 | 0.8659 | 0.8308 | 0.9077 | 0.8628 | 0.8565 | 0.8292 | 0.8821 | 0.8625 | 0.9174 | 0.8857 |

### Both packages at 0.2.13

Both packages at 0.2.13 and this package at 0.2.12 ran the 102 rows per GPU
of the 0.2.12 timing above.  They ran without a final-state gradient and
with one under each `save_state`, in the same processes.  A value is det /
nondet, as above.  With a final-state gradient this package is slower than
the deterministic package on fewer rows than in 0.2.12.  The table gives,
per GPU and `save_state`, the rows where this package is slower, of 102.  In
parentheses is the count of this package's 0.2.12 against the same
deterministic package in the same processes.  The table also gives how many
of the slower rows were not slower in 0.2.12, the lowest, the median and the
largest det / nondet, and the geometric mean over all 102.

| GPU | `save_state` | rows slower (0.2.12) | of them new | lowest / median / largest | geometric mean |
|---|---|---|---|---|---|
| B200 (`sm_100a`) | `True` | 31 of 102 (78) | 0 | 0.8931 / 1.0043 / 1.2496 | 1.0369 |
| GB300 (`sm_103a`) | `True` | 28 of 102 (60) | 0 | 0.9727 / 1.0118 / 1.2439 | 1.0547 |
| R200 (`sm_107a`), node 1 | `True` | 17 of 102 (102) | 0 | 0.9631 / 1.0027 / 1.0458 | 1.0056 |
| R200 (`sm_107a`), node 2 | `True` | 19 of 102 (102) | 0 | 0.9323 / 1.0024 / 1.0453 | 1.0036 |
| B200 (`sm_100a`) | `False` | 29 of 102 (78) | 0 | 0.9709 / 1.0040 / 1.1917 | 1.0362 |
| GB300 (`sm_103a`) | `False` | 31 of 102 (60) | 0 | 0.9264 / 1.0247 / 1.1864 | 1.0431 |
| R200 (`sm_107a`), node 1 | `False` | 21 of 102 (102) | 0 | 0.9705 / 1.0030 / 1.0587 | 1.0059 |
| R200 (`sm_107a`), node 2 | `False` | 24 of 102 (101) | 0 | 0.9478 / 1.0027 / 1.0564 | 1.0044 |

Each value is the median over 12 fresh processes: two phases of six, with
the arms in six orders.  The arms are this package at 0.2.13, the
deterministic package at 0.2.13, this package at 0.2.12 and a second install
of 0.2.12.  The rows with a final-state gradient and `save_state=True` also
ran two arms of this package at 0.2.13 with other switch values in the same
processes: `vn32` and the 0.2.12 walk at every group
(`PV_VN32_GROUPS = None`, `PV_VN32_U_FP32_GROUPS = ()`), and
`PV_DHT_FORMS = False`.  The time is CUPTI GPU time over the call's span with
a 256 MiB L2 flush.  An eager row takes the median sample of a process, and
a CUDA graph row the slowest of 12 captures.  Unlike the 0.2.12 table, the
packages ran in the same processes, so each ratio has a paired interval.  The
counts in parentheses differ from the published 0.2.12 counts above on GB300
with `save_state=True` (60, not 58) and on R200 with `save_state=False` (102
and 101, not 101 and 102).  A row counts as slower when its ratio is
below 1; three rows print 1.0000 and count as below 1.  A row is slower
beyond the noise band only when both phases' 95 % intervals clear the band
of the second 0.2.12 install.  On that test this package is slower on 5, 2,
8 and 8 rows with `save_state=True` (B200, GB300, R200 node 1, node 2) and
on 8, 2, 10 and 10 with `save_state=False`.  Each of these rows was below 1
in 0.2.12 too.

On B200 and R200 the lowest ratios are on the one group of two among the
layouts, `R01h8` (four 4,096-token sequences at `H = 8`, `HV = 16`).  It
keeps its own split table with the pre-scan.  Its backward in a CUDA graph
measures 0.8931 on B200 (0.6742 ms in this package, 0.6022 ms in the
deterministic one) and 0.9323 on R200 node 2 (0.4314 ms and 0.4021 ms).
Its rows beyond the band with `save_state=True` take 65.0 to 71.8 us more
than the deterministic package on B200, 9.3 to 15.9 us more on R200 node 1
and 25.3 to 29.3 us more on node 2.  Those with `save_state=False` take
18.8 to 25.2 us, 11.3 to 16.8 us and 24.4 to 28.8 us more.  GB300 runs it
faster than the deterministic package (1.0312 to 1.1437 with
`save_state=True`).  The other rows beyond the band with `save_state=True`
are:

- the backward in a CUDA graph of `U64` on B200 (25.0 us) and GB300
  (8.2 us);
- the backward in a CUDA graph of `M16a` on R200 (32.9 and 49.3 us);
- the eager forward + backward of `M16a` on GB300 (19.2 us);
- two eager rows of `M8` on each R200 node (5.7 to 9.3 us).

With `save_state=False` the other rows beyond the band are eager backwards:
of `M2` (both `beta` dtypes), `M4` and `M8` on B200 (6.7 to 27.9 us), of
`M8` and `M16a` on GB300 (57.6 and 36.9 us), and on R200 of `L2`, `M2` (both
`beta` dtypes) and `M8` on each node and of `M4` on node 1 (3.3 to 11.7 us).
On node 2 the eager forward + backward of `M8` is one too (6.0 us).

The matrices give every row with a final-state gradient, with the layouts
and columns of the 0.2.12 matrices.  No cell is bold: no row with a
final-state gradient is below 1 in 0.2.13 and not in 0.2.12.

B200 (`sm_100a`):

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 1.2081 | 1.2037 | 1.1553 | 1.1500 | 1.1419 | 1.1377 | 1.1650 | 1.1632 | 1.1543 | 1.1484 | 1.1418 | 1.1384 |
| fp32, `L2` | 1.1775 | 1.2053 | 1.1465 | 1.1491 | 1.1352 | 1.1369 | 1.1484 | 1.1616 | 1.1387 | 1.1455 | 1.1283 | 1.1376 |
| fp32, `L6` | 1.2152 | 1.2496 | 1.1779 | 1.1796 | 1.1482 | 1.1605 | 1.1785 | 1.1917 | 1.1658 | 1.1719 | 1.1384 | 1.1576 |
| fp32, `U64` | 1.0011 | 0.9913 | 1.0037 | 0.9982 | 1.0031 | 1.0113 | 1.0027 | 0.9957 | 1.0182 | 1.0123 | 1.0155 | 1.0224 |
| fp32, `M16a` | 1.0169 | 1.0408 | 1.0333 | 1.0365 | 1.0291 | 1.0448 | 1.0313 | 1.0401 | 1.0458 | 1.0482 | 1.0393 | 1.0529 |
| fp32, `M8` | 0.9988 | 0.9997 | 0.9978 | 1.0033 | 0.9987 | 1.0125 | 0.9907 | 1.0036 | 1.0032 | 1.0153 | 1.0004 | 1.0213 |
| fp32, `M4` | 1.0035 | 1.0028 | 1.0150 | 1.0013 | 1.0088 | 1.0018 | 0.9754 | 1.0019 | 1.0023 | 1.0011 | 0.9972 | 1.0011 |
| fp32, `M2` | 1.0040 | 1.0018 | 1.0134 | 1.0006 | 1.0190 | 1.0008 | 0.9911 | 0.9996 | 1.0188 | 1.0012 | 1.0090 | 1.0013 |
| fp32, `M1` | 0.9969 | 0.9955 | 1.0146 | 0.9961 | 1.0209 | 0.9987 | 0.9823 | 0.9971 | 1.0339 | 0.9992 | 1.0126 | 0.9980 |
| fp32, `R01h8` | 0.9050 | 0.8931 | 0.9732 | 0.9280 | 0.9743 | 0.9426 | 0.9788 | 0.9709 | 1.0068 | 0.9786 | 0.9950 | 0.9845 |
| fp32, `G1h16` | 0.9994 | 1.0001 | 1.0122 | 0.9986 | 1.0091 | 0.9987 | 1.0040 | 1.0004 | 1.0163 | 0.9988 | 0.9980 | 1.0016 |
| fp32, `G4h4` | 0.9994 | 0.9988 | 1.0099 | 0.9994 | 1.0091 | 0.9988 | 1.0026 | 1.0003 | 1.0213 | 0.9985 | 1.0026 | 0.9991 |
| fp32, `P1x16` | 0.9981 | 0.9991 | 1.0046 | 1.0002 | 1.0100 | 1.0013 | 1.0039 | 1.0000 | 1.0141 | 0.9997 | 1.0079 | 0.9992 |
| bf16, `L3` | 1.2145 | 1.2080 | 1.1358 | 1.1328 | 1.0991 | 1.0976 | 1.1485 | 1.1440 | 1.1038 | 1.1027 | 1.0824 | 1.0825 |
| bf16, `M2` | 1.0051 | 1.0013 | 1.0138 | 1.0004 | 1.0259 | 1.0007 | 0.9917 | 0.9996 | 1.0243 | 1.0012 | 1.0127 | 1.0001 |
| bf16, `G1h16` | 0.9992 | 1.0007 | 1.0116 | 0.9994 | 1.0116 | 0.9994 | 1.0029 | 1.0000 | 1.0171 | 1.0003 | 0.9950 | 0.9992 |
| bf16, `G4h4` | 0.9994 | 0.9995 | 1.0084 | 1.0006 | 1.0050 | 0.9991 | 1.0049 | 0.9984 | 1.0218 | 0.9980 | 1.0000 | 0.9998 |

GB300 (`sm_103a`):

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 1.2188 | 1.2125 | 1.1563 | 1.1517 | 1.1366 | 1.1396 | 1.1585 | 1.1637 | 1.1475 | 1.1485 | 1.1200 | 1.1387 |
| fp32, `L2` | 1.1664 | 1.1962 | 1.1363 | 1.1393 | 1.1159 | 1.1307 | 1.1264 | 1.1461 | 1.1269 | 1.1367 | 1.0976 | 1.1296 |
| fp32, `L6` | 1.2035 | 1.2439 | 1.1710 | 1.1762 | 1.1380 | 1.1580 | 1.1614 | 1.1864 | 1.1552 | 1.1672 | 1.1249 | 1.1540 |
| fp32, `U64` | 1.0001 | 0.9972 | 1.0020 | 1.0000 | 1.0102 | 1.0133 | 1.0030 | 1.0005 | 1.0149 | 1.0133 | 1.0188 | 1.0233 |
| fp32, `M16a` | 1.0014 | 1.0006 | 0.9938 | 1.0015 | 1.0031 | 1.0080 | 0.9897 | 1.0023 | 1.0029 | 1.0099 | 1.0063 | 1.0151 |
| fp32, `M8` | 0.9982 | 0.9996 | 0.9878 | 1.0436 | 0.9727 | 1.0930 | 0.9762 | 1.0471 | 0.9807 | 1.0990 | 0.9640 | 1.1363 |
| fp32, `M4` | 0.9964 | 1.0005 | 1.0514 | 0.9982 | 1.0691 | 0.9993 | 0.9928 | 0.9993 | 1.0355 | 0.9991 | 1.0365 | 0.9988 |
| fp32, `M2` | 0.9961 | 0.9999 | 1.0867 | 1.0000 | 1.0746 | 0.9991 | 0.9883 | 1.0001 | 1.0515 | 1.0000 | 1.0285 | 1.0003 |
| fp32, `M1` | 1.0057 | 0.9970 | 1.1009 | 0.9962 | 1.0760 | 0.9977 | 0.9264 | 0.9975 | 1.0402 | 0.9974 | 1.0307 | 0.9972 |
| fp32, `R01h8` | 1.0674 | 1.0610 | 1.1437 | 1.0433 | 1.1097 | 1.0312 | 1.0442 | 1.0448 | 1.0985 | 1.0326 | 1.0477 | 1.0260 |
| fp32, `G1h16` | 1.0013 | 0.9990 | 1.0750 | 0.9998 | 1.0672 | 0.9998 | 0.9975 | 1.0006 | 1.0546 | 0.9996 | 1.0447 | 1.0012 |
| fp32, `G4h4` | 1.0009 | 1.0002 | 1.0685 | 1.0004 | 1.0542 | 1.0009 | 0.9975 | 0.9997 | 1.0622 | 0.9994 | 1.0406 | 0.9987 |
| fp32, `P1x16` | 0.9995 | 0.9982 | 1.0782 | 0.9987 | 1.0664 | 0.9995 | 0.9975 | 0.9997 | 1.0529 | 0.9988 | 1.0450 | 0.9993 |
| bf16, `L3` | 1.2191 | 1.2102 | 1.1377 | 1.1335 | 1.1010 | 1.0976 | 1.1475 | 1.1465 | 1.1058 | 1.1041 | 1.0826 | 1.0814 |
| bf16, `M2` | 1.0070 | 1.0015 | 1.0814 | 0.9997 | 1.0793 | 1.0002 | 0.9953 | 1.0004 | 1.0622 | 1.0002 | 1.0544 | 1.0001 |
| bf16, `G1h16` | 1.0004 | 0.9991 | 1.0744 | 0.9995 | 1.0785 | 1.0000 | 0.9988 | 0.9987 | 1.0618 | 0.9976 | 1.0287 | 0.9996 |
| bf16, `G4h4` | 1.0004 | 1.0001 | 1.0785 | 0.9997 | 1.0758 | 1.0002 | 0.9959 | 0.9994 | 1.0592 | 1.0008 | 1.0455 | 0.9991 |

R200 (`sm_107a`), node 1:

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 1.0024 | 1.0018 | 1.0037 | 1.0035 | 1.0044 | 1.0045 | 1.0032 | 1.0028 | 1.0031 | 1.0029 | 1.0036 | 1.0034 |
| fp32, `L2` | 1.0012 | 1.0016 | 0.9992 | 1.0022 | 1.0003 | 1.0032 | 0.9975 | 1.0023 | 1.0001 | 1.0029 | 1.0007 | 1.0027 |
| fp32, `L6` | 1.0019 | 1.0016 | 1.0007 | 1.0023 | 1.0005 | 1.0036 | 0.9982 | 1.0030 | 1.0014 | 1.0016 | 1.0007 | 1.0029 |
| fp32, `U64` | 0.9994 | 0.9987 | 1.0194 | 1.0137 | 1.0402 | 1.0367 | 1.0210 | 1.0159 | 1.0418 | 1.0414 | 1.0587 | 1.0567 |
| fp32, `M16a` | 0.9998 | 0.9840 | 1.0156 | 1.0056 | 1.0361 | 1.0284 | 1.0142 | 1.0058 | 1.0392 | 1.0303 | 1.0550 | 1.0472 |
| fp32, `M8` | 0.9993 | 0.9989 | 0.9963 | 0.9987 | 0.9957 | 1.0001 | 0.9918 | 0.9982 | 0.9969 | 0.9988 | 0.9964 | 0.9999 |
| fp32, `M4` | 1.0013 | 1.0009 | 0.9957 | 1.0027 | 1.0094 | 1.0020 | 0.9874 | 1.0027 | 0.9971 | 1.0018 | 0.9983 | 1.0032 |
| fp32, `M2` | 1.0028 | 1.0051 | 1.0264 | 1.0037 | 1.0358 | 1.0041 | 0.9907 | 1.0049 | 1.0157 | 1.0035 | 1.0101 | 1.0041 |
| fp32, `M1` | 1.0058 | 1.0060 | 1.0458 | 1.0067 | 1.0343 | 1.0088 | 0.9977 | 1.0075 | 1.0355 | 1.0106 | 1.0193 | 1.0098 |
| fp32, `R01h8` | 0.9731 | 0.9631 | 0.9836 | 0.9732 | 1.0274 | 0.9803 | 0.9781 | 0.9705 | 0.9848 | 0.9760 | 0.9995 | 0.9814 |
| fp32, `G1h16` | 1.0020 | 0.9999 | 1.0044 | 1.0008 | 1.0179 | 1.0024 | 1.0042 | 1.0021 | 1.0050 | 1.0026 | 0.9974 | 1.0030 |
| fp32, `G4h4` | 1.0034 | 1.0006 | 1.0109 | 1.0008 | 1.0167 | 1.0025 | 1.0043 | 1.0019 | 1.0111 | 1.0015 | 1.0046 | 1.0020 |
| fp32, `P1x16` | 1.0030 | 1.0005 | 1.0216 | 1.0017 | 1.0125 | 1.0016 | 1.0034 | 1.0019 | 1.0204 | 1.0012 | 1.0083 | 1.0016 |
| bf16, `L3` | 1.0022 | 1.0012 | 1.0029 | 1.0029 | 1.0034 | 1.0035 | 1.0031 | 1.0029 | 1.0035 | 1.0023 | 1.0035 | 1.0034 |
| bf16, `M2` | 1.0039 | 1.0068 | 1.0254 | 1.0040 | 1.0417 | 1.0040 | 0.9932 | 1.0059 | 1.0186 | 1.0058 | 1.0180 | 1.0044 |
| bf16, `G1h16` | 1.0040 | 1.0009 | 1.0023 | 1.0025 | 1.0194 | 1.0017 | 1.0041 | 1.0027 | 1.0040 | 1.0010 | 1.0016 | 1.0010 |
| bf16, `G4h4` | 1.0031 | 1.0003 | 1.0094 | 1.0018 | 1.0277 | 1.0018 | 1.0042 | 1.0014 | 1.0099 | 1.0033 | 1.0079 | 1.0029 |

R200 (`sm_107a`), node 2:

| `beta`, layout | bwd eager (T) | bwd graph (T) | fwd+bwd eager (T) | fwd+bwd graph (T) | ckpt eager (T) | ckpt graph (T) | bwd eager (F) | bwd graph (F) | fwd+bwd eager (F) | fwd+bwd graph (F) | ckpt eager (F) | ckpt graph (F) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32, `L3` | 1.0019 | 1.0016 | 1.0034 | 1.0032 | 1.0038 | 1.0043 | 1.0033 | 1.0023 | 1.0038 | 1.0040 | 1.0036 | 1.0030 |
| fp32, `L2` | 1.0016 | 1.0017 | 0.9989 | 1.0024 | 0.9999 | 1.0024 | 0.9974 | 1.0023 | 1.0001 | 1.0030 | 1.0010 | 1.0026 |
| fp32, `L6` | 1.0020 | 1.0014 | 1.0003 | 1.0015 | 1.0008 | 1.0026 | 0.9981 | 1.0020 | 1.0019 | 1.0027 | 1.0008 | 1.0036 |
| fp32, `U64` | 0.9925 | 0.9999 | 1.0193 | 1.0149 | 1.0397 | 1.0410 | 1.0189 | 1.0186 | 1.0382 | 1.0384 | 1.0528 | 1.0564 |
| fp32, `M16a` | 1.0019 | 0.9760 | 1.0120 | 1.0004 | 1.0374 | 1.0234 | 1.0152 | 0.9990 | 1.0395 | 1.0250 | 1.0550 | 1.0425 |
| fp32, `M8` | 0.9984 | 0.9986 | 0.9956 | 0.9991 | 0.9951 | 0.9991 | 0.9919 | 0.9996 | 0.9968 | 0.9996 | 0.9967 | 0.9983 |
| fp32, `M4` | 1.0006 | 1.0009 | 0.9940 | 1.0017 | 1.0092 | 1.0020 | 0.9885 | 1.0016 | 0.9974 | 1.0015 | 0.9983 | 1.0008 |
| fp32, `M2` | 1.0031 | 1.0049 | 1.0252 | 1.0025 | 1.0308 | 1.0033 | 0.9915 | 1.0055 | 1.0150 | 1.0045 | 1.0137 | 1.0054 |
| fp32, `M1` | 1.0071 | 1.0060 | 1.0453 | 1.0075 | 1.0378 | 1.0091 | 0.9960 | 1.0085 | 1.0382 | 1.0108 | 1.0059 | 1.0103 |
| fp32, `R01h8` | 0.9376 | 0.9323 | 0.9574 | 0.9523 | 1.0057 | 0.9633 | 0.9547 | 0.9478 | 0.9664 | 0.9609 | 0.9850 | 0.9704 |
| fp32, `G1h16` | 1.0019 | 0.9999 | 1.0041 | 1.0012 | 1.0164 | 1.0025 | 1.0032 | 1.0021 | 1.0043 | 1.0024 | 0.9989 | 1.0022 |
| fp32, `G4h4` | 1.0037 | 0.9998 | 1.0107 | 1.0009 | 1.0141 | 1.0016 | 1.0044 | 1.0011 | 1.0102 | 1.0010 | 1.0061 | 1.0017 |
| fp32, `P1x16` | 1.0021 | 1.0011 | 1.0218 | 1.0017 | 1.0196 | 1.0016 | 1.0029 | 1.0007 | 1.0182 | 0.9997 | 0.9996 | 1.0018 |
| bf16, `L3` | 1.0024 | 1.0020 | 1.0033 | 1.0032 | 1.0042 | 1.0032 | 1.0028 | 1.0030 | 1.0033 | 1.0028 | 1.0036 | 1.0032 |
| bf16, `M2` | 1.0044 | 1.0064 | 1.0272 | 1.0043 | 1.0344 | 1.0041 | 0.9929 | 1.0062 | 1.0184 | 1.0056 | 1.0182 | 1.0041 |
| bf16, `G1h16` | 1.0024 | 1.0008 | 1.0026 | 1.0023 | 1.0206 | 1.0016 | 1.0049 | 1.0022 | 1.0043 | 1.0020 | 1.0018 | 1.0020 |
| bf16, `G4h4` | 1.0031 | 1.0003 | 1.0095 | 1.0022 | 1.0147 | 1.0017 | 1.0045 | 1.0011 | 1.0096 | 1.0018 | 1.0088 | 1.0022 |

Without a final-state gradient this package is slower than the deterministic
package on 12 of 102 rows on B200 (0.2.12 in the same processes: 21), 35 on
GB300 (37), 4 on R200 node 1 (3) and 2 on node 2 (3).  It is slower beyond
the noise band on 7, 27, 1 and 1 of them, each below 1 in 0.2.12 too.  These
calls run the programs of 0.2.12.

One row is below 1 in 0.2.13 and was not in 0.2.12.  On R200 node 1, the
forward + backward in a CUDA graph of `M8` with an FP32 `beta` and no
final-state gradient measures 0.9992.  It takes 1.1706 ms in this package
and 1.1697 ms in the deterministic package; 0.2.12 measures 1.0004
(1.1692 ms).  The difference from the deterministic package, +0.57 us
(95 % interval -0.90 to +2.04 us), is within the noise band.  So is the
difference from 0.2.12, +1.06 us (-0.19 to +2.31 us).  The same row measures
1.0004 on node 2, 1.0564 on B200 and 1.1104 on GB300.  It is a call without
a final-state gradient, whose programs and bits are those of 0.2.12.

Against this package's 0.2.12, timed in the same processes, 0.2.13 is slower
beyond the noise band on none of the 306 rows of any GPU.  The table gives,
per GPU and state, the rows faster, within noise and slower, the median ratio
and the lowest / largest ratio of the 0.2.13 time to the 0.2.12 time over
all 102.  Its example is the backward in a CUDA graph of `M16a` (the
`(16, 48)` pair over 11,000 + 12,000 + 9,768 tokens) with an FP32 `beta`.

| GPU | final-state gradient | rows faster | within noise | rows slower | median ratio | lowest / largest ratio | example: 0.2.12 / 0.2.13 |
|---|---|---|---|---|---|---|---|
| B200 (`sm_100a`) | with, `save_state=True` | 67 of 102 | 35 | 0 | 0.8898 | 0.7288 / 1.0010 | 3.2629 / 2.8191 ms |
| GB300 (`sm_103a`) | with, `save_state=True` | 70 of 102 | 32 | 0 | 0.9430 | 0.7580 / 1.0009 | 3.0982 / 2.6782 ms |
| R200 (`sm_107a`), node 1 | with, `save_state=True` | 100 of 102 | 2 | 0 | 0.8738 | 0.7406 / 0.9656 | 2.3666 / 2.1076 ms |
| R200 (`sm_107a`), node 2 | with, `save_state=True` | 102 of 102 | 0 | 0 | 0.8744 | 0.7734 / 0.9631 | 2.3561 / 2.1627 ms |
| B200 (`sm_100a`) | with, `save_state=False` | 71 of 102 | 31 | 0 | 0.9040 | 0.8020 / 1.0015 | 3.7953 / 3.3466 ms |
| GB300 (`sm_103a`) | with, `save_state=False` | 58 of 102 | 44 | 0 | 0.9519 | 0.8321 / 1.0048 | 3.6131 / 3.1902 ms |
| R200 (`sm_107a`), node 1 | with, `save_state=False` | 99 of 102 | 3 | 0 | 0.8972 | 0.7918 / 0.9726 | 2.7753 / 2.5194 ms |
| R200 (`sm_107a`), node 2 | with, `save_state=False` | 100 of 102 | 2 | 0 | 0.8893 | 0.8006 / 0.9688 | 2.7622 / 2.5717 ms |
| B200 (`sm_100a`) | without | 9 of 102 | 93 | 0 | 1.0000 | 0.9208 / 1.0302 | 2.1454 / 2.1465 ms |
| GB300 (`sm_103a`) | without | 9 of 102 | 93 | 0 | 1.0000 | 0.9224 / 1.0398 | 1.9776 / 1.9772 ms |
| R200 (`sm_107a`), node 1 | without | 9 of 102 | 93 | 0 | 0.9999 | 0.9250 / 1.0087 | 1.3771 / 1.3776 ms |
| R200 (`sm_107a`), node 2 | without | 10 of 102 | 92 | 0 | 0.9998 | 0.9255 / 1.0026 | 1.3757 / 1.3754 ms |

With a final-state gradient 0.2.13 is faster on most rows, and no timed
layout runs `vn32`.  Without one it is faster only on the CUDA-graph rows of
`G4h4` and `P1x16`, and on one more row on R200 node 2 (1.6 us).  `G4h4`
and `P1x16` are the two layouts whose backward runs the package tail with
its workspace (`G = 4` and `G = 16`).  They save 38.5 to 40.0 us on B200,
36.9 to 38.4 us on GB300 and 22.1 to 23.1 us on R200.  These rows no longer
zero-fill the tail's slots on every replay.  A run with only that change
saved 38.8 to 41.5 us on B200, 37.4 to 39.4 us on GB300 and 22.1 to 23.9 us
on R200 on the CUDA-graph rows of these layouts with a final-state gradient
and `save_state=True` (one phase of six processes), so the saving is
attributed to it.

The backward's memory with a final-state gradient was measured on B200,
GB300 and a third R200 node (neither of the two timing nodes).  With
`save_state=False` the peak allocation of the backward is lower than in
0.2.12 on every changed row.  It is lower by 41.31 to 768.00 MiB on B200 and
GB300 (768.00 MiB on `M16a` and `U64`) and by 40.50 to 777.00 MiB on R200.
On R200, `L2`, `L3` and `L6` save 603.69 to 652.89 MiB; B200 and GB300 run
these layouts without the `pv_tf32` walk.  With `save_state=True` the peak
changes by -10.00 to +0.50 MiB.  The memory kept after the backward changes
by -1.00 to +0.88 MiB.  Where a group of two on an FP32-`u` tape still runs
`vn32`, that buffer is 512 B per token and value head.

Under fast-decaying gates 0.2.13 can be slower than 0.2.12 with a final-state
gradient.  A probe timed the backward with `save_state=True` and an FP32
`beta`, eager and in a CUDA graph, under `logsigmoid(N(0, 1))` and FLA's
initialization.  It ran one phase of six processes, on the layouts `M8`,
`G1h16`, `G4h4`, `P1x16`, `M2` and `M4` on B200 and GB300 and `M2`, `M4`,
`M8` and `L3` on R200.  The build it timed has the routes of 0.2.13 on these
rows; no probed layout is a group of two.  0.2.13 was faster than 0.2.12 on
22 of 24 rows on B200, 17 of 24 on GB300 (5 within noise) and all 16 on R200.
It was slower beyond the band on four rows, all under `logsigmoid(N(0, 1))`:

- B200, `M8`, backward in a CUDA graph: 58.2 us slower (95 % interval 52.5
  to 64.0 us, band 7.5 us);
- B200, `M8`, eager backward: 3.6 us slower (0.9 to 6.4 us, band 2.7 us);
- GB300, `G1h16`, backward in a CUDA graph: 21.5 us slower (20.0 to
  23.1 us, band 4.3 us);
- GB300, `P1x16`, eager backward: 5.1 us slower (2.0 to 8.1 us, band
  4.8 us).

GB300's `M8` in a CUDA graph measured +5.6 us, equal to its band.  On every
probed row 0.2.13 was within noise of the deterministic package.  On the four
slower rows (`M8` on B200, `G1h16` and `P1x16` on GB300) it runs that
package's serial scan, which walks every step.  0.2.12's split tables run
pre-scans that skip the steps whose decay has fallen below the warm-up
threshold.  This cause is inferred, not measured.

## Plan pins (keyword-only)

| keyword | default | effect |
|---|---|---|
| `scan_config` | planner | register-scan `(value block, key split)` of both scans: `(32, 2)`, `(32, 1)` or `(64, 1)` |
| `segment_chunks` | planner | segment length in chunks of the segment-parallel scans; `0` forces the serial scan; lengths above 128 (the chunks one pre-scan CTA covers) are not supported: a call whose plan then splits a sequence raises `ValueError` |
| `finalize` | by size | finalize of the `"unfused"` tail: `"finalize"` or `"finalize_mlp"` (the latter needs `HV == 3 * H`) |
| `warmup_log2` | `-10 / ln 2` | warm-up threshold of the pre-scans, of the one-wave split's maps (`dhu_tc2_dvl32_gm`) and of the segment maps of a backward with a final-state gradient (`dhu_tc2_dvl32_gm`, `dhu_tc2_dvl32_gm2`) |
| `dhu_scan` | rule | adjoint scan of a serial plan: `"reg"` (`dv_local` + register scan) or `"tc"` (`dhu_tc2`); also the second pass of a split `(64, 1)` plan on the host-table route (`"tc"` with the fused pre-scan; the same bits as `"reg"` on `dhu_tc2`, other bits on `dhu_tc2_dvl32`); in 0.2.13 a backward with a final-state gradient at a value-head group other than two, on a route with the `pv_tf32` walk, applies the pin to the deterministic package's table, as that package does, and there a group of three's `"tc"` pass 2 can follow the segment maps of `dhu_tc2_dvl32_gm` or `dhu_tc2_dvl32_gm2` instead of the fused pre-scan (see Chain) |
| `prep` | rule | forward prep: `"plain"` or `"tma"` (`prep_tma`; Q or K not 16-byte aligned still take the plain prep); a pin also keeps the call off the forwards on `wy_a`'s `A` (see Chain) |
| `save_state` | `True` | keep the forward state of the architecture's tape level for the backward (`T_full`: `w`, `h`, `v_new`; `u`, read only to rebuild `h` / `v_new`, is freed when the forward returns); `False` recomputes them: on the forward's own route, with the bits of `True`, in a backward with a final-state gradient (`PV_TF32` on), else with the WY stage and the register forward scan (see Chain) |
| `host_cache` | `True` | keep the chunk tables, the `dhu_tc2` selections, the deterministic package's adjoint tables of backwards with a final-state gradient with their two-stream groups (0.2.13; at most 256 layouts; their device tables stay cached with `host_cache=False` too, and only their planning runs again), the per-stream workspaces and the forward's and the backward's launch records between calls (a CUDA graph capture takes its own workspaces and no launch record) |
| `lpt` | `True` | host-table route: dispatch the sequences and the forward segments longest first; `False` keeps the caller's order |
| `streams` | `2` | host-table route: `2` lets a serial scan run as two sequence groups on two streams where the rule above splits it (the adjoint scan, and the scan of the prep forward; the serial A form keeps one stream), and lets the split forward and the one-wave split of the adjoint walk run their first wave beside a side stream, and, on B200, lets a one-round serial adjoint scan fork its shortest sequences' walk and tail onto the side stream; `1` keeps one stream |
| `tail` | rule | backward tail (see Chain): `"tail"`, `"tail_g2_f32x"` or `"tail_g2"` (`HV == 2 * H` only), `"tail_g3_f32x"` or `"tail_g3"` (`HV == 3 * H` only) or `"unfused"` |

## Limitations

- Head dimension 128 and chunk 64 only; `q`, `k`, `v` BF16.
- No context parallelism and no cross-rank state passing.  The
  context-parallel packages are those of 0.2.12, file for file, and give
  0.2.12's results on one rank.  The 0.2.13 to 0.2.16 changes do
  not reach them.
- `sm_100a`, `sm_103a` and `sm_107a` only (`sm_107a` with CUDA 13.5 or
  newer).
- Some calls with a final-state gradient miss the BF16 naive tier on `dg`
  (the `MODES_DV_LO` route at `G = 2` and `3` with an FP32 `beta`, and under
  M-share) and three calls of one small layout on the max-norm error of `o`.
  Chain lists them.  0.2.13 gives them the values of 0.2.12.  The calls with
  a BF16 `beta` that 0.2.15 and 0.2.16 move to the split forward on
  `fwd_ho_a` (`G = 3`) meet the tier in the tests, M-share and the
  `MODES_DV_LO` route included (Chain).
- The `dg` of a group of two on a BF16-`u` tape meets the BF16 naive tier by
  a thin margin.  On the prep forward at `G = 2` under a `(64, 1)`
  `scan_config` pin, with the split tcgen05 adjoint, its largest L2 error is
  1.0024 times the tier's on B200 and 1.0011 times on GB300 and R200,
  against the limit of 1.005 (Chain).
- A backward with a final-state gradient on a route with the `pv_tf32` walk,
  at a value-head group of two on a tape that keeps `u` in FP32 (the serial
  A form, the split forward on `fwd_ho_a`), allocates `vn32`, 512 B per token
  and value head (Chain).  No other call allocates it, and neither does any
  timed layout of Speed against the deterministic package.
- A call that outputs the final state and records a backward keeps a
  reference to `k` until its backward; with separate `q`, `k` and `v` that
  keeps `k` alive (Chain).
- 0.2.13 was not timed against 0.2.11.  In 0.2.12 a call with a final-state
  gradient cost up to 1.2257 times its 0.2.11 time on large FP32 layouts
  (Chain).  Of the 306 timed rows per GPU (decays log-spaced per value head),
  0.2.13 is slower than 0.2.12 beyond the noise band on none.  Fast-decaying
  gates are the exception below.
- With a final-state gradient and `save_state=True` this package is slower
  than the deterministic package on 31 of 102 timed rows on B200, 28 on
  GB300, and 17 and 19 on the two R200 nodes.  It is slower beyond the noise
  band on 5, 2, 8 and 8 of them, each already slower in 0.2.12.  On B200 and
  R200 the lowest ratio is on the group of two, four 4,096-token sequences
  at `H = 8`, `HV = 16` (0.8931 on B200, 0.9323 on R200 node 2).  Among the
  rows beyond the noise band the largest gap is 71.8 us, on B200 on that
  layout; on R200 it is 49.3 us, on node 2 on the backward in a CUDA graph
  of the `(16, 48)` pair.  With `save_state=False` it is slower beyond the
  band on 8, 2, 10 and 10 rows, by at most 57.6 us (GB300, the eager
  backward of the `(8, 24)` pair).  Speed against the deterministic package
  lists the rows.
- Under fast-decaying gates (`logsigmoid(N(0, 1))`) a backward with a
  final-state gradient can be slower in 0.2.13 than in 0.2.12.  It is 58.2 us
  slower in a CUDA graph on the `(8, 24)` pair on B200, and 21.5 us slower on
  four 4,096-token sequences at `H = 16`, `HV = 16` on GB300.  There 0.2.13
  runs the deterministic package's serial scan and measures within noise of
  that package.  Speed against the deterministic package lists the rows.
- Speed against the deterministic package gives the times of 0.2.13; the
  0.2.14 change was timed on its own layout, the 0.2.15 change against
  0.2.14 on `L2`, `L3`, `L6` and `M8` with a BF16 `beta`, and the 0.2.16
  change against 0.2.15 on `M8` with a BF16 `beta` on GB300 and GB200
  (Chain).  There, on GB300 and GB200, the backward without states of `L3`
  and `L2` stays slower than the deterministic package beyond the noise
  band, at most 1.024 times its time, as in 0.2.14.
- The compute-sanitizer initcheck tool, with its default options, reports
  reads of uninitialized device memory in the vtape walk and in the tail
  programs: the `pv_tf32` tails, and the package tail also on a call without
  a final-state gradient.  The counts equal those of the deterministic
  package's 0.2.13 where it runs the same program on the same layout, and on
  the tails those of this package's 0.2.12.  This package's 0.2.12 reports
  the same class on its `vn32` walk and `vn32`.  On `R01h8` (a group of two
  on a BF16-`u` tape) the vtape walk reports 41,943,041 records, where
  0.2.12's `vn32` walk and `vn32` report 8,388,609 each.  Four control runs
  attribute them.  With every buffer filled but the package tail's unfilled
  slots, initcheck reports no record.  `TAIL_WS_ZERO = True` gives the counts
  of 0.2.13.  NaN and 0xFF fills of every buffer, and NaN fills of the tail
  slots alone, give the bits of the zero-filled run on every output under
  `save_state=True` and `False`, so no output depends on these reads.  The
  counts above are GB300's; R200 gives the same counts, and B200, GB300 and
  R200 give these control results.
- On B200 and GB300 the racecheck, synccheck and memcheck tools report no
  hazard and no error on the launched `pv_tf32` and walk programs.  On R200
  synccheck and memcheck report no error.  There racecheck reports one class,
  a potential read-after-write hazard (invalid `memcpy_async`
  synchronization) in shared memory, in the vtape walk and in
  `dhu_tc2_dvl32_gm`.  The deterministic package's own run of the vtape walk
  on R200 reports that class at the same code locations.  Four racecheck runs
  of the vtape walk on `R01h8` stopped at the one-hour time limit; every
  record they wrote is of that class, at those locations.
- On `sm_100a` and `sm_103a` the synccheck tool reports one class in
  `fwd_ho_a`, "Barrier error detected. Missing wait.", on every `fwd_ho_a`
  launch of a forward that keeps no `h` on its tape: a forward under
  `save_state=False` and a forward that records no backward.  The records
  are at one instruction, the store warp's arrive on the barriers that let
  the load warp reuse a stage slot after the store of `h`.  The load warp
  waits on those barriers only when the launch keeps `h`; without `h` no
  store reads the slot, so no read can come early.  Calls with an FP32
  `beta` report this class in 0.2.14 too, at the same instruction and in
  the same count; 0.2.15 adds the calls with a BF16 `beta` that it moves to
  `fwd_ho_a`, and 0.2.16 those at `H = 8`, `HV = 24` on GPUs with 152 SMs.
  The backward's rebuild of the state on `fwd_ho_a` keeps `h`
  and reports none.  Racecheck reports no hazard in `fwd_ho_a`, and on B200
  a build that arrives only when the launch keeps `h` reports none and
  gives the same bits on every output.
- `dhu_tc2_dvl32_gm2` uses a 16 B stack and 12 B of spill stores and of
  spill loads on all three architectures, as the deterministic package's
  build of the same program does (Chain).
