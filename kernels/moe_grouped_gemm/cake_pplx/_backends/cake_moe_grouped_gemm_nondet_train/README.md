# Non-deterministic ragged BF16 MoE grouped GEMM (Cake backend)

This package is the backend of the module
`cake_pplx.cake_moe_grouped_gemm_nondet_train`, the non-deterministic mode of the
MoE grouped GEMM; the deterministic mode is the module
`cake_pplx.cake_moe_grouped_gemm_det_train` (backend
`cake_pplx._backends.cake_moe_grouped_gemm_det_train`). The module's
functions are stable APIs: the one-shot functions
`cake_moe_grouped_gemm_nondet_train_forward`, `_dgrad` and `_wgrad`, the prepared
launches `cake_moe_grouped_gemm_nondet_train_prepare_forward` / `_prepare_dgrad` /
`_prepare_wgrad`, the autograd entry `cake_moe_grouped_gemm_nondet` and the support
query `is_cake_moe_grouped_gemm_nondet_train_supported`. There is no automatic
backend selection.

The three operations, their arguments, alignment rules and outputs are the
deterministic package's (see its README): over `E` groups of rows described by
an int32 **device** tensor `offs[E]` of cumulative end offsets, or
`m_indptr[E + 1]`, whose first entry may be above 0 (device slices, below),
read by the kernels only.

The slice lower bound is `0` for `e == 0` and `offs[e-1]` for `e > 0`.
For `m_indptr` input, `offs` in these formulas means `m_indptr[1:]` and the
lower bound of group 0 is `m_indptr[0]` (device slices, below).

| helper | computation | output |
| --- | --- | --- |
| `cake_moe_grouped_gemm_nondet_train_forward(x, w, offs, out=None)` | `Y[offs[e-1]:offs[e]] = X[offs[e-1]:offs[e]] @ W[e].T` | `Y [sum_m, N]` bf16 |
| `cake_moe_grouped_gemm_nondet_train_dgrad(g, w, offs, out=None)` | `dX[offs[e-1]:offs[e]] = G[offs[e-1]:offs[e]] @ W[e]` (W read in place) | `dX [sum_m, K]` bf16 |
| `cake_moe_grouped_gemm_nondet_train_wgrad(g, x, offs, out=None, out_dtype=None, num_groups=None, *, accumulate=False)` | `dW[e] = G[offs[e-1]:offs[e]].T @ X[offs[e-1]:offs[e]]`; with `accumulate=True`, `out[e] += dW[e]` | `dW [E, N, K]` bf16 or fp32 |

## Device slices (`m_indptr[0] > 0`)

An `m_indptr[E + 1]` may start above 0. The call then covers the rows
`[m_indptr[0], m_indptr[E])` of the whole `x` / `g`, in absolute row numbers:
for example the experts `e0 .. e1 - 1` of a larger table, one chunk of experts
at a time, without copying rows or reading the table on the host.

```python
# m_indptr: [E_all + 1] int32 on the device; x: [R, K], g: [R, N]: all routed rows
chunk = m_indptr[e0 : e1 + 1]  # a view; chunk[0] may be above 0
y = torch.empty(R, N, dtype=torch.bfloat16, device=x.device)
cake_moe_grouped_gemm_nondet_train_forward(
    x, w[e0:e1], chunk, out=y
)  # writes rows chunk[0] .. chunk[-1] - 1 of y
dw = cake_moe_grouped_gemm_nondet_train_wgrad(g, x, chunk, num_groups=e1 - e0)
```

- Rows outside `[m_indptr[0], m_indptr[E])` do not affect the results and are
  not written: the forward and the data gradient leave those rows of `out` as
  they are, so slices of disjoint rows may write one `out`, also from different
  streams. The entries must be nondecreasing row numbers of the operands, at
  most `sum_m`.
- The weight gradient reads the `[E + 1]` form only with `num_groups=E`;
  without it, `E + 1` entries are `E + 1` end offsets.
- The kernels read `m_indptr[0]` on the device at every launch: a prepared
  launch and a CUDA graph that captured it follow new boundaries, the first
  entry included.
- Programs: the `m_indptr` form binds the lead twins of the programs (the
  routes `<route>_lead` of `cake_jit`, programs `<program>_lead` with
  `twin_of`); the `[E]` form
  binds the programs themselves (`launch.bound_routes`, `launch.bound_programs`
  name them). A process JIT-compiles a twin at its first call where the package
  ships no prebuilt build of it.
- Cost: the twins read `m_indptr[0]` once per role, and some launches are
  slightly slower (most a weight gradient with a split tail). When
  `m_indptr[0]` is 0, pass `m_indptr[1:]` (the `[E]` form): it binds the
  original programs at no extra cost and gives the same bits.
- Bits: the plan (k tile, stage, grid, tail split) comes from the shapes, and
  `sum_m` is `x.shape[0]`, every row, not the rows of the slice. A slice gives
  the bits of the host-offset call over its rows (`x[m_indptr[0]:m_indptr[E]]`
  with `offs = m_indptr[1:] - m_indptr[0]`) when the two calls plan the same.
  When they plan differently (for example the rows per group cross
  `k512_min_rows_per_group`), it gives the bits of that host-offset call with
  its rows padded by rows of no group to the same `sum_m`, which plans the
  same. Both results repeat bit for bit and meet the same accuracy bar.
- A slice with no row and `accumulate=True` (`m_indptr[0] == m_indptr[E]`)
  still launches, as the host does not read the table. On the composed route its add of the scratch's exact zeros turns a `-0.0` in
  `out` into `+0.0`, as do the deterministic copies (they add an empty group's
  exact zeros); this package's own fused builds do not write empty groups. The
  values are equal. The host-offset call with no row launches nothing.
- Autograd: `cake_moe_grouped_gemm_nondet(x, w, chunk)` writes only the slice's rows of
  `Y` and of the gradient of `x`; the other rows of these new tensors are
  uninitialized (`torch.empty`). Summing the `x` gradients of several slices
  of one shared `x` is therefore not supported: a sliced layout calls the
  op-level functions with caller-owned outputs.

## Mode rules

The module is the mode: this package and `cake_pplx.cake_moe_grouped_gemm_nondet_train`
are the non-deterministic mode only, every public name carries `nondet`, and
nothing here routes to the deterministic module:

| call | result |
| --- | --- |
| any entry point of this package or of `cake_pplx.cake_moe_grouped_gemm_nondet_train` | this package |
| a `deterministic` argument (`True` or `False`) | `TypeError` before anything runs: no entry takes one |
| a fourth argument of `CakeMoEGroupedGemmNondetFunction.apply(x, w, offs)` other than `None` (an internal slot; the fifth is `fuse_wgrad_accumulation`) | `TypeError` |
| a call under `torch.use_deterministic_algorithms(True)` | the same launches and bits as without the mode: every launch of this release runs in a fixed order, so none raises PyTorch's non-determinism alert; never a deterministic fallback |

Every launch of this release runs in a fixed order, so
`CakeMoEGroupedGemmNondetLaunch.order_varying` is `False` for every launch. The
alert stays for an order-varying launch: a weight gradient planned with
`plan["unordered_tail"]` and a split tail (`plan["tail_splits"] > 1`), which
only an architecture listed in `HOST_PLAN_CONSTANTS["unordered_tail_archs"]`
plans. That list is empty. For such a launch,
`cake_moe_grouped_gemm_nondet_train_wgrad`, `CakeMoEGroupedGemmNondetLaunch.launch()`
and the backward of `CakeMoEGroupedGemmNondetFunction` would raise PyTorch's
non-determinism alert immediately before it runs (`RuntimeError`, nothing
launches; `warn_only=True`: a `UserWarning`, then the launch runs). The alert
names the counterpart in `cake_pplx.cake_moe_grouped_gemm_det_train`, and the
caller's line for a direct call or a frame of PyTorch's autograd for the
backward. A prepared launch checks at every `launch()`; under CUDA graph
capture that check runs when the launch is captured, not at replay. The
preparation never alerts. No tape, saved tensor or workspace crosses between
this package and the deterministic one.

Under `torch.use_deterministic_algorithms(True)` this package runs the same
launches as without the mode and gives the same bits: no launch of this release
alerts (above). It never falls back to the deterministic package: use
`cake_pplx.cake_moe_grouped_gemm_det_train` where the deterministic package's
bits are required.

What differs from the deterministic module:

- `fwd`, `dgrad` and the weight gradient with the 256-wide k tile run this
  package's copies of the deterministic programs and host plan, the L2
  evict-first twins of the wide tile included: bitwise the deterministic
  outputs.
- The weight gradient with the 512-wide k tile runs builds of the
  deterministic package's k512 forms (`main`, `main_wave`, `main_halves`,
  `main_wave_halves`, `main_halves_k256t`) that finish their split tail in
  the same launch (the ordered one-launch tail). The split tail is the tiles
  of the last partial wave, cut into `tail_splits` k-step units over the
  clusters. Unit `s` of split tail tile `j` stores its fp32 partial to slot
  `j * tail_splits + s` of `tail_sums` and counts its arrival on the tile's
  tickets (`tail_tickets`). The tile's last unit to arrive sums the tile's
  slots from 0.0 in slot order, rounds the sum once and stores it (an `_acc`
  build adds the sum into C once). The slot order does not depend on the
  order in which the units arrive. The deterministic package writes the
  units' fp32 partials and sums them in slot order in a second launch; this
  package launches one kernel and keeps no per-preparation partials, but for
  the deterministic copies (accumulate mode and the overwrite copies, below),
  which run the deterministic package's builds with its two-launch tail and
  give its bits.

Numerical contract: every output (`Y`, `dX`, `dW` in bf16 or fp32, and the
accumulated `out` or `w.main_grad`) repeats bit for bit for the same inputs,
shapes, device SM count and configuration. The SM count and the host plan
constants fix the tail plan (`tail_splits`). `Y` and `dX` are bitwise the
deterministic package's, and so is `dW` wherever the 256-wide k tile runs or
the 512-wide k tile does not split its tail. Every whole tile is reduced by
one CTA pair over the group's rows in a fixed order, and a split tail tile
sums its units in slot order. The bits of the 512-wide k tile's `dW` depend
on the SM count and on `tail_splits`. They can differ from the deterministic
package's bits, whose tail plan and group order differ; a call that binds
the deterministic copies (an accumulate or an overwrite) gives the
deterministic package's bits. bf16 operands, fp32
accumulation, one round-to-nearest rounding to bf16 (or the fp32 store), the
layouts, the offsets contract (no host synchronisation, no caller padding) and
the exact zeros of empty groups in overwrite mode are unchanged; the tests
judge every output against a naive BF16 implementation (see
[Accuracy](#accuracy)).
The descriptor-ring and short-group fixes for groups shorter than one k-step
live in the shared kernel body and host plan. The kernels use no cooperative launch, and the autograd
entry saves only the tensors that backward reads; the latency under resident
kernels and the shared-memory carveout wait are not
addressed by this package. The slot sum of a split tail tile uses fp32 adds
without flush to zero, as the deterministic tail reduce does. Whether the
tensor-core fp32 accumulation keeps subnormal values is not measured.

This is a local operator: on a context-parallel rank it runs on that rank's
local rows; it adds no collective and no KCP form, and a parameter gradient's
reduction across ranks stays with the caller.

## Weight-gradient accumulation

`cake_moe_grouped_gemm_nondet_train_wgrad(..., out=out, accumulate=True)` (and
`cake_moe_grouped_gemm_nondet_train_prepare_wgrad(..., accumulate=True)`) adds the weight gradient
into the caller's `out` instead of overwriting it: `out[e] += G[e].T @ X[e]`,
Megatron's `gradient_accumulation_fusion` into an fp32 or bf16 `main_grad`.
`cake_moe_grouped_gemm_nondet(..., fuse_wgrad_accumulation=True)` does the same in its
backward into `w.main_grad` (below). Both default to off; with the defaults
the routes, programs, plans and bits are unchanged, and `plan["accumulate"]`
is `"off"`.

The fused accumulate builds of this release add into an **fp32** or a
**bf16** `out`: the 512-wide k tile's half-release forms have accumulate
builds for both dtypes (feature matrix below). An fp32 build adds the tile
into C with one fp32 add per element; a bf16 build has one writer per
element, which reads C, adds the bf16 overwrite's value to it in fp32 and
stores the sum rounded to bf16, the bits of the composed route's same-dtype
`out.add_` (autograd's AccumulateGrad) of that overwrite.

The host plans an accumulating launch exactly as the overwrite of `out.dtype`
(route, k tile, stage, grid, tail split, raster, wave mode) and records how it
adds in `plan["accumulate"]`:

| `plan["accumulate"]` | when | what runs |
| --- | --- | --- |
| `"fused"` (deterministic copies) | checked first: the 512-wide k tile, a rule of `HOST_PLAN_CONSTANTS["det_copy_accumulate_rules"]` names the call (below), the route serves this package's copy of the deterministic package's accumulate build the rule names (the selected stage's, `stage + "_acc_st"`, or the queue walk's, `"main_halves_queue_acc_st"`, for a rule with `"queue": True`) and the route of the split tail (the 256-wide k tile's for `main_halves_k256t`) the copy of its tail reduce's (`"tail_reduce_acc"`), both libraries can load, and `out` is 32-byte aligned | the deterministic package's two-launch plan (`tail_plan`, `plan["ordered_tail"]` False): the main launch adds the whole tiles into C and stores the split tail's fp32 partials into a `partials` buffer the preparation allocates, and when the tail is split the tail reduce sums them in their fixed order and adds the sum into C once (`stages == (copy, "tail_reduce_acc")`, the copy alone without a split tail); the deterministic package's bits |
| `"fused"` | the 512-wide k tile with its ordered one-launch split tail (`plan["ordered_tail"]`), the route serves the selected stage's accumulate build (`stages == (stage + "_acc",)`) on the architecture, that build's library can load (below), and `out` is 32-byte aligned (base, row pitch, expert pitch); or an fp32 `out` that is not, with a 4-byte base and 16-byte row and expert pitch (`ACC_C4_ALIGN`), where the route serves the unaligned-C build (`stages == (stage + "_acc_c4",)`) and its library can load | one launch whose epilogue reads C and adds the tile into it (the unaligned-C build reads C's alignment from the pointer and adds each element once in scalar, v2 and v4 pieces: the same bits); no new workspace, nothing allocated after the first launch on a stream |
| `"composed"` | otherwise; `plan["accumulate_reason"]` is the first condition that fails: `"tile_k"` (the 256-wide k tile), `"tail"` (a two-launch tail: a `tail_reduce` stage after the main launch, which this release plans for the 512-wide k tile only with the deterministic copies), `"stage"` (no accumulate build of the stage for the dtype and architecture: the `main` / `main_wave` forms), `"min_cuda"` (the build cannot load), `"alignment"` (a bf16 `out` that is not 32-byte aligned, or an fp32 `out` that is neither 32-byte aligned nor of `ACC_C4_ALIGN`), the last two warning once per process, or `"rule"` (a call that would be fused but a rule of `HOST_PLAN_CONSTANTS["composed_accumulate_rules"]` names, below) | the overwrite into a contiguous scratch of `out.dtype`, then `out.add_(scratch)` on the same stream |

The route is chosen by a static rule (nothing is compiled, loaded or
test-built to decide it): an accumulate build is bound when its prebuilt
library exists under `aot/`, or else when the version of the JIT shim's
toolkit reaches the build's `build.json` `min_cuda`, with `nvcc` under the CUDA
path and `CAKE_PPLX_DISABLE_JIT` unset (the loader's own rule). The fp32
accumulate builds use the PTX ISA 9.4 `red.add.noftz.f32` form, so their
`min_cuda` is 13.4 on `sm_100a` and `sm_103a` (13.5, the floor of every build,
on `sm_107a`); an ahead-of-time build with an older toolkit ships no library
for them, and with a JIT toolkit below that floor the call composes
(`"min_cuda"`) instead of failing. The bf16 accumulate builds use no
reduction and keep their twins' floor.

A rule of `HOST_PLAN_CONSTANTS["composed_accumulate_rules"]`
(`wgrad_composed_rule`) sends a call that would be fused to the composed route
(`"rule"`). It names the device's architecture and SM count, the dtype of
`out` (`"bfloat16"` / `"float32"`) and a range `[min, max]` holding the group
count (`max` None: no upper end), may name the selected stage (before the
queue walk; a rule without it names every stage), and may bound the rows, the
mean rows per group, `N` and `K` as a `queue_walk` rule does. The composed route binds the overwrite's programs, so
the overwrite's `queue_walk` rules bind them. The first rule names every bf16
accumulate on 152-SM sm_103a (GB300; any stage, group count and shape), where
the fused build was never faster than the composed route. Timed per call
against the composed route of the previous release (eight cells over two hosts
per group), the fused build was slower in 10 of 24 groups and faster in none,
e.g. 4258 against 4151 us (composed) eager and 4157 against 4048 us in a CUDA
graph at `N` 4096, `K` 6144, E32 and 131072 rows; with the same binary forced
to compose, `N` 6144, `K` 2048, E16 and 327680 skewed rows ran 4692 us
composed against 4728 us fused in a CUDA graph. The composed scratch is `E * N * K` elements (384 MiB at
that call). The second rule names the bf16 accumulate on 212-SM sm_107a
(VR200) whose selected stage is `main_halves` (any group count and shape;
`main_halves_k256t` is not named: it keeps its fused build, or binds the
deterministic copies at the three shapes the copy rules name for it). Timed
per call against the composed route of the previous release (eight cells over
two hosts per group), the fused build was slower in all 8 groups at `N` 4096,
`K` 4096 and 6144, E32 and 131072 rows, e.g. 2526 against 2435 us in a CUDA
graph at `K` 6144, while the deterministic package's fused build was faster
there; the scratch is 1.5 GiB at that call. A call that a rule of
`HOST_PLAN_CONSTANTS["det_copy_accumulate_rules"]` names binds the
deterministic copies where they can bind, so the second rule, and the first at
the ten sm_103a bf16 shapes the copy rules name, name only such a call whose
copies cannot (a library that cannot load, a route without them).
The deterministic package keeps its fused builds, and every other call keeps
its route.

A rule of `HOST_PLAN_CONSTANTS["det_copy_accumulate_rules"]`
(`wgrad_det_copy_rule`) sends a call to the deterministic copies. It names the
device's architecture and SM count, the dtype of `out`, the selected stage
(before the queue walk) and a range `[min, max]` holding the group count, and
may bound the rows, the mean rows per group, `N` and `K` as a `queue_walk` rule
does. A rule with `"queue": True` binds the copy of the queue walk's build; the
rule alone decides the queue walk of a copy (no `queue_walk` rule is read for
it). The shipped rules name the accumulate:

- on 212-SM sm_107a (VR200) whose selected stage is `main_halves` (any group
  count and shape);
- on 212-SM sm_107a (VR200) whose selected stage is `main_halves_k256t` at three
  bf16 shapes (E, rows, `N`, `K`): 16, 327680, 6144, 2048; 8, 131072, 6144,
  2048; 32, 327680, 4096, 1024;
- on 212-SM sm_107a (VR200) whose selected stage is `main_halves` at one fp32
  shape (E, rows, `N`, `K`): 32, 131072, 4096, 4096;
- on 148-SM sm_100a (B200) at seven bf16 shapes (E, rows, `N`, `K`): 33,
  135168, 4096, 2048; 16, 131073, 4096, 4096 (queue walk); 16, 327680, 6144,
  2048 (queue walk); 32, 131072, 4096, 6144; 4, 112576, 6144, 2048; 32, 131072,
  4096, 2048; 16, 131072, 4096, 4096 (queue walk);
- on 148-SM sm_100a (B200) at three fp32 shapes (E, rows, `N`, `K`): 6, 16384,
  1024, 4096; 8, 8192, 256, 4096 (queue walk); 33, 65537, 7168, 7168;
- on 152-SM sm_103a (GB300) at ten bf16 shapes (E, rows, `N`, `K`): 32,
  131072, 4096, 2048; 16, 327680, 6144, 2048 (queue walk); 32, 131072, 4096,
  6144 (queue walk); 4, 112576, 6144, 2048; 32, 655360, 4096, 4096; 32, 655360,
  3840, 7168 (queue walk); 8, 131072, 6144, 2048 (queue walk); 8, 131072, 7168,
  2048 (queue walk); 8, 131072, 4096, 1024; 33, 65537, 7168, 7168 (queue walk),
  whose 512-wide k tile a `k512_tile_rules` rule gives only to an `out` of the
  32-byte storage class (`"align"`), as in the deterministic package; an `out`
  16 bytes in or with a row pitch 16 bytes over `K` keeps the 256-wide tile and
  its route;
- on 152-SM sm_103a (GB300) at two fp32 shapes (E, rows, `N`, `K`): 6, 16384,
  1024, 4096; 8, 16384, 2048, 4096 (queue walk).

At each of these shapes but eleven (the three sm_103a bf16 8-group ones;
sm_100a 33, 65537, 7168, 7168; the sm_103a bf16 32, 655360, 3840, 7168; both
sm_103a fp32 shapes; the three sm_107a `main_halves_k256t` shapes; the sm_107a
fp32 shape) the deterministic package's fused accumulate was faster than this
package's route in the same process on every group of that shape (eager and
CUDA graph, `offs` and `m_indptr` row tables). At the two sm_103a bf16 8-group
shapes with `K` 2048, where both packages' `queue_walk` rules name the call,
the deterministic queue walk's fused build ran faster than this package's
composed route on its own queue walk in the median of all 40 groups (balanced,
skewed, one, two and four of eight groups empty; eager and graph; `offs` and
`m_indptr`), by 0.3 to 2.7 % of the group medians, confirmed in 35 of them: for
example 2350.4 against 2382.7 us eager at `N` 7168 with four of eight groups
empty and an `m_indptr` row table (cuDNN 2449.6 us). At the sm_103a bf16
8-group shape with `N` 4096 and `K` 1024 the deterministic package's fused
accumulate ran faster than this package's composed route in a balanced split
with an `offs` row table, eager and in a CUDA graph (by 2.0 to 2.7 % in the
median of the paired cells, the arms prepared in a balanced order): for example
699.2 against 710.5 us eager (cuDNN 721.8 us). At the other eight this
package's route was slower than the deterministic package in the same process
in some group of the shape, so the call runs the deterministic package's
machine code and plan there, even where this package's own route was faster in
another group of the shape. The host reads the shape only, so a skewed split of
the same shape binds the same copies.
Other SM counts and shapes keep their routes. The copies are the deterministic
package's builds and their lead twins under this package's names: on the bf16
routes `main_halves_acc_st` (sm_100a, sm_103a, sm_107a),
`main_halves_k256t_acc_st` (sm_107a), `main_halves_queue_acc_st` and
`main_wave_halves_acc_st` (sm_100a, sm_103a) and `tail_reduce_acc` (all
three); on the fp32 512-wide k tile route `main_halves_acc_st` and
`tail_reduce_acc` (all three) and `main_halves_queue_acc_st` (sm_100a,
sm_103a).

`out` is required (`out_dtype` None or `out.dtype`) and must not overlap
itself (row stride at least `K`, expert stride at least `N` row strides: an
expanded `out` is refused) nor share memory with `g`, `x` or `offs`; both
routes check this before running anything (`ValueError`). Row and expert
padding is allowed and never read or written. `launch()` and every CUDA graph
replay add again: a prepared accumulate launch is not idempotent. A fused
launch bumps `out._version` when it is launched or captured (the composed
`add_` bumps it itself). `sum_m == 0` launches nothing and leaves `out`
unchanged. The composed route's scratch (`E * N * K` elements of `out.dtype`,
the size of the weight gradient) is owned by the prepared launch, as its
descriptor slots are: keep the launch alive while any CUDA graph that captured
it may replay (the graph does not keep the scratch alive), and do not have one
prepared composed launch in flight on two streams at once. Inside a captured
backward, the scratch is allocated from, and returned to, the graph's pool
within that backward. As for any in-place operation, two launches into the
same `out` on different streams must be ordered by the caller.

Numerical contract:

- Fused (bf16 `out`): the tile's fp32 sum rounded to bf16 (the bf16
  overwrite's value), added into C in fp32 and rounded to bf16 once:
  `RN_bf16(out + dW_bf16)`, AccumulateGrad's bits for a whole tile.
- Fused (fp32 `out`): `out <- out + dW` with one round-to-nearest fp32 add of
  the tile's fp32 sum into C. Every whole tile is bitwise `out0.add_(dW32)`,
  where `dW32` is the fp32 weight gradient of the same plan; that add keeps
  subnormals (no flush to zero).
- A split tail tile (512-wide k tile, `tail_splits > 1`) adds `C + S` once,
  where `S` is the tile's fp32 sum of its slots in slot order: the value the
  fp32 overwrite of the same plan stores for that tile (a bf16 build rounds
  `S` to bf16 first, as the bf16 overwrite does). So the tile is also
  `out0.add_(dW)` with the overwrite in `out`'s dtype, and it repeats bit for
  bit as the overwrite does. The slot sum adds without flush to zero (above).
- Deterministic copies: the deterministic package's fused accumulate, for a
  bf16 `out` `RN_bf16(out + dW_bf16)` with the deterministic bf16 overwrite,
  for an fp32 `out` `out + dW` with one fp32 add (a split tail tile's partials
  summed by the tail reduce in a fixed order): the bits of
  `cake_moe_grouped_gemm_det_train_wgrad(..., accumulate=True)` on the same
  device.
- Composed: the overwrite's `dW` in `out.dtype` added by `out.add_`. For a
  bf16 `out` that is `RN_bf16(out + dW_bf16)`, AccumulateGrad's bits.
- An empty group's `out[e]` is not read or written by this package's own
  fused builds (its bits, `-0.0` and NaN payloads included, stay). The
  deterministic copies add the group's exact zeros, as the deterministic
  package does: `out.add_`'s bits, so a `-0.0` becomes `+0.0` and a NaN the
  canonical NaN. The composed route has the semantics of `out.add_`: the values
  are kept, but `-0.0` may become `+0.0` and a signaling NaN is quieted. The
  published contract is the composed one; bitwise-untouched empty groups are a
  property of this package's own fused builds.

`cake_moe_grouped_gemm_nondet(x, w, offs, fuse_wgrad_accumulation=True)`
follows Megatron and Transformer Engine: `w.main_grad` must be an fp32 or bf16
tensor of `w`'s shape on its device with unit stride along the last dimension
(checked at the forward call when autograd records it, that is when `w`
requires grad and grad mode is on, so not under `torch.no_grad()`; and again
at the backward, which reads `w.main_grad` then, so a re-pointed buffer is
honoured).
The backward adds into it (fused where the route serves it, for an fp32 and a
bf16 `main_grad`, else composed) and returns for `w` a fresh `torch.empty`
of `w`'s shape and dtype when `w` has the attribute `grad_added_to_main_grad`
(it is set to `True`; `torch.zeros` when `w.zero_out_wgrad` is true), else
`None` (`w.grad` stays untouched and no gradient hook of `w` fires). `x.grad`
is unchanged, bitwise. Every backward adds: `retain_graph` twice adds twice,
and a `torch.autograd.grad(..., inputs=...)` that excludes `w` still adds into
`w.main_grad`, so zero-bubble (split backward-input / backward-weight)
schedules are not supported. A `w` that does not require grad is never added
to. The flag raises `NotImplementedError` under `torch.jit.trace`,
`torch.compile` and in a `create_graph` backward; under a reentrant checkpoint
`w` arrives detached without `main_grad` (`ValueError`; use
`use_reentrant=False`).

Peak memory of one weight gradient into an fp32 `main_grad` (`S = E * N * K`
elements): against an fp32 `dW` followed by `main_grad.add_` (a `4 * S`-byte
temporary), the fused route with `grad_added_to_main_grad` saves `2 * S` bytes
(its bf16 placeholder of `2 * S` bytes remains; without the attribute it saves
`4 * S`); against Megatron's unfused path (a bf16 `w.grad` of `2 * S` bytes,
then the fp32 add) the peak is equal. The benchmark's accumulation arms report
the measured peak.

The module `cake_pplx.cake_moe_grouped_gemm_nondet_train` takes the same keywords
and hands them to this package; it has no deterministic route.

```python
from cake_pplx.cake_moe_grouped_gemm_nondet_train import (
    cake_moe_grouped_gemm_nondet,
    cake_moe_grouped_gemm_nondet_train_prepare_wgrad,
)

# Megatron-style fused accumulation into an fp32 main_grad
w = torch.nn.Parameter(torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda"))
w.main_grad = torch.zeros(E, N, K, dtype=torch.float32, device="cuda")
# (Megatron's DDP also sets w.grad_added_to_main_grad; the backward then returns a
# placeholder gradient for its hooks.  Without the attribute w.grad stays None.)
for x, g in micro_batches:
    y = cake_moe_grouped_gemm_nondet(x, w, offs, fuse_wgrad_accumulation=True)
    y.backward(g)  # w.main_grad[e] += G[e].T @ X[e]; x.grad as usual

# Low level: add into any fp32 / bf16 buffer
launch = cake_moe_grouped_gemm_nondet_train_prepare_wgrad(
    g, x, offs, out=main_grad, accumulate=True
)
launch.launch()  # main_grad += dW; launch.plan["accumulate"] is "fused" or "composed"
```

## Weight-gradient overwrite copies

An overwriting weight gradient (`accumulate=False`, `plan["accumulate"]`
`"off"`) on the 512-wide k tile binds this package's copies of the
deterministic package's overwrite builds where a rule of
`HOST_PLAN_CONSTANTS["det_copy_overwrite_rules"]`
(`wgrad_det_copy_overwrite_rule`) names the call. A rule names the device's
architecture and SM count, the dtype of `out` (`"bfloat16"` / `"float32"`),
the stage the host selects (before the queue walk and the off-32 stage), a
range `[min, max]` holding the group count and the storage class of `out`
(`"align"`: 32 where its base, row pitch and expert pitch are 32-byte
aligned, 16 where they are 16-byte aligned only; an `out` of neither class
matches no rule), and may bound the rows, the mean rows per group, `N` and
`K` as a `queue_walk` rule does. Its `"copy"`
names the deterministic package's stage of the call, which may differ from the
selected stage (the shipped rules name `main_halves`, `main_halves_queue` and
`main_wave_halves`); its `"raster_rows"`,
where it has one, sets the raster. No `queue_walk` rule is read and no off-32
stage is chosen for the call. The route must serve the copy
(`rule["copy"] + "_st"`) and this package's copy of the tail reduce at the
512-wide k tile (`tail_reduce_st`), and both libraries must load; else the
call keeps its route.

The host plans the deterministic package's two-launch tail
(`plan["ordered_tail"]` False): the main launch stores the whole tiles and
the split tail's fp32 partials into a `partials` buffer the preparation
allocates, and when the tail is split the tail reduce sums them in their
fixed order and stores each tile once (`stages == (copy, "tail_reduce_st")`,
the copy alone without a split tail). The copy writes into `out` where its
stores fit it, else through a contiguous scratch that the launch owns (as the
output alignment rules of the deterministic package). `out` gets the bits of
`cake_moe_grouped_gemm_det_train_wgrad(...)` on the same device; empty groups
get exact zeros and padding is never written.

A rule of the 32-byte class with a true `"composed"` key also names the
composed accumulate of the call (`accumulate=True` into an `out` that is not
32-byte aligned, `plan["accumulate_reason"]` `"alignment"`): the copies write
the overwrite into the contiguous scratch of the composed route with the same
two-launch plan, and `out.add_` adds the scratch, as the deterministic
package's composed route does with its own builds; `out` gets the bits of
`cake_moe_grouped_gemm_det_train_wgrad(..., accumulate=True)`. The host reads
the rules for such an accumulate only where a rule with the key names its
architecture, SM count and output and holds its group count, rows, `N` and
`K`; any other accumulate reads no `det_copy_overwrite_rules` rule.


The shipped rules name the overwrite:

- on 148-SM sm_100a (B200) at one bf16 shape (E, rows, `N`, `K`, storage class,
  copied stage): 64, 131073, 7168, 2048, 32-byte, `main_halves_queue`;
- on 148-SM sm_100a (B200) at eight fp32 shapes (E, rows, `N`, `K`, storage
  class, copied stage): 6, 16384, 1024, 4096, 32-byte, `main_halves`; 6, 16384,
  1024, 4096, 16-byte, `main_halves`; 4, 16384, 2048, 7168, 32-byte,
  `main_wave_halves`; 8, 8192, 256, 4096, 32-byte, `main_halves`; 8, 8192, 256,
  4096, 16-byte, `main_halves`; 33, 65537, 7168, 7168, 32-byte, `main_halves`;
  33, 65537, 7168, 7168, 16-byte, `main_halves`; 16, 655360, 6144, 1024,
  32-byte, `main_halves_queue`;
- on 152-SM sm_103a (GB300) at sixteen fp32 shapes (E, rows, `N`, `K`,
  storage class, copied stage): 32, 327680, 7168, 2048, 32-byte,
  `main_halves_queue`; 16, 16384, 7168, 4096, 32-byte, `main_halves_queue`; 16,
  16384, 7168, 4096, 16-byte, `main_halves_queue`; 24, 98304, 4096, 5632,
  16-byte, `main_halves_queue`; 6, 131072, 6144, 2048, 16-byte,
  `main_halves_queue`; 4, 16384, 2048, 7168, 32-byte, `main_halves_queue`; 4,
  16384, 2048, 7168, 16-byte, `main_halves_queue`; 16, 655360, 6144, 1024,
  32-byte, `main_halves_queue`; 16, 655360, 6144, 1024, 16-byte,
  `main_halves_queue`; 4, 131072, 6144, 2048, 16-byte, `main_wave_halves`; 6,
  16384, 1024, 4096, 32-byte, `main_halves`; 6, 16384, 1024, 4096, 16-byte,
  `main_halves`; 8, 8192, 256, 4096, 32-byte, `main_halves`; 8, 8192, 256, 4096,
  16-byte, `main_halves`; 33, 65537, 7168, 7168, 32-byte, `main_halves`; 33,
  65537, 7168, 7168, 16-byte, `main_halves`;
- on 152-SM sm_103a (GB300) at two bf16 shapes in both storage classes (E,
  rows, `N`, `K`, copied stage): 8, 131072, 6144, 2048, `main_halves_queue`; 8,
  131072, 7168, 2048, `main_halves_queue`; the two 32-byte rules also name the
  composed accumulate of these calls.

At each of the first five sm_100a and the first four sm_103a fp32 shapes and
storage classes, and at the sm_100a bf16 shape, the deterministic package's
overwrite was faster than this package's route in the same process on every
group of that shape and class (eager and CUDA graph, `offs` and `m_indptr` row
tables). At the two sm_103a bf16 shapes, where both packages' `queue_walk`
rules name the call, this package's own queue walk build ran slower than the
deterministic package's at `N` 6144 in 9 of the 12 groups of an `out` 32 or 16
bytes past its base or with a row pitch 16 bytes past `K` (by 0.5 to 0.9 % in
the median of the paired cells, the arms prepared in a balanced order): for
example 2084.1 against 2066.7 us eager with that row pitch. Their composed
accumulate (an `out` 16 or 8 bytes off its 32-byte alignment) on this package's
queue walk ran slower than the deterministic package's composed route at `N`
6144 in 6 of 8 groups (by 0.5 to 1.0 %): for example 2030.7 against 2012.8 us in
a CUDA graph. At the other shapes and classes this package's route was slower
than the deterministic package in the same process in some group of the shape,
so the call runs the deterministic package's machine code and plan there, even
where this package's own route was faster in another group of the shape. The
host reads the shape only, so a skewed split of the same shape binds the same
copies. Other SM counts, shapes and storage classes keep their routes.


## Usage

```python
import torch
from cake_pplx.cake_moe_grouped_gemm_nondet_train import (
    cake_moe_grouped_gemm_nondet,
    cake_moe_grouped_gemm_nondet_train_prepare_wgrad,
    cake_moe_grouped_gemm_nondet_train_wgrad,
)

E, N, K = 4, 4096, 6144
sizes = [28128, 28128, 28128, 28192]
sum_m = sum(sizes)
offs = torch.tensor(sizes, dtype=torch.int32, device="cuda").cumsum(
    0, dtype=torch.int32
)
x = torch.randn(sum_m, K, dtype=torch.bfloat16, device="cuda")
w = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
g = torch.randn(sum_m, N, dtype=torch.bfloat16, device="cuda")

dw = cake_moe_grouped_gemm_nondet_train_wgrad(g, x, offs, out_dtype=torch.float32)
y = cake_moe_grouped_gemm_nondet(x, w, offs)  # dX and dW in backward

# Prepare once, launch many (CUDA-graph capturable):
dw_launch = cake_moe_grouped_gemm_nondet_train_prepare_wgrad(g, x, offs)
dw = dw_launch.launch()
print(
    dw_launch.record_name,
    dw_launch.stages,
    dw_launch.plan["ordered_tail"],
    dw_launch.plan["unordered_tail"],
    dw_launch.plan["tail_splits"],
)
```

The module's functions hand off to the plain functions of the same names in
this package (`cake_moe_grouped_gemm_nondet_train_forward`, `_dgrad` and `_wgrad`
in the package root, `cake_moe_grouped_gemm_nondet_train_prepare_*` and
`CakeMoEGroupedGemmNondetLaunch` in `cake_backend`, `cake_moe_grouped_gemm_nondet`
and `CakeMoEGroupedGemmNondetFunction` in `cake_autograd`), which a vendoring
build calls directly. Importing the module loads none of this package.
`cake_moe_grouped_gemm_nondet_train_prepare_*` validates, allocates the output (when not given) and
the weight-gradient descriptor slots, resolves the route and binds the
generated programs, and returns a `CakeMoEGroupedGemmNondetLaunch` whose `launch()` passes
the operands' TMA descriptors by value and performs no host synchronisation.
There is no `grouped_mm_bf16` handoff: it stays in the deterministic package
(`cake_backend.grouped_det_mm_bf16_cake`).

`cake_moe_grouped_gemm_nondet(x, w, offs)` is a
`torch.autograd.Function` wrapper (`CakeMoEGroupedGemmNondetFunction`) that saves `x`, `w` and
`offs` only. Its forward is the deterministic forward (bitwise), so a
non-reentrant activation-checkpoint replay recomputes the same `Y`; its
backward produces `x.grad` with the `dgrad` programs and `w.grad` with the
`wgrad` programs in the dtype of `w`, accumulated into an existing `.grad` by
autograd as usual; forward and backward always run this package.
The wrapper launches the forward GEMM after `CakeMoEGroupedGemmNondetFunction.apply` returns,
that is after autograd saved `x`, `w` and `offs`, as for a built-in op. Under
`torch.utils.checkpoint(..., use_reentrant=False)` with early stop on (the
default), the recomputation therefore stops before this GEMM when these are
the last saves of the innermost checkpointed region; a later save in that
region (of its output or of any other tensor) makes it run, with the same
bits. A direct `CakeMoEGroupedGemmNondetFunction.apply(x, w, offs)` launches inside
`forward` and is always recomputed, as is the wrapper under `torch.jit.trace`
and `torch.compile`.

## Host plan and workspaces

Every decision is the deterministic package's (`cake_backend.py` carries the
same planner, constants and stage rules: grid, output tile, evict-first,
2 / 2 and 3 / 3 head / tail twins, probed queue split, one claim queue
(`one_queue_fwd`, and `one_queue_fwd_capture` for captured launches), k tile and its `k512_tile_rules`, wave sync, accumulator
release, k256 tail) and so is the capture reserve of the scheduler workspaces
of captured launches (`fill_capture_reserve`, `capture_reserve_stats`); see
that package's README.
The L2 evict-first twins
(`main_wide_ef`) follow the deterministic rules and constants: the data
gradient's on the architectures of `dgrad_evict_first_archs` (sm_100a, the
domain-scheduled twin; sm_107a, the A-collector twin) from the architecture's
`dgrad_evict_first_min_rows` rows per group and `K >= dgrad_evict_first_min_k`,
unless the reduction `N` is at most `dgrad_evict_first_skip_max_n`, and on
sm_107a also in the band of `dgrad_evict_first_band` (5120 to 16383 rows per
group, `N` 1536 to 4096, `K` 4096 to 7168, E8 to E64)
(`dgrad_evict_first`), the forward pass's on those of `fwd_lwh_ef_archs`
(sm_107a) for `K <= fwd_lwh_ef_max_k` (`fwd_lwh_ef`) and on those of
`fwd_evict_first_archs` (sm_100a, sm_103a) for `K >= fwd_evict_first_min_k`
(`fwd_evict_first`). The eviction priority changes no arithmetic. The 3 / 3
head / tail twins (`main_wide_ts33`, sm_103a) follow the deterministic rules too,
the short-reduction ones included (`dgrad_wide_ts33_short_n_min` to
`dgrad_wide_ts33_short_n`, `fwd_wide_ts33_short_k_min` to
`fwd_wide_ts33_short_k`). The 2 / 2 head / tail twin (`main_wide_ts22`: the
data gradient on sm_103a and sm_100a, the forward pass on sm_100a) follows the
deterministic rules too (`wide_ts22`: `wide_ts22_regions` and
`wide_ts22_envelope`, one launch included; `wide_ts22_box`: the sm_100a boxes
of `wide_ts22_boxes` over the reduction, width, groups and rows per group, at
any row stride, row chunks included), checked before the other wide twins. A wide stage needs a reduction of at least its
`wide_min_reduction` (`wide_takes_reduction`); a shorter call takes the
256-column tile, as in the deterministic package, and so does a call in a
short-reduction band of `wide_main_bands` (`wide_main_band`: sm_100a, reductions
448 to 512 of both ops and forward `K` 1024 with at most 1024 rows per group;
sm_103a, reductions 384 to 512 of both ops, except a forward pass at `K` 448 that
takes `main_wide_ts33` in row chunks, and data-gradient `N` 768 to 2048 with at most
512 rows per group, or `N` 576 to 2560 with at most 512 rows per group in one launch),
checked once the wide stage is chosen. A call that takes the 256-column tile launches
the posted build with staged stores (`main_stg`) in place of `main` as in the
deterministic package (`staged_main`: the sm_107a forward `K` 64 to 128 of
`staged_main_bands`, one launch), with the bits of `main`.
A data gradient that takes the 256-column tile launches the swapped-tail build
(`main_sw`) in place of `main` as in the deterministic package (`swapped_tails`: the
sm_103a data gradient at `N` 576 to 2624 with `K` 1280 to 7168, `N` 576 to 3584
with `K` 2048 to 7168, or `N` 3648 to 3712 with `K` 2048 to 7168 and at most 32768
rows, and at most 832 rows per group, or the sm_100a data gradient at `K` 4096
with `N` 576 to 1024 and 257 to 385 rows per group, of `swap_tail_bands`, one
launch; in place of `main_wide` and, on sm_100a, `main_wide_ts22` too), with the
bits of `main`. A weight
gradient of one group that takes the 256-wide k tile and `main` with fewer
tiles than SM pairs launches on every SM pair, every tile split, in the whole-line fp32
build `main_linef` and the two-launch tail reduce as in the deterministic
package (`wgrad_split_all`: the `sm_107a` of `split_all_archs` on a 212-SM
device, `split_all_sm_counts`, for at least `split_all_min_rows` and at most
`split_all_max_rows` rows (2561 and 131071; a call of fewer or more rows keeps
its plan), where its cost model `split_all_tail_plan`
splits the tiles), with the bits of `main` on that plan; its kernels write C
only into an `out` whose base address and row
stride are multiples of 32 bytes, a less aligned `out` through a contiguous
scratch (`copy_from`, or the composed accumulate) with the same plan and bits. A forward
or data gradient whose output span passes 2^31 - 1 elements launches in row
chunks on the architectures of `wide_rows_archs` (`sm_100a`, `sm_103a`,
`sm_107a`) as in
the deterministic package (wide outputs; `plan["row_chunks"]`,
`plan["grids"]`, the chunk row tables retained by the launch, with the same
rules: one prepared wide launch must not be in flight on two streams at once,
must be kept alive while a CUDA graph that captured it may replay and, after a
launch on another stream, must be kept alive until that launch completes), or,
where the route serves it, in one launch of the 64-bit row twin of its stage
as in the deterministic package (`rows64_stage`, `rows64_stages`:
`main_r64` on `sm_100a` and `sm_103a` for a reduction of at most
`rows64_main_max_reduction`; on `sm_103a` the bands of `rows64_main_bands`
take `main_r64`; `rows64_stages` names `main_wide_ts22_r64` for no stage, so a
wide call that selects `main_wide_ts22` keeps its row chunks; an `out` whose
row stride alone passes the span is refused as before). A call within the span
in a band of `main_r64_bands` launches `main_r64` as in the deterministic
package (`main_r64_band`).
A forward or data gradient whose reduction is at least
`wide_posted_min_reduction` (513) binds the posted twin of its wide stage that
`wide_posted_stages` names where the route serves it, as in the deterministic
package (`wide_posted_stage`; the twin gives the bits of the stage); a call that
a box of `wide_posted_skip_boxes` holds keeps its stage (`wide_posted_skip`).
Differences:

- Ordered one-launch tail (`plan_wgrad(..., ordered_tail=True)`): the
  512-wide k tile on the architectures of
  `HOST_PLAN_CONSTANTS["ordered_tail_archs"]` (`wgrad_ordered_tail`; sm_100a,
  sm_103a and sm_107a, every architecture of the k512 routes) binds the builds
  that take `tail_sums` and `tail_tickets`.
  `HOST_PLAN_CONSTANTS["unordered_tail_archs"]` (`wgrad_unordered_tail`) is
  empty: the registry holds no build that adds its split tail with unordered
  reductions. Both lists are extension points. The preparation raises
  `ValueError` for an architecture listed in both. An architecture listed in
  neither needs the deterministic k512 builds and a `tail_reduce` stage on
  those routes (a new render); without them the preparation raises
  `ValueError`. The one-launch tail plans its split from
  `HOST_PLAN_CONSTANTS["atomic_tail_plan"]` (`wgrad_atomic_tail_plan`, the
  cost model of `wgrad_tail_plan` over its own constants) and has no reduce
  launch (`tail_reduce_grid` None, `launches` 1). `plan["ordered_tail"]`
  (`True` on the 512-wide k tile), `plan["unordered_tail"]` (`False`),
  `plan["tail_splits"]`, `plan["tail_sum_elems"]` and
  `plan["tail_ticket_words"]` show the form of the tail and the workspace it
  needs. The 256-wide k tile keeps `tail_plan` and the two-launch tail reduce,
  and so do the deterministic copies of accumulate mode (`tail_reduce_acc`)
  and the overwrite copies (`tail_reduce_st`, the 512-wide k tile's).
- Tail workspaces: `tail_sums` (fp32, `num_tail * tail_splits * cluster_m *
  tail_tile_k` elements: one `cluster_m x tail_tile_k` slot per unit) and
  `tail_tickets` (u32, `num_tail * cta_group * TAIL_TICKETS_PER_CTA` words).
  Only the tickets rest at zero: a launch needs them zero at its start and
  leaves them zero (the tickets wrap). The slots have no rest state: every
  unit of a tile stores its slot before the tile's last unit reads the slots,
  so `tail_sums` is allocated with `torch.empty` and never cleared. Both are
  stream workspaces like `sched` and `wave_sync`: kept per (device, CUDA
  stream), allocated by the first launch on a stream that splits its tail
  (the tickets zeroed), replaced by a larger buffer when a later launch needs
  more, never shared by two streams. A launch under CUDA graph capture, or
  for a device that is not the current one, takes buffers of its own: the
  zero fill of the tickets is recorded with the launch, and no fill of
  `tail_sums` is recorded. A launch whose tail is not split passes
  one-element placeholders.
  `stream_workspace("tail_sums" | "tail_tickets", device, stream=None)`
  returns the buffer kept for a stream.
- Queue walk (`wgrad_queue_walk`): on sm_100a and
  sm_103a the 512-wide k tile routes also serve `main_halves_queue` and
  `main_halves_queue_acc`, the half-release build whose
  tiles before the split tail are claimed from one global counter in tile
  order instead of strided over the clusters, so the tiles in flight are
  consecutive and tiles that read the same G or X strip run at nearly the same
  time. Each tile keeps its k-step order, so the build gives the bits of the
  same build on the strided walk. The host binds it in place of the stage it
  selects where a rule of `HOST_PLAN_CONSTANTS["queue_walk"]` names the
  device's architecture and SM count, the selected stage (`main_halves` /
  `main_wave_halves`), the output (`"bfloat16"` / `"float32"` overwrite, the
  fused bf16 accumulate under `"bfloat16"` (its rules timed on the bf16
  overwrite), `"accumulate"` for the fused fp32 accumulate) and a range
  holding the group count (both ends included); `launch.stages` names the
  bound stage, and the plan is the selected stage's, except that a rule with a
  `"raster_rows"` key (`QUEUE_RULE_RASTER`, 0 or 1) sets the launch's tile
  order (`plan["raster_rows"]`; `wgrad_queue_rule` returns the first rule
  naming the call). A rule may also bound the call with optional
  `[min, max]` pairs, both ends included and a `None` end leaving that side
  open, each applying only where the rule has its key (`QUEUE_RULE_BOUNDS`):
  `"rows"` on the rows `sum_m`, `"rows_per_group"` on the mean rows per group
  (compared exactly: `min * E <= sum_m <= max * E`), `"n"` on `N` and `"k"`
  on `K` of `dW[e]`. All are known on the host; for an `m_indptr` row table
  `sum_m` is every row of `g` and `x`, not the rows of the slice, so a
  device-slice call binds the queue walk exactly where the `[E]` call over
  the same operands does. The rules: sm_100a with 148 SMs (B200):
  `main_wave_halves`, E4 to E32, and `main_halves`, E8 to E32, for bf16 and the fused accumulate;
  sm_100a with 152 SMs (GB200): `main_wave_halves`, E4 to E32, for the fused
  accumulate, and `main_halves`, E16 to E32, for bf16 (these rules have no
  optional bound). Tile-order rules (`"raster_rows": 0`, k blocks fastest,
  the first rules of the list), each bound to exactly its timed call:
  `main_halves` fp32 at `N` 6144, `K` 1024, E16 and 655360 rows on 148-SM
  sm_100a and 152-SM sm_103a; `main_halves` bf16 (the bound programs of a
  bf16 accumulate included, composed or fused) at `N` 6144, `K` 2048, E16 and
  327680 rows on
  152-SM sm_103a; `main_halves` fp32 at `N` 6144, `K` 2048, E6 and 131072 rows
  on 152-SM sm_103a; `main_halves` bf16 at `N` 7168, `K` 2048, E64 and 131072
  to 131073 rows on 148-SM sm_100a and 152-SM sm_103a (the call
  `k512_tile_rules` gives the 512-wide k tile). With k blocks fastest the adjacent tiles of the queue
  walk read the same G strip, the larger operand of these calls, at nearly the
  same time; timed in the sustained power-capped state (the same 2 s matmul
  before every arm, five rounds) they ran 5045 against 5205 us (GB300, fp32
  E16), 5091 against 5281 us (GB300, bf16), 2024 against 2040 us (GB300,
  fp32 E6) and 6150 against 6359 us (B200, fp32 E16) on their stage, and the
  E64 call (3 s of back-to-back calls per round) 2299 against 2319 us (GB300)
  and 2813 against 2984 us (B200). Two exact rules without a tile order bind
  `main_halves` bf16 at the two small-M calls `k512_tile_rules` gives the
  512-wide k tile on 152-SM sm_103a (`N` 4096, `K` 7168, E32, 65536 rows;
  `N` 7168, `K` 7168, E33, 65537 rows). Two more exact rules without a tile
  order bind `main_halves` bf16 (the bound programs of a bf16 accumulate
  included) at `N` 6144 and `N` 7168, `K` 2048, E8 and 131072 rows on 152-SM
  sm_103a, the deterministic package's rules for the same calls: timed per
  call in one process (eight cells per group; balanced, skewed, one, two and
  four of eight groups empty; eager and graph; `[E]` and `m_indptr` row
  tables), the bf16 overwrite on the queue walk was faster in 39 of 40 groups
  (confirmed in 38) and mixed in one, e.g. 2080.9 against 2169.5 us eager at
  `N` 6144 with four of eight groups empty (cuDNN 2082.4 us). sm_103a with
  152 SMs (GB300):
  - `main_wave_halves`, bf16 and the fused accumulate, E4 to E32: `N <= 2048`
    with `K >= 4097` at any row count, and `N >= 2049` up to 196608 rows; at
    E32 also `N` 4096 with `K` 4096 to 7168 up to 327680 rows, and bf16 at
    `N` 2048 and `K` 4096 up to 327680 rows; at E8 also the fused accumulate
    at `N` 3072 to 4096 with `K` 6144 to 7168 up to 327680 rows, and bf16 at
    `N` 4096 with `K` 5120 to 6144 up to 262144 rows.
  - `main_halves`, the fused accumulate, E8 to E16, except E8 with `N` 4096
    and `K` 1024.
  - `main_wave_halves`, fp32, E4 to E32: `N` 2048 to 4096, `K` 5632 to 7168,
    65536 to 196608 rows and at least 4096 rows per group. `main_halves`,
    fp32, E8 to E16: `N` 6144 to 7168, `K` 2048, 8192 to 40960 rows per
    group. `main_wave_halves`, fp32, exactly at `N` 2048, `K` 7168, E4 and
    16384 rows (the stage's plan; the deterministic package's fp32 rule for
    `N` 2048 and `K` of 6144 or more binds this call too): timed with 3 s of
    back-to-back calls after the same 2 s matmul it ran 275.5 against 282.3 us
    per call (cuDNN 283.3 us). A composed fp32 accumulate binds these fp32
    rules too.

  These sm_103a rules were timed against the stage they replace on GB300 GPUs
  (nine GPUs of three host sets) at `N` 2048 to 4096 with `K` 4096 to 7168
  (`main_wave_halves`) and `N` 4096 to 7168 with `K` 1024 and 2048
  (`main_halves`), E4 to E32 and 65536 to 655360 rows (balanced, skewed and
  one empty group), eager and graph, `[E]` and `m_indptr` row tables. The
  0.3.5 rule for bf16 and the fused accumulate (`main_wave_halves`, every
  such call) named 49 timed calls that were slower than `main_wave_halves`,
  mostly at large row counts; the rules fitted to that timing name three of
  them, all at E32 and 327680 balanced rows (bf16 and the fused accumulate at
  `N` 4096 and `K` 4096; bf16 at `N` 2048 and `K` 4096), whose skewed twins
  were faster: the host does not see how the rows split, so these shapes
  keep their 0.3.5 binding. The E8 rules and the fused accumulate at E32
  with `K` above 6144 keep the 0.3.5 binding where the release timing on
  GB300 (three hosts) found calls that the fitted rules moved off the queue
  walk slower than 0.3.5: the fused accumulate at E8 (`N` 3072 with `K` 7168
  and 327680 balanced rows, `N` 4096 with `K` 6144 and 262144 skewed rows)
  and at E32 (`N` 4096 with `K` 7168, 327680 skewed rows), and bf16 at E8
  (`N` 4096 with `K` 5120 and 6144, 262144 rows). Every other timed call
  inside the rules fitted to the earlier timing was faster or level; no
  timed fp32 call inside them was slower, with balanced, skewed and
  one-empty rows (the fp32 bounds are the edges of the timed calls). `N`
  2048 was timed at `K` 4096 (level or slower on most calls) and `K` 7168
  (faster on every call); `K` between them was not timed. Every other call
  (other shapes, group counts or SM counts, sm_107a) keeps its stage. The
  queue build places its split tail as the host plans it, so on
  skewed groups its split tail tiles can differ in bits from `main_halves`'s
  slack placement (both ordered, both repeat bit for bit). It takes one more
  workspace, `sched`, which the host binds to the stream workspace
  `queue_sched`: two u32 words, zero before and after a launch (the last
  cluster to retire sets them back to zero), kept per (device, CUDA stream)
  like the other stream workspaces, so launches on one stream reuse them with
  no fill per launch; a capture or a launch for another device takes words of
  its own. `stream_workspace("queue_sched", device, stream=None)` returns the
  words kept for a stream. The host reads `queue_walk`, `k512_tile_rules`,
  `composed_accumulate_rules`, `det_copy_accumulate_rules` and
  `det_copy_overwrite_rules` through an index built once per list object, by
  architecture, SM count, stage (where a list is read by stage) and output, so
  a call reads only the rules that name its own; change a rule list by
  replacing it, not in place. A call that binds a deterministic copy reads no
  `queue_walk` rule, and an overwrite reads no `det_copy_accumulate_rules`
  rule. The overwrite of a composed accumulate reads its own index of the
  `det_copy_overwrite_rules` rules with a true composed key, so it reads no
  other rule of that list. The weight-gradient prepare keeps its route (tile,
  stages, copy rules, tail form, plan) for up to 256 call signatures
  (architecture, SM count, shape, output dtype, accumulate, the alignment
  classes of `out`, among them the storage class a `k512_tile_rules` rule
  reads, the row-table form, and the identity of the host plan constants'
  values), so a repeated call reads no rule; the checks of the call, the
  alignment of `out`, the workspaces and the bindings are read at every call. A
  caller that changes the constants in place, the program registry or a loader
  rule after a prepare calls `cake_backend.clear_prepare_memo()`.
- Slot memory: the kept slot buffer holds `tail_splits` slots per tail tile,
  so it is `tail_splits` times larger than one fp32 sum per tile. For each
  stream, the package keeps the largest buffer that a launch needed, for the
  life of the process. A launch needs `plan["tail_sum_elems"]` floats, at
  most `(clusters - 1) * 16 * 256 * 512`: at most `clusters - 1` tail tiles
  (one partial wave), each cut into at most `atomic_tail_plan["max_splits"]`
  = 16 units, each with one slot of 256 x 512 floats (256 x 256 for the
  k256-tail form). That bound is about 600 MiB per
  stream at 76 clusters (GB300) and about 840 MiB at 106 clusters (R200, 212
  SMs). Example: the gate/up projection with one group of 112,576 rows on
  GB300 splits 40 tail tiles into 9 units each, which takes about 180 MiB
  (about 20 MiB with one sum per tile).

## Build targets and layout

The programs are exact-architecture tcgen05 payloads for `sm_100a`, `sm_103a`
and `sm_107a`. `cake_jit.PROGRAMS` / `ROUTES`, `build.json` and `csrc/` are
written by the Cake export; `cake_build.py` is the shared loader, byte-identical
in every Cake package. The fwd, dgrad, 256-wide k tile weight-gradient and
tail-reduce programs are copies of the deterministic package's under this
package's prefix (`cake_moe_grouped_gemm_<digest>`, the same digests); the
512-wide k tile's routes bind the ordered one-launch tail builds.

| feature | sm_100a | sm_103a | sm_107a |
| --- | --- | --- | --- |
| `fwd` / `dgrad` `main`, `main_wide` | domain schedule | domain schedule | static schedule (A collector on `main_wide`) |
| `fwd` `main_wide_ef` / `main_wide_ts33` / `main_wide_ts22` | yes / - / yes | yes / yes / - | yes / - / - |
| `dgrad` `main_wide_ef` / `main_wide_ts33` / `main_wide_ts22` | yes / - / yes | - / yes / yes | yes / - / - |
| `dgrad` probed queue split | yes | yes | - |
| `fwd` one claim queue (wide tile, at least `one_queue_fwd_min_rows` rows) | yes (262,144 rows) | - | - |
| `fwd` captured one claim queue (wide tile, at least `one_queue_fwd_capture_min_rows` rows, dies differing by `one_queue_fwd_capture_min_pair_gap` SM pairs) | - | yes (131,072 rows, 4 pairs) | - |
| `wgrad` k256 `main` + two-launch `tail_reduce` | yes | yes | yes |
| `wgrad` k256 split-all `main_linef` + two-launch `tail_reduce` | - | - | yes |
| `wgrad` k256 `main_wave` | yes | yes | - |
| `wgrad` k512 ordered one-launch tail: `main`, `main_halves` | yes (planned walk, slack tail) | yes (planned walk, slack tail) | yes (planned walk, slack tail) |
| `wgrad` k512 ordered one-launch tail: `main_wave`, `main_wave_halves` (wp8) | yes | yes | - |
| `wgrad` k512 ordered one-launch tail: `main_halves_k256t` | - | - | yes (slack tail) |
| `wgrad` k512 ordered one-launch tail: `main_halves_queue` (queue walk) | yes (planned tail) | yes (planned tail) | - |
| `wgrad` output dtypes | bf16, fp32 | bf16, fp32 | bf16, fp32 |
| `wgrad` accumulate, fused (`_acc` builds, bf16 and fp32 `out`) | `main_halves`, `main_wave_halves`, `main_halves_queue` | `main_halves`, `main_wave_halves`, `main_halves_queue` | `main_halves`, `main_halves_k256t` |
| `wgrad` accumulate, fused into an unaligned fp32 `out` (`_acc_c4` builds: 4-byte base, 16-byte pitches) | `main_halves`, `main_wave_halves`, `main_halves_queue` | `main_halves`, `main_wave_halves`, `main_halves_queue` | none (no unaligned-C build on this architecture) |
| `wgrad` accumulate, deterministic copies (two-launch tail) | seven bf16 shapes, three fp32 shapes (148 SM): `main_halves`, `main_halves_queue`, `main_wave_halves` | ten bf16 shapes, two fp32 shapes (152 SM): `main_halves`, `main_halves_queue`, `main_wave_halves` | `main_halves` (any bf16 shape; one fp32 shape), `main_halves_k256t` (three bf16 shapes) (212 SM) |
| `wgrad` overwrite, deterministic copies (two-launch tail) | one bf16 shape, eight fp32 shapes (148 SM): `main_halves_queue`, `main_halves`, `main_wave_halves` | two bf16 shapes in both storage classes, nine fp32 shapes (152 SM): `main_halves_queue` | - |
| `wgrad` accumulate, composed | k256 tile; `main` / `main_wave`; misaligned `out`; `_acc` library not loadable | k256 tile; `main` / `main_wave`; misaligned `out`; `_acc` library not loadable; a `composed_accumulate_rules` call | k256 tile; `main`; misaligned `out`; `_acc` library not loadable; a `composed_accumulate_rules` call |
| CUDA toolkit floor (`min_cuda`) | 12.8 | 12.9 | 13.5 |
| CUDA toolkit floor of the fp32 `_acc` builds | 13.4 | 13.4 | 13.5 |

The slack tail placement runs a launch's split tail whole on the clusters the
full waves leave least loaded when every tail tile fits there; the kernel
decides per launch on the device.

A stage runs where the host plan constants select it; validation and
performance results per architecture are reported in the delivery pull
request.

## Standalone import

The package imports only itself, `torch` and `tvm_ffi`; the loader's JIT
fallback in `cake_build.py` imports the package's JIT shim `_cake_pplx_jit.py`
inside `try/except ImportError`. A copy of the package under another top-level
name loads.

## Accuracy

Every output repeats bit for bit for the same inputs, shapes, device SM count
and configuration.

Accuracy has no tolerance. The tests judge every floating output against a
naive BF16 implementation (`tests/cake/test_helpers/cake_naive.py`, the family
adapter `tests/cake/test_helpers/cake_moe_judge.py`): torch's matmul of the
same BF16 operands per group, rounded once to BF16 (widened exactly for an fp32
output). The oracle is the float64 product of the BF16 operands of each group
(an empty group gives 0); an accumulated `out` has the oracle `out0 + n dW`,
where `out0` is the start value and `n` the number of accumulating launches,
and the naive tier adds its product to `out0` as stored and rounds once. Over
32 independent random inputs per case, the output's error against the oracle
in the L2 and in the max norm (absolute, over the finite oracle elements) must
have a median and a largest value at most 1.005 times the naive tier's, and
the error must be 0 on every input where the tier's is 0. Where an op's whole
oracle exceeds 2^37 multiply-adds (the MoE projection rows of the benchmark),
the judge takes sampled rows with all their columns: the first and last row of
every group (of `N` for `dW`) and one row in every 64; the whole output still
has to be finite where the oracle is. The pytest summary prints one `TIER`
line per judged output with both errors.

Exact checks beside the judge: every repeat (the output refilled, the
split-tail slots filled with garbage bytes) gives the first launch's bits;
empty groups give zeros in overwrite mode, stay untouched on this package's
own fused builds and are an add of exact zeros on the deterministic copies;
padding is never written; fused tiles are bitwise `out0.add_(dW)`, with
`dW` the overwrite in `out`'s dtype.

Known gaps: on B200, GB200, GB300 and VR200 some tests miss the naive tier on a
BF16 output, in the max norm only (their L2 error meets it). They are BF16
rounding near ties: the kernel's FP32 sum lands on the other side of a BF16
rounding midpoint a little more often than torch's. The BF16 accumulate
(`accumulate=True` into a bf16 `out`, fused or composed: the same bits) rounds
as the naive tier does (`dW` to BF16, then `out0 + dW` to BF16), and its misses
are the same near ties: `dW` rounds to the other BF16 neighbour, and the second
rounding carries that into `out`.
`tests/known_gaps.py` lists them per GPU model, each output with two caps, one
for the ratio of its median max-norm error over the inputs to the tier's and
one for that of its largest: the largest value of that ratio the validation
runs measured on that model, rounded up to four decimals, or the tier's own
1.005 where the runs met it. The suites mark each one xfail (not strict) on
that model only; a ratio above its cap, and any other failure of such a test,
still fails.

## Tests and benchmark

```bash
pytest tests/experimental/test_cake_moe_grouped_gemm_nondet_train.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_api.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_names.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_standalone.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_reproducibility.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_determinism.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_acc.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_device_slice.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_wide_rows.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_row_rules.py tests/experimental/test_cake_moe_grouped_gemm_nondet_train_split_all.py
python benchmarks/bench_cake_moe_grouped_gemm_nondet_train.py --help
```

`test_cake_moe_grouped_gemm_nondet_train.py` (the backend suite, through
`tests.cake.test_helpers.cake_package("cake_moe_grouped_gemm_nondet_train")`) judges every
op, output dtype and stage form against the naive BF16 tier (above), empty groups, the short-group race shape relaunched and on concurrent
streams, CUDA graph replay with changed offsets, checkpointing, gradient
accumulation, changed shapes with reused and garbage-filled scratch, and the
tail tickets at rest. `test_cake_moe_grouped_gemm_nondet_train_api.py` covers the
module (stable APIs with the package functions' signatures, no warning, the
support query, the handoff with no deterministic route, the `TypeError` of a
`deterministic` argument). It also checks that no launch alerts under
`torch.use_deterministic_algorithms(True)` and that the bits equal those of a
run with the mode off (on a GPU), and the dormant alert of a recorded
order-varying launch (on the CPU).
`test_cake_moe_grouped_gemm_nondet_train_names.py` (CPU) checks the names: every
public name carries `nondet`, no callable takes a `deterministic` argument, and
every removed path and name fails at import.
`test_cake_moe_grouped_gemm_nondet_train_reproducibility.py` checks, over the
benchmark rows, the queue walk's rows and the edge cases, that the module gives
this package's bits, that every output repeats bit for bit across launches
(outputs prefilled with zero and `0x5A` bytes, split-tail slots poisoned), and
judges every output against the naive BF16 tier. On the CPU it checks that the
routes and host plan constants mirror the deterministic package's.
`test_cake_moe_grouped_gemm_nondet_train_determinism.py` checks that every
output repeats bit for bit: repeated launches into outputs prefilled with
`0x00` and `0x5A` bytes, digests from fresh processes, fused and composed
accumulation over 1 and 4 launches, the autograd entry with and without
activation checkpointing, CUDA graph replay, and two CUDA streams.
`test_cake_moe_grouped_gemm_nondet_train_device_slice.py` covers the device
slices (above): on the CPU the lead routes against their routes, the lead
builds' CUDA floor, the row table's views and the lead binding over every
architecture; on a GPU each slice against the `[E]` call over the same rows
moved to row 0 (bitwise) and the `[E]` call over the slice's rows alone
(bitwise where it plans the same), every forced stage, edges with the rows
outside poisoned, padded rows, graph replay over device-copied routings, two
streams, accumulation, the autograd entry and the bits of the judged `[E]`
cases.
`test_cake_moe_grouped_gemm_nondet_train_wide_rows.py` covers the wide
outputs (host plan, above): on the CPU the chunk arithmetic, the chunks' row
tables against the rows of each group in each chunk, a call within the span
bound as one launch, a wide call's chunks, rows and row tables, the order of
its launch (every chunk's stream workspaces first, then each chunk's row
table right before its launch) and the refusals (an architecture outside
`wide_rows_archs`, a row pitch past the span); on a GPU forced chunks of
every served `fwd` / `dgrad` stage bitwise against one launch (an empty chunk,
a first group past the first chunk, both row tables), one row below, at and
one row above 1, 2 and 3 times a lowered row limit with zero-row groups at
the chunk starts bitwise against one launch (eager, a second launch and graph
replays), the issue's 655,360
rows over 64 and 32 skewed groups and the boundary row counts 524,286,
524,287, 524,288, 524,289, 1,048,573, 1,048,574, 1,048,575 and 1,048,576
against the naive BF16 tier with windows of
rows (each chunk boundary, row 524,288) bitwise against independent calls
within the span, an `m_indptr` device slice into a slice of a larger `out`,
changing device routings eager and from one CUDA graph with no host
synchronization and no new program load, a checkpointed MoE block bitwise
against the block without checkpoint, a weight gradient whose operands pass
2^31 elements against the naive BF16 tier, and repeats; the checks that force
or expect row chunks turn the 64-bit row twins off (`rows64_stages` emptied).
The twins: on the CPU the twin constants and registry and the twin each wide
call binds (meta tensors, every architecture, reductions 256 to 2048, both row
tables, a padded `out`); on a GPU each twin at 524,288 rows bitwise against the
same call in 32-bit row chunks (both row tables, eager, a second launch and
graph replays). The bands of `main_r64_bands`: on the CPU the band constants,
the bands at their edges and the bind of each call (meta tensors, every
architecture, both row tables, a padded `out`, wide calls left to the twins);
on a GPU a call in a band (262,144 rows over 8 skewed groups, reductions 64,
384 and 512) bitwise against the same call with the bands cleared (both row
tables, eager, a second launch and graph replays); the forced stages clear the
bands. These GPU tests skip on a device with too little free memory
(up to 72 GiB for the block).
`test_cake_moe_grouped_gemm_nondet_train_row_rules.py` covers the forward and
data-gradient stage rules (as in the deterministic package): on the CPU the
constants, the edges of each rule, the one-launch bound of `main_wide_ts22`
at a row-padded `out`, a grid of shapes on which each rule changes only its
own calls, the binding of `main_wide_ts22` on the route and its lead twin
(with the `sm_100a` boxes also in row chunks and at a row-padded
`out`), the stage of each forced wide stage at and below its reduction floor, and
the binding of `main` for a call in a short-reduction band (meta tensors, row
chunks included); on a GPU, that `main_wide_ts22` gives the bits of the stage
the call takes without the rule, and that a call in a short-reduction band
gives the bits of the wide stage it takes without the band.
`test_cake_moe_grouped_gemm_nondet_train_split_all.py` covers the split-all
weight gradient (as in the deterministic package): on the CPU the constants and the routes that serve
`main_linef`, the rule at its edges and over a grid of shapes against the
rule written out, no split at an SM count off `split_all_sm_counts`, no split
above `split_all_max_rows` (the calls timed slower than `main` and one tile a
row past the bound keep their plan) or below `split_all_min_rows` (likewise,
one tile a row below the bound), a route that serves no `main_linef`, and
the binding of
`main_linef` and the tail reduce on the route and its lead twin (meta
tensors), and that an `out` whose row stride is 16 bytes off a multiple of
32 bytes keeps that plan through a contiguous scratch; on a GPU, that a call
the rule names gives the bits of `main` on the same plan, launch after
launch, also into an `out` 32 bytes but not 64 bytes aligned with a row
stride 32 bytes past `K` (in place), and that an `out` 16 bytes but not 32
bytes aligned (base, row stride or both) gets the plan and the bits of the
contiguous `out` through a scratch (on every architecture: elsewhere the
plan of the call without the rule).
`test_cake_moe_grouped_gemm_nondet_train_standalone.py` imports a copy under another
top-level name. `test_cake_moe_grouped_gemm_nondet_train_acc.py` covers the accumulate mode: the
`_acc` stages against the shipped set and their twins, the plans, the routes
and the checks on the CPU; the fused and composed results against the naive
BF16 tier and the bitwise oracles (also on every benchmark row as planned),
empty groups, padding, short groups, streams, graph replay, allocations and
the version counter on a GPU; and the autograd flag. The benchmark's `acc`
(checkpointed micro-step), `bwd_acc` (its backward) and `wgrad_acc` (one
weight gradient) rows time the accumulation arms (`ovw`, `acc`, `mgB`, `mgF`,
`mgO`, `mgX`, `mgXn`, `mgX_zero`, `accX`, and the deterministic package's
`det_acc` and `det_mgB`) with peak memory. The benchmark times the deterministic and non-deterministic packages
(fwd, dgrad, wgrad and an autograd `2 x fwd + bwd` step) with peak memory,
against `torch._grouped_mm` and a per-group cuBLAS loop. Its rows include
`E = 1` and `E = 32` at 112,576 and 136,064 rows, and the note of a Cake
weight-gradient row records its plan (`tail_splits`, `ordered_tail`,
`unordered_tail`). `--wide-rows` runs the wide-output rows instead (the down
projection's forward and the gate/up projection's data gradient, `[rows, 4096]`
at 327,680 and 655,360 rows over 64 and 32 balanced or skewed groups).

## Limitations

- bf16 inputs only; `E`, `sum_m`, `N` and `K` must fit 32-bit integers. On
  `sm_100a`, `sm_103a` and `sm_107a`, a forward or data-gradient output whose
  span passes 2^31 - 1 elements runs the selected program once per row chunk
  whose span fits 32-bit element addressing (`plan["row_chunks"]`); the chunk
  row tables are computed on the device. Where `rows64_stages` names the
  64-bit row twin of the stage (`main_r64` of `main`, `sm_100a` and
  `sm_103a`), such a call launches the twin once instead. The weight-gradient
  output span must fit 32-bit addressing.
- The deterministic package's alignment rules; compute capability 10.0, 10.3
  or 10.7 only.
- The autograd entry does not support summing the `x` gradients of several
  device slices of one shared `x` (device slices, above).
- The optional fused SwiGLU and routing-scale epilogues are not part
  of this family.
