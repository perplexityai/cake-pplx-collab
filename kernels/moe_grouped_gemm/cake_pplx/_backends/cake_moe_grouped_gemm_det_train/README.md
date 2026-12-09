# Deterministic ragged BF16 MoE grouped GEMM (Cake backend)

This package is the backend of the module
`cake_pplx.cake_moe_grouped_gemm_det_train`. The module's functions are stable
APIs: the one-shot functions
`cake_moe_grouped_gemm_det_train_forward`, `cake_moe_grouped_gemm_det_train_dgrad`
and `cake_moe_grouped_gemm_det_train_wgrad`, the prepared launches
`cake_moe_grouped_gemm_det_train_prepare_forward` / `_prepare_dgrad` /
`_prepare_wgrad`, the autograd entry `cake_moe_grouped_gemm_det` and the support
query `is_cake_moe_grouped_gemm_det_train_supported`. The forward also has a
`grouped_mm_bf16`-shaped handoff, `cake_backend.grouped_det_mm_bf16_cake`.
There is no automatic backend selection.

Three operations over `E` groups of rows, described by an int32 **device**
tensor `offs[E]` of cumulative end offsets (`offs[-1] <= sum_m`; groups may be
imbalanced, empty, one row long, or any size that is not a tile multiple) or
an `m_indptr[E + 1]` (`torch._grouped_mm` / `grouped_mm_bf16` form, whose first
entry may be above 0: device slices, below; `cake_moe_grouped_gemm_det_train_wgrad` needs
`num_groups=E` to tell the two forms apart). The kernels read the offsets on the device; the host never
synchronises on them.

The slice lower bound is `0` for `e == 0` and `offs[e-1]` for `e > 0`.
For `m_indptr` input, `offs` in these formulas means `m_indptr[1:]` and the
lower bound of group 0 is `m_indptr[0]` (device slices, below).

| helper | computation | inputs | output |
| --- | --- | --- | --- |
| `cake_moe_grouped_gemm_det_train_forward(x, w, offs, out=None)` | `Y[offs[e-1]:offs[e]] = X[offs[e-1]:offs[e]] @ W[e].T` | `x [sum_m, K]`, `w [E, N, K]` bf16 | `Y [sum_m, N]` bf16 |
| `cake_moe_grouped_gemm_det_train_dgrad(g, w, offs, out=None)` | `dX[offs[e-1]:offs[e]] = G[offs[e-1]:offs[e]] @ W[e]` (W read in place) | `g [sum_m, N]`, `w [E, N, K]` bf16 | `dX [sum_m, K]` bf16 |
| `cake_moe_grouped_gemm_det_train_wgrad(g, x, offs, out=None, out_dtype=None, num_groups=None, *, accumulate=False)` | `dW[e] = G[offs[e-1]:offs[e]].T @ X[offs[e-1]:offs[e]]` (with `accumulate=True`: `out[e] += dW[e]`) | `g [sum_m, N]`, `x [sum_m, K]` bf16 | `dW [E, N, K]` bf16 or fp32 |

Alignment: `fwd` needs `N % 256 == 0` and `K % 64 == 0`; `dgrad` needs
`K % 256 == 0` and `N % 64 == 0`; `wgrad` needs `N % 256 == 0` and `K` a
multiple of its k tile (256, or 512 when selected, see below). Outputs may be
row-padded (any leading strides, unit stride along the last dimension); the
padding is never written. An output may start at any address and have any row
or expert pitch. The programs store it in vectors of 16 or 32 bytes: the host
reads, from each build's kernel source, the widest store that may write the
output on the call's plan (a store into a workspace does not count; a float32
`main_halves` build stores an empty group's exact zeros in 32-byte vectors
only on a plan with tail splits). An output whose base, row pitch or (more
than one expert) expert pitch is less aligned than that is written into a
contiguous scratch that the launch copies into it (`copy_from`; for `fwd` /
`dgrad` only the rows of the row table, so slices of disjoint rows may still
share an output), with the plan and bits of a contiguous output; an output
aligned to it binds as before. On the shipped builds the scratch is taken for
an output of `fwd` / `dgrad` not 32-byte aligned (16-byte on `main_r64` and
`main_stg`, which store 16-byte vectors, and where the call binds a 16-byte
output twin, below), a bfloat16 `wgrad` output not
32-byte aligned, and a float32 `wgrad` output not 16-byte aligned or not
32-byte aligned on the deterministic sm_107a `main_halves_k256t`, or on
`main_halves` with tail splits where no stage of `F32_OFF32_STAGES` or queue
walk binds instead (below). Such a call needs more device memory than the same
call into an aligned output, for as long as the prepared launch lives (in the
graph's pool when prepared under capture): `E * N * K * s` bytes for `wgrad`
(`s` = 2 for bfloat16, 4 for float32), `sum_m * (2 * C + 10 + w)` bytes for
`fwd` / `dgrad` (`C` output columns: the bfloat16 scratch, an int64 row index,
two bool row masks and a row word of `w` = 2, 4 or 8 bytes, the widest word
the output is aligned to). A tensor torch allocates is aligned; a view of one
(a base offset, a column slice, a padded row) may not be. A float32 `wgrad`
output written without `accumulate` that is 16-byte but not 32-byte aligned on
`main_halves` with tail splits (32-byte stores of an empty group's zeros)
binds instead the stage of `F32_OFF32_STAGES` for the architecture where the
route serves it: `main_wave_halves` on sm_100a and, for a call of at most four
groups (`F32_OFF32_MAX_GROUPS`), on sm_103a (the deterministic bits of
`main_halves`; in the non-deterministic package its own plan), and in the
non-deterministic package `main_halves_k256t` on sm_107a (its own plan and
bits); else the route's queue walk (`main_halves_queue`, the bits of
`main_halves`; sm_103a with more groups). Each stores the output in 16-byte
vectors (a stage whose build's widest store does not fit the output writes
through the scratch). A `fwd` / `dgrad` output that is 16-byte but not
32-byte aligned, on a call that launches in one piece, binds instead the
16-byte output twin of the call's stage where the route serves it
(`y16_stage`: the stage's name with `Y16_SUFFIX`, `_y16`; on `sm_103a`
`main_wide_pw_y16`, `main_wide_ts33_pw_y16` and the data gradient's
`main_sw_y16`), into the output: the twin stores the stage's values to the
same addresses, with the stage's plan and bits; its 32-byte vectors start on
32-byte boundaries of the output and its other stores are at most 16 bytes
wide, so it needs the output `Y16_ALIGN` (16) bytes aligned. The stride of a
single expert is free. With `accumulate=True` a less aligned `out` takes the
composed route (below).

Numerics: fp32 tensor-core accumulation with one bf16 rounding at the store
(the fp32 weight-gradient variant stores the accumulator); bitwise
deterministic (no atomics; the split-K tail sums fp32 partials in a fixed
order); `dW[e] == 0` exactly for empty groups.

## Device slices (`m_indptr[0] > 0`)

An `m_indptr[E + 1]` may start above 0. The call then covers the rows
`[m_indptr[0], m_indptr[E])` of the whole `x` / `g`, in absolute row numbers:
for example the experts `e0 .. e1 - 1` of a larger table, one chunk of experts
at a time, without copying rows or reading the table on the host.

```python
# m_indptr: [E_all + 1] int32 on the device; x: [R, K], g: [R, N]: all routed rows
chunk = m_indptr[e0 : e1 + 1]  # a view; chunk[0] may be above 0
y = torch.empty(R, N, dtype=torch.bfloat16, device=x.device)
cake_moe_grouped_gemm_det_train_forward(
    x, w[e0:e1], chunk, out=y
)  # writes rows chunk[0] .. chunk[-1] - 1 of y
dw = cake_moe_grouped_gemm_det_train_wgrad(g, x, chunk, num_groups=e1 - e0)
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
  still launches, as the host does not read the table. Its add of exact zeros turns a `-0.0` in `out` into `+0.0`. The values are
  equal. The host-offset call with no row launches nothing.
- Autograd: `cake_moe_grouped_gemm_det(x, w, chunk)` writes only the slice's rows of
  `Y` and of the gradient of `x`; the other rows of these new tensors are
  uninitialized (`torch.empty`). Summing the `x` gradients of several slices
  of one shared `x` is therefore not supported: a sliced layout calls the
  op-level functions with caller-owned outputs.

## Reproducibility and accuracy

Every output repeats bit for bit run to run: the same inputs on the same
device give the same bits at every launch, with other streams running, after
new group boundaries are written into `offs`, in CUDA graph replays and in a
fresh process. No output depends on which cluster computed which tile.

| output | dtype | what is fixed | bit for bit run to run |
| --- | --- | --- | --- |
| `Y` (`fwd`) | bf16 | the k steps of every element, in order | yes |
| `dX` (`dgrad`) | bf16 | the k steps of every element, in order | yes |
| `dW` (`wgrad`) | bf16, fp32 | the k steps in order; a split tail's partials summed by the tail reduce in a fixed order | yes |
| `out += dW`, fused (`accumulate=True`, fp32 `out`) | fp32 | the fp32 `dW` above, then one fp32 add per element of `out` | yes; the same bits as the composed route |
| `out += dW`, fused (`accumulate=True`, bf16 `out`) | bf16 | the bf16 `dW` above, then one add per element of `out` in fp32, rounded to bf16 | yes; the same bits as the composed route |
| `out += dW`, composed (`accumulate=True`) | bf16, fp32 | the `dW` above in `out`'s dtype, then `out.add_` | yes |

Accuracy has no tolerance. The tests judge every floating output against a naive
BF16 implementation (`tests/cake/test_helpers/cake_naive.py`, the family adapter
`tests/cake/test_helpers/cake_moe_judge.py`): torch's matmul of the same BF16
operands per group, rounded once to BF16 (widened exactly for an fp32 output).
The oracle is the float64 product of the BF16 operands of each group (an empty
group gives 0); an accumulated `out` has the oracle `out0 + n dW`. Over 32
independent random inputs per case, the output's error against the oracle in
the L2 and in the max norm (absolute, over the finite oracle elements) must
have a median and a largest value at most 1.005 times the naive tier's, and the
error must be 0 on every input where the tier's is 0. Where an op's whole
oracle exceeds 2^37 multiply-adds (the MoE projection rows), the judge takes
sampled rows with all their columns: the first and last row of every group (of
`N` for `dW`) and one row in every 64; the whole output still has to be finite
where the oracle is. The pytest summary prints one `TIER` line per judged
output with both errors.
`test_cake_moe_grouped_gemm_det_train_acceptance.py::test_error_vs_fp64_per_output`
judges a sample of every group (the first and last 16 rows by 512 columns of
`Y` and `dX`, a 64 x 256 block of each `dW[e]`) of the E4 (112576 balanced and
136064 skewed rows), E8, E32 and E32-with-hot-groups rows (131072 rows), on both
projections (gate/up `N` 4096, `K` 6144; down `N` 6144, `K` 2048).
On each board the fused route gives the composed route's bits.

Known gaps: on B200, GB200, GB300 and VR200 some tests miss the naive tier on a
BF16 output, in the max norm only (their L2 error meets it). They are BF16
rounding near ties: the kernel's FP32 sum lands on the other side of a BF16
rounding midpoint a little more often than torch's. `tests/known_gaps.py` lists
them per GPU model, each output with two caps, one for the ratio of its median
max-norm error over the inputs to the tier's and one for that of its largest:
the largest value of that ratio the validation runs measured on that model,
rounded up to four decimals, or the tier's own 1.005 where the runs met it.
The suites mark each one a strict xfail on that model only; a ratio above its
cap, and any other failure of such a test, still fails.

## Mode rules

The module is the mode: this package and `cake_pplx.cake_moe_grouped_gemm_det_train`
are deterministic only, and every public name carries `det`.

| call | result |
| --- | --- |
| any entry point of this package or of `cake_pplx.cake_moe_grouped_gemm_det_train` | the deterministic programs: fixed reduction order, bitwise reproducible run to run |
| a `deterministic` argument (`True` or `False`), e.g. `cake_moe_grouped_gemm_det(x, w, offs, deterministic=False)` | `TypeError`: no deterministic entry takes one |
| a fourth argument of `CakeMoEGroupedGemmDetFunction.apply(x, w, offs)` other than `None` (e.g. a stale `True` / `False` mode; the fifth is `fuse_wgrad_accumulation`) | `TypeError` |
| `accumulate=True` / `fuse_wgrad_accumulation=True` | the deterministic weight gradient added into `out` / `w.main_grad`, bitwise reproducible run to run (Weight-gradient accumulation, below) |
| `torch.use_deterministic_algorithms(True)` (also `warn_only=True`) | no change: no alert, no warning |
| `cake_backend.grouped_det_mm_bf16_cake` (the `grouped_mm_bf16` handoff) | the deterministic forward (the forward programs of both modes give the same bits) |

The non-deterministic mode is the separate module
`cake_pplx.cake_moe_grouped_gemm_nondet_train` (backend
`cake_pplx._backends.cake_moe_grouped_gemm_nondet_train`); its entries
have the same shapes, carry `nondet` and never route here.

## Usage

```python
import torch
from cake_pplx.cake_moe_grouped_gemm_det_train import (
    cake_moe_grouped_gemm_det,
    cake_moe_grouped_gemm_det_train_dgrad,
    cake_moe_grouped_gemm_det_train_forward,
    cake_moe_grouped_gemm_det_train_prepare_wgrad,
    cake_moe_grouped_gemm_det_train_wgrad,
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

y = cake_moe_grouped_gemm_det_train_forward(
    x, w, offs
)  # one-shot: prepares and launches
dx = cake_moe_grouped_gemm_det_train_dgrad(g, w, offs)
dw = cake_moe_grouped_gemm_det_train_wgrad(g, x, offs, out_dtype=torch.float32)
y = cake_moe_grouped_gemm_det(x, w, offs)  # autograd wrapper: dX and dW in backward

# Prepare once, launch many (CUDA-graph capturable; new offs / values may be
# written into the bound tensors between launches):
dw_launch = cake_moe_grouped_gemm_det_train_prepare_wgrad(
    g, x, offs, out_dtype=torch.float32
)
dw = dw_launch.launch()
print(dw_launch.record_name, dw_launch.plan)
```

The entries are imported from `cake_pplx.cake_moe_grouped_gemm_det_train`: each
one hands off to the plain function of the same name in this package
(`cake_moe_grouped_gemm_det_train_forward`, `_dgrad` and `_wgrad` in the package
root, `cake_moe_grouped_gemm_det_train_prepare_*` and `CakeMoEGroupedGemmDetLaunch`
in `cake_backend`, `cake_moe_grouped_gemm_det` and `CakeMoEGroupedGemmDetFunction`
in `cake_autograd`). Importing the module loads none of this package. A build that
vendors the package calls those plain functions directly.

`cake_moe_grouped_gemm_det_train_prepare_*` validates, allocates the output (when not given) and
the weight-gradient workspaces, resolves the route and binds the generated
programs, and returns a `CakeMoEGroupedGemmDetLaunch`. `launch()` passes the operands'
TMA descriptors by value (the binding encodes them on the host from the bound
tensors' metadata at every launch) and performs no host synchronisation. It
allocates only the stream workspaces (scheduler and wave buffers; see the
`cake_backend` module docstring): the first launch on a CUDA stream allocates
that stream's buffers and later launches on it allocate nothing, while a launch
during a CUDA-graph capture, or for a device other than the current one, takes
a set of its own (from the graph's pool under capture), except that a captured
launch takes its scheduler workspace from the capture reserve when one is ready
(below; eager launches keep that reserve filled). Prepare a new launch
when a shape, dtype or tensor binding changes; the one-shot helpers prepare on
every call.

## grouped_mm_bf16 handoff and autograd

The forward projection also has a handoff with the call shape of
`grouped_mm_bf16(a, b, m_indptr, out=None, out_dtype=torch.bfloat16, tactic=-1)`:
`cake_backend.grouped_det_mm_bf16_cake` (bfloat16 outputs only, no tactic
index, `N % 256 == 0`, `K % 64 == 0`; rows of `a` before `m_indptr[0]` and
past `m_indptr[-1]` are left untouched). It rejects the options the backend does not take and emits no
warning.

`cake_moe_grouped_gemm_det(x, w, offs)` is a `torch.autograd.Function`
wrapper (`CakeMoEGroupedGemmDetFunction`): `backward` produces `x.grad` with the `dgrad`
program and `w.grad` with the `wgrad` program in the dtype of `w`. The
programs always reduce in a fixed order and there is no `deterministic`
argument; `cake_moe_grouped_gemm_det_train_wgrad(..., out_dtype=torch.float32)`
gives an fp32 weight gradient, and `fuse_wgrad_accumulation=True` adds it
into an fp32 `w.main_grad` (next section). `CakeMoEGroupedGemmDetFunction` calls the three programs as
plain functions; no torch custom op is registered.
The wrapper launches the forward GEMM after `CakeMoEGroupedGemmDetFunction.apply` returns,
that is after autograd saved `x`, `w` and `offs`, as for a built-in op. Under
`torch.utils.checkpoint(..., use_reentrant=False)` with early stop on (the
default), the recomputation therefore stops before this GEMM when these are
the last saves of the innermost checkpointed region; a later save in that
region (of its output or of any other tensor) makes it run, with the same
bits. A direct `CakeMoEGroupedGemmDetFunction.apply(x, w, offs)` launches inside
`forward` and is always recomputed, as is the wrapper under `torch.jit.trace`
and `torch.compile`.

## Weight-gradient accumulation

`cake_moe_grouped_gemm_det_train_wgrad(..., out=out, accumulate=True)` (also
`cake_moe_grouped_gemm_det_train_prepare_wgrad(..., accumulate=True)` and
`cake_pplx.cake_moe_grouped_gemm_det_train.cake_moe_grouped_gemm_det_train_wgrad`) adds the deterministic weight
gradient into the caller's `out` instead of overwriting it:
`out[e] += G[e].T @ X[e]`, Megatron's `gradient_accumulation_fusion` into an
fp32 or bf16 `main_grad`.
`cake_moe_grouped_gemm_det(..., fuse_wgrad_accumulation=True)` does the same in its
backward into `w.main_grad` (below). Both switches are keyword-only and off by
default; with the defaults the routes, programs, plans and bits are unchanged,
and `plan["accumulate"]` is `"off"`.

The host plans the launch exactly as the overwrite of `out.dtype` (route, k
tile, stage, grid, tail split, raster, wave mode); `plan["accumulate"]` records
how it adds, and every other plan key is the overwrite's:

| `plan["accumulate"]` | when | what runs |
| --- | --- | --- |
| `"fused"` | the 512-wide k tile; the route serves the accumulate build of the selected stage (`stage + "_acc"`) on the architecture; when the tail splits (`plan["tail_splits"] > 1`), the route of that tail (the 256-wide k tile's for `main_halves_k256t`) serves `tail_reduce_acc`; every such build's library can load (below); `out` is 32-byte aligned (base, row pitch, expert pitch), or an fp32 `out` that is not has a 4-byte base and 16-byte row and expert pitch (`ACC_C4_ALIGN`) and the routes serve the unaligned-C builds of those stages (`_acc_c4`: `stage + "_acc_c4"`, `"tail_reduce_acc_c4"`), loadable too | the overwrite's stages with `_acc` (`stages == (stage + "_acc",)`, or `(stage + "_acc", "tail_reduce_acc")` for a split tail), bound to `out`: the main kernel adds each whole tile into `out` once and writes a split tile's partials as the overwrite does; the tail reduce sums those partials in the overwrite's fixed order and adds the sum into `out` once; no scratch |
| `"composed"` | otherwise; `plan["accumulate_reason"]` is the first condition that fails: `"tile_k"` (the 256-wide k tile), `"stage"` (no accumulate build of the stage for the dtype and architecture: the `main` / `main_wave` forms), `"tail"` (a split tail whose route serves no `tail_reduce_acc`), `"min_cuda"` (a build cannot load) or `"alignment"` (a bf16 `out` that is not 32-byte aligned, or an fp32 `out` that is neither 32-byte aligned nor of `ACC_C4_ALIGN`); the last two warn once per process | the overwrite's stages into a contiguous scratch of `out.dtype`, then `out.add_(scratch)` on the same stream, outside autograd |

A build can load when its prebuilt library is under `aot/` or the JIT shim's
toolkit reaches its `build.json` `min_cuda` (13.4 for the main stages'
accumulate builds on `sm_100a` and `sm_103a`: the fp32 builds use the PTX ISA
9.4 `red.global.add.noftz.f32`, and the bf16 builds share their kernel unit;
13.5 for every `sm_107a` build), with
`nvcc` under the CUDA path and `CAKE_PPLX_DISABLE_JIT` unset;
`cake_backend.acc_library_loadable` applies that rule without building or
loading anything, and
`generated_program_available(device, "wgrad", out_dtype, accumulate=True)` tells
whether some call into an `out` of that dtype can take the fused route.

Numerical contract:

- `out` gets AccumulateGrad's bits of the deterministic weight gradient in its
  dtype. fp32 `out`: `RN_fp32(out + dW32)`, one fp32 add (round to nearest,
  subnormals kept) of the fp32 overwrite of the same call. bf16 `out`:
  `RN_bf16(out + dW_bf16)` with the bf16 overwrite, the bits autograd gives
  when it accumulates `w.grad`.
- The fused and the composed route give the same bits: the fused kernels add
  the bits of the overwrite of `out`'s dtype, each element of `out` exactly
  once (a bf16 build rounds its fp32 sum to bf16 as the overwrite does, then
  adds that into `out` in fp32 and rounds to bf16).
- Bitwise reproducible run to run, as the overwrite: every element is reduced
  in a fixed order (the split tail by the ordered tail reduce) and added once.
  `torch.use_deterministic_algorithms(True)` changes nothing (no alert, no
  warning).
- Accuracy: the deterministic `dW` plus one rounding in `out`'s dtype; the
  tests judge `out` against `out0 + n dW` in float64 beside the naive BF16
  tier (above).
- An empty group adds exact zeros, with the semantics of `out.add_`: its values
  are kept, `-0.0` becomes `+0.0` and a signaling NaN is quieted. `sum_m == 0`
  launches nothing and leaves `out` unchanged.

Checks (`ValueError`, before anything is allocated or bound): `out` given,
`out_dtype` None or `out.dtype`, bfloat16 or float32, `[E, N, K]` with unit
stride along `K`, rows and experts that do not overlap (row stride at least
`K`, expert stride at least `N` row strides: an expanded `out` is refused), no
memory shared with `g`, `x` or `offs`, and `accumulate` a bool. Row and expert
padding is allowed and never read or written.

Prepared launches and CUDA graphs: `launch()` and every replay of a graph that
captured it add again (a prepared accumulate launch is not idempotent); a
launch bumps `out._version` once at `launch()` and at capture, not at a graph
replay (the composed route through `out.add_`, the fused route through
`torch.autograd.graph.increment_version`; an inference tensor gets no bump).
The composed scratch is owned by the prepared launch, as its descriptor slots
are, and is allocated on the stream current at the preparation: keep the
launch alive while a graph that captured it may replay (the graph does not keep
the scratch alive) and, after a launch on another stream, until that launch
completes; do not have one prepared accumulate launch in flight on two streams
at once. A launch prepared inside a captured backward allocates the scratch
from, and returns it to, the graph's pool within that backward. As for any in-place
operation, two launches into the same `out` on different streams must be
ordered by the caller.

`cake_moe_grouped_gemm_det(x, w, offs, fuse_wgrad_accumulation=True)` follows
Megatron and Transformer Engine, as the non-deterministic wrapper does:
`w.main_grad` must be an fp32 or bf16 tensor of `w`'s shape on its device with
unit stride along the last dimension and rows and experts that do not overlap
(row padding allowed). It is checked at the forward call when autograd records
it (`w` requires grad, grad mode is on, not a checkpoint recompute), so not
under `torch.no_grad()`, and again at the backward, which reads `w.main_grad`
then, so a re-pointed buffer is honoured, and which also refuses a `main_grad`
that shares memory with the operands.
The backward adds the deterministic `dW` into it with the accumulate mode and
returns for `w` a fresh `torch.empty` of `w`'s shape and dtype when `w` has the
attribute `grad_added_to_main_grad` (it is set to `True`; `torch.zeros` when
`w.zero_out_wgrad` is true), else `None` (`w.grad` stays untouched and no
gradient hook of `w` fires). `x.grad` is unchanged, bitwise. Every backward
adds: `retain_graph` twice adds twice, and a `torch.autograd.grad(...,
inputs=...)` that excludes `w` still adds into `w.main_grad`, so split
backward-input / backward-weight schedules are not supported. A `w` that does
not require grad is never added to. The flag raises `NotImplementedError` under
`torch.jit.trace`, `torch.compile` and in a `create_graph` backward; under a
reentrant checkpoint `w` arrives detached without `main_grad` (`ValueError`;
use `use_reentrant=False`). A non-reentrant checkpoint's early stop still skips
the recomputed forward GEMM. A direct `CakeMoEGroupedGemmDetFunction.apply(x, w, offs, None,
True)` takes the flag as its fifth argument (the fourth is an internal slot)
and checks `main_grad` at the backward only.

Cost (`S = E * N * K` elements):

- Fused route: no scratch and no extra launch; the kernels read and write each
  element of `out` once (`8 * S` bytes for fp32) in place of the overwrite's
  store (`4 * S` bytes), and the backward allocates no buffer of the weight
  gradient's size but the `grad_added_to_main_grad` placeholder.
- Composed route, memory: the scratch takes `4 * S` bytes for an fp32 `out`
  (`2 * S` for bf16) for the life of the prepared launch (in the autograd
  wrapper, the weight-gradient launch of one backward). Gate/up projection (`N` 4096, `K`
  6144): 384 MiB at `E` 4, 768 MiB at 8, 1.5 GiB at 16, 3 GiB at 32. Down
  projection (`N` 6144, `K` 2048): 192 MiB, 384 MiB, 768 MiB, 1.5 GiB. With an
  fp32 `main_grad` the backward's peak is `2 * S` bytes above the default
  flag's (a bf16 `w.grad` of `2 * S` bytes that Megatron then adds into
  `main_grad`); with a bf16 `main_grad` the scratch is `2 * S` bytes and the
  peak equals the default flag's. The `grad_added_to_main_grad` placeholder
  (`2 * S` bytes) is allocated after the scratch is released.
- Composed route, traffic: the programs write the scratch and the add reads it
  back, `8 * S` bytes beyond the add's read and write of `out`; the time is
  that of the weight gradient followed by `main_grad.add_`.
- Under `torch.use_deterministic_algorithms(True)` with
  `torch.utils.deterministic.fill_uninitialized_memory` on (the default),
  torch fills the scratch and the `torch.empty` placeholder with NaN when it
  allocates them, one more write of each.

```python
from cake_pplx.cake_moe_grouped_gemm_det_train import (
    cake_moe_grouped_gemm_det,
    cake_moe_grouped_gemm_det_train_prepare_wgrad,
    cake_moe_grouped_gemm_det_train_wgrad,
)

# Megatron-style accumulation into an fp32 main_grad, deterministic
w = torch.nn.Parameter(torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda"))
w.main_grad = torch.zeros(E, N, K, dtype=torch.float32, device="cuda")
# (Megatron's DDP also sets w.grad_added_to_main_grad; the backward then returns a
# placeholder gradient for its hooks.  Without the attribute w.grad stays None.)
for x, g in micro_batches:
    y = cake_moe_grouped_gemm_det(x, w, offs, fuse_wgrad_accumulation=True)
    y.backward(g)  # w.main_grad[e] += G[e].T @ X[e]; x.grad as usual

# Low level: add into any fp32 / bf16 buffer
cake_moe_grouped_gemm_det_train_wgrad(g, x, offs, out=main_grad, accumulate=True)
launch = cake_moe_grouped_gemm_det_train_prepare_wgrad(
    g, x, offs, out=main_grad, accumulate=True
)
launch.launch()  # main_grad += dW; launch.plan["accumulate"]: "fused" or "composed"
```

## Host plan

Every decision is taken from host-known scalars (shapes, SM count,
architecture), never from `offs`, so one prepared launch serves any group
distribution. `cake_backend.py` reproduces the production planner from the
constants delivered with the generated programs (`HOST_PLAN_CONSTANTS`):

- Grid: one 2-CTA cluster per SM pair, capped by the tile count
  (`persistent_grid`); for `fwd` / `dgrad` the tile count bound lets every
  group add one partial 256-row tile (`max_cluster_tiles_upper_bound`).
- `fwd` / `dgrad` output tile (`fwd_dgrad_tile_n`): 512 columns
  (`wide_block_n`) when the output columns (`N` for `fwd`, `K` for `dgrad`)
  are a multiple of 512 and the architecture is listed in `wide_fwd_archs`
  (`fwd`) or `wide_dgrad_archs` (`dgrad`), 256 (`block_n`) otherwise. The
  512-column programs are the routes' `main_wide` stage; every output element
  accumulates its k steps in the same order in both tiles, so both give the
  same bits. The `sm_107a` `dgrad` program of that stage keeps each G tile in
  the tensor core's A collector for both 256-column halves of the tile.
- `fwd` / `dgrad` reduction floor (`wide_takes_reduction`): a wide program
  issues its first head and last tail k steps (64 each) around the release of
  the accumulator's halves, so it needs a reduction (`K` of `fwd`, `N` of
  `dgrad`) of at least `wide_min_reduction` of its architecture and stage:
  448 for `main_wide` and the `sm_100a` / `sm_103a` `main_wide_ef`, 384 for
  `main_wide_ts33`, 256 for `main_wide_ts22` and the `sm_107a`
  `main_wide_ef`. A call whose selected wide stage needs more takes the
  256-column tile (`main`). Timed on B200 against the wide tile it replaces
  at `N` 64 to 512, `main` was slower on one call at `N` 384 (32 groups,
  skewed rows, graph). On the timed short
  calls `main` was 9 to 24 % faster than the wide tile on B200 and GB300,
  except one slower B200 call (`N` 64, 128 groups, skewed rows, eager); on
  VR200 it was about 1.5 % slower at `K` 64 and 128 (`fwd`) and `N` 256
  (`dgrad`). Both tiles give the same bits.
- `fwd` / `dgrad` short-reduction bands (`wide_main_band`), checked once the
  wide stage is chosen, before its reduction floor: a call whose reduction (`K`
  of `fwd`, `N` of `dgrad`) lies in a band of `wide_main_bands` for its
  architecture and op, from the band's `min_reduction` to its
  `max_reduction`, takes the 256-column tile (`main`) in place of its wide
  stage, where the band names them only when its groups average at most
  `max_rows_per_group` rows (`sum_m // E`), its wide stage is one of `stages`
  and it launches in one piece (`one_launch`: `sum_m` times the row stride of
  `out` at most `int32_elems`). The bands: `sm_100a` `fwd` and `dgrad` at
  reductions 448 to 512 (`N` and `K` are multiples of 64, so 448 and 512),
  `sm_100a` `fwd` at `K` 1024 with at most 1024 rows per group, `sm_103a`
  `dgrad` at reductions 384 to 512, at `N` 768 to 2048 with at most 512 rows
  per group and at `N` 576 to 2560 with at most 512 rows per group in one
  launch, and `sm_103a` `fwd` at `K` 384, 448 and 512, except a `fwd` call at
  `K` 448 that takes `main_wide_ts33` in row chunks. Timed against the stage
  each call takes without the bands
  (`main_wide`) on 148-SM `sm_100a`, both row tables, eager and in CUDA
  graphs: `dgrad` at `N` 448 and 512 (11 shapes: `K` 4096 and 8192, 2 to 64
  groups, 1024 to 131072 rows per group, balanced and skewed rows), `fwd` at
  `K` 448 and 512 (3 shapes: `N` 4096, 8 and 16 groups, 8192 and 16384 rows
  per group) and at `K` 1024 with 512 rows per group (one shape: `N` 4096, 64
  groups). `main` was faster beyond the A/A noise of the GPU in 118 of the
  120 timed groups, and no group was slower. Timed against the stage each call
  takes without the bands (`main_wide_ts33` or `main_wide`) on 152-SM
  `sm_103a`, both row tables, eager and in CUDA graphs: 29 shapes at
  reductions 384, 448 and 512 (output widths 2048 and 4096, 8 to 128 groups,
  512 to 131072 rows per group, one launch and row chunks, a dense and a
  row-padded `out`). `main` was faster beyond the A/A noise of the GPU in 199
  of the 232 timed groups; one group was slower, a `fwd` call at `K` 448 in row
  chunks of `main_wide_ts33` (128 groups of 4096 rows), which keeps that
  stage. A second timing of the other calls found `main` faster in 198 of 224
  groups and no group slower. On 152-SM `sm_103a` a `dgrad` at `N` 576 to 2560
  with at most 512 rows per group takes `main_wide` without the bands
  (`main_wide_ts33` and `main_wide_ts22` there need at least 1024 rows per
  group). Timed against it (nondet, eager and in CUDA graphs, end-offset (`E`)
  form) at `N` 768, 1024, 1536 and 2048 (33 shapes: `K` 2048, 4096 and 7168,
  16 and 64 groups, 256 and 512 rows per group, balanced and skewed rows, two
  GPUs each), `main` was faster in all 132 timed cells, by 2 to 16 %; at 1024
  and 2048 rows per group it was slower on some calls, so that band stops at
  512 rows per group. At `N` 576, 640, 704, 2112, 2176 and 2560 such a call
  takes `main_wide_pw`, the posted twin of `main_wide`, without the bands;
  timed against it (nondet, eager and in CUDA graphs, end-offset (E) form, 10
  shapes: `K` 2048, 4096 and 7168, 16 and 64 groups, 512 rows per group,
  balanced and skewed rows, two GPUs each), `main` was faster beyond the A/A
  noise in all 40 timed cells, by 3 to 17 %; at `N` 3072 and 4096 it was not,
  so that band stops at 2560. A second timing (both packages and row tables,
  eager and in CUDA graphs, four GPUs on each of two nodes per shape) at `N`
  576 to 2560 with at most 512 rows per group found `main` faster beyond the
  A/A noise in all 112 groups of 14 one-launch shapes, by 2.5 to 19 %; in row
  chunks (1024 groups of 512 rows, `K` 4096) `main` was slower in all 8 groups
  at `N` 2560, by 1 to 3 %, and not slower at `N` 576, so outside `N` 768 to
  2048 that band holds one launch only. Both tiles give the same bits.
- `fwd` staged main bands (`staged_main`): a call that takes the 256-column
  tile launches the route's `main_stg` stage in place of `main` where a band
  `[lo, hi]` of `staged_main_bands` for its architecture and op holds the
  reduction (`K` of `fwd`), the call launches in one piece (its output span
  is at most `int32_elems` elements) and the route serves the stage. `main_stg`
  is the posted build with staged stores: its clusters claim their tiles from
  the two queues of the scheduler workspace (`sched`, at `sched_rest` before
  and after a launch; the even split `c0` / `c1`), and it writes each Y tile
  through shared memory in coalesced 16-byte lines. The band: `sm_107a`
  `fwd` at `K` 64 to 128. Timed against `main` at the kernel level on 4 GPUs
  of one VR200 node (65536 rows in 8 groups, `N` 4096, paired, eager and in
  CUDA graphs): `main_stg` was 1.18 to 1.23 times as fast at `K` 64, 1.10 to
  1.13 at `K` 128 and 1.015 to 1.04 at `K` 192, and 0.89 to 0.91 (slower) at
  `K` 256. Through the package on one VR200 GPU, `K` 192 with 163808 rows in
  32 groups (`N` 4096) was 0.91 times as fast (189 to 191 us against 173 to
  174 us), so `K` 192 keeps `main`. Both builds accumulate every element's k
  steps in the same order and give the same bits.
- `dgrad` swapped-tail bands (`swapped_tails`): a data gradient that takes the
  256-column tile launches the route's `main_sw` stage in place of `main` where
  a band of `swap_tail_bands` for its architecture holds its reduction `N`
  (`min_reduction` to `max_reduction`), its output width `K` (`min_width` to
  `max_width`), its rows per group (`sum_m // E`, at most
  `max_rows_per_group`, and at least `min_rows_per_group` where the band names
  it) and, where the band names it, its rows (`sum_m`, at most `max_rows`), the
  call launches in one piece and the route serves
  the stage; a call in a band whose wide stage is chosen takes `main_sw` in
  place of that stage where the band's `stages` name it. `main_sw` is `main`
  whose clusters compute the last 256-row tile of a group, when it holds fewer
  than 256 rows, with the operands swapped (the weight's 256 columns as the
  MMA's M side, the tile's rows rounded up to 16 as its N side) on the same
  pair of CTAs. The bands: `sm_103a` `dgrad` at `N` 576 to 2624 with `K` 1280
  to 7168, at `N` 576 to 3584 with `K` 2048 to 7168, and at `N` 3648 to 3712
  with `K` 2048 to 7168 and at most 32768 rows, at most 832 rows per group,
  replacing `main` and `main_wide`. Timed at the kernel level on one
  152-SM GB300 GPU (CUDA graphs, median of 31 rounds): where a group ends in a
  tile of fewer than 256 rows, `main_sw` took 0.86 to 0.97 times the time of
  `main` at 64 to 512 rows per group, and 0.81 to 0.98 times the time of the
  posted twin of `main_wide` at 513 to 768 rows per group; where every group
  is a multiple of 256 rows it took the time of `main`. Through the package
  on two GB300 GPUs (eager and CUDA graphs, both packages, 12 rounds), it took
  0.86 to 0.98 times the time of the stage it replaces at `N` 1024 and `K`
  1280 to 1792, and 0.79 to 0.99 times at `K` 4096 and `N` 2688 to 3584; at
  `K` 1024 with 256 rows per group it took up to 1.006 times the time of
  `main`, and at `N` 4096 with 512 rows per group up to 1.010 times the time
  of the posted twin, so the first band starts at `K` 1280 and the second
  stops at `N` 3584.
  Through the package on eight GPUs of two nodes (eager and CUDA graphs, 24
  rounds), at `N` 3648 with 256 groups of 767 or 768 rows it took 1.02 times
  the time of the posted twin in CUDA graphs at `K` 4096 and 1.03 times at `K`
  6144. At `N`
  4096 and 6144 with 4096 to 28144 rows per group it was 1 to 2.4 % slower
  than `main`, and from 1024 rows per group the posted 2 / 2 twin was as fast
  or faster; at 769 to 800 rows per group (64 groups, `N` 1024 to 3584, `K`
  1280 to 7168, balanced and skewed rows) it took 0.87 to 0.99 times the time
  of the stage it replaces. Through the package on 16 GPUs of four nodes
  (eager and CUDA graphs, 24 rounds), at 801 to 832 rows per group (16 to 256
  groups, `N` 576 to 3584, `K` 1536 to 7168, balanced and skewed rows) it took
  0.82 to 0.98 times the time of the stage it replaces, so the bands stop at
  832 rows per group. At `N` 3648 and 3712 (`N` is a multiple of 64) with `K`
  2048 to 7168 and at most 32768 rows (1 to 512 groups, 64 to 832 rows per
  group, balanced, skewed and one-empty rows) it took 0.67 to 1.00 times the
  time of the stage it replaces, and at 65536 to 147456 rows (128 to 512 groups
  of 256 to 768 rows) up to 1.037 times in CUDA graphs, so the third band stops
  at 32768 rows. Both builds accumulate every element's k steps in the same
  order and give the same bits.
- `dgrad` swapped-tail band of `sm_100a`: one band at `K` 4096 and `N` 576 to
  1024 with 257 to 385 rows per group, replacing the posted twins of
  `main_wide` (`N` below 1024) and `main_wide_ts22` (`N` 1024). Through both
  packages on eight B200 GPUs of two nodes (eager and CUDA graphs, `[E]` and
  `m_indptr` tables, 64 groups, balanced and skewed rows), `main_sw` took 0.88
  to 0.98 times the time of the stage it replaces at 257 to 385 rows per
  group and 1.01 to 1.02 times at 512 rows per group; at 256 rows per group
  (whole tiles) the reading was not complete. Both builds give the same bits.
- `fwd` / `dgrad` 2 / 2 head / tail twin (`wide_ts22`, `wide_ts22_box`),
  checked before the other twins below: the wide tile is the route's `main_wide_ts22` stage, the
  domain-scheduled program with two head and two tail k steps of an item
  split around the release of the accumulator's two halves instead of four
  and three, where one rectangle of `wide_ts22_regions` for the architecture
  and op holds the reduction (`K` of `fwd`, `N` of `dgrad`) and the output
  width (`N` of `fwd`, `K` of `dgrad`), every end included, and the call lies
  in `wide_ts22_envelope`: 4 to 64 groups, 1024 to 65536 rows per group
  (`sum_m // E`), at most 2^31 - 1 output elements (`sum_m` times the output
  width) and one launch (`one_launch`: `sum_m` times the row stride of `out`
  at most `int32_elems`, `row_chunked`; a row-padded `out` past it launches in
  row chunks of the stage the call takes without the rule, even below 2^31 - 1
  output elements). The region: `sm_103a` `dgrad` at reductions 1024 to
  2048 with widths 1024 to 2048. Timed against the stage each call takes
  without the rule on 152-SM `sm_103a` at reductions 512 to 4096, widths 1024
  to 7168, 4 to 64 groups and 1024 to 65536 rows per group (balanced and
  skewed rows): the region spans timed reductions and widths where no timed
  call was slower beyond the A/A noise of the GPU, and a reduction or width
  between two timed ones takes their rule. The `sm_103a` `fwd` twin was
  faster at one timed shape only, so `sm_103a` `fwd` keeps its stage. On
  148-SM `sm_100a` the 0.3.6 timing found calls slower than the 0.3.5
  stage inside every `fwd` and `dgrad` region the earlier timing had given
  it, so `sm_100a` has no rectangle. Instead a call takes the twin where a box
  of the `take` list of `wide_ts22_boxes` for its architecture and op holds it
  and no box of its `skip` list does (`wide_ts22_box`: a box gives ranges, both
  ends included, of some of the reduction, the output width, the group count
  `E` and the rows per group `sum_m // E`), at any row stride of `out`, in row
  chunks too (`wide_ts22_envelope` does not apply; a call in a band of
  `wide_main_bands` keeps `main`). The boxes, `sm_100a`:
  - `fwd`: reduction 1024; reductions 1088 to 1984 at widths 512 to 3584 with
    17 to 32 groups and 4097 to 8192 rows per group; reduction 2048 at up to
    1024 rows per group.
  - `dgrad`: reductions 1024 to 1984, at widths up to 2048 only reduction
    1024; reduction 2048 at widths from 4096 or at up to 1024 rows per group,
    except at widths 4608 to 8192 with 9 to 16 groups, and except above 65536
    rows per group.

  Timed against the stage each call takes without the rule (`main_wide` or
  `main_wide_ef`) on 148-SM `sm_100a`, both row tables, eager and in CUDA
  graphs, over 115 shapes at reductions 1024 to 2048 (output widths 512 to
  8192, 1 to 128 groups, 512 to 131,072 rows per group, balanced and skewed
  rows, row chunks and a row-padded `out`), per class of reduction (1024, 1088
  to 1984, 2048), output width (512 to 2048, 2560 to 3584, 4096, 4608 to 8192),
  groups (1, 2 to 8, 9 to 16, 17 to 32, 33 to 64, 65 and up) and rows per group
  (up to 1024, 1025 to 4096, 4097 to 8192, 8193 to 16384, 16385 to 65536, above
  65536): the boxes held the 37 classes where no group was slower (two GPUs
  slower beyond the A/A noise of the GPU, or one slower and one faster) and the
  twin was faster beyond that noise in at least one group (72 shapes, faster in
  372 of their 576 groups), and left out the 7 classes with a slower group and
  the 10 where no group was faster. Three of the 7 are `fwd` classes whose one
  such group was a CUDA-graph group with one GPU slower and one faster and a
  faster median, under the 1000 W power cap of the GPU: reduction 1024 at width
  4096 with 17 to 32 groups and 8193 to 16384 rows per group or with 33 to 64
  groups and 4097 to 8192 rows per group, and reductions 1088 to 1984 at widths
  512 to 2048 with 17 to 32 groups and 4097 to 8192 rows per group. Such a call
  binds the posted twin `main_wide_ts22_pw` (`wide_posted_stages`). Forced to
  it against the posted twin of the stage it takes without the boxes
  (`main_wide_pw`) at the 11 timed shapes of the three classes on one 148-SM
  `sm_100a` node (both row tables, both packages, eager and in CUDA graphs: 88
  cells), the twin was slower beyond the A/A noise in no cell and faster in 23
  (14 of them in CUDA graphs), so the `fwd` boxes take the three classes as
  well. Every element still accumulates its k steps in order, so its output is
  bitwise that of `main_wide`.
- `dgrad` L2 evict-first twin (`dgrad_evict_first`): on the architectures
  listed in `dgrad_evict_first_archs`, when the groups average at least the
  architecture's `dgrad_evict_first_min_rows` rows (`sum_m // E`; 4096 on
  `sm_100a`, 16384 on `sm_107a`) and `dX` has at least
  `dgrad_evict_first_min_k` columns (`K`, the gate/up projection), the wide
  tile is the route's `main_wide_ef` stage: the same program with G loaded and
  `dX` stored under the L2 evict-first policy, so a group's weights stay
  resident in L2 while its row blocks stream past them (the domain-scheduled
  program on `sm_100a`; on `sm_107a` the A-collector program, which also
  splits two head and two tail k steps of an item around the release of the
  accumulator's two halves instead of four and three, so fewer of an item's k
  steps pay the split). A data gradient whose reduction `N` (`w.shape[1]`) is
  at most the architecture's `dgrad_evict_first_skip_max_n` (1024 on
  `sm_100a`, as in the gate/up projection of a model with a 1024-wide expert
  intermediate) keeps `main_wide`: there the plain wide tile was faster or level
  (timed at `N` 64 to 1024). On the architectures of `dgrad_evict_first_band`
  the twin also serves a band of fewer rows per group: on `sm_107a` from 5120
  to 16383 rows per group at `N` 1536 to 4096, `K` 4096 to 7168 and 8 to 64
  groups, every end included. Timed against `main_wide` on 212-SM `sm_107a`
  GPUs (four GPUs of each of two hosts per shape) at 5120 to 16383 rows per
  group, `N` 1024 to 4096, `K` 4096 and 7168 and 8 to 64 groups (balanced and
  skewed rows, 43 shapes): the twin was faster than or level with `main_wide`
  in every timed call at `N` 1536 to 4096; at `N` 1024 it was slower on some
  calls (5120 and 10240 rows per group), so the band starts at `N` 1536.
  Every element still
  accumulates its k steps in order, so its output is bitwise that of
  `main_wide`.
- `fwd` / `dgrad` 3 / 3 head / tail twin (`fwd_wide_ts33` /
  `dgrad_wide_ts33`): where the evict-first twin does not apply, the wide tile
  is the route's `main_wide_ts33` stage, the same program with three head and
  three tail k steps of an item split around the release of the accumulator's
  two halves instead of four and three (the A-collector program on
  `sm_103a`). `dgrad` takes it on the architectures listed in
  `dgrad_wide_ts33_archs` when the groups average at least the architecture's
  `dgrad_wide_ts33_min_rows` rows (`sum_m // E`; from
  `dgrad_wide_ts33_short_n_min_rows` rows, 1024 on `sm_103a`, when the
  reduction `N` is from the architecture's `dgrad_wide_ts33_short_n_min` to
  its `dgrad_wide_ts33_short_n`, 512 to 1024 on `sm_103a`) and `dX` has at
  least `dgrad_wide_ts33_min_k` columns (`K`); `fwd` on those listed in
  `fwd_wide_ts33_archs` when the reduction `K` is at most
  `fwd_wide_ts33_max_k` and the groups average at most
  `fwd_wide_ts33_max_rows` rows (the down projection over many experts), or
  when `K` is from the architecture's `fwd_wide_ts33_short_k_min` to its
  `fwd_wide_ts33_short_k` (512 to 1024 on `sm_103a`) at any rows per group.
  A call in a short-reduction band (above) takes `main` instead, so on
  `sm_103a` both ops take the twin from a reduction of 576 (and a `fwd` call
  at `K` 448 in row chunks).
  On `sm_103a` the twin was faster or level at every timed shape with 8 to 16
  k steps per item (a reduction of 512 to 1024) and slower with 4 (a
  reduction of 256), so a shorter reduction keeps `dgrad_wide_ts33_min_rows`
  and the `fwd_wide_ts33_max_k` / `fwd_wide_ts33_max_rows` rule. Every element
  still accumulates its k steps in order, so its output is bitwise that of
  `main_wide`.
- `fwd` last-wave-halves evict-first twin (`fwd_lwh_ef`): on the architectures
  listed in `fwd_lwh_ef_archs`, when the reduction `K` (the columns of `x`) is
  at most `fwd_lwh_ef_max_k`, as in the down projection, the wide tile is the
  route's `main_wide_ef` stage: the A-collector program that releases the last
  wave of tiles in two halves, stores Y under the L2 evict-first policy and
  splits two head and two tail k steps of an item around the release of the
  accumulator's two halves instead of four and three. Its output is bitwise
  that of `main_wide`.
- `fwd` X / Y evict-first twin (`fwd_evict_first`): on the architectures
  listed in `fwd_evict_first_archs`, when the reduction `K` is at least
  `fwd_evict_first_min_k`, as in the gate/up projection, the wide tile is the
  route's `main_wide_ef` stage: the domain-scheduled program with X loaded and
  Y stored under the L2 evict-first policy, so the group's weights stay
  resident in L2 while its rows stream past them. A shorter reduction (the
  down projection) keeps `main_wide`. The cache policy changes no arithmetic:
  its output is bitwise that of `main_wide`.
- `fwd` / `dgrad` tile order on `sm_100a` / `sm_103a`: the column tiles of
  every 256-row block are split between two claim queues, one per locality
  domain of the device, in proportion to the clusters that claim each queue
  first (`c0 = clusters // 2`, `c1 = clusters - c0`, `clusters = grid_x // 2`);
  a cluster finds its domain on the device and claims from the other queue
  when its own is empty, so every tile is computed exactly once whatever the
  split. The `sm_107a` programs stride the tiles over the clusters in the same
  row-block-major order and ignore the queues.
- Probed queue split (`plan["queue_split"]`): a cluster's first queue is the
  one whose 4 KB probe chunk of `sched` (at the first 8 KB boundary 128 bytes
  past it, or the next chunk) is homed in its own die, and which die homes a
  chunk depends on the physical page, so the even split misplaces tiles on a
  device whose dies have unequal SM pairs (36 / 40 on GB300, 35 / 39 on B200).
  On the architectures listed in `domain_split_archs`, a launch of an op in
  `domain_split_ops` (the data gradient; the forward keeps the even split, except
  as in the next item)
  whose group weight has at most `domain_split_max_weight_elems` elements
  (`N * K`, the down projection) passes the SM pairs nearer each chunk of its
  own `sched` as `c0` / `c1` (`"probed"`; otherwise `"even"`). The first such
  launch on a kept stream workspace enqueues a probe on the stream (five
  rounds of one CTA per SM timing an add-zero atomic on a line of each chunk,
  majority per SM pair) and copies the counts to pinned host memory behind an
  event; later launches pass them once the event has completed, and nothing
  waits for it. Until then, for another device, without a CUDA compiler (the
  probe kernel is built once per compute capability with
  `tvm_ffi.cpp.load_inline` at preparation) or when the probe does not see
  every SM and both dies, the launch passes the even split. A captured launch
  passes the split probed for its reserved scheduler workspace where the
  capture reserve probes them (stream workspaces, below), else the even split.
  The output bits do not depend on the split.
  `stream_queue_split(device, stream=None)` returns the split a stream's
  probed launches pass, or `None` while it is the even split.
- One claim queue (`one_queue_fwd`): on the architectures of
  `one_queue_fwd_min_rows` (`sm_100a`: 262,144 rows), a forward pass with the
  512-column tile over at least that many rows passes `c0 = clusters` and
  `c1 = 0`, so every cluster claims from queue 0 and both dies walk the same
  row blocks at the same time. With the even split the two queues' walks
  drift apart over a long launch, and a row block that one die reads late has
  left L2, so X is read from DRAM a second time (1.36 to 1.79 times the X and W
  bytes on B200; one queue reads 1.000 to 1.010 times them). Under the B200
  power cap the fewer DRAM reads let the clocks run higher: one queue was
  faster at every timed forward shape of 262,144 rows or more. The output bits
  do not depend on the split.
- Captured one claim queue (`one_queue_fwd_capture`, `plan["capture_queue_split"]`):
  on the architectures of `one_queue_fwd_capture_min_rows` (`sm_103a`: 131,072
  rows per launch), a forward pass with the 512-column tile over at least that
  many rows whose group weight has at most
  `one_queue_fwd_capture_max_weight_elems` elements (`N * K`: 12,582,912)
  plans `"die_gated"` (no other plan has the key). Captured into a CUDA graph on a
  reserved scheduler workspace whose probed split differs by at least
  `one_queue_fwd_capture_min_pair_gap` SM pairs (4: a die of 80 SMs beside one
  of 72, 40 / 36 pairs; 78 / 74 SMs differ by 2 and 76 / 76 by 0), such a
  launch passes `c0 = clusters` and `c1 = 0`, for the reason of the item above.
  An eager launch, a launch for another device, and a captured launch whose
  reserved workspace has no probed split or that found none ready keep the
  plan's split, so eager plans and bits are unchanged and no probe is enqueued
  for this rule. In CUDA graphs on six 80/72 GB300 GPUs one queue took 0.959 to
  0.992 times the time of the even split (131,072 to 655,360 rows); on 76/76
  GPUs it was slower, hence the die gate. The output bits do not depend on the
  split.
- Weight-gradient k tile (`select_wgrad_tile`): 512 when `K % 512 == 0`, the
  architecture is listed in `k512_archs` and the average rows per group reach
  the architecture's `k512_min_rows_per_group`, or a rule of
  `HOST_PLAN_CONSTANTS["k512_tile_rules"]` names the call (`wgrad_k512_rule`:
  the device's architecture and SM count, the output -- `"bfloat16"` /
  `"float32"` overwrite, `"accumulate"` for any call with `accumulate=True` --
  a range holding the group count, and the rule's optional `[min, max]` bounds
  on the rows, the mean rows per group, `N` and `K`, read as a `queue_walk`
  rule's); 256 otherwise. The shipped rules bind the bfloat16 overwrite at
  `N` 7168, `K` 2048, 64 groups and 131072 to 131073 rows on 148-SM sm_100a
  and 152-SM sm_103a (about 2048 rows per group, below the threshold): there
  the 512-wide tile draws less energy per call and runs faster at the
  power-capped clock, and a `queue_walk` rule of the same call binds the
  queue walk with k blocks fastest (below). Two more rules bind the bfloat16
  overwrite of two small-M calls on 152-SM sm_103a (whose bfloat16 output
  keeps 256 otherwise), for the same reason: `N` 4096, `K` 7168, 32 groups
  and 65536 rows, and `N` 7168, `K` 7168, 33 groups and 65537 rows; a
  `queue_walk` rule of each binds the queue walk in the plan's own order. A
  rule may also name the storage class of `out` (`"align"`,
  `_storage_class`: 32 where its base, row pitch and expert pitch are
  32-byte aligned, as the accumulate builds need; 16 where they are 16-byte
  aligned only). A fifth rule binds the bfloat16 accumulate of that 33-group
  call on 152-SM sm_103a where `out` is of the 32-byte class: there the queue
  walk's fused accumulate build adds in one launch, where the 256-wide tile
  writes a scratch and adds it in a second kernel (per call in a CUDA graph
  on GB300, 4276.8 to 4352.4 us against 5078.8 to 5209.1 us; cuDNN 5032.5 to
  5076.6 us). An `out` of the 16-byte class (16 bytes in, or a row pitch 16
  bytes over `K`) keeps 256. A
  float32 output (overwrite and
  FP32 accumulate) of the small-M class (`wgrad_small_m`: an architecture of
  the rule's `archs`, at least `min_rows_per_group` but fewer than
  `k512_min_rows_per_group` rows per group, `K` a multiple of 512 from
  `min_k` to `max_k`, `N` from `min_n` to `max_n`, a group count in `groups`)
  takes 512 too; its bf16 output keeps 256. The two tiles
  are separate registered programs; the fp32 output is the compile-line
  specialization `-DCAKE_WGRAD_OUT=32` of the bf16 program.
- Weight-gradient tail: the tiles of the last partial wave are split into
  `tail_splits` k-step chunks over all clusters (`wgrad_tail_tiles`,
  `wgrad_tail_plan`, a closed-form cost model of rounds, partial traffic and one
  launch); when `tail_splits > 1` an ordered fp32 tail-reduce kernel
  (`wgrad_reduce_grid` CTAs) sums the chunks, otherwise only the main kernel
  runs. The tile raster inside a group follows the per-wave operand footprint
  (`wgrad_raster_rows`).
- Weight-gradient wave sync: when `K` reaches `wave_sync_min_k` (the
  gate-up-shaped rows), `wave_sync_archs` lists the architecture for the
  selected k tile, the call is not a wave-free small-M call
  (`wgrad_small_m_wave_free`: a small-M class call on the 512-wide k tile, or
  on the 256-wide k tile with `dW` of at most `k256_max_out_elems` elements)
  and the route has a `main_wave` stage on it, the main kernel
  is the wave-synchronized build, launched with the architecture's
  `wave_sync_mode` as `wave_mode`; otherwise the plain build (`wave_mode = 0`).
  Both builds give the same output bits for a given route.
- Weight-gradient accumulator release: with the 512-wide k tile on the
  architectures listed in `k512_release_archs`, the main kernel is the build
  that hands the tensor-memory accumulator to the epilogue in two halves
  (stage `main_halves`, or `main_wave_halves` for the wave-synchronized build),
  so the next tile's MMAs start on the first half while the epilogue drains the
  second. Its output is bitwise that of the build that drains the whole
  accumulator at once. The `main_halves` program also keeps each A tile in the
  tensor core's A collector; on `sm_100a` and `sm_103a` it also walks the tiles
  in an empty-aware order that the kernel plans itself (no host input). On
  `sm_100a` and `sm_103a` the `main_wave_halves` program keeps the A tile in
  the collector and synchronizes the waves every eight waves. None of these
  changes the output bits.
- Weight-gradient queue walk (`wgrad_queue_walk`): on `sm_100a` and `sm_103a`
  the 512-wide k tile routes also serve `main_halves_queue` and
  `main_halves_queue_acc`, the A-collector half-release
  build whose tiles before the split tail are claimed from one global counter
  in tile order, so the tiles in flight are consecutive and tiles that read
  the same `g` or `x` strip run at nearly the same time. The host binds it in
  place of the stage it selects (`main_halves` or `main_wave_halves`) where a
  rule of `HOST_PLAN_CONSTANTS["queue_walk"]` names the call: the device's
  architecture and SM count, the selected stage, the output (`"bfloat16"` /
  `"float32"`, or `"accumulate"` for a fused fp32 accumulate; a fused bf16
  accumulate is `"bfloat16"`, its rules timed on the bf16 overwrite) and a
  range of group counts. A rule may also bound the call with optional `[min, max]` pairs,
  both ends included and a `None` end leaving that side open, each applying
  only where the rule has its key (`QUEUE_RULE_BOUNDS`): `"rows"` on the rows
  `sum_m`, `"rows_per_group"` on the mean rows per group (compared exactly:
  `min * E <= sum_m <= max * E`), `"n"` on `N` and `"k"` on `K` of `dW[e]`.
  All are known on the host; for an `m_indptr` row table `sum_m` is every row
  of `g` and `x`, not the rows of the slice, so a device-slice call binds the
  queue walk exactly where the `[E]` call over the same operands does. The
  call keeps the selected stage's plan; its split tail is that stage's, summed
  by the same ordered tail reduce, and every tile keeps its k-step order, so
  the output bits are the selected stage's. A rule with a `"raster_rows"` key
  (`QUEUE_RULE_RASTER`, 0 or 1; `wgrad_queue_rule` returns the first rule
  naming the call) also sets the launch's tile order (`plan["raster_rows"]`):
  the output bits are then those of the selected stage in that tile order,
  which differ from the selected stage's own order only in the tiles that the
  order moves into or out of the split tail (both repeat run to run). The host
  reads the `queue_walk` and `k512_tile_rules` lists through an index built
  once per list object, by architecture, SM count, stage (for `queue_walk`)
  and output, so a call reads only the rules that name its own; change a rule
  list by replacing it, not in place. Each
  rule was timed against the stage it replaces on the same GPUs:
  - Tile-order rules (`"raster_rows": 0`, k blocks fastest, the first rules
    of the list), each bound to exactly its timed call: `main_halves` fp32 at
    `N` 6144, `K` 1024, 16 groups and 655360 rows on 148-SM `sm_100a` and
    152-SM `sm_103a` (on `sm_103a` before the fp32 `main_halves` rule below,
    which binds that call with n blocks fastest); `main_halves` bfloat16 (the
    bound programs of a bfloat16 accumulate included, composed or fused) at
    `N` 6144, `K` 2048, 16 groups and 327680 rows on 148-SM `sm_100a` and
    152-SM `sm_103a`; `main_halves` bfloat16 at `N` 7168, `K` 2048, 64 groups
    and 131072 to 131073 rows on 148-SM `sm_100a` and 152-SM `sm_103a` (the
    call `k512_tile_rules` gives the 512-wide k tile). With k
    blocks fastest the adjacent tiles of the queue walk read the same `g`
    strip, the larger operand of these calls, at nearly the same time. Timed
    in the sustained power-capped state (the same 2 s matmul before every
    arm, five rounds): GB300 fp32 5055 against 5135 us, GB300 bfloat16 5078
    against 5232 us, B200 fp32 6162 against 6374 us, B200 bfloat16 6120
    against 6892 us; the 64-group call (3 s of back-to-back calls per round)
    GB300 2299 against 2319 us, B200 2813 against 2984 us.
  - 152-SM `sm_103a`, `main_halves` bfloat16 at exactly the two small-M calls
    `k512_tile_rules` gives the 512-wide k tile (`N` 4096, `K` 7168, 32 groups,
    65536 rows; `N` 7168, `K` 7168, 33 groups, 65537 rows), in the plan's own
    tile order: with the same 2 s matmul before every arm and 3 s of
    back-to-back calls, 2223 us (the 256-wide tile 2276 us) and 4031 against
    4093 us on `main_halves` (the 256-wide tile 4142 us).
  - 152-SM `sm_103a`, `main_halves` bfloat16 (the bound programs of a
    bfloat16 accumulate included, composed or fused) at exactly `N` 6144 and
    `N` 7168 with `K` 2048, 8 groups and 131072 rows, in the plan's own tile
    order. Timed per call in one process (eight cells per group; balanced,
    skewed, one, two and four of eight groups empty; eager and CUDA graphs;
    `[E]` and `m_indptr` row tables; the bfloat16 overwrite and accumulate),
    the queue walk was faster than `main_halves` in all 80 groups, 1.007 to
    1.148 times (median 1.027): for example 2087.8 against 2322.7 us eager at
    `N` 6144 with four of eight groups empty (cuDNN 2082.4 us).
  - 148-SM `sm_100a`: `main_wave_halves` for bfloat16 and the fused
    accumulate at 4 to 16 groups, `main_halves` for the fused accumulate at 8
    to 32 groups. No row was confirmed slower across several GPUs, except one
    disclosed row (the 8-group gate/up weight gradient with a composed
    bfloat16 accumulate, lead route, eager: slower on one of three GPUs,
    faster on the other two). A bfloat16 `main_halves` row and a 32-group
    bfloat16 `main_wave_halves` row were slower, so those keep their stage
    (apart from the exact bfloat16 call of the tile-order rules above).
  - 152-SM `sm_103a`, `main_halves` for the fused accumulate at 8 to 16
    groups: no row confirmed slower.
  - 152-SM `sm_103a`, `main_wave_halves` for bfloat16 and the fused
    accumulate at 4 to 32 groups (nine rules). The fused accumulate: at
    `N >= 4096` up to 229376 rows (at `N` 4096 with `K` 6144 up to 262144
    rows), at `N <= 2048` with `K >= 6144` at any row count, at `N` 2049 to
    3072 with `K >= 6144` up to 327680 rows, and at `N < 4096` with
    `K < 6144` up to 163840 rows and 16384 rows per group. bfloat16: the
    rules of 0.3.5, at `N >= 4096` up to 327680 rows, and at `N < 4096` with
    `K >= 6144` at any row count or with `K < 6144` up to 16384 rows per
    group. Both: at `N` 2048 with `K` 5632 up to 655360 rows. Every other
    such call keeps `main_wave_halves`. These were timed on GB300 GPUs in
    three sweeps (the last on nine GPUs of three host sets) at `N` 1024 to
    8192, `K` 4096 to 7168, 4, 8 and 32 groups and 131072 to 655360 rows
    (balanced and skewed), eager and graph, `[E]` and `m_indptr` row tables.
    The 0.3.5 rules named 32 timed calls that were slower than
    `main_wave_halves` (for example `N` 3840 with `K` 7168 at 32 groups and
    655360 rows, and `N` 6144 to 8192 with `K` 4096 at 32 groups and 327680
    rows); the fused accumulate rules name none, and inside them every timed
    call was faster or level. `N` 2049 to 3072 was timed at `N` 3072 only:
    the fused accumulate there keeps its 0.3.5 binding up to 327680 rows, as
    the nearest timed shapes on that side were faster on the queue walk. The
    row bound of the `N` 2048, `K` 5632 rule is the largest timed row count.
    For bfloat16 the narrower bounds of that fit were slower than the 0.3.5
    rules on some calls they moved off the queue walk in the release timing
    on GB300 (three hosts; for example `N` 4096 with `K` 4096 at 32 groups
    and 327680 skewed rows, and `N` 4096 with `K` 5120 at 8 groups and
    262144 rows), so bfloat16 keeps the 0.3.5 rules, the calls inside them
    timed slower than `main_wave_halves` included.
  - 152-SM `sm_103a`, float32: `main_wave_halves` at 4 to 32 groups, at `N`
    2048 with `K >= 6144` and at `N` 4096 with at most 65536 rows or at most
    4096 rows per group; `main_halves` at 6 to 32 groups and `N >= 6144`.
    These were timed on twelve GPUs over 4, 6, 8, 16 and 32 groups, 65536 to
    655360 rows (balanced and skewed), `N` of 1024 to 7168 and `K` of 2048 to
    7168, eager and graph, `[E]` and `m_indptr` row tables. No timed call
    inside these bounds was slower than its stage beyond the A/A noise of its
    GPU. Outside them the queue walk was level or slower on some calls:
    float32 at `N` 4096 above those row bounds with balanced rows (with
    skewed rows it was faster there on most calls, but the host does not see
    how the rows split), float32 at `N` 2048 with `K`
    4096 and at `N` 1024, and the 4-group float32 down projection with skewed
    rows.
  An `m_indptr` row table binds the queue stage of the lead route (its `_lead`
  twin, with `m_begin`), as every other stage.
- Weight-gradient k256 tail (`wgrad_k256_tail`): on the architectures listed
  in `k256_tail_archs`, when `K` (the columns of `dW[e]` and of `x`) is at
  most `k256_tail_max_k` and the groups average at least `k256_tail_min_rows`
  rows (`sum_m // E`), as in the down projection over few groups, the main
  kernel is the route's `main_halves_k256t` stage instead of `main_halves`:
  the A-collector half-release kernel runs only the full waves of the 512-wide
  tile, then the tiles left as the 256-column half tiles of the 256-wide
  tiling, walked n-major (`raster_rows` 0). The last partial wave of that
  tiling is split as the 256-wide k tile splits its tail (`tail_tile_k` 256 in
  `wgrad_tail_tiles` / `wgrad_tail_plan`): each half tile runs as
  `tail_splits` k-step chunks whose fp32 partials, 256 x 256 slots
  `j * tail_splits + s`, the tail-reduce stage of the 256-wide tile's route
  sums (`wgrad_reduce_grid` CTAs). Every element accumulates its rows in the
  order of the 256-wide k tile, so where the two plans split the same tiles
  the same way the output bits are that tile's.
- Weight-gradient split-all (`wgrad_split_all`): on the architectures of
  `split_all_archs` (`sm_107a`), on a device of an SM count of
  `split_all_sm_counts` (212, the VR200 GPUs the launch was timed on; a
  216-SM R200 keeps its plan), a weight gradient of one group (`E` = 1) of at
  least `split_all_min_rows` rows (2561: on one tile the launch was timed
  slower than `main` at 1025 rows; a call of fewer rows keeps its plan) and at
  most `split_all_max_rows` rows (131071: the launch was timed slower than
  `main` at 196607 and 262142 rows over 90 tiles, 524287 rows over 95 tiles
  with the fp32 accumulate and 1048576 rows over 99 tiles; a call of more rows
  keeps its plan) that takes the 256-wide k tile and `main` with fewer tiles
  than SM pairs
  (`N / 256 * K / 256` below `sm_count // 2`) launches on every SM pair instead of one pair per
  tile (`plan_wgrad(..., split_all=True)`: the grid is not capped by the
  tiles), so every tile is in the tail and is split into the `tail_splits`
  k-step chunks that the launch's own cost model picks for that grid
  (`split_all_tail_plan`: `wgrad_tail_plan` with the constants fitted to the
  kernel timing of `main_linef` and the tail reduce on a VR200 GPU at 1 to 8
  chunks per tile; `split_all_tail`). The rule holds where that model splits
  the tiles (`tail_splits > 1`) and the route serves `main_linef`, which then
  runs in place of `main`: the whole-line fp32 build of the 256-wide k tile,
  which stores each fp32 row it writes (a chunk's partial, an fp32 `dW` tile)
  in 128-byte row segments, where `main` stores 16-byte pieces. The ordered
  tail-reduce sums the chunks, so the output bits are those of `main` on the
  same plan, run to run. Its kernels write C only into an `out` whose base
  address and row stride are multiples of 32 bytes (`ACC_ALIGN`; the bf16
  builds store C in 32-byte vectors): an overwrite into a less aligned `out`
  is written into a contiguous scratch and copied into `out` (`copy_from`), an
  accumulate there takes the composed route, with the same plan and bits. With 4095 rows in one group, `N` = `K` = 1024 (16
  tiles) splits each tile 3 ways on a 212-SM device (`tail_plan` would pick
  4): at the kernel level on one VR200 GPU in CUDA graphs the two launches
  took 16.97 us for a bf16 `dW` and 17.62 us for an fp32 one, 17.36 and
  18.07 us at 4 chunks, against 19.19 and 23.76 us for `main` on one pair
  per tile. 4095 rows split up to 22 tiles, 3072 rows up to 15, 1024 rows
  never. More groups keep their plan: the split was timed on one group, and
  more groups of few rows (4 x 1024 rows, 6 x 2048 rows with `N` = `K` =
  1024) lost at every split.
- Wide outputs (`row_chunks`): the `fwd` / `dgrad` programs address `out`
  with 32-bit element offsets, so on the architectures of `wide_rows_archs`
  (`sm_100a`, `sm_103a`, `sm_107a`) a call whose output span passes
  `int32_elems` (`sum_m * out.stride(0) > 2^31 - 1`) launches the stage
  selected on the whole call once per row chunk: `n = ceil(sum_m / R)` chunks
  of `ceil(sum_m / n)` consecutive rows, `R = int32_elems // out.stride(0)`
  (`plan["launches"]` is `n`, `plan["row_chunks"]` the `(start, rows)` pairs
  and `plan["grids"]` each chunk's grid; `stages` repeats the stage). At
  655,360 rows of 4096 columns that is 2 launches of 327,680 rows. Each chunk
  binds its rows of the row operand and of `out`, `sum_m` = its rows, and a
  row table that `launch()` computes on the device from the caller's `offs` /
  `m_indptr` at every launch: the table less the chunk's first row, clamped
  to the chunk's rows (one clamp per chunk and one subtraction from the second
  chunk on). `launch()` resolves the stream workspaces of every chunk first and
  writes each chunk's table right before that chunk launches, so the later
  chunks' tables and launches queue while the first chunk runs. There is no
  host read, so the launch stays CUDA-graph capturable and valid for any `offs`
  written later. Every element is the same ordered
  k-step sum of its row in any chunk, so the output bits are those of one
  launch. On an architecture outside `wide_rows_archs` such a call raises
  `ValueError`. A call within the span takes one launch, bound as before.
  Where the route serves it, a wide call launches instead the 64-bit row twin
  of its stage once over the whole call (`rows64_stage`, `rows64_stages`): the
  same build with 64-bit row offsets into `out`, which gives the bits of the
  stage, with no row chunk and no row-table kernel (`plan["launches"]` is 1).
  The twins are `main_r64` of `main` (its stores staged through shared memory
  and written in coalesced 16-byte lines) on `sm_100a` and `sm_103a`, for a
  reduction (the forward `K`, the data gradient's `N`) of at most
  `rows64_main_max_reduction` (512). On `sm_103a` a wide call whose reduction
  lies in a band of `rows64_main_bands` (384 to 512, both ops) takes
  `main_r64` in place of the stage it selects (both tiles give the same bits).
  The routes also serve `main_wide_ts22_r64`, the twin of `main_wide_ts22` on
  `sm_100a`, but `rows64_stages` names it for no stage: a wide call that
  selects `main_wide_ts22` keeps its row chunks (timed on 148-SM `sm_100a`,
  that twin was slower than the chunks in CUDA graphs at two chunks and in
  both modes at four to nine). Every other wide call keeps its row chunks,
  and an `out` whose row stride alone passes the span is refused as before (a
  twin takes the row stride as a 32-bit value).
  A call within the span launches `main_r64` with the 256-column tile in
  place of the stage it selects where a band of `main_r64_bands` holds it
  (`main_r64_band`; on `sm_100a` and `sm_103a`, both ops: a reduction of 64 to
  512, at least 262,144 rows and at least 4096 rows per group): the staged
  stores serve the long row runs of a short reduction, and the output bits
  are those of the stage it replaces.
- Posted wide builds: a forward or data gradient whose reduction (the forward
  `K`, the data gradient's `N`) is at least `wide_posted_min_reduction` (513:
  longer than 512) binds, in place of its wide stage (after the 64-bit row
  twin), the posted twin of that stage that `wide_posted_stages` names where
  the route serves it (`wide_posted_stage`): `main_wide_pw`,
  `main_wide_ts22_pw`, `main_wide_ef_pw` and `main_wide_ts22_r64_pw` on
  `sm_100a`; `main_wide_pw`, `main_wide_ts33_pw`, `main_wide_ts22_pw` and
  `main_wide_ef_pw` on `sm_103a` (`main_wide_ts22_r64_pw` twins
  `main_wide_ts22_r64`, which `rows64_stages` names for no stage, so no call
  binds it). The posted build's leader load thread decodes
  each claimed ticket once and posts the item (column tile, group, first row,
  group end) to a shared work ring the other roles read, in place of every
  role decoding the ticket and walking the group table. The twin gives the
  bits of the stage and binds and plans as the stage does, in row chunks where
  the stage would. A reduction of at most 512 keeps the stage, and so does a
  call that a box of `wide_posted_skip_boxes` holds (`wide_posted_skip`; a
  box gives ranges of the reduction, the output width, the groups and the
  rows per group). On `sm_100a` the boxes hold three calls where the twin was
  slower than the stage beyond the A/A noise in CUDA graphs: the forward pass
  with `K` 1344 or 1600, `N` 4096, 32 groups and 16,383 rows per group, and the
  data gradient with `N` 2048, `K` 4096, 16 groups and 131,072 rows per group.
- Workspaces (allocated at preparation, retained by the launch object): the
  per-CTA TMA descriptor slots of the weight gradient (a ring of nine
  descriptor pairs per CTA: a group switch edits the next pair and warms the
  one after it, never a pair an in-flight load may still read) and its fp32
  tail partials, and the row tables of a wide `fwd` / `dgrad` (one int32
  buffer of the caller's table size per chunk: `n * (E + 1) * 4` bytes or
  less; the forward and data gradient retain nothing else). One prepared
  wide launch must not be in flight on two streams at once, must be kept
  alive while a CUDA graph that captured it may replay and, after a launch on
  another stream, must be kept alive until that launch completes (the
  buffers are allocated on the stream current at the preparation). The operand
  descriptors are launch arguments; there is no descriptor workspace and no
  descriptor upload kernel.
- Stream workspaces (kept per device and CUDA stream, reused by every launch
  on that stream): the `fwd` / `dgrad` scheduler words (`sched`,
  `sched_words` u32 words whose first three rest at `sched_rest`), the
  wave-sync counters (`wave_sync`, `wave_sync_words` u32 words resting at
  zero) and the queue walk's tile counters (`queue_sched`, the argument the
  queue programs name `sched`: `queue_sched_words` u32 words resting at zero;
  the last cluster of a launch to retire sets them back to zero). The first launch on a stream allocates a buffer at its rest state;
  every kernel leaves it at its rest state, so launches on one stream share it
  and launches on two streams never do. A launch under CUDA graph capture, or
  for a device that is not the current one, takes buffers of its own, set to
  their rest state at the launch, except the scheduler workspace of a captured
  launch (next item). `stream_workspace(kind, device, stream=None)`
  returns the buffer kept for a stream, or `None` before a launch on it needed
  one.
- Capture reserve: a set recorded into a CUDA graph runs at every replay (for
  `sched`, a zero fill and a fill of its second rest word: two kernels ahead of
  the program). So the eager launches that take `sched` keep, per device, a
  reserve of scheduler workspaces set to their rest state outside any capture
  (`_CAPTURE_RESERVE_SIZE`, 64, at a time from one allocation; each ready once a
  later eager launch has seen its set complete). The first launch of a capture
  on a capture stream takes a ready workspace for good and records no set: the
  first replay finds it at rest, every launch leaves it at rest (the last
  cluster of a queue program to retire writes the three rest words back; the
  static programs never write it), CUDA orders each launch of a graph behind
  the previous launch of the same graph, and no other graph or eager launch
  gets it. Later launches of the same capture on the same capture stream share
  it (capture ids from cuda-python; without it each captured launch takes its
  own). No graph reports its destruction, so the reserve is kept for the
  process: at most `_CAPTURE_RESERVE_LIMIT` (1024) workspaces of `sched_words`
  u32 words per device. With none ready, a captured launch sets a workspace of
  its own in the graph. With `_CAPTURE_PROBED_SPLIT` the reserve also probes
  each workspace it sets on the architectures of `domain_split_archs`, and a
  captured `"probed"` launch passes that workspace's split (else the even
  split), and a captured `"die_gated"` forward pass passes every cluster to
  queue 0 where that split differs by at least
  `one_queue_fwd_capture_min_pair_gap` SM pairs (else the plan's split); the
  output bits depend on none of them. `fill_capture_reserve(device=None)`
  sets the reserve outside a capture and waits for it;
  `capture_reserve_stats(device=None)` returns its counts (`ready`, `pending`,
  `carved`, `taken`, `shared`, `fallback`, `probed`).

`CakeMoEGroupedGemmDetLaunch.plan` exposes `grid`, `tile_k`, `tail_splits`,
`raster_rows`, `launches` and, for `fwd` / `dgrad`, `tile_n`, `clusters`, `c0`,
`c1` (the even split, or every cluster in queue 0 where `one_queue_fwd` holds),
`queue_split`, `capture_queue_split` (only where `one_queue_fwd_capture` holds)
(and `row_chunks` and `grids` for a wide output), for `wgrad` `tail_tile_k` (the k width of the split tail tiles),
`wave_mode`, `accumulate` (`"off"`, `"fused"` or `"composed"`) and, on the
composed route, `accumulate_reason`, for inspection and tests;
`CakeMoEGroupedGemmDetLaunch.stages` names the bound stages in launch order,
`CakeMoEGroupedGemmDetLaunch.add_from` is the scratch of a composed accumulate
launch (else `None`) and `CakeMoEGroupedGemmDetLaunch.bump_version` is set on a
fused one.

## Build targets and layout

| feature | sm_100a | sm_103a | sm_107a |
| --- | --- | --- | --- |
| `wgrad` k512 half-release stages | `main_halves` (planned walk), `main_wave_halves` (wave period 8), `main_halves_queue` (queue walk) | `main_halves` (planned walk), `main_wave_halves` (wave period 8), `main_halves_queue` (queue walk) | `main_halves`, `main_halves_k256t` |
| `fwd` / `dgrad` L2 evict-first twin launched (`main_wide_ef`) | `fwd` (`K >= 6144`); `dgrad` (`K >= 4096`, `N > 1024`, `sum_m // E >= 4096`, outside the boxes of `wide_ts22_boxes`) | `fwd` (`K >= 6144`) | `fwd` (`256 <= K <= 2048`); `dgrad` (`K >= 4096`, `N >= 256`, `sum_m // E >= 16384`; or `4096 <= K <= 7168`, `1536 <= N <= 4096`, `5120 <= sum_m // E <= 16383`, `8 <= E <= 64`) |
| `wgrad` accumulate, fused (`_acc` builds, bf16 and fp32 `out`) | `main_halves`, `main_wave_halves`, `main_halves_queue`, `tail_reduce` | `main_halves`, `main_wave_halves`, `main_halves_queue`, `tail_reduce` | `main_halves`, `main_halves_k256t`, `tail_reduce` |
| `wgrad` accumulate, fused into an unaligned fp32 `out` (`_acc_c4` builds: 4-byte base, 16-byte pitches) | `main_halves`, `main_wave_halves`, `main_halves_queue`, `tail_reduce` | `main_halves`, `main_wave_halves`, `main_halves_queue`, `tail_reduce` | none (no unaligned-C build on this architecture) |
| `wgrad` accumulate, composed | k256 tile; `main` / `main_wave`; misaligned `out`; `_acc` library not loadable | k256 tile; `main` / `main_wave`; misaligned `out`; `_acc` library not loadable | k256 tile; `main`; misaligned `out`; `_acc` library not loadable |
| `wgrad` k256 split-all (`main_linef` + `tail_reduce`) | - | - | yes |
| CUDA toolkit floor (`min_cuda`) | 12.8 | 12.9 | 13.5 |
| CUDA toolkit floor of the fused main stages (`min_cuda`) | 13.4 | 13.4 | 13.5 |

The programs are exact-architecture tcgen05 payloads built for the exact
targets `sm_100a`, `sm_103a` and `sm_107a` (`build.json` `arch_flags`).
`cake_jit.PROGRAMS` lists thirty-four libraries, one per kernel and build,
each a kernel and a host-binding translation unit under
`csrc/cake_moe_grouped_det_gemm/` shared by the architectures it is built for (an
architecture-dependent line is folded under `__CUDA_ARCH__`):

- `fwd` and `dgrad` in six builds each: the domain-scheduled build for
  `sm_100a` and `sm_103a` and the static-schedule build for `sm_107a`, each
  with the 256-column output tile (the routes' `main` stage) and with the
  512-column one (`main_wide`), and the evict-first twin of each 512-column
  build (`main_wide_ef`; the domain-scheduled `fwd` twin, which loads X and
  stores Y evict-first, for `sm_100a` and `sm_103a`, the domain-scheduled
  `dgrad` twin for `sm_100a`); plus the 3 / 3 head / tail twin of the
  domain-scheduled A-collector 512-column build for `fwd` and `dgrad` on
  `sm_103a` (`main_wide_ts33`), and the 2 / 2 head / tail twin of the
  domain-scheduled 512-column build (`main_wide_ts22`) for `fwd` on
  `sm_100a` and for `dgrad` on `sm_100a` and `sm_103a`, the architectures and
  ops `wide_ts22_regions` and `wide_ts22_boxes` name. A route
  spells the two builds of a stage as two stages of one name on disjoint
  architectures, and `cake_jit.stage_binding(name, stage, arch)` returns the
  one built for the architecture.
- the wave-synchronized weight-gradient main kernel with a 256- or 512-wide
  k tile, for `sm_100a` and `sm_103a` (the routes' `main_wave` stage; the
  host launches it on no other architecture).
- the 512-wide k tile's A-collector main kernel that releases the
  accumulator in two halves (`main_halves`): with the planned tile walk for
  `sm_100a` and `sm_103a`, without it for `sm_107a`; for `sm_107a` its twin
  that runs the tiles left after the full waves as 256-column half tiles
  (`main_halves_k256t`); the wave-synchronized A-collector kernel that
  releases it in two halves (`main_wave_halves`), for `sm_100a` and `sm_103a`;
  the A-collector half-release kernel on the queue walk
  (`main_halves_queue`), for `sm_100a` and `sm_103a`.
- the 512-wide k tile's main kernel for `sm_107a`, a second `main` stage
  beside the one built for `sm_100a` and `sm_103a`.
- the accumulate builds (`_acc`), each in an fp32 and a bf16 output build:
  the twins of `main_halves` (one for `sm_100a` and `sm_103a`, one for
  `sm_107a`), `main_wave_halves` (`sm_100a`, `sm_103a`),
  `main_halves_queue` (`sm_100a`, `sm_103a`) and `main_halves_k256t`
  (`sm_107a`) on the 512-wide k tile route of the output dtype, which add
  the weight gradient into `C` (fp32: one fp32 add per element; bf16: one
  writer per element, which adds in fp32 and rounds to bf16; their
  `build.json` entries need CUDA 13.4 on `sm_100a` and `sm_103a`,
  `min_cuda`), and the twin of the tail-reduce that adds the ordered sum of a
  split tail's partials into `C` (`tail_reduce_acc`, on the 512- and 256-wide
  k tile routes of both output dtypes, for all three architectures).
- the weight-gradient main kernel with a 256- or 512-wide k tile (the routes'
  `main` stage): the 512-wide one for `sm_100a` and `sm_103a`, the 256-wide
  one in two builds, one for `sm_100a` and `sm_103a` and one for `sm_107a`
  that also reads the rows of `g` and `x` through `A_rows` / `B_rows` at
  their row strides, which the host passes as `lda` / `ldb`; and the
  whole-line fp32 build of that `sm_107a` one (`main_linef`), which stores
  each fp32 row it writes in 128-byte row segments, launched in place of
  `main` where `wgrad_split_all` holds.
- the weight-gradient tail-reduce, one kernel for both k tiles.

The host launches a stage only where the constants above list the
architecture, so a library may be built for an architecture its stage is not
launched on.

A specialization is a compile-line definition on its `build.json` entries:
the tail-reduce k tile (`-DCAKE_WGRAD_TILE=512`; 256 is the default) and the
fp32 weight-gradient output (`-DCAKE_WGRAD_OUT=32`; the bf16 output is the
default). `cake_jit.ROUTES` maps each public route (operation, output dtype,
k tile) to its stage programs and specializations. `build.json` (schema `cake-build/1`, written by the
export) is the only record of what to compile: one entry per build
`<library>[<specialization tag>]_<arch>` -- the tag is `_wgrad_tile256` /
`_wgrad_tile512` for the specialized tail-reduce builds, `_wgrad_out32` for the
fp32 weight-gradient builds (composed on the fp32 tail-reduce:
`_wgrad_out32_wgrad_tile256` / `_wgrad_out32_wgrad_tile512`), empty otherwise
-- with its translation units, digests, nvcc flags (the `-D` defines
included), per-architecture closure digest and `aot/<name>.so` path.
`cake_jit.load_module(program, arch, specializations)` loads that entry
through the shared `cake_build.py` loader: the prebuilt library when `aot/`
holds it, else the build of the package's JIT shim `_cake_pplx_jit.py` (the
cache name carries the exact target and the closure digest; the target comes
only from the entry's `-gencode` flags). The bindings include the package's
`csrc/cake_ffi_checks.h`.

Every kernel translation unit is self-contained. Programs whose bindings
differ only in the kernel they launch, its block size and its dynamic shared
memory share one binding, which a member's entries compile under
`-DCAKE_KERNEL_SYMBOL`, `-DCAKE_PROGRAM_SHIM` and, where they differ from the
owner's, `-DCAKE_BINDING_THREADS` / `-DCAKE_BINDING_SMEM`.

Measured on B200 (`sm_100a`), GB300 (`sm_103a`) and R200 (`sm_107a`); the
performance summary is in the delivery pull requests.

## Standalone import

The package imports only itself, `torch` and `tvm_ffi`, so a copy of it loads
under another top-level name. The loader's JIT fallback in `cake_build.py`
imports the package's JIT shim `_cake_pplx_jit.py` inside `try/except
ImportError`, reached after import when a library is not prebuilt under
`aot/`. The API logging belongs to the entry points
of `cake_pplx.cake_moe_grouped_gemm_det_train`, so a direct call of the
package's functions emits no log and no warning.

## Tests and benchmark

```bash
pytest tests/experimental/test_cake_moe_grouped_gemm_det_train.py tests/experimental/test_cake_moe_grouped_gemm_det_train_api.py tests/experimental/test_cake_moe_grouped_gemm_det_train_names.py tests/experimental/test_cake_moe_grouped_gemm_det_train_standalone.py tests/experimental/test_cake_moe_grouped_gemm_det_train_determinism.py tests/experimental/test_cake_moe_grouped_gemm_det_train_acc.py tests/experimental/test_cake_moe_grouped_gemm_det_train_device_slice.py tests/experimental/test_cake_moe_grouped_gemm_det_train_wide_rows.py tests/experimental/test_cake_moe_grouped_gemm_det_train_row_rules.py tests/experimental/test_cake_moe_grouped_gemm_det_train_split_all.py
python benchmarks/bench_cake_moe_grouped_gemm_det_train.py --help
```

`test_cake_moe_grouped_gemm_det_train.py` (the backend suite, which imports the package
through `tests.cake.test_helpers.cake_package`) judges every output against the
naive BF16 tier (above; including an empty group, a one-row group, padded outputs,
determinism and the fp32 output) and skips when no supported device or no
registered program is present. `test_cake_moe_grouped_gemm_det_train_api.py` covers the
entry points of `cake_pplx.cake_moe_grouped_gemm_det_train` (stable APIs with the
package functions' signatures and docstrings, no warning, the support query, the
deferred import), the `backend="cake"` route of `grouped_mm_bf16` and the mode
rules above (the `TypeError` of a `deterministic` argument, no change under
torch's deterministic mode). `test_cake_moe_grouped_gemm_det_train_names.py`
(CPU) checks the names: every public name carries `det`, no callable takes a
`deterministic` argument, and every removed path and name fails at import.
`test_cake_moe_grouped_gemm_det_train_standalone.py` copies the package under another
name into a CPU subprocess and checks that it imports and raises its host-side
errors without any warning, and that its only guarded import is the JIT-shim
fallback in `cake_build.py`.
`test_cake_moe_grouped_gemm_det_train_determinism.py` repeats every route (forward,
data gradient, weight gradient in bf16 and fp32 at both k tiles with the tail
reduce, the probed split of the data gradient) on fixed inputs and zeroed
accumulators and requires bitwise-identical outputs, also across fresh
processes.
`test_cake_moe_grouped_gemm_det_train_acc.py` covers the weight-gradient accumulation:
on the CPU the shipped accumulate builds (registry, README feature matrix,
`build.json`, the loader's `min_cuda` rule), the plans (equal to the
overwrite's, bound to `out` on the fused route and to the scratch on the
composed one), every reason of the route choice, the checks on both routes,
the launch's add or version bump, the facade's handoff and the autograd flag's
Megatron contract with CPU stand-ins for the preparations; on a GPU every
weight-gradient form with and without a split tail, fp32 and bf16, bitwise
against `out0.add_(dW)` and run to run, the fused route bitwise against the
composed one (split tails, the planned walk with empty groups last, the wave
halves, the k256 tail, `-0.0`, 32 groups), each judged against the naive BF16
tier, CUDA graph replays, streams, layouts, and the autograd flag with the
generated programs.
`test_cake_moe_grouped_gemm_det_train_device_slice.py` covers the device
slices (above): on the CPU the lead routes against their routes, the lead
builds' CUDA floor, the row table's views and the lead binding over every
architecture; on a GPU each slice against the `[E]` call over the same rows
moved to row 0 (bitwise) and the `[E]` call over the slice's rows alone
(bitwise where it plans the same), every forced stage, edges with the rows
outside poisoned, padded rows, graph replay over device-copied routings, two
streams, accumulation, the autograd entry and the bits of the judged `[E]`
cases.
`test_cake_moe_grouped_gemm_det_train_wide_rows.py` covers the wide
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
`test_cake_moe_grouped_gemm_det_train_row_rules.py` covers the forward and
data-gradient stage rules of the host plan (above): on the CPU the
constants, the edges of each rule, the one-launch bound of `main_wide_ts22`
at a row-padded `out`, a grid of shapes on which each rule changes only its
own calls, the binding of `main_wide_ts22` on the route and its lead twin
(with the `sm_100a` boxes also in row chunks and at a row-padded
`out`), the stage of each forced wide stage at and below its reduction floor, and
the binding of `main` for a call in a short-reduction band (meta tensors, row
chunks included); on a GPU, that `main_wide_ts22` gives the bits of the stage
the call takes without the rule, and that a call in a short-reduction band
gives the bits of the wide stage it takes without the band.
`test_cake_moe_grouped_gemm_det_train_split_all.py` covers the split-all
weight gradient: on the CPU the constants and the routes that serve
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
`test_cake_moe_grouped_gemm_det_train_acceptance.py` repeats every output of
the reproducibility table five times into a zeroed and five times into a
filled output under concurrent copy streams, over changing offsets, and
judges the outputs of the accuracy sample above against the naive BF16 tier. The accumulation is timed by the accumulation rows of
`benchmarks/bench_cake_moe_grouped_gemm_nondet_train.py` (arm `det_mgX`, beside the
deterministic baselines `det_acc` and `det_mgB` and the non-deterministic arms).
The benchmark `benchmarks/bench_cake_moe_grouped_gemm_det_train.py` times the prepared
launches against `torch._grouped_mm` and a per-group cuBLAS loop on the MoE projection rows of the
design (E = 4 ragged distributions, E = 8 / 16 / 32 balanced, fp32 weight
gradients); `--wide-rows` runs the wide-output rows instead (the down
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
- The weight-gradient accumulation is fused for an fp32 or bf16 `out` on the
  half-release forms of the 512-wide k tile only; every other call composes,
  with a scratch of the weight gradient's size (above).
- The alignment rules above; no transposed operand layouts other than the
  documented in-place `W` read of `dgrad`.
- Compute capability 10.0, 10.3 or 10.7 only; other devices raise.
- The autograd entry does not support summing the `x` gradients of several
  device slices of one shared `x` (device slices, above).
