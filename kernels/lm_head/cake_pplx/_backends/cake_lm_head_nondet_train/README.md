# `cake_lm_head_nondet_train`: Cake chunked LM-head + loss training backend, non-deterministic (SM100 / SM103 / SM107)

Experimental backend for the chunked large-vocabulary LM-head projection with a
fused log-sum-exp / cross-entropy / policy-gradient loss and a memory-bounded
backward, in its non-deterministic form (no run-to-run bit-equality promise
for any output).  It is the backend of the public module
`cake_pplx.cake_lm_head_nondet_train`
(`cake_pplx/cake_lm_head_nondet_train.py`); the deterministic counterpart is
`cake_pplx.cake_lm_head_det_train`, with the backend
`cake_pplx._backends.cake_lm_head_det_train` (its README describes
the shared contract, the kernels and the toolchain rules in full).

The public module is a stable API; this backend package is experimental (its
own names carry no compatibility guarantee).  SM100 (B200 / GB200) is the
acceptance architecture; SM103 (B300 / GB300) and
SM107 (R200) are compiled from the same sources (SM107 runs SM103's programs,
built for `sm_107a`, except the support logits gather GEMM, which has its own
`sm_107a` program, with SM103's GEMM tile rule tables except the long chunks'
3-deep dX operand ring and the logits GEMM's long-chunk raster height; its zero-gradient row skip has a 1946-row floor and
SM103's two-slice counted dX).  The feature does not participate in automatic
backend selection, autotuning or trace-apply.  Its libraries are loaded
prebuilt from `aot/` when the package ships them and JIT-built through the
package's JIT shim from `build.json` otherwise (see "Layout of this package").

Timings, memory peaks and device runs quoted without a version come from
version 0.3.11 or earlier, before the `dW` fold of version 0.4.0.  Version
0.4.0 has been tested on B200, GB300 and R200 and on the CPU (see
"Tests").

## Mode rules

The mode is part of the module name: no entry of either package takes a
`deterministic` keyword, and passing one is Python's own `TypeError`.

| | deterministic | non-deterministic (this package) |
| --- | --- | --- |
| public module | `cake_pplx.cake_lm_head_det_train` | `cake_pplx.cake_lm_head_nondet_train` |
| backend package | `cake_pplx._backends.cake_lm_head_det_train` | `cake_pplx._backends.cake_lm_head_nondet_train` |
| public call | `cake_lm_head_det_train_*(...)` | `cake_lm_head_nondet_train_*(...)` |
| `loss`, `logp`, `lse` | fixed order, bitwise run to run | fixed order (the same programs), no run-to-run bit promise; a one-pass cross-entropy call (`set_one_pass_rows`, by default a one- or two-row loss call) sums `lse` and the loss in its own fixed order, not the deterministic package's bits (a two-row call that forms `dX` adds its two rows' losses, each from a one-row merge, with one FP32 add, `set_one_pass_split_rows`; a checkpointed two-row step under the placement `"auto"` returns the loss and `logp` of its checkpointed forward, which runs the two-row merge); a one-row log-probability call (`set_logprob_one_pass`) runs the same one-pass programs, so its `logp` and `lse` are not the chunked path's bits either |
| zero-weight policy rows (`loss_weights == 0`) | left out of the gradient path when the memory rule (`zero_weight_plan`) allows the split, else kept in the chunk loop; the default `"exact"` loss mode keeps the loss bits of the call without the split | left out of the gradient path; no loss term for a zero-weight row, so `loss` bits may differ from the deterministic package's, and `dW` bits too where the deterministic package's memory rule keeps the rows (see "Zero-weight policy rows") |
| log-probability backward of 2 to 4 chunks (see the exception below) | the chunk loop | vocabulary-major by default: no FP32 `[V, H]` weight-gradient accumulator, `dX` / `dW` summed in one fixed order, no run-to-run bit promise (see "Vocabulary-major log-probability backward") |
| log-probability rows with `dlogp == 0` | ordered last; the dz arm and the weight-gradient GEMMs skip their work (the dX GEMM computes every row), from 1946 valid rows on sm_100a, 3891 on sm_103a and 4097 elsewhere (sm_107a included); not in the opt-in forms (`memory_mode="budget"`, `num_valid_rows`) or a default call's automatic budget form | ordered last; the backward's GEMMs skip their work, from 1946 valid rows on sm_107a (the other floors are the deterministic package's), also in a default call that the deterministic package runs in a budget form, so `dW` bits may differ from the deterministic package's (see "Zero-gradient rows of the log-probability backward") |
| `dW` | chunk order, bitwise run to run | chunk order (the same programs); no run-to-run promise; the vocabulary-major log-probability backward forms each block in one GEMM (see "Vocabulary-major log-probability backward"); a one-pass cross-entropy call and a one-row log-probability call of `set_logprob_one_pass` write `dW` once from their kept logits, not the deterministic package's bits |
| `dX` of a K-sliced chunk | slice 0 stored, slices `>= 1` in FP32 slabs added in slab order | every slice in an FP32 slab; one slab-sum launch per chunk stores the slices' sum, in slice order, into the FP32 accumulator rows (one fixed order, no run-to-run bit promise); its bits may differ from the deterministic package's; a one-slice chunk stores its rows as the deterministic package does; the slab sum then folds the rows' FP32 label residuals (the fold alone after one slice, unless the dX cast folds them) |
| precision boundaries | BF16 logits and `dlogits`, FP32 loss arithmetic, FP32 `dX` / `dW` accumulation, one final cast each; the `dX` of the loss and log-probability entries also folds each row's FP32 label residual (what the BF16 `dz` store dropped from the label column's FP32 gradient), so `dX`, `ForwardResult.dx_acc` and the `dx_cast=False` accumulator round differently from version 0.2.1 (the change of version 0.3.0); since version 0.4.0 `dW` folds the same residuals before its single cast, so it can round differently from version 0.3.11 (the arithmetic of `loss`, `logp`, `lse` and `dX` is unchanged); the candidate-support entries fold nothing | the same |
| under `torch.use_deterministic_algorithms(True)` | runs, never alerts | raises PyTorch's alert before a K-sliced dX launch (below); with `warn_only=True` it warns and runs this package; nothing falls back to the deterministic package |

## Public entry points (`cake_pplx/cake_lm_head_nondet_train.py`)

```python
from cake_pplx.cake_lm_head_nondet_train import (
    cake_lm_head_nondet_train_logprob,
    cake_lm_head_nondet_train_loss,
)

loss = cake_lm_head_nondet_train_loss(X, W, labels, objective="ce", loss_div=loss_div)
loss, logp = cake_lm_head_nondet_train_loss(X, W, labels, objective="policy", infer_logp=infer_logp,
                                            loss_weights=loss_weights, return_logp=True)
logp = cake_lm_head_nondet_train_logprob(X, W, labels, chunk_size=4096)
logp = cake_lm_head_nondet_train_logprob(X, W, labels, temperature=0.7)  # scalar temperature
logp = cake_lm_head_nondet_train_logprob(X, W, labels, temperature=tau)  # FP32 [T] on X's device
```

The module's entries are `cake_lm_head_nondet_train_loss`,
`cake_lm_head_nondet_train_logprob`, `cake_lm_head_nondet_train_preload`,
`cake_lm_head_nondet_train_support_logprob` and
`cake_lm_head_nondet_train_support_kl`.  They keep the argument checks and the
`CAKE_PPLX_LM_HEAD_LOSS_*` fallbacks of the switches
(`cake_pplx._cake_lm_head_train_knobs`, shared with the deterministic
module).  The module imports this package lazily, at its first call, and
imports no deterministic module.  The deterministic entries are
`cake_pplx.cake_lm_head_det_train.cake_lm_head_det_train_*`.

This module keeps BF16 policy logits and a fixed cap of 2. Only the
deterministic loss supports score centering, `ratio_cap` and `fp32_logits`.

For the shared options, the arguments, outputs, memory rule, switches, ignored-row semantics,
compaction, the policy objective and its clip, the opt-in forms
(`memory_mode`, `num_valid_rows`, `check_num_valid_rows`), the log-probability
entry's `temperature` / `check_temperature` and the returned dtypes are those
of the deterministic entries (`cake_lm_head_det_train_loss` /
`cake_lm_head_det_train_logprob`), except the short-tail fold of the chunk
plan below and the `dW` fold's kept labels and memory-report keys (see "FP32
label residual of `dW`").  Statements there that two forms of a call give
"bitwise the same" output compare the same operations in one run; this
package makes no run-to-run bit-equality promise for any output, and its
K-sliced dX reduction may round differently from the deterministic package's.

### Short-tail fold of the chunk plan

A call of fewer than three chunks of `T` (`ceil(T / chunk_size) < 3`) whose
chunk loop (the valid rows when compacted) would end in a chunk of fewer
than `chunk_size / 2` rows runs that tail inside the chunk before it: one
chunk of all its loop rows, fewer than `1.5 * chunk_size` (and at most
65535).  The tail's own logits GEMM, row kernels, dX GEMM and
weight-gradient GEMM -- each a short `M` or `K` that reads all of `W` or of
the `[V, H]` weight gradient -- disappear, and the folded call has no FP32
`[V, H]` weight-gradient accumulator (`4 V H` bytes less with the fused
cast).  The chunk buffers then hold the folded chunk: the memory rule's
vocabulary-buffer bound is `1.5 * chunk_size` rows for these calls
(`memory_report` reports `vocab_rows_max`).  `loss` and `dW` sum the tail's
rows in the folded chunk, so their bits differ from the deterministic
package's (and from this package's earlier versions) on these calls; both
are judged against the naive tier (see "Tests").  A
log-probability backward of 2 chunks with a short tail runs the
vocabulary-major backward by default (see "Vocabulary-major log-probability
backward"), so its backward folds only where that form does not run (the
exceptions listed there); its forward folds either way.  The
zero-gradient row skip of a chunk-loop log-probability backward
folds too: its live-row count follows the folded chunk.  The kept logits
(`memory_mode="keep_logits"`) fold by the same rule, so they keep the
default path's chunks (`cake_backend.loop_chunks` is the one rule): `logp`
and `lse` are the default path's bits (except a one-row call's), while `dW`
and `dX` can round differently (see "Kept log-probability logits").  Calls of
three chunks or more (the hidden valid-row count's calls) and the opt-in
module's own plans (`memory_mode="budget"`, `num_valid_rows`) keep the
chunks of `chunk_size` rows (`cake_backend.tail_fold_eligible`,
`cake_backend.plan_chunks`); on a call that folds here, their `loss` and
`dW` bits can differ from the default path's; both are judged against the naive tier.

The package's own entries (`cake_backend.forward_loss`,
`forward_logprob`, `backward_logprob`, `forward_logprob_keep`,
`backward_logprob_keep`, `prepare_lm_head_loss`,
`cake_lm_head_nondet_train_loss` / `cake_lm_head_nondet_train_logprob` /
`cake_lm_head_nondet_train_logprob_keep`, the temperature entries
`cake_lm_head_nondet_train_logprob_temperature`, `forward_logprob_temperature`,
`backward_logprob_temperature` and `prepare_lm_head_loss_temperature`, the same
in `cake_backend_opt_in`, and the candidate-support entries
`cake_support.cake_lm_head_nondet_train_support_logprob` /
`cake_lm_head_nondet_train_support_kl`) take no `deterministic` keyword, and the
autograd `Function`s take no `deterministic` position.  `backward_loss` and
`ForwardResult.backward` continue a `forward_loss` call of this package; pass
them only that call's accumulators and operands.

With `torch.use_deterministic_algorithms(True)` an entry raises PyTorch's
alert in PyTorch's wording (`RuntimeError`, or a `UserWarning` under
`warn_only=True`, after which the call runs on in this package) before it
launches the K-sliced dX reduction (`gemm_dx_red*`: a chunk of more than one
dX slice, the counted two-slice chunks of the zero-gradient row skip included;
or the candidate-support backward's dense dX at more than one slice):
`forward_loss` and a loss runner's `forward()` (the loss forward runs the dX
GEMM), `backward_logprob`, `backward_logprob_temperature` and a
log-probability runner's `backward()` (in both modules), and
`backward_logprob_keep`.  The alert is part of this package's contract: the
package makes no run-to-run bit-equality promise (the deterministic package
makes it), although its K-sliced dX reduction sums in one fixed order.  The
alert names the deterministic counterpart of the call's entry,
`cake_pplx.cake_lm_head_det_train.cake_lm_head_det_train_<entry>`;
nothing falls back to it, and the public module never reads torch's flag
itself.  An eager entry checks its plan where the plan is final -- after the
valid-row count, so a call on the hidden valid-row count path has launched
chunk 0's row gather and logits GEMM when a strict alert stops it -- and
before its first dX launch, and a strict alert leaves no partial binding.
Other launches do not alert: a call whose dX chunks all have one
slice (the plain store), the weight-gradient GEMMs, the deferred last-chunk
weight gradient of `backward_loss` and the budget form's recompute, the casts,
the candidate-support backward at one dense dX slice and its sparse passes,
the log-probability forward and a call without trainable inputs.

## Kept log-probability logits (`memory_mode="keep_logits"`)

The log-probability entry's opt-in `memory_mode="keep_logits"` is the
deterministic package's kept logits (`cake_lm_head_det_train_logprob_keep`) under
this package's names: `cake_backend.cake_lm_head_nondet_train_logprob_keep`, the
explicit pair `forward_logprob_keep` / `backward_logprob_keep`
(`KeptForwardResult.logits`, one BF16 `[rows_c, V]` view per chunk),
`kept_memory_report` (`saved_logits_bytes`, `2 * T_v * V`; `forward_logprob_keep`
reports `2 * T * V` for the hidden valid-row count's `[T, V]` buffer) and
`prepare_lm_head_loss(..., logprob_keep=True)` (its runner's `forward` /
`backward` raise `NotImplementedError`); the kept form has its own plan
(`_KeptPlan`), binding and cache keys, and the default entries are unchanged.

* Where a backward can follow (grad mode on, `X` or `W` trainable, `cake`
  backend) the forward runs `gemm_logits` (the whole `z_c`; the label-column
  arm is off) and keeps every chunk's BF16 logits as saved tensors: consecutive
  row slices of one contiguous buffer (`kept_rows_of`), saved alone -- a
  `[T_v, V]` buffer when the valid rows are counted on the host, and under the
  hidden valid-row count a `[T, V]` buffer allocated by its prologue (the count
  is not known yet; chunk 0's logits are its first rows, `T_v` rows hold
  logits).  The first backward runs `row_grad` over them in place, then the dX
  and weight-gradient GEMMs.  A second backward through a retained graph
  recomputes; `backward_logprob_keep` marks the views it consumed (a second
  call on them is a `ValueError`).
* The kept form (`set_kept_logits_form`, process settings read per call):
  `one_pass` (default `True`): the first backward runs `row_grad` and the dX
  GEMM in the forward's chunks with the chunked backward's kernels (a kept
  binding without the weight gradient), then ONE fused-cast weight-gradient
  GEMM over `K = T_v` rows of the contiguous buffer, which already holds every
  chunk's `dz` (a one-chunk kept binding without dX and without `row_grad`,
  `backward_logprob_keep_ordered`): no FP32 `dW` accumulator (`4 * V * H`
  bytes; that binding's gathered rows hold `T_v` rows), and dX is the chunked
  backward's bits wherever its reduction is order-free (at most two dX slices
  per chunk).  In order (the default) the dX GEMMs and their finalize end,
  freeing the FP32 dX accumulator, before the weight-gradient output is
  allocated; the kept backward allocates no row statistics (none of its
  stages reads them).  It applies up to
  `kept_one_pass_rows` rows (`one_pass_rows` when set, else
  `KEPT_ONE_PASS_ROWS` = `KEPT_CHUNK_MAX_ROWS` = 65535), a one-chunk call
  too; above it, or with `one_pass=False`, every chunk accumulates as in the
  default backward.
  `dx_side` (default `False`): `True` runs the dX GEMMs on the per-device side
  stream behind each chunk's `row_grad` and the weight-gradient GEMM on the
  caller's stream behind the last `row_grad`, so the two overlap; the default
  runs them in order on the caller's stream (the same kernels and bits; on
  B200 the two overlapped GEMMs contend and run slower).  `dx_one_pass`
  (default `False`): one `row_grad` and one dX GEMM over `M = T_v` as well
  (its dX K-slice count is the one of `T_v` rows: another dX FP32 order).
  `tail_fold` (default `True`): a last chunk of fewer than `chunk_size / 2`
  rows is folded into the chunk before it by the default plan's rule
  (`loop_chunks`: calls of fewer than three chunks of `T`), so it runs no short
  logits / dX GEMM of its own; `False` keeps the chunks of `chunk_size` rows.
  `hidden_count` (the kept entry's default of its keyword; default `True`: the
  hidden valid-row count wherever it is eligible, calls of three chunks or
  more, `HIDDEN_COUNT_MIN_CHUNKS`, on the shipped chunks; `False`: every call
  counts its valid rows on the host before its first launch).
* Elsewhere -- `torch.no_grad`, `torch.inference_mode`, the first pass of a
  reentrant `torch.utils.checkpoint`, frozen inputs, the reference backend --
  the call is `cake_lm_head_nondet_train_logprob`.  A non-reentrant checkpoint drops the
  kept logits after the checkpointed forward and its recomputation keeps them
  again.
* The kept logits live from the forward to the backward, outside the memory
  rule's chunk bound: `2 * T_v * V` bytes when the valid rows are counted on
  the host, `2 * T * V` under the hidden valid-row count (its `[T, V]`
  buffer).  `memory_mode="keep_logits"` takes no
  `num_valid_rows` and is a `ValueError` on the loss entry and, at the opt-in
  level, on the reference backend.
* `logp` and `lse` are the default path's bits (not of a one-row call that
  the default entry's one-pass route takes, `set_logprob_one_pass`).  `dW` is one FP32 sum per
  element in the GEMMs' fixed order: the one-pass backward sums all `T_v` rows
  in one GEMM, so its bits differ from the default path's chunk sums; every
  form is judged against the naive tier.
  `one_pass=False` (with `tail_fold` on: the default path's chunks) gives the
  default chunk loop's `dW` bits.  `dX`
  is formed from the same `dz` and the same products in the forward's chunks
  (the default path's chunks with `tail_fold` on); a chunk of more than
  one dX slice sums them in slice order (the slab sum below), as the default
  path does.  The kept backward never runs the vocabulary-major backward, so its
  `dW` and `dX` can round differently from a default backward that takes it
  (see "Vocabulary-major log-probability backward") or that runs its
  zero-gradient row skip; both are judged against the naive tier.
* The public `cake_lm_head_nondet_train_logprob` passes
  `memory_mode="keep_logits"` unchanged to `cake_backend_opt_in`, with a
  `hidden_count` left at `None` passed as `None` (the kept form decides;
  `False` when `CAKE_PPLX_LM_HEAD_LOSS_HIDDEN_COUNT` is `"0"`), not
  resolved to the variable's default `True`, so `set_kept_logits_form`
  reaches public calls.

## Temperature of the log-probability entry (`temperature=`)

`cake_lm_head_nondet_train_logprob(..., temperature=..., check_temperature=...)` is the
deterministic entry's temperature (`cake_lm_head_det_train_logprob`) under this
package's names: the same contract (`None`, `1.0` or any scalar whose FP32
value is 1.0 runs the path without a temperature; a positive Python number or a
float32 `[T]` tensor on `X`'s device, not differentiable; `logp_t = q_y -
logsumexp_v(q_v)` with `q = RN(f32(z) / tau_t)`, the upstream `dlogp_t` divided
once per row, `dX` / `dW` reached only through `dz`; a bad value stops the
stream with a device-side assertion, `check_temperature=True` raises
`ValueError`), the same kernel forms under this package's prefix
(`gemm_logits_lbl_tau`, `gemm_logits_dz_tau`, `gemm_logits_dz_dcnt_tau`,
`gemm_logits_mcnt_tau`, `row_finalize_tau`) and the same separate
entry points in both backend modules
(`cake_lm_head_nondet_train_logprob_temperature`, `forward_logprob_temperature`,
`backward_logprob_temperature`, `prepare_lm_head_loss_temperature`,
`memory_report_temperature`; the public entry calls them only for a
`temperature` other than `None`, so a call without one runs the entries
without a temperature parameter).

* `logp` and `lse` come from the deterministic entry's programs in its order
  for the same call, and so does `dW` when no valid row has a zero `dlogp`, except a call whose short
  tail folds (above) and a call the vocabulary-major backward runs (2 to 4
  chunks by its rule, below: each `dW` block is one GEMM over every row,
  another grouping that is judged against the same naive tier).  `dX` is formed from
  the same `dz` and the same products; a chunk of more than one dX slice sums
  them in slice order (the slab sum below).
* The zero-gradient row skip (below) runs with a temperature too: the
  temperature rows follow the skip's row order (a per-token temperature is
  gathered from the caller's `[T]` tensor, which the autograd entry keeps for
  the backward), the `dz` recompute runs the counted temperature form
  `gemm_logits_dz_dcnt_tau` (no work on the rows past the chunk's count; the
  same `dz` bits as `gemm_logits_dz_tau` on the rows before it) and the
  K-sliced dX reductions and the weight-gradient GEMMs run their `_dcnt`
  forms.  A record without the counted temperature form, or
  `set_zero_dlogp_temperature_dz_counted(False)`, runs `gemm_logits_dz_tau`
  over every row of the chunk instead (a zero `dlogp` gives `dz = 0`).  With
  zero-gradient rows `dW` sums the live rows in the new row order (bits may
  differ from a call without the skip; both are judged against the naive tier).
* `memory_mode="budget"` and `num_valid_rows` take a temperature;
  `memory_mode="keep_logits"` takes none (`ValueError`), and
  `cake_lm_head_nondet_train_loss` has no `temperature` keyword.
* `cake_lm_head_nondet_train_preload(temperature=True)` also loads
  the temperature forms; without it a process that never passes a temperature
  loads (or JIT-builds) no temperature library.

## Candidate-support entry points (`cake_support.py`)

`cake_lm_head_nondet_train_support_logprob` /
`cake_lm_head_nondet_train_support_kl` have the deterministic entries'
contract (`cake_lm_head_det_train_support_logprob` / `_kl`).  One autograd
`Function`, `CakeLMHeadNondetSupportFunction`, serves both.  As part of this
package they make no run-to-run bit-equality promise, and their backward
raises the alert above only when its dense dX runs a block of
more than one K slice (a cell below; never on `sm_103a` or `sm_107a`).  Their
programs are the deterministic
package's (every sum has one owner and one order) with three changes on the
support path:

* Dense dX (the rows whose mean support size reaches the dense threshold):
  each vocabulary block's dX GEMM adds its FP32 product into the token chunk's
  FP32 sum from its epilogue (`gemm_dx_red`, the loss path's reduction form)
  instead of writing an FP32 product block that a separate pass adds; the
  `[chunk, H]` FP32 product block (100 MB at 4096 x 6144) and the add pass are
  gone.  At one K slice per block the chunk's first block stores and the later
  blocks add in block order: dX is summed in the deterministic entries'
  order at the same vocabulary block.  The default block of this package
  (`DENSE_VOCAB_BLOCK_TARGET`, about 51712 columns: three blocks at V 154880)
  is wider than the deterministic package's (about 16384, ten blocks there),
  so above about 16384 columns the default dX groups its blocks differently
  and its bits differ from the deterministic entries'.
  `cake_support.support_dx_form` runs more slices only inside a cell of
  `SUPPORT_DX_SLICE_CELLS` (B200 shape classes, in the table below).
  There each block's slices are stored into a slab and the slab sum adds them
  in slice order (round to nearest, subnormals kept): it stores the sum for
  the chunk's first block and adds it once for a later block: one fixed
  order, with no run-to-run bit promise.  Every other shape, SM count and
  architecture runs one slice.  The split tail (the last wave's work items
  run as half items) runs on the architectures with split forms (`sm_100a`,
  `sm_103a`, `sm_107a`) and keeps the bits.
* Sparse dW zero fill (global mode): the BF16 `dW [V, H]` is zeroed as FP32
  words (a 4-byte fill): the same bits.
* Dense backward loop order: with more than one token chunk the dense
  backward runs vocabulary block outer and token chunk inner when its FP32
  sums take fewer bytes that way (`cake_support._dense_order`): the FP32 dX
  sum of all `T` rows and one block's FP32 dW sum `[vb, H]` instead of one
  chunk's dX sum and the whole `[V, H]` dW sum (3.6 GB at V 154880, H 6144).
  Every chunk still adds its blocks in ascending order and every block its
  chunks: the same launches and the same bits.

Cells of the dense dX rule (B200, 148 SMs, `sm_100a`; `S`: K slices per
vocabulary block, `F`: split-tail items; measured at blocks of 13824 to 15616
columns, so at V 152064 / 154880 the default blocks of about 50000 columns
are outside every cell and run one slice):

| H | token chunk rows | vocabulary block K steps | S (F) |
|---|---|---|---|
| 2048 | 2817 to 3072 | 224 to 244 | 3 (0) |
| 3072 | 1793 to 2048 | 224 to 244 | 3 (0) |
| 4096 | 257 to 512 | 224 to 244 | 2 (32) |
| 5120 | 3841 to 4096 | 216 to 240 | 2 (24) |
| 6144 | 769 to 1024 | 224 to 244 | 3 (0) |

By architecture: `sm_100a` (B200) is tested on the device.  On
`sm_103a` (GB300) the rule has no cell, so the dense dX runs one slice
everywhere (one store and block-order adds); the support tests, forced two to four
slices included, passed on GB300 with version 0.1.0.  On `sm_107a` (R200)
the rule has no cell either: the dense dX runs one slice everywhere, with
the split tail as on `sm_103a`.

A historical measurement, made before the tests judged the naive tier (no
test checks these numbers): accuracy on B200, worst of 20 runs against the
FP64 oracle, measured at the deterministic package's vocabulary blocks (now a forced `vocab_block`; this
package's default blocks at these vocabularies run one slice): the production
row at H 5120 (T 16231, V 152064, chunks of 4096 and 3943 rows, `vocab_block`
15360: blocks of 240 and 216 K steps, two slices on every block) has dX
relative L2 2.517e-3 in
all 20 runs, as the deterministic entry (2.517e-3) and the masked PyTorch
baseline (2.517e-3); 1.6e-4 of its elements differ from the deterministic dX
(largest difference 1.9e-6), 94 % of those by one BF16 ulp and 2.7 % by two,
and the 20 runs gave one distinct result.  The three-slice cell at H 2048
(3072 rows, V 29952 at `vocab_block` 15616: blocks of 244 and 224 K steps,
three slices by the rule at that block)
has worst dX relative L2 2.477e-3 over 20 runs, as the deterministic entry
and the baseline; at most 1.8e-5 of its elements differ from the
deterministic dX (largest difference 3.8e-6).  Forced two to four slices at
H 1536 (three column items, vocabulary blocks of 8, 8 and 4 K steps, T 1300
and 4097) match the deterministic entry's error to four digits (2.552e-3 and
2.366e-3).  Every element is within one BF16 ulp of the
deterministic dX plus an FP32 floor of 2^-14 of its row's largest element:
the elements more than one ulp apart (in five runs each, at most 24 ulp at
H 1536, 16 ulp at H 2048 and 128 ulp at the H 5120 cell of the rule, none of
them changing sign; 456 elements of the H 5120 production row in every run,
three of them changing sign) are all below 3.2e-5 of their row's largest
element, where the floor sets the allowance.  Rows with no nonzero product
(an ignored label, a single candidate) are exactly 0, as in the deterministic
dX.

The other support stages keep the deterministic arithmetic: the sparse dW
keeps its ordered part sum (the long segments' parts are summed in part
order); the sparse dX has one owner per element; the dense dW accumulates in
chunk order (as the loss path's `gemm_dw_acc`); the row stages are per-row
warps.

## Switches and environment variables

The switches and the `CAKE_PPLX_LM_HEAD_LOSS_*` variables are those of
the deterministic package (its README's table): every switch is a keyword of
the entries it affects, `None` selecting the documented default, and no
switch reads an environment variable (the build loader reads only its build
variables, as in the deterministic package).
`cake_pplx.cake_lm_head_nondet_train` resolves the variables through `cake_pplx._cake_lm_head_train_knobs` (the
parser the deterministic module uses too) and configures this package's two
binding caches (`cake_backend.BINDING_CACHE`,
`cake_backend_opt_in.BINDING_CACHE`) with the binding-cache settings it read
at its import, on its first call.  This package adds no variable.

Process-wide settings of this package, set in code only (each setter returns
the previous value; an entry call reads them once):

| setter | default | effect |
| --- | --- | --- |
| `cake_backend.set_dx_slice_policy` | `"det"` | the dX slice rule (see "Kernel structure of one token chunk"); part of every binding key |
| `cake_backend.set_dx_red_min_rows` | `0` | a chunk of fewer rows keeps one K slice (the plain store); part of every binding key |
| `cake_backend.set_zero_weight_min_rows` | `4096` | a call of fewer rows `T` keeps its zero-weight rows in the chunk loop (see "Zero-weight policy rows") |
| `cake_backend.set_zero_dlogp_min_rows` | per architecture: `1946` on sm_100a and sm_107a, `3891` on sm_103a, `4097` elsewhere | a log-probability backward of fewer valid rows runs without the zero-gradient row skip; an integer or `None` (the skip off) applies to every architecture; with no override set the setter returns `ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT`, which passed back restores the per-architecture default (see "Zero-gradient rows of the log-probability backward"); part of the backward binding key |
| `cake_backend.set_zero_dlogp_temperature_dz_counted` | `True` | under the zero-gradient row skip a call with a temperature runs the counted temperature form of the dz arm (`gemm_logits_dz_dcnt_tau`); `False` runs the uncounted one over every row (the same outputs); part of the backward binding key |
| `cake_backend.set_gradient_placement` | `"auto"` | where the loss entries (`cake_lm_head_nondet_train_loss` of both modules, every form) run the dX / dW GEMMs. `"auto"`: a call no backward can follow (grad mode off, or neither `X` nor `W` trainable) computes the loss (and `logp`) only; inside a non-reentrant `torch.utils.checkpoint` (its own saved-tensor hooks innermost) the checkpointed forward computes the loss only and saves its inputs, and the recomputation in the backward runs the fused forward and hands the gradient accumulators to the checkpointed call's backward, so a checkpointed step forms them once and keeps no FP32 accumulator from the forward to the backward (paired per checkpoint frame and graph by call order and checked against the inputs' metadata and the call's options; without a handed result the backward runs the fused forward itself, with a `RuntimeWarning`); other hooks innermost (CPU offload), torch's deterministic algorithms, or a torch whose checkpoint lacks those hooks keep the fused forward. Under selective activation checkpointing (`context_fn` of `create_selective_checkpoint_contexts`, whose recomputation replays the checkpointed forward's operators by position) every entry of this package -- the loss, log-probability (default, budget, kept logits, with a temperature) and candidate-support entries -- runs its forward with all active torch dispatch modes popped, the checkpoint's and any user mode on the stack (a `FlopCounterMode` does not see the entry's operators; a tracing mode such as `FakeTensorMode` or a `torch.compile` trace gets real launches on fake inputs and fails loudly), and behaves as in a plain non-reentrant checkpoint; the per-device constant cells and the calling thread's count cells and `arange` constant are formed outside active dispatch modes. `"forward"`: every call with a trainable input forms the gradients in its forward (the previous behavior). The same kernels on the same operands either way (one fixed order; no run-to-run bit promise; the K-sliced dX reduction sums its slices in slice order either way), except a one-pass call of `set_one_pass_split_rows` (by default two rows): under `"auto"` its checkpointed forward runs the forward without `dX` and the two-row merge, so the step returns that merge's loss and `logp` with the per-row recomputation's `dX` and `dW` (the loss and `logp` can differ from the plain step's in the last bits; all are judged against the naive tier). `cake_lm_head_nondet_train_logprob` (with or without a temperature; not its budget or kept-logits forms, including a call of at most 256 rows without a temperature that `set_small_t_keep` sends to the kept-logits Function, whose checkpointed forward and recomputation each run the logits GEMM; and not a one-row call of `set_logprob_one_pass`, whose checkpointed forward runs the one-pass forward with the head-row sums and keeps its kept state -- the row's BF16 logits, row results, label and FP32 `dX` accumulator, about 0.33 MB at `V` 154880 -- in the checkpoint frame until the backward, so the recomputation launches nothing and the backward runs `one_pass_dw` once) forms no gradient in its forward; under `"auto"` inside a non-reentrant `torch.utils.checkpoint` its checkpointed forward keeps the call's row results (`logp`, the FP32 `lse`, the valid-row index and the compact temperature: O(T) bytes until the backward), and the recomputation in the backward returns a copy of that `logp` and saves those results instead of running the logits GEMMs again, so a checkpointed step runs them once, as an uncheckpointed one (paired per checkpoint frame and graph by call order; taken only for the same input tensors, unchanged since -- version counters -- and the same options, else the recomputation runs the forward). The backward reads those saved row results. |
| `cake_backend.set_kept_logits_form` | `tail_fold=True, one_pass=True, one_pass_rows=0, dx_one_pass=False, dx_side=False, hidden_count=True` | the kept-logits form of `memory_mode="keep_logits"` (see "Kept log-probability logits"): the short-tail fold, the first backward's one weight-gradient GEMM over the contiguous kept buffer up to `one_pass_rows` rows (`0`: 65535) with dX in the forward's chunks (`dx_side`: on the side stream; `dx_one_pass`: one dX GEMM over every row), and the kept entry's `hidden_count` default (`True`: the hidden count where eligible); `one_pass=False` (with `tail_fold` on) gives the default chunk loop's `dW` bits |
| `cake_backend.set_uncompacted_max_rows` | `256` | a call of the loss, log-probability or temperature entry on CUDA (`backend="cake"`) of `0 < T <= min(rows, chunk_size)` rows that would compact its valid rows (and that the zero-weight split does not serve) runs the uncompacted path on staged rows: no valid-row count, so no host synchronization. The entry copies `X` into one buffer with its ignored rows (`labels < 0`) zeroed (policy `infer_logp` / `loss_weights` likewise) right before the call's first launch, after its plan and binding lookup (a call with a per-token temperature tensor stages when its temperature is resolved, before the plan, because the temperature check reads the staged rows; the staging uses a cached zero cell of the device); the call saves that buffer for its backward, so a non-finite value in an ignored row of `X`, of the policy operands or of the incoming gradient reaches no output (the kernels write `+0` `dz` on ignored rows). A loss call whose `dW` cast is deferred also keeps its loop labels for that cast's fold: the labels the call staged or copied, else a private copy (see "FP32 label residual of `dW`"). A call whose rows are all ignored launches its kernels (zeros out) instead of returning zeros without a launch; an explicit `compact_rows=False`, the kept-logits entry and the low-level `forward_*` / `backward_*` functions keep their own resolution; a call of a one-pass route (`set_one_pass_rows`, `set_logprob_one_pass`) runs unstaged; `0` = off |
| `cake_backend.set_small_t_keep` | `True` | a log-probability call (`cake_lm_head_nondet_train_logprob`) of at most 256 rows where a backward can follow runs the kept-logits Function (a small call on its staged rows): the backward forms `dz` from the BF16 logits kept from the forward (`2 * T * V` bytes, at most 79 MB at `V = 154880`) instead of recomputing them; the same `logp` bits, `dX` the same products, and the same `dW` bits for a call of one chunk (`T <= chunk_size`; with more chunks the kept form's one weight-gradient GEMM over every row groups `dW` differently from the default Function's; both are judged against the naive tier); a one-row call of the one-pass route (`set_logprob_one_pass`) runs neither Function's chunked path; `False` runs the default Function |
| `cake_backend.set_small_pad_rows` | `None`: `16` rows; on sm_107a `256` rows for the log-probability entries (plain and with a temperature; `SMALL_PAD_ROWS_LOGPROB_BY_ARCH`) and for the loss entry's calls of at most 128 rows (`SMALL_PAD_ROWS_LOSS_BY_ARCH`, `SMALL_PAD_LOSS_MAX_ROWS_BY_ARCH`: its forward + backward step runs faster at 256 rows there, its backward alone slower -- its weight-gradient GEMM reads the call's `roundup(T, 16)` staged rows, `set_small_pad_dw_entries`; longer loss calls keep their rows, where the checkpointed step measured slower at 256 rows; its `loss` / `dW` bits may differ from the 16-row call, judged against the naive tier; such a call holds its deferred weight gradient's BF16 `[256, V]` `dz` rows from the forward to the backward, 79 MB at `V` 154880 where a 16-row call holds 5 MB; a call's first forward, a binding-cache miss, allocates no `[V, H]` weight-gradient output for the binding's template) | `rows > 0`: a small call (`set_uncompacted_max_rows`) of `T < rows` rows stages `rows` rows when `rows <= min(uncompacted_max_rows, chunk_size)`: its own, then `rows - T` ignored rows (zero `X` rows, label `-100`, zero weights / reference log-probabilities, temperature 1), and returns the first `T` rows of its per-row outputs (the one-row logits GEMMs run well below the bandwidth of the same programs at 16 rows and more; on R200 a log-probability call and a loss step of 256 rows run below one of 16 to 64 rows); every staged tensor of a call is a view of one allocation, so a repeated call meets its remembered bindings; the valid rows' outputs are unchanged; an int applies to every entry, `0` = off, `None` = the defaults (`small_pad_rows(entry, device, rows)` reads the value in effect) |
| `cake_backend.set_small_pad_dw_entries` | `{"loss", "logprob"}` (`SMALL_PAD_DW_ENTRIES_DEFAULT`) | a padded small call (`set_small_pad_rows`) of an entry in the set (a subset of `SMALL_PAD_DW_NAMES`) of at most 128 rows (`SMALL_PAD_DW_MAX_ROWS`; with the default pads the longer calls are sm_107a log-probability calls of 129 to 240 rows, which keep every staged row) whose `T` rows are staged as more than `K = roundup(T, 16)` rows runs its weight-gradient GEMM over its first `K` staged rows: the loss entry's deferred `gemm_dw_cast_bf16_fold` (`fuse_dw_cast` on; its fold reads the labels and residuals of the same first `K` rows) and the kept log-probability backward's `dW`-only GEMM (`set_small_t_keep`; not its `W`-only, `dx_one_pass` or chunked forms or a retained graph's second backward) -- the same program and grid over fewer rows (R200, measured with version 0.3.11, before the `dW` fold: 211.4-212.2 us at 16 / 32 rows against 250.3-251.2 us at 256); the rows past `K` are padded rows (`+0` `dz`), so `dW` sums the same products (judged against the naive tier); with the default pads only sm_107a stages more rows; the staged `dz` buffer stays alive with the views (no memory change); the default log-probability Function and the temperature entry keep every staged row; empty = off |
| `cake_backend.set_one_pass_rows` | `{1, 2}` | a cross-entropy loss entry call (`cake_lm_head_nondet_train_loss`) of a row count in the set (`1`, `2`), `H = 6144`, one chunk, `backend="cake"`, compacted rows and no explicit `gemm_tuning` runs the one-pass programs before any small-call staging: the forward reads `W` once (the kept BF16 logits, the online softmax statistics and the softmax-weighted head-row sums per CTA), a merge forms `lse`, `logp`, the loss and the FP32 `dX` accumulator, and the backward writes `dW` once from the kept logits (no FP32 `dW` accumulator); `z` is the chunked path's; `lse` and the loss sum in another fixed order, so `loss`, `logp`, `lse`, `dz` and `dW` are not the deterministic package's bits (they are judged against the naive tier); `dX` from the FP32 softmax weights; a two-row call that forms `dX` runs per row (`set_one_pass_split_rows`); empty = off |
| `cake_backend.set_one_pass_split_rows` | `{2}` | a one-pass call (`set_one_pass_rows`) of a row count in the set (row counts above one: `2`) that forms `dX` runs `one_pass_fwd_t1` and the merge once per row instead of `one_pass_fwd_t2` and one merge (GB300: `one_pass_fwd_t2` 764.67 us, `one_pass_fwd_t1` about 292 us): row `t` reads `X` row `t` and writes row `t` of the two-row kept state, the rows reuse one row's partials in stream order, the loss is the rows' losses summed in row order (one FP32 add), and the backward is the two-row `one_pass_dw`; the forward without `dX` (frozen `X`, no grad, a checkpointed forward) keeps `one_pass_fwd_nodx_t2` and the two-row merge; `logp`, `lse` and the `dX` accumulator rows are the one-row call's bits; empty = the two-row forward program (the slow one above, not the chunked path); which calls run one-pass stays `set_one_pass_rows`'s rule: `set_one_pass_rows({1})` runs two-row calls on the chunked path |
| `cake_backend.set_logprob_one_pass` | `True` | a log-probability entry call (`cake_lm_head_nondet_train_logprob`, also through the opt-in module's default and `"fast"` forms and the public facade; not the temperature, kept-logits-with-backward, `memory_mode="budget"` or `num_valid_rows` forms) of one row that the one-pass rule of `set_one_pass_rows` would take as a cross-entropy call (`H = 6144`, one chunk, `backend="cake"`, compacted rows, no explicit `gemm_tuning`, independent of that switch's set) runs the one-pass programs before any small-call staging: `one_pass_fwd_t1` (`one_pass_fwd_nodx_t1` with a frozen `X` or where no backward can follow) and the merge with the divisor `-1` (`d = +1`), then one `one_pass_dw` launch with `dlogp` as the upstream scalar (`+0` on an ignored row, so a non-finite `dlogp`, `X` or head row there reaches no output): `W` is read twice per step instead of three times; the returned `logp` is a fresh tensor; `logp`, `dX` and `dW` are not the chunked path's bits (judged against the naive tier); under `torch.use_deterministic_algorithms(True)` such a call raises no alert (no K-sliced dX); the chunked switches do not apply to it; `False` runs the chunked path |

The side streams, events, pinned count cells and the `arange` constant of the
hidden valid-row count are per thread (`_THREAD_STATE`): a thread's calls
never share them in flight.  A caller that runs each call on a new thread
(such as `torch.nn.DataParallel`) forms that state again on every call (a
stream, events, a pinned cell and one small allocation and kernel);
`cake_lm_head_nondet_train_preload()` forms it for the calling thread
only.

## Zero-weight policy rows

A policy row with a valid label whose `loss_weights` entry is exactly zero
(`+0` or `-0`) contributes exactly zero loss and zero gradient.  Its weight is
known before the forward, like a `-100` label, so this package leaves such a
row out of the gradient path.  The deterministic package does the same when
its memory rule (`zero_weight_plan`) allows the split; else it keeps the rows
in its chunk loop, so its `dW` sums over every valid row and its bits may
differ from this package's (its README, "Zero-weight policy rows of the loss
entry", "The guard").  In this package:

* The chunk loop runs over the gradient rows `G = (labels >= 0) &
  (loss_weights != 0)` only: the row compaction machinery uses this mask (the
  host count path and the hidden valid-row count), and both row counts come
  back in the call's one count readback (no further host synchronization).  A
  NaN weight keeps its row in `G`.
* The zero-weight rows `Z = (labels >= 0) & (loss_weights == 0)` run no
  `row_grad`, dX GEMM or weight-gradient GEMM, and add no loss term.  Their
  `dX` rows are exact zeros.  With `return_logp=True` their `logp` comes from
  a logp-only pass of the log-probability forward kernels (`gemm_logits_lbl`
  + `row_finalize`, chunk-bounded buffers) and goes into the same `[T]`
  output.  Without `return_logp` that pass does not run.
* A call whose valid rows all have zero weight launches no gradient GEMM: the
  loss is 0 and both gradients are zeros.  It holds no FP32 `[V, H]`
  weight-gradient accumulator from the forward to the backward (nor does a
  call without rows, `T == 0`, or with every row ignored): the memory report
  counts the accumulator's one FP32 element, and the backward allocates the
  zero `dW` in its output dtype only, as the FP32 product `0 * g` of the
  upstream scalar `g` cast once (as for a launched call: `-0` for a negative
  `g`, NaN for a non-finite one).
* The work left out depends on the data: it grows with the share of
  zero-weight rows and is nil without them (the split itself adds a few small
  kernels to the count).  The logits GEMM of a zero-weight row runs once
  either way: with `return_logp=True` in the logp-only pass, so the call
  leaves out those rows' `row_grad`, dX GEMM, weight-gradient GEMMs and loss
  terms; without it the call also skips their logits GEMM and `row_finalize`.
* The logp-only pass runs ahead of the chunk loop, except when the hidden
  valid-row count already holds chunk 0's buffers and either the chunk loop
  keeps no buffer until the backward (`W` without a gradient, or
  `fuse_dw_cast=False`) or no chunk loop follows (every valid row has zero
  weight; the order is decided once the count is known): it then runs after
  the loop, or in its place, once those buffers are released, so the two
  passes' chunk buffers do not coexist.  The memory report's
  `zero_weight_logp_phase_bytes` is the pass's phase (with chunk 0's buffers
  when they coexist) and `peak_temporary_bytes` the larger of the loop's and
  the pass's phase.  Neither counts the FP32 `dX_acc` / `dW_acc` accumulators
  (`accumulator_bytes`): in the ahead order the pass ends before they exist,
  so adding the two overstates the call's peak.
* A call of fewer than `cake_backend.zero_weight_min_rows()` rows `T`
  (default 4096, `set_zero_weight_min_rows`) keeps its zero-weight rows in the
  chunk loop, as the deterministic package does below the same default floor
  (the split adds row kernels and a second count to every call that takes it).
* The loss differs from the deterministic package's: this package adds no
  loss term for a zero-weight row (the chunk loop's sum over `G`), while the
  deterministic package's default `"exact"` loss mode keeps the loss bits of
  the call without the split.  So `loss` bits may differ from the
  deterministic package's; both are judged against the naive tier.

| | without the split (a call below the floor) | with the split (this package) |
| --- | --- | --- |
| zero-weight row, finite inputs | full chunk path; its terms are exact zeros | skipped for the gradients; the same mathematics |
| `loss` | FP32 sum over the valid rows | FP32 sum over `G` (the `Z` terms are 0; the grouping differs; the deterministic package's `"exact"` mode keeps the bits of the call without the split instead) |
| `dW` | sum over every valid row of a chunk | sum over the `G` rows (other chunk boundaries; bits may differ, both are judged against the naive tier) |
| `logp` of a zero-weight row | loss-path logits GEMM + `row_finalize` | logp-only pass (`return_logp=True`); 0 in the internal output otherwise |
| non-finite `X` row, logits or `infer_logp` in a zero-weight row | NaN in `dX` / `dW` (`0 * inf`) for a non-finite `X` row or logit; the loss term is `+-0` | does not reach `loss` / `dX` / `dW` (the row is treated like an ignored row for the gradients) |
| `dX` row of a zero-weight row under a non-finite upstream loss gradient | NaN (`bf16(g * 0)`) | exact 0 (as an ignored row's) |

Not applied (the plain path runs, every valid row in the chunk loop): a call
below the row floor above, `compact_rows=False`, `objective="ce"` (no weights), the log-probability entry
(a zero `dlogp` row is known only in the backward; see the next section), the prepared runner
(`prepare_lm_head_loss`, a fixed row set) and a caller-given
`num_valid_rows` (its plan needs no readback, so the split count is not
available).  `memory_mode="budget"` splits the rows too: its chunk loop and
step-peak model run over the gradient rows, its bound still counts every valid
row, and the model adds the logp-only pass as one more phase
(`memory_plan(..., zero_rows=...)`).

## Zero-gradient rows of the log-probability backward

A valid row whose upstream gradient `dlogp` is exactly zero (`+0` or `-0`;
for example a token the caller's loss masks) contributes exact zeros to `dX`
and `dW`.  The log-probability backward knows `dlogp` only when it runs, so
it handles these rows on the device, without a host synchronization:

* The backward orders the forward's valid rows so that the live rows (a
  nonzero `dlogp`, NaN included) come first, each group in ascending order,
  and forms the per-chunk count of live rows in device memory, in one kernel
  launch per call (`zero_dlogp_partition`; the same outputs as its PyTorch
  reference `zero_dlogp_partition_reference`, bit for bit).
* The chunk's dz arm of the logits GEMM, its K-sliced dX reduction, its
  weight-gradient accumulate and its bf16 fused cast run their `_dcnt` forms:
  each reads the chunk's count and skips the work items (or the K steps) past
  it.  The launch shape stays the chunk's full row count, so the call is the
  same set of launches for every `dlogp` and a CUDA graph capture of the
  backward replays for other `dlogp` values.  A chunk with no live row runs
  its launches without their GEMM work.
* The one-slice dX plain store has no counted form, so on the architectures
  of `DX_COUNTED_MIN_SLICES_BY_ARCH` (sm_100a, sm_103a and sm_107a: two slices) the
  call's plan runs every dX chunk the slice rule gives one slice as a
  two-slice K-sliced reduction in its counted form
  (`cake_backend.counted_dx_slices`): the chunk computes no row past its
  count.  The chunks, the other chunks' slices and the other GEMMs' forms do
  not change.  Not raised: an
  explicit dX `k_slices` in `gemm_tuning`, a record that serves one slice, a
  vocabulary of one K step, and a plan whose two-slice forms would have no
  counted form (it keeps the slice rule's counts).
* The fused dX finalize writes exact `+0` rows for the zero-gradient rows (as
  for an ignored row), except when every valid row's `dlogp` is zero: the
  first valid row (the partition's `order[0]`; the first chunk counts at least
  one live row) then still runs one GEMM tile as a live row, and its `dX` row
  is `+0` for finite inputs but can be NaN when that row's `X`, logits or `lse`
  (or `W`) are non-finite (a `-inf` logit with a finite `lse` and `W` still
  gives `+0`).  `dX` of a live row is the same mathematics as without
  the skip.  `dW` sums the same nonzero products over the live rows in the new
  row order (FP32 accumulation; bits may differ, both are judged against the naive tier).
* The skip applies to a compacted backward that reuses the forward's row index
  (the autograd entries), with the dz arm (`logprob_dz`) and, when it forms
  `dX`, the fused dX finalize, on a record that registers the `_dcnt` forms
  and the partition kernel, and of at least
  `cake_backend.zero_dlogp_min_rows(device)` valid rows, the floor of the
  call's CUDA device index: the override of `set_zero_dlogp_min_rows` when
  one is set (an integer, or `None` = never, on every architecture), else the
  architecture's default floor -- `ZERO_DLOGP_MIN_ROWS_BY_ARCH` (the table
  below), and `ZERO_DLOGP_MIN_ROWS_DEFAULT` = 4097 (one row above a default
  4096-row chunk) elsewhere.  With no override set the setter
  returns `ZERO_DLOGP_MIN_ROWS_ARCH_DEFAULT`; passing it back (or a copy or
  an unpickled copy of it) restores the per-architecture default, and
  `zero_dlogp_min_rows()` without a device returns 4097.  The
  call's plan decides: under the skip the last chunk's bf16 fused cast runs
  its counted form -- the counted TMA-epilogue form
  (`gemm_dw_cast_bf16_tma_dcnt`) where the plan without the skip takes the
  TMA-epilogue cast (`dw_cast_tma_rule`: two or more chunks and a last chunk
  of 1 .. 1792 rows), else the counted per-thread form; the same `dW` bits
  either way -- and a plan with a form that has no counted one (an explicitly
  pinned swapped dX tile or weight-gradient TMA epilogue) runs the backward
  without the skip: no partition launch, rows in the forward's order.
* The bf16 `dW` cast moves to the last chunk with a live row (`_lc` forms,
  sm_100a, sm_103a and sm_107a records; a backward of two chunks or more):
  the live rows of a call are a prefix of its chunks, so every chunk's
  weight-gradient accumulate but the last reads the next chunk's count too
  (`gemm_dw_acc_lc_dcnt`, `gemm_dw_acc_gn_lc_dcnt`).  With a live next chunk it
  adds its tile into the FP32 sum as before; else it writes
  `bf16(g * (sum + tile))` (`bf16(g * tile)` on the first chunk) into `dW` and
  leaves the sum, and the deferred cast of the last chunk
  (`gemm_dw_cast_bf16_lc_dcnt`, `gemm_dw_cast_bf16_tma_lc_dcnt`) writes nothing
  when that chunk has no live row.  One program writes `dW`, and a backward
  whose trailing chunks hold no live row runs no cast-only pass.  The plan
  takes the forms whole or not at all (a record without one of them: the
  counted forms above).  Only the eager skip path runs them: a runner of
  `prepare_lm_head_loss(dcnt=...)` keeps the counted forms above, so its
  `dw_acc` keeps holding the sum of the chunks before the last.
  Since version 0.4.0 each program named above that writes `dW` runs as
  its `_fold` form (`_fold` after `_tma` and `_lc`, before `_dcnt`): the
  counted casts `gemm_dw_cast_bf16_fold_dcnt` and
  `gemm_dw_cast_bf16_tma_fold_dcnt`, and, on the eager skip path, the
  last-live-chunk forms `gemm_dw_acc_lc_fold_dcnt`,
  `gemm_dw_acc_gn_lc_fold_dcnt`, `gemm_dw_cast_bf16_lc_fold_dcnt` and
  `gemm_dw_cast_bf16_tma_lc_fold_dcnt`.  Each folds the FP32 label
  residuals before the scale where it writes `dW` (see "FP32 label
  residual of `dW`").

Non-finite values: a NaN `dlogp` keeps its row live (NaN in its `dX` row and
in `dW`, as without the skip).  A non-finite `X` row of a zero-gradient row
makes `dW` NaN without the skip (`0 * inf`); with the skip it still does when
the row falls within the 63 rows after a chunk's live rows (the weight-gradient
GEMM's last 64-row K step), or is the first valid row that runs as a live row
when every `dlogp` is zero (above), and not elsewhere.  With the skip its `dX`
row is exact `+0` (except the first valid row when every `dlogp` is zero,
above); without the skip a zero-gradient row's `dX` row can be NaN (`0 * NaN`).

Default floors (`ZERO_DLOGP_MIN_ROWS_BY_ARCH`, valid rows of one call):

| architecture | floor | chosen from |
| --- | --- | --- |
| sm_100a (B200) | 1946 (T = 2048 with 5 % ignored rows) | timing on B200 at 1946 and 3891 valid rows |
| sm_103a (GB300) | 3891 (T = 4096 with 5 % ignored rows) | timing on GB300 at 1946 and 3891 valid rows |
| sm_107a (R200) | 1946 (T = 2048 with 5 % ignored rows) | timing on the 212-SM and 216-SM R200 boards at 1100, 1946 and 3891 valid rows, with the two-slice counted dX |
| any other | 4097 (`ZERO_DLOGP_MIN_ROWS_DEFAULT`) | not timed below one default chunk |

The per-architecture floors put one-chunk backwards from the floor (1946 valid
rows on sm_100a and sm_107a, 3891 on sm_103a) to 4096 valid rows on the skip, which the
generic 4097 floor keeps off it.  On those calls: the `dW` bits can differ
from the call without the skip (the new row order; both are judged against the naive
tier); a
non-finite `X` row of a zero-gradient row makes `dW` NaN only within the
63-row window above, as for the skip at 4097 rows and more; and the call holds
the partition's int32 outputs (12 bytes per valid row plus 4 per row of T,
about 31 KB at T = 2048 with 1946 valid rows) for the whole backward, so its peak
memory is that much higher than without the skip.
`set_zero_dlogp_min_rows(4097)` keeps every architecture at the generic floor.
The deterministic package skips the same rows with the same floors on sm_100a
and sm_103a and from 4097 valid rows on sm_107a, but not in its opt-in forms
(`memory_mode="budget"`, `num_valid_rows`) or in a default call whose
automatic form is a budget form (this package has no automatic form).  So a
backward can run the skip here and not there: on sm_107a at 1946 to 4096
valid rows, and on any architecture for a default call that the
deterministic package runs in a budget form.  Its `dW` bits may then differ
from the deterministic package's (both are judged against the naive tier).

Not applied: `compact_rows=False`, a backward that recounts its valid rows,
the kept-logits entry, the chunk-loop forms of `memory_mode="budget"`
(`"fused"`, `"unfused"`, `"partial"`, `"recompute"`), the prepared runner and
the reference backend.  A budget call whose plan picks `"vocab_major"` runs
the vocabulary-major backward with the skip (below; its plan counts the
partition's row vectors).  A call with a temperature takes the skip with its own
plan (above): the counted temperature form of the dz arm and the counted dX /
dW GEMMs.  A one-slice dX chunk (the plain store: pinned with `gemm_tuning`,
or one of the cases not raised above) computes every row of the chunk.

## Vocabulary-major log-probability backward

The chunk loop of the log-probability backward accumulates `dW` over the
chunks in an FP32 `[V, H]` buffer (four bytes per weight element, live for the
whole backward).  A call of 2 to 4 chunks (`chunk < rows <= 4 * chunk`,
except 2 chunks whose second chunk holds at least half a chunk) of
the log-probability entry (`cake_lm_head_nondet_train_logprob` and its
`temperature=` form) runs the backward vocabulary-major instead (an internal
rule, no switch), which keeps no such buffer:

* The vocabulary is cut into blocks of
  `block` vocabulary rows: the largest multiple of the GEMM tiles' row step
  whose `dz` block over the call's `rows` rows holds at most one chunk's
  logits (`rows * block <= chunk * V` elements, the chunk loop's workspace),
  balanced over the block count.
* Per block `[v0, v1)`, in block order: the dz arm of the logits GEMM
  recomputes `dz[rows, v1 - v0]` from the forward's `lse` (the labels shifted
  into the block); one weight-gradient GEMM over `K = rows` writes the block's
  BF16 `dW` rows (FP32 accumulation inside the GEMM, one cast: since version
  0.4.0 the `_fold` form of the bf16 fused cast's one-chunk form, which
  folds the label residuals of the rows whose label lies in the block) on
  the dW side stream; the dX GEMM adds
  `dz @ W[v0:v1]` into the FP32 `dX` accumulator (the first block stores,
  each later block adds with one K slice: one writer per element).  The two
  gradient GEMMs of a block join before the next block's recompute.  The dX
  GEMM takes the chunk rule's tile, ring and split for the call's rows; on
  sm_100a, whose long-chunk ring has no split-tail form, a launch that would
  run that ring with a short last wave runs the table ring with the split.
* The label residuals start at 0 and each block's dz arm stores those of the
  rows whose label lies in the block (the shifted label of every other block
  lies outside it).  After the last block's add they fold into `dX`, with
  the unshifted labels and the full head: the same fold as the chunk
  loop's.  A compacted call under the fused `dX` finalize (the default) folds
  every row in the scatter cast that writes `dX`
  (`scale_cast_scatter_fold_bf16`), so it holds the compact labels and the
  residuals (`12 * rows` bytes) until that cast; any other call that forms
  `dX` (uncompacted, or `dx_finalize=False`) first launches the slab sum
  `dx_slab_sum` once over every row as the fold alone (`n_slabs = 0`).  Both
  apply the same FMA under the same predicate, so `dX` has the same bits.
* The forward, `logp` and `lse` do not change.  `dX` and `dW` are summed in
  one fixed order (no unordered reduction; no run-to-run bit promise); they
  round differently from the chunk loop (other summation groupings under the
  same FP32 contract) and are judged against the same naive tier.
* The zero-gradient row skip applies: the partition orders the live rows
  first over one chunk of all rows, the counted forms bound the recompute,
  the dX adds and the weight-gradient K steps by the live-row count, and every
  block adds into the `-0.0`-filled accumulator.
* The chunk loop runs instead for a call of one chunk or of more than four
  chunks (each block adds into the FP32 `[rows, H]` dX accumulator, a
  read-modify-write of `8 * rows * H` bytes, and the block count follows the
  chunk count: at 8 and 16 chunks the form ran slower than the chunk loop on
  B200 and R200), a call of 2 chunks whose second chunk holds at least half
  a chunk (`rows - chunk >= chunk / 2`: on B200 such a call ran slower
  than the chunk loop), the kept logits
  (`memory_mode="keep_logits"`: no recompute
  to save), a frozen `W`, an
  explicit `gemm_tuning`, `logprob_dz=False`, a backward that recounts the
  valid rows, more than 65535 rows, the opt-in form with `num_valid_rows`,
  a backend other than `cake`, and a record that lacks the forms.
* `memory_mode="budget"` (log-probability entry, with or without a
  temperature) picks the fastest form whose predicted step peak fits the
  budget, and the vocabulary-major backward is one of its forms at any chunk
  count: right after the chunk loop's fused form, ahead of its unfused and
  recompute forms (`MemoryPlan.form == "vocab_major"`; the model counts its
  buffers over every row, not one chunk's).  Where the fused form fits, the
  budget form runs the opt-in module's chunk loop (chunks of `chunk_size`
  rows, no vocabulary-major backward), so on a call whose default backward
  is vocabulary-major its `dX` / `dW` can round differently from the default
  entry's; both are judged against the naive tier.

## Explicit byte budget of `memory_mode="budget"`

`cake_backend_opt_in._set_memory_budget_bytes(nbytes)` (internal, for tests
and measurements; there is no public keyword) replaces the head's bytes of
`memory_plan` for the `memory_mode="budget"` calls that follow in the
process.  Every budget entry reads it: the loss entry (cross-entropy and
policy objectives; it takes no temperature) and the log-probability entry
(with or without a temperature).  `None` restores the head rule.

* The forms and their order are the head rule's.  Loss entry: `"fused"`,
  `"unfused"`, `"partial"` (the largest accumulated vocabulary prefix that
  fits) and `"recompute"` (the largest vocabulary block that fits), at the
  call's `chunk_size`.  Log-probability entry: the same, with
  `"vocab_major"` after `"fused"`.  A call runs the first form whose
  predicted step peak fits the bytes.
* `"fused"`, `"unfused"`, `"partial"` and `"recompute"` give the same
  `loss`, `logp` and `dW` bits (the opt-in chunk loop's); the recompute
  forms add GEMM work.
* A budget that no form fits raises `ValueError` with the smallest
  predicted step peak (the head rule runs that smallest form instead).  The
  loss entry raises in its forward, before its chunk loop; the
  log-probability entry raises in its backward.  Inside a non-reentrant
  `torch.utils.checkpoint` with the gradient placement `"auto"` the
  checkpointed loss forward computes the loss only and plans nothing, so the
  loss entry raises in the backward, whose recomputation runs the forward
  that plans.
* As under the head rule, the call runs without the hidden valid-row count,
  plans a caller's `num_valid_rows` on that count, and splits the
  zero-weight policy rows when it counts the valid rows itself (see
  "Zero-weight policy rows").
* Since version 0.4.0 `memory_plan` also counts the `dW` fold's label index
  and the operands the fused loss form keeps for its deferred cast's fold
  (see "FP32 label residual of `dW`"), so a budget near a form's edge can
  pick a different form than version 0.3.11 did.

## Kernel structure of one token chunk

The stages and their order are the deterministic package's: `gemm_logits`
(and its forms), `row_finalize`, `loss_reduce`, `row_grad`, the dX GEMM,
`gemm_dw_acc`, `gemm_dw_cast_bf16` / `gemm_dw_cast_f32` and their `_fold`
twins, `label_index`, `dw_label_fold`, the scale casts,
`scale_cast_scatter_bf16`, the `dX` casts' fold programs
(`scale_cast_fold_bf16`, `scale_cast_scatter_fold_bf16`) and
`gather_rows_bf16`, rendered from the same kernel
modules with the same configurations under this package's prefix.  As in the
deterministic package, a call of at most `HOST_COUNT_MAX_ROWS` (1024) rows
keeps the valid-row (or gradient-row) mask it read back to the host, and the
dX finalize scans that copy on the host (one `4 T`-byte copy of the int32
scan).  The one stage that differs is the dX GEMM (`dX_c = dz_c @ W`):

* A chunk the slice rule leaves at one K slice stores its `dX_acc` rows
  directly (the same arithmetic as the deterministic package), and the slab
  sum `dx_slab_sum` follows it as the fold alone (`n_slabs = 0`: it reads the
  stored rows and folds their FP32 label residuals), except on the chunks
  whose fold the dX cast makes, as in the deterministic package.  A
  compacted plan under the fused dX finalize whose `dX` goes through the
  scatter cast (the autograd loss entry of `cake_backend.py` when `W` is a
  leaf that requires a gradient and no saved-tensor hooks other than a
  non-reentrant `torch.utils.checkpoint`'s are on top, and its
  log-probability backward, without
  the kept logits, a temperature or the vocabulary-major form) hands the
  longest run of adjacent one-slice chunks
  (`cake_backend.cast_fold_rows`) to `scale_cast_scatter_fold_bf16`, which
  folds those rows with the same `fma` and predicate before its scale; an
  uncompacted log-probability backward of `cake_backend.py` (with the same
  exceptions) folds them in its in-loop flat cast, `scale_cast_fold_bf16`.
  The autograd loss entry holds those rows' labels and `rlab` from the
  forward to its backward's dX finalize and saves `W` through its autograd
  context (outside a checkpoint, an in-place write to `W` before the
  backward raises PyTorch's saved-tensor version error; a checkpointed call
  takes `W` from its recomputation, as in 0.3.2); a backward that frees the
  graph releases the dX finalize's hold on the labels and `rlab` there; a
  deferred `dW` cast (`fuse_dw_cast`, the default) keeps both for its fold
  until that cast, after the weight gradient's output exists (see "FP32 label
  residual of `dW`").  A loss call whose `W` is not a leaf or requires no
  gradient, or a call under other saved-tensor hooks (CPU offload such as
  `save_on_cpu`, which would copy `W` each step), folds every row in the
  forward's slab sums and keeps no reference to `W` (a checkpointed call
  saves `W` for its recomputation, as in 0.3.2).  A
  log-probability autograd graph holds the `rlab` its backwards bind as in
  the deterministic package (its README, "FP32 label residual"): the first
  backward that binds it takes the buffer from the free list of the caller's
  stream, a new buffer is requested with one of the package's two holding
  streams per device current (default and side, each with its own allocator
  segment), and the holding streams are taken only under the same allocator
  gate.
* A chunk split into `S > 1` K slices (along the vocabulary, the GEMM's K) is
  one launch of a `gemm_dx_red*` stage and, right behind it, one launch of
  the slab sum `dx_slab_sum` (`dx_slab_sum_dcnt` after a counted GEMM).  The
  GEMM's work items store every slice's FP32 partial tile, slice 0 included,
  into the slice's own rows of the call's slab (TMA tensor stores).  The slab
  sum, launched with programmatic dependent launch (before its
  `griddepcontrol.wait` a thread reads only its first vector's label and
  residual; it walks its vectors one trip ahead), adds the `S` tiles of
  each element in slice order (`((s_0 + s_1) + ...)`, IEEE round-to-nearest
  without flushing subnormals) and stores the sum into the chunk's `dX_acc`
  rows.  It never reads those rows and is their only writer, so no call
  fills or zeroes `dX_acc`.  It then folds the rows' FP32 label residuals,
  `fma(rlab[t], f32(W[y_t, h]), sum)` on each row whose label lies in
  `[0, V)` and whose residual is nonzero, as the deterministic `slab_sum`
  does.  Its operands: `dx`, the flat slab `ws`, `ws_slab`, `num_vecs`,
  `n_slabs`, `row_vecs`, the rows' `labels` / `rlab`, the head `W`, `V` and
  the fold switch `lr` (0 on the support path, whose rows hold no label
  residual; `cake_backend.dx_slab_sum_operands`), then `CNT` for the counted
  form.  Each element is summed in one order (no
  run-to-run bit promise); its bits may differ from the deterministic
  package's by the rounding of that sum.  The counted form stores the sum
  into the rows of the row-tile pairs the counted GEMM ran and `-0.0` into
  the rest.  The slab is one buffer per call, sized for the call's largest
  K-sliced chunk: `S * m_tiles * 128 * H * 4` bytes (`Plan.dx_slab_bytes`,
  `m_tiles` the chunk's 128-row tiles), where the deterministic package's
  `dx_ws` holds `S - 1` slices.
* The slice count is a host rule per architecture and chunk shape
  (`cake_backend.dx_slices`), free of the deterministic package's bit-identity
  constraint and selectable in code (`cake_backend.set_dx_slice_policy`; no
  environment variable): `"det"` (the default) takes the deterministic
  package's slice counts, `"measured"` takes the slice count among the
  measured ones (1, 2, 3, 4, 6, 8) with the best wave efficiency of the
  chunk's actual dX form, less a small per-slice penalty (fitted to B200
  measurements).  Either policy fits the count to the K steps
  (`cake_backend.dx_slices_fit`, the largest count whose slices all hold a K
  step): at `V = 256` (four K steps) a count of three runs as two.  A chunk
  of fewer rows than `cake_backend.set_dx_red_min_rows` keeps one slice.

The host plans and binds every dX GEMM launch through one helper section of
`cake_backend.py` (`_dx_keys`, `_dx_values`, `_dx_slots`, `_dx_slab_sum_values`,
`_dx_slab_sum_slots`),
shared by `cake_backend_opt_in.py`.

## FP32 label residual of `dW` (version 0.4.0)

`dW` folds each loop row's FP32 label residual with the deterministic
package's fold step (its README, "FP32 label residual of `dW`").  Per
element `(v, h)`, after the FP32 value `val` is formed and before the
multiply by `g` and the single cast: when `|val| <= FLT_MAX` (tested once,
before the fold; a NaN or infinite value is never folded),
`val = fma(rlab[j], f32(X[row_j, h]), val)` for each loop row `j` whose
label is `v` (`row_j`: the row of `X` that loop row `j` reads), in
ascending row order, where `rlab[j]` and the `X` element are nonzero.
Every fused GEMM cast that writes the final `dW` of the loss and
log-probability entries is its `_fold` twin; FP32-accumulator routes run
`dw_label_fold` on the accumulator before the plain cast.  A call of more
than 256 loop rows runs `label_index` (int32 `[V + 1]` offsets, int32
`[2 n]` entries over its `n` loop rows) ahead of the programs that read it
(in a chunk loop, before the first `dz` producer); shorter calls scan the
labels.  Per route:

* Loss entry, deferred cast (`fuse_dw_cast`, the default): the last
  chunk's cast runs in the backward as its `_fold` twin, from the forward's
  `rlab`, `X` and, when compacted, row index.  With `fuse_dw_cast=False`,
  `dw_label_fold` runs on the FP32 accumulator after the last
  `gemm_dw_acc`, in the forward, so `ForwardResult.dw_acc` holds the folded
  sum.
* One-pass calls (`set_one_pass_rows`, `set_logprob_one_pass`):
  `one_pass_dw` folds inside its kernel (the same program name; 1024 bytes
  of dynamic shared memory) with the labels of the call's kept state; there
  is no host fold operand.
* Log-probability chunk loop: the final cast is its `_fold` form
  (`_fold_dcnt` under the zero-gradient row skip, an `_lc_fold` form at the
  last live chunk); without the fused cast, `dw_label_fold` runs after the
  backward loop's last accumulate.
* Vocabulary-major backward: each block's cast is a `_fold` form from the
  block's first vocabulary row, with one label index per call above 256
  rows.
* Kept logits: the casts fold as in the chunk loop; the one weight-gradient
  GEMM over the kept buffer folds the residuals of the `row_grad` that
  formed its `dz` (the dX pass when `X` is trainable).
* `memory_mode="budget"`: `"fused"` and `"vocab_major"` fold as the routes
  above, `"unfused"` with `dw_label_fold`.  `"partial"` runs `dw_label_fold`
  on its accumulated rows `[0, dw_rows)` before their plain cast and folds
  each recomputed vocabulary block in that block's `_fold` cast, from the
  block's first row; `"recompute"` folds in each block's cast.

Labels.  An eager or autograd loss call whose cast is deferred keeps its
loop labels until the cast: the labels the call made (a compact copy, the
contiguous copy of non-contiguous labels, a padded small call's staged
block), else, when they share the caller's storage, one private int64 copy
taken at the end of the forward.  A backward that frees the graph drops
them; a retained graph keeps them.  An uncompacted loss call of the default
route still reads neither the caller's labels nor the head in its backward,
and a labels write between a loss call's forward and backward, compacted or
not, changes no bit of `dX` or `dW` (not the budget recompute forms or a
prepared runner, below).  The log-probability entries keep their labels as
in version 0.3.11 (where a call saves the caller's tensor, an in-place write
between the forward and the backward raises PyTorch's saved-tensor version
error).  New in 0.4.0: the loss entry's budget recompute forms (`"partial"`,
`"recompute"`) save the row-state labels their recompute and `dW` fold read.
On an uncompacted call with contiguous labels these are the caller's tensor,
so an in-place write between the forward and the backward raises the version
error (version 0.3.11 kept them unchecked).  A compacted call's row-state
labels are its private compact copy, so a write to the caller's labels does
not raise there.  An uncompacted loss runner with contiguous int64 labels
binds the caller's labels, and with the deferred cast its backward now reads
them too (`label_index`, the `_fold` cast), as it already read the bound
`X`; a compacted runner, or one with non-contiguous labels, binds a
prepare-time copy.  Bound buffers may change between steps and CUDA graph
replays, but not between a step's forward and backward.  A runner that
folds over more than 256 loop rows allocates its label index at prepare,
outside its workspace, and rebuilds it every step; an eager call allocates
it per call.

Memory.  `memory_report` and `memory_report_temperature` add
`temporary["dw_fold_index"]` (`4 (V + 1) + 8 n` bytes when the call forms
`dW` over `n > 256` loop rows) and `temporary["dw_fold_labels"]` (8 bytes a
loop row for every deferred loss call: the one labels tensor its fold
keeps).  `cake_backend_opt_in.memory_plan` counts the label index in each
phase whose program folds.  It counts the fused loss form's kept fold
operands -- the labels (8 bytes a row: the compact labels, or an
uncompacted call's private copy), the residuals (4 bytes a row) and, when
compacted, the int64 row index (8 bytes a row) -- once in each of its
forward, held and cast phases; there its row-vector estimate leaves out the
slots it already held (the residuals and, when compacted, the compact
labels and the row index).

Bits: `dW` can round differently from version 0.3.11 on every loss and
log-probability form with a valid label row.  The arithmetic of `loss`,
`logp`, `lse` and `dX` is unchanged.  The candidate-support entries fold
nothing.

## Name map

Old names (before the mode moved into the module name) and their replacements.
The old names are gone: importing them fails, and no alias is left.

| Old | New |
| --- | --- |
| `cake_pplx.chunked_lm_head.chunked_lm_head_{loss,logprob,preload,support_logprob,support_kl}(..., deterministic=False)` | `cake_pplx.cake_lm_head_nondet_train.cake_lm_head_nondet_train_{loss,logprob,preload,support_logprob,support_kl}(...)` |
| `cake_pplx.chunked_lm_head.chunked_lm_head_det_*`, and `chunked_lm_head_*(...)` without `deterministic=False` | `cake_pplx.cake_lm_head_det_train.cake_lm_head_det_train_*` (the deterministic module) |
| package `cake_pplx._backends.cake_lm_head_loss` | package `cake_pplx._backends.cake_lm_head_nondet_train` |
| `cake_backend.chunked_lm_head_{loss,logprob,logprob_temperature,logprob_keep}`, the same three in `cake_backend_opt_in` | `cake_lm_head_nondet_train_{loss,logprob,logprob_temperature,logprob_keep}` |
| `cake_backend_opt_in.preload` | `cake_backend_opt_in.cake_lm_head_nondet_train_preload` |
| `cake_support.chunked_lm_head_support_{logprob,kl}` | `cake_support.cake_lm_head_nondet_train_support_{logprob,kl}` |
| `ChunkedLmHead{Loss,Logprob,LogprobTemperature}Function` (both backend modules), `cake_backend.ChunkedLmHeadLogprobKeepFunction` | `CakeLMHeadNondet{Loss,Logprob,LogprobTemperature}Function` (both backend modules), `cake_backend.CakeLMHeadNondetLogprobKeepFunction` |
| `cake_support.SupportLogprobFunction` | `cake_support.CakeLMHeadNondetSupportFunction` |
| the `deterministic` keyword of every entry and position of every autograd `Function` | removed |

`cake_support.__all__` lists the two support entries, their autograd class and
the constants of their contract; its helpers (`SupportReferenceEngine`,
`SupportRows`, `decode_support_error`, `describe_support_error`,
`support_error_word`, `support_memory_report`, `support_program_available`,
`validate_support_inputs`) stay module attributes.

Unchanged: the internal helpers (`prepare_lm_head_loss`,
`prepare_lm_head_loss_temperature`, `LmHeadLossRunner`,
`validate_lm_head_inputs`, `lm_head_loss_workspace_size`,
`cake_jit.load_cake_lm_head_loss_module` and the generic names), the build
identities (libraries `cake_lm_head_loss_<20 hex>_<arch>`, symbols
`kernel_cake_lm_head_loss_<20 hex>`, sources `csrc/cake_lm_head_loss/`, the
registry records `cake_lm_head_loss_sm_10{0,3,7}a`, the ABI `lm_head_loss_v2`)
and the `CAKE_PPLX_LM_HEAD_LOSS_*` environment variables.  No name of
the libraries the deterministic package shipped under the `cake_lm_head_loss`
prefix before its `det` naming is reused.

## Layout of this package

* `cake_jit.py` -- the `MODULES` registry (one record per architecture,
  expanded from the compact tables the generator writes between
  the `generated registry` markers; a stage's physical record names its program
  and the library stem `cake_lm_head_loss_<unit>`), stage names, record
  selection (`select_module`) and the loader glue (`library_name`,
  `load_cake_lm_head_loss_module`, `specs_for_arch`,
  `toolchain_runs_hidden_count`).
* `cake_build.py` + `build.json` -- the loader shared by every generated Cake
  package (byte-identical copies) and this package's build manifest (schema
  `cake-build/1`, `package` = `cake_pplx._backends.cake_lm_head_nondet_train`).
* `cake_backend.py` -- validation, PyTorch's deterministic-algorithms alert, chunk plans,
  workspace layout, memory accounting, argument-plan binding, the prepared
  runner, the torch reference path, the autograd `Function`s and the eager
  entry points.
* `cake_backend_opt_in.py` -- `memory_mode` / `num_valid_rows` forms and
  `cake_lm_head_nondet_train_preload`.
* `cake_support.py` -- the candidate-support entry points.
* `csrc/cake_lm_head_loss/` -- generated translation units (kernel and tvm-ffi
  binding per program) and `csrc/cake_ffi_checks.h`; `.clang-format` disables
  formatting (the sources are identity-checked by the manifest's digests).
* `.gitignore` -- `aot/` (prebuilt libraries and their `build_info.json`
  sidecar, built locally, never tracked).

The package imports only itself, `torch` and `tvm_ffi`; the JIT fallback of
`cake_build.py` imports the package's own JIT shim `_cake_pplx_jit.py`.

## Status

* `sm_100a`, `sm_103a`: the deterministic package's stages rendered under this
  package's prefix, except the K-sliced dX GEMM: its `gemm_dx_red*` forms and
  this package's slab sum (`dx_slab_sum`, its counted form and the support
  path's accumulating form `dx_slab_sum_acc`) replace the deterministic sliced
  forms and `slab_sum`.  The `sm_103a` reduction forms passed this package's
  support tests on GB300 with version 0.1.0.  The records also register this
  package's casts at the last live chunk of the zero-gradient row skip (`_lc`,
  with their `_lc_fold` twins since version 0.4.0) and its one-pass programs.
* `sm_107a`: the `sm_107a` record registers every stage of the `sm_103a`
  record, each program built for `sm_107a` (the deterministic family's
  `sm_107a` programs under this package's prefix, the `sm_103a` reduction
  forms and the zero-gradient row skip's counted forms and partition kernel).
  The per-architecture GEMM tile rule tables give `sm_107a` the `sm_103a`
  entries (the raster heights of the wide geometries, the weight-gradient
  long-chunk raster height and blocked raster, the split-tail and swapped dX
  tiles), except the 3-deep dX operand ring of the long chunks
  (`DX_LONG_CHUNK_STAGES`): on `sm_107a` those chunks keep the table ring
  depth; and except the logits raster height of the chunks of 3841 rows or
  more below H 7168 (`LOGITS_LONG_RASTER_GROUPS`): `sm_107a` keeps the logits
  GEMM's default height 32 (`sm_103a`: 16), the height the deterministic
  package's `sm_107a` programs run.  The raster changes the tile order only
  (bitwise the same outputs).  The zero-gradient row skip has its own
  `sm_107a` entries, from R200 timing: the 1946-row floor of
  `ZERO_DLOGP_MIN_ROWS_BY_ARCH` (`sm_103a`: 3891) and the two-slice counted dX
  of `DX_COUNTED_MIN_SLICES_BY_ARCH`. `dw_cast_tma_rule`
  bounds `sm_107a` as `sm_103a` (1792 rows): a short last chunk takes the
  TMA-epilogue bf16 cast, counted under the zero-gradient row skip.  The
  `sm_107a` record registers the `_lc` forms (the cast at the last live
  chunk, the `sm_103a` programs built for `sm_107a`) as well: its skip
  casts at the last live chunk, with the `dW` bits of the counted forms.
* Temperature of the log-probability entry: the
  deterministic package's five temperature forms per architecture (the row
  finalize one program for both) under this package's prefix, on `sm_100a`,
  `sm_103a` and `sm_107a` (the `sm_103a` programs).  The loss entry takes no
  temperature, as in the deterministic package.
* Registry (version 0.4.0): 22 base stages (`cake_jit.BASE_STAGES`,
  `label_index` and `dw_label_fold` included) and 62 stage names
  (`cake_jit.STAGES`; 67 with the five temperature forms).  Among them are
  the ten `_fold` forms that write the final `dW`
  (`cake_backend.DW_FOLD_STAGES`: the deterministic package's six and the
  four `_lc_fold` forms).  The fourteen candidate-support programs
  (`cake_support.SUPPORT_STAGES`), `dx_slab_sum_acc` and the six one-pass
  programs come on top.  The records register 60 of the `STAGES` names on
  `sm_100a` (all but the two `_swab` forms) and all 62 on `sm_103a` and
  `sm_107a` (`cake_jit.registered_stages`); besides the base stages
  `gemm_dx` and `gemm_dx_red`, the rules reach 13, 15 and 11 structural
  forms there.

Tests: `tests/experimental/test_cake_lm_head_nondet_train.py` (the backend:
the alert, the reference backend, and on a registered device the accuracy
over repeated runs, the zero-weight policy rows, changing shapes on reused
scratch, checkpoint replay, gradient accumulation, a retained graph,
concurrent streams, a CUDA graph of the prepared runner, the kept logits and
the `dW` fold),
`test_cake_lm_head_nondet_train_api.py` (the public module),
`test_cake_lm_head_nondet_train_names.py` (the names of the module and its
backend objects),
`test_cake_lm_head_nondet_train_standalone.py` (a copy imports in an
isolated interpreter; the prebuilt path) and
`test_cake_lm_head_nondet_train_support.py` (the candidate-support entries).
Benchmark: `benchmarks/bench_cake_lm_head_nondet_train.py` (deterministic vs
non-deterministic).

Accuracy in the tests is judged against the naive tier (`tests/cake_naive.py`):
each floating output's absolute error against a float64 oracle, in the L2 and
the max norm over 32 random inputs, beside the error of PyTorch on the same
BF16 inputs with the same operations in BF16.  An output meets the tier when,
in both norms, the median and the largest of its errors are at most 1.005
times the tier's and its error is 0 on every input where the tier's is 0;
every input is also held to the output's contract (shape, dtype, finite
values, exact zeros on the ignored rows).  A test that launches a call several
times on one input keeps each output's largest error.  The reference backend
is judged at H 256, V 512 on the CPU, or on a compute capability 10.0 / 10.3 /
10.7 GPU (on another GPU the host tests run on the CPU); the cake backend at H 6144, V 8192
(other vocabularies where a test's route needs them: V 256, V 65536 for the
one-chunk explicit-budget case, and a few short calls and one call per entry at
the production vocabulary of 154880) and the candidate-support
entries at their own shapes.  Calls at the production shape keep their
contract, exact zeros and the one-feature bit checks documented above (one
option against another on the same inputs); no accuracy test asserts
run-to-run bit equality (the label-residual fill tests compare repeated calls
of the chunk loop, whose outputs are summed in one fixed order, bit for bit).
No test compares an output with the deterministic package.  Each
verdict prints a `TIER` line in pytest's terminal summary.  The outputs known
to miss the tier are listed per architecture in
`tests/experimental/test_helpers/cake_lm_head_known_misses.py`, each with a
cap for each norm it misses: the largest ratio of its median or largest error
over the tier's measured in that norm, rounded up to four decimals.  A test
whose listed outputs miss within their caps reports as xfailed.  The list is
checked through the tests that run: a new miss fails its test, and so does a
listed output that misses beyond its caps (a ratio above a cap, a miss in a
norm without a cap, or a draw where the tier's error is 0 and its own is not),
that meets the tier, or that a test passing its other checks did not judge.
The entries of a test that is not collected (a renamed or removed
parametrization, or a run over other test ids) or that skips are not
checked.  Version 0.3.0 folds each row's FP32 label residual into `dX`,
which brought within the tier every `dX` output of both packages that
version 0.2.1 listed (61 on each of `sm_100`, `sm_103` and `sm_107`, 3 on
the CPU); their entries are removed.  Version 0.4.0 folds the residual into
`dW` and removes the `dW` entries of the loss and log-probability tests of
both packages (80 outputs of 29 tests on each of `sm_100`, `sm_103` and
`sm_107`, 2 on the CPU).  Test runs on B200 (`sm_100`), GB300 (`sm_103`),
R200 (`sm_107`) and on the CPU checked the 0.4.0 removals.  One output
stays listed: the `dW` of the deterministic package's candidate-support
test `test_numerics_against_oracle[packed k_cap > V]` on the CPU (the
candidate-support entries fold nothing).

Toolchain: the deterministic package's rules apply unchanged (CUDA 12.9 or
newer; the `sm_100a` 2-CTA producer loops issue the stage's
`mbarrier.arrive.expect_tx` first when nvcc 12.9 / 13.0 builds them; the
`sm_103a` programs carry `-Xptxas -O0` for CUDA 13.0 in `nvcc_flags_if`, and
`sm_103a` calls built by CUDA 13.0 take the host-count path,
`cake_jit.toolchain_runs_hidden_count`).
