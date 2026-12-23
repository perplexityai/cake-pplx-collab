# cake-pplx-lm-head

Cake `lm_head` training kernels. Public modules:

- `cake_pplx.cake_lm_head_det_train`
- `cake_pplx.cake_lm_head_nondet_train`

Version 0.5.1 speeds up [score centering and optional FP32 logits](cake_pplx/_backends/cake_lm_head_det_train/README.md#policy-variants) in the deterministic loss. See the [paired B200 measurements](cake_pplx/_backends/cake_lm_head_det_train/README.md#paired-policy-measurements-in-051). The default policy still uses BF16 logits and a cap of 2.

Install this family alone, pinned to a commit:

```bash
pip install "cake-pplx-lm-head @ git+https://github.com/perplexityai/cake-pplx-collab@<sha>#subdirectory=kernels/lm_head"
```

The log-probability entries of both modules take an opt-in `memory_mode="keep_logits"` (see each backend README): the forward keeps its BF16 logits for the backward, which then runs three GEMMs instead of four. In the deterministic module the outputs are the default call's bits, except `dX` and `dW` where the default backward skips rows with a zero `dlogp`; in the non-deterministic module `dW` and `dX` can round differently, and so can `logp` and `lse` of a one-row call (its backend README, "Kept log-probability logits"). The default is unchanged. Measured with version 0.3.5 (before the `dW` fold of version 0.4.0) at `T` = 4097 (3892 valid rows, chunk 4096; `H` 6144 / `V` 154880 and `H` 5120 / `V` 129280) against the default call: a forward + backward step is 21.1-24.0 % faster on B200, 19.7-22.3 % on GB300 and 19.2-25.5 % on R200 for the non-deterministic module (the deterministic module's default call keeps the logits at this shape only on R200; on B200 and GB300 its 3892 valid rows reach the floor of the zero-gradient row skip, so it keeps the default form); the forward alone is 1.3-1.9 % slower on B200, -1.8 to +2.6 % on GB300 and 2.4-5.2 % slower on R200. The kept logits hold `2 * T_v * V` bytes from the forward to the backward (1.206 GB at `V` 154880, 1.006 GB at `V` 129280), the kept backward has no zero-gradient row skip, and a checkpointed call is not faster: it runs the kept forward twice, and some checkpointed cells measured 1.3-3.0 % slower on B200 and R200 with version 0.3.5.

The version is in [`VERSION`](VERSION). Since 0.3.0 the `dX` of the loss and log-probability entries folds each row's FP32 label residual (what the BF16 `dlogits` store drops from the label column's FP32 gradient), so its bits differ from 0.2.1's in both modules. Since 0.4.0 their `dW` folds the same residuals: before the upstream scale and the single output cast, each `dW` element adds in FP32 the residual times the row's `X` element for every row whose label is the element's vocabulary row. So `dW` bits can differ from 0.3.11's in both modules on every loss and log-probability form. The candidate-support entries fold nothing. On the shapes checked on B200, GB300 and R200, the deterministic module's `loss`, `logp`, `lse` and `dX` keep their 0.3.11 bits, and every output stays bitwise the same run to run (its backend README, "FP32 label residual" and "FP32 label residual of `dW`").

The repository rules are in [`ARCHITECTURE.md`](../../ARCHITECTURE.md).
