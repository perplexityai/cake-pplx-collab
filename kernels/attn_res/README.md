# cake-pplx-attn-res

Cake `attn_res` training kernels: the attention residual (AttnRes) of Kimi-K3, a softmax-weighted sum of 1 to 9 BF16
values of width 7168 (forward, backward and an autograd entry) on `sm_100a`, `sm_103a` and `sm_107a`. Public modules:

- `cake_pplx.cake_attn_res_det_train`
- `cake_pplx.cake_attn_res_nondet_train`
- `cake_pplx.cake_attn_res_rmsnorm_det_train` (fused AttnRes + trailing `H=7168` RMSNorm, deterministic)
- `cake_pplx.cake_attn_res_rmsnorm_nondet_train` (fused AttnRes + trailing `H=7168` RMSNorm, non-deterministic)

The values are separate BF16 `[T, 7168]` tensors (nothing is stacked) and the weight `w` is FP32 `[7168]`. `eps` is a
run-time Python float or int (1e-5 by default), finite and at least 2**-84 (another type is a `TypeError`), so an
all-zero value row gives a finite result. The forward keeps `p`, `r` and `d` (FP32 `[T, n]` each) for the backward. Caller-owned `out` and `dv` tensors
are contiguous and 16-byte aligned, and must not overlap the operands or each other. `T = 0` launches no Cake kernel.
The backward of 1 value launches no Cake kernel either: with one value the softmax weight is exactly 1, so the value
gradient is `dout` itself (bit for bit) and the weight gradient `dw` is a zero fill.

The det backward sums the weight gradient in one fixed order, in a workspace of one FP32 `[7168]` row per CTA of its
grid (the size depends on `n` and the device), chained with PDL into a wider `dw_reduce` finish (`cols=64` on `sm_100a`/
`sm_103a`, `cols=32` on `sm_107a`). In the nondet backward, bounds that use the atomic form add each CTA's weight-gradient
sums into `dw` with FP32 atomic reductions (no workspace), while `n == 2` on all architectures — plus per-architecture
bounds where the rows form is faster (`n == 5` on `sm_100a`, `n == 4` on `sm_103a`, `n == 3` and `n == 7` on `sm_107a`) —
run det's rows backward and `dw_reduce` with det's workspace; `dw` makes no bit promise. Under
`torch.use_deterministic_algorithms(True)` a nondet backward of `T > 0` tokens alerts, for any `n`; the forward and the
det module never do. Details are in
[`docs/API.md`](../../docs/API.md#attn_res).

The GPU suites and the benchmark ran on B200 and GB200 (`sm_100a`), GB300 (`sm_103a`), VR200 and R200 (`sm_107a`). At
0.1.3, compute-sanitizer passes on GB300 for every backward program (memcheck, racecheck, synccheck and initcheck, on
kernel-level builds of the same sources); the forwards are 0.1.2's, which passed on GB300 and, for those of 5 to 9
values, on VR200. 0.1.3 replaces the backwards: one CTA serves each token, all 7168 columns, with no cluster, its values
streamed through a ring of shared-memory rows (224 threads at two CTAs per SM for 1 or 2 values; 448 threads, or 896 for
the det backward of 6 values, at one CTA per SM for 3 to 9). At 2 to 9 values the value gradients and `dw` differ
slightly from 0.1.2, because the new backwards sum in another order (at 1 value the value gradients are unchanged); the
value gradients keep 0.1.2's max error against FP64; within 0.1.3 the det outputs repeat bit for bit as before (the
nondet `dw` makes no bit promise).

Install this family alone, pinned to a commit:

```bash
pip install "cake-pplx-attn-res @ git+https://github.com/perplexityai/cake-pplx-collab@<sha>#subdirectory=kernels/attn_res"
```

The repository rules are in [`ARCHITECTURE.md`](../../ARCHITECTURE.md).
