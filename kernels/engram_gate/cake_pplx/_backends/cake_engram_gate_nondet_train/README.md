# Cake non-deterministic Engram context gate backend (four streams of width 5120, SM100 / SM103 / SM107)

Backend of `cake_pplx.cake_engram_gate_nondet_train`: the forward, the backward and the autograd entries of the
four-stream Engram context gate of width 5120. Per token `t` and stream `s`, with every quantity in FP32 and each BF16
output rounded once, at its store:

```text
h = x[t,s]   k = key[t,s]   v = value[t]   w = FP32(q_weight[s]) * FP32(k_weight[s])
r_h = rsqrt(mean(h^2) + eps)   r_k = rsqrt(mean(k^2) + eps)   P = sum_d w_d h_d k_d   dot = P r_h r_k / sqrt(5120)
gate = sigmoid(copysign(sqrt(max(|dot|, clamp_value)), dot))   (0 on a masked token)
out[t,s] = bf16(h + gate v)
```

The facade `cake_pplx.cake_engram_gate_nondet_train` is a stable API; this backend package is experimental (no
compatibility guarantee for its internal names). SM100 (B200 / GB200), SM103 (B300 / GB300) and SM107 (R200) are the
supported architectures; another device raises `RuntimeError`. Its libraries are loaded prebuilt from `aot/` when a
builder compiled them and JIT-built from the sources and flags `build.json` records otherwise. The package reads no
environment variable.

## Opt-in

```python
from cake_pplx.cake_engram_gate_nondet_train import cake_engram_gate_nondet, cake_engram_gate_nondet_kv

# key [T, 4, 5120] and value [T, 5120]: contiguous, or views into one packed kv [T, 25600]
out = cake_engram_gate_nondet(x, key, value, q_weight, k_weight, token_mask, eps=1e-20, clamp_value=1e-6)

# the packed form: the backward writes one dkv [T, 25600] (no split, no concatenation copy)
out = cake_engram_gate_nondet_kv(x, kv, q_weight, k_weight, token_mask, eps=1e-20, clamp_value=1e-6)
out.backward(dout)

# opt-in: the forward sums the dot product P compensated (slower; see Accuracy); the backward is the same
out = cake_engram_gate_nondet_kv(x, kv, q_weight, k_weight, token_mask, dot_sum="compensated")
```

`cake_engram_gate_nondet_train_forward` / `cake_engram_gate_nondet_train_backward` are the two halves without autograd;
the backward takes the forward's inputs (not its output) and writes caller-owned `dx`, `dkey`, `dvalue` (for example
views into one `[T, 25600]` gradient buffer) when they are given. It returns FP32 `dq_weight` and `dk_weight`; the
autograd entries return them in each parameter's dtype.

## Operands

| Operand | Shape | Dtype | Layout |
| --- | --- | --- | --- |
| `x`, `out`, `dout`, `dx` | `[T, 4, 5120]` | BF16 | contiguous, 16-byte aligned |
| `key`, `dkey` | `[T, 4, 5120]` | BF16 | unit column stride, stream stride 5120, token stride a multiple of 8, 16-byte aligned |
| `value`, `dvalue` | `[T, 5120]` | BF16 | unit column stride, token stride a multiple of 8, 16-byte aligned |
| `kv`, `dkv` | `[T, 25600]` | BF16 | unit column stride, token stride a multiple of 8, 16-byte aligned |
| `q_weight`, `k_weight` | `[4, 5120]` | BF16 or FP32 | any |
| `token_mask` | `[T]` or None | bool | any |
| `dq_weight`, `dk_weight` | `[4, 5120]` | FP32 (explicit backward) or the parameter's dtype (autograd) | contiguous |

`eps` and `clamp_value` are run-time scalars (finite, non-negative); `T >= 0` is a run-time value (no recompilation).
Output rows must not overlap.

## Kernels

| Stage | Records | Grid | Work |
| --- | --- | --- | --- |
| `fwd` | `fwd_dot2`, `fwd_f32` | `(4 * clusters, 1, 1)`, clusters of 4 CTAs | per token: the four CTAs of a cluster each sum 1280 columns of every stream, exchange the partial sums, and write `out` |
| `fwd` | `fwd_f32_cta1` | `(ctas, 1, 1)`, one CTA of 640 threads an SM | per token: the warps of the cluster's four CTAs in one CTA, the partial sums exchanged through shared memory in the same order (the same bits), and write `out` |
| `fwd` | `fwd_f32_route`, `fwd_f32_cta1_route` (`sm_107a` only) | as `fwd_f32` / `fwd_f32_cta1` | with a token mask: count the masked tokens, then walk the tokens as the unrouted program does or serve each unit's kept tokens first, then its masked ones (the same bits), and write `out` |
| `fwd` | `fwd_f32_route_<route_min>_<route_shift>`, `fwd_f32_cta1_route_<route_min>_<route_shift>` | as their routed record | the routed record's kernel with `route_min` and `route_shift` held in the binding |
| `bwd` | `bwd_dot2`, `bwd_dot2_stage`, `bwd_dot2_order` | `(4 * clusters, 1, 1)`, clusters of 4 CTAs | per token: recompute the sums (and `sum_d g v`), write `dx`, `dkey`, `dvalue`; sum `c h k` over the cluster's tokens |
| `dw_reduce` | `dw_reduce` | over the `4 * 5120` weight-gradient columns | sum the partial rows, multiply by `k_weight` / `q_weight` |

`clusters = min(T, resident clusters)` (`cake_jit.clusters`); a cluster walks the tokens `c, c + clusters, ...`. The
resident clusters are the four-CTA clusters the device holds at once for the record's CTAs per SM
(`cake_jit.CTAS_PER_SM`: four for `fwd`, three for `bwd`). A cluster stays in one GPC, so a device holds fewer of them
than `CTAs per SM * SM count / 4`. `cake_jit.RESIDENT_CLUSTERS` holds the counts `cudaOccupancyMaxActiveClusters`
gave, per count of CTAs per SM. The count follows the CTAs per SM, not the program: the programs of this family with
one count of CTAs per SM gave one count of clusters. Every entry was measured on the shipped programs (the two forward
programs gave the same count):

| Device | Architecture, SMs | 4 CTAs per SM (`fwd`) | 3 CTAs per SM (`bwd`) |
| --- | --- | --- | --- |
| B200 | `sm_100a`, 148 | 142 | 104 |
| GB200 | `sm_100a`, 152 | 148 | 110 |
| GB300 | `sm_103a`, 152 | 148 | 110 |
| VR200 | `sm_107a`, 212 | 184 | 138 |

Another device or CTA count takes `0.85 * CTAs per SM * SM count / 4` clusters (`UNMEASURED_CLUSTER_FRACTION`), less
than any measured device holds. Any grid is correct. A larger grid than the device holds is slow: a cluster that is not
resident starts only after a resident one has walked all of its tokens. Every launch is a plain stream-ordered launch
on the current torch stream: nothing cooperative.

B300 (`sm_103a`, 148 SMs) has no entry, so it takes the fallback: 125 forward and 94 backward clusters (it holds 142 /
104). A backward call of at least `cake_jit.LARGE_BWD_MIN_TOKENS` (2048) tokens on a device of
`cake_jit.LARGE_BWD_CLUSTERS` runs that table's count instead (`cake_jit.persistent_clusters`): 104 on B300, all it
holds. Below 2048 tokens the B300 backward keeps 94 clusters: at 129 tokens with a token mask, 104 were slower. A
forward call on a device of `cake_jit.HELD_FWD_CLUSTERS` runs that table's count (142 on B300, all it holds) when it has
at most that many tokens, one cluster a token (with 125 clusters a call of 126 to 142 tokens takes two waves), or when
it has no `token_mask` and at least `cake_jit.HELD_FWD_UNMASKED_MIN_TOKENS` (4096) tokens. A B300 forward with a
`token_mask` of more than 142 tokens keeps 125: at 142 clusters it ran slower with every second token masked. Below 4096
tokens a B300 forward without one keeps 125 too.

The two forward records differ only in the sum of `P`, which the autograd entries and the explicit forward select
with `dot_sum`:

- `dot_sum="fp32"` (the default) launches `fwd_f32`: one FP32 word.
- `dot_sum="compensated"` (opt-in) launches `fwd_dot2`: a compensated FP32 dot product (each product split by an FMA,
  each running sum by an error-free two-sum, the error words added once at the end).

The backward recomputes `P` as a compensated dot product after either forward, so the gradients do not depend on
`dot_sum`, and the explicit backward and `*_workspace_bytes` take no `dot_sum`. A checkpoint's recomputed forward uses
the forward's `dot_sum`. The backward has two programs with the same bits and the same grid: `bwd_dot2`, and
`bwd_dot2_stage`, which also copies the next token's `dout`, `x` and `key` slices into a per-thread shared-memory stage
with `cp.async`. A call without a `token_mask` of at least `cake_jit.STAGE_BWD_MIN_TOKENS` (4096) tokens on an
architecture of `cake_jit.STAGE_BWD_ARCHES` (`sm_100a`, `sm_103a` and `sm_107a`) launches `bwd_dot2_stage`. A call with
a `token_mask` of at least the tokens `cake_jit.ORDER_BWD_MIN_TOKENS` names for its architecture (4096 on `sm_100a` and
`sm_107a`, 6144 on `sm_103a`) launches `bwd_dot2_order`, a third program on the same grid. It reads the mask itself:
each cluster serves its kept tokens in ascending order on the stage program's path, then its masked tokens with only
`dout` read. Its `dx`, `dkey` and `dvalue` are the bits of `bwd_dot2`. Its weight-gradient row of a cluster adds that
cluster's kept tokens in their order, so `dq_weight` and `dk_weight` can differ from those of `bwd_dot2` in the last
bits; with every token kept every output is the output of `bwd_dot2`. Every other call launches `bwd_dot2`
(`cake_jit.backward_record`).

`fwd_f32` has a `cta1` form with the same bits, `fwd_f32_cta1`: one CTA of 640 threads a token, one CTA an SM, on
`ctas = min(T, SM count)` CTAs (`cake_jit.resident_units`), so it fills every SM where the four-CTA clusters leave some
idle (VR200 holds 184 clusters on 212 SMs). A forward call with `dot_sum="fp32"` launches it from 16384 tokens on a
`sm_107a` device of 212 SMs (VR200; `cake_jit.CTA1_FWD_MIN_TOKENS`, keyed on the architecture and the SM count) and the
cluster program otherwise (`cake_jit.forward_record`). `fwd_dot2` has no `cta1` form.

`fwd_f32` and `fwd_f32_cta1` each have a routed form for a call with a `token_mask`, `fwd_f32_route` and
`fwd_f32_cta1_route` (`sm_107a` only), with two more kernel parameters, `route_min` and `route_shift`. The kernel counts
the masked tokens `z`; with `z >= max(route_min, ceil(T / 2^route_shift))` each unit serves its kept tokens first, then
its masked ones, and otherwise it walks the tokens as the unrouted program does, reading no mask byte a token when
`z == 0`. Each token's `out` takes the same sums in the same order on every walk, so the same bits. A routed program
takes at most `cake_jit.ROUTE_FWD_MAX_TOKENS` (2^30) tokens. A bound form of a routed record,
`<routed>_<route_min>_<route_shift>` (a record with a `bound` entry, `cake_jit.BOUND_RECORDS`), launches the routed
record's kernel with the two values held in its binding, so it takes the unrouted record's parameters. A forward call
with a `token_mask` of `cake_jit.ROUTE_FWD_MIN_TOKENS` to `cake_jit.ROUTE_FWD_MAX_TOKENS` tokens on a device
(architecture and SM count) and form that table names launches the bound form at the device's
`cake_jit.ROUTE_FWD_ARGUMENTS` (`route_min` is twice the units the device holds of the form), and the unrouted record
otherwise.

## Accuracy

The acceptance tests compare each output with an FP64 reference: the median and the largest relative L2 error over
25 or more draws must be at most twice those of an FP32 evaluation of the same formula. The draws are random, or
built so that the dot products nearly cancel (`|dot|` from 2e-6 to 2e-5); on those rows the gate's derivative
`1 / (2 sqrt|dot|)` magnifies any error of `P`. Both `dot_sum` choices meet every bound on B200, GB200, GB300 and
VR200. Measured on GB300 (`T = 16`, 25 draws of each kind); relative L2 error, median / largest:

| Output, draws | Error | Bound |
| --- | --- | --- |
| `out`, random (either `dot_sum`) | 1.448e-3 / 1.457e-3 | 2.896e-3 / 2.914e-3 |
| `out`, near-cancelling (either `dot_sum`) | 1.661e-3 / 1.669e-3 | 3.321e-3 / 3.338e-3 |
| `dx`, `dkey`, near-cancelling, per stream | 1.7e-3 / 1.7e-3 | 3.3e-3 / 3.4e-3 |
| `dq_weight`, `dk_weight`, near-cancelling, per stream | 1.3e-7 / 2.3e-7 | 3.2e-7 / 4.7e-7 |
| `dq_weight`, `dk_weight`, random | 1.4e-7 / 3.4e-7 | 1.8e-6 / 7.7e-5 |

The gradients are those of the backward (either program: the same bits). The `out` errors of the two forwards agree to four digits, but the
opt-in `dot_sum="compensated"` rounds fewer output elements away from the correctly rounded (BF16 of FP64) result
where the products nearly cancel: 117 of the 8.19 million output elements of the near-cancelling draws, against 17802
for the default (an FP32 evaluation of the formula: 21917); 113 against 152 on the random draws. The compensated
forward takes about 5-18% more time, depending on the GPU (`T = 16384`, FP32 weights, `token_mask=None`: B200
0.348 ms against 0.320 ms, GB200 0.330 ms against 0.309 ms, GB300 0.329 ms against 0.313 ms, VR200 0.205 ms against
0.174 ms).

## Workspace and retained state

- Retained for the backward (autograd): the inputs only. The backward recomputes the norms and the dot product; no
  statistics are saved.
- Forward workspace: none. The forward kernel reads BF16 and FP32 weights as stored and forms their FP32 product
  itself; a forward call is one launch.
- Backward workspace: one FP32 `[4, 5120]` row of weight-gradient partial sums per cluster of the backward grid
  (80 KiB each); `cake_engram_gate_nondet_train_workspace_bytes(T, device)`. The backward kernels read BF16 and FP32
  weights as stored and write the autograd weight gradients in each parameter's dtype.

## Determinism

`out`, `dx`, `dkey` and `dvalue` have one fixed order; `dq_weight` and `dk_weight` promise no bits run to run. The
package launches the kernels of `cake_pplx.cake_engram_gate_det_train` under its own library names: each cluster
writes its own row of weight-gradient partial sums, and `dw_reduce` adds the rows in one order. Adding the clusters'
sums into one cleared FP32 accumulator with float atomics instead, counting the clear, was slower on B200, GB200,
GB300 and VR200 in eager calls, and faster only in some CUDA-graph calls with a token mask at 129 to 16384 tokens.
Nothing reads `torch.use_deterministic_algorithms`: no launch adds in an order that changes run to run, so nothing
alerts.

## Limitations

- Width 5120 and four streams only.
- `x`, `dout` and `dx` must be contiguous; `key`, `value` and their gradients need a unit column stride.
- No double backward.
