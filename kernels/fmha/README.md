# cake-pplx-fmha

Cake `fmha` training kernels: the backward of dense multi-head attention, head dimension 64 or 128, non-causal or
causal, on `sm_100a`, `sm_103a` and `sm_107a`. Public modules:

- `cake_pplx.cake_fmha_det_train`
- `cake_pplx.cake_fmha_nondet_train`
- `cake_pplx.cake_fmha_det_train_kcp` (context parallel)
- `cake_pplx.cake_fmha_nondet_train_kcp` (context parallel)

The single-rank modules have a backward step only (no forward, no autograd entry). A head-dimension 128 call whose key
length is a multiple of 256 runs a main kernel on clusters of two CTAs (the pair route) for the long sequences where it
is faster on the architecture (without the mask on `sm_100a`, `sm_103a` and `sm_107a`, with the causal mask on `sm_103a` and
`sm_107a` and, in the `det` module only, on `sm_100a`, and without the mask with fewer queries than keys on `sm_103a`
and `sm_107a` at `B * H` 2 or more and, in the `det` module only, on `sm_100a` at `B * H` 7 or more). A call on few
CTAs (short sequences, or long ones with few heads), without the mask or with the causal mask, runs one kernel for the
whole backward (the one-launch route) for the shapes where it is faster on the architecture (head dimension 64 and 128
on `sm_100a`, `sm_103a` and `sm_107a`). Off that route, a head-dimension 64 call without the mask and with 128 keys
runs one kernel for the whole backward, one CTA per head (the one-key-block route), on `sm_100a` and `sm_103a` when its
`B * H` CTAs fill the device's SMs: at least one wave, and the waves at least three quarters full on average. The rule
reads the device's SM count. It was measured on GB200 and GB300 (152 SMs); B200 (148 SMs) follows the same rule,
unmeasured.

The `det` module gives bitwise identical `dq`, `dk` and `dv` run to run, on every route: its main kernels add the dQ
tiles of a head's key blocks in the order of the key blocks. On all three architectures its causal calls of at least
2048 keys on the 1-CTA route run the main kernel's turn-scout build: a scout warp polls for each tile's turn ahead of
the thread that issues the adds, with the same order and bits. In the `nondet` module, a call of one batch without the
mask, with no more keys than queries and at least half as many (at least a quarter as many in one piece on `sm_100a`
and `sm_103a`), also splits the pair route's main kernel along the queries into 2 or 4 ranges (the split route) for
the shapes where it is faster on the architecture (few heads, 4096 to 16384 queries, on `sm_100a`, `sm_103a` and
`sm_107a`), and on `sm_107a` three listed calls of 16384 or 32768 queries without the mask take the split route in
any batch split of their heads, with one batch or more; the postprocess adds the ranges' FP32 `dk` / `dv` partials in
one fixed order. In the `nondet` module, a causal head-dimension 128 call on the 1-CTA route whose `B * H` and length
lie in the measured region of its architecture and SM count runs the main kernel's longest-first build: the same CTAs,
with the key blocks of the longest causal walks launched first, so `dk` and `dv` keep their bits. The region covers
GB200 and GB300 (152 SMs) and VR200 (212 SMs); B200 (148 SMs) keep the plain build. `dq` may differ in its
last bits run to run on the `nondet` module's three-kernel routes, and that module stays non-deterministic on every
route.

The two single-rank modules take the opt-in keyword `dkv_fp32=True` for causal calls: `dk` and `dv` come back as FP32,
unrounded, for a caller that adds the `dk` / `dv` of several calls (for example a context-parallel causal backward) and
rounds the sum to BF16 once. Such a call runs the three kernels of its causal route with the FP32 `dK` / `dV` build of
the main kernel, never the one-launch kernel or the `nondet` module's longest-first build. `dkv_fp32=True` without
`causal=True` is a `ValueError`.

The KCP modules split the sequence over the ranks of a `torch.distributed` group (contiguous or zigzag layout, causal
or not). With `split="keys"` (the default) they all-gather the keys and values in pieces, run the caller's forward
callable on them (the forward is not a Cake kernel), merge the partial results in a fixed FP32 order, and run the
single-rank backward of their mode per piece with one `dK` / `dV` reduction per piece. The collectives overlap the
caller's work: the query path under the gathers, later pieces under earlier ones, and the query path's backward under
the reductions. The `det` KCP module reduces with an all-to-all summed in a fixed order, so its outputs repeat bit for
bit run to run when the forward callable does; the `nondet` one defaults to an FP32 NCCL reduce-scatter. Their causal
diagonals call the single-rank backward with `dkv_fp32=True`, so the diagonals' `dk` / `dv` reach the FP32 sum
unrounded.

With `split="heads"` the KCP modules trade the sequence split for a head split. All-to-alls give each rank `H / W`
of the heads over the whole sequence. Each rank runs one forward call and one single-rank backward call per batch
element on them, and all-to-alls send the results back. The head split needs `H` divisible by the number of ranks.
The key / value exchanges run under the query path, and the `dk` / `dv` exchanges run under the query path's
backward; the `q`, output, `dout` and `dq` exchanges are not overlapped. There is no merge and no sum across ranks.
So the `det` KCP module's outputs repeat bit for bit run to run when the forward callable does, and in the `nondet`
one only the single-rank `dq` varies. The `dk` / `dv` are the single-rank backward's BF16 outputs (no `dkv_fp32`).

Install this family alone, pinned to a commit:

```bash
pip install "cake-pplx-fmha @ git+https://github.com/perplexityai/cake-pplx-collab@<sha>#subdirectory=kernels/fmha"
```

The repository rules are in [`ARCHITECTURE.md`](../../ARCHITECTURE.md).
