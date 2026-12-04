# cake-pplx-fmha

Cake `fmha` training kernels: the backward of dense multi-head attention, head dimension 64 or 128, non-causal or
causal, on `sm_100a`, `sm_103a` and `sm_107a`. Public modules:

- `cake_pplx.cake_fmha_det_train`
- `cake_pplx.cake_fmha_nondet_train`
- `cake_pplx.cake_fmha_nondet_train_kcp` (context parallel)

The single-rank modules have a backward step only (no forward, no autograd entry). A head-dimension 128 call whose key
length is a multiple of 256 runs a main kernel on clusters of two CTAs (the pair route) for the long sequences where it
is faster on the architecture (without the mask on `sm_100a`, `sm_103a` and `sm_107a`, with the causal mask on `sm_103a` and
`sm_107a` and, in the `det` module only, on `sm_100a`, and without the mask with fewer queries than keys on `sm_103a`
and `sm_107a` at `B * H` 2 or more and, in the `det` module only, on `sm_100a` at `B * H` 7 or more). A call on few
CTAs (short sequences, or long ones with few heads), without the mask or with the causal mask, runs one kernel for the
whole backward (the one-launch route) for the shapes where it is faster on the architecture (head dimension 64 and 128
on `sm_100a`, `sm_103a` and `sm_107a`).

The `det` module gives bitwise identical `dq`, `dk` and `dv` run to run, on every route: its main kernels add the dQ
tiles of a head's key blocks in the order of the key blocks. In the `nondet` module, a call of one batch without the
mask, with no more keys than queries and at least half as many (at least a quarter as many in one piece on `sm_100a`
and `sm_103a`), also splits the pair route's main kernel along the queries into 2 or 4 ranges (the split route) for
the shapes where it is faster on the architecture (few heads, 4096 to 16384 queries, on `sm_100a`, `sm_103a` and
`sm_107a`); the postprocess adds the ranges' FP32 `dk` / `dv` partials in one fixed order. `dq` may differ in its last
bits run to run on the `nondet` module's three-kernel routes, and that module stays non-deterministic on every route.

The KCP module splits the sequence over the ranks of a `torch.distributed` group (contiguous or zigzag layout, causal
or not). It all-gathers the keys and values in pieces, runs the caller's forward callable on them (the forward is not
a Cake kernel), merges the partial results in a fixed FP32 order, and runs the single-rank backward per piece with one
`dK` / `dV` reduction per piece. The collectives overlap the caller's work: the query path under the gathers, later
pieces under earlier ones, and the query path's backward under the reductions.

Install this family alone, pinned to a commit:

```bash
pip install "cake-pplx-fmha @ git+https://github.com/perplexityai/cake-pplx-collab@<sha>#subdirectory=kernels/fmha"
```

The repository rules are in [`ARCHITECTURE.md`](../../ARCHITECTURE.md).
