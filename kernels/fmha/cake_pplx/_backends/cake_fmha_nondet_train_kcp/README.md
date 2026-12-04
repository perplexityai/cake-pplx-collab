# Cake non-deterministic context-parallel (KCP) dense multi-head attention training backend (SM100 / SM103 / SM107)

Backend of `cake_pplx.cake_fmha_nondet_train_kcp`: the context-parallel route
of dense multi-head attention training, head dimension 64 or 128, causal or
not.  The sequence is split over the ranks of a `torch.distributed` process
group; each rank all-gathers the keys and values in pieces, attends its
queries to them, and returns each rank's share of the key / value gradients
through one reduction per piece.  The collectives overlap the caller's work
(the query path under the gathers, later pieces under earlier ones, the
query path's backward under the reductions).

This package is written by hand in this repository; no code generator
renders it.  It is pure Python: no kernel, no `csrc/`, no `build.json`.  The
backward calls are those of the single-rank package
`cake_pplx._backends.cake_fmha_nondet_train`; the forward is the caller's
`attn_forward` callable (the family has no forward kernel, so the forward is
not a Cake kernel).  The facade `cake_pplx.cake_fmha_nondet_train_kcp` is a
stable API; the modules of this package are its backend (no compatibility
guarantee for their internal names).

| File | Content |
|---|---|
| `cake_kcp_plan.py` | Context and validation, piece rule, per-rank call split, merge blocks, token positions, byte queries (host only) |
| `cake_kcp.py` | Gathers, forward calls and merge, backward calls, `dK` / `dV` reductions, the autograd Functions and the entry points |
| `_single_rank.py` | Resolves the sibling single-rank package by name (see "Vendoring") |

## Call split (exact)

`W` ranks, `T` tokens per rank, `P` pieces.  Every call that reads gathered
keys is non-causal; the causal calls are squares over local rows (top-left
equals bottom-right there), so a forward with a top-left causal mask works.

| Layout | Per piece `p` (keys: rows of source ranks in the piece buffer) | Diagonals |
|---|---|---|
| contiguous, causal | all `T` queries x `K_p[0 : r]` | `T x T` local |
| zigzag, causal (`c = T / 2`, local `[q_A ; q_B]`) | `J`: all `T` queries x `A_p[0 : r]`; `B1`: `q_B` x `A_p[r : W]`; `B2`: `q_B` x `B_p[r + 1 : W]` | `c x c` local `A`, `c x c` local `B` |
| either, `causal=False` | all `T` queries x every rank of each half | none |

Calls without keys (rank 0's prefix, zigzag `J` on rank 0, `B2` on rank
`W - 1`) are skipped; their collectives still run on every rank.  The
forward merges the partial results in a fixed order (per row block: each
piece's covering calls in order, then the covering diagonals): an FP32
`logaddexp` chain, then `sum exp(lse_x - lse) * out_x` in FP32, one BF16
rounding.  Every backward call gets the merged `out` and `lse`, so its
`dk` / `dv` are exactly its key set's share; `dq` is the FP32 sum of the
calls' BF16 `dq` in the merge order, rounded once.

## Collectives and streams

* Gathers: per piece, per batch element, per half, `K` then `V`
  (`all_gather_into_tensor` into rank-major `[W * b, H, D]` buffers; the
  inputs are views of the local rows, no packing copy).  The attention
  forward waits a half right before the first call that reads it and every
  half of the piece after its calls.
* Reductions: one per piece and batch element, issued right after that
  element's backward calls of the piece.  `reduce_scatter` (default): an FP32
  send buffer `[W, kinds, b, H * D]`, kinds interleaved per destination
  (`[dK_A | dV_A | dK_B | dV_B]`), unwritten blocks zeroed.  `all_to_all`:
  the written BF16 blocks only (variable splits); the receiver sums them per
  kind in FP32 in source-rank order on a side stream; the pending object
  keeps every buffer until the current stream has waited that stream.
* Re-gathers (`kv_backward="regather"`): the first `regather_depth` pieces
  at the backward's start, then one more at the start of each later piece,
  so the group's stream runs `AG0, AG1, R0, AG2, R1, ...`.
* `rs_inflight`: at the start of piece `p` the reductions of pieces before
  `p - rs_inflight` are waited and their buffers freed.
* Every wait is a stream wait on the current stream; the host does not
  wait for a NCCL group.  `overlap=False` waits each collective right after
  its issue (the same calls and collectives).

## Numerical mode

Non-deterministic: the single-rank backward adds `dq` tiles in arrival order,
and NCCL fixes no summation order for the reduce-scatter.  The attention
backward raises PyTorch's deterministic-algorithms alert before its first
collective.  Each rank's partial `dk` / `dv` is rounded to BF16 once (the
single-rank backward returns BF16); the cross-rank sum and the diagonal add
are FP32, with one rounding to the gradient's dtype (FP32 `k` / `v` get the
FP32 rows unrounded).

## Vendoring

This package needs its single-rank sibling `cake_fmha_nondet_train`: it runs
that package's backward step.  `_single_rank.py` finds the sibling by name
from this package's parent, so vendor the two directories together, either
as siblings under one parent package or both as top-level packages.  Without
the sibling, the first backward raises `ModuleNotFoundError` naming
`cake_fmha_nondet_train`.  The package reads no environment variable.

## Status

New in fmha 0.2.0.  Not yet validated on a device: the multi-GPU accuracy,
ordering and performance runs on `sm_100a`, `sm_103a` and `sm_107a` are
pending.
