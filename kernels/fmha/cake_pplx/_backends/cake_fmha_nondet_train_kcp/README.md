# Cake non-deterministic context-parallel (KCP) dense multi-head attention training backend (SM100 / SM103 / SM107)

Backend of `cake_pplx.cake_fmha_nondet_train_kcp`: the context-parallel route
of dense multi-head attention training, head dimension 64 or 128, causal or
not.  The sequence is split over the ranks of a `torch.distributed` process
group.  With `split="keys"` (the default) each rank all-gathers the keys and
values in pieces, attends its queries to them, and returns each rank's share
of the key / value gradients through one reduction per piece.  The
collectives overlap the caller's work (the query path under the gathers,
later pieces under earlier ones, the query path's backward under the
reductions).  With `split="heads"` all-to-alls give each rank `H / W` heads
of the whole sequence instead (see "Head split").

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
| `cake_kcp_plan.py` | Context and validation, piece rule, per-rank call split, merge blocks, head split, token positions, byte queries (host only) |
| `cake_kcp.py` | Gathers, forward calls and merge, backward calls, `dK` / `dV` reductions, the head split's all-to-alls and calls, the autograd Functions and the entry points |
| `_single_rank.py` | Resolves the sibling single-rank package by name (see "Vendoring") |

## Call split (exact, `split="keys"`)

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
calls' BF16 `dq` in a fixed order, rounded once (`kv_backward="keep"`: the
merge order; `"regather"`: the diagonals first).

## Collectives and streams (`split="keys"`)

* Gathers: per piece, per batch element, per half, `K` then `V`
  (`all_gather_into_tensor` into rank-major `[W * b, H, D]` buffers; the
  inputs are views of the local rows, no packing copy).  The attention
  forward waits a half right before the first call that reads it and every
  half of the piece after its calls.  Zigzag therefore issues four gathers
  per piece and element, not one packed `[K_A | K_B | V_A | V_B]` gather:
  in a packed rank-major buffer the key rows of a range of source ranks of
  one half are not contiguous (every source's rows are followed by its other
  three blocks), and the single-rank backward needs contiguous `K` / `V`
  (a packed form would add an unpacking copy per piece).
* Reductions: one per piece and batch element, issued right after that
  element's backward calls of the piece.  `reduce_scatter` (default): an FP32
  send buffer `[W, kinds, b, H * D]`, kinds interleaved per destination
  (`[dK_A | dV_A | dK_B | dV_B]`), unwritten blocks zeroed.  The zeroing
  writes up to half of the buffer per piece and element on the highest
  zigzag rank (`W - 1` has no `B2` call, so it zeroes `dK_B` / `dV_B` of
  every destination: `W * 2 * b * H * D * 4` bytes, about 4.3 GB per piece
  at 64 ranks, 16384 tokens per rank, 32 heads of 128 and 4 pieces);
  `all_to_all` sends no unwritten block.  `all_to_all`: the written BF16
  blocks only (variable splits); the receiver sums them per kind in FP32 in
  a fixed order (one `torch.sum` per run of sources with the same block
  layout, the runs in source-rank order).  With `overlap=True` on CUDA the
  sums run on a side stream and the pending object keeps every buffer until
  the current stream has waited that stream; otherwise they run on the
  current stream at the wait.
* Re-gathers (`kv_backward="regather"`): the first `regather_depth` pieces
  at the backward's start, then one more at the start of each later piece,
  so the group's stream runs `AG0, AG1, R0, AG2, R1, ...`.  The diagonals
  (local keys only) run right after the first re-gathers are issued, so
  they cover the first wait; with `"keep"` they run after the pieces and
  cover the last reductions.  Each re-gathered piece is freed after its
  calls: `regather_depth` pieces are alive at once.
* `rs_inflight`: at the start of piece `p` the reductions of pieces before
  `p - rs_inflight` are waited and their buffers freed.
* Every wait is a stream wait on the current stream; the host does not
  wait for a NCCL group.  `overlap=False` waits each collective right after
  its issue (the same calls and collectives).

## Head split (`split="heads"`)

`W` ranks, `T` tokens per rank, `H` heads, `S = W * T`.  Each tensor is
exchanged with `all_to_all_single` (equal blocks, explicit element splits on
flat buffers), so that rank `j` holds the heads `[j * H / W, (j + 1) * H / W)`
of the whole sequence.  There are no pieces, no merge and no reduction: one
`attn_forward` call and one single-rank backward call per batch element, on
`[1, S, H / W, D]`.  These backward calls take the single-rank routes of
their shape, including the longest-first main record `bwd_main_causal_lpt`
on 152- and 212-SM devices; the `split="keys"` calls never take it while
`dk` / `dv` are needed (the calls over gathered keys have no mask, and the
causal diagonals run with `dkv_fp32=True`).  `heads` must be divisible by
`W`; `pieces`, `dkv_reduce`, `rs_inflight` and `regather_depth` must keep
their defaults, and `kv_backward` resolves to `"keep"` (`"regather"`
raises).  A private test
knob splits each rank's heads into `G` groups (one exchange and one call per
group; default 1); the text below is for `G = 1`.

| Phase | Current stream | Group's NCCL stream | Side stream (`overlap=True`, CUDA) |
|---|---|---|---|
| start | pack `K`, `V` | `K`, `V` | when a reorder is needed: wait, reorder `K` / `V`, event |
| caller's query path | projection, RoPE | `K`, `V` (hidden) | reorder (hidden) |
| attention forward | pack `q`; wait `q` and the event; reorder `q`; calls; pack `lse`, `out`; wait; unpack | `q`; `lse`, `out` (exposed) | |
| attention backward | pack `dout`; wait; reorder; calls; pack `dq`; pack `dk`, `dv` (under the `dq` exchange); wait `dq`; unpack | `dout`; `dq` (exposed); `dk`, `dv` | wait `dk`, `dv`; unpack into the gradient dtype; event |
| caller's query-path backward | its backward | `dk`, `dv` (hidden) | unpack (hidden) |
| start backward | wait the event; return `dk`, `dv` | | |

* Packs and unpacks are `copy_` over views: one copy per tensor between the
  caller's `[B, T, H, D]` (any strides; the cast of FP32 `k` / `v` to BF16
  fused) and the rank-major exchange buffer.  The calls need position order
  when `causal=True` and `layout="zigzag"` (chunk `s` of the sequence is
  source `s`'s half `A`, chunk `2W - 1 - s` its half `B`: `1 + W` copies),
  and the batch elements contiguous when `B > 1`; otherwise the receive
  buffers are the call operands, and the saved `out` and the calls' `dq`,
  `dk`, `dv` are the send buffers.
* Every buffer the side stream or a collective touches is allocated on the
  current stream and recorded on the side stream (`record_stream`) after the
  side stream has waited the current one; the current stream waits the side
  stream's event.  `overlap=False` waits each exchange right after its issue
  and runs every copy on the current stream; a host group waits each
  exchange where its result is read.
* With `G > 1` each group's `dq` exchange is issued after its calls and every
  `dk` / `dv` exchange after the last `dq` one, so no `dq` wait sits behind
  them on the group's stream.
* Payload per rank and step (`E = B * T * H * D * 2`, `L = B * H * T * 4`,
  off-rank part `(W - 1) / W`): `k`, `v` `2E`; `q` `E`; `out` and `lse`
  `E + L`; `dout` `E`; `dq` `E`; `dk`, `dv` `2E`; in total
  `(W - 1) / W * (8E + L)`.
* Memory: the backward reads the exchanged `q`, `k`, `v` and the call
  outputs `out`, `lse` (`4E + L`), kept from the forward; the returned `out`
  and `lse` are separate tensors.  `workspace_bytes` gives the start, saved
  and peak bytes.
* The forward issues collectives after its calls: a rank whose call fails
  leaves the others waiting in the output exchange until the group's timeout.

## Numerical mode

Non-deterministic: the single-rank backward adds `dq` tiles in arrival order,
and NCCL fixes no summation order for the reduce-scatter.  The attention
backward raises PyTorch's deterministic-algorithms alert, naming the
deterministic module `cake_pplx.cake_fmha_det_train_kcp`, before its first
collective.  Each rank's partial `dk` / `dv` of a call over gathered keys is
rounded to BF16 once (the single-rank backward returns BF16); the causal
diagonals call it with `dkv_fp32=True`, so their `dk` / `dv` stay FP32.  The
cross-rank sum and the diagonal add are FP32, with one rounding to the
gradient's dtype (FP32 `k` / `v` get the FP32 rows unrounded).

`split="heads"` moves data only: its `out` and `lse` are one `attn_forward`
call's, its `dq`, `dk` and `dv` one single-rank backward call's (BF16; no
`dkv_fp32`).  The single-rank `dq` is its only non-deterministic step.  FP32
`k` / `v` get the BF16 `dk` / `dv` widened exactly.

## Vendoring

This package needs its single-rank sibling `cake_fmha_nondet_train`: it runs
that package's backward step, and the start runs that package's device check
(a device without a build raises its `RuntimeError` before any collective).
A causal `split="keys"` context also needs the sibling's `dkv_fp32` keyword
(fmha 0.2.3 or later): without it the start raises `RuntimeError` before any
collective.
`_single_rank.py` finds the sibling by name from this package's parent, so
vendor the two directories together, either as siblings under one parent
package or both as top-level packages.  Without the sibling, the first start
on a CUDA device raises `ModuleNotFoundError` naming
`cake_fmha_nondet_train`.  The package reads no environment variable.

## Status

Experimental, new in fmha 0.3.0.  The facade's entry points are the API;
the helpers of this package may change between releases.  The device
suites run at 2 and 4 ranks on `sm_100a`, `sm_103a` and `sm_107a`; runs
with more than 4 ranks (the rank sweep at 8 and 16 ranks, a real 64-rank
benchmark) are not validated yet.  `split="heads"` is new in fmha
0.3.6 and runs in the same device suites.
