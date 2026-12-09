# Cake deterministic context-parallel (KCP) DSA sparse-attention training backend (SM100 / SM103 / SM107)

Backend package of `cake_pplx.cake_dsa_sparse_attention_det_train_kcp`: the context-parallel route of the DeepSeek
Sparse Attention rope form (`q_latent` / `q_rope` against packed `[S, 576]` key rows) over a `torch.distributed`
process group. One sequence of `S = W * T` tokens is split over `W` ranks, `T` tokens per rank. The entry points of
`cake_pplx.cake_dsa_sparse_attention_det_train_kcp` are the stable API; the modules of this package are their
backend.

This package is written by hand in this repository. No code generator renders it. It holds no kernel, no
`build.json` and no `csrc/`: it is Python only and runs the kernels of its single-rank sibling
`cake_dsa_sparse_attention_det_train` (see "Vendoring").

## Schedule of one call

One call per (layer, micro-batch) has two halves. The autograd form is two `torch.autograd.Function` nodes joined by a
0-element FP32 token; the explicit form is four plain calls. Both forms run the same internal halves, kernels and
collectives.

| Step | Autograd form | Explicit form | What runs |
|---|---|---|---|
| 1 | `..._train_kcp_start(kv_rows, ctx)` | `..._train_kcp_gather_start(kv_rows, ctx)` | Indexer-key all-gather (optional) and key-row all-gather, both `async_op=True`, into per-call rank-major buffers |
| 2 | caller's query path | caller's query path | Runs under the gathers |
| 3 | `cake_dsa_sparse_attention_det_kcp(q_latent, q_rope, kv, indices)` | `..._train_kcp_forward(...)` | Stream wait of every gather, then the single-rank forward over the gathered rows |
| 4 | attention node backward | `..._train_kcp_backward_start(dout, saved)` | (Re-gather,) single-rank backward into a zeroed FP32 accumulator, then the reduction issue |
| 5 | query path's backward | caller's work | Runs under the reduction |
| 6 | start node backward | `..._train_kcp_backward_finish(pending)` | Stream wait of the reduction (and the all-to-all sum); returns FP32 `[T, 576]` |

Ordering under autograd:

- Among ready nodes, the autograd engine runs the most recently created one first. The start node is created after the
  key path and before the query path, so the query path's nodes run between steps 4 and 6. This is engine behavior,
  not a documented PyTorch promise; the explicit form gives the order by construction.
- The attention entry warns when `q_latent`, `q_rope` or an `overlap_with` tensor was created before the start.
- `debug_order=True` registers node prehooks and records, per call, the query-path nodes that ran after the start node
  (`ctx.order_records()`).
- The start node's only output is the token, so its backward (the wait) runs only after the attention backward.
- A partial backward that skips the key path (`torch.autograd.grad` with `inputs` on the query side) issues no
  reduction.

Streams: all compute runs on the caller's current stream. The collectives run on the group's stream; every wait is a
stream wait, so the host never blocks (unless `TORCH_NCCL_BLOCKING_WAIT` is set). The attention and `index_keys()`
must run on the stream that was current at the start (`ValueError` otherwise).

## Layouts

| Layout | Rank `r` holds | Rows the kernels get | `indices` |
|---|---|---|---|
| `"contiguous"` | positions `[r T, (r + 1) T)` | `gathered[:(r + 1) T]`, so later positions are empty slots | passed as they are |
| `"zigzag"` (`T` even) | chunk `r`, then chunk `2 W - 1 - r` (`2 W` chunks of `T / 2`) | all `S` rows; the indices alone define the key set | mapped to rank-major rows by one int32 gather over a table built once per context (a clamp, an add and an `index_select`) |

`indices` are int32 `[T, topk]` global positions `0 .. S - 1` in both layouts; `-1` is an empty slot.
`..._train_kcp_local_positions(ctx)` returns the int64 positions of the rank's tokens. `handle.index_keys()` returns
the gathered indexer keys in position order (zigzag: one reordering copy).

## Collectives and buffers

The context fixes the collective sequence of every call: every rank issues the same collectives in the same order.
`requires_grad` of `kv_rows` must agree on all ranks. `debug_sequence=True` compares the sequence across the ranks
before each collective (one host synchronization each; tests only).

| Collective | When | Buffers (W ranks, T tokens) |
|---|---|---|
| `all_gather_into_tensor` of the indexer keys | start, first, with `index_key_dim > 0` | BF16 `[S, index_key_dim]` |
| `all_gather_into_tensor` of the key rows | start | BF16 `[S, 576]` (1152 B per row); kept for the backward with `kv_backward="keep"` |
| `all_gather_into_tensor` again | attention backward, `kv_backward="regather"` | BF16 `[S, 576]`, waited at once |
| `all_to_all_single` (FP32) | attention backward (`dkv_reduce="all_to_all"`, the only mode) | input: zeroed FP32 `[visible_rows, 576]` accumulator; output: one FP32 `[T, 576]` block per source rank, summed in one fixed-order reduction |

- The accumulator is per call. The reduction's work holds it until the wait, so two calls in flight never share it.
- With the contiguous layout rank `r` has `visible_rows = (r + 1) T`: it passes `dkv_acc[:(r + 1) T]` to the kernels
  and sends only blocks `0 .. r`; rank `r` receives `W - r` blocks. With the zigzag layout every rank sends and
  receives `W` blocks.
- `dkv_reduce="reduce_scatter"` raises `ValueError`: an NCCL sum has no fixed summation order.
- `overlap=False` keeps the kernels and collectives and waits each collective right after its issue.
- `..._train_kcp_workspace_bytes(ctx, topk=..., kv_dtype=...)` and `..._train_kcp_comm_bytes(ctx)` give the bytes per
  buffer and per collective.

## Numerical mode

- Each rank's dK / dV partial comes from the deterministic single-rank backward, whose output repeats bit for bit.
  The collectives move data only (no NCCL sum). The receiver adds its received FP32 blocks in one `torch.sum` over the
  source-rank dimension, whose order is fixed for one shape, device and PyTorch build.
- Every output (`out`, `lse`, dQ, dK / dV) repeats bit for bit for the same inputs, `W`, layout, GPU architecture,
  package version and PyTorch build. The bits do not depend on the schedule (autograd or explicit), `overlap`,
  `kv_backward`, `dkv_direct` or an activation-checkpoint recompute.
- No output is promised to equal the single-rank package's bits, nor to match across `W` or layouts: the ranks
  call the single-rank kernels with `T` queries over `visible_rows` keys (their key-pass plan and dQ split can
  differ), and the cross-rank sum adds the per-rank partials in a different order.
- `kv_rows` may be BF16 or FP32. FP32 rows are cast to a BF16 send buffer. The gradient is FP32 and autograd casts it
  to the dtype of `kv_rows`, so FP32 rows keep the FP32 gradient. The explicit form always returns FP32.
- Nothing raises or warns under `torch.use_deterministic_algorithms(True)`. With it PyTorch also fills every new
  `torch.empty` buffer (`torch.utils.deterministic.fill_uninitialized_memory`, on by default): here the gathered and
  re-gathered rows (`S * 1152` bytes each) and the all-to-all receive blocks (up to `W * T * 2304`), which the engine
  overwrites before reading. `benchmarks/bench_cake_dsa_sparse_attention_kcp.py` times with the flag off; its
  `--check` turns it on.
- `dkv_direct` is accepted for parity with the non-deterministic package and has no effect.
- The backward passes `o_lo_scratch=True` to the single-rank backward, which reuses the saved `o_lo` as scratch. A
  second backward of one autograd node (`retain_graph=True`) first runs the forward again into the saved `out`,
  `lse` and `o_lo`.

## Activation checkpointing and limits

- Non-reentrant `torch.utils.checkpoint` over a region that holds both the start and the attention is supported: the
  recompute gathers again on every rank. Use `kv_backward="keep"` there; `"regather"` gathers twice (a warning, once).
- A region that holds the attention but not its start raises `RuntimeError` at the recompute. A region that holds
  the start but not its attention gathers again at the recompute, and nothing waits that gather (wasted traffic,
  matched on every rank).
- Reentrant checkpoint (`use_reentrant=True`) is not tested.
- `W * T` is at most 3,728,270 rows (`(2**31 - 1) // 576`, the bound of the single-rank backward's int32
  accumulator `[rows, 576]`).
- Not supported: CUDA-graph capture (`NotImplementedError`), double backward, two backwards in flight on one call,
  unequal tokens per rank.
- The start, attention and explicit-half entries (the ones that issue or wait collectives) are wrapped in
  `torch.compiler.disable`; `build_context`, `local_positions` and the byte queries are not.
- `index_k` gets no gradient.

## Vendoring

This package needs its single-rank sibling `cake_dsa_sparse_attention_det_train`: it calls that package's
`cake_backend.forward` / `cake_backend.backward`. `_single_rank.py` finds the sibling by name from this package's
parent, so vendor the two directories together, either as siblings under one parent package or both as top-level
packages. Without the sibling, the first call raises `ModuleNotFoundError` naming `cake_dsa_sparse_attention_det_train`.
Importing this package imports neither `torch.distributed` nor the sibling.

## Status

Experimental. The facade's entry points are the API; the helpers of this package may change between releases.
