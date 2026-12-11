# Cake packed KDA chunked training backend (SM100 / SM103 / SM107)

Experimental backend for the packed Kimi Delta Attention (KDA) chunked
training forward and backward in the GLM-5.3-Flash geometry: head dimension
128 for `q`, `k`, `v` and the gate, chunk length 64, per-document zero initial
state, `H` heads per call (1 to 128), one packed batch of documents described by
`cu_seqlens`.

Both the API and the backend are experimental: no compatibility guarantee.
SM100 (B200 / GB200) and SM103 (B300 / GB300) are the acceptance architectures
of the kernels; SM107 (Rubin R200) is compiled from the same sources with an
nvcc that emits `compute_107a`.  The feature does not participate in automatic
backend selection, autotuning or trace-apply.  Its libraries are loaded
prebuilt from `aot/` when the package ships them and JIT-built by the
package's JIT shim (`_cake_pplx_jit.py`) from `build.json` otherwise (see "Layout of this package").

The path is deterministic: the same inputs, hardware and plan give bitwise
the same outputs and gradients.  det entries are always deterministic (no deterministic keyword). The non-deterministic package is cake_pplx.cake_kda_nondet_train / cake_kda_nondet_train_kcp; its entries take no mode keyword.

## Public entry points (`cake_pplx/cake_kda_det_train.py`)

```python
from cake_pplx.cake_kda_det_train import cake_kda_det, cake_kda_det_train_forward, cake_kda_det_train_backward, cake_kda_det_train_workspace, cake_kda_det_train_arena

out = cake_kda_det(q, k, v, g, beta, cu_seqlens, scale=None, workspace=None, save_mode=None, arena=None)  # autograd
out, saved = cake_kda_det_train_forward(q, k, v, g, beta, cu_seqlens, scale=None,
                           save_for_backward=True, workspace=None, save_mode=None, arena=None)
dq, dk, dv, dbeta, dg = cake_kda_det_train_backward(q, k, v, g, beta, cu_seqlens, dout,
                                      saved=saved, scale=None, workspace=None, arena=None)
dq, dk, dv, dbeta, dg = cake_kda_det_train_backward(q, k, v, g, beta, cu_seqlens, dout)         # checkpoint replay
ws = cake_kda_det_train_workspace(S, num_docs, H, device, backward=True, save_mode="light")  # caller-owned
ws = cake_kda_det_train_workspace(S, num_docs, H, device, arena=cake_kda_det_train_arena(tail_passes=4))  # lower-memory arena

# raw gate mode: the kernels activate the gate (FLA's use_gate_in_kernel keywords)
out = cake_kda_det(q, k, v, raw, beta, cu_seqlens, use_gate_in_kernel=True,
                A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0)    # grads to raw, A_log, dt_bias
out, saved = cake_kda_det_train_forward(q, k, v, raw, beta, cu_seqlens, use_gate_in_kernel=True,
                           A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0)
dq, dk, dv, dbeta, draw, dA_log, ddt_bias = cake_kda_det_train_backward(
    q, k, v, raw, beta, cu_seqlens, dout, saved=saved, use_gate_in_kernel=True,
    A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0)
ws = cake_kda_det_train_workspace(S, num_docs, H, device, use_gate_in_kernel=True)  # a raw-mode workspace
```

### Contract

| operand | shape | dtype | notes |
|---|---|---|---|
| `q`, `k`, `v` | `[1, S, H, 128]` | BF16 | contiguous; `q` / `k` L2-normalized by the caller (eps 1e-6) and stored as BF16 |
| `g` | `[1, S, H, 128]` | FP32 | `use_gate_in_kernel=False` (the default): preactivated natural-log decay, `g = lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))` formed by the caller; `use_gate_in_kernel=True`: the raw gate, BF16 (see "Raw gate mode") |
| `beta` | `[1, S, H]` | BF16 | after the sigmoid |
| `cu_seqlens` | `[num_docs + 1]` | int32 | device prefix sums, first 0, last `S`; zero-length documents allowed |
| `out`, `dout` | `[1, S, H, 128]` | BF16 | laid out like `v` |
| `dq`, `dk`, `dv`, `dbeta` | like the inputs | BF16 | gradients at the inputs' storage boundary (no L2-norm backward) |
| `dg` | like `g` | FP32 | `use_gate_in_kernel=False`; BF16 in raw gate mode, plus `dA_log` / `ddt_bias` |

* The leading batch axis of 1 is optional on every operand; the outputs take
  the rank of the inputs.  Every operand must be contiguous: a strided view is
  refused with `ValueError`, never copied.  The one exception is the raw gate
  of raw gate mode, which may be a strided view (below).
* `scale` defaults to `128 ** -0.5`.  Each document starts from a zero state;
  no final state is produced.
* The host reads no tensor contents (no `.item()`, `.tolist()` or implicit
  synchronization): the chunk tables are built on the device from `cu_seqlens`,
  the chunk-shaped kernels launch at the host bound `NC_pad` chunks (the empty
  pad chunks are no-ops) and the persistent kernels read the real chunk count
  from the device table.  Which variant of a stage runs and how large its grid
  is follow from `S`, `num_docs`, `H`, the device's SM count and its
  architecture alone.
* Repeated calls on the same inputs give bitwise the same outputs: the kernels
  reduce in a fixed order and use no atomic adds.  The backward from the saved
  set (with or without the saved segment states) and the checkpoint replay
  (`saved=None`) give bitwise the same gradients.
* Limits: `H * 128 * 64 < 2**31` (`H <= 262143`; the public contract covers
  `H` in 1..128); `R * H * 64 < 2**31` over the padded rows `R = 64 * NC_pad` of
  the intra-chunk buffers (at `H = 64` that is `S` up to about 524k tokens, at
  `H = 96` about 349k and at `H = 128` about 262k in one document; at `H = 64`
  the contract's shapes use at most half of that range); `num_docs <= 65536` (the
  layout table's 16-step document search); `S >= 1`, `num_docs >= 1`.  Any `S`,
  including `S < 64` and document lengths that are not multiples of 64.  The
  host refuses a problem outside these limits before any launch.

### Raw gate mode (`use_gate_in_kernel=True`)

`cake_kda_det`, `cake_kda_det_train_forward` and `cake_kda_det_train_backward` take FLA's keyword-only
`use_gate_in_kernel=False, A_log=None, dt_bias=None, lower_bound=None`.  With
`use_gate_in_kernel=True` the caller passes the raw gate instead of the
activated one, and the kernels form `lower_bound * sigmoid(exp(A_log) *
(raw + dt_bias))` themselves: no FP32 gate is written or read, and the
backward returns the raw gate's gradient and the two parameter gradients.

| operand / result | shape | dtype | notes |
|---|---|---|---|
| `g` (the raw gate) | `[1, S, H, 128]` | BF16 | any view with strides `(s_t, s_h, 1)` in elements: `s_h >= 128` when `H > 1`, `s_t >= (H - 1) * s_h + 128` when `S > 1`, `s_h` and `s_t` multiples of 8, a 16-byte aligned address; never copied (for example a column slice `proj[:, c0:c0 + 128 * H].view(S, H, 128)` of a fused projection with `c0 % 8 == 0`) |
| `A_log` | `[H]` | FP32 | contiguous |
| `dt_bias` | `[H * 128]` or `[H, 128]` | FP32 | contiguous |
| `lower_bound` | host float | | required; finite, `-5.0 <= lower_bound < 0.0` (as an FP32 value) |
| `dg` | like `g` | BF16 | the raw gate's gradient, contiguous |
| `dA_log` | `[H]` | FP32 | |
| `ddt_bias` | like `dt_bias` | FP32 | |

* `cake_kda_det_train_backward` returns `(dq, dk, dv, dbeta, dg, dA_log, ddt_bias)` in raw
  gate mode and the 5-tuple otherwise; `cake_kda_det` passes gradients to `g`,
  `A_log` and `dt_bias`.  With `use_gate_in_kernel=False`, passing any of
  `A_log`, `dt_bias` or `lower_bound` raises `ValueError`; with `True`,
  `lower_bound=None` raises (no kernel implements an unbounded softplus
  gate), and so do an FP32 `g` and a view outside the stride rule.
* The forward activates the gate in the intra-chunk program's prefix pass and
  the backward prep repeats it; the GLM intra program forms the raw gate's
  gradient in its drain and writes the per-chunk `(hi, lo)` partials of
  `dA_log` / `ddt_bias` into two FP32 `[NC_pad, H, 128, 2]` buffers that each
  backward allocates outside the arena; one `param_finalize` launch (one CTA
  per head) reduces them in an order fixed by the global chunk index alone.
  No gate epilogue runs on any architecture and no atomics are used: the
  reproducibility statements of the default mode (repeats, the saved-set and
  replay paths, the arena options, autograd and `torch.utils.checkpoint`)
  hold for `dg`, `dA_log` and `ddt_bias` too, and a strided raw view gives
  the bits of its contiguous copy.
* The mode is part of the plan (`cake_backend.plan(..., gate="raw")`), the
  workspace (`cake_kda_det_train_workspace(..., use_gate_in_kernel=True)`; a call in
  the other mode is refused with `ValueError`, in both directions) and the
  saved set (`CakeKDADetChunkSaved.gate`, `.lower_bound`; a backward in the other
  mode or with another `lower_bound` is refused).
* Memory: the forward's arena layouts are the same in both modes; the
  backward's drop the gate epilogue's `dg_int` / `db_int` on every
  architecture (`cake_kda_det_train_workspace_bytes(..., use_gate_in_kernel=True)`).
  The backward's outputs are `dq, dk, dv, dg` BF16, `dbeta` BF16, `dA_log` and
  `ddt_bias` (`cake_backend.output_bytes(S, H, backward=True, gate="raw")`), and
  the partials add `2 * NC_pad * H * 128 * 8` bytes for the duration of the
  call (`cake_backend.memory_report(..., gate="raw")["bwd_partials"]`).

### Saved set (`CakeKDADetChunkSaved`)

`cake_kda_det_train_forward(..., save_for_backward=True)` returns a frozen dataclass:

| field | content |
|---|---|
| `version` | `4` (`save_mode="light"`, the default) or `2` (`save_mode="tape"`); versions 1 and 3 (the light sets before the fold's `qg` was saved) are no longer produced or accepted |
| `Aqk`, `Akk` | BF16 `[S, H, 64]` on the token rows: row `t` holds the 64 chunk-local columns of its chunk (zeros above the diagonal and past the chunk end) |
| `tables` | `(chunk_bos, chunk_len, seq_chunk_start, seq_order[, seg_table])`: int32 views of one device buffer (`NC_pad`, `NC_pad`, `num_docs + 1`, `num_docs` and, on the segmented route, the block table's `NSEG + 2 * num_docs + 1` entries), or `None` (the backward rebuilds them from `cu_seqlens`) |
| `S`, `H`, `num_docs`, `scale` | the problem the set belongs to |
| `gate`, `lower_bound` | the gate mode of the forward that wrote the set: `"g"` and `None` (the default), or `"raw"` and the FP32 lower bound as a host float (raw gate mode); metadata only, the tensors and the version are the same in both modes |
| `h`, `v_new` | version 2 only: the forward's state tape BF16 `[NC_pad, H, 128, 128]` and `v_new` BF16 `[R, H, 128]` on the internal layout |
| `seg_m` | version 2 on the segmented route: the segment transfers FP32 `[NSEG, H, 128, 128]` the backward's reverse carry reads; `None` on the serial route |
| `hseg` | version 4 on the segmented route when `S >= 384 * NSEG`: the carried initial state of every segment, FP32 `[NSEG, H, 128, 128]` (the backward's recurrence recompute walks from it: pass 2 alone); `None` otherwise |
| `seg_state` | version 4, idem: FP32 `[2, NSEG, H, 128, 128]`, `[0]` the segment offsets, `[1]` the segment transfers the backward's reverse carry reads; `None` otherwise |
| `qg` | version 4: the gated queries of the GLM contract on the internal rows, BF16 `[R, H, 128]` (`R = 64 * NC_pad`), written by the saving forward's intra program; the light backward's prep program (`bwd_prep_g8_noqg*`) recomputes them no more |
| `w`, `u` | version 4 on the rows whose light backward reads the WY representation from the set: the paired serial 16-head rows of `sm_100a` (the serial route's 32-column form at 16 heads) and the segmented 16-head rows of `sm_103a` / `sm_107a` above 32 (document, head) chains (three documents and more); the forward's WY representation, BF16 `[R, H, 128]` each, written by the forward's WY program (`wy_fwd_rows` on the paired serial rows and the overlap rows, `wy_fwd` on the other segmented rows); the light backward launches no `wy` program there on either light path and its prep writes no `k * beta` (`bwd_prep_g8_noqg_nokb`); `None` elsewhere |

`cake_kda_det_train_saved_bytes(S, H) = 256 * S * H` bytes (`Aqk` and `Akk`);
`cake_kda_det_train_saved_bytes(S, H, num_docs, save_mode=...)` adds the tables and
the mode's extra tensors: for `"light"` (version 4) the fold's `qg`, `256 *
R * H` bytes on the internal rows (`R = 64 * NC_pad`), the segment-boundary
states, `3 * NSEG * H * 65536` bytes (`hseg` and the `seg_state` pair, FP32
`[128, 128]` per segment and head) on the segmented route (`H <= 8` outside the
short-pack serial band, and the
16-head rows of `sm_103a` / `sm_107a`) when `S >= 384 * NSEG`, and `w` / `u`,
`512 * R * H` bytes, on the rows whose light backward reads them from the
set (the paired serial 16-head rows of `sm_100a`; the segmented 16-head rows
of `sm_103a` / `sm_107a` above 32 (document, head) chains); for
`"tape"` the version-2 tensors
(768 B more per internal token-head plus the segment transfers).  The size
rule (`cake_backend.seg_states_saved(S, NSEG)`,
`SEG_SAVE_MIN_TOKENS_PER_SEG = 384`) saves the states exactly when they are
no larger than the `Aqk` / `Akk` set (`3 * NSEG * H * 65536 <= 2 * S * H *
256`).  With `NSEG = num_docs * P` and `P = clamp(ceil(4 * sm_count /
(num_docs * H)), 1, 64)`, at most `sm_count // H` (at most 38 with `num_docs *
H <= 4`; 37 on `sm_100a`), `NSEG * H` is at most `4 * sm_count` (that much for `num_docs * H >=
10` unless the per-SM cap binds, which brings it down to `num_docs *
sm_count`), so the states cost at most about `12 * sm_count * 64 KiB` (115 MiB
on a 152-SM device) independent of `S` (the token-aware rule's counts are at
most these, and its plan saves the states exactly when the occupancy plan
does), and the threshold is about 58k tokens
at `H = 4` (four documents), 29k at `H = 8`,
`384 * 38 * num_docs` tokens with at most four chains (14592 for one document
at `H = 1`, 58368 for four; `384 * 37 * num_docs` on `sm_100a`: 14208 and
56832) and `384 * 64 * num_docs` tokens where `P` is
capped at 64 (196608 for eight documents at `H = 1`); the contract's
performance shapes (`S` around 240k-260k tokens) all save, a pack of a few
thousand tokens does not.  The byte queries read `sm_count` (the current
device's when `None`) and the architecture (`arch`, else the current
device's; without a device the architecture-independent count of 38 and, for
the version-4 tensors, the first exported architecture's prep records).  Every
tensor of the set is allocated by the call that writes it: a saved set can go
to a backward on any workspace of the same problem.  A caller may keep only
`Aqk` / `Akk` (`tables=None`).  With `save_for_backward=False` the token-row
`Aqk` / `Akk` are not written (the `fwd_nosave` path: the forward's programs
read the internal copies) and the backward must replay (`saved=None`:
the table where the plan launches one, prep and intra recompute them).  From a version-2 set the backward
skips its recurrence recompute (WY still runs for `w`); from a version-4 set
with the states its recurrence recompute is pass 2 alone from `hseg` and the
reverse carry reads `seg_state[1]`; from a version-4 set without them or on
the replay path it recomputes the states, `h` and `v_new` in its workspace
(a set carrying `w` / `u` spares the WY launch too).
The gradients are bitwise the same on every path; the backward writes nothing
into the saved set.

### Choosing `save_mode`

`save_mode` trades saved-set memory against backward time. The choice is the
caller's; the default is `"light"`. `"light"` keeps `Aqk` / `Akk`, `qg` and,
where the size rule saves them, the segment-boundary states. Its backward
recomputes the recurrence, either in full (path `light`) or its second pass
alone from the saved states (path `light_states`, which is picked
automatically and is not a mode). `"tape"` keeps `Aqk` / `Akk` with the
forward's state tape `h` and `v_new` (768 B more per internal token-head)
and the segment transfers. Its backward skips the recurrence recompute.
Those 768 B leave the arena: a workspace sized with `save_mode="tape"` is
768 B per internal token-head smaller (12.6-17.1 % on the rows below in
0.2.1, 16.1-17.1 % in 0.2.2 by the byte queries) and
makes `"tape"` the default of the calls on it. The gradients are bitwise the
same in both modes (measured on every row below, both packages, the three
GPUs and every lower-memory arena option).

Without checkpointing, every layer holds its saved set until its backward,
so the saved-set change is paid once per layer. Under non-reentrant
`torch.utils.checkpoint` the forward keeps no saved set (see Workspace
below). The replayed forward writes it just before that layer's backward,
so it is live for one layer at a time.

| row (`D = 128`) | light path | saved set per layer (MiB), light -> tape | peak, step (%) | peak, ckpt step (%) | fwd time | bwd time | step time | ckpt step time |
|---|---|---|---|---|---|---|---|---|
| 16384 tokens, 3 docs, 4 heads | `light` | 32.3-32.8 -> 120.3-144.8 | +8.4 to +12.9 | +8.4 to +12.7 | 1.005-1.023 | 0.676-0.777 | 0.801-0.856 | 0.856-0.898 |
| 65536 tokens, 3 docs, 4 heads | `light_states` | 211.5-249.5 -> 312.3-338.3 | -6.0 to -5.3 | -6.0 to -5.3 | 1.028-1.054 | 0.966-0.986 | 0.990-1.007 | 1.001-1.017 |
| 239718 tokens (16313, 221356, 2049), 4 heads | `light_states` | 551.8-595.1 -> 992.8-1024.1 | -4.6 to -4.3 | -4.6 to -4.3 | 1.098-1.138 | 0.971-0.993 | 1.012-1.036 | 1.032-1.058 |
| 65536 tokens, 3 docs, 64 heads | `light` | 2052.0-2084.0 -> 4108.0-4140.0 | -4.1 to -3.9 | -4.1 to -3.9 | 1.058-1.106 | 0.931-0.981 | 0.968-1.013 | 0.989-1.026 |

* Measured with KDA 0.2.1 (CUDA 13.5.37 JIT build, torch 2.14.1) on B200
  (`sm_100a`, 148 SMs), GB300 (`sm_103a`, 152 SMs) and VR200 (`sm_107a`,
  212 SMs), with a caller-owned workspace and the default arena. Each cell is
  the range over the three GPUs and eight configurations: both packages,
  gate `g` and raw, and in-kernel Q/K L2 norm off and on. MiB is 2^20 bytes. The
  "ckpt step" is the forward under `torch.utils.checkpoint(use_reentrant=False)`
  and the backward: two forwards and one backward. Times are tape / light
  ratios of summed GPU kernel time (CUPTI), median of interleaved rounds,
  paired within one timing process; a ratio below 1 means tape is faster.
  Two identical arms differed by up to 3.1-4.1 % on B200 and GB300, and by
  up to 1.5 % (deterministic package) and 7.8 % (non-deterministic package)
  on VR200, so a ratio within a few percent of 1 is not a reliable
  difference. A serial control (one timing process per node, gate `g`, L2
  norm off) on the three GPUs reproduced the ratios (step 0.802-0.839 on the 16384-token row,
  0.968-0.993 at 64 heads).
* 16384-token row (the light backward recomputes the whole recurrence):
  tape made the step 14-20 % faster and the checkpointed step 10-14 % faster.
  It cost 88-112 MiB more saved set per layer and an 8-13 % higher peak.
  In 0.2.2 this pack takes the token-aware segment plan (15 segments per
  document instead of 37, 38 or 53), so tape saves fewer segment states: the
  saved set per layer is 32.3-32.8 -> 87.3-87.8 MiB on the three GPUs (byte
  query). Its peak and times were not measured again. The other rows keep
  their 0.2.1 plan.
* The other rows (segment states saved, or 64 heads): tape made the forward
  3-14 % slower and the backward 1-7 % faster. The step stayed within about
  ±4 %, which is no reliable gain. The checkpointed step, which runs the
  forward twice, was 0.989-1.058. The saved set per layer grew (at 64 heads
  it doubled, about 2 GiB more), while the peak fell 4-6 % because the arena
  is smaller. Without checkpointing, that growth is paid once per layer and
  the arena saving once per workspace.
* Other shapes: `cake_kda_det_train_saved_bytes(S, H, num_docs, save_mode=...)`,
  `cake_kda_det_train_workspace_bytes(S, num_docs, H, backward=True, save_mode=...)`
  and `cake_backend.memory_report(S, num_docs, H, save_mode)` give the memory
  of both modes. Times were measured only on the rows above.

### Workspace (`CakeKDADetWorkspace`)

A workspace is one arena (a `uint8` tensor) holding the internal-layout
intermediates of one `(S, num_docs, H)` problem; `cake_kda_det_train_forward` /
`cake_kda_det_train_backward` allocate only their outputs and the saved set when given one.
Without one, each call allocates its arena when it starts and frees it when it
returns, so no device memory outlives the call.  The host side of that
workspace (the plan, which `cake_backend.plan` caches per `(S, num_docs, H,
sm_count, arch)`, and the layout views) is kept per device, stream and arena
option, so a repeated problem costs the host about what a caller-owned
workspace costs.  The arena is not
initialized: every element a launch reads is written earlier in the same
call, so the content at allocation never reaches a result (`zero_init=True`
zero-fills it for diagnostics).  The autograd node of `cake_kda_det` holds a
caller's workspace only weakly: the backward runs in it while the caller
keeps it, and a workspace dropped after the forward (a per-call one, or any
workspace of a forward under non-reentrant `torch.utils.checkpoint`) is freed
at once, the backward then allocating its own; after a checkpointed forward
the node keeps no arena and no saved tensor alive.  Buffers whose
lifetimes within one call are disjoint share a slot: the lifetime tables
`cake_backend.SLOTS[mode]` (`fwd`, `bwd` for the saved-set paths, `replay`,
and their `*_tape` forms) list every occupant with its `[first write, last
read]` launch step, and `cake_backend.lifetime_table(mode)` renders them; a
backward workspace's arena is the larger of its saved-set and replay layouts.
`cake_kda_det_train_workspace_bytes(S, num_docs, H, backward=True, save_mode="light",
sm_count=None)` is the allocation (`sm_count` enters through the segmented
route's segment count; the current device's when `None`);
`cake_backend.memory_report(S, num_docs, H, save_mode)` gives the arena, the
saved set, the outputs and the per-boundary totals.  The backward holds no
chunk-layout copies of `q` / `k` / `v`: its kernels read the token rows.

Outputs and the saved set are fresh tensors of every call; nothing is kept in
the arena between calls (the pad rows every consumer reads are written in the
same call by their producer).  `backward=False` sizes the arena for the
forward layout only; `save_mode="tape"` sizes it for the tape layouts (smaller
arenas: `h` and `v_new` live in the saved set) and makes `"tape"` the default
of the calls on it.  A workspace serves one gate mode (`CakeKDADetWorkspace.gate`,
from its plan; `use_gate_in_kernel=True` in `cake_kda_det_train_workspace` makes a
raw-mode one); a call in the other mode is refused with `ValueError`.

### Lower-memory arena (`CakeKDADetArena`)

The lower-memory arena option, off by default, shrinks the arena of a
backward workspace; the gradients stay bitwise the same.
`cake_kda_det_train_arena(lean=False, tail_passes=1, batch_tokens=None,
max_docs_per_batch=None)` in `cake_pplx/cake_kda_det_train.py` returns a `CakeKDADetArena`, a
frozen dataclass with those four fields (`tail_passes >= 1`; `tail_passes > 1`
implies `lean=True`; the two batching fields are described below), which
`cake_kda_det_train_workspace(...)`, `cake_kda_det_train_workspace_bytes(...)`,
`cake_kda_det_train_forward`, `cake_kda_det_train_backward` and `cake_kda_det` take as the keyword-only
`arena=`.  `None` takes the workspace's option (off without one); an option
different from a given workspace's is refused with `ValueError`.  A workspace
keeps its option as `arena_option` (its `arena` stays the `uint8` tensor).
The autograd node of `cake_kda_det` records the option, so a backward that
allocates its own workspace (after a per-call forward, or a forward under
non-reentrant `torch.utils.checkpoint`) uses the same one.  The forward's
layout is the same under every option and smaller than the lean backward
layouts (2560 B per internal token-head against at least 2820 in the light
form), so the option changes nothing about the forward or the saved set.

```python
arena = cake_kda_det_train_arena(lean=True, tail_passes=4)                # lean layouts, four tail passes
nbytes = cake_kda_det_train_workspace_bytes(S, num_docs, H, arena=arena)  # the arena it allocates
ws = cake_kda_det_train_workspace(S, num_docs, H, device, arena=arena)    # caller-owned, reused
out = cake_kda_det(q, k, v, g, beta, cu_seqlens, workspace=ws)      # the default arena's gradients, bitwise
```

`lean=True` sizes a backward workspace for the saved-set paths alone: the
layouts `bwd_lean` / `bwd_tape_lean` (`cake_backend.LEAN_MODES`) take the
place of the larger of the saved-set and replay layouts and drop the replay
prep's internal `dout` copy (`do_int`).  Such a workspace serves no checkpoint
replay: `cake_kda_det_train_backward` with `saved=None` raises `ValueError` on it.
`torch.utils.checkpoint` is unaffected, since the node's backward always reads
the recomputed saved set, never the replay path.  A lean arena also refuses
the flag-off rows whose backward dispatches the separate dA / dv program `dav`
(9 to 15 heads) with `ValueError` when a backward workspace is built and in
the byte queries; it serves every other head count in 1..128.  In the
in-kernel Q/K L2 norm modes every backward launches `dav` (the `dav_l2n*`
records, which write `dAqk` alone), and a lean arena serves those rows too:
its layouts of two or more passes hold that whole-sequence `dAqk` instead of a
per-pass one, 256 B more per internal token-head (3076, tape 2308, from four
passes on).  The flag-off backward of the 1- to 8-head packs of the short-pack
serial band (`cake_jit.SERIAL_SHORT`, see Kernel structure) launches `dav`
too (`dav_serial*`: `dAqk` alone from `dout` and `v_new`, one CTA per chunk
pair), and a lean arena serves those packs as well: with two or more passes
it launches no `dav`, and each range's fused gradient runs its `davq` form
(`dqkg_davq*`, the fused gradient that also forms `dAqk` from `dout` and
`v_new`, as on the segmented route) into the per-pass `dAqk` (below); the
adjoint recurrence reads no `dAqk` (`cake_backend._lean_davq_tail`).  So on
the band's packs the lean arena
runs the band's serial plan, as the default arena does, with the default
arena's results bit for bit, and no lean arena of a band pack is larger than
the lean arena of the same pack on 0.2.3's segmented plan (below).

`tail_passes = B` runs the chunk-parallel tail stages of the backward (the
fused gradient `dqkg`, the GLM intra program and, on `sm_100a` in the default
gate mode, the gate epilogue `gate_epilogue`: the last launch steps of the backward's
lifetime tables) once per range of `ceil(NC_pad / B)` chunks.  Each pass takes views of the
whole-sequence buffers (`gk`, `v_new`, `dv2`, `beta_int`, the `h` / `dh`
tapes) offset to the range's first chunk, the range's slices of the chunk
tables and the per-pass buffers (`dq_f`, `dk_f`, `dg_f`, `db_f`, `dAkk`,
`dAqk` and, on `sm_100a` in the default gate mode, the gate epilogue's `dg_int`,
`db_int`), which are sized for one range; the token tensors
(`q`, `k`, `v`, `dout`, the saved `Aqk` / `Akk`, the gradients) are passed
whole, every kernel reaching them through the absolute `chunk_bos` offsets.
In raw gate mode the per-call parameter partials are offset to the range's
first chunk too, and `param_finalize` runs once after the last range.
On the short-pack serial band's packs a range holds an even number of chunks,
`ceil(NC_pad / B)` less one where that is odd (more ranges than passes), or one
chunk where `ceil(NC_pad / B)` is one (`cake_backend._range_chunks`), and each
range's fused gradient is `dqkg_davq*`, which forms the range's `dAqk` from the
whole `dout` and the offset `v_new` into the per-pass `dAqk` (from its first
row) with the same tiles in the same order as `dav_serial*`, so that `dAqk` is
bitwise the default's.
The same kernels address the same bytes as in one pass (on the band's packs
the fused gradient's `davq` form writes the range's `dAqk` bits of the
default's `dav_serial*` launch, into the per-pass buffer), so the gradients are
bitwise those of the default arena; the cost is one more launch per tail stage
for every range after the first (`B - 1` outside the band's packs), and the
speed lost to their smaller grids.

Sizes are in bytes per internal token-head (one of the `R = 64 * NC_pad`
padded rows times one head), plus, on the segmented route, FP32 state blocks
of `block = NSEG * H * 64 KiB` each.  A default backward workspace takes the
larger of the saved-set layout (4360; tape 3592) and the replay layout (4488;
tape 3720); one lean pass gives
`4108 * R * H + max(0, 3 * block - 256 * R * H)` bytes (tape 3340), the three
state blocks sharing a slot of 256 B per internal token-head as in the
default layouts.  From two passes on the whole-sequence set is 2820 (tape
2052) and the per-pass set, 2568 B per internal token-head of one range, is
packed first-fit into the two whole-sequence slots that are dead before the
tail (`qg` / `kg`, 512, and `w`, 256); the rest goes to an overflow slot
shared with the state blocks.  Two passes give
`2820 * R * H + max(3 * block, 516 * R * H)` (3336; tape 2568), four or more
`2820 * R * H + 3 * block + slack` (tape: 2052 in place of 2820), where
`slack` is the ceil slack of the last range (the per-pass buffers are sized
for `R_b = 64 * ceil(NC_pad / tail_passes)` rows; it is zero when
`tail_passes` divides `NC_pad`); passes above four buy nothing more.  On
`sm_103a` / `sm_107a`, where the GLM intra program hosts the gate epilogue, and
in raw gate mode on every architecture, its inputs
`dg_int` (512 B) and `db_int` (4 B) leave the lean layouts: one
pass gives 4104 (tape 3336), the per-pass set is 2052 and two passes give
`2820 * R * H + max(3 * block, 258 * R * H)` (3078; tape 2310); the default
layouts are unchanged (the two buffers share slots there).  Against the
default's 4488 the light constants are about 8 % (one pass), 26 % (two
passes; 31 % on `sm_103a` / `sm_107a`) and 37 % (four or more) smaller.  The table
gives the constants (`sm_100a` in the default gate mode; `sm_103a` / `sm_107a`
and the raw gate mode where they differ);
the state blocks and the slack come on top where the formulas say so:

| arena | light: B per internal token-head | tape: B per internal token-head | checkpoint replay (`saved=None`) |
|---|---|---|---|
| default (`CakeKDADetArena()`) | 4488 | 3720 | yes |
| `lean=True`, one pass | 4108; 4104 | 3340; 3336 | no |
| `tail_passes=2` | 3336; 3078 | 2568; 2310 | no |
| `tail_passes >= 4` | 2820 | 2052 | no |

In the in-kernel Q/K L2 norm modes the layouts of two or more passes add the
whole-sequence `dAqk` (256 B per internal token-head) and drop it from the
per-pass set: 3076 (tape 2308) from four passes on, and `arena_floor` takes
3076 (tape 2308) in place of 2820 (2052).  The default and one-pass lean
layouts hold a whole `dAqk` in every mode.  On the short-pack serial band's
packs (the serial route at 1 to 8 heads: no state blocks) the layouts of two
or more passes keep the per-pass set above, `dAqk` included, over the band's
ranges (`R_b = 64 * L`, `L` the range length above, never more than
`ceil(NC_pad / B)`), with `dAqk` over whole chunk pairs (two chunks where `L`
is one).  No such arena is larger than the arena of the same pack, or document
group, on 0.2.3's segmented plan, which has the same whole-sequence set, the
per-pass set over `ceil(NC_pad / B)` chunks and the overflow slot shared with
three state blocks of at least one segment: the first-fit overflow does not
grow with fewer rows per range, and where a range is one chunk the whole
per-pass set with its two-chunk `dAqk` (at most 2824 B per row of one chunk,
180736 B per head) is smaller than three state blocks of one segment (196608
B per head).  That holds unbatched, under the batched option's bound of every
group and for the exact groups of `doc_lengths` (each group against its own
0.2.3 blocks), at every number of passes.  For example (`sm_100a`, 8 heads,
8161 + 31 x 1 tokens, `batch_tokens=8161`, four passes, largest group the
8161-token document, 130 chunks): 187699200 B against 192417792 B in 0.2.3.

The byte queries take the option too: `cake_kda_det_train_workspace_bytes(..., arena=)`
and `cake_backend.workspace_bytes(..., arena=)` give the configured arena for
any `tail_passes`, and `cake_backend.memory_report(..., arena=)` adds the
fields `lean`, `tail_passes`, `arena_bwd_default`, `arena_bwd_configured`,
`arena_fwd_configured` and `arena_floor` (`2820 * R * H + 3 * block`; 2052 in
place of 2820 for the tape forms) and recomputes its totals with the
configured backward arena (the replay total keeps the default's).
`cake_backend.lifetime_table(mode, tail_passes, plan=)` renders the lean
layouts: their per-pass rows carry `unit="R_b*H"`, and from two passes on a
`plan` is required, since the packing depends on the problem's geometry.  The
context-parallel (KCP) entry points do not take the option in this version.

#### Document groups (`batch_tokens`)

`cake_kda_det_train_arena(batch_tokens=B, max_docs_per_batch=M)` (`M` optional and
needs `B`) runs the forward and the backward over groups of whole, contiguous
documents of at most `B` tokens and `M` documents each, one group after
another, in an arena sized for the largest group instead of the whole pack.
`cake_backend.doc_batches(doc_lengths, B, M)` is the partition: greedy from the
first document; a zero-length document joins the group before it; a document
longer than `B` is refused, so the budget's floor is the longest document.  The
calls then take `doc_lengths`, the documents' token counts as host integers in
`cu_seqlens` order (`len == num_docs`, `sum == S`): the host reads no tensor,
so `cu_seqlens` cannot supply them, and a device-side comparison trips an
asynchronous assertion when the two disagree.  `cake_kda_det_train_workspace(...,
arena=, doc_lengths=)` and `cake_kda_det_train_workspace_bytes(..., arena=,
doc_lengths=)` size the arena for the exact groups; without `doc_lengths` the
arena takes the bound of every group, `64 * even(ceil(min(B, S) / 64) +
num_docs)` internal rows and the whole problem's segment count, at most
`num_docs` chunks and `(num_docs - N_b) * P` state blocks above the largest
group's.  The autograd node records `doc_lengths` with the option, so a
backward that allocates its own workspace is sized for the exact groups too.

Each group runs the whole problem's launch list through a view of the arena
(`CakeKDADetWorkspace.batch_view`): the group's slice of `cu_seqlens`; the group's own
tables (the segmented route's forward intra program writes them, the row's
table program otherwise, one more launch per group on the backward, whose
saved tables describe the whole problem); the whole token tensors and
gradients (every program reaches the tokens through the absolute `chunk_bos`
offsets of its tables); the group's slices of a saved `h` / `v_new` tape; and
its state blocks, recomputed in the view on the `light` and `replay` paths,
taken from the saved `hseg` / `seg_state` / `seg_m` by chain rank on
`light_states` and `tape`, and written back when the forward saves them.  The
host ranks the chains from `doc_lengths` by the tables' rule (chunk count,
most first, ties in document order), so a group whose blocks are one run of
the saved ones reads views of them and its forward carry writes the saved
`hseg` directly (the offsets / transfers are contiguous copies); a group whose
blocks are not one run gathers and scatters them by index.  The records, the
segment count per document (`P`, with the
non-proportional block table) and the saved set are the whole problem's; the
saving forward therefore writes the whole problem's tables once with the
saved-set paths' table program (`table_v3` / `table_v2`) before its groups.
The views share the arena, the `eye` / `flags` buffer and one epoch counter
(the overlap pair's release flags are stamped with the epoch).  The results
are bitwise the whole problem's with one caveat: the paired WY programs
(`wy_fwd`, `wy_bwd`) load the two chunks of a pair into one operand and
accumulate `0 * partner` for the other chunk's rows, so an exactly-zero entry
of `u` / `w` in a chunk whose pair partner changed (a group starting at an odd
chunk, or a pad partner) may change sign; the package's tests compare bit
patterns on rows built for this case.  The option refuses the rows whose block
table gives the documents proportional segment counts (`num_docs * H <= 4` on
the segmented route: a group of fewer documents would change every document's
segments) and, on a lean workspace, the checkpoint replay (`saved=None`); a
batched workspace that is not lean runs the replay group by group.  With
`tail_passes = B` the arena is sized for the largest group (over `doc_lengths`,
or the bound of every group) at `B` passes, and each group runs its tail in the
fewest passes `b <= B` whose lean layout at the group's geometry fits that arena
(`b = 1`: the one-pass lean layout): each tail stage launches once per range of
`ceil(NC_pad / b)` chunks instead of `ceil(NC_pad / B)`, with the same gradients
bit for bit and the same arena bytes.  `b` is the `tail_passes` of the group
view the backward runs: `CakeKDADetWorkspace.batch_view(group, tape=True)` (at the
group's `NC_pad_tape`) where the call reads slices of a saved tape or of the
saved `qg` / `w` / `u`, else `batch_view(group)`.  The costs
per group are a table launch, the gathers of a group whose blocks are not one
run (at most three state blocks per segment of the group, within
`batch_scratch` of `memory_report`) and the smaller grids; the serial route's
chains of different groups run one group after another.

```python
arena = cake_kda_det_train_arena(lean=True, tail_passes=4, batch_tokens=120_000)
ws = cake_kda_det_train_workspace(S, num_docs, H, device, arena=arena, doc_lengths=lengths)
out = cake_kda_det(q, k, v, g, beta, cu_seqlens, workspace=ws, doc_lengths=lengths)
```

`cake_backend.memory_report(..., arena=, doc_lengths=)` adds `batch_tokens`,
`max_docs_per_batch`, `arena_bwd_bound_batched` (the bound of every group),
`batches` (`(d0, d1, S, N)` per group), `largest_batch_rows`, `batch_scratch`
and `arena_floor_batched` (one document per group under the lean four-pass
layouts: `2820 * R_min * H + 3 * P * H * 64 KiB`, `R_min` the internal rows of
the longest document; 2052 for the tape forms).  `cake_backend.arena_for_budget(
plan, budget, doc_lengths=)` and `CakeKDADetWorkspace.for_budget(S, num_docs, H,
device, arena_budget_bytes=, doc_lengths=)` return the first option that fits a
byte budget: the default, lean, two tail passes, four, then four passes over
groups halving from half the pack down to one document per group (the rows
that refuse an option skip it).

## Kernel structure of one training step

The host resolves one plan per `(S, num_docs, H, sm_count, arch, gate, l2n,
segment_rule)`: which
record of each stage runs on each path and with which grid.  The paths are
`fwd` (the forward with `save_for_backward`: its programs read the saved
`Aqk` / `Akk` token rows where a form for them ships and the intra program
writes no internal copies there), `fwd_nosave` (the forward without a saved
set: the internal-row programs), and four backward paths: `light` (from a version-4 saved
set without the segment-boundary states: every serial problem, and a
segmented pack below the size rule), `light_states` (from a version-4 set that
carries them: the segmented route only), `tape` (from a version-2 set) and
`replay` (`saved=None`).  The state recurrence has two routes, chosen by the
head count, the architecture and, in the short-pack serial band below, the
pack: the serial walk over each document's chunk chain for `H > 8` and for
the band's packs (the "64-column form" with two CTAs per document and head
when `num_docs * H * 4 > 4 * sm_count`, else the "32-column form" with four),
except the 16-head rows of `sm_103a` / `sm_107a`, which take the segmented
route (`cake_jit.SEGMENTS["plan_heads_by_arch"]`), and the segmented route
for `H <= 8` outside the band (and those rows): every document is cut into `P`
chunk-aligned
segments (`NSEG = num_docs * P` pseudo-sequences described by the block table
`seg_table`) with `P = clamp(ceil(4 * sm_count / (num_docs * H)), 1, 64)`, at
most `sm_count // H`, and at most 38 (37 on `sm_100a`) when `num_docs * H <= 4`
(the "few-chain" rows, which also take proportional segment lengths: `seg_arg =
-num_docs`); `cake_jit.SEGMENTS` holds the constants (`small_segments_by_arch`
the per-architecture few-chain counts).

That count `P_old` is the occupancy rule.  By default a plan takes the
token-aware rule (`cake_backend.plan(..., segment_rule="tokens")`,
`cake_jit.segment_route(..., num_tokens=S)`, constants in
`cake_jit.TOKEN_SEGMENTS`).  On B200 (`sm_100a` with 148 SMs), GB300
(`sm_103a` with 152 SMs) and VR200 (`sm_107a` with 212 SMs) with 4, 8 or 16
heads (16 heads take the serial route on `sm_100a`) it also reads the token
count `S`: a pack too short for the occupancy
plan to save the segment states (`S < 384 * num_docs * P_old`) takes `P_u =
max(P_ns, 12, ceil(S / 1408))` segments per document when `P_u < P_old`, where
`P_ns = S // (384 * num_docs) + 1` is the fewest that save no state either.
The block table keeps its form (uniform above four chains, proportional at or
below), so the saved set and the arena never grow, this rule never changes the
route (the short-pack serial band below does),
and every arena option, the batched one included, runs the same plan.  The
bounds come from GB300 measurements of the forward and backward kernel time
against the occupancy plan, on even and skewed packs (one document holding
most of the tokens), with 2k to 262k tokens.  Every slower uniform table on a
skewed pack had 8 or fewer segments per document; on the skewed packs of 16384
tokens the slower ones had segments of 1501 tokens or more, and 1334 was not
slower.  So the rule keeps at least 12 segments per document and segments of
at most 1408 tokens.  On B200 and VR200 the same constants were measured
against the occupancy plan: on B200 the 53 packs whose plan changes took
0.424-0.987 of the occupancy plan's forward kernel time and 0.606-0.999 of its
backward (54 timed rows); on VR200 71 of the 80 packs whose plan changes took
0.377-0.991 of the occupancy plan's forward kernel time and 0.586-1.006 of its
backward (72 timed rows).  These measured packs had no higher step or
checkpointed-step peak and no larger saved set (table below).  The other 9
VR200 packs whose plan changes, and 7 of the 53 on GB300, are 4-head packs of
at most 4096 tokens, which 0.2.2 kept on the occupancy plan; they are not in
these ranges or in the 0.2.2 table below (their measurement is the 0.2.3
table after it).  Other
architectures and SM counts (`sm_100a` with 152 SMs, `sm_107a` with 216
SMs), other head counts, and the serial route keep the occupancy rule.  On
VR200 the 16-head packs of 8193 to 16383 tokens keep it too
(`occupancy_bands_by_arch`): there the FP32
`qk_rstd` of the in-kernel Q/K L2 norm (1 to 2 MiB) can fill a free end that
the smaller arena leaves in a caching-allocator segment, which measured
491,520 B more memory above the live tensors at 12288 tokens in three
documents.  Only that pack was measured in that window; other changed packs
whose `qk_rstd` lies between 1 and 2 MiB may show the same effect.  The band
holds in every gate and L2 norm mode.  On GB300 and VR200 the token-aware plan
of 4096 tokens in two documents at 4 heads (case E of
`test_raw_gate_and_the_explicit_gate_meet_the_naive_tier`: 12 segments per
document instead of 38 or 53) gave the explicit gate's `dA_log` gradient a
median L2 error 1.0179 times FLA's, a miss of both references that
`tests/cake_naive_accepted.json` accepts, capped at the measured value.
`segment_rule="occupancy"` selects the occupancy rule everywhere; the
context-parallel package's local plans take it.  The records whose rules read
the segment count (`walk_ctas_*`, `segments_heads_*`) are selected at the
plan's count.

| GPU | packs whose plan changes | fwd time | bwd time | step time | ckpt step time | peak, step | peak, ckpt step | saved set per layer |
|---|---|---|---|---|---|---|---|---|
| B200 (`sm_100a`, 148 SMs) | 53 | 0.759 (0.424-0.987) | 0.899 (0.606-0.999) | 0.862 (0.551-0.996) | 0.836 (0.523-0.994) | -1.8 to 0.0 | -1.8 to 0.0 | 0.0 |
| GB300 (`sm_103a`, 152 SMs) | 46 of 53 | 0.862 (0.718-0.987) | 0.928 (0.812-0.995) | 0.905 (0.786-0.992) | 0.894 (0.767-0.989) | -1.6 to 0.0 | -1.7 to 0.0 | 0.0 |
| VR200 (`sm_107a`, 212 SMs) | 71 of 80 | 0.743 (0.377-0.991) | 0.892 (0.586-1.006) | 0.850 (0.502-0.996) | 0.833 (0.468-0.992) | -1.8 to 0.0 | -1.8 to 0.0 | 0.0 |

* Measured with KDA 0.2.2 against 0.2.1 (the occupancy rule) on B200 (CUDA
  13.5.37, torch 2.14.1+cu130), GB300 (CUDA 13.5.37, torch 2.14.1+cu130) and
  VR200 (CUDA 13.5.37, torch 2.14.1+cu130): each version in its own process on
  the same GPU, both packages, gate `g` and raw, and in-kernel Q/K L2 norm off
  and on.  Times are new / old ratios of summed GPU kernel time (CUPTI; eager,
  L2 flushed before every call), each version's value the median of its pooled
  inner-round medians over 10-15 rotated rounds (2 inner rounds per process);
  a ratio below 1 means faster.  Each time cell gives the median and the range
  over the timed rows of the changed packs: 54 rows on B200, 15 rows on GB300
  and 72 rows on VR200.  Timing processes per node at once: 4.  Two identical
  arms of the new version differed by up to 3.94 % on B200, 3.73 % on GB300
  and 2.36 % on VR200.  Memory columns: new minus old in MiB (2^20 bytes) of
  the allocator peak above the live tensors at the step and at the
  checkpointed step, and of the saved set per layer (the package's
  `memory_report`), with the default arena: 232 records of 116 packs on B200,
  192 records of 96 packs on GB300 and 304 records of 152 packs on VR200.
  B200 and VR200 were measured on pre-release builds whose plans and programs
  for the timed packs on that GPU equal this version's.  GB300 was measured on
  one whose programs equal this version's and whose plans do too, except on
  the 4-head packs of at most 4096 tokens: there it took the occupancy plan,
  and two of them (the 4096-token packs of three and of eight documents) were
  timed as packs whose plan does not change.
* The GB300 and VR200 rows cover 46 of the 53 and 71 of the 80 packs whose
  plan changes.  The other 7 and 9 are the 4-head packs of at most 4096
  tokens; the 0.2.3 table after the per-pack list below measures their
  token-aware plan.
* On B200, GB300 and VR200 the packs whose plan does not change run the same
  programs with the same bits as 0.2.1; on the changed packs of the table the
  deterministic package is bitwise identical from run to run (3 runs) and its
  outputs meet the accuracy rule of the family README.
* On VR200 three backward times of the changed packs were slower than in
  0.2.1 (gate `g`, L2 norm off): 16384 tokens in four documents with 16
  heads (non-deterministic package, 1.0022) and 16384 tokens in twelve
  documents, one of them 12009 tokens long, with 4 heads (1.0056
  deterministic, 1.0054 non-deterministic).  With one timing process per
  node, on another VR200 node, the twelve-document pack's backward was 0.78 %
  (deterministic) and 0.80 % (non-deterministic) slower.  The forward, the
  step and the checkpointed step of these packs were faster.
* In the same A/B, 38 time cells of packs whose plan does not change were
  slower than in 0.2.1 beyond the noise rule (outside the cell's A/A band and
  slower in every round), although these packs run the same programs with the
  same bits: 5 on B200 (0.06 to 0.13 %), 19 on GB300 (0.06 to 0.42 %) and 14
  on VR200 (0.05 to 0.27 %).  21 of them were also measured with one timing
  process per node (B200 and VR200 on another node of the same GPU).  None of
  the 4 B200 and 7 VR200 cells was slower there.  Of the 10 GB300 cells only
  the deterministic forward of 16384 tokens in one document stayed slower
  (0.18 to 0.21 %); that run also found the deterministic checkpointed step
  of the same pack and the non-deterministic backward of 239718 tokens (gate
  `g`, L2 norm off; 0.09 %) slower.  The other 17 cells were not measured
  with one timing process.  Per pack (`det` the deterministic package,
  `nondet` the non-deterministic one; % slower):

| GPU | tokens x documents : heads | gate | L2 norm | slower time cells |
|---|---|---|---|---|
| B200 | 65536x3:4 | raw | off | fwd det 0.13, bwd det 0.11 |
| B200 | 65536x3:4 | raw | on | fwd nondet 0.13, step nondet 0.13 |
| B200 | 239718x3:4 | raw | off | bwd det 0.06 |
| GB300 | 16384x1:4 | `g` | off | fwd det 0.28, bwd det 0.25 |
| GB300 | 65536x3:4 | `g` | off | bwd nondet 0.06 |
| GB300 | 65536x3:4 | `g` | on | bwd det 0.09 |
| GB300 | 65536x3:4 | raw | off | fwd det 0.15 |
| GB300 | 65536x3:4 | raw | on | bwd nondet 0.42, step nondet 0.39, ckpt nondet 0.28 |
| GB300 | 239718x3:4 | `g` | off | fwd det 0.16, ckpt det 0.10 |
| GB300 | 239718x3:4 | raw | off | fwd nondet 0.14, bwd det 0.10 |
| GB300 | 239718x3:4 | raw | on | bwd nondet 0.38, step nondet 0.39, ckpt nondet 0.25 |
| GB300 | 261393x4:4 | `g` | off | bwd nondet 0.11 |
| GB300 | 16384x3:64 | `g` | off | fwd nondet 0.18 |
| GB300 | 65536x3:64 | `g` | off | fwd det 0.24 |
| GB300 | 65536x3:64 | raw | on | bwd nondet 0.34 |
| VR200 | 16384x1:4 | `g` | off | fwd det 0.21, bwd det 0.16, bwd nondet 0.27, step det 0.12 |
| VR200 | 65536x3:4 | `g` | off | fwd det 0.05, fwd nondet 0.20, ckpt nondet 0.12 |
| VR200 | 65536x3:4 | `g` | on | bwd det 0.22 |
| VR200 | 239718x3:4 | `g` | off | bwd det 0.12 |
| VR200 | 12288x3:16 | `g` | off | fwd nondet 0.13, step nondet 0.10, ckpt nondet 0.12 |
| VR200 | 16384x3:64 | `g` | off | bwd det 0.09, step det 0.09 |

0.2.3 gives the 4-head packs of at most 4096 tokens on GB300 and VR200 the
token-aware plan too (0.2.2 kept them on the occupancy plan).  Against 0.2.2:

| GPU | packs whose plan changes | fwd time | bwd time | step time | ckpt step time | peak, step | peak, ckpt step | workspace arena |
|---|---|---|---|---|---|---|---|---|
| GB300 (`sm_103a`, 152 SMs) | 7 | 0.661 (0.499-0.752) | 0.688 (0.590-0.815) | 0.660 (0.556-0.794) | 0.648 (0.532-0.783) | 0.0 | 0.0 | -58.5 to -19.5 |
| VR200 (`sm_107a`, 212 SMs) | 9 | 0.513 (0.321-0.910) | 0.654 (0.506-0.922) | 0.614 (0.429-0.917) | 0.583 (0.399-0.915) | 0.0 | 0.0 | -92.3 to -19.5 |

* Measured with KDA 0.2.3 against 0.2.2 on GB300 and VR200 (CUDA 13.5.37,
  torch 2.14.1+cu130) as the 0.2.2 table, with gate `g` and the L2 norm off,
  12 rotated rounds and one timing process per GPU: each time cell gives the
  median and the range over the timed rows of both packages, 14 on GB300 and
  18 on VR200.  Two identical arms of the new version differed by up to
  0.49 % on GB300 and 1.25 % on VR200, and every time cell was faster beyond
  that noise.  Memory columns: new minus old in MiB of the allocator peak
  above the live tensors at the step and at the checkpointed step, and of the
  default workspace arena, over 14 records on GB300 and 18 on VR200.  The
  deterministic package is bitwise identical from run to run (3 runs) on
  these packs.
* In the same A/B, four packs whose plan does not change (16384x3:4,
  8192x2:16, 16384x4:32, 32768x8:64) were within the noise in all 32 time
  cells on GB300, VR200 and B200, with no higher peak.  On B200 the 4-head
  packs of at most 4096 tokens keep the plan of 0.2.2; their 56 time cells
  were within the noise.

Since 0.2.4 the short-pack serial band below is checked before the token-aware
rule, so it overrides the 0.2.3 token-aware plan of the 4-head packs it covers
(those of at least 8 documents: 2 of the 7 GB300 packs and 4 of the 9 VR200
packs of the table above), which take the serial walk instead.

The short-pack serial band (`cake_jit.SERIAL_SHORT`; `segment_route` checks it
before the token-aware rule when it is given `num_tokens`) sends a segmented
pack to the serial walk on B200 (`sm_100a` with 148 SMs), GB300 (`sm_103a` with
152 SMs) and VR200 (`sm_107a` with 212 SMs) when it has at most 4096 tokens and
either 1 or 2 heads with at least 16 (document, head) chains or 4 or 8 heads
with at least 32 chains, or at most 8192 tokens, 4 or 8 heads and at least 32
documents.  On a pack of many short documents most segments of the segmented
route are empty or one chunk long, but its passes and carry cost about as much
as on one long document, while the serial walk costs about one chunk step per
chunk of the longest document.  The host sees only `S`, `num_docs` and `H`, so
the band holds where the worst packing of them, one document of
`S - num_docs + 1` tokens beside `num_docs - 1` documents of one token, was not
slower than the plan without the band on any of the three GPUs (table below).
At 16 chains on 4 or 8 heads an earlier VR200 run measured the backward 3.7 and
4.4 % slower (4093 + 3 x 1 at 4 heads, 4095 + 1 at 8 heads), so those packs
keep the segmented route.  At 8192 tokens the worst packs at 1 and 2 heads and
at 4 heads in 16 documents were slower (last three rows), so only 4 or 8 heads
with at least 32 documents take the band above 4096 tokens.  Inside the band
the deterministic package's bits change (each version gives the same bits from
run to run), the light saved set keeps its form (no pack of the band saves
segment states on the segmented route either), every arena option runs the
band's serial plan (a lean tail of two or more passes launches no
`dav_serial` and runs the fused gradient's `davq` form per range, see the
lower-memory arena above, so a lean arena gives the default arena's bits and is no larger
than 0.2.3's lean arena of the same pack or document group), and
`segment_rule="occupancy"` and the context-parallel package's local plans do
not take the band.

| worst pack (tokens : heads) | in band | B200 fwd / bwd / step / ckpt | GB300 fwd / bwd / step / ckpt | VR200 fwd / bwd / step / ckpt |
|---|---|---|---|---|
| 4093 + 3 x 1 : 8 | yes | 0.807 / 0.919 / 0.884 / 0.864 | 0.813 / 0.924 / 0.888 / 0.869 | 0.887 / 0.978 / 0.951 / 0.936 |
| 4089 + 7 x 1 : 4 | yes | 0.835 / 0.919 / 0.885 / 0.867 | 0.839 / 0.927 / 0.894 / 0.872 | 0.889 / 0.988 / 0.954 / 0.933 |
| 4089 + 7 x 1 : 2 | yes | 0.430 / 0.638 / 0.569 / 0.536 | 0.506 / 0.631 / 0.584 / 0.558 | 0.320 / 0.634 / 0.489 / 0.433 |
| 4081 + 15 x 1 : 1 | yes | 0.437 / 0.642 / 0.577 / 0.546 | 0.514 / 0.634 / 0.585 / 0.563 | 0.318 / 0.614 / 0.475 / 0.423 |
| 4057 + 39 x 1 : 4 | yes | 0.710 / 0.738 / 0.727 / 0.720 | 0.711 / 0.736 / 0.727 / 0.721 | 0.585 / 0.691 / 0.652 / 0.629 |
| 4057 + 39 x 1 : 8 | yes | 0.472 / 0.510 / 0.499 / 0.494 | 0.463 / 0.504 / 0.493 / 0.486 | 0.593 / 0.639 / 0.624 / 0.616 |
| 3841 + 255 x 1 : 4 | yes | 0.459 / 0.535 / 0.513 / 0.501 | 0.458 / 0.532 / 0.511 / 0.499 | 0.444 / 0.499 / 0.483 / 0.474 |
| 8161 + 31 x 1 : 4 | yes | 0.757 / 0.804 / 0.792 / 0.784 | 0.771 / 0.801 / 0.790 / 0.785 | 0.833 / 0.909 / 0.887 / 0.875 |
| 8161 + 31 x 1 : 8 | yes | 0.688 / 0.716 / 0.707 / 0.704 | 0.685 / 0.703 / 0.702 / 0.698 | 0.810 / 0.838 / 0.827 / 0.823 |
| 8065 + 127 x 1 : 4 | yes | 0.432 / 0.458 / 0.451 / 0.446 | 0.429 / 0.454 / 0.448 / 0.443 | 0.413 / 0.440 / 0.432 / 0.427 |
| 8177 + 15 x 1 : 4 | no | 0.876 / 1.054 / 1.003 / 0.979 | 0.990 / 1.050 / 1.034 / 1.023 | 0.929 / 1.147 / 1.066 / 1.032 |
| 8161 + 31 x 1 : 2 | no | 0.842 / 1.046 / 0.996 / 0.967 | 0.946 / 1.091 / 1.041 / 1.012 | 0.795 / 1.132 / 0.996 / 0.935 |
| 8161 + 31 x 1 : 1 | no | 0.879 / 1.160 / 1.066 / 1.024 | 0.986 / 1.196 / 1.124 / 1.084 | 0.727 / 1.083 / 0.940 / 0.876 |

* Serial walk / the plan without the band (0.2.3's plan), summed GPU kernel
  time (CUPTI; eager, L2 flushed before every call), each variant in its own
  process on the same GPU, 4 rounds, gate `g`, L2 norm off, CUDA 13.5.37 and
  torch 2.14.1+cu130; each cell the larger ratio of the deterministic and the
  non-deterministic package.  Two processes of the plan without the band
  differed by at most 1.95 %.  The other worst packs measured in the band took
  0.53 to 0.84 at 1 or 2 heads (48 to 256 chains, 4096 tokens) and 0.47 to 0.87
  at 4 or 8 heads (40 to 64 documents, 8192 tokens).  Outside it, 8145 + 48 x 1
  at 1 head (all three GPUs) and 8152 + 40 x 1 at 2 heads (VR200) were slower
  too (backward up to 1.16).

0.2.4 gives the short-pack serial band's packs the serial walk (0.2.3 ran them
on the segmented route) and serves them under every arena option.  Against
0.2.3:

| GPU | packs whose plan changes | fwd time | bwd time | step time | ckpt step time | peak, step | peak, ckpt step | workspace arena |
|---|---|---|---|---|---|---|---|---|
| B200 (`sm_100a`, 148 SMs) | 18 | 0.431 (0.197-0.836) | 0.609 (0.313-0.923) | 0.548 (0.270-0.889) | 0.518 (0.252-0.870) | 0.0 | 0.0 | -132.0 to -63.5 |
| GB300 (`sm_103a`, 152 SMs) | 18 | 0.459 (0.224-0.850) | 0.600 (0.304-0.928) | 0.554 (0.269-0.895) | 0.529 (0.254-0.876) | -0.1 to 0.0 | -0.1 to 0.0 | -132.0 to -63.5 |
| VR200 (`sm_107a`, 212 SMs) | 18 | 0.359 (0.153-0.885) | 0.603 (0.295-0.984) | 0.481 (0.228-0.949) | 0.433 (0.202-0.934) | 0.0 | 0.0 | -180.0 to -63.5 |

* Measured with KDA 0.2.4 against 0.2.3 on B200, GB300 and VR200 (CUDA
  13.5.37, torch 2.14.1+cu130) as the 0.2.2 table, with gate `g` and the L2
  norm off, 12 rotated rounds and one timing process per GPU: each time cell
  gives the median and the range over the timed rows of both packages, 36 on
  each GPU.  The 18 packs (tokens x documents : heads; `skew`: one document of
  0.733 of the tokens among them; `L+nx1`: one document of L tokens beside n
  of one token): 4096x8:4, 4096x16:4, 4096x32:4, 4096x16:1, 4096x16:2,
  4096x16:8, 4096xskew16:4, 2048x16:4, 4093+3x1:8, 4089+7x1:4, 4089+7x1:2,
  4081+15x1:1, 8192x32:4, 8192x64:4, 8192x32:8, 8192xskew32:4, 8161+31x1:4,
  8161+31x1:8.  Two identical arms of the new version differed by up to 0.72 %
  on B200, 1.16 % on GB300 and 2.70 % on VR200, and every time cell was faster
  beyond that noise.  Memory columns: new minus old in MiB (2^20 bytes) of the
  allocator peak above the live tensors at the step and at the checkpointed
  step, and of the default workspace arena, over 36 records on each GPU.  The
  deterministic package is bitwise identical from run to run (3 runs) on these
  packs.

* In the same A/B, the 6 packs whose plan does not change (4096x4:4, 4096x2:4,
  4096x1:4, 16384x16:4, 8192x16:4, 8192x31:4) gave the same deterministic bits
  as 0.2.3, with no higher peak and the same workspace arenas, on all three
  GPUs.  Of their 48 time cells per GPU, within the noise / faster / slower
  beyond the noise rule: 45 / 2 / 1 on B200, 43 / 4 / 1 on GB300 and 40 / 4 /
  4 on VR200; the slower cells (`det` the deterministic package, `nondet` the
  non-deterministic one; % slower): B200 8192x31:4 fwd det 0.25; GB300
  8192x31:4 bwd det 0.48; VR200 8192x16:4 fwd det 0.70, 8192x16:4 step det
  0.24, 8192x16:4 ckpt det 0.38, 8192x31:4 bwd det 0.15.

* With the lower-memory arena (`tail_passes` 2 and 4) the workspace arena of
  every changed pack was smaller than 0.2.3's: by 54.9 to 144.0 MiB on B200,
  63.4 to 144.0 MiB on GB300 and 63.4 to 192.0 MiB on VR200 (72 records on
  each GPU).  On 4081+15x1:1 and 4096x16:1 the allocator peak above the live
  tensors at the forward, the step and the checkpointed step was higher than
  0.2.3's by 0.46 MiB with 2 passes and 0.98 MiB with 4 passes on B200, 0.98
  MiB with 4 passes on GB300 and 0.98 MiB with 4 passes on VR200, while the
  arena of these records was 108.5 to 159.0 MiB smaller, so the arena plus the
  peak stayed below 0.2.3's on every record.  Timed with the default arena and
  `tail_passes` 2 and 4 on 4089+7x1:4 and 4096x16:4 (8 rounds), all 48 time
  cells were faster on B200, GB300 and VR200.

0.2.5 adds the proportional multi-document segmented rule (`cake_jit.PROP_SEG`,
checked after `SERIAL_SHORT` and before `TOKEN_SEGMENTS`).  On B200 (`sm_100a`,
148 SMs), GB300 (`sm_103a`, 152 SMs) and VR200 (`sm_107a`, 212 SMs), a
segmented pack of 16 to 256 documents at 1, 2, 4 or 8 heads outside
`occupancy_bands_by_arch` takes `P = max(2, S // (384 * num_docs) + 1)` segments
per document on average with the proportional block table (`proportional = 1`,
`NSEG = num_docs * P`) whenever `P < P_old` and `num_docs * (P - 1) <= 80` (so
the longest document in any packing receives at most 81 segments, `P >= P_ns`
never flips `seg_save`, and `NSEG < NSEG_old` strictly shrinks the workspace
arena).  Batched arenas (`batch_tokens=...`) serve `PROP_SEG` packs with the
default arena's bits by computing the whole pack's proportional segment counts
on the host (`_prop_seg_counts`) and packing each document group's `seg_table`
into the host-to-device packing buffer, while few-chain proportional rows
(`num_docs * H <= 4`) keep refusing batching.  `segment_rule="occupancy"` and
the context-parallel packages' local plans do not take `PROP_SEG`.  Against
0.2.4:

| GPU | packs whose plan changes | fwd time | bwd time | step time | ckpt step time | peak, step | peak, ckpt step | workspace arena |
|---|---|---|---|---|---|---|---|---|
| B200 (`sm_100a`, 148 SMs) | 16 | 0.701 (0.364-0.818) | 0.782 (0.537-0.874) | 0.766 (0.471-0.841) | 0.757 (0.443-0.834) | 0.0 | 0.0 | -105.0 to -69.8 |
| GB300 (`sm_103a`, 152 SMs) | 16 | 0.756 (0.424-0.832) | 0.782 (0.516-0.875) | 0.777 (0.475-0.859) | 0.771 (0.456-0.851) | 0.0 | 0.0 | -108.0 to -69.8 |
| VR200 (`sm_107a`, 212 SMs) | 16 | 0.669 (0.284-0.831) | 0.787 (0.510-0.862) | 0.756 (0.401-0.821) | 0.744 (0.361-0.824) | 0.0 | 0.0 | -153.0 to -108.0 |

* Measured with KDA 0.2.5 against 0.2.4 on B200, GB300 and VR200 (CUDA
  13.5.37, torch 2.14.1+cu130) as the 0.2.4 table, with gate `g` and the L2
  norm off, 8-12 rotated rounds (11 on B200, 8-11 on GB300, 12 on VR200) and
  one timing process per GPU: each time cell gives the median and the range
  over the timed rows of both packages, 32 on each GPU (128 cells per GPU).
  The 16 packs: 8192x16:4, 8192x31:4, 8192xskew16:4, 8192xskew31:4,
  8177+15x1:4, 8162+30x1:4, 8192x32:2, 8161+31x1:2, 8192x16:1, 8177+15x1:1,
  8192x16:8, 8177+15x1:8, 16384x16:4, 16369+15x1:4, 16384x32:4, 16353+31x1:4.
  Two identical arms of the new version differed by up to 0.42 % on B200,
  1.12 % on GB300 and 0.73 % on VR200; all 128 time cells on every GPU were
  faster beyond that noise (geomean main / PR speedup: 1.4013x on B200,
  1.3713x on GB300 and 1.4747x on VR200).  Against FLA 0.6.0 on the same 16
  packs (128 cells per GPU), KDA 0.2.5 was faster on 126/128 cells on each GPU
  (geomean FLA / KDA: 2.0695x on B200, 2.0942x on GB300 and 2.2520x on VR200;
  all 112/112 cells at H >= 2 faster, including 8192x16:4 at 1.36-1.54x and
  8192x31:4 at 1.18-1.39x; only 8192x16:1 bwd was 0.953-0.987x of FLA while
  its fwd, step and ckpt all beat FLA).
* Memory columns: new minus old in MiB (2^20 bytes) of the allocator peak above
  the live tensors and of the workspace arena over default, `lean2` and `lean4`
  (96 records of the 16 packs per GPU): 0 memory increases on any record on any
  GPU (default and lean workspace arenas shrank by 69.8 to 105.0 MiB on B200,
  69.8 to 108.0 MiB on GB300 and 108.0 to 153.0 MiB on VR200; peak above live
  tensors stayed at 0.0 MiB delta).  The deterministic package is bitwise
  identical from run to run (3 runs) on all 16 packs and bitwise identical
  across default, `lean4` and `batch_tokens` arenas.
* In the same A/B (12 rotated rounds on each GPU), the 6 packs whose plan does
  not change (4096x16:4, 4096x4:4, 8192x8:4, 16384x4:4, 16384x128:4, 8192x2:16)
  gave the same deterministic bits as 0.2.4, 0 memory increases, and 48/48 time
  cells within the noise band (0 slower, 0 faster) on B200, GB300 and VR200.

0.2.6 adds the low-segment serial rule (`cake_jit.SERIAL_LOW_P`, checked after
`SERIAL_SHORT` and before `PROP_SEG`).  On B200 (`sm_100a`, 148 SMs), GB300
(`sm_103a`, 152 SMs) and VR200 (`sm_107a`, 212 SMs), whenever the occupancy
plan yields at most 2 segments per document (`P_old <= 2`, i.e.
`num_docs * H >= 2 * sm_count`) at 1, 2, 4 or 8 heads, the single-rank packages
take the serial walk (`("serial", 1, 0, 0)`) instead of 1- or 2-segment
recurrence, eliminating segment state blocks across both even and worst-case
packs (including long packs where occupancy saves segment states).
`segment_rule="occupancy"` and the context-parallel packages' local plans do
not take `SERIAL_LOW_P`.  Against 0.2.5:

| GPU | packs whose plan changes | fwd time | bwd time | step time | ckpt step time | peak, step | peak, ckpt step | workspace arena |
|---|---|---|---|---|---|---|---|---|
| B200 (`sm_100a`, 148 SMs) | 6 | 0.449 (0.373-0.551) | 0.518 (0.447-0.718) | 0.490 (0.442-0.667) | 0.476 (0.424-0.640) | -0.01 to 0.0 | -0.01 to 0.0 | -192.0 to -111.4 |
| GB300 (`sm_103a`, 152 SMs) | 6 | 0.445 (0.367-0.544) | 0.508 (0.445-0.709) | 0.483 (0.438-0.657) | 0.470 (0.419-0.630) | -0.01 to 0.0 | -0.01 to 0.0 | -192.0 to -151.7 |
| VR200 (`sm_107a`, 212 SMs) | 6 | 0.442 (0.387-0.542) | 0.532 (0.431-0.722) | 0.484 (0.428-0.667) | 0.471 (0.427-0.638) | -0.01 to 0.0 | -0.01 to 0.0 | -192.0 to -151.7 |

* Measured with KDA 0.2.6 against 0.2.5 on B200, GB300 and VR200 (CUDA
  13.5.37, torch 2.14.1+cu130) as the 0.2.5 table, with gate `g` and the L2
  norm off, 3-4 rotated rounds (4 on B200 and VR200, 3 on GB300) and one timing
  process per GPU: each time cell gives the median and the range over the timed
  rows of both packages, 12 on each GPU (48 cells per GPU).  The 6 packs:
  16384x128:4, 16257+127x1:4, 16384x64:8, 16321+63x1:8, 16384x256:2 and
  16384x512:1.  Two identical arms of the new version differed by up to 0.35 %
  on B200, 0.90 % on GB300 and 0.77 % on VR200; all 48 time cells on every GPU
  were faster beyond that noise (geomean main / PR speedup: 2.0110x on B200,
  2.0364x on GB300 and 2.0083x on VR200).  Against FLA 0.6.0 on the same 6
  packs (48 cells per GPU), KDA 0.2.6 was faster on all 48/48 cells on every
  GPU (geomean FLA / KDA: 1.8766x on B200, 1.8828x on GB300 and 1.9779x on
  VR200).
* Memory columns: new minus old in MiB (2^20 bytes) of the allocator peak above
  the live tensors and of the workspace arena over default, `lean2` and `lean4`
  (36 records of the 6 packs per GPU): 0 memory increases on any record on any
  GPU (workspace arenas shrank by 111.4 to 192.0 MiB on B200 and 151.7 to
  192.0 MiB on GB300 and VR200; peak above live tensors changed by -0.01 to
  0.0 MiB).  On GB300 `seg_save=True` probes (131072x128:4 and 131072x256:4,
  even and worst-case packs), serial beat occupancy 1.15-2.54x while reducing
  peak memory by 192.0 MiB.  The deterministic package is bitwise identical
  from run to run (3 runs) on all 6 packs and bitwise identical across default,
  `lean4` and `batch_tokens` arenas on light, tape and checkpoint replay.
* On 6 unchanged-plan control packs (4096x16:4, 4096x4:4, 8192x8:4, 8192x16:4,
  16384x4:4, 8192x2:16), all three GPUs gave the exact same deterministic bits
  as 0.2.5 (`xp_differ = 0`), 0 memory increases, and `r2r = PASS` (VR200 48/48
  within noise; B200 max ratio 1.0036x and GB300 max ratio 1.0029x under tight
  0.37 % / 0.58 % A/A bands).

0.2.7 upgrades all seven raw-gate and in-kernel Q/K L2-norm forward intra
programs (`fwd_intra_l2n` -> `e4f5e10a1079cf496ec7`, `fwd_intra_v37_l2n` ->
`d5f5ab31476998f7877c`, `fwd_intra_v14_l2n` -> `c8b04aaaa2caad75c29b`,
`fwd_intra_raw` -> `110b548d3e8140c5cf38`, `fwd_intra_v14_raw` ->
`bae4782c52bb3f15eb45`, `fwd_intra_raw_l2n` -> `930fca4d0b5eeeadaa68`, and
`fwd_intra_v14_raw_l2n` -> `e1aeabc88789bc1c5133`) in both the deterministic
and non-deterministic packages (and by inheritance both KCP packages) to
reduced-SMEM producer kernels (`det_train_v40..v46`).  Every output and
gradient tensor is bitwise identical to 0.2.6 (`VS base vs new: differ = 0` on
all measured rows on B200, GB300 and VR200), with zero workspace or peak memory
changes (`0.00 MiB` across `default`, `lean2` and `lean4`) and `r2r = PASS`.
Measured against 0.2.5 (`f14ff6cd`, unchanged on these 7 kernels from 0.2.6)
on B200, GB300 and VR200 across `16384x1:4` and `16384x4:4` in `g:l2n=1`,
`raw:l2n=0` and `raw:l2n=1` (CUDA 13.5.37, torch 2.14.1+cu130, 4 rotated rounds
per group, A/A median 0.05-0.12 %):

| GPU | `fwd` ratio (`new / base`) | `step` ratio (`new / base`) | `ckpt` ratio (`new / base`) | vs FLA 0.6.0 (`step` / `ckpt`) | Bitwise vs prior |
|---|---|---|---|---|---|
| B200 (`sm_100a`) | 0.957-0.976 (+2.5 to +4.5 %) | 0.986-0.993 | 0.980-0.989 (+1.1 to +2.0 %) | 2.07-4.66x faster | 420/420 `differ=0` |
| GB300 (`sm_103a`) | 0.961-0.970 (+3.1 to +4.0 %) | 0.987-0.994 | 0.982-0.988 (+1.3 to +1.9 %) | 2.09-4.66x faster | 100% `differ=0` |
| VR200 (`sm_107a`) | 0.943-0.976 (+2.5 to +6.1 %; 1 nondet `16384x1:4:raw:0` outlier 1.0063x / +0.8 us) | 0.983-0.997 | 0.978-0.996 (+0.4 to +2.3 %; same outlier 1.0011x) | 2.37-5.51x faster | 420/420 `differ=0` |

Forward (`fwd`): the chunk tables from `cu_seqlens` -- on the segmented route
up to 256 documents no table launch: the intra program `fwd_intra_v14`, launched
first, computes the layout in its prologue and writes the chunk tables and the
block table itself; above 256 documents `table` (one CTA) followed by
`seg_table` (the block table, one CTA); on the serial route `table_v2` (one CTA
per 256 chunks) up to 256 documents, else `table`; the intra program
(`fwd_intra_v14` on the segmented route up to 256 documents, `fwd_intra`
elsewhere: the intra-chunk
`Aqk` / `Akk` and, with `save_for_backward`, their token-row copies, and the
gated keys / queries of the GLM contract on the chunk layout, the chunk-final
gate row and the `v_new` pad rows: no separate prep launch); then the WY
representation and the recurrence, which also writes the output:

* serial, `H >= 32` (`sm_107a`: `H == 32` only): `fwdh_wy_rows` (on `fwd`,
  from the saved `Akk` / `Aqk` token rows) or `fwdh_wy` (on `fwd_nosave`)
  forms the WY representation itself, walks the chain and writes `out` (three
  launches);
* serial otherwise: `wy_fwd` (persistent grid of `min(NC_pad / 2 * H,
  sm_count)` CTAs over the chunk pairs; forms the gated values `v * beta` from
  the token rows) then `fwdh_o_v1` (64 columns) or `fwdh_o_v2` (32 columns),
  the documents longest first through the layout table's `seq_order` (four);
  on `fwd` the 32-column rows launch `wy_fwd_rows` (the backward's WY program
  on the saved `Akk`) and `fwdh_o_v2_rows` (`fwdh_v35`: the same recurrence
  reading the saved `Aqk`) and the intra program writes no internal `Aqk` /
  `Akk` copies; the 64-column rows do the same on `sm_107a` (`wy_fwd_rows` and
  `fwdh_o_v1_rows`: `fwdh_v35`'s 64-column build) and keep `wy_fwd` / `fwdh_o_v1`
  on both paths on `sm_100a` / `sm_103a`;
* segmented: `wy_fwd`, `fwdh_v3` pass 1 (every segment walked from zero and
  from the identity: the segment offsets and transfers, FP32 `[128, 128]`
  each; grid `2 * NSEG * H`), `seg_carry` (chains them within each document
  into the carried initial state of every segment; two CTAs per document and
  head, TF32 tensor-core products with FP32 accumulation; with at most two
  heads the two-level carry `seg_carry_v8` where its host rule admits the
  problem: the segments of every document in groups
  of `gsize`, each group's chain and the chain over the groups in one launch,
  the CTAs handing over through flag words in the identity buffer under a
  fresh epoch; `cake_jit.carry_choice` picks the group size minimising the
  critical path whose grid fits the device with every CTA resident and gains
  over the chain by more than the two hand-offs) and `fwdh_p3_o`
  (pass 2 from the carried states, writing the `h` / `v_new` tapes and `out`;
  grid `NSEG * H`) (five; seven above 256 documents, where `table` and
  `seg_table` run first).  On the rows whose pass-2 grid is at least 3.0
  waves of the device on `sm_100a` / `sm_103a` and 2.3 waves on `sm_107a`
  (`NSEG * H >= waves * sm_count`, and at most 8192 segment-heads) the carry
  and pass 2 are the overlap pair: `seg_carry_ov` releases one flag per
  segment, head and carry half as each carried state is stored, and
  `fwdh_p3_o_ov` (`fwdh_p3_o_ov_id` above two heads: the chain-major CTA
  order) is launched with the programmatic-stream-serialization attribute,
  starts while the carry runs and waits on its segment's flags (the flags live
  in the identity buffer, stamped with a per-call epoch; the same launch count,
  bitwise the same results).  On `fwd` those rows launch the token-row twins:
  `wy_fwd_rows` (the backward's WY program on the saved `Akk`) and
  `fwdh_p3_o_ov_rows` / `fwdh_p3_o_ov_id_rows` (the saved `Aqk`), and the intra
  program writes no internal `Aqk` / `Akk` copies.

With `save_mode="light"` and `S >= 384 * NSEG` the offsets / transfers and the
carried states go into the saved set's `seg_state` / `hseg` instead of the
workspace (the same launches).

Backward: the table programs (when the saved set carries none: `table_v3` on
the segmented route up to 256 documents; on the replay where the intra program
does not write them), the prep program (the gated keys / values of the GLM
contract and the chunk-final gate row on the chunk layout; no copies of `q` /
`k` / `v`, which the gradient kernels read on the token rows):
`bwd_prep_g8_noqg` on the light paths (the gated queries come from the saved
set), `bwd_prep_g8_noqg_nokb` on the light paths of the rows whose WY
representation is saved too (the paired serial 16-head rows of `sm_100a`, the
segmented 16-head rows of `sm_103a` / `sm_107a` above 32 (document, head)
chains: no `k * beta` either), `bwd_prep_g8`
on `tape` and `bwd_prep_g8_replay` on the replay (it also keeps a copy of
`dout` on the internal rows), on the replay the intra program (the internal
`Aqk` / `Akk`; on the segmented rows up to 256 documents `fwd_intra_v14` runs
before the prep and writes the tables the prep reads), then the recompute of
the states:

* serial 64-column form with `H >= 64` (`light` / `replay`): `fwdh_wy_bwd`
  forms the WY representation and walks the chain in one launch (no `wy`
  launch), and the adjoint `dhu_v1_wt` reads its transposed `w` tile;
* serial otherwise: `wy_bwd` (the saved `Akk` token rows; `wy_bwd_replay` the
  internal rows; no `wy` launch on the light path of the paired serial
  16-head rows of `sm_100a`, whose set carries `w` / `u`: the recompute and
  the adjoint read the saved tensors) then `fwdh_v1` (64
  columns; `fwdh_v1_sm107` on `sm_107a`), `fwdh_v2` (32 columns) or
  `fwdh_v2h` (its wider-tile build from 16 heads on `sm_100a` / `sm_103a`;
  `sm_107a` keeps `fwdh_v2`, its 16-head rows being segmented);
* segmented `light`: `wy_bwd`, `fwdh_v3` pass 1, `seg_carry`, `fwdh_p3`
  (pass 2); `light_states` from the saved `hseg`: pass 2 alone -- `fwdh_p3_wy`
  (the WY representation fused in; no `wy` launch) with at most 32 (document,
  head) chains, `fwdh_p3` after `wy_bwd` above; on the 16-head rows of
  `sm_103a` / `sm_107a` above 32 chains the set carries `w` / `u`: no `wy`
  launch on either light path, pass 1 / pass 2 and the adjoint read the saved
  tensors (`fwdh_v3`, `fwdh_p3`, `dhu_v3*_f`; the rows with at most 32 chains
  keep `fwdh_p3_wy` and the `_wt` adjoint forms);
* `tape`: `wy_bwd` only (the tapes hold the states);

then (with the in-kernel Q/K L2 norm off) `dav_serial` (`dA_qk` alone;
persistent grid over the chunk pairs) on the serial rows below 16 heads, and
no `dav` launch elsewhere (in the L2 norm modes a `dav_l2n*` record on every
row and the fused gradient's `davq` 0 build, which stores no `dA_qk`): the fused
gradient hosts `dA_qk` (`dqkg_davq`) on the serial rows from 16 heads and on
every segmented row, whose adjoint recurrence accumulates `dv` (on `sm_107a`
from 16 heads the fused gradient is its `_nohint` build: the same kernel with
the L2 prefetch and evict-first hints off, built for `sm_107a` alone); the adjoint recurrence
`dhu` (the state gradient `dh` and `dv2`: `dhu_v1` / `dhu_v1_wt` or `dhu_v2t`
on the serial forms; on the segmented route two launches around a reverse
`seg_carry` (`seg_carry_v8` on its rows), every form accumulating `dv1` itself: on the few-chain rows
`dhu_v3s_f` (two CTAs per segment and head; `dhu_v3s_f_wt` reads the
transposed `w` of `fwdh_p3_wy`), above four chains `dhu_v3_f` with TMA tapes
when `NSEG * H < 4 * sm_count` (`<=` at `H <= 4`) -- on `sm_103a` below that
bound `dhu_v3p_f`, the same recurrence prefetching the next chunk's tiles into
L2 in the launches that write no tapes -- else the register-tape
build `dhu_v3r_f` (their `_wt` forms behind `fwdh_p3_wy`, their `_replay`
forms on the replay)); `dqkg` (fused dq / dk / dg / dbeta partials and
`dA_kk`; `_davq` forms host `dA_qk`; `_int` forms read the internal rows on
the replay; persistent grid of `min(NC_pad * H, sm_count)` CTAs);
then the GLM intra program: `glm_intra_v14` on `sm_103a` and `glm_intra_v18`
on `sm_107a` (the intra-chunk terms, the GLM gate chain and the gate epilogue's
token-row `dg` / `dbeta` in one launch: no `gate_epilogue` stage there;
`glm_intra_v18` is the same program with every named-barrier slot an
immediate, so two of its CTAs share an SM on `sm_107a`) or `glm_intra` and
`gate_epilogue` (the token-row `dg` and `dbeta`) on `sm_100a`.  In raw gate
mode the intra program and the prep read the raw gate and activate it, the
GLM intra program is `glm_intra_raw` on every architecture (the raw gate's
`dg`, `dbeta` and the per-chunk parameter partials; no `gate_epilogue`), and
`param_finalize` closes the backward.

Launches per call (148 SMs; the table programs of a saved-set path count only
when the set carries no tables), on `sm_100a`:

| problem | `fwd` / `fwd_nosave` | `light` | `light_states` | `tape` | `replay` |
|---|---|---|---|---|---|
| 1 document, 16 heads (serial, 32-column form; the saved `w` / `u` spare the WY launch) | 4 | 6 | - | 6 | 9 |
| 4 documents, 16 heads (serial, 32-column form; the saved `w` / `u` spare the WY launch) | 4 | 6 | - | 6 | 9 |
| 4 documents, 64 heads (serial, 64-column form; fused forward and recompute) | 3 | 6 | - | 6 | 8 |
| 4 documents, 2 heads (segmented, 8 chains, `P = 64`; `seg_carry_v8`) | 5 | 11 | 8 | 8 | 12 |
| 1 document, 4 heads (segmented, 4 chains, `P = 37`) | 5 | 11 | 8 | 8 | 12 |

Every backward path of `sm_100a` launches the gate epilogue (the last launch
of the counts above).  On `sm_103a` the GLM intra program hosts it, one
launch fewer on every backward path, and the 16-head rows are segmented
(`P = 9`): 1 document, 16 heads (16 chains) 5 / 10 / 7 / 7 / 11; 4 documents,
16 heads (64 chains: the set carries `w` / `u`, no `wy` launch on the light
paths) 5 / 9 / 7 / 7 / 11; 64 heads 3 / 5 / - / 5 / 7; 2 heads and 4 heads
5 / 10 / 7 / 7 / 11 (`P = 38` at 4 heads).  On `sm_107a` the GLM intra
program (`glm_intra_v18`) hosts it as well (the registry ships
`gate_epilogue` for `sm_100a` alone), one launch fewer on every backward
path: 1 document, 16 heads (segmented, `P = 9`) 5 / 10 / 7 / 7 / 11; 4
documents, 16 heads 5 / 9 / 7 / 7 / 11; 64 heads 4 / 5 / - / 5 / 7 (its
64-column saving forward reads the saved token rows through `wy_fwd_rows` +
`fwdh_o_v1_rows`); 2 heads and 4 heads 5 / 10 / 7 / 7 / 11.

In raw gate mode no gate epilogue launches on any architecture and
`param_finalize` launches once at the end of every backward path (after the
last tail range and the last document group): the backward counts of
`sm_100a` are those above, the backward counts of `sm_103a` / `sm_107a` are
one higher, and the forward counts are the same in both modes.

The selection and grid rules are data in `cake_jit.MODULES` (`select_rule`,
`grid_rule`) and are evaluated by `cake_jit.select_record` / `launch_grid` /
`segment_plan` / `segment_args`; `cake_backend.plan(S, num_docs, H, sm_count,
arch)` resolves them once per problem into `Plan.records[path][stage]` (cached
on its arguments; `arch=None` takes the current CUDA device's architecture, or
the first exported one when no exported device is present), and
`Plan.launch_count(path)` is the launch count of each path (`"bwd"`: the
backward from the plan's own light saved set; the in-kernel Q/K L2 norm
fallback's replay counts `qk_l2norm` and no `qk_apply`, the launches it makes).

### Programs by stage

107 records naming 105 programs from 62 kernels, 17 of them the raw gate
mode's (`fwdh_v3` and `fwdh_p3` are
one program, the two passes of the segmented walk; `bwd_prep_g8_noqg` and
`bwd_prep_g8_noqg_nokb` are two keyword forms of one kernel, and the four
raw prep records four keyword forms of another; the records shipped
on some of the architectures only are `glm_intra_v14`, `glm_intra_v18`, `glm_intra`,
`gate_epilogue`, `fwd_intra_v37_l2n`, `glm_intra_v30_l2n`, `bwd_prep_g8_replay_saved_l2n`
(`sm_100a` / `sm_103a`) and the four `_nohint` records (`sm_107a`); `wy_bwd` and `wy_fwd_rows`
are one program, the WY representation from the saved `Akk` on the backward
and on the saving forward's overlap and paired serial rows; `fwdh_p3_o_ov`,
`fwdh_p3_o_ov_id` and their `_rows` twins are the only programs launched with
the programmatic-stream-serialization attribute).  Rules: "serial" `H > 8`
except the 16-head rows of `sm_103a` / `sm_107a`, and the short-pack serial
band's packs (`cake_jit.SERIAL_SHORT`), "segmented" `H <= 8` outside that band
and those rows; "64-column form" `num_docs * H * 4 > 4 * sm_count`,
"32-column form" otherwise; "few chains" `num_docs * H <= 4`.  The stages
`fwd_intra`, `bwd_prep`, `glm_intra`, `gate_epilogue` and `param_finalize`
(`cake_jit.GATE_STAGES`) select among the records of the call's gate mode
(a record's `gate`, `"g"` when absent): the raw mode's records are named
with a `_raw` suffix, take the rule of their default-mode twin and read the
raw gate in place of the activated one; every other stage launches the same
record in both modes.

| stage | records | dispatch |
|---|---|---|
| `table` | `table_v3`, `table_v2`, `table` | up to 256 documents one CTA per 256 chunks: `table_v2` on the serial route (forward, replay, and a saved-set path whose set carries no tables), `table_v3` on the segmented route (the block table too) on a saved-set path whose set carries no tables alone (the forward and the replay there launch no table program: `fwd_intra_v14` writes the tables); above, `table` (one CTA) on every path that builds the tables |
| `seg_table` | `seg_table` | segmented route above 256 documents, after `table` (below, `fwd_intra_v14` or `table_v3` writes the block table) |
| `fwd_intra` | `fwd_intra_v14`, `fwd_intra`; raw: `fwd_intra_v14_raw`, `fwd_intra_raw` | forward (the GLM prep's outputs too: `write_prep = 1`), and the replay (the intra-chunk rows alone); `fwd_intra_v14` on the segmented route up to 256 documents (the first launch of its call: it computes the chunk layout from `cu_seqlens` and writes the chunk tables and the block table), `fwd_intra` on the serial route and above 256 documents |
| `wy_fwd` | `wy_fwd`, `wy_fwd_rows` | forward, unless the fused recurrence (`fwdh_wy*`) runs; `wy_fwd_rows` (the saved `Akk` token rows, the `wy_bwd` program) on the overlap rows and the 32-column serial rows of `fwd` (on `sm_107a` its 64-column serial rows too), `wy_fwd` elsewhere |
| `wy` | `wy_bwd`, `wy_bwd_replay` | backward (`_replay` on the replay), unless a fused recompute forms the WY representation (`fwdh_wy_bwd*`, `fwdh_p3_wy`) or the light set carries `w` / `u` (the paired serial 16-head rows of `sm_100a`, the segmented 16-head rows of `sm_103a` / `sm_107a` above 32 chains: neither light path) |
| `fwdh` | `fwdh_wy`, `fwdh_wy_rows`, `fwdh_o_v1`, `fwdh_o_v1_rows`, `fwdh_o_v2`, `fwdh_o_v2_rows`, `fwdh_v3`, `fwdh_wy_bwd`, `fwdh_wy_bwd_replay`, `fwdh_v1`, `fwdh_v1_sm107`, `fwdh_v2`, `fwdh_v2h` | forward: serial `fwdh_wy_rows` (`fwd`: the saved token rows) / `fwdh_wy` (`fwd_nosave`) from 32 heads (`sm_107a`: at 32 only), else by form `fwdh_o_v1` (64 columns: `fwd_nosave`, and `fwd` on `sm_100a` / `sm_103a`) / `fwdh_o_v1_rows` (64 columns on `fwd` on `sm_107a`: `fwdh_v35` reading the saved `Aqk` token rows), `fwdh_o_v2` (32 columns, `fwd_nosave`) / `fwdh_o_v2_rows` (32 columns on `fwd`: `fwdh_v35` reading the saved `Aqk` token rows); segmented `fwdh_v3` pass 1 (both forward paths, `light`, replay). Backward recompute (`light`, replay): `fwdh_wy_bwd*` on the 64-column form from 64 heads, `fwdh_v1` (`fwdh_v1_sm107` on `sm_107a`) below, `fwdh_v2` / `fwdh_v2h` (from 16 heads on `sm_100a` / `sm_103a`; `sm_107a` keeps `fwdh_v2`, its 16-head rows being segmented) on the 32-column form |
| `seg_carry` | `seg_carry`, `seg_carry_ov`, `seg_carry_v8` | segmented route: between the forward passes (where pass 1 runs) and, in reverse, between the adjoint passes; `seg_carry_ov` (the release flags) on the forward paths of the rows with `NSEG * H >= 3.0 * sm_count` (`sm_100a` / `sm_103a`) or `>= 2.3 * sm_count` (`sm_107a`), at most 8192 segment-heads; on the other launches `seg_carry_v8` (the two-level carry; grid rule `carry_groups`) with at most two heads where `cake_jit.carry_choice` admits the problem, `seg_carry` elsewhere |
| `fwdh_p3` | `fwdh_p3_o`, `fwdh_p3_o_ov`, `fwdh_p3_o_ov_id`, `fwdh_p3_o_ov_rows`, `fwdh_p3_o_ov_id_rows`, `fwdh_p3_wy`, `fwdh_p3` | segmented pass 2: `fwdh_p3_o` on the forward paths (the output fused), `fwdh_p3_o_ov` / `fwdh_p3_o_ov_id` (PDL launch; the release order up to 2 heads, the chain-major order above) where `seg_carry_ov` runs on `fwd_nosave` and their token-row twins `fwdh_p3_o_ov_rows` / `fwdh_p3_o_ov_id_rows` (the saved `Aqk`) on `fwd`, `fwdh_p3_wy` on `light_states` with at most 32 chains (the WY representation fused), `fwdh_p3` otherwise (`light`, replay, `light_states` above 32 chains) |
| `bwd_prep` | `bwd_prep_g8_noqg`, `bwd_prep_g8_noqg_nokb`, `bwd_prep_g8`, `bwd_prep_g8_replay`; raw: the four `_raw` twins | backward; one CTA per chunk and head: `_noqg` on the light paths (the saved `qg`), `_noqg_nokb` on the light paths of the rows whose set carries `w` / `u` (the paired serial 16-head rows of `sm_100a`, the segmented 16-head rows of `sm_103a` / `sm_107a` above 32 chains: no `k * beta`), `bwd_prep_g8` on `tape`, `_replay` on the replay (it keeps the internal `dout` copy) |
| `dav` | `dav_serial`, `dav_serial_replay`; l2n: `dav_l2n`, `dav_l2n_wt`, `dav_l2n_wtk`, `dav_l2n_replay`, `dav_l2n_replay_wt` | flag-off: serial rows below 16 heads (`dA_qk` alone, no `dv1` output), except a lean tail of two or more passes on the short-pack serial band's packs (its fused gradient's `_davq` form hosts `dA_qk`); the `_replay` form on the replay; none elsewhere (the fused gradient hosts `dA_qk`).  In-kernel Q/K L2 norm modes: every backward path and row (`dA_qk` alone, from an FP32 `v_new` the program recomputes from `Akk`, `beta`, `v`, `w` and the `h` tape), reading `w` as the path's WY or recurrence program leaves it: `dav_l2n` / `dav_l2n_replay` behind `wy_bwd` / `wy_bwd_replay` or the saved `w`, the `_wt` forms behind `fwdh_wy_bwd*`, `dav_l2n_wtk` behind `fwdh_p3_wy` |
| `dhu` | `dhu_v1`, `dhu_v1_replay`, `dhu_v1_wt`, `dhu_v1_wt_replay`, `dhu_v2t`, `dhu_v2t_replay`, `dhu_v3_f`, `dhu_v3_f_wt`, `dhu_v3_f_replay`, `dhu_v3p_f`, `dhu_v3p_f_wt`, `dhu_v3p_f_replay`, `dhu_v3r_f`, `dhu_v3r_f_wt`, `dhu_v3r_f_replay`, `dhu_v3s_f`, `dhu_v3s_f_wt`, `dhu_v3s_f_replay` | serial 64-column form: `dhu_v1_wt*` behind the fused recompute (from 64 heads on `light` / replay), `dhu_v1*` otherwise; 32-column form: `dhu_v2t*`; segmented, two launches each, every form accumulating `dv1`: few chains `dhu_v3s_f` (`light`, `tape`), `dhu_v3s_f_wt` (`light_states`), `dhu_v3s_f_replay`; above four chains `dhu_v3_f*` (TMA tapes) when `NSEG * H < 4 * sm_count` (`<=` at `H <= 4`) -- on `sm_103a` `dhu_v3p_f*` (the form prefetching the next chunk's tiles) below `4 * sm_count` and `dhu_v3_f*` at the boundary alone -- else `dhu_v3r_f*`: the plain form on `light` / `tape` (and `light_states` above 32 chains), `_wt` on `light_states` with at most 32 chains, `_replay` on the replay |
| `dqkg` | `dqkg`, `dqkg_int`, `dqkg_davq`, `dqkg_int_davq`, `dqkg_davq_nohint`, `dqkg_int_davq_nohint`; l2n: `dqkg_l2n`, `dqkg_int_l2n`, `dqkg_nohint_l2n`, `dqkg_int_nohint_l2n` | backward; `_davq` from 16 serial heads, on every segmented row and per range in a lean tail of two or more passes on the short-pack serial band's packs (hosts `dA_qk`), `_int` on the replay; on `sm_107a` from 16 heads the `_nohint` builds of the two `_davq` forms (the L2 prefetch and evict-first hints off, built for `sm_107a` alone; the hinted builds elsewhere); reads `q` / `k` / `v` on the token rows.  In-kernel Q/K L2 norm modes: the `_l2n` records on every row (`dqkg_v18` built with `davq` 0: no `dA_qk`, which `dav` forms there; on `sm_107a` from 16 heads the `_nohint` ones) |
| `glm_intra` | `glm_intra_v14`, `glm_intra_v18`, `glm_intra` | backward; reads `k` / `q` on the token rows; `glm_intra_v14` on `sm_103a` and `glm_intra_v18` on `sm_107a` (the gate epilogue fused: they write the token-row `dg` / `dbeta` themselves; `glm_intra_v18` names every named-barrier slot with an immediate, so two CTAs share an SM on `sm_107a`), `glm_intra` on `sm_100a`; raw gate mode: `glm_intra_raw` on every architecture (the raw gate's gradient formed in its drain: it writes the token-row `dg` / `dbeta` and the per-chunk partials of `dA_log` / `ddt_bias`) |
| `gate_epilogue` | `gate_epilogue` | backward on `sm_100a` in the default gate mode (the GLM intra programs of `sm_103a` / `sm_107a` host it; none in raw gate mode) |
| `param_finalize` | `param_finalize` | raw gate mode alone: once per backward call on every path, after the last tail range and document group (grid rule `heads`: one CTA per head); `dA_log` / `ddt_bias` from the per-chunk partials of the real chunks |

## Context-parallel training (KCP)

The context-parallel entry points (`cake_pplx.cake_kda_det_train_kcp`) and
their package (`cake_pplx/_backends/cake_kda_det_train_kcp`: the plan, the
per-rank launch sequences, the KCP programs and their manifests) run the
chunk stages of this package at each rank's shape; see that package's
README.

## Layout of this package

* `cake_jit.py` -- the `MODULES` registry (one record per program: its
  `library` stem in `build.json`, the stage it fills and its variant, the
  selection and grid rules, the kernel-parameter -> logical-argument map and
  the argument plan of its `run` entry; the derived leaves `kernel_symbol`,
  `launch`, `arg_plan` and `logical` are rewritten by the export), the paths,
  the stage order, the optional stages and the segmented route's constants,
  the logical vocabulary, the loader glue (`library_name`, `load`, `specs_for_arch`) and
  `run_module(name, values, grid=, device_index=)`.
* `cake_build.py` + `build.json` -- the loader shared by every Cake-exported
  package (byte-identical copies) and this package's build manifest (schema
  `cake-build/1`): one entry per `<library>_<arch>` (the 105 programs on the
  architectures each ships on: 94 on all three; `glm_intra_v14`, `fwd_intra_v37_l2n`
  and `glm_intra_v30_l2n` on `sm_103a`; `glm_intra_v18` and the four `_nohint`
  programs on `sm_107a`; `glm_intra` and `gate_epilogue` on `sm_100a`;
  `bwd_prep_g8_replay_saved_l2n` on `sm_100a` / `sm_103a`: 294 entries, 97 on
  `sm_100a`, 98 on `sm_103a` and 99 on `sm_107a`) with its two translation units, digests, nvcc flags
  (`--use_fast_math`), closure digest and `aot/<name>.so` path.
  `cake_build.load_library(name)` loads the prebuilt library when `aot/` holds
  it and otherwise JIT-builds the entry through the JIT shim (`gen_jit_spec`,
  sources digest-verified first; `sm_107a` needs an nvcc that lists
  `compute_107`).  `aot/` is never tracked (`.gitignore`).
* `cake_backend.py` -- operand checks, the host plan, the arena workspace and
  its lifetime tables, the saved set, the forward and backward launch
  sequences, the autograd `Function` and the byte queries.
* `csrc/cake_ffi_checks.h` -- the TVM-FFI helper header the bindings include,
  shipped with the package so it compiles without another `csrc/` tree.
* `csrc/cake_kda_det_train_<digest>_{kernel,binding}.cu` -- the generated device
  and binding translation units of the 105 programs, shared by the
  architectures a program ships on (per-architecture lines under `#if
  __CUDA_ARCH__`) and compiled once per architecture.  The sources are identity-checked by the
  digests in `build.json`.

## Status

The registry holds the 107 records (105 programs) for `sm_100a`, `sm_103a` and
`sm_107a` (eleven of them on a subset of the architectures: see the programs by
stage), exported from the kernel snapshot named in the pull request.

Tests: `tests/experimental/test_cake_kda_det_train.py` (the backend suite: imports
only this package through `tests/cake/test_helpers/cake_package`; the registry and
plan tests run everywhere, the kernel tests skip without a compute capability
10.0 / 10.3 / 10.7 device) against the exact FP64 per-document recurrence of
`tests/experimental/test_helpers/cake_kda_det_train_reference.py`,
`tests/experimental/test_cake_kda_det_train_raw_gate_accuracy.py` (the raw gate
mode's accuracy against the activated-gate paths, both measured against the
FP64 reference) and `tests/experimental/test_cake_kda_det_train_api.py` (the
public entry points;
`tests/experimental/test_cake_kda_det_train_names.py` checks the previous names).
Benchmark: `benchmarks/bench_cake_kda_det_train.py`.  The context-parallel
path has its own package, `cake_pplx/_backends/cake_kda_det_train_kcp`.
