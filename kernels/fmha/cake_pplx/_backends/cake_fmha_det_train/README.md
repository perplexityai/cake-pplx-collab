# Cake deterministic dense multi-head attention backward (head dim 64 / 128, SM100 / SM103 / SM107)

Backend of `cake_pplx.cake_fmha_det_train`: the first-order backward of
dense multi-head attention, `(dq, dk, dv)` from BF16 `q [B, Sq, H, D]`,
`k`, `v [B, Skv, H, D]`, the forward's BF16 `out [B, Sq, H, D]` and FP32
natural-log `lse [B, H, Sq]`, and BF16 `dout [B, Sq, H, D]`, bitwise
reproducible from run to run.  Every operand and every gradient is contiguous
in that layout (the layout of FlashAttention and of cuDNN's SDPA with
`[B, S, H, D]` tensors).  `B`, `H`, `Sq` and `Skv` are run-time values: no
shape list, no recompilation, no device-to-host read, no synchronization.

The facade `cake_pplx.cake_fmha_det_train` is a stable API; this backend
package is experimental (no compatibility guarantee for its internal names).
SM100 (B200 / GB200), SM103 (B300 / GB300) and SM107 (R200) are the
supported architectures; another device raises `RuntimeError`.
Its libraries are loaded prebuilt from `aot/` when a builder compiled them
and JIT-built from the sources and flags `build.json` records otherwise.
The package reads no environment variable.

The family has a backward step only: no forward kernel and no autograd entry.
The caller brings `out` and `lse` from its own forward and calls the backward
from its own `torch.autograd.Function`.

## Opt-in

```python
from cake_pplx.cake_fmha_det_train import cake_fmha_det_train_backward

# q, out, dout: BF16 [B, Sq, H, D]; k, v: BF16 [B, Skv, H, D]; lse: FP32 [B, H, Sq] (natural log)
dq, dk, dv = cake_fmha_det_train_backward(
    q, k, v, out, lse, dout,
    softmax_scale=None,      # default D ** -0.5; must be the forward's
    causal=False,            # True: top-left mask, needs Sq == Skv
    dkv_fp32=False,          # True: dk and dv as FP32, unrounded; needs causal=True
)
```

## Variants and architectures

| Head dim | Mask | `sm_100a` | `sm_103a` | `sm_107a` | Records (pre / main / post, or one launch) |
|---|---|---|---|---|---|
| 128 | none | yes | yes | yes | `bwd_pre` / `bwd_main` / `bwd_post` |
| 128 | causal | yes | yes | yes | `bwd_pre` / `bwd_main_causal` / `bwd_post` |
| 64 | none | yes | yes | yes | `bwd_pre_hd64` / `bwd_main_hd64` / `bwd_post_hd64` |
| 64 | causal | yes | yes | yes | `bwd_pre_hd64` / `bwd_main_hd64_causal` / `bwd_post_hd64` |
| 128, delayed release | none | yes | yes | built, not routed | `bwd_pre` / `bwd_main_delayed` / `bwd_post` |
| 128, delayed release | causal | yes | yes | built, not routed | `bwd_pre` / `bwd_main_causal_delayed` / `bwd_post` |
| 64, delayed release | none | yes | yes | yes | `bwd_pre_hd64` / `bwd_main_hd64_delayed` / `bwd_post_hd64` |
| 64, delayed release | causal | yes | yes | yes | `bwd_pre_hd64` / `bwd_main_hd64_causal_delayed` / `bwd_post_hd64` |
| 128, turn scout | causal | yes | yes | built, not routed | `bwd_pre` / `bwd_main_causal_scout` / `bwd_post` |
| 64, turn scout | causal | yes | yes | built, not routed | `bwd_pre_hd64` / `bwd_main_hd64_causal_scout` / `bwd_post_hd64` |
| 128, delayed release, turn scout | causal | yes | yes | built, not routed | `bwd_pre` / `bwd_main_causal_delayed_scout` / `bwd_post` |
| 64, delayed release, turn scout | causal | yes | yes | built, not routed | `bwd_pre_hd64` / `bwd_main_hd64_causal_delayed_scout` / `bwd_post_hd64` |
| 128, pair route | none | yes | yes | yes | `bwd_pre` / `bwd_main_2cta` / `bwd_post_pair` |
| 128, pair route | causal | yes | yes | yes | `bwd_pre` / `bwd_main_2cta_causal` / `bwd_post_pair` |
| 128, FP32 dK / dV (`dkv_fp32=True`) | causal | yes | yes | yes | `bwd_pre` / `bwd_main_causal_dkvf32` / `bwd_post` |
| 64, FP32 dK / dV (`dkv_fp32=True`) | causal | yes | yes | yes | `bwd_pre_hd64` / `bwd_main_hd64_causal_dkvf32` / `bwd_post_hd64` |
| 128, delayed release, FP32 dK / dV (`dkv_fp32=True`) | causal | yes | yes | built, not routed | `bwd_pre` / `bwd_main_causal_delayed_dkvf32` / `bwd_post` |
| 64, delayed release, FP32 dK / dV (`dkv_fp32=True`) | causal | yes | yes | yes | `bwd_pre_hd64` / `bwd_main_hd64_causal_delayed_dkvf32` / `bwd_post_hd64` |
| 128, pair route, FP32 dK / dV (`dkv_fp32=True`) | causal | yes | yes | yes | `bwd_pre` / `bwd_main_2cta_causal_dkvf32` / `bwd_post_pair` |
| 128, one-launch route | none | yes | yes | yes | `bwd_fused` |
| 64, one-launch route | none | yes | yes | yes | `bwd_fused_hd64` |
| 128, one-launch route | causal | yes | yes | yes | `bwd_fused_causal` |
| 64, one-launch route | causal | yes | yes | yes | `bwd_fused_hd64_causal` |
| 128, one-launch route, longest walks first | none | yes | yes | yes | `bwd_fused_lpt` |
| 64, one-launch route, longest walks first | none | yes | yes | yes | `bwd_fused_hd64_k3v2_lpt` |
| 128, one-launch route, longest walks first | causal | yes | yes | yes | `bwd_fused_causal_lpt` |
| 64, one-launch route, longest walks first | causal | yes | yes | yes | `bwd_fused_hd64_causal_lpt` |
| 64, one-key-block route (`Skv == 128`) | none | yes | yes | built, not routed | `bwd_main_hd64_direct` |
| 128, planes route, `q_split` 1 | none | yes | yes | yes | `bwd_pre_dqplanes` / `bwd_main_2cta_dqplanes` / `bwd_post_dqplanes` |
| 128, planes route, one query tile | none | yes | yes | yes | `bwd_pre_dqplanes` / `bwd_main_2cta_dqplanes` / `bwd_post_dqplanes_slice16` |
| 128, planes route, `q_split` 2, 4 or 8 | none | yes | yes | yes | `bwd_pre_dqplanes` / `bwd_main_2cta_dqplanes_qsplit<S>` / `bwd_post_dqplanes_qsplit<S>` |

Every variant takes any head count `H >= 1` (the same `H` for `q` and
`k` / `v`) and query and key lengths that are positive multiples of 128 (the
pair route: key lengths that are multiples of 256).  Without the mask `Sq`
and `Skv` are independent; the causal mask needs `Sq == Skv`.

A call takes the planes route when `cake_jit.planes_variant` gives it a
variant (see [Planes route](#planes-route)); the router reads that region
first.  Any other call takes the one-launch route when `cake_jit.fused_record`
gives it a record: a call without the mask inside any piece of `FUSED_REGION[(arch, D)]`
in `cake_jit.py`, or a causal call inside any piece of
`FUSED_CAUSAL_REGION[(arch, D)]`; inside a piece of
`FUSED_LPT_REGION[(arch, D, causal)]` the record is `FUSED_LPT_OF[(D, causal)]`,
the same CTAs launched longest walk first (the same bits).  A call without
the mask outside the region but inside a piece of
`FUSED_LPT_BEYOND[(arch, D)]` (the CTAs and the longer sequence bounded from
above, `Skv` at least a multiple of `Sq`) takes that record too, in place of
its 1-CTA route; the non-deterministic package has no such piece.  Any other
call takes the one-key-block route when `cake_jit.direct_record` gives it the
record `bwd_main_hd64_direct`: head dimension 64, no mask, `Skv == 128`, an
architecture of `DIRECT_ARCHES` (`sm_100a`, `sm_103a`), and `B * H` CTAs that
fill the device's SMs: `B * H >= sms` and the `W = ceil(B * H / sms)` waves
at least three quarters full on average (`4 * B * H >= 3 * sms * W`), with
`sms` the SM count of the device.  The rule was measured on GB200 and GB300
(152 SMs); B200 (148 SMs) follows the same rule, unmeasured.  On `sm_107a`
the record ships and no call takes it.  Every other
call takes the route of
`cake_jit.variant`: the pair route inside a region of `PAIR_REGIONS` (at least
as many queries as keys) or within the bounds of `PAIR_FEWER_QUERIES` (no
mask, fewer queries than keys), the 1-CTA route otherwise.  A 1-CTA call whose
main grid `(Skv / 128, H, B)` lies in its release band of `RELEASE_WAVES` (more
than `least` and at most `most` waves of `MAIN_CTAS_PER_SM` CTAs per SM;
`cake_jit.delayed_release`) takes the main kernel's delayed release form: a CTA
passes a query tile's turn on behind its first adds of the next tile, not right
after the tile's adds.  The adds keep their order, so the bits are those of the
immediate form.  An infinite `least` (`sm_107a`, head dimension 128) puts no
launch in the band: the immediate form only; the delayed records ship and no
call takes them.  On `cake_jit.SCOUT_ARCHES` (`sm_100a` and `sm_103a`) a
causal 1-CTA call with at least `SCOUT_LEAST_KV` keys (2048: 16 key blocks)
takes the turn-scout form of its main kernel, in either release form
(`bwd_main[_hd64]_causal[_delayed]_scout`): a scout warp polls each query
tile's turn ahead of the thread that issues the tile's dQ adds and hands the
turn over through shared memory, so the poll leaves the issuing thread's
per-tile path.  The ranks, turn words, release form and add order are
unchanged, so the bits are those of the same call without the scout.  The
scout domain was measured on GB200 and GB300 (152 SMs); B200 (148 SMs)
follows the same rule, unmeasured.  On `sm_107a` the scout records ship and no
call takes them.  The regions and bands of the three architectures are
measured with this package's programs on GB200 (`sm_100a`, 152 SMs), GB300
(`sm_103a`, 152 SMs) and VR200 (`sm_107a`, 212 SMs).  The postprocess,
the one-launch kernels and the one-key-block main kernel are the programs of
the non-deterministic package (they already run in one fixed order); the
preprocess and the other main kernels are their deterministic builds.

A call with `dkv_fp32=True` returns `dk` and `dv` as FP32, unrounded, for a
caller that adds the `dk` / `dv` of several calls (for example a
context-parallel causal backward) and rounds the sum to BF16 once.  It needs
the causal mask (`ValueError` otherwise).  It takes neither the one-launch
route nor a host sequence: `cake_jit.variant` gives its variant (the 1-CTA
route in its immediate or delayed form, or the pair route, as above), and
the stage launchers run the variant's preprocess and postprocess records
with the main record's FP32 build `DKV_F32_OF[main]` in `cake_jit.py` (the
`dkv_fp32` rows above; a turn-scout main record maps to the FP32 build of
the record without the scout).  That build is the same kernel with the same
arithmetic in the same order, the dQ adds in the same turns; it stores `dK`
(times `softmax_scale`) and `dV` as FP32 `[B, Skv, H, D]` where the BF16
record rounds them, so the call stores twice the `dk` / `dv` bytes.  Its
`dq`, `dk` and `dv` are bitwise identical run to run, and its `dq` has the
bits of the BF16 path through the same variant's records.

## Kernels

A backward call on the one-launch or the one-key-block route launches one
kernel; every other call launches three kernels, in this order, on the current
torch stream of the operands' device:

| Stage | Kernel |
|---|---|
| `bwd_pre` | one CTA per 128 query rows of one (head, batch): `dPsum = rowsum(out * dout)` and `LSE_log2 = lse * log2(e)` (FP32 `[B*H, Sq]`), the FP32 dQ accumulator cleared, and the turn words `dq_turn` and the work ticket `dq_ticket` cleared |
| `bwd_main` | one CTA per 128 keys of one (head, batch): S, P, dP and dS per query block, dK and dV accumulated in FP32 in tensor memory and stored once as BF16 (as unrounded FP32 in the FP32 dK / dV builds of `DKV_F32_OF`).  The CTAs take work tickets from `dq_ticket` in one order, over L2 sections of heads (`cake_jit.det_sections`); each query tile's dQ adds wait for the turn of the CTA's key block in `dq_turn`, so the dQ tiles of a head reach the FP32 accumulator in the order of the key blocks |
| `bwd_main`, pair route | one cluster of two CTAs per 256 keys of one (head, batch), each CTA owning 128 keys: the same work with the MMAs issued for the pair; the dQ tiles added in the pair-row order, one turn per CTA pair |
| `bwd_post` | one CTA per 128 query rows of one (head, batch): `dq = bf16(acc * softmax_scale)` in the layout of `q` |
| `bwd_post`, pair route | the same, reading the accumulator in the pair-row order |
| `bwd_fused`, one-launch route | per (head, batch), one CTA per 128 query rows (a Q-owner, which writes the dq of those rows) and one CTA per 128 keys (a KV-owner, which writes dK and dV of those keys); the kernel makes `LSE_log2` and `dPsum` itself and stores each output element once |
| `bwd_main`, one-key-block route | one CTA per (head, batch) with its 128 keys: per query block it makes `LSE_log2` and `dPsum` (in the preprocess's order), S, P, dP and dS, and stores `dq = bf16(dq * softmax_scale)` of the block in the layout of `q`; dK and dV stored once as BF16; each output element is stored once |

Grids are `(Sq / 128, H, B)` for `bwd_pre` and `bwd_post`,
`(Skv / 128, H, B)` for `bwd_main` (on the pair route in clusters `(2, 1, 1)`:
`Skv / 128` is even; on the one-key-block route `(1, H, B)`) and
`(Sq / 128 + Skv / 128, H, B)` for `bwd_fused`.
Numerics: FP32 accumulation for the scores, `dP`, `dK`, `dV`, `dQ` and the
row sums; `P` and `dS` are rounded to BF16 only as MMA operands.  Every
launch but the planes route's postprocess (below) is a plain stream-ordered
launch: nothing cooperative, no PDL.  A turn wait points only to an earlier
ticket, so the main kernel finishes with any number of resident CTAs.

On the three-kernel routes the three launches run in one host call: each
variant has a host sequence library (`SEQUENCES` in `cake_jit.py`) whose
`build.json` entries compile the three kernel units with a host unit that
launches them in order.  The host call takes its workspace from the tvm-ffi
environment allocator (PyTorch's caching allocator, on the current stream):
`dq_accum` (FP32, `B * H * Sq * D` elements), `lse_log2` and `dpsum` (FP32,
`B * H * Sq` elements each), `dq_turn` (int32, `4 * B * H * Sq / 128`
words) and `dq_ticket` (int32, one word).  Without an environment allocator
the backward allocates the same buffers and passes them to
`run_with_workspace`.  A `dkv_fp32=True` call allocates the same buffers and
launches through the stage launchers.  A call on the one-launch or the
one-key-block route allocates its outputs only and needs no workspace.

A `dq_turn` / `dq_ticket` pair belongs to one call in flight: it holds 0 when
the main kernel starts (the preprocess clears it, and a complete main launch
leaves it at 0).  A caller of `run_with_workspace` or of the stage launchers
may reuse one pair for calls that run one after the other on a stream, but
never shares one between two calls in flight at once.

## Planes route

A head-dimension 128 call without the mask, with a key length that is a
multiple of 256, takes the planes route when `cake_jit.planes_variant` finds
`(B * H, Sq, Skv)` in `DD_WIDE[arch]` (below), or places it inside a box of
`DD_S_REGION[arch]` or a piece of `DD_REGION[arch]` and its dQ planes fit
`DD_WORKSPACE_CAP` (below); `DD_WIDE` is read first, then the boxes.  A call
whose `(B * H, Sq, Skv)` is in `DD_EXCLUDED[arch]` takes the route of
`cake_jit.fused_record` instead (its longest-walk-first record, measured
faster there).  The boxes and pieces are measured on GB200 (`sm_100a`), GB300
(`sm_103a`) and VR200 (`sm_107a`), the calls of `DD_WIDE` on VR200.  The variant
`(128, False, True, "planes", S, W)` runs three kernels through its host
sequence only (no stage launcher):

| Stage | Kernel |
|---|---|
| `bwd_pre_dqplanes` | `dPsum` and `LSE_log2` as `bwd_pre`, and the 16 arrival words of each query tile in `dq_arrive` cleared |
| `bwd_main_2cta_dqplanes[_qsplit<S>]` | one cluster of two CTAs per 256 keys and per query range (the query tiles walked in S ranges): each CTA pair stores its FP32 dQ partial of a query tile once into its own plane of `dq_part` and counts it in the tile's arrival words; dK and dV as on the pair route, or for S > 1 FP32 partials per range in `dk_part` and `dv_part` |
| `bwd_post_dqplanes`, `_slice16`, `_qsplit<S>` | a 1-D grid of fold slices of W columns: waits until a tile's words reach the pair count `Np = Skv / 256`, writes `dq = bf16(softmax_scale * ((P_0 + P_1) + ... + P_{Np-1}))`, the planes added in pair order, and leaves the words at the pair count; for S > 1 it also folds the dK and dV partials in range order |

`q_split` S (1, 2, 4 or 8: for a call of `DD_WIDE[arch]` its listed S; inside
a box of `DD_S_REGION[arch]` the box's S, measured fastest at its measured
calls; else `cake_jit.planes_split`) and the
slice width W (16 columns for one query tile, 32 otherwise) come from the
shape and the architecture only, never from the SM count.  Each dQ element is
one sum in one order, read only after all its planes are stored, so the bits
repeat from run to run.

The postprocess launches with PDL (programmatic dependent launch): it may
start before the main kernel ends and fold the finished tiles on the SMs the
main kernel leaves idle.  This changes the time only.  Its CTAs wait only for
arrival words that resident or finished main CTAs signal, so the call
finishes whatever else runs on the GPU.

Workspace of one call, from the tvm-ffi environment allocator (PyTorch's
caching allocator, on the current stream) or, without one, allocated by the
backend and passed to `run_with_workspace`.  No buffer needs clearing:

| Buffer | Type | Bytes |
|---|---|---|
| `dq_part` | FP32 | `2 * B * H * Sq * Skv` (`Skv / 256` planes of `B * H * Sq * D` elements) |
| `dk_part`, `dv_part` (S > 1 only) | FP32 | `4 * S * B * H * Skv * D` each |
| `lse_log2`, `dpsum` | FP32 | `4 * B * H * Sq` each |
| `dq_arrive` | int32 | `64 * B * H * Sq / 128` |

`DD_WORKSPACE_CAP` in `cake_jit.py` is 512 MiB (`2**29` bytes): a call whose
`dq_part` would need more takes another route, but the calls of `DD_WIDE`
(below).  The planes are the price of a
dQ without ordered adds: the deterministic SDPA backward of cuDNN frontend
1.33.0 (its split-2 plan) needs a workspace of 16,842,992 bytes at `B = 1`,
`H = 1`, `Sq = 16384`, `Skv = 8192`,
where the planes route takes 256 MiB of planes, 16 MiB of dK and dV partials
(`q_split` 2), 128 KiB of row statistics and 8 KiB of arrival words.

`DD_WIDE[arch]` maps a call `(B * H, Sq, Skv)` to its `q_split` S: the call
takes the planes route at that S although its `dq_part` is above
`DD_WORKSPACE_CAP`.  It lists three `sm_107a` calls, measured on VR200, each
faster at its S than on its route of 0.2.2 in every paired round and not
slower than the fastest cuDNN plan in any round, with CUDA graphs and eager:

| `(B * H, Sq, Skv)` | S | `dq_part` | `dk_part` + `dv_part` | Workspace per call (measured on VR200) | Route of 0.2.2 (measured) |
|---|---|---|---|---|---|
| `(8, 32768, 2048)` | 4 | 1 GiB | 64 MiB | 1090 MiB | pair route, 130 MiB |
| `(4, 16384, 8192)` | 2 | 1 GiB | 64 MiB | 1089 MiB | pair route, 33 MiB |
| `(2, 16384, 16384)` | 2 | 1 GiB | 64 MiB | 1088 MiB | pair route, 16 MiB |

A call of such a size takes it in any batch split of its heads.  The route of
a call never depends on free memory: a call whose workspace cannot be
allocated raises `torch.OutOfMemoryError` and takes no other route.

A `dq_arrive` buffer belongs to one call in flight: the preprocess clears it
and the postprocess leaves every word at the pair count, so a caller of
`run_with_workspace` may reuse one for calls that run one after the other on a
stream, but never shares one between two calls in flight at once.  A CUDA
graph that captures planes calls keeps the workspace of each captured call in
its memory pool, the planes included, for as long as the graph lives.

## Determinism

For the same inputs, shape, mask and scale on one GPU architecture, with the
same package version and the same compiled build, `dq`, `dk` and `dv` are
bitwise identical from run to run, on every route.  The bits do not depend on
the stream, on other work on the GPU or on whether the workspace comes from
the environment allocator, `run_with_workspace` or the stage launchers.  The
bits may change between package versions.  The module name carries `det` and
no entry takes a `deterministic` keyword.  Under
`torch.use_deterministic_algorithms(True)` a call neither raises nor warns:
the scratch buffers of a call without `dkv_fp32` are never filled by that
mode (every kernel writes them before it reads them), and `dq`, `dk` and
`dv`, and the scratch buffers of a `dkv_fp32` call, come from `torch.empty`,
which that mode may fill before the kernels write them.

## Limitations

- Backward only; no forward kernel and no autograd entry.
- Head dimension 64 or 128 only.  No grouped-query or multi-query attention
  (`k` / `v` have `q`'s head count), no variable-length segments, no dropout,
  no sliding window, no softcap, no attention bias.
- `Sq` and `Skv` must be positive multiples of 128; the causal mask needs
  `Sq == Skv`.
- `B` and `H` are each at most 65535, and `B * H * max(Sq, Skv) * D` must be
  below 2^31 (the kernels use 32-bit offsets).
- Every operand must be contiguous; the BF16 operands must start on a 16-byte
  boundary and `lse` on a 4-byte boundary.  A violation is a `ValueError`
  before any launch.
- No build for any architecture other than SM100, SM103 and SM107.

## Tests

The tests are in `tests/experimental/` of the family: the backend
(`test_cake_fmha_det_train.py`), the public module
(`test_cake_fmha_det_train_api.py`) and the names
(`test_cake_fmha_det_train_names.py`).  Run them against the installed
distribution as [`ARCHITECTURE.md`](../../../../../ARCHITECTURE.md)
describes; without a supported device the device tests skip.
