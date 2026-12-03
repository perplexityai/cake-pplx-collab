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
| 128, pair route | none | yes | yes | yes | `bwd_pre` / `bwd_main_2cta` / `bwd_post_pair` |
| 128, pair route | causal | built, not routed | yes | yes | `bwd_pre` / `bwd_main_2cta_causal` / `bwd_post_pair` |
| 128, one-launch route | none | yes | yes | yes | `bwd_fused` |
| 64, one-launch route | none | yes | yes | yes | `bwd_fused_hd64` |
| 128, one-launch route | causal | yes | yes | yes | `bwd_fused_causal` |
| 64, one-launch route | causal | yes | yes | yes | `bwd_fused_hd64_causal` |
| 128, one-launch route, longest walks first | none | yes | yes | yes | `bwd_fused_lpt` |
| 64, one-launch route, longest walks first | none | yes | yes | yes | `bwd_fused_hd64_k3v2_lpt` |
| 128, one-launch route, longest walks first | causal | yes | yes | yes | `bwd_fused_causal_lpt` |
| 64, one-launch route, longest walks first | causal | yes | yes | yes | `bwd_fused_hd64_causal_lpt` |

Every variant takes any head count `H >= 1` (the same `H` for `q` and
`k` / `v`) and query and key lengths that are positive multiples of 128 (the
pair route: key lengths that are multiples of 256).  Without the mask `Sq`
and `Skv` are independent; the causal mask needs `Sq == Skv`.

A call takes the one-launch route when `cake_jit.fused_record` gives it a
record: a call without the mask inside any piece of `FUSED_REGION[(arch, D)]`
in `cake_jit.py`, or a causal call inside any piece of
`FUSED_CAUSAL_REGION[(arch, D)]`; inside a piece of
`FUSED_LPT_REGION[(arch, D, causal)]` the record is `FUSED_LPT_OF[(D, causal)]`,
the same CTAs launched longest walk first (the same bits).  A call without
the mask outside the region but inside a piece of
`FUSED_LPT_BEYOND[(arch, D)]` (the CTAs and the longer sequence bounded from
above, `Skv` at least a multiple of `Sq`) takes that record too, in place of
its 1-CTA route; the non-deterministic package has no such piece.  Every other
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
call takes them.  The `sm_100a` regions are the non-deterministic package's
without its split route, and its release band starts at one wave with no
upper bound; the `sm_103a` and `sm_107a` regions and bands are measured with
this package's programs on GB300 (152 SMs) and VR200 (212 SMs).  The postprocess
and the one-launch kernels are the programs of the non-deterministic package
(they already run in one fixed order); the preprocess and the main kernels are
their deterministic builds.

## Kernels

A backward call on the one-launch route launches one kernel; every other call
launches three kernels, in this order, on the current torch stream of the
operands' device:

| Stage | Kernel |
|---|---|
| `bwd_pre` | one CTA per 128 query rows of one (head, batch): `dPsum = rowsum(out * dout)` and `LSE_log2 = lse * log2(e)` (FP32 `[B*H, Sq]`), the FP32 dQ accumulator cleared, and the turn words `dq_turn` and the work ticket `dq_ticket` cleared |
| `bwd_main` | one CTA per 128 keys of one (head, batch): S, P, dP and dS per query block, dK and dV accumulated in FP32 in tensor memory and stored once as BF16.  The CTAs take work tickets from `dq_ticket` in one order, over L2 sections of heads (`cake_jit.det_sections`); each query tile's dQ adds wait for the turn of the CTA's key block in `dq_turn`, so the dQ tiles of a head reach the FP32 accumulator in the order of the key blocks |
| `bwd_main`, pair route | one cluster of two CTAs per 256 keys of one (head, batch), each CTA owning 128 keys: the same work with the MMAs issued for the pair; the dQ tiles added in the pair-row order, one turn per CTA pair |
| `bwd_post` | one CTA per 128 query rows of one (head, batch): `dq = bf16(acc * softmax_scale)` in the layout of `q` |
| `bwd_post`, pair route | the same, reading the accumulator in the pair-row order |
| `bwd_fused`, one-launch route | per (head, batch), one CTA per 128 query rows (a Q-owner, which writes the dq of those rows) and one CTA per 128 keys (a KV-owner, which writes dK and dV of those keys); the kernel makes `LSE_log2` and `dPsum` itself and stores each output element once |

Grids are `(Sq / 128, H, B)` for `bwd_pre` and `bwd_post`,
`(Skv / 128, H, B)` for `bwd_main` (on the pair route in clusters `(2, 1, 1)`:
`Skv / 128` is even) and `(Sq / 128 + Skv / 128, H, B)` for `bwd_fused`.
Numerics: FP32 accumulation for the scores, `dP`, `dK`, `dV`, `dQ` and the
row sums; `P` and `dS` are rounded to BF16 only as MMA operands.  Every
launch is a plain stream-ordered launch: nothing cooperative, no PDL.  A turn
wait points only to an earlier ticket, so the main kernel finishes with any
number of resident CTAs.

On the three-kernel routes the three launches run in one host call: each
variant has a host sequence library (`SEQUENCES` in `cake_jit.py`) whose
`build.json` entries compile the three kernel units with a host unit that
launches them in order.  The host call takes its workspace from the tvm-ffi
environment allocator (PyTorch's caching allocator, on the current stream):
`dq_accum` (FP32, `B * H * Sq * D` elements), `lse_log2` and `dpsum` (FP32,
`B * H * Sq` elements each), `dq_turn` (int32, `4 * B * H * Sq / 128`
words) and `dq_ticket` (int32, one word).  Without an environment allocator
the backward allocates the same buffers and passes them to
`run_with_workspace`.  A call on the one-launch route allocates its outputs
only and needs no workspace.

A `dq_turn` / `dq_ticket` pair belongs to one call in flight: it holds 0 when
the main kernel starts (the preprocess clears it, and a complete main launch
leaves it at 0).  A caller of `run_with_workspace` or of the stage launchers
may reuse one pair for calls that run one after the other on a stream, but
never shares one between two calls in flight at once.

## Determinism

For the same inputs, shape, mask and scale on one GPU architecture, with the
same package version and the same compiled build, `dq`, `dk` and `dv` are
bitwise identical from run to run, on every route.  The bits do not depend on
the stream, on other work on the GPU or on whether the workspace comes from
the environment allocator, `run_with_workspace` or the stage launchers.  The
bits may change between package versions.  The module name carries `det` and
no entry takes a `deterministic` keyword.  Under
`torch.use_deterministic_algorithms(True)` a call neither raises nor warns:
the package's scratch buffers are never filled by that mode (every kernel
writes them before it reads them), and `dq`, `dk` and `dv` come from
`torch.empty`, which that mode may fill before the kernels write them.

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
