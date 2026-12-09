# Cake non-deterministic dense multi-head attention backward (head dim 64 / 128, SM100 / SM103 / SM107)

Backend of `cake_pplx.cake_fmha_nondet_train`: the first-order backward of
dense multi-head attention, `(dq, dk, dv)` from BF16 `q [B, Sq, H, D]`,
`k`, `v [B, Skv, H, D]`, the forward's BF16 `out [B, Sq, H, D]` and FP32
natural-log `lse [B, H, Sq]`, and BF16 `dout [B, Sq, H, D]`.  Every operand
and every gradient is contiguous in that layout (the layout of FlashAttention
and of cuDNN's SDPA with `[B, S, H, D]` tensors).  `B`, `H`, `Sq` and `Skv`
are run-time values: no shape list, no recompilation, no device-to-host read,
no synchronization.

The facade `cake_pplx.cake_fmha_nondet_train` is a stable API; this backend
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
from cake_pplx.cake_fmha_nondet_train import cake_fmha_nondet_train_backward

# q, out, dout: BF16 [B, Sq, H, D]; k, v: BF16 [B, Skv, H, D]; lse: FP32 [B, H, Sq] (natural log)
dq, dk, dv = cake_fmha_nondet_train_backward(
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
| 128, longest-first main route | causal | yes | yes | yes | `bwd_pre` / `bwd_main_causal_lpt` / `bwd_post` |
| 128, pair route | none | yes | yes | yes | `bwd_pre` / `bwd_main_2cta` / `bwd_post_pair` |
| 128, pair route | causal | built, not routed | yes | yes | `bwd_pre` / `bwd_main_2cta_causal` / `bwd_post_pair` |
| 128, FP32 dK / dV (`dkv_fp32=True`) | causal | yes | yes | yes | `bwd_pre` / `bwd_main_causal_dkvf32` / `bwd_post` |
| 64, FP32 dK / dV (`dkv_fp32=True`) | causal | yes | yes | yes | `bwd_pre_hd64` / `bwd_main_hd64_causal_dkvf32` / `bwd_post_hd64` |
| 128, pair route, FP32 dK / dV (`dkv_fp32=True`) | causal | built, not routed | yes | yes | `bwd_pre` / `bwd_main_2cta_causal_dkvf32` / `bwd_post_pair` |
| 128, one-launch route | none | yes | yes | yes | `bwd_fused` |
| 64, one-launch route | none | yes | yes | yes | `bwd_fused_hd64` |
| 128, one-launch route | causal | yes | yes | yes | `bwd_fused_causal` |
| 64, one-launch route | causal | yes | yes | yes | `bwd_fused_hd64_causal` |
| 128, one-launch route, longest walks first | none | yes | yes | yes | `bwd_fused_lpt` |
| 64, one-launch route, longest walks first | none | yes | yes | yes | `bwd_fused_hd64_k3v2_lpt` |
| 128, one-launch route, longest walks first | causal | yes | yes | yes | `bwd_fused_causal_lpt` |
| 64, one-launch route, longest walks first | causal | yes | yes | yes | `bwd_fused_hd64_causal_lpt` |
| 64, one-key-block route (`Skv == 128`) | none | yes | yes | built, not routed | `bwd_main_hd64_direct` |
| 128, split route | none | yes | yes | yes | `bwd_pre` / `bwd_main_2cta_qsplit2` / `bwd_post_pair_qsplit2` (`q_split` 2), or `bwd_pre` / `bwd_main_2cta_qsplit4` / `bwd_post_pair_qsplit4` (`q_split` 4) |

Every variant takes any head count `H >= 1` (the same `H` for `q` and
`k` / `v`) and query and key lengths that are positive multiples of 128 (the
pair route: key lengths that are multiples of 256).  Without the mask `Sq`
and `Skv` are independent; the causal mask needs `Sq == Skv`.

A call takes the one-launch route when `cake_jit.fused_record` gives it a
record.  Without the mask: the call inside any piece of the region
`FUSED_REGION[(arch, D)]` in `cake_jit.py` that no piece of the split region
read before it holds (below); each piece bounds the CTAs of
the one-launch grid (`B * H * (Sq / 128 + Skv / 128)`), the longer sequence
and the key length (`Skv` at most a bound, or at most a multiple of `Sq`).
With the causal mask (`Sq == Skv`): the causal build of its head dimension,
for the call inside any piece of the causal region
`FUSED_CAUSAL_REGION[(arch, D)]`; each piece bounds the CTAs of the same grid
from below and above and the length `S = Sq = Skv` from below and above.
Each region is the measured region of its architecture and head dimension,
where the one-launch route measured faster than the three-kernel routes (the
one-launch tables below).  Inside a piece of
`FUSED_LPT_REGION[(arch, D, causal)]` (the CTAs of the grid bounded from below
and above, `Sq` bounded from below, `Sq` and `Skv` each at least a multiple of
the other) the call
takes the build of `FUSED_LPT_OF[(D, causal)]` instead: the same CTAs launched
longest walk first, each over the same blocks in the same order, so the bits
are the same.  Only calls without the mask on `sm_103a` have pieces, and a
piece holds only calls that the deterministic package routes to the same
build.  Any other call takes the one-key-block route when
`cake_jit.direct_record` gives it the record `bwd_main_hd64_direct`: head
dimension 64, no mask, `Skv == 128`, an architecture of `DIRECT_ARCHES`
(`sm_100a`, `sm_103a`), and `B * H` CTAs that fill the device's SMs: `B * H >=
sms` and the `W = ceil(B * H / sms)` waves at least three quarters full on
average (`4 * B * H >= 3 * sms * W`), with `sms` the SM count of the device.  The
deterministic package has the same rule, read after its own one-launch region.
The rule was measured on GB200 and GB300 (152 SMs); B200 (148 SMs) follows the
same rule, unmeasured.  On `sm_107a` the record ships and no call takes it.
Every other head-dimension 128 call
whose key length is a multiple of 256 takes the pair route where
`cake_jit.variant` gives it: with a key length not longer than its query
length, where a region of `PAIR_REGIONS` in `cake_jit.py` holds its `B * H`
and `Skv` for its architecture and mask; without the mask and with a longer
key length, within the bounds of `PAIR_FEWER_QUERIES` for its architecture
(both pair-route tables below).  A head-dimension 128 call without the mask,
with one batch (`B == 1`), a key length that is a multiple of 256 and
`Sq / 2 <= Skv <= Sq` (`Sq / 4 <= Skv <= Sq` for a piece of `QSPLIT_QUARTER`
in `cake_jit.py`, on `sm_100a` and `sm_103a`), takes the split route where
`cake_jit.qsplit_piece` gives it a piece of `QSPLIT_REGION` in `cake_jit.py`
(the split-route table below): the pair route with its main kernel split
along the queries into `q_split` 2 or 4 ranges, the `RECORD_OF` variant
`(128, False, True, q_split)`.  A call without the mask at head dimension
128 whose `(B * H, Sq, Skv)` is a call of `QSPLIT_WIDE` in `cake_jit.py` for
its architecture takes the split variant of its listed `q_split` in any
batch split of its heads, also with more than one batch and with more than
twice as many queries as keys (`cake_jit.variant` reads that table before
the pieces; the table below).  A call inside a piece read before `FUSED_REGION` takes the split
route even where that region holds it; the other pieces route only the
calls that `FUSED_REGION` does not hold.  Every other call takes the records
of the first four rows, except a causal head-dimension 128 call whose
`(B * H, S)` lies in a piece of `MAIN_LPT_REGION[(arch, sms)]` in
`cake_jit.py`, with `sms` the SM count of the device
(`cake_jit.main_lpt_variant`, read after `cake_jit.variant`; the
longest-first table below).  Such a call takes the variant
`(128, True, False, "lpt")`, the records of the fifth row (the longest-first
main route): the main record `bwd_main_causal_lpt` launches the CTAs of
`bwd_main_causal` longest walk first, each over the same blocks in the same
order, so `dk` and `dv` keep their bits and only the order of the `dq` adds
changes.  A device with another SM count (B200, 148 SMs) has no
entry: its calls keep `bwd_main_causal`.  On `sm_100a` the causal pair build ships and no call takes it.  The
`build.json` minimum CUDA toolkit is 12.8 for every `sm_100a` library, 12.9
for every `sm_103a` library and 13.5 for every `sm_107a` library; an older
local toolkit raises `RuntimeError` when the library is built.

A call with `dkv_fp32=True` returns `dk` and `dv` as FP32, unrounded, for a
caller that adds the `dk` / `dv` of several calls (for example a
context-parallel causal backward) and rounds the sum to BF16 once.  It needs
the causal mask (`ValueError` otherwise).  It takes no one-launch route, no
longest-first main route and no host sequence: `cake_jit.variant` gives its
variant (the 1-CTA route or the pair route, as above), and the stage
launchers run the variant's preprocess and postprocess records with the
main record's FP32 build `DKV_F32_OF[main]` in `cake_jit.py` (the
`dkv_fp32` rows above).  That
build is the same kernel with the same arithmetic in the same order; it
stores `dK` (times `softmax_scale`) and `dV` as FP32 `[B, Skv, H, D]` where
the BF16 record rounds them, so the call stores twice the `dk` / `dv` bytes.

The regions of the one-launch route (`FUSED_REGION`: one or more pieces `(max_ctas, s_max, skv_any, skv_per_sq)`; no
mask; a call inside any piece takes the route), with CTAs `B * H * (Sq / 128 + Skv / 128)`:

| architecture | head dim | pieces |
|---|---|---|
| `sm_100a` | 128 | `(152, 2048, 512, 1)`: CTAs `<= 152`, `max(Sq, Skv) <= 2048`, `Skv <= 512` or `Skv <= Sq`; `(190, 1024, 256, 0)`: CTAs `<= 190`, `max(Sq, Skv) <= 1024`, `Skv <= 256`; `(152, 1024, 0, 3)`: CTAs `<= 152`, `max(Sq, Skv) <= 1024`, `Skv <= 3 * Sq`; `(640, 512, 256, 0)`: CTAs `<= 640`, `max(Sq, Skv) <= 512`, `Skv <= 256`; `(301, 1024, 128, 0)`: CTAs `<= 301`, `max(Sq, Skv) <= 1024`, `Skv <= 128`; `(128, 8192, 0, 1)`: CTAs `<= 128`, `max(Sq, Skv) <= 8192`, `Skv <= Sq` |
| `sm_100a` | 64 | `(152, 2048, 512, 2)`: CTAs `<= 152`, `max(Sq, Skv) <= 2048`, `Skv <= 512` or `Skv <= 2 * Sq`; `(190, 1024, 256, 0)`: CTAs `<= 190`, `max(Sq, Skv) <= 1024`, `Skv <= 256`; `(152, 1024, 0, 6)`: CTAs `<= 152`, `max(Sq, Skv) <= 1024`, `Skv <= 6 * Sq`; `(606, 256, 128, 0)`: CTAs `<= 606`, `max(Sq, Skv) <= 256`, `Skv <= 128`; `(212, 256, 0, 1)`: CTAs `<= 212`, `max(Sq, Skv) <= 256`, `Skv <= Sq` |
| `sm_103a` | 128 | `(152, 2048, 512, 1)`: CTAs `<= 152`, `max(Sq, Skv) <= 2048`, `Skv <= 512` or `Skv <= Sq`; `(190, 1024, 256, 0)`: CTAs `<= 190`, `max(Sq, Skv) <= 1024`, `Skv <= 256`; `(152, 1024, 0, 3)`: CTAs `<= 152`, `max(Sq, Skv) <= 1024`, `Skv <= 3 * Sq`; `(303, 512, 256, 0)`: CTAs `<= 303`, `max(Sq, Skv) <= 512`, `Skv <= 256`; `(301, 1024, 128, 0)`: CTAs `<= 301`, `max(Sq, Skv) <= 1024`, `Skv <= 128`; `(128, 8192, 0, 1)`: CTAs `<= 128`, `max(Sq, Skv) <= 8192`, `Skv <= Sq` |
| `sm_103a` | 64 | `(204, 2048, 256, 0)`: CTAs `<= 204`, `max(Sq, Skv) <= 2048`, `Skv <= 256`; `(156, 512, 0, 2)`: CTAs `<= 156`, `max(Sq, Skv) <= 512`, `Skv <= 2 * Sq`; `(256, 1024, 128, 0)`: CTAs `<= 256`, `max(Sq, Skv) <= 1024`, `Skv <= 128`; `(152, 1024, 512, 3)`: CTAs `<= 152`, `max(Sq, Skv) <= 1024`, `Skv <= 512` or `Skv <= 3 * Sq`; `(152, 2048, 0, 1)`: CTAs `<= 152`, `max(Sq, Skv) <= 2048`, `Skv <= Sq` |
| `sm_107a` | 128 | `(256, 2048, 512, 0)`: CTAs `<= 256`, `max(Sq, Skv) <= 2048`, `Skv <= 512`; `(320, 1024, 256, 0)`: CTAs `<= 320`, `max(Sq, Skv) <= 1024`, `Skv <= 256`; `(423, 512, 256, 0)`: CTAs `<= 423`, `max(Sq, Skv) <= 512`, `Skv <= 256`; `(210, 2048, 768, 2)`: CTAs `<= 210`, `max(Sq, Skv) <= 2048`, `Skv <= 768` or `Skv <= 2 * Sq`; `(423, 1024, 128, 0)`: CTAs `<= 423`, `max(Sq, Skv) <= 1024`, `Skv <= 128`; `(128, 8192, 0, 1)`: CTAs `<= 128`, `max(Sq, Skv) <= 8192`, `Skv <= Sq` |
| `sm_107a` | 64 | `(212, 2048, 512, 2)`: CTAs `<= 212`, `max(Sq, Skv) <= 2048`, `Skv <= 512` or `Skv <= 2 * Sq`; `(210, 1024, 0, 6)`: CTAs `<= 210`, `max(Sq, Skv) <= 1024`, `Skv <= 6 * Sq`; `(423, 512, 256, 0)`: CTAs `<= 423`, `max(Sq, Skv) <= 512`, `Skv <= 256`; `(320, 1024, 256, 0)`: CTAs `<= 320`, `max(Sq, Skv) <= 1024`, `Skv <= 256`; `(423, 1024, 128, 0)`: CTAs `<= 423`, `max(Sq, Skv) <= 1024`, `Skv <= 128` |

The causal regions of the one-launch route (`FUSED_CAUSAL_REGION`: one or more pieces `(least_ctas, most_ctas, least_s,
most_s)`; the causal mask, `Sq == Skv == S`; a call inside any piece takes the route), with CTAs
`B * H * (Sq / 128 + Skv / 128)`:

| architecture | head dim | pieces |
|---|---|---|
| `sm_100a` | 128 | `(0, 128, 0, 4096)`: CTAs `<= 128`, `S <= 4096`; `(0, 512, 0, 256)`: CTAs `<= 512`, `S <= 256` |
| `sm_100a` | 64 | `(0, 128, 0, 4096)`: CTAs `<= 128`, `S <= 4096` |
| `sm_103a` | 128 | `(0, 128, 0, 4096)`: CTAs `<= 128`, `S <= 4096`; `(256, 256, 128, 256)`: CTAs `== 256`, `128 <= S <= 256` |
| `sm_103a` | 64 | `(0, 128, 0, 4096)`: CTAs `<= 128`, `S <= 4096`; `(0, 256, 0, 256)`: CTAs `<= 256`, `S <= 256` |
| `sm_107a` | 128 | `(0, 128, 0, 4096)`: CTAs `<= 128`, `S <= 4096`; `(512, 1024, 256, 512)`: CTAs `>= 512` and `<= 1024`, `256 <= S <= 512`; `(256, 256, 4096, 4096)`: CTAs `== 256`, `S == 4096` |
| `sm_107a` | 64 | `(0, 128, 0, 4096)`: CTAs `<= 128`, `S <= 4096`; `(512, 512, 256, 256)`: CTAs `== 512`, `S == 256` |

Inside the pieces without a lower bound every measured causal call (`B * H` 1 to 128, `S` 128 to 4096) was faster on
the one-launch route than on the three-kernel route in both replicate runs; inside the pieces with a lower bound every
measured call was also faster than cuDNN's fastest measured plan, in CUDA-graph replays and in eager calls.  No piece
holds a measured call that was not (a call measured twice counts by the later measurement).

The regions of the pair route (`PAIR_REGIONS`; `Sq >= Skv` in every region):

| architecture | no mask | causal |
|---|---|---|
| `sm_100a` | `B * H` 1: `Skv >= 4096`; `B * H <= 4`: `Skv >= 8192`; `B * H >= 128`: `Skv >= 8192` | none |
| `sm_103a` | `B * H <= 4`: `Skv >= 2048`; any `B * H`: `Skv >= 8192` | `B * H <= 4`: `Skv >= 2048`; `B * H >= 32`: `Skv >= 8192`; `32 <= B * H <= 64`: `Skv >= 7936` |
| `sm_107a` | `B * H <= 4`: `Skv >= 2048`; `B * H == 8`: `Skv >= 2048`; any `B * H`: `Skv >= 4096` | `B * H <= 4`: `Skv >= 2048`; `B * H <= 16`: `Skv >= 4096`; any `B * H`: `Skv >= 8192` |

The bounds of the pair route for a call without the mask whose key length is longer than its query length
(`PAIR_FEWER_QUERIES`; the key length a multiple of 256):

| architecture | no mask, `Sq < Skv` |
|---|---|
| `sm_100a` | none |
| `sm_103a` | `B * H >= 2`, `Sq >= 4096`, `Skv >= 8192`, `Skv <= 2 * Sq` |
| `sm_107a` | `B * H >= 2`, `Sq >= 4096`, `Skv >= 8192`, `Skv <= 2 * Sq` |

The region of the split route (`QSPLIT_REGION`: one or more pieces `(q_split, least_kv, most_kv, least_q, most_q,
before_fused)`; no mask, head dimension 128, `B == 1`, the key length a multiple of 256 and `Sq / 2 <= Skv <= Sq`, or
`Sq / 4 <= Skv <= Sq` for a piece of `QSPLIT_QUARTER`; a call inside a piece takes the split of its `q_split`), with
`kv = B * H * Skv / 128`, the key blocks of all heads:

| architecture | pieces |
|---|---|
| `sm_100a` | `(4, 1, 32, 8192, 8192, True)`: `kv <= 32`, `Sq == 8192`, `q_split` 4, also `Sq / 4 <= Skv < Sq / 2` (`QSPLIT_QUARTER`); `(2, 33, 64, 8192, 16384, True)`: `33 <= kv <= 64`, `8192 <= Sq <= 16384`, `q_split` 2; `(2, 33, 64, 4096, 4096, False)`: `33 <= kv <= 64`, `Sq == 4096`, `q_split` 2, read after `FUSED_REGION`; `(4, 1, 32, 4096, 4096, True)`: `kv <= 32`, `Sq == 4096`, `q_split` 4, read before `FUSED_REGION` |
| `sm_103a` | the pieces of `sm_100a` |
| `sm_107a` | `(4, 1, 32, 4096, 8192, True)`: `kv <= 32`, `4096 <= Sq <= 8192`, `q_split` 4; `(2, 33, 64, 4096, 4096, False)`: `33 <= kv <= 64`, `Sq == 4096`, `q_split` 2, read after `FUSED_REGION`; `(2, 33, 64, 4097, 16384, True)`: `33 <= kv <= 64`, `4097 <= Sq <= 16384`, `q_split` 2; `(4, 65, 256, 16384, 16384, True)`: `65 <= kv <= 256`, `Sq == 16384`, `q_split` 4; `(2, 512, 512, 16384, 16384, True)`: `kv == 512`, `Sq == 16384`, `q_split` 2 |

Every measured call that takes the split (`B * H` 1 to 8, 4096 to 16384 queries, 2048 to 16384 keys) was faster with
it, in one host call, than on its route without it in every counted round of both replicate runs of the CUDA-graph
timing (per call and per kernel), beyond the identical-kernel controls' noise, and not slower beyond that noise in eager
calls (a call measured twice counts by the later measurement).  On `sm_100a` and `sm_103a` the one-launch calls of 4096
queries with 33 to 64 key blocks were slower with the split in eager calls and keep the one-launch route: their piece
is read after `FUSED_REGION`.  The measurement that chose the pieces of 0.1.12 also read the one-launch calls of 4096
queries with at most 32 key blocks (one head with 2048 and 4096 keys, two heads with 2048 keys) slower with the split
in eager calls on `sm_100a` and `sm_103a`.  A later measurement on the shipped call path read them faster with the
split there in every counted round of both replicate runs, in eager calls and in CUDA-graph replays (per call and per
kernel), beyond the identical-kernel controls' noise: the piece `(4, 1, 32, 4096, 4096, True)` holds them and is read
before `FUSED_REGION`.  On `sm_107a` a later timing measured the call of two heads with 4096 queries and keys slower
with the split than on the one-launch route in eager calls on one node in every counted round, while faster in
CUDA-graph replays: there too the piece of 4096 queries and 33 to 64 key blocks is read after `FUSED_REGION`, and
split candidates of two heads with 4096 queries and 2304 to 4096 keys keep their 0.1.11 route, the one-launch route;
the next piece, read before `FUSED_REGION`, begins at 4097 queries, one past them.  On `sm_107a` a later timing also
measured the call of 384 key blocks (three heads, 16384 queries and keys) slower with the split, in eager calls and in
CUDA-graph replays: the last piece holds only the 512 key blocks of its measured calls, and split candidates of 16384
queries with 257 to 511 key blocks keep their 0.1.11 route.  No piece routes a measured call that was not faster.

On `sm_100a` and `sm_103a` the piece `(4, 1, 32, 8192, 8192, True)` also holds the calls with `Sq / 4 <= Skv < Sq / 2`
(`QSPLIT_QUARTER`); every other piece holds only calls with `Sq / 2 <= Skv`.  Later timings measured one head with
8192 queries and 2048, 3072 and 3840 keys (on `sm_103a` also 2304 keys), on the one-launch route without the split,
and two heads with 8192 queries and 2048 keys, on the 1-CTA route of `sm_100a` and the pair route of `sm_103a`: each
was faster with the split in every counted round of both replicate runs, in eager calls and in CUDA-graph replays (per
call and per kernel), beyond the identical-kernel controls' noise.  The bound `Sq / 4 <= Skv` is the 2048 keys of the
measured calls of 8192 queries.

On `sm_100a` and `sm_103a` the piece `(4, 1, 32, 4096, 4096, True)` moves ten calls from the one-launch route to the
split route: one head with 4096 queries and 2048 to 4096 keys (nine calls) and two heads with 4096 queries and 2048
keys.  On the one-launch route `dq`, `dk` and `dv` each had one fixed order, and the call needed no workspace.  On the
split route the `dq` tiles reach the FP32 accumulator in arrival order, so `dq` may differ in its last bits run to run;
`dk` and `dv` keep one fixed order (the postprocess adds the four FP32 partials in their order); and the call takes
the FP32 workspace of the split route (below): `B * H * Sq * D` elements for `dq_accum`, `B * H * Sq` each for
`lse_log2` and `dpsum`, and `B * 4 * Skv * H * D` each for the two partials, 18,907,136 bytes for one head with 4096
queries and keys.  The quarter of the piece `(4, 1, 32, 8192, 8192, True)` moves nine more calls on `sm_100a` and
`sm_103a`: one head with 8192 queries and 2048 to 3840 keys (eight calls) from the one-launch route to the split
route, with the same changes (12,648,448 bytes of workspace for 2048 keys), and two heads with 8192 queries and 2048
keys from a three-kernel route (the 1-CTA route on `sm_100a`, the pair route on `sm_103a`), whose `dq` already
reached the accumulator in arrival order; that call now also takes the two partials.

The calls of the split route that no piece needs to hold (`QSPLIT_WIDE`: `(B * H, Sq, Skv): q_split`, no mask, head
dimension 128; `cake_jit.variant` reads it before `QSPLIT_REGION`, and a call of such a size takes the split in any
batch split of its heads, with one batch or more):

| architecture | calls |
|---|---|
| `sm_100a` | none |
| `sm_103a` | none |
| `sm_107a` | `(8, 32768, 2048)`, `(4, 16384, 8192)` and `(2, 16384, 16384)`, each `q_split` 4 |

These are the calls of the deterministic package's `DD_WIDE` on the same architecture: a call that takes the
deterministic planes route there takes the split route here.  Each was faster with the split than on its route without
it (the pair route), and faster than the deterministic package's planes route of the same call, in every paired round,
with CUDA graphs and eager, on two nodes, measured on VR200 (`sm_107a`) as `B * H` batches of one head and, for
`(8, 32768, 2048)`, also as one batch of eight heads.  With one batch, `(4, 16384, 8192)` and `(2, 16384, 16384)`
already took this split in the piece `(4, 65, 256, 16384, 16384, True)`; the other calls of these sizes took the pair
route.  The FP32 partials of a call are `[B * 4, Skv, H, D]` each, as on every split call.  No call of the table is
inside a piece of `FUSED_REGION`.

The region of the longest-first main route (`MAIN_LPT_REGION`: per architecture and SM count one or more pieces
`(least_bh, most_bh, least_s, most_s)`; the causal mask, head dimension 128, `Sq == Skv == S`; a call off the
one-launch route that `cake_jit.variant` places on the 1-CTA route and that lies inside any piece takes the route, and
a call on another route keeps it):

| architecture | SMs | pieces |
|---|---|---|
| `sm_100a` | 152 | `(6, 16, 4224, 6784)`: `6 <= B * H <= 16`, `4224 <= S <= 6784`; `(6, 32, 4224, 4224)`: `6 <= B * H <= 32`, `S == 4224`; `(6, 6, 4224, 12416)`: `B * H == 6`, `4224 <= S <= 12416`; `(6, 12, 8320, 12416)`: `6 <= B * H <= 12`, `8320 <= S <= 12416`; `(8, 16, 2944, 6784)`: `8 <= B * H <= 16`, `2944 <= S <= 6784`; `(8, 32, 2944, 4224)`: `8 <= B * H <= 32`, `2944 <= S <= 4224`; `(12, 16, 2048, 6784)`: `12 <= B * H <= 16`, `2048 <= S <= 6784`; `(12, 32, 2048, 4224)`: `12 <= B * H <= 32`, `2048 <= S <= 4224`; `(12, 48, 2048, 2176)`: `12 <= B * H <= 48`, `2048 <= S <= 2176` |
| `sm_103a` | 152 | `(6, 32, 4224, 6784)`: `6 <= B * H <= 32`, `4224 <= S <= 6784`; `(6, 6, 4224, 12416)`: `B * H == 6`, `4224 <= S <= 12416`; `(6, 16, 8320, 12416)`: `6 <= B * H <= 16`, `8320 <= S <= 12416`; `(6, 24, 8320, 8320)`: `6 <= B * H <= 24`, `S == 8320`; `(8, 32, 2944, 6784)`: `8 <= B * H <= 32`, `2944 <= S <= 6784`; `(8, 48, 2944, 3200)`: `8 <= B * H <= 48`, `2944 <= S <= 3200`; `(12, 32, 2048, 6784)`: `12 <= B * H <= 32`, `2048 <= S <= 6784`; `(12, 48, 2048, 3200)`: `12 <= B * H <= 48`, `2048 <= S <= 3200`; `(12, 64, 2048, 2048)`: `12 <= B * H <= 64`, `S == 2048`; `(24, 24, 2048, 8320)`: `B * H == 24`, `2048 <= S <= 8320`; `(24, 32, 2048, 7680)`: `24 <= B * H <= 32`, `2048 <= S <= 7680` |
| `sm_107a` | 212 | `(6, 32, 6272, 12416)`: `6 <= B * H <= 32`, `6272 <= S <= 12416`; `(8, 32, 4224, 12416)`: `8 <= B * H <= 32`, `4224 <= S <= 12416`; `(8, 48, 4224, 4224)`: `8 <= B * H <= 48`, `S == 4224`; `(12, 64, 2944, 3200)`: `12 <= B * H <= 64`, `2944 <= S <= 3200`; `(16, 64, 2048, 3200)`: `16 <= B * H <= 64`, `2048 <= S <= 3200`; `(24, 24, 2048, 12416)`: `B * H == 24`, `2048 <= S <= 12416` |

Each piece is a box of the measured lattice (`B * H` 6, 8, 12, 16, 24, 32, 48, 64 and 128; `S` from 2048 to 12416)
whose every measured 1-CTA call was faster with `bwd_main_causal_lpt` than with `bwd_main_causal` beyond the
identical-kernel controls' band in every counted round (per call and per kernel, two environments, two replicate runs
on two nodes), on GB200 (`sm_100a`, 152 SMs), GB300 (`sm_103a`, 152 SMs) and VR200 (`sm_107a`, 212 SMs); calls
between lattice values inside a piece take the route of its corners.  No piece holds a measured call that was not
faster.  The pieces may overlap, and their order does not change the route.  A device with another SM count (B200, 148
SMs) has no entry.

## Kernels

A backward call on the one-launch or the one-key-block route launches one
kernel; every other call launches three kernels, in this order, on the current
torch stream of the operands' device:

| Stage | Kernel |
|---|---|
| `bwd_pre` | one CTA per 128 query rows of one (head, batch): `dPsum = rowsum(out * dout)` and `LSE_log2 = lse * log2(e)` (FP32 `[B*H, Sq]`), and the FP32 dQ accumulator cleared |
| `bwd_main` | one CTA per 128 keys of one (head, batch), walking the query blocks in ascending order (with the causal mask, from the diagonal block on): S, P, dP and dS per query block, dK and dV accumulated in FP32 in tensor memory and stored once as BF16 (as unrounded FP32 in the FP32 dK / dV builds of `DKV_F32_OF`), the dQ tiles added into the FP32 accumulator by bulk reductions |
| `bwd_main`, longest-first main route | the causal kernel above on the same grid, its key blocks dealt out longest walk first: the CTA of linear index `i` (`x + (Skv / 128) * (y + H * z)`) takes key block `i / (B * H)` of head `j % H` and batch `j / H`, `j = i % (B * H)`, so the first `B * H` CTAs take the first key block of every (head, batch), whose walk is the longest; each CTA does the same work over the same query blocks in the same order |
| `bwd_main`, pair route | one cluster of two CTAs per 256 keys of one (head, batch), each CTA owning 128 keys: the same work as above with the MMAs issued for the pair, the peer's dS of the CTA's 64 query rows copied in through distributed shared memory for the dQ product; the dQ tiles added in the pair-row order (each CTA adds its 64 rows of a 128-row tile as one block) |
| `bwd_post` | one CTA per 128 query rows of one (head, batch): `dq = bf16(acc * softmax_scale)` in the layout of `q` |
| `bwd_post`, pair route | the same, reading the accumulator in the pair-row order |
| `bwd_main`, split route | `q_split` S CTA pairs per 256 keys of one (head, batch), each over every S-th query block: the pair route's work on those query blocks, with dK and dV summed in FP32 and stored unscaled as one FP32 partial per range (`[B * S, Skv, H, D]`, every element) |
| `bwd_post`, split route | the pair route's postprocess for dq, then `2 * S * Skv / 128` more CTAs per (head, batch) that add the S partials in their order into `dk` (times `softmax_scale`) and `dv`, each element rounded to BF16 once |
| `bwd_fused`, one-launch route | per (head, batch), one CTA per 128 query rows (a Q-owner, which writes the dq of those rows) and one CTA per 128 keys (a KV-owner, which writes dK and dV of those keys); the kernel makes `LSE_log2 = lse * log2(e)` and `dPsum = rowsum(out * dout)` itself and stores each output element once |
| `bwd_main`, one-key-block route | one CTA per (head, batch) with its 128 keys: per query block it makes `LSE_log2` and `dPsum` (in the preprocess's order), S, P, dP and dS, and stores `dq = bf16(dq * softmax_scale)` of the block in the layout of `q`; dK and dV stored once as BF16; each output element is stored once |

Grids are `(Sq / 128, H, B)` for `bwd_pre` and `bwd_post`,
`(Skv / 128, H, B)` for `bwd_main` (on the pair route in clusters `(2, 1, 1)`:
`Skv / 128` is even; on the one-key-block route `(1, H, B)`) and
`(Sq / 128 + Skv / 128, H, B)` for `bwd_fused`
(512 threads per CTA).  On the split route the main stage runs on
`(Skv / 128, H, B * S)` in clusters `(2, 1, 1)` and the postprocess on
`(Sq / 128 + 2 * S * Skv / 128, H, B)`; these records launch only through
their host sequence.  Numerics: FP32 accumulation for the
scores, `dP`, `dK`, `dV`, `dQ` and the row sums; `P` and `dS` are rounded to
BF16 only as MMA operands.  Every launch is a plain stream-ordered launch:
nothing cooperative, no PDL.

On the three-kernel routes the three launches run in one host call: each
variant has a host sequence library (`SEQUENCES` in `cake_jit.py`) whose
`build.json` entries compile the three kernel units with a host unit that
launches them in order.  Each such call allocates its outputs and an FP32
workspace from PyTorch's caching allocator: `dq_accum` (`B * H * Sq * D`
elements), `lse_log2` and `dpsum` (`B * H * Sq` elements each), and on the
split route also `dk_part` and `dv_part` (`B * S * Skv * H * D` elements
each, after `dq_accum`; the main stage writes every element).  The host call
takes the workspace through the tvm-ffi environment allocator, on the current
stream.  A `dkv_fp32=True` call allocates the same workspace from PyTorch's
caching allocator and launches through the stage launchers.  A call on the
one-launch or the one-key-block route allocates its outputs only and needs no
workspace.

## Determinism

On the three-kernel routes the dQ tiles of the key blocks of one head reach the
FP32 accumulator in scheduling order, so `dq` may differ in its last bits run
to run.  `dk`, `dv` and the preprocess outputs have one fixed order (on the
split route the postprocess adds the S FP32 partials in their order and
rounds each element to BF16 once).  On the one-launch and the one-key-block
routes `dq`, `dk` and `dv` each have one fixed order; the package
stays non-deterministic all the same.  The deterministic package of these
kernels is `cake_pplx._backends.cake_fmha_det_train` (module
`cake_pplx.cake_fmha_det_train`); the module name carries `nondet` and no entry
takes a `deterministic` keyword.  Under `torch.use_deterministic_algorithms(True)`
the call raises PyTorch's `RuntimeError` (`cake_fmha_nondet_train_backward does
not have a deterministic implementation ...`, naming the deterministic module)
before it allocates or launches anything, on every route; with
`warn_only=True` it warns once (`UserWarning`) and runs.  A call with
`B == 0` returns empty gradients and does not alert.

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
(`test_cake_fmha_nondet_train.py`), the public module
(`test_cake_fmha_nondet_train_api.py`) and the names
(`test_cake_fmha_nondet_train_names.py`).  Run them against the installed
distribution as [`ARCHITECTURE.md`](../../../../../ARCHITECTURE.md)
describes; without a supported device the device tests skip.

Forty-eight tests observe the kernels that one backward call launches through
`torch.profiler`: `test_the_backward_launches_the_records_of_its_variant`,
`test_the_backward_without_run_launches_the_same_records` and
`test_the_split_backward_matches_the_reference`.  The profiler
records kernels only with a CUPTI that supports the device.  On `sm_107a`,
CUPTI 13.0.85 (the one torch 2.14.1+cu130 installs) records no kernel
(`CUPTI_ERROR_INVALID_DEVICE`); CUPTI 13.5.25 records them.  Each of
these tests first profiles a plain torch operation on the device.  When the
profiler records no kernel for it, the test runs its other checks without
the profiler, then skips the kernel observation with the reason
`torch.profiler records no CUDA kernel on this device (CUPTI); install a
CUPTI that supports it`.

To observe the kernels on `sm_107a`, install CUPTI 13.5.25 into a separate
directory and preload it:

```bash
pip install --target DIR nvidia-cuda-cupti==13.5.25
LD_PRELOAD=DIR/nvidia/cu13/lib/libcupti.so.13 \
  python -m pytest -p no:cacheprovider tests/experimental/test_cake_fmha_nondet_train.py
```

Installing it into the torch environment instead replaces the CUPTI that
torch pins.
