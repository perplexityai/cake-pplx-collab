# Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
"""Host API of the Cake MoK (Mixture of Kittens) MoE training backend.

The public, experimental-marked entry points are re-exported by
:mod:`cake_pplx.cake_mok_det_train`; this module imports nothing outside this package.
"""

from dataclasses import dataclass

from . import _kernels

MOK_PRECISIONS = ("bf16", "mxfp8")
# The block shapes of ``quantize_mok_mxfp8_weights`` (a facade name): one scale
# byte per 32 consecutive elements along each layout's reduction dimension
# (``"1x32"``, the default) or per 32 x 32 block of the weight (``"32x32"``).
MXFP8_WEIGHT_BLOCKS = ("1x32", "32x32")
# The router-weight positions of ``prepare_mok_bf16`` (a facade name).
ROUTER_WEIGHT_POSITIONS = _kernels.ROUTER_WEIGHT_POSITIONS
# The explicit modes of ``prepare_mok_bf16`` (facade names): the
# ``"after_down"`` router-weight gradient, the shared expert's row and the
# activation; the first value of each is the default.
ROUTER_WEIGHT_GRADIENTS = _kernels.ROUTER_WEIGHT_GRADIENTS
SHARED_EXPERT_MODES = _kernels.SHARED_EXPERT_MODES
ACTIVATIONS = _kernels.ACTIVATIONS
# The token-direction MXFP8 activation copies of ``prepare_mok_bf16`` (a facade
# name); the first value is the default.
MXFP8_TRANSPOSED_MODES = _kernels.MXFP8_TRANSPOSED_MODES
# The kernel groups with their own configuration (layouts, top-k, modes and
# targets), by name (a facade name).
MODE_GROUPS = _kernels.MODE_GROUPS

# Imbalance-aware communication split, keyed by device compute capability, SM
# count and the workspace's precision. Only devices with a measured gain have a row;
# "auto" resolves to None (the fixed split) elsewhere. The SM count separates
# B200 (148 SMs) from GB200 (152 SMs, also compute capability (10, 0)), where
# the B200 BF16 row measured slower than the fixed split at 8x skew and above on
# EP16-64 (GB200 NVL72, an earlier review measurement). B200 BF16 row 24 / 28: EP8
# complete training steps, two rounds on one node, step time against the fixed
# 20 / 24 on this package's backward programs. Hottest rank at 5.6x / 7.4x the
# mean routed load: -1.0 / -1.7 % and -1.2 / -1.3 %. Hottest rank at 3.0x (one
# rank's experts at twice the routing probability): +0.4 / +0.7 % (full step),
# +0.5 / +0.8 % (checkpoint step) and -0.1 ... +1.6 % with ragged source rows
# (8 cells, 7 slower) - no gain, within or just above the ~0.8 % spread of
# identical arms, so the fixed split is kept. The BF16 threshold sits between
# the measured 3.0x and 5.6x; the crossover in between is not measured, and
# with 4 ranks the ratio reaches 4 only when one rank carries every routed row.
# B200 MXFP8 row 44 / 36 against the fixed 40 / 32 (same protocol, EP8, two
# rounds on one node): hottest rank at 3.0x -1.0 % (full) / -1.0 % (checkpoint),
# at 5.6x -2.7 %; balanced steps +0.5 / +0.8 % (so they must not switch); with
# 4 ranks at 2.4x +0.8 % (one screening round). The MXFP8 threshold sits
# between the measured 2.4x (no gain) and 3.0x (gain). Balanced steps never
# switch, so the fixed split stays in force for them.
#
# Rubin (compute capability (10, 7), 212 SMs) MXFP8 row 72 / 60 over its fixed
# 60 / 60 (COMM_SMS), switching from 1.5x (IMBALANCE_DEVICE_THRESHOLDS): EP8 on
# two nodes (4 GPUs each, one NVLink domain), H 4096 / I 2048 / 288 experts /
# top 8, 27116 tokens per rank, configurations rotated on one workspace, four
# rounds, hottest-rank medians, MoE training-update proxy (5 layers x 2
# microbatches). Hottest rank at 1.51x the mean routed load: forward -6.9 %,
# update -3.8 %; 2.05x -5.7 / -2.8 %; 3.05x -10.1 / -5.1 %; 4.66x
# -11.1 / -5.5 %; 6.47x -10.6 / -5.5 %; backward within +-0.1 % (a 64-SM
# backward measured 0.2 ... 1.2 % slower). Balanced steps do not switch (+0.2 /
# 0.0 % at 27116 / 32768 tokens), where an unconditional 72 / 60 forward is
# 4.1 % slower at 27116 tokens.
IMBALANCE_COMM_SMS = {
    (10, 0): {148: {"bf16": (24, 28), "mxfp8": (44, 36)}},
    (10, 7): {212: {"mxfp8": (72, 60)}},
}
IMBALANCE_THRESHOLDS = {"bf16": 4.0, "mxfp8": 2.7}
# Measured device thresholds that replace IMBALANCE_THRESHOLDS for a device
# (compute capability, SM count) and precision. Rubin MXFP8 1.5: its split gains
# from the measured 1.51x up; balanced steps (1.0x) measured no gain.
IMBALANCE_DEVICE_THRESHOLDS = {
    (10, 7): {212: {"mxfp8": 1.5}},
}
# The BF16 threshold under the single-precision name of the first imbalance
# split revision; kept so callers written against that name keep working.
IMBALANCE_THRESHOLD = IMBALANCE_THRESHOLDS["bf16"]

# Fixed (forward, backward) communication-SM split for ``fwd_num_comm_sms="auto"``
# / ``bwd_num_comm_sms="auto"`` (the default), keyed by device compute
# capability, SM count, routed precision (of each launch's routed weights, not
# the workspace's ``precision``) and EP group size. Only devices,
# precisions and group sizes with a measured gain have a row; "auto" resolves to
# the factory split (40 / 40) elsewhere. The split never changes a bit of any
# output (see the README), only time.
#
# GB300 (compute capability (10, 3), 152 SMs), H 6144 / I 2048 / 256 experts /
# top 8 at EP4/8/16/64 and H 4096 / I 2048 / 288 experts / top 8 with clamped
# SwiGLU at EP8/32, 16384 tokens per rank, FP32 weight-gradient accumulators,
# checkpointed training step (schedule, forward, context recompute, backward)
# captured in CUDA Graphs, the row and 40 / 40 interleaved in one process on the
# same nodes, slowest-rank median of 12 steps. BF16 row 20 / 24 against the
# factory 40 / 40: balanced routing EP4 -6.6 %, EP8 -7.7 % (H 6144) and -8.8 %
# (H 4096), EP16 -8.5 %, EP32 -10.7 %, EP64 -2.6 %; ragged source counts EP32
# -9.6 %, EP64 -3.5 %; hottest rank at 1.5x the mean routed load EP32 -10.2 %,
# EP64 -6.6 %. MXFP8 row 44 / 36 at EP32 / EP64 against 40 / 40: balanced
# -3.6 % / -1.8 %, ragged -1.4 % / -1.6 %, 1.5x hot rank -1.8 % / +0.7 %; EP4
# and EP16 measured no gain (within +-0.5 %) and have no row. The GB300 MXFP8
# EP8 row 44 / 36 (against the fixed 40 / 32, two nodes, two rounds,
# hottest-rank step time): hottest rank at 3.0x the mean routed load -2.0 /
# -2.2 % (full step), -2.0 / -1.8 % (checkpoint step); at 5.6x -3.1 / -3.2 %;
# at 7.4x -3.2 / -3.3 %; balanced steps within -0.4 ... +0.4 % of 40 / 40
# (five comparisons, both shapes). B200 keeps its imbalance switch above.
# Rubin (compute capability (10, 7), 212 SMs) MXFP8 EP8 row 60 /
# 60 against the factory 40 / 40: EP8 on two nodes (4 GPUs each, one NVLink
# domain), H 4096 / I 2048 / 288 experts / top 8, configurations rotated on one
# workspace, four rounds, hottest-rank medians. Balanced routing, forward /
# backward: 8192 tokens per rank -7.4 / -4.6 %, 27116 -13.3 / -8.7 %, 32768
# -18.1 / -2.4 %; round spread at most 1.2 %. Rubin BF16 measured no consistent
# gain at EP8 (36 / 36 and 28 / 32 within the +-3 % round spread or slower) at
# that shape; H 4096 / I 1024 / top-k 10 has a Rubin BF16 EP8 row in
# SHAPE_COMM_SMS.
#
# B300 ((10, 3), 148 SMs) BF16 EP8 row 24 / 40 against the factory 40 / 40: the
# forward count only (the backward keeps 40), a fixed split with no imbalance
# row, so every launch takes it whatever the routing of earlier launches (CUDA
# Graph replay, one workspace shared by layers of different skew). Chosen from
# the fixed counts 20, 24 and 28: the lowest forward geometric mean among the
# counts with no row slower than 40 / 40 in the measured configurations (backend
# README). 16 / 40 with an imbalance switch decided from an earlier observation
# measured slower under CUDA Graph replay and with shared workspaces. Like every
# row it applies to launches with routed weights of its precision (BF16): MXFP8
# launches on the same workspace take the MXFP8 key, which has no row on B300
# (40 / 40).
# B200 ((10, 0), 148 SMs) BF16 EP8 and GB200 ((10, 0), 152 SMs) BF16 EP4 keep
# 40 / 40: on B200 16 / 40 measured slower from 2.0x skew, and its imbalance
# split (24 / 28 from 4.0x) follows the workspace's precision, so it cannot
# replace the row for every workspace; on GB200 16 / 40 measured slower on its
# 16-expert top-8 configuration and 20 / 40 is not measured beyond the gating
# cells. Protocol, absolute times and the configurations not measured: backend
# README, "Fixed split per device and group size".
#
# GB300 BF16 EP4 keeps 20 / 24 (16 / 24 and 12 / 24 measured no gain).
COMM_SMS = {
    (10, 0): {
        148: {"mxfp8": {4: (32, 28), 8: (36, 28)}},
    },
    (10, 3): {
        148: {"bf16": {8: (24, 40)}, "mxfp8": {8: (36, 28)}},
        152: {
            "bf16": {
                4: (20, 24),
                8: (20, 24),
                16: (20, 24),
                32: (20, 24),
                64: (20, 24),
            },
            "mxfp8": {8: (44, 36), 32: (44, 36), 64: (44, 36)},
        },
    },
    (10, 7): {212: {"mxfp8": {8: (60, 60)}}},
}
_FACTORY_COMM_SMS = (40, 40)

# Fixed (forward, backward) split per launch shape for ``"auto"``: keyed like
# COMM_SMS (device compute capability, SM count, routed precision, EP group
# size), then by the launch's shape (hidden width H, routed intermediate width
# I, top-k). A forward or backward launch whose shape has a row takes its
# count instead of the COMM_SMS row or the factory split; every other launch,
# and every context recompute launch, keeps those. The split never changes a
# bit of any output, only time.
#
# GB300 ((10, 3), 152 SMs) BF16 EP8 56 / 48 for H 4096 / I 1024 / top-k 10
# (the 512-expert layout (8, 64)). Its COMM_SMS row (20 / 24) was chosen at
# I 2048 and top-k 8, where a routed row carries twice the expert GEMM work per
# byte it moves; at I 1024 the forward and backward wait on communication with
# that few SMs. Chosen by the checkpointed training step (schedule,
# context-free forward, context recompute, backward) from forward / backward
# counts measured on two 4-GPU trays of one NVLink domain, EP8, 32,768 tokens
# per rank, uniform routing and with rank 0's experts at 1.75x the mean routed
# rows, two rounds interleaved with the old row, the slowest rank's median.
# Checkpointed step, uniform / 1.75x (ms): 20 / 24 46.24 / 72.74, 48 / 48
# 33.91 / 53.72, 56 / 40 34.23 / 54.31, 56 / 48 33.49 / 53.59, 64 / 48
# 33.81 / 53.54. The context recompute launch keeps the COMM_SMS row: it
# rebuilds one macro batch, which slows as the forward count grows (0.818 ms at
# 20, 0.862 ms at 56).
#
# The rows of 0.4.5 were chosen by one rule on each device and shape: forward /
# backward counts measured on one node (two 4-GPU trays of one NVLink domain on
# GB200), EP8, six rounds interleaved with the previous split and a second
# process of it, order reversed in every second round, the slowest rank's
# median of timed repetitions 1-20; a count qualifies when none of its rows
# (forward, context recompute, backward, checkpointed step) is slower than the
# previous split beyond the noise band of the identical processes and at least
# one row is faster; the lowest geometric mean of the checkpointed-step ratios
# wins (a tie within the noise band goes to the lower forward geometric mean).
# Among the 0.4.5 rows, the B300 56 / 40 row for H 4096 / I 1024 / top-k 10
# is the one exception: it is kept by an explicit owner decision with four of
# its rows, all of the backward right after a forward, slower.
# - B200 ((10, 0), 148 SMs) BF16 EP8 20 / 40 for H 5120 / I 2304 / top-k 6
#   (the 384-expert layout (8, 48), router weight before the down
#   projection), from forward counts 12, 14, 16 and 20 with backward 40:
#   uniform routing, the hottest rank at 1.5x (4,096 and 16,384 tokens per
#   rank) and at 2.0x, 3.0x and 5.6x (16,384), ragged source rows, CUDA Graph
#   replay. Fewer forward SMs measured slower from 3.0x. The imbalance split
#   (24 / 28 from 4.0x) still replaces the row under skew, and the source
#   split (16) still applies below it. B300 ((10, 3), 148 SMs) has no row for
#   this shape and keeps 24 / 40: with 20 / 40 its backward right after a
#   forward at 5.6x measured slower in the steady window.
# - GB200 ((10, 0), 152 SMs) BF16 EP8 56 / 48 for H 4096 / I 1024 / top-k 10
#   (8, 64), from 40 / 48, 48 / 40, 48 / 48, 56 / 40 and 56 / 48 at 32,768
#   tokens per rank, uniform and with rank 0's experts at 1.75x.
# - B300 ((10, 3), 148 SMs) BF16 EP8 56 / 40 for H 4096 / I 1024 / top-k 10
#   (8, 64): the forward count only (the backward keeps 40). Its forward and
#   checkpointed step are faster at 16,384 and 32,768 tokens per rank, uniform
#   and at 1.75x; the backward right after a forward is slower on some rows
#   (the backward launch is unchanged; after an idle wait it measured the same
#   as 24 / 40; the mechanism is not separately confirmed).
#
# The GB300 rows of 0.4.11, BF16 EP16 and EP32 56 / 56 for H 4096 / I 1024 /
# top-k 10 (the 512-expert layouts (16, 32) and (32, 16)), replace the
# COMM_SMS row 20 / 24 there. They come from a screen, not from the rule
# above: forward / backward counts 48 / 48, 56 / 40, 56 / 48, 56 / 56,
# 64 / 48 and 64 / 56 against 20 / 24 on four (EP16) and eight (EP32) GB300
# trays of one NVLink domain, 16,384 and 32,768 tokens per rank, uniform and
# with rank 0's experts at 1.75x the mean routed rows; four rounds
# interleaved with 20 / 24 and a second process of it, order reversed in every
# second round (128 lines per layout), the slowest rank's median of timed
# repetitions 1-20; a line is left out when the median of repetitions 41-60
# of one of its operations differs from that value by more than 2 %. In every
# cell with at least three rounds left, every candidate's forward, backward
# and checkpointed step are faster than 20 / 24 beyond a band of at least 2 %
# and its context recompute is within the band; every rank's output digests
# are the same as with 20 / 24.
# Checkpointed step at 32,768 tokens per rank, uniform / 1.75x (ms; median
# over the kept rounds, marked when fewer than three):
# - EP16: 20 / 24 48.28 / 78.59, 48 / 48 35.18 / 56.70, 56 / 40 36.34 / 58.72,
#   56 / 48 34.92 / 56.35 (2 rounds), 56 / 56 34.51 / 55.61,
#   64 / 48 35.24 / 56.76, 64 / 56 34.74 (2 rounds) / 55.97.
# - EP32: 20 / 24 50.14 / 82.63, 48 / 48 36.93 / 58.99, 56 / 40 38.19 / 61.18,
#   56 / 48 36.89 / 58.53, 56 / 56 36.11 / 57.44, 64 / 48 36.94 / 58.63,
#   64 / 56 36.15 / 57.54.
# At EP32 56 / 56 has the lowest median checkpointed step in all four cells
# and the lowest geometric mean of the checkpointed-step ratios over them
# (0.7103; 64 / 56 0.7107); the screen's band does not separate 56 / 56,
# 64 / 56, 56 / 48 and 64 / 48 (within 2 % of the lowest). At EP16 29 of the
# 128 lines were left out (1 of the 128 at EP32) and the screen did not
# settle: only 64 / 48 kept three rounds in every cell (its provisional pick,
# geometric mean 0.7277). 56 / 56 was chosen at EP16 on the absolute
# checkpointed step and to match EP32: the lowest median at 32,768 tokens per
# rank, within 1 % of the lowest (56 / 48) at 16,384 (1.0061 uniform, 1.0081
# at 1.75x), where its uniform cell kept too few rounds for a ratio.
# The context recompute launch keeps 20 / 24, as at EP8.
#
# The rows of 0.4.12 for H 4096 / I 1024 / top-k 10 come from screens like
# the one of the 0.4.11 rows, one per device and layout, each with real EP on
# trays of one NVLink domain: forward / backward counts against the split
# these launches take in 0.4.11, 16,384 and 32,768 tokens per rank, uniform
# and with rank 0's experts at 1.75x the mean routed rows; four rounds
# interleaved with the previous split and a second process of it, order
# reversed in every second round, the slowest rank's median of timed
# repetitions 1-20; a line is left out when the median of repetitions 41-60 of
# one of its operations differs from that value by more than 2 %. In every
# screen every candidate is faster than the previous split beyond a band of at
# least 2 % in every operation of all four cells except the context
# recompute, which is within the band; every rank's output digests are the
# same as with the previous split. Pick: among the candidates whose geometric
# mean over the four cells of the checkpointed-step ratios is within the band
# (2 %) of the lowest, the one with the lowest forward geometric mean.
# Checkpointed-step geometric mean per candidate:
# - GB300 ((10, 3), 152 SMs) BF16 EP64 56 / 56 (the 512-expert layout
#   (64, 8), 16 trays), replacing the COMM_SMS row 20 / 24: 48 / 48 0.7333,
#   56 / 48 0.7303, 56 / 56 0.7189, 64 / 48 0.7317, 64 / 56 0.7201. 56 / 56
#   has the lowest of the five; the band does not separate it from 64 / 56,
#   56 / 48 and 64 / 48, and the forward geometric means do not separate it
#   from 56 / 48 (0.5930 against 0.5932; 0.5934 against 0.5930 over
#   repetitions 41-60). 2 of 112 lines left out.
# - GB200 ((10, 0), 152 SMs) BF16 EP16 56 / 48 ((16, 32), 4 trays) and EP32
#   64 / 48 ((32, 16), 8 trays), replacing the factory 40 / 40. EP16:
#   48 / 48 0.9432, 56 / 48 0.9354, 56 / 56 0.9271, 64 / 48 0.9358,
#   64 / 56 0.9292; EP32 (three candidates): 56 / 48 0.9250, 56 / 56 0.9116,
#   64 / 48 0.9248. Every candidate is within the band of the lowest, so the
#   forward geometric mean picks (EP16: 56 / 48 0.8843, 56 / 56 0.8850; EP32:
#   64 / 48 0.8854, 56 / 48 0.8869, 56 / 56 0.8873). 1 of 112 (EP16) and 0 of
#   80 (EP32) lines left out.
# - Rubin ((10, 7), 212 SMs) BF16 EP8 72 / 60 ((8, 64), two trays),
#   replacing the factory 40 / 40: 48 / 48 0.9186, 56 / 48 0.8974,
#   56 / 56 0.8646, 64 / 56 0.8532, 72 / 60 0.8385. The geometric mean falls
#   with every larger split up to 72 / 60, the top edge of the measured grid.
#   8 of 112 lines left out (7 by the rule above, all on the context
#   recompute; 1 whose split record was not read). In a later six-round
#   confirmation of the row, 80 / 64 and 88 / 72, timed as references only,
#   had checkpointed-step geometric means of 0.8261 and 0.8270 against 0.8449
#   for 72 / 60 (about 2 % lower); a larger split is a follow-up.
# Checkpointed step at 32,768 tokens per rank, uniform / 1.75x (ms, previous
# split -> row): GB300 EP64 51.82 / 84.31 -> 38.25 / 58.69; GB200 EP16
# 39.89 / 62.26 -> 37.55 / 58.19; GB200 EP32 41.12 / 65.06 -> 38.49 / 59.72;
# Rubin EP8 27.69 / 43.82 -> 23.41 / 35.77.
# Edge cells, timed after the pick (0 and 1 token per rank, 32,736 tokens per
# rank and ragged routing; every rank's output digests are the same as with
# the previous split in every cell): four rows are slower beyond the band
# (ms, previous split -> row). GB200 EP32 64 / 48 at 1 token per rank, in the
# later of two runs: the forward with saved context 0.3748 -> 0.3995, the
# forward without context 0.3572 -> 0.3817 and the schedule and forward
# without context 0.5007 -> 0.5169 (the earlier run read the two forward rows
# slower as well). GB200 EP16 56 / 48 at 0 tokens per rank: the schedule and
# forward without context 0.4088 -> 0.4158. The GB200 EP16 and EP32 rows are
# kept by an explicit owner decision with these four rows slower; a split
# that depends on the token count is a follow-up for EP32. Every other edge
# row is faster or within the band, including the EP32 checkpointed step
# with the context-saving forward at 0 and 1 token per rank.
# The context recompute launch keeps the previous split. On Rubin the row
# applies to BF16 routed weights only; MXFP8 launches keep the COMM_SMS row.
#
# The rows of 0.4.13 come from a four-round screen per device and layout, like
# the screens of the 0.4.12 rows, then a six-round confirmation of the leading
# counts by the rule of the 0.4.5 rows: a count qualifies when every row has a
# ratio from at least four rounds, no row is slower than the previous split
# beyond the band and at least one row is faster; the lowest geometric mean of
# the checkpointed-step ratios wins, a tie within 2 % going to the lower
# forward geometric mean. Each count was inserted into 0.4.11, which launches
# the same split as 0.4.12 for these shapes, and timed against it at two token
# counts per rank, uniform and with rank 0's experts hot; value = the slowest
# rank's median of repetitions 1-20; when the median of repetitions 41-60 of
# an operation differs from it by more than 2 %, that value is left out (B200)
# or the lower of the two is used (GB300, where the forward with 24 or fewer
# forward communication SMs, 20 / 24 included, stalls for several milliseconds
# in some windows). Every rank's output digests are the same as with the
# previous split in every cell.
# - B200 ((10, 0), 148 SMs) BF16 EP8 56 / 40 for H 4096 / I 1024 / top-k 10
#   (the 512-expert layout (8, 64), one 8-GPU node), replacing the factory
#   40 / 40; 16,384 and 32,768 tokens per rank, uniform and at 1.75x. Screen:
#   32 / 40 slower (forward +11 to +13 %); 40 / 48, 48 / 40, 48 / 48, 56 / 40
#   and 56 / 48 not slower. Confirmation of those five: 56 / 40 is the only
#   count that qualifies: the forward faster in three of the four cells, no
#   row slower (checkpointed-step geometric mean 0.9936, forward 0.9677); each
#   of the other four has one row with fewer than four rounds and none slower.
# - GB300 ((10, 3), 152 SMs) BF16 EP32 20 / 20 for H 3584 / I 3072 / top-k 16
#   (the 896-expert SiTU-GLU layout (32, 28), eight trays), replacing the
#   COMM_SMS row 20 / 24: the backward count only (the forward keeps 20);
#   8,190 and 16,380 tokens per rank, uniform and at 1.13x. Screen: 32 / 32,
#   40 / 40, 40 / 48, 48 / 48, 56 / 56, 12 / 24, 16 / 24 and 16 / 20 slower in
#   the forward and the checkpointed step, 20 / 20 not slower. Confirmation:
#   20 / 20 and 32 / 32, and 24 / 20 and 20 / 16 next to 20 / 20. 20 / 20 and
#   24 / 20 qualify (the backward at 16,380 tokens and 1.13x faster beyond the
#   band) and tie on the checkpointed step (0.9864 and 0.9880); 20 / 20 has
#   the lower forward geometric mean (0.9997 against 1.0014). 20 / 16 has no
#   faster row; 32 / 32 has 16 slower rows. With 20 / 20 the backward is
#   1.5-2.4 % and the checkpointed step 1.2-1.7 % faster in every cell; the
#   forward is unchanged. A record reading that counts both windows in
#   proportion reads 20 / 20 slower in three rows, each from one stalled
#   window of 20 / 20 (backend README).
# Edge cells, timed after the pick with ten rounds in all seven operations
# (value = the slowest rank's median of repetitions 41-60; ratio = the median
# over the rounds of the row against the mean of two processes of the previous
# split; band = the larger of 2 % and twice the median relative difference of
# those two processes; slower = beyond the band and slower in at least 8 of
# the 10 rounds): no row is slower. B200 at 0 and 1 token per rank, at 32,736
# and with ragged routing (one rank at 0, the others from 8,191 to 32,767);
# GB300 at 0 and 1 token per rank, at 1 token per rank with all 16 experts of
# every token on rank 0, and with ragged routing (one rank at 0, the others
# from 8,190 to 16,380). Closest to the band: B200 at 1 token per rank, the
# forward with saved context 0.4069 ms (second process 0.4095 ms) -> 0.4171 ms,
# ratio 1.0187, band 2.30 %, the row slower in 8 of 10 rounds; GB300 at 0
# tokens per rank, the checkpointed step 0.7875 ms (0.7897 ms) -> 0.7933 ms,
# ratio 1.0074, band 2 %, the row slower in 7 of 10 rounds.
# The context recompute launch keeps the previous split. On B200 the imbalance
# split (24 / 28 from 4.0x) still replaces the row under skew.
# Absolute times against the previous version: backend README, "Fixed split
# per launch shape".
#
# With warp-6 dispatch helpers enabled on the plain BF16 forward (0.4.15),
# B200 ((10, 0), 148 SMs) EP8 for H 4096 / I 1024 / top-k 10 moves from
# 56 / 40 to 32 / 40, GB200 ((10, 0), 152 SMs) EP4 for H 6144 / I 2048 /
# top-k 8 takes 18 / 40, and Rubin ((10, 7), 212 SMs) EP4 for H 4096 /
# I 1024 / top-k 8 takes 48 / 40 (three-round screens at 16,384 and 32,768
# tokens per rank, uniform routing; 10-round confirmation against 0.4.14).
SHAPE_COMM_SMS = {
    (10, 0): {
        148: {
            "bf16": {
                8: {
                    (4096, 1024, 10): (32, 40),
                    (4096, 2048, 8): (20, 20),
                    (5120, 2304, 6): (20, 20),
                    (6144, 2048, 8): (20, 24),
                }
            },
            "mxfp8": {
                4: {(4096, 2048, 8): (32, 28), (6144, 2048, 8): (32, 28)},
                8: {
                    (4096, 2048, 8): (32, 32),
                    (5120, 2304, 6): (32, 24),
                    (6144, 2048, 8): (40, 32),
                },
            },
        },
        152: {
            "bf16": {
                4: {(6144, 2048, 8): (18, 40)},
                8: {(4096, 1024, 10): (56, 48)},
                16: {(4096, 1024, 10): (56, 48)},
                32: {(4096, 1024, 10): (64, 48)},
            }
        },
    },
    (10, 3): {
        148: {
            "bf16": {
                8: {
                    (4096, 1024, 10): (56, 40),
                    (4096, 2048, 8): (20, 20),
                    (5120, 2304, 6): (20, 20),
                    (6144, 2048, 8): (20, 24),
                }
            },
            "mxfp8": {
                8: {
                    (4096, 2048, 8): (32, 32),
                    (5120, 2304, 6): (32, 24),
                    (6144, 2048, 8): (40, 32),
                }
            },
        },
        152: {
            "bf16": {
                8: {(4096, 1024, 10): (56, 48)},
                16: {(4096, 1024, 10): (56, 56)},
                32: {(3584, 3072, 16): (20, 20), (4096, 1024, 10): (56, 56)},
                64: {(4096, 1024, 10): (56, 56), (5120, 2304, 6): (24, 20)},
            },
            "mxfp8": {
                64: {(5120, 2304, 6): (44, 24)},
            },
        },
    },
    (10, 7): {
        212: {
            "bf16": {
                4: {(4096, 1024, 8): (48, 40)},
                8: {(4096, 1024, 10): (72, 60)},
            },
            "mxfp8": {
                4: {(4096, 2048, 8): (56, 48), (6144, 2048, 8): (56, 48)},
            },
        }
    },
}

# Per-launch source split of the router-weight-before-down BF16 forward
# (``MoKConfig.source_split_comm_sms``): the forward communication-SM count of a
# rank whose source rows exceed ``SOURCE_SPLIT_THRESHOLD`` times the mean source
# rows of the ranks, keyed by device compute capability, SM count and EP group
# size. The forward kernel decides per launch from its own schedule (the
# owner-rank route totals every rank holds alike), so only a source-rich rank
# moves SMs from its communication program to its compute tiles, whose shared
# expert grows with its source rows while its routed rows match the other
# ranks'. Only devices and group sizes with a measured gain have a row; "auto"
# resolves to None (the split off) elsewhere. Protocol and absolute times:
# backend README, "Source split".
SOURCE_SPLIT_COMM_SMS = {
    (10, 0): {148: {8: 16}, 152: {4: 16}},
    (10, 3): {152: {4: 16}},
}
SOURCE_SPLIT_THRESHOLD = 1.5


def resolve_source_split_comm_sms(ep_size, device=None):
    """Forward communication-SM count of a source-rich rank measured for EP
    group size ``ep_size`` on ``device`` (:data:`SOURCE_SPLIT_COMM_SMS`), or
    ``None`` when the device (compute capability and SM count) or group size
    has no row (the source split stays off).
    """
    import torch

    ep_size = int(ep_size)
    if ep_size < 1:
        raise ValueError(f"ep_size must be a positive group size, got {ep_size}")
    if device is None:
        device = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(device))
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    return SOURCE_SPLIT_COMM_SMS.get(capability, {}).get(sm_count, {}).get(ep_size)


def resolve_imbalance_comm_sms(precision, device=None):
    """(forward, backward) communication-SM split used under imbalanced routing
    for ``precision`` (``"bf16"`` or ``"mxfp8"``) on ``device``, or ``None``
    when the device (compute capability and SM count) has no measured row (the
    fixed split is kept).
    """
    import torch

    if precision not in MOK_PRECISIONS:
        raise ValueError(
            f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
        )
    if device is None:
        device = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(device))
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    return IMBALANCE_COMM_SMS.get(capability, {}).get(sm_count, {}).get(precision)


def _device_key(device=None):
    """Return ``(compute_capability, multi_processor_count)`` for ``device`` (or current CUDA device)."""
    import torch

    if device is None:
        device = torch.cuda.current_device()
    return (
        tuple(torch.cuda.get_device_capability(device)),
        int(torch.cuda.get_device_properties(device).multi_processor_count),
    )


def resolve_comm_sms(precision, ep_size, device=None):
    """Fixed (forward, backward) communication-SM split measured for
    ``precision`` (``"bf16"`` or ``"mxfp8"``) at EP group size ``ep_size`` on
    ``device``, or ``None`` when the device (compute capability and SM count),
    precision or group size has no measured row (the factory split is kept).
    """
    import torch

    if precision not in MOK_PRECISIONS:
        raise ValueError(
            f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
        )
    ep_size = int(ep_size)
    if ep_size < 1:
        raise ValueError(f"ep_size must be a positive group size, got {ep_size}")
    if device is None:
        device = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(device))
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    return (
        COMM_SMS.get(capability, {}).get(sm_count, {}).get(precision, {}).get(ep_size)
    )


def resolve_shape_comm_sms(precision, ep_size, device=None):
    """Fixed (forward, backward) splits per launch shape measured for
    ``precision`` (``"bf16"`` or ``"mxfp8"``) at EP group size ``ep_size`` on
    ``device`` (:data:`SHAPE_COMM_SMS`), as a new ``{(hidden, intermediate,
    topk): (forward, backward)}`` dict, or ``None`` when the device (compute
    capability and SM count), precision or group size has no shape row (every
    shape keeps the :func:`resolve_comm_sms` row or the factory split).
    """
    import torch

    if precision not in MOK_PRECISIONS:
        raise ValueError(
            f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
        )
    ep_size = int(ep_size)
    if ep_size < 1:
        raise ValueError(f"ep_size must be a positive group size, got {ep_size}")
    if device is None:
        device = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(device))
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    rows = (
        SHAPE_COMM_SMS.get(capability, {})
        .get(sm_count, {})
        .get(precision, {})
        .get(ep_size)
    )
    return dict(rows) if rows else None


def resolve_imbalance_threshold(precision, device=None):
    """Load ratio (hottest rank over the mean per-rank routed load) from which
    the imbalance split of ``precision`` (``"bf16"`` or ``"mxfp8"``) applies:
    the measured row of ``device`` in :data:`IMBALANCE_DEVICE_THRESHOLDS`
    (compute capability and SM count) when given and present, else the
    precision's :data:`IMBALANCE_THRESHOLDS` value.
    """
    if precision not in MOK_PRECISIONS:
        raise ValueError(
            f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
        )
    if device is not None:
        import torch

        capability = tuple(torch.cuda.get_device_capability(device))
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        threshold = (
            IMBALANCE_DEVICE_THRESHOLDS.get(capability, {})
            .get(sm_count, {})
            .get(precision)
        )
        if threshold is not None:
            return threshold
    return IMBALANCE_THRESHOLDS[precision]


def prepare_mok_bf16(
    *,
    ep_size=16,
    local_experts=16,
    topk=8,
    clamped_swiglu=False,
    fp32_wgrad=False,
    router_weight_position="after_down",
    router_weight_gradient="quotient",
    shared_expert="unscaled",
    activation="swiglu",
    mxfp8_transposed="source",
):
    """Prepare the explicit Cake MoK training backend.

    Returns an adapter with ``build_schedule``, ``forward``,
    ``recompute_forward_context`` and ``backward`` methods using the public
    Mixture of Kittens functional signatures. Use
    :func:`create_mok_bf16_workspace` for caller-owned workspace and metadata.
    All compute uses the standalone CUDA sources shipped here.

    Routed experts run in BF16, or natively in MXFP8 when the routed weights
    are caller-prequantized MXFP8 tuples (see
    :func:`quantize_mok_mxfp8_weights`); the shared expert stays BF16.
    ``swiglu_limit`` (a per-call runtime value) selects clamped SwiGLU,
    ``silu(min(gate, L)) * clamp(up, -L, L)``, for routed and shared experts.
    ``clamped_swiglu`` and ``fp32_wgrad`` choose the kernels compiled now;
    call the adapter's ``prepare``/``prepare_recompute`` for any other
    variant before CUDA Graph capture. With ``fp32_wgrad=True``, ``backward``
    adds every weight gradient into caller-owned FP32 accumulators passed as
    ``weight_grad_accumulators``.

    ``router_weight_position`` (one of :data:`ROUTER_WEIGHT_POSITIONS`)
    places each route's FP32 router weight ``w``. ``"after_down"`` (default)
    weights the routed expert's output in the combine,
    ``y = S(x) + sum_k w_k E_k(x)``. ``"before_down"`` weights the SwiGLU
    activation ``a`` before the down projection, ``h = BF16(w * a)``, and sums
    the routed outputs unweighted; its router-weight gradient is
    ``dot(dh, a)`` (``dh`` the gradient of ``h``), defined at a zero weight.
    ``"before_down"`` runs clamped SwiGLU only (``clamped_swiglu=True`` and a
    ``swiglu_limit`` on every call), BF16 routed weights only, FP32
    weight-gradient accumulation only (``fp32_wgrad=True``), on sm_100a,
    sm_103a and sm_107a; ``recompute_forward_context`` then takes the
    forward's ``router_weights``.

    ``router_weight_gradient`` (one of :data:`ROUTER_WEIGHT_GRADIENTS`),
    ``shared_expert`` (one of :data:`SHARED_EXPERT_MODES`) and ``activation``
    (one of :data:`ACTIVATIONS`) are explicit modes; the defaults
    (``"quotient"``, ``"unscaled"``, ``"swiglu"``) keep the behavior and every
    bit above. ``"quotient"`` computes the ``"after_down"`` router-weight
    gradient as ``dot(dh, h) / w`` with ``dh`` from ``BF16(w * dy)`` (zero at
    a zero weight); ``"direct"`` as ``dot(dh, h)`` with ``dh`` from the
    unscaled ``dy`` and the activation gradient ``w * dh`` (defined at a zero
    weight; the down-projection weight gradient keeps ``BF16(w * dy)``).
    ``shared_expert="scaled"`` multiplies the shared expert's output by a
    per-token FP32 scale ``s``: ``forward`` and ``backward`` take it as
    ``shared_scale`` (FP32 ``[tokens]``), ``y = s * S(x) + sum_k w_k E_k(x)``,
    and ``backward`` returns ``d_shared_scale = dot(dy, S(x))`` as a ninth
    item (defined at ``s = 0``). ``activation="clamped_swiglu"`` is
    ``clamped_swiglu=True``. ``activation="situ_glu"`` runs the routed
    activation ``beta tanh(gate / beta) sigmoid(gate) lb tanh(up / lb)``:
    ``forward``, ``recompute_forward_context`` and ``backward`` take
    ``situ_beta`` and ``situ_lb`` (finite positive floats, run-time values
    fixed inside a captured CUDA graph, as ``swiglu_limit``).
    ``shared_expert="none"`` has no shared expert,
    ``y = sum_k w_k E_k(x)``: every call takes ``None`` for the shared
    weights, the forward context's shared fields are ``None``, and
    ``backward`` takes the three routed FP32 accumulators (gate, up, down) and
    returns ``None`` for the three shared weight gradients.

    Prepare and warm up outside graph capture. Supported scheduler layouts
    (EP, local experts) are (1, 4) and (4, 4) for diagnostics (top-k 2 in
    both positions, top-k 8 with ``"after_down"``), 256 routed experts at EP
    4/8/16/32/64 and 288 routed experts at EP 8/32 with top-k 2 or 8
    (``"after_down"``), 384 routed experts at EP 4/8/16/32/64 ((4, 96),
    (8, 48), (16, 24), (32, 12), (64, 6)) with top-k 6 (``"before_down"``),
    512 routed experts at EP 8/16/32/64 ((8, 64), (16, 32), (32, 16),
    (64, 8)) with top-k 10, which runs only with ``"after_down"``, plain
    SwiGLU, ``fp32_wgrad=True``,
    ``router_weight_gradient="direct"``, ``shared_expert="scaled"`` and BF16
    routed weights, and 896 routed experts at EP 64/32/16/8 ((64, 14),
    (32, 28), (16, 56), (8, 112)) with top-k 16, which runs only with
    ``"after_down"``,
    ``activation="situ_glu"``,
    ``fp32_wgrad=True``, ``router_weight_gradient="direct"``,
    ``shared_expert="none"`` and BF16 routed weights; both on sm_100a,
    sm_103a and sm_107a (:data:`MODE_GROUPS`). The ``"direct"``, ``"scaled"``,
    ``"none"`` and ``"situ_glu"`` modes run with those configurations only.
    Any other combination raises before any kernel is loaded or launched:
    ``TypeError`` for a position, router-weight gradient, shared-expert mode
    or activation that is not a ``str``, an ``ep_size``, ``local_experts`` or
    ``topk`` that is not an ``int`` (a ``bool`` included) and a
    ``clamped_swiglu`` or ``fp32_wgrad`` that is not a ``bool``, in both
    positions; ``ValueError`` for every other value.
    Tokens, hidden/intermediate widths and per-rank source counts
    remain runtime values subject to the documented alignment constraints.
    This is a synthetic training experiment, with no full-model or optimizer
    integration.

    ``mxfp8_transposed`` (one of :data:`MXFP8_TRANSPOSED_MODES`) selects the
    token-direction MXFP8 copies of the routed activations that the routed
    weight gradients read (MXFP8 routed experts only). ``"source"`` (default)
    is the behavior above, every bit: ``x_t = Q_tok(x)`` and
    ``h_t = Q_tok(h)``, the BF16 routed input and SwiGLU activation quantized
    along the token dimension.
    ``"requantized"`` quantizes the BF16 dequantized values of the
    feature-direction copies that the forward GEMMs read,
    ``x_t = Q_tok(DQ(Q_feat(x)))`` and ``h_t = Q_tok(DQ(Q_feat(h)))`` with
    ``DQ(code, byte) = code * 2**(byte - 127)``, wherever the kernels build
    them (the forward, ``recompute_forward_context`` and the backward's replay
    of later macro batches; plain and clamped SwiGLU; BF16 and FP32
    weight-gradient accumulation), with the recipe's round to nearest. The
    forward outputs, the feature-direction copies, the stored E4M3 gate and
    up and every other saved tensor keep the ``"source"`` bits; only the
    routed weight gradients read other operands. ``"requantized"`` runs MXFP8
    routed weights only (a call with BF16 routed weights raises), with
    ``"after_down"`` outside the :data:`MODE_GROUPS` groups, on sm_100a and
    sm_103a; it compiles the MXFP8 kernels of the SwiGLU variant at
    construction (call ``prepare(swiglu_limit, mxfp8=True)`` for the other
    variant before CUDA Graph capture). A mode that is not a ``str`` raises
    ``TypeError`` with the other types; an unknown one, or one with another
    configuration or device, ``ValueError``, before any kernel is loaded.
    """
    from .backend import MoKFunctional

    return MoKFunctional(
        ep_size,
        local_experts,
        topk,
        clamped_swiglu=clamped_swiglu,
        fp32_wgrad=fp32_wgrad,
        router_weight_position=router_weight_position,
        router_weight_gradient=router_weight_gradient,
        shared_expert=shared_expert,
        activation=activation,
        mxfp8_transposed=mxfp8_transposed,
    )


@dataclass(frozen=True, slots=True)
class ResolvedMoKSchedule:
    """Read-only view of the communication and batching schedule resolved for a workspace.

    Exposed as ``workspace.resolved_schedule`` and returned by :func:`resolve_mok_schedule`,
    so callers can log and checkpoint the exact split without duplicating table rules.
    """

    precision: str
    ep_size: int
    capability: tuple[int, int] | None
    sm_count: int | None
    hidden_size: int | None
    intermediate_size: int | None
    topk: int | None
    fwd_num_comm_sms: int
    bwd_num_comm_sms: int
    source: str
    bf16_comm_sms: tuple[int, int]
    mxfp8_comm_sms: tuple[int, int]
    shape_comm_sms: tuple[tuple[str, int, int, int, int, int], ...]
    imbalance_comm_sms: tuple[int, int] | None
    imbalance_threshold: float | None
    source_split_comm_sms: int | None
    source_split_threshold: float | None
    minibatch_size: int
    macrobatch_size: int
    _auto_fallback: tuple[int, tuple[int, int] | None, int | None, bool, bool] | None = None

    def for_launch(
        self,
        precision: str,
        intermediate_size: int | None = None,
        *,
        hidden_size: int | None = None,
        topk: int | None = None,
    ) -> tuple[int, int, str]:
        """Resolve ``(fwd_comm_sms, bwd_comm_sms, source)`` for one launch, mirroring ``_comm_split``."""
        if precision not in MOK_PRECISIONS:
            raise ValueError(
                f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
            )
        h = self.hidden_size if hidden_size is None else hidden_size
        i = self.intermediate_size if intermediate_size is None else intermediate_size
        k = self.topk if topk is None else topk
        if self.shape_comm_sms and h is not None and i is not None and k is not None:
            key = (precision, h, i, k)
            for row in self.shape_comm_sms:
                if tuple(row[:4]) == key:
                    return int(row[4]), int(row[5]), "shape_table"
        if self._auto_fallback is not None:
            ep, cap, sm, has_bf16, has_mxfp8 = self._auto_fallback
            has_row = has_mxfp8 if precision == "mxfp8" else has_bf16
            if has_row:
                pair = self.mxfp8_comm_sms if precision == "mxfp8" else self.bf16_comm_sms
                return int(pair[0]), int(pair[1]), "comm_table"
            if h is not None and i is not None and k is not None and sm is not None:
                fwd, bwd = resolve_fallback_comm_sms(
                    precision, ep, h, i, k, capability=cap, sm_count=sm
                )
                return fwd, bwd, "fallback"
            pair = self.mxfp8_comm_sms if precision == "mxfp8" else self.bf16_comm_sms
            return int(pair[0]), int(pair[1]), "factory"
        pair = self.mxfp8_comm_sms if precision == "mxfp8" else self.bf16_comm_sms
        return int(pair[0]), int(pair[1]), "explicit"

    def as_dict(self):
        """JSON-friendly dict for trainer logging / checkpoint metadata."""
        return {
            "precision": self.precision,
            "ep_size": self.ep_size,
            "capability": list(self.capability) if self.capability is not None else None,
            "sm_count": self.sm_count,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "topk": self.topk,
            "fwd_num_comm_sms": self.fwd_num_comm_sms,
            "bwd_num_comm_sms": self.bwd_num_comm_sms,
            "source": self.source,
            "bf16_comm_sms": list(self.bf16_comm_sms),
            "mxfp8_comm_sms": list(self.mxfp8_comm_sms),
            "shape_comm_sms": [list(row) for row in self.shape_comm_sms],
            "imbalance_comm_sms": (
                list(self.imbalance_comm_sms) if self.imbalance_comm_sms is not None else None
            ),
            "imbalance_threshold": self.imbalance_threshold,
            "source_split_comm_sms": self.source_split_comm_sms,
            "source_split_threshold": self.source_split_threshold,
            "minibatch_size": self.minibatch_size,
            "macrobatch_size": self.macrobatch_size,
        }


def _even_comm_sms(raw: float, sm_count: int) -> int:
    """Round ``raw`` to an even integer in ``[12, sm_count // 2]``."""
    upper = max(12, (sm_count // 2) & ~1)
    rounded = int(round(raw / 2.0)) * 2
    return max(12, min(upper, rounded))


def resolve_fallback_comm_sms(
    precision,
    ep_size,
    hidden_size,
    intermediate_size,
    topk,
    *,
    device=None,
    capability=None,
    sm_count=None,
):
    """Documented heuristic ``(forward, backward)`` communication-SM split for configurations
    without an explicit ``SHAPE_COMM_SMS`` or ``COMM_SMS`` row.

    Derived from measured B200 / GB200 / B300 / GB300 / VR200 splits:
    - Narrow-I shapes (``I <= 1280``, high NVLink-bytes-per-FLOP) allocate ~35% / ~30–34%
      of SMs in BF16 and ~40% / ~34% in MXFP8.
    - Compute-rich wide-I shapes (``I >= 1536``, such as 4096/2048/8, 6144/2048/8,
      5120/2304/6) allocate ~14% / ~16% of SMs in BF16 (e.g. 20–22 / 24 on 148–152 SMs)
      and ~24% / ~19% in MXFP8 (e.g. 36 / 28 on 148–152 SMs), avoiding the over-provisioned
      40 / 40 factory split while never overriding any measured table row.
    """
    if precision not in MOK_PRECISIONS:
        raise ValueError(
            f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
        )
    if type(ep_size) is not int or ep_size <= 0:
        raise ValueError(f"ep_size must be a positive integer, got {ep_size!r}")
    if (
        type(hidden_size) is not int
        or hidden_size <= 0
        or type(intermediate_size) is not int
        or intermediate_size <= 0
        or type(topk) is not int
        or topk <= 0
    ):
        raise ValueError("hidden_size, intermediate_size and topk must be positive integers")
    if sm_count is None:
        _, sm_count = _device_key(device)
    if precision == "bf16":
        if intermediate_size <= 1280:
            fwd_frac = 0.35
            bwd_frac = 0.34 if ep_size >= 16 else 0.30
        elif sm_count >= 180:
            fwd_frac = 0.19
            bwd_frac = 0.19
        else:
            fwd_frac = 0.14
            bwd_frac = 0.16
    else:
        if intermediate_size <= 1280:
            fwd_frac = 0.40
            bwd_frac = 0.34
        elif sm_count >= 180:
            fwd_frac = 0.26
            bwd_frac = 0.23
        else:
            fwd_frac = 0.24
            bwd_frac = 0.19
    return _even_comm_sms(fwd_frac * sm_count, sm_count), _even_comm_sms(
        bwd_frac * sm_count, sm_count
    )


def resolve_mok_schedule(
    precision,
    ep_size,
    *,
    hidden_size=None,
    intermediate_size=None,
    topk=None,
    device=None,
    capability=None,
    sm_count=None,
    fwd_num_comm_sms="auto",
    bwd_num_comm_sms="auto",
    imbalance_comm_sms="auto",
    imbalance_threshold="auto",
    source_split_comm_sms="auto",
    source_split_threshold=SOURCE_SPLIT_THRESHOLD,
    minibatch_size=4096,
    macrobatch_size=131072,
    num_local_tokens=None,
):
    """Resolve the complete read-only :class:`ResolvedMoKSchedule` without creating a workspace.

    Pure host-callable when ``capability`` and ``sm_count`` are given (no GPU or process
    group needed); otherwise reads them from ``device`` (or the current CUDA device).
    """
    if precision not in MOK_PRECISIONS:
        raise ValueError(
            f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
        )
    if type(ep_size) is not int or ep_size <= 0:
        raise ValueError(f"ep_size must be a positive integer, got {ep_size!r}")
    auto = (fwd_num_comm_sms == "auto", bwd_num_comm_sms == "auto")
    if any(auto) and not all(auto):
        raise ValueError(
            'fwd_num_comm_sms and bwd_num_comm_sms must both be "auto" or both '
            "be communication-SM counts"
        )
    if capability is None or sm_count is None:
        dev_cap, dev_sm = _device_key(device)
        if capability is None:
            capability = dev_cap
        if sm_count is None:
            sm_count = dev_sm
    else:
        capability = tuple(capability)
    resolved_mb = (
        8192
        if minibatch_size == "auto"
        and ep_size <= 8
        and num_local_tokens is not None
        and num_local_tokens >= 32768
        and macrobatch_size % 8192 == 0
        else (4096 if minibatch_size == "auto" else minibatch_size)
    )
    if all(auto):
        bf16_row = COMM_SMS.get(capability, {}).get(sm_count, {}).get("bf16", {}).get(ep_size)
        mxfp8_row = COMM_SMS.get(capability, {}).get(sm_count, {}).get("mxfp8", {}).get(ep_size)
        bf16_pair = bf16_row or _FACTORY_COMM_SMS
        mxfp8_pair = mxfp8_row or _FACTORY_COMM_SMS
        shape_rows = tuple(
            (routed, *shape, *split)
            for routed in MOK_PRECISIONS
            for shape, split in sorted(
                (
                    SHAPE_COMM_SMS.get(capability, {})
                    .get(sm_count, {})
                    .get(routed, {})
                    .get(ep_size)
                    or {}
                ).items()
            )
        )
        auto_fb = (ep_size, capability, sm_count, bf16_row is not None, mxfp8_row is not None)
    else:
        bf16_pair = (int(fwd_num_comm_sms), int(bwd_num_comm_sms))
        mxfp8_pair = bf16_pair
        shape_rows = ()
        auto_fb = None
    if isinstance(imbalance_comm_sms, str):
        if imbalance_comm_sms != "auto":
            raise ValueError(
                'imbalance_comm_sms must be "auto", None or a (forward, backward) pair'
            )
        imbalance_comm_sms = (
            IMBALANCE_COMM_SMS.get(capability, {}).get(sm_count, {}).get(precision)
        )
    elif imbalance_comm_sms is not None:
        imbalance_comm_sms = tuple(imbalance_comm_sms)
    if isinstance(imbalance_threshold, str):
        if imbalance_threshold != "auto":
            raise ValueError('imbalance_threshold must be "auto" or a number')
        imbalance_threshold = (
            IMBALANCE_DEVICE_THRESHOLDS.get(capability, {})
            .get(sm_count, {})
            .get(precision, IMBALANCE_THRESHOLDS[precision])
        )
    if isinstance(source_split_comm_sms, str):
        if source_split_comm_sms != "auto":
            raise ValueError('source_split_comm_sms must be "auto", None or a count')
        source_split_comm_sms = (
            SOURCE_SPLIT_COMM_SMS.get(capability, {}).get(sm_count, {}).get(ep_size)
        )
    prelim = ResolvedMoKSchedule(
        precision=precision,
        ep_size=ep_size,
        capability=capability,
        sm_count=sm_count,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        topk=topk,
        fwd_num_comm_sms=0,
        bwd_num_comm_sms=0,
        source="",
        bf16_comm_sms=bf16_pair,
        mxfp8_comm_sms=mxfp8_pair,
        shape_comm_sms=shape_rows,
        imbalance_comm_sms=imbalance_comm_sms,
        imbalance_threshold=imbalance_threshold if imbalance_comm_sms is not None else None,
        source_split_comm_sms=source_split_comm_sms,
        source_split_threshold=(
            source_split_threshold if source_split_comm_sms is not None else None
        ),
        minibatch_size=resolved_mb,
        macrobatch_size=macrobatch_size,
        _auto_fallback=auto_fb,
    )
    fwd, bwd, src = prelim.for_launch(
        precision, intermediate_size, hidden_size=hidden_size, topk=topk
    )
    return ResolvedMoKSchedule(
        precision=precision,
        ep_size=ep_size,
        capability=capability,
        sm_count=sm_count,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        topk=topk,
        fwd_num_comm_sms=fwd,
        bwd_num_comm_sms=bwd,
        source=src,
        bf16_comm_sms=bf16_pair,
        mxfp8_comm_sms=mxfp8_pair,
        shape_comm_sms=shape_rows,
        imbalance_comm_sms=imbalance_comm_sms,
        imbalance_threshold=imbalance_threshold if imbalance_comm_sms is not None else None,
        source_split_comm_sms=source_split_comm_sms,
        source_split_threshold=(
            source_split_threshold if source_split_comm_sms is not None else None
        ),
        minibatch_size=resolved_mb,
        macrobatch_size=macrobatch_size,
        _auto_fallback=auto_fb,
    )


def create_mok_bf16_workspace(
    *,
    group,
    device,
    num_local_tokens,
    hidden_size,
    topk,
    source_capacity=None,
    fwd_num_comm_sms="auto",
    bwd_num_comm_sms="auto",
    minibatch_size=4096,
    macrobatch_size=32768,
    schedule_capacity_multiplier=3 / 16,
    precision="bf16",
    imbalance_comm_sms="auto",
    imbalance_threshold="auto",
    source_split_comm_sms="auto",
    source_split_threshold=1.5,
):
    """Collectively create a caller-owned ``(config, workspace)`` pair.

    The process group must be initialized and its CUDA device current.
    Source input counts may differ across ranks, including zero. Common
    physical capacity is negotiated once; optional ``source_capacity``
    reserves future growth and must agree across ranks. Returned workspace
    exposes ``source_capacity`` and physical ``storage``. Defaults describe
    a small toy ring; see the backend README for capacity and reuse rules.
    The same workspace serves BF16 and MXFP8 routed experts.
    Call outside CUDA Graph capture; retain the workspace for every replay.
    A routed-row overflow traps the kernel: a ``schedule_capacity_multiplier``
    of at least ``ceil((min(topk, E) * T * EP + E * 255) / (T * topk)) / EP``
    (``E`` local experts, ``T`` the physical source rows, at least the
    largest rank's source rows or ``source_capacity``, ``EP`` the group
    size; about ``(EP + 1) / EP``) holds every routing; any positive
    multiplier is accepted. Every rank passes the same configuration, so
    compute the multiplier from a row bound all ranks agree on, such as
    ``source_capacity`` (the bound decreases as ``T`` grows).

    ``fwd_num_comm_sms`` / ``bwd_num_comm_sms`` are the fixed (forward, backward)
    communication-SM counts of every launch. ``"auto"`` (default, for both)
    gives each launch the measured row of the device, the launch's routed
    precision (BF16 or MXFP8 routed weights) and the EP group size
    (:func:`resolve_comm_sms`, :data:`COMM_SMS`; B300 BF16 at EP8: 24 / 40,
    GB300 BF16 at EP4-64: 20 / 24, GB300 MXFP8 at EP8/32/64: 44 / 36,
    Rubin (212 SMs) MXFP8 at EP8: 60 / 60) and the
    factory split 40 / 40 where there is no row, whatever ``precision`` the
    workspace was created with (``MoKConfig.bf16_comm_sms`` /
    ``mxfp8_comm_sms``), except a forward or backward launch whose shape (the
    workspace's ``hidden_size`` and ``topk``, the routed intermediate width)
    has a measured row of the device, routed precision and group size, which
    takes that row's count (:func:`resolve_shape_comm_sms`,
    :data:`SHAPE_COMM_SMS`, ``MoKConfig.shape_comm_sms``; BF16 at EP8:
    H 4096 / I 1024 / top-k 10, the 512-expert layout (8, 64): GB300 and
    GB200 56 / 48, B300 and B200 56 / 40, Rubin (212 SMs) 72 / 60;
    H 5120 / I 2304 / top-k 6, the 384-expert layout (8, 48): B200 20 / 40;
    BF16 at EP16, EP32 and EP64: H 4096 / I 1024 / top-k 10, the 512-expert
    layouts (16, 32), (32, 16) and (64, 8): GB300 56 / 56 at all three,
    GB200 56 / 48 at EP16 and 64 / 48 at EP32; BF16 at EP32:
    H 3584 / I 3072 / top-k 16, the 896-expert layout (32, 28): GB300
    20 / 20; a context recompute launch keeps the row above). The returned
    ``fwd_num_comm_sms`` / ``bwd_num_comm_sms`` hold the row of
    ``precision``; on such a config a ``dataclasses.replace`` of
    ``fwd_num_comm_sms`` / ``bwd_num_comm_sms`` alone changes no launch:
    create the workspace with integers, or replace ``bf16_comm_sms`` /
    ``mxfp8_comm_sms`` and ``shape_comm_sms`` too. A pair of integers sets the
    fixed split of every launch of both routed precisions; on a device with an
    imbalance row the imbalance split still replaces it under skew unless
    ``imbalance_comm_sms=None``. The split changes time only, never an output
    bit.
    ``imbalance_comm_sms`` is the (forward, backward) communication-SM split the
    launches switch to while the hottest rank's routed-row load is at least
    ``imbalance_threshold`` times the mean per-rank load (observed on the
    gathered expert IDs of each step without a host synchronization; the counts
    are identical on every rank, each rank applies its own latest completed
    observation; a CUDA Graph keeps the split in force at its capture, and
    layers that share one workspace share its latest observation). ``"auto"``
    (default) takes the measured row of the device for ``precision``
    (:func:`resolve_imbalance_comm_sms`, keyed by compute capability and SM
    count; B200 BF16: 24 / 28, B200 MXFP8: 44 / 36, Rubin (212 SMs) MXFP8:
    72 / 60, no row elsewhere - GB200, GB300 and B300 included - so the fixed
    split stays in force there),
    ``None`` keeps the fixed split and a pair sets it. ``precision`` selects
    that row and the threshold.
    ``imbalance_threshold`` ``"auto"`` (default) takes the measured ratio of
    the device and ``precision`` (:func:`resolve_imbalance_threshold`;
    :data:`IMBALANCE_DEVICE_THRESHOLDS`, else :data:`IMBALANCE_THRESHOLDS`):
    BF16 4, between the 3x load ratio, where its split shows no gain, and 5.6x,
    where it gains 1-2 %; MXFP8 2.7, between 2.4x (no gain) and 3x (gains 1 %);
    Rubin MXFP8 1.5, its split gaining from the measured 1.51x up. A number
    sets the ratio. Balanced steps never switch.
    ``MoKConfig.comm_split_log`` (default ``False``; ``dataclasses.replace(config,
    comm_split_log=True)`` on the returned config) prints each split change per
    rank to stderr.
    ``source_split_comm_sms`` is the forward communication-SM count of a rank
    whose source rows exceed ``source_split_threshold`` times the mean source
    rows of the ranks, for the router-weight-before-down BF16 forward: its
    kernel decides per launch on the device from that launch's schedule, so
    CUDA Graph replays and layers that share a workspace decide from their
    own routing, and only such a rank changes its count (when the count is
    below the forward count in force). ``"auto"`` (default) takes the measured
    row of the device and EP group size (:func:`resolve_source_split_comm_sms`,
    :data:`SOURCE_SPLIT_COMM_SMS`) and ``None`` where there is none; ``None``
    keeps the forward count and an even count sets it. The split changes time
    only, never an output bit.
    """
    from .workspace import MoKConfig
    from .backend import create_source_workspace

    if precision not in MOK_PRECISIONS:
        raise ValueError(
            f"precision must be one of {MOK_PRECISIONS}, got {precision!r}"
        )
    # Validate every argument before resolving "auto" (which reads the group
    # size and the device), so malformed arguments fail before any collective.
    auto = (fwd_num_comm_sms == "auto", bwd_num_comm_sms == "auto")
    if any(auto) and not all(auto):
        raise ValueError(
            'fwd_num_comm_sms and bwd_num_comm_sms must both be "auto" or both '
            "be communication-SM counts"
        )
    if isinstance(imbalance_comm_sms, str):
        if imbalance_comm_sms != "auto":
            raise ValueError(
                'imbalance_comm_sms must be "auto", None or a (forward, backward) pair'
            )
    elif imbalance_comm_sms is not None:
        imbalance_comm_sms = tuple(imbalance_comm_sms)
        if len(imbalance_comm_sms) != 2:
            raise ValueError(
                "imbalance_comm_sms must be a (forward, backward) pair of counts"
            )
    if isinstance(imbalance_threshold, str) and imbalance_threshold != "auto":
        raise ValueError('imbalance_threshold must be "auto" or a number')
    if isinstance(source_split_comm_sms, str) and source_split_comm_sms != "auto":
        raise ValueError('source_split_comm_sms must be "auto", None or a count')
    routed_comm_sms = {}
    shape_comm_sms = None
    auto_comm_fallback = None
    cap = sm_count = None
    ep_size = None
    if minibatch_size == "auto":
        import torch.distributed as dist

        if ep_size is None:
            ep_size = dist.get_world_size(group)
        minibatch_size = (
            8192
            if ep_size <= 8 and num_local_tokens >= 32768 and macrobatch_size % 8192 == 0
            else 4096
        )
    if all(auto):
        import torch.distributed as dist

        ep_size = dist.get_world_size(group)
        cap, sm_count = _device_key(device)
        bf16_row = resolve_comm_sms("bf16", ep_size, device)
        mxfp8_row = resolve_comm_sms("mxfp8", ep_size, device)
        routed_comm_sms = {
            "bf16": bf16_row or _FACTORY_COMM_SMS,
            "mxfp8": mxfp8_row or _FACTORY_COMM_SMS,
        }
        fwd_num_comm_sms, bwd_num_comm_sms = routed_comm_sms[precision]
        shape_comm_sms = (
            tuple(
                (routed, *shape, *split)
                for routed in MOK_PRECISIONS
                for shape, split in sorted(
                    (resolve_shape_comm_sms(routed, ep_size, device) or {}).items()
                )
            )
            or None
        )
        auto_comm_fallback = (
            ep_size,
            cap,
            sm_count,
            bf16_row is not None,
            mxfp8_row is not None,
        )
    if isinstance(imbalance_comm_sms, str):
        imbalance_comm_sms = resolve_imbalance_comm_sms(precision, device)
    if isinstance(imbalance_threshold, str):
        import torch

        imbalance_threshold = resolve_imbalance_threshold(
            precision, torch.cuda.current_device() if device is None else device
        )
    if isinstance(source_split_comm_sms, str):
        import torch.distributed as dist

        if ep_size is None:
            ep_size = dist.get_world_size(group)
        source_split_comm_sms = resolve_source_split_comm_sms(ep_size, device)
    config = MoKConfig(
        fwd_num_comm_sms=fwd_num_comm_sms,
        bwd_num_comm_sms=bwd_num_comm_sms,
        imbalance_comm_sms=imbalance_comm_sms,
        imbalance_threshold=imbalance_threshold,
        minibatch_size=minibatch_size,
        macrobatch_size=macrobatch_size,
        schedule_capacity_multiplier=schedule_capacity_multiplier,
        source_split_comm_sms=source_split_comm_sms,
        source_split_threshold=source_split_threshold,
        bf16_comm_sms=routed_comm_sms.get("bf16"),
        mxfp8_comm_sms=routed_comm_sms.get("mxfp8"),
        shape_comm_sms=shape_comm_sms,
        auto_comm_fallback=auto_comm_fallback,
    )
    workspace = create_source_workspace(
        config,
        group,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_size,
        topk=topk,
        source_capacity=source_capacity,
    )
    if hasattr(workspace, "storage"):
        ws_ep = ep_size if ep_size is not None else workspace.storage.ep_size
        if cap is None or sm_count is None:
            try:
                cap, sm_count = _device_key(device)
            except Exception:
                cap, sm_count = None, None
        bf_pair = routed_comm_sms.get("bf16", (fwd_num_comm_sms, bwd_num_comm_sms))
        mx_pair = routed_comm_sms.get("mxfp8", (fwd_num_comm_sms, bwd_num_comm_sms))
        prelim = ResolvedMoKSchedule(
            precision=precision,
            ep_size=ws_ep,
            capability=cap,
            sm_count=sm_count,
            hidden_size=hidden_size,
            intermediate_size=None,
            topk=topk,
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            source="explicit" if auto_comm_fallback is None else "comm_table",
            bf16_comm_sms=bf_pair,
            mxfp8_comm_sms=mx_pair,
            shape_comm_sms=shape_comm_sms or (),
            imbalance_comm_sms=imbalance_comm_sms,
            imbalance_threshold=(
                imbalance_threshold if imbalance_comm_sms is not None else None
            ),
            source_split_comm_sms=source_split_comm_sms,
            source_split_threshold=(
                source_split_threshold if source_split_comm_sms is not None else None
            ),
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            _auto_fallback=auto_comm_fallback,
        )
        fwd_r, bwd_r, src_r = prelim.for_launch(
            precision, None, hidden_size=hidden_size, topk=topk
        )
        workspace.storage.resolved_schedule = ResolvedMoKSchedule(
            precision=precision,
            ep_size=ws_ep,
            capability=cap,
            sm_count=sm_count,
            hidden_size=hidden_size,
            intermediate_size=None,
            topk=topk,
            fwd_num_comm_sms=fwd_r,
            bwd_num_comm_sms=bwd_r,
            source=src_r,
            bf16_comm_sms=bf_pair,
            mxfp8_comm_sms=mx_pair,
            shape_comm_sms=shape_comm_sms or (),
            imbalance_comm_sms=imbalance_comm_sms,
            imbalance_threshold=(
                imbalance_threshold if imbalance_comm_sms is not None else None
            ),
            source_split_comm_sms=source_split_comm_sms,
            source_split_threshold=(
                source_split_threshold if source_split_comm_sms is not None else None
            ),
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            _auto_fallback=auto_comm_fallback,
        )
    return config, workspace


def quantize_mok_mxfp8_weights(gate, up, down=None, *, blocks="1x32", mode="both"):
    """Prequantize routed expert weights for native MXFP8 MoK training.

    ``gate``/``up`` are ``[E_local, I, H]`` and ``down`` is ``[E_local, H, I]``
    (optional when ``mode="recompute"``). ``blocks`` is ``"1x32"`` (BF16) or
    ``"32x32"`` (BF16 or FP32; single-pass fused CUDA kernel on GPU).
    ``mode`` selects the materialized layouts:
    - ``"both"`` (default): returns ``(forward_weights, backward_weights)``.
    - ``"forward"``: returns ``((g, gs), (u, us), (d, ds))``.
    - ``"recompute"``: returns ``((g, gs), (u, us))``.
    - ``"backward"``: returns ``((g, gs, gt, gst), (u, us, ut, ust), (dt, dst))``.
    """
    if not isinstance(blocks, str):
        raise TypeError(f"blocks must be one of {MXFP8_WEIGHT_BLOCKS}, got {blocks!r}")
    if blocks not in MXFP8_WEIGHT_BLOCKS:
        raise ValueError(f"blocks must be one of {MXFP8_WEIGHT_BLOCKS}, got {blocks!r}")
    from .mxfp8 import quantize_routed_weights

    return quantize_routed_weights(gate, up, down, blocks=blocks, mode=mode)


def quantize_mok_mxfp8_stack(weight, *, blocks="32x32", direction="both"):
    """Quantize a single ``[M, N]`` or ``[E_local, M, N]`` routed weight stack.

    ``blocks`` is ``"32x32"`` (BF16 or FP32; single-pass fused CUDA kernel on GPU)
    or ``"1x32"`` (BF16). ``direction`` is ``"forward"``, ``"transposed"``, or
    ``"both"``.
    """
    if not isinstance(blocks, str):
        raise TypeError(f"blocks must be one of {MXFP8_WEIGHT_BLOCKS}, got {blocks!r}")
    if blocks not in MXFP8_WEIGHT_BLOCKS:
        raise ValueError(f"blocks must be one of {MXFP8_WEIGHT_BLOCKS}, got {blocks!r}")
    from .mxfp8 import quantize_stack

    return quantize_stack(weight, blocks=blocks, direction=direction)
