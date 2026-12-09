"""
Copyright (c) 2026, NVIDIA CORPORATION.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Accuracy of the non-deterministic context-parallel (KCP) dense multi-head attention route
``cake_pplx.cake_fmha_nondet_train_kcp`` against the naive BF16 tier (``tests/cake_naive.py``).

Each case splits one sequence over ``W`` ranks, one process and one GPU per rank, all on this node
(``tests/cake/test_helpers/cake_fmha_kcp_spawn.py``: NCCL through a ``file://`` store, the ``SLURM_*`` variables
removed).  On each of the 32 draws every rank draws the whole sequence from the draw's seed as the family's judge draws
a call (``q``, ``k``, ``v`` unit ``randn``, ``dout`` ``randn x 8``, BF16), runs one training step of its tokens through
the autograd entries (``attn_forward`` = the route's PyTorch cuDNN helper, not a Cake kernel; the backward is the
single-rank package's) and sends its outputs to rank 0.  Rank 0 puts them back in position order and judges, with no
tolerance, each output's error against an FP64 oracle beside the error of the naive tier on the same inputs, in the L2
and the max norm, median and largest over the draws:

* ``out`` and ``lse``: the FP64 attention of the whole sequence; the tier is the same ops in BF16;
* ``dq`` and the ranks' own ``dk`` / ``dv``: the FP64 backward formula of the family's judge
  (``cake_fmha_naive.backward_outputs``) on the route's own ``out`` and ``lse``, as the family judges its backward;
  the tier is that formula in BF16.

Cases: 2 and 4 ranks; both layouts; the causal mask and none; head dimension 64 and 128; 4 and 32 heads; one, two and
four pieces; ``keep`` and ``regather``; the FP32 reduce-scatter and the BF16 all-to-all; overlap off; two batch
elements; FP32 keys and values; a given ``softmax_scale``.  Rank 0 also records, without a verdict, the plain
single-GPU route on the whole sequence (the cuDNN helper, then ``cake_fmha_nondet_train_backward``) against its own
oracle and the route-to-plain error ratio (``kcp_vs_plain``).  The sweep cases record, without a verdict, the route's
error over the tier's per output against the rank count (2, 4, 8, 16 ranks of 256 tokens, ``kcp_w_sweep``); a count
above this node's GPUs is skipped.  A case needs ``W`` visible GPUs of an exported architecture; it is skipped
otherwise.  Rank counts above this suite's (64 ranks) are judged, one draw, by the benchmark's ``--check``
(``benchmarks/bench_cake_fmha_kcp.py``): ``out`` and ``lse`` on sampled query rows, ``dk`` and ``dv`` on sampled key
rows (FP64 partials per rank over its own queries, an FP64 all-reduce), each beside an estimate of the naive tier
defined there.

The head split (``split="heads"``) is judged the same way: 2 and 4 ranks; both layouts; the causal mask and none;
head dimension 64 and 128; 4 to 32 heads; ``kv_backward="keep"`` and the default; overlap off; two batch elements;
FP32 keys and values with a given ``softmax_scale``; two head groups, also with two batch elements under the zigzag
mask (every dimension of the exchanged ``[G, W, 2, B, T / 2, H / (W G), D]`` buffers above 1); a causal call of 32
heads over 2 ranks of 1024 tokens (each rank's single-rank call of 16 heads over 2048 positions is on the
longest-first main route on GB200, GB300 and VR200); and the sweep over 2 to 16 ranks of 16 heads.  Its cases run in
their own spawn per rank count.
"""

from __future__ import annotations

import pytest

from tests.cake.test_helpers.cake_fmha_kcp_spawn import (
    gpu_skip_reason,
    prebuild_single_rank,
    spawn,
)


def _case(world: int, layout: str, tokens: int, heads: int, head_dim: int, pieces, **options) -> dict:
    return {"world": world, "layout": layout, "T": tokens, "H": heads, "D": head_dim, "P": pieces, **options}


def _heads_case(world: int, layout: str, tokens: int, heads: int, head_dim: int, **options) -> dict:
    return {"world": world, "layout": layout, "T": tokens, "H": heads, "D": head_dim, "split": "heads", **options}


JUDGED = {
    "w2_c_d128_h4_t256_p2_keep_rs": _case(2, "contiguous", 256, 4, 128, 2, kv_backward="keep"),
    "w2_z_d64_h4_t512_p2_regather_a2a": _case(2, "zigzag", 512, 4, 64, 2, dkv_reduce="all_to_all"),
    "w2_c_d64_h32_t256_p1_fp32kv_scale": _case(2, "contiguous", 256, 32, 64, 1, kv_dtype="float32", scale=0.1),
    "w2_z_d128_h4_t1024_p4_keep_rs": _case(2, "zigzag", 1024, 4, 128, 4, kv_backward="keep"),
    "w2_z_d128_h4_t512_p2_full_rs": _case(2, "zigzag", 512, 4, 128, 2, causal=False),
    "w4_c_d128_h4_t512_p4_regather_rs": _case(4, "contiguous", 512, 4, 128, 4),
    "w4_z_d128_h32_t256_p1_keep_a2a": _case(4, "zigzag", 256, 32, 128, 1, kv_backward="keep", dkv_reduce="all_to_all"),
    "w4_z_d64_h4_t512_p2_regather_a2a": _case(4, "zigzag", 512, 4, 64, 2, dkv_reduce="all_to_all"),
    "w4_c_d64_h4_t256_p2_keep_a2a_b2": _case(
        4, "contiguous", 256, 4, 64, 2, kv_backward="keep", dkv_reduce="all_to_all", B=2
    ),
    "w4_c_d128_h4_t256_p1_rs_sync": _case(4, "contiguous", 256, 4, 128, 1, overlap=False, regather_depth=1),
}
SWEEP = {
    f"sweep_w{world}_{layout[0]}": _case(world, layout, 256, 4, 128, None, plain=False)
    for world in (2, 4, 8, 16)
    for layout in ("contiguous", "zigzag")
}
CASES = {**JUDGED, **SWEEP}
for _i, (_name, _cfg) in enumerate(CASES.items()):
    _cfg.update(name=_name, seed=9100 + 10 * _i)
HEADS_JUDGED = {
    "h_w2_c_d128_h8_t1024_keep": _heads_case(2, "contiguous", 1024, 8, 128, kv_backward="keep"),
    "h_w4_z_d64_h32_t512": _heads_case(4, "zigzag", 512, 32, 64),
    "h_w4_z_d128_h4_t512_full": _heads_case(4, "zigzag", 512, 4, 128, causal=False),
    "h_w2_c_d64_h8_t256_full_b2": _heads_case(2, "contiguous", 256, 8, 64, causal=False, B=2),
    "h_w2_z_d128_h4_t512_fp32kv_scale": _heads_case(2, "zigzag", 512, 4, 128, kv_dtype="float32", scale=0.1),
    "h_w4_c_d128_h8_t256_sync": _heads_case(4, "contiguous", 256, 8, 128, overlap=False),
    "h_w4_z_d64_h16_t512_g2": _heads_case(4, "zigzag", 512, 16, 64, G=2),
    "h_w2_z_d128_h8_t512_b2_g2": _heads_case(2, "zigzag", 512, 8, 128, B=2, G=2),
    "h_w4_z_d64_h8_t256_b2_g2": _heads_case(4, "zigzag", 256, 8, 64, B=2, G=2),
}
HEADS_SWEEP = {
    f"h_sweep_w{world}_{layout[0]}": _heads_case(world, layout, 256, 16, 128, plain=False)
    for world in (2, 4, 8, 16)
    for layout in ("contiguous", "zigzag")
}
# Judged as ``HEADS_JUDGED`` is, and placed after the sweep so that every case above keeps its seed: each rank's call
# is one batch element of 16 heads over the 2048 positions, causal, on the single-rank package's longest-first main
# route on GB200, GB300 and VR200.
HEADS_LPT_JUDGED = {
    "h_w2_c_d128_h32_t1024": _heads_case(2, "contiguous", 1024, 32, 128),
}
HEADS_CASES = {**HEADS_JUDGED, **HEADS_SWEEP, **HEADS_LPT_JUDGED}
for _i, (_name, _cfg) in enumerate(HEADS_CASES.items()):
    _cfg.update(name=_name, seed=9200 + 10 * _i)
ALL_CASES = {**CASES, **HEADS_CASES}

_BATCHES: dict[tuple[int, str], object] = {}


def _report(name: str) -> dict:
    """Rank 0's report of one case (every case of the case's rank count and split runs in one spawn, once per
    session)."""
    world = ALL_CASES[name]["world"]
    split = ALL_CASES[name].get("split", "keys")
    reason = gpu_skip_reason(world)
    if reason:
        pytest.skip(reason)
    if (world, split) not in _BATCHES:
        prebuild_single_rank()
        cases = [case for case in ALL_CASES.values() if case["world"] == world and case.get("split", "keys") == split]
        _BATCHES[world, split] = spawn("naive", world, {"cases": cases}, backend="nccl", timeout=1800.0)
    batch = _BATCHES[world, split]
    assert not batch.failures, "\n".join(batch.failures)
    return batch.results[0][name]


@pytest.mark.parametrize("name", [*JUDGED, *HEADS_JUDGED, *HEADS_LPT_JUDGED])
def test_cake_fmha_nondet_kcp_meets_the_naive_tier(name: str, record_property) -> None:
    report = _report(name)
    for verdict in report["verdicts"].values():
        record_property("naive_tier", verdict)
    record_property("kcp_vs_plain", report["plain"])
    assert report["verdicts"], report["failures"]
    assert not report["failures"], "\n".join(report["failures"])


@pytest.mark.parametrize("name", [*SWEEP, *HEADS_SWEEP])
def test_kcp_error_over_the_tier_by_rank_count(name: str, record_property) -> None:
    """Recorded, not judged: per output and norm the route's median and largest error over the tier's.  Every
    output still holds its contract (finite, the oracle's shape) on every draw."""
    report = _report(name)
    ratios = {}
    for output, verdict in report["verdicts"].items():
        ratios[output] = {}
        for norm, errors in verdict["norms"].items():
            tier = errors["bf16"]
            ratios[output][norm] = (
                None if tier is None else [a / b if b > 0 else None for a, b in zip(errors["ours"], tier, strict=True)]
            )
    case = ALL_CASES[name]
    record_property("kcp_w_sweep", {"world": case["world"], "layout": case["layout"], "ratio_over_tier": ratios})
    assert report["verdicts"], report["failures"]
    contract = [f for f in report["failures"] if f.startswith("draw ") or "judged on" in f]
    assert not contract, "\n".join(contract)
