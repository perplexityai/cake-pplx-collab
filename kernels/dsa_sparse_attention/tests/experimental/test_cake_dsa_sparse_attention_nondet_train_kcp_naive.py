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

Accuracy of the non-deterministic context-parallel (KCP) DSA sparse-attention training package
(``cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp``) against the naive BF16 tier (``tests/cake_naive.py``).

Each case splits one causal sequence of ``S = W T`` tokens over ``W`` ranks, one process and one GPU each, in an
NCCL group through a ``file://`` store (``test_helpers/cake_dsa_sparse_attention_kcp_spawn.py``, ``SLURM_*`` unset
in the ranks).  On each of the 32 draws every rank runs one training step of its tokens through the autograd entries
(``..._kcp_start`` + ``cake_dsa_sparse_attention_nondet_kcp``), and rank 0 judges ``out``, ``lse``, ``dq_latent``,
``dq_rope`` and the key rows' dK / dV of the whole sequence by their error against the FP64 oracle of the unsplit
sequence, beside the error of PyTorch's BF16 ops (``test_helpers/cake_dsa_sparse_attention_naive.py``).  Rank 0 also
runs the plain single-GPU entry ``cake_dsa_sparse_attention_nondet`` on the whole sequence over the same draws: its
verdicts (``plain_naive_tier``) and the KCP / plain error ratios (``kcp_over_plain``, median and largest error per
norm) are recorded, not gated.  A case needs ``W`` visible sm_100a / sm_103a / sm_107a GPUs; it is skipped otherwise.

Cases (``W``, layout, heads, tokens per rank, top-k, key-row dtype, ``kv_backward``, ``dkv_reduce``, ``with_o_lo``,
``topk_length``) cover W 2 / 4, contiguous / zigzag, 64 / 96 / 128 heads (128 in both layouts), 256 / 1024
tokens, top-k 64 to 2048, BF16 / FP32 key rows, keep / regather, reduce-scatter / all-to-all and ``with_o_lo``, each
value in at least one case (not every pair), at the softmax scale ``192 ** -0.5``.  Without ``topk_length`` the
forward derives the row lengths the backward reads.
"""

from __future__ import annotations

import pytest

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_gpu_cases import (
    kcp_over_plain,
)
from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import (
    rank_results,
    require_gpus,
    run_ranks,
)

MODE = "nondet"
TARGET = "tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_gpu_cases:naive_ranks"
TIMEOUT = 1800.0
# name: (W, layout, heads, tokens per rank, top-k, key-row dtype, kv_backward, dkv_reduce, with_o_lo, topk_length)
CASES = {
    "w2_contiguous_h64": (
        2,
        "contiguous",
        64,
        256,
        256,
        "bf16",
        "keep",
        "reduce_scatter",
        True,
        False,
    ),
    "w2_zigzag_h96": (
        2,
        "zigzag",
        96,
        256,
        512,
        "fp32",
        "regather",
        "all_to_all",
        True,
        True,
    ),
    "w2_contiguous_h64_topk2048": (
        2,
        "contiguous",
        64,
        1024,
        2048,
        "fp32",
        "keep",
        "all_to_all",
        False,
        False,
    ),
    "w4_zigzag_h128": (
        4,
        "zigzag",
        128,
        256,
        512,
        "bf16",
        "keep",
        "reduce_scatter",
        False,
        False,
    ),
    "w4_contiguous_h96_t1024": (
        4,
        "contiguous",
        96,
        1024,
        64,
        "fp32",
        "regather",
        "reduce_scatter",
        True,
        True,
    ),
    "w4_zigzag_h64_t1024": (
        4,
        "zigzag",
        64,
        1024,
        64,
        "bf16",
        "regather",
        "all_to_all",
        True,
        False,
    ),
    "w2_contiguous_h128_t1024": (
        2,
        "contiguous",
        128,
        1024,
        1024,
        "fp32",
        "regather",
        "reduce_scatter",
        True,
        False,
    ),
}
FIELDS = (
    "world_size",
    "layout",
    "heads",
    "tokens_per_rank",
    "topk",
    "kv_dtype",
    "kv_backward",
    "dkv_reduce",
    "with_o_lo",
    "topk_length",
)
SEEDS = {name: 20261210 + 1000 * i for i, name in enumerate(CASES)}


@pytest.mark.parametrize("name", list(CASES))
def test_kcp_meets_the_naive_tier(name, record_property) -> None:
    case = dict(zip(FIELDS, CASES[name], strict=True))
    world_size = case["world_size"]
    require_gpus(world_size, MODE)
    reports = run_ranks(
        TARGET,
        world_size,
        {"mode": MODE, "case": case, "seed": SEEDS[name]},
        backend="nccl",
        timeout=TIMEOUT,
    )
    report = rank_results(reports)[0]
    for verdict in report["verdicts"].values():
        record_property("naive_tier", verdict)
    for verdict in report["plain"].values():
        record_property("plain_naive_tier", verdict)
    record_property(
        "kcp_over_plain", kcp_over_plain(report["verdicts"], report["plain"])
    )
    if report["plain_failures"]:
        record_property("plain_failures", report["plain_failures"])
    assert report["verdicts"], report["failures"]
    assert not report["failures"], "\n".join(report["failures"])
