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

Run-to-run bits of the deterministic context-parallel (KCP) DSA sparse-attention training package
(``cake_pplx.cake_dsa_sparse_attention_det_train_kcp``) on ``W`` = 2 and 4 GPUs, at 64 and 128 query heads (above
64 heads the backward runs the head-window builds).

Each ``W`` and head count is one run of ``W`` spawned ranks, one GPU each, in an NCCL group through a ``file://`` store
(``test_helpers/cake_dsa_sparse_attention_kcp_spawn.py``, ``SLURM_*`` unset in the ranks) under
``torch.use_deterministic_algorithms(True)`` and ``CUBLAS_WORKSPACE_CONFIG=:4096:8``.  For both layouts every rank
runs one training step of its tokens (``test_helpers/cake_dsa_sparse_attention_kcp_gpu_cases.py``) and compares, bit
for bit, ``out``, ``lse``, ``dq_latent``, ``dq_rope`` and its key rows' gradient of the first step with: a second
identical step; the explicit halves (``..._kcp_gather_start`` / ``..._kcp_forward`` / ``..._kcp_backward_start`` /
``..._kcp_backward_finish``); ``overlap=False``; ``kv_backward="regather"``; BF16 key rows (gradient rounded once);
and both backwards of a retained graph.  A layer of BF16 GEMMs around the attention is then run twice and under a
non-reentrant activation checkpoint: its output and input gradient must equal the first plain run bit for bit.  The
bits are not compared with the plain single-GPU entry's (not promised) nor across package versions.  ``W`` visible
sm_100a / sm_103a / sm_107a GPUs are needed; the case is skipped otherwise.
"""

from __future__ import annotations

import pytest

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import (
    rank_results,
    require_gpus,
    run_ranks,
)

MODE = "det"
TARGET = "tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_gpu_cases:det_bits_ranks"
WORLD_SIZES = (2, 4)
HEADS = (64, 128)
TIMEOUT = 900.0
PAYLOAD = {
    "layouts": ["contiguous", "zigzag"],
    "tokens_per_rank": 256,
    "topk": 256,
    "env": {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
}


@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_bits_repeat_across_runs_forms_and_checkpoints(world_size, heads) -> None:
    require_gpus(world_size, MODE)
    payload = dict(PAYLOAD, heads=heads, seed=20261410 + world_size)
    results = rank_results(
        run_ranks(TARGET, world_size, payload, backend="nccl", timeout=TIMEOUT)
    )
    failures = [
        f"rank {rank}: {message}"
        for rank, result in enumerate(results)
        for message in result["failures"]
    ]
    assert not failures, "\n".join(failures)
