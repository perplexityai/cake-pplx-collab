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

The non-deterministic context-parallel (KCP) DSA sparse-attention training package
(``cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp``) under ``torch.use_deterministic_algorithms`` on ``W`` = 2
and 4 GPUs.  The package promises no bits, so no bits are compared.

Each ``W`` is one run of ``W`` spawned ranks, one GPU each, in an NCCL group through a ``file://`` store
(``test_helpers/cake_dsa_sparse_attention_kcp_spawn.py``, ``SLURM_*`` unset in the ranks).  For both layouts every
rank (``test_helpers/cake_dsa_sparse_attention_kcp_gpu_cases.py``) checks that, with deterministic algorithms on, the
autograd backward and ``..._kcp_backward_start`` raise ``RuntimeError`` with PyTorch's "does not have a deterministic
implementation" alert before any leaf receives a gradient, and that with ``warn_only=True`` the backward warns and
runs.  ``W`` visible sm_100a / sm_103a / sm_107a GPUs are needed; the case is skipped otherwise.
"""

from __future__ import annotations

import pytest

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import (
    rank_results,
    require_gpus,
    run_ranks,
)

MODE = "nondet"
TARGET = "tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_gpu_cases:nondet_alert_ranks"
WORLD_SIZES = (2, 4)
TIMEOUT = 900.0
PAYLOAD = {
    "layouts": ["contiguous", "zigzag"],
    "tokens_per_rank": 256,
    "heads": 64,
    "topk": 256,
}


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_deterministic_algorithms_refuse_the_backward(world_size) -> None:
    require_gpus(world_size, MODE)
    payload = dict(PAYLOAD, seed=20261510 + world_size)
    results = rank_results(
        run_ranks(TARGET, world_size, payload, backend="nccl", timeout=TIMEOUT)
    )
    failures = [
        f"rank {rank}: {message}"
        for rank, result in enumerate(results)
        for message in result["failures"]
    ]
    assert not failures, "\n".join(failures)
