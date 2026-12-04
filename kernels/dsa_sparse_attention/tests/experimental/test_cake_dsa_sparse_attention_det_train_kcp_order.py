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

Backward order and refusals of the deterministic context-parallel (KCP) DSA sparse-attention training package
(``cake_pplx.cake_dsa_sparse_attention_det_train_kcp``) on GPUs.

The ranks run in an NCCL group through a ``file://`` store (``test_helpers/cake_dsa_sparse_attention_kcp_spawn.py``,
``SLURM_*`` unset in the ranks); the rank side is ``test_helpers/cake_dsa_sparse_attention_kcp_gpu_cases.py``.

* Order (``W`` = 2, the real kernels): a layer of BF16 GEMMs around the attention with ``debug_order=True``, for both
  layouts and the all-to-all (this package's only reduction): the backward runs the attention node, issues the
  reduction, then every query-path and gate node, then the start node, then the key path
  (``Node.register_prehook``); a CUDA event recorded at the reduction issue precedes the one at the first query-path
  node; ``order_records() == [[]]``.
* Refusals (``W`` = 1, the exact stand-ins on the GPU): CUDA-graph capture of ``..._kcp_start``,
  ``..._kcp_gather_start``, the attention and ``..._kcp_backward_start`` raises ``NotImplementedError``; the
  attention, ``index_keys()`` and ``..._kcp_backward_finish`` on another stream than the start's raise
  ``ValueError``; each handle is then finished on its own stream.

The order case needs 2 visible sm_100a / sm_103a / sm_107a GPUs, the refusal case one CUDA GPU; each is skipped
otherwise.
"""

from __future__ import annotations

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import (
    rank_results,
    require_gpus,
    run_ranks,
)

MODE = "det"
CASES = "tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_gpu_cases"
TIMEOUT = 600.0


def _assert_no_failures(results: list) -> None:
    failures = [
        f"rank {rank}: {message}"
        for rank, result in enumerate(results)
        for message in result["failures"]
    ]
    assert not failures, "\n".join(failures)


def test_backward_runs_the_query_path_after_the_reduction_issue() -> None:
    require_gpus(2, MODE)
    payload = {
        "mode": MODE,
        "tokens_per_rank": 256,
        "heads": 64,
        "topk": 256,
        "seed": 20261710,
    }
    _assert_no_failures(
        rank_results(
            run_ranks(
                f"{CASES}:order_ranks", 2, payload, backend="nccl", timeout=TIMEOUT
            )
        )
    )


def test_cuda_graph_capture_and_stream_mismatch_are_refused() -> None:
    require_gpus(1)
    _assert_no_failures(
        rank_results(
            run_ranks(
                f"{CASES}:refusal_ranks",
                1,
                {"mode": MODE},
                backend="nccl",
                timeout=TIMEOUT,
            )
        )
    )
