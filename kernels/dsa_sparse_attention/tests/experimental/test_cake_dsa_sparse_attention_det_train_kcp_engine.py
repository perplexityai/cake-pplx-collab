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

The engine of the deterministic context-parallel (KCP) DSA sparse-attention training package
(``cake_pplx.cake_dsa_sparse_attention_det_train_kcp``) on ``W`` = 2 and 4 CPU ranks, without a device.

Each ``W`` is one run of ``W`` spawned processes in a ``gloo`` group (``test_helpers/cake_dsa_sparse_attention_kcp_
spawn.py``, ``SLURM_*`` unset in the ranks), the engine running exact stand-ins of the kernels (``_kcp_test_ops``,
``test_helpers/cake_dsa_sparse_attention_kcp_fake.py``): every value they compute is exact, so the KCP results must
equal the unpartitioned run of the same stand-ins bit for bit, whatever the partition and the summation order of the
dK / dV partials.  The groups (``test_helpers/cake_dsa_sparse_attention_kcp_engine_cases.py``) cover both layouts,
``keep`` / ``regather``, the all-to-all (this package's only reduction), ``overlap`` on and off, both forms, the
collective order and bytes against ``..._comm_bytes``, the engine's buffers against ``..._workspace_bytes``, the
indexer keys, layer stacks with two chained layers, two micro-batches and non-reentrant activation checkpoints, the
backward node order (``Node.register_prehook``) and ``debug_order``, the gradients the two autograd nodes receive
(``set_materialize_grads(False)``), partial backwards, a retained graph's second backward (the deterministic
backward lends ``o_lo`` as scratch, so the forward is replayed first) and the ``debug_sequence`` mismatch.  A torch
build whose gloo cannot run the collectives skips with the reason.
"""

from __future__ import annotations

import pytest
import torch.distributed as dist

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_engine_cases import (
    GROUPS,
)
from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import (
    rank_results,
    run_ranks,
    skip_reason,
)

pytestmark = pytest.mark.cpu_only

MODE = "det"
TARGET = "tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_engine_cases:engine_ranks"
WORLD_SIZES = (2, 4)
TIMEOUT = 900.0


@pytest.fixture(scope="module")
def engine_run():
    """``engine_run(W)``: the ranks' results of the one run of every group on ``W`` ranks (cached per ``W``)."""
    runs: dict[int, list] = {}

    def run(world_size: int) -> list:
        if not dist.is_available() or not dist.is_gloo_available():
            pytest.skip("torch.distributed with gloo not available")
        if world_size not in runs:
            runs[world_size] = run_ranks(
                TARGET,
                world_size,
                {"mode": MODE, "groups": list(GROUPS)},
                backend="gloo",
                timeout=TIMEOUT,
            )
        results = rank_results(runs[world_size])
        reason = skip_reason(results)
        if reason is not None:
            pytest.skip(reason)
        return results

    return run


def _check(engine_run, world_size: int, group: str) -> None:
    failures = [
        f"rank {rank}: {message}"
        for rank, result in enumerate(engine_run(world_size))
        for message in result["failures"][group]
    ]
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_attention_matches_the_unpartitioned_run(engine_run, world_size) -> None:
    """Both layouts x ``keep`` / ``regather`` x the all-to-all x ``overlap`` x BF16 / FP32 key rows x both forms
    (``topk_length`` and ``softmax_scale`` rotated through them): every output bitwise, the
    collectives in order with the bytes of ``..._comm_bytes``, the buffers of ``..._workspace_bytes``."""
    _check(engine_run, world_size, "attention")


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_index_keys(engine_run, world_size) -> None:
    """The gathered indexer keys in position order (both layouts, both forms, ``wait_all`` both ways and no call),
    gathered before the key rows, consumed with the handle, no gradient into ``index_k``."""
    _check(engine_run, world_size, "index_keys")


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_layers_and_activation_checkpoints(engine_run, world_size) -> None:
    """One layer, two chained layers, two micro-batches on one context and non-reentrant checkpoints of one and two
    layers (``regather`` under a recompute: one notice): the outputs and the input gradient bitwise."""
    _check(engine_run, world_size, "layers")


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_backward_node_order(engine_run, world_size) -> None:
    """The attention node, then every query-path and gate node, then the start node, then the key path; the
    creation-order warning and ``order_records()`` when the query path, its GEMM or the gate precede the start."""
    _check(engine_run, world_size, "order")


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_nodes_receive_no_materialized_gradients(engine_run, world_size) -> None:
    """The start node's backward gets one ``None`` or 0-element gradient; the attention node's gets no ``lse``
    gradient with ``return_lse=True``."""
    _check(engine_run, world_size, "materialize")


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_partial_and_repeated_backwards(engine_run, world_size) -> None:
    """Gradients of the queries only (no reduction issued) or of the key rows only, key rows without a gradient,
    and a retained graph's second backward (the forward replayed into the saved ``o_lo`` first)."""
    _check(engine_run, world_size, "partial")


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_debug_sequence_catches_mismatched_ranks(engine_run, world_size) -> None:
    """Contexts that disagree on the collective sequence raise ``RuntimeError`` on every rank under
    ``debug_sequence`` before the first mismatched collective."""
    _check(engine_run, world_size, "sequence")
