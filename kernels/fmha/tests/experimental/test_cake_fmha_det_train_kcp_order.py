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

Device suite of the schedule of the deterministic context-parallel (KCP) dense multi-head attention route
``cake_pplx.cake_fmha_det_train_kcp``: ranks spawned on this node, one GPU each, NCCL through a ``file://`` store
(``tests/cake/test_helpers/cake_fmha_kcp_spawn.py``), the real steps (PyTorch's cuDNN attention through the route's
helper as ``attn_forward``, the deterministic single-rank backward), every call under
``torch.use_deterministic_algorithms(True)`` with ``CUBLAS_WORKSPACE_CONFIG=:4096:8``.

Order (2 ranks): one layer with projections (``k``, ``v`` from ``x @ W`` first, then the start, then ``q`` from
``x @ W_q``, then the attention call).  On the device thread of the backward the attention node runs first and issues
every piece's reduction (the BF16 all-to-all; with ``overlap=True`` its fixed-order FP32 sum is queued on a
side stream behind it), then the query path's nodes (its ``x @ W_q`` backward, the dgrad GEMM) run, then the start
node (the reduction wait), then the key / value paths: the query path's kernels are queued on the stream between the
reductions' issue and their wait, which is what lets them overlap.  ``debug_order`` reports no late node.  Recorded
without a verdict: the CUDA event times between the last reduction issue, the query path's GEMM node and the start
node (one stream, so their order follows the host order), and whether the last piece's reductions had not completed
when the GEMM node started (a timing observation; the overlap itself is measured by the benchmark).  After a forward
with ``kv_backward="regather"`` the route leaves exactly the saved set of the byte query allocated (the gathered pieces
are freed), and with ``"keep"`` the saved set plus every gathered piece (the requested bytes of PyTorch's caching
allocator).

Refusals (1 rank): inside a CUDA-graph capture every entry raises ``NotImplementedError`` before any collective
(start, explicit start, attention, explicit forward, backward start and finish); the attention entries on a stream
other than the start's, the explicit backward start on a stream other than the forward's and the explicit finish on
a stream other than the backward start's raise ``ValueError``; a refused handle, saved set or pending stays usable,
and the calls then run to finite results.

The head split (``split="heads"``, ``kv_backward="keep"``, zigzag) runs each check in its own spawns.  Its attention
node exchanges ``dout``, runs its calls, exchanges ``dq`` and issues the ``dK`` / ``dV`` all-to-alls (mark
``"bwd_dkv_issue"``) before the query path's nodes; the start node waits for them (``"reduce_wait"``).  After a
forward it leaves the byte query's ``saved`` (the exchanged ``q``, ``k``, ``v`` and the call outputs) plus the
returned ``out`` allocated, for both layouts.  Its refusals are the same.
"""

from __future__ import annotations

import pytest

from tests.cake.test_helpers.cake_fmha_kcp_spawn import (
    gpu_skip_reason,
    prebuild_single_rank,
    spawn,
)

ORDER = {
    "T": 512,
    "H": 4,
    "D": 128,
    "d_model": 256,
    "layout": "zigzag",
    "P": 2,
    "dkv_reduce": "all_to_all",
    "memory_P": 2,
}
HEADS_ORDER = {
    "T": 512,
    "H": 4,
    "D": 128,
    "d_model": 256,
    "layout": "zigzag",
    "split": "heads",
    "kv_backward": "keep",
}
ORDERS = {"keys": ORDER, "heads": HEADS_ORDER}
SPLITS = tuple(ORDERS)
# (split, variant): the key split per kv_backward, the head split per layout
MEMORY = [("keys", "regather"), ("keys", "keep"), ("heads", "contiguous"), ("heads", "zigzag")]
REFUSALS = {"T": 256, "H": 2, "D": 64, "layout": "contiguous"}
CAPTURED = ("start", "gather_start", "attention", "forward", "backward_start", "backward_finish")
# entry -> the origin its stream must match
STREAMS = {
    "stream": "the start",
    "forward_stream": "the start",
    "backward_start_stream": "the forward",
    "backward_finish_stream": "the backward start",
}

_RUNS: dict[tuple[str, str], object] = {}


def _run(worker: str, world: int, payload: dict) -> list:
    reason = gpu_skip_reason(world, "det")
    if reason:
        pytest.skip(reason)
    key = (worker, payload.get("split", "keys"))
    if key not in _RUNS:
        prebuild_single_rank("det")
        _RUNS[key] = spawn(worker, world, {"mode": "det", **payload}, backend="nccl", timeout=900.0)
    run = _RUNS[key]
    assert not run.failures, "\n".join(run.failures)
    return run.results


@pytest.mark.parametrize("split", SPLITS)
def test_the_query_path_is_queued_between_the_reduction_issue_and_its_wait(split: str, record_property) -> None:
    for rank, found in enumerate(_run("order", 2, ORDERS[split])):
        timeline = found["timeline"]
        at = {name: i for i, name in enumerate(timeline)}
        issued = found["last_issue"]
        if split == "heads":
            assert issued == "bwd_dkv_issue", (rank, issued)
            # the dout exchange, the calls, then the dK / dV issue and the dq exchange, all in the attention node
            assert at["attention"] < at["bwd_dout_exchange"] < at["bwd_group0"] < at[issued], (rank, timeline)
            assert at["bwd_group0"] < at["bwd_dq_exchange"] < at["q.view"], (rank, timeline)
        assert at["attention"] < at[issued] < at["q.view"] < at["q.mm"] < at["start"], (rank, timeline)
        assert at["start"] < at["reduce_wait"], (rank, timeline)
        for path in ("k", "v"):
            assert at[f"{path}.view"] > at["start"] and at[f"{path}.mm"] > at["start"], (rank, timeline)
        assert found["order_reports"] == [[]], rank
        record_property(f"rank{rank}", {"elapsed_ms": found["elapsed_ms"], "inflight": found["inflight_at_q_mm"]})


@pytest.mark.parametrize(("split", "mode"), MEMORY)
def test_the_forward_keeps_only_the_documented_buffers(split: str, mode: str) -> None:
    for rank, found in enumerate(_run("order", 2, ORDERS[split])):
        memory = found["memory"][mode]
        assert memory["after_forward"] == memory["expected"], (rank, memory)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("entry", CAPTURED)
def test_cuda_graph_capture_is_refused(entry: str, split: str) -> None:
    (found,) = _run("refusals", 1, {**REFUSALS, "split": split})
    assert found[entry] is not None, entry
    kind, message = found[entry]
    assert kind == "NotImplementedError" and "CUDA-graph capture is not supported" in message, found[entry]


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("entry", list(STREAMS))
def test_another_stream_than_the_origins_is_refused(entry: str, split: str) -> None:
    (found,) = _run("refusals", 1, {**REFUSALS, "split": split})
    assert found[entry] is not None, entry
    kind, message = found[entry]
    want = f"current stream differs from the stream of {STREAMS[entry]}"
    assert kind == "ValueError" and want in message, found[entry]


@pytest.mark.parametrize("split", SPLITS)
def test_refused_handles_stay_usable(split: str) -> None:
    (found,) = _run("refusals", 1, {**REFUSALS, "split": split})
    assert found["consumed_after_refusals"] is False
    assert found["explicit_after_refusals"] == [False, False]
    assert found["finite"] is True
