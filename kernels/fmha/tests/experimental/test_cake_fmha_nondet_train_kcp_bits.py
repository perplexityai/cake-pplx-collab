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

Numerical-mode suite of the non-deterministic context-parallel (KCP) dense multi-head attention route
``cake_pplx.cake_fmha_nondet_train_kcp``.

The module promises no bits: the single-rank backward adds the ``dq`` tiles in arrival order and the default ``dK`` /
``dV`` reduction is an NCCL reduce-scatter, so no test compares two runs of the real steps bit for bit (the run-to-run,
explicit-versus-autograd and checkpointed-versus-plain bit checks are the deterministic module's,
``test_cake_fmha_det_train_kcp_bits.py``).  The engine's own wiring is exact under the fake steps, and
``test_cake_fmha_nondet_train_kcp_engine.py`` compares those forms with one unpartitioned run bit for bit.

Here, under ``torch.use_deterministic_algorithms(True)``: the autograd backward and the explicit
``..._backward_start`` raise PyTorch's alert, naming the entry and the deterministic module
``cake_pplx.cake_fmha_det_train_kcp``, before any collective of the backward (no re-gather, no reduction is issued),
and the explicit saved set stays usable; with ``warn_only=True`` the route warns once per backward and runs.  On the
host with 2 gloo ranks and the exact fake steps (the results under ``warn_only`` and of the explicit backward after
the refusal equal the unpartitioned fake run bit for bit, and every uninitialized buffer the deterministic mode fills
with NaN is overwritten), and on 2 GPUs with the real steps (the single-rank calls add their own warnings under
``warn_only``; the gradients are finite).

Both checks run for each split, each split in its own spawn.  The head split (``split="heads"``) raises the same
alert before its first collective of the backward (the ``dout`` all-to-all); its fake results equal the fake run of
each rank's head group over the whole sequence.  A host without the gloo FP32 all-to-all skips its host check.
"""

from __future__ import annotations

import pytest

from tests.cake.test_helpers import cake_fmha_kcp_fake as fake
from tests.cake.test_helpers.cake_fmha_kcp_spawn import (
    ALERT,
    DET_MODULE,
    EXPLICIT_ALERT,
    SINGLE_RANK_ALERT,
    gpu_skip_reason,
    host_skip_reason,
    prebuild_single_rank,
    spawn,
)

HOST_CASE = {
    "name": "alert",
    "form": "alert",
    "layout": "contiguous",
    "T": 256,
    "P": 2,
    "H": 4,
    "D": 64,
    "kv_backward": "regather",
    "seed": 8800,
}
DEVICE_CASE = {"T": 256, "H": 4, "D": 128, "layout": "contiguous", "P": 2, "kv_backward": "regather"}
# the head split: 16 heads over 2 ranks (8 per call, so the fake steps encode all 512 positions); no pieces
HEADS_HOST_CASE = {
    "name": "alert_heads",
    "form": "alert",
    "layout": "contiguous",
    "T": 256,
    "H": 16,
    "D": 64,
    "split": "heads",
    "kv_backward": "keep",
    "seed": 8810,
}
HEADS_DEVICE_CASE = {"T": 256, "H": 4, "D": 128, "layout": "contiguous", "split": "heads", "kv_backward": "keep"}
SPLITS = ("keys", "heads")
HOST_CASES = {"keys": HOST_CASE, "heads": HEADS_HOST_CASE}
DEVICE_CASES = {"keys": DEVICE_CASE, "heads": HEADS_DEVICE_CASE}


@pytest.mark.cpu_only
@pytest.mark.parametrize("split", SPLITS)
def test_the_host_engine_raises_the_alert_before_its_collectives(split: str) -> None:
    reason = host_skip_reason()
    if reason:
        pytest.skip(reason)
    case = HOST_CASES[split]
    run = spawn("engine", 2, {"configs": [case]}, backend="gloo", timeout=600.0)
    assert not run.failures, "\n".join(run.failures)
    if "unsupported" in run.results[0]:
        pytest.skip(run.results[0]["unsupported"])
    if "unsupported" in run.results[0]["cases"][case["name"]]:
        pytest.skip(run.results[0]["cases"][case["name"]]["unsupported"])
    inputs = fake.draw_inputs(1, 2 * case["T"], case["H"], case["D"], case["seed"])
    if split == "heads":  # one call per rank: its head group over the whole sequence
        ref = fake.reference_heads(inputs, 2, causal=True, softmax_scale=case["D"] ** -0.5)
    else:
        ref = fake.reference(inputs, causal=True, softmax_scale=case["D"] ** -0.5)
    for rank, result in enumerate(run.results):
        found = result["cases"][case["name"]]
        assert found["strict"] is not None and ALERT in found["strict"], (rank, found["strict"])
        assert found["strict_collectives"] == [], rank
        assert len([w for w in found["warn_only"] if ALERT in w]) == 1, (rank, found["warn_only"])
        assert found["explicit"] is not None and EXPLICIT_ALERT in found["explicit"], (rank, found["explicit"])
        assert found["explicit_collectives"] == [] and not found["explicit_consumed"], rank
        assert DET_MODULE in found["strict"] and DET_MODULE in found["explicit"], rank
        pos = found["positions"]
        for output, value in found["outputs"].items():
            want = ref[output.removeprefix("explicit_")][:, pos].to(value.dtype)
            assert fake.same_bits(value, want), (rank, output)


@pytest.mark.parametrize("split", SPLITS)
def test_the_device_route_raises_the_alert_before_its_collectives(split: str) -> None:
    reason = gpu_skip_reason(2)
    if reason:
        pytest.skip(reason)
    prebuild_single_rank()
    run = spawn("alert", 2, DEVICE_CASES[split], backend="nccl", timeout=900.0)
    assert not run.failures, "\n".join(run.failures)
    for rank, found in enumerate(run.results):
        assert found["strict"] is not None and ALERT in found["strict"], (rank, found["strict"])
        assert found["strict_collectives"] == [], rank
        assert len([w for w in found["warn_only"] if ALERT in w]) == 1, (rank, found["warn_only"])
        assert [w for w in found["warn_only"] if SINGLE_RANK_ALERT in w], (rank, found["warn_only"])
        assert found["warn_only_finite"], rank
        assert found["explicit"] is not None and EXPLICIT_ALERT in found["explicit"], (rank, found["explicit"])
        assert found["explicit_collectives"] == [] and found["explicit_finite"], rank
