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

Numerical-mode suite of the deterministic context-parallel (KCP) dense multi-head attention route
``cake_pplx.cake_fmha_det_train_kcp``: ``out``, ``lse``, ``dq``, ``dk`` and ``dv`` are bitwise identical run to run
for the same inputs and context options, and under ``torch.use_deterministic_algorithms(True)`` no entry raises or
warns.  There is no comparison with the non-deterministic module's bits.

On 2 and 4 GPUs (NCCL, the real steps: PyTorch's cuDNN attention through the route's helper as ``attn_forward`` and
the deterministic single-rank backward), per case (contiguous and zigzag, ``kv_backward`` ``"keep"`` and
``"regather"``, and two batch elements of FP32 keys and values without the mask), every run under
``torch.use_deterministic_algorithms(True)`` with ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
(``tests/cake/test_helpers/cake_fmha_kcp_spawn.py``, worker ``"bits"``):

* run to run: the same inputs twice with ``overlap=True`` and twice with ``overlap=False``, every output bit for bit;
  and two spawns of the worker (other processes): every run's outputs have the same SHA-256 in both;
* the documented invariances, each against the first run: ``overlap`` off, the explicit entries with ``overlap`` on
  and off (their FP32 ``dk`` / ``dv`` rounded to the dtype of ``k`` / ``v``, as the autograd start rounds them), a
  non-reentrant checkpoint over the start and the attention call (``"keep"`` cases; a checkpointed ``"regather"``
  layer warns by design), and ``rs_inflight=None`` with ``regather_depth=1``;
* no run raises, no warning names the route or the deterministic mode, every output is finite.

On the host with 2 gloo ranks and the exact fake steps: two spawns of the engine's deterministic-mode cases (the
autograd and the explicit step under ``torch.use_deterministic_algorithms(True)``) give the same bits on every rank,
with no error and no such warning.

The head split (``split="heads"``, always ``kv_backward="keep"``) has the same checks in its own spawns: on the
device contiguous and zigzag, two batch elements of FP32 keys and values without the mask, and two head groups with
two batch elements under the zigzag mask; ``rs_inflight`` and ``regather_depth`` apply to ``split="keys"`` only, so
its runs leave out that invariance.  On rank 0 the first run of each head-split case, put back in position order,
also equals bit for bit the deterministic single-rank calls on each head group (the cuDNN helper, then
``cake_fmha_det_train_backward`` on ``[1, W T, H / (W G), D]``, in the route's call order).  That comparison runs
the calls on GPU 0 and assumes every GPU of the node is the same model, on which cuDNN picks the same engine for the
same call.  On the host: contiguous and zigzag, two batch elements of FP32 keys and values without the mask, and two
head groups; a host without the gloo FP32 all-to-all skips them.
"""

from __future__ import annotations

import pytest

from tests.cake.test_helpers import cake_fmha_kcp_fake as fake
from tests.cake.test_helpers.cake_fmha_kcp_spawn import (
    BITS_KEYS_ONLY,
    BITS_PAIRS,
    gpu_skip_reason,
    host_skip_reason,
    keeps,
    prebuild_single_rank,
    spawn,
)

SPLITS = ("keys", "heads")

HOST_CASES = [
    {
        "name": f"{layout}_{kv_backward}",
        "form": "deterministic",
        "layout": layout,
        "T": 512,  # a zigzag half of 256 rows splits into P = 2 pieces of 128 rows
        "P": 2,
        "H": 4,
        "D": 64,
        "kv_backward": kv_backward,
        "seed": 8900 + 10 * i,
    }
    for i, (layout, kv_backward) in enumerate(
        (layout, kv_backward) for layout in ("contiguous", "zigzag") for kv_backward in ("keep", "regather")
    )
]


def _heads_host_case(name: str, layout: str, tokens: int, seed: int, **options) -> dict:
    """A head-split host case: 16 heads of 64 over 2 ranks (8 or, with two groups, 4 per call: the fake steps encode
    up to 4096 or 2048 positions, more than the 1024 of a pass)."""
    return {
        "name": name,
        "form": "deterministic",
        "layout": layout,
        "T": tokens,
        "H": 16,
        "D": 64,
        "split": "heads",
        "kv_backward": "keep",
        "seed": seed,
        **options,
    }


HEADS_HOST_CASES = [
    _heads_host_case("heads_contiguous", "contiguous", 512, 8940),
    _heads_host_case("heads_zigzag", "zigzag", 512, 8950),
    _heads_host_case("heads_zigzag_full_fp32_b2", "zigzag", 256, 8960, causal=False, kv_dtype="float32", B=2),
    _heads_host_case("heads_zigzag_groups2", "zigzag", 256, 8970, G=2),
]
HOST = {"keys": HOST_CASES, "heads": HEADS_HOST_CASES}


def _device_case(name: str, layout: str, kv_backward: str, seed: int, **options) -> dict:
    return {
        "name": name,
        "T": 512,
        "H": 4,
        "D": 128,
        "P": 2,
        "layout": layout,
        "kv_backward": kv_backward,
        "seed": seed,
        **options,
    }


DEVICE_CASES = [
    _device_case("c_keep", "contiguous", "keep", 9100),
    _device_case("c_regather", "contiguous", "regather", 9110),
    _device_case("z_keep", "zigzag", "keep", 9120),
    _device_case("z_regather", "zigzag", "regather", 9130),
    _device_case("z_regather_full_fp32_b2", "zigzag", "regather", 9140, causal=False, kv_dtype="float32", B=2, P=1),
]


def _heads_device_case(name: str, layout: str, seed: int, **options) -> dict:
    return {
        "name": name,
        "T": 512,
        "H": 4,
        "D": 128,
        "layout": layout,
        "split": "heads",
        "kv_backward": "keep",
        "seed": seed,
        **options,
    }


HEADS_DEVICE_CASES = [
    _heads_device_case("h_c_keep", "contiguous", 9150),
    _heads_device_case("h_z_keep", "zigzag", 9160),
    _heads_device_case("h_z_full_fp32_b2", "zigzag", 9170, causal=False, kv_dtype="float32", B=2),
    # every dimension of the exchanged [G, W, 2, B, T / 2, H / (W G), D] buffers above 1 at 2 ranks
    _heads_device_case("h_z_b2_g2", "zigzag", 9180, B=2, G=2, H=8),
]
DEVICE = {"keys": DEVICE_CASES, "heads": HEADS_DEVICE_CASES}
OUTPUTS = ("out", "lse", "dq", "dk", "dv")

_DEVICE_RUNS: dict[tuple[int, str], list] = {}


def _route_warnings(found: list[str]) -> list[str]:
    """The warnings that name the route or the deterministic mode."""
    return [w for w in found if "cake_fmha" in w or "deterministic" in w]


def _device_runs(world: int, split: str) -> list:
    """Two spawns of the device cases of one split on ``world`` GPUs, once per session."""
    reason = gpu_skip_reason(world, "det")
    if reason:
        pytest.skip(reason)
    if (world, split) not in _DEVICE_RUNS:
        prebuild_single_rank("det")
        payload = {"mode": "det", "cases": DEVICE[split]}
        _DEVICE_RUNS[world, split] = [spawn("bits", world, payload, backend="nccl", timeout=1800.0) for _ in range(2)]
    runs = _DEVICE_RUNS[world, split]
    for run in runs:
        assert not run.failures, "\n".join(run.failures)
    return runs


@pytest.mark.cpu_only
@pytest.mark.parametrize("split", SPLITS)
def test_the_host_engine_repeats_its_bits_under_deterministic_algorithms(split: str) -> None:
    reason = host_skip_reason()
    if reason:
        pytest.skip(reason)
    cases = HOST[split]
    payload = {"mode": "det", "configs": cases}
    runs = [spawn("engine", 2, payload, backend="gloo", timeout=600.0) for _ in range(2)]
    for run in runs:
        assert not run.failures, "\n".join(run.failures)
        if "unsupported" in run.results[0]:
            pytest.skip(run.results[0]["unsupported"])
        for found in run.results[0]["cases"].values():
            if "unsupported" in found:
                pytest.skip(found["unsupported"])
    for case in cases:
        name = case["name"]
        for rank in range(2):
            first, second = (run.results[rank]["cases"][name] for run in runs)
            for found in (first, second):
                assert found["errors"] == [], (name, rank, found["errors"])
                assert _route_warnings(found["warnings"]) == [], (name, rank, found["warnings"])
            assert set(first["outputs"]) == {*OUTPUTS, *(f"explicit_{n}" for n in OUTPUTS)}, (name, rank)
            for output, value in first["outputs"].items():
                assert fake.same_bits(value, second["outputs"][output]), (name, rank, output)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("world", (2, 4))
def test_the_device_route_repeats_its_bits_under_deterministic_algorithms(world: int, split: str) -> None:
    runs = _device_runs(world, split)
    # the head split leaves out the runs of the options that apply to split="keys" only
    left_out = set(BITS_KEYS_ONLY) if split == "heads" else set()
    for case in DEVICE[split]:
        name = case["name"]
        keep = keeps(case)
        for rank in range(world):
            for found in (run.results[rank][name] for run in runs):
                assert all(error is None for error in found["errors"].values()), (name, rank, found["errors"])
                for label, caught in found["warnings"].items():
                    assert _route_warnings(caught) == [], (name, rank, label, caught)
                assert all(found["finite"].values()), (name, rank, found["finite"])
                want = {
                    f"{a}~{b}" for a, b in BITS_PAIRS if (keep or "checkpoint" not in (a, b)) and not left_out & {a, b}
                }
                assert set(found["pairs"]) == want, (name, rank, sorted(found["pairs"]))
                for pair, counts in found["pairs"].items():
                    outputs = set(OUTPUTS) - ({"lse"} if "checkpoint" in pair else set())
                    assert set(counts) == outputs, (name, rank, pair, sorted(counts))
                    assert all(n == 0 for n in counts.values()), (name, rank, pair, counts)
            # run to run across processes: every run's outputs have the same bits in the second spawn
            first, second = (run.results[rank][name]["digests"] for run in runs)
            assert first == second, (name, rank, sorted(k for k in first if first[k] != second.get(k)))


@pytest.mark.parametrize("world", (2, 4))
def test_the_head_split_equals_the_single_rank_calls_on_its_heads(world: int) -> None:
    """Rank 0, each spawn: the first run of each head-split case, put back in position order, against the
    deterministic single-rank calls on each head group in the route's call order (``"single_rank"``: per output the
    count of differing elements), bit for bit.  The calls run on GPU 0; equal bits assume every GPU of the node is the
    same model, on which cuDNN picks the same engine for the same call."""
    runs = _device_runs(world, "heads")
    for case in HEADS_DEVICE_CASES:
        name = case["name"]
        for run in runs:
            counts = run.results[0][name]["single_rank"]
            assert counts is not None and set(counts) == set(OUTPUTS), (name, counts)
            assert all(n == 0 for n in counts.values()), (name, counts)
