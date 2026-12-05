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

Engine suite of the deterministic context-parallel (KCP) dense multi-head attention route
``cake_pplx.cake_fmha_det_train_kcp`` on the host: 2 and 4 ranks spawned on this machine
(``tests/cake/test_helpers/cake_fmha_kcp_spawn.py``, a gloo group through a ``file://`` store), the route's real
engine with the exact fake attention steps of ``tests/cake/test_helpers/cake_fmha_kcp_fake.py`` in place of the
forward callable and of the single-rank backward.  The fake steps make a split run equal to one unpartitioned call of
the same steps bit for bit, so every comparison here is bitwise: ``out``, ``lse``, ``dq`` and each rank's own ``dk`` /
``dv`` against the unpartitioned run, over both layouts, the causal mask and none, one to four pieces, ``keep`` and
``regather`` (re-gather depth 1 and 2), the BF16 all-to-all (the only reduction), overlap on and off, every
``rs_inflight`` form, two batch elements, FP32 keys and values, a given ``softmax_scale``, the explicit entries, a
non-reentrant and a reentrant checkpoint over the start and the attention call, two chained layers and
``debug_sequence``; and the same under ``torch.use_deterministic_algorithms(True)`` (the autograd and the
explicit step, both layouts: no error, no warning of the route or about the mode).

Also, per case and rank: the collectives the engine issues (counted through ``torch.distributed``) are the byte
queries' (``..._comm_bytes``): the count and payload of the forward's all-gathers, the backward's re-gathers and the
reductions, the same sequence on every rank (a rank without calls in a piece still issues its collectives); every
fake call keeps the single-rank contract (lengths positive multiples of 128, causal only on squares, the context's
scale), and the calls are the plan's: zero-length calls are skipped.  A checkpointed ``"regather"`` layer warns once,
a ``"keep"`` one does not; a checkpoint region that holds the attention call but not the start raises the documented
``RuntimeError``.  The backward runs the query path's nodes after the attention node and before the start node (node
pre-hooks, ``debug_order`` reports nothing); a query path created before the start draws the creation-order warning
and ``debug_order`` names its nodes.  The start node's backward receives no gradient tensor with elements and the
attention node's receives no ``lse`` gradient (``set_materialize_grads(False)``).
"""

from __future__ import annotations

import pytest
import torch

from tests.cake.test_helpers import cake_fmha_kcp_fake as fake
from tests.cake.test_helpers.cake_fmha_kcp_spawn import host_skip_reason, spawn

pytestmark = pytest.mark.cpu_only

WORLDS = (2, 4)
# H * D = 256 channels: the fake steps encode up to 2048 positions (4 ranks of 512 tokens)
GEOMETRY = {"H": 4, "D": 64}


def _case(name: str, form: str, layout: str, tokens: int, pieces: int, **options) -> dict:
    return {"name": name, "form": form, "layout": layout, "T": tokens, "P": pieces, **GEOMETRY, **options}


CONFIGS = [
    _case("c_keep_p1", "autograd", "contiguous", 128, 1, kv_backward="keep"),
    _case("c_regather_p2_depth1", "autograd", "contiguous", 256, 2, regather_depth=1),
    _case("z_keep_p2", "autograd", "zigzag", 512, 2, kv_backward="keep"),
    _case("z_regather_p2_sync", "autograd", "zigzag", 512, 2, overlap=False),
    _case("z_keep_p1_fp32_b2", "autograd", "zigzag", 256, 1, kv_backward="keep", kv_dtype="float32", B=2, scale=0.1),
    _case("c_regather_p2_full", "autograd", "contiguous", 256, 2, causal=False, rs_inflight=None),
    _case("z_regather_p2_full", "autograd", "zigzag", 512, 2, causal=False, rs_inflight=0),
    _case("c_keep_p4", "autograd", "contiguous", 512, 4, kv_backward="keep", rs_inflight=0, regather_depth=4),
    _case("c_regather_p4_sync", "autograd", "contiguous", 512, 4, overlap=False, regather_depth=3),
    _case("z_regather_p2_named_a2a", "autograd", "zigzag", 512, 2, dkv_reduce="all_to_all"),
    _case("z_explicit_regather", "explicit", "zigzag", 512, 2),
    _case("c_explicit_keep_fp32", "explicit", "contiguous", 256, 2, kv_backward="keep", kv_dtype="float32"),
    _case("z_checkpoint_keep", "checkpoint", "zigzag", 512, 2, kv_backward="keep"),
    _case("c_checkpoint_regather", "checkpoint", "contiguous", 256, 2),
    _case("z_checkpoint_reentrant_keep", "checkpoint", "zigzag", 256, 1, kv_backward="keep", reentrant=True),
    _case("c_checkpoint_attention_only", "checkpoint_attention_only", "contiguous", 128, 1, kv_backward="keep"),
    _case("z_chain_keep", "chain", "zigzag", 512, 2, kv_backward="keep"),
    _case("c_chain_regather", "chain", "contiguous", 256, 2),
    _case("z_debug_sequence", "autograd", "zigzag", 256, 1, debug_sequence=True),
    _case("z_order", "order", "zigzag", 512, 2, debug_order=True),
    _case("c_order_wrong", "order", "contiguous", 256, 2, debug_order=True, wrong_order=True),
    _case("z_materialize", "materialize", "zigzag", 256, 1),
    _case("c_deterministic_regather", "deterministic", "contiguous", 256, 2),
    _case("z_deterministic_keep_sync", "deterministic", "zigzag", 512, 2, kv_backward="keep", overlap=False),
]
for _seed, _cfg in enumerate(CONFIGS):
    _cfg["seed"] = 7300 + 10 * _seed
BY_NAME = {cfg["name"]: cfg for cfg in CONFIGS}
COMPARED = [cfg["name"] for cfg in CONFIGS if cfg["form"] != "checkpoint_attention_only"]
# forms whose collectives are exactly one step's (no checkpoint recompute, one layer; debug_sequence's object
# gathers are left out)
ONE_STEP = [
    cfg["name"]
    for cfg in CONFIGS
    if cfg["form"] in ("autograd", "explicit", "order", "materialize") and not cfg.get("debug_sequence")
]
# forward and backward passes of the fake steps per form
PASSES = {
    "autograd": (1, 1),
    "explicit": (1, 1),
    "order": (1, 1),
    "materialize": (1, 1),
    "checkpoint": (2, 1),
    "chain": (2, 2),
    "deterministic": (2, 2),
}

_BATCHES: dict[int, object] = {}
_REFERENCES: dict[tuple[int, str], dict[str, torch.Tensor]] = {}


def _results(world: int, name: str) -> list[dict]:
    """Every rank's result of one case (the whole batch of ``world`` ranks runs once per session)."""
    reason = host_skip_reason()
    if reason:
        pytest.skip(reason)
    if world not in _BATCHES:
        _BATCHES[world] = spawn("engine", world, {"mode": "det", "configs": CONFIGS}, backend="gloo", timeout=600.0)
    batch = _BATCHES[world]
    if batch.failures:
        pytest.fail("\n".join(batch.failures))
    if "unsupported" in batch.results[0]:
        pytest.skip(batch.results[0]["unsupported"])
    return [result["cases"][name] for result in batch.results]


def _scale(cfg: dict) -> float:
    return cfg["D"] ** -0.5 if cfg.get("scale") is None else float(cfg["scale"])


def _reference(world: int, cfg: dict) -> dict[str, torch.Tensor]:
    key = (world, cfg["name"])
    if key not in _REFERENCES:
        batch, total = cfg.get("B", 1), world * cfg["T"]
        kv_dtype = getattr(torch, cfg.get("kv_dtype", "bfloat16"))
        inputs = fake.draw_inputs(batch, total, cfg["H"], cfg["D"], cfg["seed"], kv_dtype)
        causal = cfg.get("causal", True)
        if cfg["form"] == "chain":
            second = fake.draw_inputs(batch, total, cfg["H"], cfg["D"], cfg["seed"] + 1)
            _REFERENCES[key] = fake.reference_chain(inputs, second, causal=causal, softmax_scale=_scale(cfg))
        else:
            _REFERENCES[key] = fake.reference(inputs, causal=causal, softmax_scale=_scale(cfg))
    return _REFERENCES[key]


def _ids(names: list[str]) -> list:
    return [pytest.param(world, name, id=f"w{world}-{name}") for world in WORLDS for name in names]


@pytest.mark.parametrize(("world", "name"), _ids(COMPARED))
def test_split_run_equals_the_unpartitioned_run(world: int, name: str) -> None:
    """Every output of every rank equals the unpartitioned run's rows of that rank's positions, bit for bit."""
    cfg = BY_NAME[name]
    ref = _reference(world, cfg)
    for rank, result in enumerate(_results(world, name)):
        pos = result["positions"]
        assert result["outputs"], (rank, result.get("error"))
        for output, value in result["outputs"].items():
            base = output.removeprefix("explicit_")  # the deterministic form's explicit step
            want = ref[base][:, :, pos] if base == "lse" else ref[base][:, pos]
            want = want.to(value.dtype)
            if not fake.same_bits(value, want):
                bad = int((value.double() != want.double()).sum()) if value.shape == want.shape else "shape"
                pytest.fail(f"rank {rank} {output}: {bad} elements differ from the unpartitioned run")


@pytest.mark.parametrize(("world", "name"), _ids(ONE_STEP))
def test_collectives_are_the_byte_queries(world: int, name: str) -> None:
    """The forward's all-gathers, the backward's re-gathers and the reductions: the counts and payload bytes of
    ``..._comm_bytes``, the same sequence of collectives and the same gather sizes on every rank."""
    sequences = []
    for rank, result in enumerate(_results(world, name)):
        comm, records = result["comm_bytes"], result["collectives"]
        gathers = [r for r in records if r["phase"] == "forward" and r["kind"] == "all_gather"]
        regathers = [r for r in records if r["phase"] == "backward" and r["kind"] == "all_gather"]
        reductions = [r for r in records if r["phase"] == "backward" and r["kind"] != "all_gather"]
        assert len(records) == len(gathers) + len(regathers) + len(reductions), rank
        for found, want in ((gathers, comm["all_gather"]), (regathers, comm["regather"])):
            assert len(found) == want["count"], rank
            assert sum(r["in"] for r in found) == (want["send"] if world > 1 else 0), rank
            assert sum(r["out"] - r["in"] for r in found) == want["recv"], rank
        want = comm["reduction"]
        assert len(reductions) == want["count"], rank
        assert {r["kind"] for r in reductions} == {want["kind"]}, rank
        assert want["kind"] == "all_to_all", rank
        send = sum(sum(n for j, n in enumerate(r["in_splits"]) if j != rank) * r["itemsize"] for r in reductions)
        recv = sum(sum(n for i, n in enumerate(r["out_splits"]) if i != rank) * r["itemsize"] for r in reductions)
        assert (send, recv) == (want["send"], want["recv"]), rank
        sequences.append(
            [(r["phase"], r["kind"]) + ((r["in"], r["out"]) if r["kind"] != "all_to_all" else ()) for r in records]
        )
    assert all(seq == sequences[0] for seq in sequences), "the ranks issued different collective sequences"


def _calls_per_piece(world: int, rank: int, cfg: dict) -> tuple[int, int]:
    """(non-empty calls per piece, diagonals) of ``rank``: the design's split, zero-length calls skipped."""
    zigzag = cfg["layout"] == "zigzag"
    if not cfg.get("causal", True):
        return (2 if zigzag else 1), 0
    if not zigzag:
        return (1 if rank > 0 else 0), 1
    return (1 if rank > 0 else 0) + 1 + (1 if rank < world - 1 else 0), 2


@pytest.mark.parametrize(("world", "name"), _ids([n for n in COMPARED if BY_NAME[n]["form"] in PASSES]))
def test_fake_calls_follow_the_plan_and_the_single_rank_contract(world: int, name: str) -> None:
    """Each pass makes ``B * (P * calls + diagonals)`` calls of each step, every one with the context's scale, query
    and key lengths positive multiples of 128 and the mask only on squares (the fake steps raise otherwise); the
    backward calls of the diagonals (the causal ones), and only they, ask for FP32 ``dk`` / ``dv`` (``dkv_fp32``)."""
    cfg = BY_NAME[name]
    forwards, backwards = PASSES[cfg["form"]]
    for rank, result in enumerate(_results(world, name)):
        calls, diagonals = _calls_per_piece(world, rank, cfg)
        per_pass = cfg.get("B", 1) * (result["pieces"] * calls + diagonals)
        steps = [call[0] for call in result["calls"]]
        assert steps.count("forward") == forwards * per_pass, rank
        assert steps.count("backward") == backwards * per_pass, rank
        for step, sq, skv, causal, scale, dkv_fp32 in result["calls"]:
            assert scale == _scale(cfg), (rank, step)
            assert sq % 128 == 0 and skv % 128 == 0 and sq > 0 and skv > 0, (rank, step)
            assert not causal or sq == skv, (rank, step)
            assert dkv_fp32 == (step == "backward" and causal), (rank, step, sq)


@pytest.mark.parametrize("world", WORLDS)
def test_checkpointed_regather_warns_once_and_keep_does_not(world: int) -> None:
    for rank, result in enumerate(_results(world, "c_checkpoint_regather")):
        found = [w for w in result["warnings"] if "under a checkpoint recompute gathers" in w]
        assert len(found) == 1, (rank, result["warnings"])
    for name in ("z_checkpoint_keep", "z_checkpoint_reentrant_keep"):
        for rank, result in enumerate(_results(world, name)):
            assert not [w for w in result["warnings"] if "checkpoint recompute" in w], (name, rank)


@pytest.mark.parametrize("world", WORLDS)
def test_a_checkpoint_of_the_attention_alone_refuses(world: int) -> None:
    for rank, result in enumerate(_results(world, "c_checkpoint_attention_only")):
        assert result["error"] is not None, rank
        assert "consumed by the original forward" in result["error"] and "Supported forms" in result["error"], rank


@pytest.mark.parametrize("world", WORLDS)
def test_the_query_path_runs_between_the_attention_and_the_start(world: int) -> None:
    """Node pre-hooks: the attention node first, then the query path's two nodes, then the start node (the reduction
    wait), then the key / value paths; ``debug_order`` reports no late node and nothing warns about the order."""
    for rank, result in enumerate(_results(world, "z_order")):
        order = result["order"]
        assert order[0] == "attention", (rank, order)
        start = order.index("start")
        assert set(order[1:start]) == {"q.mul1", "q.mul0"}, (rank, order)
        assert set(order[start + 1 :]) == {"k.mul1", "k.mul0", "v.mul1", "v.mul0"}, (rank, order)
        assert result["order_reports"] == [[]], rank
        assert not [w for w in result["warnings"] if "was created before" in w or "debug_order" in w], rank


@pytest.mark.parametrize("world", WORLDS)
def test_a_query_path_created_before_the_start_is_reported(world: int) -> None:
    """The query path created before the start: its backward runs after the start node; the attention entry warns
    about the creation order once and ``debug_order`` names the late nodes."""
    for rank, result in enumerate(_results(world, "c_order_wrong")):
        order = result["order"]
        start = order.index("start")
        assert {"q.mul1", "q.mul0"} <= set(order[start + 1 :]), (rank, order)
        assert len([w for w in result["warnings"] if "was created before cake_fmha_det_train_kcp_start" in w]) == 1
        (report,) = result["order_reports"]
        assert report and all("MulBackward" in node or "AccumulateGrad" in node for node in report), (rank, report)


@pytest.mark.parametrize("world", WORLDS)
def test_the_functions_receive_no_materialized_gradients(world: int) -> None:
    """``return_lse=True`` and a loss on ``out`` only: the attention node's backward gets ``dout`` and no ``lse``
    gradient; the start node's only output is a 0-element token and its backward gets no gradient with elements."""
    cfg = BY_NAME["z_materialize"]
    for rank, result in enumerate(_results(world, "z_materialize")):
        seen = result["seen"]
        dout, dlse = seen["attention"]
        assert dout == {
            "shape": [1, cfg["T"], cfg["H"], cfg["D"]],
            "numel": cfg["T"] * cfg["H"] * cfg["D"],
            "dtype": "torch.bfloat16",
        }, rank
        assert dlse is None, rank
        (dtoken,) = seen["start"]
        assert dtoken is None or dtoken["numel"] == 0, rank
        assert result["token"] == [0, True] and result["consumed"], rank


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("name", ("c_deterministic_regather", "z_deterministic_keep_sync"))
def test_deterministic_algorithms_mode_raises_and_warns_nothing(world: int, name: str) -> None:
    """``torch.use_deterministic_algorithms(True)`` over one autograd step and one explicit step: no error, no warning
    of the route or about the mode; the outputs of both steps are compared with the unpartitioned run above."""
    for rank, result in enumerate(_results(world, name)):
        assert result["errors"] == [], (rank, result["errors"])
        route = [w for w in result["warnings"] if "cake_fmha_det" in w or "deterministic" in w]
        assert route == [], (rank, route)
        assert {f"explicit_{n}" for n in ("out", "lse", "dq", "dk", "dv")} <= set(result["outputs"]), rank
