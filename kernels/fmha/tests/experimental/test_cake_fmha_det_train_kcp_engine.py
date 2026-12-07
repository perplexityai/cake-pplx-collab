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
attention node's receives no ``lse`` gradient (``set_materialize_grads(False)``).  A downstream Function that gives
``out`` no gradient: the attention node's backward receives ``None`` and the gradients are those of a zero ``dout``.

The head split (``split="heads"``, 16 heads of 64; the unpartitioned run is one fake call per head group of ``H / (W
G)`` heads, ``fake.reference_heads``): both layouts, the causal mask and none, ``kv_backward="keep"`` and the default,
two batch elements, FP32 keys and values, a given ``softmax_scale``, overlap off, two head groups (with two batch
elements, without the mask, with the explicit entries), the explicit entries, both checkpoints and the attention-only
refusal, two chained layers, ``debug_sequence``, the node order, the materialize check, operands with a caller's
strides (``q`` / ``v`` slices of one fused leaf, a strided FP32 ``k``), a ``dout`` of ``None`` and the
deterministic-algorithms steps, every output bit for bit.  Its collectives are all-to-alls with equal splits in the
documented order (the start's ``K`` / ``V``, the forward's ``q``, then ``lse`` / ``out``; the backward's ``dout``,
then ``dq_g`` right after each head group's calls, then every ``dK`` / ``dV``; placed by the engine's marks and
waits) whose counts and off-rank payload bytes are the byte queries'; every call holds one head group of the whole
sequence (``B G`` calls of each step per pass, the context's mask and scale, no ``dkv_fp32``).  The head split's cases
run in their own spawn, so a failure of either split does not reach the other's cases.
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
# the head split: a call holds H / (W G) of the 16 heads, whose 8 * H / (W G) * D positions the fake steps encode (4
# ranks of 512 tokens with one head group, of 256 tokens with two)
HEADS_GEOMETRY = {"H": 16, "D": 64}


def _case(name: str, form: str, layout: str, tokens: int, pieces: int, **options) -> dict:
    return {"name": name, "form": form, "layout": layout, "T": tokens, "P": pieces, **GEOMETRY, **options}


def _heads_case(name: str, form: str, layout: str, tokens: int, **options) -> dict:
    return {"name": name, "form": form, "layout": layout, "T": tokens, "split": "heads", **HEADS_GEOMETRY, **options}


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
    _case("z_dout_none", "dout_none", "zigzag", 256, 1),
]
for _seed, _cfg in enumerate(CONFIGS):
    _cfg["seed"] = 7300 + 10 * _seed
HEADS_CONFIGS = [
    _heads_case("h_c_keep", "autograd", "contiguous", 256, kv_backward="keep"),
    _heads_case("h_z_default", "autograd", "zigzag", 512),
    _heads_case("h_c_full", "autograd", "contiguous", 256, causal=False),
    _heads_case("h_z_full", "autograd", "zigzag", 512, causal=False),
    _heads_case("h_z_fp32_b2", "autograd", "zigzag", 256, kv_dtype="float32", B=2, scale=0.1),
    _heads_case("h_c_sync", "autograd", "contiguous", 256, overlap=False),
    _heads_case("h_z_b2_sync", "autograd", "zigzag", 256, B=2, overlap=False),
    _heads_case("h_z_groups2", "autograd", "zigzag", 256, G=2),
    _heads_case("h_z_groups2_b2", "autograd", "zigzag", 256, G=2, B=2),
    _heads_case("h_c_groups2_full", "autograd", "contiguous", 256, G=2, causal=False),
    _heads_case("h_z_explicit", "explicit", "zigzag", 512),
    _heads_case("h_c_explicit_fp32", "explicit", "contiguous", 256, kv_dtype="float32"),
    _heads_case("h_z_explicit_groups2_sync", "explicit", "zigzag", 256, G=2, overlap=False),
    _heads_case("h_z_checkpoint", "checkpoint", "zigzag", 512),
    _heads_case("h_c_checkpoint_reentrant", "checkpoint", "contiguous", 256, reentrant=True),
    _heads_case("h_c_checkpoint_attention_only", "checkpoint_attention_only", "contiguous", 128),
    _heads_case("h_z_chain", "chain", "zigzag", 512),
    _heads_case("h_z_debug_sequence", "autograd", "zigzag", 256, debug_sequence=True),
    _heads_case("h_z_order", "order", "zigzag", 512, debug_order=True),
    _heads_case("h_c_order_wrong", "order", "contiguous", 256, debug_order=True, wrong_order=True),
    _heads_case("h_z_materialize", "materialize", "zigzag", 256),
    _heads_case("h_z_strided", "strided", "zigzag", 256),
    _heads_case("h_z_dout_none", "dout_none", "zigzag", 256),
    _heads_case("h_c_deterministic", "deterministic", "contiguous", 256),
    _heads_case("h_z_deterministic_groups2_sync", "deterministic", "zigzag", 256, G=2, overlap=False),
]
for _seed, _cfg in enumerate(HEADS_CONFIGS):
    _cfg["seed"] = 7800 + 10 * _seed
BY_NAME = {cfg["name"]: cfg for cfg in (*CONFIGS, *HEADS_CONFIGS)}
COMPARED = [name for name, cfg in BY_NAME.items() if cfg["form"] != "checkpoint_attention_only"]
# forms whose collectives are exactly one step's (no checkpoint recompute, one layer; debug_sequence's object
# gathers are left out)
ONE_STEP_FORMS = ("autograd", "explicit", "order", "materialize", "strided", "dout_none")
ONE_STEP = [cfg["name"] for cfg in CONFIGS if cfg["form"] in ONE_STEP_FORMS and not cfg.get("debug_sequence")]
HEADS_ONE_STEP = [
    cfg["name"] for cfg in HEADS_CONFIGS if cfg["form"] in ONE_STEP_FORMS and not cfg.get("debug_sequence")
]
# forward and backward passes of the fake steps per form
PASSES = {
    "autograd": (1, 1),
    "explicit": (1, 1),
    "order": (1, 1),
    "materialize": (1, 1),
    "strided": (1, 1),
    "dout_none": (1, 1),
    "checkpoint": (2, 1),
    "chain": (2, 2),
    "deterministic": (2, 2),
}
# the head split's exchanges in issue order: the start's and the forward's, then the backward's
HEADS_FORWARD = ("kv", "query", "output")
HEADS_BACKWARD = ("grad_out", "dq", "dkv")

_BATCHES: dict[tuple[int, str], object] = {}
_REFERENCES: dict[tuple[int, str], dict[str, torch.Tensor]] = {}


def _split(name: str) -> str:
    return BY_NAME[name].get("split", "keys")


def _results(world: int, name: str) -> list[dict]:
    """Every rank's result of one case (the cases of one split on ``world`` ranks run in one spawn, once per
    session)."""
    reason = host_skip_reason()
    if reason:
        pytest.skip(reason)
    key = (world, _split(name))
    if key not in _BATCHES:
        configs = [cfg for cfg in BY_NAME.values() if _split(cfg["name"]) == key[1]]
        payload = {"mode": "det", "configs": configs}
        _BATCHES[key] = spawn("engine", world, payload, backend="gloo", timeout=600.0)
    batch = _BATCHES[key]
    if batch.failures:
        pytest.fail("\n".join(batch.failures))
    if "unsupported" in batch.results[0]:
        pytest.skip(batch.results[0]["unsupported"])
    found = [result["cases"][name] for result in batch.results]
    if "unsupported" in found[0]:  # a head-split case: gloo has no FP32 all-to-all here
        pytest.skip(found[0]["unsupported"])
    return found


def _scale(cfg: dict) -> float:
    return cfg["D"] ** -0.5 if cfg.get("scale") is None else float(cfg["scale"])


def _groups(world: int, cfg: dict) -> int:
    """The calls per batch element and pass of the head split (``W G`` head groups); 1 for the key split."""
    return world * cfg.get("G", 1) if cfg.get("split") == "heads" else 1


def _reference(world: int, cfg: dict) -> dict[str, torch.Tensor]:
    key = (world, cfg["name"])
    if key not in _REFERENCES:
        batch, total = cfg.get("B", 1), world * cfg["T"]
        kv_dtype = getattr(torch, cfg.get("kv_dtype", "bfloat16"))
        inputs = fake.draw_inputs(batch, total, cfg["H"], cfg["D"], cfg["seed"], kv_dtype)
        causal = cfg.get("causal", True)
        groups = _groups(world, cfg)
        # the dout_none form: the attention backward runs on a zero dout
        dout = torch.zeros_like(inputs["dout"]) if cfg["form"] == "dout_none" else None
        if cfg["form"] == "chain":
            second = fake.draw_inputs(batch, total, cfg["H"], cfg["D"], cfg["seed"] + 1)
            _REFERENCES[key] = fake.reference_chain(
                inputs, second, causal=causal, softmax_scale=_scale(cfg), groups=groups
            )
        elif groups > 1:
            _REFERENCES[key] = fake.reference_heads(
                inputs, groups, causal=causal, softmax_scale=_scale(cfg), dout=dout
            )
        else:
            _REFERENCES[key] = fake.reference(inputs, causal=causal, softmax_scale=_scale(cfg), dout=dout)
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


def _heads_marks(groups: int) -> list[tuple[str, int]]:
    """The head split's marks of one step with ``G`` head groups, each with the collectives issued before it: the
    ``2 G`` ``K`` / ``V`` and the ``G`` ``q`` exchanges before the first call, one ``lse`` / ``out`` pair after each
    group's calls; the ``G`` ``dout`` exchanges before the backward's first call, one exchange after each group's
    calls, and the ``2 G`` ``dK`` / ``dV`` exchanges after the last group's (before the ``dq`` unpack)."""
    forward = 5 * groups
    marks = [("kv_issue", 2 * groups), ("q_exchange", 3 * groups)]
    marks += [(f"attn_group{g}", 3 * groups + 2 * g) for g in range(groups)]
    marks += [("out_exchange", forward), ("bwd_dout_exchange", forward + groups)]
    marks += [(f"bwd_group{g}", forward + groups + g) for g in range(groups)]
    done = forward + 4 * groups
    return marks + [("bwd_dkv_issue", done), ("bwd_dq_exchange", done), ("reduce_wait", done), ("finish", done)]


@pytest.mark.parametrize(("world", "name"), _ids(HEADS_ONE_STEP))
def test_the_head_split_collectives_are_the_byte_queries(world: int, name: str) -> None:
    """The head split issues all-to-alls only, each with equal explicit splits, in the documented order: the start's
    ``K`` / ``V`` (``kv``), the forward's ``q`` (``query``), then its ``lse`` / ``out`` (``output``: one FP32 and
    one BF16 per head group); the backward's ``dout`` (``grad_out``), then ``dq``, then ``dK`` / ``dV`` (``dkv``,
    BF16).  Per exchange the count and the off-rank payload bytes are ``..._comm_bytes``'s; every rank issues the same
    sequence.  The exchanges of one pass have equal sizes, so the engine's marks place them (:func:`_heads_marks`),
    and with overlap the ``dq`` exchanges are the ones waited before the ``dq`` unpack (the ``dK`` / ``dV`` ones at
    the finish): ``dq_g`` is issued right after head group ``g``'s backward calls, and every ``dK`` / ``dV`` exchange
    after the last ``dq_g``."""
    cfg = BY_NAME[name]
    groups = cfg.get("G", 1)
    sequences = []
    for rank, result in enumerate(_results(world, name)):
        comm, records = result["comm_bytes"], result["collectives"]
        assert set(comm) == {*HEADS_FORWARD, *HEADS_BACKWARD}, (rank, sorted(comm))
        assert {r["kind"] for r in records} == {"all_to_all"}, rank
        assert len(records) == sum(entry["count"] for entry in comm.values()), rank
        for phase, names in (("forward", HEADS_FORWARD), ("backward", HEADS_BACKWARD)):
            issued = [r for r in records if r["phase"] == phase]
            assert len(issued) == sum(comm[n]["count"] for n in names), (rank, phase)
            first = 0
            for n in names:
                want = comm[n]
                mine = issued[first : first + want["count"]]
                first += want["count"]
                assert want["kind"] == "all_to_all", (rank, n)
                for r in mine:
                    assert r["in_splits"] == r["out_splits"] == [r["in_splits"][0]] * world, (rank, n)
                send = sum(sum(m for j, m in enumerate(r["in_splits"]) if j != rank) * r["itemsize"] for r in mine)
                recv = sum(sum(m for i, m in enumerate(r["out_splits"]) if i != rank) * r["itemsize"] for r in mine)
                assert (send, recv) == (want["send"], want["recv"]), (rank, n)
                itemsizes = sorted(r["itemsize"] for r in mine)
                assert itemsizes == sorted([2, 4] * groups if n == "output" else [2] * want["count"]), (rank, n)
        marks = result["marks"]
        assert marks == _heads_marks(groups), (rank, marks)
        if cfg.get("overlap", True):  # without overlap every Work is waited at its issue
            unpack = [mark for mark, _ in marks].index("bwd_dq_exchange")
            dq = sorted(i for i, seen in result["waited"] if seen == unpack)
            backward = len(records) - sum(comm[n]["count"] for n in HEADS_BACKWARD)
            assert dq == [backward + groups + g for g in range(groups)], (rank, result["waited"])
        sequences.append([(r["phase"], r["itemsize"], r["in"], r["out"]) for r in records])
    assert all(seq == sequences[0] for seq in sequences), "the ranks issued different collective sequences"


def _calls_per_piece(world: int, rank: int, cfg: dict) -> tuple[int, int]:
    """(non-empty calls per piece, diagonals) of ``rank``: the design's split, zero-length calls skipped."""
    zigzag = cfg["layout"] == "zigzag"
    if not cfg.get("causal", True):
        return (2 if zigzag else 1), 0
    if not zigzag:
        return (1 if rank > 0 else 0), 1
    return (1 if rank > 0 else 0) + 1 + (1 if rank < world - 1 else 0), 2


@pytest.mark.parametrize(
    ("world", "name"), _ids([n for n in COMPARED if BY_NAME[n]["form"] in PASSES and _split(n) == "keys"])
)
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


@pytest.mark.parametrize(
    ("world", "name"), _ids([n for n in COMPARED if BY_NAME[n]["form"] in PASSES and _split(n) == "heads"])
)
def test_the_head_split_calls_hold_one_head_group_of_the_whole_sequence(world: int, name: str) -> None:
    """Each pass makes ``B G`` calls of each step on every rank, each over the whole sequence (``Sq == Skv == W T``)
    with the context's mask and scale, and no backward call asks for FP32 ``dk`` / ``dv`` (each head's ``dk`` /
    ``dv`` is final after its one call)."""
    cfg = BY_NAME[name]
    forwards, backwards = PASSES[cfg["form"]]
    per_pass = cfg.get("B", 1) * cfg.get("G", 1)
    for rank, result in enumerate(_results(world, name)):
        assert result["pieces"] == 1, rank
        steps = [call[0] for call in result["calls"]]
        assert steps.count("forward") == forwards * per_pass, rank
        assert steps.count("backward") == backwards * per_pass, rank
        for step, sq, skv, causal, scale, dkv_fp32 in result["calls"]:
            assert (sq, skv) == (world * cfg["T"], world * cfg["T"]), (rank, step)
            assert causal == cfg.get("causal", True) and scale == _scale(cfg), (rank, step)
            assert not dkv_fp32, (rank, step)


@pytest.mark.parametrize("world", WORLDS)
def test_checkpointed_regather_warns_once_and_keep_does_not(world: int) -> None:
    for rank, result in enumerate(_results(world, "c_checkpoint_regather")):
        found = [w for w in result["warnings"] if "under a checkpoint recompute gathers" in w]
        assert len(found) == 1, (rank, result["warnings"])
    for name in ("z_checkpoint_keep", "z_checkpoint_reentrant_keep", "h_z_checkpoint", "h_c_checkpoint_reentrant"):
        for rank, result in enumerate(_results(world, name)):
            assert not [w for w in result["warnings"] if "checkpoint recompute" in w], (name, rank)


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("name", ("c_checkpoint_attention_only", "h_c_checkpoint_attention_only"))
def test_a_checkpoint_of_the_attention_alone_refuses(world: int, name: str) -> None:
    for rank, result in enumerate(_results(world, name)):
        assert result["error"] is not None, rank
        assert "consumed by the original forward" in result["error"] and "Supported forms" in result["error"], rank


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("name", ("z_order", "h_z_order"))
def test_the_query_path_runs_between_the_attention_and_the_start(world: int, name: str) -> None:
    """Node pre-hooks: the attention node first, then the query path's two nodes, then the start node (the reduction
    wait), then the key / value paths; ``debug_order`` reports no late node and nothing warns about the order."""
    for rank, result in enumerate(_results(world, name)):
        order = result["order"]
        assert order[0] == "attention", (rank, order)
        start = order.index("start")
        assert set(order[1:start]) == {"q.mul1", "q.mul0"}, (rank, order)
        assert set(order[start + 1 :]) == {"k.mul1", "k.mul0", "v.mul1", "v.mul0"}, (rank, order)
        assert result["order_reports"] == [[]], rank
        assert not [w for w in result["warnings"] if "was created before" in w or "debug_order" in w], rank


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("name", ("c_order_wrong", "h_c_order_wrong"))
def test_a_query_path_created_before_the_start_is_reported(world: int, name: str) -> None:
    """The query path created before the start: its backward runs after the start node; the attention entry warns
    about the creation order once and ``debug_order`` names the late nodes."""
    for rank, result in enumerate(_results(world, name)):
        order = result["order"]
        start = order.index("start")
        assert {"q.mul1", "q.mul0"} <= set(order[start + 1 :]), (rank, order)
        assert len([w for w in result["warnings"] if "was created before cake_fmha_det_train_kcp_start" in w]) == 1
        (report,) = result["order_reports"]
        assert report and all("MulBackward" in node or "AccumulateGrad" in node for node in report), (rank, report)


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("name", ("z_materialize", "h_z_materialize"))
def test_the_functions_receive_no_materialized_gradients(world: int, name: str) -> None:
    """``return_lse=True`` and a loss on ``out`` only: the attention node's backward gets ``dout`` and no ``lse``
    gradient; the start node's only output is a 0-element token and its backward gets no gradient with elements."""
    cfg = BY_NAME[name]
    for rank, result in enumerate(_results(world, name)):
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
@pytest.mark.parametrize("name", ("z_dout_none", "h_z_dout_none"))
def test_a_backward_without_a_gradient_of_out_runs_on_a_zero_dout(world: int, name: str) -> None:
    """A downstream Function gives ``out`` no gradient: the attention node's backward receives ``None`` (so the case
    reaches the engine's zero ``dout``, of the shape of this rank's ``out``), and its gradients, compared with the
    unpartitioned run of a zero ``dout`` by ``test_split_run_equals_the_unpartitioned_run``, are complete."""
    for rank, result in enumerate(_results(world, name)):
        assert result["dout_none"] == [True], (rank, result["dout_none"])
        assert set(result["outputs"]) == {"out", "lse", "dq", "dk", "dv"}, rank


@pytest.mark.parametrize("world", WORLDS)
def test_the_head_split_takes_operands_with_a_callers_strides(world: int) -> None:
    """``q`` and ``v`` slices of one fused BF16 leaf and ``k`` a strided FP32 slice, none contiguous: the start and
    the attention take them as they are (their values are compared with the unpartitioned run by
    ``test_split_run_equals_the_unpartitioned_run``, ``dk`` in FP32) and the unused half of ``k``'s leaf gets a zero
    gradient."""
    for rank, result in enumerate(_results(world, "h_z_strided")):
        assert result["contiguous"] == [False, False, False], rank
        assert result["unused_zero"], rank
        assert result["outputs"]["dk"].dtype == torch.float32, rank


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize(
    "name",
    ("c_deterministic_regather", "z_deterministic_keep_sync", "h_c_deterministic", "h_z_deterministic_groups2_sync"),
)
def test_deterministic_algorithms_mode_raises_and_warns_nothing(world: int, name: str) -> None:
    """``torch.use_deterministic_algorithms(True)`` over one autograd step and one explicit step: no error, no warning
    of the route or about the mode; the outputs of both steps are compared with the unpartitioned run above."""
    for rank, result in enumerate(_results(world, name)):
        assert result["errors"] == [], (rank, result["errors"])
        route = [w for w in result["warnings"] if "cake_fmha_det" in w or "deterministic" in w]
        assert route == [], (rank, route)
        assert {f"explicit_{n}" for n in ("out", "lse", "dq", "dk", "dv")} <= set(result["outputs"]), rank
