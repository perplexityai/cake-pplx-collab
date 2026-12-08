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

Backend suite of the deterministic DSA sparse-attention training package
(``cake_pplx._backends.cake_dsa_sparse_attention_det_train``): the host plan (stage order, storage plan,
workspace sizes), the forward's accuracy and its bit-for-bit repeat, and the bit-for-bit repeat, accuracy,
accumulate, ``o_lo`` replay, checkpoint, CUDA graph and no-host-sync contracts of the backward.  Accuracy is judged by
``tests/cake_naive.py`` through ``tests/experimental/test_helpers/cake_dsa_sparse_attention_naive.py``: over 32 draws
per case, each floating output's error against an FP64 oracle of the same inputs is at most that of the same math in
PyTorch BF16 (the naive tier; the template's near tie), and 0 wherever that error is 0; the issue layouts are judged
the same way.  Run-to-run and one-feature checks are bitwise:
"bitwise" here is bit-pattern equality (integer views), not ``torch.equal``: ``-0.0`` and NaN payloads count.  GPU
cases skip without a compute capability 10.0 / 10.3 / 10.7 device or without the registered stages.
"""

import contextlib
import hashlib
import math
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from tests.experimental.test_helpers import cake_dsa_sparse_attention_naive as nv
from tests.experimental.test_helpers import (
    cake_dsa_sparse_attention_nondet_train_reference as nope_ref,
)
from tests.experimental.test_helpers import cake_dsa_sparse_attention_sink as sink_h
from tests.experimental.test_helpers.cake_dsa_sparse_attention_nondet_train_reference import (
    derive_topk_length,
    make_inputs,
    make_nope_inputs,
    reference_fp64,
    reference_fp64_nope,
)
from tests.cake.test_helpers.cake_package import cake_package

cake_backend = cake_package("cake.cake_dsa_sparse_attention_det_train", "cake_backend")
cake_jit = cake_package("cake.cake_dsa_sparse_attention_det_train", "cake_jit")
cake_launch = cake_package("cake.cake_dsa_sparse_attention_det_train", "cake_launch")
nondet_backend = cake_package(
    "cake.cake_dsa_sparse_attention_nondet_train", "cake_backend"
)
nondet_jit = cake_package("cake.cake_dsa_sparse_attention_nondet_train", "cake_jit")

NUM_HEADS = cake_backend.NUM_HEADS
D_LATENT = cake_backend.D_LATENT
D_ROPE = cake_backend.D_ROPE
D_QK = cake_backend.D_QK
WORKSPACE_ALIGN = cake_backend.WORKSPACE_ALIGN
SUPPORTED_COMPUTE_CAPABILITIES = cake_backend.SUPPORTED_COMPUTE_CAPABILITIES

SEED = 20261107
REPEATS = 5


def _device_supported() -> bool:
    return torch.cuda.is_available() and (
        torch.cuda.get_device_capability(0) in SUPPORTED_COMPUTE_CAPABILITIES
    )


def _require_program(*, backward: bool = False, program: str = cake_jit.PROGRAM):
    if not _device_supported():
        pytest.skip("requires a compute capability 10.0 / 10.3 / 10.7 device")
    if not cake_backend.generated_program_available(
        torch.device("cuda"), backward=backward, program=program
    ):
        pytest.skip(
            "generated DSA training program"
            + (" with backward stages" if backward else "")
            + " not registered for this device"
        )


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bit pattern of ``t`` as an integer tensor of the same element size."""
    view = {2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.detach().contiguous().view(view)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _sha16(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Host layer (CPU)
# ---------------------------------------------------------------------------


def test_backward_stage_order_is_fixed():
    """Every backward launches the registered stages of ``BACKWARD_STAGES_OF`` in this order, every one of them on
    every call (the recomputation of flagged rows included): no stage is chosen by a tensor value."""
    assert cake_jit.BACKWARD_STAGES == (
        "bwd_delta",
        "bwd_norm",
        "bwd_bound",
        "bwd_grid",
        "bwd_main",
        "bwd_redo_prep",
        "bwd_redo",
        "bwd_fold",
    )
    nope_stages = tuple(f"nope_{s}" for s in cake_jit.BACKWARD_STAGES)
    assert nope_stages == cake_jit.NOPE_BACKWARD_STAGES
    for program in cake_jit.PROGRAMS:
        registered = cake_jit.registered_stages(program)
        backward = [s for s in registered if s in cake_jit.BACKWARD_STAGES_OF[program]]
        # either no backward stage yet, or all of them, in the declared order
        assert backward in ([], list(cake_jit.BACKWARD_STAGES_OF[program])), backward
    # the RoPE program's key-range-pass stages (in place of bwd_main on a multi-pass backward), after the others
    assert cake_jit.KEY_PASS_STAGES == ("bwd_compact", "bwd_main_pass")
    rope = cake_jit.registered_stages(cake_jit.PROGRAM)
    alternates = set(cake_jit.PACK27_STAGES.values())
    alternates |= set(cake_jit.ACCUMULATE_STAGES.values())
    # the forward's scanner-warp build (in place of fwd on the architectures of its entry's arches)
    alternates.add(cake_jit.SCAN_STAGES["fwd"])
    # the head-count builds (in place of five stages above 64 query heads)
    alternates |= set(cake_jit.HEAD_COUNT_STAGES.values())
    # the fused S / dP head-window main build (in place of bwd_main_hw on sm_107a from FUSED_SDP_MIN_QUERIES tokens up)
    alternates |= set(cake_jit.FUSED_SDP_STAGES.values())
    # the shared-grid row bound and grid (in place of bwd_bound / bwd_grid above 64 query heads)
    alternates |= set(cake_jit.SHARED_STAGES.values())
    # the backward pair (in place of bwd_main_hw on a one-pass backward above 64 query heads on sm_100a / sm_103a)
    alternates |= set(cake_jit.PAIR_STAGES)
    extra = [s for s in rope if s not in cake_jit.STAGES and s not in alternates]
    assert extra in ([], list(cake_jit.KEY_PASS_STAGES)), extra
    assert not set(cake_jit.KEY_PASS_STAGES) & set(
        cake_jit.registered_stages(cake_jit.NOPE_PROGRAM)
    )
    # the NoPE program's key-range-pass stages (in place of nope_bwd_main): their ``nope_`` forms, whose compaction
    # names the RoPE program's compaction library
    assert cake_jit.KEY_PASS_STAGES_OF == {
        cake_jit.PROGRAM: ("bwd_compact", "bwd_main_pass"),
        cake_jit.NOPE_PROGRAM: ("nope_bwd_compact", "nope_bwd_main_pass"),
    }
    nope = cake_jit.registered_stages(cake_jit.NOPE_PROGRAM)
    nope_passes = [s for s in nope if s in cake_jit.NOPE_KEY_PASS_STAGES]
    assert nope_passes == list(cake_jit.NOPE_KEY_PASS_STAGES), nope_passes
    rope_compact = cake_jit.record(cake_jit.PROGRAM)["bwd_compact"]
    nope_compact = cake_jit.record(cake_jit.NOPE_PROGRAM)["nope_bwd_compact"]
    assert nope_compact["library"] == rope_compact["library"]
    assert nope_compact["launch"] == rope_compact["launch"]
    # the pack27 builds of the row bound and its grid (in place of bwd_bound / bwd_grid on the backwards of
    # 2 ** 26 <= T * topk < 2 ** 27 pair slots), after every other stage of each program
    assert cake_jit.PACK27_STAGES == {
        "bwd_bound": "bwd_bound_pack27",
        "bwd_grid": "bwd_grid_pack27",
    }
    for program in cake_jit.PROGRAMS:
        registered = cake_jit.registered_stages(program)
        want = [
            cake_jit.stage_name(s, program) for s in cake_jit.PACK27_STAGES.values()
        ]
        got = [s for s in registered if s in want]
        assert got in ([], want), (program, got)


@pytest.mark.parametrize("program", ["rope", "nope"])
def test_pack27_stages_replace_the_pack_stages_by_shape(program):
    """The backward runs the pack27 row bound and grid in place of the pack builds exactly when ``2 ** 26 <= T *
    topk < 2 ** 27`` (the shapes alone choose: no tensor value, so a captured graph keeps its stages)."""
    name = cake_jit.PROGRAM if program == "rope" else cake_jit.NOPE_PROGRAM
    if not all(
        cake_jit.stage_name(s, name) in cake_jit.registered_stages(name)
        for s in cake_jit.PACK27_STAGES.values()
    ):
        pytest.skip("the registered program has no pack27 stages")
    order = cake_jit.BACKWARD_STAGES_OF[name]
    bound, grid = (cake_jit.stage_name(s, name) for s in cake_jit.PACK27_STAGES)
    swapped = tuple(
        cake_jit.stage_name(cake_jit.PACK27_STAGES.get(s, s), name)
        for s in cake_jit.BACKWARD_STAGES
    )
    topk = 2048
    for T, want in (
        ((1 << 26) // topk - 1, order),
        ((1 << 26) // topk, swapped),
        ((1 << 27) // topk - 1, swapped),
        ((1 << 27) // topk, order),
    ):
        got = cake_backend._pack27_order(order, name, T, topk)
        assert got == want, (T, got)
        assert (bound in got) == (want == order) and (grid in got) == (want == order)


def test_token_order_follows_the_plan_and_architecture_table():
    """Descending token order exactly for a single key pass of the (plan, arch) pairs of DESCENDING_TOKEN_PLANS (both
    plans on sm_103a and sm_107a); ascending on sm_100a and for every multi-pass backward."""
    plans = {(p, a) for p in ("rope", "nope") for a in ("sm_103a", "sm_107a")}
    assert plans == cake_backend.DESCENDING_TOKEN_PLANS
    for plan in ("rope", "nope"):
        for arch in ("sm_100a", "sm_103a", "sm_107a"):
            down = (plan, arch) in cake_backend.DESCENDING_TOKEN_PLANS
            want = (99, -1) if down else (0, 1)
            got = cake_backend.token_order(100, arch, True, plan)
            assert (got["token_base"], got["token_step"]) == want, (plan, arch)
            multi = cake_backend.token_order(100, arch, False, plan)
            assert (multi["token_base"], multi["token_step"]) == (0, 1)


def test_nope_pipe_stages_run_on_their_architectures_only():
    """The pipelined NoPE row bounds replace ``nope_bwd_bound`` / ``nope_bwd_bound_pack27`` on
    ``cake_jit.NOPE_PIPE_ARCHES`` (the architecture alone chooses) and ship no library on any other architecture."""
    name = cake_jit.NOPE_PROGRAM
    registered = cake_jit.registered_stages(name)
    if not all(s in registered for s in cake_jit.NOPE_PIPE_STAGES.values()):
        pytest.skip("the registered NoPE program has no pipelined row bound")
    topk = 2048
    for T in (4096, (1 << 26) // topk):
        order = cake_backend._pack27_order(cake_jit.NOPE_BACKWARD_STAGES, name, T, topk)
        for arch in cake_jit.record(name)["arches"]:
            got = cake_backend._nope_pipe_order(order, name, arch)
            if arch in cake_jit.NOPE_PIPE_ARCHES:
                want = tuple(cake_jit.NOPE_PIPE_STAGES.get(s, s) for s in order)
                assert got == want and got != order, (T, arch, got)
            else:
                assert got == order, (T, arch, got)
    for stage in cake_jit.NOPE_PIPE_STAGES.values():
        assert cake_jit.stage_arches(stage, name) == cake_jit.NOPE_PIPE_ARCHES
        for arch in cake_jit.record(name)["arches"]:
            if arch in cake_jit.NOPE_PIPE_ARCHES:
                assert cake_jit.library_name(stage, arch, name).endswith(f"_{arch}")
            else:
                with pytest.raises(RuntimeError):
                    cake_jit.library_name(stage, arch, name)
    rope = tuple(cake_jit.BACKWARD_STAGES)
    assert cake_backend._nope_pipe_order(rope, cake_jit.PROGRAM, "sm_100a") == rope


# The rows of the A/B whose key row exceeds the L2 formula's one pass, and their pass counts under the
# non-deterministic package's rules (one-chunk rows: T <= 4224 at top-k 2048).
KEY_PASS_ROWS = {
    (2123, 67923): {"sm_100a": 2, "sm_103a": 2, "sm_107a": 1},
    (4096, 268757): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
}
# The short-row rule, keyed (T, S, topk): one pass on sm_100a / sm_103a where the record's rule plans two to four
# passes, at up to 2 ** 19 pair slots at top-k 2048 (T = 256) and up to 2 ** 21 at top-k 1024 and below (T = 2,048 at
# top-k 1024, 4,096 at top-k 512, every one-chunk row at top-k 256 and 128); sm_107a keeps the rule; one token more
# keeps the rule everywhere, and top-k 2048 keeps the 2 ** 19 limit (T = 1,024: 2 ** 21 pair slots, three passes).
SHORT_ROWS = {
    (256, 65536, 2048): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 1},
    (256, 131072, 2048): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    (256, 163840, 2048): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    (257, 131072, 2048): {"sm_100a": 3, "sm_103a": 3, "sm_107a": 2},
    (1024, 131072, 2048): {"sm_100a": 3, "sm_103a": 3, "sm_107a": 2},
    (2048, 180224, 1024): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    (2049, 180224, 1024): {"sm_100a": 4, "sm_103a": 4, "sm_107a": 2},
    (4096, 65536, 512): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 1},
    (4097, 131072, 512): {"sm_100a": 3, "sm_103a": 3, "sm_107a": 2},
    (4480, 180224, 256): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    (4096, 65536, 128): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 1},
    (4096, 163840, 128): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    (4097, 163840, 128): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
    (4480, 163840, 128): {"sm_100a": 1, "sm_103a": 1, "sm_107a": 2},
}


def test_key_pass_policy_is_the_nondet_policy():
    """The record's ``key_pass_policy`` is the non-deterministic package's, and the pass count of every row whose
    pass scratch fits one token chunk is that package's but on a short row (the short-row rule: at most
    ``one_pass_pair_slots(topk)`` pair slots on ``ONE_PASS_ARCHES``, one pass); a longer row takes one pass
    (every pass runs all tokens in one launch here)."""
    record = cake_jit.record(cake_jit.PROGRAM)
    det = cake_backend.KeyPassPolicy.from_record(record)
    nondet_record = nondet_jit.record(nondet_jit.PROGRAM)
    nd = nondet_backend.KeyPassPolicy.from_record(nondet_record)
    assert det is not None and nd is not None
    for name in cake_backend.KEY_PASS_POLICY_FIELDS:
        assert getattr(det, name) == getattr(nd, name), name
    assert det.rules == nd.rules
    assert cake_backend.KEY_PASS_RULE_FIELDS == nondet_backend.KEY_PASS_RULE_FIELDS
    assert nd.dq_partial_bytes_per_token == cake_backend.DQ_PARTIAL_BYTES_PER_TOKEN
    stages = cake_jit.STAGES + cake_jit.KEY_PASS_STAGES
    nd_stages = nondet_jit.registered_stages(nondet_jit.PROGRAM)
    chunk = det.token_chunk(2048)
    assert chunk == nd.token_chunk(2048) == 4224
    shapes = [(T, S) for T in (1, 512, 2123, 4096, chunk, chunk + 1, 16384) for S in
              (4096, 45511, 45512, 67923, 131071, 131072, 182044, 182045, 268757)]  # fmt: skip
    for arch in ("sm_100a", "sm_103a", "sm_107a", None):
        for T, S in shapes:
            got = cake_backend.plan_key_passes(record, stages, T, S, 2048, arch=arch)
            want = nondet_backend.plan_key_passes(
                nondet_record, nd_stages, T, S, 2048, arch=arch
            )
            short = (
                arch in cake_backend.ONE_PASS_ARCHES
                and T * 2048 <= cake_backend.ONE_PASS_PAIR_SLOTS
            )
            assert got == (want if chunk >= T and not short else 1), (
                arch,
                T,
                S,
                got,
                want,
            )
            segmented = cake_backend.plan_key_passes(
                record, stages, T, S, 2048, arch=arch, num_segments=2
            )
            assert segmented == 1
            # without the pass stages: one pass; key_passes overrides the policy
            no_stages = cake_backend.plan_key_passes(
                record, cake_jit.STAGES, T, S, 2048, arch=arch
            )
            assert no_stages == 1
            forced = cake_backend.plan_key_passes(
                record, stages, T, S, 2048, 3, arch=arch
            )
            assert forced == 3
    for (T, S), passes in KEY_PASS_ROWS.items():
        for arch, want in passes.items():
            got = cake_backend.plan_key_passes(record, stages, T, S, 2048, arch=arch)
            assert got == want, (arch, T, S, got)
    for (T, S, topk), passes in SHORT_ROWS.items():
        for arch, want in passes.items():
            got = cake_backend.plan_key_passes(record, stages, T, S, topk, arch=arch)
            assert got == want, (arch, T, S, topk, got)
            forced = cake_backend.plan_key_passes(
                record, stages, T, S, topk, 3, arch=arch
            )
            assert forced == 3, (arch, T, S, topk, forced)
    assert cake_backend.ONE_PASS_PAIR_SLOTS == 256 * 2048
    assert cake_backend.ONE_PASS_WIDE_PAIR_SLOTS == 2048 * 1024
    assert cake_backend.ONE_PASS_WIDE_TOPK == 1024
    limits = {64: 1 << 21, 1024: 1 << 21, 1025: 1 << 19, 2048: 1 << 19}
    for topk, want in limits.items():
        assert cake_backend.one_pass_pair_slots(topk) == want, topk
    assert cake_backend.ONE_PASS_ARCHES == ("sm_100a", "sm_103a")
    with pytest.raises(NotImplementedError):
        cake_backend.plan_key_passes(record, cake_jit.STAGES, 64, 4096, 2048, 2)
    with pytest.raises(ValueError):
        cake_backend.plan_key_passes(record, stages, 64, 4096, 2048, num_segments=0)


def test_nope_key_pass_policy_is_the_nondet_nope_policy():
    """The NoPE record's ``key_pass_policy`` is the non-deterministic package's NoPE record's (131,072 B of FP32 dQ
    partial per token, ``max_passes`` 1): the policy never plans a second pass, as there; ``key_passes`` forces the
    passes, and a record without the NoPE pass stages serves one pass only."""
    name = cake_jit.NOPE_PROGRAM
    record = cake_jit.record(name)
    det = cake_backend.KeyPassPolicy.from_record(record)
    nondet_record = nondet_jit.record(nondet_jit.NOPE_PROGRAM)
    nd = nondet_backend.KeyPassPolicy.from_record(nondet_record)
    assert det is not None and nd is not None
    for field in (*cake_backend.KEY_PASS_POLICY_FIELDS, "dq_partial_bytes_per_token"):
        assert getattr(det, field) == getattr(nd, field), field
    assert det.rules == nd.rules == ()
    assert det.max_passes == 1
    assert det.dq_partial_bytes_per_token == cake_backend.NOPE_DQ_PARTIAL_BYTES_PER_TOKEN
    assert cake_backend.NOPE_DQ_PARTIAL_BYTES_PER_TOKEN == NUM_HEADS * D_LATENT * 4
    stages = cake_jit.registered_stages(name)
    nd_stages = nondet_jit.registered_stages(nondet_jit.NOPE_PROGRAM)
    for arch in ("sm_100a", "sm_103a", "sm_107a", None):
        for T, S in ((1, 4096), (2123, 67923), (4096, 268757), (16384, 131072)):
            kw = dict(arch=arch, program=name)
            got = cake_backend.plan_key_passes(record, stages, T, S, 2048, **kw)
            want = nondet_backend.plan_key_passes(
                nondet_record, nd_stages, T, S, 2048, arch=arch, program=nondet_jit.NOPE_PROGRAM
            )
            assert got == want == 1, (arch, T, S, got, want)
            assert cake_backend.plan_key_passes(record, stages, T, S, 2048, 3, **kw) == 3
            no_stages = tuple(s for s in stages if s not in cake_jit.NOPE_KEY_PASS_STAGES)
            assert cake_backend.plan_key_passes(record, no_stages, T, S, 2048, **kw) == 1
    with pytest.raises(NotImplementedError):
        cake_backend.plan_key_passes(record, cake_jit.NOPE_STAGES, 64, 4096, 2048, 2, program=name)


@pytest.mark.parametrize("S, passes", [(4096, 2), (4097, 3), (268757, 2), (5, 5)])
def test_key_pass_ranges_and_dq_modes(S, passes):
    ranges = cake_backend.key_pass_ranges(S, passes)
    assert ranges == nondet_backend.key_pass_ranges(S, passes)
    assert ranges[0][0] == 0 and ranges[-1][1] == S
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:], strict=False))
    modes = [cake_backend.key_pass_dq_mode(i, passes) for i in range(passes)]
    assert modes == [1] + [2] * (passes - 2) + [3]
    assert cake_backend.key_pass_dq_mode(0, 1) == 0


def test_workspace_layout_of_key_passes():
    """A multi-pass backward adds its pass scratch (FP32 dQ partial, compacted keys, pass counts of every token)."""
    T, S, topk = 2123, 67923, 2048
    one = cake_backend.workspace_layout(T, S, topk)
    two = cake_backend.workspace_layout(T, S, topk, key_passes=2)
    assert "dq_partial" not in one
    assert two["dq_partial"][1] == T * NUM_HEADS * D_QK * 4
    assert two["key_scratch"][1] == T * topk * 4
    assert two["pass_counts"][1] == T * 4
    extra = sum(_align(two[n][1]) for n in ("dq_partial", "key_scratch", "pass_counts"))
    assert two["total"] - one["total"] == extra
    per_call = cake_backend.workspace_layout(T, S, topk, key_passes=2, per_call=True)
    assert per_call["dq_partial"][1] == two["dq_partial"][1]
    # NoPE: the dQ partial has no rope part (64 x 512 FP32 per token)
    nope_one = cake_backend.workspace_layout_nope(T, S, topk)
    nope_two = cake_backend.workspace_layout_nope(T, S, topk, key_passes=2)
    assert "dq_partial" not in nope_one
    assert nope_two["dq_partial"][1] == T * NUM_HEADS * D_LATENT * 4
    assert nope_two["key_scratch"][1] == T * topk * 4
    assert nope_two["pass_counts"][1] == T * 4
    extra = sum(_align(nope_two[n][1]) for n in ("dq_partial", "key_scratch", "pass_counts"))
    assert nope_two["total"] - nope_one["total"] == extra


@pytest.mark.parametrize(
    "program, columns", [(cake_jit.PROGRAM, D_QK), (cake_jit.NOPE_PROGRAM, D_LATENT)]
)
@pytest.mark.parametrize("accumulator", [True, False])
def test_accumulator_region_layout(program, columns, accumulator):
    R, S = 1000, 1300
    layout = cake_backend.accumulator_region_layout(
        S, R, program=program, accumulator=accumulator
    )
    rope = program == cake_jit.PROGRAM
    parts = 2 if rope else 1
    names = (
        (["acc"] if accumulator else [])
        + (["bound"] if rope else [])
        + ["counters", "grids", "row_pairs", "redo_mark", "redo_rows", "knorm"]
    )
    assert [k for k in layout if k != "total"] == names
    offsets = [layout[k][0] for k in names]
    assert offsets == sorted(offsets)
    assert all(o % WORKSPACE_ALIGN == 0 for o in offsets)
    sizes = {k: layout[k][1] for k in names}
    if accumulator:
        assert sizes["acc"] == R * columns * 4
    if rope:
        # the dense row-bound region: the dense pitch (the larger) unless one is given
        assert sizes["bound"] == R * cake_backend.BOUND_PITCH_DENSE[0] * 8
        pitches = (cake_backend.BOUND_PITCH_SPARSE, cake_backend.BOUND_PITCH_DENSE)
        for words, _part in pitches:
            sized = cake_backend.accumulator_region_layout(S, R, bound_stride=words)
            assert sized["bound"][1] == R * words * 8
    assert sizes["counters"] == R * 32
    assert sizes["grids"] == R * 4 * parts
    for name in ("row_pairs", "redo_mark", "redo_rows"):
        assert sizes[name] == R * 4
    assert sizes["knorm"] == S * 4
    assert layout["total"] == layout["knorm"][0] + _align(S * 4)


def _align(n):
    return -(-n // WORKSPACE_ALIGN) * WORKSPACE_ALIGN


@pytest.mark.parametrize("T", [1, 7, 1024, 16384])
@pytest.mark.parametrize("ratio", [1, 16, 26, 27, 28, 31, 32, 64])
def test_carve_condition(T, ratio):
    """``carve_fits`` is the documented closed form, and the limits are about 27.4 T (RoPE, row-bound pitch 4),
    26.7 T (RoPE, pitch 12: dense rows, or no ``topk``) and 31.2 T (NoPE)."""
    R = S = T * ratio
    common = _align(R * 2304) + _align(R * 32) + _align(R * 8) + 3 * _align(R * 4)
    rope4 = common + _align(R * 32) + _align(S * 4)
    rope12 = common + _align(R * 96) + _align(S * 4)
    nope = _align(R * 2048) + _align(R * 32) + 4 * _align(R * 4) + _align(S * 4)
    # topk 1: one pair slot per token, sparse rows (pitch 4); topk 2 ** 20: dense rows (pitch 12)
    assert cake_backend.carve_fits(T, S, R) == (rope12 <= 65536 * T)
    assert cake_backend.carve_fits(T, S, R, topk=1) == (rope4 <= 65536 * T)
    assert cake_backend.carve_fits(T, S, R, topk=1 << 20) == (rope12 <= 65536 * T)
    assert cake_backend.carve_fits(T, S, R, program=cake_jit.NOPE_PROGRAM) == (
        nope <= 65536 * T
    )
    if T >= 1024:
        assert cake_backend.carve_fits(T, S, R) == (ratio <= 26)
        assert cake_backend.carve_fits(T, S, R, topk=1) == (ratio <= 27)
        assert cake_backend.carve_fits(T, S, R, program=cake_jit.NOPE_PROGRAM) == (
            ratio <= 31
        )


def test_row_bound_pitch_and_slot_split_rules():
    """The RoPE row-bound region's pitch follows the pair slots per destination row (4 words below
    ``DENSE_BOUND_PAIRS``, 12 from it on); the row bound's ``slots`` is clamp(ceil(2048 / ceil(T / 8)), 1,
    ceil(topk / 128)) over ``ceil(T * slots / 8)`` CTAs; the generated launchers pass ``slots`` to the RoPE row
    bounds only, and the RoPE redo preparation's generated grid is one destination row per thread."""
    sparse, dense = cake_backend.BOUND_PITCH_SPARSE, cake_backend.BOUND_PITCH_DENSE
    assert (sparse, dense, cake_backend.DENSE_BOUND_PAIRS) == ((4, 1), (12, 4), 256)
    assert cake_backend.bound_pitch(300, 96, 1000) == sparse
    assert cake_backend.bound_pitch(1, 255, 1) == sparse
    assert cake_backend.bound_pitch(1, 256, 1) == dense
    assert cake_backend.bound_pitch(1024, 2048, 8192) == dense
    assert cake_backend.bound_pitch(1024, 2048, 8193) == sparse
    assert cake_backend.bound_pitch(4, 2048, 0) == dense
    slots = {
        (1, 0): 1,
        (1, 2048): 16,
        (40, 16): 1,
        (256, 2048): 16,
        (4096, 2048): 4,
        (16384, 2048): 1,
        (32768, 2048): 1,
    }
    for (T, topk), y in slots.items():
        assert cake_backend.bound_slots(T, topk) == y, (T, topk)
        assert cake_backend.bound_grid(T, topk) == max(1, -(-T * y // 8)), (T, topk)
    assert cake_backend.bound_grid(0, 16) == 1
    assert cake_backend.SLOT_SPLIT_STAGES == {
        "bwd_bound",
        "bwd_bound_pack27",
        "bwd_bound_shared",
    }
    for stage in cake_backend.SLOT_SPLIT_STAGES:
        assert cake_launch.STAGE_ARGS[stage][-4:] == [
            "slots",
            "grid_x",
            "grid_y",
            "grid_z",
        ]
        assert "slots" not in cake_launch.STAGE_ARGS.get(f"nope_{stage}", []), stage
    assert "slots" not in cake_launch.STAGE_ARGS["nope_bwd_bound"]
    assert cake_launch.GRID["bwd_redo_prep"](7, 7, 7, 257) == (2, 1, 1)
    assert cake_launch.GRID["nope_bwd_redo_prep"](7, 7, 7, 257) == (33, 1, 1)


def test_workspace_layout_keeps_delta_and_globals_out_of_the_region():
    """``delta``, ``qstat`` and the global words are never part of the accumulator region (``bwd_delta`` writes them
    while it reads ``o_lo``): workspace regions unless dead output storage holds them; the accumulator region is
    one more workspace region unless the plan carves ``o_lo``."""
    with_region = cake_backend.workspace_layout(300, 1000, 96, backward=True)
    carved = cake_backend.workspace_layout(300, 1000, 96, backward=True, region=False)
    forward = cake_backend.workspace_layout(300, 1000, 96, backward=False)
    for layout in (with_region, carved):
        assert {"topk_length", "delta", "qstat", "globals"} <= set(layout)
        assert layout["delta"][1] == 300 * NUM_HEADS * 4
        assert layout["qstat"][1] == 300 * 4 * 4
    assert "region" in with_region and "region" not in carved
    # 28.8 pair slots per destination row: the sparse row-bound pitch
    words = cake_backend.bound_pitch(300, 96, 1000)[0]
    assert words == 4
    region = cake_backend.accumulator_region_layout(1000, 1000, bound_stride=words)
    assert with_region["region"][1] == region["total"]
    assert set(forward) == {"topk_length", "total"}


def test_scratch_layouts_in_dead_output_storage():
    """``qstat`` and ``knorm`` fit dQ (64 KiB per token) up to about ``S = 16380 T``; the redo lists fit any fresh
    dK/dV output; what moves leaves the workspace and the region, and a per-call workspace has no ``topk_length``."""
    T, S = 300, 1000
    dq = cake_backend.dq_scratch_layout(T, S)
    assert dq["qstat"] == (0, T * 16) and dq["knorm"] == (_align(T * 16), S * 4)
    assert dq["total"] <= T * 65536
    assert cake_backend.dq_scratch_layout(1, 16384) is None
    assert cake_backend.redo_lists_fit(S, S)
    assert cake_backend.redo_lists_fit(S, S, dkv_fp32=True)
    words = cake_backend.bound_pitch(T, 96, S)[0]
    region = cake_backend.accumulator_region_layout(
        S, S, knorm=False, redo=False, bound_stride=words
    )
    assert not {"knorm", "redo_mark", "redo_rows"} & set(region)
    full = cake_backend.accumulator_region_layout(S, S, bound_stride=words)["total"]
    assert region["total"] == full - 3 * _align(S * 4)
    moved = cake_backend.workspace_layout(
        T, S, 96, dq_scratch=True, redo_in_output=True
    )
    assert "qstat" not in moved and moved["region"][1] == region["total"]
    # delta follows the redo lists into a fresh dK/dV output when it fits; the global words stay in the workspace
    front = cake_backend.output_scratch_layout(T, S)
    assert front["delta"] == (2 * _align(S * 4), T * NUM_HEADS * 4)
    assert "globals" not in front
    assert cake_backend.delta_fits_output(T, S, S)
    assert cake_backend.redo_lists_fit(64, 64)
    assert not cake_backend.delta_fits_output(T, 64, 64)
    assert cake_backend.delta_fits_output(T, 64, 64, dkv_fp32=True)
    no_delta = cake_backend.workspace_layout(
        T, S, 96, dq_scratch=True, redo_in_output=True, delta_in_output=True
    )
    assert not {"delta", "qstat"} & set(no_delta) and "globals" in no_delta
    assert no_delta["total"] == moved["total"] - _align(T * NUM_HEADS * 4)
    per_call = cake_backend.workspace_layout(T, S, 96, per_call=True)
    assert "topk_length" not in per_call
    assert per_call["total"] == cake_backend.workspace_layout(T, S, 96)[
        "total"
    ] - _align(T * 4)
    # 8030 rows over 300 tokens fit o_lo only without the key norms and redo lists (row-bound pitch 12: no topk)
    assert cake_backend.carve_fits(T, 8030, 8030, knorm=False, redo=False)
    assert not cake_backend.carve_fits(T, 8030, 8030)


def test_strided_index_slots_are_rejected():
    """The packed entry's index preparation reads one element per slot from the row start, so a slot view with a
    non-unit stride (``[:, ::2]``) is refused before any launch; a column slice of a wider buffer (any row stride)
    is admitted."""
    wide = torch.zeros((4, 16), dtype=torch.int32)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    cake_backend._check_gather_kv_indices(wide[:, :8], cu, cu)
    assert cake_backend._index_storage_alias(wide[:, :8])[2] == 16
    for view in (wide[:, ::2], wide.t()[:4]):
        with pytest.raises(ValueError, match="rows must be contiguous"):
            cake_backend._check_gather_kv_indices(view, cu, cu)
        with pytest.raises(ValueError, match="rows must be contiguous"):
            cake_backend._index_storage_alias(view)


def test_misaligned_fold_outputs_are_rejected():
    """The fold stores a caller's dK / dV output in 16-byte (FP32) or 8-byte (BF16) vectors: a view that starts inside
    a vector is refused before any launch."""
    f32 = torch.zeros(4 * 16 + 4, dtype=torch.float32)
    cake_backend._check_fold_output(f32[4:68].view(4, 16), "dkv")
    with pytest.raises(ValueError, match="dkv must start 16-byte aligned"):
        cake_backend._check_fold_output(f32[1:65].view(4, 16), "dkv")
    bf16 = torch.zeros(4 * 16 + 4, dtype=torch.bfloat16)
    cake_backend._check_fold_output(bf16[4:68].view(4, 16), "dkv_latent")
    with pytest.raises(ValueError, match="dkv_latent must start 8-byte aligned"):
        cake_backend._check_fold_output(bf16[2:66].view(4, 16), "dkv_latent")


def test_parity_keywords_are_validated():
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            cake_backend._check_key_passes(bad, 8)
    with pytest.raises(ValueError):
        cake_backend._check_key_passes(9, 8)
    for ok in (None, 1, 3, 8):
        cake_backend._check_key_passes(ok, 8)
    for bad in (0, 1, "auto"):
        with pytest.raises(ValueError):
            cake_backend._check_dkv_direct(bad)
    for ok in (None, True, False):
        cake_backend._check_dkv_direct(ok)


# ---------------------------------------------------------------------------
# Forward (GPU): the naive tier and the bit-for-bit repeat
# ---------------------------------------------------------------------------

FORWARD_SHAPES = [
    pytest.param([128], [512], 256, id="T128_S512_k256"),
    pytest.param([300, 212], [700, 300], 128, id="two_docs"),
    pytest.param([64], [4096], 2048, id="T64_S4096_k2048"),
]


@pytest.mark.parametrize("seq_q, seq_k, topk", FORWARD_SHAPES)
@pytest.mark.parametrize("lengths", ["caller", "derived"])
def test_forward_meets_the_naive_tier_and_repeats_bit_for_bit(seq_q, seq_k, topk, lengths, record_property):
    """``out``, ``lse`` and ``o_lo`` (judged as ``out + o_lo``) meet the naive tier over the draws, with the caller's
    lengths or with the lengths the forward derives (the last valid slot + 1 of each row, exactly); on the first draw
    the forward repeats bit for bit, derived lengths included."""
    _require_program()

    def run(inp):
        args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
        if lengths == "caller":
            return cake_backend.forward(*args, topk_length=inp.topk_length), None
        derived = torch.full_like(inp.topk_length, -7)
        outs = cake_backend.forward(*args, topk_length=derived, derive_topk_length=True)
        return outs, derived

    def case(s, j):
        inp = make_inputs(seq_q, seq_k, seed=s, topk=topk)
        (out, lse, o_lo), derived = run(inp)
        if derived is not None:
            assert torch.equal(derived, derive_topk_length(inp.idx_global, inp.total_k))
        if j == 0:
            for _ in range(REPEATS):
                again, again_len = run(inp)
                for a, b in zip(again, (out, lse, o_lo), strict=True):
                    assert _same_bits(a, b)
                if derived is not None:
                    assert _same_bits(again_len, derived)
        problem = nv.rope_problem(inp, topk_length=inp.topk_length if derived is None else None, dout=None)
        return nv.judged(problem, {"": dict(out=out, lse=lse, o_lo=o_lo)})

    nv.judge_draws(record_property, case, seed=SEED)


def test_nope_forward_meets_the_naive_tier_and_repeats_bit_for_bit(record_property):
    """NoPE: ``out``, ``lse`` and ``o_lo`` (judged as ``out + o_lo``) meet the naive tier over the draws; on the first
    draw the forward repeats bit for bit."""
    _require_program(program=cake_jit.NOPE_PROGRAM)

    def case(s, j):
        inp = make_inputs([256], [1024], seed=s, topk=512)

        def run():
            return cake_backend.forward_nope(
                inp.q_latent, inp.kv_latent, inp.idx_global, topk_length=inp.topk_length
            )

        out, lse, o_lo = run()
        if j == 0:
            for _ in range(REPEATS):
                for a, b in zip(run(), (out, lse, o_lo), strict=True):
                    assert _same_bits(a, b)
        problem = nv.nope_problem(inp, topk_length=inp.topk_length, dout=None)
        return nv.judged(problem, {"": dict(out=out, lse=lse, o_lo=o_lo)})

    nv.judge_draws(record_property, case, seed=SEED + 1)


def test_forward_into_given_storage_is_bit_for_bit():
    """``forward(out=, lse=, o_lo=)`` (the replay of a consumed ``o_lo``) writes the bits a fresh forward returns,
    and leaves the version counters of the given tensors alone."""
    _require_program()
    inp = make_inputs([200], [800], seed=SEED + 2, topk=256)
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)
    out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
    into = (torch.zeros_like(out), torch.zeros_like(lse), torch.zeros_like(o_lo))
    versions = [t._version for t in into]
    got = cake_backend.forward(
        *args, topk_length=inp.topk_length, out=into[0], lse=into[1], o_lo=into[2]
    )
    assert all(g is t for g, t in zip(got, into, strict=True))
    for a, b in zip(into, (out, lse, o_lo), strict=True):
        assert _same_bits(a, b)
    assert [t._version for t in into] == versions
    with pytest.raises(ValueError, match="all of out, lse and o_lo"):
        cake_backend.forward(*args, topk_length=inp.topk_length, out=into[0])


# ---------------------------------------------------------------------------
# Backward (GPU, needs the registered backward stages)
# ---------------------------------------------------------------------------

BACKWARD_SHAPES = [
    pytest.param([256], [1024], 256, id="T256_S1024_k256"),
    pytest.param([300, 212], [700, 300], 128, id="two_docs"),
]


def _rope_args(inp):
    return (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, inp.idx_global)


def _autograd_step(inp, **kw):
    leaves = [
        t.detach().clone().requires_grad_(True)
        for t in (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope)
    ]
    out = cake_backend.cake_dsa_sparse_attention_det(
        *leaves, inp.idx_global, topk_length=inp.topk_length, **kw
    )
    out.backward(inp.dout)
    return [out] + [leaf.grad for leaf in leaves]


@pytest.mark.parametrize("seq_q, seq_k, topk", BACKWARD_SHAPES)
@pytest.mark.parametrize("dkv_fp32", [False, True])
def test_backward_repeats_bit_for_bit(seq_q, seq_k, topk, dkv_fp32):
    """Five eager backwards over a fresh forward each give the same bits; with ``o_lo_scratch=True`` the forward
    runs again before every backward (the backward consumes ``o_lo``)."""
    _require_program(backward=True)
    inp = make_inputs(seq_q, seq_k, seed=SEED + 3, topk=topk)
    args = _rope_args(inp)
    seen = None
    for i in range(REPEATS):
        out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
        grads = cake_backend.backward(
            *args,
            out,
            o_lo,
            lse,
            inp.dout,
            topk_length=inp.topk_length,
            dkv_fp32=dkv_fp32,
            o_lo_scratch=bool(i % 2),
        )
        if seen is None:
            seen = grads
            assert float(grads[2].float().abs().sum()) > 0
        else:
            for a, b in zip(grads, seen, strict=True):
                assert _same_bits(a, b)


@pytest.mark.parametrize(
    "seq_q, seq_k, topk",
    BACKWARD_SHAPES + [pytest.param([256], [4096], 2048, id="T256_S4096_k2048")],
)
@pytest.mark.parametrize("dkv_fp32", [False, True])
def test_backward_meets_the_naive_tier(seq_q, seq_k, topk, dkv_fp32, record_property):
    """The forward's outputs and the gradients (BF16 or natural-layout FP32 dK/dV) meet the naive tier over the
    draws."""
    _require_program(backward=True)

    def case(s, j):
        inp = make_inputs(seq_q, seq_k, seed=s, topk=topk)
        args = _rope_args(inp)
        tl = inp.topk_length
        out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
        got = dict(out=out, lse=lse, o_lo=o_lo.clone())
        dql, dqr, dkvl, dkr = cake_backend.backward(
            *args, out, o_lo, lse, inp.dout, topk_length=tl, dkv_fp32=dkv_fp32
        )
        got.update(dq_latent=dql, dq_rope=dqr, dkv_latent=dkvl, dk_rope=dkr)
        return nv.judged(nv.rope_problem(inp, topk_length=tl), {"": got})

    nv.judge_draws(record_property, case, seed=SEED + 4)


@pytest.mark.parametrize("with_map", [False, True])
def test_dkv_acc_is_previous_plus_fresh(with_map):
    """``dkv_acc`` receives ``prev + v`` per element, where ``v`` is the fresh FP32 gradient of the same call (one
    FP32 addition), an element whose contribution is exactly zero keeps its bits (``-0.0`` stays), columns past 576
    and rows no key maps to are untouched, and repeated destination rows combine before the addition."""
    _require_program(backward=True)
    inp = make_inputs([256], [1024], seed=SEED + 5, topk=256)
    args = _rope_args(inp)
    S = inp.total_k
    if with_map:
        dst_rows = S // 2 + 3
        dst_map = (
            torch.arange(S, device="cuda", dtype=torch.int32) % (S // 2)
        ).contiguous()
    else:
        dst_rows, dst_map = S + 3, None
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    prev = torch.randn(dst_rows, 600, device="cuda", generator=gen)
    prev[0, :8] = -0.0
    acc = prev.clone()
    out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
    _, _, none_l, none_r = cake_backend.backward(
        *args,
        out,
        o_lo,
        lse,
        inp.dout,
        topk_length=inp.topk_length,
        dkv_acc=acc,
        dkv_dst_map=dst_map,
    )
    assert none_l is None and none_r is None
    assert _same_bits(acc[:, D_QK:], prev[:, D_QK:])
    if not with_map:
        out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
        _, _, v_l, v_r = cake_backend.backward(
            *args, out, o_lo, lse, inp.dout, topk_length=inp.topk_length, dkv_fp32=True
        )
        v = torch.cat([v_l, v_r], 1)
        want = torch.where(v == 0, prev[:S, :D_QK], prev[:S, :D_QK] + v)
        assert _same_bits(acc[:S, :D_QK], want)
        assert _same_bits(acc[S:], prev[S:])
    # repeat: the same bits
    again = prev.clone()
    out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
    cake_backend.backward(
        *args,
        out,
        o_lo,
        lse,
        inp.dout,
        topk_length=inp.topk_length,
        dkv_acc=again,
        dkv_dst_map=dst_map,
    )
    assert _same_bits(again, acc)


def test_retain_graph_second_backward_bit_for_bit():
    """The autograd backward consumes the saved ``o_lo``; a second backward through the same graph first runs the
    forward again into the saved storage and gives the same gradients, and the saved tensors' version counters do
    not move (no autograd error)."""
    _require_program(backward=True)
    inp = make_inputs([256], [1024], seed=SEED + 6, topk=256)
    leaves = [
        t.detach().clone().requires_grad_(True)
        for t in (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope)
    ]
    out = cake_backend.cake_dsa_sparse_attention_det(*leaves, inp.idx_global)
    out.backward(inp.dout, retain_graph=True)
    first = [leaf.grad.clone() for leaf in leaves]
    for leaf in leaves:
        leaf.grad = None
    out.backward(inp.dout)
    for leaf, g in zip(leaves, first, strict=True):
        assert _same_bits(leaf.grad, g)


def test_checkpoint_matches_the_saved_set_bit_for_bit():
    _require_program(backward=True)
    inp = make_inputs([256], [1024], seed=SEED + 7, topk=256)
    plain = _autograd_step(inp)
    leaves = [
        t.detach().clone().requires_grad_(True)
        for t in (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope)
    ]
    out = checkpoint(
        lambda *xs: cake_backend.cake_dsa_sparse_attention_det(
            *xs, inp.idx_global, topk_length=inp.topk_length
        ),
        *leaves,
        use_reentrant=False,
    )
    out.backward(inp.dout)
    for a, b in zip([out] + [leaf.grad for leaf in leaves], plain, strict=True):
        assert _same_bits(a, b)


def test_runner_repeats_and_graph_replays_bit_for_bit():
    """A prepared runner gives the same bits on every step, eagerly and replayed from a CUDA graph that captures
    forward and backward together; an ``o_lo`` runner refuses a second backward without a forward."""
    _require_program(backward=True)
    inp = make_inputs([256], [1024], seed=SEED + 8, topk=256)
    runner = cake_backend.prepare_dsa_train(
        *_rope_args(inp), topk_length=inp.topk_length, dout=inp.dout, o_lo_scratch=True
    )
    assert runner.storage == "o_lo"
    first = [t.clone() for t in runner.step()]
    for _ in range(REPEATS - 1):
        for a, b in zip(runner.step(), first, strict=True):
            assert _same_bits(a, b)
    with pytest.raises(RuntimeError, match="forward"):
        runner.backward()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        runner.step()
        with torch.cuda.graph(graph, stream=stream):
            runner.step()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(REPEATS):
        graph.replay()
        torch.cuda.synchronize()
        grads = (
            runner.tensors["dq_latent"],
            runner.tensors["dq_rope"],
            runner.tensors["dkv_latent"],
            runner.tensors["dk_rope"],
        )
        for a, b in zip(grads, first, strict=True):
            assert _same_bits(a, b)


def test_no_alert_under_torch_deterministic_mode():
    """The backward runs under ``torch.use_deterministic_algorithms(True)`` without raising or warning, and gives
    the bits it gives outside the mode."""
    _require_program(backward=True)
    inp = make_inputs([128], [512], seed=SEED + 9, topk=128)
    outside = _autograd_step(inp)
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            inside = _autograd_step(inp)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    for a, b in zip(inside, outside, strict=True):
        assert _same_bits(a, b)


def test_nope_backward_repeats_bit_for_bit():
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)
    inp = make_inputs([256], [1024], seed=SEED + 10, topk=256)
    q, kv = inp.q_latent, inp.kv_latent
    seen = None
    for i in range(REPEATS):
        out, lse, o_lo = cake_backend.forward_nope(
            q, kv, inp.idx_global, topk_length=inp.topk_length
        )
        grads = cake_backend.backward_nope(
            q,
            kv,
            inp.idx_global,
            out,
            o_lo,
            lse,
            inp.dout,
            topk_length=inp.topk_length,
            o_lo_scratch=bool(i % 2),
        )
        if seen is None:
            seen = grads
        else:
            for a, b in zip(grads, seen, strict=True):
                assert _same_bits(a, b)


def test_nope_dkv_acc_is_previous_plus_fresh():
    """NoPE: ``dkv_acc`` receives ``prev + v`` per element (``v`` the fresh FP32 ``dkv`` of the same inputs, an
    element whose integer is zero keeps its bits), columns past 512 and rows no key maps to are untouched, and the
    same call repeats bit for bit; through a map with repeated destination rows the result repeats too."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)
    inp = make_inputs([256], [1024], seed=SEED + 11, topk=256)
    q, kv = inp.q_latent, inp.kv_latent
    S = inp.total_k
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    prev = torch.randn(S + 3, 520, device="cuda", generator=gen)
    prev[0, :8] = -0.0

    def run(**kw):
        out, lse, o_lo = cake_backend.forward_nope(
            q, kv, inp.idx_global, topk_length=inp.topk_length
        )
        return cake_backend.backward_nope(
            q, kv, inp.idx_global, out, o_lo, lse, inp.dout,
            topk_length=inp.topk_length, **kw,
        )  # fmt: skip

    _, v = run()
    acc = prev.clone()
    _, none = run(dkv_acc=acc)
    assert none is None
    want = torch.where(v == 0, prev[:S, :D_LATENT], prev[:S, :D_LATENT] + v)
    assert _same_bits(acc[:S, :D_LATENT], want)
    assert _same_bits(acc[:, D_LATENT:], prev[:, D_LATENT:])
    assert _same_bits(acc[S:], prev[S:])
    dst_map = (
        torch.arange(S, device="cuda", dtype=torch.int32) % (S // 2)
    ).contiguous()
    first = prev.clone()
    run(dkv_acc=first, dkv_dst_map=dst_map)
    assert not _same_bits(first, prev)
    for _ in range(REPEATS - 1):
        again = prev.clone()
        run(dkv_acc=again, dkv_dst_map=dst_map)
        assert _same_bits(again, first)


def _nope_autograd_step(inp, **kw):
    q = inp.q_latent.detach().clone().requires_grad_(True)
    kv = inp.kv_latent.detach().clone().requires_grad_(True)
    out = cake_backend.cake_dsa_sparse_attention_det_nope(
        q, kv, inp.idx_global, topk_length=inp.topk_length, **kw
    )
    out.backward(inp.dout)
    return [out, q.grad, kv.grad]


def test_nope_checkpoint_retain_graph_and_no_alert():
    """NoPE autograd: activation checkpointing, a second backward through a retained graph and
    ``torch.use_deterministic_algorithms(True)`` all give the bits of the plain saved-set step."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)
    inp = make_inputs([256], [1024], seed=SEED + 12, topk=256)
    plain = _nope_autograd_step(inp)
    q = inp.q_latent.detach().clone().requires_grad_(True)
    kv = inp.kv_latent.detach().clone().requires_grad_(True)
    out = checkpoint(
        lambda a, b: cake_backend.cake_dsa_sparse_attention_det_nope(
            a, b, inp.idx_global, topk_length=inp.topk_length
        ),
        q,
        kv,
        use_reentrant=False,
    )
    out.backward(inp.dout)
    for a, b in zip([out, q.grad, kv.grad], plain, strict=True):
        assert _same_bits(a, b)
    q = inp.q_latent.detach().clone().requires_grad_(True)
    kv = inp.kv_latent.detach().clone().requires_grad_(True)
    out = cake_backend.cake_dsa_sparse_attention_det_nope(
        q, kv, inp.idx_global, topk_length=inp.topk_length
    )
    out.backward(inp.dout, retain_graph=True)
    first = [q.grad.clone(), kv.grad.clone()]
    q.grad = kv.grad = None
    out.backward(inp.dout)
    assert _same_bits(q.grad, first[0]) and _same_bits(kv.grad, first[1])
    assert _same_bits(first[0], plain[1]) and _same_bits(first[1], plain[2])
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            inside = _nope_autograd_step(inp)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    for a, b in zip(inside, plain, strict=True):
        assert _same_bits(a, b)


@pytest.mark.parametrize("accumulate", [False, True])
def test_nope_runner_graph_replays_bit_for_bit(accumulate):
    """A NoPE runner (fresh ``dkv``, or adding into a zeroed ``dkv_acc`` re-zeroed inside the graph) gives the same
    bits eagerly and replayed from a CUDA graph capturing forward and backward together."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)
    inp = make_inputs([256], [1024], seed=SEED + 13, topk=256)
    acc = (
        torch.zeros(inp.total_k, D_LATENT, device="cuda", dtype=torch.float32)
        if accumulate
        else None
    )
    runner = cake_backend.prepare_dsa_nope_train(
        inp.q_latent,
        inp.kv_latent,
        inp.idx_global,
        topk_length=inp.topk_length,
        dout=inp.dout,
        dkv_acc=acc,
        o_lo_scratch=True,
    )

    def step():
        if acc is not None:
            acc.zero_()
        runner.forward()
        dq, dkv = runner.backward()
        return dq, (acc if acc is not None else dkv)

    first = [t.clone() for t in step()]
    assert float(first[1].abs().sum()) > 0
    for _ in range(REPEATS - 1):
        for a, b in zip(step(), first, strict=True):
            assert _same_bits(a, b)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        step()
        with torch.cuda.graph(graph, stream=stream):
            got = step()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(REPEATS):
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(got, first, strict=True):
            assert _same_bits(a, b)


# ---------------------------------------------------------------------------
# The repro shapes and adversarial inputs (naive tier), the recomputation of flagged rows, non-finite
# inputs and host synchronization (GPU, needs the registered backward stages)
# ---------------------------------------------------------------------------


def _globals(runner) -> list[int]:
    """The global words of the runner's last backward (word 8: rows the redo preparation flagged; word 9: rows
    with a non-finite contribution)."""
    return [int(x) for x in runner.tensors["det_globals"].view(torch.int32).tolist()]


def _p8949_indices(t, s, gen):
    """The long-context repro's index rows: key 0, one key from each of 1023 strata of the older prefix and the
    1024 most recent positions (query ``i`` sits at position ``s - t + i``); distinct and causal."""
    pos = torch.arange(s - t, s, device="cuda")
    recent = pos[:, None] - torch.arange(1024, device="cuda")[None, :]
    older = (pos - 1024).double()
    u = torch.rand((t, 1023), device="cuda", dtype=torch.float64, generator=gen)
    strata = (
        1
        + (
            (torch.arange(1023, device="cuda")[None, :] + u)
            * (older[:, None] - 1)
            / 1023
        ).long()
    )
    sink = torch.zeros((t, 1), device="cuda", dtype=torch.long)
    return torch.cat([sink, strata, recent.flip(1)], 1).int().contiguous()


def _p8949_problem(nope, seed, t=1024, s=8192):
    """The long-context repro's tensors (generator seed ``seed``, N(0, 1) BF16 in the repro's draw order) at the
    accuracy shape ``T = 1024``, ``S = 8192`` (top-k 2048, every slot valid)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=gen).bfloat16()

    p = dict(
        q_latent=randn(t, NUM_HEADS, D_LATENT),
        kv_latent=randn(s, D_LATENT),
        dout=randn(t, NUM_HEADS, D_LATENT),
    )
    if not nope:
        p.update(q_rope=randn(t, NUM_HEADS, D_ROPE), k_rope=randn(s, D_ROPE))
    p["indices"] = _p8949_indices(t, s, gen)
    p["topk_length"] = torch.full((t,), 2048, dtype=torch.int32, device="cuda")
    return p


def test_issue_8949_shape_meets_the_naive_tier(record_property):
    """The long-context repro's shape (T 1024, S 8192, its index generator): the forward, the BF16 and FP32 dK/dV
    forms and the dK/dV added into a zeroed ``dkv_acc`` (judged by its increment) meet the naive tier over the
    draws; on the first draw the zeroed ``dkv_acc`` holds the FP32 form's bits (``+0.0 + v = v``)."""
    _require_program(backward=True)

    def case(s, j):
        p = _p8949_problem(nope=False, seed=s)
        args = (p["q_latent"], p["q_rope"], p["kv_latent"], p["k_rope"], p["indices"])
        tl = p["topk_length"]
        out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
        forward = dict(out=out.clone(), lse=lse.clone(), o_lo=o_lo.clone())
        bf16 = cake_backend.backward(*args, out, o_lo, lse, p["dout"], topk_length=tl)
        out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
        fp32 = cake_backend.backward(
            *args, out, o_lo, lse, p["dout"], topk_length=tl, dkv_fp32=True
        )
        acc = torch.zeros(p["kv_latent"].shape[0], D_QK, device="cuda")
        zero = acc.clone()
        out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
        cake_backend.backward(
            *args, out, o_lo, lse, p["dout"], topk_length=tl, dkv_acc=acc
        )
        if j == 0:
            assert _same_bits(acc[:, :D_LATENT], fp32[2]) and _same_bits(
                acc[:, D_LATENT:], fp32[3]
            )
        problem = nv.Problem(
            q_latent=p["q_latent"], q_rope=p["q_rope"], kv_latent=p["kv_latent"], k_rope=p["k_rope"],
            indices=p["indices"], topk_length=tl, dout=p["dout"],
        )  # fmt: skip
        names = ("dq_latent", "dq_rope", "dkv_latent", "dk_rope")
        runs = {
            "forward": forward,
            "bf16": dict(zip(names, bf16, strict=True)),
            "fp32": dict(zip(names, fp32, strict=True)),
            "acc": dict(dkv_acc=nv.Acc(before=zero, after=acc)),
        }
        return nv.judged(problem, runs)

    nv.judge_draws(record_property, case, seed=SEED + 14)


def test_issue_8949_shape_meets_the_naive_tier_nope(record_property):
    """NoPE at the long-context repro's shape: the forward, the fresh ``dkv`` and the ``dkv`` added into a zeroed
    ``dkv_acc`` (judged by its increment) meet the naive tier over the draws; on the first draw the zeroed
    ``dkv_acc`` holds the fresh ``dkv`` bits."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)

    def case(s, j):
        p = _p8949_problem(nope=True, seed=s)
        args = (p["q_latent"], p["kv_latent"], p["indices"])
        tl = p["topk_length"]
        out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
        forward = dict(out=out.clone(), lse=lse.clone(), o_lo=o_lo.clone())
        dq, dkv = cake_backend.backward_nope(
            *args, out, o_lo, lse, p["dout"], topk_length=tl
        )
        acc = torch.zeros(p["kv_latent"].shape[0], D_LATENT, device="cuda")
        zero = acc.clone()
        out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
        cake_backend.backward_nope(
            *args, out, o_lo, lse, p["dout"], topk_length=tl, dkv_acc=acc
        )
        if j == 0:
            assert _same_bits(acc, dkv)
        problem = nv.Problem(
            q_latent=p["q_latent"],
            kv_latent=p["kv_latent"],
            indices=p["indices"],
            topk_length=tl,
            dout=p["dout"],
        )
        runs = {
            "forward": forward,
            "backward": dict(dq=dq, dkv=dkv),
            "acc": dict(dkv_acc=nv.Acc(before=zero, after=acc)),
        }
        return nv.judged(problem, runs)

    nv.judge_draws(record_property, case, seed=SEED + 15)


def _glm_dst_map(num_kv: int) -> tuple[torch.Tensor, int]:
    """A monotone destination map that merges one pair of neighbouring keys in every 33 (``268757 -> 260611`` rows
    in the recorded GLM-5.2 batch merges about 3 %): ``(map, rows)``."""
    keys = torch.arange(num_kv, device="cuda", dtype=torch.int64)
    dst = (keys * 32) // 33
    return dst.to(torch.int32).contiguous(), int(dst[-1].item()) + 1


def test_issue_8946_glm52_packed_dkv_acc_with_map_meets_the_naive_tier(record_property):
    """The GLM-5.2 workload form: packed documents (context-parallel tails of longer prefixes), top-k 2048, the FP32
    ``dkv_acc`` addressed through ``dkv_dst_map`` with repeated destination rows (combined as integers before the one
    FP32 addition).  The forward, ``dq`` and the accumulated rows (judged by their increment, against the gradient
    added through the map) meet the naive tier over the draws; on the first draw the step repeats bit for bit."""
    _require_program(backward=True)

    def case(s, j):
        inp = make_inputs([2048, 1024, 1024], [6144, 1024, 3072], seed=s, topk=2048)
        args = _rope_args(inp)
        dst_map, rows = _glm_dst_map(inp.total_k)

        def run():
            acc = torch.zeros(rows, D_QK, device="cuda")
            out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
            forward = dict(out=out.clone(), lse=lse.clone(), o_lo=o_lo.clone())
            dql, dqr, _, _ = cake_backend.backward(
                *args, out, o_lo, lse, inp.dout, topk_length=inp.topk_length,
                dkv_acc=acc, dkv_dst_map=dst_map,
            )  # fmt: skip
            return dql, dqr, acc, forward

        dql, dqr, acc, forward = run()
        if j == 0:
            for _ in range(2):
                again = run()
                for a, b in zip(again[:3], (dql, dqr, acc), strict=True):
                    assert _same_bits(a, b)
        zero = torch.zeros_like(acc)
        got = dict(
            forward,
            dq_latent=dql,
            dq_rope=dqr,
            dkv_acc=nv.Acc(before=zero, after=acc, dst_map=dst_map),
        )
        return nv.judged(nv.rope_problem(inp, topk_length=inp.topk_length), {"": got})

    nv.judge_draws(record_property, case, seed=SEED + 20)


def test_issue_8946_glm53_flash_nope_meets_the_naive_tier(record_property):
    """The GLM-5.3-Flash NoPE form: the pooled index structure (four-token pools, 2176 slots), scale 1/16; the
    forward, the fresh ``dkv`` and the ``dkv`` added into a zeroed ``dkv_acc`` (judged by its increment) meet the
    naive tier over the draws; on the first draw the zeroed ``dkv_acc`` holds the fresh ``dkv`` bits."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)

    def case(s, j):
        inp = make_nope_inputs([2048, 2048], [8192, 4096], seed=s)
        args = (inp.q, inp.kv, inp.idx_global)
        tl = inp.topk_length
        out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
        forward = dict(out=out.clone(), lse=lse.clone(), o_lo=o_lo.clone())
        dq, dkv = cake_backend.backward_nope(
            *args, out, o_lo, lse, inp.dout, topk_length=tl
        )
        acc = torch.zeros(inp.total_k, D_LATENT, device="cuda")
        zero = acc.clone()
        out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
        cake_backend.backward_nope(
            *args, out, o_lo, lse, inp.dout, topk_length=tl, dkv_acc=acc
        )
        if j == 0:
            assert _same_bits(acc, dkv)
        runs = {
            "forward": forward,
            "backward": dict(dq=dq, dkv=dkv),
            "acc": dict(dkv_acc=nv.Acc(before=zero, after=acc)),
        }
        return nv.judged(nv.nope_problem(inp, topk_length=tl), runs)

    nv.judge_draws(record_property, case, seed=SEED + 21)


def _sink_beta(q_parts, k_parts, scale, target=0.95):
    """``beta`` such that adding ``beta * (key 0)`` to every query puts a mean softmax mass of about ``target`` on
    key 0 (causal rows over all earlier keys; bisection on an FP32 evaluation)."""
    T, S = q_parts[0].shape[0], k_parts[0].shape[0]
    causal = torch.arange(S, device="cuda")[None, :] <= (
        torch.arange(T, device="cuda")[:, None] + (S - T)
    )
    lo, hi = 0.0, 4.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        logits = (
            sum(
                torch.einsum("thd,sd->ths", (q.float() + mid * k[0].float()), k.float())
                for q, k in zip(q_parts, k_parts, strict=True)
            )
            * scale
        )
        logits = logits.masked_fill(~causal[:, None, :], float("-inf"))
        w = torch.softmax(logits, -1)[..., 0].mean().item()
        if w < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sink_problem(nope, seed, T=256):
    """A dominant-key ("attention sink") problem: every query selects every earlier key (top-k >= T), key 0 carries
    about 95 % of the softmax mass of every row, and ``dout`` is aligned across tokens and heads (all ones plus 1/8
    of noise), so key 0's dK/dV row adds ``T x 64`` nearly equal contributions: its S2 bound is loose by only about
    two orders of magnitude, and the row overflows the grid 12 bits finer than the bound needs."""
    inp = make_inputs([T], [T], seed=seed, topk=T)
    q_parts = [inp.q_latent] if nope else [inp.q_latent, inp.q_rope]
    k_parts = [inp.kv_latent] if nope else [inp.kv_latent, inp.k_rope]
    scale = cake_backend.NOPE_SOFTMAX_SCALE if nope else D_QK**-0.5
    beta = _sink_beta(q_parts, k_parts, scale)
    for q, k in zip(q_parts, k_parts, strict=True):
        q.add_(k[0][None, None, :], alpha=beta)
    dout = (torch.ones_like(inp.dout.float()) + 0.125 * inp.dout.float()).bfloat16()
    return inp, dout


def test_backward_dominant_key_exercises_the_redo(record_property):
    """The dominant-key problem flags key 0's row for recomputation on the default grid (the redo runs: coverage
    guard on the first draw), no row is left non-finite, the gradients meet the naive tier over the draws, and on the
    first draw the runner and the eager entry give the same bits on every repeat."""
    _require_program(backward=True)

    def case(s, j):
        inp, dout = _sink_problem(nope=False, seed=s)
        args = _rope_args(inp)
        runner = cake_backend.prepare_dsa_train(
            *args, topk_length=inp.topk_length, dout=dout, dkv_fp32=True
        )
        first = [t.clone() for t in runner.step()]
        words = _globals(runner)
        assert words[cake_backend.NONFINITE_WORD] == 0
        if j == 0:
            assert words[cake_backend.REDO_WORD] > 0, (
                "coverage: no row was flagged for the redo"
            )
            weight = reference_fp64(
                *args,
                topk_length=inp.topk_length,
                own_key=torch.zeros(inp.total_q, dtype=torch.long, device="cuda"),
            )["self_weight"]
            print("SINK rope flagged", words[cake_backend.REDO_WORD], "weight", weight)
            assert 0.8 < weight < 0.999
            for _ in range(REPEATS - 1):
                for a, b in zip(runner.step(), first, strict=True):
                    assert _same_bits(a, b)
            out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
            eager = cake_backend.backward(
                *args, out, o_lo, lse, dout, topk_length=inp.topk_length, dkv_fp32=True
            )
            for a, b in zip(eager, first, strict=True):
                assert _same_bits(a, b)
        got = dict(zip(("dq_latent", "dq_rope", "dkv_latent", "dk_rope"), first, strict=True))
        return nv.judged(nv.rope_problem(inp, topk_length=inp.topk_length, dout=dout), {"": got})

    nv.judge_draws(record_property, case, seed=SEED + 22)


def test_nope_runner_rejects_misaligned_dkv_and_workspace():
    """A prepared NoPE runner refuses a ``dkv`` output (also the fold's integer accumulator) or a ``workspace_buffer``
    that starts inside a 16-byte vector, before any launch; a 16-byte-aligned ``dkv`` view is admitted."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)
    inp = make_inputs([256], [1024], seed=SEED + 37, topk=256)
    args = (inp.q_latent, inp.kv_latent, inp.idx_global)
    kw = dict(topk_length=inp.topk_length, dout=inp.dout)
    S = inp.total_k
    spare = torch.empty(S * D_LATENT + 4, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="dkv must start 16-byte aligned"):
        cake_backend.prepare_dsa_nope_train(
            *args, dkv=spare[1 : 1 + S * D_LATENT].view(S, D_LATENT), **kw
        )
    buf = torch.empty(64 << 20, device="cuda", dtype=torch.uint8)
    with pytest.raises(
        ValueError, match="workspace_buffer must start at a 16-byte-aligned"
    ):
        cake_backend.prepare_dsa_nope_train(*args, workspace_buffer=buf[4:], **kw)
    cake_backend.prepare_dsa_nope_train(
        *args, dkv=spare[4 : 4 + S * D_LATENT].view(S, D_LATENT), **kw
    )


def test_backward_dominant_key_exercises_the_redo_nope(record_property):
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)

    def case(s, j):
        inp, dout = _sink_problem(nope=True, seed=s)
        args = (inp.q_latent, inp.kv_latent, inp.idx_global)
        runner = cake_backend.prepare_dsa_nope_train(
            *args, topk_length=inp.topk_length, dout=dout
        )
        runner.forward()
        first = [t.clone() for t in runner.backward()]
        words = _globals(runner)
        assert words[cake_backend.NONFINITE_WORD] == 0
        if j == 0:
            assert words[cake_backend.REDO_WORD] > 0, (
                "coverage: no row was flagged for the redo"
            )
            weight = reference_fp64_nope(
                *args,
                topk_length=inp.topk_length,
                own_key=torch.zeros(inp.total_q, dtype=torch.long, device="cuda"),
            )["self_weight"]
            print("SINK nope flagged", words[cake_backend.REDO_WORD], "weight", weight)
            assert 0.8 < weight < 0.999
            for _ in range(REPEATS - 1):
                runner.forward()
                for a, b in zip(runner.backward(), first, strict=True):
                    assert _same_bits(a, b)
            out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=inp.topk_length)
            eager = cake_backend.backward_nope(
                *args, out, o_lo, lse, dout, topk_length=inp.topk_length
            )
            for a, b in zip(eager, first, strict=True):
                assert _same_bits(a, b)
        problem = nv.nope_problem(inp, topk_length=inp.topk_length, dout=dout)
        return nv.judged(problem, {"": dict(dq=first[0], dkv=first[1])})

    nv.judge_draws(record_property, case, seed=SEED + 23)


@pytest.mark.parametrize("nope", [False, True], ids=["rope", "nope"])
def test_forced_redo_of_most_rows_repeats_bit_for_bit(monkeypatch, nope):
    """With the grid 24 bits finer than the bound needs (``GRID_SHIFT = 24``, ``MIN_BUMP = 25``) most rows overflow
    and are recomputed by the redo: no row is left flagged or non-finite, and five steps give the same bits (this
    grid is not a shipped configuration: its accuracy is not judged)."""
    program = cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    _require_program(backward=True, program=program)
    inp = make_inputs([256], [1024], seed=SEED + 24, topk=256)

    def prepare():
        if nope:
            return cake_backend.prepare_dsa_nope_train(
                inp.q_latent, inp.kv_latent, inp.idx_global,
                topk_length=inp.topk_length, dout=inp.dout,
            )  # fmt: skip
        return cake_backend.prepare_dsa_train(
            *_rope_args(inp), topk_length=inp.topk_length, dout=inp.dout, dkv_fp32=True
        )

    def step(runner):
        runner.forward()
        return [t.clone() for t in runner.backward()]

    monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
    monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)
    runner = prepare()
    first = step(runner)
    words = _globals(runner)
    print(
        "FORCED_REDO",
        "nope" if nope else "rope",
        "flagged",
        words[cake_backend.REDO_WORD],
    )
    assert words[cake_backend.REDO_WORD] > inp.total_k // 4
    assert words[cake_backend.NONFINITE_WORD] == 0
    assert all(torch.isfinite(t.float()).all() for t in first)
    for _ in range(REPEATS - 1):
        for a, b in zip(step(runner), first, strict=True):
            assert _same_bits(a, b)


@pytest.mark.parametrize("nope", [False, True], ids=["rope", "nope"])
def test_redo_persistent_grid_gives_the_bits_of_a_cta_per_token(monkeypatch, nope):
    """The redo launches one persistent CTA per SM (``redo_launch_grid``) whatever the key count; with most rows
    recomputed by the redo (``GRID_SHIFT = 24``) it gives the bits of a redo launched with a CTA per token."""
    _require_program(
        backward=True, program=cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    )
    inp = make_inputs([256], [1024], seed=SEED + 32, topk=256)
    T = inp.total_q
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    assert cake_backend.redo_launch_grid(T, sm_count) == min(T, sm_count)
    assert cake_backend.redo_launch_grid(T, 1 << 20) == T
    assert cake_backend.redo_launch_grid(0, sm_count) == 1
    monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
    monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)
    stage = "nope_bwd_redo" if nope else "bwd_redo"
    table = "NOPE_PERSISTENT_GRIDS" if nope else "PERSISTENT_GRIDS"

    def run():
        if nope:
            runner = cake_backend.prepare_dsa_nope_train(
                inp.q_latent, inp.kv_latent, inp.idx_global,
                topk_length=inp.topk_length, dout=inp.dout,
            )  # fmt: skip
        else:
            runner = cake_backend.prepare_dsa_train(
                *_rope_args(inp), topk_length=inp.topk_length, dout=inp.dout,
            )  # fmt: skip
        runner.forward()
        out = [t.clone() for t in runner.backward() if t is not None]
        return runner, out

    persistent, got = run()
    assert tuple(persistent.launches[stage].grid) == (min(T, sm_count), 1, 1)
    assert _globals(persistent)[cake_backend.REDO_WORD] > inp.total_k // 4
    grids = dict(getattr(cake_backend, table))
    grids[stage] = lambda num_queries, num_kv, sms: num_queries
    monkeypatch.setattr(cake_backend, table, grids)
    per_token, want = run()
    assert tuple(per_token.launches[stage].grid) == (T, 1, 1)
    for a, b in zip(got, want, strict=True):
        assert _same_bits(a, b)


@pytest.mark.parametrize("lever", ("slots", "pitch"))
def test_row_bound_slot_split_and_pitch_give_the_same_bits(monkeypatch, lever):
    """The RoPE row bound's slot split (``bound_slots``: here 2 warps per token over ``ceil(2 T / 8)`` CTAs) and the
    row-bound region's pitch (``bound_pitch``: here 4 words, the sparse rows) change no bit: a backward with one
    warp per token, or with the dense pitch (12, 4), gives the bits of the planned one."""
    _require_program(backward=True)
    inp = make_inputs([256], [1024], seed=SEED + 33, topk=256)
    T = inp.total_q

    def run():
        runner = cake_backend.prepare_dsa_train(
            *_rope_args(inp), topk_length=inp.topk_length, dout=inp.dout,
        )  # fmt: skip
        runner.forward()
        out = [t.clone() for t in runner.backward() if t is not None]
        return runner, out

    planned, want = run()
    values = planned.launches["bwd_bound"].values
    assert values["slots"] == 2
    assert (values["bound_stride"], values["part_stride"]) == (4, 1)
    assert tuple(planned.launches["bwd_bound"].grid) == (-(-T * 2 // 8), 1, 1)
    if lever == "slots":
        monkeypatch.setattr(cake_backend, "bound_slots", lambda num_queries, topk: 1)
    else:
        monkeypatch.setattr(
            cake_backend, "bound_pitch", lambda num_queries, topk, num_dst: (12, 4)
        )
    other, got = run()
    values = other.launches["bwd_bound"].values
    if lever == "slots":
        assert values["slots"] == 1
        assert tuple(other.launches["bwd_bound"].grid) == (-(-T // 8), 1, 1)
    else:
        assert (values["bound_stride"], values["part_stride"]) == (12, 4)
        assert values["bound"].shape == (inp.total_k, 12)
    for a, b in zip(got, want, strict=True):
        assert _same_bits(a, b)


def _require_key_passes():
    _require_program(backward=True)
    stages = cake_jit.registered_stages(cake_jit.PROGRAM)
    if not all(s in stages for s in cake_jit.KEY_PASS_STAGES):
        pytest.skip("the registered program has no key-range-pass stages")


@pytest.mark.parametrize("dkv", ["bf16", "acc"])
@pytest.mark.parametrize("redo", [False, True], ids=["no_redo", "redo"])
def test_key_passes_give_the_bits_of_one_launch(monkeypatch, dkv, redo):
    """A backward of P key-range passes (``bwd_compact`` + ``bwd_main_pass`` per pass, in place of ``bwd_main``)
    gives the dK/dV, overflow-counter and global-word bits of one main launch -- with most rows recomputed by the
    redo too (``GRID_SHIFT = 24``); the eager backward with the same ``key_passes`` gives the runner's bits (the
    passes' accuracy: :func:`test_key_passes_meet_the_naive_tier`).  The counters and pair counts
    are compared on the rows a pair touches (the grid stage zeroes only those; the others keep whatever the
    allocator handed the region)."""
    _require_key_passes()
    inp = make_inputs([384], [4096], seed=SEED + 33, topk=512)
    args, tl, S = _rope_args(inp), inp.topk_length, inp.total_k
    idx = inp.idx_global.long()
    slot = torch.arange(idx.shape[1], device=idx.device)
    lengths = idx.shape[1] if tl is None else tl.long()[:, None]
    valid = (idx >= 0) & (idx < S) & (slot[None, :] < lengths)
    touched = torch.zeros(S, dtype=torch.bool, device=idx.device)
    touched[idx[valid]] = True
    assert bool(touched.any())
    if redo:
        monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
        monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)
        # the eager backward below plans under the patched grid: its cache keys on shapes alone and may hold
        # a plan of these shapes under the shipped grid; this test's plans are not kept for later tests
        monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())

    def run(passes):
        acc = torch.zeros(S, D_QK, device="cuda") if dkv == "acc" else None
        runner = cake_backend.prepare_dsa_train(
            *args, topk_length=tl, dout=inp.dout, dkv_acc=acc, key_passes=passes
        )
        assert runner.key_passes == passes
        stages = [k[0] if isinstance(k, tuple) else k for k in runner.backward_order]
        main = [
            k for k, s in zip(runner.backward_order, stages, strict=True) if "main" in s
        ]
        if passes == 1:
            assert main == ["bwd_main"]
        else:
            assert main == [("bwd_main_pass", i) for i in range(passes)]
            assert "dq_partial" in runner.layout
        runner.forward()
        grads = [g.clone() for g in runner.backward() if g is not None]
        if acc is not None:
            grads.append(acc.clone())
        t = runner.tensors
        words = _globals(runner)
        # signed views: boolean indexing of the unsigned dtypes is not implemented everywhere
        cnt = t["cnt64"].view(torch.int64)[touched].clone()
        state = [cnt, t["row_pairs"].view(torch.int32)[touched].clone()]
        return grads, state, words

    one, one_state, one_words = run(1)
    if redo:
        assert one_words[cake_backend.REDO_WORD] > S // 4
    for passes in (2, 3):
        grads, state, words = run(passes)
        # dK/dV (or the accumulated rows), the counters and the global words: the bits of one launch
        for a, b in zip(grads[2:], one[2:], strict=True):
            assert _same_bits(a, b)
        for a, b in zip(state, one_state, strict=True):
            assert torch.equal(a, b)
        assert words[cake_backend.REDO_WORD] == one_words[cake_backend.REDO_WORD]
        nonfinite = cake_backend.NONFINITE_WORD
        assert words[nonfinite] == one_words[nonfinite] == 0
        if dkv == "bf16":
            out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
            eager = cake_backend.backward(
                *args, out, o_lo, lse, inp.dout, topk_length=tl, key_passes=passes
            )
            for a, b in zip(eager, grads, strict=True):
                assert _same_bits(a, b)


@pytest.mark.parametrize("passes", [2, 3])
def test_key_passes_meet_the_naive_tier(passes, record_property):
    """A backward of P key-range passes: the forward's outputs and the gradients meet the naive tier over the
    draws (its dK/dV bits are one launch's: :func:`test_key_passes_give_the_bits_of_one_launch`)."""
    _require_key_passes()

    def case(s, j):
        inp = make_inputs([384], [4096], seed=s, topk=512)
        args, tl = _rope_args(inp), inp.topk_length
        out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
        got = dict(out=out, lse=lse, o_lo=o_lo.clone())
        grads = cake_backend.backward(
            *args, out, o_lo, lse, inp.dout, topk_length=tl, key_passes=passes
        )
        got.update(zip(("dq_latent", "dq_rope", "dkv_latent", "dk_rope"), grads, strict=True))
        return nv.judged(nv.rope_problem(inp, topk_length=tl), {"": got})

    nv.judge_draws(record_property, case, seed=SEED + 33)


@pytest.mark.parametrize("dkv", ["fresh", "acc"])
@pytest.mark.parametrize("redo", [False, True], ids=["no_redo", "redo"])
def test_nope_key_passes_give_the_bits_of_one_launch(monkeypatch, dkv, redo):
    """NoPE: a backward of P key-range passes (``nope_bwd_compact`` + ``nope_bwd_main_pass`` per pass, in place of
    ``nope_bwd_main``) gives the dK + dV, overflow-counter and global-word bits of one main launch -- with most rows
    recomputed by the redo too (``GRID_SHIFT = 24``); the eager backward and the autograd entry with the same
    ``key_passes`` give the runner's bits (the passes' accuracy: :func:`test_nope_key_passes_meet_the_naive_tier`).
    The counters and pair counts are compared on the rows a pair touches (the grid stage zeroes only those)."""
    name = cake_jit.NOPE_PROGRAM
    _require_program(backward=True, program=name)
    inp = make_inputs([384], [4096], seed=SEED + 35, topk=512)
    args, tl, S = (inp.q_latent, inp.kv_latent, inp.idx_global), inp.topk_length, inp.total_k
    T = inp.total_q
    idx = inp.idx_global.long()
    slot = torch.arange(idx.shape[1], device=idx.device)
    lengths = idx.shape[1] if tl is None else tl.long()[:, None]
    valid = (idx >= 0) & (idx < S) & (slot[None, :] < lengths)
    touched = torch.zeros(S, dtype=torch.bool, device=idx.device)
    touched[idx[valid]] = True
    assert bool(touched.any())
    # the eager and autograd backwards below plan into a cache of their own: the cache keys on shapes alone and may
    # hold a plan of these shapes under the shipped grid; this test's plans are not kept for later tests
    monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
    if redo:
        monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
        monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)

    def run(passes):
        acc = torch.zeros(S, D_LATENT, device="cuda") if dkv == "acc" else None
        runner = cake_backend.prepare_dsa_nope_train(
            *args, topk_length=tl, dout=inp.dout, dkv_acc=acc, key_passes=passes
        )
        assert runner.key_passes == passes
        order = runner.backward_order
        stages = [k[0] if isinstance(k, tuple) else k for k in order]
        main = [k for k, s in zip(order, stages, strict=True) if "main" in s]
        if passes == 1:
            assert main == ["nope_bwd_main"]
            assert "dq_partial" not in runner.layout
        else:
            pairs = [k for k in order if isinstance(k, tuple)]
            assert pairs == [
                (stage, i)
                for i in range(passes)
                for stage in ("nope_bwd_compact", "nope_bwd_main_pass")
            ]
            assert main == [("nope_bwd_main_pass", i) for i in range(passes)]
            assert runner.layout["dq_partial"][1] == T * NUM_HEADS * D_LATENT * 4
        runner.forward()
        grads = [g.clone() for g in runner.backward() if g is not None]
        if acc is not None:
            grads.append(acc.clone())
        t = runner.tensors
        words = _globals(runner)
        # signed views: boolean indexing of the unsigned dtypes is not implemented everywhere
        cnt = t["cnt64"].view(torch.int64)[touched].clone()
        state = [cnt, t["row_pairs"].view(torch.int32)[touched].clone()]
        return grads, state, words

    one, one_state, one_words = run(1)
    if redo:
        assert one_words[cake_backend.REDO_WORD] > S // 4
    for passes in (2, 3):
        grads, state, words = run(passes)
        # dK + dV (the fresh dkv or the accumulated rows), the counters and the global words: the bits of one launch
        for a, b in zip(grads[1:], one[1:], strict=True):
            assert _same_bits(a, b)
        for a, b in zip(state, one_state, strict=True):
            assert torch.equal(a, b)
        assert words[cake_backend.REDO_WORD] == one_words[cake_backend.REDO_WORD]
        nonfinite = cake_backend.NONFINITE_WORD
        assert words[nonfinite] == one_words[nonfinite] == 0
        if dkv == "fresh":
            out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
            eager = cake_backend.backward_nope(
                *args, out, o_lo, lse, inp.dout, topk_length=tl, key_passes=passes
            )
            for a, b in zip(eager, grads, strict=True):
                assert _same_bits(a, b)
        else:
            # the autograd entry: dq into the query leaf, dK + dV added into a fresh zeroed dkv_acc; its backward
            # binding is the only one in the emptied cache
            cake_backend.BINDING_CACHE.clear()
            q = inp.q_latent.detach().clone().requires_grad_(True)
            acc = torch.zeros(S, D_LATENT, device="cuda")
            out = cake_backend.cake_dsa_sparse_attention_det_nope(
                q, inp.kv_latent, inp.idx_global, topk_length=tl, key_passes=passes, dkv_acc=acc
            )
            out.backward(inp.dout)
            assert _same_bits(q.grad, grads[0]) and _same_bits(acc, grads[1])
            plans = [b.plan for b in cake_backend.BINDING_CACHE._entries.values()]
            assert [p.key_passes for p in plans if p.program == name and p.backward] == [passes]


@pytest.mark.parametrize("passes", [2, 3])
def test_nope_key_passes_meet_the_naive_tier(passes, record_property):
    """NoPE: a backward of P key-range passes: the forward's outputs and the gradients meet the naive tier over the
    draws (its dK + dV bits are one launch's: :func:`test_nope_key_passes_give_the_bits_of_one_launch`)."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)

    def case(s, j):
        inp = make_inputs([384], [4096], seed=s, topk=512)
        args, tl = (inp.q_latent, inp.kv_latent, inp.idx_global), inp.topk_length
        out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
        got = dict(out=out, lse=lse, o_lo=o_lo.clone())
        dq, dkv = cake_backend.backward_nope(
            *args, out, o_lo, lse, inp.dout, topk_length=tl, key_passes=passes
        )
        got.update(dq=dq, dkv=dkv)
        return nv.judged(nv.nope_problem(inp, topk_length=tl), {"": got})

    nv.judge_draws(record_property, case, seed=SEED + 35)


# The poisoned-scratch cases: (program, dK/dV form, key-range passes).  "fresh": the runner's own dK/dV outputs
# (BF16 for RoPE, the FP32 ``dkv`` that is its own accumulator for NoPE); "fp32": the natural-layout FP32 RoPE
# outputs (``dkv_fp32=True``); "acc": added into a caller ``dkv_acc``; "acc_map": the same through a
# ``dkv_dst_map`` that maps two keys to every destination row.
POISON_CASES = [
    pytest.param("rope", form, passes, id=f"rope-{form}-P{passes}")
    for form in ("fresh", "fp32", "acc", "acc_map")
    for passes in (1, 2)
] + [
    pytest.param("nope", form, 1, id=f"nope-{form}")
    for form in ("fresh", "acc", "acc_map")
] + [
    pytest.param("nope", form, 2, id=f"nope-{form}-P2")
    for form in ("fresh", "acc", "acc_map")
]
# Every tensor of a runner the backward may use as scratch or write: the outputs (the bound terms and key norms live
# in dQ, the redo lists and delta in a fresh dK/dV output) and the forward's outputs.
POISON_TENSORS = (
    "out",
    "lse",
    "o_lo",
    "dq_latent",
    "dq_rope",
    "dkv_latent",
    "dk_rope",
    "dkv_latent_fp32",
    "dk_rope_fp32",
    "dkv",
)


def _poison(t: torch.Tensor, pattern: str, gen: torch.Generator) -> None:
    """Overwrite every byte of ``t`` (contiguous): ``zero``, ``ff`` (NaN bits for FP32 / BF16, -1 for the
    integers) or ``rand`` (random bytes)."""
    raw = t.view(-1).view(torch.uint8)
    if pattern == "zero":
        raw.zero_()
    elif pattern == "ff":
        raw.fill_(0xFF)
    else:
        noise = torch.randint(
            0, 256, raw.shape, dtype=torch.uint8, device=raw.device, generator=gen
        )
        raw.copy_(noise)


@pytest.mark.parametrize("redo", [False, True], ids=["no_redo", "redo"])
@pytest.mark.parametrize("program, form, passes", POISON_CASES)
def test_backward_reads_no_stale_scratch(monkeypatch, program, form, passes, redo):
    """Every byte of a runner's workspace (the global words, the int32 accumulator, the overflow counters, grid
    words, pair counts, redo lists, key norms, bound terms, ``delta`` and the key-range-pass scratch) and of its
    outputs (where the plan keeps scratch in dead output storage) is overwritten with zeros, with ``0xFF`` (NaN bits)
    and with random bytes before ``forward()`` + ``backward()``: dQ, dK/dV (or the accumulated rows), the forward's
    outputs and the flagged-row and non-finite counts are the same bits under the three, with most rows recomputed
    by the redo too (``GRID_SHIFT = 24``).  No stage reads a byte the backward did not write first."""
    nope = program == "nope"
    _require_program(
        backward=True, program=cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    )
    if passes > 1 and not nope:
        _require_key_passes()
    inp = make_inputs([384], [4096], seed=SEED + 34, topk=512)
    S, width = inp.total_k, D_LATENT if nope else D_QK
    if redo:
        monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
        monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)
    dst_map, rows = None, S
    if form == "acc_map":
        rows = S // 2
        dst_map = (
            torch.arange(S, device="cuda", dtype=torch.int32) % rows
        ).contiguous()
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    prev = torch.randn(rows, width, device="cuda", generator=gen)

    def run(pattern):
        acc = prev.clone() if form.startswith("acc") else None
        if nope:
            runner = cake_backend.prepare_dsa_nope_train(
                inp.q_latent, inp.kv_latent, inp.idx_global, topk_length=inp.topk_length,
                dout=inp.dout, dkv_acc=acc, dkv_dst_map=dst_map, key_passes=passes,
            )  # fmt: skip
        else:
            runner = cake_backend.prepare_dsa_train(
                *_rope_args(inp), topk_length=inp.topk_length, dout=inp.dout,
                dkv_acc=acc, dkv_dst_map=dst_map, key_passes=passes,
                dkv_fp32=form == "fp32",
            )  # fmt: skip
        assert runner.key_passes == passes
        # the workspace length vector (filled at prepare time) is not in use: the caller passes the lengths
        assert runner.has_topk_length
        gen = torch.Generator(device="cuda").manual_seed(SEED + 1)
        _poison(runner.workspace, pattern, gen)
        for name in POISON_TENSORS:
            if runner.tensors.get(name) is not None:
                _poison(runner.tensors[name], pattern, gen)
        out, lse, _ = runner.forward()
        grads = [g.clone() for g in runner.backward() if g is not None]
        words = _globals(runner)
        results = [out.clone(), lse.clone(), *grads]
        if acc is not None:
            results.append(acc)
        flagged = words[cake_backend.REDO_WORD], words[cake_backend.NONFINITE_WORD]
        return results, flagged

    clean, clean_words = run("zero")
    assert clean_words[1] == 0
    if redo:
        assert clean_words[0] > 0
    for pattern in ("ff", "rand"):
        got, words = run(pattern)
        assert words == clean_words, (pattern, words, clean_words)
        for i, (a, b) in enumerate(zip(got, clean, strict=True)):
            assert _same_bits(a, b), (pattern, i)


def _inside(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Whether the bytes of ``x`` lie inside the bytes of ``y``."""
    lo, hi = y.data_ptr(), y.data_ptr() + y.numel() * y.element_size()
    return lo <= x.data_ptr() and x.data_ptr() + x.numel() * x.element_size() <= hi


@pytest.mark.parametrize("mode", ["bf16", "fp32", "acc", "nope", "nope_acc"])
def test_scratch_in_dead_output_storage_gives_the_same_bits(monkeypatch, mode):
    """A runner's default plan keeps ``qstat`` and ``knorm`` in dQ and (fresh RoPE outputs) the redo lists and
    ``delta`` in the dK/dV output; with most rows recomputed by the redo (``GRID_SHIFT = 24``)
    it gives the bits of the plan that keeps only the redo lists there and of the plan that keeps all of them in the
    workspace."""
    nope = mode.startswith("nope")
    program = cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    _require_program(backward=True, program=program)
    inp = make_inputs([256], [1024], seed=SEED + 31, topk=256)
    S = inp.total_k
    monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
    monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)

    def run():
        acc = None
        if mode.endswith("acc"):
            acc = torch.zeros(S, 512 if nope else 576, device="cuda")
        if nope:
            runner = cake_backend.prepare_dsa_nope_train(
                inp.q_latent, inp.kv_latent, inp.idx_global,
                topk_length=inp.topk_length, dout=inp.dout, dkv_acc=acc,
            )  # fmt: skip
        else:
            runner = cake_backend.prepare_dsa_train(
                *_rope_args(inp), topk_length=inp.topk_length, dout=inp.dout,
                dkv_fp32=mode == "fp32", dkv_acc=acc,
            )  # fmt: skip
        runner.forward()
        grads = [g.clone() for g in runner.backward() if g is not None]
        assert _globals(runner)[cake_backend.REDO_WORD] > S // 4
        return runner, grads + ([acc.clone()] if acc is not None else [])

    moved, got = run()
    t = moved.tensors
    assert _inside(t["qstat"], t["dq_latent"]) and _inside(t["knorm"], t["dq_latent"])
    fresh = mode in ("bf16", "fp32")
    out_key = "dkv_latent_fp32" if mode == "fp32" else "dkv_latent"
    if fresh:
        out = t[out_key]
        for name in ("redo_mark", "redo_rows", "delta"):
            assert _inside(t[name], out), name
        assert not _inside(t["det_globals"], out)
        # the redo lists alone in the output, delta in the workspace
        monkeypatch.setattr(cake_backend, "delta_fits_output", lambda *a, **k: False)
        half, same = run()
        h = half.tensors
        assert _inside(h["redo_mark"], h[out_key])
        assert not _inside(h["delta"], h[out_key])
        for a, b in zip(got, same, strict=True):
            assert _same_bits(a, b)
    monkeypatch.setattr(cake_backend, "dq_scratch_layout", lambda *a: None)
    monkeypatch.setattr(cake_backend, "redo_lists_fit", lambda *a, **k: False)
    kept, want = run()
    k = kept.tensors
    assert not _inside(k["qstat"], k["dq_latent"])
    assert not _inside(k["knorm"], k["dq_latent"])
    if fresh:
        assert not _inside(k["redo_mark"], k[out_key])
        assert not _inside(k["delta"], k[out_key])
    for a, b in zip(got, want, strict=True):
        assert _same_bits(a, b)


@pytest.mark.parametrize("nope", [False, True], ids=["rope", "nope"])
def test_backward_skewed_magnitudes(nope, record_property):
    """Key rows scaled by powers of two over 2 ** +-3 and ``dout`` tokens over 2 ** +-8, independently (per-row
    grids far apart; the key scale stays small enough to keep the softmax unsaturated): the forward's outputs and
    the gradients (natural-layout FP32 dK/dV for RoPE) meet the naive tier over the draws."""
    program = cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    _require_program(backward=True, program=program)

    def case(s, j):
        inp = make_inputs([512], [1024], seed=s, topk=256)
        gen = torch.Generator(device="cuda").manual_seed(s)
        S, T = inp.total_k, inp.total_q
        k_scale = torch.exp2(
            torch.randint(-3, 4, (S, 1), device="cuda", generator=gen).float()
        )
        t_scale = torch.exp2(
            torch.randint(-8, 9, (T, 1, 1), device="cuda", generator=gen).float()
        )
        kv = (inp.kv_latent.float() * k_scale).bfloat16()
        dout = (inp.dout.float() * t_scale).bfloat16()
        tl = inp.topk_length
        if nope:
            args = (inp.q_latent, kv, inp.idx_global)
            out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
            got = dict(out=out, lse=lse, o_lo=o_lo.clone())
            dq, dkv = cake_backend.backward_nope(
                *args, out, o_lo, lse, dout, topk_length=tl
            )
            got.update(dq=dq, dkv=dkv)
            problem = nv.Problem(
                q_latent=inp.q_latent, kv_latent=kv, indices=inp.idx_global, topk_length=tl, dout=dout
            )
        else:
            k_rope = (inp.k_rope.float() * k_scale).bfloat16()
            args = (inp.q_latent, inp.q_rope, kv, k_rope, inp.idx_global)
            out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
            got = dict(out=out, lse=lse, o_lo=o_lo.clone())
            grads = cake_backend.backward(
                *args, out, o_lo, lse, dout, topk_length=tl, dkv_fp32=True
            )
            got.update(zip(("dq_latent", "dq_rope", "dkv_latent", "dk_rope"), grads, strict=True))
            problem = nv.Problem(
                q_latent=inp.q_latent, q_rope=inp.q_rope, kv_latent=kv, k_rope=k_rope,
                indices=inp.idx_global, topk_length=tl, dout=dout,
            )  # fmt: skip
        return nv.judged(problem, {"": got})

    nv.judge_draws(record_property, case, seed=SEED + 25)


@pytest.mark.parametrize("nope", [False, True], ids=["rope", "nope"])
def test_negative_softmax_scale(nope, record_property):
    """A negative ``softmax_scale``, admitted as in the non-deterministic package: the bound stages
    (``BOUND_SCALE_STAGES``) take its magnitude, so a per-query bound term cannot cancel below the gradient it
    bounds, and the gradient stages keep its sign.  ``dout`` follows ``out`` (a large ``delta``, the term a signed
    scale subtracts); the outputs meet the naive tier at that scale over the draws, and on the first draw the
    gradients repeat bit for bit."""
    program = cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    _require_program(backward=True, program=program)

    def case(s, j):
        inp = make_inputs([512], [1024], seed=s, topk=256)
        tl = inp.topk_length
        if nope:
            scale = -cake_backend.NOPE_SOFTMAX_SCALE
            args = (inp.q_latent, inp.kv_latent, inp.idx_global)
        else:
            scale = -cake_backend.default_softmax_scale()
            args = _rope_args(inp)

        def run():
            if nope:
                out, lse, o_lo = cake_backend.forward_nope(
                    *args, topk_length=tl, softmax_scale=scale
                )
                fwd = dict(out=out, lse=lse, o_lo=o_lo.clone())
                dout = (out.float() * 8 + inp.dout.float()).bfloat16()
                grads = cake_backend.backward_nope(
                    *args, out, o_lo, lse, dout, topk_length=tl, softmax_scale=scale
                )
                return fwd, dout, dict(zip(("dq", "dkv"), grads, strict=True))
            out, lse, o_lo = cake_backend.forward(
                *args, topk_length=tl, softmax_scale=scale
            )
            fwd = dict(out=out, lse=lse, o_lo=o_lo.clone())
            dout = (out.float() * 8 + inp.dout.float()).bfloat16()
            grads = cake_backend.backward(
                *args, out, o_lo, lse, dout, topk_length=tl, softmax_scale=scale, dkv_fp32=True,
            )  # fmt: skip
            return fwd, dout, dict(zip(("dq_latent", "dq_rope", "dkv_latent", "dk_rope"), grads, strict=True))

        fwd, dout, grads = run()
        if j == 0:
            _, again_dout, again = run()
            assert _same_bits(again_dout, dout)
            for name, value in grads.items():
                assert _same_bits(again[name], value), name
        if nope:
            problem = nv.nope_problem(inp, topk_length=tl, dout=dout, scale=scale)
        else:
            problem = nv.rope_problem(inp, topk_length=tl, dout=dout, scale=scale)
        return nv.judged(problem, {"": {**fwd, **grads}})

    nv.judge_draws(record_property, case, seed=SEED + 31)


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("mode", ["fresh", "acc"])
@pytest.mark.parametrize("nope", [False, True], ids=["rope", "nope"])
def test_nonfinite_dout_writes_nan_rows(nope, mode, value):
    """One non-finite ``dout`` element of token ``t0``, head ``h0``: every element of every dK/dV row ``t0``
    selects is NaN (fresh output or ``dkv_acc`` alike), ``dq[t0, h0]`` is non-finite, and every other row and
    ``dq`` element keeps the bits of the same call with a finite element there (``t0``'s ``dout`` is scaled by
    ``2 ** -20`` in both calls so its bound terms do not set the maxima); the non-finite call repeats bit for
    bit."""
    program = cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    _require_program(backward=True, program=program)
    inp = make_inputs([256], [1024], seed=SEED + 26, topk=256)
    S = inp.total_k
    t0, h0 = 200, 5
    dout = inp.dout.clone()
    dout[t0] = (dout[t0].float() * 2**-20).bfloat16()
    bad = dout.clone()
    bad[t0, h0, 11] = value
    tl = inp.topk_length
    cols = D_LATENT if nope else D_QK

    def run(d):
        kw = {}
        acc = None
        if mode == "acc":
            gen = torch.Generator(device="cuda").manual_seed(SEED)
            acc = torch.randn(S, cols, device="cuda", generator=gen)
            kw["dkv_acc"] = acc
        if nope:
            args = (inp.q_latent, inp.kv_latent, inp.idx_global)
            out, lse, o_lo = cake_backend.forward_nope(*args, topk_length=tl)
            dq, dkv = cake_backend.backward_nope(
                *args, out, o_lo, lse, d, topk_length=tl, **kw
            )
            return [dq], (acc if acc is not None else dkv)
        args = _rope_args(inp)
        out, lse, o_lo = cake_backend.forward(*args, topk_length=tl)
        if acc is None:
            kw["dkv_fp32"] = True
        g = cake_backend.backward(*args, out, o_lo, lse, d, topk_length=tl, **kw)
        return [g[0], g[1]], (acc if acc is not None else torch.cat([g[2], g[3]], 1))

    clean_dq, clean_dkv = run(dout)
    got_dq, got_dkv = run(bad)
    again_dq, again_dkv = run(bad)
    assert _same_bits(got_dkv, again_dkv)
    for a, b in zip(got_dq, again_dq, strict=True):
        assert _same_bits(a, b)
    sel = inp.idx_global[t0, : int(tl[t0])]
    rows = torch.zeros(S, dtype=torch.bool, device="cuda")
    rows[sel[(sel >= 0) & (sel < S)].long()] = True
    assert rows.any() and (~rows).any()
    assert torch.isnan(got_dkv[rows]).all()
    assert _same_bits(got_dkv[~rows], clean_dkv[~rows])
    keep = torch.ones(inp.total_q, NUM_HEADS, dtype=torch.bool, device="cuda")
    keep[t0, h0] = False
    for got, clean in zip(got_dq, clean_dq, strict=True):
        assert not torch.isfinite(got[t0, h0].float()).any()
        assert _same_bits(got[keep], clean[keep])


@pytest.mark.parametrize("form", ["rope", "rope_acc_map", "nope", "nope_acc"])
def test_autograd_step_does_not_synchronize(form):
    """An autograd step (forward + backward) of the entries makes no pageable host-to-device copy, no synchronizing
    call, and returns while device work queued before it still runs (``tests/experimental/test_helpers/cake_host_sync.py``)."""
    from tests.experimental.test_helpers.cake_host_sync import (
        census,
        nonblocking,
        summary,
    )

    nope = form.startswith("nope")
    _require_program(
        backward=True, program=cake_jit.NOPE_PROGRAM if nope else cake_jit.PROGRAM
    )
    inp = make_inputs([256], [1024], seed=SEED + 27, topk=256)
    S = inp.total_k
    kw = {}
    if form == "rope_acc_map":
        kw["dkv_dst_map"] = (
            torch.arange(S, device="cuda", dtype=torch.int32) % (S // 2)
        ).contiguous()
        kw["dkv_acc"] = torch.zeros(S // 2, D_QK, device="cuda")
    elif form == "nope_acc":
        kw["dkv_acc"] = torch.zeros(S, D_LATENT, device="cuda")
    if nope:
        leaves = [inp.q_latent.detach().clone().requires_grad_(True)]
        kv = (
            inp.kv_latent
            if "dkv_acc" in kw
            else inp.kv_latent.detach().clone().requires_grad_(True)
        )

        def step():
            out = cake_backend.cake_dsa_sparse_attention_det_nope(
                leaves[0], kv, inp.idx_global, topk_length=inp.topk_length, **kw
            )
            out.backward(inp.dout)
    else:
        leaves = [
            t.detach().clone().requires_grad_(True) for t in (inp.q_latent, inp.q_rope)
        ]
        kv_parts = (inp.kv_latent, inp.k_rope)
        if "dkv_acc" not in kw:
            kv_parts = tuple(t.detach().clone().requires_grad_(True) for t in kv_parts)

        def step():
            out = cake_backend.cake_dsa_sparse_attention_det(
                *leaves, *kv_parts, inp.idx_global, topk_length=inp.topk_length, **kw
            )
            out.backward(inp.dout)

    step()
    torch.cuda.synchronize()
    c = census(step, torch.device("cuda"))
    assert nonblocking(c), summary(c)


def test_runner_step_does_not_synchronize_or_allocate():
    from tests.experimental.test_helpers.cake_host_sync import (
        census,
        nonblocking,
        summary,
    )

    _require_program(backward=True)
    inp = make_inputs([256], [1024], seed=SEED + 28, topk=256)
    runner = cake_backend.prepare_dsa_train(
        *_rope_args(inp), topk_length=inp.topk_length, dout=inp.dout, o_lo_scratch=True
    )
    runner.step()
    torch.cuda.synchronize()
    c = census(runner.step, torch.device("cuda"))
    assert nonblocking(c), summary(c)
    assert c["device_alloc"] == 0, summary(c)


# ---------------------------------------------------------------------------
# Saved-tensor hooks over strided operands: the NoPE autograd backward keys and plans by the tensors it receives
# (GPU)
# ---------------------------------------------------------------------------

# The saved-tensor hooks of an offloaded step: ``save_on_cpu`` into pinned host memory, and a generic offloader
# that hands every saved tensor back as a contiguous copy.  Pageable ``save_on_cpu`` hands these row views back
# the same way (contiguous at offset 0), and its pageable device-to-host copies can stall a long test process on
# sm_107a, so it is not a separate case.
OFFLOADS = ("pinned", "contiguous_copy")
NOPE_ROW_VIEWS = ("column_slice", "offset_view")


def _offload_region(offload):
    """The region an offloaded step's forward runs in (``offload=None``: an eager step)."""
    if offload is None:
        return contextlib.nullcontext()
    if offload == "contiguous_copy":
        return torch.autograd.graph.saved_tensors_hooks(
            lambda t: t, lambda t: t.contiguous().clone()
        )
    return torch.autograd.graph.save_on_cpu(pin_memory=offload == "pinned")


def _row_view(idx, view):
    """``idx`` as a strided view the flat entries read in place: a column slice of a wider buffer (row stride
    ``K + 8``, start offset 3) or a view one element into a flat buffer (start offset 1)."""
    T, K = (int(d) for d in idx.shape)
    if view == "column_slice":
        wide = torch.full((T, K + 8), -1, dtype=torch.int32, device=idx.device)
        wide[:, 3 : 3 + K] = idx
        return wide[:, 3 : 3 + K]
    flat = torch.full((T * K + 1,), -1, dtype=torch.int32, device=idx.device)
    rows = flat[1:].view(T, K)
    rows.copy_(idx)
    return rows


def _operand_leaf(t, layout):
    """A fresh leaf holding ``t``'s values and the view of it a step passes: ``dense`` -- the leaf itself;
    ``q_slice`` -- the latent columns of a packed ``[T, 64, 576]`` query (token stride ``64 * 576``, head stride
    576); ``q_head_major`` -- a ``[64, T, 512]`` buffer seen as ``[T, 64, 512]`` (token stride 512, head stride
    ``T * 512``; dense, so pageable ``save_on_cpu`` keeps its strides and pinned memory or a contiguous copy does
    not); ``kv_slice`` -- the latent columns of packed ``[S, 576]`` key rows (row stride 576)."""
    t = t.detach()
    if layout == "dense":
        return t.clone().requires_grad_()
    if layout == "q_slice":
        base = torch.zeros(*t.shape[:2], D_QK, dtype=t.dtype, device=t.device)
        base[..., :D_LATENT] = t
        return base.requires_grad_()[..., :D_LATENT]
    if layout == "q_head_major":
        return t.transpose(0, 1).contiguous().requires_grad_().transpose(0, 1)
    assert layout == "kv_slice"
    base = torch.zeros(t.shape[0], D_QK, dtype=t.dtype, device=t.device)
    base[:, :D_LATENT] = t
    return base.requires_grad_()[:, :D_LATENT]


def _nope_offload_problem(lengths):
    """``(inp, topk_length)`` of a flat NoPE step below the slot limit: without lengths the mask route (the forward
    derives each row's length, the backward reads the caller's rows with them), with them the rows and lengths as
    given; either way the caller's rows are a saved tensor."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)
    inp = make_inputs([256], [512], seed=SEED + 130, topk=96)
    assert cake_backend.nope_flat_index_mode(256, 96) == "mask"
    return inp, (inp.topk_length if lengths else None)


def _nope_flat_step(
    inp, rows, cut, *, q_layout="dense", kv_layout="dense", offload=None
):
    """One step of the flat NoPE autograd entry over fresh leaves in the given layouts: ``(out, dq, dkv)`` and the
    saved ``(q_latent, kv_latent, rows)``."""
    q = _operand_leaf(inp.q_latent, q_layout)
    kv = _operand_leaf(inp.kv_latent, kv_layout)
    with _offload_region(offload):
        out = cake_backend.cake_dsa_sparse_attention_det_nope(
            q, kv, rows, topk_length=cut
        )
    saved = out.grad_fn.saved_tensors
    dq, dkv = torch.autograd.grad(out, [q, kv], inp.dout)
    torch.cuda.synchronize()
    return (out.detach(), dq, dkv), (saved[0], saved[1], saved[5])


def _nope_bwd_keys():
    return [k for k in cake_backend.BINDING_CACHE._entries if k[0] == "nope_bwd"]


@pytest.mark.parametrize("offload", OFFLOADS)
@pytest.mark.parametrize("order", ["eager_first", "offload_first"])
@pytest.mark.parametrize("lengths", [False, True], ids=["mask", "topk_length"])
@pytest.mark.parametrize("view", NOPE_ROW_VIEWS)
def test_nope_backward_keys_offloaded_strided_rows_by_their_saved_layout(
    monkeypatch, view, lengths, order, offload
):
    """The flat NoPE entry over strided caller rows -- a column slice of a wider buffer, a view at an offset into a
    flat buffer -- saves the rows as given, on the mask route and with caller lengths; an offloading hook hands them
    back contiguous at offset 0, and the backward's plan bakes the rows' stride and start offset.  An eager and an
    offloaded step in either order, from an empty binding cache, each give the bits of the cache-cleared eager step:
    the backward keys by the rows it reads, so each layout keeps its own backward binding and neither step runs
    over the other's."""
    inp, cut = _nope_offload_problem(lengths)
    rows = _row_view(inp.idx_global, view)
    monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
    want = _nope_flat_step(inp, rows, cut)[0]
    cake_backend.BINDING_CACHE.clear()
    modes = [None, offload] if order == "eager_first" else [offload, None]
    layouts = set()
    for mode in modes:
        got, (_, _, saved) = _nope_flat_step(inp, rows, cut, offload=mode)
        if mode is None:
            assert saved.data_ptr() == rows.data_ptr()
            assert saved.stride() == rows.stride()
        else:
            assert saved.is_contiguous() and saved.storage_offset() == 0
            assert torch.equal(saved.cpu(), rows.cpu())
        layouts.add(cake_backend._geometry(saved))
        for a, b in zip(got, want, strict=True):
            assert _same_bits(a, b)
    assert len(layouts) == 2
    keys = _nope_bwd_keys()
    assert len(keys) == 2 and {k[3] for k in keys} == layouts


@pytest.mark.parametrize("offload", ["pinned", "contiguous_copy"])
@pytest.mark.parametrize("order", ["eager_first", "offload_first"])
@pytest.mark.parametrize("operand", ["q_slice", "q_head_major", "kv_slice"])
def test_nope_backward_keys_offloaded_strided_q_and_kv_by_their_saved_layout(
    monkeypatch, operand, order, offload
):
    """The NoPE backward plan also bakes the query strides (the bound terms' ``q_token_stride`` /
    ``q_head_stride``) and the key row stride (the key norms' ``kv_stride``).  A query sliced from a packed
    ``[T, 64, 576]`` tensor, a head-major query and key rows sliced from packed ``[S, 576]`` rows come back
    contiguous from an offloading hook; an eager and an offloaded step in either order each give the bits of the
    cache-cleared eager step, with one backward binding per layout."""
    inp, cut = _nope_offload_problem(lengths=True)
    rows = inp.idx_global
    layout = dict(
        q_layout=operand if operand.startswith("q_") else "dense",
        kv_layout=operand if operand.startswith("kv_") else "dense",
    )
    slot = 1 if operand.startswith("q_") else 2
    monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
    want = _nope_flat_step(inp, rows, cut, **layout)[0]
    cake_backend.BINDING_CACHE.clear()
    modes = [None, offload] if order == "eager_first" else [offload, None]
    layouts = set()
    for mode in modes:
        got, saved = _nope_flat_step(inp, rows, cut, offload=mode, **layout)
        layouts.add(cake_backend._geometry(saved[slot - 1]))
        for a, b in zip(got, want, strict=True):
            assert _same_bits(a, b)
    assert len(layouts) == 2
    keys = _nope_bwd_keys()
    assert len(keys) == 2 and {k[slot] for k in keys} == layouts


@pytest.mark.parametrize(
    "offloaded", [0, 1], ids=["first_offloaded", "second_offloaded"]
)
@pytest.mark.parametrize("lengths", [False, True], ids=["mask", "topk_length"])
@pytest.mark.parametrize("view", NOPE_ROW_VIEWS + ("q_slice",))
def test_nope_selective_offload_of_one_of_two_same_geometry_layers(
    monkeypatch, view, lengths, offloaded
):
    """Selective activation offload: two layers of one step call the flat NoPE entry with one geometry (the same
    strided rows, or the same strided query), one of them inside pinned ``save_on_cpu``; one backward over both
    gives each layer the bits of the cache-cleared eager step, whichever layer's backward plans first."""
    inp, cut = _nope_offload_problem(lengths)
    q_layout = "dense"
    rows = inp.idx_global
    if view == "q_slice":
        q_layout = view
    else:
        rows = _row_view(rows, view)
    monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
    want = _nope_flat_step(inp, rows, cut, q_layout=q_layout)[0]
    cake_backend.BINDING_CACHE.clear()
    layers = [
        [_operand_leaf(inp.q_latent, q_layout), _operand_leaf(inp.kv_latent, "dense")]
        for _ in range(2)
    ]
    outs = []
    for layer, (q, kv) in enumerate(layers):
        with _offload_region("pinned" if layer == offloaded else None):
            outs.append(
                cake_backend.cake_dsa_sparse_attention_det_nope(
                    q, kv, rows, topk_length=cut
                )
            )
    grads = torch.autograd.grad(
        outs, [t for pair in layers for t in pair], [inp.dout, inp.dout]
    )
    torch.cuda.synchronize()
    for layer, out in enumerate(outs):
        got = (out.detach(), *grads[2 * layer : 2 * layer + 2])
        for a, b in zip(got, want, strict=True):
            assert _same_bits(a, b)
    assert len(_nope_bwd_keys()) == 2


@pytest.mark.parametrize("offload", ["pinned", "contiguous_copy"])
@pytest.mark.parametrize("order", ["eager_first", "offload_first"])
def test_rope_backward_over_offloaded_strided_operands_gives_the_eager_bits(
    monkeypatch, order, offload
):
    """The rope autograd backward keys and plans from the same saved tensors: over column-slice rows and a query
    and key rows sliced from packed ``[T, 64, 576]`` / ``[S, 576]`` tensors, an eager and an offloaded step in
    either order each give the bits of the cache-cleared eager step."""
    _require_program(backward=True)
    inp = make_inputs([256], [1024], seed=SEED + 132, topk=256)
    rows = _row_view(inp.idx_global, "column_slice")

    def step(mode):
        q = torch.cat([inp.q_latent, inp.q_rope], -1).requires_grad_()
        kv = torch.cat([inp.kv_latent, inp.k_rope], -1).requires_grad_()
        parts = (
            q[..., :D_LATENT],
            q[..., D_LATENT:],
            kv[:, :D_LATENT],
            kv[:, D_LATENT:],
        )
        with _offload_region(mode):
            out = cake_backend.cake_dsa_sparse_attention_det(
                *parts, rows, topk_length=inp.topk_length
            )
        grads = torch.autograd.grad(out, parts, inp.dout)
        torch.cuda.synchronize()
        return (out.detach(), *grads)

    monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
    want = step(None)
    cake_backend.BINDING_CACHE.clear()
    for mode in [None, offload] if order == "eager_first" else [offload, None]:
        for a, b in zip(step(mode), want, strict=True):
            assert _same_bits(a, b)


def test_rope_varlen_stage_route_rejects_a_bad_length_cut_before_any_launch(
    monkeypatch,
):
    """On the stage route the rope varlen entry checks a caller ``topk_length`` before it allocates or launches
    anything -- a contiguous int32 ``[T]`` tensor on the rows' device: the index-preparation stage reads ``T``
    lengths through the pointer and its binding checks no shape, so a short cut would be read past its end.  A
    short cut, a long cut, a ``[T, 1]`` cut, int64 lengths, a strided cut and a host cut each raise
    ``ValueError`` and allocate and launch nothing, before and after a valid cut has run; the valid cut gives the
    bits of the torch twin's rows and lengths."""
    _require_program()
    if not cake_backend.nope_index_prep_available(torch.device("cuda")):
        pytest.skip("the NoPE record registers no index-preparation stage here")
    inp = make_inputs([96, 160], [128, 256], seed=SEED + 133, topk=64)
    local, cu_q, cu_k = inp.idx_local, inp.cu_seqlens_q, inp.cu_seqlens_k
    T = int(local.shape[0])
    assert cake_backend._rope_varlen_index_mode(local, cu_q, cu_k, T) == "index_prep"
    acts = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope)
    calls = []
    for name in ("_alloc", "_launch_index_prep", "cake_dsa_sparse_attention_det"):
        real = getattr(cake_backend, name)

        def record(*args, _name=name, _real=real, **kw):
            calls.append((_name, kw.get("length_in")))
            return _real(*args, **kw)

        monkeypatch.setattr(cake_backend, name, record)
    gen = torch.Generator(device="cuda").manual_seed(SEED + 134)
    cut = torch.randint(1, 65, (T,), device="cuda", generator=gen, dtype=torch.int32)
    bad = {
        "[T - 1]": cut[:-1].clone(),
        "[T + 1]": torch.cat([cut, cut[:1]]),
        "[T, 1]": cut[:, None].clone(),
        "int64": cut.long(),
        "strided": torch.stack([cut, cut], 1)[:, 0],
        "host": cut.cpu(),
    }
    varlen = cake_backend.cake_dsa_sparse_attention_det_varlen
    for warm in (False, True):
        if warm:
            out = varlen(*acts, local, cu_q, cu_k, causal=True, topk_length=cut)
            preps = [c for c in calls if c[0] == "_launch_index_prep"]
            assert len(preps) == 1 and preps[0][1] is cut
            rows, lengths = cake_backend.offset_gather_kv_indices(
                local,
                cu_q,
                cu_k,
                causal=True,
                return_topk_length=True,
                compact=True,
                topk_length=cut,
            )
            want = cake_backend.cake_dsa_sparse_attention_det(
                *acts, rows, topk_length=lengths
            )
            assert _same_bits(out, want)
            del calls[:]
        for name, length in bad.items():
            with pytest.raises(
                ValueError, match=r"topk_length must be a contiguous int32 \[T\] tensor"
            ):
                varlen(*acts, local, cu_q, cu_k, causal=True, topk_length=length)
            assert calls == [], name


# ---------------------------------------------------------------------------
# The trainable per-head sink of the NoPE form: the sink build of the forward (its scanner-warp build on sm_107a)
# and the sink-gradient stage, the kernels of the non-deterministic package; the backward keeps its bits.
# ---------------------------------------------------------------------------

NOPE_PROGRAM = cake_jit.NOPE_PROGRAM
NOPE_SINK_FORWARD_STAGE = cake_jit.NOPE_SINK_FORWARD_STAGE
NOPE_DSINK_STAGE = cake_jit.NOPE_DSINK_STAGE
NOPE_SCAN_SINK_STAGE = cake_jit.SCAN_STAGES[NOPE_SINK_FORWARD_STAGE]
SINK_ARCHES = ("sm_100a", "sm_103a", "sm_107a")
SINK_FORWARD_ARCHES = ("sm_100a", "sm_103a")
SINK_SCAN_ARCHES = ("sm_107a",)
SINK_SCALE = nope_ref.SINK_SCALE
SINK_SEED = SEED + 7500


def _require_nope_sink_program():
    """The registered NoPE program with its backward and, on this device's architecture, the build that serves the
    sink forward there (``cake_jit.stage_for``) and the sink-gradient stage."""
    _require_program(backward=True, program=NOPE_PROGRAM)
    arch = cake_backend.arch_for(torch.device("cuda"))
    served = cake_jit.stage_for(NOPE_SINK_FORWARD_STAGE, arch, NOPE_PROGRAM)
    for stage in (served, NOPE_DSINK_STAGE):
        if stage not in cake_jit.record(
            NOPE_PROGRAM
        ) or arch not in cake_jit.stage_arches(stage, NOPE_PROGRAM):
            pytest.skip(f"no {stage} build for {arch}")


def _sink_host_inputs(T=8, S=16, K=5):
    q = torch.zeros(T, NUM_HEADS, D_LATENT, dtype=torch.bfloat16)
    kv = torch.zeros(S, D_LATENT, dtype=torch.bfloat16)
    idx = torch.zeros(T, K, dtype=torch.int32)
    return q, kv, idx


def test_nope_sink_stages_are_registered_for_every_architecture_of_the_record():
    """The NoPE record registers the trainable-sink stages last in its launch order and serves a sink on each of its
    architectures: the forward's sink build for ``sm_100a`` / ``sm_103a``, its scanner-warp build for ``sm_107a``
    (``SCAN_STAGES``), and the sink-gradient stage for all three.  They are the kernels of the non-deterministic
    package (the same library stems and launch geometry under this package's prefix): the forward has no atomics,
    and the sink gradient sums its chunk partials in a fixed order."""
    record = cake_jit.record(NOPE_PROGRAM)
    stages = cake_jit.registered_stages(NOPE_PROGRAM)
    sink_stages = cake_jit.NOPE_SINK_STAGES + (NOPE_SCAN_SINK_STAGE,)
    assert cake_jit.NOPE_SINK_STAGES == ("nope_fwd_sink", "nope_bwd_dsink")
    assert cake_jit.SCAN_STAGES == {
        "fwd": "fwd_scan",
        "nope_fwd": "nope_fwd_scan",
        "nope_fwd_sink": "nope_fwd_scan_sink",
    }
    assert stages[-3:] == sink_stages
    assert tuple(record["stages"][-3:]) == sink_stages
    assert tuple(record["arches"]) == SINK_ARCHES
    arches = {
        NOPE_SINK_FORWARD_STAGE: SINK_FORWARD_ARCHES,
        NOPE_SCAN_SINK_STAGE: SINK_SCAN_ARCHES,
        NOPE_DSINK_STAGE: SINK_ARCHES,
    }
    nondet = nondet_jit.record(nondet_jit.NOPE_PROGRAM)
    prefix = f"{NOPE_PROGRAM}_"
    for stage in sink_stages:
        assert cake_jit.stage_arches(stage, NOPE_PROGRAM) == arches[stage]
        assert record[stage]["ffi_entry"] == "run"
        assert record[stage]["library"].startswith(prefix)
        stem = record[stage]["library"][len(prefix) :]
        assert nondet[stage]["library"] == f"{nondet_jit.NOPE_PROGRAM}_{stem}", stage
        assert record[stage]["launch"] == nondet[stage]["launch"], stage
    for arch in SINK_ARCHES:
        served = (
            NOPE_SCAN_SINK_STAGE
            if arch in SINK_SCAN_ARCHES
            else NOPE_SINK_FORWARD_STAGE
        )
        assert cake_jit.stage_for(NOPE_SINK_FORWARD_STAGE, arch, NOPE_PROGRAM) == served
        assert cake_jit.library_name(NOPE_SINK_FORWARD_STAGE, arch, NOPE_PROGRAM) == (
            f"{record[served]['library']}_{arch}"
        )
        assert cake_jit.library_name(NOPE_DSINK_STAGE, arch, NOPE_PROGRAM) == (
            f"{record[NOPE_DSINK_STAGE]['library']}_{arch}"
        )
    others = {record[s]["library"] for s in stages if s not in sink_stages}
    assert len({record[s]["library"] for s in sink_stages}) == 3
    assert not {record[s]["library"] for s in sink_stages} & others
    dsink = record[NOPE_DSINK_STAGE]["launch"]
    assert dsink["block"] == [256, 1, 1] and dsink["cluster"] == [1, 1, 1]
    assert dsink["cooperative"] is False and dsink["use_pdl"] is False
    # the generated launchers: the sink builds take the forward's list with ``sink`` after ``lse``, the sink
    # gradient its own list; its grid is at least one and at most one CTA per 64-token chunk
    args = cake_launch.STAGE_ARGS
    fwd = list(args["nope_fwd"])
    assert list(args[NOPE_SINK_FORWARD_STAGE]) == fwd[:5] + ["sink"] + fwd[5:]
    assert list(args[NOPE_SCAN_SINK_STAGE]) == list(args[NOPE_SINK_FORWARD_STAGE])
    assert list(args[NOPE_DSINK_STAGE]) == [
        "lse", "delta", "sink", "dsink", "partials", "counter", "num_tokens",
        "grid_x", "grid_y", "grid_z",
    ]  # fmt: skip
    # (this package's grid rules take the destination rows of the accumulator last)
    for T in (0, 1, 64, 65, 130, 16384):
        x, y, z = cake_launch.GRID[NOPE_DSINK_STAGE](T, 4096, 640, 4096)
        assert (y, z) == (1, 1) and 1 <= x <= max(1, sink_h.sink_partial_rows(T)), (
            T,
            x,
        )
        for stage in (NOPE_SINK_FORWARD_STAGE, NOPE_SCAN_SINK_STAGE):
            assert cake_launch.GRID[stage](T, 4096, 640, 4096) == (
                cake_launch.GRID["nope_fwd"](T, 4096, 640, 4096)
            )


def test_nope_sink_needs_the_sink_stages_of_the_architecture(monkeypatch):
    """A call with a sink plans only where the record ships its stages: the build that serves the sink forward on the
    architecture (the scanner-warp sink build on ``sm_107a``) and, for a backward, the sink-gradient stage.  A record
    without one of them refuses the calls that need it (``NotImplementedError`` naming the architecture or the
    stage)."""
    for arch in SINK_ARCHES:
        for backward in (False, True):
            cake_backend._require_nope_sink_stages(arch, backward=backward)
    registered = cake_jit.record(NOPE_PROGRAM)
    record = dict(registered)
    del record[NOPE_SCAN_SINK_STAGE]
    monkeypatch.setitem(cake_jit.MODULES, NOPE_PROGRAM, record)
    for arch in SINK_FORWARD_ARCHES:
        cake_backend._require_nope_sink_stages(arch, backward=True)
    for backward in (False, True):
        with pytest.raises(NotImplementedError, match="sm_107a"):
            cake_backend._require_nope_sink_stages("sm_107a", backward=backward)
    record = dict(registered)
    del record[NOPE_DSINK_STAGE]
    monkeypatch.setitem(cake_jit.MODULES, NOPE_PROGRAM, record)
    for arch in SINK_ARCHES:
        cake_backend._require_nope_sink_stages(arch, backward=False)
        with pytest.raises(NotImplementedError, match=NOPE_DSINK_STAGE):
            cake_backend._require_nope_sink_stages(arch, backward=True)


def test_nope_sink_check_reads_metadata_only():
    """The sink is a contiguous FP32 ``[64]`` tensor; its values are not read (no device synchronization)."""
    check = cake_backend._check_sink
    check(torch.zeros(NUM_HEADS))
    check(torch.full((NUM_HEADS,), -math.inf))
    check(torch.full((NUM_HEADS,), math.nan))
    check(torch.zeros(2, NUM_HEADS)[1])
    with pytest.raises(TypeError, match="sink"):
        check([0.0] * NUM_HEADS)
    for bad in (
        torch.zeros(NUM_HEADS, dtype=torch.float64),
        torch.zeros(NUM_HEADS, dtype=torch.bfloat16),
        torch.zeros(NUM_HEADS // 2),
        torch.zeros(1, NUM_HEADS),
    ):
        with pytest.raises(ValueError, match=r"float32 \[64\]"):
            check(bad)
    with pytest.raises(ValueError, match="contiguous"):
        check(torch.zeros(2 * NUM_HEADS)[::2])


@pytest.mark.parametrize("T", [1, 64, 65, 300])
def test_workspace_layout_nope_sink_regions(T):
    """A backward with a sink adds the sink-gradient scratch to the layout of the same binding without one, and
    changes no other region's size: ``dsink_partial`` (one FP32 partial per 64-token chunk and head) and
    ``dsink_ticket`` (the 4-byte completion counter).  A forward binding has no backward scratch with or without a
    sink."""
    S, topk = 1000, 96
    rows = cake_backend.nope_dsink_partial_rows(T)
    assert cake_backend.NOPE_DSINK_CHUNK_TOKENS == 64
    assert rows == sink_h.sink_partial_rows(T)
    layout = cake_backend.workspace_layout_nope
    for kw in ({}, {"key_passes": 3}, {"per_call": True}, {"region": False}):
        plain = layout(T, S, topk, backward=True, **kw)
        sink = layout(T, S, topk, backward=True, sink=True, **kw)
        assert set(sink) - set(plain) == {"dsink_partial", "dsink_ticket"}
        assert all(sink[k][1] == plain[k][1] for k in plain if k != "total")
        assert sink["dsink_partial"][1] == rows * NUM_HEADS * 4
        assert sink["dsink_ticket"][1] == 4
        regions = [k for k in sink if k != "total"]
        offsets = [sink[k][0] for k in regions]
        assert offsets == sorted(offsets)
        assert all(o % WORKSPACE_ALIGN == 0 for o in offsets)
        assert sink["total"] - plain["total"] == rows * NUM_HEADS * 4 + WORKSPACE_ALIGN
    assert layout(T, S, topk, backward=False, sink=True) == layout(
        T, S, topk, backward=False
    )


def test_nope_binding_keys_end_with_the_sink_geometry():
    """The forward and backward keys of a call with a sink are those of the call without one with the sink's
    geometry in place of the trailing ``None`` (its values are not part of them)."""
    q, kv, idx = _sink_host_inputs()
    scale = cake_backend.NOPE_SOFTMAX_SCALE
    sink = torch.zeros(NUM_HEADS)
    geometry = cake_backend._geometry(sink)
    fwd = cake_backend.forward_binding_key_nope
    base = fwd(q, kv, idx, None, scale)
    keyed = fwd(q, kv, idx, None, scale, False, sink)
    assert base[-1] is None and geometry is not None
    assert keyed[:-1] == base[:-1] and keyed[-1] == geometry
    assert keyed == fwd(
        q, kv, idx, None, scale, False, torch.full((NUM_HEADS,), -math.inf)
    )
    out = torch.zeros(8, NUM_HEADS, D_LATENT, dtype=torch.bfloat16)
    lse = torch.zeros(8, NUM_HEADS)
    bwd = cake_backend.backward_binding_key_nope
    plain = bwd(q, kv, idx, out, out, lse, out, None, scale)
    with_sink = bwd(q, kv, idx, out, out, lse, out, None, scale, sink=sink)
    assert plain[-1] is None and with_sink[-1] == geometry
    assert with_sink[:-1] == plain[:-1]


def test_nope_sink_calls_without_query_rows_neither_bind_nor_launch(monkeypatch):
    """Without query rows a call with a sink returns empty outputs, the eager backward ``(dq, dkv, dsink)`` with a
    zero ``dsink`` (nothing accumulated into ``dkv_acc``), and the autograd entry a zero gradient for the sink (its
    thirteenth input, the eighth saved tensor); the sink's metadata is still checked."""

    def refuse(*args, **kwargs):
        raise AssertionError("a call without query rows must neither bind nor launch")

    monkeypatch.setattr(cake_backend, "record_for", refuse)
    monkeypatch.setattr(cake_backend, "_binding", refuse)
    monkeypatch.setattr(cake_jit, "load_cake_dsa_train_module", refuse)
    q, kv, idx = _sink_host_inputs(T=0)
    sink = torch.randn(NUM_HEADS)
    out, lse, o_lo = cake_backend.forward_nope(q, kv, idx, sink=sink)
    assert tuple(out.shape) == (0, NUM_HEADS, D_LATENT) and tuple(lse.shape) == (
        0,
        NUM_HEADS,
    )
    dout = torch.zeros(0, NUM_HEADS, D_LATENT, dtype=torch.bfloat16)
    dq, dkv, dsink = cake_backend.backward_nope(
        q, kv, idx, out, o_lo, lse, dout, sink=sink
    )
    assert tuple(dq.shape) == (0, NUM_HEADS, D_LATENT) and torch.all(dkv == 0)
    assert dsink.dtype == torch.float32 and torch.equal(dsink, torch.zeros(NUM_HEADS))
    acc = torch.ones(16, D_LATENT)
    dq, none, dsink = cake_backend.backward_nope(
        q, kv, idx, out, o_lo, lse, dout, dkv_acc=acc, sink=sink
    )
    assert none is None and torch.all(acc == 1) and torch.all(dsink == 0)
    assert len(cake_backend.backward_nope(q, kv, idx, out, o_lo, lse, dout)) == 2
    with pytest.raises(ValueError, match="float32"):
        cake_backend.forward_nope(q, kv, idx, sink=sink.double())
    with pytest.raises(ValueError, match="float32"):
        cake_backend.backward_nope(q, kv, idx, out, o_lo, lse, dout, sink=sink[:32])
    leaf = sink.clone().requires_grad_()
    q_leaf = q.clone().requires_grad_()
    out = cake_backend.cake_dsa_sparse_attention_det_nope(q_leaf, kv, idx, sink=leaf)
    assert len(out.grad_fn.saved_tensors) == 8
    (grad,) = torch.autograd.grad(out, (leaf,), torch.zeros_like(out))
    assert grad.dtype == torch.float32 and torch.equal(grad, torch.zeros(NUM_HEADS))


# --- with a sink on the device (the delivered kernels) ---


def _sink_flat_calls(inp, *, sink, key_passes, dst_map, acc_rows, gen) -> dict:
    """The flat calls of one draw with ``sink`` (``None``: the same calls without one), by label: the autograd entry
    (``dq`` and, with a sink, ``dsink`` from one ``autograd.grad``; the FP32 accumulator through ``dst_map``, judged
    by its increment over random contents, columns past 512 untouched) and the eager pair ``forward_nope`` /
    ``backward_nope`` (``o_lo``, and the accumulator over zeros)."""
    acc = torch.randn(acc_rows, D_LATENT + 8, device="cuda", generator=gen)
    before = acc.clone()
    q_leaf = inp.q.detach().clone().requires_grad_()
    wrt = [q_leaf]
    sink_leaf = None
    if sink is not None:
        sink_leaf = sink.detach().clone().requires_grad_()
        wrt.append(sink_leaf)
    out, lse = cake_backend.cake_dsa_sparse_attention_det_nope(
        q_leaf,
        inp.kv,
        inp.indices,
        softmax_scale=SINK_SCALE,
        return_lse=True,
        key_passes=key_passes,
        dkv_acc=acc,
        dkv_dst_map=dst_map,
        sink=sink_leaf,
    )
    grads = torch.autograd.grad(out, wrt, inp.dout)
    autograd = dict(
        out=out.detach(),
        lse=lse,
        dq=grads[0],
        dkv_acc=nv.Acc(before=before, after=acc, dst_map=dst_map),
    )
    o, l, o_lo = cake_backend.forward_nope(
        inp.q, inp.kv, inp.indices, softmax_scale=SINK_SCALE, sink=sink
    )
    acc_e = torch.zeros(acc_rows, D_LATENT, device="cuda")
    got = cake_backend.backward_nope(
        inp.q,
        inp.kv,
        inp.indices,
        o,
        o_lo,
        l,
        inp.dout,
        softmax_scale=SINK_SCALE,
        key_passes=key_passes,
        dkv_acc=acc_e,
        dkv_dst_map=dst_map,
        sink=sink,
    )
    torch.cuda.synchronize()
    assert got[1] is None and len(got) == (2 if sink is None else 3)
    eager = dict(
        out=o,
        lse=l,
        o_lo=o_lo,
        dq=got[0],
        dkv_acc=nv.Acc(before=torch.zeros_like(acc_e), after=acc_e, dst_map=dst_map),
    )
    if sink is not None:
        autograd["dsink"], eager["dsink"] = grads[1], got[2]
    return {"autograd": autograd, "eager": eager}


def _judged_with_and_without_sink(inp, calls, forms, record_property, case, j):
    """Judge the calls with the sink and without it (``calls(sink)`` -> label -> outputs), record and print each
    form's ``out`` ratios and hold the acceptance bounds of the sink (``sink_h.assert_sink_bounds``)."""
    judged = [
        nv.judged(
            sink_h.sink_problem(inp, sink=sink is not None), calls(sink), prefix=prefix
        )
        for prefix, sink in (("sink ", inp.sink), ("no sink ", None))
    ]
    found, oracle, naive = nv.merge(*judged)
    many_keys = (inp.indices >= 0).sum(1) > sink_h.SINK_MANY_KEYS
    ratios = {f: sink_h.sink_out_ratios(found, oracle, f, many_keys) for f in forms}
    for form, r in ratios.items():
        record_property("sink_out_ratios", dict(case=case, draw=j, form=form, **r))
        print(
            f"det sink out {case} draw {j} {form}: e {r['e']:.4f} raw {r['raw']:.4f} "
            f"floor {r['floor']:.4f} rows over {sink_h.SINK_MANY_KEYS} valid slots {r['many_keys']:.4f}"
        )
    sink_h.assert_sink_bounds(found, oracle, ratios)
    return found, oracle, naive


@pytest.mark.parametrize("case", sorted(sink_h.SINK_CASES))
def test_nope_sink_meets_the_naive_tier_and_the_acceptance_bounds(
    case, record_property
):
    """Per draw, the rows of the sink's model (window slots, then compressed slots; one-token documents, holes in the
    middle of the rows, one row without a valid slot), the sink vector of the acceptance (ordinary heads, a ``-inf``,
    a dominant and a negligible head), the scale ``512 ** -0.5`` and an accumulator whose destination rows each
    receive two key rows: the flat autograd entry and the eager pair, with the sink and without it.  Every output is
    judged against the FP64 oracle beside the BF16 naive tier, the contract holds, and the acceptance bounds of the
    non-deterministic package hold (``sink_h.assert_sink_bounds``)."""
    _require_nope_sink_program()
    T, width, make_kw, key_passes = sink_h.SINK_CASES[case]

    def draw(s, j):
        inp = nope_ref.make_sink_inputs(T, width, seed=s, **make_kw)
        S = inp.total_k
        dst_map = (torch.arange(S, device="cuda", dtype=torch.int32) // 2).contiguous()
        gen = torch.Generator(device="cuda").manual_seed(s + 3)

        def calls(sink):
            return _sink_flat_calls(
                inp,
                sink=sink,
                key_passes=key_passes,
                dst_map=dst_map,
                acc_rows=(S + 1) // 2 + 5,
                gen=gen,
            )

        return _judged_with_and_without_sink(
            inp, calls, ("autograd", "eager"), record_property, case, j
        )

    nv.judge_draws(
        record_property,
        draw,
        seed=SINK_SEED + 17 * sorted(sink_h.SINK_CASES).index(case),
    )


def _sink_varlen_calls(inp, *, sink, dst_map, acc_rows, gen) -> dict:
    """The packed calls of one draw with ``sink``: the varlen autograd entry and the step pair the packed step
    entries run (``forward_nope_varlen``, then ``backward_nope`` over the rows and lengths it read with the
    documents' segment count)."""
    acc = torch.randn(acc_rows, D_LATENT + 8, device="cuda", generator=gen)
    before = acc.clone()
    q_leaf = inp.q.detach().clone().requires_grad_()
    wrt = [q_leaf]
    sink_leaf = None
    if sink is not None:
        sink_leaf = sink.detach().clone().requires_grad_()
        wrt.append(sink_leaf)
    packed = (inp.local, inp.cu_seqlens_q, inp.cu_seqlens_k)
    out, lse = cake_backend.cake_dsa_sparse_attention_det_nope_varlen(
        q_leaf,
        inp.kv,
        *packed,
        softmax_scale=SINK_SCALE,
        return_lse=True,
        dkv_acc=acc,
        dkv_dst_map=dst_map,
        sink=sink_leaf,
    )
    grads = torch.autograd.grad(out, wrt, inp.dout)
    autograd = dict(
        out=out.detach(),
        lse=lse,
        dq=grads[0],
        dkv_acc=nv.Acc(before=before, after=acc, dst_map=dst_map),
    )
    o, l, o_lo, rows, lengths = cake_backend.forward_nope_varlen(
        inp.q, inp.kv, *packed, softmax_scale=SINK_SCALE, sink=sink
    )
    acc_e = torch.zeros(acc_rows, D_LATENT, device="cuda")
    got = cake_backend.backward_nope(
        inp.q,
        inp.kv,
        rows,
        o,
        o_lo,
        l,
        inp.dout,
        topk_length=lengths,
        softmax_scale=SINK_SCALE,
        dkv_acc=acc_e,
        dkv_dst_map=dst_map,
        num_segments=inp.num_segments,
        sink=sink,
    )
    torch.cuda.synchronize()
    assert got[1] is None and len(got) == (2 if sink is None else 3)
    step = dict(
        out=o,
        lse=l,
        o_lo=o_lo,
        dq=got[0],
        dkv_acc=nv.Acc(before=torch.zeros_like(acc_e), after=acc_e, dst_map=dst_map),
    )
    if sink is not None:
        autograd["dsink"], step["dsink"] = grads[1], got[2]
    return {"autograd": autograd, "step": step}


def _force_varlen_route(mp, route: str) -> None:
    """Make the packed entries take ``route`` (``mask``: the slot limit above every table; ``index_prep``: the limit
    at 0; ``kernel``: the route function replaced); skips where the program lacks the route's stage or operands."""
    if route in ("mask", "kernel") and not cake_backend.nope_fwd_converts_indices():
        pytest.skip(
            f"the registered NoPE forward program has no conversion operands (route {route})"
        )
    if route == "index_prep":
        if not cake_backend.nope_index_prep_available(torch.device("cuda")):
            pytest.skip("the NoPE record registers no index-preparation stage here")
        mp.setattr(cake_backend, "NOPE_CONVERT_SLOT_LIMIT", 0)
    elif route == "mask":
        mp.setattr(cake_backend, "NOPE_CONVERT_SLOT_LIMIT", 1 << 40)
    else:
        mp.setattr(
            cake_backend,
            "varlen_index_mode",
            lambda rows, *, caller_lengths=False: "kernel",
        )


@pytest.mark.parametrize("route", sink_h.SINK_VARLEN_ROUTES)
@pytest.mark.parametrize("case", sorted(sink_h.SINK_VARLEN_CASES))
def test_nope_sink_varlen_meets_the_naive_tier_and_the_acceptance_bounds(
    case, route, record_property
):
    """The packed entries with a sink on each route of the packed rows (``mask``, ``index_prep``, ``kernel``): the
    documents of the sink's model packed with a zero-length query segment (``sink_h.make_sink_varlen_inputs``), the
    varlen autograd entry and the step pair, with the sink and without it, judged against the FP64 oracle of the
    global rows beside the BF16 naive tier, with the contract and the acceptance bounds of the flat entries."""
    _require_nope_sink_program()
    T, width = sink_h.SINK_VARLEN_CASES[case]
    routes = sink_h.SINK_VARLEN_ROUTES
    index = sorted(sink_h.SINK_VARLEN_CASES).index(case) * len(routes) + routes.index(
        route
    )

    def draw(s, j):
        inp = sink_h.make_sink_varlen_inputs(T, width, seed=s)
        S = inp.total_k
        dst_map = (torch.arange(S, device="cuda", dtype=torch.int32) // 2).contiguous()
        gen = torch.Generator(device="cuda").manual_seed(s + 3)
        runs = {}
        with pytest.MonkeyPatch.context() as mp:
            _force_varlen_route(mp, route)
            assert cake_backend.varlen_index_mode(inp.local) == route
            for sink in (inp.sink, None):
                runs[sink is not None] = _sink_varlen_calls(
                    inp, sink=sink, dst_map=dst_map, acc_rows=(S + 1) // 2 + 5, gen=gen
                )
        return _judged_with_and_without_sink(
            inp,
            lambda sink: runs[sink is not None],
            ("autograd", "step"),
            record_property,
            f"{case} {route}",
            j,
        )

    nv.judge_draws(record_property, draw, seed=SINK_SEED + 500 + 17 * index)


@pytest.mark.parametrize("route", sink_h.SINK_VARLEN_ROUTES)
def test_nope_sink_varlen_repeats_bit_for_bit(route):
    """The packed entries with a sink repeat bit for bit on each route of the packed rows: the varlen autograd entry
    and the step pair (``_sink_varlen_calls``) on the same draw, called again with the same accumulator contents,
    give the same ``out``, ``lse``, ``o_lo``, ``dq``, accumulator and ``dsink`` bits."""
    _require_nope_sink_program()
    T, width = sink_h.SINK_VARLEN_CASES["w640_t1024"]
    inp = sink_h.make_sink_varlen_inputs(T, width, seed=SINK_SEED + 650)
    S = inp.total_k
    dst_map = (torch.arange(S, device="cuda", dtype=torch.int32) // 2).contiguous()

    def flat(calls):
        got = []
        for form in ("autograd", "step"):
            for name, value in sorted(calls[form].items()):
                got.append((form, name, value.after if name == "dkv_acc" else value))
        return got

    with pytest.MonkeyPatch.context() as mp:
        _force_varlen_route(mp, route)
        assert cake_backend.varlen_index_mode(inp.local) == route
        runs = []
        for _ in range(REPEATS):
            gen = torch.Generator(device="cuda").manual_seed(SINK_SEED + 651)
            runs.append(
                flat(
                    _sink_varlen_calls(
                        inp,
                        sink=inp.sink,
                        dst_map=dst_map,
                        acc_rows=(S + 1) // 2 + 5,
                        gen=gen,
                    )
                )
            )
    first = runs[0]
    want = {"out", "lse", "o_lo", "dq", "dkv_acc", "dsink"}
    assert {name for _, name, _ in first} >= want
    named = {(form, name): value for form, name, value in first}
    assert float(named["step", "dsink"].abs().sum()) > 0
    for again in runs[1:]:
        for (form, name, a), (_, _, b) in zip(again, first, strict=True):
            assert _same_bits(a, b), (route, form, name)


def test_nope_sink_rows_without_a_valid_slot_give_exact_zeros():
    """A call whose every row has no valid slot (``-1`` slots, then slots past ``S``): ``out``, ``o_lo`` and ``dq``
    exactly 0, ``lse`` exactly the sink on every row, no contribution to the accumulator (its bits unchanged) or to
    the fresh ``dkv``, and ``dsink`` exactly 0 -- through the autograd entry and the eager pair."""
    _require_nope_sink_program()
    T, S, width = 192, 512, 640
    sink = nope_ref.sink_vector(torch.Generator().manual_seed(SINK_SEED + 9))
    gen = torch.Generator(device="cuda").manual_seed(SINK_SEED + 9)
    q = torch.randn(T, NUM_HEADS, D_LATENT, device="cuda", generator=gen).to(
        torch.bfloat16
    )
    kv = torch.randn(S, D_LATENT, device="cuda", generator=gen).to(torch.bfloat16)
    dout = torch.randn(T, NUM_HEADS, D_LATENT, device="cuda", generator=gen).to(
        torch.bfloat16
    )
    zero_rows = torch.zeros(T, NUM_HEADS, D_LATENT, dtype=torch.bfloat16, device="cuda")
    for fill in (-1, S):
        idx = torch.full((T, width), fill, dtype=torch.int32, device="cuda")
        q_leaf = q.detach().clone().requires_grad_()
        sink_leaf = sink.detach().clone().requires_grad_()
        acc = torch.randn(S, D_LATENT + 8, device="cuda")
        before = acc.clone()
        out, lse = cake_backend.cake_dsa_sparse_attention_det_nope(
            q_leaf,
            kv,
            idx,
            softmax_scale=SINK_SCALE,
            return_lse=True,
            dkv_acc=acc,
            sink=sink_leaf,
        )
        dq, dsink = torch.autograd.grad(out, (q_leaf, sink_leaf), dout)
        o, l, o_lo = cake_backend.forward_nope(
            q, kv, idx, softmax_scale=SINK_SCALE, sink=sink
        )
        dq_e, dkv_e, dsink_e = cake_backend.backward_nope(
            q, kv, idx, o, o_lo, l, dout, softmax_scale=SINK_SCALE, sink=sink
        )
        torch.cuda.synchronize()
        for got in (out, dq, o, o_lo, dq_e):
            assert torch.equal(got, zero_rows), fill
        for got in (lse, l):
            assert torch.equal(got, sink.expand(T, NUM_HEADS)), fill
        assert _same_bits(acc, before), fill
        assert torch.equal(dkv_e, torch.zeros(S, D_LATENT, device="cuda")), fill
        for got in (dsink, dsink_e):
            assert torch.equal(got, torch.zeros(NUM_HEADS, device="cuda")), fill


def _sink_acc_rows(inp) -> int:
    """Destination rows of the accumulator through the map ``arange(S) // 2``."""
    return (inp.total_k + 1) // 2


def _sink_eager(inp, dst_map, **kw):
    """One eager step with the sink: ``[out, lse, dq, the accumulator through dst_map, dsink, fresh dkv]`` -- two
    forwards, since a backward with ``o_lo_scratch`` spends its ``o_lo``."""
    o, l, o_lo = cake_backend.forward_nope(
        inp.q, inp.kv, inp.indices, softmax_scale=SINK_SCALE, sink=inp.sink
    )
    acc = torch.zeros(_sink_acc_rows(inp), D_LATENT, device="cuda")
    dq, none, dsink = cake_backend.backward_nope(
        inp.q, inp.kv, inp.indices, o, o_lo, l, inp.dout, softmax_scale=SINK_SCALE,
        dkv_acc=acc, dkv_dst_map=dst_map, sink=inp.sink, **kw,
    )  # fmt: skip
    assert none is None
    o2, l2, o_lo2 = cake_backend.forward_nope(
        inp.q, inp.kv, inp.indices, softmax_scale=SINK_SCALE, sink=inp.sink
    )
    assert _same_bits(o2, o) and _same_bits(l2, l)
    dq_f, dkv, dsink_f = cake_backend.backward_nope(
        inp.q, inp.kv, inp.indices, o2, o_lo2, l2, inp.dout, softmax_scale=SINK_SCALE,
        sink=inp.sink, **kw,
    )  # fmt: skip
    assert _same_bits(dq_f, dq) and _same_bits(dsink_f, dsink)
    return [o, l, dq, acc, dsink, dkv]


def _sink_autograd(inp, dst_map, **kw):
    """One autograd step with the sink: ``[out, lse, dq, the accumulator through dst_map, dsink]``."""
    acc = torch.zeros(_sink_acc_rows(inp), D_LATENT, device="cuda")
    q_leaf = inp.q.detach().clone().requires_grad_()
    sink_leaf = inp.sink.detach().clone().requires_grad_()
    out, lse = cake_backend.cake_dsa_sparse_attention_det_nope(
        q_leaf, inp.kv, inp.indices, softmax_scale=SINK_SCALE, return_lse=True,
        dkv_acc=acc, dkv_dst_map=dst_map, sink=sink_leaf, **kw,
    )  # fmt: skip
    dq, dsink = torch.autograd.grad(out, (q_leaf, sink_leaf), inp.dout)
    return [out.detach(), lse, dq, acc, dsink]


def test_nope_sink_repeats_bit_for_bit_on_every_path():
    """Every output of a call with a sink repeats bit for bit: the eager pair (one key pass and the policy's count
    give the same bits; with four key passes every output but dQ keeps those bits, and dQ, summed through the FP32
    partial between passes, repeats bit for bit for that count), the autograd entry, a second backward through a
    retained graph, an activation-checkpointed step, a step under ``torch.use_deterministic_algorithms(True)`` (no
    alert), and a prepared runner eagerly and replayed from a CUDA graph (the eager pair's bits).  The sink-gradient
    stage runs right after the delta stage, once."""
    _require_nope_sink_program()
    inp = nope_ref.make_sink_inputs(1024, 640, seed=SINK_SEED + 600)
    S = inp.total_k
    dst_map = (torch.arange(S, device="cuda", dtype=torch.int32) // 2).contiguous()
    first = _sink_eager(inp, dst_map)
    assert float(first[4].abs().sum()) > 0
    for kw in ({}, {}, {"key_passes": 1}, {"o_lo_scratch": True}):
        for a, b in zip(_sink_eager(inp, dst_map, **kw), first, strict=True):
            assert _same_bits(a, b), kw
    # four key passes: dQ (index 2) follows the plan; the other outputs keep the bits of one pass
    four = _sink_eager(inp, dst_map, key_passes=4)
    again = _sink_eager(inp, dst_map, key_passes=4)
    for i, (a, b) in enumerate(zip(again, four, strict=True)):
        assert _same_bits(a, b), i
    for i, (a, b) in enumerate(zip(four, first, strict=True)):
        assert i == 2 or _same_bits(a, b), i
    plain = _sink_autograd(inp, dst_map)
    for _ in range(REPEATS - 1):
        for a, b in zip(_sink_autograd(inp, dst_map), plain, strict=True):
            assert _same_bits(a, b)
    four_autograd = _sink_autograd(inp, dst_map, key_passes=4)
    again = _sink_autograd(inp, dst_map, key_passes=4)
    for i, (a, b) in enumerate(zip(again, four_autograd, strict=True)):
        assert _same_bits(a, b), i
    for i, (a, b) in enumerate(zip(four_autograd, plain, strict=True)):
        assert i == 2 or _same_bits(a, b), i
    assert _same_bits(four_autograd[2], four[2])
    # a retained graph: the second backward replays the forward with the saved sink
    q_leaf = inp.q.detach().clone().requires_grad_()
    sink_leaf = inp.sink.detach().clone().requires_grad_()
    acc = torch.zeros(_sink_acc_rows(inp), D_LATENT, device="cuda")
    out = cake_backend.cake_dsa_sparse_attention_det_nope(
        q_leaf, inp.kv, inp.indices, softmax_scale=SINK_SCALE, dkv_acc=acc,
        dkv_dst_map=dst_map, sink=sink_leaf,
    )  # fmt: skip
    saved = out.grad_fn.saved_tensors
    assert len(saved) == 8 and saved[7].data_ptr() == sink_leaf.data_ptr()
    del saved
    once = torch.autograd.grad(out, (q_leaf, sink_leaf), inp.dout, retain_graph=True)
    once_acc = acc.clone()
    acc.zero_()
    twice = torch.autograd.grad(out, (q_leaf, sink_leaf), inp.dout)
    assert _same_bits(once[0], plain[2]) and _same_bits(once[1], plain[4])
    assert _same_bits(twice[0], once[0]) and _same_bits(twice[1], once[1])
    assert _same_bits(acc, once_acc) and _same_bits(once_acc, plain[3])
    # activation checkpointing
    q_leaf = inp.q.detach().clone().requires_grad_()
    sink_leaf = inp.sink.detach().clone().requires_grad_()
    acc = torch.zeros(_sink_acc_rows(inp), D_LATENT, device="cuda")
    out = checkpoint(
        lambda a, b: cake_backend.cake_dsa_sparse_attention_det_nope(
            a, inp.kv, inp.indices, softmax_scale=SINK_SCALE, dkv_acc=acc,
            dkv_dst_map=dst_map, sink=b,
        ),
        q_leaf,
        sink_leaf,
        use_reentrant=False,
    )  # fmt: skip
    dq, dsink = torch.autograd.grad(out, (q_leaf, sink_leaf), inp.dout)
    for a, b in zip(
        [out.detach(), dq, acc, dsink],
        [plain[0], plain[2], plain[3], plain[4]],
        strict=True,
    ):
        assert _same_bits(a, b)
    # no alert under the deterministic mode
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            inside = _sink_autograd(inp, dst_map)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    for a, b in zip(inside, plain, strict=True):
        assert _same_bits(a, b)
    # the prepared runner: the eager pair's bits, eagerly and replayed from a CUDA graph
    acc = torch.zeros(_sink_acc_rows(inp), D_LATENT, device="cuda")
    runner = cake_backend.prepare_dsa_nope_train(
        inp.q, inp.kv, inp.indices, dout=inp.dout, softmax_scale=SINK_SCALE,
        dkv_acc=acc, dkv_dst_map=dst_map, sink=inp.sink, o_lo_scratch=True,
    )  # fmt: skip
    assert runner.has_sink
    order = list(runner.backward_order)
    delta = order.index("nope_bwd_delta")
    assert order[delta + 1] == NOPE_DSINK_STAGE and order.count(NOPE_DSINK_STAGE) == 1

    def step():
        acc.zero_()
        runner.forward()
        dq, none, dsink = runner.backward()
        assert none is None
        return runner.tensors["out"], runner.tensors["lse"], dq, acc, dsink

    want = first[:5]
    for _ in range(REPEATS):
        for a, b in zip(step(), want, strict=True):
            assert _same_bits(a, b)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        step()
        with torch.cuda.graph(graph, stream=stream):
            got = step()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(REPEATS):
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(got, want, strict=True):
            assert _same_bits(a, b)


@pytest.mark.parametrize("total_q", [1, 64, 65, 1024])
def test_nope_sink_gradient_does_not_depend_on_its_grid(total_q, record_property):
    """The sink-gradient stage sums its 64-token chunks in a fixed order whatever its grid: with the stage's grid
    set to 1, 7, one CTA per chunk and two CTAs per chunk (a fresh binding each) the backward returns the same bits
    -- ``dsink`` and every other gradient -- and the shipped grid's outputs are judged."""
    _require_nope_sink_program()
    chunks = sink_h.sink_partial_rows(total_q)

    def draw(s, j):
        inp = (
            nope_ref.make_sink_inputs(total_q, 640, seed=s)
            if total_q > 40
            else sink_h.make_sink_window_inputs(total_q, seed=s)
        )
        q, kv, idx, dout, sink = inp.q, inp.kv, inp.indices, inp.dout, inp.sink
        o, l, o_lo = cake_backend.forward_nope(
            q, kv, idx, softmax_scale=SINK_SCALE, sink=sink
        )
        shipped = cake_backend.backward_nope(
            q, kv, idx, o, o_lo, l, dout, softmax_scale=SINK_SCALE, sink=sink
        )
        torch.cuda.synchronize()
        for grid_x in (1, 7, chunks, 2 * chunks):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(cake_backend.BINDING_CACHE, "_entries", OrderedDict())
                mp.setitem(
                    cake_launch.GRID,
                    NOPE_DSINK_STAGE,
                    lambda num_queries, num_kv, topk, num_dst, g=grid_x: (g, 1, 1),
                )
                got = cake_backend.backward_nope(
                    q, kv, idx, o, o_lo, l, dout, softmax_scale=SINK_SCALE, sink=sink
                )
                torch.cuda.synchronize()
            for a, b in zip(got, shipped, strict=True):
                assert _same_bits(a, b), (total_q, grid_x)
        run = dict(
            out=o, lse=l, o_lo=o_lo, dq=shipped[0], dkv=shipped[1], dsink=shipped[2]
        )
        return nv.judged(sink_h.sink_problem(inp), {"": run})

    nv.judge_draws(record_property, draw, seed=SINK_SEED + 700 + total_q)


def test_nope_sink_step_does_not_synchronize_and_new_shapes_load_no_new_module(
    record_property,
):
    """An autograd step with a sink (the accumulator through a destination map) makes no pageable host-to-device
    copy and no synchronizing call, a prepared runner's step with a sink neither synchronizes nor allocates, and
    new ``T`` / ``S`` values run on the modules already loaded (no entry and no miss in the loader's cache), their
    outputs judged."""
    from tests.experimental.test_helpers.cake_host_sync import (
        census,
        nonblocking,
        summary,
    )

    _require_nope_sink_program()
    inp = nope_ref.make_sink_inputs(1024, 640, seed=SINK_SEED + 800)
    S = inp.total_k
    dst_map = (torch.arange(S, device="cuda", dtype=torch.int32) // 2).contiguous()

    def autograd_step():
        _sink_autograd(inp, dst_map)

    autograd_step()
    torch.cuda.synchronize()
    c = census(autograd_step, torch.device("cuda"))
    assert nonblocking(c), summary(c)
    acc = torch.zeros(_sink_acc_rows(inp), D_LATENT, device="cuda")
    runner = cake_backend.prepare_dsa_nope_train(
        inp.q, inp.kv, inp.indices, dout=inp.dout, softmax_scale=SINK_SCALE,
        dkv_acc=acc, dkv_dst_map=dst_map, sink=inp.sink, o_lo_scratch=True,
    )  # fmt: skip
    runner.step()
    torch.cuda.synchronize()
    c = census(runner.step, torch.device("cuda"))
    assert nonblocking(c), summary(c)
    assert c["device_alloc"] == 0, summary(c)

    def step(draw_inp):
        q_leaf = draw_inp.q.detach().clone().requires_grad_()
        sink_leaf = draw_inp.sink.detach().clone().requires_grad_()
        acc = torch.zeros(draw_inp.total_k, D_LATENT, device="cuda")
        out, lse = cake_backend.cake_dsa_sparse_attention_det_nope(
            q_leaf, draw_inp.kv, draw_inp.indices, softmax_scale=SINK_SCALE,
            return_lse=True, dkv_acc=acc, sink=sink_leaf,
        )  # fmt: skip
        dq, dsink = torch.autograd.grad(out, (q_leaf, sink_leaf), draw_inp.dout)
        torch.cuda.synchronize()
        return dict(
            out=out.detach(),
            lse=lse,
            dq=dq,
            dkv_acc=nv.Acc(before=torch.zeros_like(acc), after=acc),
            dsink=dsink,
        )

    step(nope_ref.make_sink_inputs(600, 640, seed=SINK_SEED + 801))
    loaded = cake_jit.load_cake_dsa_train_module.cache_info()

    def draw(s, j):
        T = 600 + 31 * j  # T * 640 < 2^20 slots on every draw: one route
        assert cake_backend.nope_flat_index_mode(T, 640) == "mask"
        draw_inp = nope_ref.make_sink_inputs(T, 640, seed=s)
        run = step(draw_inp)
        after = cake_jit.load_cake_dsa_train_module.cache_info()
        assert (after.misses, after.currsize) == (loaded.misses, loaded.currsize), (
            T,
            loaded,
            after,
        )
        return nv.judged(sink_h.sink_problem(draw_inp), {"": run})

    nv.judge_draws(record_property, draw, seed=SINK_SEED + 802)


# ---------------------------------------------------------------------------
# Index rows read inside the row (marker ``index_rows``): exact-size rows and one row of any stride
# ---------------------------------------------------------------------------

#: Top-k widths of the index-row cases: 2045 and 2047 end inside a 16-byte quad of slots, 2048 does not.
INDEX_ROW_TOPKS = (2045, 2047, 2048)
#: The width of the padded buffer the reference rows sit in (a multiple of eight: the vector index path).
INDEX_ROW_PAD = 2048
ROPE_OUTPUTS = ("out", "lse", "o_lo", "dq_latent", "dq_rope", "dkv_latent", "dk_rope")
NOPE_OUTPUTS = ("out", "lse", "o_lo", "dq", "dkv")


def _padded_index_rows(idx: torch.Tensor) -> torch.Tensor:
    """``idx [T, K]`` as the column slice of a ``[T + 1, 2048]`` buffer padded with ``-1``: row stride 2048, so
    every 16-byte quad of slots of a row lies inside the buffer."""
    T, K = (int(d) for d in idx.shape)
    buf = torch.full((T + 1, INDEX_ROW_PAD), -1, dtype=torch.int32, device=idx.device)
    buf[:T, :K] = idx
    return buf[:T, :K]


def _single_index_row(row: torch.Tensor, layout: str) -> torch.Tensor:
    """One index row ``[1, K]`` that ends at the end of its allocation: the first row of an ``expand(2, -1)`` view
    of an exact-size ``[K]`` tensor (row stride 0; ``expand(1, -1)`` keeps stride ``K``) or that tensor as
    ``[1, K]`` (row stride ``K``)."""
    exact = torch.empty(int(row.numel()), dtype=torch.int32, device=row.device)
    exact.copy_(row.reshape(-1))
    rows = exact.expand(2, -1)[:1] if layout == "expand" else exact.view(1, -1)
    assert rows.stride() == ((0, 1) if layout == "expand" else (exact.numel(), 1))
    return rows


def _host_index_planner(monkeypatch):
    """``plan(rows, program)``: the backward plan of a 64-head call over the host index rows ``rows`` (``S =
    4096``), resolved for sm_100a without a device -- the architecture, the SM count and the device placement are
    stood in and a stage's module is a placeholder (nothing is built, loaded or launched)."""
    monkeypatch.setattr(cake_backend, "arch_for", lambda device=None: "sm_100a")
    monkeypatch.setattr(cake_backend, "_device_index", lambda device=None: 0)
    monkeypatch.setattr(cake_backend, "_sm_count", lambda index: 148)
    monkeypatch.setattr(
        cake_jit,
        "load_cake_dsa_train_module",
        lambda stage, arch, program=cake_jit.PROGRAM: SimpleNamespace(run=None),
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def plan(rows: torch.Tensor, program: str):
        T, S = int(rows.shape[0]), 4096
        q = torch.zeros(T, NUM_HEADS, D_LATENT, dtype=torch.bfloat16)
        kv = torch.zeros(S, D_LATENT, dtype=torch.bfloat16)
        kw = {
            "topk_length": None,
            "dout": q,
            "softmax_scale": None,
            "outputs": {},
            "backward": True,
            "key_passes": None,
        }
        if program == cake_jit.NOPE_PROGRAM:
            return cake_backend._plan_nope(q, kv, rows, **kw)
        q_rope = torch.zeros(T, NUM_HEADS, D_ROPE, dtype=torch.bfloat16)
        k_rope = torch.zeros(S, D_ROPE, dtype=torch.bfloat16)
        return cake_backend._plan(q, q_rope, kv, k_rope, rows, dkv_fp32=False, **kw)

    return plan


@pytest.mark.index_rows
@pytest.mark.parametrize(
    "program", [cake_jit.PROGRAM, cake_jit.NOPE_PROGRAM], ids=["rope", "nope"]
)
def test_single_index_row_is_read_at_its_width(monkeypatch, program):
    """Host only: the launches of one query row (``T == 1``) take the row's top-k width as the index row stride,
    whatever the row's own stride -- a broadcast ``expand`` row (stride 0), an exact-size ``[1, K]`` row, a row of a
    wider buffer (stride 2056) -- so a top-k that is not a multiple of four takes the kernels' scalar index path,
    which reads only the row's own slots (a stride that is a multiple of four would select the 16-byte scan, whose
    last quad reaches up to three slots past such a row).  Two or more rows keep their own stride."""
    plan = _host_index_planner(monkeypatch)
    for K in INDEX_ROW_TOPKS:
        row = torch.arange(K, dtype=torch.int32)
        wide = torch.full((3, INDEX_ROW_PAD + 8), -1, dtype=torch.int32)
        wide[:, :K] = row
        cases = {
            "expand": (row.expand(2, -1)[:1], K),
            "exact": (row.view(1, K), K),
            "wide_row": (wide[1:2, :K], K),
            "wide_rows": (wide[:, :K], INDEX_ROW_PAD + 8),
            "exact_rows": (torch.stack([row, row]), K),
        }
        assert cases["expand"][0].stride() == (0, 1)
        for name, (rows, stride) in cases.items():
            assert plan(rows, program).constants["idx_stride"] == stride, (K, name)


def _det_rope_outputs(inp, rows: torch.Tensor) -> dict:
    """Every output of one eager forward and backward over the index rows ``rows`` (the inputs' lengths)."""
    args = (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope, rows)
    out, lse, o_lo = cake_backend.forward(*args, topk_length=inp.topk_length)
    forward = [t.clone() for t in (out, lse, o_lo)]
    grads = cake_backend.backward(
        *args, out, o_lo, lse, inp.dout, topk_length=inp.topk_length
    )
    torch.cuda.synchronize()
    found = (*forward, *(g.clone() for g in grads))
    return dict(zip(ROPE_OUTPUTS, found, strict=True))


def _assert_same_outputs(got: dict, want: dict) -> None:
    assert got.keys() == want.keys()
    for name, value in want.items():
        assert _same_bits(got[name], value), name


@pytest.mark.index_rows
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("topk", INDEX_ROW_TOPKS)
@pytest.mark.parametrize("layout", ["expand", "exact"])
def test_single_index_row_reads_inside_the_row(layout, topk, heads):
    """One full query row (``T == 1``, ``S = 4096``) whose index row ends at the end of its allocation -- a
    stride-0 ``expand`` row of an exact-size ``[K]`` tensor or an exact-size ``[1, K]`` tensor -- gives the bits of
    the same row in a padded buffer: the forward's ``out`` / ``lse`` / ``o_lo`` and the backward's ``dq_latent`` /
    ``dq_rope`` / ``dkv_latent`` / ``dk_rope``, at 64 heads and on the head-window builds (128 heads).  Run under
    compute-sanitizer memcheck, these rows show that no launch reads past the row (top-k 2045 and 2047 end inside
    a 16-byte quad of slots)."""
    _require_program(backward=True)
    inp = make_inputs([1], [4096], seed=SEED + 140, topk=topk, heads=heads)
    assert int(inp.topk_length[0]) == topk
    want = _det_rope_outputs(inp, _padded_index_rows(inp.idx_global))
    rows = _single_index_row(inp.idx_global[0], layout)
    _assert_same_outputs(_det_rope_outputs(inp, rows), want)
    assert float(want["dkv_latent"].float().abs().sum()) > 0


@pytest.mark.index_rows
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("redo", [False, True], ids=["no_redo", "redo"])
@pytest.mark.parametrize("topk", [2045, 2047])
def test_exact_size_index_rows_read_inside_the_row(monkeypatch, topk, redo, heads):
    """Full rows (``T = 64``, ``S = 4096``) in an exact-size contiguous ``[T, K]`` tensor -- row stride ``K``, not a
    multiple of four: the kernels' scalar index path; the last row ends at the end of the allocation -- give the
    bits of the same rows as the column slice of a padded buffer (row stride 2048: the vector path): every output
    of the forward and the backward, at 64 heads and on the head-window builds (128 heads), on the default grid and
    with most rows recomputed by the redo (``GRID_SHIFT = 24``, ``MIN_BUMP = 25`` as in
    ``test_forced_redo_of_most_rows_repeats_bit_for_bit``: the redo builds read the rows too; not a shipped
    configuration), where a prepared runner over the exact-size rows also gives those bits.  Run under
    compute-sanitizer memcheck, these rows show that no launch reads past the last row."""
    _require_program(backward=True)
    monkeypatch.setattr(cake_backend, "BINDING_CACHE", cake_backend._BindingCache())
    if redo:
        monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
        monkeypatch.setattr(cake_backend, "MIN_BUMP", 25)
    inp = make_inputs([64], [4096], seed=SEED + 141, topk=topk, heads=heads)
    rows = inp.idx_global
    assert rows.is_contiguous() and rows.stride(0) == topk
    assert int(inp.topk_length.min()) == topk
    want = _det_rope_outputs(inp, _padded_index_rows(rows))
    _assert_same_outputs(_det_rope_outputs(inp, rows), want)
    if redo:
        runner = cake_backend.prepare_dsa_train(
            inp.q_latent,
            inp.q_rope,
            inp.kv_latent,
            inp.k_rope,
            rows,
            topk_length=inp.topk_length,
            dout=inp.dout,
        )
        grads = [g.clone() for g in runner.step()]
        assert _globals(runner)[cake_backend.REDO_WORD] > 0
        for name, value in zip(ROPE_OUTPUTS[3:], grads, strict=True):
            assert _same_bits(value, want[name]), name


@pytest.mark.index_rows
def test_nope_single_index_row_reads_inside_the_row():
    """NoPE: one full query row whose index row is a broadcast ``expand`` row of an exact-size ``[2045]`` tensor
    (row stride 0) gives the bits of the same row in a padded buffer: ``out`` / ``lse`` / ``o_lo``, ``dq`` and
    ``dkv``.  Run under compute-sanitizer memcheck, it shows that the NoPE launches read no slot past the row."""
    _require_program(backward=True, program=cake_jit.NOPE_PROGRAM)
    topk = 2045
    inp = make_inputs([1], [4096], seed=SEED + 142, topk=topk)
    assert int(inp.topk_length[0]) == topk
    q, kv, tl = inp.q_latent, inp.kv_latent, inp.topk_length

    def run(rows):
        out, lse, o_lo = cake_backend.forward_nope(q, kv, rows, topk_length=tl)
        forward = [t.clone() for t in (out, lse, o_lo)]
        grads = cake_backend.backward_nope(
            q, kv, rows, out, o_lo, lse, inp.dout, topk_length=tl
        )
        torch.cuda.synchronize()
        found = (*forward, *(g.clone() for g in grads))
        return dict(zip(NOPE_OUTPUTS, found, strict=True))

    want = run(_padded_index_rows(inp.idx_global))
    _assert_same_outputs(run(_single_index_row(inp.idx_global[0], "expand")), want)


def test_grid_shift_uses_sparse_shift_on_low_degree_rows(monkeypatch):
    """Low-degree sparse shapes (at most SPARSE_GRID_AVG_PAIRS pair slots per destination row) take SPARSE_GRID_SHIFT
    under the default GRID_SHIFT = 12; denser shapes keep GRID_SHIFT = 12 and overrides (such as GRID_SHIFT = 24) pass
    through unchanged."""
    # Sparse K rows (avg pairs/row ~ 4.0 .. 6.4) -> 10
    assert cake_backend.grid_shift(256, 2048, 131072) == cake_backend.SPARSE_GRID_SHIFT
    assert (
        cake_backend.grid_shift(2176, 2048, 1048320) == cake_backend.SPARSE_GRID_SHIFT
    )
    assert cake_backend.grid_shift(4480, 256, 180224) == cake_backend.SPARSE_GRID_SHIFT
    # Exact boundary: 16 * R -> 10, 16 * R + 1 -> 12
    assert cake_backend.grid_shift(16, 1024, 1024) == cake_backend.SPARSE_GRID_SHIFT
    assert cake_backend.grid_shift(17, 1024, 1024) == cake_backend.GRID_SHIFT
    # Dense R1-R4 rows (avg pairs/row = 32 .. 2048) -> 12 unchanged
    assert cake_backend.grid_shift(16380, 2048, 16380) == cake_backend.GRID_SHIFT
    assert cake_backend.grid_shift(16380, 2048, 524160) == cake_backend.GRID_SHIFT
    assert cake_backend.grid_shift(16380, 2048, 1048320) == cake_backend.GRID_SHIFT
    # Override preserved (used by redo tests)
    monkeypatch.setattr(cake_backend, "GRID_SHIFT", 24)
    assert cake_backend.grid_shift(256, 2048, 131072) == 24
