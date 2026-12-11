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

The small-M weight-gradient class of ``wgrad_small_m`` (deterministic package): the
bounds of the rule, the k tile of each output dtype, the stage without wave
synchronisation (bounded by ``k256_max_out_elems`` on the 256-wide k tile), the plan
of the preparation (on a stand-in device), and on a GPU the
naive BF16 tier, run-to-run bits (eager and CUDA graph replay) and the fused accumulate
giving the bits of the overwrite added to ``main_grad``.
"""

import pytest
import torch

from tests.cake.test_helpers.cake_moe_judge import judge_draws
from tests.experimental import test_cake_moe_grouped_gemm_det_train as base
from tests.experimental import test_cake_moe_grouped_gemm_det_train_acc as acc

cb = base.cb
cake_jit = base.cake_jit
HOST_PLAN_CONSTANTS = base.HOST_PLAN_CONSTANTS
prepare_wgrad = base.cake_moe_grouped_gemm_det_train_prepare_wgrad
RULE = HOST_PLAN_CONSTANTS["wgrad_small_m"]
ARCHS = ("sm_100a", "sm_103a", "sm_107a")
SM_COUNTS = {"sm_100a": 148, "sm_103a": 152, "sm_107a": 212}
# The timed call the class was made for: dW[e] 1024 x 4096 over 16384 rows in 6 groups.
TARGET_N, TARGET_K, TARGET_E, TARGET_ROWS = 1024, 4096, 6, 16384
# The smallest call of the class: 4 groups of min_rows_per_group rows, N 256, K min_k.
SMALL_SIZES = [int(RULE["min_rows_per_group"])] * int(RULE["groups"][0])


def _balanced(rows, groups):
    q = rows // groups
    return [q] * (groups - 1) + [rows - q * (groups - 1)]


def _in_class(arch):
    return arch in RULE["archs"]


def test_rule_bounds_are_consistent():
    """The class lies below every listed architecture's k512 row threshold, on 512-wide k
    tile architectures only, at K that are multiples of 512 and from the wave-sync K."""
    c = HOST_PLAN_CONSTANTS
    assert set(RULE["archs"]) <= set(c["k512_archs"])
    assert "sm_107a" not in RULE["archs"]
    assert int(RULE["min_k"]) % 512 == 0 and int(RULE["max_k"]) % 512 == 0
    assert int(c["wave_sync_min_k"]) <= int(RULE["min_k"]) <= int(RULE["max_k"])
    assert 1 <= int(RULE["groups"][0]) <= int(RULE["groups"][1])
    assert int(RULE["min_n"]) <= int(RULE["max_n"])
    for arch in RULE["archs"]:
        assert int(RULE["min_rows_per_group"]) < int(c["k512_min_rows_per_group"][arch])
    # The 256-wide k tile bound covers the target call and stops below the timed n7168 k7168
    # call of 33 groups, whose bfloat16 output was slower without wave synchronisation.
    assert (
        TARGET_E * TARGET_N * TARGET_K
        <= int(RULE["k256_max_out_elems"])
        < 33 * 7168 * 7168
    )


@pytest.mark.parametrize("arch", ARCHS)
def test_class_membership_and_its_bounds(arch):
    """Every bound of the rule, both ends included; one step past an end leaves the class."""
    c = HOST_PLAN_CONSTANTS
    yes = _in_class(arch)

    def small(n, k, rows, groups):
        return cb.wgrad_small_m(n, k, arch, rows, groups, c)

    assert small(TARGET_N, TARGET_K, TARGET_ROWS, TARGET_E) == yes
    # The measured n7168 k7168 row of 33 groups over 65537 rows (1985.97 per group).
    assert small(7168, 7168, 65537, 33) == yes
    lo_k, hi_k = int(RULE["min_k"]), int(RULE["max_k"])
    lo_n, hi_n = int(RULE["min_n"]), int(RULE["max_n"])
    lo_e, hi_e = (int(v) for v in RULE["groups"])
    min_rows = int(RULE["min_rows_per_group"])
    for k, inside in (
        (lo_k, True),
        (hi_k, True),
        (lo_k - 512, False),
        (hi_k + 512, False),
        (lo_k + 256, False),
    ):
        assert small(TARGET_N, k, TARGET_ROWS, TARGET_E) == (yes and inside), k
    for n, inside in ((lo_n, True), (hi_n, True), (hi_n + 256, False)):
        assert small(n, TARGET_K, TARGET_ROWS, TARGET_E) == (yes and inside), n
    for groups, inside in (
        (lo_e, True),
        (hi_e, True),
        (lo_e - 1, False),
        (hi_e + 1, False),
    ):
        assert small(TARGET_N, TARGET_K, min_rows * groups, groups) == (
            yes and inside
        ), groups
    assert small(TARGET_N, TARGET_K, min_rows * TARGET_E, TARGET_E) == yes
    assert not small(TARGET_N, TARGET_K, min_rows * TARGET_E - 1, TARGET_E)
    top = int(c["k512_min_rows_per_group"][arch])
    assert small(TARGET_N, TARGET_K, top * TARGET_E - 1, TARGET_E) == yes
    assert not small(TARGET_N, TARGET_K, top * TARGET_E, TARGET_E)
    assert not small(TARGET_N, TARGET_K, 0, TARGET_E)


@pytest.mark.parametrize("arch", ARCHS)
def test_class_k_tile_by_output_dtype(arch):
    """In the class a float32 output takes the 512-wide k tile and a bfloat16 output keeps
    the 256-wide k tile; outside it both follow ``k512_min_rows_per_group``."""
    c = HOST_PLAN_CONSTANTS

    def tile(rows, groups, dtype):
        return cb.select_wgrad_tile(
            TARGET_K, arch, rows, groups, c, n=TARGET_N, out_dtype=dtype
        )

    assert tile(TARGET_ROWS, TARGET_E, "float32") == (512 if _in_class(arch) else 256)
    assert tile(TARGET_ROWS, TARGET_E, "bfloat16") == 256
    below = int(RULE["min_rows_per_group"]) * TARGET_E - 1
    assert tile(below, TARGET_E, "float32") == 256
    top = int(c["k512_min_rows_per_group"][arch]) * TARGET_E
    for dtype in ("bfloat16", "float32"):
        assert tile(top, TARGET_E, dtype) == 512
    with pytest.raises(ValueError, match="out_dtype"):
        tile(TARGET_ROWS, TARGET_E, "float16")


@pytest.mark.parametrize("arch", ARCHS)
def test_class_launches_without_wave_sync(arch):
    """A class call's stage is the plain build of its tile (``main``, ``main_halves`` for
    the 512-wide k tile); the same K with fewer rows per group than the class keeps the
    wave-synchronised build where ``wave_sync_archs`` lists the architecture."""
    c = HOST_PLAN_CONSTANTS
    below = int(RULE["min_rows_per_group"]) * TARGET_E - 1
    for dtype, tile_k in (("bfloat16", 256), ("float32", 256), ("float32", 512)):
        name = cake_jit.record_name("wgrad", out_dtype=dtype, tile_k=tile_k)
        if arch not in cake_jit.ROUTES[name]["arches"]:
            continue
        stage, wave = cb.select_wgrad_stage(
            name,
            TARGET_K,
            tile_k,
            arch,
            c,
            sum_m=TARGET_ROWS,
            num_groups=TARGET_E,
            n=TARGET_N,
        )
        listed = arch in c["wave_sync_archs"][tile_k] and cake_jit.stage_served(
            name, "main_wave", arch
        )
        assert wave == (listed and not _in_class(arch)), (name, arch)
        _stage, wave_below = cb.select_wgrad_stage(
            name,
            TARGET_K,
            tile_k,
            arch,
            c,
            sum_m=below,
            num_groups=TARGET_E,
            n=TARGET_N,
        )
        assert wave_below == listed, (name, arch)
        if _in_class(arch):
            assert stage == ("main_halves" if tile_k == 512 else "main"), (name, stage)


@pytest.mark.parametrize("arch", ARCHS)
def test_class_256_wide_k_tile_wave_free_up_to_the_output_bound(arch):
    """On the 256-wide k tile (the bfloat16 output) a class call launches without wave
    synchronisation only while ``dW`` has at most ``k256_max_out_elems`` elements: the timed
    n7168 k7168 call of 33 groups over 65537 rows keeps the wave-synchronised build for its
    bfloat16 output, while its float32 output (512-wide k tile) launches without it."""
    c = HOST_PLAN_CONSTANTS
    yes = _in_class(arch)
    cap = int(RULE["k256_max_out_elems"])

    def free(n, k, tile_k, rows, groups):
        return cb.wgrad_small_m_wave_free(n, k, tile_k, arch, rows, groups, c)

    assert free(TARGET_N, TARGET_K, 256, TARGET_ROWS, TARGET_E) == yes
    assert free(TARGET_N, TARGET_K, 512, TARGET_ROWS, TARGET_E) == yes
    assert free(7168, 7168, 512, 65537, 33) == yes
    assert not free(7168, 7168, 256, 65537, 33)
    # Both sides of the bound at N 4096, K 7168: 32 groups (65536 rows) and 33 groups.
    assert free(4096, 7168, 256, 65536, 32) == (yes and 32 * 4096 * 7168 <= cap)
    assert free(4096, 7168, 256, 65536, 33) == (yes and 33 * 4096 * 7168 <= cap)
    below = int(RULE["min_rows_per_group"]) * TARGET_E - 1
    assert not free(TARGET_N, TARGET_K, 256, below, TARGET_E)
    name = cake_jit.record_name("wgrad", out_dtype="bfloat16", tile_k=256)
    if arch in cake_jit.ROUTES[name]["arches"]:
        _stage, wave = cb.select_wgrad_stage(
            name, 7168, 256, arch, c, sum_m=65537, num_groups=33, n=7168
        )
        listed = arch in c["wave_sync_archs"][256] and cake_jit.stage_served(
            name, "main_wave", arch
        )
        assert wave == listed, arch


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("arch", ARCHS)
def test_preparation_plans_the_class(arch, out_dtype, accumulate, monkeypatch):
    """The preparation of the class call (no GPU: a stand-in device): float32 (overwrite and
    FP32 accumulate) on the 512-wide k tile with a fused accumulate, bfloat16 on the 256-wide
    k tile, and no wave synchronisation; on an architecture outside the rule the plan of the
    production tile rule."""
    acc._fake_device(monkeypatch, arch, SM_COUNTS[arch], checks=False)
    monkeypatch.setattr(cb, "_bind", lambda *args, **kwargs: None)
    sizes = _balanced(TARGET_ROWS, TARGET_E)
    g, x, offs, out = acc._operands(
        sizes, TARGET_N, TARGET_K, out_dtype, torch.device("meta")
    )
    launch = prepare_wgrad(g, x, offs, out=out, accumulate=accumulate)
    f32 = out_dtype == torch.float32
    small = _in_class(arch)
    want_k512 = (small and f32) or (accumulate and (f32 or arch == "sm_107a"))
    assert launch.plan["tile_k"] == (512 if want_k512 else 256), launch.plan
    if small:
        assert launch.plan["wave_mode"] == 0, launch.plan
        assert not any("wave" in stage for stage in launch.stages), launch.stages
    if accumulate:
        assert launch.plan["accumulate"] == ("fused" if want_k512 else "composed")


def _class_cases():
    return [
        (SMALL_SIZES, int(RULE["min_n"]), int(RULE["min_k"])),
        (_balanced(TARGET_ROWS, TARGET_E), TARGET_N, TARGET_K),
    ]


def _class_device(out_dtype):
    device = base._require_program("wgrad", out_dtype)
    arch = cb.arch_for(device)
    if arch not in RULE["archs"]:
        pytest.skip(f"{arch} is not an architecture of the small-M class")
    return device


@pytest.mark.parametrize("case_index", [0, 1])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_class_wgrad_meets_the_naive_tier_and_repeats(
    out_dtype, case_index, record_property
):
    """A class call on a GPU of a class architecture: the naive BF16 tier on every draw,
    run-to-run bits of the eager launch, and a CUDA graph of the launch replaying those bits."""
    device = _class_device(out_dtype)
    sizes, n, k = _class_cases()[case_index]
    case = base._Case(sizes, n, k, device)
    launch = prepare_wgrad(case.g, case.x, case.offs, out_dtype=out_dtype)
    assert launch.plan["tile_k"] == (512 if out_dtype == torch.float32 else 256)
    assert launch.plan["wave_mode"] == 0

    launch.launch()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        launch.launch()  # the first launch on a stream outside the capture
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph, stream=stream):
            graphed = launch.launch()
    torch.cuda.current_stream(device).wait_stream(stream)

    def draw(d):
        case.refill(d.seed)
        out = launch.launch()
        first = out.clone()
        out.fill_(float("nan"))
        launch.launch()
        torch.cuda.synchronize(device)
        assert torch.equal(out, first), "repeat"
        for _ in range(2):
            graphed.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(graphed, first), "graph replay"
        d.op("dW", first, "wgrad", case.g, case.x, sizes)

    judge_draws(record_property, draw, seed=case.seed)


@pytest.mark.parametrize("case_index", [0, 1])
def test_class_fused_accumulate_adds_the_overwrite(case_index):
    """The class's FP32 accumulate is fused and gives the bits of ``main_grad`` plus the
    float32 overwrite of the same call, eager and in a CUDA graph replay."""
    device = _class_device(torch.float32)
    sizes, n, k = _class_cases()[case_index]
    case = base._Case(sizes, n, k, device)
    gen = torch.Generator(device=device).manual_seed(7)
    start = torch.randn(len(sizes), n, k, generator=gen, device=device)
    over = prepare_wgrad(case.g, case.x, case.offs, out_dtype=torch.float32)
    want = start + over.launch()
    main_grad = start.clone()
    launch = prepare_wgrad(case.g, case.x, case.offs, out=main_grad, accumulate=True)
    assert launch.plan["accumulate"] == "fused" and launch.plan["tile_k"] == 512
    launch.launch()
    torch.cuda.synchronize(device)
    assert torch.equal(main_grad, want), "eager"
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        main_grad.copy_(start)
        launch.launch()
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph, stream=stream):
            launch.launch()
    torch.cuda.current_stream(device).wait_stream(stream)
    for _ in range(2):
        main_grad.copy_(start)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(main_grad, want), "graph replay"
