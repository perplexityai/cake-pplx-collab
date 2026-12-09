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

A backward given no workspace, in both packages.

Such a call keeps its counters (and the non-deterministic single kernel's FP32
sums) in an area of its stream that is zero-filled once and that every launch
leaves at rest, and binds a pair's partial rows to a buffer of its own call
that nothing fills.  The GPU tests call one token count of every backward
window up to ``MAX_ROWS`` tokens of the device's routes (BF16 and FP32
weights; residual routes at their narrowest width) and check:

* A call after the first on a stream launches the route's kernels and nothing
  else: no fill (a part-row single kernel's one fill of its scratch rows
  excepted).
* The bits of ``dx`` -- and of the deterministic package's ``dw`` and the
  non-deterministic pair's fixed-order ``dw`` -- are those of the same call on
  a zero-filled workspace of the public size, also when the buffer of the
  partial rows holds all-ones bytes (a NaN in every FP32 word); the stream's
  area is at rest after every call.
* CUDA Graphs: calls captured after eager calls take an area of the reserve
  and add no node; a replay gives the eager call's bits, between eager calls on
  the capture stream and on another stream.  With the reserve used up, or in a
  process that never ran an eager call, a captured call zero-fills its area
  inside the graph (one fill kernel per replay) and keeps those bits.
* Two streams, and two threads each with its own stream, get areas of their
  own, and their calls keep the bits of sequential calls.

Device-free: the reserve of each package holds at most 1024 areas per device
and placement.
"""

from __future__ import annotations

import threading

import pytest
import torch

from tests.cake.test_helpers.cake_package import cake_package
from tests.cake.test_helpers.cake_profiler import cuda_kernel_names
from tests.norm.test_helpers import cake_rmsnorm_train_reference as ref

MODES = ("det", "nondet")
MAX_ROWS = 16384
SEED = 9117


def _package(mode: str):
    return cake_package(f"cake_rmsnorm_{mode}_train")


def _loader(mode: str):
    return cake_package(f"cake_rmsnorm_{mode}_train", "cake_jit")


def _device() -> torch.device:
    return torch.device("cuda:0")


def _arch_or_skip(mode: str) -> str:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    arch = _loader(mode).arch_for_capability(tuple(torch.cuda.get_device_capability(0)))
    if arch is None:
        pytest.skip("no exported route on this device")
    return arch


@pytest.fixture
def no_determinism():
    """Run with ``torch.use_deterministic_algorithms`` off and restore the caller's setting."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _cases(mode: str, arch: str, max_rows: int = MAX_ROWS) -> list[tuple]:
    """``(hidden, residual, w_dtype, rows, kind)``: the first token count of
    every backward window up to ``max_rows`` tokens, ``kind`` the workspace
    rule of the window's workspace-owning module."""
    loader = _loader(mode)
    cases = []
    for hidden in loader.supported_hidden_sizes(arch):
        for residual in (False, True):
            for w_dtype in loader.weight_dtypes(arch, hidden, "bwd", residual):
                for above, _at_most, _library in ref.windows(
                    loader, arch, hidden, "bwd", residual, w_dtype
                ):
                    rows = int(above) + 1
                    if rows > max_rows:
                        continue
                    names = loader.selected_modules(
                        arch, hidden, "bwd", residual, rows=rows, w_dtype=w_dtype
                    )
                    owner = [
                        loader.MODULES[name]
                        for name in names
                        if loader.MODULES[name]["workspace_rule"] is not None
                    ]
                    kind = owner[0]["workspace_rule"]["kind"]
                    cases.append((hidden, residual, w_dtype, rows, kind))
    return cases


def _inputs(mode: str, case: tuple, seed: int) -> dict:
    hidden, residual, w_dtype, rows, _kind = case
    generator = torch.Generator(device=_device()).manual_seed(seed)

    def randn(*shape):
        return torch.randn(
            *shape, generator=generator, device=_device(), dtype=torch.float32
        ).to(torch.bfloat16)

    pkg = _package(mode)
    forward = getattr(pkg, f"cake_rmsnorm_{mode}_train_forward")
    x = randn(rows, hidden)
    w = (1.0 + 0.1 * randn(hidden).float()).to(torch.bfloat16).to(ref.W_DTYPES[w_dtype])
    eps = ref.EPS.get(hidden, 1e-6)
    _y, rstd = forward(x, w, eps)
    return {
        "g": randn(rows, hidden),
        "x": x,
        "w": w,
        "rstd": rstd,
        "g_residual": randn(rows, hidden) if residual else None,
    }


def _backward(mode: str, inputs: dict, workspace=None):
    pkg = _package(mode)
    backward = getattr(pkg, f"cake_rmsnorm_{mode}_train_backward")
    return backward(
        inputs["g"],
        inputs["x"],
        inputs["w"],
        inputs["rstd"],
        g_residual=inputs["g_residual"],
        workspace=workspace,
    )


def _public_workspace(mode: str, case: tuple) -> torch.Tensor:
    hidden, residual, _w, rows, _kind = case
    nbytes = getattr(
        _package(mode), f"cake_rmsnorm_{mode}_train_backward_workspace_bytes"
    )(rows, hidden, _device(), residual=residual)
    return torch.zeros(nbytes, dtype=torch.uint8, device=_device())


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    return got.shape == want.shape and torch.equal(_bits(got), _bits(want))


def _dw_fixed(mode: str, kind: str) -> bool:
    """Whether ``dw`` is a fixed-order sum (bitwise comparable across calls)."""
    return mode == "det" or kind == "chunk_partials"


def _areas_at_rest(mode: str) -> bool:
    torch.cuda.synchronize()
    return all(not bool(area.any()) for area in _package(mode)._STREAM_AREAS.values())


@pytest.mark.parametrize("mode", MODES)
def test_a_backward_given_no_workspace_launches_no_fill(
    mode: str, no_determinism
) -> None:
    arch = _arch_or_skip(mode)
    loader = _loader(mode)
    checked = 0
    for case in _cases(mode, arch):
        hidden, residual, w_dtype, rows, kind = case
        inputs = _inputs(mode, case, SEED + rows)
        _backward(mode, inputs)  # the stream's area and the reserve
        torch.cuda.synchronize()
        names = cuda_kernel_names(
            lambda inputs=inputs: _backward(mode, inputs), exclude=()
        )
        want = loader.selected_modules(
            arch, hidden, "bwd", residual, rows=rows, w_dtype=w_dtype
        )
        cake = [name for name in names if "rmsnorm" in name]
        other = [name for name in names if "rmsnorm" not in name]
        label = (mode, arch, case, names)
        assert len(cake) == len(want), label
        assert len(other) == (1 if kind == "claim_part_f32" else 0), label
        checked += 1
    assert checked, (mode, arch)


@pytest.mark.parametrize("mode", MODES)
def test_a_backward_given_no_workspace_keeps_the_bits_of_a_zeroed_one(
    mode: str, no_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    real = pkg._uninitialized
    # the nondet package's pair calls at the default placement take their
    # bytes from ``_pair_storage``
    real_pair = getattr(pkg, "_pair_storage", None)

    def ones(nbytes: int, device: torch.device) -> torch.Tensor:
        return real(nbytes, device).fill_(255)

    def pair_ones(nbytes: int, device: torch.device) -> torch.UntypedStorage:
        return real_pair(nbytes, device).fill_(255)

    checked = 0
    for poisoned in (False, True):
        if poisoned:
            monkeypatch.setattr(pkg, "_uninitialized", ones)
            if real_pair is not None:
                monkeypatch.setattr(pkg, "_pair_storage", pair_ones)
        for case in _cases(mode, arch):
            kind = case[-1]
            inputs = _inputs(mode, case, SEED + 7 * case[3])
            dx0, dw0 = _backward(mode, inputs, _public_workspace(mode, case))
            dx, dw = _backward(mode, inputs)
            label = (mode, arch, case, poisoned)
            assert _same(dx, dx0), label
            if _dw_fixed(mode, kind):
                assert _same(dw, dw0), label
            else:
                assert bool(torch.isfinite(dw).all()), label
            assert _areas_at_rest(mode), label
            checked += 1
    assert checked, (mode, arch)


def _graph_cases(mode: str, arch: str) -> list[tuple]:
    """Two windows of one width and weight dtype (a pair and another form when
    the routes have both), else the first two windows."""
    cases = _cases(mode, arch)
    by = {}
    for case in cases:
        by.setdefault(case[:3], []).append(case)
    for group in by.values():
        kinds = {case[-1] for case in group}
        if "chunk_partials" in kinds and len(kinds) > 1:
            pair = next(case for case in group if case[-1] == "chunk_partials")
            other = next(case for case in group if case[-1] != "chunk_partials")
            return [pair, other]
    return cases[:2]


def _capture(mode: str, cases: list[tuple], inputs: list[dict], stream) -> tuple:
    """``(graph, outputs)``: one graph of the backward calls of ``cases``."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = [_backward(mode, each) for each in inputs]
    return graph, outputs


@pytest.mark.parametrize("mode", MODES)
def test_captured_backwards_given_no_workspace(
    mode: str, no_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    cases = _graph_cases(mode, arch)
    inputs = [
        _inputs(mode, case, SEED + 11 * index) for index, case in enumerate(cases)
    ]
    eager = [
        _backward(mode, each, _public_workspace(mode, case))
        for each, case in zip(inputs, cases, strict=True)
    ]

    def check(outputs, label) -> None:
        for (dx, dw), (dx0, dw0), case in zip(outputs, eager, cases, strict=True):
            assert _same(dx, dx0), (label, case)
            if _dw_fixed(mode, case[-1]):
                assert _same(dw, dw0), (label, case)

    for _ in range(3):  # eager calls: the stream's area and a ready reserve
        for each in inputs:
            _backward(mode, each)
        torch.cuda.synchronize()
    side = torch.cuda.Stream()
    graphs = [_capture(mode, cases, inputs, side) for _ in range(3)]
    other = torch.cuda.Stream()
    for round_ in range(5):
        for index, (graph, outputs) in enumerate(graphs):
            graph.replay()
            torch.cuda.synchronize()
            check(outputs, ("replay", round_, index))
            with torch.cuda.stream(other if index % 2 else torch.cuda.current_stream()):
                check(
                    [_backward(mode, each) for each in inputs], ("eager", round_, index)
                )
            torch.cuda.synchronize()
    names = cuda_kernel_names(graphs[0][0].replay, exclude=())
    assert all("rmsnorm" in name for name in names) or any(
        case[-1] == "claim_part_f32" for case in cases
    ), names
    assert _areas_at_rest(mode)
    # the reserve used up: zero-fills inside the graph, same bits
    limit = "_RESERVE_LIMIT" if mode == "det" else "_RESERVE_LIMIT_PLACED"
    monkeypatch.setattr(pkg, "_RESERVES", type(pkg._RESERVES)())
    monkeypatch.setattr(pkg, "_CAPTURE_AREAS", type(pkg._CAPTURE_AREAS)())
    if mode == "det":
        monkeypatch.setattr(pkg, limit, 0)
    else:
        monkeypatch.setattr(pkg, "_RESERVE_LIMITS", {0: 0})
        monkeypatch.setattr(pkg, limit, 0)
    for each in inputs:
        _backward(mode, each)
    torch.cuda.synchronize()
    graph, outputs = _capture(mode, cases, inputs, side)
    for round_ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        check(outputs, ("fallback", round_))
    names = cuda_kernel_names(graph.replay, exclude=())
    assert any("rmsnorm" not in name for name in names), names


@pytest.mark.parametrize("mode", MODES)
def test_streams_and_threads_get_areas_of_their_own(mode: str, no_determinism) -> None:
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    cases = _graph_cases(mode, arch)
    inputs = [
        _inputs(mode, case, SEED + 13 * index) for index, case in enumerate(cases)
    ]
    want = [
        _backward(mode, each, _public_workspace(mode, case))
        for each, case in zip(inputs, cases, strict=True)
    ]
    streams = [torch.cuda.Stream() for _ in range(2)]
    results: dict = {}

    def run(index: int) -> None:
        with torch.cuda.stream(streams[index]):
            results[index] = [
                [_backward(mode, each) for each in inputs] for _ in range(4)
            ]

    torch.cuda.synchronize()
    for index in range(2):  # two streams, one thread
        run(index)
    torch.cuda.synchronize()
    threads = [threading.Thread(target=run, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    torch.cuda.synchronize()
    for index in range(2):
        for repeat in results[index]:
            for (dx, dw), (dx0, dw0), case in zip(repeat, want, cases, strict=True):
                assert _same(dx, dx0), (index, case)
                if _dw_fixed(mode, case[-1]):
                    assert _same(dw, dw0), (index, case)
    keys = [
        key for key in pkg._STREAM_AREAS if key[1] in {s.cuda_stream for s in streams}
    ]
    areas = {pkg._STREAM_AREAS[key].data_ptr() for key in keys}
    assert len(keys) >= 2 and len(areas) == len(keys), keys
    assert _areas_at_rest(mode)


@pytest.mark.cpu_only
def test_the_capture_reserves_hold_the_same_count_in_both_packages() -> None:
    """The reserve of zero-filled areas for calls during CUDA Graph capture
    holds at most 1024 areas per device and placement in both packages (the
    non-deterministic package's at the default placement and at H 128's)."""
    nondet, det = _package("nondet"), _package("det")
    assert nondet._RESERVE_LIMITS == {0: 1024}
    assert nondet._RESERVE_LIMIT_PLACED == 1024
    assert det._RESERVE_LIMIT == 1024
