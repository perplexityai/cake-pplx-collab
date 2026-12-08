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

The graph windows of the Cake BF16 RMSNorm training kernels with the
non-deterministic weight gradient (``cake_pplx.cake_rmsnorm_nondet_train``).

Inside CUDA graph capture, a backward call given no workspace (and no
``g_residual``) runs, in the graph windows of its route
(``cake_jit.GRAPH_ROUTES``), this package's copy of the fixed-order program
the deterministic package runs there (the sm_103a H = 1280 windows excepted,
below); every other call selects among ``cake_jit.ROUTES`` by its token count
alone.

* Device-free (``cpu_only``): the registry's graph windows are the windows
  module's ``GRAPH_WINDOWS`` and the pinned ones of :data:`GRAPH_WINDOWS`; every
  graph record spells ``"capture": "graph"`` and no route of ``ROUTES`` lists
  one; ``selected_modules`` with ``captured`` names the graph records inside the
  windows and the route's own records outside them, and without it the route's
  own records at every token count.  A backward call with the device functions
  faked launches the graph records when the capture query answers True, and the
  route's own records when it answers False, when the call is given a
  workspace or ``g_residual``; the autograd function's backward under capture
  launches the graph records.  The backward plan flags exactly the call shapes
  that have a graph window, and only such a call given no workspace (and no
  ``g_residual``) queries the capture state to choose its modules and hands the
  answer to its area at rest, which queries it for any other call given no
  workspace: a backward call given no workspace queries it once, a call given a
  workspace and a forward call never; only a captured call inside a graph
  window asks for the plan with the capture flag.
* Device: graph-captured calls at both ends of the graph windows of the
  device's routes launch the graph records when captured, give the eager
  call's ``dx`` bits on every replay (outside :data:`DET_DX_LIBS`) and,
  outside :data:`REPLICA_LIBS`, the same ``dw`` bits on every replay; the autograd function's
  backward captured in a graph (its forward and warm-up on the capture
  stream) launches the graph records and gives the eager call's ``dx`` bits.

The sm_103a H = 1280 graph windows run the deterministic package's det pair
(:data:`DET_DX_LIBS`, whose ``dx`` sums in another order than the eager
program) below the crossover and this package's four-replica kernel
(:data:`REPLICA_LIBS`, whose ``dw`` has no fixed order) above it; a device
test judges both against the naive BF16 tier over the draws.
"""

from __future__ import annotations

import contextlib
import re
import types

import pytest
import torch
from tests.cake.test_helpers.cake_package import cake_package
from tests.norm.test_helpers import cake_rmsnorm_train_reference as ref

pkg = cake_package("cake_rmsnorm_nondet_train")
loader = cake_package("cake_rmsnorm_nondet_train", "cake_jit")
windows_table = cake_package("cake_rmsnorm_nondet_train", "cake_windows")

# The graph windows, ``(above, at_most]`` per architecture and backward route
# (pinned; the programs are the windows module's).
GRAPH_WINDOWS = {
    "sm_100a": {
        "bwd_h1024": ((0, 1),),
        "bwd_w32_h1024": ((0, 1),),
        "bwd_h2048": ((0, 1), (64, 768), (768, 1024), (1024, 2047), (2047, 16384)),
        "bwd_w32_h2048": ((0, 1),),
    },
    "sm_103a": {
        "bwd_h1024": ((0, 1),),
        "bwd_w32_h1024": ((0, 1),),
        "bwd_h1280": ((2048, 8192), (8192, 24576)),
        "bwd_w32_h1280": ((4096, 7168), (7168, 24576)),
        "bwd_h2048": ((0, 1),),
        "bwd_w32_h2048": ((0, 1),),
    },
}
# The token counts checked: both sides of every graph window edge.
ROWS = (1, 2, 64, 65, 768, 769, 1024, 1025, 2047, 2048, 16384, 16385)
ROWS += (2049, 4096, 4097, 7168, 7169, 8192, 8193, 24576, 24577)  # the sm_103a H = 1280 windows
# The graph-window libraries whose det pair computes ``dx`` in another order
# than the route's own eager program: the test checks no ``dx`` bits there.
DET_DX_LIBS = frozenset(
    {
        "cake_rmsnorm_train_c646e0976e08c6fe8a91",
        "cake_rmsnorm_train_c66b8cbd5626e2c1f2b4",
    }
)
# The graph-window libraries that run the four-replica single kernel: their
# ``dw`` has no fixed order across replays.
REPLICA_LIBS = frozenset(
    {
        "cake_rmsnorm_train_dde38436c946c2c4503d",
        "cake_rmsnorm_train_ce1c00802c525b34390b",
    }
)
W_DTYPES = {"bf16": torch.bfloat16, "f32": torch.float32}
BOARD_SMS = {"sm_100a": 148, "sm_103a": 160, "sm_107a": 212}
_ROUTE = re.compile(r"bwd(_w32)?(_residual)?_h(\d+)")


def _route(route: str) -> tuple[int, bool, str]:
    """``(hidden, residual, weight dtype token)`` of a backward route key."""
    match = _ROUTE.fullmatch(route)
    assert match is not None, route
    w32, residual, hidden = match.groups()
    return int(hidden), residual is not None, "f32" if w32 else "bf16"


def _admits(rule, rows: int) -> bool:
    at_most = rule["at_most"]
    return rows > int(rule["above"]) and (at_most is None or rows <= int(at_most))


def _eager(arch: str, hidden: int, w: str, rows: int, residual: bool = False):
    """The records of the route that admit ``rows`` (from ``ROUTES`` and each
    record's select rule, independent of ``selected_modules``)."""
    key = loader.route_key(hidden, "bwd", residual, w)
    return tuple(
        name
        for name in loader.ROUTES[arch][key]
        if loader.MODULES[name]["select_rule"] is None
        or _admits(loader.MODULES[name]["select_rule"], rows)
    )


def _graph(arch: str, hidden: int, w: str, rows: int) -> tuple[str, ...]:
    """The graph records of the route that admit ``rows`` (empty outside its
    graph windows)."""
    key = loader.route_key(hidden, "bwd", False, w)
    return tuple(
        name
        for name in loader.GRAPH_ROUTES.get(arch, {}).get(key, ())
        if _admits(loader.MODULES[name]["select_rule"], rows)
    )


def _shapes():
    for arch in loader.ARCHES:
        for hidden in (1024, 1280, 2048):
            for w in ("bf16", "f32"):
                if loader.route_key(hidden, "bwd", False, w) in loader.ROUTES[arch]:
                    yield arch, hidden, w


@pytest.mark.cpu_only
def test_the_graph_windows_are_the_pinned_ones_and_the_windows_module_s() -> None:
    graph = {
        arch: {route: loader.graph_windows(arch, *_shape(route)) for route in by_route}
        for arch, by_route in loader.GRAPH_ROUTES.items()
    }
    assert graph == windows_table.GRAPH_WINDOWS
    pinned = {
        arch: {
            route: tuple((above, at_most) for above, at_most, _library in spans)
            for route, spans in by_route.items()
        }
        for arch, by_route in graph.items()
    }
    assert pinned == GRAPH_WINDOWS
    listed = {
        name
        for by_route in loader.ROUTES.values()
        for v in by_route.values()
        for name in v
    }
    graph_records = {
        name
        for by_route in loader.GRAPH_ROUTES.values()
        for v in by_route.values()
        for name in v
    }
    for name, record in loader.MODULES.items():
        captured = "capture" in (record["select_rule"] or {})
        assert captured == (name in graph_records), name
        if captured:
            assert record["select_rule"]["capture"] == "graph", name
            assert name not in listed, name
    for arch, by_route in loader.GRAPH_ROUTES.items():
        for route, names in by_route.items():
            hidden, residual, _w = _route(route)
            assert not residual and route in loader.ROUTES[arch], (arch, route)
            for name in names:
                record = loader.MODULES[name]
                assert arch in record["arches"] and record["hidden"] == hidden, name
                assert record["select_rule"]["at_most"] is not None, name


def _shape(route: str) -> tuple[int, str, bool, str]:
    hidden, residual, w = _route(route)
    return hidden, "bwd", residual, w


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "hidden", "w"), list(_shapes()))
def test_captured_selection_names_the_graph_records_inside_the_windows(
    arch: str, hidden: int, w: str
) -> None:
    route = loader.route_key(hidden, "bwd", False, w)
    windows = GRAPH_WINDOWS.get(arch, {}).get(route, ())
    for rows in ROWS:
        eager = _eager(arch, hidden, w, rows)
        label = (arch, hidden, w, rows)
        assert (
            loader.selected_modules(arch, hidden, "bwd", False, rows=rows, w_dtype=w)
            == eager
        )
        captured = loader.selected_modules(
            arch, hidden, "bwd", False, rows=rows, w_dtype=w, captured=True
        )
        inside = any(above < rows <= at_most for above, at_most in windows)
        if inside:
            assert captured == _graph(arch, hidden, w, rows), label
            assert captured and not set(captured) & set(eager), label
            mains = [n for n in captured if loader.MODULES[n]["role"] != "bwd_reduce"]
            assert len(mains) == 1, label
            library = loader.MODULES[mains[0]]["library"]
            assert any(
                above < rows <= at_most and lib == library
                for above, at_most, lib in windows_table.GRAPH_WINDOWS[arch][route]
            ), label
        else:
            assert captured == eager, label
    # a residual call has no graph window
    for residual_route in loader.ROUTES[arch]:
        if residual_route.startswith("bwd") and "_residual_" in residual_route:
            h, _residual, wd = _route(residual_route)
            assert loader.graph_route_modules(arch, h, "bwd", True, wd) == ()


class _Device:
    """The device functions of the package faked for one architecture: every
    launch appends its module name to ``launched``, the capture query answers
    ``capturing`` and counts its calls in ``queries``, and the area at rest
    (which asks nothing here) appends the capture state it is given to
    ``areas``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, arch: str) -> None:
        self.launched: list[str] = []
        self.queries = 0
        self.capturing = False
        self.areas: list = []
        capability = min(c for c, a in loader.ARCH_BY_CAPABILITY.items() if a == arch)

        def load(name: str, module_arch: str):
            return types.SimpleNamespace(run=lambda *args: self.launched.append(name))

        def sm_count(device_index: int) -> int:
            return BOARD_SMS[arch]

        def device_arch(device_index: int) -> str:
            return arch

        @contextlib.contextmanager
        def use_torch_stream():
            yield

        def capturing() -> bool:
            self.queries += 1
            return self.capturing

        def area(device, residue=0, nbytes=None, capturing=None):
            self.areas.append(capturing)
            return torch.zeros(nbytes or loader.COUNTERS_BYTES, dtype=torch.uint8)

        for attr, fake in (
            ("sm_count", sm_count),
            ("device_arch", device_arch),
            ("load", load),
        ):
            monkeypatch.setattr(loader, attr, fake)
            monkeypatch.setattr(pkg, f"_{attr.upper()}", fake)
        monkeypatch.setattr(
            loader, "tvm_ffi", types.SimpleNamespace(use_torch_stream=use_torch_stream)
        )
        monkeypatch.setattr(pkg, "_device_arch", lambda device: arch)
        monkeypatch.setattr(pkg, "_device_capability", lambda device: capability)
        monkeypatch.setattr(pkg, "_device_index", lambda device: 0)
        monkeypatch.setattr(pkg, "_capability", lambda index: capability)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
        monkeypatch.setattr(pkg, "_quiescent_area", area)


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch):
    made: list[_Device] = []

    def make(arch: str) -> _Device:
        made.append(_Device(monkeypatch, arch))
        return made[-1]

    yield make
    pkg._launch_plan.cache_clear()
    pkg._backward_plan.cache_clear()


def _inputs(hidden: int, w: str, rows: int, residual: bool = False) -> dict:
    return {
        "g": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "x": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "w": torch.ones((hidden,), dtype=W_DTYPES[w]),
        "rstd": torch.ones((rows,), dtype=torch.float32),
        "g_residual": torch.zeros((rows, hidden), dtype=torch.bfloat16)
        if residual
        else None,
    }


def _cpu_workspace(nbytes: int) -> torch.Tensor:
    """``nbytes`` zeroed CPU bytes from a 256-byte aligned address, as the
    package requires of a workspace (a CPU allocation need not start at one)."""
    block = torch.zeros(nbytes + 256, dtype=torch.uint8)
    skip = -block.data_ptr() % 256
    return block[skip : skip + nbytes]


def _call(fake: _Device, inputs: dict, *, capturing: bool, workspace=None):
    fake.launched.clear()
    fake.capturing = capturing
    pkg.cake_rmsnorm_nondet_train_backward(
        inputs["g"],
        inputs["x"],
        inputs["w"],
        inputs["rstd"],
        g_residual=inputs["g_residual"],
        workspace=workspace,
    )
    return tuple(fake.launched)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", loader.ARCHES)
def test_a_captured_natural_backward_launches_the_graph_records(
    arch: str, device
) -> None:
    fake = device(arch)
    checked = graphs = 0
    for shape_arch, hidden, w in _shapes():
        if shape_arch != arch:
            continue
        for rows in ROWS:
            inputs = _inputs(hidden, w, rows)
            eager = _eager(arch, hidden, w, rows)
            graph = _graph(arch, hidden, w, rows)
            label = (arch, hidden, w, rows)
            before = fake.queries
            assert _call(fake, inputs, capturing=False) == eager, label
            # the route's capture query runs only for a call shape with a graph window
            assert fake.queries - before == (1 if graph else 0), label
            assert _call(fake, inputs, capturing=True) == (graph or eager), label
            nbytes = pkg.cake_rmsnorm_nondet_train_backward_workspace_bytes(
                rows, hidden, torch.device("cpu")
            )
            workspace = _cpu_workspace(nbytes)
            assert _call(fake, inputs, capturing=True, workspace=workspace) == eager, (
                label
            )
            checked += 1
            graphs += bool(graph)
    for route in loader.ROUTES[arch]:
        if route.startswith("bwd") and "_residual_" in route:
            hidden, _residual, w = _route(route)
            for rows in (1, 65):
                inputs = _inputs(hidden, w, rows, residual=True)
                eager = _eager(arch, hidden, w, rows, residual=True)
                assert _call(fake, inputs, capturing=True) == eager, (arch, route, rows)
                checked += 1
    assert checked
    assert bool(graphs) == (arch in GRAPH_WINDOWS), (arch, graphs)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(GRAPH_WINDOWS))
def test_the_autograd_backward_under_capture_launches_the_graph_records(
    arch: str, device
) -> None:
    fake = device(arch)
    for rows in (1, 65, 2048):
        x = torch.zeros((rows, 2048), dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones((2048,), dtype=torch.bfloat16, requires_grad=True)
        y = pkg.CakeRMSNormNondetFunction.apply(x, w, 1e-6)
        graph = _graph(arch, 2048, "bf16", rows)
        for capturing in (True, False):
            fake.launched.clear()
            fake.capturing = capturing
            torch.autograd.grad(y, (x, w), torch.zeros_like(y), retain_graph=True)
            want = graph if capturing and graph else _eager(arch, 2048, "bf16", rows)
            assert tuple(fake.launched) == want, (arch, rows, capturing)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", loader.ARCHES)
def test_the_backward_plan_flags_exactly_the_graph_windows(arch: str, device) -> None:
    """The backward plan's ``graph`` item, at one token and at both edges of
    every window and every graph window of every backward route of ``arch``:
    true exactly where a graph record of the route admits the token count
    (never for a residual route), so only such a call queries the capture
    state to choose its modules."""
    device(arch)
    token = pkg._registry_token()
    checked = flagged = 0
    for route in sorted(loader.ROUTES[arch]):
        if not route.startswith("bwd"):
            continue
        hidden, residual, w = _route(route)
        rows = {1}
        for above, at_most, _library in loader.program_windows(
            arch, hidden, "bwd", residual, w
        ):
            rows |= {above + 1, 2 * above + 2 if at_most is None else int(at_most)}
        if not residual:
            for above, at_most, _library in loader.graph_windows(
                arch, hidden, "bwd", residual, w
            ):
                rows |= {above, above + 1, at_most, at_most + 1}
        for count in sorted(each for each in rows if each > 0):
            plan = pkg._backward_plan(0, arch, hidden, residual, w, count, token)
            want = not residual and bool(_graph(arch, hidden, w, count))
            assert plan[3] is want, (arch, route, count)
            checked += 1
            flagged += want
    assert checked and bool(flagged) == (arch in GRAPH_WINDOWS), (arch, flagged)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", loader.ARCHES)
def test_the_capture_state_is_queried_only_in_the_graph_windows(
    arch: str, device
) -> None:
    """With the device functions faked (the area at rest records the capture
    state it is given and asks nothing): a forward call never queries it; a
    backward call given no workspace and no ``g_residual`` queries it once
    inside a graph window, eager or captured, and hands the answer to its
    area; any other call given no workspace hands the area None (the area
    then asks once), so a backward call given no workspace queries it once in
    all; a call given a workspace never queries it and binds no area.  Every
    call asks for its backward plan with the arguments of its call shape
    alone; a captured call inside a graph window asks once more, with the
    capture flag, and no other call does."""
    fake = device(arch)
    plan = pkg._backward_plan
    asked: list[tuple] = []

    def recording(*args):
        asked.append(args)
        return plan(*args)

    def check(inputs, graph, label, *, workspace=None) -> None:
        for capturing in (False, True):
            queries, start, bound = fake.queries, len(asked), len(fake.areas)
            _call(fake, inputs, capturing=capturing, workspace=workspace)
            natural = workspace is None and inputs["g_residual"] is None
            want = 1 if natural and graph else 0
            assert fake.queries - queries == want, (label, capturing)
            # the area is given the route's answer, or None (it asks itself)
            given = [capturing] if natural and graph else [None]
            areas = fake.areas[bound:]
            assert areas == ([] if workspace is not None else given), (label, capturing)
            total = fake.queries - queries + areas.count(None)
            assert total == (0 if workspace is not None else 1), (label, capturing)
            flags = [len(args) == 8 and args[7] is True for args in asked[start:]]
            more = [True] if capturing and natural and graph else []
            assert flags == [False, *more], (label, capturing, asked[start:])

    checked = 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pkg, "_backward_plan", recording)
        for shape_arch, hidden, w in _shapes():
            if shape_arch != arch:
                continue
            for rows in ROWS:
                inputs = _inputs(hidden, w, rows)
                graph = bool(_graph(arch, hidden, w, rows))
                label = (arch, hidden, w, rows)
                if loader.route_key(hidden, "fwd", False, w) in loader.ROUTES[arch]:
                    queries = fake.queries
                    pkg.cake_rmsnorm_nondet_train_forward(
                        inputs["x"], inputs["w"], 1e-6
                    )
                    assert fake.queries == queries, (label, "forward")
                check(inputs, graph, label)
                nbytes = pkg.cake_rmsnorm_nondet_train_backward_workspace_bytes(
                    rows, hidden, torch.device("cpu")
                )
                workspace = _cpu_workspace(nbytes)
                check(inputs, graph, (*label, "workspace"), workspace=workspace)
                checked += 1
        for route in loader.ROUTES[arch]:
            if route.startswith("bwd") and "_residual_" in route:
                hidden, _residual, w = _route(route)
                for rows in (1, 65):
                    inputs = _inputs(hidden, w, rows, residual=True)
                    check(inputs, False, (arch, route, rows))
                    checked += 1
    assert checked, arch


@pytest.mark.cpu_only
def test_the_area_at_rest_queries_the_capture_state_only_when_not_given_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The area at rest of a call given no workspace (``_quiescent_area``),
    with the capture query counted and the capture area and the eager reserve
    faked: given the capture state, it asks nothing and takes the capture's
    area (True) or the stream's path (False); given None, it asks once and
    follows the answer."""
    queries: list[bool] = []
    answer = [False]

    class _Eager(Exception):
        pass

    def capturing() -> bool:
        queries.append(answer[0])
        return answer[0]

    def capture_area(index, device, residue, nbytes):
        return "capture"

    def refill(index, device, residue, nbytes):
        raise _Eager

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    monkeypatch.setattr(pkg, "_device_index", lambda device: 0)
    monkeypatch.setattr(pkg, "_capture_area", capture_area)
    monkeypatch.setattr(pkg, "_refill_reserve", refill)
    cpu = torch.device("cpu")
    for given, state, want in (
        (True, False, "capture"),
        (False, True, "eager"),
        (None, True, "capture"),
        (None, False, "eager"),
    ):
        answer[0] = state
        before = len(queries)
        try:
            got = pkg._quiescent_area(cpu, 0, loader.COUNTERS_BYTES, capturing=given)
        except _Eager:
            got = "eager"
        assert got == want, (given, state)
        assert len(queries) - before == (1 if given is None else 0), (given, state)


def _device_arch_or_skip() -> str:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    arch = loader.arch_for_capability(tuple(torch.cuda.get_device_capability(0)))
    if arch is None:
        pytest.skip("no exported route on this device")
    if arch not in GRAPH_WINDOWS:
        pytest.skip(f"no graph window on {arch}")
    return arch


@pytest.fixture
def no_determinism():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _device_inputs(hidden: int, w: str, rows: int, seed: int) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(
            *shape, generator=generator, device="cuda", dtype=torch.float32
        ).to(torch.bfloat16)

    x = randn(rows, hidden)
    weight = (1.0 + 0.1 * randn(hidden).float()).to(torch.bfloat16).to(W_DTYPES[w])
    _y, rstd = pkg.cake_rmsnorm_nondet_train_forward(x, weight, 1e-6)
    return {"g": randn(rows, hidden), "x": x, "w": weight, "rstd": rstd}


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    return got.shape == want.shape and torch.equal(_bits(got), _bits(want))


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch):
    """The module names the calls launch (through ``run_module``)."""
    names: list[str] = []
    run_module = loader.run_module

    def recording(name, values, *, rows, device_index):
        names.append(name)
        return run_module(name, values, rows=rows, device_index=device_index)

    monkeypatch.setattr(loader, "run_module", recording)
    yield names


def test_graph_captured_backwards_run_the_graph_windows(
    no_determinism, launched
) -> None:
    arch = _device_arch_or_skip()
    checked = 0
    for route, spans in windows_table.GRAPH_WINDOWS[arch].items():
        hidden, _residual, w = _route(route)
        for above, at_most, library in spans:
            for rows in sorted({above + 1, at_most}):
                inputs = _device_inputs(hidden, w, rows, 7 * rows + hidden)
                args = (inputs["g"], inputs["x"], inputs["w"], inputs["rstd"])
                backward = pkg.cake_rmsnorm_nondet_train_backward
                dx0, _dw0 = backward(*args)
                if library in DET_DX_LIBS:
                    dx0 = None  # another dx order than the eager call's program
                for _ in range(2):  # the stream's area and a ready reserve
                    backward(*args)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                side = torch.cuda.Stream()
                launched.clear()
                with torch.cuda.graph(graph, stream=side):
                    dx, dw = backward(*args)
                captured = tuple(launched)
                replays = []
                for _ in range(3):
                    graph.replay()
                    torch.cuda.synchronize()
                    replays.append((dx.clone(), dw.clone()))
                label = (arch, route, rows, library)
                for dx_r, dw_r in replays:
                    assert dx0 is None or _same(dx_r, dx0), label
                    if library not in REPLICA_LIBS:
                        assert _same(dw_r, replays[0][1]), label
                assert captured == _graph(arch, hidden, w, rows), (label, captured)
                assert any(
                    loader.MODULES[name]["library"] == library for name in captured
                ), label
                checked += 1
    assert checked, arch


def test_the_autograd_backward_captured_in_a_graph_runs_the_graph_window(
    no_determinism, launched
) -> None:
    arch = _device_arch_or_skip()
    spans = windows_table.GRAPH_WINDOWS[arch]["bwd_h2048"]
    for above, _at_most, library in spans:
        rows = above + 1
        inputs = _device_inputs(2048, "bf16", rows, 11 * rows)
        g = inputs["g"]
        # The forward, the eager reference and the warm-up run on the stream
        # that captures the backward, as torch asks of a captured backward.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            x = inputs["x"].clone().requires_grad_()
            w = inputs["w"].clone().requires_grad_()
            y = pkg.CakeRMSNormNondetFunction.apply(x, w, 1e-6)
            dx0, _dw0 = torch.autograd.grad(y, (x, w), g, retain_graph=True)
            for _ in range(2):
                torch.autograd.grad(y, (x, w), g, retain_graph=True)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        launched.clear()
        with torch.cuda.graph(graph, stream=side):
            dx, _dw = torch.autograd.grad(y, (x, w), g, retain_graph=True)
        captured = tuple(launched)
        graph.replay()
        torch.cuda.synchronize()
        assert _same(dx, dx0), (arch, rows, library)
        assert captured == _graph(arch, 2048, "bf16", rows), (arch, rows, captured)


def test_graph_window_replica_outputs_meet_the_naive_tier(
    no_determinism, launched, record_property
) -> None:
    """In each H = 1280 graph window of the device, a natural backward
    captured in a CUDA graph launches the graph record; on every draw (its
    inputs copied into the static inputs, the graph replayed) its ``dx`` is the
    eager call's bit for bit, and over the draws its ``dx`` and ``dw`` meet the
    naive BF16 tier."""
    arch = _device_arch_or_skip()
    spans = {
        route: windows
        for route, windows in windows_table.GRAPH_WINDOWS[arch].items()
        if _route(route)[0] == 1280
    }
    if not spans:
        pytest.skip(f"no H = 1280 graph window on {arch}")
    backward = pkg.cake_rmsnorm_nondet_train_backward
    for route, windows in spans.items():
        hidden, _residual, w = _route(route)
        for above, at_most, library in windows:
            mid = {8192} if above < 8192 <= at_most else set()
            for rows in sorted({above + 1, at_most} | mid):
                label = (arch, route, rows, library)
                check = ref.Draws(f"graph window {arch} {route} T={rows}")
                static = _device_inputs(hidden, w, rows, 13 * rows + hidden)
                args = (static["g"], static["x"], static["w"], static["rstd"])
                for _ in range(2):  # the stream's area and a ready reserve
                    backward(*args)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                side = torch.cuda.Stream()
                launched.clear()
                with torch.cuda.graph(graph, stream=side):
                    dx, dw = backward(*args)
                captured = tuple(launched)
                assert captured == _graph(arch, hidden, w, rows), (label, captured)
                assert any(
                    loader.MODULES[name]["library"] == library for name in captured
                ), label
                for draw in range(check.draws):
                    if draw:
                        seed = 13 * rows + hidden + 7919 * draw
                        fresh = _device_inputs(hidden, w, rows, seed)
                        for key in ("g", "x", "w", "rstd"):
                            static[key].copy_(fresh[key])
                    dx0, _dw0 = backward(*args)
                    graph.replay()
                    torch.cuda.synchronize()
                    if library not in DET_DX_LIBS:
                        assert _same(dx, dx0), (label, draw)
                    outputs = {"dx": dx, "dw": dw}
                    check.backward(draw, outputs, *args, 1e-6)
                check.check(record_property)
