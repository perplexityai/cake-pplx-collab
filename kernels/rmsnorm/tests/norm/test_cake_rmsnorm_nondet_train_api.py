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

Tests of the public surface of the Cake fused BF16 RMSNorm training
package with the non-deterministic weight gradient: the
``cake_pplx.cake_rmsnorm_nondet_train`` facade (the only way to reach it), the absent
``deterministic`` keyword (the mode is part of the name only; passing it is
Python's ``TypeError``), the interplay with
``torch.use_deterministic_algorithms`` (only the backward and the autograd
backward alert: ``RuntimeError``; with ``warn_only``, one warning naming the
det entry point, then this package's kernels), the standalone import of the
backend, the workspace contract (one buffer serves any sequence of layouts and
is at rest after every call; the package's allocator places it at a fast
address for H = 128; given none, a backward fills no workspace and allocates
only a pair's partial rows), the one-kernel launch of a single-kernel window and the N-D autograd
gradients.  Every output a test here computes meets the
naive PyTorch BF16 tier over the draws (no tolerance: its error against an FP64
oracle beside the naive's, ``tests/norm/test_helpers/
cake_rmsnorm_train_reference.py``); the tests never compare this package with
the deterministic one.  The names of both packages and the old names that fail
at import are ``test_cake_rmsnorm_det_train_names.py``'s; the numerical
contract of the kernels is ``test_cake_rmsnorm_nondet_train.py``'s.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
import warnings
from typing import Optional

import pytest
import torch

import cake_pplx.cake_rmsnorm_nondet_train
import cake_pplx.cake_rmsnorm_det_train as det
import cake_pplx._backends as cake_namespace
import cake_pplx._backends.cake_rmsnorm_nondet_train as backend
from cake_pplx.cake_rmsnorm_nondet_train import (
    CakeRMSNormNondetFunction,
    cake_rmsnorm_nondet,
    cake_rmsnorm_nondet_train_backward,
    cake_rmsnorm_nondet_train_backward_workspace,
    cake_rmsnorm_nondet_train_backward_workspace_bytes,
    cake_rmsnorm_nondet_train_forward,
    is_cake_rmsnorm_nondet_train_supported,
)
from cake_pplx._backends.cake_rmsnorm_nondet_train import cake_jit as loader
from tests.cake.test_helpers.cake_jit_warmup import build_jit_specs
from tests.norm.test_helpers import cake_rmsnorm_train_reference as ref

SUPPORTED_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
WIDTHS = (
    (6144, 1e-5),
    (4096, 1e-5),
    (2048, 1e-6),
    (1536, 1e-6),
    (1280, 1e-20),
    (1024, 1e-6),
    (512, 1e-6),
    (128, 1e-20),
)
HIDDEN_SIZES = tuple(hidden for hidden, _eps in WIDTHS)
EPS = {hidden: eps for hidden, eps in WIDTHS}
SEED = 8066
ENTRY_POINTS = (
    cake_rmsnorm_nondet_train_forward,
    cake_rmsnorm_nondet_train_backward,
    cake_rmsnorm_nondet_train_backward_workspace,
    cake_rmsnorm_nondet_train_backward_workspace_bytes,
    cake_rmsnorm_nondet,
    is_cake_rmsnorm_nondet_train_supported,
)


def _device() -> torch.device:
    return torch.device("cuda:0")


def get_compute_capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def _supported() -> bool:
    return (
        torch.cuda.is_available()
        and get_compute_capability(_device()) in SUPPORTED_CAPABILITIES
        and is_cake_rmsnorm_nondet_train_supported(_device())
    )


requires_device = pytest.mark.skipif(
    not _supported(),
    reason="cake_rmsnorm_nondet_train needs an SM100 / SM103 / SM107 device with exported routes",
)


@pytest.fixture(scope="module")
def warmup_jit():
    if _supported():
        arch = loader.arch_for_capability(get_compute_capability(_device()))
        build_jit_specs(loader.specs_for_arch(arch))
    yield


@pytest.fixture
def no_determinism():
    """Run with ``torch.use_deterministic_algorithms`` off and restore the caller's setting."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture
def restore_determinism():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _randn(*shape: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(
        *shape, dtype=torch.float32, device=_device(), generator=generator
    ).to(torch.bfloat16)


def _skip_unless_hidden(hidden: int) -> None:
    if not is_cake_rmsnorm_nondet_train_supported(_device(), hidden):
        pytest.skip(f"hidden={hidden} has no exported route on this device")


def _package_warnings(caught) -> list[str]:
    """The warnings of this package among ``caught``."""
    return [
        str(item.message)
        for item in caught
        if "cake_pplx.cake_rmsnorm_nondet_train." in str(item.message)
    ]


def _names(text: str, name: str) -> bool:
    """Whether ``text`` names ``name`` itself, not a longer name it begins
    (``cake_rmsnorm_det`` begins ``cake_rmsnorm_det_train_backward``)."""
    return re.search(rf"{re.escape(name)}\b", text) is not None


# --------------------------------------------------------------------------- the surface (no device)


def test_entry_points_are_reached_through_the_module_only() -> None:
    module = cake_pplx.cake_rmsnorm_nondet_train
    assert module.cake_rmsnorm_nondet is cake_rmsnorm_nondet
    assert module.cake_rmsnorm_nondet_train_forward is cake_rmsnorm_nondet_train_forward
    assert (
        module.cake_rmsnorm_nondet_train_backward is cake_rmsnorm_nondet_train_backward
    )
    assert (
        module.cake_rmsnorm_nondet_train_backward_workspace_bytes
        is cake_rmsnorm_nondet_train_backward_workspace_bytes
    )
    assert module.CakeRMSNormNondetFunction is CakeRMSNormNondetFunction
    # the cake_pplx namespace binds none of these names
    for name in (
        "cake_rmsnorm_nondet",
        "cake_rmsnorm_nondet_train_forward",
        "cake_rmsnorm_nondet_train_backward",
        "cake_rmsnorm_nondet_train_backward_workspace_bytes",
        "CakeRMSNormNondetFunction",
    ):
        assert not hasattr(cake_pplx, name), name
    assert cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det is det.cake_rmsnorm_det
    assert cake_pplx.cake_rmsnorm_det_train.CakeRMSNormDetFunction is det.CakeRMSNormDetFunction


@pytest.mark.parametrize("entry", ENTRY_POINTS, ids=lambda f: f.__name__)
def test_no_entry_point_takes_a_deterministic_keyword(entry) -> None:
    """The mode is part of the name only: no entry point (nor the autograd
    function's forward) has a ``deterministic`` parameter, and
    ``cake_rmsnorm_nondet`` keeps its call shape ``(x, w, eps, residual)``."""
    assert "deterministic" not in inspect.signature(entry).parameters
    forward = inspect.signature(CakeRMSNormNondetFunction.forward).parameters
    assert list(forward) == ["ctx", "x", "w", "eps", "residual"]
    assert list(inspect.signature(cake_rmsnorm_nondet).parameters) == [
        "x",
        "w",
        "eps",
        "residual",
    ]


def _cpu_tensors():
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    w = torch.ones(512, dtype=torch.bfloat16)
    rstd = torch.ones(4, dtype=torch.float32)
    return x, w, rstd


@pytest.mark.parametrize("mode", ["strict", "warn_only"])
@pytest.mark.parametrize("feature", ["plain", "nd", "w32"])
def test_only_the_backward_consults_deterministic_algorithms(
    feature: str, mode: str, restore_determinism
) -> None:
    """``torch.use_deterministic_algorithms(True)`` alerts only before work whose
    result can vary from run to run.  The forward and the autograd forward never
    alert: they run this package's path (here: CPU tensors, refused by this
    package's own CUDA check, no warning).  The backward always alerts:
    ``RuntimeError`` naming the det backward before any device query, or, with
    ``warn_only=True``, one ``UserWarning`` naming it, then this package's
    backward -- also for N-D inputs and FP32 weights (no det fallback, no other
    error)."""
    x, w, rstd = _cpu_tensors()
    if feature == "nd":
        x = x.view(2, 2, 512)
        rstd = rstd.view(2, 2)
    elif feature == "w32":
        w = w.float()
    torch.use_deterministic_algorithms(True, warn_only=mode == "warn_only")
    for run in (
        lambda: cake_rmsnorm_nondet_train_forward(x, w, 1e-6),
        lambda: cake_rmsnorm_nondet(x, w, 1e-6),
        lambda: CakeRMSNormNondetFunction.apply(x, w, 1e-6, None),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="CUDA"):
                run()
        assert _package_warnings(caught) == []
    det_name = "cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det_train_backward"
    if mode == "strict":
        with pytest.raises(RuntimeError) as info:
            cake_rmsnorm_nondet_train_backward(x, x, w, rstd)
        assert _names(str(info.value), det_name), str(info.value)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="CUDA"):
            cake_rmsnorm_nondet_train_backward(x, x, w, rstd)
    messages = _package_warnings(caught)
    assert len(messages) == 1, messages
    assert _names(messages[0], det_name), messages[0]
    assert "running this package's kernels" in messages[0]


@pytest.mark.parametrize("entry", ["cake_rmsnorm_nondet", "CakeRMSNormNondetFunction"])
@pytest.mark.parametrize("mode", ["strict", "warn_only"])
def test_autograd_backward_consults_deterministic_algorithms_when_it_runs(
    mode: str, entry: str, monkeypatch: pytest.MonkeyPatch, restore_determinism
) -> None:
    """The autograd forward does not consult
    ``torch.use_deterministic_algorithms``; its backward does when it runs:
    ``RuntimeError`` naming ``cake_rmsnorm_det`` before this package's backward,
    or, with ``warn_only=True``, one ``UserWarning`` naming it, then this
    package's backward.  This package's forward and backward are stubbed (no
    device needed)."""
    calls: list[tuple[int, ...]] = []

    def fake_forward(x, w, eps, *, residual, out, rstd, residual_out):
        return x.clone(), torch.ones(x.shape[0], dtype=torch.float32)

    def fake_backward(g, x, w, rstd, *, g_residual, workspace, dx, dw):
        calls.append(tuple(g.shape))
        return torch.zeros_like(x), torch.zeros(w.shape[0], dtype=torch.float32)

    monkeypatch.setattr(backend, "_forward", fake_forward)
    monkeypatch.setattr(backend, "_backward", fake_backward)
    x, w, _rstd = _cpu_tensors()
    xa = x.clone().requires_grad_(True)
    wa = w.clone().requires_grad_(True)
    torch.use_deterministic_algorithms(True, warn_only=mode == "warn_only")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if entry == "cake_rmsnorm_nondet":
            y = cake_rmsnorm_nondet(xa, wa, 1e-6)
        else:
            y = CakeRMSNormNondetFunction.apply(xa, wa, 1e-6, None)
    assert _package_warnings(caught) == []
    det_name = "cake_pplx.cake_rmsnorm_det_train.cake_rmsnorm_det"
    if mode == "strict":
        with pytest.raises(RuntimeError) as info:
            y.backward(torch.ones_like(y))
        assert _names(str(info.value), det_name), str(info.value)
        assert calls == []
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y.backward(torch.ones_like(y))
    messages = _package_warnings(caught)
    assert len(messages) == 1, messages
    assert _names(messages[0], det_name), messages[0]
    assert "running this package's kernels" in messages[0]
    assert calls == [tuple(x.shape)]
    assert wa.grad is not None and wa.grad.dtype == w.dtype


@pytest.mark.parametrize("mode", ["strict", "warn_only"])
def test_workspace_helpers_and_support_query_ignore_deterministic_algorithms(
    mode: str, restore_determinism
) -> None:
    """The workspace helpers and the support query do not consult
    ``torch.use_deterministic_algorithms``: no warning, no ``RuntimeError``
    (here: CPU, so the helpers reach this package's CUDA check)."""
    torch.use_deterministic_algorithms(True, warn_only=mode == "warn_only")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert is_cake_rmsnorm_nondet_train_supported("cpu", 512) is False
        assert is_cake_rmsnorm_nondet_train_supported("cpu") is False
        with pytest.raises(ValueError, match="CUDA"):
            cake_rmsnorm_nondet_train_backward_workspace_bytes(4, 512, "cpu")
        with pytest.raises(ValueError, match="CUDA"):
            cake_rmsnorm_nondet_train_backward_workspace(4, 512, "cpu")
    assert _package_warnings(caught) == []


def test_backend_never_needs_the_det_package(
    monkeypatch: pytest.MonkeyPatch, no_determinism
) -> None:
    """The backend imports and runs on its own (a vendored copy has no det
    sibling): no import of the det package anywhere in its source, and with
    the det package unimportable every entry point behaves as before -- the
    calls reach this package's own checks and a ``deterministic`` keyword is
    still Python's ``TypeError``."""
    tree = ast.parse(inspect.getsource(backend))
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and "cake_rmsnorm_det_train" in ast.unparse(node)
    ]
    assert imports == []
    monkeypatch.delattr(cake_namespace, "cake_rmsnorm_det_train", raising=False)
    monkeypatch.setitem(
        sys.modules, "cake_pplx._backends.cake_rmsnorm_det_train", None
    )
    x, w, rstd = _cpu_tensors()
    assert is_cake_rmsnorm_nondet_train_supported("cpu", 512) is False
    with pytest.raises(ValueError, match="CUDA"):
        cake_rmsnorm_nondet_train_forward(x, w, 1e-6)
    with pytest.raises(ValueError, match="CUDA"):
        cake_rmsnorm_nondet_train_backward(x, x, w, rstd)
    for value in (True, False):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            cake_rmsnorm_nondet_train_forward(x, w, 1e-6, deterministic=value)


# --------------------------------------------------------------------------- on the device


@requires_device
@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
def test_every_call_runs_this_package(
    hidden: int,
    warmup_jit,
    no_determinism,
    monkeypatch: pytest.MonkeyPatch,
    record_property,
) -> None:
    """Every call launches this package's modules, the same ones on a repeat
    with the same ``y``, ``rstd`` and ``dx`` bits (``dx`` is bitwise
    reproducible); the autograd wrapper returns that ``y`` and ``dx`` and the
    kernel's ``dw`` in the weight's dtype.  On every draw, both calls' outputs
    and the autograd ``dw`` meet the naive PyTorch BF16 tier."""
    _skip_unless_hidden(hidden)
    eps = EPS[hidden]
    launched: list[str] = []
    run_module = loader.run_module

    def spy(name, values, *, rows, device_index):
        launched.append(name)
        return run_module(name, values, rows=rows, device_index=device_index)

    monkeypatch.setattr(loader, "run_module", spy)
    check = ref.Draws(f"hidden={hidden}")
    for draw in range(check.draws):
        generator = torch.Generator(device=_device()).manual_seed(
            ref.draw_seed(SEED + hidden, draw)
        )
        x = _randn(129, hidden, generator=generator)
        g = _randn(129, hidden, generator=generator)
        w = _randn(hidden, generator=generator)
        launched.clear()
        y, rstd = cake_rmsnorm_nondet_train_forward(x, w, eps)
        dx, dw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd)
        first = list(launched)
        launched.clear()
        y_nd, rstd_nd = cake_rmsnorm_nondet_train_forward(x, w, eps)
        dx_nd, dw_nd = cake_rmsnorm_nondet_train_backward(g, x, w, rstd)
        assert first == launched and all(name in loader.MODULES for name in first)
        assert torch.equal(y, y_nd) and torch.equal(rstd, rstd_nd)
        assert torch.equal(dx, dx_nd)
        xa = x.clone().requires_grad_(True)
        wa = w.clone().requires_grad_(True)
        launched.clear()
        ya = cake_rmsnorm_nondet(xa, wa, eps)
        assert torch.equal(ya, y)
        ya.backward(g)
        assert launched == first, launched
        assert torch.equal(xa.grad, dx)
        assert wa.grad.dtype == w.dtype
        oracle = ref.oracle_forward(x, w, eps)
        oracle.update(ref.oracle_backward(g, x, w, rstd))
        naive = ref.naive_forward(x, w, eps)
        naive.update(ref.naive_backward(g, x, w, rstd, eps))
        for outputs in ((y, rstd, dx, dw), (y_nd, rstd_nd, dx_nd, dw_nd)):
            check.add(
                draw, dict(zip(("y", "rstd", "dx", "dw"), outputs, strict=True)), oracle, naive
            )
        # the kernel's FP32 dw in the weight's dtype
        oracle["autograd dw"], naive["autograd dw"] = oracle["dw"], naive["dw"]
        check.add(draw, {"autograd dw": wa.grad}, oracle, naive)
    check.check(record_property)


@requires_device
@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
def test_nondet_calls_select_this_package(
    hidden: int,
    warmup_jit,
    no_determinism,
    monkeypatch: pytest.MonkeyPatch,
    record_property,
) -> None:
    """The nondet calls launch this package's modules (and no det module) --
    exactly the records the registry's windows select for the call: one
    forward, then one single backward kernel or a det pair's main kernel and
    dw reduce; on every draw the outputs meet the naive PyTorch BF16 tier."""
    _skip_unless_hidden(hidden)
    eps = EPS[hidden]
    launched: list[str] = []
    run_module = loader.run_module

    def spy(name, values, *, rows, device_index):
        launched.append(name)
        return run_module(name, values, rows=rows, device_index=device_index)

    monkeypatch.setattr(loader, "run_module", spy)
    arch = loader.device_arch(_device().index or 0)
    expected = [
        *loader.selected_modules(arch, hidden, "fwd", False, rows=257),
        *loader.selected_modules(arch, hidden, "bwd", False, rows=257),
    ]
    check = ref.Draws(f"hidden={hidden} rows=257")
    for draw in range(check.draws):
        generator = torch.Generator(device=_device()).manual_seed(
            ref.draw_seed(SEED + 7 * hidden, draw)
        )
        x = _randn(257, hidden, generator=generator)
        g = _randn(257, hidden, generator=generator)
        w = _randn(hidden, generator=generator)
        launched.clear()
        y, rstd = cake_rmsnorm_nondet_train_forward(x, w, eps)
        dx, dw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd)
        assert launched and all(name in loader.MODULES for name in launched)
        assert launched == expected, launched
        owners = [
            loader.MODULES[name]["workspace_rule"]["kind"]
            for name in launched
            if loader.MODULES[name]["workspace_rule"] is not None
        ]
        assert len(owners) == 1 and len(launched) == (
            2 if owners[0] in ("claim_sum_f32", "claim_part_f32") else 3
        ), launched
        check.forward(draw, {"y": y, "rstd": rstd}, x, w, eps)
        check.backward(draw, {"dx": dx, "dw": dw}, g, x, w, rstd, eps)
    check.check(record_property)


def _at_rest(ws: torch.Tensor) -> bool:
    """The workspace's documented rest state after every call: every counter and
    FP32 sum zero -- every byte before the det pair's partial rows
    (``cake_jit.PAIR_ROWS_OFFSET``), which are scratch."""
    torch.cuda.synchronize()
    return not bool(ws[: loader.PAIR_ROWS_OFFSET].any())


def _generator(base: int, draw: int) -> torch.Generator:
    """The generator of draw ``draw`` of a case whose own seed is ``base``."""
    return torch.Generator(device=_device()).manual_seed(ref.draw_seed(base, draw))


@requires_device
def test_nondeterministic_workspace_serves_every_call_up_to_its_rows(
    no_determinism, record_property
) -> None:
    """The non-deterministic workspace of ``rows`` serves every backward call of
    its width of at most ``rows`` tokens without a host write and is at rest
    after each call (every draw's calls on the one workspace; each call's ``dx``
    and ``dw`` meet the naive PyTorch BF16 tier over the draws); a width whose
    windows all run the single kernel needs the counters and its sums whatever
    ``rows``."""

    arch = loader.device_arch(_device().index or 0)
    judges: list[ref.Draws] = []
    for hidden in (512, 2048, 6144):
        if hidden not in loader.supported_hidden_sizes(arch):
            continue
        records = [
            loader.MODULES[name]
            for w_dtype in loader.weight_dtypes(arch, hidden, "bwd", False)
            for name in loader.route_modules(arch, hidden, "bwd", False, w_dtype)
            if loader.MODULES[name]["workspace_rule"] is not None
        ]
        if all(r["workspace_rule"]["kind"] == "claim_sum_f32" for r in records):
            sums = max(r["workspace_rule"]["sum_bytes"] for r in records)
            for rows in (0, 1, 12345, 65536):
                assert (
                    cake_rmsnorm_nondet_train_backward_workspace_bytes(
                        rows, hidden, _device()
                    )
                    == loader.SUMS_OFFSET + -(-sums // 256) * 256
                )
        for rows in (257, 4096):
            ws = cake_rmsnorm_nondet_train_backward_workspace(rows, hidden, _device())
            assert ws.dtype == torch.uint8 and not bool(ws.any())
            assert ws.numel() == cake_rmsnorm_nondet_train_backward_workspace_bytes(
                rows, hidden, _device()
            )
            checks = {
                tokens: ref.Draws(
                    f"hidden={hidden} rows={rows}", prefix=f"tokens={tokens} "
                )
                for tokens in (1, rows // 2, rows)
            }
            for draw in range(ref.DRAWS):
                generator = _generator(SEED + hidden + 7 * rows, draw)
                for tokens, check in checks.items():
                    x = _randn(tokens, hidden, generator=generator)
                    g = _randn(tokens, hidden, generator=generator)
                    w = _randn(hidden, generator=generator)
                    eps = EPS[hidden]
                    _y, rstd = cake_rmsnorm_nondet_train_forward(x, w, eps)
                    dx, dw = cake_rmsnorm_nondet_train_backward(
                        g, x, w, rstd, workspace=ws
                    )
                    assert _at_rest(ws), (hidden, rows, tokens, draw)
                    check.backward(draw, {"dx": dx, "dw": dw}, g, x, w, rstd, eps)
            judges += checks.values()
    ref.check_all(record_property, judges)


def _sequence(arch: str) -> list[tuple[int, bool, torch.dtype, int]]:
    """``(hidden, residual, w dtype, tokens)`` calls that change every layout
    parameter (R3 C1.4a: H6144 res -> H256 -> H2048 -> H6144 -> H6144 res, the
    FP32 weight where a route ships it), restricted to the device's routes."""
    wanted = [
        (6144, True, torch.bfloat16, 3000),
        (256, False, torch.bfloat16, 257),
        (2048, False, torch.bfloat16, 4096),
        (6144, False, torch.float32, 1),
        (6144, False, torch.bfloat16, 20000),
        (2048, False, torch.float32, 640),
        (6144, True, torch.bfloat16, 129),
    ]
    out = []
    for hidden, residual, w_dtype, tokens in wanted:
        token = "f32" if w_dtype == torch.float32 else "bf16"
        if hidden not in loader.supported_hidden_sizes(arch):
            continue
        if token not in loader.weight_dtypes(arch, hidden, "bwd", residual):
            continue
        out.append((hidden, residual, w_dtype, tokens))
    return out


def _sequence_judges(label: str, calls) -> list[ref.Draws]:
    """One judge per call of a sequence (``_sequence``)."""
    return [
        ref.Draws(
            label,
            prefix=f"{index}: hidden={hidden} residual={residual} "
            f"w={str(w_dtype).removeprefix('torch.')} tokens={tokens} ",
        )
        for index, (hidden, residual, w_dtype, tokens) in enumerate(calls)
    ]


def _call(hidden, residual, w_dtype, tokens, ws, generator, check, draw):
    """One forward and backward on ``ws``; the backward's ``dx`` and ``dw`` are
    draw ``draw`` of ``check``."""
    eps = EPS.get(hidden, 1e-6)
    x = _randn(tokens, hidden, generator=generator)
    g = _randn(tokens, hidden, generator=generator)
    # an FP32 weight holds a BF16 draw (the naive tier reads it exactly)
    w = (
        (1.0 + 0.1 * _randn(hidden, generator=generator).float())
        .to(torch.bfloat16)
        .to(w_dtype)
    )
    u = _randn(tokens, hidden, generator=generator) if residual else None
    gh = _randn(tokens, hidden, generator=generator) if residual else None
    outputs = cake_rmsnorm_nondet_train_forward(x, w, eps, residual=u)
    normalized = outputs[2] if residual else x
    rstd = outputs[1]
    dx, dw = cake_rmsnorm_nondet_train_backward(
        g, normalized, w, rstd, g_residual=gh, workspace=ws
    )
    check.backward(draw, {"dx": dx, "dw": dw}, g, normalized, w, rstd, eps, gh)


@requires_device
def test_one_workspace_serves_a_sequence_of_layouts(
    no_determinism, record_property
) -> None:
    """R3 C1.4a/c: ONE zeroed workspace, sized for the largest call, serves a
    sequence that changes the hidden size, residual flag, weight dtype and
    token count (so the kernel instance, its sums and its windows), once per
    draw: every call's ``dx`` and ``dw`` meet the naive PyTorch BF16 tier over
    the draws and the workspace is at rest after every call."""
    arch = loader.device_arch(_device().index or 0)
    calls = _sequence(arch)
    assert len({(h, r, d) for h, r, d, _t in calls}) >= 3, calls
    nbytes = max(
        cake_rmsnorm_nondet_train_backward_workspace_bytes(
            tokens, hidden, _device(), residual=residual
        )
        for hidden, residual, _d, tokens in calls
    )
    ws = torch.zeros(nbytes, dtype=torch.uint8, device=_device())
    checks = _sequence_judges("one workspace", calls)
    for draw in range(ref.DRAWS):
        generator = _generator(SEED + 41, draw)
        for check, (hidden, residual, w_dtype, tokens) in zip(checks, calls, strict=True):
            _call(hidden, residual, w_dtype, tokens, ws, generator, check, draw)
            assert _at_rest(ws), (hidden, residual, w_dtype, tokens, draw)
    ref.check_all(record_property, checks)


@requires_device
def test_a_stale_workspace_is_correct_after_the_fresh_form(
    no_determinism, record_property
) -> None:
    """R3 C1.4b: a workspace holding stale bytes of another layout (nonzero
    counters and sums) is correct after its documented fresh form -- zeroed
    once (``torch.zeros`` / ``ws.zero_()``) -- and stays at rest: every call's
    ``dx`` and ``dw`` meet the naive PyTorch BF16 tier over the draws."""
    arch = loader.device_arch(_device().index or 0)
    calls = _sequence(arch)
    nbytes = max(
        cake_rmsnorm_nondet_train_backward_workspace_bytes(
            tokens, hidden, _device(), residual=residual
        )
        for hidden, residual, _d, tokens in calls
    )
    ws = torch.empty(nbytes, dtype=torch.uint8, device=_device())
    checks = _sequence_judges("stale workspace", calls)
    for draw in range(ref.DRAWS):
        generator = _generator(SEED + 43, draw)
        for check, (hidden, residual, w_dtype, tokens) in zip(checks, calls, strict=True):
            ws.copy_(
                torch.randint(
                    1,
                    256,
                    (nbytes,),
                    dtype=torch.uint8,
                    device=_device(),
                    generator=generator,
                )
            )
            ws.zero_()  # the documented fresh form
            _call(hidden, residual, w_dtype, tokens, ws, generator, check, draw)
            assert _at_rest(ws), (hidden, residual, w_dtype, tokens, draw)
    ref.check_all(record_property, checks)


def _single_window(arch: str) -> tuple[int, bool, str, int] | None:
    """``(hidden, residual, w dtype token, tokens)`` inside one single-kernel
    window of ``arch``'s registry, or ``None``."""
    return _owner_window(arch, "claim_sum_f32")


def _owner_window(
    arch: str, kind: str, hidden: int | None = None
) -> tuple[int, bool, str, int] | None:
    """``(hidden, residual, w dtype token, tokens)`` inside one window of
    ``arch``'s registry (of width ``hidden`` when given) whose workspace owner
    has the workspace rule ``kind`` (``claim_sum_f32``: a single kernel;
    ``chunk_partials``: a deterministic pair), or ``None``: the first of
    :func:`_owner_windows`."""
    windows = _owner_windows(arch, kind, hidden)
    return windows[0] if windows else None


def _owner_windows(
    arch: str, kind: str, hidden: int | None = None
) -> list[tuple[int, bool, str, int]]:
    """``(hidden, residual, w dtype token, tokens)`` inside every window of
    ``arch``'s registry (of width ``hidden`` when given) whose workspace owner
    has the workspace rule ``kind``, in registry order (the backward routes,
    each route's windows in turn)."""
    windows = []
    for route, names in loader.ROUTES.get(arch, {}).items():
        if not route.startswith("bwd"):
            continue
        for name in names:
            record = loader.MODULES[name]
            rule = record["workspace_rule"]
            if rule is None or rule["kind"] != kind:
                continue
            if hidden is not None and int(record["hidden"]) != hidden:
                continue
            window = record["select_rule"]
            above = 0 if window is None else int(window["above"])
            at_most = None if window is None else window["at_most"]
            tokens = above + 1 if at_most is None else (above + 1 + int(at_most)) // 2
            residual = "_residual" in route
            token = "f32" if "_w32" in route else "bf16"
            windows.append((int(record["hidden"]), residual, token, tokens))
    return windows


@requires_device
def test_a_single_kernel_window_launches_exactly_one_kernel(no_determinism) -> None:
    """R3 C2: a backward call in a single-kernel window with an explicit
    workspace and preallocated outputs launches exactly one GPU activity -- one
    RMSNorm backward kernel, no dw reduce, memset or copy -- counted by the
    profiler, independently of the host's module selection.  An architecture
    whose every backward route is listed in ``DET_PAIR_ROUTES`` ships no single
    kernel to count."""
    from cake_pplx._backends.cake_rmsnorm_nondet_train import (
        cake_windows as windows,
    )
    from tests.cake.test_helpers.cake_profiler import cuda_kernel_names

    arch = loader.device_arch(_device().index or 0)
    found = _single_window(arch)
    if found is None:
        routes = [r for r in loader.ROUTES.get(arch, {}) if r.startswith("bwd")]
        if routes and set(routes) <= set(windows.DET_PAIR_ROUTES.get(arch, {})):
            pytest.skip(f"every backward route on {arch} is listed in DET_PAIR_ROUTES")
        pytest.fail(f"no single-kernel window is shipped on {arch}")
    hidden, residual, token, tokens = found
    w_dtype = torch.float32 if token == "f32" else torch.bfloat16
    generator = torch.Generator(device=_device()).manual_seed(SEED + 47)
    x = _randn(tokens, hidden, generator=generator)
    g = _randn(tokens, hidden, generator=generator)
    w = _randn(hidden, generator=generator).to(w_dtype)
    gh = _randn(tokens, hidden, generator=generator) if residual else None
    _y, rstd = cake_rmsnorm_nondet_train_forward(x, w, EPS.get(hidden, 1e-6))
    ws = cake_rmsnorm_nondet_train_backward_workspace(
        tokens, hidden, _device(), residual=residual
    )
    dx = torch.empty_like(x)
    dw = torch.empty(hidden, dtype=torch.float32, device=_device())

    def call():
        cake_rmsnorm_nondet_train_backward(
            g,
            x,
            w,
            rstd,
            g_residual=gh,
            workspace=ws,
            dx=dx,
            dw=dw,
        )

    call()
    torch.cuda.synchronize()
    # Every CUDA activity of the call, memsets and copies included, read
    # between sentinel kernels that prove the session kept the whole window (a
    # session can lose its device records; see tests.cake.test_helpers.cake_profiler).
    # When every session lost them, the workspace is still checked before the
    # launch count is skipped.
    lost = None
    try:
        names = cuda_kernel_names(call, exclude=())
    except pytest.skip.Exception as skipped:
        lost = skipped
    assert _at_rest(ws)
    if lost is not None:
        raise lost
    assert len(names) == 1, names
    assert "rmsnorm" in names[0] and "reduce" not in names[0], names


def _assert_placed(ws: torch.Tensor, nbytes: int, label) -> None:
    """``ws`` is a zeroed, contiguous 1-D ``uint8`` workspace on the device of
    exactly ``nbytes`` bytes that starts at the package's H = 128 placement
    address."""
    assert ws.dtype == torch.uint8 and ws.ndim == 1 and ws.is_contiguous(), label
    assert ws.device == _device(), (label, ws.device)
    assert ws.numel() == nbytes, (label, ws.numel(), nbytes)
    residue = ws.data_ptr() % backend._WORKSPACE_MODULUS
    assert residue == backend._WORKSPACE_RESIDUES[128], (label, hex(ws.data_ptr()))
    assert not bool(ws.any()), label


def _assert_unplaced(ws: torch.Tensor, nbytes: int, label) -> None:
    """``ws`` is a zeroed, contiguous 1-D ``uint8`` workspace on the device of
    exactly ``nbytes`` bytes that is its whole allocation (not shifted)."""
    assert ws.dtype == torch.uint8 and ws.ndim == 1 and ws.is_contiguous(), label
    assert ws.device == _device(), (label, ws.device)
    assert ws.numel() == nbytes, (label, ws.numel(), nbytes)
    assert ws.storage_offset() == 0, (label, ws.storage_offset())
    assert ws.untyped_storage().nbytes() == nbytes, label
    assert not bool(ws.any()), label


@requires_device
def test_the_package_allocator_places_only_the_h128_workspace() -> None:
    """The package's allocator returns a zeroed workspace of exactly
    :func:`cake_rmsnorm_nondet_train_backward_workspace_bytes` bytes.  For
    H = 128 (a single-kernel and a deterministic-pair window of the device's
    registry among others) it starts at an address of 256 modulo 1024
    (``_WORKSPACE_RESIDUES`` modulo ``_WORKSPACE_MODULUS``) whatever the address
    of the allocation under it; for every other width it is the allocation
    itself, not shifted.  So does the package's workspace helper for any
    size."""
    arch = loader.device_arch(_device().index or 0)
    widths = loader.supported_hidden_sizes(arch)
    if 128 not in widths:
        pytest.skip(f"hidden=128 has no exported route on {arch}")
    cases = [(128, False, tokens) for tokens in (257, 4096, 16384, 65536)]
    for kind in ("claim_sum_f32", "chunk_partials"):
        found = _owner_window(arch, kind, 128)
        if found is not None:
            hidden, residual, _token, tokens = found
            cases.append((hidden, residual, tokens))
    others = [
        (hidden, residual, tokens)
        for hidden, residual, tokens in (
            (512, False, 257),
            (2048, False, 4096),
            (6144, True, 3000),
            (6144, False, 65536),
        )
        if loader.weight_dtypes(arch, hidden, "bwd", residual)
    ]
    pads = []
    for index, (hidden, residual, tokens) in enumerate(cases + others):
        # move the allocation under the next workspace by a block or two
        pads.append(torch.empty(512 * (index % 3), dtype=torch.uint8, device=_device()))
        ws = cake_rmsnorm_nondet_train_backward_workspace(
            tokens, hidden, _device(), residual=residual
        )
        nbytes = cake_rmsnorm_nondet_train_backward_workspace_bytes(
            tokens, hidden, _device(), residual=residual
        )
        check = _assert_placed if hidden == 128 else _assert_unplaced
        check(ws, nbytes, (hidden, residual, tokens))
    for index, nbytes in enumerate((1, 256, 1000, 4096, 1 << 21)):
        pads.append(torch.empty(512 * (index % 3), dtype=torch.uint8, device=_device()))
        ws = backend._package_workspace(nbytes, _device(), 128)
        _assert_placed(ws, nbytes, (128, nbytes))
        for hidden in widths:
            if hidden != 128:
                ws = backend._package_workspace(nbytes, _device(), hidden)
                _assert_unplaced(ws, nbytes, (hidden, nbytes))


@requires_device
def test_a_placed_workspace_serves_a_sequence_like_a_zeroed_one(
    no_determinism, record_property
) -> None:
    """ONE workspace from the package's allocator serves a sequence of hidden
    128 backward calls whose token counts enter every window of the width's
    routes (both edges of each, single-kernel and deterministic-pair windows
    among them), the weight dtypes alternating, once per draw: it is at rest
    after every call, every call's ``dx`` is bitwise the ``dx`` of the same call
    on a fresh ``torch.zeros`` workspace of the call's own size, and the ``dx``
    and ``dw`` of both meet the naive PyTorch BF16 tier over the draws."""
    arch = loader.device_arch(_device().index or 0)
    hidden = 128
    if hidden not in loader.supported_hidden_sizes(arch):
        pytest.skip(f"hidden={hidden} has no exported route on {arch}")
    tokens_of = loader.weight_dtypes(arch, hidden, "bwd", False)
    edges = set()
    for token in tokens_of:
        for above, at_most, _library in ref.windows(
            loader, arch, hidden, "bwd", False, token
        ):
            edges.add(above + 1)
            if at_most is not None:
                edges.add(int(at_most))
    edges = sorted(edges)
    # largest, smallest, second largest, ...: every call changes the window
    order = [edges[i // 2] if i % 2 else edges[-1 - i // 2] for i in range(len(edges))]
    calls = [(token, tokens) for tokens in order for token in tokens_of]
    ws = cake_rmsnorm_nondet_train_backward_workspace(edges[-1], hidden, _device())

    def judges(label: str) -> list[ref.Draws]:
        return [
            ref.Draws(label, prefix=f"{index}: w={token} tokens={tokens} ")
            for index, (token, tokens) in enumerate(calls)
        ]

    placed, zeroed = judges("allocator workspace"), judges("zeroed workspace")
    eps = EPS[hidden]
    for draw in range(ref.DRAWS):
        generator = _generator(SEED + 53, draw)
        for (token, tokens), check, zero_check in zip(
            calls, placed, zeroed, strict=True
        ):
            x = _randn(tokens, hidden, generator=generator)
            g = _randn(tokens, hidden, generator=generator)
            # an FP32 weight holds a BF16 draw (the naive tier reads it exactly)
            w = (
                (1.0 + 0.1 * _randn(hidden, generator=generator).float())
                .to(torch.bfloat16)
                .to(ref.W_DTYPES[token])
            )
            _y, rstd = cake_rmsnorm_nondet_train_forward(x, w, eps)
            fresh = torch.zeros(
                cake_rmsnorm_nondet_train_backward_workspace_bytes(
                    tokens, hidden, _device()
                ),
                dtype=torch.uint8,
                device=_device(),
            )
            dx0, dw0 = cake_rmsnorm_nondet_train_backward(
                g, x, w, rstd, workspace=fresh
            )
            dx, dw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd, workspace=ws)
            assert _at_rest(ws), (token, tokens, draw)
            assert torch.equal(dx, dx0), (token, tokens, draw)
            check.backward(draw, {"dx": dx, "dw": dw}, g, x, w, rstd, eps)
            zero_check.backward(draw, {"dx": dx0, "dw": dw0}, g, x, w, rstd, eps)
    ref.check_all(record_property, placed + zeroed)


def _no_workspace_bytes(
    arch: str, window: tuple[int, bool, str, int]
) -> tuple[dict, int, int]:
    """``(workspace owner, own, public)`` of a backward call in ``window`` on
    the device: ``own`` is the ``total_bytes`` of its own call's layout,
    ``public`` the :func:`cake_rmsnorm_nondet_train_backward_workspace_bytes`
    of its token count (the size that serves every window up to it)."""
    hidden, residual, token, tokens = window
    _names, record, layout, _graph = backend._backward_plan(
        backend._device_index(_device()),
        arch,
        hidden,
        residual,
        token,
        tokens,
        backend._registry_token(),
    )
    public = cake_rmsnorm_nondet_train_backward_workspace_bytes(
        tokens, hidden, _device(), residual=residual
    )
    return record, int(layout["total_bytes"]), public


def _no_workspace_windows(
    arch: str,
) -> list[tuple[str, tuple[int, bool, str, int], bool]]:
    """``(kind, window, own < public)`` of the calls of
    ``test_the_backward_given_no_workspace_allocates_only_its_rows``,
    chosen at run time from ``arch``'s registry (``own`` and ``public`` of
    :func:`_no_workspace_bytes`): for the H = 128 single kernel and the H = 128
    pair each, the first window (:func:`_owner_windows`) whose own bytes are
    strictly fewer than the public size, else the first window; then, as kind
    ``"other width"``, the first window of another width (pairs before single
    kernels) whose own bytes are fewer than the public size, else the first
    window of another width.  So an H = 128 call of fewer own bytes than the
    public size is among them whenever the registry has one of either kind,
    and so is an other-width call whose two sizes differ whenever one exists."""

    def first_smaller(kind: str, hidden: int) -> tuple[int, bool, str, int] | None:
        for window in _owner_windows(arch, kind, hidden):
            _record, own, public = _no_workspace_bytes(arch, window)
            if own < public:
                return window
        return None

    found = []
    for kind in ("claim_sum_f32", "chunk_partials"):
        window = first_smaller(kind, 128)
        if window is not None:
            found.append((kind, window, True))
        elif (window := _owner_window(arch, kind, 128)) is not None:
            found.append((kind, window, False))
    if not found:
        return found
    others = [
        (kind, hidden)
        for kind in ("chunk_partials", "claim_sum_f32")
        for hidden in loader.supported_hidden_sizes(arch)
        if hidden != 128
    ]
    other = next(
        (
            ("other width", window, True)
            for kind, hidden in others
            if (window := first_smaller(kind, hidden)) is not None
        ),
        None,
    )
    if other is None:
        other = next(
            (
                ("other width", window, False)
                for kind, hidden in others
                if (window := _owner_window(arch, kind, hidden)) is not None
            ),
            None,
        )
    if other is not None:
        found.append(other)
    return found


@requires_device
def test_the_backward_given_no_workspace_allocates_only_its_rows(
    no_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Given no workspace, a backward (called directly, and through autograd,
    which never passes one) fills no workspace: it binds its counters (and a
    single kernel's FP32 sums) to the area of its stream and placement --
    132352 bytes, at 256 modulo 1024 and the width's own quiescent bytes for H
    = 128 -- which is at rest after every call, and allocates, not filled, only
    a deterministic pair's partial rows: exactly the ``total_bytes`` of its own
    call's layout (768 bytes more for H = 128, placed like the package's
    workspace); nothing in a single-kernel window.  The windows are those of
    :func:`_no_workspace_windows` (H = 128 and another width).  A pair at the
    default placement takes its bytes from ``_pair_storage``, every other
    buffer from ``_uninitialized``; both are recorded.  ``dx`` is
    bitwise the ``dx`` of the same call on a zeroed buffer of the public size,
    and so is a pair's fixed-order ``dw``."""
    arch = loader.device_arch(_device().index or 0)
    found = _no_workspace_windows(arch)
    if not found:
        pytest.skip(f"no H 128 single-kernel or pair backward window on {arch}")
    sizes: list[int] = []
    uninitialized = backend._uninitialized
    pair_storage = backend._pair_storage

    def recording(nbytes: int, device: torch.device) -> torch.Tensor:
        sizes.append(nbytes)
        return uninitialized(nbytes, device)

    def recording_pair(nbytes: int, device: torch.device) -> torch.UntypedStorage:
        sizes.append(nbytes)
        return pair_storage(nbytes, device)

    monkeypatch.setattr(backend, "_uninitialized", recording)
    monkeypatch.setattr(backend, "_pair_storage", recording_pair)
    generator = torch.Generator(device=_device()).manual_seed(SEED + 59)
    for kind, window, _smaller in found:
        hidden, residual, token, tokens = window
        label = (kind, hidden, residual, token, tokens)
        eps = EPS.get(hidden, 1e-6)
        x = _randn(tokens, hidden, generator=generator)
        g = _randn(tokens, hidden, generator=generator)
        w = _randn(hidden, generator=generator).to(ref.W_DTYPES[token])
        gh = _randn(tokens, hidden, generator=generator) if residual else None
        _y, rstd = cake_rmsnorm_nondet_train_forward(x, w, eps)
        record, own, public = _no_workspace_bytes(arch, window)
        assert own <= public, (label, own, public)
        slack = backend._WORKSPACE_SLACK if hidden in backend._WORKSPACE_RESIDUES else 0
        rule = record["workspace_rule"]["kind"]
        want = [] if rule == "claim_sum_f32" else [own + slack]
        sizes.clear()
        dx, dw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd, g_residual=gh)
        assert sizes == want, (label, sizes, want, public)
        residue = backend._WORKSPACE_RESIDUES.get(hidden, 0)
        nbytes = backend._quiescent_bytes(residue, backend._registry_token())
        key = (
            _device().index or 0,
            torch.cuda.current_stream(_device()).cuda_stream,
            residue,
            nbytes,
        )
        area = backend._STREAM_AREAS[key]
        assert area.numel() == nbytes, (label, area.numel(), nbytes)
        assert area.data_ptr() % backend._AREA_MODULUS == residue, label
        if residue == 0:
            assert nbytes == loader.PAIR_ROWS_OFFSET, (label, nbytes)
        assert _at_rest(area), label
        fresh = torch.zeros(public, dtype=torch.uint8, device=_device())
        dx0, dw0 = cake_rmsnorm_nondet_train_backward(
            g, x, w, rstd, g_residual=gh, workspace=fresh
        )
        assert torch.equal(dx, dx0), label
        if rule == "chunk_partials":
            assert torch.equal(dw, dw0), label
        xa = x.clone().requires_grad_(True)
        wa = w.clone().requires_grad_(True)
        if residual:
            ra = _randn(tokens, hidden, generator=generator).requires_grad_(True)
            outputs = cake_rmsnorm_nondet(xa, wa, eps, residual=ra)
            grads = (g, gh)
        else:
            outputs = (cake_rmsnorm_nondet(xa, wa, eps),)
            grads = (g,)
        sizes.clear()
        torch.autograd.backward(outputs, grads)
        torch.cuda.synchronize()
        assert sizes == want, ("autograd", label, sizes, want)


@requires_device
def test_the_backward_given_no_workspace_reuses_the_views_of_its_stream_area(
    no_determinism,
) -> None:
    """Calls given no workspace on one stream bind the same views of their
    stream's area: the first call makes them (one ``_AREA_VIEWS`` entry per
    area, record and layout offsets), later calls on the stream reuse that
    entry and their outputs keep the bits of the first.  A call captured in a
    CUDA Graph binds an area that is not a stream area and adds no entry, and
    every entry is of a stream area (``_STREAM_AREA_IDS``)."""
    arch = loader.device_arch(_device().index or 0)
    found = _no_workspace_windows(arch)
    if not found:
        pytest.skip(f"no H 128 single-kernel or pair backward window on {arch}")
    generator = torch.Generator(device=_device()).manual_seed(SEED + 61)
    for kind, window, _smaller in found:
        hidden, residual, token, tokens = window
        label = (kind, hidden, residual, token, tokens)
        eps = EPS.get(hidden, 1e-6)
        x = _randn(tokens, hidden, generator=generator)
        g = _randn(tokens, hidden, generator=generator)
        w = _randn(hidden, generator=generator).to(ref.W_DTYPES[token])
        gh = _randn(tokens, hidden, generator=generator) if residual else None
        _y, rstd = cake_rmsnorm_nondet_train_forward(x, w, eps)
        dx, _dw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd, g_residual=gh)
        entries = dict(backend._AREA_VIEWS)
        assert entries, label
        assert all(key[0] in backend._STREAM_AREA_IDS for key in entries), label
        dx2, _dw2 = cake_rmsnorm_nondet_train_backward(g, x, w, rstd, g_residual=gh)
        assert set(backend._AREA_VIEWS) == set(entries), label
        held = backend._AREA_VIEWS
        assert all(held[key] is entry for key, entry in entries.items()), label
        assert torch.equal(dx, dx2), label
        side = torch.cuda.Stream(_device())
        side.wait_stream(torch.cuda.current_stream(_device()))
        with torch.cuda.stream(side):
            for _ in range(3):  # eager calls on the capture stream: its area
                cake_rmsnorm_nondet_train_backward(g, x, w, rstd, g_residual=gh)
        side.synchronize()
        before = set(backend._AREA_VIEWS)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            gdx, _gdw = cake_rmsnorm_nondet_train_backward(g, x, w, rstd, g_residual=gh)
        assert set(backend._AREA_VIEWS) == before, label
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(gdx, dx), label
        ids = backend._STREAM_AREA_IDS
        assert all(key[0] in ids for key in backend._AREA_VIEWS), label


@requires_device
@pytest.mark.parametrize("heads", [24, 4])
@pytest.mark.parametrize("consumer", ["sum", "transposed"])
def test_nd_autograd_gradients(
    heads: int, consumer: str, no_determinism, record_property
) -> None:
    """R3 C4 host-5: ``[T, heads, 256]`` through autograd with a ``.sum()``
    consumer (an expanded all-zero-stride gradient) and a transposed consumer
    (a non-collapsible gradient layout): the backward copies such gradients
    once and returns ``dx`` / ``dw`` that, with ``y``, meet the naive PyTorch
    BF16 tier over the draws (the FP64 oracle of the whole step at its FP64
    ``rstd``, the naive step at its own ``rstd``; the gradient ``y`` receives
    is the consumer's in BF16)."""
    arch = loader.device_arch(_device().index or 0)
    hidden = 256
    if hidden not in loader.supported_hidden_sizes(arch):
        pytest.skip(f"hidden={hidden} has no exported route on {arch}")
    eps = 1e-6
    tokens = 300
    check = ref.Draws(f"heads={heads} consumer={consumer}")
    for draw in range(check.draws):
        generator = _generator(SEED + heads, draw)
        x0 = _randn(tokens, heads, hidden, generator=generator)
        w0 = (1.0 + 0.1 * _randn(hidden, generator=generator).float()).to(
            torch.bfloat16
        )
        scale = _randn(heads, tokens, hidden, generator=generator).float()
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        y = cake_rmsnorm_nondet(x, w, eps)
        if consumer == "sum":
            loss = y.float().sum()
            grad_y = torch.ones(
                tokens, heads, hidden, dtype=torch.bfloat16, device=_device()
            )
        else:
            loss = (y.transpose(0, 1).float() * scale).sum()
            grad_y = scale.to(torch.bfloat16).transpose(0, 1)
        loss.backward()
        assert x.grad.shape == x.shape and w.grad.shape == w.shape
        oracle = ref.oracle_forward(x0, w0, eps)
        oracle.update(ref.oracle_backward(grad_y, x0, w0, oracle["rstd"]))
        naive = ref.naive_forward(x0, w0, eps)
        naive.update(ref.naive_backward(grad_y, x0, w0, naive["rstd"], eps))
        check.add(draw, {"y": y.detach(), "dx": x.grad, "dw": w.grad}, oracle, naive)
    check.check(record_property)


@requires_device
@pytest.mark.parametrize("w_token", ["bf16", "f32"])
@pytest.mark.parametrize("hidden", [256, 512, 5120, 6144])
def test_warn_only_warns_at_the_backward_and_runs_this_package(
    hidden: int,
    w_token: str,
    warmup_jit,
    restore_determinism,
    monkeypatch: pytest.MonkeyPatch,
    record_property,
) -> None:
    """Under ``torch.use_deterministic_algorithms(True, warn_only=True)`` the
    forward and the autograd forward run this package's modules without a
    warning; the backward and the autograd backward each issue one warning
    naming the det entry point and run this package's modules -- on widths the
    det package lacks too (256, 5120), with FP32 weights and a caller's
    workspace: ``y``, ``rstd`` and ``dx`` are the bits of the same calls with
    the setting off (``dx`` is bitwise reproducible), the workspace is at rest
    after the call and, on every draw, the outputs meet the naive PyTorch BF16
    tier."""
    arch = loader.device_arch(_device().index or 0)
    if hidden not in loader.supported_hidden_sizes(arch):
        pytest.skip(f"hidden={hidden} has no route on {arch}")
    if not all(
        w_token in loader.weight_dtypes(arch, hidden, kind, False)
        for kind in ("fwd", "bwd")
    ):
        pytest.skip(f"hidden={hidden} ships no {w_token} weight route on {arch}")
    eps = EPS.get(hidden, 1e-6)
    tokens = 257
    ws = cake_rmsnorm_nondet_train_backward_workspace(tokens, hidden, _device())
    launched: list[str] = []
    run_module = loader.run_module

    def spy(name, values, *, rows, device_index):
        launched.append(name)
        return run_module(name, values, rows=rows, device_index=device_index)

    monkeypatch.setattr(loader, "run_module", spy)

    def warned(det_name: Optional[str], call, *args, **kwargs):
        """``call(*args, **kwargs)``, asserting one warning naming ``det_name``, or none."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = call(*args, **kwargs)
        messages = _package_warnings(caught)
        if det_name is None:
            assert messages == [], messages
        else:
            assert len(messages) == 1, messages
            assert _names(
                messages[0], f"cake_pplx.cake_rmsnorm_det_train.{det_name}"
            ), messages[0]
        return result

    expected = [
        name
        for kind in ("fwd", "bwd")
        for name in loader.selected_modules(
            arch, hidden, kind, False, rows=tokens, w_dtype=w_token
        )
    ]
    check = ref.Draws(f"warn_only hidden={hidden} w={w_token}")
    for draw in range(check.draws):
        generator = _generator(SEED + 3 * hidden, draw)
        x = _randn(tokens, hidden, generator=generator)
        g = _randn(tokens, hidden, generator=generator)
        # an FP32 weight holds a BF16 draw (the naive tier reads it exactly)
        w = (
            (1.0 + 0.1 * _randn(hidden, generator=generator).float())
            .to(torch.bfloat16)
            .to(torch.float32 if w_token == "f32" else torch.bfloat16)
        )
        torch.use_deterministic_algorithms(False)
        y0, rstd0 = cake_rmsnorm_nondet_train_forward(x, w, eps)
        dx0, _dw0 = cake_rmsnorm_nondet_train_backward(g, x, w, rstd0)
        torch.use_deterministic_algorithms(True, warn_only=True)
        launched.clear()
        y, rstd = warned(None, cake_rmsnorm_nondet_train_forward, x, w, eps)
        dx, dw = warned(
            "cake_rmsnorm_det_train_backward",
            cake_rmsnorm_nondet_train_backward,
            g,
            x,
            w,
            rstd,
            workspace=ws,
        )
        assert launched == expected, launched
        assert torch.equal(y, y0) and torch.equal(rstd, rstd0)
        assert torch.equal(dx, dx0)
        assert _at_rest(ws)
        check.forward(draw, {"y": y, "rstd": rstd}, x, w, eps)
        check.backward(draw, {"dx": dx, "dw": dw}, g, x, w, rstd, eps)
        xa = x.clone().requires_grad_(True)
        wa = w.clone().requires_grad_(True)
        launched.clear()
        ya = warned(None, cake_rmsnorm_nondet, xa, wa, eps)
        warned("cake_rmsnorm_det", ya.backward, g)
        assert launched == expected, launched
        assert torch.equal(ya, y0) and torch.equal(xa.grad, dx0)
    check.check(record_property)
